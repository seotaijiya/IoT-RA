"""Checkpoint -> TFLite (FP32 and full-integer INT8) -> MCU headers.

    python -m iot_ra.export runs/<run>/student.pt [--out runs/<run>] [--no-header]

The network is only Dense/ReLU/Softmax, so instead of the fragile
PyTorch -> ONNX -> onnx-tf -> TFLite chain the weights are copied into an
equivalent Keras model (BatchNorm folded into the preceding Dense; dropout is
identity at inference).  Produces, next to the checkpoint:

    <name>_fp32.tflite, <name>_int8.tflite
    export.json           sizes, parameter count, parity vs PyTorch
    mcu/model_data.h      the INT8 flatbuffer as a C array
    mcu/test_data.h       a fixed batch of normalised inputs + the expected INT8
                          outputs (argmax channel, power) + tolerance, so the
                          board can check correctness, not just latency.

INT8 calibration uses `export.calib_samples` real normalised CSI samples drawn
from the same generator as training (the original code calibrated on N(0,1)
noise).
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

from .config import load_config, add_config_args
from .channel import generate_channels, normalize
from .metrics import hard_decision


# ---- torch -> keras ---------------------------------------------------------
def _folded_dense_weights(sd, i, bn_prefix=None, eps=1e-5):
    W = sd[f"fcs.{i}.weight"].numpy().T.astype(np.float32)        # [in, out]
    b = sd[f"fcs.{i}.bias"].numpy().astype(np.float32)
    if bn_prefix is not None:
        g = sd[f"{bn_prefix}.weight"].numpy(); beta = sd[f"{bn_prefix}.bias"].numpy()
        mu = sd[f"{bn_prefix}.running_mean"].numpy(); var = sd[f"{bn_prefix}.running_var"].numpy()
        s = g / np.sqrt(var + eps)
        W = W * s[None, :]
        b = (b - mu) * s + beta
    return W, b


def build_keras_twin(ck: dict):
    import tensorflow as tf
    sd = ck["state_dict"]; spec = ck["arch"]; N, K = int(ck["N"]), int(ck["K"])
    L = int(spec["num_hidden_layers"]); use_bn = bool(spec.get("batchnorm", False))

    inp = tf.keras.Input(shape=(K, N + 1, N + 1), batch_size=1, name="csi_norm")  # static batch -> no SHAPE/PACK ops
    z = tf.keras.layers.Flatten()(inp)
    for i in range(L):
        bn = f"bns.{i}" if (use_bn and i < L - 1) else None
        W, b = _folded_dense_weights(sd, i, bn)
        d = tf.keras.layers.Dense(W.shape[1], name=f"fc{i}")
        z = d(z); d.set_weights([W, b])
        if i < L - 1:
            z = tf.keras.layers.ReLU(name=f"relu{i}")(z)

    Wc = sd["head_chan.weight"].numpy().T.astype(np.float32); bc = sd["head_chan.bias"].numpy().astype(np.float32)
    dc = tf.keras.layers.Dense(N * K, name="head_chan")
    logits = dc(z); dc.set_weights([Wc, bc])
    logits = tf.keras.layers.Reshape((N, K))(logits)
    probs = tf.keras.layers.Softmax(axis=-1, name="channel_probs")(logits)

    Wp = sd["head_pow.weight"].numpy().T.astype(np.float32); bp = sd["head_pow.bias"].numpy().astype(np.float32)
    if spec.get("power_act", "sigmoid") == "sigmoid":
        dp = tf.keras.layers.Dense(N, activation="sigmoid", name="power")
        power = dp(z); dp.set_weights([Wp, bp])
    else:
        # hard_sigmoid(x) = clamp(0.5 + 0.125 x, 0, 1) = relu(y) - relu(y - 1),  y = 0.125 x + 0.5
        dp = tf.keras.layers.Dense(N, name="head_pow_scaled")
        y = dp(z); dp.set_weights([0.125 * Wp, 0.125 * bp + 0.5])
        r1 = tf.keras.layers.ReLU()(y)
        r2 = tf.keras.layers.ReLU()(tf.keras.layers.Lambda(lambda t: t - 1.0)(y))
        power = tf.keras.layers.Subtract(name="power")([r1, r2])
    return tf.keras.Model(inp, [probs, power], name=ck.get("role", "model"))


# ---- tflite -----------------------------------------------------------------
def to_tflite(keras_model, calib: np.ndarray | None):
    import tensorflow as tf
    conv = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    if calib is None:
        return conv.convert()
    def rep():
        for i in range(calib.shape[0]):
            yield [calib[i:i + 1].astype(np.float32)]
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def tflite_io_details(path):
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=str(path)); it.allocate_tensors()
    inp = it.get_input_details()[0]; outs = it.get_output_details()
    o_prob = next(o for o in outs if len(o["shape"]) == 3); o_pow = next(o for o in outs if len(o["shape"]) == 2)
    return {"input": {"shape": inp["shape"].tolist(), "dtype": str(np.dtype(inp["dtype"])), "quant": list(map(float, inp["quantization"]))},
            "probs": {"index": int(o_prob["index"]), "quant": list(map(float, o_prob["quantization"]))},
            "power": {"index": int(o_pow["index"]), "quant": list(map(float, o_pow["quantization"]))},
            "arena_bytes_hint": None}


# ---- headers ----------------------------------------------------------------
def write_model_header(tflite_bytes: bytes, path: Path, name="g_model"):
    lines = [f"// Auto-generated by iot_ra.export -- {len(tflite_bytes)} bytes", "#pragma once", "#include <cstdint>",
             f"alignas(16) const unsigned char {name}[] = {{"]
    for i in range(0, len(tflite_bytes), 12):
        lines.append("  " + ", ".join(f"0x{b:02x}" for b in tflite_bytes[i:i + 12]) + ",")
    lines += ["};", f"const unsigned int {name}_len = {len(tflite_bytes)};", ""]
    path.write_text("\n".join(lines))


def write_test_header(path: Path, x: np.ndarray, probs: np.ndarray, power: np.ndarray, ck: dict, io: dict, tol: float):
    S, K, M, _ = x.shape; N = M - 1
    chan = probs.argmax(axis=2)
    def arr(a, fmtf):
        return ", ".join(fmtf(v) for v in a.ravel())
    txt = f"""// Auto-generated by iot_ra.export.  Fixed test batch for on-device correctness check.
#pragma once
#define RA_N {N}
#define RA_K {K}
#define RA_NUM_SAMPLES {S}
#define RA_INPUT_LEN {K * M * M}
// input normalisation: x = (ln(h) - RA_NORM_MEAN) / RA_NORM_STD   (natural log, linear-scale gain)
const float RA_NORM_MEAN = {ck['norm']['mean']:.8f}f;
const float RA_NORM_STD  = {ck['norm']['std']:.8f}f;
// quantisation parameters of the INT8 model (also readable from the tensors at runtime)
const float RA_IN_SCALE = {io['input']['quant'][0]:.8e}f;  const int RA_IN_ZP = {int(io['input']['quant'][1])};
const float RA_PROB_SCALE = {io['probs']['quant'][0]:.8e}f; const int RA_PROB_ZP = {int(io['probs']['quant'][1])};
const float RA_POW_SCALE = {io['power']['quant'][0]:.8e}f;  const int RA_POW_ZP = {int(io['power']['quant'][1])};
// expected outputs were produced by the same INT8 flatbuffer in the TF Lite interpreter
const float RA_POWER_TOL = {tol:.6f}f;   // max |power_mcu - power_expected| accepted
// normalised inputs, layout [sample][k][tx j][rx i] flattened (same as the model input)
const float ra_test_input[RA_NUM_SAMPLES][RA_INPUT_LEN] = {{
"""
    txt += ",\n".join("  {" + arr(x[s], lambda v: f"{v:.6f}f") + "}" for s in range(S)) + "\n};\n"
    txt += f"// expected argmax channel per pair\nconst uint8_t ra_expected_channel[RA_NUM_SAMPLES][RA_N] = {{\n"
    txt += ",\n".join("  {" + arr(chan[s], lambda v: f"{int(v)}") + "}" for s in range(S)) + "\n};\n"
    txt += f"// expected power (fraction of P_M), dequantised INT8 model output\nconst float ra_expected_power[RA_NUM_SAMPLES][RA_N] = {{\n"
    txt += ",\n".join("  {" + arr(power[s], lambda v: f"{v:.6f}f") + "}" for s in range(S)) + "\n};\n"
    path.write_text(txt)


# ---- main -------------------------------------------------------------------
def main(argv=None):
    import torch, tensorflow as tf
    from .train import load_ckpt, predict
    from .evaluate import tflite_predict

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("ckpt")
    ap.add_argument("--out", default=None, help="output dir (default: checkpoint's dir)")
    ap.add_argument("--no-header", action="store_true")
    ap.add_argument("--seed", type=int, default=777, help="seed for calibration / parity / header samples")
    args = ap.parse_args(argv)

    ckpt = Path(args.ckpt); out = Path(args.out or ckpt.parent); out.mkdir(parents=True, exist_ok=True)
    model, ck = load_ckpt(ckpt, "cpu")
    cfg = load_config(args.config, args.set); cfg["N"], cfg["K"] = ck["N"], ck["K"]
    ex = cfg["export"]; mean, std = ck["norm"]["mean"], ck["norm"]["std"]
    stem = ckpt.stem

    S = int(ex["calib_samples"]) + int(ex["parity_samples"]) + int(ex["header_samples"])
    H = generate_channels(cfg, S, seed=args.seed); x = normalize(H, mean, std)
    x_cal = x[:int(ex["calib_samples"])]
    x_par = x[int(ex["calib_samples"]):int(ex["calib_samples"]) + int(ex["parity_samples"])]
    x_hdr = x[-int(ex["header_samples"]):]

    keras_model = build_keras_twin(ck)
    p_t, q_t = predict(model, x_par, torch.device("cpu"))
    p_k, q_k = keras_model.predict(x_par, verbose=0)
    keras_err = float(max(np.abs(p_t - p_k).max(), np.abs(q_t - q_k).max()))
    print(f"keras twin vs torch: max abs diff = {keras_err:.2e}")
    assert keras_err < 1e-3, "Keras twin does not match PyTorch -- stop"

    report = {"ckpt": str(ckpt), "role": ck["role"], "arch": ck["arch"], "N": ck["N"], "K": ck["K"],
              "params": int(model.num_params()), "norm": ck["norm"], "keras_vs_torch_maxabs": keras_err, "models": {}}
    for tag, calib in (("fp32", None), ("int8", x_cal)):
        tfl = to_tflite(keras_model, calib)
        path = out / f"{stem}_{tag}.tflite"; path.write_bytes(tfl)
        p, q = tflite_predict(path, x_par)
        chan_agree = float((hard_decision(p, q).argmax(2) == hard_decision(p_t, q_t).argmax(2)).mean())
        info = {"bytes": len(tfl), "max_abs_prob_err": float(np.abs(p - p_t).max()),
                "max_abs_power_err": float(np.abs(q - q_t).max()), "argmax_channel_agreement": chan_agree,
                "io": tflite_io_details(path)}
        report["models"][tag] = info
        print(f"{tag}: {len(tfl):,} bytes | max|dprob|={info['max_abs_prob_err']:.3e} "
              f"max|dpow|={info['max_abs_power_err']:.3e} | argmax agreement={100*chan_agree:.1f}%")

    if not args.no_header:
        mcu = out / "mcu"; mcu.mkdir(exist_ok=True)
        int8_path = out / f"{stem}_int8.tflite"
        write_model_header(int8_path.read_bytes(), mcu / "model_data.h")
        p8, q8 = tflite_predict(int8_path, x_hdr)
        tol = max(2.0 * report["models"]["int8"]["io"]["power"]["quant"][0], 1e-3)
        write_test_header(mcu / "test_data.h", x_hdr, p8, q8, ck, report["models"]["int8"]["io"], tol)
        report["mcu_headers"] = [str(mcu / "model_data.h"), str(mcu / "test_data.h")]
        print(f"MCU headers -> {mcu}")

    with open(out / f"{stem}_export.json", "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
