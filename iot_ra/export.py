"""Copy trained weights to Keras and convert to FP32 and INT8 TensorFlow Lite models.

    python -m iot_ra.export runs/default/ts/student.pt --prepare-only
    python -m iot_ra.export runs/default/ts/student_tf_bundle.npz --bundle-only

The two commands may use separate Python interpreters. See README.md.
"""

from __future__ import annotations
import argparse, json, os, tempfile
from pathlib import Path
import numpy as np

from .config import load_config, add_config_args, set_dotted, _parse_value
from .channel import generate_channels, normalize
from .metrics import hard_decision, device_postprocess_f32, device_project_f32, device_raw_allocation_f32


# ---- torch -> keras ---------------------------------------------------------
def _folded_dense_weights(sd, i, bn_prefix=None, eps=1e-5):
    W = np.asarray(sd[f"fcs.{i}.weight"]).T.astype(np.float32)        # [in, out]
    b = np.asarray(sd[f"fcs.{i}.bias"]).astype(np.float32)
    if bn_prefix is not None:
        g = np.asarray(sd[f"{bn_prefix}.weight"]); beta = np.asarray(sd[f"{bn_prefix}.bias"])
        mu = np.asarray(sd[f"{bn_prefix}.running_mean"]); var = np.asarray(sd[f"{bn_prefix}.running_var"])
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

    Wc = np.asarray(sd["head_chan.weight"]).T.astype(np.float32); bc = np.asarray(sd["head_chan.bias"]).astype(np.float32)
    dc = tf.keras.layers.Dense(N * K, name="head_chan")
    logits = dc(z); dc.set_weights([Wc, bc])
    logits = tf.keras.layers.Reshape((N, K))(logits)
    probs = tf.keras.layers.Softmax(axis=-1, name="channel_probs")(logits)

    Wp = np.asarray(sd["head_pow.weight"]).T.astype(np.float32); bp = np.asarray(sd["head_pow.bias"]).astype(np.float32)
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
            "probs": {"index": int(o_prob["index"]), "dtype": str(np.dtype(o_prob["dtype"])), "quant": list(map(float, o_prob["quantization"]))},
            "power": {"index": int(o_pow["index"]), "dtype": str(np.dtype(o_pow["dtype"])), "quant": list(map(float, o_pow["quantization"]))},
            "arena_bytes_hint": None}


def tflite_ops(path) -> list | None:
    """Builtin operators present in the flatbuffer (sorted, unique), or None if this
    TensorFlow build does not expose them."""
    import tensorflow as tf
    try:
        it = tf.lite.Interpreter(model_path=str(path))
        return sorted({d["op_name"] for d in it._get_ops_details()})
    except Exception:
        return None


# ---- headers ----------------------------------------------------------------
def write_model_header(tflite_bytes: bytes, path: Path, name="g_model"):
    lines = [f"// Auto-generated by iot_ra.export -- {len(tflite_bytes)} bytes", "#pragma once", "#include <stdint.h>",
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


def write_e2e_header(path: Path, H_raw: np.ndarray, probs: np.ndarray, power: np.ndarray, sys_cfg: dict, ck: dict,
                     io: dict, guard: float, probs_fp32: np.ndarray | None = None, power_fp32: np.ndarray | None = None):
    """Raw gains + expected post-processed allocation for mcu/e2e_sketch.

    The expected values are what `metrics.device_postprocess_f32` (float32, same statement
    order as the sketch) produces from the INT8 flatbuffer's outputs on the PC."""
    S, K, M, _ = H_raw.shape; N = M - 1
    thr = np.float32(float(sys_cfg["I_thr_mw"]) * (1.0 - guard)); tx_max = np.float32(float(sys_cfg["tx_max_mw"]))
    f = np.float32
    pm_raw = device_raw_allocation_f32(probs, power)
    g = np.transpose(H_raw[:, :, :N, N].astype(f), (0, 2, 1))
    viol_before = ((pm_raw * g).sum(1) * tx_max > thr).sum(1)                       # violating channels per sample
    pm = device_postprocess_f32(H_raw, probs, power, sys_cfg, guard=guard)
    pm32 = device_postprocess_f32(H_raw, probs_fp32, power_fp32, sys_cfg, guard=guard) if probs_fp32 is not None else pm
    tol = max(4.0 * io["probs"]["quant"][0], 4.0 * io["power"]["quant"][0], 2e-3)     # a few output LSBs
    from . import baselines                                       # heuristics the sketch can run on the same board
    iwf_iters = 20
    pm_wf = device_project_f32(H_raw, baselines.waterfilling_raw(H_raw, sys_cfg), sys_cfg, guard=guard)
    pm_iwf = device_project_f32(H_raw, baselines.iwf_raw(H_raw, sys_cfg, iters=iwf_iters), sys_cfg, guard=guard)
    def arr(v, fmtf):
        return ", ".join(fmtf(x) for x in np.asarray(v).ravel())
    txt = f"""// Auto-generated by iot_ra.export.  End-to-end test vectors for mcu/e2e_sketch.
#pragma once
#include <stdint.h>
#define RA_N {N}
#define RA_K {K}
#define RA_M {M}
#define RA_E2E_SAMPLES {S}
#define RA_INPUT_LEN {K * M * M}
#define RA_HIDDEN {int(ck['arch']['hidden'])}
#define RA_LAYERS {int(ck['arch']['num_hidden_layers'])}
// input normalisation: x = (ln(h) - RA_NORM_MEAN) / RA_NORM_STD   (natural log of the linear gain)
const float RA_NORM_MEAN = {ck['norm']['mean']:.8f}f;
const float RA_NORM_STD  = {ck['norm']['std']:.8f}f;
const float RA_PM_TOL = {tol:.6f}f;             // accepted |pm_device - pm_pc| (input rounding can move outputs by a few LSB)
// system constants, in the unit of the training configuration
const float RA_TX_MAX = {float(sys_cfg['tx_max_mw']):.8e}f;        // P_M
const float RA_I_THR  = {float(sys_cfg['I_thr_mw']):.8e}f;         // I_thr
const float RA_I_TARGET = {float(thr):.8e}f;      // I_thr * (1 - guard), guard = {guard:g} (single-precision round-off)
const float RA_NOISE = {float(sys_cfg['noise_mw']):.8e}f;          // sigma^2          (heuristics only)
const float RA_CUE_POWER = {float(sys_cfg['cue_power_mw']):.8e}f;      // P_C              (heuristics only)
#define RA_IWF_ITERS {iwf_iters}
const float RA_HEUR_TOL = 2.0e-3f;              // accepted |pm_device - pm_pc| for the heuristics (float32 vs float64)
// quantisation parameters of the INT8 model (the sketch reads them from the tensors; kept for reference)
const float RA_IN_SCALE = {io['input']['quant'][0]:.8e}f;  const int RA_IN_ZP = {int(io['input']['quant'][1])};
// raw linear channel gains, layout [sample][k][tx j][rx i]; j = N is the CUE of channel k, i = N the BS
const float ra_gain[RA_E2E_SAMPLES][RA_INPUT_LEN] = {{
"""
    txt += ",\n".join("  {" + arr(H_raw[s], lambda v: f"{v:.7e}f") + "}" for s in range(S)) + "\n};\n"
    txt += "// expected projected per-channel power fraction pm[i][k] = a_i^k p_i (INT8 model, float32 post-processing)\n"
    txt += "const float ra_expected_pm[RA_E2E_SAMPLES][RA_N * RA_K] = {\n"
    txt += ",\n".join("  {" + arr(pm[s], lambda v: f"{v:.7e}f") + "}" for s in range(S)) + "\n};\n"
    txt += "// the same for the FP32 flatbuffer\n"
    txt += "const float ra_expected_pm_fp32[RA_E2E_SAMPLES][RA_N * RA_K] = {\n"
    txt += ",\n".join("  {" + arr(pm32[s], lambda v: f"{v:.7e}f") + "}" for s in range(S)) + "\n};\n"
    for name, arr_ in (("wf", pm_wf), ("iwf", pm_iwf)):
        txt += f"// expected projected allocation of {'water-filling' if name == 'wf' else 'iterative water-filling'} (computed in double precision on the PC)\n"
        txt += f"const float ra_expected_{name}[RA_E2E_SAMPLES][RA_N * RA_K] = {{\n"
        txt += ",\n".join("  {" + arr(arr_[s], lambda v: f"{v:.7e}f") + "}" for s in range(S)) + "\n};\n"
    txt += "// channels on which the raw network output exceeded I_thr (before the projection)\n"
    txt += "const uint8_t ra_expected_viol_before[RA_E2E_SAMPLES] = {" + arr(viol_before, lambda v: f"{int(v)}") + "};\n"
    path.write_text(txt)


# ---- portable two-environment conversion ------------------------------------
def prepare_bundle(ckpt, *, seed=777, headers=True, config=None, overrides=(), out=None, force=False):
    """PyTorch only. Save weights and exactly the calibration/parity/header arrays as NPZ."""
    import torch
    from .train import load_ckpt, predict
    from .tf_runtime import sha256
    ckpt=Path(ckpt).resolve(); out=Path(out or ckpt.parent); out.mkdir(parents=True,exist_ok=True)
    bundle=out/(ckpt.stem+'_tf_bundle.npz')
    digest=sha256(ckpt)
    request={'format':1,'checkpoint_sha256':digest,'seed':int(seed),'headers':bool(headers),'config':str(config) if config else None,
             'config_sha256':sha256(config or Path(__file__).resolve().parents[1]/'configs/base.yaml'),'overrides':list(overrides)}
    if bundle.is_file() and not force:
        with np.load(bundle,allow_pickle=False) as old:
            meta=json.loads(str(old['metadata'].item()))
        if meta['request']==request:
            print('[reuse bundle]',bundle,flush=True); return bundle
    model,ck=load_ckpt(ckpt,'cpu')
    cfg=load_config(config,[])
    if config is None and ck.get('cfg'):
        saved=ck['cfg']; cfg={**cfg,**saved,'export':{**cfg.get('export',{}),**saved.get('export',{})}}
    for override in overrides:
        key,value=override.split('=',1); set_dotted(cfg,key.strip(),_parse_value(value.strip()))
    cfg['N'],cfg['K']=ck['N'],ck['K']; ex=cfg['export']; mean,std=ck['norm']['mean'],ck['norm']['std']
    nc,np_,nh=(int(ex[k]) for k in ('calib_samples','parity_samples','header_samples'))
    if min(nc,np_,nh)<1 or not 1<=int(ex.get('e2e_samples',2))<=nh:
        raise ValueError('Invalid calibration/parity/header sample counts')
    H=generate_channels(cfg,nc+np_+nh,seed=seed)
    floor=float(ck['cfg']['train'].get('input_floor',-4.0)) if ck.get('cfg',{}).get('train',{}).get('active_range') is not None else None
    if floor is not None:
        raise ValueError('Variable-load checkpoint requires a masked calibration/MCU protocol; not supported by this split exporter.')
    x=normalize(H,mean,std); p_t,q_t=predict(model,x[nc:nc+np_],torch.device('cpu'))
    meta={'request':request,'role':ck['role'],'arch':ck['arch'],'N':int(ck['N']),'K':int(ck['K']),
          'norm':ck['norm'],'cfg':cfg,'sys_cfg':ck.get('cfg') or cfg,'params':int(model.num_params()),'stem':ckpt.stem}
    arrays={f'sd__{k}':v.detach().cpu().numpy() for k,v in ck['state_dict'].items()}
    with tempfile.NamedTemporaryFile(dir=out,suffix='.npz',delete=False) as f:
        temp=Path(f.name)
        np.savez(f,metadata=np.asarray(json.dumps(meta)),x_cal=x[:nc],x_par=x[nc:nc+np_],x_hdr=x[-nh:],H_hdr=H[-nh:],p_t=p_t,q_t=q_t,**arrays)
    os.replace(temp,bundle)
    print('PyTorch -> NPZ:',bundle,flush=True); return bundle


def convert_bundle(bundle, force=False):
    """TensorFlow only. No torch import or checkpoint deserialisation in this function."""
    import tensorflow as tf
    from .evaluate import tflite_predict_local as predict_tf
    from .tf_runtime import sha256, validate_export
    bundle=Path(bundle).resolve(); out=bundle.parent
    with np.load(bundle,allow_pickle=False) as z:
        meta=json.loads(str(z['metadata'].item())); ck={**meta,'state_dict':{k[4:]:z[k] for k in z.files if k.startswith('sd__')}}
        x_cal,x_par,x_hdr,H_hdr,p_t,q_t=[z[k] for k in ('x_cal','x_par','x_hdr','H_hdr','p_t','q_t')]
    stem=meta['stem']; pt=out/(stem+'.pt'); req=meta['request']; ex=meta['cfg']['export']; bd=sha256(bundle)
    if pt.is_file() and sha256(pt)!=req['checkpoint_sha256']:
        raise RuntimeError(f'Stale bundle {bundle}; prepare again in the PyTorch environment.')
    if pt.is_file() and not force:
        try:
            old=validate_export(pt,require_headers=req['headers'])
            if old.get('bundle_sha256')==bd and old.get('tf_version')==tf.__version__:
                print('[reuse converted]',pt,flush=True); return old
        except RuntimeError: pass
    keras_model=build_keras_twin(ck)
    # The model has static batch=1 for conversion; parity is evaluated with that exact batch shape.
    kp,kq=[],[]
    for i in range(len(x_par)):
        a,b=keras_model(x_par[i:i+1],training=False); kp.append(np.asarray(a)[0]); kq.append(np.asarray(b)[0])
    p_k,q_k=np.stack(kp),np.stack(kq)
    err=float(max(np.abs(p_t-p_k).max(),np.abs(q_t-q_k).max()))
    print(f'Keras twin vs PyTorch: max abs diff={err:.3e}',flush=True)
    if not np.isfinite(err) or err>=1e-3: raise RuntimeError('Keras twin does not match PyTorch; conversion stopped')
    report={'ckpt':pt.name,'checkpoint_sha256':req['checkpoint_sha256'],'bundle_sha256':bd,'role':meta['role'],'arch':meta['arch'],
            'N':meta['N'],'K':meta['K'],'params':meta['params'],'norm':meta['norm'],'keras_vs_torch_maxabs':err,'tf_version':tf.__version__,'models':{}}
    with tempfile.TemporaryDirectory(prefix='tce_export_',dir=out) as temp:
        stage=Path(temp)
        for tag,calib in (('fp32',None),('int8',x_cal)):
            raw=to_tflite(keras_model,calib); f=stage/f'{stem}_{tag}.tflite'; f.write_bytes(raw)
            p,q=predict_tf(f,x_par); io=tflite_io_details(f)
            if not np.isfinite(p).all() or not np.isfinite(q).all(): raise RuntimeError(f'Nonfinite {tag} outputs')
            if tag=='int8' and any(io[k]['dtype']!='int8' for k in ('input','probs','power')): raise RuntimeError('Expected full INT8 input')
            info={'bytes':len(raw),'sha256':sha256(f),'max_abs_prob_err':float(np.abs(p-p_t).max()),
                  'max_abs_power_err':float(np.abs(q-q_t).max()),'argmax_channel_agreement':float((hard_decision(p,q).argmax(2)==hard_decision(p_t,q_t).argmax(2)).mean()),'io':io,'ops':tflite_ops(f)}
            report['models'][tag]=info
            if tag=='fp32' and max(info['max_abs_prob_err'],info['max_abs_power_err'])>=1e-3: raise RuntimeError('FP32 TFLite parity failed')
            print(f"{tag}: {len(raw):,} bytes; errors {info['max_abs_prob_err']:.3e}/{info['max_abs_power_err']:.3e}",flush=True)
        if req['headers']:
            folder=stage/('mcu' if stem=='student' else 'mcu_teacher'); folder.mkdir()
            f8=stage/f'{stem}_int8.tflite'; f32=stage/f'{stem}_fp32.tflite'; io=report['models']['int8']['io']
            write_model_header(f8.read_bytes(),folder/'model_data.h'); write_model_header(f32.read_bytes(),folder/'model_data_fp32.h')
            p8,q8=predict_tf(f8,x_hdr); tol=max(2*io['power']['quant'][0],1e-3)
            write_test_header(folder/'test_data.h',x_hdr,p8,q8,ck,io,tol)
            n=int(ex.get('e2e_samples',2)); pf,qf=predict_tf(f32,x_hdr[:n])
            write_e2e_header(folder/'e2e_data.h',H_hdr[:n],p8[:n],q8[:n],meta['sys_cfg'],ck,io,float(ex.get('guard',1e-5)),pf,qf)
            report['header_sha256']={f.name:sha256(f) for f in folder.iterdir()}
            dest=out/folder.name; dest.mkdir(exist_ok=True)
            for f in folder.iterdir(): os.replace(f,dest/f.name)
            report['mcu_headers']=[str(Path(folder.name)/name) for name in sorted(report['header_sha256'])]
        for tag in ('fp32','int8'): os.replace(stage/f'{stem}_{tag}.tflite',out/f'{stem}_{tag}.tflite')
        marker=stage/f'{stem}_export.json'; marker.write_text(json.dumps(report,indent=2)); os.replace(marker,out/marker.name)
    print('TensorFlow conversion complete:',out,flush=True); return report


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__); add_config_args(ap)
    ap.add_argument('ckpt'); ap.add_argument('--out'); ap.add_argument('--no-header',action='store_true')
    ap.add_argument('--seed',type=int,default=777); ap.add_argument('--prepare-only',action='store_true')
    ap.add_argument('--bundle-only',action='store_true',help='ckpt is a portable NPZ, run in TF interpreter')
    ap.add_argument('--force',action='store_true'); ap.add_argument('--combined',action='store_true',help='legacy opt-in only: both Torch and TF installed'); args=ap.parse_args(argv)
    if args.bundle_only: convert_bundle(args.ckpt,args.force); return
    bundle=prepare_bundle(args.ckpt,seed=args.seed,headers=not args.no_header,config=args.config,overrides=args.set,out=args.out,force=args.force)
    if args.combined and not args.prepare_only: convert_bundle(bundle,args.force)
    else: print("Prepared only. Run run_22_export_tensorflow.py in the TensorFlow interpreter.")

if __name__=='__main__': main()
