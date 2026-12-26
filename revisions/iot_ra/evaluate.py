"""Evaluate PyTorch checkpoints and/or TFLite models on ONE shared test set.

    python -m iot_ra.evaluate runs/<run>/student.pt runs/<run>/student_int8.tflite \
           --config runs/<run>/config.yaml --samples 2000 --seed 2026 --json out.json

Every model is scored with the same CSI realisations, with both the soft
(multi-channel deployment) and the hard (single-channel diagnostic, argmax) decision rule, and with
interference-violation statistics.  TFLite models are run through the
tf.lite interpreter with the same int8 (de)quantisation the MCU applies.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

from .config import load_config, add_config_args
from .channel import generate_channels, normalize
from .metrics import evaluate_outputs, fmt, device_postprocess_f32, evaluate_allocation


def tflite_predict_local(path: str, x: np.ndarray):
    """x: normalised float32 [S, K, N+1, N+1] -> probs [S,N,K], power [S,N] (dequantised)."""
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=str(path))
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    outs = it.get_output_details()
    o_prob = next(o for o in outs if len(o["shape"]) == 3)
    o_pow = next(o for o in outs if len(o["shape"]) == 2)
    probs, power = [], []
    for s in range(x.shape[0]):
        xi = x[s:s + 1].reshape(inp["shape"]).astype(np.float32)
        if inp["dtype"] == np.int8:
            sc, zp = inp["quantization"]
            xi = np.clip(np.round(xi / sc + zp), -128, 127).astype(np.int8)
        it.set_tensor(inp["index"], xi)
        it.invoke()
        p = it.get_tensor(o_prob["index"]).astype(np.float32)
        q = it.get_tensor(o_pow["index"]).astype(np.float32)
        if o_prob["dtype"] == np.int8:
            sc, zp = o_prob["quantization"]; p = (p - zp) * sc
        if o_pow["dtype"] == np.int8:
            sc, zp = o_pow["quantization"]; q = (q - zp) * sc
        probs.append(p[0]); power.append(q[0])
    return np.stack(probs), np.stack(power)


def tflite_predict(path: str, x: np.ndarray):
    from .tf_runtime import predict
    return predict(path,x)

def evaluate_paths(paths, cfg, H, norm):
    """norm: (mean, std) to use for every model.  Returns {path: metrics}."""
    import torch
    from .train import load_ckpt, predict
    x = normalize(H, *norm)
    res = {}
    for p in paths:
        p = str(p)
        if p.endswith(".pt"):
            model, ck = load_ckpt(p, "cpu")
            assert abs(ck["norm"]["mean"] - norm[0]) < 1e-6 and abs(ck["norm"]["std"] - norm[1]) < 1e-6, f"{p}: normalisation differs from the reference"
            probs, power = predict(model, x, torch.device("cpu"))
        elif p.endswith(".tflite"):
            probs, power = tflite_predict(p, x)
        else:
            raise ValueError(p)
        res[p] = evaluate_outputs(H, probs, power, cfg)
        res[p]["device"] = evaluate_allocation(H, device_postprocess_f32(H, probs, power, cfg), cfg)
        print(f"{Path(p).name:40s} soft: {fmt(res[p]['soft'])}\n{'':40s} soft+proj: {fmt(res[p]['soft_proj'])}"
              f"\n{'':40s} hard: {fmt(res[p]['hard'])}\n{'':40s} hard+proj: {fmt(res[p]['hard_proj'])}")
    return res


def evaluate_baselines(H, cfg, levels=11, greedy=True, instance_opt=False, opt_steps=400, opt_restarts=4):
    """Non-learning references on the same test set."""
    from . import baselines
    import time
    res = {}
    t0 = time.time(); res["random_single"] = baselines.random_single(H, cfg)
    res["max_power_random_channel"] = baselines.max_power_random_chan(H, cfg)
    res["uniform_split_full_power"] = baselines.uniform_split(H, cfg)
    if greedy:
        res["greedy_single_channel"] = baselines.greedy(H, cfg, levels=levels)
    if instance_opt:
        res["instance_opt_modelA"] = baselines.instance_opt(H, cfg, steps=opt_steps, restarts=opt_restarts)
    for k, m in res.items():
        print(f"{k:40s} {fmt(m)}")
    print(f"(baselines took {time.time()-t0:.0f}s)")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("models", nargs="+", help=".pt and/or .tflite files")
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026, help="test-set seed (keep fixed across models)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--greedy", action="store_true", help="also run the greedy heuristic on the same test set")
    ap.add_argument("--greedy-levels", type=int, default=11)
    ap.add_argument("--instance-opt", action="store_true", help="per-instance gradient optimisation reference (model A)")
    ap.add_argument("--opt-steps", type=int, default=400)
    ap.add_argument("--opt-restarts", type=int, default=4)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)

    # normalisation comes from the first checkpoint (or from the config's run dir)
    import torch
    first_pt = next((m for m in args.models if m.endswith(".pt")), None)
    if first_pt is None:
        raise SystemExit("give at least one .pt checkpoint so the input normalisation is known")
    ck = torch.load(first_pt, map_location="cpu", weights_only=False)
    norm = (ck["norm"]["mean"], ck["norm"]["std"])
    cfg["N"], cfg["K"] = ck["N"], ck["K"]

    H = generate_channels(cfg, args.samples, seed=args.seed)
    res = evaluate_paths(args.models, cfg, H, norm)
    base = evaluate_baselines(H, cfg, levels=args.greedy_levels, greedy=args.greedy,
                              instance_opt=args.instance_opt, opt_steps=args.opt_steps, opt_restarts=args.opt_restarts)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"config": cfg, "samples": args.samples, "seed": args.seed, "results": res, "baselines": base}, f, indent=1)


if __name__ == "__main__":
    main()
