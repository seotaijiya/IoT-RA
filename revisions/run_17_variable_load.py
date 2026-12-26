"""Strict H32, fixed N=20 checkpoints, random active pairs. No training."""
import os
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from revlib import base_cfg, write_csv, show
from collect_extended import score
from iot_ra.channel import generate_channels, normalize
from iot_ra import baselines

BASE = ROOT / "runs/default"
MODELS = {
    "self_h32": BASE / "self/student.pt",
    "ts_h32": BASE / "ts/student.pt",
    "mutual_h32": BASE / "ml/student.pt",
}
LOADS = [5, 10, 15, 20]
SAMPLES = 5000
TEST_SEED = 20270112
MASK_SEED = 20270113
OUT = "runs/revision/final_variable_load_masked.csv"
SETTING = ["N=20", "K=10", "tx_max_mw=1.0", "cue_power_mw=1.0",
           "noise_mw=3.981e-11", "I_thr_mw=3.981e-11"]
FLOOR = -4.0


def subset(H, order, n):
    # Random nested subsets per realisation. Preserve the original slot order.
    S, K, M, _ = H.shape
    idx = np.sort(order[:, :n], axis=1)
    keep = np.column_stack([idx, np.full(S, M - 1, dtype=int)])
    gain = H[np.arange(S)[:, None, None, None], np.arange(K)[None, :, None, None],
             keep[:, None, :, None], keep[:, None, None, :]]
    active = np.zeros((S, M), dtype=bool)
    active[np.arange(S)[:, None], keep] = True
    return idx, gain, active[:, :, None] & active[:, None, :]


def main():
    import torch
    from iot_ra.train import load_ckpt, predict, _SYSTEM_KEYS
    cfg = base_cfg(*SETTING)
    nets = {}
    for name, path in MODELS.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        model, ck = load_ckpt(path, "cpu")
        c = ck["cfg"]
        if any(c.get(k) != cfg.get(k) for k in _SYSTEM_KEYS):
            raise ValueError(f"Strict system mismatch in {path}")
        if ck["role"] != "student" or ck["arch"]["hidden"] != 32 or c["train"]["seed"] != 47:
            raise ValueError(f"Expected student H=32 seed 47 in {path}")
        nets[name] = (model, ck["norm"])
    H = generate_channels(cfg, SAMPLES, seed=TEST_SEED)
    order = np.random.default_rng(MASK_SEED).random((SAMPLES, cfg["N"])).argsort(axis=1)
    rows = []
    for n in LOADS:
        idx, Hs, keep = subset(H, order, n)
        cn = dict(cfg, N=n)
        print(f"Active pairs {n}/20", flush=True)
        for name, (model, norm) in nets.items():
            x = normalize(H, norm["mean"], norm["std"])
            # Mask only the missing links. At n=20 this is exactly normal inference.
            x = np.where(keep[:, None], x, np.float32(FLOOR))
            a, p = predict(model, x, torch.device("cpu"))
            a = a[np.arange(SAMPLES)[:, None], idx]
            p = p[np.arange(SAMPLES)[:, None], idx]
            metrics, _ = score(Hs, a * p[..., None], cn, probs=a, power=p)
            rows.append(dict(n_active=n, scheme=name, **metrics))
        for name, fn in [("waterfilling", baselines.waterfilling_raw),
                         ("iwf", baselines.iwf_raw),
                         ("wf_capped", baselines.waterfilling_capped_raw),
                         ("iwf_capped", baselines.iwf_capped_raw)]:
            metrics, _ = score(Hs, fn(Hs, cn), cn)
            rows.append(dict(n_active=n, scheme=name, **metrics))
    for row in rows:
        row.update(test_seed=TEST_SEED, mask_seed=MASK_SEED, samples=SAMPLES,
                   N_max=20, K=10, I_thr_mw=cfg["I_thr_mw"], mask_floor=FLOOR)
    write_csv(rows, OUT, first=["n_active", "scheme", "se_avg", "se_starved",
                               "jain", "cue_se", "viol_before", "viol_rate"])
    show(rows, ["n_active", "scheme", "se_avg", "se_starved", "jain", "cue_se",
                "viol_before", "viol_rate"], "Active pairs only", {"se_avg": ".4f"})


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
