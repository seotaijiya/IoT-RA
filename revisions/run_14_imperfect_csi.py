"""Evaluate imperfect CSI with matched models."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from revlib import ROOT, existing, base_cfg, write_csv, show
import numpy as np

BASE = "runs/default"
MODELS = {
    "teacher": f"{BASE}/teacher/teacher.pt",
    "self_h32": f"{BASE}/self/student.pt",
    "ts_h32": f"{BASE}/ts/student.pt",
    "mutual_h32": f"{BASE}/ml/student.pt",
}
SETTING = ["N=20", "K=10", "tx_max_mw=1.0", "cue_power_mw=1.0",
           "noise_mw=3.981e-11", "I_thr_mw=3.981e-11"]
REFS = ["equal_power", "waterfilling", "iwf", "wf_capped", "iwf_capped"]
SAMPLES = 5000
TEST_SEED = 20270112
OUT = "runs/revision/final_imperfect_csi_sweep.csv"
NMSE_DB = [-30,-20,-15,-10,-5]
FD_TAU = [0.01,0.02,0.05,0.1,0.2]
BITS = [3,4,6,8]
MARGIN_DB = [0.0, 1.0, 3.0]

def allocations(H_obs, cfg, models, refs):
    """{name: raw allocation computed from H_obs}"""
    import torch
    from iot_ra.train import load_ckpt, predict
    from iot_ra.channel import normalize
    from iot_ra.metrics import device_raw_allocation_f32
    from iot_ra import baselines
    out = {}
    for name, path in models.items():
        p = ROOT / path
        model, ck = load_ckpt(p, "cpu")
        probs, power = predict(model, normalize(H_obs, ck["norm"]["mean"], ck["norm"]["std"]), torch.device("cpu"))
        from iot_ra.train import _SYSTEM_KEYS
        if ck.get("cfg") and any(ck["cfg"].get(k) != cfg.get(k) for k in _SYSTEM_KEYS):
            raise ValueError(f"System setting mismatch for {p}; update SETTING or use run_15 for OOD evaluation.")
        out[name] = device_raw_allocation_f32(probs, power)
    for r in refs:
        out[r] = baselines.REFERENCES[r][0](H_obs, cfg, return_alloc=True)[1]
    return out


def main():
    from iot_ra.channel import generate_channels, imperfect_csi, quantize_csi, rho_from_nmse_db, rho_from_doppler, norm_stats
    from iot_ra.metrics import project_feasible, extended_metrics, per_sample_metrics
    cfg = base_cfg(*SETTING)
    models = MODELS
    for path in models.values():
        if not (ROOT / path).is_file():
            raise FileNotFoundError(ROOT / path)
    H, L = generate_channels(cfg, SAMPLES, seed=TEST_SEED, return_large_scale=True)
    rho0 = "--rho0" in sys.argv
    if BITS and not rho0:
        mean, std = norm_stats(generate_channels(cfg, SAMPLES, seed=776))
    conds = [("perfect", "perfect", 1.0, H)]
    if rho0:
        conds.append(("estimation", "NMSE=0dB", 0., None))
    else:
        conds += [("estimation", f"NMSE={x:g}dB", rho_from_nmse_db(x), None) for x in NMSE_DB]
        conds += [("outdated", f"fD*tau={x:g}", rho_from_doppler(1.0, x), None) for x in FD_TAU]
        conds += [("quantised", f"{b}bit", 1.0, quantize_csi(H, b, mean, std)) for b in BITS]
    I_thr = float(cfg["I_thr_mw"]); rows, perfect = [], {}
    for kind, label, rho, H_obs in conds:
        if H_obs is None:
            H_obs = imperfect_csi(H, L, rho, seed=7)
        print(f"-- {kind}: {label} (rho={rho:.4f})", flush=True)
        for name, Pm_raw in allocations(H_obs, cfg, models, REFS).items():
            modes = ["true"] if kind=="perfect" else (["observed","true"] if rho0 else ["observed"])
            for mode in modes:
                for mg in (MARGIN_DB if mode=="observed" else [0.0]):
                    Pm = project_feasible(H if mode=="true" else H_obs, Pm_raw, cfg, margin_db=mg)          
                    m = extended_metrics(H, Pm, cfg)                                 # judged on the true channel
                    _, I = per_sample_metrics(H, Pm, cfg); v = I > I_thr
                    ex = 10 * np.log10(I[v] / I_thr) if v.any() else np.zeros(1)
                    if kind == "perfect": perfect[name] = m["se_avg"]
                    rows.append({"proj_csi":mode,"kind": kind, "condition": label, "rho": rho, "scheme": name, "margin_db": mg, "se": m["se_avg"],
                                 "se_rel_pct": 100 * m["se_avg"] / max(perfect[name], 1e-300), "se_p5": m["se_p5"], "viol_after": m["viol_rate"],
                                 "viol_chan_after": m["viol_rate_chan"], "excess_db_p95": float(np.percentile(ex, 95)),
                                 "excess_db_max": float(ex.max()), "cue_se": m["cue_se"]})
    write_csv(rows, "runs/revision/rho0.csv" if rho0 else OUT)
    show([r for r in rows if r["margin_db"] == 0.0], ["kind", "condition", "proj_csi", "scheme", "se", "se_rel_pct", "viol_after", "excess_db_p95", "cue_se"],
         "Imperfect CSI, no back-off margin (SE and violations on the true channel)", {"se_rel_pct": ".1f", "excess_db_p95": ".2f"})

if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).resolve().parent)
    main()
