"""Evaluate the default checkpoints under shifts in propagation and geometry."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from revlib import existing, write_csv, show
import collect_extended as ce

ROOTS = ["runs/default"]
ONLY_N = [20]                       # restrict to these N (None = all)
SAMPLES = 5000
TEST_SEED = 20270112
REFS = ["equal_power", "waterfilling", "iwf", "wf_capped", "iwf_capped", "best_channel", "wmmse", "pgd"]
SHIFTS = [
    ("nominal", {}),
    ("pl_exponent_3.0", {"pl_slope_db": 30.0}), ("pl_exponent_3.4", {"pl_slope_db": 34.0}), ("pl_exponent_4.2", {"pl_slope_db": 42.0}),
    ("shadowing_4dB", {"shadow_std_db": 4.0}), ("shadowing_8dB", {"shadow_std_db": 8.0}),
    ("rician_K6dB_direct", {"rician_k_db": 6.0}),
    ("cell_100m", {"area_m": 100.0, "d2d_max_dist_m": 100.0}), ("cell_300m", {"area_m": 300.0}),
    ("d2d_link_50m", {"d2d_max_dist_m": 50.0}), ("d2d_link_100m", {"d2d_max_dist_m": 100.0}),
]
STRATS = ["self", "teacher_student", "mutual"]

if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).resolve().parent)
    roots = existing(ROOTS); all_rows, summary, nominal_order = [], [], {}
    for name, delta in SHIFTS:
        print(f"\n===== {name} {delta}", flush=True)
        def override(cfg, delta=delta):
            return {**cfg, **delta}
        rows, _ = ce.collect(roots, samples=SAMPLES, seed=TEST_SEED, refs=REFS, cfg_override=override, tflite=False, log=lambda s: None, only_n=ONLY_N)
        rows = [r for r in rows if ONLY_N is None or r["N"] in ONLY_N]
        for r in rows: r["shift"] = name
        all_rows += rows
        for h in sorted({r["hidden"] for r in rows if r["role"] == "student"}):
            for N in sorted({r["N"] for r in rows}):
                se = {r["scheme"]: r for r in rows if r["role"] == "student" and r["hidden"] == h and r["N"] == N and r["precision"] == "fp32_torch"}
                if not all(s in se for s in STRATS): continue
                order = tuple(sorted(STRATS, key=lambda s: -se[s]["se_avg"]))
                nominal_order.setdefault((N, h), order)
                summary.append({"shift": name, "N": N, "hidden": h, **{f"se_{s}": se[s]["se_avg"] for s in STRATS},
                                "best": order[0], "order_same_as_nominal": order == nominal_order[(N, h)],
                                "kd_gain_pct": 100 * (max(se["teacher_student"]["se_avg"], se["mutual"]["se_avg"]) / se["self"]["se_avg"] - 1),
                                "pct_wmmse_best": max(se[s].get("pct_wmmse", float("nan")) for s in STRATS),
                                "proj_loss_pct_max": max(se[s]["se_loss_pct"] for s in STRATS),
                                "viol_before_max": max(se[s]["viol_before"] for s in STRATS)})
    write_csv(all_rows, "runs/revision/ood.csv", first=["shift"])
    write_csv(summary, "runs/revision/ood_summary.csv")
    show(summary, list(summary[0]) if summary else [], "Invariance summary", {"kd_gain_pct": ".1f", "pct_wmmse_best": ".1f", "proj_loss_pct_max": ".2f"})
    ref = [r for r in all_rows if r["role"] == "reference"]
    show(ref, ["shift", "N", "scheme", "se_avg", "pct_wmmse", "cue_se"], "References under each shift", {"pct_wmmse": ".1f"})
