"""STEP 9 - fill ONLY the missing Table-III INT8 cells (N = 10 and 30; N = 20 comes from Table IV).
Needs TensorFlow.  Right-click -> Run on the TF machine.

What it needs under runs/table3/ (copy from the other PC if missing; the script lists what is absent):
    N10_h{8,32,128}_{self,ts,mutual}/student.pt   N30_h{8,32,128}_{self,ts,mutual}/student.pt   N30_teacher/teacher.pt
What it does: exports each to INT8 (skipped if *_int8.tflite already exists), evaluates FP32 and INT8 on the
shared test set (2000 realisations, seed 2026, model A = soft), and prints the INT8 column.
Output: runs/table3_int8_remaining.csv
"""
import subprocess, sys, csv
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

ONLY_N = [10, 30]
HIDDEN = [8, 32, 128]
STRATS = [("self", "self"), ("ts", "teacher_student"), ("mutual", "mutual")]
SAMPLES = 2000

import numpy as np, torch
from iot_ra.config import load_config
from iot_ra.channel import generate_channels, normalize
from iot_ra.evaluate import tflite_predict
from iot_ra.train import load_ckpt, predict
from iot_ra.metrics import evaluate_outputs

def export(pt):
    tfl = pt.with_name(pt.stem + "_int8.tflite")
    if tfl.exists():
        return tfl
    subprocess.check_call([sys.executable, "-m", "iot_ra.export", str(pt), "--no-header"], cwd=ROOT)
    return tfl

rows, missing = [], []
for N in ONLY_N:
    cfg = load_config(None, [f"N={N}"])
    H = generate_channels(cfg, SAMPLES, seed=2026)
    todo = [(f"N{N}_h{h}_{tag}", "student", h, strat) for h in HIDDEN for tag, strat in STRATS] + [(f"N{N}_teacher", "teacher", 2048, "teacher")]
    for run, role, h, strat in todo:
        pt = ROOT / "runs/table3" / run / f"{role}.pt"
        if not pt.exists():
            missing.append(str(pt.relative_to(ROOT))); continue
        tfl = export(pt)
        model, ck = load_ckpt(pt, "cpu"); x = normalize(H, ck["norm"]["mean"], ck["norm"]["std"])
        m32 = evaluate_outputs(H, *predict(model, x, torch.device("cpu")), cfg)
        m8 = evaluate_outputs(H, *tflite_predict(tfl, x), cfg)
        rows.append(dict(N=N, strategy=strat, NH=h, SE_fp32=round(m32["soft"]["se_avg"], 3), SE_int8=round(m8["soft"]["se_avg"], 3),
                         SE_int8_proj=round(m8["soft_proj"]["se_avg"], 3), viol_int8=round(m8["soft"]["viol_rate"], 4), int8_bytes=tfl.stat().st_size))
        print(f"N={N:2d} {strat:16s} NH={h:4d}  FP32 {rows[-1]['SE_fp32']:.3f}  INT8 {rows[-1]['SE_int8']:.3f}  ({tfl.stat().st_size:,} B)", flush=True)

out = ROOT / "runs/table3_int8_remaining.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["N"]); w.writeheader(); w.writerows(rows)

print("\n=== Table III, INT8 column ===")
for N in ONLY_N:
    for h in HIDDEN:
        cells = [next((r["SE_int8"] for r in rows if r["N"] == N and r["NH"] == h and r["strategy"] == s), None) for _, s in STRATS]
        t = next((r["SE_int8"] for r in rows if r["N"] == N and r["strategy"] == "teacher"), None)
        print(f"N={N:2d} NH={h:4d} | self {cells[0]} | T-S {cells[1]} | mutual {cells[2]} | teacher {t}")
if missing:
    print("\nNOT FOUND on this machine (copy these from the other PC and re-run):"); [print("  ", p) for p in missing]
print(f"\n-> {out}")
