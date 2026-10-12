"""STEP 12 - complete Fig. 6: mutual-learning beta sweep for N_H = 8 and 128 (N_H = 32 was done in run_8).
10 runs x ~17 min = ~3 h on the GPU machine. Resumable (existing runs are skipped).
Then exports the new students and re-collects runs/beta/beta.csv; run_7_export_matlab.py refreshes beta.mat.
"""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
BETAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
HIDDEN = [8, 128]
OUT = "runs/beta"

def sh(*a):
    print("\n$", " ".join(map(str, a)), flush=True); subprocess.check_call([sys.executable, *map(str, a)], cwd=ROOT)

for b in BETAS:
    for h in HIDDEN:
        d = ROOT / OUT / f"mutual_h{h}_beta{b:g}"
        if (d / "student.pt").exists():
            print(f"(exists) {d.name}"); continue
        sh("-m", "iot_ra.train", "--set", "N=20", "--set", f"student.hidden={h}", "--set", "train.strategy=mutual",
           "--set", f"train.beta={b}", "--set", "train.beta_teacher=1.0", "--set", f"train.out_dir={OUT}", "--name", d.name)
for ck in sorted((ROOT / OUT).glob("mutual_*/student.pt")):
    if not (ck.parent / "student_int8.tflite").exists():
        try: sh("-m", "iot_ra.export", ck, "--no-header")
        except subprocess.CalledProcessError: print("export failed:", ck)
sh("scripts/collect_results.py", OUT, "--samples", 2000, "--csv", f"{OUT}/beta.csv")
sh("run_7_export_matlab.py")
print(f"\nDone: {OUT}/beta.csv  ->  runs/matlab/beta.mat")
