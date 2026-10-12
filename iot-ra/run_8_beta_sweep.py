"""STEP 8 - Fig. 5 / Fig. 6: SE versus beta (unsupervised weight in the hybrid loss), N = 20.
Teacher-student reuses runs/table3/N20_teacher/teacher.pt (students only, minutes each).
Mutual learning trains a teacher per beta -> restricted to MUTUAL_HIDDEN by default.
Results: runs/beta/beta.csv  (then run_7_export_matlab.py -> runs/matlab/beta.mat)
"""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent

BETAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
TS_HIDDEN = [8, 32, 128]
MUTUAL_HIDDEN = [32]          # [] to skip mutual; [8, 32, 128] for the full figure (~17 min per run)
OUT = "runs/beta"

def sh(*a):
    print("\n$", " ".join(map(str, a)), flush=True); subprocess.check_call([sys.executable, *map(str, a)], cwd=ROOT)

for b in BETAS:
    for h in TS_HIDDEN:
        sh("-m", "iot_ra.train", "--set", "N=20", "--set", f"student.hidden={h}", "--set", "train.strategy=teacher_student",
           "--set", "train.teacher_ckpt=runs/table3/N20_teacher/teacher.pt", "--set", f"train.beta={b}",
           "--set", f"train.out_dir={OUT}", "--name", f"ts_h{h}_beta{b:g}")
    for h in MUTUAL_HIDDEN:
        sh("-m", "iot_ra.train", "--set", "N=20", "--set", f"student.hidden={h}", "--set", "train.strategy=mutual",
           "--set", f"train.beta={b}", "--set", "train.beta_teacher=1.0", "--set", f"train.out_dir={OUT}", "--name", f"mutual_h{h}_beta{b:g}")
for ck in sorted((ROOT / OUT).glob("*/student.pt")):
    try: sh("-m", "iot_ra.export", ck, "--no-header")
    except subprocess.CalledProcessError: print("export failed:", ck)
sh("scripts/collect_results.py", OUT, "--samples", 2000, "--csv", f"{OUT}/beta.csv")
print(f"\nDone: {OUT}/beta.csv")
