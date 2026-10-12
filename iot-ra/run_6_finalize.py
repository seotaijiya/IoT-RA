"""STEP 6 - everything that is still missing for the model-A tables (no training).
Right-click -> Run.  Needs runs/table3 and runs/table4 from steps 2-3.

  a) exports the Table-III students/teachers to TFLite (INT8 columns)      -> runs/table3/*/*.tflite
  b) re-collects both tables with the soft / soft+proj / INT8 columns      -> runs/table{3,4}/table{3,4}.csv
  c) non-learning references at N = 20 on the same test set:
     uniform split, greedy (single channel), per-instance optimisation     -> runs/baselines_N20.json
Afterwards run run_7_export_matlab.py.
"""
import subprocess, sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent

EVAL_SAMPLES = 2000          # shared test set size for the CSVs
BASELINE_SAMPLES = 1000      # instance_opt is the slow part (GPU: ~2-5 min for 1000 samples at N=20)
OPT_STEPS, OPT_RESTARTS = 400, 4
MODELS_N20 = ["runs/table3/N20_teacher/teacher.pt",
              "runs/table3/N20_h8_ts/student.pt", "runs/table3/N20_h32_ts/student.pt", "runs/table3/N20_h128_ts/student.pt",
              "runs/table3/N20_h128_ts/student_int8.tflite"]

def sh(*a):
    print("\n$", " ".join(map(str, a)), flush=True); subprocess.check_call([sys.executable, *map(str, a)], cwd=ROOT)

try:
    import tensorflow  # noqa: F401
    HAVE_TF = True
except Exception:
    HAVE_TF = False
    print("TensorFlow not importable in this interpreter -> INT8 columns will stay empty; run the export step on the machine that has TF.")

for tab in (3, 4):
    if not (ROOT / f"runs/table{tab}").exists():
        print(f"runs/table{tab} not found here -> skipped"); continue
    if HAVE_TF:
        sh("scripts/sweep.py", "--table", tab, "--skip-train", "--eval-samples", EVAL_SAMPLES)     # export + collect
    else:
        sh("scripts/collect_results.py", f"runs/table{tab}", "--samples", EVAL_SAMPLES, "--csv", f"runs/table{tab}/table{tab}.csv")
models = [m for m in MODELS_N20 if (ROOT / m).exists()]
if models:
    sh("-m", "iot_ra.evaluate", *models, "--set", "N=20", "--samples", BASELINE_SAMPLES, "--greedy", "--instance-opt",
       "--opt-steps", OPT_STEPS, "--opt-restarts", OPT_RESTARTS, "--json", "runs/baselines_N20.json")
else:
    print("no N=20 models found under runs/table3 -> baseline step skipped")
print("\nDone. Next: run_7_export_matlab.py")
