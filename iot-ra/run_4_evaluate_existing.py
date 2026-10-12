"""STEP 4 (optional) - re-score models you already have, on one shared test set.
Put paths below; .pt (new format, see scripts/convert_legacy.py) and .tflite both work.
Prints hard/soft SE and violation statistics per model."""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent

MODELS = [
    "runs/N20_teacher/teacher.pt",
    "runs/N20_h32/student.pt",
    "runs/N20_h32/student_int8.tflite",
]
N, K = 20, 10
SAMPLES = 2000
GREEDY = True         # single-channel greedy heuristic (restricted class under model A)
INSTANCE_OPT = True   # per-instance gradient optimisation of the exact model-A objective (GPU: ~1-3 min for 2000 samples)

subprocess.check_call([sys.executable, "-m", "iot_ra.evaluate", *MODELS, "--set", f"N={N}", "--set", f"K={K}",
                       "--samples", str(SAMPLES), "--json", "runs/evaluate_existing.json",
                       *(["--greedy"] if GREEDY else []), *(["--instance-opt"] if INSTANCE_OPT else [])], cwd=ROOT)
