"""STEP 1 - how close are teacher/student to the TRUE optimum (exhaustive search)?
Edit the constants, right-click -> Run.  Writes runs/small_instance/small_instance_results.json
and prints a table:  method | SE_avg | % of optimum | violation % .

Cost of the exhaustive search per sample ~ (K * LEVELS)^N candidates:
  N=4,K=3,LEVELS=5  ->  50,625   (seconds per sample)
  N=5,K=3,LEVELS=5  ->  759,375  (minutes per sample; use SAMPLES ~ 100)
"""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent

N, K = 4, 3
LEVELS = 5            # power grid points in [0, P_M]
SAMPLES = 300         # test realisations
EPOCHS = 300          # training epochs for teacher/students on this small instance
SAMPLES_PER_EPOCH = 50000
SKIP_TRAIN = False    # True: reuse checkpoints already in runs/small_instance
BETA_TEACHER = 1.0    # mutual learning: teacher keeps optimising SE (None = symmetric, collapses to student level)
LAM = "[1.0,0.5,0.1]" # loss weights [SE, interference, entropy]; raise the last one (e.g. 0.5) to shrink the soft->hard gap

args = ["scripts/small_instance_benchmark.py", "--N", N, "--K", K, "--levels", LEVELS, "--samples", SAMPLES,
        "--set", f"train.epochs={EPOCHS}", "--set", f"train.samples_per_epoch={SAMPLES_PER_EPOCH}",
        "--set", f"train.lam={LAM}"]
if BETA_TEACHER is not None:
    args += ["--set", f"train.beta_teacher={BETA_TEACHER}"]
if SKIP_TRAIN:
    args.append("--skip-train")
subprocess.check_call([sys.executable, *map(str, args)], cwd=ROOT)
