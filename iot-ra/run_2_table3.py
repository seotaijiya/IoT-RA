"""STEP 2 - Table III (SE vs N and NH).  Edit, right-click -> Run.
Full run: hours (teachers dominate).  Set QUICK=True first to see it work end to end.
Result: runs/table3/table3.csv   (use the *_hard_SE / *_hard_viol columns)"""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent

QUICK = False
N_LIST = [10, 20, 30]
HIDDEN = [8, 32, 128]
STRATEGIES = ["self", "teacher_student", "mutual"]
EXTRA = ["train.beta_teacher=1.0"]   # model A (soft).  For model B add "train.decision=straight_through"
OUT = None                           # e.g. "runs/table3_st" to keep model-B runs apart

args = ["scripts/sweep.py", "--table", "3", "--N", *N_LIST, "--hidden", *HIDDEN, "--strategies", *STRATEGIES]
if QUICK: args.append("--quick")
for s in EXTRA: args += ["--set", s]
if OUT: args += ["--out", OUT]
subprocess.check_call([sys.executable, *map(str, args)], cwd=ROOT)
