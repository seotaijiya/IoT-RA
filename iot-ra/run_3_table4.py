"""STEP 3 - Table IV (SE vs transmit power, N = 20).  Edit, right-click -> Run.
Result: runs/table4/table4.csv"""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent

QUICK = False
P_DBM = [20, 30, 40]
HIDDEN = [8, 32, 128]
EXTRA = ["train.beta_teacher=1.0"]   # for model B add "train.decision=straight_through"
OUT = None                           # e.g. "runs/table4_st"

args = ["scripts/sweep.py", "--table", "4", "--P", *P_DBM, "--hidden", *HIDDEN]
if QUICK: args.append("--quick")
for s in EXTRA: args += ["--set", s]
if OUT: args += ["--out", OUT]
subprocess.check_call([sys.executable, *map(str, args)], cwd=ROOT)
