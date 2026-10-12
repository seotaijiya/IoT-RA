"""STEP 0 - sanity check.  Right-click -> Run in PyCharm.
Runs the unit tests and a 2-minute toy pipeline (train -> export -> evaluate)."""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
def sh(*a): print("\n$", " ".join(map(str, a)), flush=True); subprocess.check_call([sys.executable, *map(str, a)], cwd=ROOT)

sh("tests/test_consistency.py")   # same checks as pytest, no extra dependency
sh("scripts/sweep.py", "--table", "3", "--quick", "--N", "10", "--hidden", "8", "--out", "runs/quick", "--eval-samples", "200")
print("\nOK - open runs/quick/table3.csv")
