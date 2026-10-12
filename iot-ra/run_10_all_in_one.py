"""STEP 10 - everything on ONE machine (the one with TensorFlow + GPU), resumable.
Right-click -> Run.  Leave it overnight (Table III ~5 h on an RTX 4090, Table IV ~5 h if not done yet).

 1. Table III: train teacher + 9 students for N in N_LIST            (skips runs that already exist)
 2. Table IV : train teacher + 9 students for P in P_LIST, N = 20     (skips runs that already exist)
 3. export every model to TFLite FP32/INT8 (skips existing .tflite), collect CSVs on the shared test set
 4. non-learning references at N = 20 (uniform / greedy / per-instance optimum)
 5. MATLAB export  -> runs/matlab/*.mat
 6. prints Table III and Table IV in final form (FP32 / INT8 / teacher)

Set FORCE_RETRAIN = True to ignore existing checkpoints (fresh run of everything).
"""
import subprocess, sys, csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent

N_LIST, P_LIST, HIDDEN = [10, 20, 30], [20, 30, 40], [8, 32, 128]
EXTRA = ["train.beta_teacher=1.0"]      # the recipe used for all reported runs
FORCE_RETRAIN = False
EVAL_SAMPLES, BASELINE_SAMPLES = 2000, 1000
DO_TABLE4 = True                         # set False if runs/table4/table4.csv is already complete

def sh(*a):
    print("\n$", " ".join(map(str, a)), flush=True); subprocess.check_call([sys.executable, *map(str, a)], cwd=ROOT)

skip = [] if FORCE_RETRAIN else ["--skip-existing"]
extra = sum([["--set", e] for e in EXTRA], [])
sh("scripts/sweep.py", "--table", "3", "--N", *N_LIST, "--hidden", *HIDDEN, "--eval-samples", EVAL_SAMPLES, *skip, *extra)
if DO_TABLE4:
    sh("scripts/sweep.py", "--table", "4", "--P", *P_LIST, "--hidden", *HIDDEN, "--eval-samples", EVAL_SAMPLES, *skip, *extra)

models = [m for m in ["runs/table3/N20_teacher/teacher.pt", "runs/table3/N20_h8_ts/student.pt", "runs/table3/N20_h32_ts/student.pt",
                      "runs/table3/N20_h128_ts/student.pt", "runs/table3/N20_h128_ts/student_int8.tflite"] if (ROOT / m).exists()]
sh("-m", "iot_ra.evaluate", *models, "--set", "N=20", "--samples", BASELINE_SAMPLES, "--greedy", "--instance-opt", "--json", "runs/baselines_N20.json")
sh("run_7_export_matlab.py")

# ---- final tables ---------------------------------------------------------------
def table(path, xkey, label):
    rows = list(csv.DictReader(open(ROOT / path)))
    f = lambda v: f"{float(v):.3f}" if v not in ("", None) else "  -- "
    xs = sorted({float(r[xkey]) for r in rows}); strats = ["self", "teacher_student", "mutual"]
    print(f"\n=== {label}:  FP32 / INT8  (soft = deployed rule) ===")
    print(f"{xkey:>6s} {'NH':>4s} | {'self':^15s} | {'teacher-student':^15s} | {'mutual':^15s} | teacher FP32/INT8")
    for x in xs:
        t = next((r for r in rows if r["role"] == "teacher" and r["strategy"] == "self" and float(r[xkey]) == x), None)
        for h in HIDDEN:
            cells = []
            for s in strats:
                r = next((r for r in rows if r["role"] == "student" and r["strategy"] == s and float(r[xkey]) == x and int(float(r["hidden"])) == h), None)
                cells.append(f"{f(r['fp32_torch_soft_SE'])} / {f(r.get('int8_soft_SE'))}" if r else "      --       ")
            tt = f"{f(t['fp32_torch_soft_SE'])} / {f(t.get('int8_soft_SE'))}" if (t and h == HIDDEN[0]) else ""
            print(f"{x:6.0f} {h:4d} | {' | '.join(cells)} | {tt}")

table("runs/table3/table3.csv", "N", "Table III (N, K=10, 30 dBm)")
if (ROOT / "runs/table4/table4.csv").exists(): table("runs/table4/table4.csv", "P_dBm", "Table IV (P_M, N=20)")
b = json.load(open(ROOT / "runs/baselines_N20.json"))
print("\n=== N=20 references (SE, violation) ===")
for k, m in b["baselines"].items(): print(f"  {k:28s} {m['se_avg']:.3f}  viol={100*m['viol_rate']:.1f}%")
for k, m in b["results"].items():  print(f"  {Path(k).parent.name + ('/INT8' if k.endswith('int8.tflite') else ''):28s} {m['soft']['se_avg']:.3f}  (+proj {m['soft_proj']['se_avg']:.3f})")
print("\nAll done. MATLAB files: runs/matlab/")
