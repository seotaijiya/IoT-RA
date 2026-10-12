"""STEP 11 - switch the teacher-student students to beta_TS = 0.1 (the optimum found in run_8), everything else unchanged.
Right-click -> Run on the TF + GPU machine (~2 h: 15 students x 7 min; the three N=20 / 30 dBm students are copied
from runs/beta/ts_h*_beta0.1, which are the identical runs).

 1. moves the old beta=0.01 T-S runs to runs/table{3,4}/_beta0.01/   (kept, not deleted; ignored by collect)
 2. trains N{10,30}_h*_ts and P{20,40}_h*_ts with train.beta=0.1 reusing the existing teachers
 3. copies runs/beta/ts_h*_beta0.1 -> N20_h*_ts and P30_h*_ts
 4. exports + re-collects both tables, re-runs the N=20 references, prints the final tables
Resumable: a T-S run that already exists in the target folder is not retrained.
"""
import subprocess, sys, shutil, csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent
BETA = 0.1
HIDDEN = [8, 32, 128]
N_LIST, P_LIST = [10, 20, 30], [20, 30, 40]
EVAL_SAMPLES, BASELINE_SAMPLES = 2000, 1000

def sh(*a):
    print("\n$", " ".join(map(str, a)), flush=True); subprocess.check_call([sys.executable, *map(str, a)], cwd=ROOT)

def is_done(d): return (d / "student.pt").exists()

def retire_old(d, out):
    """Move an old beta=0.01 run out of the way unless it is already the new one."""
    if not d.exists(): return
    cfg = (d / "config.yaml").read_text() if (d / "config.yaml").exists() else ""
    if f"beta: {BETA}" in cfg: return                       # already the new run
    old = out / "_beta0.01"; old.mkdir(exist_ok=True)
    tgt = old / d.name
    if tgt.exists(): shutil.rmtree(tgt)
    shutil.move(str(d), str(tgt)); print(f"moved {d.name} -> {tgt.relative_to(ROOT)}")

def ensure(out, tag, sets, h, beta_src=None):
    d = out / f"{tag}_h{h}_ts"
    retire_old(d, out)
    if is_done(d):
        print(f"(exists) {d.relative_to(ROOT)}"); return
    if beta_src is not None and is_done(beta_src):
        shutil.copytree(beta_src, d); print(f"copied {beta_src.relative_to(ROOT)} -> {d.relative_to(ROOT)}"); return
    sh("-m", "iot_ra.train", *sets, "--set", f"student.hidden={h}", "--set", "train.strategy=teacher_student",
       "--set", f"train.teacher_ckpt={out / f'{tag}_teacher' / 'teacher.pt'}", "--set", f"train.beta={BETA}",
       "--set", "train.beta_teacher=1.0", "--set", f"train.out_dir={out}", "--name", f"{tag}_h{h}_ts")

# ---- Table III
out3 = ROOT / "runs/table3"
for N in N_LIST:
    for h in HIDDEN:
        src = ROOT / f"runs/beta/ts_h{h}_beta{BETA:g}" if N == 20 else None
        ensure(out3, f"N{N}", ["--set", f"N={N}"], h, src)
# ---- Table IV
out4 = ROOT / "runs/table4"
for P in P_LIST:
    mw = 10 ** ((P - 30) / 10)
    for h in HIDDEN:
        src = ROOT / f"runs/beta/ts_h{h}_beta{BETA:g}" if P == 30 else None
        ensure(out4, f"P{P}", ["--set", "N=20", "--set", f"tx_max_mw={mw}", "--set", f"cue_power_mw={mw}"], h, src)

# ---- export (only missing .tflite) + collect
for tab in (3, 4):
    sh("scripts/sweep.py", "--table", tab, "--skip-train", "--skip-existing", "--eval-samples", EVAL_SAMPLES)
# ---- N=20 references with the new students
models = [m for m in ["runs/table3/N20_teacher/teacher.pt", "runs/table3/N20_h8_ts/student.pt", "runs/table3/N20_h32_ts/student.pt",
                      "runs/table3/N20_h128_ts/student.pt", "runs/table3/N20_h128_ts/student_int8.tflite"] if (ROOT / m).exists()]
sh("-m", "iot_ra.evaluate", *models, "--set", "N=20", "--samples", BASELINE_SAMPLES, "--greedy", "--instance-opt", "--json", "runs/baselines_N20.json")
sh("run_7_export_matlab.py")

# ---- final tables (post-projection, FP32 / INT8)
def table(path, xkey, label):
    rows = list(csv.DictReader(open(ROOT / path)))
    f = lambda v: f"{float(v):.3f}" if v not in ("", None) else "  -- "
    xs = sorted({float(r[xkey]) for r in rows}); strats = ["self", "teacher_student", "mutual"]
    print(f"\n=== {label}: post-projection FP32 / INT8 ===")
    for x in xs:
        t = next((r for r in rows if r["role"] == "teacher" and r["strategy"] == "self" and float(r[xkey]) == x), None)
        for h in HIDDEN:
            cells = []
            for s in strats:
                r = next((r for r in rows if r["role"] == "student" and r["strategy"] == s and float(r[xkey]) == x and int(float(r["hidden"])) == h), None)
                cells.append(f"{f(r['fp32_torch_softproj_SE'])} / {f(r.get('int8_softproj_SE'))}" if r else "      --       ")
            tt = f"{f(t['fp32_torch_softproj_SE'])} / {f(t.get('int8_softproj_SE'))}" if (t and h == HIDDEN[0]) else ""
            print(f"{x:6.0f} {h:4d} | {' | '.join(cells)} | {tt}")
table("runs/table3/table3.csv", "N", "Table III (N)")
table("runs/table4/table4.csv", "P_dBm", "Table IV (P_M)")
b = json.load(open(ROOT / "runs/baselines_N20.json"))
print("\n=== N=20 references ===")
for k, m in b["baselines"].items(): print(f"  {k:28s} {m['se_avg']:.3f}")
for k, m in b["results"].items():  print(f"  {Path(k).parent.name + ('/INT8' if k.endswith('int8.tflite') else ''):28s} {m['soft_proj']['se_avg']:.3f}")
print("\nDone.")
