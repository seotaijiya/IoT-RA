"""Table III / IV sweeps in pure Python (no bash; works from PyCharm on any OS).

    python scripts/sweep.py --table 3                 # N in {10,20,30} x NH in {8,32,128}
    python scripts/sweep.py --table 4                 # P_M in {20,30,40} dBm, N = 20
    python scripts/sweep.py --table 3 --quick         # tiny models / 3 epochs: plumbing check
    python scripts/sweep.py --table 3 --N 10 --hidden 8 32   # subset
    python scripts/sweep.py --table 3 --skip-train    # only export + collect existing runs

One teacher per setting is trained first and reused by teacher-student;
mutual learning trains its own teacher.  Every run lands in runs/table<k>/<name>/
and the sweep ends with runs/table<k>/table<k>.csv.
"""
import argparse, subprocess, sys, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = [sys.executable, "-m"]


SKIP_EXISTING = False

def run(mod, *args):
    if SKIP_EXISTING and mod == "iot_ra.train":
        a = list(map(str, args)); out = next((x.split("=", 1)[1] for x in a if x.startswith("train.out_dir=")), "runs")
        name = a[a.index("--name") + 1]; role = "teacher" if "train.model=teacher" in a else "student"
        if (ROOT / out / name / f"{role}.pt").exists():
            print(f"\n$ (skip, exists) {name}", flush=True); return
    cmd = PY + [mod, *map(str, args)]
    print("\n$ " + " ".join(cmd[2:]), flush=True)
    subprocess.check_call(cmd, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", type=int, choices=[3, 4], required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--N", type=int, nargs="*", default=None)
    ap.add_argument("--P", type=int, nargs="*", default=None, help="dBm values for table 4")
    ap.add_argument("--hidden", type=int, nargs="*", default=None)
    ap.add_argument("--strategies", nargs="*", default=["self", "teacher_student", "mutual"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-existing", action="store_true", help="do not retrain a run whose checkpoint already exists (resume)")
    ap.add_argument("--eval-samples", type=int, default=2000)
    ap.add_argument("--set", action="append", default=[], help="extra config overrides passed to every run")
    a = ap.parse_args()
    global SKIP_EXISTING; SKIP_EXISTING = a.skip_existing

    out = Path(a.out or f"runs/table{a.table}")
    common = ["--set", f"train.out_dir={out}"]
    for s in a.set:
        common += ["--set", s]
    if a.quick:
        common += ["--set", "train.epochs=3", "--set", "train.samples_per_epoch=2000", "--set", "train.val_samples=200",
                   "--set", "train.eval_every=1", "--set", "teacher.hidden=64", "--set", "teacher.num_hidden_layers=3"]
    hiddens = a.hidden or [8, 32, 128]

    if a.table == 3:
        settings = [(f"N{N}", ["--set", f"N={N}"]) for N in (a.N or [10, 20, 30])]
    else:
        settings = []
        for P in (a.P or [20, 30, 40]):
            mw = 10 ** ((P - 30) / 10)
            settings.append((f"P{P}", ["--set", "N=20", "--set", f"tx_max_mw={mw}", "--set", f"cue_power_mw={mw}"]))

    if not a.skip_train:
        for tag, sets in settings:
            teacher_dir = out / f"{tag}_teacher"
            if "teacher_student" in a.strategies or True:
                run("iot_ra.train", *common, *sets, "--set", "train.strategy=self", "--set", "train.model=teacher",
                    "--name", f"{tag}_teacher")
            for NH in hiddens:
                base = [*common, *sets, "--set", f"student.hidden={NH}"]
                if "self" in a.strategies:
                    run("iot_ra.train", *base, "--set", "train.strategy=self", "--set", "train.model=student",
                        "--name", f"{tag}_h{NH}_self")
                if "teacher_student" in a.strategies:
                    run("iot_ra.train", *base, "--set", "train.strategy=teacher_student",
                        "--set", f"train.teacher_ckpt={teacher_dir / 'teacher.pt'}", "--name", f"{tag}_h{NH}_ts")
                if "mutual" in a.strategies:
                    run("iot_ra.train", *base, "--set", "train.strategy=mutual", "--name", f"{tag}_h{NH}_mutual")

    for ck in sorted(list(out.glob("*/student.pt")) + list(out.glob("*/teacher.pt"))):
        if a.skip_existing and ck.with_name(ck.stem + "_int8.tflite").exists():
            continue
        try:
            run("iot_ra.export", ck, "--no-header")
        except subprocess.CalledProcessError as e:
            print(f"export failed for {ck}: {e}")

    subprocess.check_call([sys.executable, "scripts/collect_results.py", str(out), "--samples", str(a.eval_samples),
                           "--csv", str(out / f"table{a.table}.csv")], cwd=ROOT)
    print(f"\nTable {a.table} -> {out / f'table{a.table}.csv'}")


if __name__ == "__main__":
    main()
