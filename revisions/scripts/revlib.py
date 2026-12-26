"""Small helpers shared by the revision entry points (run_10_* ... run_20_*)."""
import csv, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


def sh(*a):
    """Run `python <args>` from the repository root, echoing the command."""
    print("\n$", " ".join(map(str, a)), flush=True)
    subprocess.check_call([sys.executable, *map(str, a)], cwd=ROOT)


def completed_run(name, out, sets):
    """Never silently resume a run with a different configuration or missing checkpoint."""
    import json
    import yaml
    from iot_ra.config import load_config
    folder = ROOT / out / name
    expected = load_config(None, list(sets))
    cfg_file, results = folder / "config.yaml", folder / "results.json"
    if cfg_file.exists():
        actual = yaml.safe_load(cfg_file.read_text())
        if actual != expected:
            raise RuntimeError(f"Configuration mismatch: {folder}. Use a new output folder; do not mix experiments.")
    if not results.exists():
        return False
    if not cfg_file.exists():
        raise RuntimeError(f"Missing config for completed run: {folder}")
    result = json.loads(results.read_text())
    t = expected["train"]
    roles = ["student", "teacher"] if t["strategy"] == "mutual" else ["student"] if t["strategy"] == "teacher_student" else [t["model"]]
    if not all((folder / f"{r}.pt").is_file() and r in result for r in roles):
        raise RuntimeError(f"Missing checkpoint/results in {folder}. Use a fresh directory or restore the run.")
    return True


def train(name, out, *sets, resume=True):
    """python -m iot_ra.train; resume only identical completed configurations."""
    if resume and completed_run(name, out, [f"train.out_dir={out}", *sets]):
        print(f"[resume] {out}/{name} already finished -> skipped", flush=True)
        return
    args = ["-m", "iot_ra.train", "--name", name, "--set", f"train.out_dir={out}"]
    for s in sets:
        args += ["--set", s]
    sh(*args)


def existing(paths):
    """Sub-list of paths (relative to the repository root) that exist; warns about the rest."""
    ok = []
    for p in paths:
        if (ROOT / p).exists():
            ok.append(str(p))
        else:
            print(f"[skip] {p} not found")
    return ok


def base_cfg(*overrides):
    from iot_ra.config import load_config
    return load_config(None, list(overrides))


def write_csv(rows, path, first=()):
    path = ROOT / path; path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(first) + [k for k in dict.fromkeys(k for r in rows for k in r) if k not in first]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: (float(f"{v:.7g}") if isinstance(v, float) else v) for k, v in r.items()})        # significant digits, not decimals
    print(f"{len(rows)} rows -> {path.relative_to(ROOT)}")


def show(rows, cols, title=None, fmt=None):
    """Plain-text table on stdout.  cols: list of column keys; fmt: {key: format spec}."""
    fmt = fmt or {}
    if title:
        print(f"\n{title}")
    def cell(r, c):
        v = r.get(c)
        if v is None or v == "":
            return "-"
        if isinstance(v, float):
            return format(v, fmt.get(c, ".3f"))
        return str(v)
    table = [[cell(r, c) for c in cols] for r in rows]
    width = [max(len(c), *(len(t[i]) for t in table)) if table else len(c) for i, c in enumerate(cols)]
    print("  ".join(c.ljust(w) for c, w in zip(cols, width)))
    for t in table:
        print("  ".join(x.ljust(w) for x, w in zip(t, width)))
