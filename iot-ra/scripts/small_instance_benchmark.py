"""How close are the teacher / student to the TRUE optimum on small instances?

Trains (or loads) a teacher and a student for a small N, K, then compares them
on one test set against the exhaustive-search optimum on a power grid,
a greedy heuristic and random allocation.  All with the hard decision rule and
the same metrics.  Example (about 15 min on a laptop CPU):

    python scripts/small_instance_benchmark.py --N 4 --K 3 --levels 5 --samples 300 \
           --set train.epochs=200 --set train.samples_per_epoch=20000

Note: the grid optimum is a lower bound on the continuous-power optimum;
`--levels 9` tightens it (cost ~ levels^N).
"""
import argparse, json, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from iot_ra.config import load_config, add_config_args
from iot_ra.channel import generate_channels, normalize
from iot_ra.metrics import evaluate_outputs, fmt
from iot_ra import baselines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--N", type=int, default=4); ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--levels", type=int, default=5); ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--seed", type=int, default=3030)
    ap.add_argument("--out", default="runs/small_instance")
    ap.add_argument("--skip-train", action="store_true", help="reuse checkpoints already in --out")
    a = ap.parse_args()
    import torch
    from iot_ra.train import load_ckpt, predict

    base = [f"N={a.N}", f"K={a.K}", f"train.out_dir={a.out}"] + a.set
    cfg = load_config(a.config, base)
    out = Path(a.out)
    if not a.skip_train:
        py = [sys.executable, "-m", "iot_ra.train", *(["--config", a.config] if a.config else [])]
        sets = sum([["--set", s] for s in base], [])
        subprocess.check_call(py + sets + ["--set", "train.strategy=self", "--set", "train.model=teacher", "--name", "teacher"])
        subprocess.check_call(py + sets + ["--set", "train.strategy=teacher_student",
                                           "--set", f"train.teacher_ckpt={out}/teacher/teacher.pt", "--name", "ts"])
        subprocess.check_call(py + sets + ["--set", "train.strategy=mutual", "--name", "mutual"])
        subprocess.check_call(py + sets + ["--set", "train.strategy=self", "--set", "train.model=student", "--name", "self"])

    H = generate_channels(cfg, a.samples, seed=a.seed)
    res = {}
    t0 = time.time(); res["exhaustive_grid"] = baselines.exhaustive(H, cfg, levels=a.levels); t_opt = time.time() - t0
    res["greedy"] = baselines.greedy(H, cfg, levels=11)
    res["random"] = baselines.random_single(H, cfg)
    res["max_power_random_channel"] = baselines.max_power_random_chan(H, cfg)
    for name, ck in (("teacher", out / "teacher/teacher.pt"), ("student_self", out / "self/student.pt"),
                     ("student_ts", out / "ts/student.pt"), ("student_mutual", out / "mutual/student.pt"),
                     ("teacher_mutual", out / "mutual/teacher.pt")):
        if ck.exists():
            m, c = load_ckpt(ck, "cpu")
            x = normalize(H, c["norm"]["mean"], c["norm"]["std"])
            mm = evaluate_outputs(H, *predict(m, x, torch.device("cpu")), cfg)
            res[name] = mm["hard"]; res[name + "+proj"] = mm["hard_proj"]

    opt = res["exhaustive_grid"]["se_avg"]
    print(f"\nN={a.N} K={a.K} levels={a.levels} samples={a.samples}  (exhaustive took {t_opt:.1f}s)")
    print(f"{'method':26s} {'SE_avg':>7s} {'%opt':>6s} {'viol%':>6s} {'SE_masked':>9s}")
    for k, m in res.items():
        print(f"{k:26s} {m['se_avg']:7.3f} {100*m['se_avg']/opt:6.1f} {100*m['viol_rate']:6.1f} {m['se_avg_masked']:9.3f}")
    with open(out / "small_instance_results.json", "w") as f:
        json.dump({"cfg": cfg, "levels": a.levels, "samples": a.samples, "results": res}, f, indent=1)


if __name__ == "__main__":
    main()
