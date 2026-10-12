"""Convert an original .pth (state_dict only) into the new checkpoint format.

    python scripts/convert_legacy.py old/teacher_N20.pth runs/N20_teacher/teacher.pt --N 20 --role teacher
    python scripts/convert_legacy.py old/student_N20_h32.pth runs/N20_h32/student.pt --N 20 --role student --hidden 32
    # if the training log printed "Calculated Normalization Params: mean=-25.37 std=2.65":
    python scripts/convert_legacy.py ... --mean -25.37 --std 2.65

Whether the old network had BatchNorm is detected from the keys.  The power
activation cannot be read from the weights: Fig_7_size_NANO_PORTENTA students
used hard_sigmoid, teachers and the BN students (run_all.py) used sigmoid.
If `iot_ra.export` later fails its parity assert, flip --power-act.
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from iot_ra.config import load_config
from iot_ra.channel import generate_channels, norm_stats
from iot_ra.models import AllocNet, load_legacy_state_dict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old"); ap.add_argument("new")
    ap.add_argument("--N", type=int, required=True); ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--role", choices=["teacher", "student"], required=True)
    ap.add_argument("--hidden", type=int, default=None)
    ap.add_argument("--power-act", choices=["sigmoid", "hard_sigmoid"], default=None)
    ap.add_argument("--mean", type=float, default=None); ap.add_argument("--std", type=float, default=None)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()

    cfg = load_config(a.config, [f"N={a.N}", f"K={a.K}"])
    sd = load_legacy_state_dict(torch.load(a.old, map_location="cpu", weights_only=False))
    spec = dict(cfg[a.role])
    spec["num_hidden_layers"] = sum(1 for k in sd if k.startswith("fcs.") and k.endswith(".weight"))
    spec["hidden"] = a.hidden or sd["fcs.0.weight"].shape[0]
    spec["batchnorm"] = any(k.startswith("bns.") for k in sd)
    spec["dropout"] = 0.0
    spec["power_act"] = a.power_act or ("sigmoid" if (a.role == "teacher" or spec["batchnorm"]) else "hard_sigmoid")

    m = AllocNet(a.N, a.K, spec)
    m.load_state_dict(sd)                      # raises if the architecture guess is wrong
    if a.mean is None or a.std is None:
        mean, std = norm_stats(generate_channels(cfg, 20000, seed=1))
        print("normalisation re-estimated from 20k fresh samples (prefer the values from the training log)")
    else:
        mean, std = a.mean, a.std
    Path(a.new).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": m.state_dict(), "arch": spec, "N": a.N, "K": a.K,
                "norm": {"mean": float(mean), "std": float(std)}, "role": a.role, "cfg": cfg}, a.new)
    print(f"saved {a.new}\n  arch={spec}\n  norm mean={mean:.4f} std={std:.4f}  params={m.num_params():,}")


if __name__ == "__main__":
    main()
