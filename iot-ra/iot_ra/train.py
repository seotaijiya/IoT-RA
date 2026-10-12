"""Train a teacher or a student.

    python -m iot_ra.train --set train.strategy=self --set train.model=teacher
    python -m iot_ra.train --set train.strategy=teacher_student --set train.teacher_ckpt=runs/.../teacher.pt
    python -m iot_ra.train --set train.strategy=mutual --set student.hidden=8

Writes  runs/<run_name>/{student.pt|teacher.pt, config.yaml, results.json, log.txt}.
A checkpoint holds the weights, the architecture spec, N, K and the input
normalisation (mean, std) -- everything export/evaluate/MCU need.
"""
from __future__ import annotations
import argparse, json, os, random, time
from pathlib import Path
import numpy as np
import torch

from .config import load_config, add_config_args, dump_config, run_name
from .channel import generate_channels, norm_stats, normalize
from .models import AllocNet, build_model
from .losses import unsupervised_loss, hybrid_loss
from .metrics import evaluate_outputs, fmt


# ---- utilities --------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_ckpt(path: Path, model: AllocNet, cfg: dict, mean: float, std: float, role: str) -> None:
    torch.save({"state_dict": model.state_dict(), "arch": model.spec, "N": cfg["N"], "K": cfg["K"],
                "norm": {"mean": mean, "std": std}, "role": role, "cfg": cfg}, path)


def load_ckpt(path: str | Path, device="cpu") -> tuple[AllocNet, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = AllocNet(ck["N"], ck["K"], ck["arch"])
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, ck


@torch.no_grad()
def predict(model: AllocNet, x: np.ndarray, device, bs: int = 4096):
    model.eval()
    probs, power = [], []
    for i in range(0, len(x), bs):
        xb = torch.from_numpy(x[i:i + bs]).to(device)
        p, q = model(xb)
        probs.append(p.cpu().numpy()); power.append(q.cpu().numpy())
    return np.concatenate(probs), np.concatenate(power)


def evaluate_model(model: AllocNet, H_val: np.ndarray, x_val: np.ndarray, cfg: dict, device) -> dict:
    probs, power = predict(model, x_val, device)
    return evaluate_outputs(H_val, probs, power, cfg)


class TrainData:
    """Holds the normalised training set on the device; H is recomputed from x in the loss."""
    def __init__(self, cfg, mean, std, device, seed):
        self.cfg, self.mean, self.std, self.device, self.seed = cfg, mean, std, device, seed
        self.epoch_seed = 0
        self.regen()

    def regen(self):
        S = int(self.cfg["train"]["samples_per_epoch"])
        H = generate_channels(self.cfg, S, seed=self.seed + 1000 + self.epoch_seed)
        self.epoch_seed += 1
        self.x = torch.from_numpy(normalize(H, self.mean, self.std)).to(self.device)
        del H

    def batches(self, bs: int):
        perm = torch.randperm(self.x.shape[0], device=self.device)
        for i in range(0, self.x.shape[0], bs):
            xb = self.x[perm[i:i + bs]]
            Hb = torch.exp(xb * self.std + self.mean)
            yield xb, Hb


def set_tau(cfg, ep):
    """Temperature schedule for decision=anneal/gumbel_anneal: geometric from tau_start to
    tau_end over the first anneal_frac of the epochs, then constant."""
    t = cfg["train"]
    if t.get("decision", "soft") not in ("anneal", "gumbel_anneal"):
        return
    E = int(t["epochs"]); frac = float(t.get("anneal_frac", 0.7))
    s0, s1 = float(t.get("tau_start", 1.0)), float(t.get("tau_end", 0.1))
    r = min(1.0, (ep - 1) / max(1.0, frac * E - 1))
    t["_tau"] = s0 * (s1 / s0) ** r


# ---- strategies ---------------------------------------------------------------
def train_self(model, data, cfg, log, val, device, out_dir, role):
    t = cfg["train"]
    opt = torch.optim.Adam(model.parameters(), lr=float(t["lr"]))
    for ep in range(1, int(t["epochs"]) + 1):
        set_tau(cfg, ep)
        if t["regen_every"] and ep > 1 and (ep - 1) % int(t["regen_every"]) == 0:
            data.regen()
        model.train(); tot = 0.0; nb = 0
        for xb, Hb in data.batches(int(t["batch_size"])):
            opt.zero_grad()
            probs, power = model(xb)
            loss = unsupervised_loss(probs, power, Hb, cfg)
            loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        _maybe_eval(ep, model, cfg, log, val, device, f"{role} loss={tot/nb:.4f}")
    return model


def train_teacher_student(student, teacher, data, cfg, log, val, device):
    t = cfg["train"]
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(student.parameters(), lr=float(t["lr"]))
    for ep in range(1, int(t["epochs"]) + 1):
        set_tau(cfg, ep)
        if t["regen_every"] and ep > 1 and (ep - 1) % int(t["regen_every"]) == 0:
            data.regen()
        student.train(); tot = 0.0; nb = 0
        for xb, Hb in data.batches(int(t["batch_size"])):
            opt.zero_grad()
            with torch.no_grad():
                pt, qt = teacher(xb)
            ps, qs = student(xb)
            loss = hybrid_loss(ps, qs, pt, qt, Hb, cfg)
            loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        _maybe_eval(ep, student, cfg, log, val, device, f"student loss={tot/nb:.4f}")
    return student


def train_mutual(student, teacher, data, cfg, log, val, device):
    t = cfg["train"]
    opt_s = torch.optim.Adam(student.parameters(), lr=float(t["lr"]))
    opt_t = torch.optim.Adam(teacher.parameters(), lr=float(t["lr"]))
    beta_t = t.get("beta_teacher")                 # None -> same beta as the student (symmetric, original code)
    log(f"mutual: beta_student={t['beta']}  beta_teacher={t['beta'] if beta_t is None else beta_t}")
    for ep in range(1, int(t["epochs"]) + 1):
        set_tau(cfg, ep)
        if t["regen_every"] and ep > 1 and (ep - 1) % int(t["regen_every"]) == 0:
            data.regen()
        student.train(); teacher.train(); ls = lt = 0.0; nb = 0
        for xb, Hb in data.batches(int(t["batch_size"])):
            opt_s.zero_grad(); opt_t.zero_grad()
            pt, qt = teacher(xb)
            ps, qs = student(xb)
            loss_s = hybrid_loss(ps, qs, pt.detach(), qt.detach(), Hb, cfg)
            loss_t = hybrid_loss(pt, qt, ps.detach(), qs.detach(), Hb, cfg, beta=beta_t)
            (loss_s + loss_t).backward()
            opt_s.step(); opt_t.step()
            ls += loss_s.item(); lt += loss_t.item(); nb += 1
        _maybe_eval(ep, student, cfg, log, val, device, f"student={ls/nb:.4f} teacher={lt/nb:.4f}",
                    extra_model=("teacher", teacher))
    return student, teacher


def _maybe_eval(ep, model, cfg, log, val, device, msg, extra_model=None):
    t = cfg["train"]
    if ep % int(t["eval_every"]) == 0 or ep == int(t["epochs"]) or ep == 1:
        H_val, x_val = val
        m = evaluate_model(model, H_val, x_val, cfg, device)
        line = (f"ep {ep:5d} | {msg} | hard: {fmt(m['hard'])} | proj SE={m['hard_proj']['se_avg']:.3f}"
                f" | soft SE={m['soft']['se_avg']:.3f}")
        if extra_model is not None:
            me = evaluate_model(extra_model[1], H_val, x_val, cfg, device)
            line += f" | {extra_model[0]} hard SE={me['hard']['se_avg']:.3f} viol={100*me['hard']['viol_rate']:.1f}%"
        log(line)
    else:
        log(f"ep {ep:5d} | {msg}", stdout=False)


# ---- main -------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--name", default=None, help="run directory name (default: derived from config)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    t = cfg["train"]
    set_seed(int(t["seed"]))
    device = pick_device()

    name = args.name or run_name(cfg)
    out_dir = Path(t["out_dir"]) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, out_dir / "config.yaml")
    logf = open(out_dir / "log.txt", "a")

    def log(s, stdout=True):
        logf.write(s + "\n"); logf.flush()
        if stdout:
            print(s, flush=True)

    log(f"== {name} on {device} ==")

    # data: one validation set with a fixed seed; normalisation from a training draw
    H_stats = generate_channels(cfg, min(int(t["samples_per_epoch"]), 20000), seed=int(t["seed"]) + 7)
    mean, std = norm_stats(H_stats); del H_stats
    H_val = generate_channels(cfg, int(t["val_samples"]), seed=int(t["seed"]) + 99)
    x_val = normalize(H_val, mean, std)
    data = TrainData(cfg, mean, std, device, int(t["seed"]))
    log(f"norm mean={mean:.4f} std={std:.4f}; train samples/epoch={data.x.shape[0]}, val={len(H_val)}")

    t0 = time.time()
    strategy = t["strategy"]
    init = t.get("init_ckpt")
    if strategy == "self":
        role = t["model"]
        model = build_model(cfg, role).to(device)
        if init:   # warm start (e.g. soft-trained model fine-tuned with decision=straight_through)
            ck0 = torch.load(init, map_location=device, weights_only=False)
            model.load_state_dict(ck0["state_dict"]); mean, std = ck0["norm"]["mean"], ck0["norm"]["std"]
            x_val = normalize(H_val, mean, std); data = TrainData(cfg, mean, std, device, int(t["seed"]))
            log(f"initialised {role} from {init}")
        log(f"{role}: {model.num_params():,} params")
        train_self(model, data, cfg, log, (H_val, x_val), device, out_dir, role)
        save_ckpt(out_dir / f"{role}.pt", model, cfg, mean, std, role)
        final = {role: evaluate_model(model, H_val, x_val, cfg, device)}

    elif strategy == "teacher_student":
        student = build_model(cfg, "student").to(device)
        if init:
            student.load_state_dict(torch.load(init, map_location=device, weights_only=False)["state_dict"])
            log(f"initialised student from {init}")
        if t.get("teacher_ckpt"):
            teacher, ck = load_ckpt(t["teacher_ckpt"], device)
            assert ck["N"] == cfg["N"] and ck["K"] == cfg["K"], "teacher N/K mismatch"
            # the teacher's normalisation must be used for both models
            mean, std = ck["norm"]["mean"], ck["norm"]["std"]
            x_val = normalize(H_val, mean, std); data = TrainData(cfg, mean, std, device, int(t["seed"]))
            log(f"loaded teacher {t['teacher_ckpt']} (norm mean={mean:.4f} std={std:.4f})")
        else:
            teacher = build_model(cfg, "teacher").to(device)
            log(f"teacher: {teacher.num_params():,} params -- training it first")
            train_self(teacher, data, cfg, log, (H_val, x_val), device, out_dir, "teacher")
            save_ckpt(out_dir / "teacher.pt", teacher, cfg, mean, std, "teacher")
        log(f"student: {student.num_params():,} params")
        train_teacher_student(student, teacher, data, cfg, log, (H_val, x_val), device)
        save_ckpt(out_dir / "student.pt", student, cfg, mean, std, "student")
        final = {"student": evaluate_model(student, H_val, x_val, cfg, device),
                 "teacher": evaluate_model(teacher, H_val, x_val, cfg, device)}

    elif strategy == "mutual":
        student = build_model(cfg, "student").to(device)
        teacher = build_model(cfg, "teacher").to(device)
        log(f"student: {student.num_params():,} params, teacher: {teacher.num_params():,} params")
        train_mutual(student, teacher, data, cfg, log, (H_val, x_val), device)
        save_ckpt(out_dir / "student.pt", student, cfg, mean, std, "student")
        save_ckpt(out_dir / "teacher.pt", teacher, cfg, mean, std, "teacher")
        final = {"student": evaluate_model(student, H_val, x_val, cfg, device),
                 "teacher": evaluate_model(teacher, H_val, x_val, cfg, device)}
    else:
        raise ValueError(f"unknown strategy {strategy}")

    final["train_time_s"] = time.time() - t0
    final["norm"] = {"mean": mean, "std": std}
    with open(out_dir / "results.json", "w") as f:
        json.dump(final, f, indent=1)
    for k, v in final.items():
        if isinstance(v, dict) and "hard" in v:
            log(f"FINAL {k:8s} soft: {fmt(v['soft'])} | soft+proj SE={v['soft_proj']['se_avg']:.3f}")
            log(f"FINAL {k:8s} hard: {fmt(v['hard'])} | hard+proj SE={v['hard_proj']['se_avg']:.3f}")
    log(f"done in {final['train_time_s']/60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()
