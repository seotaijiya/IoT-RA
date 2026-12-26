"""Train a teacher or a student.

    python -m iot_ra.train --set train.strategy=self --set train.model=teacher
    python -m iot_ra.train --set train.strategy=teacher_student --set train.teacher_ckpt=runs/.../teacher.pt
    python -m iot_ra.train --set train.strategy=mutual --set student.hidden=8
    python -m iot_ra.train --set train.strategy=opt_distill --set train.beta=0.1     # WMMSE-guided (revision)

Writes  runs/<run_name>/{student.pt|teacher.pt, config.yaml, results.json, log.txt}.
A checkpoint holds the weights, the architecture spec, N, K and the input
normalisation (mean, std) -- everything export/evaluate/MCU need.
"""
from __future__ import annotations
import argparse, hashlib, json, os, random, time
from pathlib import Path
import numpy as np
import torch

from .config import load_config, add_config_args, dump_config, run_name
from .channel import generate_channels, norm_stats, normalize, sample_activity, apply_activity, GAIN_OFF
from .models import AllocNet, build_model
from .losses import unsupervised_loss, hybrid_loss, label_hybrid_loss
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


def independent_seed(seed, stream, index=0):
    """Reproducible disjoint seed namespaces for new runs."""
    return int(np.random.SeedSequence([int(seed), int(stream), int(index)]).generate_state(1, dtype=np.uint64)[0])


class TrainData:
    """Holds the normalised training set on the device; H is recomputed from x in the loss.

    Revision options (both off by default; the default batches are unchanged):
      train.active_range: [lo, hi]   every sample gets a random subset of active pairs
                                     (share uniform in [lo, hi]); gains of inactive pairs
                                     are switched off in H and set to train.input_floor in x
      batches(..., with_idx=True)    also yields the sample indices (label lookup)"""
    def __init__(self, cfg, mean, std, device, seed):
        self.cfg, self.mean, self.std, self.device, self.seed = cfg, mean, std, device, seed
        self.epoch_seed = 0
        self.act_range = cfg["train"].get("active_range")
        self.floor = float(cfg["train"].get("input_floor", -4.0))
        self.regen()

    def regen(self):
        S = int(self.cfg["train"]["samples_per_epoch"])
        if self.cfg["train"].get("independent_data_seeds", False):
            self.data_seed = independent_seed(self.seed, 1000, self.epoch_seed)
        else:
            self.data_seed = self.seed + 1000 + self.epoch_seed
        self.epoch_seed += 1
        t = self.cfg["train"]
        if t.get("torch_data", False) and not self.cfg.get("shadow_std_db") and self.cfg.get("rician_k_db") is None:
            # revision option: generate the training set on the training device (statistically the
            # same channel model, different random stream) -- regeneration then costs seconds
            # instead of the ~20-40 s per 100,000 realisations of the numpy generator
            from .channel import generate_normalized_torch
            self.x = generate_normalized_torch(self.cfg, S, self.data_seed, self.mean, self.std, self.device)
            return
        H = generate_channels(self.cfg, S, seed=self.data_seed)
        self.x = torch.from_numpy(normalize(H, self.mean, self.std)).to(self.device)
        del H

    def _mask(self, xb, Hb):
        B, N = xb.shape[0], int(self.cfg["N"]); lo, hi = map(float, self.act_range)
        q = lo + (hi - lo) * torch.rand((B, 1), device=xb.device)
        act = torch.rand((B, N), device=xb.device) < q
        act[torch.arange(B, device=xb.device), torch.randint(0, N, (B,), device=xb.device)] = True
        off = torch.zeros((B, N + 1), dtype=torch.bool, device=xb.device); off[:, :N] = ~act
        m = off[:, None, :, None] | off[:, None, None, :]
        Hb = torch.where(m, torch.full_like(Hb, GAIN_OFF), Hb)
        xb = torch.where(m, torch.full_like(xb, self.floor), torch.clamp(xb, min=self.floor))
        return xb, Hb

    def batches(self, bs: int, with_idx: bool = False):
        perm = torch.randperm(self.x.shape[0], device=self.device)
        for i in range(0, self.x.shape[0], bs):
            idx = perm[i:i + bs]
            xb = self.x[idx]
            Hb = torch.exp(xb * self.std + self.mean)
            if self.act_range is not None:
                xb, Hb = self._mask(xb, Hb)
            yield (idx, xb, Hb) if with_idx else (xb, Hb)


# ---- optimiser labels (revision: WMMSE as the "teacher") ----------------------------
_SYSTEM_KEYS = ("N", "K", "area_m", "d2d_max_dist_m", "min_dist_m", "pl_slope_db", "pl_const_db", "tx_max_mw",
                "cue_power_mw", "noise_mw", "I_thr_mw", "shadow_std_db", "rician_k_db")


def wmmse_labels(cfg: dict, data_seed: int, log) -> np.ndarray:
    """WMMSE allocation Pm[S,N,K] for the training set generated with `data_seed`.
    Cached on disk (train.label_cache) and shared by every run with the same system
    parameters, so the teacher and all students of one setting pay for it once."""
    from . import baselines
    t = cfg["train"]; S = int(t["samples_per_epoch"])
    opt = {"restarts": int(t.get("label_restarts", 1)), "iters": int(t.get("label_iters", 100))}
    key = json.dumps({**{k: cfg.get(k) for k in _SYSTEM_KEYS}, "S": S, "seed": data_seed, **opt}, sort_keys=True)
    cache = Path(t.get("label_cache", "runs/_labels")) / f"wmmse_{hashlib.sha1(key.encode()).hexdigest()[:12]}.npz"
    if cache.exists():
        d = np.load(cache); log(f"WMMSE labels: loaded {cache} (label SE={float(d['se_avg']):.4f})")
        return d["Pm"]
    t0 = time.time()
    H = generate_channels(cfg, S, seed=data_seed)
    m, Pm = baselines.wmmse(H, cfg, return_alloc=True, **opt)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, Pm=Pm.astype(np.float32), se_avg=m["se_avg"], key=key)
    log(f"WMMSE labels: {S} realisations in {time.time()-t0:.0f}s, label SE={m['se_avg']:.4f} -> {cache}")
    return Pm.astype(np.float32)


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


def _kd_last_epoch(t, log):
    """Revision option train.kd_until (fraction in [0, 1], default: not set = distil in every epoch):
    the student is distilled during the first kd_until * epochs epochs and then trained with the
    unsupervised loss alone ("distil first, then fine-tune on the objective").  Returns the last
    epoch that still uses the distillation term."""
    E = int(t["epochs"]); f = t.get("kd_until")
    if f is None:
        return E
    last = int(round(min(max(float(f), 0.0), 1.0) * E))
    log(f"kd_until={float(f):g}: distillation in epochs 1..{last}, unsupervised loss only in epochs {last + 1}..{E}")
    return last


def train_teacher_student(student, teacher, data, cfg, log, val, device):
    t = cfg["train"]
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(student.parameters(), lr=float(t["lr"]))
    kd_last = _kd_last_epoch(t, log)
    for ep in range(1, int(t["epochs"]) + 1):
        set_tau(cfg, ep)
        if t["regen_every"] and ep > 1 and (ep - 1) % int(t["regen_every"]) == 0:
            data.regen()
        student.train(); tot = 0.0; nb = 0
        for xb, Hb in data.batches(int(t["batch_size"])):
            opt.zero_grad()
            if ep <= kd_last:
                with torch.no_grad():
                    pt, qt = teacher(xb)
                ps, qs = student(xb)
                loss = hybrid_loss(ps, qs, pt, qt, Hb, cfg)
            else:                                    # train.kd_until: distillation switched off, unsupervised only
                ps, qs = student(xb)
                loss = unsupervised_loss(ps, qs, Hb, cfg)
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
    kd_last = _kd_last_epoch(t, log)
    for ep in range(1, int(t["epochs"]) + 1):
        set_tau(cfg, ep)
        if t["regen_every"] and ep > 1 and (ep - 1) % int(t["regen_every"]) == 0:
            data.regen()
        student.train(); teacher.train(); ls = lt = 0.0; nb = 0
        for xb, Hb in data.batches(int(t["batch_size"])):
            opt_s.zero_grad(); opt_t.zero_grad()
            pt, qt = teacher(xb)
            ps, qs = student(xb)
            loss_s = hybrid_loss(ps, qs, pt.detach(), qt.detach(), Hb, cfg) if ep <= kd_last else unsupervised_loss(ps, qs, Hb, cfg)
            loss_t = hybrid_loss(pt, qt, ps.detach(), qs.detach(), Hb, cfg, beta=beta_t)
            (loss_s + loss_t).backward()
            opt_s.step(); opt_t.step()
            ls += loss_s.item(); lt += loss_t.item(); nb += 1
        _maybe_eval(ep, student, cfg, log, val, device, f"student={ls/nb:.4f} teacher={lt/nb:.4f}",
                    extra_model=("teacher", teacher))
    return student, teacher


def train_opt_distill(model, data, cfg, log, val, device, role):
    """Optimisation-guided training: the WMMSE solution of every training realisation is
    the distillation target, loss = (1-beta) MSE(a*p, WMMSE) + beta * unsupervised."""
    t = cfg["train"]
    if data.act_range is not None:
        raise ValueError("opt_distill and train.active_range cannot be combined")
    labels = torch.from_numpy(wmmse_labels(cfg, data.data_seed, log)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(t["lr"]))
    for ep in range(1, int(t["epochs"]) + 1):
        set_tau(cfg, ep)
        if t["regen_every"] and ep > 1 and (ep - 1) % int(t["regen_every"]) == 0:
            data.regen(); labels = torch.from_numpy(wmmse_labels(cfg, data.data_seed, log)).to(device)
        model.train(); tot = 0.0; nb = 0
        for idx, xb, Hb in data.batches(int(t["batch_size"]), with_idx=True):
            opt.zero_grad()
            probs, power = model(xb)
            loss = label_hybrid_loss(probs, power, labels[idx], Hb, cfg)
            loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        _maybe_eval(ep, model, cfg, log, val, device, f"{role} loss={tot/nb:.5f}")
    return model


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
    seed_for = (lambda stream: independent_seed(t["seed"], stream)) if t.get("independent_data_seeds", False) else (lambda stream: int(t["seed"]) + stream)
    H_stats = generate_channels(cfg, min(int(t["samples_per_epoch"]), 20000), seed=seed_for(7))
    mean, std = norm_stats(H_stats); del H_stats
    H_val = generate_channels(cfg, int(t["val_samples"]), seed=seed_for(99))
    x_floor = None
    if t.get("active_range") is not None:     # revision: variable load -> validate under the same masking
        H_val = apply_activity(H_val, sample_activity(len(H_val), int(cfg["N"]), t["active_range"], seed=seed_for(98)))
        x_floor = float(t.get("input_floor", -4.0))
    x_val = normalize(H_val, mean, std, x_floor)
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
            x_val = normalize(H_val, mean, std, x_floor); data = TrainData(cfg, mean, std, device, int(t["seed"]))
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
            x_val = normalize(H_val, mean, std, x_floor); data = TrainData(cfg, mean, std, device, int(t["seed"]))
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
    elif strategy == "opt_distill":
        role = t["model"]
        model = build_model(cfg, role).to(device)
        log(f"{role}: {model.num_params():,} params (target: WMMSE allocation, beta={t['beta']})")
        train_opt_distill(model, data, cfg, log, (H_val, x_val), device, role)
        save_ckpt(out_dir / f"{role}.pt", model, cfg, mean, std, role)
        final = {role: evaluate_model(model, H_val, x_val, cfg, device)}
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
