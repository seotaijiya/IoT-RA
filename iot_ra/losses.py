"""Unsupervised loss (soft relaxation) and distillation losses.

    L_unsup = -lam0 * mean_s[ (1/N) sum_i SE_i ]
              + lam1 * mean_s[ (1/K) sum_k relu(I_k - I_thr) ]
              + lam2 * mean_s[ (1/N) sum_i H(a_i) ]              H = Shannon entropy

During training the allocation is the soft relaxation  a_i^k * p_i  (a pair's
power is spread over channels according to the softmax), exactly as in the
original code.  `metrics.py` evaluates the same expression in numpy, and
tests/test_consistency.py asserts both agree.

Weights: lam = [1.0, 0.5, 0.1] were used (manuscript text said lam2 = 0.5).
The penalties are means (not sums) over k and i; that is also what was run.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F


def soft_power_matrix(probs: torch.Tensor, power: torch.Tensor) -> torch.Tensor:
    return probs * power.unsqueeze(2)                                  # [B,N,K]


def st_onehot(probs: torch.Tensor) -> torch.Tensor:
    """Straight-through one-hot: forward = argmax one-hot, backward = softmax gradient."""
    idx = probs.argmax(2, keepdim=True)
    hard = torch.zeros_like(probs).scatter_(2, idx, 1.0)
    return hard + probs - probs.detach()


def gumbel_st(probs: torch.Tensor, tau: float) -> torch.Tensor:
    """Gumbel-softmax with straight-through: noisy, tempered softmax for exploration in
    the backward pass, exact one-hot in the forward pass."""
    g = -torch.log(-torch.log(torch.rand_like(probs).clamp_min(1e-10)))
    y = torch.softmax((torch.log(probs + 1e-9) + g) / tau, dim=2)
    return st_onehot(y)


def allocation(probs: torch.Tensor, power: torch.Tensor, cfg: dict, train: bool = True) -> torch.Tensor:
    """Power matrix used INSIDE the loss, according to cfg.train.decision:
        soft             a*p  (model A, what was originally run)
        anneal           softmax(logits/tau)*p, tau annealed tau_start -> tau_end over training
        gumbel_anneal    same with Gumbel noise (Gumbel-softmax), exploration in early epochs
        straight_through onehot(argmax a)*p with ST gradient   (model B, hard-aware)
        gumbel_st        Gumbel-softmax(tau) + ST                (model B, with exploration)"""
    t = cfg["train"]; mode = t.get("decision", "soft")
    if mode == "soft":
        a = probs
    elif mode in ("anneal", "gumbel_anneal"):
        # temperature-annealed (Gumbel-)softmax, no straight-through: the output is made
        # near-one-hot by the parametrisation (tau -> tau_end), not by a competing penalty.
        tau = float(t.get("_tau", t.get("tau_start", 1.0)))
        logit = torch.log(probs + 1e-9)
        if mode == "gumbel_anneal" and train:
            logit = logit - torch.log(-torch.log(torch.rand_like(probs).clamp_min(1e-10)))
        a = torch.softmax(logit / tau, dim=2) if train else st_onehot(probs)
    elif mode == "straight_through":
        a = st_onehot(probs)
    elif mode == "gumbel_st":
        a = gumbel_st(probs, float(t.get("gumbel_tau", 1.0))) if train else st_onehot(probs)
    else:
        raise ValueError(mode)
    return a * power.unsqueeze(2)


def se_and_interference(H: torch.Tensor, Pm: torch.Tensor, cfg: dict):
    """H[B,K,N+1,N+1] linear gains, Pm[B,N,K] fraction of tx_max.
    Returns SE per pair [B,N] and BS interference per channel [B,K]."""
    B, K, M, _ = H.shape
    N = M - 1
    P = torch.cat([float(cfg["tx_max_mw"]) * Pm,
                   torch.full((B, 1, K), float(cfg["cue_power_mw"]), device=Pm.device, dtype=Pm.dtype)], 1)
    P = P.permute(0, 2, 1).unsqueeze(3)                                # [B,K,j,1]
    rx_pow = H * P                                                     # [B,K,j,i]
    sig = torch.diagonal(rx_pow, 0, 2, 3)                              # [B,K,i]
    interf = rx_pow.sum(2) - sig
    se = torch.log2(1.0 + sig[:, :, :N] / (interf[:, :, :N] + float(cfg["noise_mw"]) + 1e-30))
    # BS interference summed directly over the D2D transmitters (not "total minus CUE signal":
    # in float32 that difference is noise as soon as the CUE signal exceeds I_thr by ~1e6,
    # which corrupts the penalty-based losses at high CUE power; the SE term is unaffected).
    return se.sum(1), rx_pow[:, :, :N, N].sum(2)


def project_feasible_t(H: torch.Tensor, Pm: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Differentiable version of metrics.project_feasible: every channel whose BS interference
    exceeds I_thr is scaled by I_thr / I_k.  The scale depends on the allocation, so the
    gradient tells the network how the DEPLOYED (projected) allocation changes."""
    N = Pm.shape[1]; I_thr = float(cfg["I_thr_mw"])
    g = H[:, :, :N, N].permute(0, 2, 1)                                # [B,i,k]: tx i -> BS on channel k
    I = float(cfg["tx_max_mw"]) * (Pm * g).sum(1)                      # [B,k]
    # the denominator is clamped at I_thr so that the unused branch of `where` has a finite
    # derivative (I -> 0 would give 0 * inf = NaN in the backward pass)
    scale = torch.where(I > I_thr, I_thr / I.clamp_min(I_thr), torch.ones_like(I))
    return Pm * scale.unsqueeze(1)


def unsupervised_loss(probs, power, H, cfg: dict, lam=None):
    lam = lam or cfg["train"]["lam"]
    Pm = allocation(probs, power, cfg)
    if cfg["train"].get("project_in_loss", False):
        # revision option: maximise the SE of the allocation AFTER the feasibility projection
        # (what is deployed).  The interference penalty below is then zero by construction.
        Pm = project_feasible_t(H, Pm, cfg)
    se_pair, I_bs = se_and_interference(H, Pm, cfg)
    se_term = se_pair.mean(1).mean()
    pn = cfg["train"].get("penalty_norm", False)
    if pn == "ratio":
        # [I_k / I_thr - 1]^+ : dimensionless but unbounded -- a transmitter next to the BS gives
        # ratios of 1e3..1e5 that dominate the batch mean and drive all powers to zero.  Kept for
        # the ablation only.
        pen_I = F.relu(I_bs / float(cfg["I_thr_mw"]) - 1.0).mean(1).mean()
    elif pn:
        # revision option (true / "log"): excess over the threshold in decades, [log10(I_k / I_thr)]^+ .
        # Same scale as the SE term (O(1)) whatever the unit of the powers.  The original term
        # below is in mW (~1e-7), i.e. numerically negligible next to the SE term.
        pen_I = F.relu(torch.log10(I_bs.clamp_min(1e-30) / float(cfg["I_thr_mw"]))).mean(1).mean()
    else:
        pen_I = F.relu(I_bs - float(cfg["I_thr_mw"])).mean(1).mean()
    entropy = -(probs * torch.log(probs + 1e-9)).sum(2).mean()
    loss = -float(lam[0]) * se_term + float(lam[1]) * pen_I + float(lam[2]) * entropy
    t = cfg["train"]
    bl = float(t.get("bin_lam", 0.0))
    if bl > 0:   # Lee & Schober (TWC 2022) binarisation penalty, pushes a_i^k toward {0,1}
        loss = loss + bl * (-(probs - 0.5).abs().pow(float(t.get("bin_kappa", 1.0)))).sum(2).mean()
    return loss


def distill_loss(probs_s, power_s, probs_t, power_t, mode: str = "combined", cfg: dict | None = None, H=None):
    """MSE to the (detached) peer outputs.
    combined : MSE on the allocation a*p (original code); under a hard decision rule the
               target is the teacher's one-hot allocation and the student side uses ST
    separate : MSE(p) + MSE(a)       (manuscript eq. (21))
    projected: MSE on the allocations AFTER the feasibility projection, i.e. on what is deployed
               (needs the channel H; revision option)

    train.distill_norm = "relative" divides the MSE by the mean square of the target, which makes
    the distillation term dimensionless and O(1).  Without it the term scales with the square of
    the allocated power fractions: ~1e-2 when the pairs transmit at full power, ~1e-3..1e-7 once a
    tight interference limit (or a high P_M) makes the feasible fractions small -- next to an SE
    term of ~2 the distillation is then numerically switched off, whatever beta says."""
    rel = cfg is not None and cfg["train"].get("distill_norm", "none") == "relative"

    def mse(a, b):
        return F.mse_loss(a, b) / (b.detach().pow(2).mean() + 1e-12) if rel else F.mse_loss(a, b)

    if mode == "combined":
        if cfg is None or cfg["train"].get("decision", "soft") == "soft":
            return mse(soft_power_matrix(probs_s, power_s), soft_power_matrix(probs_t, power_t))
        tgt = allocation(probs_t, power_t, cfg, train=False).detach()
        return mse(allocation(probs_s, power_s, cfg), tgt)
    if mode == "projected":
        if H is None or cfg is None:
            raise ValueError("distill_target=projected needs the channel and the config")
        return mse(project_feasible_t(H, soft_power_matrix(probs_s, power_s), cfg),
                   project_feasible_t(H, soft_power_matrix(probs_t, power_t), cfg))
    if mode == "separate":
        return mse(power_s, power_t) + mse(probs_s, probs_t)
    raise ValueError(mode)


def hybrid_loss(probs_s, power_s, probs_t, power_t, H, cfg: dict, beta: float | None = None):
    """(1-beta) * distillation + beta * unsupervised, beta = cfg.train.beta (0.01) unless given."""
    beta = float(cfg["train"]["beta"] if beta is None else beta)
    return ((1.0 - beta) * distill_loss(probs_s, power_s, probs_t, power_t, cfg["train"]["distill_target"], cfg, H=H)
            + beta * unsupervised_loss(probs_s, power_s, H, cfg))


def label_hybrid_loss(probs, power, label_pm, H, cfg: dict, beta: float | None = None):
    """Optimisation-guided training (revision): (1-beta) * MSE(a*p, label) + beta * unsupervised,
    where `label_pm[B,N,K]` is the per-channel power fraction returned by a numerical
    optimiser (WMMSE) for the same CSI.  beta = 0 is plain supervised imitation
    ("learning to optimise"); beta > 0 keeps the unsupervised objective in the loss."""
    beta = float(cfg["train"]["beta"] if beta is None else beta)
    loss = (1.0 - beta) * F.mse_loss(soft_power_matrix(probs, power), label_pm)
    if beta > 0:
        loss = loss + beta * unsupervised_loss(probs, power, H, cfg)
    return loss
