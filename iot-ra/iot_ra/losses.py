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
    return se.sum(1), interf[:, :, N]


def unsupervised_loss(probs, power, H, cfg: dict, lam=None):
    lam = lam or cfg["train"]["lam"]
    se_pair, I_bs = se_and_interference(H, allocation(probs, power, cfg), cfg)
    se_term = se_pair.mean(1).mean()
    pen_I = F.relu(I_bs - float(cfg["I_thr_mw"])).mean(1).mean()
    entropy = -(probs * torch.log(probs + 1e-9)).sum(2).mean()
    loss = -float(lam[0]) * se_term + float(lam[1]) * pen_I + float(lam[2]) * entropy
    t = cfg["train"]
    bl = float(t.get("bin_lam", 0.0))
    if bl > 0:   # Lee & Schober (TWC 2022) binarisation penalty, pushes a_i^k toward {0,1}
        loss = loss + bl * (-(probs - 0.5).abs().pow(float(t.get("bin_kappa", 1.0)))).sum(2).mean()
    return loss


def distill_loss(probs_s, power_s, probs_t, power_t, mode: str = "combined", cfg: dict | None = None):
    """MSE to the (detached) peer outputs.
    combined : MSE on the allocation a*p (original code); under a hard decision rule the
               target is the teacher's one-hot allocation and the student side uses ST
    separate : MSE(p) + MSE(a)       (manuscript eq. (21))"""
    if mode == "combined":
        if cfg is None or cfg["train"].get("decision", "soft") == "soft":
            return F.mse_loss(soft_power_matrix(probs_s, power_s), soft_power_matrix(probs_t, power_t))
        tgt = allocation(probs_t, power_t, cfg, train=False).detach()
        return F.mse_loss(allocation(probs_s, power_s, cfg), tgt)
    if mode == "separate":
        return F.mse_loss(power_s, power_t) + F.mse_loss(probs_s, probs_t)
    raise ValueError(mode)


def hybrid_loss(probs_s, power_s, probs_t, power_t, H, cfg: dict, beta: float | None = None):
    """(1-beta) * distillation + beta * unsupervised, beta = cfg.train.beta (0.01) unless given."""
    beta = float(cfg["train"]["beta"] if beta is None else beta)
    return ((1.0 - beta) * distill_loss(probs_s, power_s, probs_t, power_t, cfg["train"]["distill_target"], cfg)
            + beta * unsupervised_loss(probs_s, power_s, H, cfg))
