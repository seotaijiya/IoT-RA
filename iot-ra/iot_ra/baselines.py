"""Non-learning references, evaluated with the SAME metrics as the networks.

exhaustive(H, cfg, levels)  -- global optimum of problem (10) on a power grid:
    each pair picks one channel (K^N) and one of `levels` power values
    (levels^N); the feasible candidate with the largest sum SE wins.  Only for
    small N, K (N=4, K=3, levels=5 -> 81 * 625 = 50,625 candidates per sample).
    This is the vectorised, layout-corrected version of the function that
    existed (but was never called) in knowledge_distill_v2_single_chan.py.
random_single(H, cfg)       -- random channel, random power
max_power_random_chan(H,cfg)-- random channel, full power (ignores the constraint)
uniform_split(H, cfg)       -- model A: equal power split over all channels, full power
instance_opt(H, cfg)        -- model A: per-realisation gradient optimisation of the
    exact objective (Adam, restarts, projection); the strongest non-learning
    reference for the continuous problem, far too slow for an MCU.
greedy(H, cfg, levels)      -- sequential: each pair in turn takes the (channel,
    power) that maximises the current sum SE subject to feasibility.  Cheap,
    works for any N, K; a reasonable non-learning heuristic.
"""
from __future__ import annotations
import itertools
import numpy as np
from .metrics import per_sample_metrics, evaluate_allocation, project_feasible


def _candidates(N: int, K: int, levels: int) -> np.ndarray:
    pw = np.linspace(0.0, 1.0, levels)
    ch = np.array(list(itertools.product(range(K), repeat=N)))          # [C1, N]
    pp = np.array(list(itertools.product(pw, repeat=N)))                # [C2, N]
    C = np.zeros((len(ch) * len(pp), N, K))
    c = 0
    for ci in ch:
        for pi in pp:
            C[c, np.arange(N), ci] = pi
            c += 1
    return C


def exhaustive(H: np.ndarray, cfg: dict, levels: int = 5, return_alloc=False):
    S, K, M, _ = H.shape; N = M - 1
    C = _candidates(N, K, levels)                                       # [C, N, K]
    I_thr = float(cfg["I_thr_mw"])
    best = np.zeros((S, N, K))
    for s in range(S):
        Hs = np.broadcast_to(H[s:s + 1], (len(C), K, M, M))
        se_pair, I_bs = per_sample_metrics(Hs, C, cfg)
        score = se_pair.sum(1)
        score[(I_bs > I_thr).any(1)] = -np.inf
        b = int(np.argmax(score))
        if np.isinf(score[b]):          # nothing feasible (should not happen: all-zero power is a candidate)
            b = 0
        best[s] = C[b]
    m = evaluate_allocation(H, best, cfg)
    return (m, best) if return_alloc else m


def uniform_split(H: np.ndarray, cfg: dict, frac: float = 1.0):
    """Model-A reference: every pair spreads frac*P_M equally over the K channels."""
    S, K, M, _ = H.shape; N = M - 1
    Pm = np.full((S, N, K), frac / K)
    return evaluate_allocation(H, Pm, cfg)


def instance_opt(H: np.ndarray, cfg: dict, steps: int = 400, restarts: int = 4, lam_I: float = 20.0,
                 lr: float = 0.05, seed: int = 0, device=None, return_alloc=False):
    """Per-instance gradient optimisation of problem (10) under model A (continuous
    power split): the SAME objective the networks are trained on, but optimised
    directly over the allocation of each CSI realisation (Adam, several random
    restarts, strong interference penalty, feasibility projection at the end).
    No learning; needs the full CSI and hundreds of iterations per realisation,
    so it is a performance reference, not a deployable scheme."""
    import torch
    from .losses import se_and_interference, soft_power_matrix
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator().manual_seed(seed)
    S, K, M, _ = H.shape; N = M - 1
    Ht = torch.tensor(H, dtype=torch.float32, device=dev)
    I_thr = float(cfg["I_thr_mw"])
    best_score = torch.full((S,), -1e9, device=dev); best_Pm = torch.zeros((S, N, K), device=dev)
    for r in range(restarts):
        z = (torch.randn((S, N, K), generator=g) * 0.5).to(dev).requires_grad_(True)
        u = (torch.randn((S, N), generator=g) * 0.5 + 1.0).to(dev).requires_grad_(True)
        opt = torch.optim.Adam([z, u], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            Pm = soft_power_matrix(torch.softmax(z, 2), torch.sigmoid(u))
            se, I = se_and_interference(Ht, Pm, cfg)
            loss = -(se.mean(1)) + lam_I * torch.relu(I / I_thr - 1.0).mean(1)
            loss.sum().backward(); opt.step()
        with torch.no_grad():
            Pm = soft_power_matrix(torch.softmax(z, 2), torch.sigmoid(u))
            Pm = torch.tensor(project_feasible(H, Pm.cpu().numpy(), cfg), dtype=torch.float32, device=dev)
            se, I = se_and_interference(Ht, Pm, cfg)
            score = se.mean(1)
            better = score > best_score
            best_score = torch.where(better, score, best_score)
            best_Pm[better] = Pm[better]
    Pm_np = best_Pm.cpu().numpy()
    m = evaluate_allocation(H, Pm_np, cfg)
    return (m, Pm_np) if return_alloc else m


def random_single(H: np.ndarray, cfg: dict, seed: int = 0):
    rng = np.random.default_rng(seed)
    S, K, M, _ = H.shape; N = M - 1
    Pm = np.zeros((S, N, K))
    Pm[np.arange(S)[:, None], np.arange(N)[None, :], rng.integers(0, K, (S, N))] = rng.random((S, N))
    return evaluate_allocation(H, Pm, cfg)


def max_power_random_chan(H: np.ndarray, cfg: dict, seed: int = 0):
    rng = np.random.default_rng(seed)
    S, K, M, _ = H.shape; N = M - 1
    Pm = np.zeros((S, N, K))
    Pm[np.arange(S)[:, None], np.arange(N)[None, :], rng.integers(0, K, (S, N))] = 1.0
    return evaluate_allocation(H, Pm, cfg)


def greedy(H: np.ndarray, cfg: dict, levels: int = 11, order_seed: int = 0, return_alloc=False):
    """Pairs are added one at a time; each takes the feasible (channel, power)
    maximising the running sum SE given the pairs already placed."""
    rng = np.random.default_rng(order_seed)
    S, K, M, _ = H.shape; N = M - 1
    pw = np.linspace(0.0, 1.0, levels)
    I_thr = float(cfg["I_thr_mw"])
    Pm = np.zeros((S, N, K))
    for s in range(S):
        order = rng.permutation(N)
        for i in order:
            cands = np.repeat(Pm[s][None], K * levels, axis=0)          # [K*levels, N, K]
            c = 0
            for k in range(K):
                for p in pw:
                    cands[c, i, :] = 0.0; cands[c, i, k] = p; c += 1
            Hs = np.broadcast_to(H[s:s + 1], (K * levels, K, M, M))
            se_pair, I_bs = per_sample_metrics(Hs, cands, cfg)
            score = se_pair.sum(1)
            score[(I_bs > I_thr).any(1)] = -np.inf
            Pm[s] = cands[int(np.argmax(score))]
    m = evaluate_allocation(H, Pm, cfg)
    return (m, Pm) if return_alloc else m
