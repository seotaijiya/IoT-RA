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


def instance_opt(H: np.ndarray, cfg: dict, steps: int = 400, restarts: int = 4, lam_I: float | None = None,
                 lr: float = 0.05, seed: int = 0, device=None, return_alloc=False):
    """Per-instance gradient optimisation of problem (9): the SAME objective the networks are
    trained on, optimised directly over the allocation of each CSI realisation.

    The SE is evaluated AFTER the feasibility projection (differentiable), so the interference
    constraint is handled exactly and no penalty weight is involved.  Adam in double precision,
    several starts (equal split, water-filling shape, random), best one kept per realisation.
    No learning; needs the full CSI and hundreds of iterations, so it is a numerical reference
    next to WMMSE, not a deployable scheme.  Like WMMSE it returns a stationary point of a
    non-convex problem, not a certified global optimum.

    `lam_I` is accepted for compatibility and ignored."""
    import torch
    from .losses import se_and_interference, project_feasible_t
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator().manual_seed(seed)
    S, K, M, _ = H.shape; N = M - 1
    Ht = torch.as_tensor(H, dtype=torch.float64, device=dev)
    wf = np.clip(_waterfill(_own_link_snr(H, cfg)), 0.0, 1.0)
    best_score = np.full(S, -np.inf); best_Pm = np.zeros((S, N, K))
    for r in range(restarts):
        if r == 0:                                   # equal split, close to full power
            z0 = torch.zeros((S, N, K), dtype=torch.float64); u0 = torch.full((S, N), 2.0, dtype=torch.float64)
        elif r == 1:                                 # water-filling shape
            z0 = torch.log(torch.as_tensor(wf, dtype=torch.float64) + 1e-3); u0 = torch.full((S, N), 2.0, dtype=torch.float64)
        else:
            z0 = torch.randn((S, N, K), generator=gen, dtype=torch.float64)
            u0 = torch.randn((S, N), generator=gen, dtype=torch.float64) + 1.0
        z = z0.to(dev).requires_grad_(True); u = u0.to(dev).requires_grad_(True)
        opt = torch.optim.Adam([z, u], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            Pm = torch.softmax(z, 2) * torch.sigmoid(u).unsqueeze(2)
            se, _ = se_and_interference(Ht, project_feasible_t(Ht, Pm, cfg), cfg)
            (-se.mean(1).sum()).backward(); opt.step()
        with torch.no_grad():
            Pm = (torch.softmax(z, 2) * torch.sigmoid(u).unsqueeze(2)).cpu().numpy()
        Pm = project_feasible(H, Pm, cfg)            # stays in double precision
        score = per_sample_metrics(H, Pm, cfg)[0].mean(axis=1)
        better = score > best_score
        best_score[better] = score[better]; best_Pm[better] = Pm[better]
    m = evaluate_allocation(H, best_Pm, cfg)
    return (m, best_Pm) if return_alloc else m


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


# =============================================================================
# Revision additions (TCE-2026-10-4081): references for the CONTINUOUS multi-channel
# problem (9) of the manuscript, all under the same constraints as the networks
# (per-pair power P_M, per-channel interference I_thr) and scored by the same
# metrics.  Every scheme ends with the same feasibility projection the device
# applies, so all of them have 0 % violation by construction.
#
#   lightweight heuristics (closed form, O(NK)..O(NK log K), could run on an MCU)
#     equal_power      full power, equal split over the K channels
#     best_channel     full power on the channel with the best own-link SINR
#     waterfilling     single-user water-filling over channels (D2D interference ignored)
#     iwf              iterative water-filling (each pair treats the others as noise)
#   numerical optimisation (iterative, per CSI realisation, needs the full CSI)
#     wmmse            WMMSE adapted to per-pair sum-power and per-channel interference
#                      constraints (weights/receivers in closed form, transmit
#                      amplitudes by dual bisection), multi-start
#     instance_opt     multi-start projected-gradient on the exact objective (above)
# =============================================================================

def _finish(H, Pm, cfg, return_alloc=False):
    Pm = project_feasible(H, Pm, cfg)
    m = evaluate_allocation(H, Pm, cfg)
    return (m, Pm) if return_alloc else m


def _own_link_snr(H: np.ndarray, cfg: dict) -> np.ndarray:
    """gamma[s,i,k] = h_ii^k P_M / (sigma^2 + h_iC^k P_C): full-power SINR of pair i on
    channel k when no other D2D pair transmits."""
    S, K, M, _ = H.shape; N = M - 1
    H = H.astype(np.float64); ii = np.arange(N)
    own = H[:, :, ii, ii]                                                   # [S,K,i]
    den = float(cfg["noise_mw"]) + H[:, :, N, :N] * float(cfg["cue_power_mw"])
    return np.transpose(own * float(cfg["tx_max_mw"]) / den, (0, 2, 1))     # [S,i,k]


def equal_power(H: np.ndarray, cfg: dict, return_alloc=False):
    S, K, M, _ = H.shape; N = M - 1
    return _finish(H, np.full((S, N, K), 1.0 / K), cfg, return_alloc)


def best_channel(H: np.ndarray, cfg: dict, return_alloc=False):
    S, K, M, _ = H.shape; N = M - 1
    idx = _own_link_snr(H, cfg).argmax(axis=2)
    Pm = np.zeros((S, N, K)); Pm[np.arange(S)[:, None], np.arange(N)[None, :], idx] = 1.0
    return _finish(H, Pm, cfg, return_alloc)


def _waterfill(gamma: np.ndarray) -> np.ndarray:
    """Rows of gamma[..., K] (SINR per unit power).  Returns p[..., K] >= 0 with
    sum_k p = 1 maximising sum_k log(1 + gamma_k p_k)."""
    inv = 1.0 / np.maximum(gamma, 1e-300)
    srt = np.sort(inv, axis=-1)
    K = gamma.shape[-1]; n = np.arange(1, K + 1)
    level = (1.0 + np.cumsum(srt, axis=-1)) / n                             # water level if the n best are on
    ok = level > srt                                                        # channel n is above water
    n_on = ok.sum(axis=-1, keepdims=True)
    mu = np.take_along_axis(level, n_on - 1, axis=-1)
    return np.maximum(mu - inv, 0.0)


def waterfilling_raw(H: np.ndarray, cfg: dict) -> np.ndarray:
    """Water-filling allocation before the feasibility projection (what the MCU computes first)."""
    return _waterfill(_own_link_snr(H, cfg))


def waterfilling(H: np.ndarray, cfg: dict, return_alloc=False):
    return _finish(H, waterfilling_raw(H, cfg), cfg, return_alloc)


def iwf_raw(H: np.ndarray, cfg: dict, iters: int = 20, damping: float = 0.5) -> np.ndarray:
    """Iterative water-filling before the feasibility projection."""
    S, K, M, _ = H.shape; N = M - 1
    Hd = H.astype(np.float64)
    tx_max = float(cfg["tx_max_mw"]); ii = np.arange(N)
    own = np.transpose(Hd[:, :, ii, ii], (0, 2, 1))                         # [S,i,k]
    base = float(cfg["noise_mw"]) + np.transpose(Hd[:, :, N, :N], (0, 2, 1)) * float(cfg["cue_power_mw"])
    G = Hd[:, :, :N, :N]                                                    # [S,k,tx j,rx i]
    Pm = np.full((S, N, K), 1.0 / K)
    for _ in range(iters):
        rx = np.einsum("skji,sjk->sik", G, Pm) * tx_max                     # total D2D power at rx i
        interf = rx - own * Pm * tx_max
        Pm = (1.0 - damping) * Pm + damping * _waterfill(own * tx_max / (base + interf))
    return Pm


def iwf(H: np.ndarray, cfg: dict, iters: int = 20, damping: float = 0.5, return_alloc=False):
    """Iterative water-filling: every pair water-fills against the interference
    currently created by the others (simultaneous update, damped for stability)."""
    return _finish(H, iwf_raw(H, cfg, iters, damping), cfg, return_alloc)


# ---- constraint-aware heuristics (revision) -----------------------------------------------------
# Plain water-filling / IWF ignore the interference limit and are only scaled down afterwards by
# the projection; with a tight I_thr they lose most of their SE and are weak opponents.  The
# variants below use the limit while allocating: every pair gets an equal share I_thr / N of the
# budget of each channel, i.e. a per-channel cap  p_i^k <= I_thr / (N h_{C,i}^k P_M).  A pair needs
# only its own gain towards the BS for that, the result is feasible without any coordination, and
# the cost is still closed form / a few sweeps (MCU-class).  Use them as the fair lightweight
# references whenever the constraint binds.

def interference_caps(H: np.ndarray, cfg: dict) -> np.ndarray:
    """cap[s,i,k]: fraction of P_M pair i may use on channel k under an equal share of I_thr."""
    S, K, M, _ = H.shape; N = M - 1
    g = np.transpose(H[:, :, :N, N].astype(np.float64), (0, 2, 1))
    # (1 - 1e-9): when every pair sits at its cap the shares add up to exactly I_thr; the margin
    # keeps round-off from tipping that over the limit
    return float(cfg["I_thr_mw"]) * (1.0 - 1e-9) / (N * g * float(cfg["tx_max_mw"]))


def _waterfill_capped(gamma: np.ndarray, cap: np.ndarray, iters: int = 60) -> np.ndarray:
    """max sum_k log(1 + gamma_k p_k)  s.t.  0 <= p_k <= cap_k,  sum_k p_k <= 1
    (water level by bisection; if the caps alone respect the power budget, p = cap)."""
    inv = 1.0 / np.maximum(gamma, 1e-300)
    fits = cap.sum(axis=-1, keepdims=True) <= 1.0
    lo = np.zeros(gamma.shape[:-1] + (1,)); hi = (inv + cap).max(axis=-1, keepdims=True)
    for _ in range(iters):
        mu = 0.5 * (lo + hi)
        over = np.clip(mu - inv, 0.0, cap).sum(axis=-1, keepdims=True) > 1.0
        lo = np.where(over, lo, mu); hi = np.where(over, mu, hi)
    return np.where(fits, cap, np.clip(lo - inv, 0.0, cap))


def waterfilling_capped_raw(H: np.ndarray, cfg: dict) -> np.ndarray:
    return _waterfill_capped(_own_link_snr(H, cfg), interference_caps(H, cfg))


def waterfilling_capped(H: np.ndarray, cfg: dict, return_alloc=False):
    return _finish(H, waterfilling_capped_raw(H, cfg), cfg, return_alloc)


def iwf_capped_raw(H: np.ndarray, cfg: dict, iters: int = 20, damping: float = 0.5) -> np.ndarray:
    S, K, M, _ = H.shape; N = M - 1
    Hd = H.astype(np.float64)
    tx_max = float(cfg["tx_max_mw"]); ii = np.arange(N)
    own = np.transpose(Hd[:, :, ii, ii], (0, 2, 1))
    base = float(cfg["noise_mw"]) + np.transpose(Hd[:, :, N, :N], (0, 2, 1)) * float(cfg["cue_power_mw"])
    G = Hd[:, :, :N, :N]; cap = interference_caps(H, cfg)
    Pm = _waterfill_capped(own * tx_max / base, cap)
    for _ in range(iters):
        rx = np.einsum("skji,sjk->sik", G, Pm) * tx_max
        interf = np.maximum(rx - own * Pm * tx_max, 0.0)
        Pm = (1.0 - damping) * Pm + damping * _waterfill_capped(own * tx_max / (base + interf), cap)
    return Pm


def iwf_capped(H: np.ndarray, cfg: dict, iters: int = 20, damping: float = 0.5, return_alloc=False):
    return _finish(H, iwf_capped_raw(H, cfg, iters, damping), cfg, return_alloc)


def wmmse(H: np.ndarray, cfg: dict, iters: int = 100, restarts: int = 3, tol: float = 1e-5,
          dual_rounds: int = 6, bisect: int = 36, batch: int = 500, seed: int = 0,
          device=None, return_alloc=False, return_info=False):
    """WMMSE for problem (9): maximise (1/N) sum_i sum_k log2(1 + SINR_i^k) subject to
    sum_k p_i^k <= P_M (every pair) and sum_i h_{C,i}^k p_i^k <= I_thr (every channel).

    With v = sqrt(p) the weighted-MSE reformulation (Shi et al., 2011) gives closed-form
    receiver gains u and weights w; the transmit update is the convex problem
        min_v  sum A v^2 - 2 B v   s.t. the two families of constraints,
    whose KKT solution is  v_i^k = B_i^k / (A_i^k + mu_i + nu_k c_i^k)  with one
    multiplier mu_i per pair and nu_k per channel.  The multipliers are found by block
    coordinate ascent on the dual (each block is a set of independent 1-D bisections).
    Each iteration does not decrease the objective; the result is a stationary point,
    not a certified global optimum, hence the random restarts (best one kept per
    realisation).  Vectorised over realisations; uses the GPU when available."""
    import torch
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    S, K, M, _ = H.shape; N = M - 1
    n0, pm_, pc, ithr = (float(cfg[k]) for k in ("noise_mw", "tx_max_mw", "cue_power_mw", "I_thr_mw"))
    gen = torch.Generator().manual_seed(seed)
    best_Pm = np.zeros((S, N, K)); best_obj = np.full(S, -np.inf); it_used = []

    def solve_v(A, B, c, mu, nu):
        for _ in range(dual_rounds):
            # --- mu_i given nu: sum_k v^2 <= 1 for every pair
            D = A + nu * c
            need = ((B / D) ** 2).sum(1, keepdim=True) > 1.0                  # [b,1,N]
            lo = torch.zeros_like(mu); hi = (B ** 2).sum(1, keepdim=True).sqrt()
            if need.any():
                for _ in range(bisect):
                    mid = 0.5 * (lo + hi)
                    over = ((B / (D + mid)) ** 2).sum(1, keepdim=True) > 1.0
                    lo = torch.where(over, mid, lo); hi = torch.where(over, hi, mid)
            mu = torch.where(need, hi, torch.zeros_like(mu))
            # --- nu_k given mu: sum_i c v^2 <= 1 for every channel
            D = A + mu
            need = (c * (B / D) ** 2).sum(2, keepdim=True) > 1.0              # [b,K,1]
            lo = torch.zeros_like(nu); hi = ((B ** 2) / c).sum(2, keepdim=True).sqrt()
            if need.any():
                for _ in range(bisect):
                    mid = 0.5 * (lo + hi)
                    over = (c * (B / (D + mid * c)) ** 2).sum(2, keepdim=True) > 1.0
                    lo = torch.where(over, mid, lo); hi = torch.where(over, hi, mid)
            nu = torch.where(need, hi, torch.zeros_like(nu))
        v = B / (A + mu + nu * c)
        # exact feasibility (the last block is exact, the other one up to the dual tolerance)
        v = v / torch.clamp((v ** 2).sum(1, keepdim=True), min=1.0).sqrt()
        v = v / torch.clamp((c * v ** 2).sum(2, keepdim=True), min=1.0).sqrt()
        return v, mu, nu

    for b0 in range(0, S, batch):
        Hb = torch.as_tensor(H[b0:b0 + batch], dtype=torch.float64, device=dev)
        nb = Hb.shape[0]
        G = Hb[:, :, :N, :N].transpose(2, 3) * (pm_ / n0)                     # [b,K,rx i,tx l]
        sig = 1.0 + Hb[:, :, N, :N] * (pc / n0)                               # [b,K,i]
        c = Hb[:, :, :N, N] * (pm_ / ithr)                                    # [b,K,l]
        gd = torch.diagonal(G, 0, 2, 3); sgd = gd.sqrt()

        def rate(v):
            p = v * v
            T = sig + torch.einsum("bkil,bkl->bki", G, p)
            return torch.log2(T / (T - gd * p)).sum(1).mean(1)                # [b]

        for r in range(restarts):
            if r == 0:
                p0 = torch.full((nb, K, N), 1.0 / K, dtype=torch.float64, device=dev)
            else:   # random split and random back-off
                z = torch.rand((nb, K, N), generator=gen, dtype=torch.float64).to(dev) + 1e-3
                p0 = z / z.sum(1, keepdim=True) * torch.rand((nb, 1, N), generator=gen, dtype=torch.float64).to(dev)
            v = p0.sqrt()
            v = v / torch.clamp((c * v ** 2).sum(2, keepdim=True), min=1.0).sqrt()
            mu = torch.zeros((nb, 1, N), dtype=torch.float64, device=dev)
            nu = torch.zeros((nb, K, 1), dtype=torch.float64, device=dev)
            prev = rate(v); n_it = iters
            for it in range(iters):
                p = v * v
                T = sig + torch.einsum("bkil,bkl->bki", G, p)
                u = sgd * v / T
                w = T / (T - gd * p)
                A = torch.einsum("bki,bkil->bkl", w * u * u, G) + 1e-300
                B = w * u * sgd
                v, mu, nu = solve_v(A, B, c, mu, nu)
                cur = rate(v)
                if float(((cur - prev).abs() / prev.clamp_min(1e-9)).max()) < tol:
                    n_it = it + 1; break
                prev = cur
            it_used.append(n_it)
            obj = rate(v).cpu().numpy()
            Pm = (v * v).permute(0, 2, 1).cpu().numpy()                       # [b,i,k]
            better = obj > best_obj[b0:b0 + nb]
            best_obj[b0:b0 + nb][better] = obj[better]
            best_Pm[b0:b0 + nb][better] = Pm[better]

    Pm = project_feasible(H, best_Pm, cfg)
    m = evaluate_allocation(H, Pm, cfg)
    out = [m]
    if return_alloc: out.append(Pm)
    if return_info: out.append({"iters_mean": float(np.mean(it_used)), "iters_max": int(np.max(it_used)), "restarts": restarts})
    return out[0] if len(out) == 1 else tuple(out)


# name -> (callable, kwargs, class) for the comparison tables
REFERENCES = {
    "equal_power":  (equal_power,  {}, "heuristic"),
    "best_channel": (best_channel, {}, "heuristic"),
    "waterfilling": (waterfilling, {}, "heuristic"),
    "iwf":          (iwf,          {}, "heuristic"),
    "wf_capped":    (waterfilling_capped, {}, "heuristic"),
    "iwf_capped":   (iwf_capped,   {}, "heuristic"),
    "wmmse":        (wmmse,        {}, "optimiser"),
    "pgd":          (instance_opt, {}, "optimiser"),
}


def run_references(H: np.ndarray, cfg: dict, names=None, overrides: dict | None = None, log=print):
    """Run the named reference schemes on one test set.  Returns
    {name: {"metrics": ..., "alloc": Pm[S,N,K], "ms_per_sample": ..., "class": ...}}."""
    import time
    res = {}
    for name in (names or list(REFERENCES)):
        fn, kw, cls = REFERENCES[name]
        kw = {**kw, **((overrides or {}).get(name, {}))}
        t0 = time.perf_counter()
        m, Pm = fn(H, cfg, return_alloc=True, **kw)
        dt = 1000.0 * (time.perf_counter() - t0) / len(H)
        res[name] = {"metrics": m, "alloc": Pm, "ms_per_sample": dt, "class": cls}
        log(f"{name:14s} SE={m['se_avg']:.4f} viol={100*m['viol_rate']:.1f}%  {dt:9.3f} ms/realisation")
    return res
