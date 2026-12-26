"""Numpy evaluation of an allocation.  Single source of truth for 'what SE means'.

An allocation is a per-sample power matrix  Pm[s, i, k]  (fraction of tx_max
that D2D pair i spends on channel k).  Two ways to build it from network outputs
(probs[s,i,k] in a simplex over k, power[s,i] in [0,1]):

    soft:  Pm = probs * power[..., None]      (training-time relaxation; a pair
                                               transmits on several channels)
    hard:  Pm = onehot(argmax_k probs) * power (single-channel diagnostic only)

`soft` is the multi-channel power-allocation model (model A: a pair may spread its
power over channels; a_i^k is the fraction of p_i on channel k) and is the
deployed rule in that model.  `*_proj` applies `project_feasible`: powers on a
channel whose BS interference exceeds I_thr are scaled down to meet it exactly.
It is cheap enough for the MCU and makes the comparison with constraint-
satisfying baselines (exhaustive, greedy) apples-to-apples.

Metrics returned by `evaluate_allocation`:
    se_avg          mean over samples of (1/N) sum_i SE_i        <- paper objective (10)
    se_sum          mean over samples of sum_i SE_i
    se_avg_masked   se_avg with violated samples counted as 0    <- old code's convention
    viol_rate       fraction of samples with I_k > I_thr on at least one channel
    viol_rate_chan  fraction of (sample, channel) pairs violating
    excess_mean/max/p95   (I_k / I_thr - 1) over violating (sample,channel) pairs
"""
from __future__ import annotations
import numpy as np


def hard_decision(probs: np.ndarray, power: np.ndarray) -> np.ndarray:
    S, N, K = probs.shape
    Pm = np.zeros((S, N, K), dtype=np.float64)
    idx = probs.argmax(axis=2)
    Pm[np.arange(S)[:, None], np.arange(N)[None, :], idx] = power
    return Pm


def soft_decision(probs: np.ndarray, power: np.ndarray) -> np.ndarray:
    return probs.astype(np.float64) * power[:, :, None]


def project_feasible(H: np.ndarray, Pm: np.ndarray, cfg: dict, margin_db: float = 0.0) -> np.ndarray:
    """Deployable post-processing: on every channel k where the D2D interference at
    the BS exceeds I_thr, scale all D2D powers on that channel by I_thr / I_k.
    Needs only the CSI the device already has (h_{C,i}) and guarantees I_k <= I_thr.
    Costs O(N K) multiplications on the MCU.

    `H` is the CSI the projection is computed with (pass the *estimated* CSI to study
    imperfect CSI; evaluate the result on the true CSI).  `margin_db` > 0 projects
    onto I_thr - margin (back-off against CSI error); 0 reproduces the original rule."""
    S, K, M, _ = H.shape; N = M - 1
    tx_max = float(cfg["tx_max_mw"]); I_thr = float(cfg["I_thr_mw"]) * 10.0 ** (-float(margin_db) / 10.0)
    g = np.transpose(H[:, :, :N, N].astype(np.float64), (0, 2, 1))          # [S, i, k]: tx i -> BS on channel k
    I_bs = tx_max * (Pm * g).sum(axis=1)                                      # [S, k]
    scale = np.minimum(1.0, I_thr / np.maximum(I_bs, 1e-300))                # [S, k]
    return Pm * scale[:, None, :] * (1.0 - 1e-9)                              # tiny margin against round-off


def per_sample_metrics(H: np.ndarray, Pm: np.ndarray, cfg: dict):
    """Returns SE per D2D pair [S,N] (summed over channels) and BS interference [S,K]."""
    S, K, M, _ = H.shape
    N = M - 1
    tx_max = float(cfg["tx_max_mw"]); p_cue = float(cfg["cue_power_mw"]); noise = float(cfg["noise_mw"])
    H = H.astype(np.float64)
    # transmit power per transmitter j on channel k: [S, K, N+1]
    P = np.empty((S, K, M))
    P[:, :, :N] = tx_max * np.transpose(Pm, (0, 2, 1))
    P[:, :, N] = p_cue
    rx_pow = H * P[:, :, :, None]                       # [S,K,j,i]: power from j arriving at i
    sig = np.diagonal(rx_pow, axis1=2, axis2=3)         # [S,K,i]  (i = N is the BS: CUE's own signal)
    tot = rx_pow.sum(axis=2)                            # [S,K,i]
    interf = tot - sig
    se = np.log2(1.0 + sig[:, :, :N] / (interf[:, :, :N] + noise))   # [S,K,N]
    se_pair = se.sum(axis=1)                            # [S,N]
    # D2D interference at the BS, summed directly over the D2D transmitters.  It used to be
    # "total received power minus the CUE's own signal": when the CUE signal is many orders
    # of magnitude above I_thr (high CUE power, tight threshold) that subtraction loses the
    # interference in round-off and flags projected channels as violating by ~1e-8.
    I_bs = rx_pow[:, :, :N, N].sum(axis=2)              # [S,K]
    return se_pair, I_bs


def evaluate_allocation(H: np.ndarray, Pm: np.ndarray, cfg: dict) -> dict:
    se_pair, I_bs = per_sample_metrics(H, Pm, cfg)
    I_thr = float(cfg["I_thr_mw"])
    viol = I_bs > I_thr                                 # [S,K]
    viol_any = viol.any(axis=1)
    se_avg_s = se_pair.mean(axis=1)
    excess = (I_bs[viol] / I_thr - 1.0) if viol.any() else np.zeros(1)
    return {
        "se_avg": float(se_avg_s.mean()),
        "se_sum": float(se_pair.sum(axis=1).mean()),
        "se_avg_masked": float((se_avg_s * (~viol_any)).mean()),
        "viol_rate": float(viol_any.mean()),
        "viol_rate_chan": float(viol.mean()),
        "excess_mean": float(excess.mean()),
        "excess_max": float(excess.max()),
        "excess_p95": float(np.percentile(excess, 95)),
        "I_bs_max_over_thr": float(I_bs.max() / I_thr),
    }


def evaluate_outputs(H: np.ndarray, probs: np.ndarray, power: np.ndarray, cfg: dict) -> dict:
    """soft (training relaxation), hard (deployed argmax) and hard_proj (argmax +
    feasibility projection, 0 % violation) metrics from raw network outputs."""
    Ps = soft_decision(probs, power); Ph = hard_decision(probs, power)
    return {"soft": evaluate_allocation(H, Ps, cfg),
            "soft_proj": evaluate_allocation(H, project_feasible(H, Ps, cfg), cfg),
            "hard": evaluate_allocation(H, Ph, cfg),
            "hard_proj": evaluate_allocation(H, project_feasible(H, Ph, cfg), cfg)}


def fmt(m: dict) -> str:
    return (f"SE_avg={m['se_avg']:.3f}  SE_masked={m['se_avg_masked']:.3f}  "
            f"viol={100*m['viol_rate']:.1f}%  viol_chan={100*m['viol_rate_chan']:.2f}%  "
            f"excess(mean/max)={m['excess_mean']:.2f}/{m['excess_max']:.2f}")


# =============================================================================
# Revision additions (TCE-2026-10-4081).  Nothing above this line changed its
# numerical behaviour; everything below is new.
# =============================================================================

def finalize_allocation(Pm: np.ndarray):
    """Per-channel powers Pm[s,i,k] (fractions of P_M, e.g. after the projection)
    -> (p[s,i], a[s,i,k]) that satisfy constraints (3) and (4) of the paper exactly:
        p_i = min(sum_k Pm_i^k, 1)          in [0, 1]   (fraction of P_M)
        a_i^k = Pm_i^k / sum_k Pm_i^k       sums to 1   (uniform if the pair is silent)
    so that a_i^k * p_i reproduces the projected per-channel powers.  This is the
    conversion the device applies after the projection (Remark 2)."""
    Pm = np.asarray(Pm, dtype=np.float64)
    K = Pm.shape[2]
    tot = Pm.sum(axis=2)
    a = np.where(tot[:, :, None] > 0, Pm / np.maximum(tot[:, :, None], 1e-300), 1.0 / K)
    return np.minimum(tot, 1.0), a


def cue_uplink(H: np.ndarray, I_bs: np.ndarray, cfg: dict):
    """Cellular uplink SE of the CUE on every channel, without and with the D2D
    interference I_bs[s,k].  H[s,k,N,N] is the CUE_k -> BS gain.
    Returns (se_without_d2d[S,K], se_with_d2d[S,K])."""
    N = H.shape[2] - 1
    g = H[:, :, N, N].astype(np.float64)
    p_cue = float(cfg["cue_power_mw"]); noise = float(cfg["noise_mw"])
    return np.log2(1.0 + g * p_cue / noise), np.log2(1.0 + g * p_cue / (noise + I_bs))


def extended_metrics(H: np.ndarray, Pm: np.ndarray, cfg: dict, active: np.ndarray | None = None,
                     return_arrays: bool = False):
    """Distribution, fairness, interference and power metrics.

    D2D side   se_avg, se_p5 / se_p50 (per-pair SE percentiles), se_starved (share of
               pairs below 0.01 bps/Hz), jain (Jain fairness index of the per-pair SE,
               averaged over realisations), power_frac (used share of P_M), ee
               (sum SE / total D2D power, bps/Hz per power unit of the config),
               chan_eff (effective number of channels a pair spreads its power over,
               exp of the entropy of a_i), chan_used (channels carrying >= 5 % of p_i)
    constraint viol_rate, viol_rate_chan, budget_util (mean of min(I_k / I_thr, 1)),
               inr_db_med (median I_k over noise, dB)
    cellular   cue_se, cue_se_no_d2d, cue_se_loss_pct, cue_se_p5 (uplink SE of the CUEs
               with / without the D2D interference)

    `active[s,i]` (bool) restricts the D2D statistics to active pairs (load experiments).
    With return_arrays=True also returns {"se_pair": [S,N], "I_bs": [S,K], "cue_se": [S,K]}."""
    se_pair, I_bs = per_sample_metrics(H, Pm, cfg)
    S, N, K = Pm.shape
    I_thr = float(cfg["I_thr_mw"]); noise = float(cfg["noise_mw"]); tx_max = float(cfg["tx_max_mw"])
    act = np.ones((S, N), dtype=bool) if active is None else active.astype(bool)
    n_act = np.maximum(act.sum(axis=1), 1)
    se_a = np.where(act, se_pair, 0.0)
    se_avg_s = se_a.sum(axis=1) / n_act
    jain = (se_a.sum(axis=1) ** 2) / (n_act * np.maximum((se_a ** 2).sum(axis=1), 1e-300))
    vals = se_pair[act]
    tot = Pm.astype(np.float64).sum(axis=2)                                  # [S,N] used fraction of P_M
    a = Pm / np.maximum(tot[:, :, None], 1e-300)
    ent = -(a * np.log(np.maximum(a, 1e-300))).sum(axis=2)
    on = act & (tot > 1e-9)
    sum_pow = np.maximum((tot * act).sum(axis=1) * tx_max, 1e-300)
    viol = I_bs > I_thr
    cue0, cue1 = cue_uplink(H, I_bs, cfg)
    out = {
        "se_avg": float(se_avg_s.mean()),
        "se_p5": float(np.percentile(vals, 5)), "se_p50": float(np.percentile(vals, 50)),
        "se_starved": float((vals < 0.01).mean()),
        "jain": float(jain.mean()),
        "power_frac": float(tot[act].mean()),
        "ee": float((se_a.sum(axis=1) / sum_pow).mean()),
        "chan_eff": float(np.exp(ent[on]).mean()) if on.any() else 0.0,
        "chan_used": float((a[on] >= 0.05).sum(axis=1).mean()) if on.any() else 0.0,
        "viol_rate": float(viol.any(axis=1).mean()), "viol_rate_chan": float(viol.mean()),
        "budget_util": float(np.minimum(I_bs / I_thr, 1.0).mean()),
        "inr_db_med": float(10.0 * np.log10(max(np.median(I_bs), 1e-300) / noise)),
        "cue_se": float(cue1.mean()), "cue_se_no_d2d": float(cue0.mean()),
        "cue_se_loss_pct": float(100.0 * (1.0 - cue1.mean() / max(cue0.mean(), 1e-300))),
        "cue_se_p5": float(np.percentile(cue1, 5)),
    }
    if return_arrays:
        return out, {"se_pair": se_pair, "I_bs": I_bs, "cue_se": cue1}
    return out


def violation_report(H: np.ndarray, Pm_raw: np.ndarray, cfg: dict, H_true: np.ndarray | None = None,
                     margin_db: float = 0.0) -> dict:
    """Frequency and magnitude of interference violations of a raw allocation and what
    the feasibility projection costs.

    The projection is computed with `H` (the CSI available to the device); violations
    and SE are measured on `H_true` (defaults to `H`, i.e. perfect CSI)."""
    Ht = H if H_true is None else H_true
    I_thr = float(cfg["I_thr_mw"])
    se0, I0 = per_sample_metrics(Ht, Pm_raw, cfg)
    Pp = project_feasible(H, Pm_raw, cfg, margin_db=margin_db)
    se1, I1 = per_sample_metrics(Ht, Pp, cfg)
    v0, v1 = I0 > I_thr, I1 > I_thr
    ex0 = 10.0 * np.log10(I0[v0] / I_thr) if v0.any() else np.zeros(1)
    ex1 = 10.0 * np.log10(I1[v1] / I_thr) if v1.any() else np.zeros(1)
    b, a = float(se0.mean()), float(se1.mean())
    # SE loss restricted to the realisations that actually needed the projection
    hit = v0.any(axis=1)
    loss_hit = float(100.0 * (1.0 - se1[hit].mean() / max(se0[hit].mean(), 1e-300))) if hit.any() else 0.0
    return {
        "viol_before": float(hit.mean()), "viol_chan_before": float(v0.mean()),
        "excess_db_mean": float(ex0.mean()), "excess_db_p95": float(np.percentile(ex0, 95)),
        "excess_db_max": float(ex0.max()),
        "se_before": b, "se_after": a, "se_loss_pct": float(100.0 * (1.0 - a / max(b, 1e-300))),
        "se_loss_pct_on_violating": loss_hit,
        "viol_after": float(v1.any(axis=1).mean()), "viol_chan_after": float(v1.mean()),
        "excess_db_max_after": float(ex1.max()),
    }


def device_postprocess_f32(H_used: np.ndarray, probs: np.ndarray, power: np.ndarray, cfg: dict,
                           guard: float = 1e-5, renorm: bool = True) -> np.ndarray:
    """Bit-faithful (single precision, sequential accumulation) emulation of the
    post-processing in mcu/e2e_sketch: the same statements in the same order.

        a_i^k <- a_i^k / sum_k a_i^k        (INT8 softmax rows do not sum to exactly 1)
        p_i   <- clip(p_i, 0, 1)
        pm    <- a * p
        I_k   <- P_M * sum_i pm_i^k * h_{C,i}^k              (float32)
        pm^k  <- pm^k * thr / I_k   if I_k > thr,   thr = I_thr * (1 - guard)

    `guard` absorbs single-precision round-off; guard=0 shows the raw finite-precision
    effect (violations of relative size ~1e-7).  Returns Pm[s,i,k] as float32."""
    return device_project_f32(H_used, device_raw_allocation_f32(probs, power, renorm), cfg, guard=guard)


def device_raw_allocation_f32(probs, power, renorm=True):
    """Dequantized output -> pre-projection allocation, as on the MCU."""
    f = np.float32
    a = probs.astype(f); p = np.clip(power.astype(f), f(0), f(1))
    S, N, K = a.shape
    if renorm:
        ssum = np.zeros((S, N), dtype=f)
        for k in range(K):
            ssum = (ssum + a[:, :, k]).astype(f)
        a = np.where(ssum[:, :, None] > 0, a / np.maximum(ssum[:, :, None], f(1e-30)), f(1.0 / K)).astype(f)
    return (a * p[:, :, None]).astype(f)


def device_project_f32(H_used: np.ndarray, Pm_raw: np.ndarray, cfg: dict, guard: float = 1e-5) -> np.ndarray:
    """The projection step of the device pipeline for ANY raw allocation Pm_raw[s,i,k]
    (network output, or water-filling / IWF computed on the MCU): single precision,
    sequential accumulation over the pairs, target I_thr * (1 - guard)."""
    f = np.float32
    pm = Pm_raw.astype(f)
    S, N, K = pm.shape
    g = np.transpose(H_used[:, :, :N, N].astype(f), (0, 2, 1))             # [S,i,k]
    thr = f(float(cfg["I_thr_mw"]) * (1.0 - guard)); tx_max = f(float(cfg["tx_max_mw"]))
    I = np.zeros((S, K), dtype=f)
    for i in range(N):                                                      # sequential, like the MCU loop
        I = (I + pm[:, i, :] * g[:, i, :]).astype(f)
    I = (I * tx_max).astype(f)
    scale = np.where(I > thr, thr / np.maximum(I, f(1e-37)), f(1.0)).astype(f)
    return (pm * scale[:, None, :]).astype(f)


def paired_bootstrap(x: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Paired comparison of two schemes evaluated on the SAME realisations.
    x, y: per-realisation scores [S].  Returns the mean difference (x - y), its
    (1-alpha) percentile-bootstrap confidence interval, and the relative gain in %."""
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    d = x - y; rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"diff": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "rel_gain_pct": float(100.0 * d.mean() / max(abs(y.mean()), 1e-300)),
            "significant": bool(lo > 0 or hi < 0)}
