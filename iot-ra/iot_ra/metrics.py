"""Numpy evaluation of an allocation.  Single source of truth for 'what SE means'.

An allocation is a per-sample power matrix  Pm[s, i, k]  (fraction of tx_max
that D2D pair i spends on channel k).  Two ways to build it from network outputs
(probs[s,i,k] in a simplex over k, power[s,i] in [0,1]):

    soft:  Pm = probs * power[..., None]      (training-time relaxation; a pair
                                               transmits on several channels)
    hard:  Pm = onehot(argmax_k probs) * power (what is deployed; eq. (4)-(5))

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


def project_feasible(H: np.ndarray, Pm: np.ndarray, cfg: dict) -> np.ndarray:
    """Deployable post-processing: on every channel k where the D2D interference at
    the BS exceeds I_thr, scale all D2D powers on that channel by I_thr / I_k.
    Needs only the CSI the device already has (h_{C,i}) and guarantees I_k <= I_thr.
    Costs O(N K) multiplications on the MCU."""
    S, K, M, _ = H.shape; N = M - 1
    tx_max = float(cfg["tx_max_mw"]); I_thr = float(cfg["I_thr_mw"])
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
    I_bs = interf[:, :, N]                              # [S,K]  D2D interference at the BS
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
