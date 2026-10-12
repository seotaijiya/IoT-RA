"""Synthetic CSI generation for the multi-channel D2D underlay.

Tensor layout (kept identical to the original code so that old checkpoints and
the MCU pre-processing stay valid):

    H[s, k, j, i]  = channel gain from transmitter j to receiver i on channel k

with  j, i in {0..N-1} the D2D pairs, j = N the CUE of channel k (as a
transmitter) and i = N the base station (as a receiver).  So

    H[s, k, i, i]   desired link of pair i
    H[s, k, j, i]   D2D-to-D2D interference, j != i
    H[s, k, N, i]   CUE -> D2D receiver i
    H[s, k, j, N]   D2D transmitter j -> BS

NOTE: the original numpy evaluator (`cal_rate_NP`) indexed this tensor as if
rows were receivers, i.e. it evaluated the transposed channel.  `metrics.py`
in this package uses the layout above consistently with the torch loss.
"""
from __future__ import annotations
import numpy as np


def _rx_offsets(rng: np.random.Generator, n: int, radius: float) -> np.ndarray:
    """Uniform in a disc of `radius` (rejection sampling in a square), vectorised."""
    out = np.empty((n, 2))
    todo = np.arange(n)
    while todo.size:
        cand = radius * (2.0 * rng.random((todo.size, 2)) - 1.0)
        ok = np.linalg.norm(cand, axis=1) <= radius
        out[todo[ok]] = cand[ok]
        todo = todo[~ok]
    return out


def sample_topology(rng, S: int, N: int, K: int, area: float, d2d_max: float):
    """Returns tx_loc [S,N,2], rx_loc [S,N+1,2] (last = BS at origin), cue_loc [S,K,2]."""
    half = area / 2.0
    tx = area * (rng.random((S, N, 2)) - 0.5)
    rx = np.zeros((S, N + 1, 2))
    # receiver = tx + offset, offset uniform in a disc, re-drawn until inside the area
    flat_tx = tx.reshape(-1, 2)
    off = _rx_offsets(rng, flat_tx.shape[0], d2d_max)
    pos = flat_tx + off
    bad = np.abs(pos).max(axis=1) > half
    while bad.any():
        off_b = _rx_offsets(rng, int(bad.sum()), d2d_max)
        pos[bad] = flat_tx[bad] + off_b
        bad = np.abs(pos).max(axis=1) > half
    rx[:, :N] = pos.reshape(S, N, 2)
    cue = area * (rng.random((S, K, 2)) - 0.5)
    return tx, rx, cue


def generate_channels(cfg: dict, S: int, seed: int | None = None, dtype=np.float32) -> np.ndarray:
    """Generate S CSI realisations -> H[S, K, N+1, N+1] in linear scale (mW/mW)."""
    rng = np.random.default_rng(seed)
    N, K = int(cfg["N"]), int(cfg["K"])
    tx, rx, cue = sample_topology(rng, S, N, K, float(cfg["area_m"]), float(cfg["d2d_max_dist_m"]))

    H = np.empty((S, K, N + 1, N + 1), dtype=dtype)
    # D2D tx (N) -> all receivers (N+1): identical geometry on every channel
    d_d2d = np.linalg.norm(tx[:, :, None, :] - rx[:, None, :, :], axis=-1)      # [S, N(tx), N+1(rx)]
    for k in range(K):
        d_cue = np.linalg.norm(cue[:, k, None, :] - rx, axis=-1)                # [S, N+1(rx)]
        d = np.concatenate([d_d2d, d_cue[:, None, :]], axis=1)                  # [S, N+1(tx), N+1(rx)]
        d = np.maximum(d, float(cfg["min_dist_m"]))
        pl_db = -float(cfg["pl_const_db"]) - float(cfg["pl_slope_db"]) * np.log10(d)
        fading = 0.5 * (rng.standard_normal(d.shape) ** 2 + rng.standard_normal(d.shape) ** 2)  # Exp(1)
        H[:, k] = np.maximum(10.0 ** (pl_db / 10.0) * fading, 1e-30)
    return H


# ---- normalisation -----------------------------------------------------------
# The network input is  (ln H - mean) / std  with ONE scalar mean/std computed on
# the training set.  These two numbers are part of the model and are saved with
# every checkpoint and written into the MCU header.

def norm_stats(H: np.ndarray) -> tuple[float, float]:
    logH = np.log(H.astype(np.float64) + 1e-30)
    return float(logH.mean()), float(logH.std())


def normalize(H: np.ndarray, mean: float, std: float) -> np.ndarray:
    return ((np.log(H + 1e-30) - mean) / std).astype(np.float32)
