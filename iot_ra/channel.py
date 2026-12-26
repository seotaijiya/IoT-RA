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


def generate_channels(cfg: dict, S: int, seed: int | None = None, dtype=np.float32,
                      return_large_scale: bool = False):
    """Generate S CSI realisations -> H[S, K, N+1, N+1] in linear scale (mW/mW).

    Optional propagation keys in cfg (all absent/zero by default, in which case the
    output is bit-identical to the original generator for the same seed):
        shadow_std_db   log-normal shadowing per link (constant over channels for links
                        from a D2D transmitter, independent per channel for CUE links)
        rician_k_db     Rician K-factor (dB) of the DIRECT D2D links (i -> i); the
                        interference and cellular links stay Rayleigh
    Shadowing uses its own random stream, so topology and small-scale fading of a
    given seed are unchanged when it is switched on (paired comparisons).
    With return_large_scale=True also returns L (path loss x shadowing, same shape)."""
    rng = np.random.default_rng(seed)
    N, K = int(cfg["N"]), int(cfg["K"])
    tx, rx, cue = sample_topology(rng, S, N, K, float(cfg["area_m"]), float(cfg["d2d_max_dist_m"]))
    sh_std = float(cfg.get("shadow_std_db", 0.0) or 0.0)
    kr_db = cfg.get("rician_k_db", None)
    rng_sh = np.random.default_rng(None if seed is None else [int(seed), 9173]) if sh_std > 0 else None
    sh_d2d = sh_std * rng_sh.standard_normal((S, N, N + 1)) if rng_sh is not None else 0.0

    H = np.empty((S, K, N + 1, N + 1), dtype=dtype)
    L = np.empty((S, K, N + 1, N + 1), dtype=np.float64) if return_large_scale else None
    # D2D tx (N) -> all receivers (N+1): identical geometry on every channel
    d_d2d = np.linalg.norm(tx[:, :, None, :] - rx[:, None, :, :], axis=-1)      # [S, N(tx), N+1(rx)]
    for k in range(K):
        d_cue = np.linalg.norm(cue[:, k, None, :] - rx, axis=-1)                # [S, N+1(rx)]
        d = np.concatenate([d_d2d, d_cue[:, None, :]], axis=1)                  # [S, N+1(tx), N+1(rx)]
        d = np.maximum(d, float(cfg["min_dist_m"]))
        pl_db = -float(cfg["pl_const_db"]) - float(cfg["pl_slope_db"]) * np.log10(d)
        if rng_sh is not None:
            pl_db = pl_db + np.concatenate([sh_d2d, sh_std * rng_sh.standard_normal((S, 1, N + 1))], axis=1)
        g_re = rng.standard_normal(d.shape); g_im = rng.standard_normal(d.shape)
        fading = 0.5 * (g_re ** 2 + g_im ** 2)                                  # Exp(1)
        if kr_db is not None:
            kr = 10.0 ** (float(kr_db) / 10.0)
            los, sc = np.sqrt(kr / (kr + 1.0)), np.sqrt(0.5 / (kr + 1.0))
            ric = (los + sc * g_re) ** 2 + (sc * g_im) ** 2                     # unit mean power
            ii = np.arange(N)
            fading[:, ii, ii] = ric[:, ii, ii]
        gain = 10.0 ** (pl_db / 10.0)
        H[:, k] = np.maximum(gain * fading, 1e-30)
        if L is not None:
            L[:, k] = gain
    return (H, L) if return_large_scale else H


# ---- imperfect / outdated / quantised CSI -------
def imperfect_csi(H: np.ndarray, L: np.ndarray, rho: float, seed: int | None = None) -> np.ndarray:
    """CSI available to the device when the true channel is H.

    The small-scale coefficient kappa (|kappa|^2 = H / L) and the one the device holds
    are jointly Gaussian with correlation rho; the large-scale gain L is known:
        kappa_obs = rho * kappa + sqrt(1 - rho^2) * e,   e ~ CN(0, 1)
    rho = sqrt(1 - NMSE)           -> channel-estimation error (`rho_from_nmse_db`)
    rho = J0(2 pi f_D tau)         -> outdated CSI (`rho_from_doppler`)
    rho = 1 returns H unchanged.  Applied to every link, including CUE and BS links."""
    if rho >= 1.0:
        return H.copy()
    rng = np.random.default_rng(seed)
    amp = np.sqrt(H.astype(np.float64) / L)
    s = np.sqrt(max(1.0 - rho * rho, 0.0) / 2.0)
    re = rho * amp + s * rng.standard_normal(H.shape)
    im = s * rng.standard_normal(H.shape)
    return np.maximum(L * (re * re + im * im), 1e-30).astype(H.dtype)


def rho_from_nmse_db(nmse_db: float) -> float:
    return float(np.sqrt(max(1.0 - 10.0 ** (nmse_db / 10.0), 0.0)))


def rho_from_doppler(fd_hz: float, delay_s: float) -> float:
    """Jakes correlation J0(2 pi f_D tau), evaluated by quadrature (no scipy needed)."""
    x = 2.0 * np.pi * fd_hz * delay_s
    th = np.linspace(0.0, np.pi, 4001)
    return float(np.trapezoid(np.cos(x * np.sin(th)), th) / np.pi) if hasattr(np, "trapezoid") \
        else float(np.trapz(np.cos(x * np.sin(th)), th) / np.pi)


def quantize_csi(H: np.ndarray, bits: int, mean: float, std: float, span: float = 6.0) -> np.ndarray:
    """Limited-feedback CSI: the normalised log-gain (ln H - mean) / std is clipped to
    [-span, span] and uniformly quantised with 2^bits levels (what a coordinator would
    send per gain).  Returns the dequantised gains.

    span = 6 standard deviations (about +/- 70 dB around the mean gain) keeps the strongest
    links unclipped -- a transmitter a few metres from the BS is exactly the case in which
    the projection matters; with span = 4 its gain saturates and the projection under-scales."""
    x = np.clip((np.log(H.astype(np.float64) + 1e-30) - mean) / std, -span, span)
    step = 2.0 * span / (2 ** int(bits) - 1)
    xq = np.round((x + span) / step) * step - span
    return np.exp(xq * std + mean).astype(H.dtype)


# ---- normalisation -----------------------------------------------------------
# The network input is  (ln H - mean) / std  with ONE scalar mean/std computed on
# the training set.  These two numbers are part of the model and are saved with
# every checkpoint and written into the MCU header.

def norm_stats(H: np.ndarray) -> tuple[float, float]:
    logH = np.log(H.astype(np.float64) + 1e-30)
    return float(logH.mean()), float(logH.std())


def normalize(H: np.ndarray, mean: float, std: float, floor: float | None = None) -> np.ndarray:
    x = ((np.log(H + 1e-30) - mean) / std).astype(np.float32)
    return x if floor is None else np.maximum(x, np.float32(floor))


# ---- variable load without retraining -----------
# A network built for N pairs serves any subset of active pairs: every gain that
# involves an inactive pair is replaced by GAIN_OFF (physically: the pair neither
# transmits nor is interfered with), and the normalised input is clipped at
# `input_floor` so that "inactive" is one in-range input value (INT8 friendly).
GAIN_OFF = 1e-30


def sample_activity(S: int, N: int, frac_range, seed: int | None = None) -> np.ndarray:
    """active[s,i] (bool): per realisation the active share is uniform in frac_range,
    at least one pair is active."""
    rng = np.random.default_rng(seed)
    lo, hi = (frac_range, frac_range) if np.isscalar(frac_range) else frac_range
    q = lo + (hi - lo) * rng.random((S, 1))
    act = rng.random((S, N)) < q
    act[np.arange(S), rng.integers(0, N, S)] = True
    return act


def apply_activity(H: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Zero (GAIN_OFF) every gain from an inactive transmitter or to an inactive receiver."""
    S, K, M, _ = H.shape; N = M - 1
    off = np.zeros((S, M), dtype=bool); off[:, :N] = ~active
    mask = off[:, None, :, None] | off[:, None, None, :]
    return np.where(mask, np.asarray(GAIN_OFF, dtype=H.dtype), H)


def sub_instance(H: np.ndarray, n_active: int) -> np.ndarray:
    """The n_active-pair problem contained in H: pairs 0..n_active-1 plus the CUE/BS index.
    Because the pairs are i.i.d., this has exactly the distribution of an n_active-pair draw."""
    N = H.shape[2] - 1
    idx = np.r_[np.arange(n_active), N]
    return H[:, :, idx][:, :, :, idx]


# ---- training data on the GPU (revision: data regeneration dominated the training time) -----------
def generate_normalized_torch(cfg: dict, S: int, seed: int, mean: float, std: float, device, chunk: int = 25000):
    """Normalised network input x[S, K, N+1, N+1] = (ln H - mean) / std, generated directly on
    `device` with torch.  Same model and same distribution as generate_channels() + normalize()
    (uniform transmitters, receiver uniform in a disc and inside the cell, path loss, Rayleigh
    fading, distance floor), but a different random stream: use it for TRAINING data only;
    validation / test sets stay with the numpy generator so that they remain reproducible.
    Shadowing / Rician options are not supported here (the caller falls back to numpy)."""
    import math, torch
    N, K = int(cfg["N"]), int(cfg["K"])
    area, dmax, dmin = float(cfg["area_m"]), float(cfg["d2d_max_dist_m"]), float(cfg["min_dist_m"])
    half = area / 2.0
    c0 = -float(cfg["pl_const_db"]) * math.log(10.0) / 10.0             # ln-gain = c0 + c1 * ln(d)
    c1 = -float(cfg["pl_slope_db"]) / 10.0
    g = torch.Generator(device=device).manual_seed(int(seed))
    x = torch.empty((S, K, N + 1, N + 1), dtype=torch.float32, device=device)

    def rnd(*shape):
        return torch.rand(shape, generator=g, device=device, dtype=torch.float64)

    for s0 in range(0, S, chunk):
        n = min(chunk, S - s0)
        tx = area * (rnd(n, N, 2) - 0.5)
        txf = tx.reshape(-1, 2)

        def offsets(m):                                                  # uniform in a disc of radius dmax
            r = dmax * torch.sqrt(rnd(m)); th = 2.0 * math.pi * rnd(m)
            return torch.stack([r * torch.cos(th), r * torch.sin(th)], dim=1)

        pos = txf + offsets(txf.shape[0])
        bad = pos.abs().amax(dim=1) > half
        while bool(bad.any()):                                           # receiver must lie inside the cell
            pos[bad] = txf[bad] + offsets(int(bad.sum()))
            bad = pos.abs().amax(dim=1) > half
        rx = torch.zeros((n, N + 1, 2), dtype=torch.float64, device=device)   # last receiver = BS at the origin
        rx[:, :N] = pos.reshape(n, N, 2)
        cue = area * (rnd(n, K, 2) - 0.5)
        d_d2d = (tx[:, :, None, :] - rx[:, None, :, :]).norm(dim=-1)          # [n, N(tx), N+1(rx)]
        for k in range(K):
            d_cue = (cue[:, k, None, :] - rx).norm(dim=-1)                     # [n, N+1]
            d = torch.cat([d_d2d, d_cue[:, None, :]], dim=1).clamp_min(dmin)
            fading = torch.empty(d.shape, dtype=torch.float64, device=device).exponential_(1.0, generator=g)
            ln_h = (c0 + c1 * torch.log(d) + torch.log(fading.clamp_min(1e-300))).clamp_min(math.log(1e-30))
            x[s0:s0 + n, k] = ((ln_h - mean) / std).to(torch.float32)
    return x
