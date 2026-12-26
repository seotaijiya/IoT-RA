"""Model complexity estimates and channel reporting costs."""
from __future__ import annotations
from pathlib import Path
import yaml

_PKG_DIR = Path(__file__).resolve().parent.parent


def arch_counts(N: int, K: int, spec: dict) -> dict:
    """Parameter / MAC / activation sizes of AllocNet(N, K, spec) (see models.py)."""
    L = int(spec["num_hidden_layers"]); h = int(spec["hidden"])
    in_dim = K * (N + 1) ** 2
    dims = [in_dim] + [h] * L
    w = sum(dims[i] * dims[i + 1] for i in range(L)); b = L * h
    w_heads = h * N * K + h * N; b_heads = N * K + N
    bn = 2 * h * (L - 1) if spec.get("batchnorm", False) else 0          # folded into the FC at export
    macs = w + w_heads
    return {
        "in_dim": in_dim, "hidden": h, "layers": L, "out_dim": N * K + N,
        "weights": w + w_heads, "biases": b + b_heads, "bn_params": bn,
        "params": w + w_heads + b + b_heads + bn,                         # = AllocNet.num_params()
        "params_deployed": w + w_heads + b + b_heads,                     # after BN folding
        "macs": macs, "flops": 2 * macs,
        "act_sizes": [in_dim] + [h] * L + [N * K, N],                     # elements per activation tensor
    }


def flatbuffer_bytes_estimate(c: dict, precision: str, overhead: int | None = None) -> int:
    """FP32: 4 bytes per weight and bias.  INT8: 1 byte per weight, 4 per (int32) bias.
    `overhead` = schema, tensor/operator tables, quantisation parameters (a few kB)."""
    if precision == "fp32":
        return 4 * (c["weights"] + c["biases"]) + (4200 if overhead is None else overhead)
    if precision == "int8":
        return c["weights"] + 4 * c["biases"] + (5200 if overhead is None else overhead)
    raise ValueError(precision)


def arena_bytes_estimate(c: dict, precision: str, N: int, K: int, overhead: int = 3000) -> int:
    """Peak of the TFLM arena for the exported chain
        input -> FC ... FC -> {FC -> RESHAPE -> SOFTMAX , FC (-> hard-sigmoid ops)}.
    TFLM plans buffers so that a tensor lives from the op that writes it to the last op
    that reads it; for a chain the peak is the largest sum of "tensors alive together".
    `overhead` covers the interpreter's persistent structures (measured: a few kB)."""
    e = 4 if precision == "fp32" else 1
    a = c["act_sizes"]; L = c["layers"]; h = c["hidden"]; nk, n = N * K, N
    alive = [a[i] + a[i + 1] for i in range(L)]                           # FC i: input + output
    alive += [h + nk, h + nk + n, 2 * nk + n]                             # heads, then softmax in/out + power
    return e * max(alive) + overhead


def pre_post_ops(N: int, K: int) -> dict:
    """Scalar operations outside the network, per decision."""
    in_dim = K * (N + 1) ** 2
    return {"pre_log_norm_quant": in_dim,            # one logf + one multiply-add (+ round) per gain
            "post_dequant": N * K + N,
            "post_alloc_mul": N * K,                 # a_i^k * p_i
            "post_proj_macs": 2 * N * K,             # I_k accumulation + scaling
            "post_proj_div": K}


def heuristic_ops(N: int, K: int, iwf_iters: int = 20) -> dict:
    """Floating-point operations of the heuristics (before the common projection): what the
    MCU has to execute instead of the network.  Unlike the INT8 network these are float
    operations (software floating point on a Cortex-M0+)."""
    return {"wf_div": N * K, "wf_sort_elems": N * K, "wf_gains_needed": 2 * N * K,
            "iwf_macs": iwf_iters * N * N * K, "iwf_div": iwf_iters * N * K, "iwf_gains_needed": K * (N * N + N)}


def model_row(N: int, K: int, spec: dict, measured: dict | None = None) -> dict:
    """One table row.  `measured` may hold {"fp32_bytes", "int8_bytes", "fp32_arena", "int8_arena"}."""
    c = arch_counts(N, K, spec); measured = measured or {}
    row = {"N": N, "K": K, "hidden": c["hidden"], "layers": c["layers"], "in_dim": c["in_dim"], "out_dim": c["out_dim"],
           "params": c["params"], "params_deployed": c["params_deployed"], "macs": c["macs"], "flops": c["flops"]}
    for prec in ("fp32", "int8"):
        row[f"{prec}_bytes_est"] = flatbuffer_bytes_estimate(c, prec)
        row[f"{prec}_bytes"] = measured.get(f"{prec}_bytes", row[f"{prec}_bytes_est"])
        row[f"{prec}_arena_est"] = arena_bytes_estimate(c, prec, N, K)
        row[f"{prec}_arena"] = measured.get(f"{prec}_arena", row[f"{prec}_arena_est"])
    return row


# ---- boards -------------------------------------------------------------------
def csi_overhead(N: int, K: int, bits_per_gain: int = 8, phy_rate_bps: float = 1e6, header_bits: int = 0,
                 include_cue_bs_gain: bool = True) -> dict:
    """Size and air time of one full CSI report to the node that runs the network.
    The network input holds K (N+1)^2 gains (K (N^2 + 2N) without the CUE->BS gains)."""
    n = K * (N + 1) ** 2 if include_cue_bs_gain else K * (N * N + 2 * N)
    bits = n * bits_per_gain + header_bits
    return {"gains": n, "bits": bits, "bytes": bits / 8.0, "airtime_ms": 1e3 * bits / phy_rate_bps,
            "decision_bits": (N * K + N) * bits_per_gain,
            "decision_airtime_ms": 1e3 * (N * K + N) * bits_per_gain / phy_rate_bps}


def coherence_time_ms(carrier_hz: float, speed_mps: float) -> float:
    """T_c ~ 0.423 / f_D (Rappaport), f_D = v f_c / c."""
    fd = speed_mps * carrier_hz / 299792458.0
    return 1e3 * 0.423 / max(fd, 1e-12)
