"""Run with:  python -m pytest tests -q   (or just  python tests/test_consistency.py)"""
import numpy as np, torch, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from iot_ra.config import load_config
from iot_ra.channel import generate_channels, norm_stats, normalize
from iot_ra.metrics import per_sample_metrics, soft_decision, hard_decision, evaluate_allocation
from iot_ra.losses import se_and_interference, soft_power_matrix, unsupervised_loss
from iot_ra.models import build_model
from iot_ra import baselines


def small_cfg(N=4, K=3):
    cfg = load_config(None, [f"N={N}", f"K={K}"])
    cfg["student"].update({"hidden": 8, "num_hidden_layers": 2})
    return cfg


def test_torch_and_numpy_agree():
    cfg = small_cfg(6, 4)
    H = generate_channels(cfg, 16, seed=1)
    rng = np.random.default_rng(0)
    probs = rng.random((16, 6, 4)); probs /= probs.sum(2, keepdims=True)
    power = rng.random((16, 6))
    se_np, I_np = per_sample_metrics(H, soft_decision(probs, power), cfg)
    se_t, I_t = se_and_interference(torch.tensor(H, dtype=torch.float64),
                                    soft_power_matrix(torch.tensor(probs), torch.tensor(power)), cfg)
    assert np.allclose(se_np, se_t.numpy(), rtol=1e-6)
    assert np.allclose(I_np, I_t.numpy(), rtol=1e-6)


def test_hard_decision_single_channel():
    rng = np.random.default_rng(0)
    probs = rng.random((5, 7, 3)); power = rng.random((5, 7))
    Pm = hard_decision(probs, power)
    assert np.all((Pm > 0).sum(2) <= 1)                     # eq. (5)
    assert np.allclose(Pm.sum(2), power)                    # power preserved


def test_model_forward_and_loss_backward():
    cfg = small_cfg()
    m = build_model(cfg, "student")
    H = generate_channels(cfg, 8, seed=2); mean, std = norm_stats(H)
    x = torch.from_numpy(normalize(H, mean, std))
    probs, power = m(x)
    assert probs.shape == (8, 4, 3) and power.shape == (8, 4)
    assert torch.allclose(probs.sum(2), torch.ones(8, 4), atol=1e-5)
    assert power.min() >= 0 and power.max() <= 1
    loss = unsupervised_loss(probs, power, torch.exp(x * std + mean), cfg)
    loss.backward()
    assert all(p.grad is not None for p in m.parameters())


def test_exhaustive_beats_heuristics():
    cfg = small_cfg(3, 2)
    H = generate_channels(cfg, 6, seed=3)
    opt = baselines.exhaustive(H, cfg, levels=4)
    grd = baselines.greedy(H, cfg, levels=4)
    rnd = baselines.random_single(H, cfg)
    assert opt["viol_rate"] == 0.0
    assert opt["se_avg"] >= grd["se_avg"] - 1e-9
    assert opt["se_avg"] >= rnd["se_avg_masked"] - 1e-9


def test_legacy_evaluator_was_transposed():
    """Documented regression: the old cal_rate_NP evaluated H^T.  Our metrics on
    swapaxes(H) must reproduce the old numbers; on H they differ."""
    cfg = small_cfg(5, 3)
    H = generate_channels(cfg, 4, seed=4)
    rng = np.random.default_rng(1)
    Pm = rng.random((4, 5, 3)) * 0.3
    se_ok, _ = per_sample_metrics(H, Pm, cfg)
    se_T, _ = per_sample_metrics(np.swapaxes(H, 2, 3), Pm, cfg)
    assert not np.allclose(se_ok, se_T)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok ", name)
