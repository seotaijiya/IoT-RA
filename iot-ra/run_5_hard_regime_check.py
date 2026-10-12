"""STEP 5 - Where does the hard (single-channel, argmax) decision break down?

Starts from the setting of Lee & Schober, TWC 2022 (N=K=3, 100 m area, TX-RX <= 30 m,
P_M = 23 dBm) and moves one axis at a time toward the setting of this paper
(N=20, K=10, 200 m, TX-RX <= 200 m, 30 dBm).  For every regime it trains one small
network per training method and reports, on a common test set:

    soft SE        a*p   (multi-channel power split, model A)
    hard SE        onehot(argmax a)*p  (single channel, model B)      <- what the TWC paper reports
    hard+proj SE   hard after the feasibility projection (0 % violation)
    SE_masked      hard SE with violating samples counted as 0   (TWC convention)
    viol           violation rate
    exhaustive     single-channel grid optimum (N <= 4 only), greedy single-channel heuristic,
    instance_opt   per-instance optimum of the continuous (model-A) problem

Training methods:
    soft       current recipe, entropy lambda2 = 0.1
    binarize   TWC-style penalty  -sum|a-0.5|^kappa  with weight BIN_LAM (no entropy)
    gumbel     Gumbel-softmax with temperature annealing (no entropy)
    ct_soft    supervised coarse tuning on exhaustive-search labels (TWC "CT"), then the
               soft recipe as fine tuning  -- only when N <= CT_MAX_N

Edit the constants, right-click -> Run.  Results: runs/regime_check/regime_check.csv
Time on a GPU: a few minutes per regime with the defaults below.
"""
import sys, time, csv, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch
from iot_ra.config import load_config
from iot_ra.channel import generate_channels, norm_stats, normalize
from iot_ra.models import build_model
from iot_ra.losses import unsupervised_loss
from iot_ra.metrics import evaluate_outputs
from iot_ra import baselines
from iot_ra.train import set_tau, predict, set_seed

# ----------------------------------------------------------------------------- settings
REGIMES = [
    # name,            N,  K, area, d2d_max, P_dBm
    ("TWC: N3K3 30m 23dBm",   3,  3, 100.0,  30.0, 23),
    ("N3K3 200m/200m 30dBm",  3,  3, 200.0, 200.0, 30),   # our geometry, TWC size
    ("N6K4 200m 30dBm",       6,  4, 200.0, 200.0, 30),
    ("N10K10 200m 30dBm",    10, 10, 200.0, 200.0, 30),
    ("N20K10 200m 30dBm",    20, 10, 200.0, 200.0, 30),   # this paper
]
METHODS = ["soft", "binarize", "gumbel", "ct_soft"]
HIDDEN, LAYERS = 128, 4          # network used for every method (student architecture)
EPOCHS, SAMPLES, BATCH, LR = 300, 50000, 2048, 5e-4
TEST_SAMPLES, SEED = 1000, 2026
BIN_LAM, BIN_KAPPA = 1.0, 1.0    # TWC used 15 with summed losses; our losses are means -> ~1 is comparable
CT_MAX_N, CT_SAMPLES, CT_EPOCHS, EXH_LEVELS = 4, 2000, 100, 8   # coarse tuning (exhaustive labels)
RUN_INSTANCE_OPT = True
OUT = Path("runs/regime_check"); OUT.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def make_cfg(N, K, area, d2d, P_dBm, method):
    mw = 10 ** ((P_dBm - 30) / 10)
    cfg = load_config(None, [f"N={N}", f"K={K}", f"area_m={area}", f"d2d_max_dist_m={d2d}",
                             f"tx_max_mw={mw}", f"cue_power_mw={mw}", f"student.hidden={HIDDEN}",
                             f"student.num_hidden_layers={LAYERS}", f"train.epochs={EPOCHS}"])
    t = cfg["train"]
    if method == "soft" or method == "ct_soft":
        t["lam"] = [1.0, 0.5, 0.1]
    elif method == "binarize":
        t["lam"] = [1.0, 0.5, 0.0]; t["bin_lam"] = BIN_LAM; t["bin_kappa"] = BIN_KAPPA
    elif method == "gumbel":
        t["lam"] = [1.0, 0.5, 0.0]; t["decision"] = "gumbel_anneal"; t["tau_end"] = 0.05
    return cfg


def coarse_tune(model, cfg, mean, std, log):
    """Supervised CT on exhaustive single-channel labels (TWC 2022, Sec. IV-A)."""
    H = generate_channels(cfg, CT_SAMPLES, seed=SEED + 11)
    t0 = time.time(); _, Pm = baselines.exhaustive(H, cfg, levels=EXH_LEVELS, return_alloc=True)
    log(f"    CT labels: exhaustive on {CT_SAMPLES} samples took {time.time()-t0:.0f}s")
    x = torch.from_numpy(normalize(H, mean, std)).to(dev)
    chan = torch.from_numpy(Pm.argmax(2)).to(dev)                     # [S,N]
    pow_ = torch.from_numpy(Pm.sum(2).astype(np.float32)).to(dev)     # [S,N] fraction of P_M
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(CT_EPOCHS):
        model.train(); perm = torch.randperm(x.shape[0], device=dev)
        for i in range(0, x.shape[0], 512):
            idx = perm[i:i + 512]; opt.zero_grad()
            probs, power = model(x[idx])
            ce = torch.nn.functional.nll_loss(torch.log(probs + 1e-9).reshape(-1, probs.shape[2]), chan[idx].reshape(-1))
            loss = ce + torch.nn.functional.mse_loss(power, pow_[idx])
            loss.backward(); opt.step()
    return model


def train_one(cfg, method, mean, std, log):
    set_seed(int(cfg["train"]["seed"]))
    model = build_model(cfg, "student").to(dev)
    if method == "ct_soft":
        if cfg["N"] > CT_MAX_N:
            return None
        coarse_tune(model, cfg, mean, std, log)
    H = generate_channels(cfg, SAMPLES, seed=SEED + 1)
    x = torch.from_numpy(normalize(H, mean, std)).to(dev); del H
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for ep in range(1, EPOCHS + 1):
        set_tau(cfg, ep); model.train()
        perm = torch.randperm(x.shape[0], device=dev)
        for i in range(0, x.shape[0], BATCH):
            xb = x[perm[i:i + BATCH]]; Hb = torch.exp(xb * std + mean)
            opt.zero_grad(); probs, power = model(xb)
            unsupervised_loss(probs, power, Hb, cfg).backward(); opt.step()
    return model


def main():
    rows = []
    for name, N, K, area, d2d, P in REGIMES:
        print(f"\n===== {name} =====", flush=True)
        cfg0 = make_cfg(N, K, area, d2d, P, "soft")
        mean, std = norm_stats(generate_channels(cfg0, 20000, seed=SEED + 7))
        H = generate_channels(cfg0, TEST_SAMPLES, seed=SEED)
        x = normalize(H, mean, std)
        log = lambda s: print(s, flush=True)

        # ---- references
        ref = {}
        if N <= 4:
            t0 = time.time(); ref["exhaustive_single_channel"] = baselines.exhaustive(H, cfg0, levels=EXH_LEVELS)
            log(f"  exhaustive ({EXH_LEVELS} power levels) took {time.time()-t0:.0f}s")
        ref["greedy_single_channel"] = baselines.greedy(H, cfg0, levels=11)
        ref["uniform_split_full_power"] = baselines.uniform_split(H, cfg0)
        if RUN_INSTANCE_OPT:
            ref["instance_opt_modelA"] = baselines.instance_opt(H, cfg0, steps=300, restarts=3, device=dev)
        for k, m in ref.items():
            rows.append(dict(regime=name, N=N, K=K, d2d=d2d, P_dBm=P, method=k, soft_SE="", hard_SE=round(m["se_avg"], 4),
                             hardproj_SE="", SE_masked=round(m["se_avg_masked"], 4), viol=round(m["viol_rate"], 4)))
            log(f"  {k:28s} SE={m['se_avg']:.3f} viol={100*m['viol_rate']:.1f}%")

        # ---- learned
        for method in METHODS:
            cfg = make_cfg(N, K, area, d2d, P, method)
            t0 = time.time(); model = train_one(cfg, method, mean, std, log)
            if model is None:
                continue
            probs, power = predict(model, x, torch.device(dev))
            m = evaluate_outputs(H, probs, power, cfg)
            r = dict(regime=name, N=N, K=K, d2d=d2d, P_dBm=P, method=method,
                     soft_SE=round(m["soft"]["se_avg"], 4), hard_SE=round(m["hard"]["se_avg"], 4),
                     hardproj_SE=round(m["hard_proj"]["se_avg"], 4), SE_masked=round(m["hard"]["se_avg_masked"], 4),
                     viol=round(m["hard"]["viol_rate"], 4), peak=round(float(probs.max(2).mean()), 3))
            rows.append(r)
            opt_ref = ref.get("exhaustive_single_channel", ref["greedy_single_channel"])["se_avg"]
            log(f"  {method:10s} soft={r['soft_SE']:.3f}  hard={r['hard_SE']:.3f} ({100*r['hard_SE']/opt_ref:.0f}% of single-ch ref)"
                f"  masked={r['SE_masked']:.3f}  viol={100*r['viol']:.1f}%  peak={r['peak']}  [{(time.time()-t0)/60:.1f} min]")

    keys = ["regime", "N", "K", "d2d", "P_dBm", "method", "soft_SE", "hard_SE", "hardproj_SE", "SE_masked", "viol", "peak"]
    with open(OUT / "regime_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"\n-> {OUT/'regime_check.csv'}")


if __name__ == "__main__":
    main()
