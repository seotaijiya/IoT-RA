"""Score every run under one or more directories -- and the non-learning references --
on shared test sets, with per-user and aggregate metrics.

    python scripts/collect_extended.py runs/default --samples 5000 --seed 20270112 --no-tflite \
           --refs equal_power waterfilling iwf wmmse --out runs/revision/default

Writes <out>.csv (one row per scheme / precision / run) and <out>.npz (per-realisation
and per-pair SE of every row, for CDFs and paired tests; row r is stored under
"se_pair_<r>", "se_real_<r>" and "cue_se_<r>", see the "row" column of the CSV).

Decision rule: the deployed one of the paper, i.e. the network's a*p followed by the
feasibility projection (Remark 2).  Columns:

  se_avg, se_p5, se_p50, se_starved, jain, power_frac, ee, chan_eff, chan_used   after projection
  cue_se, cue_se_no_d2d, cue_se_loss_pct, cue_se_p5, budget_util, inr_db_med      cellular side
  se_raw, viol_before, viol_chan_before, excess_db_mean/p95/max, se_loss_pct,
  se_loss_pct_on_violating                                                        raw output vs projection
  dev_se, dev_viol_after, dev_viol_after_noguard, dev_excess_db_noguard,
  dev_row_sum_err, dev_p_max                                                      single-precision device pipeline
  pct_wmmse                                                                       % of the WMMSE reference (if run)
  pct_best_opt                                                                    % of the better of WMMSE / PGD
  ms_per_sample                                                                   PC run time of a reference scheme

Runs that share the system parameters share one test set (same seed), so rows are
paired realisation by realisation.
"""
import argparse, csv, hashlib, json, math, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import yaml
from iot_ra.channel import generate_channels, normalize
from iot_ra.metrics import (soft_decision, project_feasible, extended_metrics, violation_report,
                            device_postprocess_f32, device_raw_allocation_f32, finalize_allocation, per_sample_metrics)

SYSTEM_KEYS = ("N", "K", "area_m", "d2d_max_dist_m", "min_dist_m", "pl_slope_db", "pl_const_db", "tx_max_mw",
               "cue_power_mw", "noise_mw", "I_thr_mw", "shadow_std_db", "rician_k_db")
META = ["row", "root", "run", "scheme", "role", "strategy", "precision", "seed", "N", "K", "P_dBm", "I_thr_mw",
        "hidden", "layers", "params", "beta", "beta_teacher", "distill_norm", "distill_target", "kd_until", "lam2", "epochs", "regen_every", "penalty_norm", "project_in_loss", "lr"]


def system_key(cfg):
    return tuple(cfg.get(k) for k in SYSTEM_KEYS)


def p_dbm(cfg):
    """Power in dBm for input in mW."""
    return round(10 * math.log10(cfg["tx_max_mw"]))


def score(H, Pm_raw, cfg, guard=1e-5, probs=None, power=None):
    """All metrics of one allocation.  Returns (row dict, arrays dict)."""
    # Raw network outputs may not sum to one after INT8 dequantization.
    # Report that separately; primary metrics use the deployed pipeline.
    original = np.asarray(Pm_raw, dtype=np.float64)
    raw = device_raw_allocation_f32(probs, power) if probs is not None else original
    Pp = device_postprocess_f32(H, probs, power, cfg, guard=guard) if probs is not None else project_feasible(H, raw, cfg)
    raw64, final64 = np.asarray(raw, dtype=np.float64), np.asarray(Pp, dtype=np.float64)
    se0, I0 = per_sample_metrics(H, raw64, cfg)
    se1, I1 = per_sample_metrics(H, final64, cfg)
    v = I0 > float(cfg["I_thr_mw"]); hit = v.any(axis=1)
    ex = 10*np.log10(I0[v]/float(cfg["I_thr_mw"])) if v.any() else np.zeros(1)
    rep = {"se_before": float(se0.mean()), "viol_before": float(hit.mean()), "viol_chan_before": float(v.mean()),
           "excess_db_mean": float(ex.mean()), "excess_db_p95": float(np.percentile(ex,95)), "excess_db_max": float(ex.max()),
           "se_loss_pct": float(100*(1-se1.mean()/max(se0.mean(),1e-300))),
           "se_loss_pct_on_violating": float(100*(1-se1[hit].mean()/max(se0[hit].mean(),1e-300))) if hit.any() else 0.0}
    ext, arr = extended_metrics(H, final64, cfg, return_arrays=True)
    row = {**ext, "se_raw": rep["se_before"], "viol_before": rep["viol_before"], "viol_chan_before": rep["viol_chan_before"],
           "excess_db_mean": rep["excess_db_mean"], "excess_db_p95": rep["excess_db_p95"], "excess_db_max": rep["excess_db_max"],
           "se_loss_pct": rep["se_loss_pct"], "se_loss_pct_on_violating": rep["se_loss_pct_on_violating"]}
    row.update({"raw_network_p_max": float(original.sum(2).max()),
                "raw_network_power_viol": float((original.sum(2)>1+1e-6).any(1).mean()),
                "post_p_max": float(final64.sum(2).max()),
                "post_power_viol": float((final64.sum(2)>1+1e-6).any(1).mean())})
    if probs is not None:           # what the MCU computes, in single precision
        I_thr = float(cfg["I_thr_mw"])
        Pd = device_postprocess_f32(H, probs, power, cfg, guard=guard)
        se_d, I_d = per_sample_metrics(H, Pd, cfg)
        _, I_0 = per_sample_metrics(H, device_postprocess_f32(H, probs, power, cfg, guard=0.0), cfg)
        p_fin, a_fin = finalize_allocation(Pd)
        row.update({"dev_se": float(se_d.mean()), "dev_viol_after": float((I_d > I_thr).any(1).mean()),
                    "dev_viol_after_noguard": float((I_0 > I_thr).any(1).mean()),
                    "dev_excess_db_noguard": float(10 * np.log10(max(I_0.max() / I_thr, 1.0))),
                    "dev_row_sum_err": float(np.abs(a_fin.sum(2) - 1.0).max()), "dev_p_max": float(Pd.astype(np.float64).sum(2).max())})
    arrays = {"se_pair": arr["se_pair"].astype(np.float32), "se_real": arr["se_pair"].mean(1).astype(np.float32),
              "cue_se": arr["cue_se"].astype(np.float32)}
    return row, arrays


def reference_rows(H, cfg, names, cache_dir, samples, seed, log=print):
    """Reference schemes on H, cached on disk by system parameters / test set / scheme."""
    from iot_ra import baselines
    out = {}
    for name in names:
        key = json.dumps({"sys": system_key(cfg), "S": samples, "seed": seed, "name": name, "format": "raw_heuristics_v3_pgdproj"}, sort_keys=True, default=str)
        f = Path(cache_dir) / f"{name}_{hashlib.sha1(key.encode()).hexdigest()[:12]}.npz"
        if f.exists():
            d = np.load(f); out[name] = (d["Pm"], float(d["ms"]))
            continue
        r = baselines.run_references(H, cfg, names=[name], log=log)[name]
        S,K,M,_ = H.shape; N = M-1
        if name == "equal_power": raw = np.full((S,N,K),1.0/K)
        elif name == "best_channel":
            idx = baselines._own_link_snr(H,cfg).argmax(2)
            raw = np.zeros((S,N,K)); raw[np.arange(S)[:,None],np.arange(N)[None,:],idx] = 1.0
        elif name == "waterfilling": raw = baselines.waterfilling_raw(H,cfg)
        elif name == "iwf": raw = baselines.iwf_raw(H,cfg)
        elif name == "wf_capped": raw = baselines.waterfilling_capped_raw(H,cfg)
        elif name == "iwf_capped": raw = baselines.iwf_capped_raw(H,cfg)
        else: raw = r["alloc"]  # optimizers return final feasible allocations only
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, Pm=raw.astype(np.float64), ms=r["ms_per_sample"])
        out[name] = (raw, r["ms_per_sample"])
    return out


def scheme_name(role, strategy, student_hidden=None):
    """teacher (trained alone), teacher_mutual_h<NH> (co-trained with the N_H student), or the
    student's training strategy."""
    if role == "teacher":
        if strategy in ("self", "teacher_student", "opt_distill"):
            return "teacher"
        return f"teacher_{strategy}" + (f"_h{student_hidden}" if student_hidden is not None else "")
    return strategy


def collect(roots, samples=2000, seed=2026, refs=(), cache_dir="runs/_refs", guard=1e-5, tflite=True, log=print,
            cfg_override=None, extra_cfgs=(), only_n=None):
    """Returns (rows, arrays).  `cfg_override(cfg) -> cfg` may change the TEST conditions
    (e.g. propagation) while the networks stay as trained.  `extra_cfgs` are system
    settings for which the references are scored even if no run directory exists."""
    import torch
    from iot_ra.tf_runtime import enabled, role_enabled, validate_export
    tflite = bool(tflite and enabled())
    if not tflite: log("[PyTorch-only] TFLite inference disabled; no TensorFlow import.")
    from iot_ra.train import load_ckpt, predict
    rows, arrays, tests, ref_done = [], {}, {}, set()

    def system_meta(cfg):
        return {"system_id": hashlib.sha256(json.dumps(system_key(cfg),default=str).encode()).hexdigest()[:16],
                "P_actual_dBm": 10*math.log10(cfg["tx_max_mw"]), "CUE_actual_dBm": 10*math.log10(cfg["cue_power_mw"])}

    def add(row, arr):
        row["test_seed"] = seed
        if row.get("scheme") in ("wmmse", "pgd") and row.get("role") == "reference":
            row["raw_stage_available"] = False
            for k in ("se_raw", "viol_before", "viol_chan_before", "excess_db_mean", "excess_db_p95", "excess_db_max", "se_loss_pct", "se_loss_pct_on_violating"):
                row[k] = None
        else:
            row["raw_stage_available"] = True
        row["row"] = len(rows); rows.append(row)
        for k, v in arr.items():
            arrays[f"{k}_{row['row']}"] = v

    for root in roots:
        for cfg_path in sorted(Path(root).glob("*/config.yaml")):
            d = cfg_path.parent
            cfg = yaml.safe_load(open(cfg_path))
            if only_n is not None and cfg["N"] not in only_n: continue
            if cfg_override is not None:
                cfg = cfg_override(cfg)
            key = system_key(cfg)
            if key not in tests:
                tests[key] = generate_channels(cfg, samples, seed=seed)
            H = tests[key]
            base = {**system_meta(cfg), "root": str(root), "run": d.name, "N": cfg["N"], "K": cfg["K"], "P_dBm": p_dbm(cfg), "I_thr_mw": cfg["I_thr_mw"],
                    "seed": cfg["train"]["seed"], "strategy": cfg["train"]["strategy"], "beta": cfg["train"].get("beta"),
                    "beta_teacher": cfg["train"].get("beta_teacher"), "distill_norm": cfg["train"].get("distill_norm", "none"),
                    "distill_target": cfg["train"].get("distill_target", "combined"), "kd_until": cfg["train"].get("kd_until"), "lam2": cfg["train"]["lam"][2], "epochs": cfg["train"]["epochs"],
                    "regen_every": cfg["train"].get("regen_every"), "penalty_norm": cfg["train"].get("penalty_norm", False),
                    "project_in_loss": bool(cfg["train"].get("project_in_loss", False)), "lr": cfg["train"].get("lr")}
            if refs and key not in ref_done:
                ref_done.add(key)
                for name, (Pm, ms) in reference_rows(H, cfg, refs, cache_dir, samples, seed, log).items():
                    r, a = score(H, Pm, cfg)
                    add({**system_meta(cfg), **{k: base[k] for k in ("N", "K", "P_dBm", "I_thr_mw")}, "root": "", "run": name, "scheme": name, "role": "reference",
                         "strategy": name, "precision": "float64", "ms_per_sample": ms, **r}, a)
            for role in ("student", "teacher"):
                pt = d / f"{role}.pt"
                if not pt.exists():
                    continue
                model, ck = load_ckpt(pt, "cpu")
                x = normalize(H, ck["norm"]["mean"], ck["norm"]["std"])
                outs = {"fp32_torch": predict(model, x, torch.device("cpu"))}
                if tflite and role_enabled(role):
                    validate_export(pt)
                    from iot_ra.evaluate import tflite_predict
                    for tag in ("fp32", "int8"):
                        f = d / f"{role}_{tag}.tflite"
                        outs[tag] = tflite_predict(f, x)
                for prec, (probs, power) in outs.items():
                    r, a = score(H, soft_decision(probs, power), cfg, guard, probs, power)
                    add({**base, "scheme": scheme_name(role, base["strategy"], cfg["student"]["hidden"]), "role": role, "precision": prec,
                         "hidden": ck["arch"]["hidden"], "layers": ck["arch"]["num_hidden_layers"], "params": model.num_params(), **r}, a)
                    log(f"{d.name:28s} {role:7s} {prec:10s} SE={r['se_avg']:.4f} p5={r['se_p5']:.3f} viol_before={100*r['viol_before']:.1f}%")

    for cfg in extra_cfgs:
        if cfg_override is not None:
            cfg = cfg_override(cfg)
        key = system_key(cfg)
        if not refs or key in ref_done:
            continue
        ref_done.add(key)
        H = tests.setdefault(key, generate_channels(cfg, samples, seed=seed))
        for name, (Pm, ms) in reference_rows(H, cfg, refs, cache_dir, samples, seed, log).items():
            r, a = score(H, Pm, cfg)
            add({**system_meta(cfg), "N": cfg["N"], "K": cfg["K"], "P_dBm": p_dbm(cfg), "I_thr_mw": cfg["I_thr_mw"], "root": "", "run": name, "scheme": name,
                 "role": "reference", "strategy": name, "precision": "float64", "ms_per_sample": ms, **r}, a)

    # % of the WMMSE reference of the same system setting
    w = {r["system_id"]: r["se_avg"] for r in rows if r["scheme"] == "wmmse"}
    # % of the best numerical reference (WMMSE or PGD, whichever is higher for that setting):
    # both are local optimisers of a non-convex problem and neither dominates everywhere
    best = {}
    for r in rows:
        if r.get("role") == "reference" and r["scheme"] in ("wmmse", "pgd"):
            best[r["system_id"]] = max(best.get(r["system_id"], 0.0), r["se_avg"])
    for r in rows:
        ref = w.get(r["system_id"])
        if ref:
            r["pct_wmmse"] = 100.0 * r["se_avg"] / ref
        if best.get(r["system_id"]):
            r["pct_best_opt"] = 100.0 * r["se_avg"] / best[r["system_id"]]
    return rows, arrays


def write(rows, arrays, out):
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    keys = META + sorted({k for r in rows for k in r} - set(META))
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: (float(f"{v:.7g}") if isinstance(v, float) else v) for k, v in r.items()})   # 7 significant digits (I_thr ~ 1e-7!)
    np.savez_compressed(out.with_suffix(".npz"), **arrays)
    print(f"{len(rows)} rows -> {out.with_suffix('.csv')}  (+ {out.with_suffix('.npz').name})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026, help="test-set seed (keep fixed)")
    ap.add_argument("--refs", nargs="*", default=[], help="reference schemes: equal_power best_channel waterfilling iwf wmmse pgd")
    ap.add_argument("--guard", type=float, default=1e-5, help="relative guard band of the single-precision projection")
    ap.add_argument("--no-tflite", action="store_true")
    ap.add_argument("--out", required=True, help="output path without extension")
    a = ap.parse_args()
    t0 = time.time()
    rows, arrays = collect(a.roots, a.samples, a.seed, a.refs, guard=a.guard, tflite=not a.no_tflite)
    write(rows, arrays, a.out)
    print(f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
