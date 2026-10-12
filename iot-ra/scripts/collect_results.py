"""Re-evaluate every run under a directory on a shared test set and write a CSV.

    python scripts/collect_results.py runs/table3 --samples 2000 --csv runs/table3/table3.csv

Runs with the same (N, K, tx_max_mw) share one test set (same seed), so rows
are directly comparable.  For each run: hard/soft SE, violation rate, INT8
hard SE (if exported), parameter count and flatbuffer sizes.
"""
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from iot_ra.channel import generate_channels
from iot_ra.evaluate import evaluate_paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--csv", required=True)
    a = ap.parse_args()
    import torch

    rows, cache = [], {}
    for cfg_path in sorted(Path(a.root).glob("*/config.yaml")):
        d = cfg_path.parent
        cfg = yaml.safe_load(open(cfg_path))
        key = (cfg["N"], cfg["K"], cfg["tx_max_mw"], cfg["cue_power_mw"])
        if key not in cache:
            cache[key] = generate_channels(cfg, a.samples, seed=a.seed)
        H = cache[key]
        for role in ("student", "teacher"):
            pt = d / f"{role}.pt"
            if not pt.exists():
                continue
            ck = torch.load(pt, map_location="cpu", weights_only=False)
            norm = (ck["norm"]["mean"], ck["norm"]["std"])
            paths = [pt] + [p for p in (d / f"{role}_fp32.tflite", d / f"{role}_int8.tflite") if p.exists()]
            res = evaluate_paths(paths, cfg, H, norm)
            exp = d / f"{role}_export.json"
            exp = json.load(open(exp)) if exp.exists() else {}
            r = {"run": d.name, "role": role, "N": cfg["N"], "K": cfg["K"], "P_dBm": round(10 * __import__("math").log10(cfg["tx_max_mw"]) + 30),
                 "strategy": cfg["train"]["strategy"], "beta": cfg["train"].get("beta"), "hidden": ck["arch"]["hidden"], "layers": ck["arch"]["num_hidden_layers"],
                 "params": exp.get("params"), "seed": cfg["train"]["seed"]}
            for p, m in res.items():
                tag = Path(p).suffix.lstrip(".") if p.endswith(".pt") else Path(p).stem.split("_")[-1]
                tag = "fp32_torch" if tag == "pt" else tag
                r[f"{tag}_hard_SE"] = round(m["hard"]["se_avg"], 4)
                r[f"{tag}_hard_viol"] = round(m["hard"]["viol_rate"], 4)
                r[f"{tag}_proj_SE"] = round(m["hard_proj"]["se_avg"], 4)
                r[f"{tag}_soft_SE"] = round(m["soft"]["se_avg"], 4)
                r[f"{tag}_soft_viol"] = round(m["soft"]["viol_rate"], 4)
                r[f"{tag}_softproj_SE"] = round(m["soft_proj"]["se_avg"], 4)
            for tag in ("fp32", "int8"):
                if tag in exp.get("models", {}):
                    r[f"{tag}_bytes"] = exp["models"][tag]["bytes"]
            rows.append(r)

    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("run", "role", "N", "K", "P_dBm", "strategy", "hidden"), k))
    Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} rows -> {a.csv}")


if __name__ == "__main__":
    main()
