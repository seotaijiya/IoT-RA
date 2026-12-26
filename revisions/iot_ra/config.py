"""YAML config + `--set a.b=c` overrides.  Nothing clever: a nested dict."""
from __future__ import annotations
import argparse, copy, json, yaml
from pathlib import Path
from typing import Any

_PKG_DIR = Path(__file__).resolve().parent.parent


def _parse_value(v: str) -> Any:
    try:
        return yaml.safe_load(v)
    except yaml.YAMLError:
        return v


def set_dotted(d: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = value


def get_dotted(d: dict, key: str, default=None) -> Any:
    for p in key.split("."):
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> dict:
    path = Path(path) if path else _PKG_DIR / "configs" / "base.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"override must look like key=value, got {ov!r}")
        k, v = ov.split("=", 1)
        set_dotted(cfg, k.strip(), _parse_value(v.strip()))
    return cfg


def add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help="YAML config (default: configs/base.yaml)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config key, e.g. --set N=10 --set student.hidden=8")


def dump_config(cfg: dict, path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def run_name(cfg: dict) -> str:
    t = cfg["train"]
    own = t["strategy"] in ("self", "opt_distill")       # strategies that train `train.model` directly
    arch = cfg["teacher"] if (own and t["model"] == "teacher") else cfg["student"]
    return (f"N{cfg['N']}_K{cfg['K']}_P{int(round(10*__import__('math').log10(cfg['tx_max_mw'])))}dBm"
            f"_{t['strategy']}_{t['model'] if own else 'student'}"
            f"_h{arch['hidden']}_s{t['seed']}")


def cfg_to_json(cfg: dict) -> str:
    return json.dumps(copy.deepcopy(cfg), indent=1)
