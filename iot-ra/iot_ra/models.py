"""Teacher and student FCNs.

Both take the flattened normalised CSI  x[s, K*(N+1)*(N+1)]  and return
    probs[s, N, K]   softmax over channels (soft channel assignment)
    power[s, N]      in [0, 1]  (fraction of tx_max)

Two variants were trained in the original work and are reproduced exactly:

    teacher : FC -> [BN -> ReLU -> Dropout -> FC] x (L-1) -> heads, power = sigmoid
    student : FC -> [ReLU -> FC] x (L-1)               -> heads, power = hard_sigmoid
              hard_sigmoid(x) = clamp(0.5 + 0.125 x, 0, 1)   (ReLU-only graph for TFLM)

`AllocNet` covers both via its `spec` (hidden, num_hidden_layers, batchnorm,
dropout, power_act).  BN is folded into the preceding FC at export time.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def hard_sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(0.5 + 0.125 * x, 0.0, 1.0)


class AllocNet(nn.Module):
    def __init__(self, N: int, K: int, spec: dict):
        super().__init__()
        self.N, self.K = int(N), int(K)
        self.spec = dict(spec)
        L = int(spec["num_hidden_layers"]); h = int(spec["hidden"])
        in_dim = self.K * (self.N + 1) ** 2
        dims = [in_dim] + [h] * L
        self.fcs = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(L)])
        self.use_bn = bool(spec.get("batchnorm", False))
        self.bns = nn.ModuleList([nn.BatchNorm1d(h) for _ in range(L - 1)]) if self.use_bn else None
        p = float(spec.get("dropout", 0.0))
        self.drop = nn.Dropout(p) if p > 0 else nn.Identity()
        self.head_chan = nn.Linear(h, self.N * self.K)
        self.head_pow = nn.Linear(h, self.N)
        self.power_act = spec.get("power_act", "sigmoid")
        if self.power_act not in ("sigmoid", "hard_sigmoid"):
            raise ValueError(self.power_act)

    def forward(self, x: torch.Tensor):
        z = self.fcs[0](torch.flatten(x, 1))
        for i in range(1, len(self.fcs)):
            if self.use_bn:
                z = self.bns[i - 1](z)
            z = F.relu(z)
            z = self.drop(z)
            z = self.fcs[i](z)
        probs = F.softmax(self.head_chan(z).view(-1, self.N, self.K), dim=2)
        raw = self.head_pow(z)
        power = torch.sigmoid(raw) if self.power_act == "sigmoid" else hard_sigmoid(raw)
        return probs, power

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_model(cfg: dict, which: str) -> AllocNet:
    return AllocNet(cfg["N"], cfg["K"], cfg[which])


# ---- legacy checkpoints -----------------------------------------------------
# Original key names: layers.{i}, batches.{i}, dropouts.{i}, out_channel_selection, out_power_control
def load_legacy_state_dict(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        k2 = (k.replace("layers.", "fcs.").replace("batches.", "bns.")
                .replace("out_channel_selection", "head_chan").replace("out_power_control", "head_pow"))
        if k2.startswith("dropouts."):
            continue
        out[k2] = v
    return out
