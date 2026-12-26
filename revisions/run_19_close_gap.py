"""Train one H=32 student on fixed WMMSE labels, then evaluate on the held-out set."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from revlib import train, sh

OUT = "runs/strict_wmmse_h32_s47"
NAME = "wmmse_supervised_h32_s47"
RESULT = "runs/revision/final_wmmse_supervised"
SAMPLES = 5000
TEST_SEED = 20270112
REFS = ["equal_power", "best_channel", "waterfilling", "iwf",
        "wf_capped", "iwf_capped", "wmmse", "pgd"]
SETS = [
    "N=20", "K=10", "tx_max_mw=1.0", "cue_power_mw=1.0",
    "noise_mw=3.981e-11", "I_thr_mw=3.981e-11",
    "student.hidden=32", "student.num_hidden_layers=4",
    "train.strategy=opt_distill", "train.model=student", "train.beta=0.0",
    "train.seed=47", "train.independent_data_seeds=true",
    "train.epochs=1000", "train.samples_per_epoch=100000",
    "train.val_samples=1000", "train.batch_size=8192", "train.lr=1.0e-4",
    "train.regen_every=0", "train.project_in_loss=false", "train.torch_data=false", "train.active_range=null",
    "train.decision=soft", "train.lam=[1.0,0.5,0.0]",
    "train.label_restarts=3", "train.label_iters=100",
    "train.label_cache=runs/_labels_strict_h32_v1",
]

if __name__ == "__main__":
    os.chdir(ROOT)
    os.environ["TCE_TFLITE_MODE"] = "off"
    print("WMMSE labels may take a while before epoch 1. Completed runs are reused.", flush=True)
    train(NAME, OUT, *SETS)
    sh("scripts/collect_extended.py", OUT, "--samples", SAMPLES,
       "--seed", TEST_SEED, "--refs", *REFS, "--no-tflite", "--out", RESULT)
