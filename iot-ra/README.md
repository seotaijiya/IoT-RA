# IoT-RA: lightweight on-device deep learning for D2D resource allocation

Training, evaluation, TFLite export and on-MCU verification for joint channel
assignment and power control in a multi-channel D2D underlay, with compact
fully-connected networks trained without labels (self-learning,
teacher-student distillation, mutual learning) and deployed in INT8 on
ESP32 / Arduino Nano 33 class boards.

```
configs/base.yaml           every parameter (system model, architectures, training, export)
iot_ra/channel.py           vectorised CSI generator + input normalisation
iot_ra/metrics.py           SE / interference / violation statistics (soft and hard decision)
iot_ra/losses.py            unsupervised + distillation losses (identical math to metrics.py)
iot_ra/models.py            teacher (BN, sigmoid) and student (ReLU-only, hard-sigmoid)
iot_ra/train.py             python -m iot_ra.train   -- self | teacher_student | mutual
iot_ra/evaluate.py          python -m iot_ra.evaluate -- .pt and .tflite on one shared test set
iot_ra/export.py            python -m iot_ra.export   -- Keras twin -> TFLite FP32/INT8 + MCU headers
iot_ra/baselines.py         exhaustive optimum (small N,K), greedy, random
run_0_check.py ... run_5_hard_regime_check.py  PyCharm entry points (edit constants, right-click -> Run)
run_5_hard_regime_check.py  TWC-2022 regime -> this paper's regime: soft/hard/optimum per training method
run_6_finalize.py           everything still missing for the tables (INT8 export, proj columns, N=20 references)
run_7_export_matlab.py      results as .mat / tidy .csv for plotting in MATLAB (arrays documented in the file)
run_8_beta_sweep.py         Fig. 5/6: SE vs beta
run_9_int8_remaining.py     only the missing Table-III INT8 cells (N=10, 30); needs TensorFlow
run_10_all_in_one.py        retrain Table III/IV + export + collect + references + .mat on ONE machine (resumable)
run_11_ts_beta01.py         switch the teacher-student students to beta_TS=0.1 (run_8 optimum): retrain 15, copy 3, re-collect
run_12_beta_mutual_rest.py  Fig. 6 (a)/(c): mutual-learning beta sweep for N_H = 8 and 128 (~3 h)
scripts/sweep.py            Table III / IV sweeps (pure Python, any OS)
scripts/collect_results.py  one CSV per sweep       scripts/small_instance_benchmark.py  optimum vs learned
scripts/convert_legacy.py   original .pth -> new checkpoint format
mcu/verify_sketch/          TFLM sketch: correctness + latency + arena size on the board
tests/test_consistency.py   loss == metrics, hard decision validity, baselines, legacy regression
```

## PyCharm (recommended for the paper runs)

1. *File > Open* the `iot-ra` folder.  Create an interpreter (Python >= 3.9) and
   run `pip install -r requirements.txt` in its terminal.
2. Right-click the `iot-ra` folder > *Mark Directory as > Sources Root*
   (so `import iot_ra` works without setting PYTHONPATH).
3. Open `run_0_check.py`, right-click > *Run*.  It runs the tests and a
   2-minute toy pipeline and writes `runs/quick/table3.csv`.
4. Then, in order, editing the constants at the top of each file:
   `run_1_small_instance.py` (exhaustive optimum vs teacher/student),
   `run_2_table3.py`, `run_3_table4.py` (set `QUICK = True` once first),
   `run_4_evaluate_existing.py` (re-score checkpoints you already have).
   Long runs: *Run* keeps going in the Run tool window; logs are also in
   `runs/<table>/<run>/log.txt`.

Everything below is the command-line equivalent.

## Quick start (terminal)

```bash
pip install -r requirements.txt
python tests/test_consistency.py          # or: python -m pytest tests -q

python scripts/sweep.py --table 3 --quick # plumbing check (minutes)
python scripts/sweep.py --table 3         # full Table III (one teacher per N, 9 students per teacher)
python scripts/sweep.py --table 4         # full Table IV

# single runs
python -m iot_ra.train --set N=20 --set train.strategy=self --set train.model=teacher --name N20_teacher
python -m iot_ra.train --set N=20 --set student.hidden=32 --set train.strategy=teacher_student \
                       --set train.teacher_ckpt=runs/N20_teacher/teacher.pt --name N20_h32_ts
python -m iot_ra.export runs/N20_h32_ts/student.pt            # -> *_fp32.tflite, *_int8.tflite, mcu/*.h
python -m iot_ra.evaluate runs/N20_h32_ts/student.pt runs/N20_h32_ts/student_int8.tflite --samples 2000

# how far from the true optimum (small instance, exhaustive search)
python scripts/small_instance_benchmark.py --N 4 --K 3 --levels 5 --samples 300
```

Every run directory contains `config.yaml`, `log.txt`, `results.json`, the
checkpoint(s) and, after export, the flatbuffers, `*_export.json` (sizes,
parity vs PyTorch, quantisation parameters) and `mcu/` headers.  A checkpoint
stores weights + architecture + N, K + input normalisation (mean, std), so
nothing has to be retyped downstream.

## What a reviewer can verify

* **Decision rule.**  Report the `hard` (argmax) columns; the `soft` columns are the
  training-time relaxation and give the before/after comparison reviewers asked for.
* **Determinism.** Seeds are in the config; the test set used by
  `evaluate.py` / `collect_results.py` is `generate_channels(cfg, S, seed=2026)`,
  identical for every model with the same (N, K, P_M).
* **System model A (adopted).** A pair may split its power over channels; the
  deployed rule is the network's soft output `a*p`, so `soft` is the headline
  metric and `soft_proj` the deployed one (projection → 0 % violation).
  Model-A references: `baselines.uniform_split` and `baselines.instance_opt`
  (per-realisation gradient optimisation of the exact objective, the upper reference).
* **Decision rules reported.** `soft` (training relaxation), `hard` (deployed
  argmax) and `hard_proj` (argmax + `metrics.project_feasible`: powers on a
  channel that violates I_thr are scaled to meet it; O(NK) on the MCU, 0 %
  violation, apples-to-apples with constraint-satisfying baselines).
* **Asymmetric mutual learning.** `train.beta_teacher` sets the teacher's
  unsupervised weight separately.  With the symmetric 0.01 originally used
  the teacher imitates the student and collapses to its level.
* **Hard-decision evaluation.** `metrics.evaluate_outputs` reports both the
  soft relaxation used in training (`soft`) and the deployed argmax rule
  (`hard`), with interference-violation rate, per-channel rate and excess
  statistics.  Report `hard`.
* **INT8 calibration on real data** (`export.calib_samples` normalised CSI
  samples); parity of FP32/INT8 vs PyTorch is written to `*_export.json`.
* **train -> export -> deploy -> validate on the same inputs.**
  `mcu/test_data.h` and `mcu/model_data.h` come from the same checkpoint; the
  sketch checks every pair's channel and the power error, and prints arena
  (peak SRAM) and latency.
* **Optimisation reference.** `baselines.exhaustive` is the grid optimum of
  problem (10) for small instances; `greedy` is a cheap heuristic for any size.

## Mapping from the original scripts

| original file | what it was | now |
|---|---|---|
| `Fig_7_size_teacher.py` | teacher (2048 x 6, BN, sigmoid) training + export loop | `iot_ra.train --set train.model=teacher` |
| `Fig_7_size_NANO_PORTENTA.py` | student sweep NH in {8,32,128} x N in {10,20,30}, ReLU-only, hard-sigmoid | `scripts/sweep.py --table 3` |
| `run_all.py` (GitHub) | older single-run variant (N=20, BN student) | superseded |
| `knowledge_distill_v2_single_chan.py`, notebook | N=K=5 prototype, EE option, exhaustive search (never called) | `iot_ra.baselines.exhaustive` (vectorised, layout-corrected); EE removed |
| `verify_quantization.py` | TFLite PC check with hard-coded norm stats (-15, 5) | `iot_ra.evaluate` (norm from checkpoint) |
| `verify_inference_output.py` | parse `test_data.h`, print outputs for serial comparison | `iot_ra.export` writes expected outputs into the header; sketch compares on-device |
| ONNX -> onnx-tf -> TFLite | | Keras twin with BN folding (`export.build_keras_twin`), parity asserted |

Legacy checkpoints (`layers.*`, `batches.*`, `out_channel_selection`,
`out_power_control`) load with `models.load_legacy_state_dict`; the input
tensor layout is unchanged, so they are directly usable.

## Paper vs. code -- values that were actually used

The manuscript text and the original scripts disagreed in several places.
`configs/base.yaml` holds the **code** values.  Either retrain with the paper
values or (recommended) correct the paper:

| quantity | manuscript | code (base.yaml) |
|---|---|---|
| interference threshold I_thr | 1e-6 mW | **1e-7 mW** |
| path loss | gamma = 3.0, G = 10^-3.453 | **34.5 + 38 log10 d dB** (gamma 3.8) |
| noise | -103 dBm | **-104 dBm** (1e7 * 10^-17.4) |
| penalty weights (lam0, lam1, lam2) | 1, 0.5, 0.5 | **1, 0.5, 0.1**; penalties averaged over k and i |
| learning rate / batch | 0.005 / 1024 | **1e-4 / 8192** |
| student depth | N_L = 3 | **4 hidden FC layers** (input->h, h->h x3) |
| student layers | FC-BN-ReLU-Dropout | **FC-ReLU** (no BN, no dropout) |
| student power activation | sigmoid | **clamp(0.5 + 0.125 x, 0, 1)** |
| teacher / student share one architecture | yes | **no** (teacher has BN + dropout + sigmoid) |
| distillation MSE | on p and a separately (eq. 21) | **on a * p** (`distill_target: combined`) |
| beta_TS, beta_ML | 0.01, loss = (1-b) MSE + b unsup | same (code alpha = 0.99) |
| training samples | 4e6, 1000 epochs | scripts were left at test sizes; set `train.samples_per_epoch`, `train.regen_every` |

## Hard-decision (model B) training options

`train.decision` selects how the allocation enters the loss:
`soft` (model A), `anneal` / `gumbel_anneal` (temperature-annealed (Gumbel-)softmax,
`tau_start -> tau_end` over `anneal_frac` of the epochs, no straight-through),
`straight_through` / `gumbel_st` (ST estimators).  With a hard rule the
distillation target is the teacher's one-hot allocation.  `train.init_ckpt`
warm-starts from a checkpoint.

Small-scale findings (N=6, K=4, NH=32, 600 epochs, hard SE): soft+entropy 0.797;
larger entropy weight monotonically worse (0.66 at lambda2=5); straight-through
0.72-0.79; **gumbel_anneal with lambda2=0, tau 1->0.05: 0.852** and the soft/hard
gap closes (0.97 vs 0.85).  Lower tau_end (0.02) or longer schedules did not help
further.  Recommended model-B recipe: `train.decision=gumbel_anneal
train.lam=[1.0,0.5,0.0] train.tau_end=0.05` for teacher and students.

## Behaviour that changed on purpose

1. **Evaluation uses the correct channel orientation.**  The original
   `cal_rate_NP` indexed `H[k, j, i]` as if rows were receivers and therefore
   computed SE and the BS interference on the *transposed* channel; the torch
   loss was correct.  `tests/test_consistency.py::test_torch_and_numpy_agree`
   now pins the two together, and `test_legacy_evaluator_was_transposed`
   documents the old behaviour.  **Numbers produced by the old evaluator are
   not comparable with the new ones.**
2. **Hard (argmax) decision is evaluated**; the old scripts evaluated the
   soft relaxation `probs * power` only (a pair transmitting on all K
   channels), which violates constraint (5) and overstates SE.
3. **No zero-masking of violating samples in the headline metric.**  The old
   `tot_SE += ... * mask` convention is still available as `se_avg_masked`
   for cross-checking; the headline `se_avg` is objective (10) with violation
   statistics reported separately.
4. **SE is averaged over pairs** (`(1/N) sum_i SE_i`, the paper's objective);
   the old evaluator returned the sum.
5. **INT8 calibration on real normalised CSI**, not `np.random.randn`.
6. **Export without ONNX / onnx-tf.**  Static batch of 1 gives a 4-op graph.

## Reproducing the exhaustive-search comparison for the paper

`scripts/small_instance_benchmark.py --N 4 --K 3 --levels 5` is enough for a
"% of optimum" column; `--levels 9` tightens the grid.  Cost grows as
`(K * levels)^N`, so keep N <= 5.
