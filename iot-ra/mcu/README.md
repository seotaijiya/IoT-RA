# MCU deployment

`python -m iot_ra.export runs/<run>/student.pt` writes `runs/<run>/mcu/model_data.h`
(INT8 flatbuffer as a C array) and `runs/<run>/mcu/test_data.h` (a fixed batch of
normalised CSI inputs, the expected INT8 outputs for that batch, the input
normalisation constants and the quantisation parameters).  Copy both next to
`verify_sketch/verify_sketch.ino` and build for the target board.

The sketch replaces the two separate "latency on random inputs" sketches: it
feeds **real** inputs, checks the argmax channel of every pair and the power
error against the PC run of the same flatbuffer, and times `Invoke()`.

## Reporting (what the TCE/TII reviewers asked for)

Per board and per (N, NH, precision), record from the serial output:

| field | where | note |
|---|---|---|
| model bytes | `model bytes:` | = flash occupied by weights (`g_model_len`) |
| arena used | `arena used (bytes):` | TFLM tensor arena = activations + scratch = **peak SRAM of the model** |
| latency mean/min/max | summary | `REPEATS` invocations per sample, after `AllocateTensors()` (no init included); report compiler flags (`-Os`/`-O2`) and CPU clock |
| channel mismatches / max dpower | summary | correctness; expected `0 / N` and `<= tol` |

Static SRAM for code + stack is reported by the toolchain at link time
("Global variables use ... bytes"); add it to `arena used` for total SRAM.
The dimensions in `test_data.h` (`RA_N`, `RA_K`) are generated from the same
checkpoint as `model_data.h`, so they cannot drift apart.

## Op set

Student (hard-sigmoid power): `FULLY_CONNECTED, RESHAPE, SOFTMAX, SUB`.
Teacher (sigmoid): `FULLY_CONNECTED, RESHAPE, SOFTMAX, LOGISTIC`.
The resolver in the sketch registers exactly these.
