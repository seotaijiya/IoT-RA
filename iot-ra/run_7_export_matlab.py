"""STEP 7 - export the results for plotting in MATLAB (no figures drawn here).
Right-click -> Run.  Writes runs/matlab/*.mat and matching *.csv (same arrays, wide format).

table3.mat / table4.mat      (model A; "soft" = deployed decision rule)
    N (or P_dBm)   [1 x nX]        x-axis values
    NH             [1 x 3]         student widths
    strategies     {'self','teacher_student','mutual'}
    SE_fp32        [3 x nX x 3]    SE_fp32(strategy, x, NH)       FP32 PyTorch
    SE_int8        [3 x nX x 3]    exported INT8 flatbuffer, same test set
    SE_proj        [3 x nX x 3]    FP32 after feasibility projection (violation = 0)
    viol           [3 x nX x 3]    violation rate, FP32
    bytes_int8     [3 x nX x 3]    INT8 flatbuffer size
    params         [3 x nX x 3]    parameter count
    teacher_SE_fp32 / teacher_SE_int8 / teacher_viol / teacher_bytes_int8   [1 x nX]
baselines_N20.mat              names (cellstr), SE, viol, SE_proj for every reference and learned model
beta.mat                       beta [1 x nB]; SE_fp32 / SE_int8 [nB x 3] for teacher_student (NH 8/32/128);
                               mutual_* for mutual learning (NH list in mutual_NH), mutual_teacher_SE

Columns used from the CSVs: fp32_torch_soft_SE, int8_soft_SE, fp32_torch_softproj_SE, fp32_torch_soft_viol,
int8_bytes, params.  Missing entries are NaN.

MATLAB example:
    S = load('runs/matlab/table3.mat');
    bar(S.N, squeeze(S.SE_fp32(:,:,2))');  hold on; plot(S.N, S.teacher_SE_fp32, 'k--*');
    legend(S.strategies, 'Teacher'); xlabel('N'); ylabel('Average SE [bps/Hz]'); title('N_H = 32');
"""
import csv, json
from pathlib import Path
import numpy as np
from scipy.io import savemat

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs/matlab"; OUT.mkdir(parents=True, exist_ok=True)
STRATS = ["self", "teacher_student", "mutual"]
C = dict(fp32="fp32_torch_soft_SE", int8="int8_soft_SE", proj="fp32_torch_softproj_SE", viol="fp32_torch_soft_viol",
         bytes="int8_bytes", params="params")


def load(path):
    p = ROOT / path
    if not p.exists():
        print("missing:", path); return []
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        for k, v in r.items():
            try: r[k] = float(v) if v not in ("", None) else np.nan
            except (ValueError, TypeError): pass
    return rows


def table(rows, xkey, name):
    xs = sorted({r[xkey] for r in rows}); nhs = sorted({int(r["hidden"]) for r in rows if r["role"] == "student"})
    A = {k: np.full((len(STRATS), len(xs), len(nhs)), np.nan) for k in C}
    T = {k: np.full(len(xs), np.nan) for k in C}
    for r in rows:
        xi = xs.index(r[xkey])
        if r["role"] == "student":
            si, hi = STRATS.index(r["strategy"]), nhs.index(int(r["hidden"]))
            for k, col in C.items(): A[k][si, xi, hi] = r.get(col, np.nan)
        elif r["role"] == "teacher" and r["strategy"] == "self":
            for k, col in C.items(): T[k][xi] = r.get(col, np.nan)
    mat = {xkey: np.array(xs), "NH": np.array(nhs), "strategies": np.array(STRATS, dtype=object),
           "SE_fp32": A["fp32"], "SE_int8": A["int8"], "SE_proj": A["proj"], "viol": A["viol"], "bytes_int8": A["bytes"], "params": A["params"],
           "teacher_SE_fp32": T["fp32"], "teacher_SE_int8": T["int8"], "teacher_SE_proj": T["proj"], "teacher_viol": T["viol"],
           "teacher_bytes_int8": T["bytes"], "teacher_params": T["params"]}
    savemat(OUT / f"{name}.mat", mat)
    # tidy CSV: one row per (strategy, x, NH)
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["strategy", xkey, "NH", "SE_fp32", "SE_int8", "SE_proj", "viol", "bytes_int8", "params", "teacher_SE_fp32", "teacher_SE_int8"])
        for si, s in enumerate(STRATS):
            for xi, x in enumerate(xs):
                for hi, h in enumerate(nhs):
                    w.writerow([s, x, h] + [A[k][si, xi, hi] for k in ("fp32", "int8", "proj", "viol", "bytes", "params")] + [T["fp32"][xi], T["int8"][xi]])
    print(f"wrote {name}.mat / .csv   ({len(xs)} x-values, NH={nhs})")


def baselines():
    p = ROOT / "runs/baselines_N20.json"
    if not p.exists(): print("missing: runs/baselines_N20.json"); return
    d = json.load(open(p)); names, se, viol, proj = [], [], [], []
    for k, m in d["baselines"].items():
        names.append(k); se.append(m["se_avg"]); viol.append(m["viol_rate"]); proj.append(m["se_avg"] if m["viol_rate"] == 0 else np.nan)
    for k, m in d["results"].items():
        names.append(Path(k).parent.name + ("_INT8" if k.endswith("int8.tflite") else "")); se.append(m["soft"]["se_avg"]); viol.append(m["soft"]["viol_rate"]); proj.append(m["soft_proj"]["se_avg"])
    savemat(OUT / "baselines_N20.mat", {"names": np.array(names, dtype=object), "SE": np.array(se), "viol": np.array(viol), "SE_proj": np.array(proj),
                                        "test_samples": d["samples"]})
    with open(OUT / "baselines_N20.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["name", "SE", "viol", "SE_proj"]); [w.writerow(t) for t in zip(names, se, viol, proj)]
    print("wrote baselines_N20.mat / .csv")


def beta(rows):
    if not rows: return
    bs = sorted({r["beta"] for r in rows if r["role"] == "student"})
    out = {"beta": np.array(bs)}
    for strat, tag in (("teacher_student", ""), ("mutual", "mutual_")):
        st = [r for r in rows if r["role"] == "student" and r["strategy"] == strat]
        if not st: continue
        nhs = sorted({int(r["hidden"]) for r in st}); out[f"{tag}NH"] = np.array(nhs)
        for k in ("fp32", "int8", "proj", "viol"):
            M = np.full((len(bs), len(nhs)), np.nan)
            for r in st: M[bs.index(r["beta"]), nhs.index(int(r["hidden"]))] = r.get(C[k], np.nan)
            out[f"{tag}SE_{k}" if k != "viol" else f"{tag}viol"] = M
        # teacher: fixed for teacher-student (from the table-3 teacher), per-beta for mutual
        if strat == "mutual":
            M = np.full((len(bs), len(nhs)), np.nan)
            for r in rows:
                if r["role"] == "teacher" and r["strategy"] == "mutual":
                    h = int(str(r["run"]).split("_h")[1].split("_")[0]); M[bs.index(r["beta"]), nhs.index(h)] = r[C["fp32"]]
            out["mutual_teacher_SE"] = M
    t3 = load("runs/table3/table3.csv")
    t = [r for r in t3 if r["role"] == "teacher" and r["N"] == 20 and r["strategy"] == "self"]
    if t: out["teacher_SE_fp32"] = t[0][C["fp32"]]
    savemat(OUT / "beta.mat", out); print("wrote beta.mat")


if __name__ == "__main__":
    t3 = load("runs/table3/table3.csv"); t4 = load("runs/table4/table4.csv")
    if t3: table(t3, "N", "table3")
    if t4: table(t4, "P_dBm", "table4")
    baselines(); beta(load("runs/beta/beta.csv"))
    print(f"\n-> {OUT}")
