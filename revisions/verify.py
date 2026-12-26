"""Audit the released numerical tables and MCU measurements without training."""
from pathlib import Path
import csv
import hashlib
import importlib.util
import re
import statistics
import subprocess
import sys
import numpy as np
from iot_ra.config import load_config
from iot_ra.complexity import arch_counts
from iot_ra.channel import generate_channels
from iot_ra import baselines

root = Path(__file__).resolve().parent

def rows(name):
    with (root/"results"/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def check_group(table,scheme,precision,beta,expected):
    pairs = [(int(r["seed"]),float(r["se_avg"])) for r in table if r["scheme"]==scheme
             and r["precision"]==precision and float(r["beta"])==beta and r["role"]=="student"]
    assert sorted(k for k,v in pairs)==list(range(48,53))
    vals = [v for k,v in sorted(pairs)]
    avg = statistics.mean(vals)
    assert abs(avg-expected)<1e-7
    print(scheme,precision,beta,"SE mean %.7f, sample SD %.7f"%(avg,statistics.stdev(vals)))
    return np.asarray(vals)

def main():
    if not __debug__:
        raise RuntimeError("Run Python without -O so all checks execute.")
    cfg = load_config(None)
    assert cfg["train"]["seed"]==47 and cfg["I_thr_mw"]==cfg["noise_mw"]==3.981e-11
    assert arch_counts(20,10,cfg["student"])["params"]==151580
    shared = root/"firmware/shared"
    b = (shared/"student_int8.tflite").read_bytes()
    assert hashlib.sha256(b).hexdigest()=="232a0e802fb9cdc1781732e37f1495dd219a8721f0eac2f664e294ceee7e0696"
    assert b==bytes(int(x,16) for x in re.findall(r"0x([0-9a-fA-F]{2})",(shared/"model_data.h").read_text()))
    h = generate_channels(cfg,5000,seed=20270112)
    for file in sorted((root/"firmware").glob("replay*.py")):
        spec=importlib.util.spec_from_file_location(file.stem,file)
        client=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(client)
        np.testing.assert_array_equal(h[:1000].astype("<f4"),client.get_data())
    t = rows("final_H32_multiseed")
    for name in ("equal_power","waterfilling","iwf"):
        m,_=baselines.REFERENCES[name][0](h,cfg,return_alloc=True)
        ref,=[float(r["se_avg"]) for r in t if r["scheme"]==name]
        assert abs(m["se_avg"]-ref)<1e-6
        print(name, "SE %.7f"%m["se_avg"])
    del h
    ts=check_group(t,"teacher_student","fp32_torch",0.1,1.7681476)
    ctrl=check_group(t,"teacher_student","fp32_torch",1,1.6284194)
    check_group(t,"mutual","fp32_torch",0.1,1.7537654)
    check_group(t,"mutual","fp32_torch",1,1.6370962)
    q=rows("final_int8_h32_s48_52")
    fp=check_group(q,"teacher_student","fp32",0.1,1.7681476)
    np.testing.assert_allclose(ts,fp,rtol=0,atol=1e-6)
    quant=check_group(q,"teacher_student","int8",0.1,1.7605442)
    print("Paired TS difference", (ts-ctrl).mean(), "INT8 loss (%)",100*(1-quant.mean()/fp.mean()),flush=True)
    for path in ["measurements/verify_csi.py","measurements/source/verify_energy.py"]:
        subprocess.run([sys.executable,str(root/path)],check=True)
    print("Audit passed")

if __name__=="__main__":
    main()
