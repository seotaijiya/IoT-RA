"""Reconstructed command-line launcher. Run from the revision directory."""
import argparse
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from revlib import train, sh, base_cfg

def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["smoke","default","main","beta","network","ablation","int8"])
    parser.add_argument("--dry-run", action="store_true", help="Check settings and print the plan")
    parser.add_argument("--evaluate-only", action="store_true", help="Use previously trained checkpoints")
    parser.add_argument("--tf-python", default=sys.executable, help="Python with TensorFlow 2.14.0 for int8")
    a = parser.parse_args()
    tiny = a.group == "smoke"
    refs = ["equal_power","waterfilling","iwf"]
    if not tiny:
        refs.extend(["wmmse","pgd"])
    def job(out,name,method,seed,extra=(),teacher=None):
        args = [f"train.seed={seed}", *extra]
        if method == "teacher":
            args += ["train.strategy=self","train.model=teacher"]
        elif method == "ts":
            args += ["train.strategy=teacher_student",f"train.teacher_ckpt={out}/{teacher}/teacher.pt"]
        elif method == "ml":
            args += ["train.strategy=mutual"]
        elif method != "self":
            raise ValueError(method)
        if tiny:
            args += ["teacher.hidden=32","teacher.num_hidden_layers=2","train.epochs=2",
                     "train.samples_per_epoch=64","train.batch_size=16","train.val_samples=16","train.eval_every=1"]
        cfg = base_cfg(*args)
        if a.dry_run:
            print(out, name, cfg["train"]["strategy"], *args)
        elif a.evaluate_only:
            ckpt = Path(out)/name/("teacher.pt" if method=="teacher" else "student.pt")
            if not ckpt.is_file():
                raise FileNotFoundError(ckpt)
        else:
            train(name,out,*args)

    def collect(out, tag, tf=False):
        cmd = ["scripts/collect_extended.py",out,"--samples",16 if tiny else 5000,
               "--seed",20270112,"--out","runs/revision/"+tag]
        if not tf:
            cmd += ["--refs",*refs,"--no-tflite"]
        if a.dry_run:
            print(*cmd)
        else:
            sh(*cmd)

    if a.group == "int8":
        import subprocess
        os.environ.update(TCE_TF_PYTHON=str(Path(a.tf_python).absolute()), TCE_TFLITE_MODE="remote",
                          TCE_TFLITE_ROLES="student")
        out = "runs/int8"
        for seed in range(48,53):
            name = f"ts_b0.1_h32_s{seed}"
            src = Path("runs/main")/name
            dst = Path(out)/name
            if a.dry_run:
                print("Convert",src,"to",dst)
                continue
            if not a.evaluate_only:
                import shutil
                dst.mkdir(parents=True,exist_ok=True)
                for filename in ["student.pt","config.yaml"]:
                    shutil.copyfile(src/filename,dst/filename)
                sh("-m","iot_ra.export",dst/"student.pt","--prepare-only")
                subprocess.run([os.environ["TCE_TF_PYTHON"],"-m","iot_ra.export",
                                dst/"student_tf_bundle.npz","--bundle-only"],check=True)
            for filename in ["student.pt","student_fp32.tflite","student_int8.tflite","config.yaml"]:
                if not (dst/filename).is_file():
                    raise FileNotFoundError(dst/filename)
        collect(out,"int8",True)
        return

    if a.group in ("main","beta"):
        out = "runs/"+a.group
        widths = (32,) if a.group=="main" else (8,32,128)
        weights = (0.1,1.0) if a.group=="main" else (0.02,0.1,0.5,1.0)
        for seed in range(48,53):
            teacher = f"teacher_s{seed}"
            job(out,teacher,"teacher",seed)
            for width in widths:
                for b in weights:
                    for m in ("ts","ml"):
                        job(out,f"{m}_b{b:g}_h{width}_s{seed}",m,seed,
                            [f"student.hidden={width}",f"train.beta={b}"],teacher)
        collect(out,a.group)
        return

    if a.group == "ablation":
        out = "runs/ablation"
        for b in (0.1,0.5,0.9,0.99,1.0):
            job(out,f"ml_bt{b:g}","ml",47,[f"train.beta_teacher={b}"])
        job(out,"teacher","teacher",47)
        job(out,"teacher_half","teacher",47,["train.epochs=500"])
        job(out,"ts","ts",47,teacher="teacher")
        job(out,"ts_half","ts",47,teacher="teacher_half")
        job(out,"self","self",47)
        job(out,"self_2E","self",47,["train.epochs=2000"])
        for m in ("self","ts"):
            job(out,m+"_entropy",m,47,["train.lam=[1.0,0.5,0.1]"],"teacher")
        collect(out,a.group)
        return

    settings = [(a.group,[])]
    if a.group=="network":
        settings = [("default",[]),("N10",["N=10"]),("N30",["N=30"]),
                    ("K5",["K=5"]),("K20",["K=20"])]
        settings += [(f"INR{x}",[f"I_thr_mw={3.981e-11*10**(x/10):.14e}"]) for x in (-6,10,34)]
    for tag,options in settings:
        out = "runs/"+tag
        for m in ("teacher","self","ts","ml") if tag in ("smoke","default") else ("teacher","self","ts"):
            job(out,m,m,47,options,"teacher")
        collect(out,tag)

if __name__ == "__main__":
    main()
