"""TensorFlow-only inference worker. The parent uses NumPy files, never torch."""
import os, sys, json, argparse, contextlib, traceback
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np

def serve():
    # Protocol messages alone go to stdout. Any third-party Python prints go to stderr.
    protocol=sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        from iot_ra.evaluate import tflite_predict_local
        for line in sys.stdin:
            try:
                r=json.loads(line)
                x=np.load(r['input'],allow_pickle=False)
                p,q=tflite_predict_local(r['model'],x)
                np.savez(r['output'],probs=p,power=q)
                answer={'ok':True}
            except Exception:
                answer={'ok':False,'error':traceback.format_exc()}
            protocol.write(json.dumps(answer)+'\n'); protocol.flush()

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--serve',action='store_true',required=True); ap.parse_args(); serve()
