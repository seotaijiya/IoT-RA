"""TensorFlow runtime isolation. Default: never import TF in the training process."""
from __future__ import annotations
import os, sys, subprocess, json, hashlib, tempfile, atexit
from pathlib import Path
from functools import lru_cache
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / 'runs/_runtime/tf_python.json'
WORKER = ROOT / 'scripts/tf_worker.py'

def sha256(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def register_tf():
    import tensorflow as tf
    REGISTRY.parent.mkdir(parents=True,exist_ok=True)
    REGISTRY.write_text(json.dumps({'python':sys.executable,'tensorflow':tf.__version__,'prefix':sys.prefix,'path':os.environ.get('PATH','')},indent=2))
    print('TensorFlow interpreter registered:',sys.executable,tf.__version__,flush=True)

def tf_python():
    p = os.environ.get('TCE_TF_PYTHON')
    if not p and REGISTRY.is_file(): p=json.loads(REGISTRY.read_text())['python']
    if not p or not Path(p).is_file():
        raise RuntimeError('TensorFlow interpreter not registered on this computer. Run run_22_export_tensorflow.py or run_tf_check.py in the TensorFlow PyCharm interpreter.')
    return str(Path(p).absolute())

def enabled():
    return os.environ.get('TCE_TFLITE_MODE','off').lower() in ('remote','local')

def role_enabled(role):
    return enabled() and role in os.environ.get('TCE_TFLITE_ROLES','student').split(',')

@lru_cache(maxsize=1024)
def _hash_for_stat(path,size,mtime_ns):
    return sha256(path)

def file_hash(path):
    path=Path(path).resolve(); s=path.stat()
    return _hash_for_stat(str(path),s.st_size,s.st_mtime_ns)

def validate_export(pt, require_headers=False):
    """Reject old/stale/missing exports. A successful report is the commit marker."""
    pt=Path(pt); report=pt.with_name(pt.stem+'_export.json')
    if not report.is_file(): raise RuntimeError(f'Missing export report for {pt}. Run 21 then 22.')
    r=json.loads(report.read_text())
    if r.get('checkpoint_sha256')!=file_hash(pt):
        raise RuntimeError(f'Export is not from the current checkpoint: {pt}. Run 21 then 22.')
    for tag in ('fp32','int8'):
        f=pt.with_name(pt.stem+'_'+tag+'.tflite')
        if not f.is_file() or r.get('models',{}).get(tag,{}).get('sha256')!=file_hash(f):
            raise RuntimeError(f'Missing or stale {tag} model: {f}. Run 22.')
    if require_headers:
        folder=pt.parent/('mcu' if pt.stem=='student' else 'mcu_teacher')
        for name in ('model_data.h','model_data_fp32.h','test_data.h','e2e_data.h'):
            f=folder/name
            if not f.is_file() or r.get('header_sha256',{}).get(name)!=file_hash(f):
                raise RuntimeError(f'Missing or stale MCU header: {f}. Run 22 with headers.')
    return r

_worker=None

def close_worker():
    global _worker
    if _worker is not None:
        try:
            if _worker.stdin: _worker.stdin.close()
            _worker.wait(timeout=5)
        except Exception:
            _worker.kill(); _worker.wait()
        _worker=None
atexit.register(close_worker)

def remote_predict(path,x):
    """One persistent TF-only child per evaluator; no imports of TF here."""
    global _worker
    if _worker is None or _worker.poll() is not None:
        close_worker()
        exe=tf_python()
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1','TF_CPP_MIN_LOG_LEVEL':'2'}
        # Use the registered TF environment's PATH (not CUDA/Torch DLL search paths).
        if REGISTRY.is_file():
            r=json.loads(REGISTRY.read_text())
            if Path(r['python']).resolve()==Path(exe).resolve() and r.get('path'):
                env['PATH']=r['path']
                if r.get('prefix'): env['CONDA_PREFIX']=r['prefix']
        # On Windows, absolute Python alone may not find its environment's DLLs.
        if os.name=='nt':
            d=Path(exe).parent
            prefix=d.parent if d.name.lower()=='scripts' else d
            dirs=[d,prefix,prefix/'Library'/'bin',prefix/'DLLs',prefix/'Scripts']
            env['PATH']=os.pathsep.join([str(p) for p in dirs if p.is_dir()]+[env.get('PATH','')])
        for k in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV'): env.pop(k,None)
        _worker=subprocess.Popen([exe,str(WORKER),'--serve'],cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf-8',bufsize=1)
    with tempfile.TemporaryDirectory(prefix='tce_tf_') as tmp:
        inp=Path(tmp)/'input.npy'; out=Path(tmp)/'output.npz'
        np.save(inp,np.asarray(x,dtype=np.float32),allow_pickle=False)
        request={'model':str(Path(path).resolve()),'input':str(inp),'output':str(out)}
        try:
            _worker.stdin.write(json.dumps(request)+'\n'); _worker.stdin.flush()
            line=_worker.stdout.readline()
            if not line: raise RuntimeError('TensorFlow worker exited; see its error in the console.')
            response=json.loads(line)
            if not response.get('ok'): raise RuntimeError(response.get('error','TensorFlow inference failed'))
            with np.load(out,allow_pickle=False) as z: p,q=z['probs'],z['power']
            if len(p)!=len(x) or len(q)!=len(x) or not np.isfinite(p).all() or not np.isfinite(q).all():
                raise RuntimeError('Invalid TensorFlow output')
            return p,q
        except Exception:
            close_worker(); raise

def predict(path,x):
    mode=os.environ.get('TCE_TFLITE_MODE','off').lower()
    if mode=='remote': return remote_predict(path,x)
    if mode=='local':
        from .evaluate import tflite_predict_local
        return tflite_predict_local(path,x)
    raise RuntimeError('TFLite evaluation is disabled in PyTorch-only mode. Use run_23_evaluate_split.py.')
