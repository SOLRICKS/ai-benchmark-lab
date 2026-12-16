from __future__ import annotations
import hashlib, json, os, platform, subprocess, sys, importlib.metadata
from pathlib import Path
from datetime import datetime, timezone

def utc():
    return datetime.now(timezone.utc).isoformat()

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    temp.replace(path)

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def git_state(path):
    def run(*args):
        try: return subprocess.check_output(['git','-C',str(path),*args], stderr=subprocess.DEVNULL, text=True, timeout=15).strip()
        except (OSError, subprocess.SubprocessError): return None
    revision=run('rev-parse','HEAD'); status=run('status','--porcelain') if revision else None
    return {'commit':revision,'dirty': bool(status) if status is not None else None,'status':status}

def environment(comfy, python, gpu):
    import psutil
    packages={}
    for name in ['numpy','opencv-python-headless','psutil','nvidia-ml-py','matplotlib','requests']:
        try: packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name]=None
    code='import json,sys,torch; print(json.dumps({"python":sys.version,"torch":torch.__version__,"cuda_build":torch.version.cuda,"cuda_available":torch.cuda.is_available(),"gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,"compute_capability":torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None}))'
    try:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu['uuid'])
        out=subprocess.check_output([str(python),'-c',code],env=env,cwd=comfy,text=True,stderr=subprocess.STDOUT,timeout=90)
        runtime=json.loads(out.strip().splitlines()[-1])
    except (OSError, ValueError, subprocess.SubprocessError, KeyError) as e: runtime={'error':str(e)}
    return {'timestamp_utc':utc(),'platform':platform.platform(),'cpu':platform.processor() or platform.machine(),'logical_cpus':psutil.cpu_count(),'ram_total_bytes':psutil.virtual_memory().total,'runner_python':sys.version,'packages':packages,'gpu':gpu,'comfy_runtime':runtime,'comfy_git':git_state(comfy),'solricks_git':git_state(Path(comfy)/'custom_nodes'/'comfyui-solricks') if (Path(comfy)/'custom_nodes'/'comfyui-solricks').exists() else None,'lab_git':git_state(Path(__file__).resolve().parents[1])}
