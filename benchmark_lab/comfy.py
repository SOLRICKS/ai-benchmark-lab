from __future__ import annotations
import os, socket, subprocess, time
from pathlib import Path
import requests, psutil

class Server:
    """Dedicated local process; no requests to or changes in an existing server."""
    def __init__(self,comfy,python,gpu,out,extra_args=(),startup_timeout=180):
        self.comfy=Path(comfy); self.python=Path(python); self.gpu=gpu; self.out=Path(out); self.extra_args=extra_args; self.startup_timeout=startup_timeout
        self.proc=None; self.log=None; self.http=requests.Session(); self.http.trust_env=False
    def __enter__(self):
        self.out.mkdir(parents=True,exist_ok=True)
        with socket.socket() as s:
            s.bind(('127.0.0.1',0)); port=s.getsockname()[1]
        self.url=f'http://127.0.0.1:{port}'
        self.command=[str(self.python),str(self.comfy/'main.py'),'--listen','127.0.0.1','--port',str(port),'--cache-none','--disable-auto-launch','--output-directory',str(self.out/'media'),*self.extra_args]
        self.log=(self.out/'server.log').open('wb')
        try:
            self.proc=subprocess.Popen(self.command,cwd=self.comfy,env=dict(os.environ,CUDA_VISIBLE_DEVICES=self.gpu['uuid'],PYTHONUNBUFFERED='1'),stdout=self.log,stderr=subprocess.STDOUT)
            deadline=time.monotonic()+self.startup_timeout
            while time.monotonic()<deadline:
                if self.proc.poll() is not None: raise RuntimeError('ComfyUI exited at startup; see server.log')
                try:
                    if self.http.get(self.url+'/system_stats',timeout=2).ok: return self
                except requests.RequestException: pass
                time.sleep(.5)
            raise TimeoutError('ComfyUI startup timed out; see server.log')
        except BaseException:
            self.__exit__(None,None,None); raise
    def __exit__(self,*args):
        try:
            if self.proc and self.proc.poll() is None:
                try: children=psutil.Process(self.proc.pid).children(recursive=True)
                except psutil.Error: children=[]
                for child in children:
                    try: child.terminate()
                    except psutil.Error: pass
                self.proc.terminate()
                try: self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired: self.proc.kill(); self.proc.wait()
                _, alive=psutil.wait_procs(children,timeout=5)
                for child in alive:
                    try: child.kill()
                    except psutil.Error: pass
        finally:
            if self.log: self.log.close()
            self.http.close()
    def stats(self):
        r=self.http.get(self.url+'/system_stats',timeout=10); r.raise_for_status(); return r.json()
    def execute(self,workflow,timeout,poll=.25):
        start=time.perf_counter()
        r=self.http.post(self.url+'/prompt',json={'prompt':workflow},timeout=30)
        if not r.ok: raise RuntimeError(f'Prompt rejected: {r.status_code} {r.text[:3000]}')
        prompt_id=r.json()['prompt_id']
        deadline=start+timeout
        while time.perf_counter()<deadline:
            if self.proc.poll() is not None: raise RuntimeError('ComfyUI exited during prompt')
            h=self.http.get(self.url+'/history/'+prompt_id,timeout=15); h.raise_for_status()
            result=h.json().get(prompt_id)
            if result is not None:
                status=result.get('status',{})
                if status.get('status_str')!='success' or not status.get('completed'): raise RuntimeError(f'Prompt failed: {status}')
                cached=[node for event,data in status.get('messages',[]) if event=='execution_cached' for node in data.get('nodes',[])]
                if cached: raise RuntimeError(f'Unexpected cached nodes: {cached}')
                return {'prompt_id':prompt_id,'wall_time_s':time.perf_counter()-start,'history':result,'cached_nodes':cached}
            time.sleep(poll)
        raise TimeoutError(f'Prompt exceeded {timeout} seconds')
