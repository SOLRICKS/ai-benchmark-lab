"""Standalone CUDA workloads. Never imports ComfyUI or silently uses CPU."""
from __future__ import annotations
import argparse, math, os, platform, subprocess, sys, time, traceback, uuid
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import psutil
from .common import read_json, write_json, sha256, utc, git_state
from .runner import plan, save_csv
from .telemetry import GPU, Sampler, summarize

DTYPES=('float16','bfloat16','float32')
WORKLOADS=('attention','matmul')

def validate_spec(s):
    if s['workload'] not in WORKLOADS or s['dtype'] not in DTYPES or s['mode'] not in ('cold','warm'):
        raise ValueError('Invalid native workload, dtype or mode')
    for key,lo,hi in [('repeats',1,100),('iterations',1,10000),('warmups',0,1000),('size',64,16384),('heads',1,64),('head_dim',8,256),('seed',0,2**32-1)]:
        x=s[key]
        if type(x) is not int or not lo<=x<=hi: raise ValueError(f'{key} must be an integer in [{lo}, {hi}]')
    if s['mode']=='cold' and s['warmups']!=0: raise ValueError('Cold mode requires zero warmups')
    if s['mode']=='warm' and s['warmups']<1: raise ValueError('Warm mode requires at least one warmup')
    for k,lo in [('interval',.05),('cooldown',0),('timeout',1)]:
        if not math.isfinite(s[k]) or s[k]<lo: raise ValueError(f'Invalid {k}')
    if s['workload']=='matmul' and s['dtype']!='float32': raise ValueError('Matmul precision experiment requires float32')
    return s

def torch_cuda():
    try: import torch
    except ImportError as e: raise RuntimeError('PyTorch missing. Install the CUDA wheel in the Lab .venv (see README).') from e
    if not torch.version.cuda or not torch.cuda.is_available():
        raise RuntimeError('CUDA PyTorch or compatible NVIDIA driver unavailable; CPU fallback is disabled.')
    return torch

def runtime_info(t):
    return {'torch':str(t.__version__),'cuda_build':t.version.cuda,'cudnn':t.backends.cudnn.version(),'cuda_available':True,'cuda_device_count':t.cuda.device_count(),'cuda_device':t.cuda.get_device_name(0),'compute_capability':list(t.cuda.get_device_capability(0)),'cuda_arch_list':t.cuda.get_arch_list(),'python':sys.version}

def check(index=None):
    import json
    g=GPU(index)
    try:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=g.info['uuid'])
        probe=subprocess.run([sys.executable,'-m','benchmark_lab.native','probe'],env=env,capture_output=True,text=True,timeout=90)
        if probe.returncode: raise RuntimeError('CUDA preflight failed: '+probe.stderr.strip())
        return {'runtime':json.loads(probe.stdout.strip().splitlines()[-1]),'nvml':g.info,'sensors':g.sample(),'cuda_smoke_test':'passed'}
    finally:g.close()

def make_inputs(t,s,device='cpu'):
    # CPU generator is used identically for A/B; actual input hash checked after transfer preparation.
    gen=t.Generator(device='cpu').manual_seed(s['seed']); dtype=getattr(t,s['dtype']); n=s['size']
    shape=(1,s['heads'],n,s['head_dim']) if s['workload']=='attention' else (n,n)
    count=3 if s['workload']=='attention' else 2
    return tuple(t.randn(shape,generator=gen,dtype=t.float32).to(dtype).contiguous().to(device) for _ in range(count))

def operation(t,s,variant,inputs):
    if s['workload']=='attention':
        from torch.nn.attention import sdpa_kernel, SDPBackend
        # Baseline explicitly selects math; candidate uses default dispatcher, not a claimed particular kernel.
        ctx=sdpa_kernel(SDPBackend.MATH) if variant=='baseline' else nullcontext()
        with ctx: return t.nn.functional.scaled_dot_product_attention(*inputs,dropout_p=0.,is_causal=False)
    # Document precision change explicitly. Candidate may fall back on some devices.
    t.set_float32_matmul_precision('highest' if variant=='baseline' else 'high')
    return inputs[0]@inputs[1]

def compare_outputs(a,b,dtype,workload):
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Output shape mismatch or non-finite values')
    a=a.astype(np.float64); b=b.astype(np.float64); d=b-a
    max_abs=float(np.max(np.abs(d))); rmse=float(np.sqrt(np.mean(d*d))); rms=float(np.sqrt(np.mean(a*a)))
    rel=rmse/max(rms,1e-12)
    # Explicit engineering tolerances, not perceptual or universal acceptance criteria.
    tolerance=0.02 if dtype=='bfloat16' else (0.005 if dtype=='float16' or workload=='matmul' else 0.0001)
    return {'max_abs_error':max_abs,'rmse':rmse,'relative_rmse':rel,'relative_rmse_limit':tolerance,'within_tolerance':rel<=tolerance,'identical':bool(np.array_equal(a,b))}

def work(spec_path,trial_path,variant):
    s=validate_spec(read_json(spec_path)); trial=Path(trial_path); row={'status':'failed'}; sampler=None; g=None
    try:
        t=torch_cuda(); g=GPU(s['gpu_index']); t.cuda.set_device(0)
        if t.cuda.device_count()!=1: raise RuntimeError('Expected exactly one visible CUDA device')
        if s['dtype']=='bfloat16' and not t.cuda.is_bf16_supported(): raise RuntimeError('BF16 unsupported on selected device')
        write_json(trial/'runtime.json',runtime_info(t))
        # Conservative admission: do not automatically shrink a fixed test on another GPU.
        n=s['size']; estimate=(s['heads']*n*n*4*4+s['heads']*n*s['head_dim']*4*8) if s['workload']=='attention' else n*n*4*8
        free,_=t.cuda.mem_get_info()
        if estimate>free*.75: raise RuntimeError(f'Fixed workload exceeds conservative free VRAM budget ({estimate} bytes estimated). Choose smaller --size for a separate experiment.')
        with t.inference_mode():
            cpu=make_inputs(t,s)
            import hashlib
            h=hashlib.sha256()
            for x in cpu: h.update(x.view(t.uint8).numpy().tobytes())
            row['input_sha256']=h.hexdigest(); inputs=tuple(x.to('cuda') for x in cpu); del cpu
            t.cuda.synchronize()
            for _ in range(s['warmups']): y=operation(t,s,variant,inputs); del y
            t.cuda.synchronize(); t.cuda.reset_peak_memory_stats()
            row['initial_torch_allocated_bytes']=int(t.cuda.memory_allocated()); row['initial_torch_reserved_bytes']=int(t.cuda.memory_reserved())
            begin=t.cuda.Event(enable_timing=True); end=t.cuda.Event(enable_timing=True)
            print(f'  Measuring {s["iterations"]} CUDA operations ({s["mode"]})',flush=True)
            with Sampler(g,os.getpid(),s['interval']) as sampler:
                start=time.perf_counter(); begin.record(); last=time.monotonic()
                for i in range(s['iterations']):
                    y=operation(t,s,variant,inputs)
                    if i+1<s['iterations']: del y
                    if time.monotonic()-last>=2:
                        # Read sampled values without forcing GPU synchronization mid-loop.
                        sample=sampler.rows[-1] if sampler.rows else {}
                        v=sample.get('device_vram_used_bytes'); p=sample.get('gpu_power_w'); temp=sample.get('gpu_temp_c')
                        print(f'  Submitted {i+1}/{s["iterations"]} | VRAM {v/2**30:.2f} GiB' if v is not None else f'  Submitted {i+1}/{s["iterations"]} | VRAM N/A',f'| {temp} C | {p} W',flush=True); last=time.monotonic()
                end.record(); t.cuda.synchronize(); elapsed=time.perf_counter()-start
            row.update(wall_time_s=elapsed,cuda_event_time_s=begin.elapsed_time(end)/1000,iterations=s['iterations'],mean_operation_ms=elapsed*1000/s['iterations'],peak_torch_allocated_bytes=int(t.cuda.max_memory_allocated()),peak_torch_reserved_bytes=int(t.cuda.max_memory_reserved()))
            result=y.detach().float().cpu().numpy()
            if not np.isfinite(result).all(): raise RuntimeError('Non-finite CUDA result')
            np.save(trial/'output.npy',result,allow_pickle=False); row['output_sha256']=sha256(trial/'output.npy'); row['status']='ok'
    except Exception as e:
        row['error']=str(e); (trial/'error.txt').write_text(traceback.format_exc(),encoding='utf-8'); print(f'  Failed: {e}',flush=True)
    finally:
        if sampler is not None:
            save_csv(trial/'telemetry.csv',sampler.rows); row.update(summarize(sampler.rows,s['interval'])); row['telemetry_error']=sampler.error
            if sampler.error or row['samples']<2: row.update(status='failed',error='Incomplete telemetry')
            # Very short windows cannot establish reliable board-power integration.
            if row.get('sampling_window_s',0)<max(.5,3*s['interval']): row['gpu_energy_estimate_j']=None
        if g:g.close()
        write_json(trial/'result.json',row)
    return 0 if row['status']=='ok' else 1

def run_native(s,out):
    s=validate_spec(dict(s)); g=GPU(s['gpu_index']); s['gpu_index']=g.info['index']
    try:
        root=Path(out).resolve()/('cuda_'+s['workload']+'-'+uuid.uuid4().hex[:12]); root.mkdir(parents=True)
        print(f'Results: {root}',flush=True); spec=root/'native_spec.json'; write_json(spec,s)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=g.info['uuid'],PYTHONUNBUFFERED='1')
        # Probe in separate process so the controller never allocates GPU memory.
        probe=subprocess.run([sys.executable,'-m','benchmark_lab.native','probe'],env=env,capture_output=True,text=True,timeout=90)
        if probe.returncode: raise RuntimeError('CUDA preflight failed: '+probe.stderr.strip())
        rt=__import__('json').loads(probe.stdout.strip().splitlines()[-1])
        write_json(root/'environment.json',{'timestamp_utc':utc(),'platform':platform.platform(),'cpu':platform.processor() or platform.machine(),'ram_total_bytes':psutil.virtual_memory().total,'gpu':g.info,'runtime':rt,'lab_git':git_state(Path(__file__).resolve().parents[1])})
        labels={'attention':('PyTorch SDPA math backend','PyTorch SDPA automatic dispatch'),'matmul':('Float32 matmul highest precision','Float32 matmul high precision')}
        manifest={'config':{'technology':'cuda_'+s['workload'],'controlled_variables':s},'backend':'standalone_cuda','measurement_scope':'CUDA operation block only; Python/Torch startup, input preparation, warmup and output serialization excluded. Cold = zero warmup, not process startup time. Fresh worker per arm. CUDA event time includes device stream timeline.','asset_manifest_complete':True,'baseline':labels[s['workload']][0],'candidate':labels[s['workload']][1],'native_source_sha256':sha256(Path(__file__)),'spec_sha256':sha256(spec),'note':'Synthetic tensor workload; not a SOLRICKS node or full model benchmark. Auto dispatch may select the same backend.'}
        write_json(root/'manifest.json',manifest); order=plan(s['repeats'],s['seed']); rows=[]
        try:
            for idx,(pair,variant) in enumerate(order,1):
                trial=root/f'{pair:03d}-{variant}'; trial.mkdir(); print(f'[{idx}/{len(order)}] Pair {pair}: {variant}',flush=True); time.sleep(s['cooldown'])
                cmd=[sys.executable,'-m','benchmark_lab.native','worker',str(spec),str(trial),variant]
                proc=subprocess.Popen(cmd,env=env)
                try: code=proc.wait(timeout=s['timeout'])
                except BaseException:
                    proc.kill(); proc.wait(); raise
                row=read_json(trial/'result.json') if (trial/'result.json').is_file() else {'status':'failed','error':f'Worker exited {code} without result'}
                if code and row['status']=='ok': row.update(status='failed',error=f'Worker exit {code}')
                row.update(pair=pair,variant=variant,trial=trial.name); rows.append(row)
                partner=next((r for r in rows if r['pair']==pair and r['variant']!=variant),None)
                if partner and partner['status']==row['status']=='ok':
                    a,b=(partner,row) if variant=='candidate' else (row,partner)
                    try:
                        if a['input_sha256']!=b['input_sha256']: raise ValueError('Different A/B input hashes')
                        cmp=compare_outputs(np.load(root/a['trial']/'output.npy',allow_pickle=False),np.load(root/b['trial']/'output.npy',allow_pickle=False),s['dtype'],s['workload']); b.update({f'numerical_{k}':v for k,v in cmp.items()}); write_json(root/f'pair-{pair:03d}-quality.json',cmp)
                        if not cmp['within_tolerance']: b.update(status='failed',error='Numerical tolerance exceeded')
                    except Exception as e: b.update(status='failed',error=str(e))
                write_json(root/'results.json',rows); save_csv(root/'results.csv',rows)
                print(f'  {row["status"]} | {row.get("wall_time_s","N/A")} s',flush=True)
        finally:
            if rows:
                from .report import report
                report(root)
        return root,len(rows)==len(order) and all(r['status']=='ok' for r in rows)
    finally:g.close()

def main():
    import json
    if sys.argv[1:]==['probe']:
        try:
            t=torch_cuda(); x=t.ones((16,16),device='cuda'); y=x@x; t.cuda.synchronize(); assert y[0,0].item()==16.; print(json.dumps(runtime_info(t))); return 0
        except Exception as e: print(str(e),file=sys.stderr); return 1
    if len(sys.argv)==5 and sys.argv[1]=='worker': return work(*sys.argv[2:])
    return 2
if __name__=='__main__': raise SystemExit(main())
