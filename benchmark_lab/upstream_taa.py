"""Run the upstream real TAA/DLAA standalone validation harness, without ComfyUI."""
from __future__ import annotations
import os, subprocess, sys, time, uuid
from pathlib import Path
from .common import write_json, read_json, sha256, git_state, utc
from .telemetry import GPU, Sampler, summarize
from .runner import save_csv


def command(source, output, frames, size, repeats, warmups, preset, video=None):
    root=Path(source).resolve(); script=root/'tests'/'taa_dlaa'/'benchmark_taadlaa.py'
    if not script.is_file(): raise ValueError('Missing upstream tests/taa_dlaa/benchmark_taadlaa.py; use a trusted comfyui-solricks source checkout, not a ComfyUI installation')
    if frames<2 or repeats<1 or warmups<0: raise ValueError('Invalid frames, repeats or warmups')
    if not (root/'nodes'/'VideoTAADLAA.py').is_file(): raise ValueError('Missing upstream VideoTAADLAA.py')
    cmd=[sys.executable,str(script),'--node-dir',str(root),'--device','cuda','--frames',str(frames),'--synthetic-size',size,'--presets',preset,'--repeats',str(repeats),'--warmups',str(warmups),'--output',str(Path(output).resolve())]
    if video: cmd+=['--video',str(Path(video).resolve()),'--full-frame']
    return cmd


def run_taa(source,out,gpu_index=None,frames=8,size='256x256',repeats=3,warmups=1,preset='Balanced',video=None,timeout=3600):
    import importlib.util
    if importlib.util.find_spec('safetensors') is None: raise RuntimeError('Install safetensors in the Lab .venv: python -m pip install safetensors')
    from .native import check
    runtime=check(gpu_index)
    root=Path(out).resolve()/('video_taa_dlaa-'+uuid.uuid4().hex[:12]); target=root/'upstream_results.json'
    cmd=command(source,target,frames,size,repeats,warmups,preset,video); root.mkdir(parents=True)
    source=Path(source).resolve(); g=GPU(gpu_index); sampler=None; code=None
    try:
        files=[source/'nodes'/'VideoTAADLAA.py',*sorted(p for p in (source/'nodes'/'taa_dlaa').rglob('*') if p.is_file() and p.suffix in ('.py','.safetensors','.pth')),*sorted((source/'tests'/'taa_dlaa').glob('*.py'))]
        write_json(root/'environment.json',runtime); write_json(root/'manifest.json',{'backend':'upstream_taa_standalone','created_utc':utc(),'source_git':git_state(source),'command':cmd,'source_hashes':{str(p.relative_to(source)):sha256(p) for p in files},'input_video_sha256':sha256(video) if video else None,'measurement_scope':'Upstream per-preset timings and allocator peaks; external NVML/RAM samples cover whole subprocess including setup and analysis; no per-arm board energy attribution.'})
        print(f'Results: {root}',flush=True)
        with (root/'upstream.log').open('wb') as log:
            proc=subprocess.Popen(cmd,cwd=source,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g.info['uuid'],PYTHONUNBUFFERED='1'),stdout=log,stderr=subprocess.STDOUT)
            try:
                with Sampler(g,proc.pid,.1) as sampler:
                    start=time.monotonic(); last=start
                    while proc.poll() is None:
                        if time.monotonic()-start>timeout: raise TimeoutError('Upstream TAA exceeded timeout')
                        if time.monotonic()-last>=5:
                            sample=sampler.rows[-1]; print(f'  Running actual TAA/DLAA | {time.monotonic()-start:.0f} s | GPU {sample.get("gpu_util_pct")} % | {sample.get("gpu_temp_c")} C',flush=True); last=time.monotonic()
                        time.sleep(.2)
                    code=proc.returncode
            finally:
                if proc.poll() is None: proc.kill();proc.wait()
        if code!=0 or not target.is_file(): raise RuntimeError(f'Upstream benchmark failed ({code}); see {root}/upstream.log')
        results=read_json(target)
        if results.get('device')!='cuda': raise RuntimeError('Upstream benchmark did not report CUDA')
        lines=['# AI Benchmark Lab — Video TAA + DLAA','','Actual upstream standalone node test. No ComfyUI server or installation required.','','- Raw per-preset performance and reference quality: `upstream_results.json`','- Hardware: `environment.json`','- Source, weight and input fingerprints: `manifest.json`','- Aggregate NVML/RAM observations: `telemetry.csv` and `aggregate_telemetry.json`','- Log: `upstream.log`','','Board-level telemetry spans the entire upstream subprocess, including initialization and CPU metric computation; it is **not** per-preset power/energy. Use raw upstream JSON for per-preset timings and PyTorch allocator peaks.','']
        (root/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8'); return root
    finally:
        if sampler is not None:
            save_csv(root/'telemetry.csv',sampler.rows); write_json(root/'aggregate_telemetry.json',dict(summarize(sampler.rows,.1),telemetry_error=sampler.error))
        g.close()
