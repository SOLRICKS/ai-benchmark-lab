from __future__ import annotations
import csv, random, time, uuid, traceback, math
from fnmatch import fnmatchcase
from pathlib import Path
from .common import read_json,write_json,sha256,utc,environment
from .telemetry import GPU,Sampler,summarize
from .comfy import Server

TECHNOLOGIES=('gpu_optimizer','truehdr','video_taa_dlaa','shot_repair','natural_facial_motion','silent_acting')

def validate_workflow(w):
    if not isinstance(w,dict) or not w or any(not isinstance(n,dict) or not isinstance(n.get('class_type'),str) or not isinstance(n.get('inputs'),dict) for n in w.values()): raise ValueError('Use ComfyUI API format (not UI workflow JSON)')
    return w

def resolve(base,p): return (base/Path(p)).resolve()

def load_config(path):
    path=Path(path).resolve(); c=read_json(path); base=path.parent
    if c.get('technology') not in TECHNOLOGIES: raise ValueError('Unknown technology')
    if set(c.get('workflows',{}))!={'baseline','candidate'}: raise ValueError('Exactly baseline and candidate workflows required')
    workflows={k:resolve(base,v) for k,v in c['workflows'].items()}
    for p in workflows.values(): validate_workflow(read_json(p))
    if sha256(workflows['baseline'])==sha256(workflows['candidate']): raise ValueError('Workflows are byte-identical')
    repeats=c.get('repeats',3); warmups=c.get('warmups',0); interval=c.get('sample_interval_s',.1)
    if type(repeats) is not int or repeats<1 or type(warmups) is not int or warmups<0 or not isinstance(interval,(int,float)) or not math.isfinite(interval) or interval<.05: raise ValueError('Invalid repeat/warmup/sample configuration')
    for key,default,minimum in [('cooldown_s',10,0),('startup_timeout_s',180,1),('timeout_s',3600,1)]:
        value=c.get(key,default)
        if not isinstance(value,(int,float)) or not math.isfinite(value) or value<minimum: raise ValueError(f'Invalid {key}')
    assets={str(name):resolve(base,p) for name,p in c.get('assets',{}).items()}
    for p in assets.values():
        if not p.is_file(): raise ValueError(f'Missing asset: {p}')
    if not c.get('controlled_variables') or not c.get('change_description'): raise ValueError('Document controlled variables and the intended change')
    quality=c.get('quality')
    if quality is not None:
        if c['technology']=='truehdr' or not isinstance(quality,dict) or quality.get('confirm_sdr') is not True or not isinstance(quality.get('media_glob'),str) or not quality['media_glob']: raise ValueError('Quality requires explicit SDR confirmation and media_glob; HDR profile excluded')
        if quality.get('reference_asset') is not None and quality['reference_asset'] not in assets: raise ValueError('Unknown quality reference asset')
    return c,workflows,assets

def plan(repeats,seed):
    rng=random.Random(seed); out=[]
    for i in range(repeats):
        variants=['baseline','candidate']; rng.shuffle(variants)
        out.extend((i+1,v) for v in variants)
    return out

def save_csv(path,rows):
    if not rows: return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)

def run(config,comfy,python,out,gpu_index=None,extra_args=()):
    c,paths,assets=load_config(config); comfy=Path(comfy).resolve(); python=Path(python).expanduser().absolute()
    if not (comfy/'main.py').is_file() or not python.is_file(): raise ValueError('Invalid ComfyUI directory or Python executable')
    forbidden=('--listen','--port','--cache','--cuda-device','--output-directory','--cpu','--directml','--device','--auto-launch')
    if any(str(arg).startswith(forbidden) for arg in extra_args): raise ValueError('Do not override isolation/device/cache/output flags')
    gpu=GPU(gpu_index)
    try:
        root=Path(out).resolve()/(c['technology']+'-'+uuid.uuid4().hex[:12]); root.mkdir(parents=True)
        print(f'Results: {root}',flush=True)
        env=environment(comfy,python,gpu.info); write_json(root/'environment.json',env)
        if not env['comfy_runtime'].get('cuda_available'): raise RuntimeError('Selected ComfyUI interpreter cannot use CUDA; see environment.json')
        if tuple(env['comfy_runtime'].get('compute_capability') or ())==(): raise RuntimeError('CUDA capability unavailable')
        manifest={'config':c,'created_utc':utc(),'workflows':{},'assets':{name:{'path':str(p),'sha256':sha256(p),'bytes':p.stat().st_size} for name,p in assets.items()},'extra_comfy_args':list(extra_args),'measurement_scope':'HTTP submit to completed history; dedicated ComfyUI process per trial; startup and warmups excluded; output encoding included','asset_manifest_complete':False}
        workflows={}
        for k,p in paths.items():
            workflows[k]=read_json(p); target=root/f'{k}.api.json'; write_json(target,workflows[k]); manifest['workflows'][k]={'source_sha256':sha256(p),'snapshot_sha256':sha256(target)}
        if workflows['baseline']==workflows['candidate']: raise ValueError('Workflows are semantically identical')
        write_json(root/'manifest.json',manifest)
        rows=[]; order=plan(c.get('repeats',3),c.get('order_seed',2026)); interval=c.get('sample_interval_s',.1)
        for pair,variant in order:
            trial=root/f'{pair:03d}-{variant}'; trial.mkdir(); row={'pair':pair,'variant':variant,'status':'failed','trial':trial.name}
            sampler=None; files=[]
            print(f'Pair {pair}: {variant}',flush=True)
            try:
                time.sleep(c.get('cooldown_s',10))
                with Server(comfy,python,gpu.info,trial,extra_args,c.get('startup_timeout_s',180)) as server:
                    write_json(trial/'server_stats.json',server.stats()); write_json(trial/'command.json',server.command)
                    for i in range(c.get('warmups',0)):
                        server.execute(workflows[variant],c.get('timeout_s',3600))
                    # Snapshot output names before the measured prompt to distinguish warmup media.
                    media=trial/'media'; before={p.relative_to(media).as_posix():(p.stat().st_size,p.stat().st_mtime_ns) for p in media.rglob('*') if p.is_file()}
                    with Sampler(gpu,server.proc.pid,interval) as sampler:
                        result=server.execute(workflows[variant],c.get('timeout_s',3600))
                    write_json(trial/'history.json',result)
                    files=[{'path':p.relative_to(media).as_posix(),'bytes':p.stat().st_size,'sha256':sha256(p)} for p in sorted(media.rglob('*')) if p.is_file() and before.get(p.relative_to(media).as_posix())!=(p.stat().st_size,p.stat().st_mtime_ns)]
                    write_json(trial/'media_manifest.json',files)
                    if not files: raise RuntimeError('No new/changed output files in isolated output directory; add a Save node')
                    row.update(wall_time_s=result['wall_time_s'],status='ok',output_files=len(files))
            except Exception as e:
                row['error']=str(e); (trial/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
            finally:
                if sampler is not None:
                    save_csv(trial/'telemetry.csv',sampler.rows); row.update(summarize(sampler.rows,interval)); row['telemetry_error']=sampler.error
                    if sampler.error or row['samples']<2: row['status']='failed'; row['error']='Incomplete telemetry'
                if c.get('quality') and row['status']=='ok':
                    try:
                        from .quality import temporal,paired
                        q=c['quality']; pattern=q['media_glob']; matches=[f for f in files if fnmatchcase(f['path'],pattern) or (pattern.startswith('**/') and fnmatchcase(f['path'],pattern[3:]))]
                        if len(matches)!=1: raise ValueError(f'Expected exactly one new media match, got {len(matches)}')
                        media_path=trial/'media'/matches[0]['path']; result={'temporal':temporal(media_path)}
                        if q.get('reference_asset'): result['paired_reference']=paired(assets[q['reference_asset']],media_path)
                        write_json(trial/'quality.json',result); row['quality_status']='ok'
                        row.update({'quality_'+k:v for k,v in result['temporal']['summary'].items()})
                        if 'paired_reference' in result:
                            row.update({'reference_'+k:result['paired_reference'][k] for k in ('mse','ssim','psnr_db','identical')})
                    except Exception as e:
                        row['quality_status']='failed'; row['quality_error']=str(e)
                rows.append(row); write_json(root/'results.json',rows); save_csv(root/'results.csv',rows)
        from .report import report
        report(root)
        return root, all(r['status']=='ok' for r in rows)
    finally: gpu.close()
