import argparse, sys
from .common import write_json

def main(argv=None):
    p=argparse.ArgumentParser(prog='benchmark-lab'); p.add_argument('--version',action='version',version='%(prog)s 0.2.0'); sub=p.add_subparsers(dest='command',required=True)
    r=sub.add_parser('run',help='Run standalone CUDA A/B benchmark (default), or optional ComfyUI API workflows')
    r.add_argument('--backend',choices=['native','comfy-api'],default='native'); r.add_argument('--config'); r.add_argument('--comfy-dir'); r.add_argument('--comfy-python'); r.add_argument('--output',default='results'); r.add_argument('--gpu-index',type=int); r.add_argument('--comfy-arg',action='append',default=[])
    r.add_argument('--workload',choices=['attention','matmul'],default='attention'); r.add_argument('--mode',choices=['cold','warm'],default='warm'); r.add_argument('--dtype',choices=['float16','bfloat16','float32']); r.add_argument('--size',type=int,default=2048); r.add_argument('--heads',type=int,default=8); r.add_argument('--head-dim',type=int,default=64); r.add_argument('--repeats',type=int,default=3); r.add_argument('--iterations',type=int,default=30); r.add_argument('--warmups',type=int); r.add_argument('--seed',type=int,default=1000); r.add_argument('--interval',type=float,default=.1); r.add_argument('--cooldown',type=float,default=5); r.add_argument('--timeout',type=float,default=900)
    d=sub.add_parser('check',help='Verify standalone PyTorch CUDA and NVML'); d.add_argument('--gpu-index',type=int)
    t=sub.add_parser('taa',help='Run actual upstream TAA/DLAA standalone CUDA validation'); t.add_argument('--source-dir',required=True); t.add_argument('--output',default='results'); t.add_argument('--gpu-index',type=int); t.add_argument('--frames',type=int,default=8); t.add_argument('--size',default='256x256'); t.add_argument('--repeats',type=int,default=3); t.add_argument('--warmups',type=int,default=1); t.add_argument('--preset',choices=['Performance','Balanced','High Detail','Auto'],default='Balanced'); t.add_argument('--video'); t.add_argument('--timeout',type=float,default=3600)
    v=sub.add_parser('validate'); v.add_argument('--config',required=True)
    q=sub.add_parser('quality',help='SDR temporal diagnostics; optional aligned reference'); q.add_argument('--input',required=True); q.add_argument('--reference'); q.add_argument('--output',required=True); q.add_argument('--confirm-sdr',action='store_true',required=True)
    s=sub.add_parser('report'); s.add_argument('run_directory')
    args=p.parse_args(argv)
    try:
        if args.command=='run':
            if args.backend=='comfy-api':
                if not all((args.config,args.comfy_dir,args.comfy_python)): raise ValueError('Comfy API mode requires --config, --comfy-dir and --comfy-python')
                from .runner import run
                root,ok=run(args.config,args.comfy_dir,args.comfy_python,args.output,args.gpu_index,args.comfy_arg)
            else:
                if args.config or args.comfy_dir or args.comfy_python or args.comfy_arg: raise ValueError('ComfyUI options require explicit --backend comfy-api. Native CUDA requires no workflow.')
                from .native import run_native
                spec={k:getattr(args,k) for k in ('workload','mode','size','heads','head_dim','repeats','iterations','seed','interval','cooldown','timeout','gpu_index')}
                spec['dtype']=args.dtype or ('float32' if args.workload=='matmul' else 'float16'); spec['warmups']=args.warmups if args.warmups is not None else (0 if args.mode=='cold' else 3)
                root,ok=run_native(spec,args.output)
            print(root/'REPORT.md'); return 0 if ok else 1
        if args.command=='check':
            import json
            from .native import check
            print(json.dumps(check(args.gpu_index),indent=2)); return 0
        if args.command=='taa':
            from .upstream_taa import run_taa
            root=run_taa(args.source_dir,args.output,args.gpu_index,args.frames,args.size,args.repeats,args.warmups,args.preset,args.video,args.timeout); print(root/'REPORT.md'); return 0
        if args.command=='validate':
            from .runner import load_config
            load_config(args.config); print('Config and API workflow structure validated. Model compatibility is not verified.'); return 0
        if args.command=='quality':
            from .quality import temporal,paired
            result={'temporal':temporal(args.input)}
            if args.reference: result['paired_reference']=paired(args.reference,args.input)
            write_json(args.output,result); print(args.output); return 0
        if args.command=='report':
            from .report import report
            report(args.run_directory); return 0
    except KeyboardInterrupt:
        print('Interrupted. Completed trials remain in results.',file=sys.stderr); return 130
    except Exception as e:
        print(f'Error: {e}',file=sys.stderr); return 1

if __name__=='__main__': raise SystemExit(main())
