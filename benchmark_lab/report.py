from pathlib import Path
import statistics
from .common import read_json,write_json

METRICS={'wall_time_s':('End-to-end duration','s',1),'peak_device_vram_bytes':('Sampled device VRAM peak','GiB',2**30),'peak_process_tree_rss_bytes':('Sampled process-tree RSS peak','GiB',2**30),'peak_system_ram_bytes':('Sampled system RAM peak','GiB',2**30),'peak_gpu_temp_c':('Sampled GPU temperature peak','°C',1),'peak_gpu_power_w':('Sampled GPU power peak','W',1),'gpu_energy_estimate_j':('Estimated GPU board energy','J',1),'sample_mean_gpu_power_w':('Sample mean GPU power','W',1)}

METRICS.update({'cuda_event_time_s':('CUDA event duration','s',1),'mean_operation_ms':('Mean operation wall time','ms',1),'peak_torch_allocated_bytes':('PyTorch peak allocated VRAM','GiB',2**30),'peak_torch_reserved_bytes':('PyTorch peak reserved VRAM','GiB',2**30)})

def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root); rows=read_json(root/'results.json'); manifest=read_json(root/'manifest.json'); env=read_json(root/'environment.json')
    by={(r['pair'],r['variant']):r for r in rows}; pairs=sorted({r['pair'] for r in rows}); summaries={}
    lines=['# AI Benchmark Lab — '+manifest['config']['technology'].replace('_',' ').title(),'','**Measured results — local run**','','- Run: `'+root.name+'`','- Hardware and software fingerprint: `environment.json`','- Workflow hashes and controls: `manifest.json`','- Raw data: `results.json`, `results.csv`, per-trial `telemetry.csv`','- Scope: '+manifest['measurement_scope'],'- Failed trials: '+str(sum(r['status']!='ok' for r in rows))+' / '+str(len(rows)),'- Model/input manifest completeness is not independently verified.','', '## Paired performance comparison','','| Metric | Baseline median | Candidate median | Paired reduction median | Pairs |','|---|---:|---:|---:|---:|']
    native=manifest.get('backend')=='standalone_cuda'
    if native:
        lines[lines.index('## Paired performance comparison'):lines.index('## Paired performance comparison')]=['## Experiment','','- Baseline: '+manifest['baseline'],'- Candidate: '+manifest['candidate'],'- '+manifest['note'],'- Complete requested trials: '+str(len(rows))+' / '+str(2*manifest['config']['controlled_variables']['repeats']),'']
        lines=[l.replace('Workflow hashes and controls','Experiment controls and hashes').replace('Model/input manifest completeness is not independently verified.','Input hashes are checked per completed A/B pair.') for l in lines]
    charts=root/'charts'; charts.mkdir(exist_ok=True)
    for key,(label,unit,scale) in METRICS.items():
        values=[]
        for i in pairs:
            a,b=by.get((i,'baseline'),{}),by.get((i,'candidate'),{})
            if a.get('status')=='ok' and b.get('status')=='ok' and a.get(key) is not None and b.get(key) is not None:
                values.append((a[key]/scale,b[key]/scale))
        if not values: continue
        x,y=zip(*values); a,b=statistics.median(x),statistics.median(y)
        deltas=[100*(u-v)/u for u,v in values if u>0]; reduction=statistics.median(deltas) if deltas and key!='peak_gpu_temp_c' else None
        summaries[key]={'unit':unit,'pairs':len(values),'baseline_median':a,'candidate_median':b,'baseline_min':min(x),'baseline_max':max(x),'candidate_min':min(y),'candidate_max':max(y),'paired_reduction_pct_median':reduction}
        fmt=f'{reduction:.2f}%' if reduction is not None else 'N/A'; lines.append(f'| {label} | {a:.3f} {unit} | {b:.3f} {unit} | {fmt} | {len(values)} |')
        fig,ax=plt.subplots(figsize=(7,4)); ax.bar(['Baseline','Candidate'],[a,b],color=['#64748b','#16836d'],alpha=.85)
        for u,v in values: ax.plot([0,1],[u,v],color='#27364a',alpha=.4,marker='o',linewidth=.8)
        ax.set_ylabel(unit); ax.set_title(label); ax.set_ylim(bottom=0); ax.grid(axis='y',alpha=.18); fig.tight_layout(); fig.savefig(charts/(key+'.png'),dpi=160); plt.close(fig)
    quality_keys={'quality_motion_compensated_luma_mae':'Motion-compensated luma MAE','quality_static_region_luma_mae':'Static-region luma MAE','quality_valid_fraction':'Valid fraction','quality_static_fraction':'Static fraction','quality_mean_luma_delta':'Mean luma change','quality_mean_flow_px':'Mean flow (px)','reference_ssim':'Aligned-reference SSIM','reference_psnr_db':'Aligned-reference PSNR (dB)','reference_mse':'Aligned-reference MSE'}
    if manifest['config'].get('quality'):
        lines+=['','## SDR visual diagnostics','','Quality failures: '+str(sum(r.get('quality_status')=='failed' for r in rows)), '', '| Diagnostic | Baseline median | Candidate median | Complete pairs |','|---|---:|---:|---:|']
        for k,label in quality_keys.items():
            pairs_q=[(by[(i,'baseline')][k],by[(i,'candidate')][k]) for i in pairs if all(by.get((i,v),{}).get('quality_status')=='ok' and by.get((i,v),{}).get(k) is not None for v in ('baseline','candidate'))]
            if pairs_q:
                x,y=zip(*pairs_q); a,b=statistics.median(x),statistics.median(y); lines.append(f'| {label} | {a:.6g} | {b:.6g} | {len(pairs_q)} |')
                summaries[k]={'pairs':len(pairs_q),'baseline_median':a,'candidate_median':b}
        lines+=['','These diagnostics are not a perceptual quality ranking; review flow coverage, motion preservation and aligned-reference validity.']
    if native:
        lines+=['','## Numerical comparison','','| Pair | Relative RMSE | Limit | Within tolerance |','|---:|---:|---:|---|']
        for r in rows:
            if 'numerical_relative_rmse' in r:
                lines.append(f"| {r['pair']} | {r['numerical_relative_rmse']:.6g} | {r['numerical_relative_rmse_limit']:.6g} | {r['numerical_within_tolerance']} |")
        lines+=['','Numerical agreement is not a visual or perceptual quality measurement. Failed tolerance pairs are excluded from performance summaries.']
    lines+=['','## Charts','']+[f'![{METRICS[k][0]}](charts/{k}.png)' for k in summaries if k in METRICS]+['','## Limitations','','- Device VRAM includes other processes; sampled peaks are lower bounds on true peaks. Process-tree RSS can double-count shared pages.','- Energy is a trapezoidal estimate of sampled GPU board power, not system energy. Unsupported/missing values remain null.','- Wall time includes model load when cold, polling overhead and output encoding. It is not CUDA kernel time.','- The experiment owner must verify the only intended workflow difference, identical assets, output settings and idle GPU.','- No visual-quality claims follow from performance data alone. Use SDR diagnostics and the technology-specific evaluation protocol.','- Small samples are descriptive, not statistical significance or cross-hardware rankings.','']
    if native:
        lines=[l.replace('Wall time includes model load when cold, polling overhead and output encoding. It is not CUDA kernel time.','Wall time covers the CUDA operation block; CUDA events include the stream timeline, not summed kernel execution. Input setup and warmups are excluded.').replace('The experiment owner must verify the only intended workflow difference, identical assets, output settings and idle GPU.','The experiment owner must verify the GPU is idle and the same workload controls are used.').replace('Use SDR diagnostics and the technology-specific evaluation protocol.','Synthetic tensor comparisons do not establish image/video quality.') for l in lines]
    write_json(root/'summary.json',summaries); (root/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
