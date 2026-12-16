import json
from pathlib import Path
import pytest
import numpy as np
import cv2
from benchmark_lab.common import write_json, read_json, sha256
from benchmark_lab.runner import plan, validate_workflow, load_config, save_csv
from benchmark_lab.telemetry import summarize
from benchmark_lab.quality import temporal, paired
from benchmark_lab.report import report

def test_plan():
    p=plan(8,42)
    assert p==plan(8,42)
    assert len(p)==16
    for i in range(8): assert set(p[i*2:i*2+2])=={(i+1,'baseline'),(i+1,'candidate')}

def test_workflow():
    assert validate_workflow({'1':{'class_type':'SaveImage','inputs':{}}})
    with pytest.raises(ValueError): validate_workflow({'nodes':[]})

@pytest.fixture
def config(tmp_path):
    for v in ('baseline','candidate'):
        write_json(tmp_path/f'{v}.json',{'1':{'class_type':'SaveImage','inputs':{'filename_prefix':v}}})
    p=tmp_path/'config.json'
    write_json(p,{'technology':'gpu_optimizer','workflows':{'baseline':'baseline.json','candidate':'candidate.json'},'controlled_variables':{'seed':42},'change_description':'test only'})
    return p

def test_config(config):
    c,w,a=load_config(config); assert c['technology']=='gpu_optimizer'; assert w['baseline'].exists(); assert not a

def test_identical(config):
    p=config.parent; (p/'candidate.json').write_bytes((p/'baseline.json').read_bytes())
    with pytest.raises(ValueError,match='identical'): load_config(config)

@pytest.mark.parametrize('value',[-1,0,float('inf')])
def test_bad_timeout(config,value):
    c=read_json(config); c['timeout_s']=value
    config.write_text(json.dumps(c))
    with pytest.raises(ValueError):load_config(config)

def test_hdr_rejects_sdr(config):
    c=read_json(config); c.update(technology='truehdr',quality={'confirm_sdr':True,'media_glob':'*.mp4'}); write_json(config,c)
    with pytest.raises(ValueError):load_config(config)

def test_telemetry():
    rows=[{'t_s':i*.1,'gpu_power_w':100.,'device_vram_used_bytes':i*1024} for i in range(11)]
    s=summarize(rows,.1); assert s['gpu_energy_estimate_j']==pytest.approx(100); assert s['peak_device_vram_bytes']==10240; assert s['peak_gpu_temp_c'] is None

def test_telemetry_gap():
    s=summarize([{'t_s':0,'gpu_power_w':100},{'t_s':2,'gpu_power_w':100}],.1)
    assert s['gpu_energy_estimate_j'] is None

def test_missing_telemetry():
    s=summarize([], .1); assert s['peak_device_vram_bytes'] is None and s['gpu_energy_estimate_j'] is None

def test_quality(tmp_path):
    p=tmp_path/'a'; p.mkdir(); x=np.full((24,24,3),80,np.uint8)
    for i in range(3): assert cv2.imwrite(str(p/f'{i:03}.png'),x)
    q=temporal(p); assert q['summary']['motion_compensated_luma_mae']==pytest.approx(0); assert q['frames']==3
    r=paired(p,p); assert r['identical'] and r['ssim']==pytest.approx(1) and r['psnr_db'] is None
    b=tmp_path/'b'; b.mkdir(); cv2.imwrite(str(b/'000.png'),x)
    with pytest.raises(ValueError): paired(p,b)

def test_report(tmp_path):
    rows=[{'pair':1,'variant':'baseline','status':'ok','wall_time_s':10},{'pair':1,'variant':'candidate','status':'ok','wall_time_s':8},{'pair':2,'variant':'baseline','status':'ok','wall_time_s':100},{'pair':2,'variant':'candidate','status':'failed'}]
    write_json(tmp_path/'results.json',rows); save_csv(tmp_path/'results.csv',rows)
    write_json(tmp_path/'environment.json',{}); write_json(tmp_path/'manifest.json',{'config':{'technology':'gpu_optimizer'},'measurement_scope':'test fixture'})
    report(tmp_path); s=read_json(tmp_path/'summary.json')['wall_time_s']; assert s['pairs']==1 and s['paired_reduction_pct_median']==20; assert (tmp_path/'charts/wall_time_s.png').is_file()
    assert 'Failed trials: 1 / 4' in (tmp_path/'REPORT.md').read_text(encoding='utf-8')

def test_hash(tmp_path):
    p=tmp_path/'a'; p.write_bytes(b'abc'); assert sha256(p)=='ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
