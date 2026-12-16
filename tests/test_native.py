import numpy as np
import pytest
from benchmark_lab.native import validate_spec,compare_outputs,make_inputs,operation
from benchmark_lab.cli import main

@pytest.fixture
def spec():
    return dict(workload='attention',dtype='float32',mode='warm',repeats=3,iterations=2,warmups=1,size=64,heads=2,head_dim=16,seed=1000,interval=.1,cooldown=0.,timeout=60.,gpu_index=None)

def test_spec(spec): assert validate_spec(spec)==spec
@pytest.mark.parametrize('change',[{'size':0},{'mode':'cold'},{'workload':'bad'},{'interval':.01},{'warmups':0},{'workload':'matmul','dtype':'float16'}])
def test_invalid_spec(spec,change):
    with pytest.raises(ValueError): validate_spec(dict(spec,**change))

def test_compare():
    a=np.ones((4,4)); result=compare_outputs(a,a,'float32','attention'); assert result['identical'] and result['within_tolerance']; assert not compare_outputs(a,a*2,'float32','attention')['within_tolerance']
    with pytest.raises(ValueError): compare_outputs(a,a[:1],'float32','attention')
    with pytest.raises(ValueError): compare_outputs(a,a*np.nan,'float32','attention')

def test_attention_cpu_arithmetic(spec):
    t=pytest.importorskip('torch'); a=make_inputs(t,spec); b=make_inputs(t,spec)
    assert all(t.equal(x,y) for x,y in zip(a,b))
    x=operation(t,spec,'baseline',a); y=operation(t,spec,'candidate',b)
    assert compare_outputs(x.numpy(),y.numpy(),'float32','attention')['within_tolerance']

def test_native_rejects_comfy_options(capsys):
    assert main(['run','--config','whatever.json'])==1
    assert 'explicit --backend comfy-api' in capsys.readouterr().err

def test_no_cpu_fallback(monkeypatch):
    t=pytest.importorskip('torch'); from benchmark_lab.native import torch_cuda
    monkeypatch.setattr(t.cuda,'is_available',lambda:False)
    with pytest.raises(RuntimeError,match='CPU fallback is disabled'):torch_cuda()

def test_native_report(tmp_path,spec):
    from benchmark_lab.common import write_json,read_json
    from benchmark_lab.report import report
    write_json(tmp_path/'environment.json',{})
    write_json(tmp_path/'manifest.json',dict(backend='standalone_cuda',config={'technology':'cuda_attention','controlled_variables':spec},measurement_scope='test fixture',baseline='math',candidate='auto',note='Synthetic workload'))
    write_json(tmp_path/'results.json',[{'pair':1,'variant':'baseline','status':'ok','wall_time_s':2,'peak_torch_allocated_bytes':1024},{'pair':1,'variant':'candidate','status':'ok','wall_time_s':1,'peak_torch_allocated_bytes':512,'numerical_relative_rmse':0.00001,'numerical_relative_rmse_limit':0.0001,'numerical_within_tolerance':True}])
    report(tmp_path); text=(tmp_path/'REPORT.md').read_text(); assert 'Synthetic workload' in text and '2 / 6' in text and 'Numerical comparison' in text
    assert read_json(tmp_path/'summary.json')['peak_torch_allocated_bytes']['paired_reduction_pct_median']==50

def test_upstream_taa_command(tmp_path):
    from benchmark_lab.upstream_taa import command
    with pytest.raises(ValueError,match='Missing upstream'):command(tmp_path,tmp_path/'out.json',8,'256x256',3,1,'Balanced')
    p=tmp_path/'tests'/'taa_dlaa'/'benchmark_taadlaa.py';p.parent.mkdir(parents=True);p.write_text('# fixture')
    n=tmp_path/'nodes'/'VideoTAADLAA.py';n.parent.mkdir();n.write_text('# fixture')
    cmd=command(tmp_path,tmp_path/'out.json',8,'256x256',3,1,'Balanced');assert cmd[cmd.index('--device')+1]=='cuda' and '--node-dir' in cmd
    with pytest.raises(ValueError):command(tmp_path,tmp_path/'out.json',1,'256x256',3,1,'Balanced')
