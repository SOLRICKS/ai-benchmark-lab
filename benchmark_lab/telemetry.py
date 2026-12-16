from __future__ import annotations
import time, threading, statistics
import psutil

def _text(v): return v.decode() if isinstance(v, bytes) else str(v)

class GPU:
    def __init__(self,index=None):
        try:
            import pynvml as n
            n.nvmlInit()
        except Exception as e: raise RuntimeError(f'NVIDIA NVML unavailable: {e}') from e
        self.n=n
        try:
            count=n.nvmlDeviceGetCount()
            if index is None and count != 1: raise ValueError(f'{count} GPUs found; select --gpu-index explicitly')
            index=0 if index is None else index
            if not 0<=index<count: raise ValueError('GPU index out of range')
            self.handle=n.nvmlDeviceGetHandleByIndex(index)
            self.info={'index':index,'name':_text(n.nvmlDeviceGetName(self.handle)),'uuid':_text(n.nvmlDeviceGetUUID(self.handle)),'vram_total_bytes':n.nvmlDeviceGetMemoryInfo(self.handle).total,'driver':_text(n.nvmlSystemGetDriverVersion())}
        except BaseException:
            self.close(); raise
    def close(self): self.n.nvmlShutdown()
    def _safe(self,fn,*args):
        try: return fn(*args)
        except self.n.NVMLError: return None
    def sample(self):
        n,h=self.n,self.handle
        mem=self._safe(n.nvmlDeviceGetMemoryInfo,h)
        power=self._safe(n.nvmlDeviceGetPowerUsage,h)
        util=self._safe(n.nvmlDeviceGetUtilizationRates,h)
        return {'device_vram_used_bytes':mem.used if mem else None,'gpu_power_w':power/1000 if power is not None else None,'gpu_temp_c':self._safe(n.nvmlDeviceGetTemperature,h,n.NVML_TEMPERATURE_GPU),'gpu_util_pct':util.gpu if util else None}

def process_rss(pid):
    try:
        p=psutil.Process(pid); processes=[p,*p.children(recursive=True)]
    except (psutil.NoSuchProcess,psutil.AccessDenied): return None
    values=[]
    for p in processes:
        try: values.append(p.memory_info().rss)
        except (psutil.NoSuchProcess,psutil.AccessDenied): return None
    return sum(values) if values else None

class Sampler:
    def __init__(self,gpu,pid,interval):
        if interval<0.05: raise ValueError('sampling interval must be >= 0.05 s')
        self.gpu=gpu; self.pid=pid; self.interval=interval; self.rows=[]; self.stop_event=threading.Event(); self.error=None
    def _sample(self):
        ram=psutil.virtual_memory()
        self.rows.append({'t_s':time.perf_counter()-self.start,**self.gpu.sample(),'system_ram_used_bytes':ram.total-ram.available,'process_tree_rss_bytes':process_rss(self.pid)})
    def _loop(self):
        try:
            while not self.stop_event.wait(self.interval): self._sample()
        except Exception as e: self.error=str(e)
    def __enter__(self):
        self.start=time.perf_counter(); self._sample(); self.thread=threading.Thread(target=self._loop,daemon=True); self.thread.start(); return self
    def __exit__(self,*args):
        self.stop_event.set(); self.thread.join()
        try: self._sample()
        except Exception as e: self.error=str(e)

def summarize(rows, interval):
    def vals(key): return [r[key] for r in rows if r.get(key) is not None]
    def peak(key): return max(vals(key),default=None)
    def mean(key): return statistics.fmean(vals(key)) if vals(key) else None
    energy=covered=0.0
    for a,b in zip(rows,rows[1:]):
        dt=b['t_s']-a['t_s']; p,q=a.get('gpu_power_w'),b.get('gpu_power_w')
        if p is not None and q is not None and 0<dt<=3*interval:
            energy+=(p+q)*dt/2; covered+=dt
    duration=rows[-1]['t_s']-rows[0]['t_s'] if len(rows)>1 else 0
    coverage=min(1.,covered/duration) if duration>0 else 0.
    return {'samples':len(rows),'sample_interval_s':interval,'peak_device_vram_bytes':peak('device_vram_used_bytes'),'peak_system_ram_bytes':peak('system_ram_used_bytes'),'peak_process_tree_rss_bytes':peak('process_tree_rss_bytes'),'peak_gpu_temp_c':peak('gpu_temp_c'),'peak_gpu_power_w':peak('gpu_power_w'),'sample_mean_gpu_power_w':mean('gpu_power_w'),'gpu_energy_estimate_j':energy if coverage>=0.95 else None,'power_time_coverage':coverage,'sampling_window_s':duration,'initial_device_vram_bytes':rows[0].get('device_vram_used_bytes') if rows else None,'initial_gpu_temp_c':rows[0].get('gpu_temp_c') if rows else None}
