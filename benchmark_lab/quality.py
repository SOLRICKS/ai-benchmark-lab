"""SDR-only diagnostics. Motion compensation is an estimate, not ground truth."""
from pathlib import Path
import math
import cv2
import numpy as np

def frames(path):
    p=Path(path)
    if p.is_dir():
        files=sorted(p.glob('*.png'))
        if not files: raise ValueError(f'No PNG frames in {p}')
        for f in files:
            x=cv2.imread(str(f),cv2.IMREAD_COLOR)
            if x is None: raise ValueError(f'Cannot decode {f}')
            yield cv2.cvtColor(x,cv2.COLOR_BGR2RGB)
    else:
        cap=cv2.VideoCapture(str(p))
        try:
            if not cap.isOpened(): raise ValueError(f'Cannot decode {p}')
            while True:
                ok,x=cap.read()
                if not ok: break
                yield cv2.cvtColor(x,cv2.COLOR_BGR2RGB)
        finally: cap.release()

def gray(x): return cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype(np.float32)/255.

def motion_pair(a,b):
    if a.shape!=b.shape: raise ValueError('Frame dimensions changed')
    h,w=a.shape; yy,xx=np.mgrid[:h,:w].astype(np.float32)
    def flow(x,y): return cv2.calcOpticalFlowFarneback((x*255).astype('uint8'),(y*255).astype('uint8'),None,.5,3,15,3,5,1.2,0)
    back=flow(b,a); forward=flow(a,b); mx=xx+back[...,0]; my=yy+back[...,1]
    warp=lambda x: cv2.remap(x,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    residual=np.abs(b-warp(a)); cycle=np.linalg.norm(back+warp(forward),axis=2)
    valid=(mx>=0)&(mx<w-1)&(my>=0)&(my<h-1)&(cycle<=1.)
    static=valid&(np.linalg.norm(back,axis=2)<.5)
    return {'motion_compensated_luma_mae':float(residual[valid].mean()) if valid.any() else None,'static_region_luma_mae':float(residual[static].mean()) if static.any() else None,'valid_fraction':float(valid.mean()),'static_fraction':float(static.mean()),'mean_luma_delta':float(abs(b.mean()-a.mean())),'mean_flow_px':float(np.linalg.norm(back,axis=2).mean())}

def temporal(path):
    prev=None; count=0; pairs=[]
    for x in frames(path):
        current=gray(x); count+=1
        if prev is not None: pairs.append({'frame':count-1,**motion_pair(prev,current)})
        prev=current
    if count<2: raise ValueError('Temporal metric requires at least two frames')
    keys=[k for k in pairs[0] if k!='frame']; summary={}
    for k in keys:
        vals=[p[k] for p in pairs if p[k] is not None]; summary[k]=float(np.mean(vals)) if vals else None
    return {'frames':count,'summary':summary,'pairs':pairs,'method':'Farneback bidirectional consistency; 8-bit SDR decoded luma; motion residual is not a quality score'}

def paired(reference,candidate):
    from itertools import zip_longest
    rows=[]
    for i,(a,b) in enumerate(zip_longest(frames(reference),frames(candidate))):
        if a is None or b is None or a.shape!=b.shape: raise ValueError('Reference/candidate frame count or dimensions differ')
        x=a.astype(np.float64)/255.; y=b.astype(np.float64)/255.; mse=float(np.mean((x-y)**2))
        # Full-resolution Gaussian local SSIM, valid interior, RGB mean.
        if min(x.shape[:2])<11: raise ValueError('SSIM requires dimensions >= 11')
        blur=lambda z: cv2.GaussianBlur(z,(11,11),1.5)
        ux,uy=blur(x),blur(y); vx,vy=np.maximum(0,blur(x*x)-ux*ux),np.maximum(0,blur(y*y)-uy*uy); cov=blur(x*y)-ux*uy
        s=((2*ux*uy+.01**2)*(2*cov+.03**2))/((ux*ux+uy*uy+.01**2)*(vx+vy+.03**2))
        rows.append({'frame':i,'mse':mse,'psnr_db':-10*math.log10(mse) if mse else None,'ssim':float(s[5:-5,5:-5].mean())})
    if not rows: raise ValueError('No paired frames')
    mse=float(np.mean([r['mse'] for r in rows])); return {'frames':len(rows),'mse':mse,'psnr_db':-10*math.log10(mse) if mse else None,'identical':mse==0,'ssim':float(np.mean([r['ssim'] for r in rows])),'per_frame':rows}
