import os, sys, time, argparse, platform
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
PKG=sys.argv[1] if len(sys.argv)>1 else '.'; sys.path[:0]=[PKG,PKG+'/validation_run']
import numpy as np
from agentic_export import (parsed_metadata, embedding, robust_fit, robust_transform, fit_knn,
     history_calibration, Calibrator, score_split, agentic_decisions, query_knn, history_distance)
d=np.load(PKG+'/chad_windows_2s_4s_pairid.npz',allow_pickle=False)
x=np.nan_to_num(d["x"].astype(np.float32),nan=0,posinf=0,neginf=0); y=d["y"].astype(int)
split=d["split"].astype(str); names=d["feature_names"].astype(str)
sid,video,actor,pair,start,end=parsed_metadata(d)
args=argparse.Namespace(k=5,memory_size=20,min_history=3,ema=.70,update_gate=.70,
  watch_threshold=.64,alert_threshold=.76,component_alert=.72,watch_windows=1.0,alert_windows=4.0,
  recovery_windows=2,reset_windows=4,evidence_decay=1.0,max_evidence=8.0,
  agent_global_weight=.15,agent_actor_weight=.30,agent_pair_weight=.25,agent_temporal_weight=.30)
tn=(split=="train")&(y==0)
ar=embedding(x,names,False); pr=embedding(x,names,True)
ac,ass=robust_fit(ar[tn]); pc,pss=robust_fit(pr[tn])
az=robust_transform(ar,ac,ass); pz=robust_transform(pr,pc,pss)
gm,gref=fit_knn(az[tn],5); pm,pref=fit_knn(pz[tn],5)
a_ref,p_ref=history_calibration(np.flatnonzero(tn),video,actor,pair,start,az,pz,3,20)
cal=(Calibrator(gref),Calibrator(a_ref),Calibrator(pref),Calibrator(p_ref))
ti=np.flatnonzero(split=="test"); n=len(ti)
print('CPU:',platform.processor() or open('/proc/cpuinfo').read().split('model name')[1].split('\n')[0].strip(': '))
print('test windows',n,'actor dim',az.shape[1],'pair dim',pz.shape[1],'reference size',int(tn.sum()))
res={}
for rep in range(3):
    t0=time.perf_counter()
    for i in ti: embedding(x[i:i+1],names,False); embedding(x[i:i+1],names,True)
    t1=time.perf_counter()
    comp=score_split(ti,video,actor,pair,start,az,pz,gm,pm,cal,args)
    t2=time.perf_counter()
    dec=agentic_decisions(ti,video,actor,pair,start,comp,args)
    t3=time.perf_counter()
    # isolate kNN part
    for i in ti: query_knn(gm,az[i],5); query_knn(pm,pz[i],5)
    t4=time.perf_counter()
    for k,v in (('features',t1-t0),('scoring',t2-t1),('controller',t3-t2),('knn_only',t4-t3)):
        res.setdefault(k,[]).append(v/n*1e3)
for k,v in res.items(): print(f'{k}: median {np.median(v):.4f} ms/window  runs {np.round(v,4)}')
tot=np.median(res['features'])+np.median(res['scoring'])+np.median(res['controller'])
print(f'total {tot:.4f} ms/window -> {1000/tot:.0f} windows/s')
alerts=sum(v[1]=="ALERT" for v in dec); print('alert windows',alerts)
by=4
print('per-actor history KB', 20*az.shape[1]*by/1024, 'per-pair KB', 20*pz.shape[1]*by/1024)
print('frozen references MB', tn.sum()*(az.shape[1]+pz.shape[1])*by/2**20)
