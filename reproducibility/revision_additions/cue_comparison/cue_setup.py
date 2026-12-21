import os, sys, argparse, pickle
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="2"
sys.path[:0]=['/home/claude/rz','/home/claude/rz/validation_run']
import numpy as np
from agentic_export import (parsed_metadata, embedding, robust_fit, robust_transform, fit_knn,
     history_calibration, Calibrator, score_split, agentic_decisions)
d=np.load('/home/claude/rz/chad_windows_2s_4s_pairid.npz',allow_pickle=False)
x=np.nan_to_num(d["x"].astype(np.float32),nan=0,posinf=0,neginf=0); y=d["y"].astype(int)
split=d["split"].astype(str); names=d["feature_names"].astype(str)
sid,video,actor,pair,start,end=parsed_metadata(d)
args=argparse.Namespace(k=5,memory_size=20,min_history=3,ema=.70,update_gate=.70,
  watch_threshold=.64,alert_threshold=.76,component_alert=.72,watch_windows=1.0,alert_windows=4.0,
  recovery_windows=2,reset_windows=4,evidence_decay=1.0,max_evidence=8.0,
  agent_global_weight=.15,agent_actor_weight=.30,agent_pair_weight=.25,agent_temporal_weight=.30)
tn=(split=="train")&(y==0)
az=robust_transform(embedding(x,names,False),*robust_fit(embedding(x,names,False)[tn]))
pz=robust_transform(embedding(x,names,True),*robust_fit(embedding(x,names,True)[tn]))
gm,gref=fit_knn(az[tn],5); pm,pref=fit_knn(pz[tn],5)
a_ref,p_ref=history_calibration(np.flatnonzero(tn),video,actor,pair,start,az,pz,3,20)
cal=(Calibrator(gref),Calibrator(a_ref),Calibrator(pref),Calibrator(p_ref))
out={}
for sp in ('val','test'):
    idx=np.flatnonzero(split==sp)
    comp=score_split(idx,video,actor,pair,start,az,pz,gm,pm,cal,args)
    dec=agentic_decisions(idx,video,actor,pair,start,comp,args)
    obs=comp@np.array([.15,.30,.25,.30],dtype=np.float32)
    out[sp]=dict(video=video[idx],actor=actor[idx],start=start[idx],end=end[idx],y=y[idx],
                 obs=obs,comp=comp,state=np.array([v[1] for v in dec]))
    print(sp,len(idx),'alert windows',(out[sp]['state']=='ALERT').sum())
pickle.dump(out,open('/tmp/cue_data.pkl','wb'))
