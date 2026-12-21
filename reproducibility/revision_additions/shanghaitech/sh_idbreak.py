"""ShanghaiTech identity-fragmentation test: every K windows a track receives a new ID for scoring, memory and
alert control (histories, EMA, controller state restart); evaluation keeps the original track identities.
Settings (controller and EMA+hysteresis) are those selected without fragmentation; nothing is reselected."""
import os, sys, argparse
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="2"
PKG='/home/claude/pksh'; sys.path[:0]=[PKG,PKG+'/validation_run']
import numpy as np, pandas as pd
from agentic_export import (parsed_metadata, embedding, robust_fit, robust_transform, fit_knn,
     history_calibration, Calibrator, score_split, agentic_decisions)
from run_operating_points import episodes, positive, ema, FPS
d=np.load(PKG+'/shanghaitech_windows_2s_4s_pairid.npz',allow_pickle=False)
x=np.nan_to_num(d["x"].astype(np.float32)); y=d["y"].astype(int); split=d["split"].astype(str); names=d["feature_names"].astype(str)
sid,video,actor,pair,start,end=parsed_metadata(d)
args=argparse.Namespace(k=5,memory_size=20,min_history=3,ema=.70,update_gate=.70,
  watch_threshold=.46,alert_threshold=.62,component_alert=.72,watch_windows=1.0,alert_windows=3.0,
  recovery_windows=2,reset_windows=4,evidence_decay=1.0,max_evidence=8.0,
  agent_global_weight=.15,agent_actor_weight=.30,agent_pair_weight=.25,agent_temporal_weight=.30)
tn=(split=="train")&(y==0)
ar=embedding(x,names,False); pr=embedding(x,names,True)
az=robust_transform(ar,*robust_fit(ar[tn])); pz=robust_transform(pr,*robust_fit(pr[tn]))
gm,gref=fit_knn(az[tn],5); pm,pref=fit_knn(pz[tn],5)
a_ref,p_ref=history_calibration(np.flatnonzero(tn),video,actor,pair,start,az,pz,3,20)
cal=(Calibrator(gref),Calibrator(a_ref),Calibrator(pref),Calibrator(p_ref))
idx=np.flatnonzero(split=='test')
order=pd.DataFrame(dict(i=idx,v=video[idx],a=actor[idx],s=start[idx])).sort_values(['v','a','s'])
order['k']=order.groupby(['v','a']).cumcount()
pos=dict(zip(order.i,order.k))
EMA_ON,EMA_OFF,EMA_AL=0.54,0.34,0.75   # selected EMA+hysteresis on the shared score (sh_controller_comparison.csv)
rows=[]
for K in (None,20,10,5):
    frag_actor=actor.copy().astype(object)
    if K:
        for i in idx: frag_actor[i]=f"{actor[i]}#{pos[i]//K}"
        frag_actor_pair=pair.copy().astype(object)
        for i in idx:
            if pair[i]: frag_actor_pair[i]=pair[i]   # partner id kept; pair history key includes fragmented actor
    frag_actor=frag_actor.astype(str)
    comp=score_split(idx,video,frag_actor,pair,start,az,pz,gm,pm,cal,args)
    dec=agentic_decisions(idx,video,frag_actor,pair,start,comp,args)
    obs=comp@np.array([.15,.30,.25,.30],dtype=np.float32)
    df=pd.DataFrame(dict(v=video[idx],a=actor[idx],fa=frag_actor[idx],s=start[idx],e=end[idx],y=y[idx],o=obs,st=[q[1] for q in dec]))
    # EMA+hysteresis restarted on each fragment
    df['eh']=False
    for _,g in df.groupby(['v','fa']):
        g=g.sort_values('s'); df.loc[g.index,'eh']=positive(ema(g.o.to_numpy().astype(float),EMA_AL),EMA_ON,EMA_OFF,1,np.inf)
    span=df.groupby('v').agg(s=('s','min'),e=('e','max')); hours=((span.e-span.s+1)/FPS/3600).sum()
    for name,col in (('Four-state controller','sm'),('EMA + hysteresis','eh')):
        R=TP=P=0; dl=[]
        for _,g in df.groupby(['v','a']):          # evaluation on original identities
            g=g.sort_values(['s','e']); s,e=g.s.to_numpy(),g.e.to_numpy()
            al=(g.st.to_numpy()=='ALERT') if col=='sm' else g.eh.to_numpy().astype(bool)
            ref=episodes(s,e,g.y.to_numpy()==1); pred=episodes(s,e,al); used=set()
            for rs,re_ in ref:
                c=[(abs(a0-rs),a0,j) for j,(a0,b0) in enumerate(pred) if j not in used and a0<=re_ and b0>=rs]
                if c: _,a0,j=min(c); used.add(j); TP+=1; dl.append((a0-rs)/FPS)
            R+=len(ref); P+=len(pred)
        rows.append(dict(fragment_every=K or 'none',method=name,tp=TP,fp=P-TP,recall=TP/R,f1=2*TP/(P+R),fah=(P-TP)/hours,delay=np.mean(dl)))
    print(rows[-2]); print(rows[-1])
pd.DataFrame(rows).to_csv('/home/claude/sh/sh_idbreak_results.csv',index=False)
