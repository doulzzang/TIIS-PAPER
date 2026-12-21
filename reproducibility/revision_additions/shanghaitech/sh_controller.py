"""ShanghaiTech: four-state controller vs threshold/EMA/hysteresis on the shared weighted observation score."""
import os, sys, argparse, pickle
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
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
D={}
for sp in ('val','test'):
    idx=np.flatnonzero(split==sp)
    comp=score_split(idx,video,actor,pair,start,az,pz,gm,pm,cal,args)
    dec=agentic_decisions(idx,video,actor,pair,start,comp,args)
    D[sp]=dict(video=video[idx],actor=actor[idx],start=start[idx],end=end[idx],y=y[idx],
               obs=comp@np.array([.15,.30,.25,.30],dtype=np.float32),state=np.array([v[1] for v in dec]),sid=sid[idx],comp=comp)
pickle.dump(D,open('/home/claude/sh/sh_cue_data.pkl','wb'))
def tracks(sp):
    dd=D[sp]; df=pd.DataFrame(dict(v=dd['video'],a=dd['actor'],s=dd['start'],e=dd['end'],y=dd['y'],o=dd['obs'],st=dd['state']))
    T=[]
    for (v,a),g in df.groupby(['v','a']):
        g=g.sort_values(['s','e']); s,e=g.s.to_numpy(),g.e.to_numpy()
        T.append(dict(v=v,s=s,e=e,ref=episodes(s,e,g.y.to_numpy()==1),o=g.o.to_numpy().astype(float),st=g.st.to_numpy()))
    span=df.groupby('v').agg(s=('s','min'),e=('e','max')); return T,((span.e-span.s+1)/FPS/3600).sum()
TR={sp:tracks(sp) for sp in ('val','test')}
def match(ref,pred):
    used=set(); pairs=[]
    for rs,re_ in ref:
        c=[(abs(a-rs),a,i) for i,(a,b) in enumerate(pred) if i not in used and a<=re_ and b>=rs]
        if c: _,a,i=min(c); used.add(i); pairs.append((rs,i))
    return pairs
def evaluate(sp,fn):
    T,h=TR[sp]; R=TP=P=0; dl=[]
    for t in T:
        pred=episodes(t['s'],t['e'],fn(t)); pr_=match(t['ref'],pred)
        R+=len(t['ref']); P+=len(pred); TP+=len(pr_); dl+=[(pred[i][0]-rs)/FPS for rs,i in pr_]
    return dict(ref=R,tp=TP,fp=P-TP,recall=TP/R,precision=TP/max(P,1),f1=2*TP/(P+R),fah=(P-TP)/h,delay=np.mean(dl) if dl else np.nan)
SM=lambda t: t['st']=='ALERT'
def mk(kind,on,off,al):
    def f(t):
        z=t['o'] if kind in('thr','hyst') else ema(t['o'],al)
        return z>=on if kind in ('thr','emathr') else positive(z,on,off,1,np.inf)
    return f
def select(kind,target):
    best=None
    for on in np.round(np.arange(.20,.9951,.005),3):
        for gap in ((0,) if kind in('thr','emathr') else (.05,.10,.15,.20)):
            for al in ((None,) if kind in('thr','hyst') else (.25,.5,.75)):
                r=evaluate('val',mk(kind,on,on-gap,al)); k=(abs(r['tp']-target),r['fp'],r['delay'] if r['tp'] else 1e9)
                if best is None or k<best[0]: best=(k,(on,on-gap,al),r)
    return best
smv=evaluate('val',SM); smt=evaluate('test',SM)
rows=[dict(method='Four-state controller',val_tp=smv['tp'],val_ref=smv['ref'],**{k:smt[k] for k in('tp','fp','recall','precision','f1','fah','delay')})]
names_={'thr':'Threshold','emathr':'EMA + threshold','hyst':'Hysteresis','emahyst':'EMA + hysteresis'}
sweep=[]
for kind in names_:
    _,p,rv=select(kind,smv['tp']); rt=evaluate('test',mk(kind,*p))
    rows.append(dict(method=names_[kind],params=p,val_tp=rv['tp'],val_ref=rv['ref'],**{k:rt[k] for k in('tp','fp','recall','precision','f1','fah','delay')}))
    for tgt in range(6,smv['ref']+1,4):
        _,p2,rv2=select(kind,tgt); rt2=evaluate('test',mk(kind,*p2)); sweep.append(dict(method=names_[kind],target=tgt,recall=rt2['recall'],fah=rt2['fah'],f1=rt2['f1']))
R=pd.DataFrame(rows); pd.set_option('display.width',250); print(R.round(3).to_string(index=False))
R.to_csv('/home/claude/sh/sh_controller_comparison.csv',index=False); pd.DataFrame(sweep).to_csv('/home/claude/sh/sh_controller_sweep.csv',index=False)
