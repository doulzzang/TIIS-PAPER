"""ShanghaiTech Q1: window AUROC/AP vs episode F1 for learned models (validation-selected hysteresis, target recall 0.32)."""
import sys, numpy as np, pandas as pd
PKG='/home/claude/pksh'; sys.path[:0]=[PKG,PKG+'/validation_run']
from run_operating_points import episodes, positive, FPS, TARGET, BAND
from sklearn.metrics import roc_auc_score, average_precision_score
L=PKG+'/validation_run/learned'
def tracks(df):
    df=df.copy(); df[['v','a','s','e']]=df.sample_id.str.rsplit('|',n=3,expand=True); df[['s','e']]=df[['s','e']].astype(int)
    T=[]
    for (v,a),g in df.groupby(['v','a']):
        g=g.sort_values(['s','e']); T.append((g.s.to_numpy(),g.e.to_numpy(),episodes(g.s.to_numpy(),g.e.to_numpy(),g.label.to_numpy()==1),g.score.to_numpy()))
    span=df.groupby('v').agg(s=('s','min'),e=('e','max')); return T,((span.e-span.s+1)/FPS/3600).sum()
def ev(T,h,on,off):
    R=TP=P=0; dl=[]
    for s,e,ref,sc in T:
        pred=episodes(s,e,positive(sc,on,off,1,np.inf)); used=set()
        for rs,re_ in ref:
            c=[(abs(a-rs),a,i) for i,(a,b) in enumerate(pred) if i not in used and a<=re_ and b>=rs]
            if c: _,a,i=min(c); used.add(i); TP+=1; dl.append((a-rs)/FPS)
        R+=len(ref); P+=len(pred)
    return dict(tp=TP,fp=P-TP,recall=TP/R,precision=TP/max(P,1),f1=2*TP/(P+R),fah=(P-TP)/h,delay=np.mean(dl) if dl else np.inf)
def key(m): return (max(0,abs(m['recall']-TARGET)-BAND),m['fah'],m['delay'])
rows=[]
for model in ['tcn','transformer','actor_pair_transformer','patchtst','itransformer']:
    for seed in (41,42,43):
        try:
            va=pd.read_csv(f'{L}/val_scores_{model}_seed{seed}.csv'); te=pd.read_csv(f'{L}/test_scores_{model}_seed{seed}.csv')
        except FileNotFoundError: continue
        Tv,hv=tracks(va); Tt,ht=tracks(te)
        best=min(((on,on-g) for on in np.round(np.arange(.025,.951,.025),3) for g in (.05,.15,.25)),key=lambda p:key(ev(Tv,hv,*p)))
        r=ev(Tt,ht,*best)
        rows.append(dict(model=model,seed=seed,auroc=roc_auc_score(te.label,te.score),ap=average_precision_score(te.label,te.score),**r))
R=pd.DataFrame(rows); R.to_csv('/home/claude/sh/sh_learned_seeds.csv',index=False)
g=R.groupby('model')[['auroc','ap','recall','precision','f1','fah','delay']].agg(['mean','std'])
pd.set_option('display.width',250); print(g.round(3)); print(R.groupby('model').size())
