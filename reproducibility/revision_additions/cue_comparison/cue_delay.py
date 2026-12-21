import sys, pickle, numpy as np, pandas as pd
exec(open('/home/claude/scripts/cue_compare.py').read().split('# --- state machine')[0])
from run_operating_points import positive, ema
sel,_,_=pickle.load(open('/tmp/cue_sel.pkl','rb'))
R,_,_=pickle.load(open('/tmp/cue_res.pkl','rb'))
def per_video(alert_fn,cue_fn):
    T,_=TR['test']; out={}
    for t in T:
        al=alert_fn(t); cue=cue_fn(t)|al
        ce=episodes(t['s'],t['e'],cue); pe=episodes(t['s'],t['e'],al)
        v=out.setdefault(t['v'],dict(ref=0,cov=0,ce=0,chit=0,cd=[],ad=[]))
        v['ref']+=len(t['ref']); v['ce']+=len(ce)
        v['chit']+=sum(any(c0<=r1 and c1>=r0 for r0,r1 in t['ref']) for c0,c1 in ce)
        for r0,r1 in t['ref']:
            hits=[c0 for c0,c1 in ce if c0<=r1 and c1>=r0]
            if hits: v['cov']+=1; v['cd'].append((min(hits)-r0)/FPS)
    return out
SM=per_video(lambda t:t['st']=='ALERT',lambda t:t['st']!='NORMAL')
def comp(kind):
    on,off,al=sel[kind]; gap=round(on-off,3)
    c=R[(R.method==kind)&(R.selection.str.startswith('A'))].cue_on.iloc[0]
    z=lambda t: t['o'] if kind=='hyst' else ema(t['o'],al)
    return per_video(lambda t:positive(z(t),on,off,1,np.inf),lambda t:positive(z(t),c,c-gap,1,np.inf))
C={'emahyst':comp('emahyst'),'hyst':comp('hyst')}
vids=sorted(SM); hours={}
T,_=TR['test']
df=pd.DataFrame([(t['v'],t['s'].min(),t['e'].max()) for t in T],columns=['v','s','e']).groupby('v').agg(s=('s','min'),e=('e','max'))
H=((df.e-df.s+1)/FPS/3600).reindex(vids).to_numpy()
def agg(P,ix):
    ref=sum(P[vids[i]]['ref'] for i in ix); cov=sum(P[vids[i]]['cov'] for i in ix)
    ce=sum(P[vids[i]]['ce'] for i in ix); ch=sum(P[vids[i]]['chit'] for i in ix)
    cd=[x for i in ix for x in P[vids[i]]['cd']]
    return np.array([cov/ref, ch/ce, ce/H[ix].sum(), np.mean(cd), np.median(cd)])
names=['coverage','cue_precision','cue_per_h','first_cue_delay_mean','first_cue_delay_median']
full=np.arange(len(vids)); rng=np.random.default_rng(2364); B=5000
idx=rng.integers(0,len(vids),(B,len(vids)))
s=agg(SM,full); print('SM      ',dict(zip(names,np.round(s,3))))
for k,P in C.items():
    c=agg(P,full); print(k.ljust(8),dict(zip(names,np.round(c,3))))
    diffs=np.array([agg(SM,ix)-agg(P,ix) for ix in idx])
    lo,hi=np.percentile(diffs,[2.5,97.5],axis=0)
    for j,n in enumerate(names): print(f'   SM-{k} {n}: {s[j]-c[j]:+.3f} [{lo[j]:+.3f}, {hi[j]:+.3f}]')
