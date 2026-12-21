import sys, pickle, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/rz')
from run_operating_points import episodes, positive, ema, FPS
D=pickle.load(open('/tmp/cue_data.pkl','rb'))
def tracks(sp):
    d=D[sp]; df=pd.DataFrame(dict(v=d['video'],a=d['actor'],s=d['start'],e=d['end'],y=d['y'],o=d['obs'],st=d['state']))
    T=[]
    for (v,a),g in df.groupby(['v','a']):
        g=g.sort_values(['s','e']); s,e=g.s.to_numpy(),g.e.to_numpy()
        T.append(dict(v=v,s=s,e=e,ref=episodes(s,e,g.y.to_numpy()==1),o=g.o.to_numpy().astype(float),st=g.st.to_numpy()))
    span=df.groupby('v').agg(s=('s','min'),e=('e','max')); hours=((span.e-span.s+1)/FPS/3600).sum()
    return T,hours
TR={sp:tracks(sp) for sp in ('val','test')}
def match(ref,pred):
    used=set(); pairs=[]
    for rs,re_ in ref:
        c=[(abs(a-rs),a,i) for i,(a,b) in enumerate(pred) if i not in used and a<=re_ and b>=rs]
        if c: _,a,i=min(c); used.add(i); pairs.append((rs,re_,i))
    return pairs
def evaluate(sp, alert_fn, cue_fn=None):
    T,hours=TR[sp]; R=TP=P=0; delays=[]; cueE=cueHit=cov=missCue=0; leads=[]
    for t in T:
        al=alert_fn(t); pred=episodes(t['s'],t['e'],al); pairs=match(t['ref'],pred)
        R+=len(t['ref']); P+=len(pred); TP+=len(pairs)
        delays+=[(pred[i][0]-rs)/FPS for rs,_,i in pairs]
        if cue_fn is None: continue
        cue=cue_fn(t)|al; ce=episodes(t['s'],t['e'],cue)
        cueE+=len(ce); cueHit+=sum(any(c0<=r1 and c1>=r0 for r0,r1 in t['ref']) for c0,c1 in ce)
        matched={(rs,re_) for rs,re_,_ in pairs}
        for r0,r1 in t['ref']:
            hit=any(c0<=r1 and c1>=r0 for c0,c1 in ce); cov+=hit
            if (r0,r1) not in matched and hit: missCue+=1
        for rs,_,i in pairs:
            a0=pred[i][0]; c0=[c[0] for c in ce if c[0]<=a0<=c[1]][0]; leads.append((a0-c0)/FPS)
    r=dict(ref=R,tp=TP,fp=P-TP,recall=TP/R,f1=2*TP/(P+R),fah=(P-TP)/hours,delay=np.mean(delays) if delays else np.nan)
    if cue_fn is not None:
        leads=np.array(leads)
        r.update(cue_eps=cueE,cue_per_h=cueE/hours,cue_precision=cueHit/max(cueE,1),coverage=cov/R,miss_with_cue=missCue,
                 lead_mean=leads.mean(),lead_pos=(leads>0).mean())
    return r
# --- state machine
SM_alert=lambda t: t['st']=='ALERT'
SM_cue=lambda t: t['st']!='NORMAL'
SM_watch=lambda t: t['st']=='WATCH'
# --- comparators
def mk(kind,on,off,alpha):
    def f(t):
        z=t['o'] if kind=='hyst' else ema(t['o'],alpha)
        return positive(z,on,off,1,np.inf)
    return f
def select(kind):
    best=None
    alphas=[None] if kind=='hyst' else [.25,.5,.75]
    for on in np.round(np.arange(.20,.9951,.005),3):
        for gap in (.05,.10,.15,.20):
            for al in alphas:
                r=evaluate('val',mk(kind,on,on-gap,al))
                k=(abs(r['tp']-17),r['fp'],r['delay'] if r['tp'] else 1e9)
                if best is None or k<best[0]: best=(k,(on,on-gap,al),r)
    return best
res={}
sm_val=evaluate('val',SM_alert,SM_cue); sm_test=evaluate('test',SM_alert,SM_cue)
print('SM val',{k:round(v,3) for k,v in sm_val.items()}); print('SM test',{k:round(v,3) for k,v in sm_test.items()})
sel={}
for kind in ('hyst','emahyst'):
    k,p,rv=select(kind); sel[kind]=p
    rt=evaluate('test',mk(kind,*p))
    print(kind,'params',p,'val tp/fp',rv['tp'],rv['fp'],'| test tp/fp',rt['tp'],rt['fp'],'recall %.3f fah %.2f'%(rt['recall'],rt['fah']))
pickle.dump((sel,sm_val,sm_test),open('/tmp/cue_sel.pkl','wb'))
