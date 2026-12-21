import sys, pickle, numpy as np, pandas as pd
sys.argv=['x']; exec(open('/home/claude/scripts/cue_compare.py').read().split('# --- state machine')[0])
from run_operating_points import positive, ema
sel,sm_val,sm_test=pickle.load(open('/tmp/cue_sel.pkl','rb'))
SM_alert=lambda t: t['st']=='ALERT'; SM_cue=lambda t: t['st']!='NORMAL'
def mk_alert(kind,on,off,al):
    return lambda t: positive(t['o'] if kind=='hyst' else ema(t['o'],al),on,off,1,np.inf)
def mk_cue(kind,c_on,gap,al):
    return lambda t: positive(t['o'] if kind=='hyst' else ema(t['o'],al),c_on,c_on-gap,1,np.inf)
rows=[]; curves={}
for kind in ('emahyst','hyst'):
    on,off,al=sel[kind]; gap=round(on-off,3); A=mk_alert(kind,on,off,al)
    grid=np.round(np.arange(.20,on-.0049,.005),3)
    V=[(c,evaluate('val',A,mk_cue(kind,c,gap,al))) for c in grid]
    Tt=[(c,evaluate('test',A,mk_cue(kind,c,gap,al))) for c in grid]
    curves[kind]=Tt
    # A: match SM validation cue-episode budget
    cA=min(V,key=lambda z:(abs(z[1]['cue_eps']-sm_val['cue_eps']),-z[1]['coverage']))[0]
    # B: match SM validation coverage, then fewest cue episodes
    cB=min(V,key=lambda z:(abs(z[1]['coverage']-sm_val['coverage']),z[1]['cue_eps']))[0]
    for lab,c in (('A: matched val cue budget',cA),('B: matched val coverage',cB)):
        rv=dict(V)[c]; rt=dict(Tt)[c]
        rows.append(dict(method=kind,selection=lab,cue_on=c,val_cue_eps=rv['cue_eps'],val_cov=rv['coverage'],
             test_recall=rt['recall'],test_fah=rt['fah'],cue_per_h=rt['cue_per_h'],cue_prec=rt['cue_precision'],
             coverage=rt['coverage'],miss_with_cue=rt['miss_with_cue'],lead_mean=rt['lead_mean'],lead_pos=rt['lead_pos']))
rows.append(dict(method='state machine',selection='—',cue_on=np.nan,val_cue_eps=sm_val['cue_eps'],val_cov=sm_val['coverage'],
     test_recall=sm_test['recall'],test_fah=sm_test['fah'],cue_per_h=sm_test['cue_per_h'],cue_prec=sm_test['cue_precision'],
     coverage=sm_test['coverage'],miss_with_cue=sm_test['miss_with_cue'],lead_mean=sm_test['lead_mean'],lead_pos=sm_test['lead_pos']))
R=pd.DataFrame(rows); pd.set_option('display.width',250); print(R.round(3).to_string(index=False))
# curve: at SM's test cue rate, interpolate coverage for each comparator
for kind,Tt in curves.items():
    pts=sorted((r['cue_per_h'],r['coverage'],r['cue_precision'],r['lead_mean']) for c,r in Tt)
    x=np.array([p[0] for p in pts]); 
    for j,nm in ((1,'coverage'),(2,'cue_prec'),(3,'lead')):
        yv=np.array([p[j] for p in pts]); print(kind,f'interp {nm} at cue/h={sm_test["cue_per_h"]:.1f}:', round(float(np.interp(sm_test['cue_per_h'],x,yv)),3))
pickle.dump((R,curves,sm_test),open('/tmp/cue_res.pkl','wb'))
