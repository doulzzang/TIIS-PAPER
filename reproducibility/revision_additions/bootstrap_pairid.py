"""Paired clip bootstrap: Transformer vs Transformer + Pair-ID (hysteresis), Table 8a settings."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

PKG = Path(sys.argv[1]); OUT = Path(sys.argv[2]); B = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
sys.path[:0] = [str(PKG), str(PKG / 'validation_run')]
from compare import load_inputs
from followup_experiments import evaluate, metrics

sel = pd.read_csv(PKG / 'validation_run/TIIS_Original_Validation_Seed_Results.csv')
sel = sel[sel.consecutive == 1]
rng = np.random.default_rng(2364)
rows, per_seed = [], {}
seeds = sorted(sel.seed.unique())
for seed in seeds:
    groups, videos, hours = load_inputs('test', seed)
    arr = {}
    for m in ('Transformer', 'Pair-ID score'):
        r = sel[(sel.seed == seed) & (sel.method == m)].iloc[0]
        params = (r.onset, r.release, r.weight)
        res = evaluate(groups, m, params, 1)
        full = metrics(res, videos, hours)
        assert abs(full['f1'] - r.f1) < 1e-9, (seed, m)   # reproduces archived result
        counts, issue = res
        arr[m] = np.array([[counts[v][0], counts[v][1], len(counts[v][2]), sum(issue[v]), hours[v]] for v in videos])
    per_seed[seed] = arr
n = len(videos)
idx = rng.integers(0, n, size=(B, n))   # same clip resamples for every seed (paired across seeds)

def stats(a, ix):
    s = a[ix].sum(axis=1) if ix.ndim == 2 else a.sum(axis=0)
    gt, pred, tp, dsum, h = s.T if s.ndim == 2 else s
    return dict(f1=2*tp/(pred+gt), recall=tp/gt, fah=(pred-tp)/h, delay=dsum/np.maximum(tp, 1))

point, boot = {}, {}
for seed in seeds:
    t, p = per_seed[seed]['Transformer'], per_seed[seed]['Pair-ID score']
    st, sp = stats(t, np.arange(n)), stats(p, np.arange(n))
    bt, bp = stats(t, idx), stats(p, idx)
    for k in st:
        point[(seed, k)] = sp[k] - st[k]; boot[(seed, k)] = bp[k] - bt[k]
    rows.append(dict(seed=seed, **{f'T_{k}': st[k] for k in st}, **{f'P_{k}': sp[k] for k in sp}))
for k in ('f1', 'recall', 'fah', 'delay'):
    point[('mean', k)] = np.mean([point[(s, k)] for s in seeds])
    boot[('mean', k)] = np.mean([boot[(s, k)] for s in seeds], axis=0)
out = []
for (s, k), v in point.items():
    b = boot[(s, k)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    out.append(dict(seed=s, metric=k, delta=v, ci_low=lo, ci_high=hi, p_le0=(b <= 0).mean(), p_ge0=(b >= 0).mean()))
OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(OUT / 'pairid_point_metrics.csv', index=False)
res = pd.DataFrame(out); res.to_csv(OUT / 'pairid_paired_bootstrap.csv', index=False)
pd.set_option('display.width', 200); print(res.round(4).to_string(index=False))
