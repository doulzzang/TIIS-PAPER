"""Seed-level tests and two-level (seed x clip) bootstrap for Pair-ID minus Transformer (Table 6).
Usage: python seed_and_two_level_bootstrap.py <package_dir>  (package_dir as in bootstrap_pairid.py)"""
import sys
import numpy as np, pandas as pd
from scipy import stats
PKG = sys.argv[1]; sys.path[:0] = [PKG, PKG + '/validation_run']
from compare import load_inputs
from followup_experiments import evaluate
sel = pd.read_csv(PKG + '/validation_run/TIIS_Original_Validation_Seed_Results.csv'); sel = sel[sel.consecutive == 1]
p = sel.pivot(index='seed', columns='method', values='f1'); d = p['Pair-ID score'] - p['Transformer']
ci = stats.t.interval(.95, len(d) - 1, d.mean(), d.std(ddof=1) / np.sqrt(len(d)))
print('seed-level F1 diff: mean %.4f sd %.4f, positive %d/%d, t-CI [%.3f, %.3f], Wilcoxon p=%.3f'
      % (d.mean(), d.std(ddof=1), (d > 0).sum(), len(d), ci[0], ci[1], stats.wilcoxon(d).pvalue))
seeds = sorted(sel.seed.unique()); A = {}
for s in seeds:
    g, v, h = load_inputs('test', s)
    for m in ('Transformer', 'Pair-ID score'):
        r = sel[(sel.seed == s) & (sel.method == m)].iloc[0]
        c, iss = evaluate(g, m, (r.onset, r.release, r.weight), 1)
        A[(s, m)] = np.array([[c[x][0], c[x][1], len(c[x][2]), sum(iss[x]), h[x]] for x in v])
rng = np.random.default_rng(2364); B = 5000; n = A[(seeds[0], 'Transformer')].shape[0]
f = lambda a: (2 * a[2] / (a[1] + a[0]), (a[1] - a[2]) / a[4], a[2] / a[0], a[3] / max(a[2], 1))
out = {k: [] for k in ('f1', 'fah', 'recall', 'delay')}
for _ in range(B):
    ss = rng.choice(seeds, len(seeds)); ix = rng.integers(0, n, n); acc = {k: [] for k in out}
    for s in ss:
        for k, x, y in zip(out, f(A[(s, 'Pair-ID score')][ix].sum(0)), f(A[(s, 'Transformer')][ix].sum(0))): acc[k].append(x - y)
    for k in out: out[k].append(np.mean(acc[k]))
for k, v in out.items():
    print('two-level bootstrap %s: 95%% CI [%.4f, %.4f]' % (k, *np.percentile(v, [2.5, 97.5])))
