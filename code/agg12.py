"""Aggregate results12 (Fixed-Share + imputation baselines, run12.py).
Reports per-method worst-case ratio vs endo and clean gain, plus per-mode
medians. Writes AGG_RUN12.txt."""
import json, glob, collections
import numpy as np
rows = collections.defaultdict(lambda: collections.defaultdict(list))
for f in glob.glob('results12/*.json'):
    d = json.load(open(f))
    for mode, res in d['grid'].items():
        for m, v in res.items():
            rows[(d['market'], d['backbone'], mode)][m].append(v)
methods = ['endo', 'exodrop', 'r1', 'fs', 'imp_ff', 'imp_gate']
cellmean = {k: {m: float(np.mean(v)) for m, v in mv.items()} for k, mv in rows.items()}
out = []
corrupt = [k for k in cellmean if k[2] != 'none_0.0']
clean = [k for k in cellmean if k[2] == 'none_0.0']
out.append('cells corrupt=%d clean=%d' % (len(corrupt), len(clean)))
for m in methods[1:]:
    r = [cellmean[k][m] / cellmean[k]['endo'] for k in corrupt]
    rc = [cellmean[k][m] / cellmean[k]['endo'] for k in clean]
    out.append('%s corrupt worst %.3f median %.3f | clean worst %.3f median %.3f' % (
        m, max(r), np.median(r), max(rc), np.median(rc)))
bymode = collections.defaultdict(lambda: collections.defaultdict(list))
for k in corrupt:
    for m in methods[1:]:
        bymode[k[2]][m].append(cellmean[k][m] / cellmean[k]['endo'])
for mode in sorted(bymode):
    out.append(mode + ' | ' + ' '.join('%s w%.3f m%.3f' % (m, max(v), np.median(v))
               for m, v in ((m, bymode[mode][m]) for m in methods[1:])))
txt = '\n'.join(out)
print(txt); open('AGG_RUN12.txt', 'w').write(txt + '\n')
