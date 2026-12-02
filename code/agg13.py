"""Aggregate results13 (tracking Fixed-Share gate variants, run13.py).
Worst / median seed-averaged cell ratio to the endogenous reference, per method,
split corrupt vs clean, plus per-family breakdown."""
import glob, json
import numpy as np
from collections import defaultdict

cells = defaultdict(lambda: defaultdict(list))  # (mk,bb,key) -> method -> [seed vals]
for f in glob.glob('results13/*.json'):
    r = json.load(open(f))
    for key, d in r['grid'].items():
        for m, v in d.items():
            cells[(r['market'], r['backbone'], key)][m].append(v)

methods = ["exodrop", "r1", "fs", "fsg", "fsg_keep"]
ratios = defaultdict(dict)  # method -> cell -> ratio
for cell, d in cells.items():
    floor = np.mean(d['endo'])
    for m in methods:
        ratios[m][cell] = float(np.mean(d[m]) / floor)

corrupt = [c for c in ratios['r1'] if c[2] != 'none_0.0']
clean = [c for c in ratios['r1'] if c[2] == 'none_0.0']
print(f"cells corrupt={len(corrupt)} clean={len(clean)}")
for m in methods:
    rc = [ratios[m][c] for c in corrupt]; rl = [ratios[m][c] for c in clean]
    print(f"{m} corrupt worst {max(rc):.3f} median {np.median(rc):.3f} | "
          f"clean worst {max(rl):.3f} median {np.median(rl):.3f}")

fams = sorted(set(c[2] for c in corrupt))
for fam in fams:
    cs = [c for c in corrupt if c[2] == fam]
    out = [fam, '|']
    for m in ["r1", "fs", "fsg", "fsg_keep"]:
        v = [ratios[m][c] for c in cs]
        out.append(f"{m} w{max(v):.3f} m{np.median(v):.3f}")
    print(' '.join(out))

# LaTeX rows for tab:fsg
print("\n% LaTeX rows (worst/median): family & fs & fsg & fsg_keep & r1")
for fam in fams:
    cs = [c for c in corrupt if c[2] == fam]
    row = [fam.replace('_', r'\_')]
    for m in ["fs", "fsg", "fsg_keep", "r1"]:
        v = [ratios[m][c] for c in cs]
        row.append(f"${max(v):.2f}$/${np.median(v):.2f}$")
    print(' & '.join(row) + r' \\')
row = ['overall']
for m in ["fs", "fsg", "fsg_keep", "r1"]:
    v = [ratios[m][c] for c in corrupt]
    row.append(f"${max(v):.2f}$/${np.median(v):.2f}$")
print(' & '.join(row) + r' \\')
row = ['clean']
for m in ["fs", "fsg", "fsg_keep", "r1"]:
    v = [ratios[m][c] for c in clean]
    row.append(f"${max(v):.2f}$/${np.median(v):.2f}$")
print(' & '.join(row) + r' \\')
