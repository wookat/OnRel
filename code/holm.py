"""Holm-Bonferroni correction over the paper's headline blocked-Wilcoxon
family: main-grid comparisons (dedup, n=105) + per-family tests.
Prints raw and Holm-adjusted p-values."""
import glob, json
import numpy as np
from collections import defaultdict
from scipy import stats

seeds = {"0", "1", "2"}
recs = []
for f in glob.glob("results2/*_s*.json"):
    r = json.load(open(f))
    if str(r["seed"]) in seeds:
        recs.append(r)
corrs = sorted({c for r in recs for c in r["grid"]})
DROP = {"none_0.0", "lag_24"}
use = [c for c in corrs if c not in DROP]
blocks = defaultdict(list)
for r in recs:
    blocks[(r["market"], r["backbone"])].append(r)

def blocked_p(m, base, cs=None):
    xs, ys = [], []
    for (mk, bb), rs in blocks.items():
        for c in (cs or use):
            v_m = [r["grid"][c][m] for r in rs if c in r["grid"]]
            v_b = [r["grid"][c][base] for r in rs if c in r["grid"]]
            if v_m and v_b:
                xs.append(np.mean(v_m)); ys.append(np.mean(v_b))
    xs, ys = np.array(xs), np.array(ys)
    st, p = stats.wilcoxon(xs, ys)
    win = 100 * (xs < ys).mean()
    med = 100 * np.median((ys - xs) / ys)
    return p, len(xs), win, med

fams = {"lag": ["lag_6"], "missing": ["missing_0.5", "missing_1.0"],
        "noise": ["noise_0.5", "noise_1.0"], "stale": ["stale_0.5", "stale_1.0"]}

tests = []
for m, base in [("r1", "exodrop"), ("r2v2", "exodrop"), ("r5", "exodrop"),
                ("r1", "endo")]:
    p, n, win, med = blocked_p(m, base)
    tests.append((f"{m} vs {base} (n={n})", p, win, med))
for fam, fc in fams.items():
    p, n, win, med = blocked_p("r1", "exodrop", cs=fc)
    tests.append((f"family {fam} r1 vs exodrop (n={n})", p, win, med))

ps = np.array([t[1] for t in tests])
order = np.argsort(ps)
m = len(ps)
adj = np.empty(m)
prev = 0.0
for rank, idx in enumerate(order):
    val = min(1.0, (m - rank) * ps[idx])
    prev = max(prev, val)
    adj[idx] = prev

print(f"Holm correction over m={m} tests")
for (name, p, win, med), a in zip(tests, adj):
    print(f"  {name:38} win={win:5.1f}% med=+{med:.2f}%  p={p:.2e}  p_holm={a:.2e}")
print("max adjusted p:", f"{adj.max():.2e}")
