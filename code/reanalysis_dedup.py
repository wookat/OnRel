"""Deduplicated blocked Wilcoxon used in the paper (appendix Table blocked):
seeds 0-2, drop none_0.0 and lag_24 (coincides with stale_1.0 at H=24),
n = 15 blocks x 7 corruptions = 105.
Mapping: Gate(S)=r1, Instance(G)=r2v2, Per-horizon=r3, Balanced(B)=r5."""
import glob, json, re, sys
import numpy as np
from collections import defaultdict
from scipy import stats

seeds = {"0", "1", "2"}
recs = [json.load(open(f)) for f in glob.glob("results2/*_s*.json")
        if re.search(r"_s(\d+)\.json", f).group(1) in seeds]
use = ["lag_6", "missing_0.5", "missing_1.0", "noise_0.5", "noise_1.0",
       "stale_0.5", "stale_1.0"]
blocks = defaultdict(list)
for r in recs:
    blocks[(r["market"], r["backbone"])].append(r)

def bt(m, base):
    xs, ys = [], []
    for (mk, bb), rs in blocks.items():
        for c in use:
            xs.append(np.mean([r["grid"][c][m] for r in rs]))
            ys.append(np.mean([r["grid"][c][base] for r in rs]))
    xs, ys = np.array(xs), np.array(ys)
    st, p = stats.wilcoxon(xs, ys)
    print(f"{m} vs {base} n={len(xs)} win={100*(xs<ys).mean():.1f}% "
          f"med={np.median(1-xs/ys)*100:+.2f}% p={p:.2e}")

for m in ["r1", "r3", "r2v2", "r5"]:
    bt(m, "exodrop")
bt("r1", "endo")
bt("exodrop", "endo")

fams = {"lag": ["lag_6"], "missing": ["missing_0.5", "missing_1.0"],
        "noise": ["noise_0.5", "noise_1.0"], "stale": ["stale_0.5", "stale_1.0"]}
fam_ps = []
for fam, fc in fams.items():
    xs, ys = [], []
    for (mk, bb), rs in blocks.items():
        for c in fc:
            xs.append(np.mean([r["grid"][c]["r1"] for r in rs]))
            ys.append(np.mean([r["grid"][c]["exodrop"] for r in rs]))
    xs, ys = np.array(xs), np.array(ys)
    st, p = stats.wilcoxon(xs, ys)
    fam_ps.append((fam, len(xs), 100 * (xs < ys).mean(), p))

# Holm step-down correction over the four family tests
order = sorted(range(len(fam_ps)), key=lambda i: fam_ps[i][3])
holm, running, m_tests = {}, 0.0, len(fam_ps)
for rank, i in enumerate(order):
    running = max(running, (m_tests - rank) * fam_ps[i][3])
    holm[fam_ps[i][0]] = min(1.0, running)
for fam, n, win, p in fam_ps:
    print(f"family {fam:8} n={n} win={win:.1f}% p={p:.2e} holm={holm[fam]:.2e}")
