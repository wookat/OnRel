"""P0-2/P0-3 (paper A): seed dispersion + blocked Wilcoxon reanalysis.
Reads results2/ (EPF main grid: 5 markets x 3 backbones x 3 seeds).
Ratios are vs endo within the same (market,backbone,seed,corruption).
Outputs: (1) per-corruption worst-cell ratios with per-seed range,
(2) blocked Wilcoxon (seed-mean within market x backbone, n=15 blocks)
vs exodrop and vs endo, alongside the original per-seed test.
"""
import glob, json, sys
import numpy as np
from collections import defaultdict
from scipy import stats

res_dir = sys.argv[1] if len(sys.argv) > 1 else "results2"
recs = [json.load(open(f)) for f in glob.glob(f"{res_dir}/*_s*.json")]
methods = ["exodrop", "r1", "r3", "r2v2", "r5"]
corrs = sorted({c for r in recs for c in r["grid"]})

# group by (market, backbone) block
blocks = defaultdict(list)
for r in recs:
    blocks[(r["market"], r["backbone"])].append(r)

print("== (1) Worst-cell ratio (seed-mean) with per-seed range ==")
print(f"{'corr':12}{'method':8}{'worst cell':16}{'seedmean':>9}{'min':>8}{'max':>8}{'std':>8}")
for c in corrs:
    for m in methods:
        best = None
        for (mk, bb), rs in blocks.items():
            ratios = [r["grid"][c][m] / r["grid"][c]["endo"] for r in rs if c in r["grid"]]
            if not ratios:
                continue
            mu = float(np.mean(ratios))
            if best is None or mu > best[1]:
                best = ((mk, bb), mu, min(ratios), max(ratios), float(np.std(ratios)))
        (mk, bb), mu, lo, hi, sd = best
        print(f"{c:12}{m:8}{mk + 'x' + bb:16}{mu:9.3f}{lo:8.3f}{hi:8.3f}{sd:8.3f}")

print("\n== (2) Blocked Wilcoxon (seed-mean within market x backbone) ==")
def blocked_test(m, base):
    xs, ys = [], []
    for (mk, bb), rs in blocks.items():
        for c2 in corrs:
            if c2 == "none_0.0":
                continue
            v_m = [r["grid"][c2][m] for r in rs if c2 in r["grid"]]
            v_b = [r["grid"][c2][base] for r in rs if c2 in r["grid"]]
            if v_m and v_b:
                xs.append(np.mean(v_m)); ys.append(np.mean(v_b))
    xs, ys = np.array(xs), np.array(ys)
    st, p = stats.wilcoxon(xs, ys)
    print(f"  {m:6} vs {base:8} n_blocks={len(xs):3d} win={100*(xs<ys).mean():5.1f}% "
          f"medGain={np.median(1-xs/ys)*100:+6.2f}% p={p:.2e}")

for base in ("exodrop", "endo"):
    for m in methods:
        if m != base:
            blocked_test(m, base)

print("\n== (2b) Blocked Wilcoxon per corruption family (vs exodrop) ==")
fams = sorted({c.split("_")[0] for c in corrs if c != "none_0.0"})
for fam in fams:
    fam_corrs = [c for c in corrs if c.startswith(fam)]
    for m in ["r1", "r3", "r2v2", "r5"]:
        xs, ys = [], []
        for (mk, bb), rs in blocks.items():
            for c2 in fam_corrs:
                v_m = [r["grid"][c2][m] for r in rs if c2 in r["grid"]]
                v_b = [r["grid"][c2]["exodrop"] for r in rs if c2 in r["grid"]]
                if v_m and v_b:
                    xs.append(np.mean(v_m)); ys.append(np.mean(v_b))
        xs, ys = np.array(xs), np.array(ys)
        if len(xs) < 5 or np.abs(xs - ys).sum() == 0:
            continue
        st, p = stats.wilcoxon(xs, ys)
        print(f"  {fam:10}{m:6} n={len(xs):3d} win={100*(xs<ys).mean():5.1f}% p={p:.2e}")
