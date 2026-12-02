"""Reviewer reanalysis on existing results (no new runs):
1. Clean-gain ceding of OnRel-S per EPF market (r1 vs exodrop at none_0.0).
2. Headline worst seed-averaged cell with vs without oracle-covariate domains.
3. Cluster bootstrap CI for the worst-cell statistic (r1, exodrop).
4. Fusion-beats-both quantification (mechanism segs, results_mech gate traces).
5. r0 vs r1 (masking contribution) tails on the main grid.
"""
import json, os, glob
import numpy as np

BASE = os.path.expanduser(".")

def load(dirname):
    recs = []
    for fp in glob.glob(os.path.join(BASE, dirname, "*.json")):
        recs.append(json.load(open(fp)))
    return recs

main = load("results3")  # EPF 5 markets x {linear,mlp,tide} x 3 seeds

# per-cell (market,backbone) seed-mean ratios per condition per method
def cells(recs, methods):
    out = {}
    for r in recs:
        key = (r["market"], r["backbone"])
        out.setdefault(key, []).append(r)
    res = {}
    for key, rs in out.items():
        conds = rs[0]["grid"].keys()
        res[key] = {}
        for c in conds:
            endo = np.mean([x["grid"][c]["endo"] for x in rs])
            res[key][c] = {m: np.mean([x["grid"][c][m] for x in rs]) / endo
                           for m in methods if m in rs[0]["grid"][c]}
    return res

C = cells(main, ["endo", "exodrop", "r1", "r5"])

print("== 1. clean-gain ceding per EPF market (none_0.0; mean over backbones) ==")
for mk in ["NP", "PJM", "BE", "FR", "DE"]:
    rows = [C[(mk, b)]["none_0.0"] for b in ["linear", "mlp", "tide"]]
    drop = np.mean([r["exodrop"] for r in rows])
    r1 = np.mean([r["r1"] for r in rows])
    gain_drop = 1 - drop
    ceded = (r1 - drop) / gain_drop if gain_drop > 0 else float("nan")
    print(f"{mk}: exodrop {drop:.3f}  r1 {r1:.3f}  clean gain {100*gain_drop:.1f}%"
          f"  ceded {100*ceded:.1f}% of gain")
rows_all = [C[(mk, b)]["none_0.0"] for mk in ["NP","PJM","BE","FR","DE"]
            for b in ["linear","mlp","tide"]]
drop = np.mean([r["exodrop"] for r in rows_all]); r1 = np.mean([r["r1"] for r in rows_all])
print(f"EPF mean: exodrop {drop:.3f} r1 {r1:.3f} ceded {100*(r1-drop)/(1-drop):.1f}%")

print("\n== 2/5. worst seed-avg cell over corrupted conds (EPF main grid) ==")
for m in ["exodrop", "r1", "r5"]:
    w = max(C[k][c][m] for k in C for c in C[k] if c != "none_0.0" and m in C[k][c])
    print(f"{m}: worst {w:.3f}")

print("\n== 3. cluster bootstrap CI of worst corrupted cell (7 clusters) ==")
# clusters: 5 EPF markets (results3), etth1/weather (results9?), hydro (out_hydro)
def worst_of_cluster(recs, m):
    cc = cells(recs, [m])
    return max(cc[k][c][m] for k in cc for c in cc[k] if c != "none_0.0")
clusters = {}
for mk in ["NP", "PJM", "BE", "FR", "DE"]:
    clusters[mk] = [r for r in main if r["market"] == mk]
for dirname, name in [("results5", None)]:
    if os.path.isdir(os.path.join(BASE, dirname)):
        recs = [r for r in load(dirname) if "market" in r and "grid" in r]
        for ds in sorted({r["market"] for r in recs}):
            clusters[ds] = [r for r in recs if r["market"] == ds]
hyd = os.path.join(BASE, "seedext_results", "out_hydro")
if os.path.isdir(hyd):
    recs = []
    for fp in glob.glob(hyd + "/*.json"):
        mk, bb, sd = os.path.basename(fp)[:-5].split("_")
        recs.append({"market": mk, "backbone": bb, "seed": sd,
                     "grid": json.load(open(fp))})
    for ds in sorted({r["market"] for r in recs}):
        clusters[ds] = [r for r in recs if r["market"] == ds]
print("clusters:", list(clusters.keys()))
rng = np.random.RandomState(0)
names = list(clusters.keys())
for m in ["r1", "exodrop"]:
    pts = {n: worst_of_cluster(clusters[n], m) for n in names}
    stat = max(pts.values())
    bs = []
    for _ in range(10000):
        pick = rng.choice(names, size=len(names), replace=True)
        bs.append(max(pts[n] for n in pick))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"{m}: global worst-cell {stat:.3f}  cluster-bootstrap 95% CI"
          f" [{lo:.3f}, {hi:.3f}]  per-cluster {dict((k, round(v,3)) for k,v in pts.items())}")

    sub = {n: v for n, v in pts.items() if n not in ("ETTh1", "weather")}
    print(f"   EPF+hydro only (no oracle-covariate domains): worst {max(sub.values()):.3f}")

print("\n== 4. fusion-beats-both (mech.out corrupt-seg MSEs) ==")
segs = []
for line in open(os.path.join(BASE, "mech.out")):
    if line.startswith("corrupt-seg MSE"):
        e, d, g = map(float, line.strip().split(":")[1].split())
        segs.append((e, d, g))
wins = [(e, d, g) for e, d, g in segs if g < e and g < d]
print(f"{len(wins)}/{len(segs)} corrupted segments: fused < both branches")
marg = [100 * (min(e, d) - g) / min(e, d) for e, d, g in wins]
print(f"margin vs better branch: mean {np.mean(marg):.1f}%  "
      f"median {np.median(marg):.1f}%  range [{min(marg):.1f}, {max(marg):.1f}]%")
