"""Aggregate 10-seed extensions (seeds 0-2 from original dirs + 3-9 from
seedext_results) and report seed-averaged worst cells vs the 3-seed numbers."""
import glob, json, os, re, sys
import numpy as np

PA = os.path.expanduser(".")

def load(patterns):
    """-> {(tag, bb, seed): {corr: {method: loss}}}"""
    d = {}
    for pat in patterns:
        for f in glob.glob(pat):
            m = re.match(r"(.+)_(linear|mlp|tide|chronos)_s(\d+)\.json$",
                         os.path.basename(f))
            if not m: continue
            rec = json.load(open(f)); d[(m.group(1), m.group(2), int(m.group(3)))] = rec.get("grid", rec)
    return d

def worst_cells(d, methods, floor="endo", seeds=None):
    """seed-mean ratio per (tag,bb,corr); return worst per method."""
    cells = {}
    for (tag, bb, s), rec in d.items():
        if seeds and s not in seeds: continue
        for corr, r in rec.items():
            if not isinstance(r, dict) or floor not in r: continue
            for meth in methods:
                if meth in r:
                    cells.setdefault((tag, bb, corr, meth), {})[s] = \
                        r[meth] / r[floor]
    out = {}
    for meth in methods:
        best = None
        for (tag, bb, corr, m), per_seed in cells.items():
            if m != meth: continue
            v = float(np.mean(list(per_seed.values())))
            if best is None or v > best[0]:
                rng = (min(per_seed.values()), max(per_seed.values()))
                best = (v, tag, bb, corr, len(per_seed), rng)
        out[meth] = best
    return out

def report(name, pats, methods):
    d = load(pats)
    seeds = sorted({s for (_, _, s) in d})
    print(f"== {name}: {len(d)} files, seeds {seeds} ==")
    for label, ss in [("3-seed (0-2)", {0, 1, 2}), ("all-seed", None)]:
        w = worst_cells(d, methods, seeds=ss)
        for meth, b in w.items():
            if b is None: print(f" {label:13s} {meth:8s} n/a"); continue
            v, tag, bb, corr, n, rng = b
            print(f" {label:13s} {meth:8s} worst {v:.3f}x  ({tag} {bb} {corr},"
                  f" n={n}, seed-range {rng[0]:.3f}-{rng[1]:.3f})")

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    M = ["exodrop", "r1", "r3", "r2v2", "r5"]
    if which in ("hydro", "all"):
        report("HYDRO (4 stations)", [
            PA + "/../rebut2_results/A19_HYDRO/*.json",
            PA + "/hydro_multi/out_hydro/*.json",
            PA + "/seedext_results/out_hydro/*.json"], M)
    if which in ("chronos", "all"):
        report("CHRONOS", [
            PA + "/results_chronos_a/*_s*.json",
            PA + "/seedext_results/results_chronos_ext/*.json"], M)
    if which in ("replay", "all"):
        report("REAL REPLAY run8", [
            PA + "/results8/*.json",
            PA + "/seedext_results/results8ext/*.json"], M)
        report("REAL REPLAY run8v2", [
            PA + "/results8v2/*.json",
            PA + "/seedext_results/results8v2ext/*.json"], M)
    if which in ("h168", "all"):
        report("H=168", [
            PA + "/r11_lin/*.json", PA + "/r11_mlp/*.json",
            PA + "/results11/*.json",
            PA + "/seedext_results/r11ext_*/*.json"], M)
