"""Paper A experiment inventory: what was actually run, where it lives, and
which methods / datasets / backbones / seeds / conditions each result set
covers. Read-only.

Purpose: replace guesswork about "do we have experiment X?" with a single
table derived from the raw JSON, and surface result sets that exist but are
not referenced by any aggregation script or by the paper.

Run from paper-a/:
    HOME=~ ~/anaconda3/envs/tsf-research/bin/python inventory_paper_a.py
"""
import glob, json, os, re, subprocess
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
SKIP_KEYS = {"endo"}          # present everywhere, not informative


def result_dirs():
    out = []
    for pat in ("results*", "*/results*", "*/out_*", "r11_*", "seedext_results",
                "rebut2_results"):
        for d in glob.glob(os.path.join(ROOT, pat)):
            if os.path.isdir(d) and glob.glob(os.path.join(d, "*.json")):
                out.append(d)
    return sorted(set(out))


def parse(fp):
    """-> (conditions, methods) for one result file, tolerating both layouts."""
    try:
        obj = json.load(open(fp))
    except Exception as e:
        return set(), set(), f"unreadable: {e}"
    grid = obj.get("grid", obj) if isinstance(obj, dict) else {}
    conds, meths = set(), set()
    for k, v in grid.items():
        if not isinstance(v, dict):
            continue
        vals = [x for x in v.values() if isinstance(x, (int, float))]
        if not vals:                       # one more level of nesting
            for k2, v2 in v.items():
                if isinstance(v2, dict):
                    conds.add(f"{k}/{k2}")
                    meths |= {m for m, x in v2.items()
                              if isinstance(x, (int, float))}
            continue
        conds.add(k)
        meths |= {m for m, x in v.items() if isinstance(x, (int, float))}
    return conds, meths, None


def referenced_by():
    """Which aggregation / figure scripts mention each results dir."""
    ref = defaultdict(set)
    scripts = [f for f in glob.glob(os.path.join(ROOT, "*.py"))]
    for s in scripts:
        try:
            txt = open(s, errors="ignore").read()
        except Exception:
            continue
        for d in result_dirs():
            name = os.path.relpath(d, ROOT)
            if name in txt or os.path.basename(d) in txt:
                ref[name].add(os.path.basename(s))
    return ref


def main():
    ref = referenced_by()
    tex = ""
    for t in ("paper/main.tex", "paper/appendix.tex"):
        p = os.path.join(ROOT, t)
        if os.path.exists(p):
            tex += open(p, errors="ignore").read()
    print(f"{'results dir':34}{'files':>6}{'datasets':>10}{'bbs':>5}"
          f"{'seeds':>7}{'conds':>7}  methods")
    print("-" * 132)
    rows = []
    for d in result_dirs():
        files = sorted(glob.glob(os.path.join(d, "*.json")))
        ds, bbs, seeds, conds, meths = set(), set(), set(), set(), set()
        bad = None
        for fp in files:
            c, m, err = parse(fp)
            if err:
                bad = err; continue
            conds |= c; meths |= m
            base = os.path.basename(fp)[:-5]
            parts = base.rsplit("_", 2)
            if len(parts) == 3 and re.fullmatch(r"s\d+", parts[2]):
                ds.add(parts[0]); bbs.add(parts[1]); seeds.add(parts[2])
            else:
                ds.add(base)
        name = os.path.relpath(d, ROOT)
        rows.append((name, len(files), ds, bbs, seeds, conds, meths, bad))
        ms = ",".join(sorted(meths - SKIP_KEYS))
        print(f"{name:34}{len(files):6d}{len(ds):10d}{len(bbs):5d}"
              f"{len(seeds):7d}{len(conds):7d}  {ms[:70]}")
        if bad:
            print(f"{'':34}  !! {bad}")
    print("\n--- result sets NOT referenced by any *.py aggregator here ---")
    for name, n, *_ in rows:
        if name not in ref or not ref[name]:
            print(f"  {name}  ({n} files)")
    print("\n--- per-dir detail ---")
    for name, n, ds, bbs, seeds, conds, meths, _ in rows:
        print(f"\n[{name}]  files={n}")
        print(f"  datasets ({len(ds)}): {','.join(sorted(ds))[:200]}")
        print(f"  backbones: {','.join(sorted(bbs))}   seeds: {','.join(sorted(seeds))}")
        print(f"  conditions ({len(conds)}): {','.join(sorted(conds))[:300]}")
        print(f"  methods: {','.join(sorted(meths))}")
        print(f"  used by: {','.join(sorted(ref.get(name, []))) or 'NOTHING'}")


if __name__ == "__main__":
    main()
