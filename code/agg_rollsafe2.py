"""Aggregate rolling-window / cold-start / short-burst safety results.

For each stream (results_rollsafe/*.npz, per-origin MSE arrays) and method
m in {r1 (OnRel-S), r5 (OnRel-B), exodrop}, compute vs the endogenous reference:
  R_w   = max_t sum_{s=t}^{t+w-1} l_s(m) / sum l_s(endo),  w in {24,168,720}
  prefix = max over t<=1000 of cumulative ratio up to t (cold-start exposure)
  burst  = ratio over the burst window [burst_start, burst_start+dur)
Aggregated per (schedule, mode): worst over market x seed, and mean.
"""
import glob, json, os, re, sys
import numpy as np

WINS = [24, 168, 720]
DUR = {"burst12": 12, "burst24": 24, "burst48": 48, "hightrust": 48, "hitrust": 48}

def roll_ratio(a, b, w, lo=None, hi=None):
    """Max over window starts t (optionally restricted to [lo,hi)) of
    sum a[t:t+w] / sum b[t:t+w]."""
    ca, cb = np.concatenate([[0.0], np.cumsum(a)]), np.concatenate([[0.0], np.cumsum(b)])
    if len(a) < w:
        return float(a.sum() / max(b.sum(), 1e-12))
    sa = ca[w:] - ca[:-w]; sb = cb[w:] - cb[:-w]
    r = sa / np.maximum(sb, 1e-12)
    if lo is not None:
        r = r[max(lo, 0):hi]
        if len(r) == 0:
            return float("nan")
    return float(np.max(r))

def prefix_ratio(a, b, upto=1000):
    ca, cb = np.cumsum(a[:upto]), np.cumsum(b[:upto])
    k = np.arange(len(ca)) >= 23        # ignore first day (ratio of tiny sums)
    return float(np.max((ca / np.maximum(cb, 1e-12))[k]))

def main(res_dir="results_rollsafe"):
    rows = {}
    for fp in sorted(glob.glob(os.path.join(res_dir, "*.npz"))):
        name = os.path.basename(fp)[:-4]
        m = re.match(r"(\w+?)_(\w+?)_s(\d+)_(\w+?)_(missing|noise|stale|lag|real)_([\d.]+)", name)
        if not m:
            print("skip", name); continue
        mk, bb, seed, sched, mode, st = m.groups()
        z = np.load(fp)
        endo = z["endo"]; bstart = int(z["burst_start"])
        for meth in ["exodrop", "r1", "r5"]:
            a = z[meth]
            rec = {"full": float(a.sum() / endo.sum())}
            for w in WINS:
                rec[f"R{w}"] = roll_ratio(a, endo, w)
            if sched == "cold":
                rec["prefix"] = prefix_ratio(a, endo)
            if sched in DUR and bstart >= 0:
                d = DUR[sched]
                seg = slice(bstart, min(bstart + d + 48, len(a)))  # burst + reaction tail
                rec["burst"] = float(a[seg].sum() / max(endo[seg].sum(), 1e-12))
                # rolling max restricted to windows overlapping the burst + reaction
                for w in [24, 168]:
                    rec[f"R{w}loc"] = roll_ratio(a, endo, w, lo=bstart - w, hi=bstart + d + 48)
            rows.setdefault((sched, f"{mode}_{st}", meth), []).append(
                {"mk": mk, "seed": seed, "bstart": bstart, **rec})
    out = {}
    print(f"{'sched':10}{'mode':11}{'meth':8}{'n':>3}"
          f"{'full(worst/mean)':>18}{'R24':>14}{'R168':>14}{'R720':>14}{'prefix':>14}{'burst':>14}"
          f"{'R24loc':>14}{'R168loc':>14}")
    for (sched, mode, meth), rs in sorted(rows.items()):
        line = f"{sched:10}{mode:11}{meth:8}{len(rs):3}"
        agg = {}
        for k in ["full", "R24", "R168", "R720", "prefix", "burst", "R24loc", "R168loc"]:
            vals = [r[k] for r in rs if k in r]
            if vals:
                agg[k] = {"worst": max(vals), "mean": float(np.mean(vals))}
                line += f"  {max(vals):5.2f}/{np.mean(vals):5.2f}"
            else:
                line += f"{'--':>14}"
        out[f"{sched}|{mode}|{meth}"] = agg
        print(line)
    with open(os.path.join(res_dir, "summary_rollsafe.json"), "w") as f:
        json.dump(out, f, indent=1)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results_rollsafe")
