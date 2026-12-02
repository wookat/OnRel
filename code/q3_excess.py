"""Rebuttal Q3: cumulative *unclipped* matured excess loss incurred before the
e-process certificate fires, per stream, for each wrapped method vs endo floor.
Also reports excess avoided post-firing (if fallback to endo at firing time).
Usage: python q3_excess.py [--dir results10] [--alpha 0.05] [--clip 2.0]
Writes Q3_EXCESS.txt.
"""
import argparse, glob, json, os
import numpy as np

LAMBDAS = np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.2])


def eprocess_hit(x, c, alpha):
    x = np.clip(x, -c, c)
    le = np.outer(x, LAMBDAS) - (LAMBDAS ** 2) * c ** 2 / 2.0
    cs = np.cumsum(le, axis=0)
    m = cs.max(axis=1)
    loge = m + np.log(np.exp(cs - m[:, None]).mean(axis=1))
    hit = np.nonzero(loge >= np.log(1.0 / alpha))[0]
    return int(hit[0]) if len(hit) else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results10")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--clip", type=float, default=2.0)
    args = ap.parse_args()
    out = [f"alpha={args.alpha} clip={args.clip} dir={args.dir}"]
    res = {}
    for fp in sorted(glob.glob(os.path.join(args.dir, "*.npz"))):
        z = np.load(fp)
        endo = z["endo"]
        T = len(endo)
        for m in z.files:
            if m == "endo":
                continue
            x = z[m] - endo
            t = eprocess_hit(x, args.clip, args.alpha)
            if t < 0:
                res.setdefault(m, []).append((os.path.basename(fp), -1, np.nan, np.nan, np.nan))
                continue
            pre = float(x[:t + 1].sum())            # unclipped excess before firing
            post = float(x[t + 1:].sum())           # excess avoided if fallback at t
            frac_endo = pre / float(endo[:t + 1].sum())  # relative to floor loss
            res.setdefault(m, []).append((os.path.basename(fp), t, pre, post, frac_endo))
    for m in sorted(res):
        rows = res[m]
        fired = [r for r in rows if r[1] >= 0]
        out.append(f"\n== {m}: fired {len(fired)}/{len(rows)}")
        if fired:
            pres = np.array([r[2] for r in fired]); posts = np.array([r[3] for r in fired])
            fracs = np.array([r[4] for r in fired]); ts = np.array([r[1] for r in fired])
            out.append(f"  firing time: median {int(np.median(ts))} IQR [{int(np.percentile(ts,25))},{int(np.percentile(ts,75))}]")
            out.append(f"  pre-firing unclipped excess: median {np.median(pres):.3f} IQR [{np.percentile(pres,25):.3f},{np.percentile(pres,75):.3f}]")
            out.append(f"  pre-firing excess / endo cumulative loss: median {np.median(fracs)*100:.2f}% IQR [{np.percentile(fracs,25)*100:.2f}%,{np.percentile(fracs,75)*100:.2f}%]")
            out.append(f"  post-firing excess avoided by fallback: median {np.median(posts):.3f} IQR [{np.percentile(posts,25):.3f},{np.percentile(posts,75):.3f}]")
            tot_pre = pres.sum(); tot_post = posts.sum()
            out.append(f"  totals over fired streams: pre {tot_pre:.2f} post(avoided) {tot_post:.2f} -> fraction of total harm avoided {tot_post/(tot_pre+tot_post)*100:.1f}%")
    txt = "\n".join(out)
    print(txt)
    open("Q3_EXCESS.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
