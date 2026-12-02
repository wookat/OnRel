"""A-P0b: anytime-valid safety certificate via e-processes on matured losses.

For each (market, backbone, seed, corruption) stream and each wrapped method m,
monitor the excess matured loss X_t = l_m(t) - l_endo(t) (clipped to [-c, c])
with a mixture-Hoeffding e-process for H0: E[X_t | F_{t-1}] <= 0:

    E_t(lambda) = prod_s exp(lambda X_s - lambda^2 c^2 / 2),  lambda in grid,
    E_t = mean over grid;  reject H0 (declare "method worse than floor",
    trigger fallback) when E_t >= 1/alpha.

By Ville's inequality the false-alarm probability under H0 is <= alpha at any
stopping time. Feedback maturation (H-step delay) only delays the time at which
X_t enters the product; validity is unaffected.

Outputs, per method: fraction of streams where the certificate ever fires,
median/min matured-window detection delay when it fires.
Usage: python eproc.py [--dir results10] [--alpha 0.05] [--clip 2.0]
"""
import argparse, glob, json, os
import numpy as np

LAMBDAS = np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.2])


def eprocess_hit(x, c, alpha):
    """Return first index where mixture e-process crosses 1/alpha, else -1."""
    x = np.clip(x, -c, c)
    le = np.outer(x, LAMBDAS) - (LAMBDAS ** 2) * c ** 2 / 2.0   # [T, L] log terms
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
    files = sorted(glob.glob(os.path.join(args.dir, "*.npz")))
    res = {}
    for fp in files:
        z = np.load(fp)
        endo = z["endo"]
        base = os.path.basename(fp)[:-4]
        parts = base.split("_")
        corr = "_".join(parts[-2:])
        for m in z.files:
            if m == "endo":
                continue
            t = eprocess_hit(z[m] - endo, args.clip, args.alpha)
            res.setdefault(m, {}).setdefault(corr, []).append(t)
    print(f"alpha={args.alpha} clip={args.clip}  (T per stream ~ {len(endo)})")
    for m in sorted(res):
        allhits = []
        print(f"\n== {m}")
        for corr in sorted(res[m]):
            v = res[m][corr]
            fired = [t for t in v if t >= 0]
            frac = len(fired) / len(v)
            med = int(np.median(fired)) if fired else None
            print(f"  {corr:14s} fired {len(fired)}/{len(v)}  median delay {med}")
            allhits += v
        fired = [t for t in allhits if t >= 0]
        print(f"  TOTAL fired {len(fired)}/{len(allhits)}"
              f"  median delay {int(np.median(fired)) if fired else None}"
              f"  min {min(fired) if fired else None}")


if __name__ == "__main__":
    main()
