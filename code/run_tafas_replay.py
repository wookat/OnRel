"""Paper A: TAFAS-lite / PROCEED-lite under REAL recorded forecast-error replay.
Same TTA implementations as run7.py; corruption = run8.py's RealReplay
(archived NWP day-ahead errors, Berlin) at replay scales {0.5, 1, 2}x cov std.
Usage: python run_tafas_replay.py [market ...] [--seeds 0 1 2] [--out results_tafas_replay]
"""
import argparse, json, os
import numpy as np, torch
import run7 as R7
import data as D
from data import load_market, splits, normalize, MARKETS
from models import BACKBONES

TRACE = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_trace.npy"))


class RealReplay:
    def __init__(self):
        self.pos = 0

    def reset(self):
        self.pos = 0

    def __call__(self, cf, mode, strength, rng):
        if mode != "real":
            return D.corrupt(cf, mode, strength, rng)
        H, n_cov = cf.shape
        i = self.pos % (len(TRACE) - H)
        self.pos += 1
        e = TRACE[i:i + H, :n_cov]
        if e.shape[1] < n_cov:
            e = np.tile(e, (1, int(np.ceil(n_cov / e.shape[1]))))[:, :n_cov]
        return cf + strength * e


replay = RealReplay()
R7.corrupt = replay

GRID = [("none", 0.0), ("real", 0.5), ("real", 1.0), ("real", 2.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="*", default=MARKETS)
    ap.add_argument("--backbone", default="mlp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results_tafas_replay")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    cls = BACKBONES[args.backbone]
    for mk in (args.markets or MARKETS):
        raw = load_market(mk)
        ntr, nva, nte = splits(len(raw))
        data, mu, sd = normalize(raw, ntr)
        for seed in args.seeds:
            fp = os.path.join(args.out, f"{mk}_{args.backbone}_s{seed}.json")
            if os.path.exists(fp):
                print("skip", fp, flush=True)
                continue
            models = (R7.train_model(cls, data, ntr, dev, seed, 1.0),
                      R7.train_model(cls, data, ntr, dev, seed, 0.3))
            rec = {"market": mk, "backbone": args.backbone, "seed": seed, "grid": {}}
            for mode, st in GRID:
                replay.reset()
                key = f"{mode}_{st}"
                rec["grid"][key] = R7.evaluate(models, data, ntr, nva, nte, dev, mode, st, seed)
                print(mk, args.backbone, seed, key, rec["grid"][key], flush=True)
            with open(fp, "w") as f:
                json.dump(rec, f, indent=1)
            print("saved", fp, flush=True)


if __name__ == "__main__":
    main()
