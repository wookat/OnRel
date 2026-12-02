"""Real recorded NWP forecast-error replay, evaluated with the PAPER variants
(r1 = Ours-S, r2v2 = Ours-G ridge instance head, r5 = Ours-B) via run2.evaluate2.
Fixes the audit finding that run8 used run.evaluate whose 'r2' is the abandoned
SGD-logistic head, not the ridge head reported as Ours-G in the main grid.
Usage: python run8v2.py [market ...] --backbone mlp
"""
import argparse, json, os
import numpy as np, torch
import run2 as R2
import data as D
from data import load_market, splits, normalize, MARKETS
from models import BACKBONES
from run import train_model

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
R2.corrupt = replay

GRID = [("real", 0.5), ("real", 1.0), ("real", 2.0)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="*", default=MARKETS)
    ap.add_argument("--backbone", default="mlp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results8v2")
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
                print("skip", fp, flush=True); continue
            models = (train_model(cls, data, ntr, dev, seed, 1.0),
                      train_model(cls, data, ntr, dev, seed, 0.0),
                      train_model(cls, data, ntr, dev, seed, 0.3))
            rec = {"market": mk, "backbone": args.backbone, "seed": seed, "grid": {}}
            for mode, st in GRID:
                replay.reset()
                key = f"{mode}_{st}"
                rec["grid"][key] = R2.evaluate2(models, data, nva, nte, dev, mode, st, seed)
                print(mk, args.backbone, seed, key, rec["grid"][key], flush=True)
            with open(fp, "w") as f:
                json.dump(rec, f, indent=1)
            print("saved", fp, flush=True)

if __name__ == "__main__":
    main()
