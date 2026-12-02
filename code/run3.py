"""Phase 3: realistic forecast-error replay corruption (AR(1)-correlated, horizon-growing)
+ MAE recording. Small grid: fcerr {0.5, 1.0, 2.0} + none, all backbones, 3 seeds.
Results -> results3/.
"""
import json, os
import numpy as np, torch
from data import load_market, splits, normalize, MARKETS
from models import BACKBONES
from run import train_model, SEQ, PRED
import run2

GRID = [("none", 0.0), ("fcerr", 0.5), ("fcerr", 1.0), ("fcerr", 2.0)]

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="*", default=MARKETS)
    ap.add_argument("--backbone", default="mlp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("results3", exist_ok=True)
    cls = BACKBONES[args.backbone]
    for mk in (args.markets or MARKETS):
        raw = load_market(mk)
        ntr, nva, nte = splits(len(raw))
        data, mu, sd = normalize(raw, ntr)
        for seed in args.seeds:
            fp = f"results3/{mk}_{args.backbone}_s{seed}.json"
            if os.path.exists(fp):
                print("skip", fp, flush=True); continue
            models = (train_model(cls, data, ntr, dev, seed, 1.0),
                      train_model(cls, data, ntr, dev, seed, 0.0),
                      train_model(cls, data, ntr, dev, seed, 0.3))
            rec = {"market": mk, "backbone": args.backbone, "seed": seed, "grid": {}}
            for mode, st in GRID:
                key = f"{mode}_{st}"
                rec["grid"][key] = run2.evaluate2(models, data, nva, nte, dev, mode, st, seed)
                print(mk, args.backbone, seed, key,
                      {k: round(v, 4) for k, v in rec["grid"][key].items()}, flush=True)
            with open(fp, "w") as f:
                json.dump(rec, f, indent=1)
            print("saved", fp, flush=True)

if __name__ == "__main__":
    main()
