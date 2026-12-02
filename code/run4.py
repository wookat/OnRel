"""Phase 3: feedback-delay ablation. Extra maturation delay {0, 24, 144}h beyond horizon
(total feedback lag {24, 48, 168}h). Grid: noise_1.0 + stale_1.0 + none, mlp backbone.
Results -> results4/.
"""
import json, os
import numpy as np, torch
from data import load_market, splits, normalize, MARKETS
from models import BACKBONES
from run import train_model
import run2

GRID = [("none", 0.0), ("noise", 1.0), ("stale", 1.0)]
DELAYS = [0, 24, 144]

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="*", default=MARKETS)
    ap.add_argument("--backbone", default="mlp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("results4", exist_ok=True)
    cls = BACKBONES[args.backbone]
    for mk in (args.markets or MARKETS):
        raw = load_market(mk)
        ntr, nva, nte = splits(len(raw))
        data, mu, sd = normalize(raw, ntr)
        for seed in args.seeds:
            fp = f"results4/{mk}_{args.backbone}_s{seed}.json"
            if os.path.exists(fp):
                print("skip", fp, flush=True); continue
            models = (train_model(cls, data, ntr, dev, seed, 1.0),
                      train_model(cls, data, ntr, dev, seed, 0.0),
                      train_model(cls, data, ntr, dev, seed, 0.3))
            rec = {"market": mk, "backbone": args.backbone, "seed": seed, "grid": {}}
            for delay in DELAYS:
                for mode, st in GRID:
                    key = f"{mode}_{st}_d{delay}"
                    rec["grid"][key] = run2.evaluate2(models, data, nva, nte, dev, mode, st, seed, delay=delay)
                    print(mk, args.backbone, seed, key,
                          {k: round(v, 4) for k, v in rec["grid"][key].items()}, flush=True)
            with open(fp, "w") as f:
                json.dump(rec, f, indent=1)
            print("saved", fp, flush=True)

if __name__ == "__main__":
    main()
