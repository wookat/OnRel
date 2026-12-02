"""OGD-over-g baseline under REAL recorded forecast-error replay (same
protocol as run8.py / run_onenet_replay.py). Channel-heterogeneous
corruption: does the scalar OGD fusion weight hold up without
per-covariate granularity?
Usage: python run_ogd_replay.py [MARKETS] [--backbone mlp] -> results_ogd_replay/
"""
import argparse, json, os
import numpy as np, torch
import run_ogd as G
import run8
from data import load_market, splits, normalize, MARKETS
from models import BACKBONES
from run import train_model

G.corrupt = run8.replay
GRID = [("real", 0.5), ("real", 1.0), ("real", 2.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="*", default=MARKETS)
    ap.add_argument("--backbone", default="mlp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results_ogd_replay")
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
                run8.replay.reset()
                key = f"{mode}_{st}"
                rec["grid"][key] = G.evaluate_ogd(models, data, nva, nte,
                                                  dev, mode, st, seed)
                print(mk, args.backbone, seed, key,
                      {k: round(v, 4) for k, v in rec["grid"][key].items()},
                      flush=True)
            with open(fp, "w") as f:
                json.dump(rec, f, indent=1)
            print("saved", fp, flush=True)


if __name__ == "__main__":
    main()
