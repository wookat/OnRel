"""Phase 3: second data domain — tslib datasets (ETTh1, weather) with other channels
treated as future-known covariates (semi-synthetic protocol, clearly labeled as such;
mirrors known-future-covariate setups in TiDE/TFT). Target = last column (OT).
Full corruption grid, results -> results5/.
"""
import csv, json, os
import numpy as np, torch
from data import splits, normalize, corrupt, CORRUPTIONS, make_windows
from models import BACKBONES
from run import train_model, SEQ, PRED
import run2

DATA_DIR = os.path.expanduser("~/tslib_data")
DATASETS = {"ETTh1": "ETTh1.csv", "weather": "weather.csv"}

def load_csv(path, max_cov=8):
    rows = []
    with open(path) as f:
        r = csv.reader(f); next(r)
        for row in r:
            rows.append([float(x) for x in row[1:]])
    a = np.asarray(rows, dtype=np.float32)
    if a.shape[1] - 1 > max_cov:                 # cap covariates (weather has 20)
        a = np.concatenate([a[:, :max_cov], a[:, -1:]], axis=1)
    return a                                     # [T, n_cov + 1], target last

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--backbone", default="mlp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("results5", exist_ok=True)
    cls = BACKBONES[args.backbone]
    for ds in (args.datasets or list(DATASETS)):
        raw = load_csv(os.path.join(DATA_DIR, DATASETS[ds]))
        ntr, nva, nte = splits(len(raw))
        data, mu, sd = normalize(raw, ntr)
        for seed in args.seeds:
            fp = f"results5/{ds}_{args.backbone}_s{seed}.json"
            if os.path.exists(fp):
                print("skip", fp, flush=True); continue
            models = (train_model(cls, data, ntr, dev, seed, 1.0),
                      train_model(cls, data, ntr, dev, seed, 0.0),
                      train_model(cls, data, ntr, dev, seed, 0.3))
            rec = {"market": ds, "backbone": args.backbone, "seed": seed, "grid": {}}
            for mode, st in CORRUPTIONS + [("fcerr", 1.0)]:
                key = f"{mode}_{st}"
                stride = 4 if ds == "weather" else 1     # weather test stream is long; documented protocol
                rec["grid"][key] = run2.evaluate2(models, data, nva, nte, dev, mode, st, seed, stride=stride)
                print(ds, args.backbone, seed, key,
                      {k: round(v, 4) for k, v in rec["grid"][key].items()}, flush=True)
            with open(fp, "w") as f:
                json.dump(rec, f, indent=1)
            print("saved", fp, flush=True)

if __name__ == "__main__":
    main()
