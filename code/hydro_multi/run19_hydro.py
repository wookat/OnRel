"""Reviewer fix A: third real covariate-forecast domain -- hydrology.
Target: hourly streamflow (log1p), USGS 12167000. Covariates: REAL issue-time
day-ahead NWP forecasts (Open-Meteo previous-runs, previous_day1) of basin
precipitation and temperature -- genuine forecast covariates, like EPF.
Same protocol as run2 (SEQ=168, PRED=24, full corruption grid, matured
feedback). Backbones mlp + linear, seeds 0-2.
Results -> results19_hydro/hydro_{backbone}_s{seed}.json
"""
import argparse, csv, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from data import splits, normalize, CORRUPTIONS
from models import BACKBONES
from run import train_model
import run2

HYDRO_CSV = os.environ.get("HCSV", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hydro.csv"))


def load_hydro():
    rows = []
    with open(HYDRO_CSV) as f:
        r = csv.reader(f); next(r)
        for row in r:
            rows.append([float(x) for x in row[1:]])
    a = np.asarray(rows, dtype=np.float32)      # [T, (precip_fc, temp_fc, flow)]
    a[:, 2] = np.log1p(a[:, 2])                 # heavy-tailed flow
    return a                                    # covariates first, target last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=["mlp", "linear"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results19_hydro")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    raw = load_hydro()
    print("hydro", raw.shape, flush=True)
    ntr, nva, nte = splits(len(raw))
    data, mu, sd = normalize(raw, ntr)
    for bb in args.backbones:
        cls = BACKBONES[bb]
        for seed in args.seeds:
            fp = os.path.join(args.out, os.environ.get("HTAG","hydro")+f"_{bb}_s{seed}.json")
            done = json.load(open(fp)) if os.path.exists(fp) else {}
            models = (train_model(cls, data, ntr, dev, seed, 1.0),
                      train_model(cls, data, ntr, dev, seed, 0.0),
                      train_model(cls, data, ntr, dev, seed, 0.3))
            for mode, strength in CORRUPTIONS:
                key = f"{mode}_{strength}"
                if key in done:
                    print("skip", key, flush=True); continue
                r = run2.evaluate2(models, data, nva, nte, dev, mode,
                                   strength, seed)
                done[key] = r
                json.dump(done, open(fp, "w"), indent=1)
                print(bb, seed, key,
                      {k: round(v, 4) for k, v in r.items()}, flush=True)


if __name__ == "__main__":
    main()
