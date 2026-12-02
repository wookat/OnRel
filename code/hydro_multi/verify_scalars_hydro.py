"""Harness-faithfulness check for run_scalars_hydro.py.

Trains ONE set of branches and evaluates the SAME models with
(a) run2.evaluate2  -- the function that produced hydro_multi/out_hydro/*.json
(b) run_scalars_hydro.evaluate -- the new harness
then prints r1 from both. They must agree to floating-point noise; any real
gap means the new harness's gate/mask path is not the deployed one.

(Absolute values are not expected to match the archived out_hydro JSONs:
train_model is not bitwise reproducible across GPU states, which is why
exodrop -- a pure forward pass with no gate -- also shifts. All comparisons
inside a single results file remain exact.)

Run from paper-a/hydro_multi/:
    HOME=~ ~/anaconda3/envs/tsf-research/bin/python verify_scalars_hydro.py
"""
import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import torch
from data import splits, normalize
from models import BACKBONES
from run import train_model
import run2
import run_scalars_hydro as rs

GAUGE = os.path.join(_HERE, "hydro_11532500.csv")
CONDS = [("none", 0.0), ("stale", 1.0), ("lag", 24)]


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    raw = rs.load_gauge(GAUGE)
    ntr, nva, nte = splits(len(raw))
    data, mu, sd = normalize(raw, ntr)
    cls = BACKBONES["mlp"]
    seed = 0
    models = (train_model(cls, data, ntr, dev, seed, 1.0),
              train_model(cls, data, ntr, dev, seed, 0.0),
              train_model(cls, data, ntr, dev, seed, 0.3))
    print(f"{'cond':12}{'r1 (run2)':>14}{'r1 (new)':>14}{'rel.diff':>12}",
          flush=True)
    for mode, st in CONDS:
        a = run2.evaluate2(models, data, nva, nte, dev, mode, st, seed)
        b = rs.evaluate(models, data, nva, nte, dev, mode, st, seed)
        ra, rb = a["r1"], b["r1"]
        print(f"{mode+'_'+str(st):12}{ra:14.9f}{rb:14.9f}"
              f"{abs(ra - rb) / ra:12.2e}", flush=True)
        # also confirm the shared reference branches line up
        for k in ("endo", "exodrop"):
            assert abs(a[k] - b[k]) / a[k] < 1e-9, (k, a[k], b[k])
    print("endo/exodrop identical in both harnesses: OK", flush=True)


if __name__ == "__main__":
    main()
