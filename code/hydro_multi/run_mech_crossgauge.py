"""Cross-gauge mechanism isolation for the severe hydrology staleness cell.

This is a narrow, pre-specified replication of the headline-gauge mechanism
comparison.  It reuses run_scalars_hydro.evaluate verbatim and changes only:

* gauges: the three non-headline USGS gauges;
* backbone: MLP only, matching the headline 4.53x failure cell;
* condition: full-horizon staleness (stale_1.0) only;
* output: a new, non-overwriting directory with protocol metadata.

The clean-covariate model is not trained because evaluate() never uses it.
Both models that affect the result (endogenous and ExoDrop) are trained by the
same train_model calls and seeds as run_scalars_hydro.py.
"""
import argparse
import hashlib
import json
import os
import platform
import socket
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import numpy as np
import torch

from data import normalize, splits
from models import BACKBONES
from run import PRED, SEQ, train_model
from run_scalars_hydro import GAUGES, evaluate, load_gauge


PROTOCOL = "hydro-crossgauge-mechanism-v1"
GAUGE_PATHS = {
    tag: os.path.abspath(path)
    for tag, path in GAUGES
    if tag != "hydro"
}
REQUIRED_METHODS = (
    "endo", "exodrop", "mask_only", "ogd", "ogd_m", "r1",
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gauge", required=True, choices=sorted(GAUGE_PATHS))
    ap.add_argument("--seed", required=True, type=int, choices=(0, 1, 2))
    ap.add_argument("--out", default="results_mech_crossgauge_v1")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"{args.gauge}_mlp_s{args.seed}.json")
    if os.path.exists(out_path):
        with open(out_path) as f:
            prior = json.load(f)
        if (prior.get("protocol") == PROTOCOL
                and all(k in prior["grid"]["stale_1.0"]
                        for k in REQUIRED_METHODS)):
            print("validated existing", out_path, flush=True)
            return
        raise RuntimeError(f"refusing to overwrite incompatible result: {out_path}")

    source_path = GAUGE_PATHS[args.gauge]
    raw = load_gauge(source_path)
    ntr, nva, nte = splits(len(raw))
    data, _, _ = normalize(raw, ntr)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    started = time.time()
    cls = BACKBONES["mlp"]
    m_endo = train_model(cls, data, ntr, device, args.seed, 1.0)
    m_drop = train_model(cls, data, ntr, device, args.seed, 0.3)
    metrics = evaluate(
        (m_endo, None, m_drop), data, nva, nte, device,
        "stale", 1.0, args.seed,
    )
    missing = [k for k in REQUIRED_METHODS if k not in metrics]
    if missing:
        raise RuntimeError(f"mechanism outputs missing from evaluator: {missing}")

    rec = {
        "protocol": PROTOCOL,
        "gauge": args.gauge,
        "backbone": "mlp",
        "seed": args.seed,
        "grid": {"stale_1.0": metrics},
        "metadata": {
            "sequence_length": SEQ,
            "prediction_length": PRED,
            "train_fraction": 0.7,
            "validation_fraction": 0.1,
            "training_epochs": 8,
            "exogenous_dropout": 0.3,
            "feedback_delay": PRED,
            "mask_threshold_vs_endo": 1.05,
            "ogd_step": "0.5/sqrt(n)",
            "data_file": os.path.basename(source_path),
            "data_sha256": sha256(source_path),
            "rows": int(raw.shape[0]),
            "hostname": socket.gethostname(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": bool(torch.cuda.is_available()),
            "device": str(device),
            "elapsed_seconds": time.time() - started,
        },
    }
    tmp_path = out_path + f".tmp.{os.getpid()}"
    with open(tmp_path, "w") as f:
        json.dump(rec, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp_path, out_path)
    print("saved", out_path, flush=True)
    print({k: round(metrics[k], 8) for k in REQUIRED_METHODS}, flush=True)


if __name__ == "__main__":
    main()
