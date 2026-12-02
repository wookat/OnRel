"""Immutable per-condition runner for the 10-seed hydrology mechanism audit.

Each output file contains exactly one condition. Existing compatible files are
validated and skipped; incompatible files are never overwritten. Multiple
conditions requested in one process share the same freshly trained models.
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

from data import corrupt, make_windows, normalize, splits
from methods import MaturedEMA
from models import BACKBONES
from run import PRED, SEQ, train_model
from run_scalars_hydro import load_gauge


PROTOCOL = "hydro-mechanism-10seed-v1"
GAUGE_FILES = {
    "hydro": "hydro.csv",
    "hydro11532500": "hydro_11532500.csv",
    "hydro12134500": "hydro_12134500.csv",
    "hydro14301000": "hydro_14301000.csv",
}
CONDITIONS = {
    "none_0.0": ("none", 0.0),
    "stale_1.0": ("stale", 1.0),
}
REQUIRED_METHODS = {
    "endo", "exodrop", "mask_only", "ogd", "ogd_m", "r1",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def output_path(root, gauge, seed, condition):
    return os.path.join(root, f"{gauge}_mlp_s{seed}_{condition}.json")


def trace_path(root, gauge, seed, condition):
    return os.path.join(root, f"{gauge}_mlp_s{seed}_{condition}.npz")


def validate_existing(path, gauge, seed, condition):
    with open(path) as f:
        rec = json.load(f)
    identity = (
        rec.get("protocol"), rec.get("gauge"), rec.get("backbone"),
        rec.get("seed"), rec.get("condition"),
    )
    expected = (PROTOCOL, gauge, "mlp", seed, condition)
    trace = rec.get("trace", {})
    trace_file = os.path.join(os.path.dirname(path), trace.get("file", ""))
    if (identity != expected
            or not REQUIRED_METHODS.issubset(rec.get("metrics", {}))
            or not os.path.exists(trace_file)
            or sha256(trace_file) != trace.get("sha256")):
        raise RuntimeError(f"refusing to overwrite incompatible result: {path}")


def evaluate_with_trace(models, data, nva, nte, device, mode, strength, seed):
    """Exact required-method subset of run_scalars_hydro.evaluate."""
    m_endo, m_drop = models
    n_cov = data.shape[1] - 1
    origins = make_windows(len(data), SEQ, PRED, nva, nte)
    rng = np.random.RandomState(1000 + seed)
    ema_e, ema_c = MaturedEMA(), MaturedEMA()
    ema_pc = MaturedEMA(dims=n_cov)
    g_ogd, n_updates = 0.5, 0
    pending = []
    keys = sorted(REQUIRED_METHODS)
    losses = {key: [] for key in keys}
    keep_trace, ogd_gate_trace, onrel_gate_trace = [], [], []

    with torch.no_grad():
        for s in origins:
            while pending and pending[0][0] <= s:
                _, s0, pe0, pd0, pj0 = pending.pop(0)
                y0 = data[s0:s0 + PRED, -1]
                ee = float(((pe0 - y0) ** 2).mean())
                ec = float(((pd0 - y0) ** 2).mean())
                ema_e.update(ee)
                ema_c.update(ec)
                ema_pc.update(np.asarray([
                    float(((pj0[j] - y0) ** 2).mean())
                    for j in range(n_cov)
                ]))
                n_updates += 1
                d = pd0 - pe0
                grad = float(2.0 * np.mean(
                    ((1 - g_ogd) * pe0 + g_ogd * pd0 - y0) * d
                ))
                g_ogd = float(np.clip(
                    g_ogd - (0.5 / np.sqrt(n_updates)) * grad, 0.0, 1.0,
                ))

            xt_np = data[s - SEQ:s, -1]
            y = data[s:s + PRED, -1]
            cf_obs = corrupt(
                data[s:s + PRED, :-1], mode, strength, rng,
            )
            xt = torch.from_numpy(xt_np).unsqueeze(0).to(device)
            cft = torch.from_numpy(cf_obs).unsqueeze(0).to(device)
            pe = m_endo(xt, torch.zeros_like(cft))[0].cpu().numpy()
            pdp = m_drop(xt, cft)[0].cpu().numpy()
            pj = []
            for j in range(n_cov):
                cfj = np.zeros_like(cf_obs)
                cfj[:, j] = cf_obs[:, j]
                pj.append(m_drop(
                    xt, torch.from_numpy(cfj).unsqueeze(0).to(device),
                )[0].cpu().numpy())

            e_e, e_c = ema_e.value()[0], ema_c.value()[0]
            g_onrel = e_e / (e_e + e_c + 1e-12)
            keep = ema_pc.value() <= e_e * 1.05
            cf_masked = cf_obs * keep[None, :].astype(np.float32)
            p_keep = m_drop(
                xt, torch.from_numpy(cf_masked).unsqueeze(0).to(device),
            )[0].cpu().numpy()
            preds = {
                "endo": pe,
                "exodrop": pdp,
                "mask_only": p_keep,
                "ogd": (1 - g_ogd) * pe + g_ogd * pdp,
                "ogd_m": (1 - g_ogd) * pe + g_ogd * p_keep,
                "r1": (1 - g_onrel) * pe + g_onrel * p_keep,
            }
            for key in keys:
                losses[key].append(float(((preds[key] - y) ** 2).mean()))
            keep_trace.append(keep)
            ogd_gate_trace.append(g_ogd)
            onrel_gate_trace.append(g_onrel)
            pending.append((s + PRED, s, pe, pdp, pj))

    arrays = {
        "origin": np.asarray(origins, dtype=np.int32),
        "keep": np.asarray(keep_trace, dtype=np.uint8),
        "ogd_gate": np.asarray(ogd_gate_trace, dtype=np.float64),
        "onrel_gate": np.asarray(onrel_gate_trace, dtype=np.float64),
    }
    for key in keys:
        arrays[f"loss_{key}"] = np.asarray(losses[key], dtype=np.float64)
    metrics = {key: float(arrays[f"loss_{key}"].mean()) for key in keys}
    return metrics, arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gauge", required=True, choices=sorted(GAUGE_FILES))
    ap.add_argument("--seed", required=True, type=int, choices=range(10))
    ap.add_argument("--conditions", nargs="+", required=True,
                    choices=sorted(CONDITIONS))
    ap.add_argument("--out", default="results_mech_hydro_10seed_v1")
    ap.add_argument("--data-dir", default=_HERE)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    todo = []
    for condition in args.conditions:
        path = output_path(args.out, args.gauge, args.seed, condition)
        if os.path.exists(path):
            validate_existing(path, args.gauge, args.seed, condition)
            print("validated existing", path, flush=True)
        else:
            todo.append(condition)
    if not todo:
        return

    data_path = os.path.abspath(os.path.join(
        args.data_dir, GAUGE_FILES[args.gauge],
    ))
    raw = load_gauge(data_path)
    ntr, nva, nte = splits(len(raw))
    data, _, _ = normalize(raw, ntr)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_started = time.time()
    cls = BACKBONES["mlp"]
    m_endo = train_model(cls, data, ntr, device, args.seed, 1.0)
    m_drop = train_model(cls, data, ntr, device, args.seed, 0.3)
    training_seconds = time.time() - train_started

    for condition in todo:
        mode, strength = CONDITIONS[condition]
        eval_started = time.time()
        metrics, arrays = evaluate_with_trace(
            (m_endo, m_drop), data, nva, nte, device,
            mode, strength, args.seed,
        )
        missing = REQUIRED_METHODS - metrics.keys()
        if missing:
            raise RuntimeError(f"mechanism outputs missing: {sorted(missing)}")
        npz_path = trace_path(args.out, args.gauge, args.seed, condition)
        npz_tmp = npz_path + f".tmp.{os.getpid()}"
        with open(npz_tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(npz_tmp, npz_path)
        rec = {
            "protocol": PROTOCOL,
            "gauge": args.gauge,
            "backbone": "mlp",
            "seed": args.seed,
            "condition": condition,
            "metrics": metrics,
            "trace": {
                "file": os.path.basename(npz_path),
                "sha256": sha256(npz_path),
                "origins": int(len(arrays["origin"])),
                "channels": int(arrays["keep"].shape[1]),
                "channel_keep_rate": arrays["keep"].mean(axis=0).tolist(),
                "ogd_gate_mean": float(arrays["ogd_gate"].mean()),
                "ogd_gate_final": float(arrays["ogd_gate"][-1]),
                "onrel_gate_mean": float(arrays["onrel_gate"].mean()),
                "onrel_gate_final": float(arrays["onrel_gate"][-1]),
            },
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
                "data_file": os.path.basename(data_path),
                "data_sha256": sha256(data_path),
                "rows": int(raw.shape[0]),
                "hostname": socket.gethostname(),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda": bool(torch.cuda.is_available()),
                "device": str(device),
                "training_seconds": training_seconds,
                "evaluation_seconds": time.time() - eval_started,
            },
        }
        path = output_path(args.out, args.gauge, args.seed, condition)
        tmp_path = path + f".tmp.{os.getpid()}"
        with open(tmp_path, "w") as f:
            json.dump(rec, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp_path, path)
        print("saved", path, flush=True)
        print(condition, {
            k: round(metrics[k], 8) for k in sorted(REQUIRED_METHODS)
        }, flush=True)


if __name__ == "__main__":
    main()
