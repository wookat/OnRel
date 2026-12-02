"""Continuous reliability repair on the four hydrology gauges.

The experiment converts the observed conditional value of hard channel masks
into an online repair-strength problem.  All methods use matured feedback
only.  The scalar OGD trajectory is shared by raw, hard-repaired, and
soft-repaired candidates so their difference isolates input repair.

For channel j, let E_j be its matured leave-one-in MSE and E_0 the matured
endogenous MSE.  With the existing tolerance tau=1.05, define

    q_j = E_j / (tau E_0)
    a_j(sqrt)   = min(1, q_j^(-1/2))
    a_j(linear) = min(1, q_j^(-1))

The observed future covariate is multiplied by a_j.  Thus reliable channels
are unchanged, while unreliable channels are continuously shrunk toward the
zero/missing representation used during ExoDrop training.  The square-root
version is the primary principled candidate because MSE is a squared-error
quantity; the linear version is retained as an exponent sensitivity check.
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
from run_mech_hydro_10seed import CONDITIONS, GAUGE_FILES
from run_scalars_hydro import load_gauge


PROTOCOL = "hydro-soft-repair-explore-v1"
TAU = 1.05
GAUGE_PATHS = {
    "hydro": os.path.join(_HERE, "..", "seedext_job", "hydro.csv"),
    "hydro11532500": os.path.join(_HERE, "hydro_11532500.csv"),
    "hydro12134500": os.path.join(_HERE, "hydro_12134500.csv"),
    "hydro14301000": os.path.join(_HERE, "hydro_14301000.csv"),
}
METHODS = {
    "endo",
    "exodrop",
    "ogd",
    "ogd_hard",
    "ogd_soft_sqrt",
    "ogd_soft_linear",
    "onrel_hard",
    "onrel_soft_sqrt",
    "onrel_soft_linear",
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
        rec.get("protocol"),
        rec.get("gauge"),
        rec.get("backbone"),
        rec.get("seed"),
        rec.get("condition"),
    )
    expected = (PROTOCOL, gauge, "mlp", seed, condition)
    trace = rec.get("trace", {})
    trace_file = os.path.join(os.path.dirname(path), trace.get("file", ""))
    if (
        identity != expected
        or not METHODS.issubset(rec.get("metrics", {}))
        or not os.path.exists(trace_file)
        or sha256(trace_file) != trace.get("sha256")
    ):
        raise RuntimeError(f"refusing to overwrite incompatible result: {path}")


def repair_weights(channel_error, endogenous_error):
    """Return hard, inverse-RMSE, and inverse-MSE channel reliabilities."""
    ratio = np.maximum(
        channel_error / (TAU * endogenous_error + 1e-12),
        1e-12,
    )
    hard = (ratio <= 1.0).astype(np.float64)
    soft_sqrt = np.minimum(1.0, ratio ** -0.5)
    soft_linear = np.minimum(1.0, ratio ** -1.0)
    return hard, soft_sqrt, soft_linear


def evaluate(models, data, nva, nte, device, mode, strength, seed):
    m_endo, m_drop = models
    n_cov = data.shape[1] - 1
    origins = make_windows(len(data), SEQ, PRED, nva, nte)
    rng = np.random.RandomState(1000 + seed)

    ema_e = MaturedEMA()
    ema_c = MaturedEMA()
    ema_pc = MaturedEMA(dims=n_cov)
    g_ogd = 0.5
    n_updates = 0
    pending = []

    keys = sorted(METHODS)
    losses = {key: [] for key in keys}
    hard_trace = []
    sqrt_trace = []
    linear_trace = []
    ogd_gate_trace = []
    onrel_gate_trace = []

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
                direction = pd0 - pe0
                grad = float(2.0 * np.mean(
                    (
                        (1.0 - g_ogd) * pe0
                        + g_ogd * pd0
                        - y0
                    )
                    * direction
                ))
                g_ogd = float(np.clip(
                    g_ogd - (0.5 / np.sqrt(n_updates)) * grad,
                    0.0,
                    1.0,
                ))

            xt_np = data[s - SEQ:s, -1]
            y = data[s:s + PRED, -1]
            cf_obs = corrupt(
                data[s:s + PRED, :-1],
                mode,
                strength,
                rng,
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
                    xt,
                    torch.from_numpy(cfj).unsqueeze(0).to(device),
                )[0].cpu().numpy())

            e_e = ema_e.value()[0]
            e_c = ema_c.value()[0]
            g_onrel = e_e / (e_e + e_c + 1e-12)
            hard, soft_sqrt, soft_linear = repair_weights(
                ema_pc.value(),
                e_e,
            )

            repaired_predictions = {}
            for name, weights in (
                ("hard", hard),
                ("soft_sqrt", soft_sqrt),
                ("soft_linear", soft_linear),
            ):
                cf_repaired = (
                    cf_obs * weights[None, :].astype(np.float32)
                )
                repaired_predictions[name] = m_drop(
                    xt,
                    torch.from_numpy(cf_repaired).unsqueeze(0).to(device),
                )[0].cpu().numpy()

            preds = {
                "endo": pe,
                "exodrop": pdp,
                "ogd": (1.0 - g_ogd) * pe + g_ogd * pdp,
            }
            for name, repaired in repaired_predictions.items():
                preds[f"ogd_{name}"] = (
                    (1.0 - g_ogd) * pe + g_ogd * repaired
                )
                preds[f"onrel_{name}"] = (
                    (1.0 - g_onrel) * pe + g_onrel * repaired
                )

            for key in keys:
                losses[key].append(float(((preds[key] - y) ** 2).mean()))

            hard_trace.append(hard)
            sqrt_trace.append(soft_sqrt)
            linear_trace.append(soft_linear)
            ogd_gate_trace.append(g_ogd)
            onrel_gate_trace.append(g_onrel)
            pending.append((s + PRED, s, pe, pdp, pj))

    arrays = {
        "origin": np.asarray(origins, dtype=np.int32),
        "hard_weight": np.asarray(hard_trace, dtype=np.float64),
        "soft_sqrt_weight": np.asarray(sqrt_trace, dtype=np.float64),
        "soft_linear_weight": np.asarray(linear_trace, dtype=np.float64),
        "ogd_gate": np.asarray(ogd_gate_trace, dtype=np.float64),
        "onrel_gate": np.asarray(onrel_gate_trace, dtype=np.float64),
    }
    for key in keys:
        arrays[f"loss_{key}"] = np.asarray(losses[key], dtype=np.float64)
    metrics = {
        key: float(arrays[f"loss_{key}"].mean())
        for key in keys
    }
    return metrics, arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gauge", required=True, choices=sorted(GAUGE_FILES))
    ap.add_argument("--seed", required=True, type=int, choices=range(40))
    ap.add_argument(
        "--conditions",
        nargs="+",
        required=True,
        choices=sorted(CONDITIONS),
    )
    ap.add_argument("--out", default="results_soft_repair_explore_v1")
    ap.add_argument(
        "--data-dir",
        default=None,
        help="optional flat directory containing the GAUGE_FILES filenames",
    )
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

    if args.data_dir is None:
        data_path = os.path.abspath(GAUGE_PATHS[args.gauge])
    else:
        data_path = os.path.abspath(os.path.join(
            args.data_dir,
            GAUGE_FILES[args.gauge],
        ))
    raw_data = load_gauge(data_path)
    ntr, nva, nte = splits(len(raw_data))
    data, _, _ = normalize(raw_data, ntr)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    training_started = time.time()
    cls = BACKBONES["mlp"]
    models = (
        train_model(cls, data, ntr, device, args.seed, 1.0),
        train_model(cls, data, ntr, device, args.seed, 0.3),
    )
    training_seconds = time.time() - training_started

    for condition in todo:
        mode, strength = CONDITIONS[condition]
        evaluation_started = time.time()
        metrics, arrays = evaluate(
            models,
            data,
            nva,
            nte,
            device,
            mode,
            strength,
            args.seed,
        )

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
                "channels": int(arrays["hard_weight"].shape[1]),
                "hard_weight_mean": (
                    arrays["hard_weight"].mean(axis=0).tolist()
                ),
                "soft_sqrt_weight_mean": (
                    arrays["soft_sqrt_weight"].mean(axis=0).tolist()
                ),
                "soft_linear_weight_mean": (
                    arrays["soft_linear_weight"].mean(axis=0).tolist()
                ),
                "ogd_gate_mean": float(arrays["ogd_gate"].mean()),
                "ogd_gate_final": float(arrays["ogd_gate"][-1]),
                "onrel_gate_mean": float(arrays["onrel_gate"].mean()),
                "onrel_gate_final": float(arrays["onrel_gate"][-1]),
            },
            "metadata": {
                "sequence_length": SEQ,
                "prediction_length": PRED,
                "training_epochs": 8,
                "exogenous_dropout": 0.3,
                "feedback_delay": PRED,
                "ema_beta": 0.98,
                "repair_tolerance": TAU,
                "soft_sqrt_exponent": -0.5,
                "soft_linear_exponent": -1.0,
                "ogd_step": "0.5/sqrt(n)",
                "data_file": os.path.basename(data_path),
                "data_sha256": sha256(data_path),
                "hostname": socket.gethostname(),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda": bool(torch.cuda.is_available()),
                "device": str(device),
                "training_seconds": training_seconds,
                "evaluation_seconds": time.time() - evaluation_started,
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
            key: round(metrics[key], 8)
            for key in sorted(metrics)
        }, flush=True)


if __name__ == "__main__":
    main()
