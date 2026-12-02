"""Frozen continuous-repair compatibility runner for the EPF main grid.

The primary method is precision-weighted soft repair:

    a_j(t) = min(1, 1.05 * E_0(t) / E_j(t))

where E_0 is the matured endogenous MSE and E_j is the matured leave-one-in
MSE for covariate j.  All statistics use full-horizon matured feedback only.
Raw, hard-repaired, and soft-repaired predictions share the exact same
projected-OGD scalar trajectory, isolating the input-repair operation.

Each output contains exactly one corruption condition.  Compatible existing
files are validated and skipped; incompatible files are never overwritten.
"""

import argparse
import csv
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

from data import CORRUPTIONS, MARKETS, corrupt, make_windows, normalize, splits
from methods import MaturedEMA
from models import BACKBONES
from run import PRED, SEQ, train_model


PROTOCOL = "epf-soft-repair-compat-v2"
TAU = 1.05
CONDITIONS = {
    f"{mode}_{strength}": (mode, strength)
    for mode, strength in CORRUPTIONS
}
METHODS = {
    "endo",
    "exodrop",
    "ogd",
    "ogd_hard",
    "ogd_soft",
    "ogd_soft_sqrt",
    "onrel_hard",
    "onrel_soft",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_market_path(path):
    rows = []
    with open(path) as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            rows.append([float(value) for value in row[1:]])
    array = np.asarray(rows, dtype=np.float32)
    return np.concatenate([array[:, 1:], array[:, :1]], axis=1)


def output_path(root, market, backbone, seed, condition):
    return os.path.join(
        root,
        f"{market}_{backbone}_s{seed}_{condition}.json",
    )


def trace_path(root, market, backbone, seed, condition):
    return os.path.join(
        root,
        f"{market}_{backbone}_s{seed}_{condition}.npz",
    )


def validate_existing(path, market, backbone, seed, condition):
    with open(path) as f:
        record = json.load(f)
    identity = (
        record.get("protocol"),
        record.get("market"),
        record.get("backbone"),
        record.get("seed"),
        record.get("condition"),
    )
    expected = (PROTOCOL, market, backbone, seed, condition)
    trace = record.get("trace", {})
    trace_file = os.path.join(os.path.dirname(path), trace.get("file", ""))
    if (
        identity != expected
        or not METHODS.issubset(record.get("metrics", {}))
        or not os.path.exists(trace_file)
        or sha256(trace_file) != trace.get("sha256")
    ):
        raise RuntimeError(f"refusing to overwrite incompatible result: {path}")


def repair_weights(channel_error, endogenous_error):
    ratio = np.maximum(
        channel_error / (TAU * endogenous_error + 1e-12),
        1e-12,
    )
    hard = (ratio <= 1.0).astype(np.float64)
    soft = np.minimum(1.0, ratio ** -1.0)
    soft_sqrt = np.minimum(1.0, ratio ** -0.5)
    return hard, soft, soft_sqrt


def evaluate_conditions(
    models,
    data,
    nva,
    nte,
    device,
    condition_names,
    seed,
):
    m_endo, m_drop = models
    n_cov = data.shape[1] - 1
    origins = make_windows(len(data), SEQ, PRED, nva, nte)
    keys = sorted(METHODS)
    states = {}
    for condition in condition_names:
        states[condition] = {
            "rng": np.random.RandomState(1000 + seed),
            "ema_e": MaturedEMA(),
            "ema_c": MaturedEMA(),
            "ema_pc": MaturedEMA(dims=n_cov),
            "g_ogd": 0.5,
            "n_updates": 0,
            "pending": [],
            "losses": {key: [] for key in keys},
            "hard_trace": [],
            "soft_trace": [],
            "soft_sqrt_trace": [],
            "ogd_gate_trace": [],
            "onrel_gate_trace": [],
        }

    with torch.no_grad():
        for s in origins:
            for condition in condition_names:
                state = states[condition]
                pending = state["pending"]
                while pending and pending[0][0] <= s:
                    _, s0, pe0, pd0, pj0 = pending.pop(0)
                    y0 = data[s0:s0 + PRED, -1]
                    ee = float(((pe0 - y0) ** 2).mean())
                    ec = float(((pd0 - y0) ** 2).mean())
                    state["ema_e"].update(ee)
                    state["ema_c"].update(ec)
                    state["ema_pc"].update(np.asarray([
                        float(((pj0[j] - y0) ** 2).mean())
                        for j in range(n_cov)
                    ]))

                    state["n_updates"] += 1
                    direction = pd0 - pe0
                    g_ogd = state["g_ogd"]
                    grad = float(2.0 * np.mean(
                        (
                            (1.0 - g_ogd) * pe0
                            + g_ogd * pd0
                            - y0
                        )
                        * direction
                    ))
                    state["g_ogd"] = float(np.clip(
                        g_ogd
                        - (0.5 / np.sqrt(state["n_updates"])) * grad,
                        0.0,
                        1.0,
                    ))

            xt_np = data[s - SEQ:s, -1]
            y = data[s:s + PRED, -1]
            xt = torch.from_numpy(xt_np).unsqueeze(0).to(device)
            zero_covariates = torch.zeros(
                (1, PRED, n_cov),
                dtype=xt.dtype,
                device=device,
            )
            pe = m_endo(xt, zero_covariates)[0].cpu().numpy()

            observed = []
            for condition in condition_names:
                mode, strength = CONDITIONS[condition]
                observed.append(corrupt(
                    data[s:s + PRED, :-1],
                    mode,
                    strength,
                    states[condition]["rng"],
                ))
            observed_array = np.stack(observed).astype(np.float32)
            pdp_predictions = []
            probe_predictions = []
            for condition_index in range(len(condition_names)):
                condition_observed = observed_array[condition_index]
                condition_tensor = torch.from_numpy(
                    condition_observed
                ).unsqueeze(0).to(device)
                pdp_predictions.append(
                    m_drop(xt, condition_tensor)[0].cpu().numpy()
                )

                condition_probes = []
                for j in range(n_cov):
                    probe_covariates = np.zeros_like(
                        condition_observed
                    )
                    probe_covariates[:, j] = condition_observed[:, j]
                    probe_tensor = torch.from_numpy(
                        probe_covariates
                    ).unsqueeze(0).to(device)
                    condition_probes.append(
                        m_drop(xt, probe_tensor)[0].cpu().numpy()
                    )
                probe_predictions.append(condition_probes)
            pdp_array = np.asarray(pdp_predictions)
            probe_predictions = np.asarray(probe_predictions)

            n_conditions = len(condition_names)

            weights = []
            for condition in condition_names:
                state = states[condition]
                e_e = state["ema_e"].value()[0]
                hard, soft, soft_sqrt = repair_weights(
                    state["ema_pc"].value(),
                    e_e,
                )
                weights.append((hard, soft, soft_sqrt))

            # Preserve the legacy OnRel-S numerical path exactly: its hard
            # repair was evaluated one condition at a time.  Batched GEMMs
            # can differ by a few ulps and can otherwise trip the frozen
            # 1e-7 reproduction gate even when the mask is unchanged.
            hard_predictions = []
            for condition_index, condition_weights in enumerate(weights):
                hard = condition_weights[0]
                hard_covariates = (
                    observed_array[condition_index]
                    * hard[None, :].astype(np.float32)
                )
                hard_tensor = torch.from_numpy(
                    hard_covariates
                ).unsqueeze(0).to(device)
                hard_predictions.append(
                    m_drop(xt, hard_tensor)[0].cpu().numpy()
                )

            repaired_covariates = []
            for condition_index, condition_weights in enumerate(weights):
                cf_obs = observed_array[condition_index]
                for channel_weights in condition_weights[1:]:
                    repaired_covariates.append(
                        cf_obs
                        * channel_weights[None, :].astype(np.float32)
                    )
            repaired_array = np.stack(repaired_covariates)
            repaired_tensor = torch.from_numpy(repaired_array).to(device)
            repaired_xt = xt.expand(len(repaired_array), -1)
            repaired_predictions = m_drop(
                repaired_xt,
                repaired_tensor,
            ).cpu().numpy().reshape(n_conditions, 2, PRED)

            for condition_index, condition in enumerate(condition_names):
                state = states[condition]
                pdp = pdp_array[condition_index]
                p_hard = hard_predictions[condition_index]
                p_soft, p_soft_sqrt = repaired_predictions[condition_index]
                hard, soft, soft_sqrt = weights[condition_index]
                e_e = state["ema_e"].value()[0]
                e_c = state["ema_c"].value()[0]
                g_onrel = e_e / (e_e + e_c + 1e-12)
                g_ogd = state["g_ogd"]

                predictions = {
                    "endo": pe,
                    "exodrop": pdp,
                    "ogd": (1.0 - g_ogd) * pe + g_ogd * pdp,
                    "ogd_hard": (
                        (1.0 - g_ogd) * pe + g_ogd * p_hard
                    ),
                    "ogd_soft": (
                        (1.0 - g_ogd) * pe + g_ogd * p_soft
                    ),
                    "ogd_soft_sqrt": (
                        (1.0 - g_ogd) * pe + g_ogd * p_soft_sqrt
                    ),
                    "onrel_hard": (
                        (1.0 - g_onrel) * pe + g_onrel * p_hard
                    ),
                    "onrel_soft": (
                        (1.0 - g_onrel) * pe + g_onrel * p_soft
                    ),
                }
                for key in keys:
                    state["losses"][key].append(float(
                        ((predictions[key] - y) ** 2).mean()
                    ))

                state["hard_trace"].append(hard)
                state["soft_trace"].append(soft)
                state["soft_sqrt_trace"].append(soft_sqrt)
                state["ogd_gate_trace"].append(g_ogd)
                state["onrel_gate_trace"].append(g_onrel)
                state["pending"].append((
                    s + PRED,
                    s,
                    pe,
                    pdp,
                    probe_predictions[condition_index],
                ))

    results = {}
    for condition in condition_names:
        state = states[condition]
        arrays = {
            "origin": np.asarray(origins, dtype=np.int32),
            "hard_weight": np.asarray(
                state["hard_trace"],
                dtype=np.float64,
            ),
            "soft_weight": np.asarray(
                state["soft_trace"],
                dtype=np.float64,
            ),
            "soft_sqrt_weight": np.asarray(
                state["soft_sqrt_trace"],
                dtype=np.float64,
            ),
            "ogd_gate": np.asarray(
                state["ogd_gate_trace"],
                dtype=np.float64,
            ),
            "onrel_gate": np.asarray(
                state["onrel_gate_trace"],
                dtype=np.float64,
            ),
        }
        for key in keys:
            arrays[f"loss_{key}"] = np.asarray(
                state["losses"][key],
                dtype=np.float64,
            )
        metrics = {
            key: float(arrays[f"loss_{key}"].mean())
            for key in keys
        }
        results[condition] = (metrics, arrays)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--market", required=True, choices=MARKETS)
    parser.add_argument(
        "--backbone",
        required=True,
        choices=sorted(BACKBONES),
    )
    parser.add_argument("--seed", required=True, type=int, choices=range(20))
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=list(CONDITIONS),
        choices=sorted(CONDITIONS),
    )
    parser.add_argument(
        "--out",
        default="results_soft_repair_epf_compat_v1",
    )
    parser.add_argument(
        "--data-dir",
        default=os.path.expanduser("~/epf"),
    )
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    todo = []
    for condition in args.conditions:
        path = output_path(
            args.out,
            args.market,
            args.backbone,
            args.seed,
            condition,
        )
        if os.path.exists(path):
            validate_existing(
                path,
                args.market,
                args.backbone,
                args.seed,
                condition,
            )
            print("validated existing", path, flush=True)
        else:
            todo.append(condition)
    if not todo:
        return

    data_path = os.path.abspath(os.path.join(
        args.data_dir,
        f"{args.market}.csv",
    ))
    raw_data = load_market_path(data_path)
    ntr, nva, nte = splits(len(raw_data))
    data, _, _ = normalize(raw_data, ntr)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    training_started = time.time()
    model_class = BACKBONES[args.backbone]
    models = (
        train_model(model_class, data, ntr, device, args.seed, 1.0),
        train_model(model_class, data, ntr, device, args.seed, 0.3),
    )
    training_seconds = time.time() - training_started

    evaluation_started = time.time()
    evaluated = evaluate_conditions(
        models,
        data,
        nva,
        nte,
        device,
        todo,
        args.seed,
    )

    for condition in todo:
        metrics, arrays = evaluated[condition]
        npz_path = trace_path(
            args.out,
            args.market,
            args.backbone,
            args.seed,
            condition,
        )
        npz_tmp = npz_path + f".tmp.{os.getpid()}"
        with open(npz_tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(npz_tmp, npz_path)

        record = {
            "protocol": PROTOCOL,
            "market": args.market,
            "backbone": args.backbone,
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
                "soft_weight_mean": (
                    arrays["soft_weight"].mean(axis=0).tolist()
                ),
                "soft_sqrt_weight_mean": (
                    arrays["soft_sqrt_weight"].mean(axis=0).tolist()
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
                "primary_repair_exponent": -1.0,
                "ogd_step": "0.5/sqrt(n)",
                "data_file": os.path.basename(data_path),
                "data_sha256": sha256(data_path),
                "rows": int(raw_data.shape[0]),
                "hostname": socket.gethostname(),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda": bool(torch.cuda.is_available()),
                "device": str(device),
                "training_seconds": training_seconds,
                "joint_evaluation_seconds": (
                    time.time() - evaluation_started
                ),
                "joint_conditions": list(todo),
            },
        }
        path = output_path(
            args.out,
            args.market,
            args.backbone,
            args.seed,
            condition,
        )
        tmp_path = path + f".tmp.{os.getpid()}"
        with open(tmp_path, "w") as f:
            json.dump(record, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp_path, path)
        print("saved", path, flush=True)
        print(condition, {
            key: round(metrics[key], 8)
            for key in sorted(metrics)
        }, flush=True)


if __name__ == "__main__":
    main()
