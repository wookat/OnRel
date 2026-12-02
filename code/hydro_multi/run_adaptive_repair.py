"""Exploratory adaptive-repair methods on the four hydrology gauges.

The base pair is deliberately fixed:
  raw      = projected-OGD fusion of the endogenous and observed-covariate
             predictions;
  repaired = the same projected-OGD scalar weight applied after the existing
             dropout-compatible channel masks.

Only the decision between these two candidates changes. All updates use
matured targets only. This file is exploratory and does not alter the paper's
frozen 10-seed mechanism result.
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


PROTOCOL = "hydro-adaptive-repair-explore-v1"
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
    "ogd_m",
    "r1",
    "ar_ctx",
    "ar_guard",
    "ar_project",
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
    expected = (PROTOCOL, gauge, "mlp", seed, condition)
    actual = (
        rec.get("protocol"),
        rec.get("gauge"),
        rec.get("backbone"),
        rec.get("seed"),
        rec.get("condition"),
    )
    trace = rec.get("trace", {})
    trace_file = os.path.join(os.path.dirname(path), trace.get("file", ""))
    if (
        actual != expected
        or not METHODS.issubset(rec.get("metrics", {}))
        or not os.path.exists(trace_file)
        or sha256(trace_file) != trace.get("sha256")
    ):
        raise RuntimeError(f"refusing to overwrite incompatible result: {path}")


def mask_pattern(keep):
    return tuple(int(value) for value in keep)


def closest_segment_point(raw, repaired, anchor):
    """Closest point to anchor on the segment [raw, repaired]."""
    direction = repaired - raw
    denom = float(np.dot(direction, direction))
    if denom <= 1e-20:
        return raw.copy(), 0.0
    weight = float(np.clip(
        -np.dot(raw - anchor, direction) / denom,
        0.0,
        1.0,
    ))
    return raw + weight * direction, weight


def evaluate(
    models,
    data,
    nva,
    nte,
    device,
    mode,
    strength,
    seed,
    ctx_margin,
    ctx_min_evidence,
):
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

    ctx_raw = {}
    ctx_repaired = {}
    ctx_count = {}

    keys = sorted(METHODS)
    losses = {key: [] for key in keys}
    keep_trace = []
    ogd_gate_trace = []
    onrel_gate_trace = []
    ctx_repair_trace = []
    guard_repair_trace = []
    project_weight_trace = []
    raw_radius_trace = []
    repaired_radius_trace = []

    with torch.no_grad():
        for s in origins:
            while pending and pending[0][0] <= s:
                (
                    _,
                    s0,
                    pe0,
                    pd0,
                    pj0,
                    raw0,
                    repaired0,
                    pattern0,
                ) = pending.pop(0)
                y0 = data[s0:s0 + PRED, -1]

                ee = float(((pe0 - y0) ** 2).mean())
                ec = float(((pd0 - y0) ** 2).mean())
                ema_e.update(ee)
                ema_c.update(ec)
                ema_pc.update(np.asarray([
                    float(((pj0[j] - y0) ** 2).mean())
                    for j in range(n_cov)
                ]))

                raw_loss = float(((raw0 - y0) ** 2).mean())
                repaired_loss = float(((repaired0 - y0) ** 2).mean())
                ctx_raw[pattern0] = ctx_raw.get(pattern0, 0.0) + raw_loss
                ctx_repaired[pattern0] = (
                    ctx_repaired.get(pattern0, 0.0) + repaired_loss
                )
                ctx_count[pattern0] = ctx_count.get(pattern0, 0) + 1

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
            keep = ema_pc.value() <= e_e * 1.05
            pattern = mask_pattern(keep)
            cf_masked = cf_obs * keep[None, :].astype(np.float32)
            p_keep = m_drop(
                xt,
                torch.from_numpy(cf_masked).unsqueeze(0).to(device),
            )[0].cpu().numpy()

            raw = (1.0 - g_ogd) * pe + g_ogd * pdp
            repaired = (1.0 - g_ogd) * pe + g_ogd * p_keep

            enough = ctx_count.get(pattern, 0) >= ctx_min_evidence
            evidence = (
                ctx_repaired.get(pattern, np.inf)
                <= ctx_margin * ctx_raw.get(pattern, 0.0)
            )
            use_ctx_repair = bool(enough and evidence)
            ar_ctx = repaired if use_ctx_repair else raw

            raw_radius = float(np.linalg.norm(raw - pe))
            repaired_radius = float(np.linalg.norm(repaired - pe))
            use_guard_repair = repaired_radius <= raw_radius
            ar_guard = repaired if use_guard_repair else raw
            ar_project, project_weight = closest_segment_point(
                raw,
                repaired,
                pe,
            )

            preds = {
                "endo": pe,
                "exodrop": pdp,
                "ogd": raw,
                "ogd_m": repaired,
                "r1": (1.0 - g_onrel) * pe + g_onrel * p_keep,
                "ar_ctx": ar_ctx,
                "ar_guard": ar_guard,
                "ar_project": ar_project,
            }
            for key in keys:
                losses[key].append(float(((preds[key] - y) ** 2).mean()))

            keep_trace.append(keep)
            ogd_gate_trace.append(g_ogd)
            onrel_gate_trace.append(g_onrel)
            ctx_repair_trace.append(use_ctx_repair)
            guard_repair_trace.append(use_guard_repair)
            project_weight_trace.append(project_weight)
            raw_radius_trace.append(raw_radius)
            repaired_radius_trace.append(repaired_radius)
            pending.append((
                s + PRED,
                s,
                pe,
                pdp,
                pj,
                raw,
                repaired,
                pattern,
            ))

    arrays = {
        "origin": np.asarray(origins, dtype=np.int32),
        "keep": np.asarray(keep_trace, dtype=np.uint8),
        "ogd_gate": np.asarray(ogd_gate_trace, dtype=np.float64),
        "onrel_gate": np.asarray(onrel_gate_trace, dtype=np.float64),
        "ctx_repair": np.asarray(ctx_repair_trace, dtype=np.uint8),
        "guard_repair": np.asarray(guard_repair_trace, dtype=np.uint8),
        "project_weight": np.asarray(project_weight_trace, dtype=np.float64),
        "raw_radius": np.asarray(raw_radius_trace, dtype=np.float64),
        "repaired_radius": np.asarray(
            repaired_radius_trace,
            dtype=np.float64,
        ),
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
    ap.add_argument("--seed", required=True, type=int, choices=range(20))
    ap.add_argument(
        "--conditions",
        nargs="+",
        required=True,
        choices=sorted(CONDITIONS),
    )
    ap.add_argument("--out", default="results_adaptive_repair_explore_v1")
    ap.add_argument(
        "--data-dir",
        default=None,
        help="optional flat directory containing the GAUGE_FILES filenames",
    )
    ap.add_argument("--ctx-margin", type=float, default=0.98)
    ap.add_argument("--ctx-min-evidence", type=int, default=168)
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
            args.ctx_margin,
            args.ctx_min_evidence,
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
                "channels": int(arrays["keep"].shape[1]),
                "ctx_repair_rate": float(arrays["ctx_repair"].mean()),
                "guard_repair_rate": float(
                    arrays["guard_repair"].mean()
                ),
                "project_weight_mean": float(
                    arrays["project_weight"].mean()
                ),
            },
            "metadata": {
                "sequence_length": SEQ,
                "prediction_length": PRED,
                "training_epochs": 8,
                "exogenous_dropout": 0.3,
                "feedback_delay": PRED,
                "mask_threshold_vs_endo": 1.05,
                "ogd_step": "0.5/sqrt(n)",
                "ctx_margin": args.ctx_margin,
                "ctx_min_evidence": args.ctx_min_evidence,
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
