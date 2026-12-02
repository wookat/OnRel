"""Rolling-window / cold-start / short-burst safety evaluation (reviewer-required).

Records PER-ORIGIN matured-protocol losses of endo, exodrop, OnRel-S (r1) and
OnRel-B (r5) under corruption schedules that stress the feedback-delay exposure:
  cold   : corruption ON from the very first test origin (gate has zero feedback)
  burst12/24/48 : a single contiguous corruption burst of 12/24/48h starting after
                  a 2000-origin clean warm-up (shorter than / equal to the H+d delay)
  hitrust       : a 48h burst triggered at the first post-warm-up origin where the
                  stream gate g reaches the 90th percentile of its warm-up values
                  (corruption strikes when the gate's trust is locally maximal)
Modes: noise_1.0 and stale_1.0 (the two most harmful families on the main grid).
Per-config npz -> results_rollsafe/{market}_{backbone}_s{seed}_{sched}_{mode}.npz
with loss arrays + schedule metadata; rolling ratios are computed in aggregation.
"""
import argparse, os
import numpy as np, torch
from data import load_market, splits, normalize, corrupt, make_windows, MARKETS
from models import BACKBONES
from run import train_model, SEQ, PRED
from methods import MaturedEMA, drift_features
from run2 import RidgeHead

WARMUP = 2000
SCHEDULES = ["cold", "burst12", "burst24", "burst48", "hitrust"]
MODES = [("noise", 1.0), ("stale", 1.0)]


def evaluate_sched(models, data, nva, nte, dev, mode, strength, sched, seed):
    m_endo, m_cov, m_drop = models
    n_cov = data.shape[1] - 1
    te = make_windows(len(data), SEQ, PRED, nva, nte)
    rng = np.random.RandomState(1000 + seed)
    ema_e, ema_c = MaturedEMA(), MaturedEMA()
    ema_eh, ema_ch = MaturedEMA(dims=PRED), MaturedEMA(dims=PRED)
    ema_pc = MaturedEMA(dims=n_cov)
    ridge = RidgeHead(3 * n_cov)
    cov_mu = np.zeros(n_cov, dtype=np.float32); cov_sd = np.ones(n_cov, dtype=np.float32)
    pending = []
    keys = ["endo", "exodrop", "r1", "r5"]
    errs = {k: [] for k in keys}
    gates = []
    burst_start = -1
    dur = {"burst12": 12, "burst24": 24, "burst48": 48, "hitrust": 48}.get(sched, 0)
    g_thresh = None
    with torch.no_grad():
        for i, s in enumerate(te):
            while pending and pending[0][0] <= s:
                _, s0, pe0, pd0, x0, pj0 = pending.pop(0)
                y0 = data[s0:s0 + PRED, -1]
                re0 = (pe0 - y0) ** 2; rc0 = (pd0 - y0) ** 2
                ee, ec = float(re0.mean()), float(rc0.mean())
                ema_e.update(ee); ema_c.update(ec)
                ema_eh.update(re0); ema_ch.update(rc0)
                ema_pc.update(np.array([float(((pj0[j] - y0) ** 2).mean()) for j in range(n_cov)]))
                ridge.update(x0, np.clip(ec - ee, -2, 2))
            e_e, e_c = ema_e.value()[0], ema_c.value()[0]
            g = e_e / (e_e + e_c + 1e-12)
            if sched == "cold":
                on = True
            elif sched == "hitrust":
                if g_thresh is None and i >= WARMUP:
                    g_thresh = float(np.percentile(np.asarray(gates[:WARMUP]), 90))
                if burst_start < 0 and g_thresh is not None and g >= g_thresh:
                    burst_start = i
                on = burst_start >= 0 and burst_start <= i < burst_start + dur
            else:
                if burst_start < 0 and i >= WARMUP:
                    burst_start = i
                on = burst_start >= 0 and burst_start <= i < burst_start + dur
            xt_np = data[s - SEQ:s, -1]; y = data[s:s + PRED, -1]
            cf_clean = data[s:s + PRED, :-1]
            cf_obs = corrupt(cf_clean, mode, strength, rng) if on else cf_clean.copy()
            xt = torch.from_numpy(xt_np).unsqueeze(0).to(dev)
            cft = torch.from_numpy(cf_obs).unsqueeze(0).to(dev)
            pe = m_endo(xt, torch.zeros_like(cft))[0].cpu().numpy()
            pdp = m_drop(xt, cft)[0].cpu().numpy()
            pj = []
            for j in range(n_cov):
                cfj = np.zeros_like(cf_obs); cfj[:, j] = cf_obs[:, j]
                pj.append(m_drop(xt, torch.from_numpy(cfj).unsqueeze(0).to(dev))[0].cpu().numpy())
            gh = ema_eh.value() / (ema_eh.value() + ema_ch.value() + 1e-12)
            keep = ema_pc.value() <= e_e * 1.05
            cf_m = cf_obs * keep[None, :].astype(np.float32)
            p_keep = m_drop(xt, torch.from_numpy(cf_m).unsqueeze(0).to(dev))[0].cpu().numpy()
            feats = drift_features(cf_obs, cov_mu, cov_sd, data[s - 1, :-1]).flatten()
            gi, xg = ridge.gate(feats)
            p_r1 = (1 - g) * pe + g * p_keep
            ghi = gh if gi is None else np.clip(gh * (2 * gi), 0, 1)
            p_r5 = (1 - ghi) * pe + ghi * p_keep
            for k, p in {"endo": pe, "exodrop": pdp, "r1": p_r1, "r5": p_r5}.items():
                errs[k].append(float(((p - y) ** 2).mean()))
            gates.append(g)
            pending.append((s + PRED, s, pe, pdp, xg, pj))
    return {k: np.asarray(v, dtype=np.float32) for k, v in errs.items()}, \
        np.asarray(gates, dtype=np.float32), burst_start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="*", default=MARKETS)
    ap.add_argument("--backbone", default="mlp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results_rollsafe")
    ap.add_argument("--scheds", nargs="+", default=SCHEDULES)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    cls = BACKBONES[args.backbone]
    for mk in (args.markets or MARKETS):
        raw = load_market(mk)
        ntr, nva, nte = splits(len(raw))
        data, mu, sd = normalize(raw, ntr)
        for seed in args.seeds:
            models = None
            for sched in args.scheds:
                for mode, st in MODES:
                    fp = os.path.join(args.out, f"{mk}_{args.backbone}_s{seed}_{sched}_{mode}_{st}.npz")
                    if os.path.exists(fp):
                        print("skip", fp, flush=True); continue
                    if models is None:
                        models = (train_model(cls, data, ntr, dev, seed, 1.0),
                                  train_model(cls, data, ntr, dev, seed, 0.0),
                                  train_model(cls, data, ntr, dev, seed, 0.3))
                    errs, gates, bstart = evaluate_sched(models, data, nva, nte, dev, mode, st, sched, seed)
                    np.savez_compressed(fp, burst_start=bstart, gates=gates, **errs)
                    print("saved", fp, "burst_start", bstart,
                          {k: round(float(v.mean()), 4) for k, v in errs.items()}, flush=True)

if __name__ == "__main__":
    main()
