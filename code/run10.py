"""A-P0a + A-P0b: input-side drift-detector baselines + per-window loss logging.

Methods (identical streams, matured-feedback protocol where applicable):
  endo     : endogenous-only floor
  exodrop  : dropout-trained covariate model, corrupted covariates in
  r1       : per-covariate masking + global matured-EMA gate (our safety-first)
  ddmask   : INPUT-SIDE detector baseline -- per-channel drift statistics
             (|window z-mean|, window z-std, jump at origin) calibrated on the
             CLEAN validation stream (99.5% quantiles); flagged channels are
             zeroed before the dropout-trained model. No matured feedback used.
  ddswitch : INPUT-SIDE hard switch -- if ANY channel is flagged, fall back to
             the endogenous model entirely; else use the covariate model.

Per-window squared errors of every method are logged to
results10/{market}_{backbone}_s{seed}_{corruption}.npz for the anytime-valid
e-process analysis (eproc.py).
"""
import json, os
import numpy as np, torch
from data import load_market, splits, normalize, corrupt, CORRUPTIONS, make_windows, MARKETS
from models import BACKBONES
from run import train_model, SEQ, PRED
from methods import MaturedEMA


def calib_thresholds(data, ntr, nva, q=0.995):
    """Per-channel thresholds of the three detector stats on CLEAN validation windows."""
    va = make_windows(len(data), SEQ, PRED, ntr, nva)
    n_cov = data.shape[1] - 1
    s1, s2lo, s2hi, s3 = [], [], [], []
    stats = {"m": [], "s": [], "j": []}
    for s in va:
        cf = data[s:s + PRED, :-1]
        stats["m"].append(np.abs(cf.mean(0)))
        stats["s"].append(cf.std(0))
        stats["j"].append(np.abs(cf[0] - data[s - 1, :-1]))
    m = np.stack(stats["m"]); sd = np.stack(stats["s"]); j = np.stack(stats["j"])
    return {"m_hi": np.quantile(m, q, axis=0),
            "s_lo": np.quantile(sd, 1 - q, axis=0),
            "s_hi": np.quantile(sd, q, axis=0),
            "j_hi": np.quantile(j, q, axis=0)}


def detect(cf_obs, last_hist, th):
    """Boolean per-channel corruption flags from input-side statistics only."""
    m = np.abs(cf_obs.mean(0)); sd = cf_obs.std(0)
    j = np.abs(cf_obs[0] - last_hist)
    return (m > th["m_hi"]) | (sd < th["s_lo"]) | (sd > th["s_hi"]) | (j > th["j_hi"])


def evaluate10(models, data, ntr, nva, nte, dev, mode, strength, seed, th):
    m_endo, m_drop = models
    n_cov = data.shape[1] - 1
    te = make_windows(len(data), SEQ, PRED, nva, nte)
    rng = np.random.RandomState(1000 + seed)
    ema_e, ema_c = MaturedEMA(), MaturedEMA()
    ema_pc = MaturedEMA(dims=n_cov)
    pending = []
    keys = ["endo", "exodrop", "r1", "ddmask", "ddswitch"]
    errs = {k: [] for k in keys}
    nflag = []
    with torch.no_grad():
        for s in te:
            while pending and pending[0][0] <= s:
                _, s0, pe0, pd0, pj0 = pending.pop(0)
                y0 = data[s0:s0 + PRED, -1]
                ema_e.update(float(((pe0 - y0) ** 2).mean()))
                ema_c.update(float(((pd0 - y0) ** 2).mean()))
                ema_pc.update(np.array([float(((pj0[j] - y0) ** 2).mean()) for j in range(n_cov)]))
            xt_np = data[s - SEQ:s, -1]; y = data[s:s + PRED, -1]
            cf_obs = corrupt(data[s:s + PRED, :-1], mode, strength, rng)
            xt = torch.from_numpy(xt_np).unsqueeze(0).to(dev)
            cft = torch.from_numpy(cf_obs).unsqueeze(0).to(dev)
            pe = m_endo(xt, torch.zeros_like(cft))[0].cpu().numpy()
            pdp = m_drop(xt, cft)[0].cpu().numpy()
            pj = []
            for j in range(n_cov):
                cfj = np.zeros_like(cf_obs); cfj[:, j] = cf_obs[:, j]
                pj.append(m_drop(xt, torch.from_numpy(cfj).unsqueeze(0).to(dev))[0].cpu().numpy())
            # --- r1 (matured-feedback masking + gate) ---
            e_e, e_c = ema_e.value()[0], ema_c.value()[0]
            g = e_e / (e_e + e_c + 1e-12)
            keep = ema_pc.value() <= e_e * 1.05
            cf_m = cf_obs * keep[None, :].astype(np.float32)
            p_keep = m_drop(xt, torch.from_numpy(cf_m).unsqueeze(0).to(dev))[0].cpu().numpy()
            p_r1 = (1 - g) * pe + g * p_keep
            # --- input-side detector baselines (no matured feedback) ---
            flags = detect(cf_obs, data[s - 1, :-1], th)
            nflag.append(int(flags.sum()))
            if flags.all():
                p_ddm = pe
            else:
                cf_d = cf_obs * (~flags)[None, :].astype(np.float32)
                p_ddm = m_drop(xt, torch.from_numpy(cf_d).unsqueeze(0).to(dev))[0].cpu().numpy()
            p_dds = pe if flags.any() else pdp
            for k, p in {"endo": pe, "exodrop": pdp, "r1": p_r1,
                         "ddmask": p_ddm, "ddswitch": p_dds}.items():
                errs[k].append(float(((p - y) ** 2).mean()))
            pending.append((s + PRED, s, pe, pdp, pj))
    out = {k: float(np.mean(v)) for k, v in errs.items()}
    out["flag_rate"] = float(np.mean(nflag)) / n_cov
    return out, {k: np.asarray(v, dtype=np.float32) for k, v in errs.items()}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="*", default=MARKETS)
    ap.add_argument("--backbone", default="mlp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results10")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    cls = BACKBONES[args.backbone]
    for mk in (args.markets or MARKETS):
        raw = load_market(mk)
        ntr, nva, nte = splits(len(raw))
        data, mu, sd = normalize(raw, ntr)
        th = calib_thresholds(data, ntr, nva)
        for seed in args.seeds:
            fp = f"{args.out}/{mk}_{args.backbone}_s{seed}.json"
            if os.path.exists(fp):
                print("skip", fp, flush=True); continue
            models = (train_model(cls, data, ntr, dev, seed, 1.0),
                      train_model(cls, data, ntr, dev, seed, 0.3))
            rec = {"market": mk, "backbone": args.backbone, "seed": seed, "grid": {}}
            for mode, st in CORRUPTIONS:
                key = f"{mode}_{st}"
                rec["grid"][key], logs = evaluate10(models, data, ntr, nva, nte, dev, mode, st, seed, th)
                np.savez_compressed(f"{args.out}/{mk}_{args.backbone}_s{seed}_{key}.npz", **logs)
                print(mk, args.backbone, seed, key,
                      {k: round(v, 4) for k, v in rec["grid"][key].items()}, flush=True)
            with open(fp, "w") as f:
                json.dump(rec, f, indent=1)
            print("saved", fp, flush=True)


if __name__ == "__main__":
    main()
