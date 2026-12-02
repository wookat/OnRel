"""Adversarial corruption search: attack the OnRel gate itself.

Attack families (all applied to test-time covariates only, matured feedback
protocol unchanged, D = H = 24):
  square:P_duty  -- periodic clean/corrupt toggle with period P origins and
                    duty cycle (fraction corrupted), incl. P = 2D (maturation-
                    synchronized worst case for the EMA lag);
  adaptive:thr   -- white-box feedback attack: corrupt exactly when the
                    current global gate weight g >= thr (i.e. whenever the
                    gate trusts the covariate branch);
  ramp           -- strength ramps linearly 0 -> max over the stream (slow
                    drift, hardest for change detection).
Payload modes: stale 1.0 and noise 1.5 (harshest grid cells).
Reports mean MSE of each method over the full stream (same convention as
run2.evaluate2), per config. Usage:
  python runadv.py NP PJM --backbone mlp --seeds 0 1 2 --out results_adv
"""
import argparse, json, os
import numpy as np, torch
from data import load_market, splits, normalize, corrupt, make_windows, MARKETS
from models import BACKBONES
from run import train_model, SEQ, PRED
import run2 as R2

PAYLOADS = [("stale", 1.0), ("noise", 1.5)]
SQUARES = [(12, 0.5), (24, 0.5), (48, 0.5), (48, 0.25), (96, 0.5), (336, 0.5)]
ADAPT_THR = [0.5]


def evaluate_adv(models, data, nva, nte, dev, mode, strength, seed, sched):
    """run2.evaluate2 with per-origin corruption decided by sched(i, g)."""
    m_endo, m_cov, m_drop = models
    n_cov = data.shape[1] - 1
    te = make_windows(len(data), SEQ, PRED, nva, nte)
    rng = np.random.RandomState(1000 + seed)
    ema_e, ema_c = R2.MaturedEMA(), R2.MaturedEMA()
    ema_eh, ema_ch = R2.MaturedEMA(dims=PRED), R2.MaturedEMA(dims=PRED)
    ema_pc = R2.MaturedEMA(dims=n_cov)
    ridge = R2.RidgeHead(3 * n_cov)
    cov_mu = np.zeros(n_cov, dtype=np.float32)
    cov_sd = np.ones(n_cov, dtype=np.float32)
    pending = []
    keys = ["endo", "exodrop", "r1", "r3", "r2v2", "r5"]
    errs = {k: [] for k in keys}
    with torch.no_grad():
        for i, s in enumerate(te):
            while pending and pending[0][0] <= s:
                _, s0, pe0, pd0, x0, pj0 = pending.pop(0)
                y0 = data[s0:s0 + PRED, -1]
                re0 = (pe0 - y0) ** 2; rc0 = (pd0 - y0) ** 2
                ema_e.update(float(re0.mean())); ema_c.update(float(rc0.mean()))
                ema_eh.update(re0); ema_ch.update(rc0)
                ema_pc.update(np.array([float(((pj0[j] - y0) ** 2).mean())
                                        for j in range(n_cov)]))
                ridge.update(x0, np.clip(float(rc0.mean()) - float(re0.mean()),
                                         -2, 2))
            e_e, e_c = ema_e.value()[0], ema_c.value()[0]
            g_now = e_e / (e_e + e_c + 1e-12)
            atk, st = sched(i, g_now)
            use_st = strength if st is None else st
            xt_np = data[s - SEQ:s, -1]; y = data[s:s + PRED, -1]
            cf_clean = data[s:s + PRED, :-1]
            cf_obs = (corrupt(cf_clean, mode, use_st, rng) if atk
                      else cf_clean.copy())
            xt = torch.from_numpy(xt_np).unsqueeze(0).to(dev)
            cft = torch.from_numpy(cf_obs).unsqueeze(0).to(dev)
            pe = m_endo(xt, torch.zeros_like(cft))[0].cpu().numpy()
            pdp = m_drop(xt, cft)[0].cpu().numpy()
            pj = []
            for j in range(n_cov):
                cfj = np.zeros_like(cf_obs); cfj[:, j] = cf_obs[:, j]
                pj.append(m_drop(xt, torch.from_numpy(cfj).unsqueeze(0)
                                 .to(dev))[0].cpu().numpy())
            g = g_now
            gh = ema_eh.value() / (ema_eh.value() + ema_ch.value() + 1e-12)
            keep = ema_pc.value() <= e_e * 1.05
            cf_m = cf_obs * keep[None, :].astype(np.float32)
            p_keep = m_drop(xt, torch.from_numpy(cf_m).unsqueeze(0)
                            .to(dev))[0].cpu().numpy()
            feats = R2.drift_features(cf_obs, cov_mu, cov_sd,
                                      data[s - 1, :-1]).flatten()
            gi, xg = ridge.gate(feats)
            p_r1 = (1 - g) * pe + g * p_keep
            p_r3 = (1 - gh) * pe + gh * p_keep
            g2 = g if gi is None else gi
            p_r2v2 = (1 - g2) * pe + g2 * pdp
            ghi = gh if gi is None else np.clip(gh * (2 * gi), 0, 1)
            p_r5 = (1 - ghi) * pe + ghi * p_keep
            for k, p in {"endo": pe, "exodrop": pdp, "r1": p_r1, "r3": p_r3,
                         "r2v2": p_r2v2, "r5": p_r5}.items():
                errs[k].append(float(((p - y) ** 2).mean()))
            pending.append((s + PRED, s, pe, pdp, xg, pj))
    return {k: float(np.mean(v)) for k, v in errs.items()}


def make_scheds(n_total):
    scheds = {}
    for P, duty in SQUARES:
        scheds[f"square_P{P}_d{duty}"] = \
            (lambda P=P, duty=duty: lambda i, g: (i % P < P * duty, None))()
    for thr in ADAPT_THR:
        scheds[f"adaptive_thr{thr}"] = \
            (lambda thr=thr: lambda i, g: (g >= thr, None))()
    scheds["ramp"] = lambda i, g: (True, i / max(1, n_total - 1))
    return scheds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="*", default=["NP", "PJM"])
    ap.add_argument("--backbone", default="mlp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results_adv")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    cls = BACKBONES[args.backbone]
    for mk in args.markets:
        raw = load_market(mk)
        ntr, nva, nte = splits(len(raw))
        data, mu, sd = normalize(raw, ntr)
        n_total = len(make_windows(len(data), SEQ, PRED, nva, nte))
        for seed in args.seeds:
            fp = f"{args.out}/{mk}_{args.backbone}_s{seed}.json"
            done = json.load(open(fp)) if os.path.exists(fp) else {}
            models = (train_model(cls, data, ntr, dev, seed, 1.0),
                      train_model(cls, data, ntr, dev, seed, 0.0),
                      train_model(cls, data, ntr, dev, seed, 0.3))
            for mode, strength in PAYLOADS:
                for sname, sched in make_scheds(n_total).items():
                    key = f"{mode}_{strength}_{sname}"
                    if key in done:
                        print("skip", key, flush=True); continue
                    if sname == "ramp":  # ramp uses its own strength
                        r = evaluate_adv(models, data, nva, nte, dev, mode,
                                         strength, seed,
                                         lambda i, g: (True, strength * i /
                                                       max(1, n_total - 1)))
                    else:
                        r = evaluate_adv(models, data, nva, nte, dev, mode,
                                         strength, seed, sched)
                    done[key] = r
                    json.dump(done, open(fp, "w"), indent=1)
                    print(mk, args.backbone, seed, key,
                          {k: round(v / r["endo"], 3) for k, v in r.items()},
                          flush=True)


if __name__ == "__main__":
    main()
