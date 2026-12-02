"""Direct online-optimization baseline (reviewer-requested): projected online
gradient descent on the scalar convex fusion weight g, minimizing the fusion
loss itself from matured feedback only -- instead of the ratio-of-errors gate.

Methods (same streams, same matured-feedback protocol as run2):
  ogd     : g_{n+1} = Proj_[0,1](g_n - eta_n * grad), eta_n = c/sqrt(n) (standard OCO)
  ogd_d   : constant step eta = 0.05 (discounted/tracking variant)
  endo, exodrop, r1 (OnRel-S) re-evaluated on identical streams for reference.
Gradient at maturation of window s0 (loss quadratic in g):
  grad = (2/H) * sum(((1-g)pe0 + g*pd0 - y0) * (pd0 - pe0)), evaluated at current g.
Full corruption grid, EPF markets -> results_ogd/{market}_{backbone}_s{seed}.json
"""
import argparse, json, os
import numpy as np, torch
from data import load_market, splits, normalize, corrupt, CORRUPTIONS, make_windows, MARKETS
from models import BACKBONES
from run import train_model, SEQ, PRED
from methods import MaturedEMA


def evaluate_ogd(models, data, nva, nte, dev, mode, strength, seed):
    m_endo, m_cov, m_drop = models
    n_cov = data.shape[1] - 1
    te = make_windows(len(data), SEQ, PRED, nva, nte)
    rng = np.random.RandomState(1000 + seed)
    ema_e, ema_c = MaturedEMA(), MaturedEMA()
    ema_pc = MaturedEMA(dims=n_cov)
    g_ogd, g_ogdd = 0.5, 0.5
    n_upd = 0
    pending = []
    keys = ["endo", "exodrop", "ogd", "ogd_d", "r1"]
    errs = {k: [] for k in keys}
    with torch.no_grad():
        for s in te:
            while pending and pending[0][0] <= s:
                _, s0, pe0, pd0, pj0 = pending.pop(0)
                y0 = data[s0:s0 + PRED, -1]
                ee = float(((pe0 - y0) ** 2).mean()); ec = float(((pd0 - y0) ** 2).mean())
                ema_e.update(ee); ema_c.update(ec)
                ema_pc.update(np.array([float(((pj0[j] - y0) ** 2).mean()) for j in range(n_cov)]))
                n_upd += 1
                d = pd0 - pe0
                grad = float(2.0 * np.mean(((1 - g_ogd) * pe0 + g_ogd * pd0 - y0) * d))
                g_ogd = float(np.clip(g_ogd - (0.5 / np.sqrt(n_upd)) * grad, 0.0, 1.0))
                grad_d = float(2.0 * np.mean(((1 - g_ogdd) * pe0 + g_ogdd * pd0 - y0) * d))
                g_ogdd = float(np.clip(g_ogdd - 0.05 * grad_d, 0.0, 1.0))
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
            e_e, e_c = ema_e.value()[0], ema_c.value()[0]
            g = e_e / (e_e + e_c + 1e-12)
            keep = ema_pc.value() <= e_e * 1.05
            cf_m = cf_obs * keep[None, :].astype(np.float32)
            p_keep = m_drop(xt, torch.from_numpy(cf_m).unsqueeze(0).to(dev))[0].cpu().numpy()
            p_r1 = (1 - g) * pe + g * p_keep
            p_ogd = (1 - g_ogd) * pe + g_ogd * pdp
            p_ogdd = (1 - g_ogdd) * pe + g_ogdd * pdp
            for k, p in {"endo": pe, "exodrop": pdp, "ogd": p_ogd,
                         "ogd_d": p_ogdd, "r1": p_r1}.items():
                errs[k].append(float(((p - y) ** 2).mean()))
            pending.append((s + PRED, s, pe, pdp, pj))
    return {k: float(np.mean(v)) for k, v in errs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="*", default=MARKETS)
    ap.add_argument("--backbone", default="mlp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results_ogd")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    cls = BACKBONES[args.backbone]
    for mk in (args.markets or MARKETS):
        raw = load_market(mk)
        ntr, nva, nte = splits(len(raw))
        data, mu, sd = normalize(raw, ntr)
        for seed in args.seeds:
            fp = os.path.join(args.out, f"{mk}_{args.backbone}_s{seed}.json")
            if os.path.exists(fp):
                print("skip", fp, flush=True); continue
            models = (train_model(cls, data, ntr, dev, seed, 1.0),
                      train_model(cls, data, ntr, dev, seed, 0.0),
                      train_model(cls, data, ntr, dev, seed, 0.3))
            rec = {"market": mk, "backbone": args.backbone, "seed": seed, "grid": {}}
            for mode, st in CORRUPTIONS:
                key = f"{mode}_{st}"
                rec["grid"][key] = evaluate_ogd(models, data, nva, nte, dev, mode, st, seed)
                print(mk, args.backbone, seed, key,
                      {k: round(v, 4) for k, v in rec["grid"][key].items()}, flush=True)
            with open(fp, "w") as f:
                json.dump(rec, f, indent=1)
            print("saved", fp, flush=True)

if __name__ == "__main__":
    main()
