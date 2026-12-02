"""Phase 12: reviewer-requested baselines on the main grid.
  fs       : Fixed-Share (Herbster & Warmuth '98) over the two experts
             {endogenous-only, covariate-using}, exponential weights updated on
             matured losses only (eta=1, alpha=0.02), same delayed feedback.
  imp_ff   : forward-fill imputation -- future covariates replaced by the last
             observed covariate value (no masking, no gate).
  imp_gate : r1-style per-covariate reliability test, but flagged covariates are
             forward-filled instead of zero(=train-mean)-masked; same global gate.
References for identical streams: endo, exodrop, r1.
Results -> results12/{market}_{backbone}_s{seed}.json
"""
import json, os
import numpy as np, torch
from data import load_market, splits, normalize, corrupt, CORRUPTIONS, make_windows, MARKETS
from models import BACKBONES
from run import train_model, SEQ, PRED
from methods import MaturedEMA


class FixedShare:
    """Fixed-Share over K experts, matured-loss updates."""
    def __init__(self, K=2, eta=1.0, alpha=0.02):
        self.w = np.full(K, 1.0 / K); self.eta = eta; self.alpha = alpha; self.K = K
    def weights(self):
        return self.w
    def update(self, losses):
        v = self.w * np.exp(-self.eta * np.clip(losses, 0, 10))
        v = v / (v.sum() + 1e-300)
        self.w = (1 - self.alpha) * v + self.alpha / self.K


def evaluate12(models, data, nva, nte, dev, mode, strength, seed, delay=0, stride=1):
    m_endo, m_cov, m_drop = models
    n_cov = data.shape[1] - 1
    te = make_windows(len(data), SEQ, PRED, nva, nte)[::stride]
    rng = np.random.RandomState(1000 + seed)
    ema_e, ema_c = MaturedEMA(), MaturedEMA()
    ema_pc = MaturedEMA(dims=n_cov)
    fs = FixedShare(K=2)
    pending = []
    keys = ["endo", "exodrop", "r1", "fs", "imp_ff", "imp_gate"]
    errs = {k: [] for k in keys}
    with torch.no_grad():
        for s in te:
            while pending and pending[0][0] <= s:
                _, s0, pe0, pd0, pj0 = pending.pop(0)
                y0 = data[s0:s0 + PRED, -1]
                ee = float(((pe0 - y0) ** 2).mean()); ec = float(((pd0 - y0) ** 2).mean())
                ema_e.update(ee); ema_c.update(ec)
                ema_pc.update(np.array([float(((pj0[j] - y0) ** 2).mean()) for j in range(n_cov)]))
                fs.update(np.array([ee, ec]))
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
            # Fixed-Share combination of the two experts
            w = fs.weights()
            p_fs = w[0] * pe + w[1] * pdp
            # forward-fill imputation: repeat last observed covariate row
            last = data[s - 1, :-1]
            cf_ff = np.repeat(last[None, :], cf_obs.shape[0], axis=0).astype(np.float32)
            p_impff = m_drop(xt, torch.from_numpy(cf_ff).unsqueeze(0).to(dev))[0].cpu().numpy()
            # gated variant: unreliable covariates forward-filled instead of masked
            cf_g = cf_obs.copy()
            cf_g[:, ~keep] = last[~keep][None, :]
            p_kg = m_drop(xt, torch.from_numpy(cf_g).unsqueeze(0).to(dev))[0].cpu().numpy()
            p_impg = (1 - g) * pe + g * p_kg
            for k, p in {"endo": pe, "exodrop": pdp, "r1": p_r1, "fs": p_fs,
                         "imp_ff": p_impff, "imp_gate": p_impg}.items():
                errs[k].append(float(((p - y) ** 2).mean()))
            pending.append((s + PRED + delay, s, pe, pdp, pj))
    return {k: float(np.mean(v)) for k, v in errs.items()}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="*", default=MARKETS)
    ap.add_argument("--backbone", default="mlp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("results12", exist_ok=True)
    cls = BACKBONES[args.backbone]
    for mk in (args.markets or MARKETS):
        raw = load_market(mk)
        ntr, nva, nte = splits(len(raw))
        data, mu, sd = normalize(raw, ntr)
        for seed in args.seeds:
            fp = f"results12/{mk}_{args.backbone}_s{seed}.json"
            if os.path.exists(fp):
                print("skip", fp, flush=True); continue
            models = (train_model(cls, data, ntr, dev, seed, 1.0),
                      train_model(cls, data, ntr, dev, seed, 0.0),
                      train_model(cls, data, ntr, dev, seed, 0.3))
            rec = {"market": mk, "backbone": args.backbone, "seed": seed, "grid": {}}
            for mode, st in CORRUPTIONS:
                key = f"{mode}_{st}"
                rec["grid"][key] = evaluate12(models, data, nva, nte, dev, mode, st, seed)
                print(mk, args.backbone, seed, key, {k: round(v, 4) for k, v in rec["grid"][key].items()}, flush=True)
            with open(fp, "w") as f:
                json.dump(rec, f, indent=1)
            print("saved", fp, flush=True)


if __name__ == "__main__":
    main()
