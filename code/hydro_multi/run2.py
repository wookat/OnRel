"""Phase 2: improved reliability heads.
New methods (evaluated with matured feedback only, reusing trained backbones):
  r1     : per-covariate masking + global gate (Run-1 best, reference)
  r3     : r1 masking + PER-HORIZON gate (corruption hurts far horizons more)
  r2v2   : instance-level gate via online RIDGE head on covariate drift features
           (closed-form accumulators over matured windows; replaces failed SGD logistic)
  r5     : r1 masking + per-horizon gate modulated by instance ridge head (full method)
Baselines re-evaluated for identical streams: endo, exodrop, oracle.
Results -> results2/{market}_{backbone}_s{seed}.json
"""
import json, os
import numpy as np, torch
from data import load_market, splits, normalize, corrupt, CORRUPTIONS, make_windows, MARKETS
from models import BACKBONES
from run import train_model, SEQ, PRED
from methods import MaturedEMA, drift_features

class RidgeHead:
    """Online ridge: features -> (err_cov - err_endo). Gate = sigmoid(-tau * pred)."""
    def __init__(self, d, lam=10.0, tau=20.0):
        self.A = lam * np.eye(d + 1); self.b = np.zeros(d + 1)
        self.tau = tau; self.n = 0
    def _x(self, f):
        return np.concatenate([f, [1.0]])
    def gate(self, f):
        x = self._x(f)
        if self.n < 20:
            return None, x                     # not enough matured data: fall back
        w = np.linalg.solve(self.A, self.b)
        pred = float(x @ w)
        return 1.0 / (1.0 + np.exp(np.clip(self.tau * pred, -30, 30))), x
    def update(self, x, diff):
        self.A += np.outer(x, x); self.b += x * diff; self.n += 1

def evaluate2(models, data, nva, nte, dev, mode, strength, seed, delay=0, stride=1):
    m_endo, m_cov, m_drop = models
    n_cov = data.shape[1] - 1
    te = make_windows(len(data), SEQ, PRED, nva, nte)[::stride]
    rng = np.random.RandomState(1000 + seed)
    ema_e, ema_c = MaturedEMA(), MaturedEMA()
    ema_eh, ema_ch = MaturedEMA(dims=PRED), MaturedEMA(dims=PRED)   # per-horizon
    ema_pc = MaturedEMA(dims=n_cov)
    ridge = RidgeHead(3 * n_cov)
    cov_mu = np.zeros(n_cov, dtype=np.float32); cov_sd = np.ones(n_cov, dtype=np.float32)
    pending = []
    keys = ["endo", "exodrop", "r1", "r3", "r2v2", "r5", "oracle"]
    errs = {k: [] for k in keys}
    with torch.no_grad():
        for s in te:
            while pending and pending[0][0] <= s:
                _, s0, pe0, pd0, x0, pj0 = pending.pop(0)
                y0 = data[s0:s0 + PRED, -1]
                re0 = (pe0 - y0) ** 2; rc0 = (pd0 - y0) ** 2
                ee, ec = float(re0.mean()), float(rc0.mean())
                ema_e.update(ee); ema_c.update(ec)
                ema_eh.update(re0); ema_ch.update(rc0)
                ema_pc.update(np.array([float(((pj0[j] - y0) ** 2).mean()) for j in range(n_cov)]))
                ridge.update(x0, np.clip(ec - ee, -2, 2))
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
            gh = ema_eh.value() / (ema_eh.value() + ema_ch.value() + 1e-12)   # [H]
            keep = ema_pc.value() <= e_e * 1.05
            cf_m = cf_obs * keep[None, :].astype(np.float32)
            p_keep = m_drop(xt, torch.from_numpy(cf_m).unsqueeze(0).to(dev))[0].cpu().numpy()
            feats = drift_features(cf_obs, cov_mu, cov_sd, data[s - 1, :-1]).flatten()
            gi, xg = ridge.gate(feats)
            p_r1 = (1 - g) * pe + g * p_keep
            p_r3 = (1 - gh) * pe + gh * p_keep
            g2 = g if gi is None else gi
            p_r2v2 = (1 - g2) * pe + g2 * pdp
            ghi = gh if gi is None else np.clip(gh * (2 * gi), 0, 1)          # modulate
            p_r5 = (1 - ghi) * pe + ghi * p_keep
            a = np.clip(((y - pe) @ (pdp - pe)) / (((pdp - pe) ** 2).sum() + 1e-12), 0, 1)
            p_or = (1 - a) * pe + a * pdp
            for k, p in {"endo": pe, "exodrop": pdp, "r1": p_r1, "r3": p_r3,
                         "r2v2": p_r2v2, "r5": p_r5, "oracle": p_or}.items():
                errs[k].append(float(((p - y) ** 2).mean()))
            pending.append((s + PRED + delay, s, pe, pdp, xg, pj))
    return {k: float(np.mean(v)) for k, v in errs.items()}

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="*", default=MARKETS)
    ap.add_argument("--backbone", default="mlp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("results2", exist_ok=True)
    cls = BACKBONES[args.backbone]
    for mk in (args.markets or MARKETS):
        raw = load_market(mk)
        ntr, nva, nte = splits(len(raw))
        data, mu, sd = normalize(raw, ntr)
        for seed in args.seeds:
            fp = f"results2/{mk}_{args.backbone}_s{seed}.json"
            if os.path.exists(fp):
                print("skip", fp, flush=True); continue
            models = (train_model(cls, data, ntr, dev, seed, 1.0),
                      train_model(cls, data, ntr, dev, seed, 0.0),
                      train_model(cls, data, ntr, dev, seed, 0.3))
            rec = {"market": mk, "backbone": args.backbone, "seed": seed, "grid": {}}
            for mode, st in CORRUPTIONS:
                key = f"{mode}_{st}"
                rec["grid"][key] = evaluate2(models, data, nva, nte, dev, mode, st, seed)
                print(mk, args.backbone, seed, key, {k: round(v, 4) for k, v in rec["grid"][key].items()}, flush=True)
            with open(fp, "w") as f:
                json.dump(rec, f, indent=1)
            print("saved", fp, flush=True)

if __name__ == "__main__":
    main()
