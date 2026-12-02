"""Classical aggregation baselines (Fixed-Share, BOA, ML-Poly, FTL hard
switch) and forward-fill imputation under REAL recorded forecast-error
replay (same protocol as run8.py / run_onenet_replay.py). Fills the
missing replay cells of the defense-family table.
References for identical streams: endo, exodrop, r1.
Results -> results15_replay/{market}_{backbone}_s{seed}.json
"""
import json, os
import numpy as np, torch
import run8
from data import load_market, splits, normalize, make_windows, MARKETS
from models import BACKBONES
from run import train_model, SEQ, PRED
from methods import MaturedEMA

GRID = [("real", 0.5), ("real", 1.0), ("real", 2.0)]


class EWA:
    def __init__(self, K=2, eta=1.0):
        self.w = np.full(K, 1.0 / K); self.eta = eta
    def weights(self):
        return self.w
    def update(self, losses):
        v = self.w * np.exp(-self.eta * np.clip(losses, 0, 10))
        self.w = v / (v.sum() + 1e-300)


class FixedShare(EWA):
    def __init__(self, K=2, eta=1.0, alpha=0.02):
        super().__init__(K, eta); self.alpha = alpha; self.K = K
    def update(self, losses):
        v = self.w * np.exp(-self.eta * np.clip(losses, 0, 10))
        v = v / (v.sum() + 1e-300)
        self.w = (1 - self.alpha) * v + self.alpha / self.K


class MLPoly:
    def __init__(self, K=2):
        self.K = K; self.R = np.zeros(K); self.C = np.zeros(K)
    def weights(self):
        eta = 1.0 / (1.0 + self.C)
        p = eta * np.maximum(self.R, 0)
        s = p.sum()
        return p / s if s > 0 else np.full(self.K, 1.0 / self.K)
    def update(self, losses):
        w = self.weights()
        r = float(w @ losses) - losses
        self.R += r; self.C += r ** 2


class BOA:
    def __init__(self, K=2, E=10.0):
        self.K = K; self.logw = np.full(K, -np.log(K))
        self.V = np.zeros(K); self.E = E
    def _eta(self):
        return np.minimum(1.0 / (2 * self.E),
                          np.sqrt(np.log(self.K) / (self.V + 1e-12)))
    def weights(self):
        w = np.exp(self.logw - self.logw.max())
        return w / w.sum()
    def update(self, losses):
        w = self.weights()
        r = np.clip(float(w @ losses) - losses, -self.E, self.E)
        eta = self._eta()
        self.logw += eta * r - (eta * r) ** 2
        self.V += r ** 2
        self.logw -= self.logw.max()


def evaluate15(models, data, nva, nte, dev, strength, seed):
    m_endo, m_drop = models
    n_cov = data.shape[1] - 1
    te = make_windows(len(data), SEQ, PRED, nva, nte)
    rng = np.random.RandomState(1000 + seed)
    ema_e, ema_c = MaturedEMA(), MaturedEMA()
    ema_pc = MaturedEMA(dims=n_cov)
    aggs = {"fs": FixedShare(), "boa": BOA(), "mlpoly": MLPoly()}
    pending = []
    keys = ["endo", "exodrop", "r1", "fs", "boa", "mlpoly", "ftl", "imp_ff"]
    errs = {k: [] for k in keys}
    with torch.no_grad():
        for s in te:
            while pending and pending[0][0] <= s:
                _, s0, pe0, pd0, pj0 = pending.pop(0)
                y0 = data[s0:s0 + PRED, -1]
                ee = float(((pe0 - y0) ** 2).mean())
                ec = float(((pd0 - y0) ** 2).mean())
                ema_e.update(ee); ema_c.update(ec)
                ema_pc.update(np.array([
                    float(((pj0[j] - y0) ** 2).mean()) for j in range(n_cov)]))
                for a in aggs.values():
                    a.update(np.array([ee, ec]))
            xt_np = data[s - SEQ:s, -1]; y = data[s:s + PRED, -1]
            cf_obs = run8.replay(data[s:s + PRED, :-1], "real", strength, rng)
            xt = torch.from_numpy(xt_np).unsqueeze(0).to(dev)
            cft = torch.from_numpy(cf_obs).unsqueeze(0).to(dev)
            pe = m_endo(xt, torch.zeros_like(cft))[0].cpu().numpy()
            pdp = m_drop(xt, cft)[0].cpu().numpy()
            pj = []
            for j in range(n_cov):
                cfj = np.zeros_like(cf_obs); cfj[:, j] = cf_obs[:, j]
                pj.append(m_drop(xt, torch.from_numpy(cfj).unsqueeze(0)
                                 .to(dev))[0].cpu().numpy())
            e_e, e_c = ema_e.value()[0], ema_c.value()[0]
            g = e_e / (e_e + e_c + 1e-12)
            keep = ema_pc.value() <= e_e * 1.05
            cf_m = cf_obs * keep[None, :].astype(np.float32)
            p_keep = m_drop(xt, torch.from_numpy(cf_m).unsqueeze(0)
                            .to(dev))[0].cpu().numpy()
            p_r1 = (1 - g) * pe + g * p_keep
            preds = {"endo": pe, "exodrop": pdp, "r1": p_r1}
            for name, a in aggs.items():
                w = a.weights()
                preds[name] = w[0] * pe + w[1] * pdp
            preds["ftl"] = pe if e_e <= e_c else pdp
            last = data[s - 1, :-1]
            cf_ff = np.repeat(last[None, :], cf_obs.shape[0], axis=0) \
                .astype(np.float32)
            preds["imp_ff"] = m_drop(xt, torch.from_numpy(cf_ff)
                                     .unsqueeze(0).to(dev))[0].cpu().numpy()
            for k in keys:
                errs[k].append(float(((preds[k] - y) ** 2).mean()))
            pending.append((s + PRED, s, pe, pdp, pj))
    return {k: float(np.mean(v)) for k, v in errs.items()}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="*", default=MARKETS)
    ap.add_argument("--backbone", default="mlp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("results15_replay", exist_ok=True)
    cls = BACKBONES[args.backbone]
    for mk in (args.markets or MARKETS):
        raw = load_market(mk)
        ntr, nva, nte = splits(len(raw))
        data, mu, sd = normalize(raw, ntr)
        for seed in args.seeds:
            fp = f"results15_replay/{mk}_{args.backbone}_s{seed}.json"
            if os.path.exists(fp):
                print("skip", fp, flush=True); continue
            models = (train_model(cls, data, ntr, dev, seed, 1.0),
                      train_model(cls, data, ntr, dev, seed, 0.3))
            rec = {"market": mk, "backbone": args.backbone, "seed": seed,
                   "grid": {}}
            for mode, st in GRID:
                run8.replay.reset()
                key = f"{mode}_{st}"
                rec["grid"][key] = evaluate15(models, data, nva, nte, dev,
                                              st, seed)
                print(mk, args.backbone, seed, key,
                      {k: round(v, 4) for k, v in rec["grid"][key].items()},
                      flush=True)
            with open(fp, "w") as f:
                json.dump(rec, f, indent=1)
            print("saved", fp, flush=True)


if __name__ == "__main__":
    main()
