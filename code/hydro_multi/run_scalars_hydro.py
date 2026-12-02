"""Scalar aggregation baselines on the HYDROLOGY domain (the gap found in
review: hydro_multi/out_hydro/*.json contain only endo/exodrop/r1/r3/r2v2/r5/
oracle -- no scalar aggregator was ever run where the threat is largest,
i.e. where exodrop reaches 4.53x the endogenous reference).

Adds, on the SAME streams and the SAME matured-feedback protocol:
  ogd    : projected OGD on the scalar fusion weight, eta_n = 0.5/sqrt(n)
           (verbatim from ../run_ogd.py)
  ogd_d  : constant-step variant, eta = 0.05          (verbatim from ../run_ogd.py)
  boa    : BOA / fs : Fixed-Share / mlpoly : ML-Poly  (verbatim from ../run15_replay.py)
  ftl    : hard follow-the-leader switch              (verbatim from ../run15_replay.py)
  egd    : OneNet-style per-horizon exponentiated-gradient layer over the two
           frozen branches, eta = 0.05                (verbatim from ../run_onenet.py)
  endo, exodrop, r1 (OnRel-S) re-evaluated for reference.

CORRECTNESS CHECK: r1 here must reproduce the r1 already in
hydro_multi/out_hydro/*.json (identical gate + mask + streams + seeds).
Any mismatch means this harness is wrong, not that the numbers changed.

Run from paper-a/hydro_multi/:
    HOME=~ ~/anaconda3/envs/tsf-research/bin/python run_scalars_hydro.py
Results -> hydro_multi/results_scalars_hydro/{tag}_{backbone}_s{seed}.json
"""
import argparse, csv, json, os, sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)                       # hydro_multi's data/run/models win

import numpy as np, torch
from data import splits, normalize, corrupt, CORRUPTIONS, make_windows
from models import BACKBONES
from run import train_model, SEQ, PRED
from methods import MaturedEMA

# Four gauges: the headline gauge (12167000, the 4.53x cell) plus the three
# additional basins of Appendix A16.
GAUGES = [
    ("hydro", os.path.join(_HERE, "..", "seedext_job", "hydro.csv")),
    ("hydro11532500", os.path.join(_HERE, "hydro_11532500.csv")),
    ("hydro12134500", os.path.join(_HERE, "hydro_12134500.csv")),
    ("hydro14301000", os.path.join(_HERE, "hydro_14301000.csv")),
]


def load_gauge(path):
    rows = []
    with open(path) as f:
        r = csv.reader(f); next(r)
        for row in r:
            rows.append([float(x) for x in row[1:]])
    a = np.asarray(rows, dtype=np.float32)      # [T, (precip_fc, temp_fc, flow)]
    a[:, 2] = np.log1p(a[:, 2])                 # heavy-tailed flow, as run19_hydro
    return a


# ---------------- aggregators (verbatim from ../run15_replay.py) ----------------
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


def evaluate(models, data, nva, nte, dev, mode, strength, seed):
    """One pass over the test stream; all methods share the identical stream,
    the identical corrupted covariates, and matured feedback only."""
    m_endo, m_cov, m_drop = models
    n_cov = data.shape[1] - 1
    te = make_windows(len(data), SEQ, PRED, nva, nte)
    rng = np.random.RandomState(1000 + seed)
    ema_e, ema_c = MaturedEMA(), MaturedEMA()
    ema_pc = MaturedEMA(dims=n_cov)
    aggs = {"fs": FixedShare(), "boa": BOA(), "mlpoly": MLPoly()}
    W = np.full((PRED, 2), 0.5)                 # EGD per-horizon simplex weights
    g_ogd, g_ogdd = 0.5, 0.5
    n_upd = 0
    pending = []
    keys = ["endo", "exodrop", "r1", "ogd", "ogd_d", "egd",
            "fs", "boa", "mlpoly", "ftl", "ogd_m", "boa_m", "mask_only"]
    errs = {k: [] for k in keys}
    with torch.no_grad():
        for s in te:
            while pending and pending[0][0] <= s:
                _, s0, pe0, pd0, pj0, w0 = pending.pop(0)
                y0 = data[s0:s0 + PRED, -1]
                ee = float(((pe0 - y0) ** 2).mean())
                ec = float(((pd0 - y0) ** 2).mean())
                ema_e.update(ee); ema_c.update(ec)
                ema_pc.update(np.array([
                    float(((pj0[j] - y0) ** 2).mean()) for j in range(n_cov)]))
                for a in aggs.values():
                    a.update(np.array([ee, ec]))
                n_upd += 1
                d = pd0 - pe0
                grad = float(2.0 * np.mean(
                    ((1 - g_ogd) * pe0 + g_ogd * pd0 - y0) * d))
                g_ogd = float(np.clip(g_ogd - (0.5 / np.sqrt(n_upd)) * grad,
                                      0.0, 1.0))
                grad_d = float(2.0 * np.mean(
                    ((1 - g_ogdd) * pe0 + g_ogdd * pd0 - y0) * d))
                g_ogdd = float(np.clip(g_ogdd - 0.05 * grad_d, 0.0, 1.0))
                comb = w0[:, 0] * pe0 + w0[:, 1] * pd0
                resid = 2.0 * (comb - y0)
                gradW = np.stack([resid * pe0, resid * pd0], axis=1)
                Wn = W * np.exp(-0.05 * np.clip(gradW, -10, 10))
                W[:] = Wn / Wn.sum(axis=1, keepdims=True)
            xt_np = data[s - SEQ:s, -1]; y = data[s:s + PRED, -1]
            cf_obs = corrupt(data[s:s + PRED, :-1], mode, strength, rng)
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
            preds = {"endo": pe, "exodrop": pdp,
                     "r1": (1 - g) * pe + g * p_keep,
                     "ogd": (1 - g_ogd) * pe + g_ogd * pdp,
                     "ogd_d": (1 - g_ogdd) * pe + g_ogdd * pdp,
                     "egd": W[:, 0] * pe + W[:, 1] * pdp,
                     "ftl": pe if e_e <= e_c else pdp,
                     # mechanism isolation: the SAME scalar rules driving the
                     # MASKED branch, plus the masked branch with no gate at
                     # all. Separates "which component withdraws trust" from
                     # "which update rule sets the weight".
                     "ogd_m": (1 - g_ogd) * pe + g_ogd * p_keep,
                     "mask_only": p_keep}
            for name, a in aggs.items():
                w = a.weights()
                preds[name] = w[0] * pe + w[1] * pdp
            wb = aggs["boa"].weights()
            preds["boa_m"] = wb[0] * pe + wb[1] * p_keep
            for k in keys:
                errs[k].append(float(((preds[k] - y) ** 2).mean()))
            pending.append((s + PRED, s, pe, pdp, pj, W.copy()))
    return {k: float(np.mean(v)) for k, v in errs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=["mlp", "linear"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--gauges", nargs="+", default=[t for t, _ in GAUGES])
    ap.add_argument("--conds", nargs="+", default=None,
                    help="subset of grid keys, e.g. none_0.0 stale_1.0")
    ap.add_argument("--out", default="results_scalars_hydro")
    args = ap.parse_args()
    grid = [(m, s) for m, s in CORRUPTIONS
            if args.conds is None or f"{m}_{s}" in args.conds]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    for tag, path in GAUGES:
        if tag not in args.gauges:
            continue
        raw = load_gauge(path)
        print("gauge", tag, raw.shape, flush=True)
        ntr, nva, nte = splits(len(raw))
        data, mu, sd = normalize(raw, ntr)
        for bb in args.backbones:
            cls = BACKBONES[bb]
            for seed in args.seeds:
                fp = os.path.join(args.out, f"{tag}_{bb}_s{seed}.json")
                done = json.load(open(fp)) if os.path.exists(fp) else {}
                if all(f"{m}_{s}" in done for m, s in grid):
                    print("skip", fp, flush=True); continue
                models = (train_model(cls, data, ntr, dev, seed, 1.0),
                          train_model(cls, data, ntr, dev, seed, 0.0),
                          train_model(cls, data, ntr, dev, seed, 0.3))
                for mode, strength in grid:
                    key = f"{mode}_{strength}"
                    if key in done:
                        continue
                    done[key] = evaluate(models, data, nva, nte, dev,
                                         mode, strength, seed)
                    json.dump(done, open(fp, "w"), indent=1)
                    print(tag, bb, seed, key,
                          {k: round(v, 5) for k, v in done[key].items()},
                          flush=True)
                print("saved", fp, flush=True)


if __name__ == "__main__":
    main()
