"""Run 6 (kill-argument remediation, paper A):
(a) r_ewa: delayed-EWA gate over a finite gate grid -- the exact algorithm analyzed in
    Proposition 1 -- run on the main corruption grid for theory-practice consistency.
(b) Intermittent (burst) corruption sweep: corruption toggles on/off in bursts of
    length B hours; quantifies transient gate lag under mild/intermittent corruption.
Backbone: mlp. Methods: endo / exodrop / r1 / r_ewa. Resumable per-config JSON.
Usage: python run6.py [markets ...] --seeds 0 1 2 --out results6
"""
import argparse, json, os
import numpy as np, torch
from data import load_market, splits, normalize, corrupt, CORRUPTIONS, make_windows, MARKETS
from models import BACKBONES
from methods import MaturedEMA
from run import train_model, SEQ, PRED

GATE_GRID = np.linspace(0, 1, 11)
ETA = 1.0
BURSTS = [24, 168, 720]          # burst length in hours (windows are hourly origins)


class DelayedEWA:
    """Exponentially weighted averaging over a finite gate grid, updated only from
    matured losses (the algorithm analyzed in Prop. 1)."""
    def __init__(self, grid=GATE_GRID, eta=ETA):
        self.grid = grid; self.eta = eta
        self.logw = np.zeros(len(grid))
    def gate(self):
        w = np.exp(self.logw - self.logw.max())
        return float((w * self.grid).sum() / w.sum())
    def update(self, pe0, pd0, y0):
        for i, g in enumerate(self.grid):
            l = float((((1 - g) * pe0 + g * pd0 - y0) ** 2).mean())
            self.logw[i] -= self.eta * l
        self.logw -= self.logw.max()


def evaluate(models, data, nva, nte, dev, mode, strength, seed, burst=None):
    m_endo, m_drop = models
    n_cov = data.shape[1] - 1
    te = make_windows(len(data), SEQ, PRED, nva, nte)
    rng = np.random.RandomState(1000 + seed)
    ema_e, ema_c = MaturedEMA(), MaturedEMA()
    ema_pc = MaturedEMA(dims=n_cov)
    ewa = DelayedEWA()
    pending = []
    methods = ["endo", "exodrop", "r1", "r_ewa"]
    errs = {k: [] for k in methods}
    with torch.no_grad():
        for t, s in enumerate(te):
            while pending and pending[0][0] <= s:
                _, s0, pe0, pd0, pj0 = pending.pop(0)
                y0 = data[s0:s0 + PRED, -1]
                ee = float(((pe0 - y0) ** 2).mean()); ec = float(((pd0 - y0) ** 2).mean())
                ema_e.update(ee); ema_c.update(ec)
                ema_pc.update(np.array([float(((pj0[j] - y0) ** 2).mean()) for j in range(n_cov)]))
                ewa.update(pe0, pd0, y0)
            xt_np = data[s - SEQ:s, -1]; y = data[s:s + PRED, -1]
            cf_true = data[s:s + PRED, :-1]
            active = True if burst is None else ((t // burst) % 2 == 1)
            cf_obs = corrupt(cf_true, mode, strength, rng) if active else cf_true.copy()
            xt = torch.from_numpy(xt_np).unsqueeze(0).to(dev)
            cft = torch.from_numpy(cf_obs).unsqueeze(0).to(dev)
            z = torch.zeros_like(cft)
            pe = m_endo(xt, z)[0].cpu().numpy()
            pdp = m_drop(xt, cft)[0].cpu().numpy()
            pj = []
            for j in range(n_cov):
                cfj = np.zeros_like(cf_obs); cfj[:, j] = cf_obs[:, j]
                pj.append(m_drop(xt, torch.from_numpy(cfj).unsqueeze(0).to(dev))[0].cpu().numpy())
            e_e, e_c = ema_e.value()[0], ema_c.value()[0]
            g0v = e_e / (e_e + e_c + 1e-12)
            keep = ema_pc.value() <= e_e * 1.05
            cf_m = cf_obs * keep[None, :].astype(np.float32)
            p_keep = m_drop(xt, torch.from_numpy(cf_m).unsqueeze(0).to(dev))[0].cpu().numpy()
            p_r1 = (1 - g0v) * pe + g0v * p_keep
            ge = ewa.gate()
            p_ewa = (1 - ge) * pe + ge * pdp
            for k, p in {"endo": pe, "exodrop": pdp, "r1": p_r1, "r_ewa": p_ewa}.items():
                errs[k].append(float(((p - y) ** 2).mean()))
            pending.append((s + PRED, s, pe, pdp, pj))
    return {k: float(np.mean(v)) for k, v in errs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="*", default=MARKETS)
    ap.add_argument("--backbone", default="mlp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results6")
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
                      train_model(cls, data, ntr, dev, seed, 0.3))
            rec = {"market": mk, "backbone": args.backbone, "seed": seed,
                   "grid": {}, "burst": {}}
            for mode, st in CORRUPTIONS:
                key = f"{mode}_{st}"
                rec["grid"][key] = evaluate(models, data, nva, nte, dev, mode, st, seed)
                print(mk, seed, key, rec["grid"][key], flush=True)
            for b in BURSTS:
                for st in (0.5, 1.0):
                    key = f"burst{b}_noise_{st}"
                    rec["burst"][key] = evaluate(models, data, nva, nte, dev,
                                                 "noise", st, seed, burst=b)
                    print(mk, seed, key, rec["burst"][key], flush=True)
            with open(fp, "w") as f:
                json.dump(rec, f, indent=1)
            print("saved", fp, flush=True)


if __name__ == "__main__":
    main()
