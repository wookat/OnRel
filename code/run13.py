"""Phase 13: tracking-regret gate variants on the main grid.
  fsg      : Fixed-Share (Herbster & Warmuth '98) over the finite gate grid
             {0, 1/M, ..., 1}, run on the D+1 interleaved delayed subsequences
             (same reduction as Prop. 1); action = weight-averaged gate applied
             to the *unmasked* covariate branch.
  fsg_keep : same gate applied to the masked branch (r1-style per-covariate
             leave-one-in masks) -- the tracking-regret analogue of OnRel-S.
References for identical streams: endo, exodrop, r1, fs (2-expert Fixed-Share).
Results -> results13/{market}_{backbone}_s{seed}.json
Usage: python run13.py [market ...] [--backbone linear|mlp|tide] [--seeds 0 1 2]
"""
import json, os
import numpy as np, torch
from data import load_market, splits, normalize, corrupt, CORRUPTIONS, make_windows, MARKETS
from models import BACKBONES
from run import train_model, SEQ, PRED
from methods import MaturedEMA

B_CLIP = 2.0
M_GRID = 10
ETA = 1.0
ALPHA_SHARE = 0.02


class FixedShare:
    def __init__(self, K=2, eta=1.0, alpha=0.02):
        self.w = np.full(K, 1.0 / K); self.eta = eta; self.alpha = alpha; self.K = K
    def weights(self):
        return self.w
    def update(self, losses):
        v = self.w * np.exp(-self.eta * np.clip(losses, 0, 10))
        v = v / (v.sum() + 1e-300)
        self.w = (1 - self.alpha) * v + self.alpha / self.K


class InterleavedFixedShareGate:
    """Fixed-Share over the gate grid, one instance per delayed subsequence
    (round t uses subsequence t mod (D+1); losses of round s revealed and
    applied when the forecast matures). Action = weight-averaged gate."""
    def __init__(self, D, M=M_GRID, eta=ETA, alpha=ALPHA_SHARE):
        self.gs = np.linspace(0.0, 1.0, M + 1)
        self.D = D; self.eta = eta; self.alpha = alpha
        self.logw = [np.zeros(M + 1) for _ in range(D + 1)]
        self.t = 0
    def gate(self):
        lw = self.logw[self.t % (self.D + 1)]
        w = np.exp(lw - lw.max()); w /= w.sum()
        return float(w @ self.gs)
    def step(self):
        self.t += 1
    def update(self, s_round, ee, ec):
        # Jensen surrogate losses of every grid gate at matured round s_round
        L = np.clip((1 - self.gs) * ee + self.gs * ec, 0, B_CLIP)
        sub = s_round % (self.D + 1)
        lw = self.logw[sub] - self.eta * L
        w = np.exp(lw - lw.max()); w /= w.sum()
        w = (1 - self.alpha) * w + self.alpha / len(self.gs)
        self.logw[sub] = np.log(w + 1e-300)


def run_eval(models, data, nva, nte, dev, mode, strength, seed, delay=0, stride=1):
    m_endo, m_cov, m_drop = models
    n_cov = data.shape[1] - 1
    te = make_windows(len(data), SEQ, PRED, nva, nte)[::stride]
    rng = np.random.RandomState(1000 + seed)
    ema_e, ema_c = MaturedEMA(), MaturedEMA()
    ema_pc = MaturedEMA(dims=n_cov)
    fs = FixedShare(K=2)
    D = PRED + delay
    fsg = InterleavedFixedShareGate(D)
    fsgk = InterleavedFixedShareGate(D)
    keys = ["endo", "exodrop", "r1", "fs", "fsg", "fsg_keep"]
    errs = {k: [] for k in keys}
    pending = []
    with torch.no_grad():
        for ti, s in enumerate(te):
            while pending and pending[0][0] <= s:
                _, s0, r0, pe0, pd0, pk0, pj0 = pending.pop(0)
                y0 = data[s0:s0 + PRED, -1]
                ee = float(((pe0 - y0) ** 2).mean()); ec = float(((pd0 - y0) ** 2).mean())
                ek = float(((pk0 - y0) ** 2).mean())
                ema_e.update(ee); ema_c.update(ec)
                ema_pc.update(np.array([float(((pj0[j] - y0) ** 2).mean()) for j in range(n_cov)]))
                fs.update(np.array([ee, ec]))
                fsg.update(r0, ee, ec)
                fsgk.update(r0, ee, ek)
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
            w = fs.weights()
            p_fs = w[0] * pe + w[1] * pdp
            g_fsg = fsg.gate()
            p_fsg = (1 - g_fsg) * pe + g_fsg * pdp
            g_fsgk = fsgk.gate()
            p_fsgk = (1 - g_fsgk) * pe + g_fsgk * p_keep
            fsg.step(); fsgk.step()
            for k, p in {"endo": pe, "exodrop": pdp, "r1": p_r1, "fs": p_fs,
                         "fsg": p_fsg, "fsg_keep": p_fsgk}.items():
                errs[k].append(float(((p - y) ** 2).mean()))
            pending.append((s + PRED + delay, s, ti, pe, pdp, p_keep, pj))
    return {k: float(np.mean(v)) for k, v in errs.items()}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="*", default=MARKETS)
    ap.add_argument("--backbone", default="mlp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results13")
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
                rec["grid"][key] = run_eval(models, data, nva, nte, dev, mode, st, seed)
                print(mk, args.backbone, seed, key,
                      {k: round(v, 4) for k, v in rec["grid"][key].items()}, flush=True)
            with open(fp, "w") as f:
                json.dump(rec, f, indent=1)
            print("saved", fp, flush=True)


if __name__ == "__main__":
    main()
