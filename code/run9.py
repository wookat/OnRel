"""Run 9: trivial online switch baseline (follow-the-leader between endo and drop
branch on matured EMA errors, hard selection) alongside the convex gates.
Same matured-feedback protocol as run.py.
Resumable: results saved per-config JSON; existing files skipped.
Usage: python run.py [market ...] [--backbone linear|mlp|tide] [--seeds 0 1 2]
"""
import argparse, json, os, sys
import numpy as np, torch
from data import load_market, splits, normalize, corrupt, CORRUPTIONS, make_windows, MARKETS
from models import BACKBONES
from methods import MaturedEMA, drift_features, R2Head

SEQ, PRED = 168, 24

def train_model(cls, data, ntr, dev, seed, dropout, epochs=8, bs=128, lr=1e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    n_cov = data.shape[1] - 1
    m = cls(SEQ, PRED, n_cov).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    idx = make_windows(len(data), SEQ, PRED, 0, ntr)
    for ep in range(epochs):
        perm = np.random.permutation(len(idx))
        for b in range(0, len(perm), bs):
            ii = [idx[j] for j in perm[b:b + bs]]
            xt = torch.stack([torch.from_numpy(data[s - SEQ:s, -1]) for s in ii]).to(dev)
            cf = torch.stack([torch.from_numpy(data[s:s + PRED, :-1]) for s in ii]).to(dev)
            y = torch.stack([torch.from_numpy(data[s:s + PRED, -1]) for s in ii]).to(dev)
            if dropout >= 1.0:
                cf = torch.zeros_like(cf)
            elif dropout > 0:
                mask = (torch.rand(cf.shape[0], 1, cf.shape[2], device=dev) > dropout).float()
                cf = cf * mask
            loss = ((m(xt, cf) - y) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m

def evaluate(models, data, nva, nte, dev, mode, strength, seed):
    m_endo, m_cov, m_drop = models
    n_cov = data.shape[1] - 1
    te = make_windows(len(data), SEQ, PRED, nva, nte)
    rng = np.random.RandomState(1000 + seed)
    ema_e, ema_c = MaturedEMA(), MaturedEMA()
    ema_pc = MaturedEMA(dims=n_cov)          # per-covariate: error of drop-model with cov j masked-in
    r2 = R2Head(n_cov)
    pending = []
    methods = ["endo", "exodrop", "switch", "switch_keep", "r0", "r1", "oracle"]
    errs = {k: [] for k in methods}
    cov_mu = np.zeros(n_cov, dtype=np.float32); cov_sd = np.ones(n_cov, dtype=np.float32)
    with torch.no_grad():
        for s in te:
            while pending and pending[0][0] <= s:
                _, s0, pe0, pc0, x0, g0, pj0 = pending.pop(0)
                y0 = data[s0:s0 + PRED, -1]
                ee = float(((pe0 - y0) ** 2).mean()); ec = float(((pc0 - y0) ** 2).mean())
                ema_e.update(ee); ema_c.update(ec)
                ema_pc.update(np.array([float(((pj0[j] - y0) ** 2).mean()) for j in range(n_cov)]))
                r2.update(x0, g0, ee, ec)
            xt_np = data[s - SEQ:s, -1]; y = data[s:s + PRED, -1]
            cf_true = data[s:s + PRED, :-1]
            cf_obs = corrupt(cf_true, mode, strength, rng)
            xt = torch.from_numpy(xt_np).unsqueeze(0).to(dev)
            cft = torch.from_numpy(cf_obs).unsqueeze(0).to(dev)
            z = torch.zeros_like(cft)
            pe = m_endo(xt, z)[0].cpu().numpy()
            pc = m_cov(xt, cft)[0].cpu().numpy()
            pdp = m_drop(xt, cft)[0].cpu().numpy()
            # impute_ff: replace all-zero (missing) covariates by last history value
            cf_imp = cf_obs.copy()
            dead = np.abs(cf_imp).sum(0) < 1e-8
            if dead.any():
                cf_imp[:, dead] = data[s - 1, :-1][dead]
            pimp = m_cov(xt, torch.from_numpy(cf_imp).unsqueeze(0).to(dev))[0].cpu().numpy()
            # r1: per-covariate leave-one-in predictions with drop model
            pj = []
            for j in range(n_cov):
                cfj = np.zeros_like(cf_obs); cfj[:, j] = cf_obs[:, j]
                pj.append(m_drop(xt, torch.from_numpy(cfj).unsqueeze(0).to(dev))[0].cpu().numpy())
            e_e, e_c = ema_e.value()[0], ema_c.value()[0]
            g0v = e_e / (e_e + e_c + 1e-12)
            p_r0 = (1 - g0v) * pe + g0v * pdp
            # r1: mask unreliable covariates (per-cov error worse than endo), regate
            keep = ema_pc.value() <= e_e * 1.05
            cf_m = cf_obs * keep[None, :].astype(np.float32)
            p_keep = m_drop(xt, torch.from_numpy(cf_m).unsqueeze(0).to(dev))[0].cpu().numpy()
            p_r1 = (1 - g0v) * pe + g0v * p_keep
            # r2: instance gate from drift features
            feats = drift_features(cf_obs, cov_mu, cov_sd, data[s - 1, :-1])
            g2, x2 = r2.gate(feats)
            p_r2 = (1 - g2) * pe + g2 * pdp
            # trivial switch: hard follow-the-leader on matured EMAs
            p_sw = pe if e_e <= e_c else pdp
            p_swk = pe if e_e <= e_c else p_keep
            # oracle upper bound
            a = np.clip(((y - pe) @ (pdp - pe)) / (((pdp - pe) ** 2).sum() + 1e-12), 0, 1)
            p_or = (1 - a) * pe + a * pdp
            for k, p in {"endo": pe, "exodrop": pdp, "switch": p_sw, "switch_keep": p_swk,
                         "r0": p_r0, "r1": p_r1, "oracle": p_or}.items():
                errs[k].append(float(((p - y) ** 2).mean()))
            pending.append((s + PRED, s, pe, pdp, x2, g2, pj))
    return {k: float(np.mean(v)) for k, v in errs.items()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="*", default=MARKETS)
    ap.add_argument("--backbone", default="linear")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results9")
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
                rec["grid"][key] = evaluate(models, data, nva, nte, dev, mode, st, seed)
                print(mk, args.backbone, seed, key, rec["grid"][key], flush=True)
            with open(fp, "w") as f:
                json.dump(rec, f, indent=1)
            print("saved", fp, flush=True)

if __name__ == "__main__":
    main()
