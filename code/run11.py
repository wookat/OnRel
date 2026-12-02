"""A-P1a: longer horizon H=168 (weekly), linear + MLP backbones, EPF grid.
Same protocol as run2/run10 but PRED=168; corruption grid unchanged (lag_24 is
now a genuine misalignment inside the window rather than a full-window shift).
Methods: endo, exodrop, r1.
"""
import json, os
import numpy as np, torch
from data import load_market, splits, normalize, corrupt, CORRUPTIONS, make_windows, MARKETS
from models import BACKBONES
from methods import MaturedEMA

SEQ, PRED = 336, 168


def train_model_h(cls, data, ntr, dev, seed, dropout, epochs=8, bs=128, lr=1e-3):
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


def evaluate_h(models, data, nva, nte, dev, mode, strength, seed, stride=4):
    m_endo, m_drop = models
    n_cov = data.shape[1] - 1
    te = make_windows(len(data), SEQ, PRED, nva, nte)[::stride]
    rng = np.random.RandomState(1000 + seed)
    ema_e, ema_c = MaturedEMA(), MaturedEMA()
    ema_pc = MaturedEMA(dims=n_cov)
    pending = []
    errs = {k: [] for k in ["endo", "exodrop", "r1"]}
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
            e_e, e_c = ema_e.value()[0], ema_c.value()[0]
            g = e_e / (e_e + e_c + 1e-12)
            keep = ema_pc.value() <= e_e * 1.05
            cf_m = cf_obs * keep[None, :].astype(np.float32)
            p_keep = m_drop(xt, torch.from_numpy(cf_m).unsqueeze(0).to(dev))[0].cpu().numpy()
            p_r1 = (1 - g) * pe + g * p_keep
            for k, p in {"endo": pe, "exodrop": pdp, "r1": p_r1}.items():
                errs[k].append(float(((p - y) ** 2).mean()))
            pending.append((s + PRED, s, pe, pdp, pj))
    return {k: float(np.mean(v)) for k, v in errs.items()}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="*", default=MARKETS)
    ap.add_argument("--backbone", default="linear")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results11")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    cls = BACKBONES[args.backbone]
    for mk in (args.markets or MARKETS):
        raw = load_market(mk)
        ntr, nva, nte = splits(len(raw))
        data, mu, sd = normalize(raw, ntr)
        for seed in args.seeds:
            fp = f"{args.out}/{mk}_{args.backbone}_s{seed}.json"
            if os.path.exists(fp):
                print("skip", fp, flush=True); continue
            models = (train_model_h(cls, data, ntr, dev, seed, 1.0),
                      train_model_h(cls, data, ntr, dev, seed, 0.3))
            rec = {"market": mk, "backbone": args.backbone, "seed": seed,
                   "seq": SEQ, "pred": PRED, "grid": {}}
            for mode, st in CORRUPTIONS:
                key = f"{mode}_{st}"
                rec["grid"][key] = evaluate_h(models, data, nva, nte, dev, mode, st, seed)
                print(mk, args.backbone, seed, key,
                      {k: round(v, 4) for k, v in rec["grid"][key].items()}, flush=True)
            with open(fp, "w") as f:
                json.dump(rec, f, indent=1)
            print("saved", fp, flush=True)


if __name__ == "__main__":
    main()
