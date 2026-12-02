"""P0-E3: OneNet-style online combination baseline (frozen branches).

OneNet (Zhang et al., NeurIPS'23) combines two online-updated branches with
feedback-driven weights (EGD/OCP). Here both branches are FROZEN (endo,
dropout-trained cov), matching our protocol: only the combination weights
adapt, updated exclusively on matured feedback -- an EGD (exponentiated
gradient) combination layer, per-horizon, over the two branches.

  w_{t+1,h,i} \propto w_{t,h,i} * exp(-eta * grad_{h,i}),
  grad_{h,i} = 2 (comb_h - y_h) * p_{i,h}   (matured windows only)

Full corruption grid, five EPF markets, MLP, 3 seeds -> results_onenet/.
"""
import json, os
import numpy as np, torch
from data import load_market, splits, normalize, corrupt, CORRUPTIONS, make_windows, MARKETS
from models import BACKBONES
from run import train_model, SEQ, PRED


def evaluate_onenet(models, data, nva, nte, dev, mode, strength, seed,
                    eta=0.05, delay=0):
    m_endo, m_drop = models
    te = make_windows(len(data), SEQ, PRED, nva, nte)
    rng = np.random.RandomState(1000 + seed)
    W = np.full((PRED, 2), 0.5)                     # per-horizon simplex weights
    pending = []
    errs = {k: [] for k in ["endo", "exodrop", "onenet"]}
    with torch.no_grad():
        for s in te:
            while pending and pending[0][0] <= s:
                _, s0, pe0, pd0, w0 = pending.pop(0)
                y0 = data[s0:s0 + PRED, -1]
                comb = w0[:, 0] * pe0 + w0[:, 1] * pd0
                resid = 2.0 * (comb - y0)
                grad = np.stack([resid * pe0, resid * pd0], axis=1)   # [H,2]
                Wn = W * np.exp(-eta * np.clip(grad, -10, 10))
                W[:] = Wn / Wn.sum(axis=1, keepdims=True)
            xt_np = data[s - SEQ:s, -1]; y = data[s:s + PRED, -1]
            cf_obs = corrupt(data[s:s + PRED, :-1], mode, strength, rng)
            xt = torch.from_numpy(xt_np).unsqueeze(0).to(dev)
            cft = torch.from_numpy(cf_obs).unsqueeze(0).to(dev)
            pe = m_endo(xt, torch.zeros_like(cft))[0].cpu().numpy()
            pdp = m_drop(xt, cft)[0].cpu().numpy()
            p_on = W[:, 0] * pe + W[:, 1] * pdp
            for k, p in {"endo": pe, "exodrop": pdp, "onenet": p_on}.items():
                errs[k].append(float(((p - y) ** 2).mean()))
            pending.append((s + PRED + delay, s, pe, pdp, W.copy()))
    return {k: float(np.mean(v)) for k, v in errs.items()}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="*", default=MARKETS)
    ap.add_argument("--backbone", default="mlp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("results_onenet", exist_ok=True)
    cls = BACKBONES[args.backbone]
    for mk in (args.markets or MARKETS):
        raw = load_market(mk)
        ntr, nva, nte = splits(len(raw))
        data, mu, sd = normalize(raw, ntr)
        for seed in args.seeds:
            fp = f"results_onenet/{mk}_{args.backbone}_s{seed}.json"
            if os.path.exists(fp):
                print("skip", fp, flush=True); continue
            models = (train_model(cls, data, ntr, dev, seed, 1.0),
                      train_model(cls, data, ntr, dev, seed, 0.3))
            rec = {"market": mk, "backbone": args.backbone, "seed": seed, "grid": {}}
            for mode, st in CORRUPTIONS:
                key = f"{mode}_{st}"
                rec["grid"][key] = evaluate_onenet(models, data, nva, nte, dev, mode, st, seed)
                print(mk, args.backbone, seed, key,
                      {k: round(v, 4) for k, v in rec["grid"][key].items()}, flush=True)
            with open(fp, "w") as f:
                json.dump(rec, f, indent=1)
            print("saved", fp, flush=True)


if __name__ == "__main__":
    main()
