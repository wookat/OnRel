"""Scalar aggregation baselines at the LONG horizon H=168 (the second gap
found in review: r11_lin/ and r11_mlp/ contain only endo/exodrop/r1, so no
scalar aggregator was ever run at the horizon where feedback is most delayed
and stale/lag stop coinciding).

Reuses run11.train_model_h / SEQ / PRED verbatim, so the branches, streams,
stride and matured-feedback protocol are those of the paper's H=168 cells.
Adds on identical streams:
  ogd, ogd_d : projected OGD on the fusion weight (../run_ogd.py)
  egd        : OneNet-style per-horizon EG layer (../run_onenet.py)
  fs, boa, mlpoly, ftl : classical aggregation (../run15_replay.py)

--verify runs run11.evaluate_h on the same models and asserts r1 agrees.
Results -> results11_scalars/{market}_{backbone}_s{seed}.json
"""
import argparse, json, os
import numpy as np, torch
from data import load_market, splits, normalize, corrupt, CORRUPTIONS, make_windows, MARKETS
from models import BACKBONES
from methods import MaturedEMA
import run11
from run11 import SEQ, PRED, train_model_h
from run15_replay import EWA, FixedShare, MLPoly, BOA


def evaluate_h_scalars(models, data, nva, nte, dev, mode, strength, seed, stride=4):
    m_endo, m_drop = models
    n_cov = data.shape[1] - 1
    te = make_windows(len(data), SEQ, PRED, nva, nte)[::stride]
    rng = np.random.RandomState(1000 + seed)
    ema_e, ema_c = MaturedEMA(), MaturedEMA()
    ema_pc = MaturedEMA(dims=n_cov)
    aggs = {"fs": FixedShare(), "boa": BOA(), "mlpoly": MLPoly()}
    W = np.full((PRED, 2), 0.5)
    g_ogd, g_ogdd = 0.5, 0.5
    n_upd = 0
    pending = []
    keys = ["endo", "exodrop", "r1", "ogd", "ogd_d", "egd",
            "fs", "boa", "mlpoly", "ftl"]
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
                     "ftl": pe if e_e <= e_c else pdp}
            for name, a in aggs.items():
                w = a.weights()
                preds[name] = w[0] * pe + w[1] * pdp
            for k in keys:
                errs[k].append(float(((preds[k] - y) ** 2).mean()))
            pending.append((s + PRED, s, pe, pdp, pj, W.copy()))
    return {k: float(np.mean(v)) for k, v in errs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="*", default=MARKETS)
    ap.add_argument("--backbone", default="linear")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results11_scalars")
    ap.add_argument("--verify", action="store_true")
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
            if args.verify:
                a = run11.evaluate_h(models, data, nva, nte, dev, "stale", 1.0, seed)
                b = evaluate_h_scalars(models, data, nva, nte, dev, "stale", 1.0, seed)
                print("VERIFY r1  run11=%.9f  new=%.9f  reldiff=%.2e"
                      % (a["r1"], b["r1"], abs(a["r1"] - b["r1"]) / a["r1"]),
                      flush=True)
                for k in ("endo", "exodrop"):
                    assert abs(a[k] - b[k]) / a[k] < 1e-9, (k, a[k], b[k])
                print("VERIFY endo/exodrop identical: OK", flush=True)
                return
            rec = {"market": mk, "backbone": args.backbone, "seed": seed,
                   "seq": SEQ, "pred": PRED, "grid": {}}
            for mode, st in CORRUPTIONS:
                key = f"{mode}_{st}"
                rec["grid"][key] = evaluate_h_scalars(models, data, nva, nte,
                                                      dev, mode, st, seed)
                print(mk, args.backbone, seed, key,
                      {k: round(v, 4) for k, v in rec["grid"][key].items()},
                      flush=True)
            with open(fp, "w") as f:
                json.dump(rec, f, indent=1)
            print("saved", fp, flush=True)


if __name__ == "__main__":
    main()
