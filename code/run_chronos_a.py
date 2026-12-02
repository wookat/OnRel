"""Paper A foundation-model cell: frozen Chronos-T5-small zero-shot as the
ENDOGENOUS branch f_e; the covariate branch f_c stays the dropout-trained MLP.
OnRel-S gate/masks run on top exactly as for trained backbones (matured
feedback only). Chronos predictions depend only on the target history, so they
are computed once per market and reused across the corruption grid.

Writes results_chronos_a/{market}_chronos_s{seed}.json with the same schema as
the main runs (methods: endo, exodrop, r1) plus per-window npz for eproc.
Usage:
  python run_chronos_a.py PJM --seeds 0 1 2 [--out results_chronos_a]
"""
import argparse, json, os, sys
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_market, splits, normalize, corrupt, CORRUPTIONS, make_windows
from models import BACKBONES
from run import train_model, SEQ, PRED
from methods import MaturedEMA

CHRONOS_DIR = os.environ.get(
    "CHRONOS_DIR",
    "~/project/tsf-paper/paper-b/chronos_job/chronos-t5-small")


def chronos_forecasts(data, te, dev, num_samples=8, batch=64, seed=0):
    """Zero-shot Chronos median forecasts for all test origins. [N, PRED]"""
    from chronos import ChronosPipeline
    pipe = ChronosPipeline.from_pretrained(
        CHRONOS_DIR, device_map=dev, torch_dtype=torch.float32)
    torch.manual_seed(seed)
    out = np.zeros((len(te), PRED), dtype=np.float32)
    for i in range(0, len(te), batch):
        idx = te[i:i + batch]
        ctx = torch.stack([torch.from_numpy(data[s - SEQ:s, -1]) for s in idx])
        fc = pipe.predict(ctx, PRED, num_samples=num_samples,
                          limit_prediction_length=False)      # [B, S, H]
        out[i:i + len(idx)] = fc.median(dim=1).values.cpu().numpy()
    return out


def evaluate(pe_all, m_drop, data, nva, nte, dev, mode, strength, seed):
    n_cov = data.shape[1] - 1
    te = make_windows(len(data), SEQ, PRED, nva, nte)
    rng = np.random.RandomState(1000 + seed)
    ema_e, ema_c = MaturedEMA(), MaturedEMA()
    ema_pc = MaturedEMA(dims=n_cov)
    pending = []
    errs = {k: [] for k in ["endo", "exodrop", "r1"]}
    with torch.no_grad():
        for wi, s in enumerate(te):
            while pending and pending[0][0] <= s:
                _, s0, pe0, pd0, pj0 = pending.pop(0)
                y0 = data[s0:s0 + PRED, -1]
                ema_e.update(float(((pe0 - y0) ** 2).mean()))
                ema_c.update(float(((pd0 - y0) ** 2).mean()))
                ema_pc.update(np.array([float(((pj0[j] - y0) ** 2).mean())
                                        for j in range(n_cov)]))
            xt_np = data[s - SEQ:s, -1]; y = data[s:s + PRED, -1]
            cf_obs = corrupt(data[s:s + PRED, :-1], mode, strength, rng)
            xt = torch.from_numpy(xt_np).unsqueeze(0).to(dev)
            pe = pe_all[wi]
            pdp = m_drop(xt, torch.from_numpy(cf_obs).unsqueeze(0).to(dev))[0].cpu().numpy()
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
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results_chronos_a")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    for mk in args.markets:
        raw = load_market(mk)
        ntr, nva, nte = splits(len(raw))
        data, mu, sd = normalize(raw, ntr)
        te = make_windows(len(data), SEQ, PRED, nva, nte)
        pe_all = chronos_forecasts(data, te, str(dev), seed=0)
        np.save(os.path.join(args.out, f"{mk}_chronos_fe.npy"), pe_all)
        for seed in args.seeds:
            torch.manual_seed(seed); np.random.seed(seed)
            m_drop = train_model(BACKBONES["mlp"], data, ntr, dev,
                                 seed=seed, dropout=0.3)
            res = {}
            for mode, strength in CORRUPTIONS:
                key = f"{mode}_{strength}"
                res[key] = evaluate(pe_all, m_drop, data, nva, nte, dev,
                                    mode, strength, seed)
                print(mk, seed, key, res[key], flush=True)
            with open(os.path.join(args.out, f"{mk}_chronos_s{seed}.json"), "w") as f:
                json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
