"""Dump one real corrupted-window example (inputs + branch predictions +
gated fusion + truth) from the mechanism experiment, for Figure 2(a)."""
import json
import numpy as np, torch
from data import load_market, splits, normalize, make_windows
from models import BACKBONES
from run import train_model, SEQ, PRED
from methods import MaturedEMA

mk, backbone, seed = "DE", "mlp", 0
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
raw = load_market(mk)
ntr, nva, nte = splits(len(raw))
data, mu, sd = normalize(raw, ntr)
cls = BACKBONES[backbone]
m_endo = train_model(cls, data, ntr, dev, seed, 1.0)
m_drop = train_model(cls, data, ntr, dev, seed, 0.3)
te = make_windows(len(data), SEQ, PRED, nva, nte)
rng = np.random.RandomState(1000 + seed)
lo, hi = len(te) // 3, 2 * len(te) // 3
ema_e, ema_c = MaturedEMA(), MaturedEMA()
pending = []
out = None
with torch.no_grad():
    for i, s in enumerate(te):
        while pending and pending[0][0] <= s:
            _, s0, pe0, pd0 = pending.pop(0)
            y0 = data[s0:s0 + PRED, -1]
            ema_e.update(float(((pe0 - y0) ** 2).mean()))
            ema_c.update(float(((pd0 - y0) ** 2).mean()))
        corrupted = lo <= i < hi
        cf = data[s:s + PRED, :-1].copy()
        cf_clean = cf.copy()
        if corrupted:
            cf += rng.normal(0, 1.5, cf.shape).astype(np.float32)
        xt = torch.from_numpy(data[s - SEQ:s, -1]).unsqueeze(0).to(dev)
        cft = torch.from_numpy(cf).unsqueeze(0).to(dev)
        pe = m_endo(xt, torch.zeros_like(cft))[0].cpu().numpy()
        pd = m_drop(xt, cft)[0].cpu().numpy()
        e_e, e_c = ema_e.value()[0], ema_c.value()[0]
        g = e_e / (e_e + e_c + 1e-12)
        pg = (1 - g) * pe + g * pd
        y = data[s:s + PRED, -1]
        # pick the corrupted window where covariate harm is most visible
        e_fe, e_fc = float(((pe - y) ** 2).mean()), float(((pd - y) ** 2).mean())
        score = e_fc - e_fe
        if lo + 200 <= i < hi and g <= 0.35 and \
                (out is None or score > out["score"]):
            out = {"score": score, "g": float(g),
                   "hist": data[s - SEQ:s, -1].tolist(),
                   "y": y.tolist(),
                   "f_e": pe.tolist(), "f_c": pd.tolist(),
                   "yhat": pg.tolist(),
                   "cov_clean": cf_clean.tolist(),
                   "cov_corr": cf.tolist()}
        pending.append((s + PRED, s, pe, pd))
with open("results_mech/DE_example_window.json", "w") as f:
    json.dump(out, f)
print("g =", out["g"])
