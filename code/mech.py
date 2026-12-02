"""Mechanism experiment: time-varying corruption regime. Corruption (noise sigma=1.5)
is switched ON only during the middle third of the test stream; log the online gate
weight over time to show it tracks the true corruption regime (with maturation lag).
Outputs results_mech/{market}_gate_trace.json (gate, corruption indicator, errors).
"""
import json, os
import numpy as np, torch
from data import load_market, splits, normalize, make_windows
from models import BACKBONES
from run import train_model, SEQ, PRED
from methods import MaturedEMA

def main(mk="NP", backbone="mlp", seed=0):
    seed = int(seed)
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
    trace = {"t": [], "gate": [], "corrupted": [], "err_endo": [], "err_drop": [], "err_gated": []}
    with torch.no_grad():
        for i, s in enumerate(te):
            while pending and pending[0][0] <= s:
                _, s0, pe0, pd0 = pending.pop(0)
                y0 = data[s0:s0 + PRED, -1]
                ema_e.update(float(((pe0 - y0) ** 2).mean()))
                ema_c.update(float(((pd0 - y0) ** 2).mean()))
            corrupted = lo <= i < hi
            cf = data[s:s + PRED, :-1].copy()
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
            trace["t"].append(i); trace["gate"].append(float(g))
            trace["corrupted"].append(int(corrupted))
            trace["err_endo"].append(float(((pe - y) ** 2).mean()))
            trace["err_drop"].append(float(((pd - y) ** 2).mean()))
            trace["err_gated"].append(float(((pg - y) ** 2).mean()))
            pending.append((s + PRED, s, pe, pd))
    os.makedirs("results_mech", exist_ok=True)
    with open(f"results_mech/{mk}_{backbone}_gate_trace.json", "w") as f:
        json.dump(trace, f)
    seg = lambda k, a, b: float(np.mean(trace[k][a:b]))
    print("clean1 gate", seg("gate", 0, lo), "| corrupt gate", seg("gate", lo, hi),
          "| clean2 gate", seg("gate", hi, len(te)))
    print("corrupt-seg MSE endo/drop/gated:",
          seg("err_endo", lo, hi), seg("err_drop", lo, hi), seg("err_gated", lo, hi))

if __name__ == "__main__":
    import sys
    main(*(sys.argv[1:] or []))
