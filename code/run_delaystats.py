"""P1: quantitative gate reaction/recovery delay statistics.

Reuses the mechanism protocol (noise sigma=1.5 ON in the middle third of the
test stream) across all five EPF markets x 3 seeds (MLP). For each run,
computes from the raw gate trace (24h moving average):
  reaction delay  = hours from corruption onset until the gate first drops
                    below the midpoint between its clean-phase mean and its
                    corrupted-phase mean;
  recovery delay  = hours from corruption end until the gate first rises
                    back above that midpoint.
Outputs DELAY_STATS.txt with per-run values and the median/IQR.
"""
import json
import numpy as np, torch
from data import load_market, splits, normalize, make_windows, MARKETS
from models import BACKBONES
from run import train_model, SEQ, PRED
from methods import MaturedEMA


def trace_run(mk, seed, dev, backbone="mlp"):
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
    gate = []
    with torch.no_grad():
        for i, s in enumerate(te):
            while pending and pending[0][0] <= s:
                _, s0, pe0, pd0 = pending.pop(0)
                y0 = data[s0:s0 + PRED, -1]
                ema_e.update(float(((pe0 - y0) ** 2).mean()))
                ema_c.update(float(((pd0 - y0) ** 2).mean()))
            cf = data[s:s + PRED, :-1].copy()
            if lo <= i < hi:
                cf += rng.normal(0, 1.5, cf.shape).astype(np.float32)
            xt = torch.from_numpy(data[s - SEQ:s, -1]).unsqueeze(0).to(dev)
            cft = torch.from_numpy(cf).unsqueeze(0).to(dev)
            pe = m_endo(xt, torch.zeros_like(cft))[0].cpu().numpy()
            pd = m_drop(xt, cft)[0].cpu().numpy()
            e_e, e_c = ema_e.value()[0], ema_c.value()[0]
            gate.append(e_e / (e_e + e_c + 1e-12))
            pending.append((s + PRED, s, pe, pd))
    return np.asarray(gate), lo, hi


def delays(gate, lo, hi, k=24):
    g = np.convolve(gate, np.ones(k) / k, "same")
    clean_mean = g[k:lo].mean()
    corr_mean = g[lo + k:hi].mean()
    mid = 0.5 * (clean_mean + corr_mean)
    react = next((i for i in range(lo, hi) if g[i] < mid), None)
    recov = next((i for i in range(hi, len(g)) if g[i] > mid), None)
    return (react - lo if react is not None else None,
            recov - hi if recov is not None else None,
            clean_mean, corr_mean)


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows, reacts, recovs = [], [], []
    for mk in MARKETS:
        for seed in [0, 1, 2]:
            gate, lo, hi = trace_run(mk, seed, dev)
            r1, r2, cm, xm = delays(gate, lo, hi)
            rows.append((mk, seed, r1, r2, cm, xm))
            if r1 is not None: reacts.append(r1)
            if r2 is not None: recovs.append(r2)
            print(mk, seed, "react", r1, "recov", r2,
                  "clean %.3f corr %.3f" % (cm, xm), flush=True)
    with open("DELAY_STATS.txt", "w") as f:
        f.write("Gate reaction/recovery delays (hours), noise sigma=1.5 middle-third regime, MLP\n")
        f.write("market seed react recov clean_gate corr_gate\n")
        for mk, seed, r1, r2, cm, xm in rows:
            f.write("%s %d %s %s %.3f %.3f\n" % (mk, seed, r1, r2, cm, xm))
        f.write("\nreaction: median %.0f h, IQR %.0f-%.0f (n=%d)\n" % (
            np.median(reacts), np.percentile(reacts, 25), np.percentile(reacts, 75), len(reacts)))
        f.write("recovery: median %.0f h, IQR %.0f-%.0f (n=%d)\n" % (
            np.median(recovs), np.percentile(recovs, 25), np.percentile(recovs, 75), len(recovs)))
    print("saved DELAY_STATS.txt")


if __name__ == "__main__":
    main()
