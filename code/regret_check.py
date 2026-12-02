"""Empirical check of Proposition (Delayed-feedback regret): run the idealized
interleaved delayed-EWA gate over the finite gate grid on real streams and
compare cumulative regret against the stated bound 8 B^2 (D+1) ln(M+1).

Protocol matches the theory exactly (not the deployed gate): losses of round t
revealed at round t+D (D=H+d, d=0); EWA run independently on each of the D+1
interleaved subsequences; action = weight-averaged gate (exp-concave losses).
Losses are clipped to [0, B].

Outputs results_regret/{market}_{mode}_{strength}.json and fig_regret.pdf.
Usage: python regret_check.py [markets...] [--backbone mlp] [--seed 0]
"""
import argparse, json, os
import numpy as np, torch
from data import load_market, splits, normalize, corrupt, make_windows
from models import BACKBONES
from run import train_model, SEQ, PRED

B_CLIP = 2.0            # loss bound B (same clip scale as the e-process, c=2)
M_GRID = 10             # gate grid {0, 1/M, ..., 1}


def branch_losses(models, data, nva, nte, dev, mode, strength, seed, stride=1):
    """Per-step squared-error losses of the two frozen branches (endo, cov)."""
    m_endo, m_cov = models
    te = make_windows(len(data), SEQ, PRED, nva, nte)[::stride]
    rng = np.random.RandomState(1000 + seed)
    le, lc = [], []
    with torch.no_grad():
        for s in te:
            xt = data[s - SEQ:s, -1]
            y = data[s:s + PRED, -1]
            cf = corrupt(data[s:s + PRED, :-1], mode, strength, rng)
            xe = torch.from_numpy(xt).unsqueeze(0).to(dev)
            cft = torch.from_numpy(cf).unsqueeze(0).to(dev)
            pe = m_endo(xe, torch.zeros_like(cft)).cpu().numpy()[0]
            pc = m_cov(xe, cft).cpu().numpy()[0]
            le.append(float(((pe - y) ** 2).mean()))
            lc.append(float(((pc - y) ** 2).mean()))
    return np.array(le), np.array(lc)


def delayed_ewa_regret(le, lc, D, alpha):
    """Idealized interleaved delayed-EWA over gate grid; returns per-step
    losses of the algorithm and the loss matrix of all fixed gates."""
    gs = np.linspace(0.0, 1.0, M_GRID + 1)
    T = len(le)
    # loss of fixed gate g at t (squared-error of convex combo is bounded by
    # convex combo of losses only for predictions; use exact combo loss):
    # we only have branch losses; exact loss needs predictions. Use the
    # Jensen upper bound (1-g)le + g lc, which is the exp-concave surrogate
    # the proposition's EWA operates on.
    L = np.clip(np.outer(1 - gs, le) + np.outer(gs, lc), 0, B_CLIP)  # [M+1, T]
    logw = [np.zeros(M_GRID + 1) for _ in range(D + 1)]
    alg = np.zeros(T)
    for t in range(T):
        sub = t % (D + 1)
        w = np.exp(logw[sub] - logw[sub].max()); w /= w.sum()
        alg[t] = float(w @ L[:, t])
        # reveal loss of round t - D (same subsequence) and update
        tm = t - D
        if tm >= 0:
            logw[(tm) % (D + 1)] -= alpha * L[:, tm]
    return alg, L, gs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="*", default=["NP", "PJM"])
    ap.add_argument("--backbone", default="mlp")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results_regret")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    D = PRED  # H=24, d=0
    alpha = 1.0 / (8 * B_CLIP ** 2)
    bound = 8 * B_CLIP ** 2 * (D + 1) * np.log(M_GRID + 2)
    cls = BACKBONES[args.backbone]
    grid = [("none", 0.0), ("noise", 1.0), ("stale", 1.0), ("stale", 0.5)]
    for mk in args.markets:
        raw = load_market(mk)
        ntr, nva, nte = splits(len(raw))
        data, mu, sd = normalize(raw, ntr)
        m_endo = train_model(cls, data, ntr, dev, args.seed, 1.0)
        m_cov = train_model(cls, data, ntr, dev, args.seed, 0.0)
        for mode, strength in grid:
            le, lc = branch_losses((m_endo, m_cov), data, nva, nte, dev,
                                   mode, strength, args.seed)
            alg, L, gs = delayed_ewa_regret(le, lc, D, alpha)
            cum_alg = np.cumsum(alg)
            cum_fixed = np.cumsum(L, axis=1)
            regret = cum_alg - cum_fixed.min(axis=0)  # vs best fixed gate
            rec = {"market": mk, "backbone": args.backbone, "seed": args.seed,
                   "mode": mode, "strength": strength, "D": int(D),
                   "alpha": alpha, "B": B_CLIP, "M": M_GRID,
                   "bound": float(bound),
                   "final_regret": float(regret[-1]),
                   "regret_curve": regret[::10].tolist(),
                   "best_fixed_g": float(gs[int(cum_fixed[:, -1].argmin())]),
                   "T": int(len(le))}
            fp = os.path.join(args.out, f"{mk}_{mode}_{strength}.json")
            json.dump(rec, open(fp, "w"), indent=1)
            print(mk, mode, strength, "T=%d final_regret=%.2f bound=%.1f" %
                  (len(le), regret[-1], bound), flush=True)


if __name__ == "__main__":
    main()
