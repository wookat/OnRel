"""Paper A Run 7: TTA baselines TAFAS and PROCEED (faithful reimplementations adapted
to the covariate-corruption streaming setting) vs. our gates, on the EPF corruption grid.

TAFAS (Kim et al., AAAI'25): gated calibration modules (GCM) on model input (target
history) and output, adapted online by SGD on ground truth as it matures; period-aligned
adaptation (with H=24 and hourly data the FFT period is 24, so partial-horizon GT
coincides with matured GT -- adaptation is therefore leakage-free here by construction).
Backbone params frozen; only calibration params adapt.

PROCEED (Zhao & Shen, KDD'25) - lite: proactive adaptation. A drift encoder maps the
gap between recent (matured) input statistics and training statistics to a low-rank
output correction, applied BEFORE the ground truth of the current window is seen.
Generator is pre-trained on the validation stream, then updated online on matured
windows only. Zero-initialized gating for safety, as in the original.

Both wrap the strongest static baseline (exodrop-trained covariate model).
Usage: python run7.py [market ...] [--seeds 0 1 2] [--out results7]
"""
import argparse, json, os
import numpy as np, torch, torch.nn as nn
from data import load_market, splits, normalize, corrupt, CORRUPTIONS, make_windows, MARKETS
from models import BACKBONES

SEQ, PRED = 168, 24


class GCM(nn.Module):
    """Gated calibration module (TAFAS), var_wise on a single channel."""
    def __init__(self, window_len, gating_init=0.01):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(window_len, window_len))
        self.bias = nn.Parameter(torch.zeros(window_len))
        self.gating = nn.Parameter(gating_init * torch.ones(1))
    def forward(self, x):                      # x [B, L]
        return x + torch.tanh(self.gating) * (x @ self.weight + self.bias)


class TAFASWrap:
    def __init__(self, model, dev, lr=1e-4, steps=1):
        self.model = model
        self.in_cali = GCM(SEQ).to(dev)
        self.out_cali = GCM(PRED).to(dev)
        self.opt = torch.optim.Adam(list(self.in_cali.parameters())
                                    + list(self.out_cali.parameters()), lr=lr)
        self.steps = steps
    def predict(self, xt, cft):
        with torch.no_grad():
            return self.out_cali(self.model(self.in_cali(xt), cft))
    def adapt(self, xt, cft, y):
        for _ in range(self.steps):
            pred = self.out_cali(self.model(self.in_cali(xt), cft))
            loss = ((pred - y) ** 2).mean()
            self.opt.zero_grad(); loss.backward(); self.opt.step()


class ProceedLite(nn.Module):
    """Drift-conditioned low-rank output correction, zero-gated."""
    def __init__(self, n_cov, dev, rank=8, lr=3e-4):
        super().__init__()
        d_drift = 2 + 2 * n_cov               # target mu/sd shift + per-cov mu/sd shift
        self.enc = nn.Sequential(nn.Linear(d_drift, 32), nn.ReLU(), nn.Linear(32, rank))
        self.dec = nn.Linear(rank, PRED)
        self.gating = nn.Parameter(0.01 * torch.ones(1))
        self.to(dev)
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)
    def correction(self, drift):               # drift [B, d]
        return torch.tanh(self.gating) * self.dec(self.enc(drift))
    def adapt(self, base_pred, drift, y):
        loss = (((base_pred + self.correction(drift)) - y) ** 2).mean()
        self.opt.zero_grad(); loss.backward(); self.opt.step()


def drift_vec(xt_np, cf_obs, tr_stats):
    t_mu, t_sd, c_mu, c_sd = tr_stats
    v = [xt_np.mean() - t_mu, xt_np.std() - t_sd]
    v += list(cf_obs.mean(0) - c_mu) + list(cf_obs.std(0) - c_sd)
    return np.asarray(v, dtype=np.float32)


def evaluate(models, data, ntr, nva, nte, dev, mode, strength, seed):
    m_endo, m_drop = models
    n_cov = data.shape[1] - 1
    rng = np.random.RandomState(1000 + seed)
    torch.manual_seed(seed)
    tafas = TAFASWrap(m_drop, dev)
    proceed = ProceedLite(n_cov, dev)
    tr_stats = (float(data[:ntr, -1].mean()), float(data[:ntr, -1].std()),
                data[:ntr, :-1].mean(0), data[:ntr, :-1].std(0))
    # PROCEED pre-training pass on the (clean) validation stream, streaming order
    va = make_windows(len(data), SEQ, PRED, ntr, nva - PRED)
    with torch.enable_grad():
        for s in va[:: max(1, len(va) // 400)]:
            xt_np = data[s - SEQ:s, -1]
            cf = data[s:s + PRED, :-1]
            xt = torch.from_numpy(xt_np).unsqueeze(0).to(dev)
            cft = torch.from_numpy(cf).unsqueeze(0).to(dev)
            y = torch.from_numpy(data[s:s + PRED, -1]).unsqueeze(0).to(dev)
            with torch.no_grad():
                bp = m_drop(xt, cft)
            dv = torch.from_numpy(drift_vec(xt_np, cf, tr_stats)).unsqueeze(0).to(dev)
            proceed.adapt(bp, dv, y)
    te = make_windows(len(data), SEQ, PRED, nva, nte)
    pending = []
    errs = {k: [] for k in ["endo", "exodrop", "tafas", "proceed"]}
    for s in te:
        while pending and pending[0][0] <= s:
            _, s0, x0, c0, d0 = pending.pop(0)
            y0 = torch.from_numpy(data[s0:s0 + PRED, -1]).unsqueeze(0).to(dev)
            tafas.adapt(x0, c0, y0)
            with torch.no_grad():
                bp0 = m_drop(x0, c0)
            proceed.adapt(bp0, d0, y0)
        xt_np = data[s - SEQ:s, -1]; y = data[s:s + PRED, -1]
        cf_obs = corrupt(data[s:s + PRED, :-1], mode, strength, rng)
        xt = torch.from_numpy(xt_np).unsqueeze(0).to(dev)
        cft = torch.from_numpy(cf_obs).unsqueeze(0).to(dev)
        dv = torch.from_numpy(drift_vec(xt_np, cf_obs, tr_stats)).unsqueeze(0).to(dev)
        with torch.no_grad():
            pe = m_endo(xt, torch.zeros_like(cft))[0].cpu().numpy()
            pd = m_drop(xt, cft)[0].cpu().numpy()
            pt = tafas.predict(xt, cft)[0].cpu().numpy()
            pp = (m_drop(xt, cft) + proceed.correction(dv))[0].cpu().numpy()
        for k, p in {"endo": pe, "exodrop": pd, "tafas": pt, "proceed": pp}.items():
            errs[k].append(float(((p - y) ** 2).mean()))
        pending.append((s + PRED, s, xt, cft, dv))
    return {k: float(np.mean(v)) for k, v in errs.items()}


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("markets", nargs="*", default=MARKETS)
    ap.add_argument("--backbone", default="mlp")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="results7")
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
                      train_model(cls, data, ntr, dev, seed, 0.3))
            rec = {"market": mk, "backbone": args.backbone, "seed": seed, "grid": {}}
            for mode, st in CORRUPTIONS:
                key = f"{mode}_{st}"
                rec["grid"][key] = evaluate(models, data, ntr, nva, nte, dev, mode, st, seed)
                print(mk, args.backbone, seed, key, rec["grid"][key], flush=True)
            with open(fp, "w") as f:
                json.dump(rec, f, indent=1)
            print("saved", fp, flush=True)


if __name__ == "__main__":
    main()
