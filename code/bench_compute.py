"""P0-E1: per-origin wall-clock compute cost of each method (DE, MLP, seed 0).

Faithful per-origin work profiles (matching run2.py / run7.py inner loops):
  endo      : 1 forward
  exodrop   : 1 forward
  onrel_s   : matured EMA updates + K probe forwards + pe + p_keep  (K+2 fwd)
  onrel_b   : onrel_s + instance ridge head (features, gate, update)
  tafas     : GCM predict (in/out cali) + 1 matured SGD adapt step (backward)
  proceed   : base forward + drift vec + low-rank correction + matured adapt
Also: K=20 synthetic-covariate variant for the gates (probe cost scales with K).
Output -> BENCH_COMPUTE.txt
"""
import json, time
import numpy as np, torch
from data import load_market, splits, normalize, corrupt, make_windows
from models import BACKBONES
from run import train_model, SEQ, PRED
from methods import MaturedEMA, drift_features
from run2 import RidgeHead
from run7 import TAFASWrap, ProceedLite, drift_vec

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_ORIGINS = 2000
MODE, STRENGTH = "noise", 1.0


def sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize()


def bench(fn, te, warmup=50):
    for s in te[:warmup]:
        fn(s)
    sync()
    t0 = time.perf_counter()
    for s in te[warmup:]:
        fn(s)
    sync()
    return (time.perf_counter() - t0) / (len(te) - warmup) * 1e3  # ms/origin


def profile(data, m_endo, m_drop, label, out):
    n_cov = data.shape[1] - 1
    ntr, nva, nte = splits(len(data))
    te = make_windows(len(data), SEQ, PRED, nva, nte)[:N_ORIGINS]
    rng = np.random.RandomState(1000)

    def inputs(s):
        xt_np = data[s - SEQ:s, -1]
        cf_obs = corrupt(data[s:s + PRED, :-1], MODE, STRENGTH, rng)
        xt = torch.from_numpy(xt_np).unsqueeze(0).to(DEV)
        cft = torch.from_numpy(cf_obs).unsqueeze(0).to(DEV)
        return xt_np, cf_obs, xt, cft

    res = {}

    def f_endo(s):
        _, _, xt, cft = inputs(s)
        with torch.no_grad():
            m_endo(xt, torch.zeros_like(cft))
    res["endo"] = bench(f_endo, te)

    def f_drop(s):
        _, _, xt, cft = inputs(s)
        with torch.no_grad():
            m_drop(xt, cft)
    res["exodrop"] = bench(f_drop, te)

    # OnRel-S: matured updates + probes + masked pass
    ema_e, ema_c, ema_pc = MaturedEMA(), MaturedEMA(), MaturedEMA(dims=n_cov)
    pending = []

    def f_onrel_s(s):
        while pending and pending[0][0] <= s:
            _, s0, pe0, pd0, pj0 = pending.pop(0)
            y0 = data[s0:s0 + PRED, -1]
            ee = float(((pe0 - y0) ** 2).mean()); ec = float(((pd0 - y0) ** 2).mean())
            ema_e.update(ee); ema_c.update(ec)
            ema_pc.update(np.array([float(((pj0[j] - y0) ** 2).mean())
                                    for j in range(n_cov)]))
        _, cf_obs, xt, cft = inputs(s)
        with torch.no_grad():
            pe = m_endo(xt, torch.zeros_like(cft))[0].cpu().numpy()
            pdp = m_drop(xt, cft)[0].cpu().numpy()
            pj = []
            for j in range(n_cov):
                cfj = np.zeros_like(cf_obs); cfj[:, j] = cf_obs[:, j]
                pj.append(m_drop(xt, torch.from_numpy(cfj).unsqueeze(0).to(DEV))[0].cpu().numpy())
            e_e, e_c = ema_e.value()[0], ema_c.value()[0]
            g = e_e / (e_e + e_c + 1e-12)
            keep = ema_pc.value() <= e_e * 1.05
            cf_m = cf_obs * keep[None, :].astype(np.float32)
            m_drop(xt, torch.from_numpy(cf_m).unsqueeze(0).to(DEV))
        pending.append((s + PRED, s, pe, pdp, pj))
    res["onrel_s"] = bench(f_onrel_s, te)

    # OnRel-B: adds instance ridge head on top of OnRel-S work
    ema_e2, ema_c2 = MaturedEMA(), MaturedEMA()
    ema_eh, ema_ch = MaturedEMA(dims=PRED), MaturedEMA(dims=PRED)
    ema_pc2 = MaturedEMA(dims=n_cov)
    ridge = RidgeHead(3 * n_cov)
    cov_mu = np.zeros(n_cov, dtype=np.float32); cov_sd = np.ones(n_cov, dtype=np.float32)
    pending2 = []

    def f_onrel_b(s):
        while pending2 and pending2[0][0] <= s:
            _, s0, pe0, pd0, x0, pj0 = pending2.pop(0)
            y0 = data[s0:s0 + PRED, -1]
            re0 = (pe0 - y0) ** 2; rc0 = (pd0 - y0) ** 2
            ee, ec = float(re0.mean()), float(rc0.mean())
            ema_e2.update(ee); ema_c2.update(ec)
            ema_eh.update(re0); ema_ch.update(rc0)
            ema_pc2.update(np.array([float(((pj0[j] - y0) ** 2).mean())
                                     for j in range(n_cov)]))
            ridge.update(x0, np.clip(ec - ee, -2, 2))
        xt_np, cf_obs, xt, cft = inputs(s)
        with torch.no_grad():
            pe = m_endo(xt, torch.zeros_like(cft))[0].cpu().numpy()
            pdp = m_drop(xt, cft)[0].cpu().numpy()
            pj = []
            for j in range(n_cov):
                cfj = np.zeros_like(cf_obs); cfj[:, j] = cf_obs[:, j]
                pj.append(m_drop(xt, torch.from_numpy(cfj).unsqueeze(0).to(DEV))[0].cpu().numpy())
            e_e = ema_e2.value()[0]
            gh = ema_eh.value() / (ema_eh.value() + ema_ch.value() + 1e-12)
            keep = ema_pc2.value() <= e_e * 1.05
            cf_m = cf_obs * keep[None, :].astype(np.float32)
            m_drop(xt, torch.from_numpy(cf_m).unsqueeze(0).to(DEV))
            feats = drift_features(cf_obs, cov_mu, cov_sd, data[s - 1, :-1]).flatten()
            gi, xg = ridge.gate(feats)
        pending2.append((s + PRED, s, pe, pdp, xg, pj))
    res["onrel_b"] = bench(f_onrel_b, te)

    # TAFAS
    torch.manual_seed(0)
    tafas = TAFASWrap(m_drop, DEV)
    pend_t = []

    def f_tafas(s):
        while pend_t and pend_t[0][0] <= s:
            _, s0, x0, c0 = pend_t.pop(0)
            y0 = torch.from_numpy(data[s0:s0 + PRED, -1]).unsqueeze(0).to(DEV)
            tafas.adapt(x0, c0, y0)
        _, _, xt, cft = inputs(s)
        tafas.predict(xt, cft)
        pend_t.append((s + PRED, s, xt, cft))
    res["tafas"] = bench(f_tafas, te)

    # PROCEED-lite
    torch.manual_seed(0)
    proceed = ProceedLite(n_cov, DEV)
    tr_stats = (float(data[:ntr, -1].mean()), float(data[:ntr, -1].std()),
                data[:ntr, :-1].mean(0), data[:ntr, :-1].std(0))
    pend_p = []

    def f_proceed(s):
        while pend_p and pend_p[0][0] <= s:
            _, s0, x0, c0, d0 = pend_p.pop(0)
            y0 = torch.from_numpy(data[s0:s0 + PRED, -1]).unsqueeze(0).to(DEV)
            with torch.no_grad():
                bp0 = m_drop(x0, c0)
            proceed.adapt(bp0, d0, y0)
        xt_np, cf_obs, xt, cft = inputs(s)
        dv = torch.from_numpy(drift_vec(xt_np, cf_obs, tr_stats)).unsqueeze(0).to(DEV)
        with torch.no_grad():
            m_drop(xt, cft) + proceed.correction(dv)
        pend_p.append((s + PRED, s, xt, cft, dv))
    res["proceed"] = bench(f_proceed, te)

    out.append((label, n_cov, res))
    print(label, "K=%d" % n_cov,
          {k: round(v, 3) for k, v in res.items()}, flush=True)


def main():
    out = []
    raw = load_market("DE")
    ntr, nva, nte = splits(len(raw))
    data, mu, sd = normalize(raw, ntr)
    cls = BACKBONES["mlp"]
    m_endo = train_model(cls, data, ntr, DEV, 0, 1.0)
    m_drop = train_model(cls, data, ntr, DEV, 0, 0.3)
    profile(data, m_endo, m_drop, "DE_mlp", out)

    # K=20 synthetic: tile covariates to 20 channels with small noise
    n_cov = raw.shape[1] - 1
    reps = int(np.ceil(20 / n_cov))
    rng = np.random.RandomState(0)
    cov20 = np.tile(raw[:, :-1], (1, reps))[:, :20]
    cov20 = cov20 + 0.01 * cov20.std(0, keepdims=True) * rng.randn(*cov20.shape).astype(np.float32)
    raw20 = np.concatenate([cov20, raw[:, -1:]], axis=1).astype(np.float32)
    data20, _, _ = normalize(raw20, ntr)
    m_endo20 = train_model(cls, data20, ntr, DEV, 0, 1.0)
    m_drop20 = train_model(cls, data20, ntr, DEV, 0, 0.3)
    profile(data20, m_endo20, m_drop20, "DE_mlp_K20", out)

    with open("BENCH_COMPUTE.txt", "w") as f:
        f.write("ms per origin (mean over %d origins, %s)\n" % (N_ORIGINS, DEV))
        for label, k, res in out:
            f.write("\n[%s] K=%d\n" % (label, k))
            for m, v in res.items():
                f.write("  %-8s %8.3f ms  (x%.2f vs endo)\n"
                        % (m, v, v / res["endo"]))
    print("saved BENCH_COMPUTE.txt")


if __name__ == "__main__":
    main()
