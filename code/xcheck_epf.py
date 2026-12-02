"""Cross-check absolute MAE (original EUR/USD units) of our backbones on EPF markets
against published epftoolbox benchmark levels (Lago et al. 2021).
Note: our split is chronological 70/10/20, not the epftoolbox fixed 2-year test window,
so numbers are a ballpark sanity check, not a direct leaderboard comparison."""
import json, numpy as np, torch
from data import load_market, splits, normalize, make_windows, MARKETS
from models import BACKBONES
from run import train_model, SEQ, PRED

dev = "cuda"
out = {}
for mk in MARKETS:
    data = load_market(mk); n = len(data)
    ntr, nva, nte = splits(n)
    norm, mu, sd = normalize(data, ntr)
    price_sd = float(sd[-1])
    row = {}
    for bk in ["linear", "mlp"]:
        m = train_model(BACKBONES[bk], norm, ntr, dev, 0, 0.0)
        te = make_windows(n, SEQ, PRED, nva, nte)
        maes = []
        with torch.no_grad():
            for b in range(0, len(te), 512):
                ii = te[b:b+512]
                xt = torch.stack([torch.from_numpy(norm[s-SEQ:s,-1]) for s in ii]).to(dev)
                cf = torch.stack([torch.from_numpy(norm[s:s+PRED,:-1]) for s in ii]).to(dev)
                y = np.stack([data[s:s+PRED,-1] for s in ii])
                p = m(xt, cf).cpu().numpy()*price_sd + float(mu[-1])
                maes.append(np.abs(p-y).mean(axis=1))
        row[bk] = float(np.concatenate(maes).mean())
    out[mk] = row
    print(mk, row, flush=True)
json.dump(out, open("xcheck_epf_mae.json","w"), indent=1)
