"""Backbones for paper A. All take (target_history [B,L], future_covariates [B,H,n_cov])
and predict the target future [B,H]. RevIN-style instance normalization on target."""
import torch, torch.nn as nn

class LinearCov(nn.Module):
    def __init__(self, seq_len, pred_len, n_cov, **kw):
        super().__init__()
        self.hist = nn.Linear(seq_len, pred_len)
        self.cov = nn.Linear(n_cov * pred_len, pred_len)
    def forward(self, xt, cf):
        mu = xt.mean(1, keepdim=True); sd = xt.std(1, keepdim=True) + 1e-5
        y = self.hist((xt - mu) / sd) + self.cov(cf.flatten(1))
        return y * sd + mu

class MLPCov(nn.Module):
    """NBEATSx-lite: shared MLP trunk over [hist ; cov] with residual linear."""
    def __init__(self, seq_len, pred_len, n_cov, hidden=256, depth=2, **kw):
        super().__init__()
        d_in = seq_len + n_cov * pred_len
        layers = []
        for i in range(depth):
            layers += [nn.Linear(d_in if i == 0 else hidden, hidden), nn.ReLU()]
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, pred_len)
        self.skip = nn.Linear(seq_len, pred_len)
    def forward(self, xt, cf):
        mu = xt.mean(1, keepdim=True); sd = xt.std(1, keepdim=True) + 1e-5
        xn = (xt - mu) / sd
        z = torch.cat([xn, cf.flatten(1)], dim=1)
        y = self.head(self.trunk(z)) + self.skip(xn)
        return y * sd + mu

class TiDECov(nn.Module):
    """TiDE-lite: dense encoder-decoder with per-step covariate projection."""
    def __init__(self, seq_len, pred_len, n_cov, hidden=256, d_cov=8, **kw):
        super().__init__()
        self.pred_len = pred_len
        self.cov_proj = nn.Sequential(nn.Linear(n_cov, d_cov), nn.ReLU())
        self.enc = nn.Sequential(nn.Linear(seq_len + pred_len * d_cov, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU())
        self.dec = nn.Linear(hidden, pred_len * d_cov)
        self.temporal = nn.Linear(2 * d_cov, 1)
        self.skip = nn.Linear(seq_len, pred_len)
    def forward(self, xt, cf):
        mu = xt.mean(1, keepdim=True); sd = xt.std(1, keepdim=True) + 1e-5
        xn = (xt - mu) / sd
        cp = self.cov_proj(cf)                                  # [B,H,d]
        e = self.enc(torch.cat([xn, cp.flatten(1)], 1))
        d = self.dec(e).view(-1, self.pred_len, cp.shape[-1])   # [B,H,d]
        y = self.temporal(torch.cat([d, cp], -1)).squeeze(-1) + self.skip(xn)
        return y * sd + mu

BACKBONES = {"linear": LinearCov, "mlp": MLPCov, "tide": TiDECov}
