"""Methods & baselines for paper A.

All methods produce a prediction given (backbone models, xt, cf_observed) inside a
streaming evaluation with MATURED feedback only (no leakage): residual statistics may
be updated only once a forecast's full horizon is observed.

Baselines:
  endo       : endogenous-only model (cov input zeroed at train & test)
  cov        : clean-trained covariate model
  exodrop    : covariate model trained with random covariate dropout (arXiv 2607.05452 style)
  impute_ff  : cov model + forward-fill imputation of missing covariates (heuristic repair)
  oracle     : per-instance best convex combination of endo & exodrop (upper bound; uses target)

Ours:
  r0 : global scalar reliability gate (matured-residual EMA)
  r1 : per-covariate reliability -> gates each covariate's contribution via masking + branch gate
  r2 : instance-level reliability head using covariate drift features + matured calibration
"""
import numpy as np, torch

class MaturedEMA:
    """Streaming EMA of branch errors, updated only from matured windows."""
    def __init__(self, dims=1, beta=0.98):
        self.e = np.ones(dims); self.beta = beta
    def update(self, err):
        self.e = self.beta * self.e + (1 - self.beta) * err
    def value(self):
        return self.e

def drift_features(cf_obs, cov_train_mu, cov_train_sd, cov_last_hist):
    """Cheap per-covariate unreliability features of the OBSERVED future covariates:
       [|z-mean|, z-std deviation from 1, jump vs last observed history value]  -> [n_cov, 3]"""
    z = (cf_obs - cov_train_mu) / cov_train_sd
    f1 = np.abs(z.mean(0))
    f2 = np.abs(z.std(0) - 1.0)
    f3 = np.abs(cf_obs[0] - cov_last_hist) / cov_train_sd
    return np.stack([f1, f2, f3], 1).astype(np.float32)

class R2Head:
    """Instance-level gate: logistic map on drift features, coefficients calibrated online
       by matured feedback via simple SGD (no target leakage)."""
    def __init__(self, n_cov, lr=0.05):
        self.w = np.zeros(3 * n_cov + 1, dtype=np.float64); self.lr = lr
        self.w[-1] = 0.0                       # bias -> gate starts at 0.5
    def gate(self, feats):                     # feats [n_cov,3] -> scalar weight on cov branch
        x = np.concatenate([feats.flatten(), [1.0]])
        return 1.0 / (1.0 + np.exp(np.clip(x @ self.w, -30, 30))), x
    def update(self, x, g, err_endo, err_cov):
        """Push gate toward the branch that won on this matured window."""
        y = 1.0 if err_cov < err_endo else 0.0          # 1 => trust cov (gate output = P(cov))
        p = 1.0 / (1.0 + np.exp(np.clip(x @ self.w, -30, 30)))
        self.w += self.lr * (y - p) * x * min(1.0, abs(err_endo - err_cov) * 10)
