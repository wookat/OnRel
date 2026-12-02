# OnRel: Anchor Then Repair

Official PyTorch implementation for the **AAAI-27 Main Technical Track** paper:

> **Anchor Then Repair: Online Reliability Control for Forecasting with Unreliable Exogenous Covariates**  
> Ming Peng, Renhai Xu\*, Yun Peng, Aiwen Jiang, Bin He, Quanan Qiu, Chengwan Yang  
> *School of Artificial Intelligence, Jiangxi Normal University, Nanchang 330022, China*  
> (`wookat@jxnu.edu.cn`, \*Corresponding author: `xurenhai@jxnu.edu.cn`)

- **Extended Paper + Technical Appendix (A1–A28)**: [`docs/OnRel_AAAI27_Extended.pdf`](docs/OnRel_AAAI27_Extended.pdf)
- **License**: [MIT License](LICENSE)

---

## Overview

Forecasting models conditioned on *future exogenous covariates* (such as day-ahead load/generation forecasts or numerical weather predictions) achieve substantial clean-state gains, yet can degrade to **$1.9\times$–$2.6\times$** the error of a covariate-free model when upstream pipelines suffer outages, noise, staleness, or clock misalignment.

**OnRel** wraps any frozen endogenous-only forecaster $f_e$ and exogenous-dropout covariate forecaster $f_c$ at deployment time using strictly **matured outcomes** ($s \le t - H - d$, zero target leakage) across two complementary levels:
1. **Branch-Level Endogenous Anchoring**: Projected Online Gradient Descent (OGD) updates scalar exposure $w_t \in [0, 1]$ on raw matured losses, bounding total covariate-branch risk.
2. **Continuous Channel-Level Repair**: Matured leave-one-in exponential moving averages $E_j(t)$ continuously shrink unreliable channels toward the dropout-trained fallback representation via $a_{t,j} = \min\{1, \tau E_0(t) / E_j(t)\}$.
3. **Anytime-Valid Safety Monitoring**: A mixture-Hoeffding e-process controls false alarms ($\le \alpha$ at arbitrary stopping times) on matured clipped excess loss.

---

## Repository Architecture

```text
OnRel/
├── pyproject.toml                        # PEP-621 package configuration & `onrel` CLI entrypoint
├── docs/
│   └── OnRel_AAAI27_Extended.pdf         # Full Camera-Ready Paper + Technical Appendix (A1-A28)
├── src/onrel/                            # Modular installable Python library
│   ├── config.py                         # Typed configs (WindowConfig, AnchorConfig, RepairConfig, MonitorConfig)
│   ├── utils/                            # Shared utility layer (deterministic seeding, SHA-256 verified I/O, metrics, drift features)
│   ├── data/                             # EPF & USGS dataset loaders, chronological splits, corruption & NWP replay operators
│   ├── models/                           # RevIN-normalized backbones (Linear, NBEATSx-MLP, TiDE) & frozen branch trainer
│   ├── controllers/                      # Causal MaturedFeedbackQueue, OnRelController, diagnostic gates, aggregators, TTA
│   ├── monitoring/                       # MixtureHoeffdingMonitor (Ville e-process) & Proposition 1 interleaved delayed EWA
│   ├── evaluation/                       # Shared-trajectory confirmatory harness, diagnostic harness, Wilcoxon/Holm/bootstrap
│   ├── plotting/                         # Publication Matplotlib style & safety-gain frontier plotting
│   └── cli.py                            # Unified `onrel` command-line interface
├── experiments/                          # Reproducible benchmark & analysis entrypoints
│   ├── fetch_public_datasets.py          # Download public USGS gauges + archived Open-Meteo / ERA5 NWP traces
│   ├── run_epf_confirmatory.py           # Table 2(a): EPF confirmatory evaluation (Raw OGD vs Hard Repair vs OnRel)
│   ├── run_hydrology_confirmatory.py     # Table 2(b): Four-gauge native-issue-time hydrology confirmatory evaluation
│   ├── run_epf_diagnostic_grid.py        # Table 3 & Fig 3: Broad EPF diagnostic evaluation
│   ├── run_nwp_replay_and_aggregators.py # Recorded NWP error replay, online aggregators (BOA/FS/ML-Poly/EGD), & TTA
│   ├── run_monitoring_and_regret.py      # Proposition 1 regret verification & e-process alarm evaluation
│   └── summarize_tables_and_tests.py     # Summary tables, Holm-adjusted blocked Wilcoxon, & cluster bootstrap CIs
└── tests/                                # Automated unit & numerical-equivalence test suite
```

---

## Installation

```bash
pip install -e ".[dev]"
pytest
```

---

## Quickstart (Python API)

```python
import torch
from onrel import (
    OnRelController,
    TrainingConfig,
    WindowConfig,
    train_frozen_branches,
)
from onrel.data import chronological_splits, load_epf_market, standardize_series

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
window = WindowConfig(seq_len=168, pred_len=24, reporting_delay=0)

raw = load_epf_market("DE", data_dir="./data/epf")
splits = chronological_splits(len(raw))
data, _, _ = standardize_series(raw, splits.train_end)

# 1. Train offline frozen endogenous & exogenous-dropout branches
branches = train_frozen_branches("mlp", data, splits.train_end, device, seed=3, window=window, config=TrainingConfig())

# 2. Deploy causal Anchor-Then-Repair online wrapper (strict s <= t - H - d)
controller = OnRelController(branches=branches, n_covariates=2, device=device, repair_mode="continuous", window=window)

for origin in range(splits.val_end, splits.test_end - window.pred_len + 1):
    controller.ingest_matured(origin, data[:, -1])  # releases only origins s <= origin - 24
    pred, channel_weights = controller.predict_and_enqueue(
        origin=origin,
        target_history=data[origin - window.seq_len : origin, -1],
        observed_future_covariates=data[origin : origin + window.pred_len, :-1],
    )
```

---

## Reproducing Paper Results

### 1. Data Preparation
- **Electricity Price Forecasting (EPF)**: Place `{NP,PJM,BE,FR,DE}.csv` from the open benchmark of Lago et al. (2021) into `./data/epf/` (or set `ONREL_EPF_DIR`).
- **USGS Streamflow Hydrology & Recorded NWP Error Traces**:
  ```bash
  python experiments/fetch_public_datasets.py --output-dir ./data
  ```

### 2. Primary Confirmatory Evaluation (Table 2)
```bash
# Table 2(a): EPF confirmatory summary (5 markets x 3 backbones x 9 conditions, seeds 3..9)
onrel epf-confirmatory --data-dir ./data/epf --backbone mlp --seeds 3 4 5 6 7 8 9
python experiments/summarize_tables_and_tests.py --confirmatory-dir outputs/epf_confirmatory

# Table 2(b): Native-issue-time USGS hydrology (4 gauges, MLP, seeds 20..29)
onrel hydrology-confirmatory --gauge-csvs ./data/hydrology/hydro_*.csv --seeds 20 21 22 23 24 25 26 27 28 29
python experiments/summarize_tables_and_tests.py --confirmatory-dir outputs/hydrology_confirmatory
```

### 3. Broad Diagnostic Grid, Recorded NWP Replay & Safety Monitoring (Table 3 & Figure 3)
```bash
# Broad EPF diagnostic grid
onrel epf-diagnostic --data-dir ./data/epf --backbone mlp --seeds 0 1 2
python experiments/summarize_tables_and_tests.py --diagnostic-dir outputs/epf_diagnostic

# Recorded NWP forecast-error replay + online aggregators + TTA baselines
python experiments/run_nwp_replay_and_aggregators.py \
    --data-dir ./data/epf \
    --trace-npy ./data/nwp_replay/nwp_error_trace_berlin.npy \
    --include-tta

# Proposition 1 delayed-feedback regret check & anytime-valid e-process monitor
python experiments/run_monitoring_and_regret.py --data-dir ./data/epf
onrel monitor --traces-dir outputs/epf_confirmatory --alpha 0.05 --clip 0.5
```

---

## Citation

```bibtex
@inproceedings{peng2027onrel,
  author    = {Peng, Ming and Xu, Renhai and Peng, Yun and Jiang, Aiwen and He, Bin and Qiu, Quanan and Yang, Chengwan},
  title     = {Anchor Then Repair: Online Reliability Control for Forecasting with Unreliable Exogenous Covariates},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
