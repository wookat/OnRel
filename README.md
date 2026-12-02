# OnRel: Anchor Then Repair (AAAI 2027)

Official implementation and reproduction artifacts for the AAAI-27 Main Technical Track paper:

> **Anchor Then Repair: Online Reliability Control for Forecasting with Unreliable Exogenous Covariates**  
> Ming Peng, Renhai Xu*, Yun Peng, Aiwen Jiang, Bin He, Quanan Qiu, Chengwan Yang  
> *School of Artificial Intelligence, Jiangxi Normal University, Nanchang 330022, China*  
> (`wookat@jxnu.edu.cn`, *Corresponding author: `xurenhai@jxnu.edu.cn`)

- **Extended Paper + Technical Appendix (A1--A28)**: `docs/OnRel_AAAI27_Extended.pdf`
- **License**: MIT License (free for academic and research use)

## Contents
- code/            All Python sources.
  - data.py        Dataset loading and corruption/staleness protocols.
  - models.py      Frozen backbones (linear / MLP / transformer heads).
  - methods.py     OnRel controller (projected OGD branch weight w_t;
                   leave-one-in matured-EMA channel repair a_t), plus
                   Ratio-Hard / Instance-Gate / Hybrid-Hard comparison
                   controllers and baselines.
  - run*.py        Experiment drivers for the electricity-market grids,
                   seed extensions, and replay studies.
  - hydro_multi/   Hydrology (gauge) experiments: data fetching,
                   drivers (run19_hydro.py), and aggregation.
  - agg*.py        Aggregation of per-run JSON results into the tables
                   reported in the paper.
  - eproc.py       Anytime-valid excess-loss e-process monitor.
  - regret_check.py Empirical check of the delayed-feedback regret bound.
  - significance.py, holm.py, bootstrap_ci.py  Statistical testing.
  - fig*.py        Figure generation.

## Environment
Python 3.10, PyTorch (CUDA optional), NumPy, pandas, matplotlib.
Hardware/software details are listed in the technical appendix.

## Reproduction
1. Place the public datasets (electricity price markets; CAMELS
   hydrology gauges) under ./data/ as described in data.py.
2. Run the drivers, e.g.: python code/run.py  (electricity main grid)
   or python code/hydro_multi/run19_hydro.py (hydrology). Each run*.py
   documents its usage and seed handling in its module docstring.
3. Aggregate: python code/aggregate.py (and the matching agg*.py).

All matured-feedback bookkeeping enforces s <= t - H - d; no
partial-horizon information is used by any controller.


## Citation

```bibtex
@inproceedings{peng2027onrel,
  title     = {Anchor Then Repair: Online Reliability Control for Forecasting with Unreliable Exogenous Covariates},
  author    = {Peng, Ming and Xu, Renhai and Peng, Yun and Jiang, Aiwen and He, Bin and Qiu, Quanan and Yang, Chengwan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```
