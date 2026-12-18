# DriftGuard: retrain only when a model's learned patterns break

**Author:** Bailey Khor · Final project, December 2026
**Design and methods:** Bailey Khor. **Code:** Claude help design and polish the code (see [`PROMPTS.md`](PROMPTS.md)).

DriftGuard is a Random Forest that checks each of its trees after every batch of data and
retrains only when too few trees still pass the pass mark `max(0.5, 2p/(1+p))`. A Wilson 95%
interval decides whether a batch has enough target-class cases to check with labels; a Shewhart
chart (mean − 3 std) catches sudden drift and an EWMA chart catches gradual drift.

## Results (mean F1 · retrains)

| Dataset | Never retrain | Retrain when F1 drops | **DriftGuard** | Retrain every batch |
|---|---|---|---|---|
| Elliptic | 0.491 · 0 | 0.541 · 6 | **0.563 · 7** | 0.569 · 14 |
| Electricity | 0.480 · 0 | 0.593 · 3 | **0.606 · 11** | 0.621 · 16 |
| Bank Account Fraud | 0.181 · 0 | 0.181 · 0 | **0.181 · 0** | 0.187 · 5 |
| ACI-IoT-2023 | 0.877 · 0 | 0.877 · 3 | **0.845 · 21** | 0.845 · 21 |
| Synthetic gradual | 0.750 · 0 | 0.750 · 0 | **0.782 · 9** | 0.789 · 27 |

Evidence of every result is saved in `results/` (tables, per-batch scores, DriftGuard's
decisions, ablations, `run_log*.txt`) and `figures/`. The "no EWMA chart" row of
`results/ablations.csv` comes from a later run of the same code (it is now part of
`run_experiments.py`). On ACI-IoT-2023, DriftGuard with labels only
reached 0.888 with 8 retrains. The report is `DriftGuard_Final_Report.pdf`.

## Files

| File | What it does |
|---|---|
| `drift_guard.py` | The DriftGuard model |
| `run_experiments.py` | Runs all strategies on all datasets; saves `results/` and `figures/` |
| `data_overview.py` | Dataset insights (sizes, class share per batch) |
| `combine_csv.py` | Joins the ACI-IoT-2023 CSV files into one file sorted by time |
| `app_ui.py` | Streamlit app used for the presentation |
| `report/` | LaTeX source of the report |
| `PROMPTS.md` | My prompts to the AI and my decisions |

## Data
- Elliptic: <https://www.kaggle.com/datasets/ellipticco/elliptic-data-set> (folder `elliptic_bitcoin_dataset/`)
- Bank Account Fraud: <https://github.com/feedzai/bank-account-fraud> (`data/Base.csv`)
- ACI-IoT-2023 (CIC TabularIoTAttack-2024 version, 12 CSV files): <https://www.unb.ca/cic/datasets/tabular-iot-attack-2024.html>,
  combined with `combine_csv.py` into `data/aci_iot_combined.csv`
- Electricity and the synthetic stream are included in `data/`.

## Run
```
pip install -r requirements.txt
python run_experiments.py --with-baf
python run_experiments.py --only aci_iot
python data_overview.py
python -m streamlit run app_ui.py
```
