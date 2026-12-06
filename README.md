# 48-hour day-ahead price forecasting for ERCOT North Hub

This project forecasts the 48 hourly day-ahead prices at ERCOT's HB_NORTH hub for the two days
after a 9 AM Central forecast time, along with a 10th-90th percentile interval for each hour.

## Setup

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
```

The forecast download needs a free ERCOT Public API account from https://apiexplorer.ercot.com/.
Put the credentials in `.env`, which git ignores:

```
ERCOT_API_USERNAME=...
ERCOT_API_PASSWORD=...
ERCOT_PUBLIC_API_SUBSCRIPTION_KEY=...
```

## Pipeline

Run the scripts from `src/` in this order. Each one writes to `data/` or `reports/`.

1. `fetch_prices.py` downloads day-ahead hub prices (2018-2025) and the Henry Hub gas price. It
   needs no API key and takes about a minute.
2. `fetch_forecasts.py` downloads ERCOT's archived load, wind and solar forecasts, keeping the last
   vintage posted before 9 AM each day. It takes about 20 minutes, writes one file per report and
   year, and skips files that already exist, so an interrupted run can be restarted.
3. `dataset.py` joins everything into one row per (origin day, target hour) and assigns rows to
   train (2019-2023), validation (2024) and test (2025) by the target date.
4. `experiments.py` compares model configurations by fitting each on 2019-2022 and scoring it
   on 2023, and writes `reports/selection_2023.csv`. The validation year plays no part in the
   choice.
5. `train.py [config]` fits the naive baselines and the chosen LightGBM configuration (default
   `final`), calibrates its intervals with conformalized quantile regression, and writes the
   validation metrics and Diebold-Mariano tests to `reports/val_metrics_<config>.csv` and
   `reports/val_dm_<config>.csv`.
6. `train_lear.py traditional` and `train_lear.py extended` fit the two fixed-training LEAR
   baselines (48 hourly/horizon-specific LASSO fits each). Traditional uses 319 inputs with
   cutoff-safe historical price lags and archived exogenous forecasts; Extended uses 354
   inputs covering LightGBM feature types. Both use training-only preprocessing and AIC
   regularization selection. Traditional drops early training days without history. The
   traditional-feature model is adapted to two horizons and is not daily recalibrated.
   Outputs: `reports/val_metrics_lear_<variant>.csv`,
   `reports/lear_model_details_<variant>.csv`, and
   `data/processed/val_predictions_lear_<variant>.parquet`.
7. `plots.py` and `eda.py` write the figures in `reports/figures/`. The `final`
   configuration is now the spike-weighted model, so `python src/plots.py` alone gives
   a different `examples.png` from the milestone report. Use `python src/plots.py features`
   to rebuild the milestone version. Fixed-date comparisons (`--origins`, `--variants`)
   go to `reports/spike_diagnostics/figures/`; see
   `reports/spike_diagnostics/spikechanges_writeup.md` for the spike work.

The 2025 test year is not scored anywhere yet. It is reserved for the final evaluation.

The previous-day gas price assumes the underlying market observation is available by
9 AM the next day; exact historical publication timestamps have not been verified.
