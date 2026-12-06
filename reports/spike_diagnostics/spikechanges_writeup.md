# Why the forecasts need spike-specific changes

This note explains why we are changing the model for price spikes (Completion Plan
items #2 and #3 in the milestone report), what the evidence is, and what each
change can and cannot fix. All numbers are from the 2024 validation year. The 2025
test year has not been used.

A **spike** is an hour whose actual day-ahead price at North Hub exceeds
**$99.13/MWh**, the 95th percentile of 2019–2023 training prices. The threshold is
fixed, so it means the same thing in every year. There are 177 spike hours per
horizon in 2024 (2.0% of rows).

---

## 1. The problem: spikes are rare, but they dominate the error

| | LightGBM | Traditional LEAR | Extended LEAR |
|---|---|---|---|
| Spike share of total absolute error | 45.9% | 39.0% | 35.8% |
| Spike share of total squared error | 97.5% | 95.8% | 93.3% |
| Spike hours that are under-predicted | 79.4% | 92.9% | 85.0% |

- About 2% of hours cause almost all of the squared error. Improving ordinary hours
  further barely moves RMSE; improving spikes does.
- Every model predicts spikes too low. LightGBM's mean signed error on spike hours is
  −$91 at N+1 and −$150 at N+2, while normal hours are slightly over-predicted
  (+$0.6). This is shared by all three models, so it is a limit of the inputs, not of
  one architecture.
- Hours ending 17–21 (5 of 24 hours) account for more than half of the absolute error
  for every model.

Source: *LEAR analysis* research notes, sections 3, 4 and 7.

## 2. Why the current model misses spikes (diagnostics)

`src/spike_diagnostics.py` joins the model inputs to the predictions and inspects
the worst cases. No model was retrained for this. Output tables are in this folder.

### 2a. The model relies on recent prices more than on the target day's conditions

Validation hours were split by whether LightGBM's median crossed the spike threshold
(`outcome_groups.csv`):

| N+1 averages | Caught spikes | Missed spikes |
|---|---|---|
| Price at the same hour on day N | $227 | $91 |
| Forecast net-load change from day N to the target hour | +5.2 GW | +8.3 GW |

At N+2 the pattern is the same (net-load change +9.2 GW caught vs +12.6 GW missed;
day-N price $127 vs $51). The model mostly catches spikes when the market was already
expensive. When day N was calm but net load is forecast to jump, it under-reacts. This
matches Bicen and Hammad's finding that lagged prices overshadow load and weather
drivers in ERCOT.

### 2b. For the worst case, the current inputs look like an ordinary day

On May 6 at 9 AM, the N+2 forecast for **May 8 HE20** was $81; the price cleared at
**$2,225**. Its inputs were unusual, with load and net load above the 99th percentile
for that hour and season (`case_features.csv`). But the 25 most similar training rows
(same hour and horizon, standardized inputs; `nearest_neighbors.csv`) cleared at a
**median of $95 and a maximum of $337**.

So in 2019–2023, conditions that looked like May 8 by every input the model has
never produced a $2,000 price. Gas was cheap (3rd percentile), so fuel cost does not
explain it either. Something the model does not see made the difference. A plausible
candidate is reduced supply, since spring is the main season for planned plant
maintenance, but these data cannot confirm that.

### 2c. Features built from the existing forecasts add little

Shape features computed from the same load, wind and solar forecasts separate spikes
poorly. The forecast net-load ramp from HE17 to HE20 averages 7.7 GW on missed spikes
and 7.2 GW on normal hours. Re-arranging the inputs we already have is unlikely to
fix the magnitude problem.

### 2d. Some spikes are outside anything seen in training

For **Jan 16 HE08** (cold snap), the inputs are far from every training row: the mean
nearest-neighbour distance is about 5.5, versus about 1.5 for May 8. Tree models cannot
extrapolate beyond the training range. The N+1 forecast for that hour was close
($2,251 vs $1,995 actual), but the N+2 forecast ($461) was not.

## 3. Change #2: spike-aware calibration (done)

**Goal:** make the 10–90% interval cover spike hours more often, without changing the
median.

**Method:** each hour is flagged as risky when the raw q90 is above $99.13, which is
known at 9 AM. Conformal offsets are computed separately for flagged and unflagged hours
at each horizon (`lightgbm_cqr_risk` and `lightgbm_cqr_risk_rolling` in `src/train.py`).

| | Static CQR | Risk CQR | Risk CQR, rolling |
|---|---|---|---|
| Coverage, all hours | 80.7% | 80.6% | 79.7% |
| Coverage, spike hours (N+1 / N+2) | 58.8% / 49.7% | 65.0% / 52.5% | 65.0% / 48.6% |
| Coverage, normal hours (N+1 / N+2) | 80.1% / 82.3% | 80.2% / 81.8% | 79.9% / 80.5% |
| Winkler score (lower is better) | 44.65 | 44.61 | 44.58 |

**Why it cannot reach 80% on spike hours:**

- Some spikes are never flagged. At N+2, 49 of 177 spike hours have a raw q90 below
  $99.13, so they receive the ordinary offset.
- About half of flagged hours are false alarms (153 and 128 real spikes among 293
  flagged hours per horizon). The 80% guarantee applies to the flagged group as a
  whole, and the false alarms are easy to cover.
- Calibration only widens the band, and only by an offset learned from typical
  flagged hours. The May 8 HE20 hours *were* flagged (raw q90 $219 at N+2 and $403
  at N+1), but the upper bound only rose to $281 and $519 against a $2,225 actual
  (`reports/spike_diagnostics/figures/examples_risk.png`). An earlier version of this note said May 8
  was never flagged; that was wrong.

**Adding tight reserve to the flag** (`lightgbm_cqr_risk_reserve`): an hour is also
flagged when its forecast reserve ratio is below 0.238, the 10th percentile of
training hours. Checked on the 2023 calibration year first:

| 2023 | Spikes caught (N+1 / N+2) | Flags that were real spikes (N+1 / N+2) |
|---|---|---|
| q90 only | 94.4% / 91.6% | 71.6% / 64.4% |
| q90 or tight reserve | 97.4% / 95.6% | 46.9% / 48.3% |

On 2024:

| | Risk CQR | Risk + reserve CQR | Risk + reserve, rolling |
|---|---|---|---|
| Coverage, all hours | 80.6% | 80.4% | 79.7% |
| Coverage, spike hours (N+1 / N+2) | 65.0% / 52.5% | **67.8% / 52.5%** | 66.7% / 50.8% |
| Coverage, normal hours (N+1 / N+2) | 80.2% / 81.8% | 80.2% / 81.5% | 79.8% / 80.4% |
| Winkler | 44.61 | **44.40** | 45.68 |
| Pinball | 2.788 | **2.781** | 2.824 |
| Mean width | $22.0 | $22.4 | $23.3 |

The static version gives the best interval scores of all variants, but the gain is
small. It flags more hours (506 vs 292 at N+1) and catches 12 more N+1 spikes, but it
cannot fix hours like May 8 that are already flagged and simply under-forecast. The
rolling version is worse and is not recommended.

### Spike-weighted training (2023 selection)

Because calibration cannot raise the median, the next change is to the model itself.
Spike rows (actual price above the 95th percentile of the rows being fit) get extra
weight in LightGBM's loss (`spike_weight` in `src/train.py`). Fit on 2019–2022, scored
on 2023:

| Config | MAE | Normal MAE | Spike MAE | Spike bias | Pinball | Spike coverage |
|---|---|---|---|---|---|---|
| `features` (current final) | 21.93 | 5.34 | 270.1 | −152 | 6.90 | 66.2% |
| `features_sw3` | 19.93 | 5.40 | 237.3 | **−86** | **6.87** | 64.8% |
| `features_sw10` | 19.87 | 6.20 | **224.3** | **−67** | 7.01 | 65.8% |
| `grid_sw3` | 20.31 | **4.96** | 249.9 | −128 | 7.19 | 49.5% |
| `grid_sw10` | **19.60** | 5.22 | 234.6 | −146 | 7.22 | 53.6% |

- Spike weighting is the first change that clearly beats the current model on 2023:
  every weighted config has lower MAE and spike MAE.
- `features_sw3` has the best pinball loss, nearly halves spike under-prediction, and
  leaves normal-hour MAE almost unchanged (+1%).
- `grid_sw10` has the lowest MAE, but worse pinball (+5%), little change in spike
  bias, and low spike coverage.
- Weight 10 on `features` cuts spike error further but raises normal-hour MAE by 16%.

The earlier configurations were selected on MAE. These candidates disagree between
MAE and pinball, so the choice was made before scoring 2024: **`features_sw3` is now
the final configuration**, for its pinball loss, spike bias and near-unchanged normal
hours. The previous final model's outputs are kept as `val_metrics_features.csv` and
`val_predictions_features.parquet`.

### 2024 validation: previous final (`features`) vs new final (`features_sw3`)

Raw LightGBM median unless noted:

| | Previous | New | Change |
|---|---|---|---|
| MAE, all hours | 7.81 | 8.00 | +2.5% |
| MAE, normal hours (N+1 / N+2) | 4.02 / 4.61 | 4.35 / 4.92 | +8% / +7% |
| MAE, spike hours (N+1 / N+2) | 165.8 / 189.7 | 166.0 / 177.2 | 0% / −6.6% |
| Spike bias (N+1 / N+2) | −91 / −150 | −61 / −133 | under-prediction reduced |
| Spike hours under-predicted | 79.4% | 69.8% | −9.6 points |
| Spike recall of median > $99 | 47.7% | 61.9% | +14.2 points |
| Spike precision of median > $99 | 78.2% | 66.8% | −11.4 points |
| RMSE, all hours | 48.15 | 48.15 | same |
| Pinball | 2.86 | 2.90 | +1.5% |
| Winkler, risk + reserve CQR | 44.40 | 45.27 | +2.0% |
| Spike coverage, risk + reserve CQR (N+1 / N+2) | 67.8% / 52.5% | 68.4% / 55.4% | slightly better |

- The 2023 gains carried over only partly. Spikes improved: less under-prediction,
  higher recall, lower N+2 spike MAE. Normal hours got 7–8% worse, and overall MAE
  and pinball are slightly worse.
- A likely reason: 2023 had 1,098 spike rows, 2024 only 354. Extra spike weight pays
  off more in a spiky year and costs more in a calm one.
- Fixed dates (`reports/spike_diagnostics/figures/examples_spike_weighted.png`):
  - Jan 16 (the milestone success case) got worse, 48-hour MAE 24 → 50. After the
    cold-snap spike on day N, the new model keeps prices elevated longer.
  - Jan 14 improved slightly (182 → 172), with N+2 HE08 median $461 → $621. Its upper
    bound fell, though ($1,519 → $982), so the $1,995 actual is further outside.
  - May 8 HE20 N+2: median $81 → $140, still far below $2,225.
- Switching back to `features` because of these numbers would be selecting on the
  validation year. The honest options are to keep `features_sw3` and report this
  trade-off, or to choose again on a protocol that does not use 2024 (for example,
  rolling selection over 2021–2023).

**Caveat:** the q90 rule was chosen partly from the 2024 diagnostics. It should now
stay fixed until the 2025 test.

## 4. Change #3: grid-tightness inputs (in progress)

**Goal:** raise the median itself on spike hours by giving the model information about
supply, not only demand.

Prices spike when the margin between available generation and demand gets thin. The
model sees forecast demand, wind, solar and gas prices, but nothing about how much
generation will be available. Sections 2b and 2c suggest this is the missing signal.
Calibration (#2) cannot provide it.

**Candidate ERCOT reports** (both archived through ERCOT's public API, the same source
as the current load, wind and solar forecasts):

| Report | Content | Possible features |
|---|---|---|
| NP3-763-CD, Short-Term System Adequacy | Hourly forecast available generation capacity and reserves, next 7 days | Forecast reserve margin; net load as a share of available capacity |
| NP3-233-CD, Hourly Resource Outage Capacity | Hourly MW of resources on outage, next 7 days (mostly thermal) | Outage MW; change in outages from day N |

**Rules, the same as for the existing forecast inputs:**

- Keep only the last version posted at or before 9 AM Central on the origin day, so no
  future information enters.
- Use forecasts as inputs, never realized values. Actual outages explain events after
  the fact, but they are not available at forecast time.
- Choose features and settings on the 2023 probe year, not on 2024.
- Freeze all choices before scoring 2025.

**Evaluation:** spike MAE and spike signed error by horizon (should move toward zero),
normal-hour MAE (should not get worse), spike precision and recall, and interval
coverage after recalibrating with #2. Rerun `src/plots.py` on the fixed dates (Jan 16,
Jan 14 and May 6) to check whether the median rises.

**If no suitable archive exists for 2019–2023:** fall back to Step 6 of the research
notes. Options are spike-weighted training (weights from training labels only), a
separate spike classifier, or an upper-quantile ensemble.

**Status:** both reports are archived back to 2019 with hourly postings, so a pre-9 AM
version exists for every origin day. `src/fetch_forecasts.py` now downloads them as
`data/raw/forecast_capacity_<year>.parquet` and `forecast_outage_<year>.parquet`.

**First evidence that this is the missing signal:** in the 9 AM posting on May 6,
2024, ERCOT's reserve forecast for May 8 HE20 was 5,214 MW, the lowest of any hour shown
for that week (HE17 the same day: 11,122 MW). That is the hour that cleared at $2,225,
which the model forecast at $81. The current model had no input like this.

Format notes:

- In NP3-763-CD, available capacity is online capacity (`CapGenRes`) plus
  offline-available capacity (`OfflineAvailableMW`). For future days, about a third of
  capacity is in the offline-available column because most units have no committed
  schedule yet. `CapGenRes` alone is often below load and is not a usable measure. The
  sum closely matches ERCOT's own `AvailCapGen` column (2022 onward).
- Both columns were renamed in 2022 (`TotalCapGenRes` → `CapGenResTotal`,
  `OfflineAvailableMW` → `OfflineAvailableMWTotal`). `AvailCapReserve` only exists from
  2022, so reserve will be computed as available capacity minus forecast load.
- The API allows at most 50 documents per bulk download for this report.
- NP3-233-CD reports one `TotalResourceMW` value until mid-2022, then four zone columns
  that are summed. It has no DST flag, so duplicate hours are dropped.

**Features added to `src/dataset.py`** (existing columns are unchanged):

| Column | Meaning |
|---|---|
| `capacity` | Forecast available generation capacity for the target hour (MW) |
| `outage` | Forecast MW of resources on outage for the target hour |
| `reserve` | `capacity` minus forecast load (MW) |
| `reserve_ratio` | `reserve` divided by forecast load; comparable across years as the grid grows |
| `reserve_day_min` | Lowest `reserve` over the target day |
| `reserve_change` | `reserve` minus the same hour's reserve on day N (from the D−1 posting) |

**The signal is strong in the training years and holds in 2024.** Share of hours that
are spikes, by `reserve_ratio` decile (deciles set on 2019–2023):

| Decile | Reserve ratio up to | Spike rate, 2019–2023 | Spike rate, 2024 |
|---|---|---|---|
| 1 (tightest) | 0.24 | 40.1% | 34.8% |
| 2 | 0.37 | 6.9% | 5.7% |
| 3 | 0.49 | 2.0% | 1.5% |
| 4–10 | above 0.49 | 0.7% or less | 0.1% or less |

For May 8 HE20, `reserve_ratio` was 0.068 at N+1 and 0.150 at N+2, both in the
tightest decile. Forecast outages that day were about 20.5 GW, well above the
2019–2023 average of about 13 GW, which fits spring maintenance as the cause.

Our `reserve` differs from ERCOT's own `AvailCapReserve` (for example 9,721 vs 5,214 MW
for May 8 HE20 at N+2), so ERCOT's column likely uses a different load figure or
deductions. Ours is consistent across all years, which matters more for training.

**Selection on 2023 (model fit on 2019–2022; `reports/selection_2023.csv`):**

| Config | MAE | Normal MAE | Spike MAE | Spike bias | Spike coverage | Pinball |
|---|---|---|---|---|---|---|
| `features` (current final) | **21.93** | 5.34 | **270.1** | **−152** | **66.2%** | **6.90** |
| `grid_mw` (MW levels) | 27.09 | **4.69** | 362.1 | −351 | 40.1% | 8.57 |
| `grid` (ratios + outage MW) | 22.19 | 5.23 | 275.8 | −172 | 49.2% | 7.63 |

- `grid_mw` failed because the MW columns drift upward with fleet growth (capacity
  +17% from 2019 to 2023). The model, fit on 2019–2022, read 2023's larger reserves
  as a loose grid. `dataset.py` therefore adds ratio versions (`reserve_ratio_day_min`,
  `reserve_ratio_change`), which have no trend.
- `grid` comes close but still does not beat `features` on 2023. It improves
  normal-hour MAE slightly, but spikes are slightly worse and spike coverage drops.
- **By the selection rule, `features` stays the final configuration.** `grid` was not
  scored on 2024, since choosing it after seeing 2024 would tune on the validation
  year.

So the reserve signal is strong when looked at alone (the decile table above), but
adding it as LightGBM inputs did not reduce spike error on 2023. Possible reasons, not
yet tested: the 2019–2022 training spikes are dominated by 2022, when high gas prices
made tight hours far more expensive, and LightGBM's median loss gives the 5% of spike
hours little weight. Next options are in the "If no suitable archive exists" paragraph
above (spike-weighted training, a spike classifier) or using the reserve ratio in the
#2 risk flag.

---

## Files in this folder

| File | Contents |
|---|---|
| `case_features.csv` | Inputs for the worst cases, with percentiles against training hours of the same hour and season |
| `outcome_groups.csv` | Averages for caught spikes, missed spikes, false alarms and normal hours, by horizon |
| `nearest_neighbors.csv` | Price summary of the 25 most similar training rows for each case |
| `nearest_neighbors_detail.csv` | The neighbour rows themselves |
| `figures/examples_compare.png` | Baseline: raw LightGBM vs static CQR |
| `figures/examples_risk.png` | Static CQR vs risk-flag CQR (#2) |
| `figures/examples_risk_reserve.png` | Static, risk-flag and risk + reserve CQR |
| `figures/examples_spike_weighted.png` | Previous final (`features`) vs new final (`features_sw3`), both with risk + reserve CQR |

All figures show the same three forecast origins (Jan 16, Jan 14 and May 6, 2024).

To reproduce: `python src/spike_diagnostics.py` (requires `data/processed/dataset.parquet`
and the validation prediction files). Each figure is rebuilt with `src/plots.py`, for
example:

```
python src/plots.py --origins 2024-01-16 2024-01-14 2024-05-06 --variants features:lightgbm_cqr_risk_reserve final:lightgbm_cqr_risk_reserve --out examples_spike_weighted.png
```

`examples_compare.png`, `examples_risk.png` and `examples_risk_reserve.png` were made
while `features` was the final configuration; to rebuild them now, use `features:` in
place of `final:` in `--variants`.
