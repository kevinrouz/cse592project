"""Diagnose why spikes are missed, using only existing data and predictions.

This follows steps 1-4 of the "Next investigation" plan in the LEAR research notes.
No model is trained and no new data source is used.

1. Join the model inputs (dataset.parquet) to the raw LightGBM q10/q50/q90 and the
   LEAR point forecasts on (origin, date, hour, horizon).
2. For the worst cases (May 8 HE20-21 and Jan 16 HE08, both horizons), place
   each input against the training distribution for the same hour and season.
3. Add forecast-shape features that the model does not see (evening net-load
   ramp, solar drop-off, net load relative to the day's peak), then compare
   caught spikes, missed spikes, false alarms and normal hours. Also report q90
   coverage for each group.
4. For each case, find the nearest training rows (same hour and horizon) in
   standardized input space. If the most similar historical rows cleared at
   normal prices, the current inputs cannot separate scarcity from an ordinary
   day. If they spiked too, the signal exists and the model is not using it.

Validation (2024) rows are diagnosed; training rows (2019-2023) serve only as the
historical reference. The 2025 test year is never read.

Writes CSVs to reports/spike_diagnostics/.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "reports" / "spike_diagnostics"
KEYS = ["origin", "date", "hour", "horizon"]

CASES = [
    ("2024-05-08", 20),
    ("2024-05-08", 21),
    ("2024-01-16", 8),
]
SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}

# Inputs to inspect. The first block is what LightGBM sees; the second is derived
# here from the same forecasts and is not a model input yet.
MODEL_INPUTS = [
    "load", "wind", "solar", "net_load", "solar_share", "wind_share",
    "net_load_day_mean", "net_load_day_max", "net_load_day_min",
    "net_load_d0", "net_load_change",
    "price_d0", "price_d1", "price_d6", "price_week",
    "price_7d_mean", "price_7d_max", "price_d0_mean", "price_d0_max", "price_d0_min",
    "gas_price",
]
DERIVED = ["ramp_17_20", "ramp_3h_max", "solar_drop_17_20", "net_load_rel_peak", "net_load_peak_hour"]
NEIGHBOR_FEATURES = [
    "net_load", "net_load_change", "net_load_day_max", "solar_share", "wind_share",
    "ramp_17_20", "price_d0", "price_7d_max", "price_d0_max", "gas_price",
]
K_NEIGHBORS = 25


def add_profile_features(df):
    """Shape features computed from the full 24-hour forecast of the target day.

    All of them come from the same pre-9 AM forecast vintage as the existing
    inputs, so they would be legal model inputs.
    """
    day = ["origin", "date"]
    wide_nl = df.pivot_table(index=day, columns="hour", values="net_load")
    wide_solar = df.pivot_table(index=day, columns="hour", values="solar")
    prof = pd.DataFrame(index=wide_nl.index)
    prof["ramp_17_20"] = wide_nl[20] - wide_nl[17]
    # Largest increase in net load over any 3 consecutive hours from HE14 to HE22.
    prof["ramp_3h_max"] = (wide_nl.loc[:, 17:22].to_numpy() - wide_nl.loc[:, 14:19].to_numpy()).max(axis=1)
    prof["solar_drop_17_20"] = wide_solar[17] - wide_solar[20]
    prof["net_load_peak_hour"] = wide_nl.idxmax(axis=1)
    df = df.join(prof, on=day)
    df["net_load_rel_peak"] = df["net_load"] / df["net_load_day_max"]
    return df


def load():
    data = pd.read_parquet(DATA / "dataset.parquet")
    data = data[data["split"].isin(["train", "val"])]
    data = add_profile_features(data)
    data["season"] = data["month"].map(SEASONS)

    lgb = pd.read_parquet(DATA / "val_predictions_final.parquet")
    lgb = lgb[lgb["model"] == "lightgbm"][KEYS + ["q10", "q50", "q90"]]
    val = data[data["split"] == "val"].merge(lgb, on=KEYS, how="inner", validate="one_to_one")

    for variant in ["traditional", "extended"]:
        path = DATA / f"val_predictions_lear_{variant}.parquet"
        if path.exists():
            lear = pd.read_parquet(path)[KEYS + ["lear_prediction"]]
            val = val.merge(lear.rename(columns={"lear_prediction": f"lear_{variant}"}),
                            on=KEYS, how="left", validate="one_to_one")
        else:
            print(f"(skipping LEAR {variant}: {path.name} not found)")
    return data[data["split"] == "train"], val


def percentile_vs_history(row, train, cols):
    """Where each value of `row` falls among training rows with the same hour and season."""
    ref = train[(train["hour"] == row["hour"]) & (train["season"] == row["season"])]
    return {c: (ref[c] <= row[c]).mean() * 100 for c in cols}


def case_table(train, val):
    cols = MODEL_INPUTS + DERIVED
    out = []
    for date, hour in CASES:
        rows = val[(val["date"] == date) & (val["hour"] == hour)].sort_values("horizon")
        for _, r in rows.iterrows():
            pct = percentile_vs_history(r, train, cols)
            for c in cols:
                out.append({"date": date, "hour": hour, "horizon": r["horizon"], "feature": c,
                            "value": r[c], "train_pct": pct[c]})
    return pd.DataFrame(out)


def case_predictions(val):
    cols = KEYS + ["price", "q10", "q50", "q90"] + [c for c in val if c.startswith("lear_")]
    mask = pd.Series(False, index=val.index)
    for date, hour in CASES:
        mask |= (val["date"] == date) & (val["hour"] == hour)
    return val.loc[mask, cols].sort_values(["date", "hour", "horizon"])


def outcome_groups(val, threshold):
    actual, alert = val["price"] > threshold, val["q50"] > threshold
    val = val.assign(group=np.select(
        [actual & alert, actual & ~alert, ~actual & alert],
        ["caught_spike", "missed_spike", "false_alarm"], "normal"))
    val["q90_covers"] = val["price"] <= val["q90"]
    val["q90_alert"] = val["q90"] > threshold

    summary = val.groupby(["horizon", "group"]).agg(
        n=("price", "size"),
        actual_mean=("price", "mean"),
        q50_mean=("q50", "mean"),
        q90_mean=("q90", "mean"),
        q90_coverage=("q90_covers", "mean"),
        q90_alert_rate=("q90_alert", "mean"),
        evening_share=("hour", lambda h: h.between(17, 21).mean()),
        **{f"{c}_mean": (c, "mean") for c in NEIGHBOR_FEATURES + ["ramp_3h_max", "net_load_rel_peak"]},
    )
    return val, summary


def nearest_neighbors(train, val, threshold):
    """Training rows most similar to each case, in standardized feature space."""
    mu, sd = train[NEIGHBOR_FEATURES].mean(), train[NEIGHBOR_FEATURES].std()
    rows, detail = [], []
    for date, hour in CASES:
        for _, r in val[(val["date"] == date) & (val["hour"] == hour)].iterrows():
            pool = train[(train["hour"] == hour) & (train["horizon"] == r["horizon"])].dropna(subset=NEIGHBOR_FEATURES)
            z_pool = ((pool[NEIGHBOR_FEATURES] - mu) / sd).to_numpy()
            z_case = ((r[NEIGHBOR_FEATURES] - mu) / sd).to_numpy(dtype=float)
            dist = np.sqrt(((z_pool - z_case) ** 2).sum(axis=1))
            nn = pool.iloc[np.argsort(dist)[:K_NEIGHBORS]].assign(distance=np.sort(dist)[:K_NEIGHBORS])
            rows.append({
                "date": date, "hour": hour, "horizon": r["horizon"], "actual": r["price"], "q50": r["q50"],
                "nn_median_price": nn["price"].median(), "nn_mean_price": nn["price"].mean(),
                "nn_max_price": nn["price"].max(), "nn_spike_share": (nn["price"] > threshold).mean(),
                "nn_mean_distance": nn["distance"].mean(),
            })
            detail.append(nn[["origin", "date", "hour", "horizon", "price", "distance"] + NEIGHBOR_FEATURES]
                          .assign(case=f"{date} HE{hour:02d} N+{r['horizon']}"))
    return pd.DataFrame(rows), pd.concat(detail)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train, val = load()
    threshold = train["price"].quantile(0.95)
    print(f"spike threshold (train 95th pct): ${threshold:.2f}/MWh; validation rows: {len(val)}")
    pd.set_option("display.width", 220, "display.max_columns", 40)

    preds = case_predictions(val)
    print("\n== Case forecasts ==")
    print(preds.round(2).to_string(index=False))

    cases = case_table(train, val)
    cases.to_csv(OUT / "case_features.csv", index=False)
    print("\n== Case inputs: percentile within training rows of the same hour and season ==")
    wide = cases.pivot_table(index="feature", columns=["date", "hour", "horizon"], values="train_pct")
    print(wide.reindex(MODEL_INPUTS + DERIVED).round(1).to_string())

    val, summary = outcome_groups(val, threshold)
    summary.to_csv(OUT / "outcome_groups.csv")
    print("\n== Outcome groups (alert = LightGBM q50 above threshold) ==")
    print(summary.round(2).T.to_string())

    nn, nn_detail = nearest_neighbors(train, val, threshold)
    nn.to_csv(OUT / "nearest_neighbors.csv", index=False)
    nn_detail.to_csv(OUT / "nearest_neighbors_detail.csv", index=False)
    print(f"\n== {K_NEIGHBORS} nearest training rows (same hour and horizon) ==")
    print(nn.round(2).to_string(index=False))

    val.to_parquet(DATA / "val_spike_diagnostics.parquet")
    print(f"\nwrote {OUT.relative_to(ROOT)}/ and data/processed/val_spike_diagnostics.parquet")


if __name__ == "__main__":
    main()
