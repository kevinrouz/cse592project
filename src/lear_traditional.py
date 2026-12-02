
from functools import lru_cache

import numpy as np
import pandas as pd

from dataset import load_prices, load_forecasts
from lear import DATA

HOURS = list(range(1, 25))

EXOGENOUS = ["load", "wind", "solar"]

N_FEATURES = 319


@lru_cache(maxsize=1)
def load_history():
    prices = load_prices()
    forecasts = load_forecasts()

    return prices, forecasts


def prepare_traditional(df, horizon, split):

    prices, forecasts = load_history()

    subset = df[
        (df["horizon"] == horizon)
        & (df["split"] == split)
    ].copy()

    subset = subset.sort_values(
        ["origin", "hour"]
    )

    assert (
        subset.groupby("origin").size() == 24
    ).all()

    # 1. Historical price profiles.
    #
    # N+1: traditional target-relative lags.
    # N+2: shift unavailable recent prices
    #      backward to respect the 9 AM cutoff.

    price_lags = (
        [1, 2, 3, 7]
        if horizon == 1
        else [2, 3, 4, 7]
    )

    feature_names = []

    for lag in price_lags:

        name = f"price_lag_{lag}"

        historical_date = (
            subset["date"]
            - pd.to_timedelta(lag, unit="D")
        )

        assert (
            historical_date <= subset["origin"]
        ).all()

        index = pd.MultiIndex.from_arrays([
            historical_date,
            subset["hour"],
        ])

        subset[name] = prices.reindex(
            index
        ).to_numpy()

        feature_names.append(name)

    # 2. Exogenous profiles.
    #
    # Target day: forecast available at current origin.
    # D-1 and D-7: archived day-ahead forecasts.
    #
    # Each variable contributes 3 x 24 features.

    for variable in EXOGENOUS:

        # Current target-day forecast.
        name = f"{variable}_target"

        subset[name] = subset[variable]

        feature_names.append(name)

        # Historical exogenous forecast profiles.
        for lag in [1, 7]:

            name = f"{variable}_lag_{lag}"

            historical_date = (
                subset["date"]
                - pd.to_timedelta(lag, unit="D")
            )

            vintage = (
                historical_date
                - pd.to_timedelta(1, unit="D")
            )

            assert (
                vintage <= subset["origin"]
            ).all()

            index = pd.MultiIndex.from_arrays([
                vintage,
                historical_date,
                subset["hour"],
            ])

            subset[name] = forecasts[
                variable
            ].reindex(index).to_numpy()

            feature_names.append(name)

    # 3. Expand all hourly variables
    # into full 24-hour profiles.

    X = subset.pivot(
        index="origin",
        columns="hour",
        values=feature_names,
    )

    X = X.reindex(
        columns=pd.MultiIndex.from_product(
            [feature_names, HOURS]
        )
    )

    X.columns = [
        f"{feature}_h{hour:02d}"
        for feature, hour in X.columns
    ]

    # 4. Seven weekday indicators.

    daily = subset.groupby("origin").first()

    for day in range(7):

        X[f"dow_{day}"] = (
            daily["dow"] == day
        ).astype(int)

    # 5. Construct hourly target matrix.

    Y = subset.pivot(
        index="origin",
        columns="hour",
        values="price",
    ).reindex(columns=HOURS)

    Y = Y.reindex(X.index)

    assert X.shape[1] == N_FEATURES
    assert Y.shape[1] == 24

    # 6. Remove initial training days for which
    # historical exogenous forecasts do not exist.

    valid = (
        np.isfinite(X.to_numpy()).all(axis=1)
        & np.isfinite(Y.to_numpy()).all(axis=1)
    )

    removed = X.index[~valid]

    if len(removed) > 0:

        print(
            f"N+{horizon} {split}: "
            f"missing history for {len(removed)} days"
        )

        print("Affected origins:", removed.tolist())

        # Validation observations must not be removed.
        if split != "train":
            raise ValueError(
                "Missing validation or test features"
            )

        X = X.loc[valid]
        Y = Y.loc[valid]

    assert X.index.equals(Y.index)

    return X, Y


def main():

    df = pd.read_parquet(DATA)

    print("\n===== LEAR-TRADITIONAL =====")

    for horizon in [1, 2]:

        print(f"\nHorizon N+{horizon}")

        for split in ["train", "val"]:

            X, Y = prepare_traditional(
                df, horizon, split
            )

            print(f"\nSplit: {split}")
            print("X shape:", X.shape)
            print("Y shape:", Y.shape)

            print("First origin:", X.index.min())
            print("Last origin:", X.index.max())

            print("Missing X:", X.isna().sum().sum())
            print("Missing Y:", Y.isna().sum().sum())

            print(
                "Infinite X:",
                np.isinf(X.to_numpy()).sum()
            )


if __name__ == "__main__":
    main()
