
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "dataset.parquet"

HOURS = list(range(1, 25))

EXTENDED_HOURLY_FEATURES = [
    "price_d0",
    "price_d1",
    "price_d6",
    "price_week",
    "load",
    "wind",
    "solar",
    "net_load",
    "net_load_d0",
    "net_load_change",
    "solar_share",
    "wind_share",
    "price_7d_mean",
    "price_7d_max",
]

EXTENDED_DAILY_FEATURES = [
    "gas_price",
    "price_d0_mean",
    "price_d0_max",
    "price_d0_min",
    "net_load_day_mean",
    "net_load_day_max",
    "net_load_day_min",
    "month",
    "holiday",
    "doy_sin",
    "doy_cos",
]

FEATURE_CONFIGS = {
    "extended": {
        "hourly": EXTENDED_HOURLY_FEATURES,
        "daily": EXTENDED_DAILY_FEATURES,
        "n_features": 354,
    },
}


def prepare_data(df, horizon, split, variant="extended"):

    config = FEATURE_CONFIGS[variant]

    hourly_features = config["hourly"]
    daily_features = config["daily"]

    subset = df[
        (df["horizon"] == horizon)
        & (df["split"] == split)
    ].copy()

    subset = subset.sort_values(["origin", "hour"])

    counts = subset.groupby("origin")["hour"].size()

    assert (counts == 24).all(), "Incomplete days"

    # Expand hourly features into daily profiles.
    X = subset.pivot(
        index="origin",
        columns="hour",
        values=hourly_features,
    )

    X = X.reindex(
        columns=pd.MultiIndex.from_product(
            [hourly_features, HOURS]
        )
    )

    X.columns = [
        f"{feature}_h{hour:02d}"
        for feature, hour in X.columns
    ]

    daily = subset.groupby("origin").first()

    # Daily features do not need 24 copies.
    for feature in daily_features:
        X[feature] = daily[feature]

    # One-hot encoding for weekdays.
    for day in range(7):
        X[f"dow_{day}"] = (
            daily["dow"] == day
        ).astype(int)

    # Construct 24 hourly target prices.
    Y = subset.pivot(
        index="origin",
        columns="hour",
        values="price",
    ).reindex(columns=HOURS)

    Y = Y.reindex(X.index)

    assert X.index.equals(Y.index)
    assert X.shape[1] == config["n_features"]
    assert Y.shape[1] == 24

    return X, Y


def main():

    df = pd.read_parquet(DATA)

    for variant in ["extended"]:

        print(f"\n===== LEAR-{variant.upper()} =====")

        for horizon in [1, 2]:

            print(f"\nHorizon N+{horizon}")

            for split in ["train", "val"]:

                X, Y = prepare_data(
                    df, horizon, split, variant
                )

                print(f"\nSplit: {split}")
                print("X shape:", X.shape)
                print("Y shape:", Y.shape)

                print(
                    "Missing X:",
                    X.isna().sum().sum()
                )

                print(
                    "Missing Y:",
                    Y.isna().sum().sum()
                )

                print(
                    "Infinite X:",
                    np.isinf(X).sum().sum()
                )

                missing = X[X.isna().any(axis=1)]

                if not missing.empty:
                    print(
                        "Missing feature origins:",
                        missing.index.tolist()
                    )


if __name__ == "__main__":
    main()
