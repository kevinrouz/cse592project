
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.linear_model import (
    Lasso,
    LassoLarsIC,
    LinearRegression,
)

from lear import prepare_data
from lear_traditional import prepare_traditional

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

VALID_VARIANTS = [
    "extended",
    "traditional",
]


class AsinhScaler:
    """Median/MAD-based asinh transformation."""

    def fit(self, X):
        X = np.asarray(X, dtype=float)

        self.center = np.median(X, axis=0)
        self.scale = np.median(
            np.abs(X - self.center),
            axis=0,
        )

        # Handle features whose MAD is zero.
        std = np.std(X, axis=0)

        self.scale = np.where(
            self.scale > 1e-12,
            self.scale,
            np.where(std > 1e-12, std, 1.0),
        )

        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)

        return np.arcsinh(
            (X - self.center) / self.scale
        )

    def inverse_transform(self, Z):
        Z = np.asarray(Z, dtype=float)

        return (
            np.sinh(Z) * self.scale + self.center
        )


def train_horizon(df, horizon, variant="extended"):

    # 1. Prepare features based on LEAR variant.

    if variant == "traditional":

        X_train, Y_train = prepare_traditional(
            df, horizon, "train"
        )

        X_val, Y_val = prepare_traditional(
            df, horizon, "val"
        )

    else:

        X_train, Y_train = prepare_data(
            df, horizon, "train", variant
        )

        X_val, Y_val = prepare_data(
            df, horizon, "val", variant
        )

    # 2. Ensure training labels are already known
    # at the first validation forecast origin.

    cutoff = X_val.index.min()

    target_dates = (
        X_train.index
        + pd.to_timedelta(horizon, unit="D")
    )

    safe = target_dates <= cutoff

    X_train = X_train.loc[safe].copy()
    Y_train = Y_train.loc[safe].copy()

    assert X_train.index.equals(Y_train.index)
    assert X_val.index.equals(Y_val.index)
    assert X_train.columns.equals(X_val.columns)

    # 3. Handle missing and infinite feature values.
    # Calculate imputation values from training only.

    X_train = X_train.replace(
        [np.inf, -np.inf], np.nan
    )

    X_val = X_val.replace(
        [np.inf, -np.inf], np.nan
    )

    missing_train = X_train.isna().sum().sum()
    missing_val = X_val.isna().sum().sum()

    train_medians = X_train.median()

    X_train = X_train.fillna(train_medians)
    X_val = X_val.fillna(train_medians)

    assert np.isfinite(X_train.to_numpy()).all()
    assert np.isfinite(X_val.to_numpy()).all()
    assert np.isfinite(Y_train.to_numpy()).all()
    assert np.isfinite(Y_val.to_numpy()).all()

    print(f"\n=== LEAR-{variant.upper()} N+{horizon} ===")
    print("Training cutoff:", cutoff)
    print("X_train:", X_train.shape)
    print("Y_train:", Y_train.shape)
    print("X_val:", X_val.shape)
    print("Y_val:", Y_val.shape)
    print("First training origin:", X_train.index.min())
    print("Last training origin:", X_train.index.max())
    print("Imputed training values:", missing_train)
    print("Imputed validation values:", missing_val)

    # 4. Scale continuous input features.
    # Keep weekday and holiday indicators unchanged.

    continuous = [
        c for c in X_train.columns
        if not c.startswith("dow_")
        and c != "holiday"
    ]

    X_scaler = AsinhScaler().fit(
        X_train[continuous]
    )

    Xtr = X_train.astype(float).copy()
    Xva = X_val.astype(float).copy()

    Xtr[continuous] = X_scaler.transform(
        X_train[continuous]
    )

    Xva[continuous] = X_scaler.transform(
        X_val[continuous]
    )

    # Remove constant training features.

    active = Xtr.std(axis=0) > 1e-12

    active_features = Xtr.columns[active].tolist()

    Xtr = Xtr.loc[:, active].to_numpy()
    Xva = Xva.loc[:, active].to_numpy()

    assert np.isfinite(Xtr).all()
    assert np.isfinite(Xva).all()

    print("Original features:", X_train.shape[1])
    print("Nonconstant features:", Xtr.shape[1])
    print("Removed constant features:", (~active).sum())

    predictions = pd.DataFrame(
        index=X_val.index,
        columns=range(1, 25),
        dtype=float,
    )

    model_info = []

    # 5. Train one LASSO model for each hour.

    for hour in range(1, 25):

        y_train = Y_train[hour].to_numpy()

        y_scaler = AsinhScaler().fit(y_train)
        z_train = y_scaler.transform(y_train)

        # Select regularization strength using AIC.

        selector = LassoLarsIC(
            criterion="aic",
            max_iter=1000,
        )

        selector.fit(Xtr, z_train)

        alpha = float(selector.alpha_)

        # Refit with the selected alpha.

        if alpha <= 1e-12:

            model = LinearRegression()

        else:

            model = Lasso(
                alpha=alpha,
                max_iter=20000,
                tol=1e-5,
            )

        model.fit(Xtr, z_train)

        # 6. Predict validation prices.

        z_pred = model.predict(Xva)

        y_pred = y_scaler.inverse_transform(
            z_pred
        )

        assert np.isfinite(y_pred).all()

        predictions[hour] = y_pred

        nonzero = int(
            np.count_nonzero(
                np.abs(model.coef_) > 1e-8
            )
        )

        mae = np.mean(
            np.abs(Y_val[hour].to_numpy() - y_pred)
        )

        model_info.append({
            "model": f"lear_{variant}",
            "horizon": horizon,
            "hour": hour,
            "alpha": alpha,
            "total_features": X_train.shape[1],
            "available_features": len(active_features),
            "nonzero_features": nonzero,
            "MAE": mae,
        })

        print(
            f"LEAR-{variant.upper()} | "
            f"N+{horizon} | "
            f"Hour {hour:02d} | "
            f"alpha={alpha:.6f} | "
            f"features={nonzero}/{Xtr.shape[1]} | "
            f"MAE={mae:.3f}",
            flush=True,
        )

    # 7. Convert predictions back to hourly rows.

    pred_long = predictions.rename_axis(
        index="origin",
        columns="hour",
    ).stack().rename("lear_prediction")

    pred_long = pred_long.reset_index()

    pred_long["horizon"] = horizon

    actual = df[
        (df["split"] == "val")
        & (df["horizon"] == horizon)
    ][[
        "origin",
        "date",
        "hour",
        "horizon",
        "price",
        "price_d0",
    ]]

    result = actual.merge(
        pred_long,
        on=["origin", "hour", "horizon"],
        validate="one_to_one",
    )

    assert len(result) == len(actual)

    assert np.isfinite(
        result["lear_prediction"]
    ).all()

    return result, pd.DataFrame(model_info)


def evaluate(df):

    error = df["price"] - df["lear_prediction"]

    naive_error = (
        df["price"] - df["price_d0"]
    ).abs().mean()

    mae = error.abs().mean()

    return {
        "MAE": mae,
        "RMSE": np.sqrt((error ** 2).mean()),
        "rMAE": (
            mae / naive_error
            if naive_error > 0 else np.nan
        ),
        "n": len(df),
    }


def main(variant="extended"):

    if variant not in VALID_VARIANTS:
        raise ValueError(
            "Variant must be 'extended' "
            "or 'traditional'"
        )

    print(f"\nRunning LEAR-{variant.upper()}")

    df = pd.read_parquet(
        DATA / "dataset.parquet"
    )

    predictions = []
    model_details = []

    for horizon in [1, 2]:

        result, details = train_horizon(
            df, horizon, variant
        )

        predictions.append(result)
        model_details.append(details)

    predictions = pd.concat(
        predictions,
        ignore_index=True,
    )

    model_details = pd.concat(
        model_details,
        ignore_index=True,
    )

    assert len(predictions) == 17568
    assert len(model_details) == 48

    # 8. Calculate evaluation metrics.

    spike = df.loc[
        df["split"] == "train", "price"
    ].quantile(0.95)

    results = []

    for horizon in ["all", 1, 2]:

        subset = predictions

        if horizon != "all":

            subset = subset[
                subset["horizon"] == horizon
            ]

        for regime in ["all", "normal", "spike"]:

            group = subset

            if regime == "normal":

                group = group[
                    group["price"] <= spike
                ]

            elif regime == "spike":

                group = group[
                    group["price"] > spike
                ]

            results.append({
                "model": f"lear_{variant}",
                "horizon": horizon,
                "regime": regime,
                **evaluate(group),
            })

    metrics = pd.DataFrame(results)

    # 9. Save separate outputs for each variant.

    REPORTS.mkdir(parents=True, exist_ok=True)

    prediction_path = (
        DATA / f"val_predictions_lear_{variant}.parquet"
    )

    metrics_path = (
        REPORTS / f"val_metrics_lear_{variant}.csv"
    )

    details_path = (
        REPORTS / f"lear_model_details_{variant}.csv"
    )

    predictions.to_parquet(
        prediction_path,
        index=False,
    )

    metrics.to_csv(
        metrics_path,
        index=False,
    )

    model_details.to_csv(
        details_path,
        index=False,
    )

    print(
        f"\n=== LEAR-{variant.upper()} "
        "VALIDATION RESULTS ==="
    )

    print(metrics.round(3).to_string(index=False))

    print(f"\nSpike threshold: ${spike:.2f}")

    print("\nSaved outputs:")
    print(prediction_path)
    print(metrics_path)
    print(details_path)


if __name__ == "__main__":

    variant = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "extended"
    )

    main(variant)
