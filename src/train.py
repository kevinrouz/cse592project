"""Fit the naive baselines and LightGBM quantile models, then score them on validation.

LightGBM is trained in a variance-stabilized space z = asinh((price - c) / s), with
c and s the median and median absolute deviation of training prices. Because
quantiles commute with monotone transforms, the q10/q50/q90 predicted for z map
back through the inverse transform to q10/q50/q90 of price. The transform keeps a
handful of $5,000-$9,000 hours (most of them from Winter Storm Uri in February
2021) from dominating every split the trees make.

Each quantile model is first fit on 2019-2022 with early stopping on 2023. That
"probe" fit sets the number of boosting rounds, and its 2023 predictions are the
held-out errors used to calibrate the intervals. The final model is then refit on
all of 2019-2023 with the same number of rounds. The validation year is never used
for fitting, stopping, model selection or the initial calibration.

Usage: python src/train.py [config]   (config is a key of CONFIGS; default "final")
Writes reports/val_metrics_<config>.csv and data/processed/val_predictions_<config>.parquet.
"""

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from metrics import QUANTILES, diebold_mariano, report

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

BASE_FEATURES = [
    "horizon", "hour", "dow", "month", "holiday", "doy_sin", "doy_cos",
    "price_d0", "price_d1", "price_d6", "price_week",
    "price_d0_mean", "price_d0_max", "price_d0_min",
    "load", "wind", "solar", "net_load", "solar_share", "wind_share",
    "net_load_day_mean", "net_load_day_max", "net_load_day_min",
    "gas_price",
]
NEW_FEATURES = ["price_7d_mean", "price_7d_max", "net_load_d0", "net_load_change"]
# Supply-side forecasts from ERCOT's adequacy and outage reports (see dataset.py and
# reports/spike_diagnostics/spikechanges_writeup.md). GRID_FEATURES_MW uses raw MW
# levels, which drift upward with fleet growth and did worse on 2023; GRID_FEATURES
# uses reserve as a share of load, which is stable across years.
GRID_FEATURES_MW = ["capacity", "outage", "reserve", "reserve_ratio", "reserve_day_min", "reserve_change"]
GRID_FEATURES = ["outage", "reserve_ratio", "reserve_ratio_day_min", "reserve_ratio_change"]
BASE_PARAMS = {
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbose": -1,
}
REGULARIZED = {**BASE_PARAMS, "num_leaves": 15, "min_data_in_leaf": 500, "lambda_l2": 10.0}

# Candidate configurations, compared on 2023 by experiments.py. half_life is the
# age in years at which a training row's weight halves; None weights rows equally.
CONFIGS = {
    "base": dict(features=BASE_FEATURES, params=BASE_PARAMS, half_life=None),
    "features": dict(features=BASE_FEATURES + NEW_FEATURES, params=BASE_PARAMS, half_life=None),
    "recency": dict(features=BASE_FEATURES + NEW_FEATURES, params=BASE_PARAMS, half_life=2),
    "regularized": dict(features=BASE_FEATURES + NEW_FEATURES, params=REGULARIZED, half_life=None),
    "reg_recency": dict(features=BASE_FEATURES + NEW_FEATURES, params=REGULARIZED, half_life=2),
    "grid_mw": dict(features=BASE_FEATURES + NEW_FEATURES + GRID_FEATURES_MW, params=BASE_PARAMS, half_life=None),
    "grid": dict(features=BASE_FEATURES + NEW_FEATURES + GRID_FEATURES, params=BASE_PARAMS, half_life=None),
}
# Spike-weighted versions of the current final features and of the grid features,
# at two weights. The grid features may matter more once spikes carry more weight.
for _w in (3, 10):
    CONFIGS[f"features_sw{_w}"] = dict(CONFIGS["features"], spike_weight=float(_w))
    CONFIGS[f"grid_sw{_w}"] = dict(CONFIGS["grid"], spike_weight=float(_w))
# Chosen on 2023 before scoring 2024 (reports/selection_2023.csv): best pinball loss,
# spike bias nearly halved, normal-hour MAE within 1%. grid_sw10 had lower MAE but
# worse pinball and spike coverage. The previous final was "features".
CONFIGS["final"] = CONFIGS["features_sw3"]


class Asinh:
    def __init__(self, y):
        self.c = np.median(y)
        self.s = np.median(np.abs(y - self.c))

    def forward(self, y):
        return np.arcsinh((y - self.c) / self.s)

    def inverse(self, z):
        return np.sinh(z) * self.s + self.c


def naive(df, column):
    return df[["origin", "date", "hour", "horizon", "price"]].assign(
        q10=np.nan, q50=df[column], q90=np.nan
    )


def weights(df, config):
    """Row weights for training, or None for equal weights.

    half_life: age in years at which a row's weight halves.
    spike_weight: extra weight on spike rows, i.e. rows whose actual price is above
    the 95th percentile of the rows being fit. The median loss otherwise gives the
    ~5% of spike hours little say, so the model learns to under-predict them. Labels
    come only from the rows being fit, never from the year being predicted.
    """
    w = np.ones(len(df))
    if config.get("half_life") is not None:
        age = df["date"].dt.year.max() - df["date"].dt.year
        w *= (0.5 ** (age / config["half_life"])).to_numpy()
    spike_weight = config.get("spike_weight", 1.0)
    if spike_weight != 1.0:
        w[(df["price"] > df["price"].quantile(0.95)).to_numpy()] *= spike_weight
    return None if (w == 1.0).all() else w


def fit_probe(train, config, transform):
    """Fit on all but the last training year, stopping early on that year.

    Returns the round count per quantile and the z-space predictions for the
    held-out year, which double as the calibration set.
    """
    last = train["date"].dt.year.max()
    inner, held = train[train["date"].dt.year < last], train[train["date"].dt.year == last]
    feats = config["features"]
    rounds, z_held = {}, held[["origin", "date", "hour", "horizon"]].copy()
    z_held["z"] = transform.forward(held["price"].to_numpy())
    for col, q in QUANTILES.items():
        model = lgb.train(
            {**config["params"], "objective": "quantile", "alpha": q},
            lgb.Dataset(inner[feats], transform.forward(inner["price"]), weight=weights(inner, config)),
            num_boost_round=3000,
            valid_sets=[lgb.Dataset(held[feats], transform.forward(held["price"]))],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        rounds[col] = model.best_iteration
        z_held[col] = model.predict(held[feats], num_iteration=model.best_iteration)
    return rounds, z_held


def fit_final(train, target, config, transform, rounds):
    feats = config["features"]
    out = target[["origin", "date", "hour", "horizon", "price"]].copy()
    models = {}
    for col, q in QUANTILES.items():
        models[col] = lgb.train(
            {**config["params"], "objective": "quantile", "alpha": q},
            lgb.Dataset(train[feats], transform.forward(train["price"]), weight=weights(train, config)),
            rounds[col],
        )
        out[col] = models[col].predict(target[feats])
    out["z"] = transform.forward(target["price"].to_numpy())
    return out, models


def conformal_offsets(cal):
    """Asymmetric CQR offsets (Romano et al., 2019) from a calibration table in z space.

    The lower offset is the 90th percentile of how far actuals fell below q10, so
    that after shifting q10 down by it about 10% of hours land below; likewise for
    q90. Offsets can be negative, which narrows an interval that was too wide.
    """
    n = len(cal)
    level = min(1.0, (1 - 0.1) * (1 + 1 / n))
    return np.quantile(cal["q10"] - cal["z"], level), np.quantile(cal["z"] - cal["q90"], level)


def calibrate_static(pred, cal):
    out = pred.copy()
    for h in (1, 2):
        lo, hi = conformal_offsets(cal[cal["horizon"] == h])
        m = out["horizon"] == h
        out.loc[m, "q10"] -= lo
        out.loc[m, "q90"] += hi
    return out


def calibrate_rolling(pred, cal, window_days=90):
    """Recompute CQR offsets each origin day from the most recent realized errors.

    At origin D the only errors that may be used are those for target days on or
    before D, since later prices are not yet known at 9 AM. The pool starts with
    the held-out year's errors and grows with each realized validation error, and
    only the last `window_days` of target dates are used.
    """
    pool = pd.concat([cal, pred])
    out = pred.copy()
    for origin, idx in out.groupby("origin").groups.items():
        recent = pool[(pool["date"] <= origin) & (pool["date"] > origin - pd.Timedelta(days=window_days))]
        for h in (1, 2):
            lo, hi = conformal_offsets(recent[recent["horizon"] == h])
            rows = idx[out.loc[idx, "horizon"].to_numpy() == h]
            out.loc[rows, "q10"] -= lo
            out.loc[rows, "q90"] += hi
    return out


""" 
Spike-aware calibration. A single pair of CQR offsets per horizon is dominated by
ordinary hours, so it barely widens intervals where spikes happen (static CQR
spike coverage was 59%/50% in 2024). Instead, each row gets a risk flag computed
only from the raw model output, which exists at forecast time: the raw q90 lies
above the spike threshold. Offsets are then computed separately for flagged and
unflagged rows, per horizon (group-conditional or "Mondrian" conformal).

The guarantee is ~80% coverage within each *flagged* group, not within actual
spike hours, whose label is unknown at 9 AM. How close spike-hour coverage gets to
80% depends on how many actual spikes the flag catches.

The q90 rule misses spikes the model does not see coming at all, such as May 8,
2024. The optional second rule also flags hours whose forecast reserve ratio
(available capacity minus load, over load; see dataset.py) is in the tightest
tenth of training hours. In 2019-2023 a third or more of those hours were spikes.
"""

MIN_GROUP = 100  # fewer calibration rows than this in a group -> fall back to the horizon pool
RESERVE_QUANTILE = 0.10  # reserve ratio below this training quantile counts as tight


def risk_flag(pred, z_threshold, ratio_cut=None):
    flag = pred["q90"].to_numpy() > z_threshold
    if ratio_cut is not None:
        # Missing reserve forecasts (<0.1% of rows) compare False, i.e. not tight.
        flag |= pred["reserve_ratio"].to_numpy() < ratio_cut
    return flag


def group_offsets(cal, h, risky, z_threshold, ratio_cut=None):
    pool = cal[cal["horizon"] == h]
    group = pool[risk_flag(pool, z_threshold, ratio_cut) == risky]
    return conformal_offsets(group if len(group) >= MIN_GROUP else pool)


def calibrate_static_risk(pred, cal, z_threshold, ratio_cut=None):
    out = pred.copy()
    flag = risk_flag(pred, z_threshold, ratio_cut)
    for h in (1, 2):
        for risky in (False, True):
            lo, hi = group_offsets(cal, h, risky, z_threshold, ratio_cut)
            m = (out["horizon"].to_numpy() == h) & (flag == risky)
            out.loc[m, "q10"] -= lo
            out.loc[m, "q90"] += hi
    return out


def calibrate_rolling_risk(pred, cal, z_threshold, ratio_cut=None, window_days=90):
    """Rolling CQR with separate offsets for flagged rows.

    Flagged rows are rare, so a 90-day window often holds too few of them. When it
    does, the flagged group uses every realized error up to the origin instead.
    Only target days on or before the origin are used, as in calibrate_rolling.
    """
    pool = pd.concat([cal, pred])
    pool = pool.assign(risky=risk_flag(pool, z_threshold, ratio_cut))
    out = pred.copy()
    flag = risk_flag(pred, z_threshold, ratio_cut)
    for origin, idx in out.groupby("origin").groups.items():
        origin = pd.Timestamp(origin)
        known = pool[pool["date"] <= origin]
        recent = known[known["date"] > origin - pd.Timedelta(days=window_days)]
        for h in (1, 2):
            for risky in (False, True):
                group = recent[(recent["horizon"] == h) & (recent["risky"] == risky)]
                if len(group) < MIN_GROUP:
                    group = known[(known["horizon"] == h) & (known["risky"] == risky)]
                if len(group) < MIN_GROUP:
                    group = recent[recent["horizon"] == h]
                lo, hi = conformal_offsets(group)
                pos = out.index.get_indexer(idx)
                rows = idx[(out["horizon"].to_numpy()[pos] == h) & (flag[pos] == risky)]
                out.loc[rows, "q10"] -= lo
                out.loc[rows, "q90"] += hi
    return out


def to_price(pred, transform):
    out = pred.copy()
    cols = list(QUANTILES)
    # Independently fitted (and separately shifted) quantiles can cross; sorting
    # restores q10 <= q50 <= q90 (the rearrangement of Chernozhukov et al., 2010).
    out[cols] = np.sort(transform.inverse(out[cols].to_numpy()), axis=1)
    return out.drop(columns=["z", "reserve_ratio"], errors="ignore")


def flag_report(name, table, z_spike, ratio_cut):
    """How well each risk rule picks out actual spikes; table needs z and q90 in z space."""
    spike = table["z"].to_numpy() > z_spike
    for label, cut in [("q90 only", None), ("q90 or tight reserve", ratio_cut)]:
        flag = risk_flag(table, z_spike, cut)
        parts = []
        for h in (1, 2):
            m = table["horizon"].to_numpy() == h
            f, s = flag[m], spike[m]
            parts.append(f"N+{h} flagged {f.sum()}, spikes caught {(f & s).sum()}/{s.sum()} "
                         f"(recall {(f & s).sum() / max(s.sum(), 1):.1%}, precision {(f & s).sum() / max(f.sum(), 1):.1%})")
        print(f"  {name}, {label}: " + "; ".join(parts), flush=True)


def run(df, config_name, target_split="val"):
    config = CONFIGS[config_name]
    train, target = df[df["split"] == "train"], df[df["split"] == target_split]
    transform = Asinh(train["price"].to_numpy())
    rounds, cal = fit_probe(train, config, transform)
    print(f"  {config_name} rounds: {rounds}", flush=True)
    pred, models = fit_final(train, target, config, transform, rounds)
    z_spike = transform.forward(np.array([train["price"].quantile(0.95)]))[0]
    # Reserve ratio for the risk flag; cal and pred keep the row index of the
    # training and target frames they were built from.
    ratio_cut = train["reserve_ratio"].quantile(RESERVE_QUANTILE)
    cal["reserve_ratio"] = train.loc[cal.index, "reserve_ratio"].to_numpy()
    pred["reserve_ratio"] = target.loc[pred.index, "reserve_ratio"].to_numpy()
    print(f"  tight reserve: reserve_ratio < {ratio_cut:.3f} (training {RESERVE_QUANTILE:.0%} quantile)")
    for name, table in [("calibration 2023", cal), (f"{target_split} target", pred)]:
        flag_report(name, table, z_spike, ratio_cut)
    forecasts = {
        "naive_day": naive(target, "price_d0"),
        "naive_week": naive(target, "price_week"),
        "lightgbm": to_price(pred, transform),
        "lightgbm_cqr": to_price(calibrate_static(pred, cal), transform),
        "lightgbm_cqr_rolling": to_price(calibrate_rolling(pred, cal), transform),
        "lightgbm_cqr_risk": to_price(calibrate_static_risk(pred, cal, z_spike), transform),
        "lightgbm_cqr_risk_rolling": to_price(calibrate_rolling_risk(pred, cal, z_spike), transform),
        "lightgbm_cqr_risk_reserve": to_price(calibrate_static_risk(pred, cal, z_spike, ratio_cut), transform),
        "lightgbm_cqr_risk_reserve_rolling": to_price(
            calibrate_rolling_risk(pred, cal, z_spike, ratio_cut), transform),
    }
    return forecasts, models


def main(config_name="final"):
    df = pd.read_parquet(DATA / "dataset.parquet")
    spike = df.loc[df["split"] == "train", "price"].quantile(0.95)
    print(f"spike threshold (train 95th pct): ${spike:.2f}/MWh")
    forecasts, models = run(df, config_name)
    metrics = report(forecasts, spike)

    REPORTS.mkdir(exist_ok=True)
    metrics.to_csv(REPORTS / f"val_metrics_{config_name}.csv", index=False)
    preds = pd.concat(f.assign(model=name) for name, f in forecasts.items())
    preds.to_parquet(DATA / f"val_predictions_{config_name}.parquet")
    feats = CONFIGS[config_name]["features"]
    importance = pd.Series(models["q50"].feature_importance("gain"), feats)
    importance.sort_values(ascending=False).to_csv(REPORTS / f"feature_importance_{config_name}.csv")

    dm = []
    for h in (1, 2):
        for ref in ("naive_day", "naive_week"):
            stat, p = diebold_mariano(forecasts["lightgbm"], forecasts[ref], h)
            dm.append({"horizon": f"D+{h}", "versus": ref, "DM": stat, "p_value": p})
    dm = pd.DataFrame(dm)
    dm.to_csv(REPORTS / f"val_dm_{config_name}.csv", index=False)

    pd.set_option("display.width", 220)
    cols = ["model", "horizon", "regime", "MAE", "rMAE", "RMSE", "pinball", "coverage", "width", "winkler",
            "spike_prec_q50", "spike_rec_q50", "spike_prec_q90", "spike_rec_q90"]
    print(metrics[cols].round(3).to_string(index=False))
    print(dm.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "final")
