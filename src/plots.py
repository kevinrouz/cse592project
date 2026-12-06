"""Plot one well-forecast and one badly forecast 48-hour window from validation.

By default this picks, among 2024 origins, the one where LightGBM's 48-hour MAE is
lowest relative to the naive same-hour-yesterday forecast (a success case) and the
one with the largest LightGBM MAE overall (a failure case). Ranking by improvement
over naive avoids picking a flat, easy day as the success example. The plotted
model is the conformally calibrated one, whose median is the same as the
uncalibrated model's.

For before/after comparisons the automatic choice is a problem: after a model
change a different day can become the "worst", and the figure silently shows
other dates. --origins pins the dates, and --variants plots any number of
config:model pairs, one row each, so old and new forecasts appear side by side
for the same origins.

Usage:
  python src/plots.py [config]
      Auto-picked success/failure figure, writes reports/figures/examples.png.
      The default config is "final", which is now the spike-weighted model; the
      milestone report's examples.png came from "features", so rebuild it with
      `python src/plots.py features`.
  python src/plots.py --origins 2024-01-16 2024-01-14 2024-05-06 \\
                      --variants features:lightgbm_cqr final:lightgbm_cqr_risk_reserve
      One column per origin, one row per variant. config is the suffix of
      data/processed/val_predictions_<config>.parquet and model is a value of its
      "model" column. Writes to reports/spike_diagnostics/figures/, kept apart from
      the report figures, as examples_compare.png unless --out is given.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"
COMPARE_FIG = ROOT / "reports" / "spike_diagnostics" / "figures"
MODEL = "lightgbm_cqr"


def load(config):
    return pd.read_parquet(DATA / f"val_predictions_{config}.parquet")


def draw_origin(ax, preds, naive, origin, title, legend):
    lgbm = preds[preds["origin"] == origin].sort_values(["horizon", "hour"])
    naive = naive[naive["origin"] == origin].sort_values(["horizon", "hour"])
    x = range(1, 49)

    ax.fill_between(x, lgbm["q10"], lgbm["q90"], color="#9dc3e6", alpha=0.6, label="10-90% interval")
    ax.plot(x, lgbm["q50"], color="#1f4e79", lw=1.5, label="Median")
    ax.plot(x, naive["q50"], color="#7f7f7f", lw=1, ls="--", label="Naive (same hour, day N)")
    ax.plot(x, lgbm["price"], color="#c00000", lw=1.5, label="Actual")
    ax.axvline(24.5, color="black", lw=0.5)
    ax.set_xticks([1, 7, 13, 19, 25, 31, 37, 43, 48])
    ax.set_xticklabels(["N+1 1", "7", "13", "19", "N+2 1", "7", "13", "19", "24"], fontsize=8)
    ax.set_xlabel("Hour ending", fontsize=9)
    ax.set_title(title, fontsize=10)
    if legend:
        ax.legend(fontsize=7.5, loc="upper left", frameon=False)


def pick_origins(preds):
    """Auto-pick the success and failure origins for the milestone figure."""
    preds = preds.assign(err=(preds["price"] - preds["q50"]).abs())
    mae = preds.groupby(["origin", "model"])["err"].mean().unstack()
    # Require 48 complete hours so the plot is never missing a horizon.
    counts = preds[preds["model"] == MODEL].groupby("origin").size()
    mae = mae[counts.reindex(mae.index) == 48]

    success = (mae[MODEL] - mae["naive_day"]).idxmin()
    failure = mae[MODEL].idxmax()
    for name, origin in [("Success", success), ("Failure", failure)]:
        row = mae.loc[origin]
        print(f"{name}: origin {origin.date()}, LightGBM MAE {row[MODEL]:.1f}, naive MAE {row['naive_day']:.1f}")
    return [("Success", success), ("Failure", failure)]


def window_mae(preds, origin):
    p = preds[preds["origin"] == origin]
    return (p["price"] - p["q50"]).abs().mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", nargs="?", default="final",
                        help="predictions config for the default figure and the naive line (default: final)")
    parser.add_argument("--origins", nargs="+", help="forecast origin dates to plot, e.g. 2024-01-14")
    parser.add_argument("--variants", nargs="+", help="config:model pairs, one row each")
    parser.add_argument("--out", help="file name (saved in the default folder for the figure type), or a full path")
    args = parser.parse_args()

    base = load(args.config)
    naive = base[base["model"] == "naive_day"]
    variants = args.variants or [f"{args.config}:{MODEL}"]
    custom = bool(args.origins or args.variants)

    if args.origins:
        origins = [(None, pd.Timestamp(d)) for d in args.origins]
    else:
        origins = pick_origins(base)

    rows = []
    for spec in variants:
        config, _, model = spec.partition(":")
        model = model or MODEL
        preds = base if config == args.config else load(config)
        preds = preds[preds["model"] == model]
        if preds.empty:
            raise SystemExit(f"no rows for model '{model}' in val_predictions_{config}.parquet")
        for _, origin in origins:
            if (preds["origin"] == origin).sum() != 48:
                raise SystemExit(f"{spec}: origin {origin.date()} does not have 48 forecast hours")
        rows.append((f"{config}:{model}", preds))

    n_rows, n_cols = len(rows), len(origins)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 2.6 * n_rows), sharey=True, squeeze=False)
    for i, (label, preds) in enumerate(rows):
        for j, (name, origin) in enumerate(origins):
            title = f"{name}: issued {origin:%a %b %d, %Y}" if name else f"Issued {origin:%a %b %d, %Y}"
            if custom:
                mae = window_mae(preds, origin)
                title += f"\n{label}, 48-h MAE {mae:.1f}" if n_rows > 1 else f" (MAE {mae:.1f})"
                print(f"{label} origin {origin.date()}: 48-hour MAE {mae:.1f}")
            draw_origin(axes[i, j], preds, naive, origin, title, legend=(i == 0 and j == n_cols - 1))
        axes[i, 0].set_ylabel("$/MWh", fontsize=9)

    fig.tight_layout()
    out = Path(args.out) if args.out else Path("examples_compare.png" if custom else "examples.png")
    out = out if out.is_absolute() else (COMPARE_FIG if custom else FIG) / out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=250)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
