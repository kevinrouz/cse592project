"""Compare model configurations on 2023, with each one fit on 2019-2022.

Selecting a configuration by its 2024 validation score would tune the model to
the year used to report results, so the choice is made on the last training year
instead, using the same probe fit that train.py runs for early stopping.

Besides overall MAE, the table reports MAE and mean signed error on spike and
normal hours (spike = price above the 2019-2023 95th percentile), since the grid
features are meant to reduce spike underestimation without hurting normal hours.

Usage: python src/experiments.py [config ...]   (default: all candidate configs)
Writes reports/selection_2023.csv. When configs are named, only their rows are
replaced and the other rows are kept.
"""

import sys

import numpy as np
import pandas as pd

from metrics import QUANTILES, pinball
from train import CONFIGS, DATA, REPORTS, Asinh, fit_probe

CANDIDATES = ["base", "features", "recency", "regularized", "reg_recency", "grid_mw", "grid",
              "features_sw3", "features_sw10", "grid_sw3", "grid_sw10"]


def main(names):
    df = pd.read_parquet(DATA / "dataset.parquet")
    train = df[df["split"] == "train"]
    transform = Asinh(train["price"].to_numpy())
    spike_threshold = train["price"].quantile(0.95)
    rows = []
    for name in names:
        rounds, held = fit_probe(train, CONFIGS[name], transform)
        y = transform.inverse(held["z"].to_numpy())
        q = {c: transform.inverse(held[c].to_numpy()) for c in QUANTILES}
        spike = y > spike_threshold
        err = q["q50"] - y
        rows.append(
            {
                "config": name,
                "MAE": np.mean(np.abs(err)),
                "pinball": np.mean([pinball(y, q[c], a) for c, a in QUANTILES.items()]),
                "coverage": np.mean((y >= q["q10"]) & (y <= q["q90"])),
                "MAE_normal": np.mean(np.abs(err[~spike])),
                "MAE_spike": np.mean(np.abs(err[spike])),
                "bias_spike": np.mean(err[spike]),
                "coverage_spike": np.mean((y[spike] >= q["q10"][spike]) & (y[spike] <= q["q90"][spike])),
                **{f"rounds_{c}": r for c, r in rounds.items()},
            }
        )
        print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    path = REPORTS / "selection_2023.csv"
    if path.exists() and set(names) != set(CANDIDATES):
        out = pd.concat([pd.read_csv(path).query("config not in @names"), out], ignore_index=True)
    out.to_csv(path, index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:] or CANDIDATES)
