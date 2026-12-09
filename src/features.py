"""
Step 2 - Feature engineering  (owner: Meghana)

For every target year t, each employer that filed at least once before t gets one row.
All features use ONLY years < t, and the label says whether the employer filed in year t.
This keeps the setup honest: the model never sees the year it is predicting.

Output: data/processed/features.parquet
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import PROCESSED_DIR, MIN_HISTORY_YEARS, MIN_PAST_FILINGS  # noqa: E402

NUMERIC_FEATURES = [
    "filings_lag1", "filings_lag2", "filings_lag3", "total_past_filings",
    "years_active", "consistency", "years_since_first", "years_since_last",
    "trend_3y", "growth_1y", "median_wage", "mean_wage_level", "n_soc", "n_states", "cert_rate",
]
CATEGORICAL_FEATURES = ["top_soc_major", "top_state"]
ATTRIBUTES = ["median_wage", "mean_wage_level", "n_soc", "n_states", "cert_rate", "top_soc_major", "top_state"]


def build_panel(ey: pd.DataFrame, target_year: int) -> pd.DataFrame:
    first_year = int(ey["year"].min())
    hist = ey[ey["year"] < target_year]
    years = list(range(first_year, target_year))

    counts = (hist.pivot_table(index="employer_key", columns="year", values="n_filings",
                               aggfunc="sum", fill_value=0)
              .reindex(columns=years, fill_value=0))
    active = counts > 0

    f = pd.DataFrame(index=counts.index)
    for lag in (1, 2, 3):
        y = target_year - lag
        f[f"filings_lag{lag}"] = counts[y] if y in counts.columns else 0
    f["filed_last_year"] = (f["filings_lag1"] > 0).astype(int)
    f["total_past_filings"] = counts.sum(axis=1)
    f["years_active"] = active.sum(axis=1)
    f["consistency"] = f["years_active"] / len(years)
    f["years_since_first"] = target_year - active.idxmax(axis=1).astype(int)
    f["years_since_last"] = target_year - active.iloc[:, ::-1].idxmax(axis=1).astype(int)

    window = years[-3:]
    if len(window) >= 2:
        x = np.array(window, dtype=float) - np.mean(window)
        y_log = np.log1p(counts[window].to_numpy(dtype=float))
        f["trend_3y"] = (y_log * x).sum(axis=1) / (x ** 2).sum()
    else:
        f["trend_3y"] = 0.0
    f["growth_1y"] = np.log1p(f["filings_lag1"]) - np.log1p(f["filings_lag2"])

    # wage / occupation / location from the most recent year the employer filed
    last = hist.sort_values("year").groupby("employer_key").tail(1).set_index("employer_key")
    f = f.join(last[ATTRIBUTES])

    if target_year in set(ey["year"]):
        cur = ey.loc[ey["year"] == target_year].set_index("employer_key")["n_filings"]
        f["label"] = f.index.to_series().map(cur).fillna(0).gt(0).astype(int).values
    else:
        f["label"] = np.nan                                     # future year: nothing to compare against
    f["target_year"] = target_year
    f = f[f["total_past_filings"] >= MIN_PAST_FILINGS]
    return f.reset_index()


def build_all(ey: pd.DataFrame, include_next_year: bool = True) -> pd.DataFrame:
    first, last = int(ey["year"].min()), int(ey["year"].max())
    targets = list(range(first + MIN_HISTORY_YEARS, last + 1))
    if include_next_year:
        targets.append(last + 1)                                # rows used for the dashboard forecast
    return pd.concat([build_panel(ey, t) for t in targets], ignore_index=True)


def main() -> None:
    ey = pd.read_parquet(PROCESSED_DIR / "employer_year.parquet")
    feats = build_all(ey)
    feats.to_parquet(PROCESSED_DIR / "features.parquet", index=False)
    summary = feats.groupby("target_year").agg(employers=("employer_key", "size"),
                                                filed_rate=("label", "mean"))
    print("Feature panel by target year:")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
