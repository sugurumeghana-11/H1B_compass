"""
Exploratory data analysis  (owner: Meghana)

Saves report-ready charts and summary tables to outputs/eda/.
Run after data_prep:  python -m src.eda
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import OUTPUT_DIR, PROCESSED_DIR  # noqa: E402

EDA_DIR = OUTPUT_DIR / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 9})
COLOR = "#2f5d8a"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(EDA_DIR / name)
    plt.close(fig)


def main() -> None:
    lca = pd.read_parquet(PROCESSED_DIR / "lca_clean.parquet")
    ey = pd.read_parquet(PROCESSED_DIR / "employer_year.parquet")
    names = pd.read_parquet(PROCESSED_DIR / "employer_names.parquet")

    # 1. Data quality summary
    quality = pd.DataFrame({
        "missing_%": lca.isna().mean().mul(100).round(2),
        "unique_values": lca.nunique(),
    })
    quality.to_csv(EDA_DIR / "data_quality.csv")

    # 2. Filings and employers per year
    by_year = lca.groupby("year").agg(filings=("employer_key", "size"), employers=("employer_key", "nunique"))
    by_year.to_csv(EDA_DIR / "filings_by_year.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    by_year["filings"].plot.bar(ax=ax[0], color=COLOR, title="H-1B LCA filings per fiscal year")
    by_year["employers"].plot.bar(ax=ax[1], color=COLOR, title="Filing employers per fiscal year")
    for a in ax:
        a.set_xlabel("")
    save(fig, "01_filings_by_year.png")

    # 3. Filing concentration: how many filings come from the top employers
    totals = ey.groupby("employer_key")["n_filings"].sum().sort_values(ascending=False)
    share = totals.cumsum() / totals.sum()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(range(1, len(share) + 1), share.values, color=COLOR)
    ax.set_xscale("log")
    ax.set(title="Concentration of filings", xlabel="Top N employers (log scale)", ylabel="Share of all filings")
    save(fig, "02_concentration.png")
    top = totals.head(20).rename(index=names.set_index("employer_key")["employer_name"])
    top.to_csv(EDA_DIR / "top20_employers.csv")

    # 4. Persistence: did employers that filed in year t-1 file again in year t?
    years = sorted(ey["year"].unique())
    active = ey.pivot_table(index="employer_key", columns="year", values="n_filings", fill_value=0) > 0
    rows = []
    for prev, cur in zip(years[:-1], years[1:]):
        filed_prev = active[prev]
        rows.append({"year": cur,
                     "repeat_rate_if_filed_last_year": active.loc[filed_prev, cur].mean(),
                     "return_rate_if_not": active.loc[~filed_prev & active.loc[:, :prev].any(axis=1), cur].mean()})
    persist = pd.DataFrame(rows).set_index("year")
    persist.to_csv(EDA_DIR / "persistence.csv")
    fig, ax = plt.subplots(figsize=(5, 3.2))
    persist.plot.bar(ax=ax, color=[COLOR, "#c7792e"], rot=0)
    ax.set(title="Year-to-year filing persistence", ylabel="Share filing in year", xlabel="", ylim=(0, 1.2))
    ax.legend(["Filed last year", "Filed before, not last year"], frameon=False, loc="upper center", ncol=2)
    save(fig, "03_persistence.png")

    # 5. Wage distribution and wage levels
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    lca["annual_wage"].dropna().clip(upper=300_000).plot.hist(bins=60, ax=ax[0], color=COLOR,
                                                              title="Annual offered wage (capped at $300k)")
    ax[0].set_xlabel("USD")
    lca["wage_level"].value_counts().sort_index().plot.bar(ax=ax[1], color=COLOR, rot=0,
                                                          title="Prevailing wage level (I-IV)")
    ax[1].set_xlabel("")
    save(fig, "04_wages.png")

    # 6. Top occupations and states
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    lca["soc_title"].value_counts().head(10).iloc[::-1].plot.barh(ax=ax[0], color=COLOR, title="Top 10 occupations")
    lca["worksite_state"].value_counts().head(15).plot.bar(ax=ax[1], color=COLOR, title="Top 15 worksite states")
    ax[0].set_ylabel("")
    ax[1].set_xlabel("")
    save(fig, "05_occupations_states.png")

    # 7. Employer name matching effect
    variants = names["name_variants"].value_counts().sort_index()
    variants.to_csv(EDA_DIR / "name_variants.csv")
    print(f"Saved EDA charts and tables to {EDA_DIR}")
    print(persist.round(3).to_string())


if __name__ == "__main__":
    main()
