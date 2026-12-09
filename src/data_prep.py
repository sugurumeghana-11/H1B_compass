"""
Step 1 - Data cleaning and employer name matching  (owner: Akhila)

Reads every LCA file in data/raw (.csv / .xlsx), keeps H-1B filings,
cleans wages, wage levels, SOC codes and states, standardises employer
names, and writes the tables the rest of the pipeline uses.

Outputs (data/processed/):
    lca_clean.parquet        one row per filing (slim columns)
    employer_year.parquet    one row per employer per fiscal year
    employer_names.parquet   employer_key -> display name
    employer_soc.parquet     employer x year x occupation counts
    employer_state.parquet   employer x year x worksite state counts
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import RAW_DIR, PROCESSED_DIR, VISA_CLASSES  # noqa: E402

# DOL column names (FY2020+), plus older/alternate spellings -> our names
COLUMN_MAP = {
    "CASE_NUMBER": "case_number",
    "CASE_STATUS": "case_status",
    "VISA_CLASS": "visa_class",
    "EMPLOYER_NAME": "employer_name",
    "SOC_CODE": "soc_code",
    "SOC_TITLE": "soc_title",
    "SOC_NAME": "soc_title",
    "JOB_TITLE": "job_title",
    "WORKSITE_STATE": "worksite_state",
    "WORKSITE_STATE_1": "worksite_state",
    "WORKSITE_CITY": "worksite_city",
    "WORKSITE_CITY_1": "worksite_city",
    "WAGE_RATE_OF_PAY_FROM": "wage_from",
    "WAGE_RATE_OF_PAY_FROM_1": "wage_from",
    "WAGE_UNIT_OF_PAY": "wage_unit",
    "WAGE_UNIT_OF_PAY_1": "wage_unit",
    "PREVAILING_WAGE": "prevailing_wage",
    "PREVAILING_WAGE_1": "prevailing_wage",
    "PW_UNIT_OF_PAY": "pw_unit",
    "PW_UNIT_OF_PAY_1": "pw_unit",
    "PW_WAGE_LEVEL": "pw_wage_level",
    "PW_WAGE_LEVEL_1": "pw_wage_level",
    "RECEIVED_DATE": "received_date",
    "CASE_SUBMITTED": "received_date",
    "DECISION_DATE": "decision_date",
    "YEAR": "year",
    "FISCAL_YEAR": "year",
    "FY": "year",
}

UNIT_TO_YEAR = {"YEAR": 1, "MONTH": 12, "BI-WEEKLY": 26, "WEEK": 52, "HOUR": 2080}
LEVEL_MAP = {"I": 1, "II": 2, "III": 3, "IV": 4, "1": 1, "2": 2, "3": 3, "4": 4}

# Legal suffixes dropped from the end of employer names
SUFFIXES = {"INC", "INCORPORATED", "LLC", "LTD", "LIMITED", "CORP", "CORPORATION",
            "CO", "COMPANY", "LLP", "LP", "PC", "PLLC", "PLC", "PA"}
# Plural/singular variants merged (e.g. TECHNOLOGIES -> TECHNOLOGY)
TOKEN_MAP = {"TECHNOLOGIES": "TECHNOLOGY", "SOLUTIONS": "SOLUTION", "SERVICES": "SERVICE",
             "SYSTEMS": "SYSTEM", "CONSULTANTS": "CONSULTANT", "LABS": "LAB",
             "LABORATORIES": "LABORATORY", "INTL": "INTERNATIONAL", "UNIV": "UNIVERSITY",
             "AMER": "AMERICA", "&": "AND"}


def _norm_header(c: str) -> str:
    return str(c).strip().upper().replace(" ", "_")


def normalize_employer(name) -> str:
    """'ABC Technologies, Inc.' / 'ABC TECHNOLOGY' / 'The ABC Technologies LLC' -> 'ABC TECHNOLOGY'."""
    if not isinstance(name, str) or not name.strip():
        return ""
    s = name.upper()
    s = re.split(r"\s+(?:D/B/A|DBA|D\.B\.A\.?)\s+", s)[0]      # keep the legal name before "dba"
    s = s.replace("&", " AND ")
    s = re.sub(r"[^A-Z0-9 ]", " ", s)                           # drop punctuation
    tokens = [TOKEN_MAP.get(t, t) for t in s.split()]
    if tokens and tokens[0] == "THE":
        tokens = tokens[1:]
    while len(tokens) > 1 and tokens[-1] in SUFFIXES:
        tokens = tokens[:-1]
    return " ".join(tokens)


def _year_from_filename(path: Path):
    years = set(re.findall(r"(20\d{2})", path.stem))
    return int(years.pop()) if len(years) == 1 else None


def _fiscal_year(dates: pd.Series) -> pd.Series:
    """US federal fiscal year: Oct 1 - Sep 30 (Oct 2023 belongs to FY2024)."""
    d = pd.to_datetime(dates, errors="coerce")
    return (d.dt.year + (d.dt.month >= 10).astype("Int64")).astype("Int64")


def read_file(path: Path) -> pd.DataFrame:
    wanted = set(COLUMN_MAP)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, dtype=str, usecols=lambda c: _norm_header(c) in wanted,
                         low_memory=False, encoding_errors="replace")
    else:
        df = pd.read_excel(path, dtype=str)
        df = df[[c for c in df.columns if _norm_header(c) in wanted]]
    df.columns = [COLUMN_MAP[_norm_header(c)] for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]                    # keep first if two names map to one

    year = pd.to_numeric(df["year"], errors="coerce").astype("Int64") if "year" in df else None
    if year is None or year.isna().all():
        fy = _year_from_filename(path)
        if fy is not None:
            year = pd.Series(fy, index=df.index, dtype="Int64")
        else:
            date_col = "received_date" if "received_date" in df else "decision_date"
            year = _fiscal_year(df[date_col])
    df["year"] = year
    df["source_file"] = path.name
    print(f"  {path.name}: {len(df):,} rows, years {sorted(df['year'].dropna().unique().tolist())}")
    return df


def _to_number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(r"[$,\s]", "", regex=True), errors="coerce")


def _annualize(amount: pd.Series, unit: pd.Series) -> pd.Series:
    mult = unit.astype(str).str.strip().str.upper().map(UNIT_TO_YEAR)
    out = amount * mult
    # drop clearly broken values (typos such as hourly wages entered as yearly)
    return out.where((out >= 15_000) & (out <= 1_000_000))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "visa_class" in df:
        df = df[df["visa_class"].str.strip().str.upper().isin(VISA_CLASSES)]
    df = df[df["year"].notna() & df["employer_name"].notna()]
    if "case_number" in df:
        df = df.drop_duplicates("case_number")

    df["employer_name"] = df["employer_name"].str.strip()
    df["employer_key"] = df["employer_name"].map(normalize_employer)
    df = df[df["employer_key"] != ""]

    status = df.get("case_status", pd.Series("", index=df.index)).fillna("").str.upper()
    df["certified"] = status.str.startswith("CERTIFIED").astype(int)

    df["annual_wage"] = _annualize(_to_number(df.get("wage_from", pd.Series(dtype=str))),
                                   df.get("wage_unit", pd.Series(dtype=str)))
    df["annual_pw"] = _annualize(_to_number(df.get("prevailing_wage", pd.Series(dtype=str))),
                                 df.get("pw_unit", pd.Series(dtype=str)))
    lvl = (df.get("pw_wage_level", pd.Series("", index=df.index)).fillna("").str.upper()
           .str.replace("LEVEL", "").str.strip())
    df["wage_level"] = lvl.map(LEVEL_MAP)

    soc = df.get("soc_code", pd.Series("", index=df.index)).fillna("").str.strip()
    df["soc_major"] = soc.str.extract(r"^(\d{2})")[0].fillna("NA")
    df["soc_title"] = df.get("soc_title", pd.Series("", index=df.index)).fillna("UNKNOWN").str.strip().str.upper()
    df["worksite_state"] = df.get("worksite_state", pd.Series("", index=df.index)).fillna("NA").str.strip().str.upper()
    df["year"] = df["year"].astype(int)

    keep = ["employer_key", "employer_name", "year", "certified", "annual_wage", "annual_pw",
            "wage_level", "soc_major", "soc_title", "worksite_state"]
    return df[keep].reset_index(drop=True)


def _mode(s: pd.Series):
    m = s.mode()
    return m.iloc[0] if len(m) else np.nan


def build_tables(lca: pd.DataFrame) -> dict:
    g = lca.groupby(["employer_key", "year"])
    ey = g.agg(n_filings=("certified", "size"),
               n_certified=("certified", "sum"),
               median_wage=("annual_wage", "median"),
               mean_wage_level=("wage_level", "mean"),
               n_soc=("soc_title", "nunique"),
               n_states=("worksite_state", "nunique")).reset_index()
    ey["cert_rate"] = ey["n_certified"] / ey["n_filings"]

    # most common occupation group and state per employer-year
    top_soc = (lca.groupby(["employer_key", "year", "soc_major"]).size().rename("n").reset_index()
               .sort_values("n", ascending=False).drop_duplicates(["employer_key", "year"]))
    top_state = (lca.groupby(["employer_key", "year", "worksite_state"]).size().rename("n").reset_index()
                 .sort_values("n", ascending=False).drop_duplicates(["employer_key", "year"]))
    ey = ey.merge(top_soc[["employer_key", "year", "soc_major"]].rename(columns={"soc_major": "top_soc_major"}),
                  on=["employer_key", "year"], how="left")
    ey = ey.merge(top_state[["employer_key", "year", "worksite_state"]].rename(columns={"worksite_state": "top_state"}),
                  on=["employer_key", "year"], how="left")

    names = (lca.groupby(["employer_key", "employer_name"]).size().rename("n").reset_index()
             .sort_values("n", ascending=False).drop_duplicates("employer_key"))
    variants = lca.groupby("employer_key")["employer_name"].nunique().rename("name_variants")
    names = names.drop(columns="n").merge(variants, on="employer_key")

    soc = lca.groupby(["employer_key", "year", "soc_title"]).size().rename("n").reset_index()
    state = lca.groupby(["employer_key", "year", "worksite_state"]).size().rename("n").reset_index()
    return {"employer_year": ey, "employer_names": names, "employer_soc": soc, "employer_state": state}


def main(raw_dir: Path = RAW_DIR) -> None:
    files = sorted([p for p in Path(raw_dir).iterdir() if p.suffix.lower() in {".csv", ".xlsx", ".xls"}])
    if not files:
        raise SystemExit(f"No .csv/.xlsx files found in {raw_dir}. Download the LCA data first (see README).")
    print(f"Reading {len(files)} file(s) from {raw_dir}")
    raw = pd.concat([read_file(p) for p in files], ignore_index=True)
    lca = clean(raw)
    print(f"Clean H-1B filings: {len(lca):,}  |  raw employer names: {lca['employer_name'].nunique():,}"
          f"  ->  matched employers: {lca['employer_key'].nunique():,}")
    print(lca.groupby("year").size().rename("filings").to_string())

    lca.to_parquet(PROCESSED_DIR / "lca_clean.parquet", index=False)
    for name, table in build_tables(lca).items():
        table.to_parquet(PROCESSED_DIR / f"{name}.parquet", index=False)
    print(f"Saved tables to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
