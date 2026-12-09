"""
Creates a small SYNTHETIC LCA file with the same columns as the DOL disclosure data,
so the whole pipeline and dashboard can be tested before the real data is downloaded.
Do NOT use these numbers in the report.

Usage: python src/make_sample_data.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import RAW_DIR, RANDOM_STATE  # noqa: E402

rng = np.random.default_rng(RANDOM_STATE)
YEARS = range(2020, 2025)
SOCS = [("15-1252.00", "SOFTWARE DEVELOPERS", 125_000, 0.6), ("15-2051.00", "DATA SCIENTISTS", 120_000, 0.5),
        ("15-1211.00", "COMPUTER SYSTEMS ANALYSTS", 95_000, 0.3), ("15-1299.08", "COMPUTER SYSTEMS ENGINEERS/ARCHITECTS", 130_000, 0.4),
        ("13-2011.00", "ACCOUNTANTS AND AUDITORS", 75_000, -0.2), ("17-2141.00", "MECHANICAL ENGINEERS", 90_000, 0.0),
        ("25-1071.00", "HEALTH SPECIALTIES TEACHERS, POSTSECONDARY", 85_000, -0.3), ("29-1141.00", "REGISTERED NURSES", 78_000, -0.4),
        ("11-3021.00", "COMPUTER AND INFORMATION SYSTEMS MANAGERS", 160_000, 0.4), ("13-1111.00", "MANAGEMENT ANALYSTS", 88_000, -0.1)]
STATES = ["TX", "CA", "NY", "NJ", "WA", "IL", "MA", "GA", "NC", "FL", "PA", "VA", "MI", "OH", "AZ"]
WORDS = ["APEX", "NOVA", "BLUE", "RIVER", "SUMMIT", "CORE", "BRIGHT", "VECTOR", "ORBIT", "PRIME", "LOGIC",
         "CEDAR", "IRON", "QUANTUM", "SILVER", "NORTH", "PIXEL", "DELTA", "ATLAS", "UNITY", "HARBOR", "PEAK"]
KINDS = [("TECHNOLOGIES", "TECHNOLOGY"), ("SOLUTIONS", "SOLUTION"), ("SYSTEMS", "SYSTEM"), ("CONSULTING", "CONSULTING"),
         ("HEALTH", "HEALTH"), ("ANALYTICS", "ANALYTICS"), ("SERVICES", "SERVICE"), ("LABS", "LAB")]
SUFFIX_VARIANTS = ["Inc.", "INC", ", Inc.", "LLC", "L.L.C.", "Corp", "Corporation", ""]


def employer_variants(i: int):
    w1, w2 = rng.choice(WORDS, 2, replace=False)
    plural, singular = KINDS[rng.integers(len(KINDS))]
    base = f"{w1.title()} {w2.title()}"
    return [f"{base} {plural.title()} {SUFFIX_VARIANTS[rng.integers(len(SUFFIX_VARIANTS))]}".strip(),
            f"{base.upper()} {plural}, INC.", f"{base} {singular.title()}", f"The {base} {plural.title()} LLC"]


def main(n_employers: int = 4000) -> None:
    rows, case_id = [], 0
    for i in range(n_employers):
        names = employer_variants(i)
        size = rng.lognormal(0.3, 1.2)
        soc_idx = rng.choice(len(SOCS), size=rng.integers(1, 4), replace=False)
        soc_bonus = np.mean([SOCS[j][3] for j in soc_idx])
        level_pref = rng.integers(1, 5)
        state = rng.choice(STATES, size=rng.integers(1, 3), replace=False)
        start = rng.choice(list(YEARS), p=[0.5, 0.15, 0.13, 0.12, 0.10])
        momentum = rng.normal(0, 0.4)
        active = True
        for y in YEARS:
            if y < start:
                continue
            if y > start:
                logit = (-0.3 + 0.7 * np.log1p(size) + soc_bonus + 0.15 * level_pref + momentum
                         + (1.6 if active else -1.8))
                active = rng.random() < 1 / (1 + np.exp(-logit))
            if not active:
                continue
            n = 1 + rng.poisson(size * np.exp(momentum * (y - start) * 0.3))
            for _ in range(min(n, 400)):
                code, title, base_wage, _ = SOCS[rng.choice(soc_idx)]
                lvl = int(np.clip(level_pref + rng.integers(-1, 2), 1, 4))
                wage = base_wage * (0.8 + 0.12 * lvl) * rng.lognormal(0, 0.12)
                hourly = rng.random() < 0.08
                received = pd.Timestamp(f"{y - 1}-10-01") + pd.Timedelta(days=int(rng.integers(0, 365)))
                case_id += 1
                rows.append({
                    "CASE_NUMBER": f"I-200-{case_id:08d}",
                    "CASE_STATUS": rng.choice(["Certified", "Certified - Withdrawn", "Withdrawn", "Denied"],
                                              p=[0.88, 0.06, 0.04, 0.02]),
                    "RECEIVED_DATE": received.strftime("%Y-%m-%d"),
                    "DECISION_DATE": (received + pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
                    "VISA_CLASS": "H-1B" if rng.random() < 0.96 else "E-3 Australian",
                    "JOB_TITLE": title.title(),
                    "SOC_CODE": code, "SOC_TITLE": title,
                    "EMPLOYER_NAME": names[rng.integers(len(names))],
                    "WORKSITE_STATE": rng.choice(state),
                    "WAGE_RATE_OF_PAY_FROM": f"{wage / 2080:.2f}" if hourly else f"{wage:,.0f}",
                    "WAGE_UNIT_OF_PAY": "Hour" if hourly else "Year",
                    "PREVAILING_WAGE": f"{wage * 0.93:,.0f}", "PW_UNIT_OF_PAY": "Year",
                    "PW_WAGE_LEVEL": ["I", "II", "III", "IV"][lvl - 1],
                })
    df = pd.DataFrame(rows)
    out = RAW_DIR / "SAMPLE_synthetic_lca_FY2020_FY2024.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} synthetic filings to {out}")


if __name__ == "__main__":
    main()
