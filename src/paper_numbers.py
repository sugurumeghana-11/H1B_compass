"""
Step 5 - Collect every number the paper needs from the pipeline outputs.

Run after run_pipeline.py:   python -m src.paper_numbers
Writes outputs/paper_numbers.md  (plain report of real values)
       outputs/results_table.tex (IEEE table with the measured metrics)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score, roc_auc_score

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import OUTPUT_DIR, PROCESSED_DIR, RANDOM_STATE  # noqa: E402

MODELS = ["Naive baseline", "Logistic Regression", "Random Forest", "XGBoost"]


def mcnemar(y, a, b):
    """Exact McNemar test on two sets of 0/1 predictions."""
    a_right, b_right = (a == y), (b == y)
    n01 = int((a_right & ~b_right).sum())       # a right, b wrong
    n10 = int((~a_right & b_right).sum())       # a wrong, b right
    p = binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


def bootstrap_ci(y, pred, score, n=1000, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    f1s, aucs = [], []
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[s])) < 2:
            continue
        f1s.append(f1_score(y[s], pred[s], zero_division=0))
        aucs.append(roc_auc_score(y[s], score[s]))
    q = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))
    return q(f1s), q(aucs)


def main() -> None:
    lca = pd.read_parquet(PROCESSED_DIR / "lca_clean.parquet")
    names = pd.read_parquet(PROCESSED_DIR / "employer_names.parquet")
    m = json.loads((OUTPUT_DIR / "metrics.json").read_text())
    preds = pd.read_csv(OUTPUT_DIR / "test_predictions.csv")
    imp = pd.read_csv(OUTPUT_DIR / "feature_importance.csv")
    persist = pd.read_csv(OUTPUT_DIR / "eda" / "persistence.csv")

    y = preds["label"].to_numpy()
    base = preds["Naive baseline"].to_numpy()
    lines = ["# H1BCompass - measured values for the paper", ""]

    lines += ["## Data", "",
              f"- Fiscal years: {lca['year'].min()}-{lca['year'].max()}",
              f"- Clean H-1B LCA filings: {len(lca):,}",
              f"- Raw employer name strings: {lca['employer_name'].nunique():,}",
              f"- Employers after name matching: {lca['employer_key'].nunique():,}",
              f"- Employers with more than one name spelling: {(names['name_variants'] > 1).sum():,}",
              f"- Missing annual wage: {lca['annual_wage'].isna().mean():.2%}; "
              f"missing wage level: {lca['wage_level'].isna().mean():.2%}",
              "", "Filings per year:", ""]
    lines += [f"- FY{y_}: {n:,}" for y_, n in lca.groupby("year").size().items()]
    lines += ["", "Persistence (share filing in year t):", ""]
    for _, r in persist.iterrows():
        lines.append(f"- {int(r['year'])}: filed last year {r['repeat_rate_if_filed_last_year']:.1%}, "
                     f"filed before but not last year {r['return_rate_if_not']:.1%}"
                     if pd.notna(r["return_rate_if_not"]) else
                     f"- {int(r['year'])}: filed last year {r['repeat_rate_if_filed_last_year']:.1%}")

    lines += ["", "## Setup", "",
              f"- Train target years: {m['train_years']} ({m['n_train']:,} employer-years)",
              f"- Test year: {m['test_year']} ({m['n_test']:,} employers); "
              f"positive rate {m['test_filed_rate']:.1%}",
              f"- Thresholds (tuned on last training year): "
              + ", ".join(f"{k} {v:.2f}" for k, v in m["thresholds"].items()), ""]

    lines += ["## Test-year results", "",
              "| Model | Precision | Recall | F1 | ROC-AUC | F1 95% CI | AUC 95% CI | McNemar p vs baseline |",
              "|---|---|---|---|---|---|---|---|"]
    tex_rows = []
    for name in MODELS:
        if name not in m["results"]:
            continue
        r = m["results"][name]
        score = preds[name].to_numpy()
        rank = preds[f"{name} (raw)"].to_numpy() if f"{name} (raw)" in preds else score
        pred = base if name == "Naive baseline" else (score >= m["thresholds"][name]).astype(int)
        (f_lo, f_hi), (a_lo, a_hi) = bootstrap_ci(y, pred, rank)
        p_txt = "-" if name == "Naive baseline" else f"{mcnemar(y, base, pred)[2]:.3g}"
        lines.append(f"| {name} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['roc_auc']:.3f} "
                     f"| [{f_lo:.3f}, {f_hi:.3f}] | [{a_lo:.3f}, {a_hi:.3f}] | {p_txt} |")
        tex_rows.append(f"{name} & {r['precision']:.3f} & {r['recall']:.3f} & {r['f1']:.3f} & {r['roc_auc']:.3f} \\\\")

    lines += ["", f"Best model by F1: {m['best_model']}", "", "## Top 10 features (best model)", ""]
    lines += [f"{i + 1}. {r.feature}: {r.importance:.4f}" for i, r in imp.head(10).iterrows()]

    (OUTPUT_DIR / "paper_numbers.md").write_text("\n".join(lines) + "\n")
    tex = ("\\begin{table}[h]\n\\caption{Test-year (FY" + str(m["test_year"]) + ") results}\n\\centering\n"
           "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\nModel & Precision & Recall & F1 & ROC-AUC \\\\ \\midrule\n"
           + "\n".join(tex_rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    (OUTPUT_DIR / "results_table.tex").write_text(tex)
    print("\n".join(lines))
    print(f"\nSaved {OUTPUT_DIR / 'paper_numbers.md'} and {OUTPUT_DIR / 'results_table.tex'}")


if __name__ == "__main__":
    main()
