"""
Step 3 - Baseline, ML models and time-based evaluation  (owner: Anuja)

Train : all target years before the test year   (e.g. 2021-2023)
Test  : the latest year with labels              (e.g. 2024)

Models: naive baseline ("filed last year -> will file"), Logistic Regression,
Random Forest, XGBoost. Metrics: Precision, Recall, F1, ROC-AUC.
The best model (by F1 on the test year) is then refit on all labelled years and
used to score next year for the dashboard.

Outputs (outputs/):
    metrics.json, metrics.csv, test_predictions.csv, forecast.csv,
    feature_importance.csv, best_model.joblib
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import OUTPUT_DIR, PROCESSED_DIR, RANDOM_STATE, TEST_YEAR  # noqa: E402
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES  # noqa: E402

try:
    from xgboost import XGBClassifier
except ImportError:                                             # keeps the pipeline running without xgboost
    XGBClassifier = None

LOG_COLS = ["filings_lag1", "filings_lag2", "filings_lag3", "total_past_filings", "median_wage"]


def _log_counts(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in LOG_COLS:
        X[c] = np.log1p(X[c].clip(lower=0))
    return X


def make_preprocessor(scale: bool) -> Pipeline:
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    ct = ColumnTransformer([
        ("num", Pipeline(num_steps), NUMERIC_FEATURES),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30))]),
         CATEGORICAL_FEATURES),
    ])
    return Pipeline([("log", FunctionTransformer(_log_counts)), ("ct", ct)])


def make_models(y_train: pd.Series) -> dict:
    pos, neg = y_train.sum(), len(y_train) - y_train.sum()
    models = {
        "Logistic Regression": Pipeline([("prep", make_preprocessor(scale=True)),
                                         ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))]),
        "Random Forest": Pipeline([("prep", make_preprocessor(scale=False)),
                                   ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                                  class_weight="balanced_subsample",
                                                                  n_jobs=-1, random_state=RANDOM_STATE))]),
    }
    if XGBClassifier is not None:
        models["XGBoost"] = Pipeline([("prep", make_preprocessor(scale=False)),
                                      ("clf", XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05,
                                                            subsample=0.8, colsample_bytree=0.8,
                                                            scale_pos_weight=neg / max(pos, 1),
                                                            eval_metric="logloss", n_jobs=-1,
                                                            random_state=RANDOM_STATE))])
    return models


def evaluate(y_true, y_pred, y_score) -> dict:
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score) if len(set(y_true)) > 1 else float("nan"),
    }


def tune_threshold(name: str, train: pd.DataFrame, X_cols: list):
    """Fit the model on the training years before the last one, score the last training year, then
    (1) fit an isotonic calibrator so scores become honest probabilities, and
    (2) pick the probability cutoff that maximises F1.
    The test year is never touched, so the evaluation stays fair."""
    val_year = int(train["target_year"].max())
    fit_part, val_part = train[train["target_year"] < val_year], train[train["target_year"] == val_year]
    if fit_part.empty:
        return 0.5, None
    pipe = make_models(fit_part["label"])[name]
    pipe.fit(fit_part[X_cols], fit_part["label"])
    raw = pipe.predict_proba(val_part[X_cols])[:, 1]
    cal = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw, val_part["label"])
    score = cal.predict(raw)
    grid = np.arange(0.05, 0.96, 0.01)
    f1s = [f1_score(val_part["label"], (score >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))]), cal


def feature_importance(pipe: Pipeline) -> pd.DataFrame:
    names = pipe.named_steps["prep"].named_steps["ct"].get_feature_names_out()
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        imp = clf.feature_importances_
    else:
        imp = np.abs(clf.coef_[0])
    return (pd.DataFrame({"feature": [n.split("__", 1)[-1] for n in names], "importance": imp})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def main() -> None:
    feats = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    labelled = feats[feats["label"].notna()].copy()
    labelled["label"] = labelled["label"].astype(int)
    test_year = TEST_YEAR or int(labelled["target_year"].max())

    train = labelled[labelled["target_year"] < test_year]
    test = labelled[labelled["target_year"] == test_year]
    if train.empty or test.empty:
        raise SystemExit("Need at least two labelled target years (e.g. data for 3+ fiscal years).")
    X_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    print(f"Train target years {sorted(int(y) for y in train['target_year'].unique())}: {len(train):,} rows "
          f"(filed rate {train['label'].mean():.2f})")
    print(f"Test target year  {test_year}: {len(test):,} rows (filed rate {test['label'].mean():.2f})")

    results, preds = {}, test[["employer_key", "target_year", "label", "filed_last_year"]].copy()

    # Naive baseline: filed last year -> predict filing this year
    base_pred = test["filed_last_year"].to_numpy()
    results["Naive baseline"] = evaluate(test["label"], base_pred, base_pred)
    preds["Naive baseline"] = base_pred

    thresholds, raw_scores = {}, {}
    for name, pipe in make_models(train["label"]).items():
        thresholds[name], cal = tune_threshold(name, train, X_cols)
        pipe.fit(train[X_cols], train["label"])
        raw = pipe.predict_proba(test[X_cols])[:, 1]
        prob = cal.predict(raw) if cal is not None else raw          # calibrated probability
        # ROC-AUC on the raw score (ranking); F1 etc. on the calibrated probability + tuned cutoff
        results[name] = evaluate(test["label"], (prob >= thresholds[name]).astype(int), raw)
        preds[name], preds[f"{name} (raw)"] = prob, raw
        raw_scores[name] = raw
        print(f"  trained {name} (threshold {thresholds[name]:.2f})")

    metrics = pd.DataFrame(results).T
    metrics.index.name = "model"
    print("\nTest-year results:")
    print(metrics.round(4).to_string())

    best_name = metrics.drop(index="Naive baseline")["f1"].idxmax()
    base_f1 = metrics.loc["Naive baseline", "f1"]
    print(f"\nBest model: {best_name}  (F1 {metrics.loc[best_name, 'f1']:.4f} vs baseline {base_f1:.4f})")

    # Refit best model on every labelled year and score next year for the dashboard
    best = make_models(labelled["label"])[best_name]
    best.fit(labelled[X_cols], labelled["label"])
    next_rows = feats[feats["label"].isna()].copy()
    if not next_rows.empty:
        # production calibrator: isotonic fit on the best model's held-out test-year scores
        final_cal = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw_scores[best_name], test["label"])
        next_rows["probability"] = final_cal.predict(best.predict_proba(next_rows[X_cols])[:, 1])
        next_rows["predicted_filer"] = (next_rows["probability"] >= thresholds[best_name]).astype(int)
        next_rows[["employer_key", "target_year", "probability", "filed_last_year",
                   "total_past_filings", "years_active", "predicted_filer"]].to_csv(OUTPUT_DIR / "forecast.csv", index=False)

    metrics.to_csv(OUTPUT_DIR / "metrics.csv")
    preds.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
    feature_importance(best).to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    joblib.dump(best, OUTPUT_DIR / "best_model.joblib")
    with open(OUTPUT_DIR / "metrics.json", "w") as fh:
        json.dump({"test_year": test_year,
                   "train_years": sorted(int(y) for y in train["target_year"].unique()),
                   "n_train": int(len(train)), "n_test": int(len(test)),
                   "test_filed_rate": float(test["label"].mean()),
                   "best_model": best_name,
                   "thresholds": thresholds,
                   "forecast_year": int(next_rows["target_year"].iloc[0]) if not next_rows.empty else None,
                   "results": {k: {m: float(v) for m, v in r.items()} for k, r in results.items()}},
                  fh, indent=2)
    print(f"Saved outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
