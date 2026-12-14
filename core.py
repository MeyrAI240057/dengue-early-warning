"""Data, features and models for the Dengue Early-Warning dashboard.

Mirrors the Colab notebook (dengue_early_warning.ipynb) so the dashboard
shows the same numbers: same threshold, same features, same train/test split.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HORIZON = 2                 # predict outbreak status 2 weeks ahead
TEST_START = "2019-01-01"   # train 2011-2018, test 2019-2022 (time-based split)
WEATHER = ["rain_mm", "temp_c", "rh_pct"]

FEATURES = ["log_cases", "log_cases_lag1", "log_cases_lag2", "growth_4w", "ratio_to_threshold",
            "rain_lag2", "rain_lag4", "rain_lag6", "rain_4w_sum", "temp_lag2", "temp_lag6", "rh_lag2",
            "woy_sin", "woy_cos"]
CASE_ONLY = ["log_cases", "log_cases_lag1", "log_cases_lag2", "growth_4w", "ratio_to_threshold",
             "woy_sin", "woy_cos"]

# Hyper-parameters chosen by GridSearchCV + TimeSeriesSplit(5) in the notebook
MODEL_SPECS = {
    "Logistic Regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=400, max_depth=None, min_samples_leaf=5,
                                                    class_weight="balanced", random_state=42),
}

PROTOCOLS = {
    "GREEN": ("Normal", "Routine surveillance",
              ["Continue community clean-ups (gotong-royong).",
               "Keep the regular larvicide schedule.",
               "Monitor weekly case reports."]),
    "AMBER": ("Moderate", "Heightened surveillance",
              ["Weekly search-and-destroy of breeding sites in high-risk localities.",
               "Pre-position insecticide stock and NS1 rapid test kits.",
               "Alert district health offices and hospital dengue wards."]),
    "RED": ("Critical", "Outbreak response",
            ["Surge dengue ward capacity by 15% (step-down non-urgent admissions).",
             "Daily fogging and larviciding in hotspot localities.",
             "Deploy rapid-response vector-control teams.",
             "Issue a public health advisory via media and MySejahtera."]),
}


def iqr_cap(s: pd.Series) -> pd.Series:
    q1, q3 = s.quantile([.25, .75])
    i = q3 - q1
    return s.clip(q1 - 1.5 * i, q3 + 1.5 * i)


def load_master(path) -> pd.DataFrame:
    """Load the harmonised weekly master table and add threshold + outbreak label."""
    df = pd.read_csv(path, parse_dates=["week_start"])
    df = df.sort_values("week_start").reset_index(drop=True)
    df = df[["week_start", "cases"] + WEATHER].copy()
    roll = df["cases"].shift(1).rolling(52, min_periods=26)
    df["threshold"] = roll.mean() + roll.std()
    df["outbreak"] = np.where(df["threshold"].notna() & df["cases"].notna(),
                              (df["cases"] > df["threshold"]).astype(float), np.nan)
    for c in WEATHER:
        df[c] = iqr_cap(df[c])
    df["log_cases"] = np.log1p(df["cases"])
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    m = df.copy()
    for lag in [2, 4, 6]:
        m[f"rain_lag{lag}"] = m["rain_mm"].shift(lag)
        m[f"temp_lag{lag}"] = m["temp_c"].shift(lag)
        m[f"rh_lag{lag}"] = m["rh_pct"].shift(lag)
    m["log_cases_lag1"] = m["log_cases"].shift(1)
    m["log_cases_lag2"] = m["log_cases"].shift(2)
    m["growth_4w"] = m["log_cases"] - m["log_cases"].shift(4)
    m["ratio_to_threshold"] = m["cases"] / m["threshold"]
    m["rain_4w_sum"] = m["rain_mm"].rolling(4).sum()
    woy = m["week_start"].dt.isocalendar().week.astype(float)
    m["woy_sin"] = np.sin(2 * np.pi * woy / 52.18)
    m["woy_cos"] = np.cos(2 * np.pi * woy / 52.18)
    m["y"] = m["outbreak"].shift(-HORIZON)
    return m


def lag_correlations(df: pd.DataFrame, max_lag: int = 12) -> pd.DataFrame:
    out = pd.DataFrame({v: [df["log_cases"].corr(df[v].shift(L)) for L in range(max_lag + 1)] for v in WEATHER},
                       index=range(max_lag + 1))
    out.index.name = "lag_weeks"
    return out


def train_and_score(m: pd.DataFrame) -> dict:
    """Fit both models on 2011-2018 and score every week that has features.

    Returns predictions (only test weeks are out-of-sample) and test metrics.
    """
    has_x = m[FEATURES].notna().all(axis=1)
    labelled = has_x & m["y"].notna()
    is_test = m["week_start"] >= TEST_START
    train = m[labelled & ~is_test]
    test = m[labelled & is_test]

    preds = m.loc[has_x & is_test, ["week_start", "cases", "threshold", "outbreak", "y"]].copy()
    results = {}
    for name, make in MODEL_SPECS.items():
        model = make().fit(train[FEATURES], train["y"].astype(int))
        preds[name] = model.predict_proba(m.loc[has_x & is_test, FEATURES])[:, 1]
        p_test = model.predict_proba(test[FEATURES])[:, 1]
        fpr, tpr, _ = roc_curve(test["y"].astype(int), p_test)
        importances = (model.feature_importances_ if hasattr(model, "feature_importances_")
                       else np.abs(model[-1].coef_[0]))
        results[name] = {"auc": roc_auc_score(test["y"].astype(int), p_test), "fpr": fpr, "tpr": tpr,
                         "importance": pd.Series(importances, index=FEATURES).sort_values()}

    base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(train[CASE_ONLY],
                                                                                   train["y"].astype(int))
    ablation = {"case_only": roc_auc_score(test["y"].astype(int), base.predict_proba(test[CASE_ONLY])[:, 1]),
                "with_weather": results["Logistic Regression"]["auc"]}
    return {"preds": preds.reset_index(drop=True), "results": results, "ablation": ablation,
            "n_train": len(train), "n_test": len(test)}


def metrics_at(preds: pd.DataFrame, model: str, cutoff: float) -> dict:
    """Confusion matrix, precision and recall if an alert is raised when p >= cutoff."""
    d = preds.dropna(subset=["y"])
    y = d["y"].astype(int)
    yhat = (d[model] >= cutoff).astype(int)
    cm = confusion_matrix(y, yhat, labels=[0, 1])
    return {"cm": cm, "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat, zero_division=0)}


def alert_level(p: float, amber: float, red: float) -> str:
    if p >= red:
        return "RED"
    if p >= amber:
        return "AMBER"
    return "GREEN"
