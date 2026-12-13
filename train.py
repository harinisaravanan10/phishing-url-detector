"""
Stage 3: Train, cross-validate, tune, evaluate, and export URL phishing models.

Uses ONLY text-based features from `features.py` (no network calls, no HTML features).
Label mapping verified in Stage 1:
    Raw UCI label 0 -> y = 1 (Phishing)
    Raw UCI label 1 -> y = 0 (Legitimate)

Run with:
    python train.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import joblib
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend so charts save cleanly without popup windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from features import FEATURE_NAMES, extract_features_df


BASE_DIR = Path(__file__).resolve().parent
CLEAN_CSV = BASE_DIR / "data" / "phiusiil_clean.csv"
MODELS_DIR = BASE_DIR / "models"
CHARTS_DIR = BASE_DIR / "charts"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
RESULTS_PATH = BASE_DIR / "results.txt"

RANDOM_STATE = 42


def load_data() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load deduplicated CSV and return (X_features, y_binary, raw_urls)."""
    if not CLEAN_CSV.exists():
        print(f"ERROR: Could not find {CLEAN_CSV}. Please run 'python stage1_data.py' first.")
        sys.exit(1)

    print(f"Loading cleaned dataset from {CLEAN_CSV}...")
    df = pd.read_csv(CLEAN_CSV)

    # Verified in Stage 1: raw label 0 = Phishing, raw label 1 = Legitimate
    # Map so y = 1 means Phishing (positive class) and y = 0 means Legitimate
    y = (df["label"] == 0).astype(int)
    urls = df["url"].astype(str)

    print(f"Extracting {len(FEATURE_NAMES)} URL-text features for {len(urls):,} unique URLs...")
    t0 = time.perf_counter()
    X = extract_features_df(urls)
    elapsed = time.perf_counter() - t0
    print(f"Feature extraction finished in {elapsed:.2f}s. Shape: {X.shape}")

    return X, y, urls


def evaluate_on_test(name: str, model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Evaluate a fitted classifier on the held-out test set and measure prediction time."""
    t0 = time.perf_counter()
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    pred_seconds = time.perf_counter() - t0

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    return {
        "name": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": cm,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "pred_seconds": float(pred_seconds),
        "ms_per_1000_urls": float(1000.0 * pred_seconds / (len(X_test) / 1000.0)),
        "y_prob": y_prob,
        "y_pred": y_pred,
    }


def run_cv_summary(name: str, model, X_train: pd.DataFrame, y_train: pd.Series, cv: StratifiedKFold) -> dict:
    """Compute 5-fold cross-validation metrics on the training split ONLY."""
    print(f"  Running 5-fold CV on train for: {name}...")
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    return {
        "name": name,
        "cv_accuracy_mean": float(np.mean(scores["test_accuracy"])),
        "cv_accuracy_std": float(np.std(scores["test_accuracy"])),
        "cv_precision_mean": float(np.mean(scores["test_precision"])),
        "cv_recall_mean": float(np.mean(scores["test_recall"])),
        "cv_f1_mean": float(np.mean(scores["test_f1"])),
        "cv_f1_std": float(np.std(scores["test_f1"])),
        "cv_roc_auc_mean": float(np.mean(scores["test_roc_auc"])),
    }


def save_roc_chart(test_results: list[dict], y_test: pd.Series) -> Path:
    """Save ROC curve comparison chart for all 4 models."""
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    for res in test_results:
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        ax.plot(fpr, tpr, linewidth=2, label=f"{res['name']} (AUC = {res['roc_auc']:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Guess (AUC = 0.5000)")
    ax.set_title("ROC Curves on Held-Out Test Set (20% Split)", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate (Legitimate flagged as Phishing)")
    ax.set_ylabel("True Positive Rate (Phishing caught)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()

    out_path = CHARTS_DIR / "roc_curves.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def save_confusion_matrices(test_results: list[dict], best_res: dict) -> tuple[Path, Path]:
    """Save both the best model's confusion matrix and a 2x2 grid of all 4 models."""
    labels = ["Legitimate (0)", "Phishing (1)"]

    # 1. Best model confusion matrix
    fig1, ax1 = plt.subplots(figsize=(5.5, 4.8), dpi=300)
    disp = ConfusionMatrixDisplay(confusion_matrix=best_res["confusion_matrix"], display_labels=labels)
    disp.plot(ax=ax1, cmap="Blues", values_format=",d", colorbar=False)
    ax1.set_title(f"Confusion Matrix: {best_res['name']}", fontsize=12, fontweight="bold")
    fig1.tight_layout()
    best_cm_path = CHARTS_DIR / "confusion_matrix_best.png"
    fig1.savefig(best_cm_path, dpi=300)
    plt.close(fig1)

    # 2. All 4 models side-by-side
    fig2, axes = plt.subplots(2, 2, figsize=(10.5, 8.5), dpi=300)
    for ax, res in zip(axes.ravel(), test_results):
        disp = ConfusionMatrixDisplay(confusion_matrix=res["confusion_matrix"], display_labels=labels)
        disp.plot(ax=ax, cmap="Blues", values_format=",d", colorbar=False)
        ax.set_title(f"{res['name']}\nF1={res['f1']:.4f} | AUC={res['roc_auc']:.4f}", fontsize=10, fontweight="bold")
    fig2.suptitle("Test Set Confusion Matrices (All Models)", fontsize=13, fontweight="bold")
    fig2.tight_layout()
    all_cm_path = CHARTS_DIR / "confusion_matrices_all.png"
    fig2.savefig(all_cm_path, dpi=300)
    plt.close(fig2)

    return best_cm_path, all_cm_path


def save_feature_importance_chart(best_name: str, best_model) -> tuple[Path, list[tuple[str, float]]]:
    """Save horizontal bar chart of top 15 feature importances for the best model."""
    if hasattr(best_model, "feature_importances_"):
        importances = np.asarray(best_model.feature_importances_, dtype=float)
    elif hasattr(best_model, "named_steps") and hasattr(best_model.named_steps["clf"], "coef_"):
        importances = np.abs(best_model.named_steps["clf"].coef_[0])
    else:
        importances = np.zeros(len(FEATURE_NAMES), dtype=float)

    pairs = sorted(zip(FEATURE_NAMES, importances), key=lambda x: x[1], reverse=True)
    top15 = pairs[:15]
    names_top = [p[0] for p in reversed(top15)]
    vals_top = [p[1] for p in reversed(top15)]

    fig, ax = plt.subplots(figsize=(8.5, 6), dpi=300)
    bars = ax.barh(names_top, vals_top, color="#2563eb")
    ax.set_title(f"Top 15 Most Important Features ({best_name})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Relative Importance Score")
    ax.grid(axis="x", alpha=0.25)
    for bar, val in zip(bars, vals_top):
        ax.text(val, bar.get_y() + bar.get_height() / 2, f" {val:.4f}", va="center", fontsize=8)
    fig.tight_layout()

    out_path = CHARTS_DIR / "feature_importance.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path, top15


def format_results_report(
    n_total: int,
    n_train: int,
    n_test: int,
    y_train: pd.Series,
    y_test: pd.Series,
    cv_results: list[dict],
    test_results: list[dict],
    best_name: str,
    best_params: dict,
    top15_features: list[tuple[str, float]],
) -> str:
    """Format a clean report for terminal output and results.txt."""
    lines: list[str] = []
    lines.append("=" * 78)
    lines.append("PHISHING URL DETECTOR - MODEL TRAINING & EVALUATION REPORT")
    lines.append("=" * 78)
    lines.append("Dataset       : PhiUSIIL Phishing URL (UCI ID 967), deduplicated, URL-text features only")
    lines.append("Label mapping : y = 1 -> Phishing (raw UCI 0) | y = 0 -> Legitimate (raw UCI 1)")
    lines.append(f"Total samples : {n_total:,} | Train (80%): {n_train:,} | Test (20%): {n_test:,}")
    lines.append(
        f"Train balance : {int(y_train.sum()):,} phishing ({100*y_train.mean():.2f}%), "
        f"{int((1-y_train).sum()):,} legitimate ({100*(1-y_train.mean()):.2f}%)"
    )
    lines.append(
        f"Test balance  : {int(y_test.sum()):,} phishing ({100*y_test.mean():.2f}%), "
        f"{int((1-y_test).sum()):,} legitimate ({100*(1-y_test.mean()):.2f}%)"
    )
    lines.append(f"Feature count : {len(FEATURE_NAMES)} text-only features")
    lines.append("")

    lines.append("-" * 78)
    lines.append("1. 5-FOLD CROSS-VALIDATION ON TRAINING SET (NO TEST DATA USED)")
    lines.append("-" * 78)
    lines.append(f"{'Model':<26} {'Acc':>8} {'Prec':>8} {'Recall':>8} {'F1 (mean+/-std)':>17} {'ROC-AUC':>9}")
    for cvr in cv_results:
        f1_str = f"{cvr['cv_f1_mean']:.4f}+/-{cvr['cv_f1_std']:.4f}"
        lines.append(
            f"{cvr['name']:<26} "
            f"{cvr['cv_accuracy_mean']:>8.4f} "
            f"{cvr['cv_precision_mean']:>8.4f} "
            f"{cvr['cv_recall_mean']:>8.4f} "
            f"{f1_str:>17} "
            f"{cvr['cv_roc_auc_mean']:>9.4f}"
        )
    lines.append("")

    lines.append("-" * 78)
    lines.append("2. HELD-OUT TEST SET RESULTS (20% STRATIFIED SPLIT, random_state=42)")
    lines.append("-" * 78)
    lines.append(
        f"{'Model':<26} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7} {'Time(s)':>8} {'ms/1k':>7}"
    )
    for tr in test_results:
        lines.append(
            f"{tr['name']:<26} "
            f"{tr['accuracy']:>7.4f} "
            f"{tr['precision']:>7.4f} "
            f"{tr['recall']:>7.4f} "
            f"{tr['f1']:>7.4f} "
            f"{tr['roc_auc']:>7.4f} "
            f"{tr['pred_seconds']:>8.4f} "
            f"{tr['ms_per_1000_urls']:>7.2f}"
        )
    lines.append("")

    lines.append("-" * 78)
    lines.append("3. CONFUSION MATRICES ON TEST SET  [[TN, FP], [FN, TP]]")
    lines.append("-" * 78)
    for tr in test_results:
        lines.append(
            f"{tr['name']:<26} TN={tr['tn']:,} | FP={tr['fp']:,} | FN={tr['fn']:,} | TP={tr['tp']:,}"
        )
    lines.append("")

    lines.append("-" * 78)
    lines.append(f"4. SELECTED BEST MODEL (by 5-Fold Train CV F1): {best_name}")
    lines.append("-" * 78)
    lines.append(f"Tuned XGBoost best hyperparameters (20 RandomizedSearchCV trials, 5-fold F1):")
    for k, v in best_params.items():
        lines.append(f"  - {k}: {v}")
    lines.append("")
    lines.append("Top 15 Most Important Features (Best Model):")
    for rank, (fname, imp) in enumerate(top15_features, start=1):
        lines.append(f"  {rank:2d}. {fname:<28} {imp:.5f}")
    lines.append("")
    lines.append("NOTE: High test-set scores reflect the PhiUSIIL URL distribution (e.g., many")
    lines.append("legitimate samples are bare homepages). Always check real-world URLs honestly.")
    lines.append("=" * 78)
    return "\n".join(lines)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    X, y, _ = load_data()

    # 80/20 stratified split BEFORE any scaling, CV, or tuning
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"\nSplit complete -> Train: {len(X_train):,} rows | Test: {len(X_test):,} rows")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Define the 3 baseline models
    models_to_compare: list[tuple[str, object]] = [
        (
            "Logistic Regression",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
                ]
            ),
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=120,
                max_depth=24,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "XGBoost (Default)",
            XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                tree_method="hist",
                eval_metric="logloss",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ),
    ]

    cv_results: list[dict] = []
    fitted_models: dict[str, object] = {}

    print("\n--- Step 3A: 5-Fold Cross-Validation & Fitting Baseline Models ---")
    for name, model in models_to_compare:
        cv_res = run_cv_summary(name, model, X_train, y_train, cv)
        cv_results.append(cv_res)
        print(f"    -> Train CV F1 = {cv_res['cv_f1_mean']:.4f} | ROC-AUC = {cv_res['cv_roc_auc_mean']:.4f}")
        print(f"  Fitting {name} on full training split...")
        model.fit(X_train, y_train)
        fitted_models[name] = model

    print("\n--- Step 3B: Tuning XGBoost (RandomizedSearchCV, 20 trials, 5-fold CV, F1) ---")
    xgb_base = XGBClassifier(
        tree_method="hist",
        eval_metric="logloss",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    param_distributions = {
        "n_estimators": [150, 250, 350, 450],
        "max_depth": [4, 6, 8, 10],
        "learning_rate": [0.03, 0.05, 0.1, 0.15, 0.2],
        "subsample": [0.75, 0.85, 0.95, 1.0],
        "colsample_bytree": [0.75, 0.85, 0.95, 1.0],
        "min_child_weight": [1, 3, 5, 7],
        "gamma": [0.0, 0.1, 0.3],
    }
    search = RandomizedSearchCV(
        estimator=xgb_base,
        param_distributions=param_distributions,
        n_iter=20,
        scoring="f1",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    best_xgb = search.best_estimator_
    best_params = search.best_params_

    tuned_name = "XGBoost (Tuned)"
    tuned_cv = run_cv_summary(tuned_name, XGBClassifier(**best_xgb.get_params()), X_train, y_train, cv)
    cv_results.append(tuned_cv)
    fitted_models[tuned_name] = best_xgb
    print(f"    -> Tuned XGBoost Train CV F1 = {tuned_cv['cv_f1_mean']:.4f} | ROC-AUC = {tuned_cv['cv_roc_auc_mean']:.4f}")

    # Pick the winner strictly using 5-fold CV F1 on the training set
    best_cv_entry = max(cv_results, key=lambda r: r["cv_f1_mean"])
    best_name = best_cv_entry["name"]
    best_model = fitted_models[best_name]

    print("\n--- Step 3C: Final Evaluation on Held-Out 20% Test Set ---")
    test_results: list[dict] = []
    for name in [m[0] for m in models_to_compare] + [tuned_name]:
        res = evaluate_on_test(name, fitted_models[name], X_test, y_test)
        test_results.append(res)

    best_test_entry = next(r for r in test_results if r["name"] == best_name)

    # Save charts
    roc_path = save_roc_chart(test_results, y_test)
    best_cm_path, all_cm_path = save_confusion_matrices(test_results, best_test_entry)
    fi_path, top15_features = save_feature_importance_chart(best_name, best_model)

    # Save best model + exact feature order + metadata
    bundle = {
        "model": best_model,
        "model_name": best_name,
        "feature_names": list(FEATURE_NAMES),
        "positive_label": 1,  # 1 = Phishing, 0 = Legitimate
        "label_meaning": {0: "Legitimate", 1: "Phishing"},
        "best_params": best_params,
        "cv_results": cv_results,
        "test_results": [
            {k: v for k, v in r.items() if k not in ("y_prob", "y_pred", "confusion_matrix")}
            for r in test_results
        ],
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)

    report = format_results_report(
        n_total=len(X),
        n_train=len(X_train),
        n_test=len(X_test),
        y_train=y_train,
        y_test=y_test,
        cv_results=cv_results,
        test_results=test_results,
        best_name=best_name,
        best_params=best_params,
        top15_features=top15_features,
    )
    RESULTS_PATH.write_text(report, encoding="utf-8")

    print("\n" + report)
    print("\nSaved files:")
    print(f"  - Best model : {MODEL_PATH}")
    print(f"  - Report     : {RESULTS_PATH}")
    print(f"  - ROC chart  : {roc_path}")
    print(f"  - Best CM    : {best_cm_path}")
    print(f"  - All CMs    : {all_cm_path}")
    print(f"  - Feat imp   : {fi_path}")


if __name__ == "__main__":
    main()
