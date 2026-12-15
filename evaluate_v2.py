from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    brier_score_loss
)

from features import extract_features_df as legacy_extract
from features_v2 import extract_features_df as v2_extract


RESULT_DIR = Path("results_v2")
CHART_DIR = RESULT_DIR / "charts"

CHART_DIR.mkdir(parents=True, exist_ok=True)

artifact = joblib.load("models/best_model_v2.joblib")

model = artifact["model"]
feature_names = artifact["feature_names"]
threshold = artifact["threshold"]
feature_version = artifact["feature_version"]

positive_index = list(model.classes_).index(1)


def heading(text):
    print("\n" + "=" * 65)
    print(text)
    print("=" * 65)


def predict(urls):

    if feature_version == "legacy":
        X = legacy_extract(urls)
    else:
        X = v2_extract(urls)

    X = X[feature_names].astype("float32")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Invalid feature values")

    scores = model.predict_proba(X)[:, positive_index]

    predictions = (scores >= threshold).astype(int)

    return scores, predictions


def verify_leakage():

    heading("FINAL DATA LEAKAGE VERIFICATION")

    train = pd.read_csv(
        "data/train_dataset.csv",
        low_memory=False
    )

    validation = pd.read_csv(
        "data/validation_dataset.csv",
        low_memory=False
    )

    test = pd.read_csv(
        "data/test_dataset.csv",
        low_memory=False
    )

    external = pd.read_csv(
        "data/external_phishing_test.csv",
        low_memory=False
    )

    development = pd.concat(
        [train, validation],
        ignore_index=True
    )

    for name, df in [
        ("Internal test", test),
        ("External phishing test", external)
    ]:

        for column in ["url", "registered_domain"]:

            overlap = (
                set(development[column])
                & set(df[column])
            )

            print(
                f"{name} - {column} overlap: "
                f"{len(overlap)}"
            )

            if overlap:
                raise ValueError("Data leakage detected")

    return test, external


def evaluate_internal(df):

    heading("INTERNAL HELD-OUT TEST RESULTS")

    y = (df["label"] == 0).astype(int).to_numpy()

    scores, predictions = predict(df["url"])

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    results = {
        "experiment": artifact["experiment"],
        "algorithm": artifact["model_name"],
        "feature_count": len(feature_names),
        "test_records": len(df),
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "precision": float(
            precision_score(
                y, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y, predictions, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y, predictions, zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y, scores)
        ),
        "brier_score": float(
            brier_score_loss(y, scores)
        ),
        "false_positive_rate": float(fp / (fp + tn)),
        "false_negative_rate": float(fn / (fn + tp)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp)
    }

    print(json.dumps(results, indent=4))

    output = df.copy()

    output["actual"] = y
    output["predicted"] = predictions
    output["phishing_score"] = scores
    output["correct"] = y == predictions

    output.to_csv(
        RESULT_DIR / "internal_test_predictions.csv",
        index=False
    )

    print("\nSOURCE-WISE TEST PERFORMANCE")

    source_results = []

    for source, group in output.groupby("dataset_source"):

        legitimate = group[group["actual"] == 0]
        phishing = group[group["actual"] == 1]

        row = {
            "source": source,
            "records": len(group),
            "accuracy": float(group["correct"].mean()),
            "false_positive_rate": (
                float(legitimate["predicted"].mean())
                if len(legitimate) else None
            ),
            "recall": (
                float(phishing["predicted"].mean())
                if len(phishing) else None
            )
        }

        source_results.append(row)

    source_report = pd.DataFrame(source_results)

    print(source_report.to_string(index=False))

    source_report.to_csv(
        RESULT_DIR / "source_wise_results.csv",
        index=False
    )

    matrix = confusion_matrix(
        y, predictions, labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Legitimate", "Phishing"]
    ).plot(ax=ax, cmap="Blues", colorbar=False)

    ax.set_title("Held-out Test Confusion Matrix")

    fig.tight_layout()

    fig.savefig(
        CHART_DIR / "confusion_matrix.png",
        dpi=300
    )

    plt.close(fig)

    fpr, tpr, _ = roc_curve(y, scores)

    plt.figure(figsize=(7, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"AUC = {results['roc_auc']:.4f}"
    )

    plt.plot([0, 1], [0, 1], "--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "roc_curve.png",
        dpi=300
    )

    plt.close()

    return results


def evaluate_external(df):

    heading("EXTERNAL PHISHING EVALUATION")

    if not (df["label"] == 0).all():
        raise ValueError("Unexpected external labels")

    scores, predictions = predict(df["url"])

    detected = int(predictions.sum())
    missed = len(df) - detected

    results = {
        "total_phishing_urls": len(df),
        "detected": detected,
        "missed": missed,
        "recall": float(detected / len(df)),
        "false_negative_rate": float(missed / len(df))
    }

    print(json.dumps(results, indent=4))

    output = df.copy()

    output["phishing_score"] = scores
    output["predicted"] = predictions

    output.to_csv(
        RESULT_DIR / "external_phishing_predictions.csv",
        index=False
    )

    return results


def practical_testing():

    heading("PRACTICAL URL REGRESSION TESTING")

    legitimate_examples = [
        "https://claude.ai/new",
        "https://leetcode.com/",
        "https://leetcode.com/problemset/",
        "https://www.google.com/",
        "https://github.com/login",
        "https://www.paypal.com/signin",
        "https://www.microsoft.com/en-us/",
        "https://stackoverflow.com/questions",
        "https://www.amazon.in/",
        "https://www.apple.com/",
        "https://www.netflix.com/login",
        "https://www.wikipedia.org/",
        "https://www.python.org/downloads/",
        "https://www.linkedin.com/login",
        "https://www.youtube.com/results?search_query=java",
        "https://www.google.com/search?q=machine+learning",
        "https://chatgpt.com/",
        "https://www.coursera.org/",
        "https://www.w3schools.com/java/",
        "https://docs.python.org/3/"
    ]

    suspicious_examples = [
        "https://paypa1.com/login",
        "https://paypal.example.com/verify",
        "https://micros0ft.example.net/account",
        "https://secure-login.example.org/update",
        "http://192.0.2.10/account/verify",
        "https://google.example.net/password",
        "https://app1e.example.org/signin",
        "https://amazon.example.com/payment",
        "https://netflix.example.net/account",
        "https://example.org/%6Cogin/verify"
    ]

    urls = legitimate_examples + suspicious_examples

    scores, predictions = predict(urls)

    output = pd.DataFrame({
        "url": urls,
        "example_category": (
            ["legitimate_candidate"] * len(legitimate_examples)
            + ["suspicious_example"] * len(suspicious_examples)
        ),
        "phishing_score": scores,
        "prediction": np.where(
            predictions == 1,
            "Phishing",
            "Legitimate"
        )
    })

    print(output.to_string(index=False))

    output.to_csv(
        RESULT_DIR / "practical_url_results.csv",
        index=False
    )

    legitimate_predictions = predictions[
        :len(legitimate_examples)
    ]

    results = {
        "legitimate_examples": len(legitimate_examples),
        "legitimate_classifications": int(
            (legitimate_predictions == 0).sum()
        ),
        "phishing_classifications": int(
            legitimate_predictions.sum()
        ),
        "suspicious_examples": len(suspicious_examples),
        "suspicious_flagged": int(
            predictions[len(legitimate_examples):].sum()
        )
    }

    print("\nPRACTICAL TEST SUMMARY")
    print(json.dumps(results, indent=4))

    return results


def comparison_charts():

    comparison = pd.read_csv(
        RESULT_DIR / "model_comparison.csv"
    )

    labels = [
        "A: Baseline",
        "B: Dataset improved",
        "C: Enhanced",
        "D: Ablation",
        "E: Random Forest"
    ]

    plt.figure(figsize=(9, 5))

    values = comparison["accuracy"] * 100

    bars = plt.bar(labels, values)

    plt.bar_label(bars, fmt="%.2f%%")

    plt.ylabel("Accuracy (%)")
    plt.title("Validation Model Accuracy Comparison")
    plt.ylim(0, 105)
    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "accuracy_comparison.png",
        dpi=300
    )

    plt.close()

    plt.figure(figsize=(9, 5))

    values = comparison["false_positive_rate"] * 100

    bars = plt.bar(labels, values)

    plt.bar_label(bars, fmt="%.2f%%")

    plt.ylabel("False Positive Rate (%)")
    plt.title("Validation False Positive Rate Comparison")
    plt.ylim(0, max(values) * 1.2)
    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "fpr_comparison.png",
        dpi=300
    )

    plt.close()

    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_
    })

    importance = importance.nlargest(
        15, "importance"
    ).sort_values("importance")

    plt.figure(figsize=(9, 6))

    plt.barh(
        importance["feature"],
        importance["importance"]
    )

    plt.xlabel("Model Feature Importance")
    plt.title("Top 15 Features - Selected Model")
    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "feature_importance.png",
        dpi=300
    )

    plt.close()


def main():

    heading("FINAL MODEL EVALUATION")

    print("Selected model:", artifact["experiment"])
    print("Algorithm:", artifact["model_name"])
    print("Feature version:", feature_version)
    print("Feature count:", len(feature_names))
    print("Decision threshold:", threshold)

    test, external = verify_leakage()

    internal_results = evaluate_internal(test)

    external_results = evaluate_external(external)

    practical_results = practical_testing()

    comparison_charts()

    report = {
        "internal_test": internal_results,
        "external_phishing_test": external_results,
        "practical_regression_test": practical_results,
        "calibrated": False
    }

    with open(
        RESULT_DIR / "final_evaluation.json", "w"
    ) as file:

        json.dump(report, file, indent=4)

    heading("FINAL EVALUATION SUMMARY")

    print(json.dumps(report, indent=4))

    print("\nReports saved in results_v2/")
    print("Charts saved in results_v2/charts/")

    print("\nEVALUATION COMPLETED")


if __name__ == "__main__":
    main()