from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from features_v3 import (
    FEATURE_NAMES,
    HOST_FEATURE_NAMES,
    normalize_for_features,
    extract_features_df
)

from features_v2 import get_domain_parts, parse_url

from train_v2 import (
    create_model,
    evaluate,
    choose_threshold
)


RESULT_DIR = Path("results_v3")
MODEL_DIR = Path("models")

RESULT_DIR.mkdir(exist_ok=True)

MODEL_DIR.mkdir(exist_ok=True)


def heading(text):

    print("\n" + "=" * 65)
    print(text)
    print("=" * 65)


def registered_domain(url):

    try:

        _, hostname = parse_url(url)

        domain, _, _, _ = get_domain_parts(
            hostname
        )

        return domain or hostname

    except ValueError:

        return ""


def load_data():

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

    augmentation = pd.read_csv(
        "data/augmentation_candidates.csv",
        low_memory=False
    )

    protected = pd.concat(
        [validation, test, external],
        ignore_index=True
    )

    protected_domains = set(
        protected["registered_domain"]
    )

    augmentation["registered_domain"] = (
        augmentation["url"].map(
            registered_domain
        )
    )

    eligible = augmentation[
        ~augmentation["registered_domain"].isin(
            protected_domains
        )
        &
        augmentation["registered_domain"].ne("")
        &
        augmentation["label"].eq(1)
    ].copy()

    eligible["dataset_source"] = (
        "dynamic_augmentation"
    )

    train = pd.concat(
        [train, eligible],
        ignore_index=True
    )

    train = train.drop_duplicates(
        subset=["url"]
    ).reset_index(drop=True)

    train["normalized_url"] = (
        train["url"].map(
            normalize_for_features
        )
    )

    protected_normalized = set(
        protected["url"].map(
            normalize_for_features
        )
    )

    overlap_mask = train[
        "normalized_url"
    ].isin(protected_normalized)

    overlap_count = int(overlap_mask.sum())

    train = train[
        ~overlap_mask
    ].copy()

    conflicts = (
        train.groupby("normalized_url")["label"]
        .nunique()
    )

    conflicting_urls = set(
        conflicts[conflicts > 1].index
    )

    conflict_mask = train[
        "normalized_url"
    ].isin(conflicting_urls)

    conflict_count = int(conflict_mask.sum())

    train = train[
        ~conflict_mask
    ].copy()

    train = train.drop_duplicates(
        subset=["normalized_url"]
    ).reset_index(drop=True)

    assert not (
        set(train["registered_domain"])
        & protected_domains
    )

    assert not (
        set(train["normalized_url"])
        & protected_normalized
    )

    heading("TRAINING DATA PREPARATION")

    print("Augmentation candidates:", len(augmentation))
    print("Eligible augmentation:", len(eligible))
    print("Normalized overlap removed:", overlap_count)
    print("Conflicting records removed:", conflict_count)
    print("Final training records:", len(train))
    print("Validation records:", len(validation))

    print("\nTraining label distribution:")
    print(train["label"].value_counts())

    return train, validation


def verify_normalization():

    heading("NORMALIZATION VERIFICATION")

    urls = [
        "https://leetcode.com",
        "https://leetcode.com/",
        "https://www.leetcode.com",
        "https://www.leetcode.com/"
    ]

    for url in urls:

        print(
            url,
            "->",
            normalize_for_features(url)
        )

    X = extract_features_df(urls)

    assert X.nunique().max() == 1

    print("Normalization consistency test passed.")


def practical_test(artifact):

    practical = pd.read_csv(
        "results_v2/practical_url_results.csv"
    )

    X = extract_features_df(
        practical["url"]
    )

    X = X[
        artifact["feature_names"]
    ].astype("float32")

    model = artifact["model"]

    positive_index = list(
        model.classes_
    ).index(1)

    scores = model.predict_proba(X)[
        :, positive_index
    ]

    predictions = (
        scores >= artifact["threshold"]
    ).astype(int)

    legitimate = (
        practical["example_category"]
        == "legitimate_candidate"
    ).to_numpy()

    suspicious = ~legitimate

    practical["phishing_score"] = scores

    practical["prediction"] = np.where(
        predictions == 1,
        "Phishing",
        "Legitimate"
    )

    practical.to_csv(
        RESULT_DIR /
        f"{artifact['experiment']}_practical.csv",
        index=False
    )

    print("\nPRACTICAL DIAGNOSTIC RESULTS")

    print(
        practical[
            ["url", "phishing_score", "prediction"]
        ].to_string(index=False)
    )

    return {
        "legitimate_correct": int(
            (predictions[legitimate] == 0).sum()
        ),
        "legitimate_total": int(legitimate.sum()),
        "practical_fpr": float(
            predictions[legitimate].mean()
        ),
        "suspicious_flagged": int(
            predictions[suspicious].sum()
        ),
        "suspicious_total": int(suspicious.sum())
    }


def main():

    verify_normalization()

    train, validation = load_data()

    y_train = (
        train["label"] == 0
    ).astype(int).to_numpy()

    y_val = (
        validation["label"] == 0
    ).astype(int).to_numpy()

    heading("NORMALIZED FEATURE EXTRACTION")

    X_train = extract_features_df(
        train["url"]
    ).astype("float32")

    X_val = extract_features_df(
        validation["url"]
    ).astype("float32")

    assert np.isfinite(
        X_train.to_numpy()
    ).all()

    assert np.isfinite(
        X_val.to_numpy()
    ).all()

    print("Training matrix:", X_train.shape)
    print("Validation matrix:", X_val.shape)

    experiments = [
        (
            "F_normalized",
            FEATURE_NAMES
        ),
        (
            "G_hostname_focused",
            HOST_FEATURE_NAMES
        )
    ]

    results = []

    for name, columns in experiments:

        heading(f"TRAINING {name}")

        model = create_model("XGBoost")

        model.fit(
            X_train[columns],
            y_train
        )

        positive_index = list(
            model.classes_
        ).index(1)

        scores = model.predict_proba(
            X_val[columns]
        )[:, positive_index]

        threshold, target_met = (
            choose_threshold(y_val, scores)
        )

        metrics = evaluate(
            y_val,
            scores,
            threshold
        )

        artifact = {
            "model": model,
            "model_name": "XGBoost",
            "experiment": name,
            "feature_version": "v3",
            "feature_names": list(columns),
            "positive_label": 1,
            "label_meaning": {
                0: "Legitimate",
                1: "Phishing"
            },
            "threshold": threshold,
            "calibrated": False,
            "validation_results": metrics
        }

        joblib.dump(
            artifact,
            MODEL_DIR / f"{name}.joblib"
        )

        print(
            json.dumps(metrics, indent=4)
        )

        practical = practical_test(artifact)

        result = {
            "experiment": name,
            "feature_count": len(columns),
            "training_records": len(train),
            "recall_target_met": target_met,
            **metrics,
            **practical
        }

        results.append(result)

        importance = pd.DataFrame({
            "feature": columns,
            "importance": model.feature_importances_
        })

        importance.sort_values(
            "importance",
            ascending=False
        ).to_csv(
            RESULT_DIR / f"{name}_importance.csv",
            index=False
        )

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        RESULT_DIR / "model_comparison.csv",
        index=False
    )

    heading("FINAL V3 MODEL COMPARISON")

    display_columns = [
        "experiment",
        "feature_count",
        "threshold",
        "accuracy",
        "recall",
        "f1",
        "roc_auc",
        "false_positive_rate",
        "legitimate_correct",
        "legitimate_total",
        "practical_fpr",
        "suspicious_flagged",
        "suspicious_total"
    ]

    print(
        comparison[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nV3 TRAINING COMPLETED")


if __name__ == "__main__":

    main()