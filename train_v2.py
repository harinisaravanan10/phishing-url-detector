from pathlib import Path
import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
import tldextract

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    balanced_accuracy_score,
    brier_score_loss
)

from xgboost import XGBClassifier

from features import (
    FEATURE_NAMES as LEGACY_FEATURES,
    extract_features_df as extract_legacy
)

from features_v2 import (
    FEATURE_NAMES,
    ABLATION_FEATURE_NAMES,
    extract_features_df
)


RANDOM_STATE = 42

DATA_DIR = Path("data")
MODEL_DIR = Path("models")
CACHE_DIR = Path("feature_cache")
RESULT_DIR = Path("results_v2")

for directory in [
    MODEL_DIR,
    CACHE_DIR,
    RESULT_DIR
]:
    directory.mkdir(exist_ok=True)


def heading(text):

    print("\n" + "=" * 65)
    print(text)
    print("=" * 65)


def fingerprint(paths, version):

    digest = hashlib.sha256()

    digest.update(version.encode())

    for path in paths:
        digest.update(Path(path).read_bytes())

    return digest.hexdigest()


def load_dataset(name):

    path = DATA_DIR / f"{name}_dataset.csv"

    df = pd.read_csv(
        path,
        low_memory=False
    )

    required = {
        "url",
        "label",
        "registered_domain",
        "dataset_source"
    }

    if not required.issubset(df.columns):

        raise ValueError(
            f"Missing columns in {path}"
        )

    if not df["label"].isin([0, 1]).all():

        raise ValueError(
            f"Invalid labels in {path}"
        )

    if df[list(required)].isna().any().any():

        raise ValueError(
            f"Missing required values in {path}"
        )

    if df["url"].duplicated().any():

        raise ValueError(
            f"Duplicate URLs in {path}"
        )

    y = (
        df["label"] == 0
    ).astype(int).to_numpy()

    return df, y


def verify_disjoint(train_df, val_df):

    for column in [
        "url",
        "registered_domain"
    ]:

        overlap = (
            set(train_df[column])
            & set(val_df[column])
        )

        if overlap:

            raise ValueError(
                f"Leakage in {column}: "
                f"{len(overlap)}"
            )


def get_features(name, df, version):

    heading(
        f"FEATURE EXTRACTION: {name} - {version}"
    )

    cache_path = (
        CACHE_DIR / f"{name}_{version}.joblib"
    )

    source_path = (
        DATA_DIR / f"{name}_dataset.csv"
    )

    signature = fingerprint(
        [
            source_path,
            "features.py",
            "features_v2.py"
        ],
        version + tldextract.__version__
    )

    expected_columns = (
        list(LEGACY_FEATURES)
        if version == "legacy"
        else list(FEATURE_NAMES)
    )

    if cache_path.exists():

        cached = joblib.load(cache_path)

        if (
            cached["signature"] == signature
            and list(cached["X"].columns)
            == expected_columns
            and len(cached["X"]) == len(df)
        ):

            print("Loading cached features")

            return cached["X"]

    start = time.perf_counter()

    if version == "legacy":

        X = extract_legacy(df["url"])

    else:

        X = extract_features_df(df["url"])

    X = X.astype("float32")

    if list(X.columns) != expected_columns:

        raise ValueError(
            "Feature schema mismatch"
        )

    if not np.isfinite(X.to_numpy()).all():

        raise ValueError(
            "Non-finite feature values detected"
        )

    joblib.dump(
        {
            "signature": signature,
            "X": X
        },
        cache_path
    )

    print("Feature shape:", X.shape)

    print(
        "Missing values:",
        X.isna().sum().sum()
    )

    print(
        f"Time: "
        f"{time.perf_counter() - start:.2f}s"
    )

    return X


def analyze_features(X, y):

    heading("TRAINING FEATURE ANALYSIS")

    correlations = X.corrwith(
        pd.Series(y, index=X.index)
    )

    report = pd.DataFrame({
        "feature": X.columns,
        "correlation_with_phishing": (
            correlations.to_numpy()
        ),
        "absolute_correlation": (
            correlations.abs().to_numpy()
        ),
        "unique_values": (
            X.nunique().to_numpy()
        ),
        "missing_values": (
            X.isna().sum().to_numpy()
        )
    })

    report = report.sort_values(
        "absolute_correlation",
        ascending=False
    )

    print(
        report.head(15).to_string(index=False)
    )

    report.to_csv(
        RESULT_DIR / "feature_analysis.csv",
        index=False
    )

    constant_features = report.loc[
        report["unique_values"] <= 1,
        "feature"
    ].tolist()

    print(
        "\nConstant features:",
        constant_features
    )


def create_model(algorithm):

    if algorithm == "XGBoost":

        return XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=2
        )

    return RandomForestClassifier(
        n_estimators=120,
        max_depth=20,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=2
    )


def evaluate(y, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(y, predictions)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y, predictions
            )
        ),

        "precision": float(
            precision_score(
                y,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y,
                predictions,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y,
                predictions,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y, probabilities)
        ),

        "average_precision": float(
            average_precision_score(
                y, probabilities
            )
        ),

        "brier_score": float(
            brier_score_loss(
                y, probabilities
            )
        ),

        "false_positive_rate": float(
            fp / (fp + tn)
        ),

        "false_negative_rate": float(
            fn / (fn + tp)
        ),

        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp)
    }


def choose_threshold(y, probabilities):

    candidates = []

    for threshold in np.arange(
        0.10, 0.951, 0.025
    ):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y,
            predictions,
            labels=[0, 1]
        ).ravel()

        recall = tp / (tp + fn)

        fpr = fp / (fp + tn)

        candidates.append({
            "threshold": float(
                round(threshold, 3)
            ),
            "recall": float(recall),
            "fpr": float(fpr)
        })

    feasible = [
        row for row in candidates
        if row["recall"] >= 0.95
    ]

    if feasible:

        best = min(
            feasible,
            key=lambda row: (
                row["fpr"],
                -row["recall"]
            )
        )

        return best["threshold"], True

    best = max(
        candidates,
        key=lambda row: (
            row["recall"],
            -row["fpr"]
        )
    )

    return best["threshold"], False


def save_errors(
    name,
    df,
    y,
    probabilities,
    threshold
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    errors = df[
        [
            "url",
            "registered_domain",
            "dataset_source"
        ]
    ].copy()

    errors["actual"] = y
    errors["predicted"] = predictions

    errors["phishing_score"] = probabilities

    errors["error_type"] = np.where(
        (y == 0) & (predictions == 1),
        "false_positive",
        np.where(
            (y == 1) & (predictions == 0),
            "false_negative",
            "correct"
        )
    )

    errors = errors[
        errors["error_type"] != "correct"
    ]

    errors.to_csv(
        RESULT_DIR / f"{name}_errors.csv",
        index=False
    )


def train_experiment(
    name,
    algorithm,
    version,
    columns,
    X_train,
    y_train,
    X_val,
    y_val,
    val_df
):

    heading(f"TRAINING: {name}")

    start = time.perf_counter()

    model = create_model(algorithm)

    model.fit(
        X_train[columns],
        y_train
    )

    positive_index = list(
        model.classes_
    ).index(1)

    probabilities = model.predict_proba(
        X_val[columns]
    )[:, positive_index]

    default_metrics = evaluate(
        y_val,
        probabilities,
        0.5
    )

    threshold, target_met = choose_threshold(
        y_val,
        probabilities
    )

    metrics = evaluate(
        y_val,
        probabilities,
        threshold
    )

    elapsed = time.perf_counter() - start

    result = {
        "experiment": name,
        "algorithm": algorithm,
        "feature_version": version,
        "feature_count": len(columns),
        "training_records": len(y_train),
        "validation_records": len(y_val),
        "recall_target_met": target_met,
        "training_time_seconds": elapsed,
        "default_accuracy": (
            default_metrics["accuracy"]
        ),
        "default_f1": default_metrics["f1"],
        "default_fpr": (
            default_metrics["false_positive_rate"]
        ),
        **metrics
    }

    artifact = {
        "model": model,
        "model_name": algorithm,
        "experiment": name,
        "feature_version": version,
        "feature_names": list(columns),
        "positive_label": 1,
        "label_meaning": {
            0: "Legitimate",
            1: "Phishing"
        },
        "threshold": threshold,
        "calibrated": False,
        "validation_results": result,
        "versions": {
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "tldextract": tldextract.__version__
        }
    }

    joblib.dump(
        artifact,
        MODEL_DIR / f"{name}.joblib"
    )

    save_errors(
        name,
        val_df,
        y_val,
        probabilities,
        threshold
    )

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

    print(f"Features: {len(columns)}")
    print(f"Training records: {len(y_train):,}")
    print(f"Threshold: {threshold:.3f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1 Score: {metrics['f1']:.4f}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")

    print(
        "False positive rate: "
        f"{metrics['false_positive_rate']:.4f}"
    )

    print(
        "False negative rate: "
        f"{metrics['false_negative_rate']:.4f}"
    )

    print(
        "False positives:",
        metrics["false_positive"]
    )

    print(
        "False negatives:",
        metrics["false_negative"]
    )

    print(
        "95% recall target met:",
        target_met
    )

    print(f"Time: {elapsed:.2f} seconds")

    return result


def main():

    heading("PHISHING DETECTOR V2 TRAINING")

    total_start = time.perf_counter()

    train_df, y_train = load_dataset("train")

    val_df, y_val = load_dataset("validation")

    verify_disjoint(train_df, val_df)

    print(
        f"Training URLs: {len(train_df):,}"
    )

    print(
        f"Validation URLs: {len(val_df):,}"
    )

    print("Domain and URL leakage: 0")

    X_train_legacy = get_features(
        "train", train_df, "legacy"
    )

    X_val_legacy = get_features(
        "validation", val_df, "legacy"
    )

    X_train_v2 = get_features(
        "train", train_df, "v2"
    )

    X_val_v2 = get_features(
        "validation", val_df, "v2"
    )

    analyze_features(
        X_train_v2,
        y_train
    )

    original_mask = (
        train_df["dataset_source"] == "original"
    ).to_numpy()

    experiments = [
        (
            "A_baseline",
            "XGBoost",
            "legacy",
            LEGACY_FEATURES,
            X_train_legacy.loc[original_mask],
            y_train[original_mask],
            X_val_legacy
        ),
        (
            "B_dataset_improved",
            "XGBoost",
            "legacy",
            LEGACY_FEATURES,
            X_train_legacy,
            y_train,
            X_val_legacy
        ),
        (
            "C_enhanced",
            "XGBoost",
            "v2",
            FEATURE_NAMES,
            X_train_v2,
            y_train,
            X_val_v2
        ),
        (
            "D_ablation",
            "XGBoost",
            "v2",
            ABLATION_FEATURE_NAMES,
            X_train_v2,
            y_train,
            X_val_v2
        ),
        (
            "E_random_forest",
            "Random Forest",
            "v2",
            FEATURE_NAMES,
            X_train_v2,
            y_train,
            X_val_v2
        )
    ]

    results = []

    for (
        name,
        algorithm,
        version,
        columns,
        X_train,
        labels,
        X_val
    ) in experiments:

        result = train_experiment(
            name,
            algorithm,
            version,
            columns,
            X_train,
            labels,
            X_val,
            y_val,
            val_df
        )

        results.append(result)

        pd.DataFrame(results).to_csv(
            RESULT_DIR / "model_comparison.csv",
            index=False
        )

    comparison = pd.DataFrame(results)

    heading("FINAL VALIDATION COMPARISON")

    display_columns = [
        "experiment",
        "feature_count",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "false_positive_rate",
        "threshold"
    ]

    print(
        comparison[display_columns]
        .round(4)
        .to_string(index=False)
    )

    eligible = comparison[
        comparison["recall_target_met"]
    ]

    if eligible.empty:

        print(
            "\nWARNING: No model achieved "
            "the validation recall target."
        )

        best = comparison.sort_values(
            [
                "recall",
                "false_positive_rate"
            ],
            ascending=[False, True]
        ).iloc[0]

    else:

        best = eligible.sort_values(
            [
                "false_positive_rate",
                "f1"
            ],
            ascending=[True, False]
        ).iloc[0]

    artifact = joblib.load(
        MODEL_DIR / f"{best['experiment']}.joblib"
    )

    joblib.dump(
        artifact,
        MODEL_DIR / "best_model_v2.joblib"
    )

    with open(
        RESULT_DIR / "selected_model.json",
        "w"
    ) as file:

        json.dump(
            artifact["validation_results"],
            file,
            indent=4
        )

    heading("SELECTED MODEL")

    print(
        "Experiment:",
        best["experiment"]
    )

    print(
        "Algorithm:",
        best["algorithm"]
    )

    print(
        "Feature count:",
        best["feature_count"]
    )

    print(
        f"Validation accuracy: "
        f"{best['accuracy']:.4f}"
    )

    print(
        f"Validation recall: "
        f"{best['recall']:.4f}"
    )

    print(
        f"Validation FPR: "
        f"{best['false_positive_rate']:.4f}"
    )

    print(
        f"Selected threshold: "
        f"{best['threshold']:.3f}"
    )

    print(
        "\nSaved: models/best_model_v2.joblib"
    )

    print(
        "Reports saved in results_v2/"
    )

    print(
        f"Total execution time: "
        f"{(time.perf_counter() - total_start) / 60:.2f} minutes"
    )

    print("\nTRAINING COMPLETED")


if __name__ == "__main__":

    main()