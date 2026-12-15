from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

import evaluate_v2 as evaluation

from features_v3 import extract_features_df


RESULT_DIR = Path("results_v3")
CHART_DIR = RESULT_DIR / "charts"

CHART_DIR.mkdir(parents=True, exist_ok=True)

artifact = joblib.load(
    "models/F_normalized.joblib"
)

model = artifact["model"]

feature_names = artifact["feature_names"]

threshold = artifact["threshold"]

positive_index = list(
    model.classes_
).index(1)


def predict(urls):

    X = extract_features_df(urls)

    X = X[feature_names].astype("float32")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Invalid feature values")

    scores = model.predict_proba(X)[
        :, positive_index
    ]

    predictions = (
        scores >= threshold
    ).astype(int)

    return scores, predictions


def main():

    evaluation.RESULT_DIR = RESULT_DIR

    evaluation.CHART_DIR = CHART_DIR

    evaluation.artifact = artifact

    evaluation.model = model

    evaluation.feature_names = feature_names

    evaluation.threshold = threshold

    evaluation.feature_version = "v3"

    evaluation.predict = predict

    print("=" * 65)
    print("NORMALIZED MODEL EVALUATION")
    print("=" * 65)

    print("Model:", artifact["experiment"])
    print("Features:", len(feature_names))
    print("Threshold:", threshold)

    test, external = evaluation.verify_leakage()

    internal_results = (
        evaluation.evaluate_internal(test)
    )

    external_results = (
        evaluation.evaluate_external(external)
    )

    practical_results = (
        evaluation.practical_testing()
    )

    report = {
        "experiment": artifact["experiment"],
        "internal_test": internal_results,
        "external_phishing_test": external_results,
        "practical_regression_test": practical_results,
        "calibrated": False,
        "evaluation_status": "development_diagnostic"
    }

    with open(
        RESULT_DIR / "final_evaluation.json",
        "w"
    ) as file:

        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print("FINAL V3 EVALUATION SUMMARY")
    print("=" * 65)

    print(json.dumps(report, indent=4))

    print("\nEVALUATION COMPLETED")


if __name__ == "__main__":
    main()