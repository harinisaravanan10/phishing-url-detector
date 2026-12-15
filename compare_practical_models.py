from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import extract_features_df as legacy_extract
from features_v2 import extract_features_df as v2_extract


RESULT_DIR = Path("results_v2")

MODELS = [
    "A_baseline",
    "B_dataset_improved",
    "C_enhanced",
    "D_ablation",
    "E_random_forest"
]


def main():

    practical = pd.read_csv(
        RESULT_DIR / "practical_url_results.csv"
    )

    external = pd.read_csv(
        "data/external_phishing_test.csv",
        low_memory=False
    )

    legitimate_mask = (
        practical["example_category"]
        == "legitimate_candidate"
    ).to_numpy()

    suspicious_mask = ~legitimate_mask

    urls = practical["url"].tolist()

    matrices = {
        "legacy": legacy_extract(urls),
        "v2": v2_extract(urls)
    }

    external_matrices = {
        "legacy": legacy_extract(external["url"]),
        "v2": v2_extract(external["url"])
    }

    comparison = []

    detailed = practical[
        ["url", "example_category"]
    ].copy()

    print("=" * 70)
    print("PRACTICAL MODEL COMPARISON")
    print("=" * 70)

    for name in MODELS:

        artifact = joblib.load(
            f"models/{name}.joblib"
        )

        model = artifact["model"]

        version = artifact["feature_version"]

        columns = artifact["feature_names"]

        threshold = artifact["threshold"]

        positive_index = list(
            model.classes_
        ).index(1)

        X = matrices[version][columns].astype(
            "float32"
        )

        scores = model.predict_proba(X)[
            :, positive_index
        ]

        predictions = (
            scores >= threshold
        ).astype(int)

        legitimate_correct = int(
            (predictions[legitimate_mask] == 0).sum()
        )

        legitimate_total = int(
            legitimate_mask.sum()
        )

        suspicious_detected = int(
            predictions[suspicious_mask].sum()
        )

        suspicious_total = int(
            suspicious_mask.sum()
        )

        X_external = external_matrices[
            version
        ][columns].astype("float32")

        external_scores = model.predict_proba(
            X_external
        )[:, positive_index]

        external_detected = int(
            (external_scores >= threshold).sum()
        )

        row = {
            "model": name,
            "features": len(columns),
            "threshold": threshold,
            "legitimate_correct": legitimate_correct,
            "legitimate_total": legitimate_total,
            "practical_fpr": (
                1 - legitimate_correct / legitimate_total
            ),
            "suspicious_detected": suspicious_detected,
            "suspicious_total": suspicious_total,
            "external_detected": external_detected,
            "external_total": len(external),
            "external_recall": (
                external_detected / len(external)
            )
        }

        comparison.append(row)

        detailed[f"{name}_score"] = scores

        detailed[f"{name}_prediction"] = np.where(
            predictions == 1,
            "Phishing",
            "Legitimate"
        )

        print(f"\nMODEL: {name}")
        print(f"Features: {len(columns)}")
        print(f"Threshold: {threshold}")

        print(
            f"Legitimate correct: "
            f"{legitimate_correct}/{legitimate_total}"
        )

        print(
            f"Practical false-positive rate: "
            f"{row['practical_fpr']:.2%}"
        )

        print(
            f"Suspicious examples detected: "
            f"{suspicious_detected}/{suspicious_total}"
        )

        print(
            f"External phishing detected: "
            f"{external_detected}/{len(external)}"
        )

        print(
            f"External recall: "
            f"{row['external_recall']:.2%}"
        )

    report = pd.DataFrame(comparison)

    print("\n" + "=" * 70)
    print("FINAL PRACTICAL COMPARISON")
    print("=" * 70)

    print(
        report.round(4).to_string(index=False)
    )

    report.to_csv(
        RESULT_DIR / "practical_model_comparison.csv",
        index=False
    )

    detailed.to_csv(
        RESULT_DIR / "practical_model_details.csv",
        index=False
    )

    print("\nReports saved successfully.")


if __name__ == "__main__":
    main()