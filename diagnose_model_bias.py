from pathlib import Path

import joblib
import pandas as pd
import numpy as np

from urllib.parse import urlsplit

from features_v2 import extract_features_df


RESULT_DIR = Path("results_v2")

RESULT_DIR.mkdir(exist_ok=True)

artifact = joblib.load(
    "models/D_ablation.joblib"
)

model = artifact["model"]

feature_names = artifact["feature_names"]

threshold = artifact["threshold"]

positive_index = list(model.classes_).index(1)


def heading(text):

    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def predict(urls):

    X = extract_features_df(urls)

    X = X[feature_names].astype("float32")

    scores = model.predict_proba(X)[
        :, positive_index
    ]

    return scores


def inspect_training_formats():

    heading("TRAINING URL FORMAT ANALYSIS")

    df = pd.read_csv(
        "data/train_dataset.csv",
        low_memory=False
    )

    urls = df["url"].astype(str)

    df["starts_https"] = urls.str.startswith(
        "https://"
    )

    df["starts_http"] = urls.str.startswith(
        "http://"
    )

    df["ends_slash"] = urls.str.endswith("/")

    df["has_www"] = urls.str.contains(
        r"^https?://www\.",
        regex=True
    )

    df["has_query"] = urls.str.contains(
        "?",
        regex=False
    )

    df["url_length"] = urls.str.len()

    def get_path(url):

        try:
            return urlsplit(url).path
        except ValueError:
            return ""

    paths = urls.map(get_path)

    df["empty_path"] = paths.eq("")

    df["root_slash"] = paths.eq("/")

    df["internal_path"] = ~paths.isin(["", "/"])

    df["class_name"] = df["label"].map({
        0: "Phishing",
        1: "Legitimate"
    })

    columns = [
        "starts_https",
        "starts_http",
        "ends_slash",
        "has_www",
        "has_query",
        "empty_path",
        "root_slash",
        "internal_path"
    ]

    summary = (
        df.groupby(
            ["dataset_source", "class_name"]
        )[columns]
        .mean()
        .mul(100)
        .round(2)
    )

    print("\nFORMAT DISTRIBUTION (%)")

    print(summary.to_string())

    summary.to_csv(
        RESULT_DIR / "training_format_analysis.csv"
    )

    print("\nAVERAGE URL LENGTH")

    print(
        df.groupby(
            ["dataset_source", "class_name"]
        )["url_length"]
        .mean()
        .round(2)
        .to_string()
    )


def inspect_url_variations():

    heading("URL REPRESENTATION SENSITIVITY")

    domains = [
        "leetcode.com",
        "claude.ai",
        "chatgpt.com",
        "google.com",
        "apple.com",
        "wikipedia.org",
        "coursera.org",
        "stackoverflow.com",
        "amazon.in",
        "github.com",
        "python.org",
        "paypal.com"
    ]

    rows = []

    for domain in domains:

        variants = [
            ("bare_root", f"https://{domain}"),
            ("root_slash", f"https://{domain}/"),
            ("www_root", f"https://www.{domain}"),
            ("www_slash", f"https://www.{domain}/")
        ]

        urls = [url for _, url in variants]

        scores = predict(urls)

        for (variant, url), score in zip(
            variants, scores
        ):

            rows.append({
                "domain": domain,
                "variant": variant,
                "url": url,
                "phishing_score": float(score),
                "prediction": (
                    "Phishing"
                    if score >= threshold
                    else "Legitimate"
                )
            })

    report = pd.DataFrame(rows)

    print(
        report.round(6).to_string(index=False)
    )

    report.to_csv(
        RESULT_DIR / "url_variation_results.csv",
        index=False
    )

    heading("PREDICTION INSTABILITY")

    pivot = report.pivot(
        index="domain",
        columns="variant",
        values="phishing_score"
    )

    pivot["root_slash_score_difference"] = (
        pivot["bare_root"]
        - pivot["root_slash"]
    ).abs()

    pivot["root_slash_verdict_changed"] = (
        (pivot["bare_root"] >= threshold)
        !=
        (pivot["root_slash"] >= threshold)
    )

    print(pivot.round(6).to_string())

    print(
        "\nRoot slash verdict changes:",
        int(
            pivot[
                "root_slash_verdict_changed"
            ].sum()
        ),
        "/",
        len(pivot)
    )

    pivot.to_csv(
        RESULT_DIR / "url_prediction_instability.csv"
    )


def inspect_feature_importance():

    heading("ABLATION MODEL FEATURE IMPORTANCE")

    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "importance",
        ascending=False
    )

    importance["cumulative_importance"] = (
        importance["importance"].cumsum()
    )

    print(
        importance.head(20)
        .round(6)
        .to_string(index=False)
    )

    print(
        "\nTop 3 importance:",
        round(
            importance.head(3)["importance"].sum(),
            4
        )
    )

    print(
        "Top 5 importance:",
        round(
            importance.head(5)["importance"].sum(),
            4
        )
    )

    importance.to_csv(
        RESULT_DIR / "ablation_feature_importance.csv",
        index=False
    )


def inspect_practical_errors():

    heading("REMAINING PRACTICAL FALSE POSITIVES")

    df = pd.read_csv(
        RESULT_DIR / "practical_model_details.csv"
    )

    errors = df[
        (
            df["example_category"]
            == "legitimate_candidate"
        )
        &
        (
            df["D_ablation_prediction"]
            == "Phishing"
        )
    ]

    print(
        errors[
            ["url", "D_ablation_score"]
        ].to_string(index=False)
    )

    print(
        "\nRemaining false positives:",
        len(errors)
    )

    X = extract_features_df(
        errors["url"].tolist()
    )

    X = X[feature_names]

    X.insert(
        0,
        "url",
        errors["url"].tolist()
    )

    X.to_csv(
        RESULT_DIR / "ablation_error_features.csv",
        index=False
    )


def main():

    heading("MODEL BIAS DIAGNOSTIC")

    print("Model:", artifact["experiment"])
    print("Features:", len(feature_names))
    print("Threshold:", threshold)

    inspect_training_formats()

    inspect_url_variations()

    inspect_feature_importance()

    inspect_practical_errors()

    heading("DIAGNOSIS COMPLETED")

    print("All reports saved in results_v2/")


if __name__ == "__main__":

    main()