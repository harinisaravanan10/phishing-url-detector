
# Phishing URL Detector

A machine learning-based phishing URL detection system designed to identify potentially malicious links through URL-text analysis, registered-domain checking and optional threat intelligence.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red)
![Status](https://img.shields.io/badge/Status-Research_Prototype-green)

## Live Application

- Main application: https://phishing-url-detector-demo1.streamlit.app/
- Development preview: https://phishing-url-detector-preview.streamlit.app/

> Disclaimer: This application is an educational and research prototype. It does not guarantee website safety. Predictions may be incorrect, and model scores are not calibrated probabilities of real-world phishing risk.

## 1. Project Overview

Phishing websites deceive users into revealing sensitive information such as passwords, banking credentials and personal details.

This project provides a lightweight detection system that analyzes URL characteristics without opening the target website.

The project also investigates dataset bias, false-positive reduction, domain-aware evaluation and uncertainty-aware classification.

## 2. Key Features

- Real-time single URL analysis
- Batch URL detection through CSV upload
- Downloadable prediction results
- Three-layer detection architecture
- Normalized URL feature extraction
- XGBoost classification using 50 features
- URL Anatomy visualization
- Brand Lookalike Radar
- Adjustable detection thresholds
- Low-risk, high-risk and uncertain verdicts
- Session-based prediction history
- Model indicators and decision-layer explanations
- Model performance dashboard
- Optional external threat intelligence

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Web Interface | Streamlit |
| Machine Learning | XGBoost, Scikit-learn |
| Data Processing | Pandas, NumPy |
| URL Parsing | urllib.parse, tldextract |
| Visualization | Matplotlib |
| Model Serialization | Joblib |
| Version Control | Git and GitHub |
| Deployment | Streamlit Community Cloud |

## 4. System Architecture

```mermaid
flowchart TD
    A[User URL or CSV Upload] --> B[Input Validation]
    B --> C[URL Parsing]
    C --> D[Registered Domain Checking]
    C --> E[Optional Threat Intelligence]
    C --> F[URL Normalization]
    F --> G[50 Feature Extraction]
    G --> H[XGBoost Classifier]
    D --> I[Layered Decision Engine]
    E --> I
    H --> I
    I --> J[Low Risk]
    I --> K[Uncertain]
    I --> L[High Risk]
    C --> M[URL Anatomy and Lookalike Radar]
    J --> N[Results Dashboard]
    K --> N
    L --> N
    M --> N
```

### Layer 1: Registered Domain Checking

The system checks the actual registered domain against a trusted-domain allowlist.

Domain matching is based on parsed domain information rather than simple substring matching.

A trusted-domain match does not guarantee safety. Conflicting high-risk model predictions can produce an uncertain verdict.

### Layer 2: Optional Threat Intelligence

The system supports:

- Local OpenPhish threat-feed matching
- Google Safe Browsing API integration

External threat checking is disabled by default.

When an external API is enabled, submitted URLs may be shared with the configured security provider.

### Layer 3: Machine Learning

The deployed model is a normalized XGBoost classifier trained using 50 URL-text features.

Default ML decision thresholds:

| Model Score | Risk Category |
|---|---|
| At or below 0.350 | Low risk |
| Between 0.350 and 0.675 | Uncertain |
| At or above 0.675 | High risk |

The final layered verdict also considers registered-domain and enabled threat-intelligence checks.

## 5. Dataset Preparation

The primary dataset is the PhiUSIIL Phishing URL Dataset from the UCI Machine Learning Repository.

Dataset source:
https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset

### Data Collection

| Dataset Source | Records |
|---|---:|
| Cleaned PhiUSIIL dataset | 235,370 |
| Official sitemap collection V1 | 8,515 |
| Official sitemap collection V2 | 7,212 |
| Curated and constructed legitimate URL candidates | 370 |
| OpenPhish feed | 300 |
| Total collected records | 251,767 |

The original dataset contained 100,520 phishing URLs and 134,850 legitimate URLs after duplicate removal.

Additional legitimate URL candidates were collected to improve the representation of internal paths, search queries, login pages and other common URL structures.

Official-domain provenance and structural validation were used for legitimate candidates, but these do not independently establish website safety.

### Label Mapping

Original dataset:

- 0: Phishing
- 1: Legitimate

Internal model labels:

- 0: Legitimate
- 1: Phishing

### Domain-Aware Dataset Split

The combined base dataset contains 251,097 records.

| Dataset Partition | Records |
|---|---:|
| Training | 175,769 |
| Validation | 37,665 |
| Internal test | 37,663 |

Registered domains were separated across the training, validation and internal test partitions.

The additional dynamic URL candidates were handled separately to prevent domain overlap with protected evaluation partitions.

Of the 300 OpenPhish records, 280 belonged to domains not present in the base dataset or dynamic augmentation candidates. The remaining 20 were separated as overlapping-domain records.

## 6. Dataset Bias Investigation

The original PhiUSIIL dataset exhibited substantial structural differences between legitimate and phishing URLs.

| URL Characteristic | Original Legitimate URLs |
|---|---:|
| HTTPS usage | 100% |
| Empty URL path | 100% |
| www prefix | 100% |
| Query parameters | 0% |

The original model relied heavily on HTTPS usage, slash count and path length.

Although the original model achieved high benchmark accuracy, it incorrectly classified many ordinary legitimate URLs.

The original baseline classified all 12 legitimate URLs in a 24-example practical stress test as phishing.

This motivated the following improvements:

- Collection of diverse legitimate URL candidates
- Registered-domain-aware dataset splitting
- Extended feature engineering
- Shortcut-feature ablation
- URL normalization
- Validation-based threshold selection
- Uncertainty-aware classification

## 7. Feature Engineering

The project investigates three feature extraction versions.

### Version 1

35 conventional URL-text features, including:

- URL and hostname length
- Character counts
- Digit and symbol ratios
- Shannon entropy
- HTTPS usage
- IP-address detection
- Suspicious keywords
- Brand-related indicators

### Version 2

53 features incorporating additional information such as:

- Registered-domain characteristics
- Public suffix depth
- Subdomain characteristics
- Encoded characters
- Query parameter count
- Brand similarity
- Brand lookalike indicators

### Version 3

The deployed feature extractor uses 50 features.

It excludes three identified shortcut features:

- is_https
- slash_count
- path_length

It also normalizes common URL variations, including leading www and root-level trailing slashes, for ML feature extraction.

Normalization is applied to model inputs and does not replace the original URL used for security-related parsing.

## 8. Model Experiments

Multiple experiments were conducted to investigate dataset augmentation, feature engineering, normalization and model selection.

| Experiment | Description | Validation Accuracy | Validation Recall | Validation FPR |
|---|---|---:|---:|---:|
| A | Original dataset, XGBoost | 92.42% | 98.98% | 11.96% |
| B | Augmented dataset, XGBoost | 98.44% | 97.73% | 1.08% |
| C | Enhanced features, XGBoost | 98.18% | 98.53% | 2.06% |
| D | Shortcut-feature ablation | 96.97% | 95.32% | 1.93% |
| E | Random Forest | 97.27% | 95.75% | 1.71% |
| F | Normalized XGBoost | 95.58% | 95.08% | 4.09% |
| G | Hostname-focused XGBoost | 52.57% | 95.58% | 76.15% |

The normalized XGBoost model (Experiment F) was selected for deployment based on its improved performance on practical legitimate URL examples while retaining detection of the tested suspicious examples.

It was not the highest-performing model on the internal validation benchmark.

## 9. Final Model Evaluation

### Internal Test Results

Model: F_normalized

Algorithm: XGBoost

Feature count: 50

Binary classification threshold: 0.675

Test records: 37,663

| Metric | Result |
|---|---:|
| Accuracy | 96.60% |
| Precision | 96.44% |
| Recall | 95.00% |
| F1 Score | 95.72% |
| ROC-AUC | 98.96% |
| False Positive Rate | 2.34% |
| False Negative Rate | 5.00% |
| Brier Score | 0.02715 |

### Confusion Matrix

| Actual / Predicted | Legitimate | Phishing |
|---|---:|---:|
| Legitimate | 22,057 | 528 |
| Phishing | 754 | 14,324 |

![Confusion Matrix](results_v3/charts/confusion_matrix.png)

### ROC Curve

![ROC Curve](results_v3/charts/roc_curve.png)

### External Phishing Evaluation

| Metric | Result |
|---|---:|
| Feed-reported phishing URLs | 280 |
| Detected | 262 |
| Missed | 18 |
| Recall | 93.57% |

These internal and external results are development diagnostic benchmarks, as evaluation results were examined during model development.

### Practical Regression Evaluation

| Metric | Baseline A | Normalized Model F |
|---|---:|---:|
| Legitimate examples correctly classified | 0/20 | 14/20 |
| Legitimate examples incorrectly flagged | 20/20 | 6/20 |
| Suspicious examples flagged | 10/10 | 10/10 |

The normalized model reduced the number of incorrect phishing classifications by 70% relative to Baseline A on this small diagnostic sample.

The suspicious examples are illustrative URL patterns rather than independently verified phishing websites.

## 10. Independent Layered System Evaluation

An additional evaluation was conducted on December 15, 2026, using legitimate URL candidates from previously unseen registered domains.

| Metric | Result |
|---|---:|
| Legitimate URL candidates | 26 |
| Unique registered domains | 20 |
| Low-risk verdicts | 25 |
| Uncertain verdicts | 1 |
| High-risk verdicts | 0 |
| Execution errors | 0 |
| Low-risk classification rate | 96.15% |
| Observed high-risk flag rate | 0% |
| Decisive coverage | 96.15% |

Evaluation settings:

- Low threshold: 0.350
- High threshold: 0.675
- Trusted-domain checking: Enabled
- Threat-feed lookup: Disabled

No eligible fresh phishing URLs were available after filtering previously used URLs and registered domains from the downloaded OpenPhish feed.

Therefore, independent phishing detection performance remains unmeasured.

The observed zero high-risk flag rate on 26 legitimate candidates must not be interpreted as a universal zero false-positive rate.

## 11. Project Structure

```text
phishing-url-detector/
├── app.py
├── layers.py
├── features.py
├── features_v2.py
├── features_v3.py
├── url_insights.py
├── dataset_audit.py
├── stage1_data.py
├── collect_legitimate_urls.py
├── collect_legitimate_urls_v2.py
├── collect_dynamic_urls.py
├── collect_phishing_urls.py
├── validate_legitimate_urls.py
├── validate_all_datasets.py
├── build_dataset.py
├── split_dataset.py
├── train.py
├── train_v2.py
├── train_v3.py
├── evaluate_v2.py
├── evaluate_v3.py
├── independent_evaluation.py
├── test_features_v2.py
├── models/
│   └── F_normalized.joblib
├── data/
│   ├── allowlist.txt
│   └── sample_batch.csv
├── results_v3/
│   ├── final_evaluation.json
│   ├── model_comparison.csv
│   └── charts/
├── results_independent/
│   └── evaluation_summary.json
├── .streamlit/
│   └── config.toml
├── requirements.txt
├── .gitignore
└── README.md
```

Generated datasets, feature caches and intermediate model artifacts are excluded from new Git commits where applicable.

Legacy project files are retained for historical comparison.

## 12. Installation and Execution

Clone the repository:

```bash
git clone https://github.com/harinisaravanan10/phishing-url-detector.git
cd phishing-url-detector
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the application:

```bash
streamlit run app.py
```

The application can run using the included trained model without retraining.

### Optional Threat Intelligence

Configure the GOOGLE_SAFE_BROWSING_API_KEY environment variable or provide a local OpenPhish feed at data/openphish_feed.txt.

Enable external threat checking through the application settings when required.

Never commit API keys or other secrets to GitHub.

## 13. Experimental Reproduction

Run the dataset preparation scripts:

```bash
python stage1_data.py
python dataset_audit.py
python collect_legitimate_urls.py
python validate_legitimate_urls.py
python collect_legitimate_urls_v2.py
python collect_dynamic_urls.py
python collect_phishing_urls.py
python validate_all_datasets.py
python build_dataset.py
python split_dataset.py
```

Run feature testing and model experiments:

```bash
python test_features_v2.py
python train_v2.py
python evaluate_v2.py
python train_v3.py
python evaluate_v3.py
```

Run the independent evaluation after generating its required development evaluation files:

```bash
python independent_evaluation.py
```

Exact reproduction requires the original collected dataset snapshots and compatible software versions. Live sitemaps and phishing feeds may change over time.

## 14. Limitations

- URL-text analysis cannot establish whether a webpage is genuinely safe.
- Webpage content, visual appearance, domain age and SSL certificate validity are not analyzed.
- Dataset bias has been reduced in some practical examples but has not been eliminated.
- Compromised legitimate websites may evade URL-based detection.
- Model scores are not calibrated probabilities.
- The independent legitimate evaluation sample is small.
- Fresh independent phishing evaluation remains pending.
- Constructed legitimate URLs may not correspond to active pages.
- Domain-aware splitting does not eliminate all possible campaign or URL-template similarity.
- Feature-based explanations may use global feature importance rather than exact local SHAP values.
- Threat intelligence depends on the availability and freshness of external sources.

## 15. Future Enhancements

- Larger and more diverse independent evaluation datasets
- Continuous monitoring of evolving phishing patterns
- Probability calibration
- Browser extension integration
- QR code URL extraction and analysis
- Additional domain reputation indicators
- Improved multilingual and internationalized domain detection

These enhancements are proposed future work and are not claimed as implemented features.

## 16. References and Resources

- UCI PhiUSIIL Phishing URL Dataset:
  https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset

- OpenPhish:
  https://openphish.com/

- XGBoost Documentation:
  https://xgboost.readthedocs.io/

- Scikit-learn Documentation:
  https://scikit-learn.org/

- Streamlit Documentation:
  https://docs.streamlit.io/

- Public Suffix List:
  https://publicsuffix.org/

## 17. Conclusion

This project demonstrates a layered, URL-based phishing detection approach using machine learning, registered-domain checking and optional threat intelligence.

The experiments highlight the importance of evaluating dataset bias and practical generalization instead of relying solely on benchmark accuracy.

The system is intended to support phishing awareness and academic research rather th
an replace professional cybersecurity solutions.
