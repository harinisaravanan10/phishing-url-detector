# Phishing URL Detector (College Project Prototype)

> **Disclaimer:** This prototype analyzes **URL text only** — it never opens, fetches, or visits any URL. Machine learning predictions **can be wrong** and do **not** achieve 100% real-world accuracy. **This tool is for educational and research demonstration only and is not security advice.**

---

## 1. Simple Explanation (How It Works)

When you paste a URL into this app, it runs through **three safety layers** without ever contacting the website:

1. **Layer 1 — Trusted Domain Allowlist (`data/allowlist.txt`):**
   Checks whether the URL's **registered domain** (for example, `paypal.com` in `https://www.paypal.com/us/home`) is on a list of 76 well-known domains. It **never** uses substring matching, so `http://paypal.com.account-verify-alert.xyz/login` (registered domain: `account-verify-alert.xyz`) and `https://accounts.google.com@evil-login-portal.xyz/signin` (registered domain: `evil-login-portal.xyz`) are **not** allowed.
2. **Layer 2 — Optional Threat Feed (`layers.py`):**
   Optionally checks a local OpenPhish file (`data/openphish_feed.txt`) and/or the Google Safe Browsing API (`GOOGLE_SAFE_BROWSING_API_KEY` environment variable). If neither is configured, Layer 2 skips gracefully and displays **Disabled**.
3. **Layer 3 — Machine Learning Model (`models/best_model.joblib`):**
   Extracts **35 text-only features** from the URL (`features.py`) — lengths, counts of dots/hyphens/slashes/digits/special symbols, `@`, `?`, `&`, Shannon entropy, HTTPS usage, IP-address host, URL shorteners, abused TLDs, suspicious keywords (`login`, `verify`, `secure`, `account`, `update`, `bank`, `confirm`, `password`), and brand impersonation outside the registered domain — and predicts `P(Phishing)` using a tuned **XGBoost** classifier.
   - Below `0.35` → **Legitimate**
   - `0.35` to `0.65` → **Uncertain** (configurable in the sidebar)
   - Above `0.65` → **Phishing**

---

## 2. Project Files

- `stage1_data.py` — Downloads UCI PhiUSIIL (`id=967`), verifies labels, removes 425 duplicate URLs, saves `data/phiusiil_clean.csv`.
- `features.py` — Shared 35-feature text-only extractor (used by both training and the web app).
- `test_features.py` — 9 unit tests for `features.py`.
- `train.py` — 80/20 stratified split, 5-fold CV on train, 20-trial `RandomizedSearchCV` for XGBoost, saves `models/best_model.joblib`, `results.txt`, and PNG charts in `charts/`.
- `stage4_honest_test.py` — Evaluates the raw ML model on 24 hand-picked URLs outside the dataset.
- `layers.py` & `stage5_test_layers.py` — 3-layer reliability pipeline and 4 unit tests.
- `data/allowlist.txt` — Registered domains allowlist (76 domains).
- `data/sample_batch.csv` — Sample CSV for testing the Batch upload tab.
- `app.py` — Streamlit web interface.

---

## 3. How to Run (Windows PowerShell)

Open **Windows PowerShell** and move into the project folder:

```powershell
cd C:\Users\admin\.gemini\antigravity\scratch\phishing-url-detector
```

### Option A: Launch the already-trained web app
```powershell
pip install -r requirements.txt
streamlit run app.py
```

### Option B: Reproduce everything from scratch
```powershell
python stage1_data.py
python -m unittest test_features.py -v
python train.py
python stage4_honest_test.py
python stage5_test_layers.py
streamlit run app.py
```

*(Optional Layer 2 setup: set `$env:GOOGLE_SAFE_BROWSING_API_KEY="YOUR_KEY"` in PowerShell before `streamlit run app.py`, or place an OpenPhish URL list at `data\openphish_feed.txt`.)*

---

## 4. Results Summary

### Dataset (PhiUSIIL Phishing URL, UCI ID 967)
- Raw rows: **235,795** → Duplicates removed: **425** → Unique URLs: **235,370**
- Verified label mapping: Raw `0` = **Phishing** (`100,520`, 42.71%), Raw `1` = **Legitimate** (`134,850`, 57.29%)
- Stratified 80/20 split (`random_state=42`): **188,296** train / **47,074** held-out test

### 5-Fold Cross-Validation (Training Set Only)
| Model | Accuracy | Precision | Recall | F1 (Mean ± Std) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (scaled) | 0.9934 | 0.9989 | 0.9857 | 0.9922 ± 0.0006 | 0.9973 |
| Random Forest | 0.9961 | 0.9991 | 0.9917 | 0.9954 ± 0.0003 | 0.9984 |
| XGBoost (Default) | 0.9964 | 0.9990 | 0.9924 | 0.9957 ± 0.0003 | 0.9985 |
| **XGBoost (Tuned)** | **0.9964** | **0.9990** | **0.9926** | **0.9958 ± 0.0002** | **0.9984** |

### Held-Out Test Set (47,074 URLs)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Test Pred Time | ms / 1k URLs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (scaled) | 0.9940 | 0.9990 | 0.9869 | 0.9929 | 0.9977 | 0.0361 s | 0.77 ms |
| Random Forest | 0.9964 | 0.9992 | 0.9922 | 0.9957 | 0.9987 | 0.2947 s | 6.26 ms |
| XGBoost (Default) | 0.9967 | 0.9992 | 0.9930 | 0.9961 | 0.9986 | 0.0893 s | 1.90 ms |
| **XGBoost (Tuned)** | **0.9968** | **0.9991** | **0.9934** | **0.9962** | **0.9985** | **0.1207 s** | **2.56 ms** |

Best tuned XGBoost confusion matrix on test (`[[TN, FP], [FN, TP]]`): `TN = 26,952 | FP = 18 | FN = 133 | TP = 19,971`.

### Honest Out-of-Sample Stress Test (24 Hand-Picked URLs, 0 Overlap with Dataset)
- **Raw ML Model alone (`stage4_honest_test.py`):** **12/24 (50.0%)** — caught `12/12` phishing lookalikes (`FN = 0`), but flagged all `12/12` legitimate deep URLs (`FP = 12`, e.g. `https://en.wikipedia.org/wiki/Phishing`).
- **Why:** In PhiUSIIL, almost all legitimate samples are bare homepages (`path_length = 0`, `slash_count = 2`), so the model heavily relied on `slash_count` (0.369), `is_https` (0.290), and `path_length` (0.288).
- **Full 3-Layer Pipeline (`stage5_test_layers.py`):** **24/24** on those same 24 test URLs because Layer 1 rescued the 12 popular domains while Layer 3 still caught all 12 lookalikes.

---

## 5. Limitations (Important!)

1. **Dataset bias (bare homepages vs. deep paths):** Legitimate sites *not* on `data/allowlist.txt` that have long paths or query parameters (for example, a small local blog or university subpage) can still trigger False Positives in Layer 3.
2. **Text-only analysis:** The detector never inspects webpage HTML, SSL certificates, domain registration age (WHOIS), or visual page content. Compromised legitimate sites or phishing hosted on allowlisted domains cannot be distinguished by URL text alone.
3. **Evolving attacks:** Attackers constantly change tactics; no static ML model can guarantee 100% accuracy in the real world.
4. **Explanations:** When `shap` is not installed, reasons are generated from global XGBoost feature importances paired with each URL's feature values rather than exact per-sample Shapley values.

---

## 6. 5-Minute Live Demo Script (What to Paste & Say)

1. **0:00–1:00 — Introduce the Problem & Safety Design:**
   - Point to the yellow disclaimer banner.
   - *Say:* "This is a URL-text-only phishing detector. It never visits or fetches suspicious links, and it combines three layers: a strict registered-domain allowlist, an optional threat feed, and a tuned XGBoost model."
2. **1:00–2:00 — Demo Legitimate URL (Layer 1) vs. Spoofed Lookalike (Layer 3):**
   - Click **Try Legitimate URL** (`https://www.paypal.com/us/home`) → click **Check URL**.
   - *Say:* "It turns Green as Legitimate because Layer 1 matched the exact registered domain `paypal.com`."
   - Next, click **Try Phishing Lookalike** (`http://paypal.com.account-verify-alert.xyz/login`) → click **Check URL**.
   - *Say:* "Notice `paypal.com` is in the URL, but Layer 1 does NOT fall for substring tricks because the registered domain is `account-verify-alert.xyz`. Layer 3 flags it Red as Phishing and lists the top 5 reasons."
3. **2:00–3:00 — Demo `@` Authority Trick & Uncertain Band:**
   - Paste `https://accounts.google.com@evil-login-portal.xyz/signin` → click **Check URL**.
   - *Say:* "Everything before `@` is a decoy; the true host is `evil-login-portal.xyz`, so our parser catches it."
   - Then click **Try Ambiguous URL** (or adjust the sidebar **Uncertain Verdict Band** slider) to show the **Amber (Uncertain)** verdict and explain why surfacing uncertainty is safer than forcing a confident guess.
4. **3:00–4:00 — Batch CSV & Session History:**
   - Scroll down to show the **Session History** table logging every check.
   - Switch to **Batch CSV Check**, upload `data/sample_batch.csv`, click **Run Batch Prediction**, and show the downloadable predictions CSV.
5. **4:00–5:00 — Honest Research Findings (Tab 3: Training Results & Charts):**
   - Open **Training Results & Charts** to show the ROC curve, confusion matrix, and feature importance PNGs.
   - *Say:* "Although XGBoost got 99.68% on the UCI test split, our honest out-of-sample test showed 12/24 false positives on deep legitimate URLs because PhiUSIIL mostly contains bare homepages — which motivated our 3-layer architecture."
