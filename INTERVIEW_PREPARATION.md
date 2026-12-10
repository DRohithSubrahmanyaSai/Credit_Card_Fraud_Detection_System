# Credit Card Fraud Detection — Interview Preparation Guide

This guide is based on the code and artifacts currently in this repository. It is designed to help you explain the project clearly, answer follow-up questions, and discuss its limitations honestly.

> **Important:** This is a portfolio/demo system, not a validated banking fraud service. The current workspace does not contain the Kaggle CSV or trained model files, so the Flask prediction demo will not be ready to score transactions until you provide the dataset and run the training pipeline.

## 1. The project in one minute

### A concise interview introduction

> “I built a credit-card fraud detection project with a Python training pipeline and a Flask web demo. The training code loads the Kaggle-style dataset, explores it, standardizes `Time` and `Amount`, makes a stratified train/test split, applies SMOTE to the training partition, and compares Logistic Regression, Random Forest, XGBoost, LightGBM, and CatBoost. It saves models and reports evaluation plots. A separate Flask endpoint loads the Random Forest and XGBoost models, scales an incoming transaction, gets fraud probabilities, and returns a fraud verdict and a risk band. The browser UI provides transaction presets and exposes the PCA features for experimentation. A key limitation I identified is that preprocessing is fitted before the split and cross-validation is run after SMOTE; I would correct those before treating the scores as reliable generalization results.”

### The problem being solved

Card fraud is a **binary classification** problem:

- `Class = 0`: legitimate transaction
- `Class = 1`: fraudulent transaction

The challenge is not merely to maximize accuracy. Fraud is rare, and the costs of the two error types differ:

- **False negative (FN):** fraud is predicted legitimate; the fraud may be paid.
- **False positive (FP):** legitimate is predicted fraud; a valid purchase may be declined or delayed.

The decision threshold should therefore reflect operational costs, investigation capacity, and customer impact—not just a default model threshold.

## 2. What is actually in the repository

| Area | What the code does |
|---|---|
| Data loading | Reads a CSV with pandas; expects the target column `Class`. |
| EDA | Prints class counts, missing/duplicate counts, amount summaries, and saves plots. |
| Preprocessing | Uses `StandardScaler` for `Time` and `Amount`; stratifies the train/test split; offers SMOTE and other samplers. |
| Training | Trains five classifiers, performs ROC-AUC cross-validation, evaluates on a held-out split, and serializes models with Joblib. |
| Flask service | Provides `/`, `/health`, `/model_status`, and `POST /predict`. |
| Browser interface | Presents amount/time plus context fields and PCA sliders; sends amount, time, and `V1`–`V28` to the prediction API. |

Important files:

- `main.py` — orchestrates EDA, preprocessing, training, evaluation, and saving.
- `src/data_loader.py` — CSV loading and separating features from target.
- `src/preprocessing.py` — scaling, splitting, and resampling.
- `src/model.py` — estimator definitions, cross-validation, model comparison, and serialization.
- `src/evaluate.py` — classification metrics and plots.
- `src/eda.py` — data summaries and EDA plots.
- `app.py` — Flask routes, input handling, inference, and risk labels.
- `static/js/app.js` and `templates/index.html` — browser interaction and UI.

## 3. End-to-end flow: explain it like a system

### Training flow

1. `main.py` looks for `data/creditcard.csv`. If it is absent, it exits and asks for the Kaggle dataset.
2. The CSV is loaded. The target is expected to be `Class`; the other columns are model features.
3. EDA summarizes the dataset and saves class, amount, time, correlation, and feature-distribution plots.
4. `scale_features` fits separate standard scalers to `Amount` and `Time`, transforms those columns, and saves both scaler objects in `outputs/models/scalers.pkl`.
5. `get_features_and_target` separates `X` and `y`.
6. `split_data` creates a stratified 80/20 train/test split using `random_state=42`.
7. SMOTE is applied to the training split only in the main pipeline.
8. Five classifiers are trained on the resampled training data.
9. Each model is evaluated on the original held-out test split, and evaluation plots are saved.
10. Models are serialized in `outputs/models/`; `best_model.pkl` is selected by the cross-validation ROC-AUC recorded in the comparison results.

### Prediction flow

1. Flask loads the Random Forest, XGBoost, and scalers from `outputs/models/` at startup.
2. The browser sends JSON to `POST /predict`, with `amount`, `time`, and `v1` through `v28`.
3. Flask checks that amount and time can be converted to numbers and are non-negative.
4. It scales amount and time with the saved scalers, builds a 30-feature row in this order:
   `Time, V1, V2, ..., V28, Amount`.
5. Each available model returns a fraud probability. The API labels each model fraud at probability `>= 0.35`.
6. The API averages the available model probabilities. Its final verdict is `FRAUD` when this average is `>= 35%`.
7. The average is also mapped to a display risk band: `LOW` below 40%, `MEDIUM` from 40% to below 70%, `HIGH` from 70% to below 90%, and `CRITICAL` at 90% or above.

### Example request

```json
{
  "amount": 250.0,
  "time": 3600,
  "v1": 0.5,
  "v2": 0.1,
  "v3": 0.8,
  "v4": 0.3,
  "v5": 0.2,
  "v6": 0.1,
  "v7": 0.0,
  "v8": 0.2,
  "v9": 0.1,
  "v10": -0.1,
  "v11": 0.3,
  "v12": 0.5,
  "v13": 0.0,
  "v14": 0.1,
  "v15": 0.0,
  "v16": 0.0,
  "v17": 0.05,
  "v18": 0.0,
  "v19": 0.0,
  "v20": 0.0,
  "v21": 0.0,
  "v22": 0.0,
  "v23": 0.0,
  "v24": 0.0,
  "v25": 0.0,
  "v26": 0.0,
  "v27": 0.0,
  "v28": 0.0
}
```

Example shape of a successful response (probabilities are illustrative, not a measured result):

```json
{
  "success": true,
  "final_verdict": "FRAUD",
  "risk_level": "HIGH",
  "confidence": 74.0,
  "amount": 250.0,
  "time": 3600.0,
  "models": {
    "random_forest": {
      "prediction": 1,
      "fraud_probability": 80.0,
      "verdict": "FRAUD"
    },
    "xgboost": {
      "prediction": 1,
      "fraud_probability": 68.0,
      "verdict": "FRAUD"
    }
  }
}
```

In this example, the model probabilities average to 74%. The API returns a fraud verdict because 74% is at least 35%, and a `HIGH` risk band because it is at least 70% but below 90%. Note that the API calls this average `confidence`; more precisely, it is an **average predicted fraud probability**, not a calibrated guarantee of correctness.

## 4. Dataset and features

The project expects the commonly used Kaggle credit-card fraud dataset schema:

- `Time`: elapsed seconds from the first transaction in the dataset.
- `Amount`: transaction amount in the dataset's currency.
- `V1`–`V28`: PCA-transformed numeric features. Their original real-world meanings are not available in the released data.
- `Class`: binary label.

Do not claim that the model directly learns merchant, country, device, OTP, VPN, or payment method. The web page displays such context fields, but the request built in `app.js` sends only `amount`, `time`, and PCA values `v1`–`v28`. Those context values are used by the browser to create a rule-based explanation, not by the trained model.

The UI labels the amount in rupees, while the model's amount scaler is fitted from the CSV's `Amount` values. The project does not implement a currency conversion layer. A faithful explanation is: “The interface currently demonstrates the workflow; its displayed currency and the dataset's currency need to be aligned before real use.”

## 5. Imbalanced learning, clearly explained

### Why accuracy is misleading

If 99.8% of transactions are legitimate, a classifier that predicts “legitimate” for every row can achieve very high accuracy while catching **zero** fraud. Accuracy alone hides the minority-class failure.

For example, if a test set has 10,000 transactions with 20 fraud cases:

- Predict all legitimate: accuracy = 9,980 / 10,000 = 99.8%.
- Fraud recall = 0 / 20 = 0%.
- The model is operationally useless for fraud detection despite its high accuracy.

### SMOTE intuition

SMOTE (Synthetic Minority Over-sampling Technique) creates synthetic minority-class training samples by interpolating between a minority example and its nearby minority neighbors. It is not simply copying every fraud row.

The project configures `SMOTE(random_state=42, k_neighbors=5)` and applies it after the train/test split. This is preferable to oversampling the entire dataset before the split because the untouched test set should retain the original class distribution.

**Important limitation here:** the code resamples the training set and then passes that resampled set into cross-validation. Synthetic examples can be related to one another across CV folds, making those CV scores optimistic. A stronger design uses an imbalanced-learn `Pipeline` so the sampler is fit separately inside each training fold.

### Other imbalance options

- **Class weights:** penalize mistakes on fraud more heavily; available in the project's Logistic Regression and Random Forest configurations.
- **Random undersampling:** removes some majority examples; the project defines a helper, but `main.py` does not use it.
- **SMOTE + Tomek links:** synthesizes minority examples and removes some borderline pairs; also defined but not used by the main pipeline.
- **Threshold adjustment:** changes the alert rate after training without changing the model itself.

Avoid saying “SMOTE solves imbalance.” It changes the training distribution; it does not create new independent fraud evidence or guarantee good performance on future data.

## 6. Metrics: interview-ready definitions

Let fraud be the positive class:

| | Predicted legitimate | Predicted fraud |
|---|---:|---:|
| Actually legitimate | TN | FP |
| Actually fraud | FN | TP |

- **Precision** = `TP / (TP + FP)`: among transactions flagged fraud, how many were actually fraud?
- **Recall (sensitivity)** = `TP / (TP + FN)`: among all fraud cases, how many did the model catch?
- **F1** = harmonic mean of precision and recall: `2 * precision * recall / (precision + recall)`.
- **ROC-AUC**: how well scores rank a randomly selected fraud above a randomly selected legitimate transaction across thresholds. It is not accuracy and does not select the operating threshold.
- **Average Precision (AP)**: summarizes the precision-recall curve and is often more informative for rare positive classes. Compare it with the positive-class prevalence baseline.
- **Specificity** = `TN / (TN + FP)`: share of legitimate transactions correctly left unflagged.
- **False-positive rate** = `FP / (FP + TN)`; even a seemingly small rate can create many reviews at high transaction volume.

### A concrete operational example

Suppose a detector finds 80 of 100 fraud transactions, and flags 200 transactions in total:

- TP = 80, FN = 20, FP = 120.
- Recall = 80 / 100 = 80%.
- Precision = 80 / 200 = 40%.

The model catches most fraud, but 120 legitimate transactions are also flagged. A bank might accept that if fraud loss is costly and alerts are cheaply reviewed—or choose a higher threshold if customer friction and review capacity dominate.

### Threshold trade-off

For a predicted probability `p`, classifying as fraud when `p >= threshold`:

- Lower threshold: typically higher recall, more false positives, lower precision.
- Higher threshold: typically fewer false positives, but more missed fraud and lower recall.

The evaluation code plots precision/recall/F1 over thresholds from 0.01 to 0.99 and marks the threshold with maximum F1. However, the Flask inference code uses a fixed threshold of 0.35; it does not load a model-specific threshold from that plot. Before production, the threshold should be selected on validation data using an explicit cost/volume target and then versioned with the model.

## 7. How to discuss the existing results accurately

The checked-in `outputs/reports/model_comparison.csv` contains these ROC-AUC values:

| Model | Reported ROC-AUC |
|---|---:|
| Random Forest | 0.99994 |
| LightGBM | 0.99981 |
| XGBoost | 0.99967 |
| CatBoost | 0.99955 |
| Logistic Regression | 0.99155 |

The CSV records the value returned by `cross_validate_model`, which is ROC-AUC from cross-validation on the **SMOTE-resampled training data**. It is not the held-out test ROC-AUC and does not prove production-level performance. `evaluate_model` calculates test-set metrics, but the main script does not add those returned values to the CSV.

Good phrasing:

> “The saved comparison report ranks Random Forest highest at about 0.99994 ROC-AUC, but that score is from CV after SMOTE was applied before fold creation. I would treat it as preliminary, not as a reliable generalization estimate. I would move resampling inside each fold and report held-out PR-AUC, precision, recall, false-positive rate, and threshold-specific results.”

Do not quote these results as validated live-system results. The dataset and model binaries are not present in the current workspace to reproduce a full training or inference run.

## 8. Model choices: concise explanations

### Logistic Regression

A linear classifier that estimates a probability using a weighted combination of input features and a logistic link. It is a useful baseline because it is relatively simple and fast. It may miss nonlinear patterns unless features or interactions represent them.

### Random Forest

An ensemble of decision trees trained on bootstrap samples and feature subsets. It can model nonlinear relationships and interactions, with less variance than a single tree. In this project it uses 100 trees, `max_depth=12`, `class_weight="balanced"`, and a fixed random seed.

### XGBoost

Gradient-boosted trees built sequentially, where later trees focus on reducing the remaining loss. The project configures 100 estimators, depth 6, learning rate 0.05, row/column subsampling, and regularization. The `scale_pos_weight` parameter is computed from the labels passed to the function; because those labels are already SMOTE-balanced in the current pipeline, this ratio is approximately 1 and provides little extra imbalance weighting.

### LightGBM and CatBoost

Both are gradient-boosted tree implementations with different training strategies and engineering trade-offs. They are included in the training pipeline, but they are **not** loaded by the Flask demo, which uses only Random Forest and XGBoost.

### Why not choose only by ROC-AUC?

The best ranking model is not automatically the best operational model. I would compare model quality at the intended alert capacity or cost point, check calibration, review latency and inference cost, and monitor stability over time.

## 9. API and UI: what to say

### Endpoint summary

- `GET /`: renders the dashboard.
- `GET /health`: returns a running status and booleans indicating whether both models and scalers loaded.
- `GET /model_status`: reports loaded state for each model/scaler.
- `POST /predict`: validates amount/time, scales them, predicts, averages available model probabilities, and returns JSON.

### Example input checks already present

- Amount and time must parse as numbers.
- Negative amount or time is rejected with HTTP 400.
- Missing models or scalers produce an error response.

### Explainability: be precise

The current “AI Explanation” is **rule-based presentation logic**, not a feature attribution method such as SHAP. `renderDecisionExplanation` uses UI fields such as amount, international status, VPN, device, and OTP to create text. These fields are not included in the model input payload. The wording therefore should not be presented as a verified reason the model made its prediction.

The project can accurately be described as having a demo explanation layer. A more trustworthy explanation would explain the model itself (for example, SHAP for individual predictions), clearly distinguish correlation from causation, and avoid asserting a UI context contributed to the score when it did not.

## 10. High-value interview questions and sample answers

### “Walk me through the project.”

> “The project has two parts. The offline part trains and evaluates five classifiers from a labeled transaction CSV. It standardizes the `Time` and `Amount` columns, uses a stratified holdout split, applies SMOTE to training data, evaluates classifiers, and saves models and plots. The online demo is a Flask service that loads Random Forest and XGBoost, scales incoming amount/time values, combines the two probabilities, and returns a verdict and risk band. The web UI lets a user try presets or adjust the PCA features.”

### “Why is this an imbalanced classification problem?”

> “Fraud is a small minority of transactions. A model can get high accuracy by predicting the majority class and still miss every fraud case. I therefore focus on the confusion matrix, precision, recall, PR-AUC/AP, and the business trade-off between missed fraud and false alarms.”

### “Why did you use SMOTE?”

> “It generates synthetic minority-class examples from nearby minority examples, which can help a classifier learn the rare class. I apply it only after the train/test split so the test data stays untouched. I also found an important CV issue: the current code cross-validates after resampling. I would use an imbalanced-learn pipeline to apply SMOTE independently within each fold.”

### “Why scale only `Time` and `Amount`?”

> “Those are the original numeric columns with different scales. The V1–V28 columns are already PCA-transformed numeric components in the source dataset. Logistic Regression is sensitive to feature scale; tree models are generally less so. A more rigorous workflow would fit preprocessing only on training folds and persist the exact preprocessing pipeline with the estimator.”

### “What is the purpose of stratified splitting?”

> “It keeps approximately the same fraud proportion in train and test. With a rare positive class, an unstratified split could leave too few fraud examples in one partition and make evaluation unstable.”

### “How do you choose the classification threshold?”

> “The score is a probability-like model output; the threshold converts it into an action. Lowering it catches more fraud but increases false alerts. I would select a threshold on validation data according to fraud-loss cost, legitimate-customer friction, and the team's investigation capacity. The current service uses 0.35 and the evaluation plot finds a max-F1 threshold, but they are not wired together.”

### “Why can ROC-AUC be misleading here?”

> “ROC-AUC measures ranking across thresholds, but on a highly imbalanced dataset a low false-positive rate can still correspond to a large number of false alerts. I would also examine PR-AUC/AP, precision and recall at the chosen threshold, and the raw confusion matrix.”

### “Does the UI use merchant or device data to make predictions?”

> “No. The UI displays those fields, but the JavaScript request contains amount, time, and the 28 PCA components. The context values are used by the display explanation logic, not sent to the estimator. Supporting those as predictive signals requires training on matching labeled fields and changing the model input contract.”

### “Is the explanation SHAP?”

> “No. It is currently a rule-based explanation assembled from UI fields and the final fraud/legitimate result. It is not an attribution of the model output. I would use a model-specific explanation method and make sure the reasons correspond to actual model inputs.”

### “What would you improve first?”

> “First, prevent leakage: split before fitting scalers, and put scaling/resampling/model fitting in an imbalanced-learn pipeline used inside cross-validation. Second, separate model selection from final test evaluation and log test-set metrics, especially AP, recall, precision, and false-positive count. Third, tune and calibrate a threshold on validation data. Then I would align the API/UI feature contract and currency, add robust input/schema checks, and productionize with model versioning, monitoring, authentication, and non-debug deployment.”

### “What happens if the two models disagree?”

> “Each model is thresholded individually for its returned prediction. The final verdict is based on the average of their probabilities, not a voting rule. The current backend does not explicitly report a disagreement warning, despite the broader project description suggesting that behavior. I would make disagreement visible in the API response and define how it should affect review routing.”

### “Is the current project production-ready?”

> “No. It is a functional portfolio/demo design, but it needs validation and operational controls before real financial use. For example, Flask is configured with `debug=True`; the prediction API lacks a complete schema and finite-number validation; model loading errors are caught and printed; the threshold and probability averaging are not calibrated; and the feature/currency contract needs alignment. The training evaluation also needs leakage-safe CV and a proper final test report.”

## 11. The most important technical caveats to own

These are strong interview discussion points. Mention them as limitations you identified and know how to fix—not as proof the project is useless.

1. **Scaler leakage:** `scale_features(df)` fits the Amount and Time scalers before the train/test split. The test distribution therefore influences preprocessing. Split first and fit scalers only on training data, preferably in a pipeline.
2. **Cross-validation leakage from SMOTE:** `main.py` resamples the whole training partition and then runs CV over the resampled rows. Apply SMOTE separately within each CV training fold using `imblearn.pipeline.Pipeline`.
3. **Score provenance:** the report CSV contains cross-validation ROC-AUC from the resampled data, not the held-out metrics. Store the untouched test metrics separately and do not use that final test set repeatedly for tuning.
4. **Threshold mismatch:** the evaluation plots find a threshold maximizing F1, but `/predict` uses hard-coded 0.35. Persist a selected, validated threshold with model metadata.
5. **Probability averaging:** averaging two models is a simple ensemble, not automatically calibrated. Validate the ensemble and calibrate probabilities if downstream decisions interpret them as risk.
6. **Misleading “confidence” label:** the API/UI displays the mean fraud probability as confidence. A 74% output does not imply the prediction will be correct 74% of the time unless probabilities are calibrated and validated.
7. **Context fields and explanations:** merchant/device/country/OTP/VPN fields do not enter the model. The UI explanation is heuristic and not model attribution.
8. **Currency and semantics:** the UI says rupees; the training data's amount values are used directly. Align currency, amount range, time definition, and feature units at the API boundary.
9. **Input validation:** the API should reject absent/malformed JSON, non-finite numbers (NaN/infinity), and malformed PCA values with clear 4xx errors. It currently defaults absent PCA features to 0 and catches broad exceptions as HTTP 500.
10. **Training/app dependencies:** `src/model.py` imports LightGBM and CatBoost, but neither appears in `requirements.txt`. A clean installation may fail when importing the training module unless those dependencies are installed separately or optionalized.
11. **Inactive dataset validation:** `validate_dataset` checks required columns and missing values, but `main.py` does not call it. It should also check the target, types, allowed labels, duplicates, and feature schema before training.
12. **Deployment controls:** the Flask entry point enables debug mode. Disable debug mode in deployment; run behind a production WSGI server, add authentication/authorization and rate limiting as appropriate, and avoid logging sensitive transaction information.
13. **Missing local runtime artifacts:** `data/` contains only a placeholder in this workspace, and no trained model binaries are present. Run training with the dataset before demonstrating `/predict`.

### A safer training design in pseudocode

This demonstrates the *approach*, not code already implemented in the project:

```python
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import cross_val_score, StratifiedKFold

preprocess = ColumnTransformer(
    transformers=[
        ("scale_amount_time", StandardScaler(), ["Amount", "Time"]),
    ],
    remainder="passthrough",
)

pipeline = Pipeline([
    ("preprocess", preprocess),
    ("smote", SMOTE(random_state=42, k_neighbors=5)),
    ("model", classifier),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(
    pipeline, X_train, y_train, cv=cv, scoring="average_precision"
)
```

For the exact project, separate scalers for Amount and Time can be used in the column transformer. The key principle is that each fold fits preprocessing and SMOTE using only that fold's training data.

## 12. How to run and demonstrate it

From the `Credit_Card_Fraud_Detection_System` directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Place the dataset at:

```text
data/creditcard.csv
```

Before running the training pipeline, note that `requirements.txt` does not list `lightgbm` or `catboost`, although `src/model.py` imports them. Install those packages in your environment or fix the dependency manifest before expecting `main.py` to import successfully.

Train and start the web application:

```powershell
python main.py
python app.py
```

Open `http://127.0.0.1:5000`. The training pipeline saves model and scaler files under `outputs/models/`; the web application expects the Random Forest, XGBoost, and `scalers.pkl` files there.

Suggested live demo:

1. Open `/health` and confirm the model/scaler booleans are true.
2. Load one of the presets in the UI.
3. Expand the PCA configuration to show what V1–V28 mean in the model's input contract (the values are not human-interpretable individually).
4. Submit the prediction and show both individual model outputs and the aggregate.
5. Explain that preset context fields demonstrate a UI concept; they are not currently model features.
6. Discuss threshold selection and the evaluation caveats before presenting metrics.

## 13. Suggested project pitch (30 seconds)

> “This project demonstrates an imbalanced binary-classification workflow for credit-card fraud. I implemented data exploration, preprocessing, SMOTE-based training, comparison of linear and tree-ensemble models, evaluation plots, and a Flask scoring demo with a small browser dashboard. The most important engineering learning was that rare-event metrics and leakage-safe validation matter more than impressive accuracy. I identified that the current preprocessing and SMOTE placement can inflate validation results, and my next step would be to move the full preprocessing/sampling pipeline inside CV and select a business-cost-aware threshold.”

## 14. Final interview checklist

- [ ] Explain the user problem and why class imbalance makes accuracy inadequate.
- [ ] Describe the actual input features and target label.
- [ ] Trace one example from CSV through training to a Flask response.
- [ ] Define TP, FP, TN, FN, precision, recall, F1, ROC-AUC, and AP.
- [ ] Explain why SMOTE belongs only in training folds.
- [ ] Be clear that the saved ROC-AUC report is CV on already-resampled training data.
- [ ] State the live API uses Random Forest and XGBoost, not all five trained models.
- [ ] State the UI's context fields are not sent to the estimator.
- [ ] Do not call the rule-based explanation SHAP or true model explainability.
- [ ] Explain why a fixed threshold must be selected for business costs and review capacity.
- [ ] Be transparent that the dataset/model binaries are absent from the current workspace.
- [ ] Finish with a concrete improvement plan: leakage-safe pipeline, holdout evaluation, threshold/calibration, schema/currency alignment, and safe deployment.

