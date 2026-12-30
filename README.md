# Credit Card Fraud Detection (Cost-Sensitive Thresholding)

End-to-end fraud detection pipeline built on the Kaggle ULB Credit Card Fraud dataset (284,807 European card transactions, 492 frauds / 0.172%).

## Key Approach
- **Deduplication & Stratified Split:** Removed duplicate rows and used a 60 / 20 / 20 stratified split (Train / Validation / Test).
- **Imbalance Handling:** Trained a `StandardScaler` + `LogisticRegression(class_weight="balanced")` pipeline and benchmarked against `XGBoost`.
- **Business-Cost Thresholding:** Tuned the decision threshold on the validation set to minimize total EUR loss rather than using a default `0.5` cutoff:
  $$\text{Total Cost} = \sum(\text{Missed Fraud Amount}) + (\text{False Alarms} \times 10\text{ EUR})$$

## Baseline Results (Test Set — Evaluated Once)
- **Threshold:** `0.9999`
- **Precision:** `0.779`
- **Recall:** `0.779`
- **PR-AUC:** `0.733`
- **Confusion Matrix `[[TN FP] [FN TP]]`:** `[[56630, 21], [21, 74]]`
- **Business Impact:** Reduced fraud losses from **12,973.06 EUR** to **3,196.86 EUR** (**9,776.20 EUR** saved).

![Validation Cost and Test PR Curve](cost_and_pr_curve.png)

## How to Run
1. Download `creditcard.csv` from [Kaggle (`mlg-ulb/creditcardfraud`)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
2. Install dependencies: `pip install -r requirements.txt`
3. Open and run `fraud_detection_project.ipynb` in Google Colab or Jupyter.
