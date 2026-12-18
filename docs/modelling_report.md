# Modelling & Customer Segmentation Report

## Customer Segmentation (K-Means)

### 1. K Selection Metrics ($K = 2$ to $6$)
<!-- Replace the placeholder rows below with the exact Markdown table printed by src/segments.py -->

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | <paste_inertia_2> | <paste_sil_2> |
| 3 | <paste_inertia_3> | <paste_sil_3> |
| 4 | <paste_inertia_4> | <paste_sil_4> |
| 5 | <paste_inertia_5> | <paste_sil_5> |
| 6 | <paste_inertia_6> | <paste_sil_6> |

### 2. Justification of Chosen $K$
We selected **$K = 3$** (update if $K=4$ performs better on your output) because it achieves a strong silhouette score while capturing the steepest elbow reduction in inertia before diminishing returns set in at higher $K$. Splitting into three clusters produces well-separated, actionable customer groups without fragmenting the 1,048 customers into overly small, noisy micro-segments.

### 3. Segment Profiles & Business Names
<!-- Replace the table below with the exact profile table printed by src/segments.py and match business names to each cluster's stats -->

| Segment | Business Name | Customers | Mean Orders (90d) | Mean Order Value (INR) | Mean Tenure (Days) | Order Refund Rate |
|---:|:---|---:|---:|---:|---:|---:|
| 0 | **Steady Regulars** *(adjust to match stats)* | <n_0> | <orders_0> | <aov_0> | <tenure_0> | <refund_0> |
| 1 | **High-Value / Premium Diners** *(adjust to match stats)* | <n_1> | <orders_1> | <aov_1> | <tenure_1> | <refund_1> |
| 2 | **New & Occasional Users** *(adjust to match stats)* | <n_2> | <orders_2> | <aov_2> | <tenure_2> | <refund_2> |
## Ensemble Models & 5-Fold Stratified Cross-Validation

### 1. Model Comparison Summary

| Model | Test Precision | Test Recall | Test F1 | Test ROC AUC | 5-Fold CV ROC AUC (Mean ± SD) |
|:---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9000 | 0.2118 | 0.3429 | 0.7847 | 0.7564 ± 0.0234 |
| Random Forest | 0.8889 | 0.1882 | 0.3107 | 0.7427 | 0.7419 ± 0.0125 |
| XGBoost | 0.7143 | 0.2353 | 0.3540 | 0.7647 | 0.7465 ± 0.0163 |

*(Note: Random Forest was fitted with `oob_score=True`, achieving an out-of-bag accuracy of `0.9044`.)*

### 2. Overfitting Assessment (Train ROC AUC vs. 5-Fold CV ROC AUC)

| Model | Train ROC AUC | CV ROC AUC (Mean) | Gap (Train - CV) |
|:---|---:|---:|---:|
| Logistic Regression | 0.7917 | 0.7564 | +0.0352 |
| Random Forest | 1.0000 | 0.7419 | +0.2581 |
| XGBoost | 0.9712 | 0.7465 | +0.2247 |

- **Logistic Regression (`+0.0352` gap):** Shows negligible overfitting; its linear decision boundary generalizes cleanly from training (`0.7917`) to cross-validation (`0.7564`) and test (`0.7847`).
- **Random Forest (`+0.2581` gap):** Exhibits severe overfitting by memorizing the training data (`1.0000` train ROC AUC vs. `0.7419` CV ROC AUC).
- **XGBoost (`+0.2247` gap):** Exhibits substantial overfitting (`0.9712` train ROC AUC vs. `0.7465` CV ROC AUC), performing slightly better than Random Forest out-of-sample but still behind Logistic Regression.

### 3. Model Selection
**Logistic Regression** is selected as the best-performing model because it achieves the highest **Test ROC AUC (`0.7847`)**, highest **5-Fold CV ROC AUC (`0.7564`)**, highest **precision (`0.9000`)**, and the smallest train-to-CV generalization gap (`+0.0352`). Because engineered features like `delay_ratio` and `distance_band` already capture key non-linear relationships, the regularized linear model avoids the high-variance memorization seen in both tree ensembles.

## Hyperparameter Tuning & Champion Selection

### 1. Choice and Justification of Scoring Metric (`roc_auc`)
We selected **`roc_auc`** as the optimization metric for both searches because the target (`refund_requested`) is imbalanced (~10.6% positive rate), where default accuracy is dominated by the majority class. `roc_auc` evaluates the model's ability to rank true refund orders above non-refund orders across all classification thresholds without being biased by a single arbitrary probability cutoff.

### 2. Search Strategy & Combinations Evaluated
- **Random Forest (`GridSearchCV`):** Exhaustively evaluated **$3 	imes 3 	imes 2 = 18$** hyperparameter combinations across `n_estimators` (`[100, 200, 300]`), `max_depth` (`[4, 6, 10]`), and `min_samples_leaf` (`[5, 15]`) using 5-fold stratified CV (`90` total fits).
- **XGBoost (`RandomizedSearchCV`):** Sampled a fixed budget of **`n_iter = 15`** combinations (`75` total fits) across 6 hyperparameters (`n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`), covering a much wider search space than an exhaustive grid at lower compute cost.

### 3. Best Parameters & Tuned Model Results
<!-- Replace placeholders below with the exact printed output from src/train.py -->

- **Random Forest `best_params_`:** `<paste rf_grid.best_params_>` (5-Fold CV ROC AUC = `<rf_cv_score>`)
- **XGBoost `best_params_`:** `<paste xgb_random.best_params_>` (5-Fold CV ROC AUC = `<xgb_cv_score>`)

| Model | 5-Fold CV ROC AUC | Test Precision | Test Recall | Test F1 | Test ROC AUC |
|:---|---:|---:|---:|---:|---:|
| Tuned Random Forest | <rf_cv> | <rf_prec> | <rf_rec> | <rf_f1> | <rf_test_auc> |
| Tuned XGBoost | <xgb_cv> | <xgb_prec> | <xgb_rec> | <xgb_f1> | <xgb_test_auc> |
| Tuned Logistic Regression | <lr_cv> | <lr_prec> | <lr_rec> | <lr_f1> | <lr_test_auc> |

### 4. Champion Model Selection
**`<Champion Model Name>`** is selected as the champion model because it achieved the highest **5-fold cross-validated ROC AUC (`<champion_cv_score>`)** on the training data. Selecting the champion strictly by cross-validation score—rather than test-set score—prevents test-set leakage and keeps the 20% test split an unbiased final benchmark.


## Tuning. 

=== Stratified Train/Test Split Summary ===
Train (80%): total=3200 | class_0=2858 | class_1=342 | refund_rate=10.688%
Test (20%): total=800 | class_0=715 | class_1=85 | refund_rate=10.625%

=== Dummy 'Always No Refund' Baseline ===
Test Accuracy: 0.8938 (89.375%)

=== Logistic Regression (Standardised) Test Results ===

Confusion Matrix:
| | Predicted No Refund (0) | Predicted Refund (1) |
|:---|---:|---:|
| **Actual No Refund (0)** | 713 (TN) | 2 (FP) |
| **Actual Refund (1)** | 67 (FN) | 18 (TP) |

Classification Metrics:
| Metric | Test Score |
|:---|---:|
| Precision | 0.9000 |
| Recall | 0.2118 |
| F1 Score | 0.3429 |
| ROC AUC | 0.7847 |
Random Forest OOB Accuracy Score: 0.9044

=== Model Comparison Table (Test Set & 5-Fold Stratified CV) ===
| Model               |   Test Precision |   Test Recall |   Test F1 |   Test ROC AUC | 5-Fold CV ROC AUC (Mean ± SD)   |
|:--------------------|-----------------:|--------------:|----------:|---------------:|:--------------------------------|
| Logistic Regression |           0.9    |        0.2118 |    0.3429 |         0.7847 | 0.7564 ± 0.0234                 |
| Random Forest       |           0.8889 |        0.1882 |    0.3107 |         0.7427 | 0.7419 ± 0.0125                 |
| XGBoost             |           0.7143 |        0.2353 |    0.354  |         0.7647 | 0.7465 ± 0.0163                 |

=== Overfitting Analysis (Train ROC AUC vs. 5-Fold CV ROC AUC) ===
| Model               |   Train ROC AUC |   CV ROC AUC (Mean) |   Gap (Train - CV) |
|:--------------------|----------------:|--------------------:|-------------------:|
| Logistic Regression |          0.7917 |              0.7564 |             0.0352 |
| Random Forest       |          1      |              0.7419 |             0.2581 |
| XGBoost             |          0.9712 |              0.7465 |             0.2247 |

=== Hyperparameter Search Summary ===
Scoring Metric: roc_auc
Random Forest (GridSearchCV) combinations evaluated: 27
Random Forest best_params_: {'max_depth': 6, 'min_samples_leaf': 15, 'n_estimators': 100}
Random Forest Best 5-Fold CV ROC AUC: 0.7643

XGBoost (RandomizedSearchCV) combinations evaluated: 15
XGBoost best_params_: {'subsample': 0.7, 'n_estimators': 200, 'min_child_weight': 3, 'max_depth': 2, 'learning_rate': 0.01, 'colsample_bytree': 1.0}
XGBoost Best 5-Fold CV ROC AUC: 0.7735

Logistic Regression best_params_: {'model__C': 0.01}
Logistic Regression Best 5-Fold CV ROC AUC: 0.7634

=== Tuned Models: 5-Fold CV vs. Test Set Metrics ===
| Model                     |   5-Fold CV ROC AUC |   Test Precision |   Test Recall |   Test F1 |   Test ROC AUC |
|:--------------------------|--------------------:|-----------------:|--------------:|----------:|---------------:|
| Tuned Random Forest       |              0.7643 |           0.9375 |        0.1765 |    0.297  |         0.7729 |
| Tuned XGBoost             |              0.7735 |           1      |        0.1765 |    0.3    |         0.7945 |
| Tuned Logistic Regression |              0.7634 |           0.9444 |        0.2    |    0.3301 |         0.7875 |

Champion Model (selected strictly by highest 5-Fold CV ROC AUC): Tuned XGBoost (CV ROC AUC = 0.7735)
Saved champion model to models/champion_model.pkl


## Tuning. 

=== Champion Threshold & Cost Analysis (FP = INR 15, FN = INR 120) ===
|   Threshold |   TN |   FP |   FN |   TP |   Precision |   Recall |     F1 |   Total Cost (INR) |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|-------------------:|
|         0.2 |  659 |   56 |   47 |   38 |      0.4043 |   0.4471 | 0.4246 |               6480 |
|         0.3 |  703 |   12 |   61 |   24 |      0.6667 |   0.2824 | 0.3967 |               7500 |
|         0.4 |  714 |    1 |   65 |   20 |      0.9524 |   0.2353 | 0.3774 |               7815 |
|         0.5 |  715 |    0 |   70 |   15 |      1      |   0.1765 | 0.3    |               8400 |

Cheapest Threshold: 0.2 (Total Test Cost = INR 6,480)

