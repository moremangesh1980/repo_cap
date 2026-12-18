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


## Regularization and Interpretation

- **Solver and regularization strength**: `solver="liblinear"`, `C=0.1` (used because default `lbfgs` raises an error with `penalty="l1"`).
- **Exact zero coefficients (L2)**: 0 / 52
- **Exact zero coefficients (L1)**: 39 / 52
- **Features removed by L1**: `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `customer_age`, `customer_tenure_days`, `order_month`, `order_dayofweek`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_North Indian`, `cuisine_category_South Indian`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `city_Bengaluru`, `city_Chennai`, `city_Coimbatore`, `city_Delhi`, `city_Hyderabad`, `city_Indore`, `city_Jaipur`, `city_Lucknow`, `city_Mumbai`, `city_Pune`, `is_high_value_order_False`, `is_high_value_order_True`, `is_weekend_False`, `is_weekend_True`, `distance_band_long`, `distance_band_short`, `distance_band_very_long`, `segment_0`, `segment_1`, `segment_2`
- **Random Forest OOB score (accuracy)**: 0.9038

### Top 10 Random Forest Features (Impurity vs. Test-Set ROC-AUC Permutation Importance)

| Rank | Feature | Impurity Importance | Test Permutation ROC-AUC (Mean ± Std) |
| ---: | :--- | ---: | ---: |
| 1 | `delay_min` | 0.101599 | 0.025879 ± 0.015673 |
| 2 | `delay_ratio` | 0.099869 | 0.026744 ± 0.016060 |
| 3 | `actual_delivery_min` | 0.086034 | 0.004527 ± 0.010210 |
| 4 | `value_per_item` | 0.053288 | -0.000470 ± 0.007306 |
| 5 | `avg_order_value_inr` | 0.049412 | 0.000255 ± 0.006225 |
| 6 | `order_value_inr` | 0.049385 | -0.000262 ± 0.009243 |
| 7 | `delivery_distance_km` | 0.049028 | -0.009432 ± 0.006081 |
| 8 | `restaurant_rating` | 0.048771 | 0.019028 ± 0.008497 |
| 9 | `customer_tenure_days` | 0.046428 | -0.000940 ± 0.003591 |
| 10 | `promised_eta_min` | 0.041765 | -0.004819 ± 0.008378 |

- **Top-10 features carrying no real signal (`perm_roc_auc_mean <= 0`)**: `value_per_item`, `order_value_inr`, `delivery_distance_km`, `customer_tenure_days`, `promised_eta_min`
- **Note**: Permutation importance is reported on `X_test` strictly for diagnostics; no feature selection or model tuning is performed from it.

## Fairness Check (`city_tier`: Metro vs. Tier-2 at `RISK_THRESHOLD = 0.2`)

| Group | Test Orders (`n`) | Positive Orders | Predicted Risky Share (DP) | Recall (TPR) | Precision (PPV) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Metro` | 634 | 67 | 0.1356 | 0.4627 | 0.3605 |
| `Tier-2` | 166 | 18 | 0.2169 | 0.5000 | 0.2500 |
| **Absolute Gap** | — | — | **0.0812** | **0.0373** | **0.1105** |

- **Sample-size caveat**: Treat all gaps as **indicative only** because `Tier-2` has only about 18 positive test orders, meaning a single flipped prediction moves recall by roughly `1 / 18 ≈ 0.056` (5.6 percentage points).

## Fairness Check (`city_tier`: Metro vs. Tier-2 at `RISK_THRESHOLD = 0.2`)

| Group | Test Orders (`n`) | Positive Orders | Predicted Risky Share (DP) | Recall (TPR) | Precision (PPV) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Metro` | 634 | 67 | 0.1025 | 0.4328 | 0.4462 |
| `Tier-2` | 166 | 18 | 0.1747 | 0.5000 | 0.3103 |
| **Absolute Gap** | — | — | **0.0722** | **0.0672** | **0.1358** |

- **Sample-size caveat**: Treat all gaps as **indicative only** because `Tier-2` has only about 18 positive test orders, meaning a single flipped prediction moves recall by roughly `1 / 18 ≈ 0.056` (5.6 percentage points).

## Regularization and Interpretation
* **Solver and regularization strength**: `solver="liblinear"`, `C=0.1` (used because default `lbfgs` raises an error with `penalty="l1"`).
* **Exact zero coefficients (L2)**: `0 / 52`
* **Exact zero coefficients (L1)**: `39 / 52`
* **Features removed by L1**: `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `customer_age`, `customer_tenure_days`, `order_month`, `order_dayofweek`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_North Indian`, `cuisine_category_South Indian`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `city_Bengaluru`, `city_Chennai`, `city_Coimbatore`, `city_Delhi`, `city_Hyderabad`, `city_Indore`, `city_Jaipur`, `city_Lucknow`, `city_Mumbai`, `city_Pune`, `is_high_value_order_False`, `is_high_value_order_True`, `is_weekend_False`, `is_weekend_True`, `distance_band_long`, `distance_band_short`, `distance_band_very_long`, `segment_0`, `segment_1`, `segment_2`
* **Random Forest out-of-bag (OOB) score (accuracy)**: `0.9038`

### Top 10 Random Forest Features (Impurity vs. Test-Set ROC-AUC Permutation Importance)

| Rank | Feature | Impurity Importance | Test Permutation ROC-AUC (Mean ± Std) |
| ---: | :--- | ---: | ---: |
| 1 | `delay_min` | 0.101599 | 0.025879 ± 0.015673 |
| 2 | `delay_ratio` | 0.099869 | 0.026744 ± 0.016060 |
| 3 | `actual_delivery_min` | 0.086034 | 0.004527 ± 0.010210 |
| 4 | `value_per_item` | 0.053288 | -0.000470 ± 0.007306 |
| 5 | `avg_order_value_inr` | 0.049412 | 0.000255 ± 0.006225 |
| 6 | `order_value_inr` | 0.049385 | -0.000262 ± 0.009243 |
| 7 | `delivery_distance_km` | 0.049028 | -0.009432 ± 0.006081 |
| 8 | `restaurant_rating` | 0.048771 | 0.019028 ± 0.008497 |
| 9 | `customer_tenure_days` | 0.046428 | -0.000940 ± 0.003591 |
| 10 | `promised_eta_min` | 0.041765 | -0.004819 ± 0.008378 |

The top three delay metrics (`delay_min`, `delay_ratio`, `actual_delivery_min`) along with `restaurant_rating` make clear business sense because late deliveries and lower-rated restaurants are the main operational triggers for refund claims. By contrast, continuous order-size and account columns (`value_per_item`, `avg_order_value_inr`, `order_value_inr`, `delivery_distance_km`, `customer_tenure_days`, and `promised_eta_min`) cluster near `0.042–0.053` in impurity importance mainly because tree splits favor continuous variables with many unique cut points.

* **Carrying no real signal (`mean <= 0`)**: `value_per_item` (`-0.000470`), `order_value_inr` (`-0.000262`), `delivery_distance_km` (`-0.009432`), `customer_tenure_days` (`-0.000940`), and `promised_eta_min` (`-0.004819`).
* **Overlapping zero within 1 std (`mean - std <= 0`)**: `avg_order_value_inr` (`0.000255 ± 0.006225`) and `actual_delivery_min` (`0.004527 ± 0.010210`).
* **Consistent positive signal (`mean - std > 0`)**: `delay_ratio` (`0.026744 ± 0.016060`), `delay_min` (`0.025879 ± 0.015673`), and `restaurant_rating` (`0.019028 ± 0.008497`).
* **Diagnostic note**: Test-set permutation importance with `scoring="roc_auc"` is logged strictly for reporting; no feature selection or tuning is performed from it.

## Fairness Check (`city_tier`: `Metro` vs. `Tier-2` at `RISK_THRESHOLD = 0.2`)

| Group | Test Orders (`n`) | Positive Orders | Base Refund Rate | Predicted Risky Share (DP) | Recall (TPR) | Precision (PPV) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Metro` | 634 | 67 | 0.1057 | 0.1025 | 0.4328 | 0.4462 |
| `Tier-2` | 166 | 18 | 0.1084 | 0.1747 | 0.5000 | 0.3103 |
| **Absolute Gap** | — | — | **0.0028** | **0.0722** | **0.0672** | **0.1358** |

* **Sample-size caveat**: Treat all gaps as **indicative only** because `Tier-2` has only `18` positive test orders, so a single flipped positive prediction changes `Tier-2` recall by roughly `1 / 18 ≈ 0.056` (`5.6` percentage points).
* **Demographic parity (`0.0722` gap)**: Not acceptable against a `0.05` target despite nearly identical base refund rates (`10.57%` vs. `10.84%`). *Mitigation*: Tune a separate validation threshold per `city_tier` (raising `Tier-2` slightly above `0.2`) while tracking the INR 15 false-positive vs. INR 120 false-negative cost trade-off.
* **Equalized odds — recall (`0.0672` gap)**: Acceptable (indicative only), staying within an `0.08–0.10` tolerance. *Mitigation if it widened*: Lower the threshold for the lower-recall tier or apply group-balanced `sample_weight` during training.
* **Precision (`0.1358` gap)**: Not acceptable against an `0.08–0.10` tolerance (`31.03%` in `Tier-2` vs. `44.62%` in `Metro`). *Mitigation*: Fit group-aware probability calibration (Platt scaling or isotonic regression on a validation fold stratified by `(city_tier, refund_requested)`) before applying `RISK_THRESHOLD = 0.2`.

## Inference Module (`src/predict.py`)

* **`load_model(version)`**: Loads `models/model_v1.pkl` or `models/model_v2.pkl` via `joblib`, unwrapping dictionary bundles or bare estimators into a normalized dict (`estimator`, `preprocessor`, `feature_columns`, `version`).
* **`predict_one(order_dict, version="v2")`**: Accepts one cleaned order dictionary (all columns except `refund_requested`, including `customer_id`), builds features via `src.features.build_features`, joins `segment` from `data/processed/customer_segments.csv` (falling back to the modal segment for unseen customers), aligns feature columns, and returns a Python `float` risk probability.
* **`predict_batch(input_csv, output_csv, version="v2", threshold=0.2)`**: Scores all cleaned orders in `input_csv`, appends `risk_probability` and `predicted_risky` (`risk_probability >= 0.2`), writes `output_csv`, and returns the scored DataFrame.
* **Target-column assertion handling**: `_predict_probs` adds a temporary placeholder `refund_requested = 0` before calling `src.features.build_features` (which asserts `refund_requested` exists) and drops it immediately afterward so the target never enters feature alignment or prediction.
* **Module smoke test**: Run `python -m src.predict` from the repository root with a single sample row converted via `.to_dict()`.

### Batch & Single-Order Inference Verification (`RISK_THRESHOLD = 0.2`)

| order_id | customer_id | refund_probability | high_refund_risk |
| :--- | :--- | ---: | ---: |
| `ORD001627` | `C0878` | 0.2138 | 1 |
| `ORD001259` | `C0788` | 0.0561 | 0 |
| `ORD003630` | `C0361` | 0.0479 | 0 |
| `ORD000902` | `C0754` | 0.0524 | 0 |
| `ORD002867` | `C0724` | 0.0621 | 0 |
| `ORD003968` | `C0647` | 0.1115 | 0 |
| `ORD001940` | `C0792` | 0.1131 | 0 |
| `ORD002320` | `C0036` | 0.1147 | 0 |
| `ORD001336` | `C0269` | 0.0466 | 0 |
| `ORD001889` | `C0318` | 0.0957 | 0 |

* **Batch flagging**: Only `ORD001627` (`C0878`, `refund_probability = 0.2138 >= 0.2`) is flagged with `high_refund_risk = 1` among the first 10 orders.
* **Single-order check (`predict_one`)**: Returned `0.05613023415207863`, matching row 2 (`ORD001259`, `C0788`, rounded to `0.0561` in the batch table) because index `1` was passed to `predict_one` while index `0` (`ORD001627`, `0.2138`) was printed in the single-order summary table.

## Tuning.

=== Champion Threshold & Cost Analysis (FP = INR 15, FN = INR 120) ===

|   Threshold |   TN |   FP |   FN |   TP |   Precision |   Recall |     F1 |   Total Cost (INR) |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|-------------------:|
|         0.2 |  659 |   56 |   47 |   38 |      0.4043 |   0.4471 | 0.4246 |               6480 |
|         0.3 |  703 |   12 |   61 |   24 |      0.6667 |   0.2824 | 0.3967 |               7500 |
|         0.4 |  714 |    1 |   65 |   20 |      0.9524 |   0.2353 | 0.3774 |               7815 |
|         0.5 |  715 |    0 |   70 |   15 |      1      |   0.1765 | 0.3    |               8400 |

Cheapest Threshold: 0.2 (Total Test Cost = INR 6,480)


## Tuning.

=== K-Means Evaluation (K=2..6) ===
|   K |   inertia |   silhouette_score |
|----:|----------:|-------------------:|
|   2 |   2042.33 |             0.3889 |
|   3 |   1452.06 |             0.4533 |
|   4 |   1029.45 |             0.4534 |
|   5 |    746.55 |             0.4622 |
|   6 |    663.34 |             0.4475 |

=== Segment Profile Table ===
|   segment |   customers |   mean_orders_last_90d |   mean_avg_order_value_inr |   mean_customer_tenure_days |   order_refund_rate |
|----------:|------------:|-----------------------:|---------------------------:|----------------------------:|--------------------:|
|         0 |         383 |                  0.943 |                    344.259 |                      74.491 |               0.111 |
|         1 |         372 |                  3.503 |                    301.174 |                     714.067 |               0.101 |
|         2 |         293 |                  1.174 |                    760.823 |                     533.823 |               0.12  |

Saved orders_model.csv, customer_segments.csv, and models/segmenter.pkl

=== Champion Threshold & Cost Analysis (FP = INR 15, FN = INR 120) ===

|   Threshold |   TN |   FP |   FN |   TP |   Precision |   Recall |     F1 |   Total Cost (INR) |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|-------------------:|
|         0.2 |  659 |   56 |   47 |   38 |      0.4043 |   0.4471 | 0.4246 |               6480 |
|         0.3 |  703 |   12 |   61 |   24 |      0.6667 |   0.2824 | 0.3967 |               7500 |
|         0.4 |  714 |    1 |   65 |   20 |      0.9524 |   0.2353 | 0.3774 |               7815 |
|         0.5 |  715 |    0 |   70 |   15 |      1      |   0.1765 | 0.3    |               8400 |

Cheapest Threshold: 0.2 (Total Test Cost = INR 6,480)

