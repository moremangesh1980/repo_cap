# Model Registry

| File Name | Training Data File | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 | Date |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| `models/model_v1.pkl` | `data/processed/orders_model.csv` | LogisticRegression (untuned baseline) | `C=1.0, penalty='l2', solver='lbfgs', max_iter=1000` | 0.7854 | 0.3429 | 2026-12-18 |
| `models/model_v2.pkl` | `data/processed/orders_model.csv` | XGBClassifier (tuned champion) | `n_estimators=200, max_depth=2, learning_rate=0.01, subsample=0.7, min_child_weight=3, colsample_bytree=1.0` | 0.7945 | 0.3000 | 2026-12-18 |

* **Ranking gain (`v1` -> `v2`)**: Moving from `models/model_v1.pkl` (`0.7854`) to `models/model_v2.pkl` (`0.7945`) adds `+0.0091` in test ROC AUC.
* **Threshold note**: Table F1 values use the default `0.5` cutoff; at `RISK_THRESHOLD = 0.2`, `models/model_v2.pkl` reaches test F1 `0.4246` (`38` TP, `56` FP, total cost INR 6,480).

## Batch & Single-Order Inference Verification (`RISK_THRESHOLD = 0.2`)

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
