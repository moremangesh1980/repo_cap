# Orders Data Audit Report

## 1. Dataset Overview

| Metric | Value |
| :--- | :--- |
| Total Rows | 4080 |
| Total Columns | 21 |
| Fully Duplicated Rows | 80 |

## 2. Column Data Types & Missing Values

| Column               | Data Type   |   Missing Values |   Missing (%) |
|:---------------------|:------------|-----------------:|--------------:|
| order_id             | object      |                0 |          0    |
| customer_id          | object      |                0 |          0    |
| order_date           | object      |                0 |          0    |
| order_hour           | int64       |                0 |          0    |
| city                 | object      |                0 |          0    |
| city_tier            | object      |                0 |          0    |
| cuisine_category     | object      |                0 |          0    |
| membership_level     | object      |                0 |          0    |
| payment_mode         | object      |                0 |          0    |
| weather              | object      |                0 |          0    |
| items_count          | int64       |                0 |          0    |
| order_value_inr      | int64       |                0 |          0    |
| delivery_distance_km | float64     |                0 |          0    |
| promised_eta_min     | int64       |                0 |          0    |
| actual_delivery_min  | int64       |                0 |          0    |
| restaurant_rating    | float64     |              169 |          4.14 |
| customer_age         | float64     |              195 |          4.78 |
| customer_tenure_days | int64       |                0 |          0    |
| orders_last_90d      | int64       |                0 |          0    |
| avg_order_value_inr  | int64       |                0 |          0    |
| refund_requested     | int64       |                0 |          0    |

## 3. Numeric Columns Summary (`df.describe()`)

|       |   order_hour |   items_count |   order_value_inr |   delivery_distance_km |   promised_eta_min |   actual_delivery_min |   restaurant_rating |   customer_age |   customer_tenure_days |   orders_last_90d |   avg_order_value_inr |   refund_requested |
|:------|-------------:|--------------:|------------------:|-----------------------:|-------------------:|----------------------:|--------------------:|---------------:|-----------------------:|------------------:|----------------------:|-------------------:|
| count |      4080    |       4080    |           4080    |                4080    |            4080    |               4080    |             3911    |        3885    |                4080    |           4080    |               4080    |            4080    |
| mean  |        17.28 |          3.59 |            397.34 |                   4.13 |              36.51 |                 50.96 |                4.08 |          40.8  |                 557.57 |             10.91 |                370.72 |               0.11 |
| std   |         3.78 |          1.58 |            370.4  |                   2.37 |               9.92 |                 18.84 |                0.49 |          13.89 |                 293.42 |              5.78 |                184.17 |               0.31 |
| min   |        10    |          1    |             95    |                   0.4  |              15    |                 13    |                2.5  |          18    |                   3    |              1    |                156    |               0    |
| 25%   |        14    |          2    |            244.75 |                   2.4  |              29    |                 39    |                3.7  |          28    |                 417.75 |              5    |                262    |               0    |
| 50%   |        18    |          3    |            312    |                   3.7  |              35    |                 49    |                4.1  |          41    |                 588    |             13    |                298.5  |               0    |
| 75%   |        20    |          5    |            430    |                   5.4  |              42    |                 59    |                4.4  |          53    |                 755    |             15    |                355    |               0    |
| max   |        23    |          9    |           8874    |                  14    |              80    |                290    |                5    |          65    |                1309    |             22    |                963    |               1    |


## Data Cleaning & Imputation Rationale (`clean_orders`)

### 1. Deduplication & Date Parsing
- **Exact Duplicates:** Dropped exact duplicate rows using `keep="first"`, reducing the dataset to 4,000 unique `order_id` records.
- **Datetime Parsing:** Parsed `order_date` with an explicit format string to guarantee deterministic parsing and enable time-based feature engineering.

### 2. Missing Value Imputation
- **`restaurant_rating` (Median):** Imputed using the **median**. Restaurant ratings are bounded (1.0–5.0) and left-skewed, with most restaurants clustered around high ratings and a tail of poorly rated outlets. The median resists distortion from low-rating outliers and preserves a realistic central rating.
- **`customer_age` (Median):** Imputed using the **median**. Customer age distributions in food-delivery datasets are right-skewed (concentrated among younger adults with a long tail of older users). Using the median avoids upward pull from older age outliers and keeps imputed ages aligned with a typical customer profile.

### 3. Outlier Handling (`is_high_value_order`)
- **IQR Flagging vs. Deletion:** Outliers in `order_value_inr` were flagged in a boolean column (`is_high_value_order`) using the standard $1.5 	imes \text{IQR}$ rule rather than deleted.
- **Why Deleting Would Be Wrong:**
  1. **Preserves Dataset Completeness & Row Count:** Deleting flagged rows would drop ~10% of the dataset (~410 orders), shrinking the training sample from 4,000 rows and breaking downstream joins with support tickets (`ticket_id` / `order_id`).
  2. **Legitimate High-Value Orders vs. Extreme Errors:** While the dataset contains 8 injected extreme values, the remaining ~400 flagged orders represent genuine large group or family meals. Removing them would blind downstream models to valid high-revenue behavior.
  3. **High Signal for Refund Prediction:** High-value orders carry distinct operational risk and customer expectations around refunds; retaining them with an explicit indicator flag lets downstream models learn that relationship directly.


## Feature Engineering Rationale (`build_features`)

### 1. Distance Band Binning (`distance_band`)
- **Chosen Bin Edges & Labels:** `[-inf, 3.0, 7.0, 12.0, inf]` mapped to `["short", "medium", "long", "very_long"]` (right-inclusive intervals: $(-\infty, 3.0]$, $(3.0, 7.0]$, $(7.0, 12.0]$, $(12.0, \infty)$).
- **Coverage Guarantee:** Using `-inf` and `inf` as outer bounds ensures that every order—including edge cases near zero or extreme long-distance deliveries—lands cleanly in a valid band with zero missing values.

### 2. Ordinal Encoding (`membership_level_code`)
- **Mapping:** `{"Basic": 0, "Silver": 1, "Gold": 2}`.
- **Why Alphabetical Encoding Would Be Wrong:** Alphabetical integer encoding (`Basic=0`, `Gold=1`, `Silver=2`) would falsely place `Gold` below `Silver`, breaking the true business hierarchy of loyalty tiers. Tree splits and linear coefficients relying on numeric magnitude would misinterpret tier progression and distort predictions.

### 3. Deferring Feature Scaling to Modelling (Part B)
- **Keeping the Test Set Honest:** Feature scaling (such as fitting a `StandardScaler` or `MinMaxScaler`) computes distribution statistics (mean, standard deviation, min/max) from the data; computing those across the full dataset before splitting would leak test-set distribution information into training. Deferring scaling until inside the Part B modelling pipeline ensures scalers are fitted strictly on training folds and applied unchanged to validation and test sets.
- **Known Simplification:** Note that the cleaning imputations and segmentation statistics computed in Parts A and B are calculated across all rows by design; this is documented here as a **known simplification** separate from model feature scaling.
