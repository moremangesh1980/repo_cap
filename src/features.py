from pathlib import Path
import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build engineered features from cleaned orders data without scaling."""
    features = df.copy()

    # Ensure order_date is datetime (handles reading back from CSV)
    order_dt = pd.to_datetime(features["order_date"])

    # 1. Date-time features
    features["order_month"] = order_dt.dt.month
    features["order_dayofweek"] = order_dt.dt.dayofweek  # Monday=0, Sunday=6
    features["is_weekend"] = features["order_dayofweek"].isin([5, 6])

    # 2. Derived ratio & difference features
    features["delay_min"] = (
        features["actual_delivery_min"] - features["promised_eta_min"]
    )
    features["delay_ratio"] = features["delay_min"] / features["promised_eta_min"]
    features["value_per_item"] = (
        features["order_value_inr"] / features["items_count"]
    )

    # 3. Binned distance_band covering full range of delivery_distance_km
    # Uses -np.inf and np.inf at ends so every row is guaranteed to land in a band
    bin_edges = [-np.inf, 3.0, 7.0, 12.0, np.inf]
    bin_labels = ["short", "medium", "long", "very_long"]
    features["distance_band"] = pd.cut(
        features["delivery_distance_km"],
        bins=bin_edges,
        labels=bin_labels,
        right=True,
    )

    # 4. Explicit ordinal encoding preserving Basic < Silver < Gold
    membership_map = {
        "Basic": 0,
        "Silver": 1,
        "Gold": 2,
    }
    features["membership_level_code"] = features["membership_level"].map(
        membership_map
    )

    # Drop raw columns that have been replaced by engineered encodings
    features = features.drop(columns=["order_date", "membership_level"])

    # 5. One-hot encode nominal columns (while retaining customer_id, order_id, refund_requested)
    nominal_cols = ["city_tier", "cuisine_category", "payment_mode", "weather"]
    features = pd.get_dummies(
        features,
        columns=nominal_cols,
        drop_first=False,
        dtype=int,
    )

    # 6. Validation checks
    assert features["distance_band"].isna().sum() == 0, "Some rows did not land in a distance_band"
    assert features["membership_level_code"].isna().sum() == 0, "Unmapped membership_level found"
    for col in ["customer_id", "order_id", "refund_requested"]:
        assert col in features.columns, f"Required column {col} missing"

    return features


if __name__ == "__main__":
    clean_path = Path("data/processed/orders_clean.csv")
    orders_clean = pd.read_csv(clean_path)

    orders_features = build_features(orders_clean)

    output_path = Path("data/processed/orders_features.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    orders_features.to_csv(output_path, index=False)
    print(f"Saved {orders_features.shape} feature matrix to {output_path}")



# === Logistic Regression (Standardised) Test Results ===

# Confusion Matrix:
# | | Predicted No Refund (0) | Predicted Refund (1) |
# |:---|---:|---:|
# | **Actual No Refund (0)** | 713 (TN) | 2 (FP) |
# | **Actual Refund (1)** | 67 (FN) | 18 (TP) |

# Classification Metrics:
# | Metric | Test Score |
# |:---|---:|
# | Precision | 0.9000 |
# | Recall | 0.2118 |
# | F1 Score | 0.3429 |
# | ROC AUC | 0.7847 |
# Standardized Logistic Regression model achieves strong ranking ability (ROC AUC = 0.7847) and very high precision (0.9000),
#  but suffers from low recall (0.2118) due to the default 0.50 probability threshold on an imbalanced dataset (~10.6% refund rate).

# Breakdown of the Confusion Matrix (800 Test Orders)
# True Negatives (713 / 715): The model correctly identifies 99.7% of
#  non-refund orders, generating only 2 False Positives (false alarms). 
#  True Positives (18 / 85): Out of 85 actual refund requests 
#  in the test set, the model catches 18 and misses 67 (False Negatives). 
#  Overall Accuracy (91.38%): (713 + 18) / 800 = 91.375%, beating 
#  the dummy "no refund" baseline (89.375%) by 2.0 percentage points.
