from pathlib import Path
import joblib
import pandas as pd
from features import build_features

# Optimal decision threshold minimizing operational cost (FP = INR 15, FN = INR 120)
RISK_THRESHOLD = 0.2  # Update if your printed table picks a different cheapest threshold

def predict_order_risk(
    raw_orders_df: pd.DataFrame,
    segmenter_path: str | Path = "models/segmenter.pkl",
    model_path: str | Path = "models/champion_model.pkl",
    threshold: float = RISK_THRESHOLD,
) -> pd.DataFrame:
    """Score new cleaned orders for refund risk using saved segmenter and champion model."""
    segmenter_art = joblib.load(segmenter_path)
    model_art = joblib.load(model_path)

    # 1. Build order-level features
    features_df = build_features(raw_orders_df)

    # 2. Look up customer segment (fallback to K-Means prediction if unseen customer)
    lookup = segmenter_art["customer_segment_lookup"]
    default_seg = int(
        pd.Series(list(lookup.values())).mode()[0]
    )
    features_df["segment"] = (
        features_df["customer_id"].map(lookup).fillna(default_seg).astype(int)
    )

    # 3. One-hot encode categoricals and align columns with training feature matrix
    non_numeric_cols = features_df.select_dtypes(
        exclude=["number", "bool"]
    ).columns.tolist()
    id_cols = ["order_id", "customer_id"]
    cols_to_encode = list(
        dict.fromkeys(
            ["segment"] + [c for c in non_numeric_cols if c not in id_cols]
        )
    )
    encoded_df = pd.get_dummies(
        features_df, columns=cols_to_encode, drop_first=False, dtype=int
    )

    expected_cols = model_art["feature_columns"]
    X_infer = encoded_df.reindex(columns=expected_cols, fill_value=0)

    # 4. Predict probabilities and apply RISK_THRESHOLD
    estimator = model_art["estimator"]
    probs = estimator.predict_proba(X_infer)[:, 1]
    preds = (probs >= threshold).astype(int)

    return pd.DataFrame(
        {
            "order_id": raw_orders_df["order_id"],
            "customer_id": raw_orders_df["customer_id"],
            "refund_probability": probs.round(4),
            "high_refund_risk": preds,
        }
    )

if __name__ == "__main__":
    # 1. Load cleaned orders and test batch prediction on the first 10 rows
    sample_orders = pd.read_csv("data/processed/orders_clean.csv").head(10)
    batch_results = predict_order_risk(sample_orders)

    print("=== Batch Prediction Test (First 10 Orders) ===")
    print(batch_results.to_markdown(index=False))

    # 2. Test single-order prediction (simulating a live incoming order lookup)
    single_order = sample_orders.iloc[[0]].copy()
    single_result = predict_order_risk(single_order)

    print("\n=== Single-Order Inference Test ===")
    print(single_result.to_markdown(index=False))

