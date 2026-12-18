from pathlib import Path
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def build_customer_table(
    orders_clean: pd.DataFrame, orders_features: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate order-level data into a 1,048-row customer-level table."""
    # Ensure order_date is datetime for 90-day recency window and tenure calculations
    clean = orders_clean.copy()
    clean["order_date"] = pd.to_datetime(clean["order_date"])

    # Reference date for recency (latest order date in dataset)
    max_date = clean["order_date"].max()
    cutoff_90d = max_date - pd.Timedelta(days=90)

    # Calculate orders_last_90d per customer
    recent_orders = (
        clean[clean["order_date"] >= cutoff_90d]
        .groupby("customer_id")["order_id"]
        .count()
        .rename("orders_last_90d")
    )

    # Aggregate avg_order_value_inr and customer_tenure_days
    # Note: If customer_tenure_days already exists as a column in orders_clean, use .max() or .first()
    if "customer_tenure_days" in clean.columns:
        cust_agg = clean.groupby("customer_id", as_index=False).agg(
            avg_order_value_inr=("order_value_inr", "mean"),
            customer_tenure_days=("customer_tenure_days", "max"),
        )
    else:
        cust_agg = clean.groupby("customer_id", as_index=False).agg(
            avg_order_value_inr=("order_value_inr", "mean"),
            first_order_date=("order_date", "min"),
        )
        cust_agg["customer_tenure_days"] = (
            max_date - cust_agg["first_order_date"]
        ).dt.days
        cust_agg = cust_agg.drop(columns=["first_order_date"])

    cust_df = cust_agg.merge(recent_orders, on="customer_id", how="left")
    cust_df["orders_last_90d"] = cust_df["orders_last_90d"].fillna(0).astype(int)

    # Reorder columns cleanly
    cust_df = cust_df[
        ["customer_id", "orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
    ]
    assert len(cust_df) == 1048, f"Expected 1,048 customers, got {len(cust_df)}"
    return cust_df


def evaluate_k_range(X_scaled, k_values=range(2, 7)) -> pd.DataFrame:
    """Run K-Means for K=2..6 and record inertia and silhouette score."""
    results = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        results.append(
            {
                "K": k,
                "inertia": round(float(km.inertia_), 2),
                "silhouette_score": round(float(sil), 4),
            }
        )
    return pd.DataFrame(results)


def run_segmentation(
    clean_orders_path: str | Path = "data/processed/orders_clean.csv",
    features_path: str | Path = "data/processed/orders_features.csv",
    chosen_k: int = 3,
):
    orders_clean = pd.read_csv(clean_orders_path)
    orders_features = pd.read_csv(features_path)

    # 1. Build customer-level table (1,048 rows)
    cust_df = build_customer_table(orders_clean, orders_features)
    feature_cols = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]

    # 2. Standardise the three clustering features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cust_df[feature_cols])

    # 3. Evaluate K = 2 to 6
    metrics_df = evaluate_k_range(X_scaled, k_values=range(2, 7))
    print("\n=== K-Means Evaluation (K=2..6) ===")
    print(metrics_df.to_markdown(index=False))

    # 4. Fit final K-Means model with chosen_k
    final_kmeans = KMeans(n_clusters=chosen_k, random_state=42, n_init=10)
    cust_df["segment"] = final_kmeans.fit_predict(X_scaled)

    # 5. Join segment onto order-level feature table
    customer_segments = cust_df[["customer_id", "segment"]].copy()
    orders_model = orders_features.merge(customer_segments, on="customer_id", how="left")
    assert orders_model["segment"].isna().sum() == 0, "Missing segments after join"

    # 6. Build segment profile table (customer count, feature means, order-level refund rate)
    cust_summary = (
        cust_df.groupby("segment", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            mean_orders_last_90d=("orders_last_90d", "mean"),
            mean_avg_order_value_inr=("avg_order_value_inr", "mean"),
            mean_customer_tenure_days=("customer_tenure_days", "mean"),
        )
    )
    refund_summary = (
        orders_model.groupby("segment", as_index=False)
        .agg(order_refund_rate=("refund_requested", "mean"))
    )
    profile_df = cust_summary.merge(refund_summary, on="segment")
    print("\n=== Segment Profile Table ===")
    print(profile_df.round(3).to_markdown(index=False))

    # 7. Save outputs
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("models").mkdir(parents=True, exist_ok=True)

    orders_model.to_csv("data/processed/orders_model.csv", index=False)
    customer_segments.to_csv("data/processed/customer_segments.csv", index=False)

    # Save scaler, kmeans model, and lookup map for single-order inference later
    segment_lookup = dict(zip(customer_segments["customer_id"], customer_segments["segment"]))
    artifact = {
        "scaler": scaler,
        "kmeans": final_kmeans,
        "feature_cols": feature_cols,
        "customer_segment_lookup": segment_lookup,
    }
    joblib.dump(artifact, "models/segmenter.pkl")
    print("\nSaved orders_model.csv, customer_segments.csv, and models/segmenter.pkl")

    return metrics_df, profile_df


if __name__ == "__main__":
    run_segmentation(chosen_k=3)
