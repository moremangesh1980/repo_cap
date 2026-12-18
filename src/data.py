from pathlib import Path
import pandas as pd
import numpy as np

def read_orders(path: str | Path = "data/raw/orders.csv") -> pd.DataFrame:
    """Read raw orders CSV into a DataFrame."""
    return pd.read_csv(path)


def read_tickets(path: str | Path = "data/raw/tickets.csv") -> pd.DataFrame:
    """Read raw tickets CSV into a DataFrame."""
    return pd.read_csv(path)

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


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw orders data and return a 4,000-row validated DataFrame."""
    cleaned = df.copy()

    # 1. Remove exact duplicate rows, keeping the first occurrence
    cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)

    # 2. Convert order_date to datetime using an explicit format
    cleaned["order_date"] = pd.to_datetime(
        cleaned["order_date"], format="%d-%m-%Y"
    )

    # 3. Fill missing values with median (robust to skew and extreme values)
    cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(
        cleaned["restaurant_rating"].median()
    )
    cleaned["customer_age"] = cleaned["customer_age"].fillna(
        cleaned["customer_age"].median()
    )

    # 4. Flag high-value order outliers using the IQR rule without deleting them
    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < lower_bound)
        | (cleaned["order_value_inr"] > upper_bound)
    )

    # 5. Validate output guarantees
    assert len(cleaned) == 4000, f"Expected 4000 rows, got {len(cleaned)}"
    assert cleaned.isna().sum().sum() == 0, "Cleaned DataFrame still has missing values"
    assert cleaned["order_id"].is_unique, "Duplicate order_id values found"

    return cleaned

def audit_orders(df: pd.DataFrame) -> dict:
    """Return key structural, quality, and summary statistics for the orders DataFrame."""
    schema_summary = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isna().sum().values,
        "Missing (%)": (df.isna().mean() * 100).round(2).values,
    })

    return {
        "shape": df.shape,
        "dtypes": df.dtypes,
        "missing_values": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df.describe(),
        "schema_summary": schema_summary,
    }


def write_audit_markdown(audit_results: dict, output_path: str | Path = "docs/data_audit.md") -> None:
    """Format audit results as Markdown tables and save to docs/data_audit.md."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    rows, cols = audit_results["shape"]
    dup_count = audit_results["duplicate_rows"]

    overview_md = (
        "| Metric | Value |\n"
        "| :--- | :--- |\n"
        f"| Total Rows | {rows} |\n"
        f"| Total Columns | {cols} |\n"
        f"| Fully Duplicated Rows | {dup_count} |"
    )

    schema_md = audit_results["schema_summary"].to_markdown(index=False)
    numeric_md = audit_results["numeric_summary"].round(2).to_markdown()

    report_content = (
        "# Orders Data Audit Report\n\n"
        "## 1. Dataset Overview\n\n"
        f"{overview_md}\n\n"
        "## 2. Column Data Types & Missing Values\n\n"
        f"{schema_md}\n\n"
        "## 3. Numeric Columns Summary (`df.describe()`)\n\n"
        f"{numeric_md}\n"
    )

    output_file.write_text(report_content, encoding="utf-8")


def generate_eda_findings(
    orders_path: str | Path = "data/raw/orders.csv",
    output_path: str | Path = "docs/eda_findings.md",
) -> None:
    df = read_orders(orders_path)

    target_cols = [
        "order_value_inr",
        "delivery_distance_km",
        "actual_delivery_min",
        "restaurant_rating",
    ]

    # (a) Five-number summary & skewness comparison
    five_num_rows = []
    skew_scores = {}

    for col in target_cols:
        s = df[col].dropna()
        q1 = s.quantile(0.25)
        med = s.median()
        q3 = s.quantile(0.75)
        skew_val = s.skew()
        skew_scores[col] = skew_val

        five_num_rows.append({
            "Feature": col,
            "Min": round(s.min(), 2),
            "Q1": round(q1, 2),
            "Median": round(med, 2),
            "Q3": round(q3, 2),
            "Max": round(s.max(), 2),
            "Skewness": round(skew_val, 3),
        })

    five_num_df = pd.DataFrame(five_num_rows)
    most_skewed_col = max(skew_scores, key=lambda k: abs(skew_scores[k]))
    most_skewed_val = skew_scores[most_skewed_col]
    skew_dir = "right-skewed (positively skewed)" if most_skewed_val > 0 else "left-skewed (negatively skewed)"

    # (b) Outlier counts via 1.5 x IQR rule
    outlier_rows = []
    for col in target_cols:
        s = df[col].dropna()
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        outliers = s[(s < lower_fence) | (s > upper_fence)]

        outlier_rows.append({
            "Feature": col,
            "Q1": round(q1, 2),
            "Q3": round(q3, 2),
            "IQR": round(iqr, 2),
            "Lower Fence": round(lower_fence, 2),
            "Upper Fence": round(upper_fence, 2),
            "Outlier Count": int(len(outliers)),
            "Outlier (%)": round((len(outliers) / len(s)) * 100, 2),
        })

    outlier_df = pd.DataFrame(outlier_rows)

    # (c) Correlation with refund_requested sorted by absolute value
    numeric_df = df.select_dtypes(include="number")
    corr_series = (
        numeric_df.corr()["refund_requested"]
        .drop(labels=["refund_requested"], errors="ignore")
        .dropna()
    )
    corr_df = pd.DataFrame({
        "Feature": corr_series.index,
        "Correlation with refund_requested": corr_series.round(4).values,
        "Abs Correlation": corr_series.abs().round(4).values,
    }).sort_values(by="Abs Correlation", ascending=False)

    # (d) Refund rate (%) by city_tier, payment_mode, and weather
    def refund_rate_table(group_col: str) -> str:
        grouped = (
            df.groupby(group_col, dropna=False)["refund_requested"]
            .agg(Total_Orders="count", Refund_Count="sum", Refund_Rate_Pct=lambda x: round(x.mean() * 100, 2))
            .reset_index()
            .sort_values(by="Refund_Rate_Pct", ascending=False)
        )
        return grouped.to_markdown(index=False)

    city_tier_md = refund_rate_table("city_tier")
    payment_mode_md = refund_rate_table("payment_mode")
    weather_md = refund_rate_table("weather")

    # Assemble Markdown report
    report = (
        "# Exploratory Data Analysis (EDA) Findings\n\n"
        "## (a) Five-Number Summary & Skewness\n\n"
        f"{five_num_df.to_markdown(index=False)}\n\n"
        f"- **Most Skewed Feature:** `{most_skewed_col}` is the most skewed of the four features (skewness = `{most_skewed_val:.3f}`, {skew_dir}), because its upper tail stretches far above the median due to extreme high-value observations.\n\n"
        "## (b) Outlier Counts (1.5 × IQR Rule)\n\n"
        f"{outlier_df.to_markdown(index=False)}\n\n"
        "## (c) Numeric Feature Correlations with `refund_requested`\n\n"
        f"{corr_df.to_markdown(index=False)}\n\n"
        "## (d) Refund Rate (%) by Category\n\n"
        "### By `city_tier`\n\n"
        f"{city_tier_md}\n\n"
        "### By `payment_mode`\n\n"
        f"{payment_mode_md}\n\n"
        "### By `weather`\n\n"
        f"{weather_md}\n"
    )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(report, encoding="utf-8")
    print(f"EDA findings written to {output_path}")

if __name__ == "__main__":
    orders_df = read_orders("data/raw/orders.csv")
    audit = audit_orders(orders_df)
    write_audit_markdown(audit, "docs/data_audit.md")
    print("Audit complete. Results written to docs/data_audit.md")
    generate_eda_findings()
    orders_clean = clean_orders(orders_df)

    output_path = Path("data/processed/orders_clean.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    orders_clean.to_csv(output_path, index=False)
    print(f"Saved {len(orders_clean)} cleaned rows to {output_path}")

    clean_path = Path("data/processed/orders_clean.csv")
    orders_clean = pd.read_csv(clean_path)

    orders_features = build_features(orders_clean)

    output_path = Path("data/processed/orders_features.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    orders_features.to_csv(output_path, index=False)
    print(f"Saved {orders_features.shape} feature matrix to {output_path}")

