from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_and_split_data(
    data_path: str | Path = "data/processed/orders_model.csv",
    test_size: float = 0.20,
    random_state: int = 42,
):
    """Load orders_model.csv, one-hot encode categoricals, and return stratified splits."""
    df = pd.read_csv(data_path)

    cols_to_encode = ["segment"]
    if "distance_band" in df.columns and df["distance_band"].dtype == "object":
        cols_to_encode.append("distance_band")

    # 1. One-hot encode segment and any remaining non-numeric columns (e.g., distance_band)
    non_numeric_cols = df.select_dtypes(
        exclude=["number", "bool"]
    ).columns.tolist()
    # Exclude ID columns if they happen to be strings (e.g., "ORD_001", "CUST_001")
    id_cols = ["order_id", "customer_id"]
    cols_to_encode = list(
        dict.fromkeys(
            ["segment"] + [c for c in non_numeric_cols if c not in id_cols]
        )
    )

    df_encoded = pd.get_dummies(
        df,
        columns=cols_to_encode,
        drop_first=False,
        dtype=int,
    )

    target_col = "refund_requested"
    id_cols = ["order_id", "customer_id"]
    feature_cols = [
        c for c in df_encoded.columns if c not in id_cols + [target_col]
    ]

    X = df_encoded[feature_cols]
    y = df_encoded[target_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    print("=== Stratified Train/Test Split Summary ===")
    for split_name, target_series in [("Train (80%)", y_train), ("Test (20%)", y_test)]:
        counts = target_series.value_counts().sort_index()
        total = len(target_series)
        refund_rate = target_series.mean() * 100
        print(
            f"{split_name}: total={total} | "
            f"class_0={counts.get(0, 0)} | "
            f"class_1={counts.get(1, 0)} | "
            f"refund_rate={refund_rate:.3f}%"
        )

    return X_train, X_test, y_train, y_test


def evaluate_baseline_and_logreg(X_train, X_test, y_train, y_test):
    """Evaluate dummy 'no refund' baseline and standardized Logistic Regression."""
    # 1. Baseline: Always predict "no refund" (0)
    y_pred_dummy = [0] * len(y_test)
    dummy_acc = accuracy_score(y_test, y_pred_dummy)
    print(f"\n=== Dummy 'Always No Refund' Baseline ===")
    print(f"Test Accuracy: {dummy_acc:.4f} ({dummy_acc * 100:.3f}%)")

    # 2. Logistic Regression with StandardScaler fitted ONLY on X_train
    logreg_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(random_state=42, max_iter=1000)),
        ]
    )
    logreg_pipeline.fit(X_train, y_train)

    y_pred = logreg_pipeline.predict(X_test)
    y_prob = logreg_pipeline.predict_proba(X_test)[:, 1]

    # Confusion matrix: [[TN, FP], [FN, TP]]
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)

    cm_markdown = (
        "| | Predicted No Refund (0) | Predicted Refund (1) |\n"
        "|:---|---:|---:|\n"
        f"| **Actual No Refund (0)** | {tn} (TN) | {fp} (FP) |\n"
        f"| **Actual Refund (1)** | {fn} (FN) | {tp} (TP) |"
    )

    metrics_markdown = (
        "| Metric | Test Score |\n"
        "|:---|---:|\n"
        f"| Precision | {precision:.4f} |\n"
        f"| Recall | {recall:.4f} |\n"
        f"| F1 Score | {f1:.4f} |\n"
        f"| ROC AUC | {roc_auc:.4f} |"
    )

    print("\n=== Logistic Regression (Standardised) Test Results ===")
    print("\nConfusion Matrix:")
    print(cm_markdown)
    print("\nClassification Metrics:")
    print(metrics_markdown)

    return logreg_pipeline, dummy_acc, cm_markdown, metrics_markdown


if __name__ == "__main__":
    # A model that always predicts "no refund" achieves an accuracy of 89.375% (\(715 / 800\) orders) on the test set.

    # Why Accuracy Is a Poor Measure Here
     # Because only ~10.6% of orders result in a refund, a trivial model that 
    #  blindly predicts "no refund" for every order achieves nearly 90% accuracy
    # while failing to detect a single actual refund request (0% recall). 
    X_train, X_test, y_train, y_test = load_and_split_data()
    evaluate_baseline_and_logreg(X_train, X_test, y_train, y_test)
