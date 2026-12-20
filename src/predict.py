from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from src.features import build_features
from pathlib import Path
from typing import Any, Dict, Union


MODELS_DIR = Path("models")
SEGMENTS_CSV = Path("data/processed/customer_segments.csv")
TARGET_COL = "refund_requested"
DROP_COLS = ["order_id", "customer_id", "order_date", "order_ts"]
RISK_THRESHOLD = 0.2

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

def load_model(version: Union[str, int] = "v2") -> Dict[str, Any]:
    """Load models/model_v1.pkl or models/model_v2.pkl via joblib."""
    key = str(version).strip().lower()
    if key in {"1", "v1", "model_v1", "model_v1.pkl"}:
        model_path = MODELS_DIR / "model_v1.pkl"
    elif key in {"2", "v2", "model_v2", "model_v2.pkl"}:
        model_path = MODELS_DIR / "model_v2.pkl"
    else:
        raise ValueError(f"Unknown model version {version!r}; use 'v1' or 'v2'.")

    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found: {model_path}")

    bundle = joblib.load(model_path)
    if isinstance(bundle, dict):
        estimator = next(v for v in bundle.values() if hasattr(v, "predict_proba"))
        preprocessor = next(
            (v for v in bundle.values() if hasattr(v, "transform") and not hasattr(v, "predict_proba")),
            None,
        )
        feature_columns = bundle.get("feature_columns")
    else:
        estimator = bundle
        preprocessor = None
        feature_columns = None

    return {
        "estimator": estimator,
        "preprocessor": preprocessor,
        "feature_columns": feature_columns,
        "version": model_path.stem,
    }


def _lookup_segment(feat_df: pd.DataFrame, segments_path: Path = SEGMENTS_CSV) -> pd.DataFrame:
    """Attach segment from customer_segments.csv using customer_id."""
    out = feat_df.copy()
    seg_df = pd.read_csv(segments_path)
    default_segment = seg_df["segment"].mode().iloc[0]

    if "segment" in out.columns:
        out = out.drop(columns=["segment"])

    out = out.merge(seg_df[["customer_id", "segment"]], on="customer_id", how="left")
    out["segment"] = out["segment"].fillna(default_segment)
    return out


def _prepare_matrix(feat_df: pd.DataFrame, model_bundle: Dict[str, Any]) -> pd.DataFrame:
    """Drop non-model identifiers, expand segment if one-hot encoded, and align column order."""
    df = feat_df.drop(columns=[c for c in [TARGET_COL, *DROP_COLS] if c in feat_df.columns], errors="ignore")
    expected = model_bundle.get("feature_columns")

    if expected is not None:
        if any(col.startswith("segment_") for col in expected) and "segment" in df.columns:
            dummies = pd.get_dummies(df["segment"], prefix="segment", dtype=int)
            df = pd.concat([df.drop(columns=["segment"]), dummies], axis=1)
        for col in expected:
            if col not in df.columns:
                df[col] = 0
        df = df[expected]

    return df


def _predict_probs(
    orders_df: pd.DataFrame,
    version: Union[str, int] = "v2",
    segments_path: Path = SEGMENTS_CSV,
) -> np.ndarray:
    bundle = load_model(version)
    cleaned = orders_df.copy()

    # Satisfy src.features.build_features assertion without using target at inference
    added_dummy_target = TARGET_COL not in cleaned.columns
    if added_dummy_target:
        cleaned[TARGET_COL] = 0

    features_df = build_features(cleaned)
    features_df = features_df.drop(columns=[TARGET_COL], errors="ignore")

    if "customer_id" not in features_df.columns and "customer_id" in cleaned.columns:
        features_df["customer_id"] = cleaned["customer_id"].values

    features_df = _lookup_segment(features_df, segments_path=segments_path)
    X_aligned = _prepare_matrix(features_df, bundle)

    estimator = bundle["estimator"]
    preprocessor = bundle["preprocessor"]
    if preprocessor is not None and not hasattr(estimator, "named_steps"):
        X_input = preprocessor.transform(X_aligned)
    else:
        X_input = X_aligned

    return estimator.predict_proba(X_input)[:, 1]


def predict_one(
    order_dict: Dict[str, Any],
    version: Union[str, int] = "v2",
    segments_path: Path = SEGMENTS_CSV,
) -> float:
    """Score one cleaned order dict (all columns except refund_requested, including customer_id)."""
    order_df = pd.DataFrame([order_dict])
    probs = _predict_probs(order_df, version=version, segments_path=segments_path)
    return float(probs[0])


def predict_batch(
    input_csv: Union[str, Path],
    output_csv: Union[str, Path],
    version: Union[str, int] = "v2",
    threshold: float = RISK_THRESHOLD,
    segments_path: Path = SEGMENTS_CSV,
) -> pd.DataFrame:
    """Score a CSV of cleaned orders and save risk probabilities and flags to output_csv."""
    input_path = Path(input_csv)
    output_path = Path(output_csv)

    orders_df = pd.read_csv(input_path)
    probs = _predict_probs(orders_df, version=version, segments_path=segments_path)

    out_df = orders_df.copy()
    out_df["risk_probability"] = np.round(probs, 6)
    out_df["predicted_risky"] = (probs >= threshold).astype(int)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    return out_df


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

    sample_order = sample_orders.iloc[1].to_dict()

    print("The risk probability is ==",predict_one(sample_order))

