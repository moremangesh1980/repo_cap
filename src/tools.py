import csv
import inspect
import json
import re
import sys
from pathlib import Path
from src.predict import predict_one


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import pandas as pd

from src.features import build_features
from src.rag import build_memory_store, retrieve

ORDERS_CLEAN_PATH = REPO_ROOT / "data/processed/orders_clean.csv"
CUSTOMER_SEGMENTS_PATH = REPO_ROOT / "data/processed/customer_segments.csv"
MODEL_V2_PATH = REPO_ROOT / "models/model_v2.pkl"
ORDER_ID_PATTERN = re.compile(r"^ORD\d{6}$")
RISK_THRESHOLD = 0.5


def _to_number(value: str | None) -> int | float | str | None:
    """Convert a numeric CSV string to int or float, keeping non-numeric text as-is."""
    if value is None or value.strip() == "":
        return None
    try:
        num = float(value)
    except ValueError:
        return value
    return int(num) if num.is_integer() else num



def get_order_details(order_id: str) -> dict:
    """Look up an order in data/processed/orders_clean.csv and return key fields.

    Args:
        order_id: Order identifier matching ``ORD`` followed by exactly six digits.

    Returns:
        A dictionary containing order_id, city, payment_mode,
        promised_delivery_min, actual_delivery_min, delay_min, order_value_inr,
        and membership_level, or ``{"error": ...}`` if malformed or not found.
    """
    if not isinstance(order_id, str) or not ORDER_ID_PATTERN.fullmatch(order_id):
        return {
            "error": (
                f"Malformed order_id '{order_id}'. "
                "Expected 'ORD' followed by exactly six digits."
            )
        }

    if not ORDERS_CLEAN_PATH.exists():
        return {"error": f"Orders file not found at '{ORDERS_CLEAN_PATH}'."}

    with ORDERS_CLEAN_PATH.open(mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("order_id") == order_id:
                promised = _to_number(row.get("promised_delivery_min"))
                actual = _to_number(row.get("actual_delivery_min"))
                delay = _to_number(row.get("delay_min"))
                if delay is None and promised is not None and actual is not None:
                    delay = actual - promised

                return {
                    "order_id": row["order_id"],
                    "city": row.get("city"),
                    "payment_mode": row.get("payment_mode"),
                    "promised_delivery_min": promised,
                    "actual_delivery_min": actual,
                    "delay_min": delay,
                    "order_value_inr": _to_number(row.get("order_value_inr")),
                    "membership_level": row.get("membership_level"),
                }

    return {"error": f"Order '{order_id}' not found."}


def _load_clean_order_row(order_id: str) -> dict | None:
    """Load the full cleaned order row (excluding refund_requested) by ID."""
    with ORDERS_CLEAN_PATH.open(mode="r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("order_id") == order_id:
                return {
                    k: _to_number(v)
                    for k, v in row.items()
                    if k != "refund_requested"
                }
    return None

def _lookup_customer_segment(customer_id: str | None) -> str | None:
    """Look up a customer's segment from customer_segments.csv."""
    if not customer_id or not CUSTOMER_SEGMENTS_PATH.exists():
        return None
    with CUSTOMER_SEGMENTS_PATH.open(mode="r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("customer_id") == customer_id:
                return row.get("segment") or row.get("customer_segment")
    return None


def check_delay_compensation(order_id: str) -> dict:
    """Apply policy P01 to an order's delay and return compensation details.

    Policy P01 rules:
    - delay_min >= 60: INR 100
    - delay_min >= 30: INR 50
    - otherwise: INR 0

    Args:
        order_id: Order identifier matching ``ORD`` followed by exactly six digits.

    Returns:
        A dictionary containing order_id, delay_min, compensation_inr, and
        policy_id (``"P01"``), or ``{"error": ...}`` if lookup fails.
    """
    details = get_order_details(order_id)
    if "error" in details:
        return details

    delay_min = details.get("delay_min")
    if delay_min is None:
        return {"error": f"delay_min is missing for order '{order_id}'."}

    if delay_min >= 60:
        amount_inr = 100
    elif delay_min >= 30:
        amount_inr = 50
    else:
        amount_inr = 0

    return {
        "order_id": details["order_id"],
        "delay_min": delay_min,
        "compensation_inr": amount_inr,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id: str) -> dict:
    """Build Part A features for an order and score refund risk with model_v2.

    Args:
        order_id: Order identifier matching ``ORD`` followed by exactly six digits.

    Returns:
        A dictionary containing order_id, risk_probability, risk_threshold, and
        is_high_risk (True when risk_probability >= RISK_THRESHOLD), or
        ``{"error": ...}`` if the ID is invalid, missing, or the model file
        does not exist.
    """
    if not isinstance(order_id, str) or not ORDER_ID_PATTERN.fullmatch(order_id):
        return {
            "error": (
                f"Malformed order_id '{order_id}'. "
                "Expected 'ORD' followed by exactly six digits."
            )
        }

    if not ORDERS_CLEAN_PATH.exists():
        return {"error": f"Orders file not found at '{ORDERS_CLEAN_PATH}'."}

    order_row = _load_clean_order_row(order_id)
    if order_row is None:
        return {"error": f"Order '{order_id}' not found."}

    if not MODEL_V2_PATH.exists():
        return {"error": f"Model file not found at '{MODEL_V2_PATH}'."}

    segment = _lookup_customer_segment(order_row.get("customer_id"))
    if segment is not None:
        order_row["segment"] = segment

    input_df = pd.DataFrame([{**order_row, "refund_requested": 0}])
    features = build_features(input_df).drop(columns=["refund_requested"], errors="ignore")

 
    loaded = joblib.load(MODEL_V2_PATH)
    feature_cols = None
    if isinstance(loaded, dict):
        model = next(
            (v for v in loaded.values() if hasattr(v, "predict_proba")),
            None,
        )
        if model is None:
            return {
                "error": (
                    f"No estimator with predict_proba found in '{MODEL_V2_PATH}'. "
                    f"Available keys: {list(loaded.keys())}"
                )
            }
        feature_cols = (
            loaded.get("features")
            or loaded.get("feature_columns")
            or loaded.get("feature_names")
            or loaded.get("columns")
        )
    else:
        model = loaded

    if feature_cols is not None:
        features = features.reindex(columns=feature_cols, fill_value=0)
    elif hasattr(model, "feature_names_in_"):
        features = features.reindex(columns=model.feature_names_in_, fill_value=0)

    _bmap = {"true": 1.0, "false": 0.0, "yes": 1.0, "no": 0.0}
    for _col in features.columns:
        if str(features[_col].dtype) in ("object", "string", "str"):
            _m = features[_col].astype(str).str.strip().str.lower().map(_bmap)
            features[_col] = pd.to_numeric(features[_col], errors="coerce").fillna(_m).fillna(0.0)
        elif features[_col].dtype == "bool":
            features[_col] = features[_col].astype(float)
    features = features.astype(float)
    risk_prob = float(model.predict_proba(features)[0][1])

    
    if isinstance(loaded, dict) and "model" in loaded:
        model = loaded["model"]
        feature_cols = loaded.get("features") or loaded.get("feature_columns")
        if feature_cols:
            features = features.reindex(columns=feature_cols, fill_value=0)
    else:
        model = loaded
        if hasattr(model, "feature_names_in_"):
            features = features.reindex(columns=model.feature_names_in_, fill_value=0)

    bool_map = {"true": 1.0, "false": 0.0, "yes": 1.0, "no": 0.0}
    for col in features.columns:
        if features[col].dtype == "object":
            mapped = (
                features[col]
                .astype(str)
                .str.strip()
                .str.lower()
                .map(bool_map)
            )
            numeric = pd.to_numeric(features[col], errors="coerce")
            features[col] = numeric.fillna(mapped).fillna(0.0)
        elif features[col].dtype == "bool":
            features[col] = features[col].astype(float)

    features = features.astype(float)


    return {
        "order_id": order_id,
        "risk_probability": risk_prob,
        "risk_threshold": RISK_THRESHOLD,
        "is_high_risk": risk_prob >= RISK_THRESHOLD,
    }


def search_policy(query: str) -> dict:
    """Retrieve the top-3 matching policy passages using Part D retrieval.

    Args:
        query: Natural-language policy question or keywords.

    Returns:
        A dictionary containing the query and a ``results`` list of up to
        three retrieved policy matches, or ``{"error": ...}`` if query is empty.
    """
    if not isinstance(query, str) or not query.strip():
        return {"error": "query must be a non-empty string."}

    cleaned = query.strip()
    params = inspect.signature(retrieve).parameters
    kwargs = {}
    if "store" in params:
        from src.rag import _get_model, chunk_by_section, embed_chunks, load_policies, load_store

        store = None
        for candidate in (
            REPO_ROOT / "data/processed/policy_store.json",
            REPO_ROOT / "data/processed/rag_store.json",
            REPO_ROOT / "data/processed/vector_store.json",
        ):
            if candidate.exists():
                store = load_store(candidate)
                break
        if store is None:
            policies = load_policies()
            chunks = chunk_by_section(policies)
            embeddings = embed_chunks(chunks, _get_model())
            store = build_memory_store(chunks, embeddings)
        kwargs["store"] = store
    if "top_k" in params:
        kwargs["top_k"] = 3
    elif "k" in params:
        kwargs["k"] = 3

    hits = list(retrieve(cleaned, **kwargs))[:3]
    return {
        "query": cleaned,
        "results": hits,
    }


def main() -> None:
    """Run sample calls for all four tool functions in src/tools.py."""
    sample_order_id = "ORD001627"
    sample_query = "compensation for late delivery delay policy P01"

    outputs = {
        "get_order_details": get_order_details(sample_order_id),
        "check_delay_compensation": check_delay_compensation(sample_order_id),
        "predict_refund_risk": predict_refund_risk(sample_order_id),
        "search_policy": search_policy(sample_query),
    }

    for tool_name, result in outputs.items():
        print(f"\n=== {tool_name} ===")
        print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
