from pathlib import Path
import joblib
import pickle
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from sklearn.model_selection import (
    GridSearchCV,
    cross_val_score,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler



def evaluate_threshold_costs(
    champion_estimator,
    X_test,
    y_test,
    thresholds=(0.2, 0.3, 0.4, 0.5),
    fp_cost: int = 15,
    fn_cost: int = 120,
):
    """Evaluate champion model at multiple probability thresholds using INR cost model."""
    y_prob = champion_estimator.predict_proba(X_test)[:, 1]
    rows = []

    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        total_cost = int(fp * fp_cost + fn * fn_cost)

        rows.append(
            {
                "Threshold": thresh,
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
                "Precision": round(float(precision), 4),
                "Recall": round(float(recall), 4),
                "F1": round(float(f1), 4),
                "Total Cost (INR)": total_cost,
            }
        )

    cost_df = pd.DataFrame(rows)
    print("\n=== Champion Threshold & Cost Analysis (FP = INR 15, FN = INR 120) ===")
    print(cost_df.to_markdown(index=False))

    best_row = cost_df.loc[cost_df["Total Cost (INR)"].idxmin()]
    best_threshold = float(best_row["Threshold"])
    min_cost = int(best_row["Total Cost (INR)"])

    print(
        f"\nCheapest Threshold: {best_threshold} "
        f"(Total Test Cost = INR {min_cost:,})"
    )
    return cost_df, best_threshold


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


def compare_models(X_train, X_test, y_train, y_test):
    """Train Logistic Regression, Random Forest (oob_score=True), and XGBoost,
    and evaluate test metrics, 5-fold stratified CV ROC AUC, and overfitting gap."""
    models = {
        "Logistic Regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(random_state=42, max_iter=1000)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            oob_score=True,
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    comparison_rows = []
    overfit_rows = []

    for name, clf in models.items():
        # 1. 5-fold stratified CV ROC AUC on training set only
        cv_scores = cross_val_score(
            clf, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
        )
        cv_mean = float(np.mean(cv_scores))
        cv_std = float(np.std(cv_scores))

        # 2. Fit on full training set
        clf.fit(X_train, y_train)

        # 3. Training set ROC AUC (to measure train-vs-CV overfitting gap)
        train_prob = clf.predict_proba(X_train)[:, 1]
        train_auc = float(roc_auc_score(y_train, train_prob))
        gap = train_auc - cv_mean

        # 4. Held-out test set metrics
        test_pred = clf.predict(X_test)
        test_prob = clf.predict_proba(X_test)[:, 1]

        precision = float(precision_score(y_test, test_pred, zero_division=0))
        recall = float(recall_score(y_test, test_pred, zero_division=0))
        f1 = float(f1_score(y_test, test_pred, zero_division=0))
        test_auc = float(roc_auc_score(y_test, test_prob))

        # Optional OOB score print for Random Forest
        if name == "Random Forest":
            print(f"Random Forest OOB Accuracy Score: {clf.oob_score_:.4f}")

        comparison_rows.append(
            {
                "Model": name,
                "Test Precision": f"{precision:.4f}",
                "Test Recall": f"{recall:.4f}",
                "Test F1": f"{f1:.4f}",
                "Test ROC AUC": f"{test_auc:.4f}",
                "5-Fold CV ROC AUC (Mean ± SD)": f"{cv_mean:.4f} ± {cv_std:.4f}",
            }
        )

        overfit_rows.append(
            {
                "Model": name,
                "Train ROC AUC": f"{train_auc:.4f}",
                "CV ROC AUC (Mean)": f"{cv_mean:.4f}",
                "Gap (Train - CV)": f"{gap:+.4f}",
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)
    overfit_df = pd.DataFrame(overfit_rows)

    print("\n=== Model Comparison Table (Test Set & 5-Fold Stratified CV) ===")
    print(comparison_df.to_markdown(index=False))

    print("\n=== Overfitting Analysis (Train ROC AUC vs. 5-Fold CV ROC AUC) ===")
    print(overfit_df.to_markdown(index=False))

    return comparison_df, overfit_df

def tune_and_select_champion(X_train, X_test, y_train, y_test):
    """Tune Random Forest (GridSearchCV) and XGBoost (RandomizedSearchCV),
    evaluate on test set, and select champion by CV score."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring_metric = "roc_auc"

    # 1. GridSearchCV for Random Forest (3 x 3 x 2 = 18 combinations)
    # 1. GridSearchCV for Random Forest (3 x 3 x 3 = 27 combinations)
        # 1. GridSearchCV for Random Forest (3 x 3 x 3 = 27 combinations)
    rf_param_grid = {
        "n_estimators": (100, 200, 300),
        "max_depth": (4, 6, 10),
        "min_samples_leaf": (2, 5, 15),
    }

    # 2. RandomizedSearchCV for XGBoost (fixed n_iter = 15 combinations)
    xgb_param_dist = {
        "n_estimators": (100, 200, 300, 400),
        "max_depth": (2, 3, 4, 6),
        "learning_rate": (0.01, 0.03, 0.05, 0.1),
        "subsample": (0.7, 0.8, 0.9, 1.0),
        "colsample_bytree": (0.7, 0.8, 0.9, 1.0),
        "min_child_weight": (1, 3, 5, 10),
    }

 

    rf_grid = GridSearchCV(
        estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
        param_grid=rf_param_grid,
        cv=cv,
        scoring=scoring_metric,
        n_jobs=-1,
        refit=True,
    )
    rf_grid.fit(X_train, y_train)
    rf_n_combos = len(rf_grid.cv_results_["params"])

    # 2. RandomizedSearchCV for XGBoost (fixed n_iter = 15 combinations)
    xgb_param_dist = {
        "n_estimators": (100, 200, 300, 400),
        "max_depth": (2, 3, 4, 6),
        "learning_rate": (0.01, 0.03, 0.05, 0.1),
        "subsample": (0.7, 0.8, 0.9, 1.0),
        "colsample_bytree": (0.7, 0.8, 0.9, 1.0),
        "min_child_weight": (1, 3, 5, 10),
    }

    xgb_random = RandomizedSearchCV(
        estimator=XGBClassifier(
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
        param_distributions=xgb_param_dist,
        n_iter=15,
        cv=cv,
        scoring=scoring_metric,
        random_state=42,
        n_jobs=-1,
        refit=True,
    )
    xgb_random.fit(X_train, y_train)
    xgb_n_combos = len(xgb_random.cv_results_["params"])

    # 3. Also compute 5-fold CV ROC AUC for Logistic Regression to compare all candidates fairly
    logreg_pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(random_state=42, max_iter=1000)),
        ]
    )
    logreg_grid = GridSearchCV(
        estimator=logreg_pipe,
        param_grid={"model__C": [0.01, 0.1, 1.0, 10.0]},
        cv=cv,
        scoring=scoring_metric,
        n_jobs=-1,
        refit=True,
    )
    logreg_grid.fit(X_train, y_train)

    # 4. Report search combinations & best_params_
    print("\n=== Hyperparameter Search Summary ===")
    print(f"Scoring Metric: {scoring_metric}")
    print(f"Random Forest (GridSearchCV) combinations evaluated: {rf_n_combos}")
    print(f"Random Forest best_params_: {rf_grid.best_params_}")
    print(f"Random Forest Best 5-Fold CV ROC AUC: {rf_grid.best_score_:.4f}\n")

    print(f"XGBoost (RandomizedSearchCV) combinations evaluated: {xgb_n_combos}")
    print(f"XGBoost best_params_: {xgb_random.best_params_}")
    print(f"XGBoost Best 5-Fold CV ROC AUC: {xgb_random.best_score_:.4f}\n")

    print(f"Logistic Regression best_params_: {logreg_grid.best_params_}")
    print(f"Logistic Regression Best 5-Fold CV ROC AUC: {logreg_grid.best_score_:.4f}")

    # 5. Evaluate best_estimator_ of each tuned model on the held-out test set
    candidates = {
        "Tuned Random Forest": (rf_grid.best_score_, rf_grid.best_estimator_),
        "Tuned XGBoost": (xgb_random.best_score_, xgb_random.best_estimator_),
        "Tuned Logistic Regression": (logreg_grid.best_score_, logreg_grid.best_estimator_),
    }

    rows = []
    for name, (cv_score, estimator) in candidates.items():
        y_pred = estimator.predict(X_test)
        y_prob = estimator.predict_proba(X_test)[:, 1]
        rows.append(
            {
                "Model": name,
                "5-Fold CV ROC AUC": round(float(cv_score), 4),
                "Test Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "Test Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "Test F1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "Test ROC AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
            }
        )

    results_df = pd.DataFrame(rows)
    print("\n=== Tuned Models: 5-Fold CV vs. Test Set Metrics ===")
    print(results_df.to_markdown(index=False))

    # 6. Pick the champion strictly by highest 5-fold cross-validated score (not test score)
    champion_name = max(candidates.keys(), key=lambda k: candidates[k][0])
    champion_cv_score, champion_estimator = candidates[champion_name]

    print(
        f"\nChampion Model (selected strictly by highest 5-Fold CV ROC AUC): "
        f"{champion_name} (CV ROC AUC = {champion_cv_score:.4f})"
    )

    # Save champion model + feature columns for downstream inference
    Path("models").mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_name": champion_name,
            "estimator": champion_estimator,
            "feature_columns": X_train.columns.tolist(),
            "cv_roc_auc": float(champion_cv_score),
        },
        "models/champion_model.pkl",
    )
    print("Saved champion model to models/champion_model.pkl")

    return results_df, champion_name, champion_estimator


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

DATA_PATH = Path("data/processed/orders_model.csv")
REPORT_PATH = Path("docs/modelling_report.md")
TARGET_COL = "refund_requested"
DROP_COLS = ["order_id", "customer_id", "order_date", "order_ts"]


def load_and_split(data_path: Path):
    df = pd.read_csv(data_path)
    y = df[TARGET_COL].astype(int)
    cols_to_drop = [c for c in [TARGET_COL, *DROP_COLS] if c in df.columns]
    X = df.drop(columns=cols_to_drop)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    cat_cols = X_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    if "segment" in X_train.columns and "segment" not in cat_cols:
        cat_cols.append("segment")
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )


def process_l2_l1_Regression():
    X_train, X_test, y_train, y_test = load_and_split(DATA_PATH)
    preprocessor = build_preprocessor(X_train)

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    feature_names = np.array(
        [name.split("__", 1)[-1] for name in preprocessor.get_feature_names_out()]
    )

    # Comparable regularization strength (C = 0.1; lower C = stronger penalty).
    # Use solver="liblinear" for both so L1 and L2 are compared under the exact
    # same solver (the default "lbfgs" raises ValueError for L1).
    reg_c = 0.1
    solver_name = "liblinear"

    logreg_l2 = LogisticRegression(
        penalty="l2", C=reg_c, solver=solver_name, max_iter=1000, random_state=42
    )
    logreg_l1 = LogisticRegression(
        penalty="l1", C=reg_c, solver=solver_name, max_iter=1000, random_state=42
    )
    logreg_l2.fit(X_train_proc, y_train)
    logreg_l1.fit(X_train_proc, y_train)

    coef_l2 = logreg_l2.coef_.ravel()
    coef_l1 = logreg_l1.coef_.ravel()

    l2_zero_count = int(np.sum(coef_l2 == 0.0))
    l1_zero_mask = coef_l1 == 0.0
    l1_zero_count = int(np.sum(l1_zero_mask))
    l1_removed_features = feature_names[l1_zero_mask].tolist()

    # Random Forest with out-of-bag validation
    rf = RandomForestClassifier(
        n_estimators=300,
        oob_score=True,
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(X_train_proc, y_train)
    oob_score = float(rf.oob_score_)

    # Top 10 features by impurity (MDI) importance
    mdi_series = pd.Series(rf.feature_importances_, index=feature_names)
    top10 = mdi_series.sort_values(ascending=False).head(10)
    top10_names = top10.index.tolist()
    top10_indices = [int(np.where(feature_names == f)[0][0]) for f in top10_names]

    # Permutation importance on the held-out test set using ROC-AUC (reporting only)
    perm = permutation_importance(
        rf,
        X_test_proc,
        y_test,
        scoring="roc_auc",
        n_repeats=20,
        random_state=42,
        n_jobs=-1,
    )

    top10_df = pd.DataFrame(
        {
            "feature": top10_names,
            "impurity_importance": [round(float(top10[f]), 6) for f in top10_names],
            "perm_roc_auc_mean": [round(float(perm.importances_mean[i]), 6) for i in top10_indices],
            "perm_roc_auc_std": [round(float(perm.importances_std[i]), 6) for i in top10_indices],
        }
    )

    no_signal = top10_df.loc[
        top10_df["perm_roc_auc_mean"] <= 0.0, "feature"
    ].tolist()

    removed_text = ", ".join(f"`{f}`" for f in l1_removed_features) if l1_removed_features else "None"
    no_signal_text = (
        ", ".join(f"`{f}`" for f in no_signal)
        if no_signal
        else "None strictly <= 0.0 (check features whose mean minus std crosses zero)."
    )

    lines = [
        "\n## Regularization and Interpretation\n",
        f"- **Solver and regularization strength**: `solver=\"{solver_name}\"`, `C={reg_c}` "
        "(used because default `lbfgs` raises an error with `penalty=\"l1\"`).",
        f"- **Exact zero coefficients (L2)**: {l2_zero_count} / {len(feature_names)}",
        f"- **Exact zero coefficients (L1)**: {l1_zero_count} / {len(feature_names)}",
        f"- **Features removed by L1**: {removed_text}",
        f"- **Random Forest OOB score (accuracy)**: {oob_score:.4f}\n",
        "### Top 10 Random Forest Features (Impurity vs. Test-Set ROC-AUC Permutation Importance)\n",
        "| Rank | Feature | Impurity Importance | Test Permutation ROC-AUC (Mean ± Std) |",
        "| ---: | :--- | ---: | ---: |",
    ]
    for rank, row in enumerate(top10_df.itertuples(index=False), start=1):
        lines.append(
            f"| {rank} | `{row.feature}` | {row.impurity_importance:.6f} | "
            f"{row.perm_roc_auc_mean:.6f} ± {row.perm_roc_auc_std:.6f} |"
        )

    lines.extend(
        [
            "",
            f"- **Top-10 features carrying no real signal (`perm_roc_auc_mean <= 0`)**: {no_signal_text}",
            "- **Note**: Permutation importance is reported on `X_test` strictly for diagnostics; "
            "no feature selection or model tuning is performed from it.",
        ]
    )

    section = "\n".join(lines) + "\n"
    print(section)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write(section)

DATA_PATH = Path("data/processed/orders_model.csv")
REPORT_PATH = Path("docs/modelling_report.md")
TARGET_COL = "refund_requested"
DROP_COLS = ["order_id", "customer_id", "order_date", "order_ts"]
RISK_THRESHOLD = 0.20  # Replace with your chosen cost-optimal RISK_THRESHOLD
GROUPS = ("Metro", "Tier-2")

def fairness_check():
    df = pd.read_csv(DATA_PATH)
    y = df[TARGET_COL].astype(int)
    X = df.drop(columns=[c for c in [TARGET_COL, *DROP_COLS] if c in df.columns])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    cat_cols = X_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    if "segment" in X_train.columns and "segment" not in cat_cols:
        cat_cols.append("segment")
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    # Replace with your loaded champion model if saved as a pickle/joblib artifact
    
    artifact_path = Path("models/champion_model.pkl")
    try:
        artifact = joblib.load(artifact_path)
    except Exception:
        with artifact_path.open("rb") as f:
            artifact = pickle.load(f)

    if isinstance(artifact, dict):
        # Grab the saved estimator object regardless of key name ("model", "estimator", "pipeline", etc.)
        champion = next(
            v for v in artifact.values() if hasattr(v, "predict_proba")
        )
        saved_prep = next(
            (v for v in artifact.values() if hasattr(v, "transform") and not hasattr(v, "predict_proba")),
            None,
        )
    else:
        champion = artifact
        saved_prep = None
    champion.fit(X_train_proc, y_train)

    y_prob = champion.predict_proba(X_test_proc)[:, 1]
    y_pred = (y_prob >= RISK_THRESHOLD).astype(int)

    # Recover city_tier from X_test directly or from one-hot columns
    if "city_tier" in X_test.columns:
        city_tier = X_test["city_tier"].astype(str).to_numpy()
    else:
        city_tier = np.where(
            X_test["city_tier_Metro"] == 1,
            "Metro",
            np.where(X_test["city_tier_Tier-2"] == 1, "Tier-2", "Other"),
        )

    metrics = {}
    for g in GROUPS:
        mask = city_tier == g
        yt = y_test.to_numpy()[mask]
        yp = y_pred[mask]
        metrics[g] = {
            "n": int(mask.sum()),
            "positives": int(yt.sum()),
            "pred_risky_rate": float(yp.mean()),
            "recall": float(recall_score(yt, yp, zero_division=0)),
            "precision": float(precision_score(yt, yp, zero_division=0)),
        }

    m, t = metrics["Metro"], metrics["Tier-2"]
    dp_gap = abs(m["pred_risky_rate"] - t["pred_risky_rate"])
    rec_gap = abs(m["recall"] - t["recall"])
    prec_gap = abs(m["precision"] - t["precision"])

    lines = [
        f"\n## Fairness Check (`city_tier`: Metro vs. Tier-2 at `RISK_THRESHOLD = {RISK_THRESHOLD}`)\n",
        "| Group | Test Orders (`n`) | Positive Orders | Predicted Risky Share (DP) | Recall (TPR) | Precision (PPV) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| `Metro` | {m['n']} | {m['positives']} | {m['pred_risky_rate']:.4f} | {m['recall']:.4f} | {m['precision']:.4f} |",
        f"| `Tier-2` | {t['n']} | {t['positives']} | {t['pred_risky_rate']:.4f} | {t['recall']:.4f} | {t['precision']:.4f} |",
        f"| **Absolute Gap** | — | — | **{dp_gap:.4f}** | **{rec_gap:.4f}** | **{prec_gap:.4f}** |",
        "",
        "- **Sample-size caveat**: Treat all gaps as **indicative only** because `Tier-2` has only about 18 positive test orders, meaning a single flipped prediction moves recall by roughly `1 / 18 ≈ 0.056` (5.6 percentage points).",
    ]

    report_block = "\n".join(lines) + "\n"
    print(report_block)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("a", encoding="utf-8") as f:
        f.write(report_block)


if __name__ == "__main__":
# === Stratified Train/Test Split Summary ===
# Train (80%): total=3200 | class_0=2858 | class_1=342 | refund_rate=10.688%
# Test (20%): total=800 | class_0=715 | class_1=85 | refund_rate=10.625%

# === Dummy 'Always No Refund' Baseline ===
# Test Accuracy: 0.8938 (89.375%)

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

    # A model that always predicts "no refund" achieves an accuracy of 89.375% (\(715 / 800\) orders) on the test set.

    # Why Accuracy Is a Poor Measure Here
     # Because only ~10.6% of orders result in a refund, a trivial model that 
    #  blindly predicts "no refund" for every order achieves nearly 90% accuracy
    # while failing to detect a single actual refund request (0% recall). 
    X_train, X_test, y_train, y_test = load_and_split_data()
    # evaluate_baseline_and_logreg(X_train, X_test, y_train, y_test)
    # compare_models(X_train, X_test, y_train, y_test)
    results_df, champion_name, champion_estimator = tune_and_select_champion(X_train, X_test, y_train, y_test)
    cost_df, best_threshold = evaluate_threshold_costs(champion_estimator,X_test,y_test)
    # process_l2_l1_Regression()
    RISK_THRESHOLD = best_threshold
    fairness_check()

