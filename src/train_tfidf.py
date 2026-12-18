from pathlib import Path
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

try:
    from src.text import detect_text_column, preprocess
except ImportError:
    from text import detect_text_column, preprocess


def main() -> None:
    df = pd.read_csv(Path("data/raw/tickets.csv"))
    text_col = detect_text_column(df)
    target_col = "category"

    df = df.dropna(subset=[target_col]).copy()
    X = df[text_col].fillna("").astype(str)
    y = df[target_col].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    tokenizer=preprocess,
                    preprocessor=None,
                    lowercase=False,
                    token_pattern=None,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    labels = sorted(y.unique().tolist())
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    macro_f1 = f1_score(y_test, y_pred, labels=labels, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    metric_rows = [
        (
            f"| `{label}` "
            f"| `{report_dict[label]['precision']:.4f}` "
            f"| `{report_dict[label]['recall']:.4f}` "
            f"| `{report_dict[label]['f1-score']:.4f}` "
            f"| `{int(report_dict[label]['support'])}` |"
        )
        for label in labels
    ]

    cm_header = "| Actual \\ Predicted | " + " | ".join(f"`{lbl}`" for lbl in labels) + " |"
    cm_sep = "| :--- | " + " | ".join(":---:" for _ in labels) + " |"
    cm_rows = [
        f"| `{row_label}` | " + " | ".join(f"`{int(val)}`" for val in row) + " |"
        for row_label, row in zip(labels, cm)
    ]

    md_section = "\n".join(
        [
            "",
            "## Classifier 1: TF-IDF + Logistic Regression",
            "",
            f"- **Split:** 80/20 stratified on `{target_col}` (`random_state=42`, "
            f"train = `{len(X_train)}`, test = `{len(X_test)}`)",
            f"- **Macro-F1:** `{macro_f1:.4f}`",
            "",
            "### Per-Class Classification Metrics",
            "",
            "| Category | Precision | Recall | F1-Score | Support |",
            "| :--- | :---: | :---: | :---: | :---: |",
            *metric_rows,
            "",
            f"### Confusion Matrix ({len(labels)} x {len(labels)})",
            "",
            cm_header,
            cm_sep,
            *cm_rows,
            "",
        ]
    )

    print(md_section)

    model_path = Path("models/ticket_tfidf_v1.pkl")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as f:
        pickle.dump(pipeline, f)
    print(f"Saved fitted pipeline to {model_path}")

    report_path = Path("docs/text_report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("a", encoding="utf-8") as f:
        f.write(md_section)
    print(f"Appended evaluation report to {report_path}")


if __name__ == "__main__":
    main()
