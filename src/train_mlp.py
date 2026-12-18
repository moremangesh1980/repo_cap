from pathlib import Path
import random
import re
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from src.text import detect_text_column
except ImportError:
    from text import detect_text_column

URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", flags=re.IGNORECASE)
ORDER_REF_RE = re.compile(r"\border\s*#?ord\d+\b|#?ord\d+\b", flags=re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
WHITESPACE_RE = re.compile(r"\s+")


def light_clean(text: str) -> str:
    """Remove noise (URLs, order IDs, mentions) while keeping natural grammar for MiniLM."""
    cleaned = "" if text is None or (isinstance(text, float) and pd.isna(text)) else str(text)
    cleaned = URL_RE.sub(" ", cleaned)
    cleaned = ORDER_REF_RE.sub(" ", cleaned)
    cleaned = MENTION_RE.sub(" ", cleaned)
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TicketMLP(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int, num_classes: int, dropout_p: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(Path("data/raw/tickets.csv"))
    text_col = detect_text_column(df)
    target_col = "category"

    df = df.dropna(subset=[target_col]).copy()
    texts = [light_clean(t) for t in df[text_col].fillna("").astype(str)]
    y_raw = df[target_col].astype(str)

    labels = sorted(y_raw.unique().tolist())
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    y_indices = np.array([label_to_idx[lbl] for lbl in y_raw], dtype=np.int64)

    encoder = SentenceTransformer("all-MiniLM-L6-v2", device=str(device))
    embeddings = encoder.encode(
        texts,
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)

    assert embeddings.ndim == 2 and embeddings.shape[1] == 384, (
        f"Expected 384 embedding columns, got shape {embeddings.shape}"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        embeddings,
        y_indices,
        test_size=0.2,
        random_state=42,
        stratify=y_indices,
    )

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    learning_rate = 1e-3
    weight_decay = 1e-4
    dropout_p = 0.3
    epochs = 120

    model = TicketMLP(
        in_features=384,
        hidden_dim=128,
        num_classes=len(labels),
        dropout_p=dropout_p,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    loss_rows: list[str] = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()          # 1. clear gradients
            logits = model(batch_x)        # 2. forward pass (raw logits)
            loss = criterion(logits, batch_y)  # 3. loss against integer class indices
            loss.backward()                # 4. backward pass
            optimizer.step()               # 5. parameter update

            running_loss += loss.item() * batch_x.size(0)
            total_samples += batch_x.size(0)

        epoch_loss = running_loss / total_samples
        if epoch % 10 == 0:
            loss_rows.append(f"| `{epoch}` | `{epoch_loss:.6f}` |")

    model.eval()
    with torch.no_grad():
        test_tensor = torch.tensor(X_test, dtype=torch.float32, device=device)
        test_logits = model(test_tensor)
        y_pred = torch.argmax(test_logits, dim=1).cpu().numpy()

    idx_range = list(range(len(labels)))
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=idx_range,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    macro_f1 = f1_score(y_test, y_pred, labels=idx_range, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=idx_range)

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
            "## Classifier 2: `all-MiniLM-L6-v2` Embeddings + PyTorch MLP",
            "",
            f"- **Embedding shape:** `{embeddings.shape}` (verified `384` columns)",
            f"- **Split:** 80/20 stratified on `{target_col}` (`random_state=42`, "
            f"train = `{len(X_train)}`, test = `{len(X_test)}`)",
            f"- **Architecture:** `Linear(384, 128) -> ReLU -> Dropout({dropout_p}) -> Linear(128, {len(labels)})`",
            f"- **Loss & Optimizer:** `nn.CrossEntropyLoss` on raw logits + `Adam(lr={learning_rate}, weight_decay={weight_decay})` for `{epochs}` epochs",
            "- **Regularization:** Dropout (`p=0.3`) combined with L2 weight decay (`1e-4`) prevents the 128-unit hidden layer from memorizing individual 384-D embedding coordinates across ~720 training tickets.",
            f"- **Macro-F1:** `{macro_f1:.4f}`",
            "",
            "### Training Loss (Every 10 Epochs)",
            "",
            "| Epoch | Training Loss |",
            "| :---: | :---: |",
            *loss_rows,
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

    weights_path = Path("models/ticket_mlp_v1.pt")
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), weights_path)
    print(f"Saved network weights to {weights_path}")

    report_path = Path("docs/text_report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("a", encoding="utf-8") as f:
        f.write(md_section)
    print(f"Appended Classifier 2 report to {report_path}")


if __name__ == "__main__":
    main()
