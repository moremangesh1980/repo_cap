from pathlib import Path
import re
import nltk
import pandas as pd
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from collections import Counter
import math
from sentence_transformers import SentenceTransformer
import torch
import torch.nn as nn

URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", flags=re.IGNORECASE)
ORDER_REF_RE = re.compile(r"\border\s*#?ord\d+\b|#?ord\d+\b", flags=re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
WHITESPACE_RE = re.compile(r"\s+")


# Matches the exact sorted label order used during training in src/train_mlp.py
DEFAULT_LABELS: list[str] = [
    "app_or_account",
    "food_quality",
    "late_delivery",
    "payment_failure",
    "refund_status",
    "wrong_or_missing_item",
]

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_PATH = REPO_ROOT / "models" / "ticket_mlp_v1.pt"

_LEMMATIZER = WordNetLemmatizer()
_STEMMER = PorterStemmer()


def _ensure_wordnet() -> None:
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)


def _lemmatize_token(tok: str) -> str:
    lemma = _LEMMATIZER.lemmatize(tok, pos="n")
    if lemma == tok:
        lemma = _LEMMATIZER.lemmatize(tok, pos="v")
    return lemma


def clean_text(s: str) -> list[str]:
    text = "" if s is None or (isinstance(s, float) and pd.isna(s)) else str(s)
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = ORDER_REF_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    return text.split()


def preprocess(s: str) -> list[str]:
    _ensure_wordnet()
    tokens = [tok for tok in clean_text(s) if tok not in ENGLISH_STOP_WORDS]
    return [_lemmatize_token(tok) for tok in tokens]


def light_clean(text: str) -> str:
    cleaned = "" if text is None or (isinstance(text, float) and pd.isna(text)) else str(text)
    cleaned = URL_RE.sub(" ", cleaned)
    cleaned = ORDER_REF_RE.sub(" ", cleaned)
    cleaned = MENTION_RE.sub(" ", cleaned)
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def detect_text_column(df: pd.DataFrame) -> str:
    preferred = ("ticket_text", "message", "text", "description", "body", "complaint")
    lower_map = {col.lower(): col for col in df.columns}
    for name in preferred:
        if name in lower_map:
            return lower_map[name]
    obj_cols = [
        col
        for col in df.select_dtypes(include=["object", "string"]).columns
        if "id" not in col.lower()
    ]
    if not obj_cols:
        raise ValueError(f"No text column found in columns: {list(df.columns)}")
    return max(obj_cols, key=lambda c: df[c].dropna().astype(str).str.len().mean())


class TicketMLP(nn.Module):
    def __init__(
        self,
        in_features: int = 384,
        hidden_dim: int = 128,
        num_classes: int = 6,
        dropout_p: float = 0.3,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


_ROUTER_CACHE: dict[str, tuple[SentenceTransformer, TicketMLP, list[str], torch.device]] = {}


def _load_classifier(
    weights_path: str | Path = DEFAULT_WEIGHTS_PATH,
) -> tuple[SentenceTransformer, TicketMLP, list[str], torch.device]:
    resolved = Path(weights_path).resolve()
    cache_key = str(resolved)
    if cache_key in _ROUTER_CACHE:
        return _ROUTER_CACHE[cache_key]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = list(DEFAULT_LABELS)

    encoder = SentenceTransformer("all-MiniLM-L6-v2", device=str(device))
    model = TicketMLP(
        in_features=384,
        hidden_dim=128,
        num_classes=len(labels),
        dropout_p=0.3,
    ).to(device)
    state_dict = torch.load(resolved, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    bundle = (encoder, model, labels, device)
    _ROUTER_CACHE[cache_key] = bundle
    return bundle


def classify_ticket(text: str) -> tuple[str, float]:
    """Route a support ticket with Classifier 2 (all-MiniLM-L6-v2 + TicketMLP)."""
    encoder, model, labels, device = _load_classifier()
    cleaned = light_clean(text)
    embedding = encoder.encode(
        [cleaned],
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype("float32")
    assert embedding.shape == (1, 384), f"Expected shape (1, 384), got {embedding.shape}"

    with torch.no_grad():
        logits = model(torch.tensor(embedding, dtype=torch.float32, device=device))
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        confidence = float(probs[pred_idx].item())

    return labels[pred_idx], confidence

def tfidf_manual(corpus: list[list[str]], doc_index: int, term: str) -> float:
    doc = corpus[doc_index]
    if not doc:
        return 0.0
    term_count = doc.count(term)
    if term_count == 0:
        return 0.0
    tf = term_count / len(doc)
    docs_with_term = sum(1 for d in corpus if term in d)
    if docs_with_term == 0:
        return 0.0
    idf = math.log(len(corpus) / docs_with_term)
    return tf * idf


def build_matrices(
    corpus: list[list[str]],
) -> tuple[dict[str, int], list[list[int]], list[list[float]]]:
    vocab_terms = sorted({term for doc in corpus for term in doc})
    vocab = {term: idx for idx, term in enumerate(vocab_terms)}

    bow_matrix: list[list[int]] = []
    tfidf_matrix: list[list[float]] = []

    for doc_index, doc in enumerate(corpus):
        counts = Counter(doc)
        bow_row = [counts.get(term, 0) for term in vocab_terms]
        tfidf_row = [
            tfidf_manual(corpus, doc_index, term) if counts.get(term, 0) > 0 else 0.0
            for term in vocab_terms
        ]
        bow_matrix.append(bow_row)
        tfidf_matrix.append(tfidf_row)

    return vocab, bow_matrix, tfidf_matrix


def matrix_shape(matrix: list[list[int]] | list[list[float]]) -> tuple[int, int]:
    rows = len(matrix)
    cols = len(matrix[0]) if rows > 0 else 0
    return (rows, cols)


def zero_cell_pct(matrix: list[list[int]] | list[list[float]]) -> float:
    rows, cols = matrix_shape(matrix)
    total_cells = rows * cols
    if total_cells == 0:
        return 0.0
    zero_cells = sum(1 for row in matrix for value in row if value == 0)
    return (zero_cells / total_cells) * 100.0


def top_k_manual_terms(
    corpus: list[list[str]],
    doc_index: int,
    k: int = 5,
) -> list[tuple[str, float]]:
    unique_terms = sorted(set(corpus[doc_index]))
    scored = [(term, tfidf_manual(corpus, doc_index, term)) for term in unique_terms]
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:k]

def _ensure_wordnet() -> None:
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)


def _lemmatize_token(tok: str) -> str:
    lemma = _LEMMATIZER.lemmatize(tok, pos="n")
    if lemma == tok:
        lemma = _LEMMATIZER.lemmatize(tok, pos="v")
    return lemma


def clean_text(s: str) -> list[str]:
    text = "" if s is None or (isinstance(s, float) and pd.isna(s)) else str(s)
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = ORDER_REF_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    return text.split()


def preprocess(s: str) -> list[str]:
    _ensure_wordnet()
    tokens = [tok for tok in clean_text(s) if tok not in ENGLISH_STOP_WORDS]
    return [_lemmatize_token(tok) for tok in tokens]


def detect_text_column(df: pd.DataFrame) -> str:
    preferred = ("ticket_text", "message", "text", "description", "body", "complaint")
    lower_map = {col.lower(): col for col in df.columns}
    for name in preferred:
        if name in lower_map:
            return lower_map[name]
    obj_cols = [
        col for col in df.select_dtypes(include=["object", "string"]).columns
        if "id" not in col.lower()
    ]
    if not obj_cols:
        raise ValueError(f"No text column found in columns: {list(df.columns)}")
    return max(obj_cols, key=lambda c: df[c].dropna().astype(str).str.len().mean())


def find_diff_examples(tickets: list[str], limit: int = 3) -> list[tuple[str, str, str]]:
    _ensure_wordnet()
    seen: set[str] = set()
    diffs: list[tuple[str, str, str]] = []
    for ticket in tickets:
        for tok in clean_text(ticket):
            if tok in ENGLISH_STOP_WORDS or tok in seen:
                continue
            seen.add(tok)
            lemma = _lemmatize_token(tok)
            stem = _STEMMER.stem(tok)
            if lemma != stem:
                diffs.append((tok, lemma, stem))
                if len(diffs) == limit:
                    return diffs
    return diffs


def _escape_md(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def write_text_report(
    tickets: list[str],
    output_path: str | Path = "docs/text_report.md",
) -> None:
    sample = tickets[:5]
    ticket_rows = [
        f"| {_escape_md(orig)} | `{' '.join(clean_text(orig))}` |"
        for orig in sample
    ]
    diff_rows = [
        f"| `{word}` | `{lemma}` | `{stem}` |"
        for word, lemma, stem in find_diff_examples(tickets, limit=3)
    ]
    lines = [
        "# Text Cleaning & Preprocessing Report",
        "",
        "## Five Original Tickets vs. Cleaned Form",
        "",
        "| Original Ticket | Cleaned Form (`clean_text`) |",
        "| :--- | :--- |",
        *ticket_rows,
        "",
        "## Chosen Technique: Lemmatization (`WordNetLemmatizer`)",
        "",
        "| Corpus Word | Lemmatization (Chosen) | Stemming (`PorterStemmer`) |",
        "| :--- | :--- | :--- |",
        *diff_rows,
        "",
        "### Why Lemmatization Suits Care Routing",
        "",
        "- **Preserves queue-relevant distinctions:** Stemming can collapse distinct nouns and verbs onto the same truncated root, blurring whether a customer is requesting an action or reporting a failed event.",
        "- **Keeps valid dictionary words:** Returning readable base words makes keyword routing rules, error audits, and downstream LLM/RAG prompts easier to inspect and maintain.",
    ]
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raw_path = Path("data/raw/tickets.csv")
    df = pd.read_csv(raw_path)
    text_col = detect_text_column(df)
    tickets = df[text_col].fillna("").astype(str).tolist()
    # corpus = [preprocess(text) for text in df[text_col].fillna("").astype(str)]

    # df["clean_tokens"] = df[text_col].apply(clean_text)
    # df["processed_tokens"] = df[text_col].apply(preprocess)

    # print(f"Loaded {len(df)} rows from {raw_path} (text column: '{text_col}')\n")
    # for idx, row in df.head(5).iterrows():
    #     print(f"Ticket {idx + 1}: {row[text_col]}")
    #     print(f"  clean_text : {row['clean_tokens']}")
    #     print(f"  preprocess : {row['processed_tokens']}\n")

    # print("Corpus words where Lemmatization != Stemming:")
    # for word, lemma, stem in find_diff_examples(tickets, limit=3):
    #     print(f"  {word:16s} -> lemma: {lemma:16s} | stem: {stem}")

    # write_text_report(tickets)
    # print("\nSaved docs/text_report.md")
    # vocab, x_bow, x_tfidf = build_matrices(corpus)

    # print(f"Vocabulary size      : {len(vocab)}")
    # print(f"BoW matrix shape     : {matrix_shape(x_bow)}")
    # print(f"BoW zero cells       : {zero_cell_pct(x_bow):.2f}%")
    # print(f"TF-IDF matrix shape  : {matrix_shape(x_tfidf)}")
    # print(f"TF-IDF zero cells    : {zero_cell_pct(x_tfidf):.2f}%\n")

    # doc_index = next(
    #     (i for i, doc in enumerate(corpus) if "refund" in doc),
    #     next((i for i, doc in enumerate(corpus) if doc), 0),
    # )
    # target_term = "refund" if "refund" in corpus[doc_index] else corpus[doc_index][0]
    # score = tfidf_manual(corpus, doc_index, target_term)

    # print(f"Selected ticket index: {doc_index}")
    # print(f"Preprocessed tokens  : {corpus[doc_index]}")
    # print(f"Manual TF-IDF('{target_term}'): {score:.6f}\n")
    # print("Top 5 terms under tfidf_manual:")
    # for rank, (term, val) in enumerate(top_k_manual_terms(corpus, doc_index, k=5), start=1):
    #     print(f"  {rank}. {term}: {val:.6f}")
    for ticket in tickets:
        category, confidence = classify_ticket(ticket)
        print(f"{category:22s} ({confidence:.4f}) | {ticket}")

