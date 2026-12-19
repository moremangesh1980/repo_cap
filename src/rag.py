from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_POLICY_PATH = Path("data/raw/policies.md")
DEFAULT_REPORT_PATH = Path("docs/rag_report.md")
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
POLICY_IDS = [f"P{i:02d}" for i in range(1, 13)]
DEFAULT_STORE_PATH = Path("data/processed/policy_store.txt")
RECORD_SEPARATOR = "---"
_MODEL_CACHE: dict[str, SentenceTransformer] = {}


def _get_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load and reuse the SentenceTransformer model across calls."""
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]

@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    policy_id: str | None
    text: str
    start: int
    end: int


def load_policies(path: str | Path = DEFAULT_POLICY_PATH) -> str:
    """Read the raw policy handbook markdown without modifying it."""
    return Path(path).read_text(encoding="utf-8")


def _find_standalone_id(text_upper: str, policy_id: str) -> int:
    """Return the first standalone index of policy_id (e.g., P01), or -1."""
    search_from = 0
    id_len = len(policy_id)

    while True:
        pos = text_upper.find(policy_id, search_from)
        if pos == -1:
            return -1

        before = text_upper[pos - 1] if pos > 0 else " "
        after = text_upper[pos + id_len] if pos + id_len < len(text_upper) else " "
        if not before.isalnum() and not after.isalnum():
            return pos

        search_from = pos + 1


def _find_policy_boundaries(text: str) -> list[tuple[str, int]]:
    """Find line start offsets for P01 to P12 in document order without regex."""
    text_upper = text.upper()
    boundaries: list[tuple[str, int]] = []

    for policy_id in POLICY_IDS:
        pos = _find_standalone_id(text_upper, policy_id)
        if pos != -1:
            line_start = text.rfind("\n", 0, pos) + 1
            boundaries.append((policy_id, line_start))

    boundaries.sort(key=lambda item: item[1])
    return boundaries


def chunk_by_section(text: str) -> list[Chunk]:
    """Split the handbook into one chunk per policy section (P01 to P12)."""
    boundaries = _find_policy_boundaries(text)
    chunks: list[Chunk] = []

    for idx, (policy_id, start) in enumerate(boundaries):
        end = boundaries[idx + 1][1] if idx + 1 < len(boundaries) else len(text)
        section_text = text[start:end].strip()

        if policy_id not in section_text[:30].upper():
            section_text = f"{policy_id}: {section_text}"

        chunks.append(
            Chunk(
                chunk_id=f"sec_{policy_id}",
                policy_id=policy_id,
                text=section_text,
                start=start,
                end=start + len(section_text),
            )
        )

    return chunks


def chunk_fixed_size(text: str, chunk_size: int = 200) -> list[Chunk]:
    """Slice the full handbook text into non-overlapping fixed character windows."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    chunks: list[Chunk] = []
    for idx, start in enumerate(range(0, len(text), chunk_size), start=1):
        end = min(start + chunk_size, len(text))
        chunks.append(
            Chunk(
                chunk_id=f"fix_{idx:03d}",
                policy_id=None,
                text=text[start:end],
                start=start,
                end=end,
            )
        )
    return chunks


def embed_chunks(
    chunks: list[Chunk],
    model: SentenceTransformer,
) -> np.ndarray:
    """Embed chunk texts with all-MiniLM-L6-v2 and assert 384 columns."""
    texts = [chunk.text for chunk in chunks]
    matrix = np.asarray(
        model.encode(texts, convert_to_numpy=True, show_progress_bar=False),
        dtype=np.float64,
    )
    assert matrix.ndim == 2 and matrix.shape == (len(chunks), 384), (
        f"Expected shape ({len(chunks)}, 384), got {matrix.shape}"
    )
    return matrix


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors from dot product and magnitudes."""
    vec_a = np.asarray(a, dtype=np.float64)
    vec_b = np.asarray(b, dtype=np.float64)
    if vec_a.ndim != 1 or vec_b.ndim != 1 or vec_a.shape != vec_b.shape:
        raise ValueError("a and b must be 1D vectors with the same shape.")

    dot_product = float(np.dot(vec_a, vec_b))
    mag_a = float(np.sqrt(np.dot(vec_a, vec_a)))
    mag_b = float(np.sqrt(np.dot(vec_b, vec_b)))
    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0

    return dot_product / (mag_a * mag_b)


def verify_cosine_sim(
    section_embeddings: np.ndarray,
    fixed_embeddings: np.ndarray,
    min_pairs: int = 20,
    tol: float = 1e-6,
) -> tuple[int, float]:
    """Compare cosine_sim against sklearn on at least `min_pairs` vector pairs."""
    pairs: list[tuple[np.ndarray, np.ndarray]] = []

    for i in range(len(section_embeddings)):
        for j in range(i, len(section_embeddings)):
            pairs.append((section_embeddings[i], section_embeddings[j]))

    for i in range(min(len(section_embeddings), len(fixed_embeddings))):
        pairs.append((section_embeddings[i], fixed_embeddings[i]))

    if len(pairs) < min_pairs:
        raise ValueError(f"Need at least {min_pairs} pairs, only got {len(pairs)}.")

    max_abs_diff = 0.0
    for vec_a, vec_b in pairs:
        manual_score = cosine_sim(vec_a, vec_b)
        sklearn_score = float(
            cosine_similarity(vec_a.reshape(1, -1), vec_b.reshape(1, -1))[0, 0]
        )
        diff = abs(manual_score - sklearn_score)
        if diff > max_abs_diff:
            max_abs_diff = diff

    assert max_abs_diff <= tol, (
        f"Max difference {max_abs_diff:.3e} exceeded tolerance {tol:.1e}"
    )
    return len(pairs), max_abs_diff


def _cut_reason(full_text: str, chunk: Chunk) -> list[str]:
    """Describe whether a fixed-size chunk cuts mid-word or mid-sentence."""
    reasons: list[str] = []
    starts_mid_word = (
        chunk.start > 0
        and full_text[chunk.start - 1].isalnum()
        and full_text[chunk.start].isalnum()
    )
    ends_mid_word = (
        chunk.end < len(full_text)
        and full_text[chunk.end - 1].isalnum()
        and full_text[chunk.end].isalnum()
    )

    if starts_mid_word:
        reasons.append("starts mid-word")
    elif chunk.start > 0 and full_text[chunk.start - 1] not in "\n.!?":
        reasons.append("starts mid-sentence")

    if ends_mid_word:
        reasons.append("ends mid-word")
    elif chunk.end < len(full_text) and chunk.text.rstrip()[-1:] not in ".!?":
        reasons.append("ends mid-sentence")

    return reasons


def find_broken_fixed_chunks(
    full_text: str,
    fixed_chunks: list[Chunk],
    limit: int = 3,
) -> list[tuple[Chunk, list[str]]]:
    """Pick up to `limit` fixed-size chunks that cut words or sentences, preferring mid-word cuts."""
    mid_word: list[tuple[Chunk, list[str]]] = []
    mid_sentence: list[tuple[Chunk, list[str]]] = []

    for chunk in fixed_chunks:
        reasons = _cut_reason(full_text, chunk)
        if any("mid-word" in r for r in reasons):
            mid_word.append((chunk, reasons))
        elif reasons:
            mid_sentence.append((chunk, reasons))

    return (mid_word + mid_sentence)[:limit]


def build_rag_report(
    section_chunks: list[Chunk],
    fixed_chunks: list[Chunk],
    broken_examples: list[tuple[Chunk, list[str]]],
    section_shape: tuple[int, ...],
    fixed_shape: tuple[int, ...],
    num_pairs: int,
    max_abs_diff: float,
    chunk_size: int = 200,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> str:
    """Format the chunking, embedding, and cosine similarity report as Markdown."""

    lines = [
        "## Chunking Comparison",
        "",
        "| Chunker | Rule | Chunk Count | Keeps Policy ID |",
        "| --- | --- | ---: | --- |",
        f"| Section chunker | One chunk per policy (`P01` to `P12`) | {len(section_chunks)} | Yes (`policy_id` field + heading) |",
        f"| Fixed-size chunker | Hard cut every `{chunk_size}` characters | {len(fixed_chunks)} | No (drops ID after boundary) |",
        "",
        "### Three Fixed-Size Chunks Cut Mid-Word or Mid-Sentence",
        "",
    ]

    for i, (chunk, reasons) in enumerate(broken_examples, start=1):
        label = ", ".join(reasons)
        preview = chunk.text.replace("\n", "\\n")
        lines.extend(
            [
                f"#### Example {i}: `{chunk.chunk_id}` (chars `{chunk.start}:{chunk.end}`, {label})",
                "",
                "```text",
                preview,
                "```",
                "",
                (
                    f"- **What breaks here:** Because this slice cuts purely on character offset "
                    f"({label}), the retriever loses either the full token needed for keyword/embedding "
                    "matching or the condition/exception attached to the rule."
                ),
                "",
            ]
        )

    lines.extend(
        [
            "### Impact on Meaning and Retrieval",
            "",
            "- **Split tokens hurt matching:** When a word like `refund` or `eligible` is sliced across two chunks, lexical scoring and dense embeddings treat both fragments as rare or noisy tokens.",
            "- **Detached conditions flip rules:** Policy rules often state an action first and an exception or window later (for example, eligible days, order tier, or non-refundable items). A 200-character cut can return the permission without the exception.",
            "- **Missing policy IDs break grounding:** Only the first fixed-size chunk inside a section contains `P01` to `P12`, so later chunks cannot tell the prompt or citation layer which policy they belong to.",
            "",
            "## Embeddings and Similarity",
            "",
            "| Index | Model | Matrix Shape | Columns Assertion |",
            "| --- | --- | --- | --- |",
            f"| Section chunks | `{model_name}` | `{section_shape}` | Passed (`384` columns) |",
            f"| Fixed-size chunks | {model_name} | {fixed_shape} | Passed (384 columns) |",
            "",
            f"- Vector pairs checked: {num_pairs} (threshold >= 20)",
            f"- Largest absolute difference vs. sklearn.metrics.pairwise.cosine_similarity: {max_abs_diff:.3e} (tolerance <= 1e-6, passed)",
            "",
            ]
            )
    return "\n".join(lines)

def write_rag_report(report_text: str, report_path: str | Path = DEFAULT_REPORT_PATH) -> Path:
    """Save the Markdown report to disk."""
    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report_text, encoding="utf-8")
    return out

def main(
    policy_path: str | Path = DEFAULT_POLICY_PATH,
    report_path: str | Path = DEFAULT_REPORT_PATH,
    chunk_size: int = 200,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> None:
    """Load policies, chunk both ways, embed, verify cosine_sim, and write report."""
    text = load_policies(policy_path)
    section_chunks = chunk_by_section(text)
    fixed_chunks = chunk_fixed_size(text, chunk_size=chunk_size)
    broken_examples = find_broken_fixed_chunks(text, fixed_chunks, limit=3)

    model = SentenceTransformer(model_name)
    section_matrix = embed_chunks(section_chunks, model)
    fixed_matrix = embed_chunks(fixed_chunks, model)
    num_pairs, max_abs_diff = verify_cosine_sim(
        section_matrix,
        fixed_matrix,
        min_pairs=20,
        tol=1e-6,
    )

    report = build_rag_report(
        section_chunks=section_chunks,
        fixed_chunks=fixed_chunks,
        broken_examples=broken_examples,
        section_shape=section_matrix.shape,
        fixed_shape=fixed_matrix.shape,
        num_pairs=num_pairs,
        max_abs_diff=max_abs_diff,
        chunk_size=chunk_size,
        model_name=model_name,
    )
    output_file = write_rag_report(report, report_path=report_path)

    print(f"Section chunks:           {len(section_chunks)}")
    print(f"Fixed-size chunks:        {len(fixed_chunks)}")
    print(f"Broken examples logged:   {len(broken_examples)}")
    print(f"Section embeddings shape: {section_matrix.shape}")
    print(f"Fixed embeddings shape:   {fixed_matrix.shape}")
    print(f"Pairs checked:            {num_pairs}")
    print(f"Max abs diff vs sklearn:  {max_abs_diff:.3e}")
    print(f"Wrote report to:          {output_file}")

def _escape_text(text: str) -> str:
    """Keep multi-line chunk text on one line without JSON."""
    return text.replace("\\", "\\\\").replace("\r", "\\r").replace("\n", "\\n")


def _unescape_text(escaped: str) -> str:
    """Restore original newlines and backslashes when loading."""
    result: list[str] = []
    i = 0
    length = len(escaped)
    while i < length:
        if escaped[i] == "\\" and i + 1 < length:
            nxt = escaped[i + 1]
            if nxt == "n":
                result.append("\n")
                i += 2
                continue
            if nxt == "r":
                result.append("\r")
                i += 2
                continue
            if nxt == "\\":
                result.append("\\")
                i += 2
                continue
        result.append(escaped[i])
        i += 1
    return "".join(result)


def save_store(
    chunks: list[Chunk],
    embeddings: np.ndarray,
    store_path: str | Path = DEFAULT_STORE_PATH,
) -> Path:
    """Write all chunk IDs, original texts, and vectors into one plain text file."""
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must have the same length.")

    blocks: list[str] = []
    for chunk, vector in zip(chunks, embeddings):
        vector_str = ",".join(repr(float(val)) for val in vector)
        block = "\n".join(
            [
                f"CHUNK_ID: {chunk.chunk_id}",
                f"TEXT: {_escape_text(chunk.text)}",
                f"VECTOR: {vector_str}",
                RECORD_SEPARATOR,
            ]
        )
        blocks.append(block)

    out = Path(store_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(blocks) + "\n", encoding="utf-8")
    return out


def load_store(
    store_path: str | Path = DEFAULT_STORE_PATH,
) -> list[dict[str, object]]:
    """Read all chunk entries back from the single plain text file."""
    raw = Path(store_path).read_text(encoding="utf-8")
    entries: list[dict[str, object]] = []
    current: dict[str, object] = {}

    for line in raw.splitlines():
        if line == RECORD_SEPARATOR:
            if current:
                entries.append(current)
                current = {}
        elif line.startswith("CHUNK_ID: "):
            current["chunk_id"] = line[len("CHUNK_ID: ") :]
        elif line.startswith("TEXT: "):
            current["text"] = _unescape_text(line[len("TEXT: ") :])
        elif line.startswith("VECTOR: "):
            raw_vals = line[len("VECTOR: ") :].split(",")
            current["vector"] = [float(v) for v in raw_vals if v]

    if current:
        entries.append(current)
    return entries
    
def retrieve(
    query: str,
    k: int = 3,
    store: list[dict[str, object]] | str | Path = DEFAULT_STORE_PATH,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> list[dict[str, object]]:
    """Embed query, score every chunk with cosine_sim, and return top k descending."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    entries = load_store(store) if isinstance(store, (str, Path)) else store
    model = _get_model(model_name)
    query_vec = np.asarray(
        model.encode([query], convert_to_numpy=True, show_progress_bar=False)[0],
        dtype=np.float64,
    )

    scored: list[dict[str, object]] = []
    for entry in entries:
        chunk_vec = np.asarray(entry["vector"], dtype=np.float64)
        score = cosine_sim(query_vec, chunk_vec)
        scored.append(
            {
                "chunk_id": str(entry["chunk_id"]),
                "text": str(entry["text"]),
                "score": float(score),
            }
        )

    for i in range(len(scored)):
        for j in range(i + 1, len(scored)):
            if scored[j]["score"] > scored[i]["score"]:
                scored[i], scored[j] = scored[j], scored[i]

    top_k: list[dict[str, object]] = []
    for idx in range(min(k, len(scored))):
        top_k.append(scored[idx])
    return top_k

def main(
    policy_path: str | Path = DEFAULT_POLICY_PATH,
    report_path: str | Path = DEFAULT_REPORT_PATH,
    store_path: str | Path = DEFAULT_STORE_PATH,
    chunk_size: int = 200,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> None:
    """Run chunking, embedding, similarity check, plain-text store round-trip, and retrieval."""
    text = load_policies(policy_path)
    section_chunks = chunk_by_section(text)
    fixed_chunks = chunk_fixed_size(text, chunk_size=chunk_size)
    broken_examples = find_broken_fixed_chunks(text, fixed_chunks, limit=3)

    model = _get_model(model_name)
    section_matrix = embed_chunks(section_chunks, model)
    fixed_matrix = embed_chunks(fixed_chunks, model)
    num_pairs, max_abs_diff = verify_cosine_sim(
        section_matrix,
        fixed_matrix,
        min_pairs=20,
        tol=1e-6,
    )

    sample_text = section_chunks[0].text
    assert _unescape_text(_escape_text(sample_text)) == sample_text, (
        "Escape/unescape round-trip did not match original text."
    )

    saved_store = save_store(section_chunks, section_matrix, store_path=store_path)
    loaded_store = load_store(saved_store)

    report = build_rag_report(
        section_chunks=section_chunks,
        fixed_chunks=fixed_chunks,
        broken_examples=broken_examples,
        section_shape=section_matrix.shape,
        fixed_shape=fixed_matrix.shape,
        num_pairs=num_pairs,
        max_abs_diff=max_abs_diff,
        chunk_size=chunk_size,
        model_name=model_name,
    )

    eval_section = build_evaluation_report(
        section_chunks=section_chunks,
        section_matrix=section_matrix,
        fixed_chunks=fixed_chunks,
        fixed_matrix=fixed_matrix,
        model_name=model_name,
    )
    output_file = write_rag_report(report + eval_section, report_path=report_path)
    print(eval_section)

    output_file = write_rag_report(report, report_path=report_path)

    sample_query = "What is the refund window for damaged items?"
    hits = retrieve(sample_query, k=3, store=loaded_store, model_name=model_name)

    print(f"Section chunks:           {len(section_chunks)}")
    print(f"Fixed-size chunks:        {len(fixed_chunks)}")
    print(f"Broken examples logged:   {len(broken_examples)}")
    print(f"Section embeddings shape: {section_matrix.shape}")
    print(f"Fixed embeddings shape:   {fixed_matrix.shape}")
    print(f"Pairs checked:            {num_pairs}")
    print(f"Max abs diff vs sklearn:  {max_abs_diff:.3e}")
    print(f"Saved store to:           {saved_store} ({len(loaded_store)} entries)")
    print(f"Wrote report to:          {output_file}")
    print("\nTop 3 hits:")
    for hit in hits:
        preview = str(hit["text"]).replace("\n", " ")[:90]
        print(f"  {hit['chunk_id']} | score={hit['score']:.4f} | {preview}")

STOP_WORDS = {
    "a", "an", "and", "any", "are", "as", "at", "be", "but", "by", "can",
    "did", "do", "for", "from", "get", "got", "how", "i", "if", "in", "into",
    "is", "it", "my", "need", "not", "of", "on", "or", "right", "the", "they",
    "this", "to", "until", "was", "when", "whenever", "who",
}

EVAL_QUESTIONS: list[tuple[int, str, str]] = [
    (1, "My food reached after an hour, do I get anything for the wait?", "P01"),
    (2, "How long until the money is back in my bank account after cancelling?", "P02"),
    (3, "They forgot to include my raita", "P03"),
    (4, "The biryani was stone cold and soggy when it arrived", "P04"),
    (5, "Amount debited from my UPI but the order did not go through", "P05"),
    (6, "Can I pay by cash for a 3000 rupee order?", "P06"),
    (7, "I changed my mind right after placing the order, any charge?", "P07"),
    (8, "Can I use two coupons together?", "P08"),
    (9, "I got a new SIM and need to update my registered number", "P09"),
    (10, "The app freezes whenever I open the cart", "P10"),
    (11, "Do Gold members pay delivery fee on small orders?", "P11"),
    (12, "Nobody solved my issue for three days, who do I talk to?", "P12"),
]

VOCAB_GAP_HINTS: dict[str, str] = {
    "P01": "colloquial delay phrasing ('reached after an hour', 'wait') vs. formal late-delivery compensation terms",
    "P02": "everyday phrasing ('money is back in my bank') vs. formal refund settlement timeline terms",
    "P03": "dish example ('raita') and 'forgot' vs. missing-item policy wording",
    "P04": "dish-specific adjectives ('biryani', 'stone cold', 'soggy') vs. food-quality/temperature terms",
    "P05": "payment symptom ('debited', 'did not go through') vs. failed-transaction reversal wording",
    "P06": "informal phrase ('pay by cash', '3000 rupee') vs. COD limit wording",
    "P07": "idiom ('changed my mind right after') vs. instant cancellation fee wording",
    "P08": "casual phrase ('use two coupons together') vs. promo-code stacking wording",
    "P09": "device phrasing ('new SIM') vs. phone-number/account-change wording",
    "P10": "symptom verb ('freezes') vs. app-crash/technical-glitch wording",
    "P11": "plan phrasing ('small orders') vs. minimum-order-value membership waiver wording",
    "P12": "narrative phrasing ('nobody solved my issue for three days') vs. grievance escalation/SLA wording",
}



def build_memory_store(chunks: list[Chunk], embeddings: np.ndarray) -> list[dict[str, object]]:
    """Build an in-memory store carrying span offsets for overlap evaluation."""
    store: list[dict[str, object]] = []
    for chunk, vector in zip(chunks, embeddings):
        store.append(
            {
                "chunk_id": chunk.chunk_id,
                "policy_id": chunk.policy_id,
                "text": chunk.text,
                "start": chunk.start,
                "end": chunk.end,
                "vector": list(float(val) for val in vector),
            }
        )
    return store

def tokenize_content_words(text: str) -> set[str]:
    """Lowercase, split on non-alphanumeric chars without regex, and drop stop words."""
    cleaned_chars: list[str] = []
    for ch in text.lower():
        cleaned_chars.append(ch if ch.isalnum() else " ")
    tokens = "".join(cleaned_chars).split()
    return {tok for tok in tokens if tok not in STOP_WORDS}

def retrieve_keyword(
    query: str,
    store: list[dict[str, object]],
    k: int = 3,
) -> list[dict[str, object]]:
    """Score each chunk by count of unique non-stopword query words it contains."""
    query_words = tokenize_content_words(query)
    scored: list[dict[str, object]] = []

    for entry in store:
        chunk_words = tokenize_content_words(str(entry["text"]))
        overlap_count = len(query_words & chunk_words)
        scored.append(
            {
                "chunk_id": str(entry["chunk_id"]),
                "policy_id": entry.get("policy_id"),
                "text": str(entry["text"]),
                "start": int(entry["start"]),
                "end": int(entry["end"]),
                "score": float(overlap_count),
            }
        )

    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[: min(k, len(scored))]

def retrieve_with_spans(
    query: str,
    store: list[dict[str, object]],
    k: int = 3,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> list[dict[str, object]]:
    """Semantic top-k retrieval retaining policy_id and character spans."""
    model = _get_model(model_name)
    query_vec = np.asarray(
        model.encode(list((query,)), convert_to_numpy=True, show_progress_bar=False)[0],
        dtype=np.float64,
    )
    scored: list[dict[str, object]] = []

    for entry in store:
        chunk_vec = np.asarray(entry["vector"], dtype=np.float64)
        score = cosine_sim(query_vec, chunk_vec)
        scored.append(
            {
                "chunk_id": str(entry["chunk_id"]),
                "policy_id": entry.get("policy_id"),
                "text": str(entry["text"]),
                "start": int(entry["start"]),
                "end": int(entry["end"]),
                "score": float(score),
            }
        )

    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[: min(k, len(scored))]

def _hit_matches_policy(
    hit: dict[str, object],
    target_policy: str,
    policy_spans: dict[str, tuple[int, int]],
) -> bool:
    """Return True if a section chunk matches target_policy or a fixed chunk overlaps its span."""
    if hit.get("policy_id") is not None:
        return str(hit["policy_id"]) == target_policy

    sec_start, sec_end = policy_spans[target_policy]
    hit_start = int(hit["start"])
    hit_end = int(hit["end"])
    return max(hit_start, sec_start) < min(hit_end, sec_end)

def _format_hit_label(
    hit: dict[str, object],
    policy_spans: dict[str, tuple[int, int]],
) -> str:
    """Show chunk_id plus overlapping policy IDs for fixed-size chunks."""
    if hit.get("policy_id") is not None:
        return str(hit["policy_id"])

    hit_start = int(hit["start"])
    hit_end = int(hit["end"])
    overlaps = list(
        pid
        for pid, (sec_start, sec_end) in sorted(policy_spans.items())
        if max(hit_start, sec_start) < min(hit_end, sec_end)
    )
    overlap_str = "/".join(overlaps) if overlaps else "none"
    return f"{hit['chunk_id']} ({overlap_str})"

def _semantic_failure_reason(query: str, target_policy: str, predicted: str) -> str:
    """Explain why semantic retrieval missed target_policy."""
    if predicted.startswith("fix_"):
        return (
            f"200-character slice split {target_policy} context across boundaries, "
            f"so `{predicted}` scored higher on surface phrasing."
        )
    return (
        f"Short conversational query ('{query}') shares stronger embedding similarity with "
        f"adjacent policy `{predicted}` than with `{target_policy}`."
    )


def build_evaluation_report(
    section_chunks: list[Chunk],
    section_matrix: np.ndarray,
    fixed_chunks: list[Chunk],
    fixed_matrix: np.ndarray,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> str:
    """Evaluate section semantic, fixed-size semantic, and keyword baseline on 12 queries."""
    policy_spans = {
        str(chunk.policy_id): (chunk.start, chunk.end)
        for chunk in section_chunks
        if chunk.policy_id is not None
    }
    section_store = build_memory_store(section_chunks, section_matrix)
    fixed_store = build_memory_store(fixed_chunks, fixed_matrix)

    counts = {
        "Section semantic": list((0, 0)),
        "Fixed-size semantic": list((0, 0)),
        "Keyword baseline (section)": list((0, 0)),
    }

    rows: list[str] = []
    vocab_gap_notes: list[str] = []
    semantic_fail_notes: list[str] = []

    total = len(EVAL_QUESTIONS)
    for q_num, question, gold in EVAL_QUESTIONS:
        sec_hits = retrieve_with_spans(question, section_store, k=3, model_name=model_name)
        fix_hits = retrieve_with_spans(question, fixed_store, k=3, model_name=model_name)
        kw_hits = retrieve_keyword(question, section_store, k=3)

        sec_h1 = _hit_matches_policy(sec_hits[0], gold, policy_spans)
        sec_h3 = any(_hit_matches_policy(h, gold, policy_spans) for h in sec_hits)
        fix_h1 = _hit_matches_policy(fix_hits[0], gold, policy_spans)
        fix_h3 = any(_hit_matches_policy(h, gold, policy_spans) for h in fix_hits)
        kw_h1 = _hit_matches_policy(kw_hits[0], gold, policy_spans)
        kw_h3 = any(_hit_matches_policy(h, gold, policy_spans) for h in kw_hits)

        counts["Section semantic"][0] += int(sec_h1)
        counts["Section semantic"][1] += int(sec_h3)
        counts["Fixed-size semantic"][0] += int(fix_h1)
        counts["Fixed-size semantic"][1] += int(fix_h3)
        counts["Keyword baseline (section)"][0] += int(kw_h1)
        counts["Keyword baseline (section)"][1] += int(kw_h3)

        sec_label = _format_hit_label(sec_hits[0], policy_spans)
        fix_label = _format_hit_label(fix_hits[0], policy_spans)
        kw_label = _format_hit_label(kw_hits[0], policy_spans)
        rows.append(
            f"| {q_num} | {question} | `{gold}` | `{sec_label}` | `{fix_label}` | `{kw_label}` |"
        )

        if not kw_h1 and sec_h1:
            gap = VOCAB_GAP_HINTS.get(gold, "colloquial wording vs. policy terminology")
            vocab_gap_notes.append(f"- **Q{q_num} (`{gold}`):** {gap}.")

        if not sec_h1:
            reason = _semantic_failure_reason(question, gold, sec_label)
            semantic_fail_notes.append(
                f"- **Q{q_num} (Section semantic, expected `{gold}`, got `{sec_label}`):** {reason}"
            )
        if not fix_h1:
            reason = _semantic_failure_reason(question, gold, fix_label)
            semantic_fail_notes.append(
                f"- **Q{q_num} (Fixed-size semantic, expected `{gold}`, got `{fix_label}`):** {reason}"
            )

    lines = [
        "",
        "## Retrieval Evaluation",
        "",
        "| Method | hit@1 | hit@3 |",
        "| --- | --- | --- |",
    ]
    for method, (h1, h3) in counts.items():
        lines.append(
            f"| {method} | {h1}/{total} ({(h1 / total) * 100:.1f}%) | {h3}/{total} ({(h3 / total) * 100:.1f}%) |"
        )

    lines.extend(
        [
            "",
            "### Per-Question Top-1 Predictions",
            "",
            "| # | Question | Gold | Section Semantic Top-1 | Fixed-Size Semantic Top-1 | Keyword Top-1 |",
            "| ---: | --- | --- | --- | --- | --- |",
            *rows,
            "",
            "### Keyword Failures Solved by Semantic Retrieval (Vocabulary Gaps)",
            "",
            *(
                vocab_gap_notes
                or ["- None: keyword baseline matched top-1 on every question solved by semantic retrieval."]
            ),
            "",
            "### Semantic Retrieval Failures and Likely Causes",
            "",
            *(
                semantic_fail_notes
                or ["- None: both semantic chunkers achieved 12/12 hit@1."]
            ),
            "",
        ]
    )
    return "\n".join(lines)

if __name__ == "__main__":
    main()
