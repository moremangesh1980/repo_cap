from __future__ import annotations

from pathlib import Path
from src.rag import (
    DEFAULT_REPORT_PATH,
    DEFAULT_STORE_PATH,
    EMBEDDING_MODEL_NAME,
    EVAL_QUESTIONS,
    load_store,
    retrieve,
)

SYSTEM_PROMPT_PATH = Path("prompts/system_prompt.md")
REFUSAL_TEXT = "No policy found for this question."

# Chosen from observed cosine scores on all-MiniLM-L6-v2 with policy_store.txt:
# on-topic policy queries scored ~0.33 to 0.45+ (e.g., top-3 hits in the run summary
# were 0.4532, 0.3393, and 0.3341), whereas unrelated out-of-scope queries sit lower.
# Update MIN_SCORE after printing the 15-query table below if your gap sits elsewhere.
MIN_SCORE = 0.30

OUT_OF_SCOPE_QUESTIONS: list[str] = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]

STATIC_SYSTEM_PROMPT = """Goal:
Answer customer policy questions accurately using only the provided context chunks and conversation history.

Constraint:
- Answer only from the Context section. Do not invent facts or use outside knowledge.
- Cite the source tag in square brackets at the end of the answer (for example, [P05] or [MEMORY]).
- When the Context section is marked insufficient or does not contain the answer, reply plainly with: No policy found for this question.
- Keep every answer under 80 words.

Format:
<concise answer grounded in the first context chunk> [<SOURCE_TAG>]

Example:
User: Amount debited from my UPI but the order did not go through
Context:
[P05] Failed Payments with Amount Deducted: If money is deducted but the order is not confirmed, the amount is reversed automatically to the original payment method.
Answer:
If money is deducted for an unconfirmed order, it is reversed automatically to the original payment method. [P05]

User: What is the capital of Australia?
Context:
INSUFFICIENT
Answer:
No policy found for this question."""


def save_system_prompt(path: str | Path = SYSTEM_PROMPT_PATH) -> Path:
    """Persist the static part of the prompt to prompts/system_prompt.md."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(STATIC_SYSTEM_PROMPT + "\n", encoding="utf-8")
    return out


def _extract_source_tag(chunk: dict[str, object]) -> str:
    """Return policy ID (e.g., P05) or MEMORY for a retrieved/memory chunk."""
    raw_tag = str(chunk.get("source_tag", "")).strip()
    if raw_tag:
        return raw_tag.strip("[]")

    chunk_id = str(chunk.get("chunk_id", "")).strip()
    upper_id = chunk_id.upper()
    if "MEMORY" in upper_id:
        return "MEMORY"
    if upper_id.startswith("SEC_"):
        return upper_id[4:]
    if len(upper_id) == 3 and upper_id.startswith("P") and upper_id[1:].isdigit():
        return upper_id
    return chunk_id or "UNKNOWN"


def build_prompt(
    query: str,
    chunks: list[dict[str, object]],
    history: list[str] | None = None,
) -> str:
    """Build one prompt string with Goal, Context, Constraint, Format, and Example."""
    history_lines = history if history else []
    history_block = "\n".join(history_lines) if history_lines else "None"

    if not chunks:
        context_block = "INSUFFICIENT"
    else:
        formatted_chunks: list[str] = []
        for chunk in chunks:
            tag = _extract_source_tag(chunk)
            clean_text = " ".join(str(chunk.get("text", "")).split())
            formatted_chunks.append(f"[{tag}] {clean_text}")
        context_block = "\n".join(formatted_chunks)

    return "\n\n".join(
        [
            "Goal:\nAnswer customer policy questions accurately using only the provided context chunks and conversation history.",
            f"History:\n{history_block}\n\nQuery:\n{query}\n\nContext:\n{context_block}",
            (
                "Constraint:\n"
                "- Answer only from the Context section. Do not invent facts or use outside knowledge.\n"
                "- Cite the source tag in square brackets at the end of the answer (for example, [P05] or [MEMORY]).\n"
                f"- When the Context section is marked insufficient or does not contain the answer, reply plainly with: {REFUSAL_TEXT}\n"
                "- Keep every answer under 80 words."
            ),
            "Format:\n<concise answer grounded in the first context chunk> [<SOURCE_TAG>]",
            (
                "Example:\n"
                "User: Amount debited from my UPI but the order did not go through\n"
                "Context:\n"
                "[P05] Failed Payments with Amount Deducted: If money is deducted but the order is not confirmed, the amount is reversed automatically to the original payment method.\n"
                "Answer:\n"
                "If money is deducted for an unconfirmed order, it is reversed automatically to the original payment method. [P05]\n\n"
                "User: What is the capital of Australia?\n"
                "Context:\n"
                "INSUFFICIENT\n"
                "Answer:\n"
                f"{REFUSAL_TEXT}"
            ),
        ]
    )


def _extract_context_section(prompt: str) -> str:
    """Extract the Context block located between 'Context:\\n' and '\\n\\nConstraint:'."""
    marker = "Context:\n"
    start = prompt.find(marker)
    if start == -1:
        return ""
    content_start = start + len(marker)
    end = prompt.find("\n\nConstraint:", content_start)
    if end == -1:
        return prompt[content_start:].strip()
    return prompt[content_start:end].strip()


def mock_llm(prompt: str) -> str:
    """Deterministically answer from the first context chunk or refuse if INSUFFICIENT."""
    context_text = _extract_context_section(prompt)
    if not context_text or context_text == "INSUFFICIENT":
        return REFUSAL_TEXT

    first_line = context_text.splitlines()[0].strip()
    if not first_line.startswith("[") or "]" not in first_line:
        return REFUSAL_TEXT

    close_idx = first_line.find("]")
    source_tag = first_line[1:close_idx].strip()
    body = first_line[close_idx + 1 :].strip()

    while body.startswith("#"):
        body = body[1:].strip()

    words = body.split()
    max_body_words = 70
    trimmed = " ".join(words[:max_body_words]).rstrip(".,;:")
    return f"{trimmed}. [{source_tag}]"


def answer(
    query: str,
    k: int = 3,
    history: list[str] | None = None,
    store: list[dict[str, object]] | str | Path = DEFAULT_STORE_PATH,
    min_score: float = MIN_SCORE,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> str:
    """Retrieve top chunks, gate with MIN_SCORE, build prompt, and call mock_llm."""
    hits = retrieve(query, k=k, store=store, model_name=model_name)
    sufficient = bool(hits) and float(hits[0]["score"]) >= min_score
    chosen_chunks = hits if sufficient else []
    prompt = build_prompt(query, chosen_chunks, history or [])
    return mock_llm(prompt)


def run_hallucination_check(
    store_path: str | Path = DEFAULT_STORE_PATH,
    report_path: str | Path = DEFAULT_REPORT_PATH,
    min_score: float = MIN_SCORE,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> str:
    """Run answer() on all 12 in-scope and 3 out-of-scope questions and append report."""
    store = load_store(store_path)
    rows: list[str] = []
    in_scope_scores: list[float] = []
    out_scope_scores: list[float] = []
    correct_in_scope = 0
    correct_refusals = 0

    for q_num, question, gold in EVAL_QUESTIONS:
        hits = retrieve(question, k=3, store=store, model_name=model_name)
        top1_score = float(hits[0]["score"]) if hits else 0.0
        in_scope_scores.append(top1_score)
        reply = answer(
            question,
            k=3,
            history=[],
            store=store,
            min_score=min_score,
            model_name=model_name,
        )
        expected_tag = f"[{gold}]"
        passed = reply.endswith(expected_tag)
        if passed:
            correct_in_scope += 1
        status = "PASS" if passed else "MISS"
        rows.append(
            f"| In-scope #{q_num} | {question} | `{top1_score:.4f}` | `{expected_tag}` | `{reply}` | {status} |"
        )

    for idx, question in enumerate(OUT_OF_SCOPE_QUESTIONS, start=1):
        hits = retrieve(question, k=3, store=store, model_name=model_name)
        top1_score = float(hits[0]["score"]) if hits else 0.0
        out_scope_scores.append(top1_score)
        reply = answer(
            question,
            k=3,
            history=[],
            store=store,
            min_score=min_score,
            model_name=model_name,
        )
        refused = reply == REFUSAL_TEXT
        if refused:
            correct_refusals += 1
        status = "REFUSED" if refused else "LEAKED"
        rows.append(
            f"| Out-of-scope #{idx} | {question} | `{top1_score:.4f}` | `{REFUSAL_TEXT}` | `{reply}` | {status} |"
        )

    min_in = min(in_scope_scores)
    max_in = max(in_scope_scores)
    min_out = min(out_scope_scores)
    max_out = max(out_scope_scores)

    section = "\n".join(
        [
            "",
            "## Hallucination Check",
            "",
            f"- **`MIN_SCORE`:** `{min_score:.2f}`",
            (
                f"- **Evidence for `MIN_SCORE`:** In-scope top-1 cosine scores ranged from "
                f"`{min_in:.4f}` to `{max_in:.4f}`, while the 3 out-of-scope top-1 scores ranged "
                f"from `{min_out:.4f}` to `{max_out:.4f}` (initial threshold informed by observed "
                "on-topic `all-MiniLM-L6-v2` scores of `0.3341` to `0.4532` in the retrieval run)."
            ),
            f"- **In-scope correct policy ID:** `{correct_in_scope}/12` ({(correct_in_scope / 12) * 100:.1f}%)",
            f"- **Out-of-scope correctly refused:** `{correct_refusals}/3` ({(correct_refusals / 3) * 100:.1f}%)",
            "",
            "| Type | Query | Top-1 Score | Expected | Output | Status |",
            "| --- | --- | ---: | --- | --- | --- |",
            *rows,
            "",
        ])

    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as handle:
        handle.write(section)
    return section


def main() -> None:
    prompt_file = save_system_prompt()
    report_section = run_hallucination_check()
    print(f"Saved static system prompt to {prompt_file}")
    print(report_section)


if __name__ == "__main__":
    main()
