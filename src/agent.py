import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable

ORDER_ID_PATTERN = re.compile(r"\bORD\d{6}\b")
CANDIDATE_ID_PATTERN = re.compile(r"\bORD[A-Za-z0-9_-]*\b", re.IGNORECASE)
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.llm import build_prompt, mock_llm
from src.text import classify_ticket
from src.tools import (
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)

ORDER_ID_EXACT_RE = re.compile(r"^ORD\d{6}$")
ORDER_ID_CANDIDATE_RE = re.compile(r"\bORD[A-Za-z0-9_-]*\b", re.IGNORECASE)

LATENESS_OR_COMP_RE = re.compile(
    r"\b(late|delay|delayed|lateness|minutes|compensation|compensate|p01|voucher|credit)\b",
    re.IGNORECASE,
)
POLICY_QUESTION_RE = re.compile(
    r"\b(policy|rule|rules|eligible|eligibility|allowed|entitled|guideline|terms|p\d{2})\b",
    re.IGNORECASE,
)
MEMORY_QUESTION_RE = re.compile(
    r"\b(earlier|previous|before|remember|last order|what did i|my order|that order)\b",
    re.IGNORECASE,
)
RISK_QUESTION_RE = re.compile(
    r"\b(risk|refund|probability|likely|score|high[- ]risk)\b",
    re.IGNORECASE,
)

TOOL_REGISTRY = {
    "get_order_details": get_order_details,
    "check_delay_compensation": check_delay_compensation,
    "predict_refund_risk": predict_refund_risk,
    "search_policy": search_policy,
}


def _session_get(session: object, key: str, default=None):
    """Read a value from a dict or session object."""
    if session is None:
        return default
    if isinstance(session, dict):
        return session.get(key, default)
    return getattr(session, key, default)


def _extract_memory_chunk(session: object) -> str | None:
    """Format remembered facts or the most recent turn from session."""
    if session is None:
        return None
    if hasattr(session, "recall") and callable(session.recall):
        recalled = session.recall()
        if recalled:
            return recalled if isinstance(recalled, str) else json.dumps(recalled, default=str)

    parts = []
    facts = _session_get(session, "facts") or _session_get(session, "key_facts")
    if facts:
        parts.append(
            facts if isinstance(facts, str) else json.dumps(facts, default=str)
        )

    last_order_id = _session_get(session, "last_order_id") or _session_get(session, "order_id")
    if last_order_id and f"{last_order_id}" not in " ".join(parts):
        parts.append(f"last_order_id={last_order_id}")

    history = _session_get(session, "history") or _session_get(session, "turns") or []
    if history:
        last_turn = history[-1]
        parts.append(
            f"last_turn={last_turn if isinstance(last_turn, str) else json.dumps(last_turn, default=str)}"
        )

    return "; ".join(parts) if parts else None


def _save_to_session(session: object, message: str, order_id: str | None, answer_text: str) -> None:
    """Persist the latest order ID and turn into session when mutable."""
    if session is None:
        return
    if hasattr(session, "record") and callable(session.record):
        session.record(message=message, answer=answer_text, order_id=order_id)
        return
    if isinstance(session, dict):
        if order_id and ORDER_ID_EXACT_RE.fullmatch(order_id):
            session["last_order_id"] = order_id
        history = session.setdefault("history", [])
        history.append({"user": message, "assistant": answer_text})
    else:
        if order_id and ORDER_ID_EXACT_RE.fullmatch(order_id) and hasattr(session, "last_order_id"):
            session.last_order_id = order_id


def _normalize_category(raw_label: object) -> str:
    """Extract the string label from classify_ticket's return value."""
    if isinstance(raw_label, dict):
        return str(
            raw_label.get("category")
            or raw_label.get("label")
            or raw_label.get("class")
            or "unknown"
        )
    if isinstance(raw_label, (tuple, list)) and raw_label:
        return str(raw_label[0])
    return str(raw_label)


def _call_build_prompt(message: str, context_chunks: list[str]) -> str:
    """Call src.llm.build_prompt regardless of parameter names."""
    params = list(inspect.signature(build_prompt).parameters.keys())
    if len(params) >= 2:
        first, second = params[0].lower(), params[1].lower()
        if "context" in first or "chunk" in first:
            return build_prompt(context_chunks, message)
        if "context" in second or "chunk" in second:
            return build_prompt(message, context_chunks)
    return build_prompt(message, context_chunks)


def _call_mock_llm(prompt: str, context_chunks: list[str]) -> str:
    """Call src.llm.mock_llm regardless of whether it takes 1 or 2 arguments."""
    params = list(inspect.signature(mock_llm).parameters.keys())
    if len(params) >= 2:
        return str(mock_llm(prompt, context_chunks))
    return str(mock_llm(prompt))


def run_agent(message: str, session: dict | object | None = None) -> dict:
    """Run Perceive -> Reason -> Act -> Observe and return answer and trace.

    Args:
        message: Incoming user support message.
        session: Optional dict or memory object holding remembered facts,
            ``last_order_id``, and conversation ``history``.

    Returns:
        Dictionary with keys ``"answer"`` (str) and ``"trace"`` (list of dicts,
        each with ``thought``, ``action``, ``action_input``, and ``observation``).
    """
    trace: list[dict] = []

    # 1. Perceive
    raw_text = message if isinstance(message, str) else ""
    stripped = raw_text.strip()
    candidate_match = ORDER_ID_CANDIDATE_RE.search(stripped)
    found_order_id = candidate_match.group(0) if candidate_match else None
    category = (
        _normalize_category(classify_ticket(stripped)) if stripped else "empty"
    )
    perceived = {
        "raw_text": raw_text,
        "order_id": found_order_id,
        "category": category,
    }

    # 2. Reason (validate first, then apply explicit rule table)
    if not stripped:
        thought = "Message is empty; stop before calling any tools."
        trace.append(
            {
                "thought": thought,
                "action": "validate",
                "action_input": perceived,
                "observation": {"error": "Message must not be empty."},
            }
        )
        return {
            "answer": "Please enter a non-empty support message so I can help.",
            "trace": trace,
        }

    if found_order_id is not None and not ORDER_ID_EXACT_RE.fullmatch(found_order_id):
        thought = (
            f"Order ID '{found_order_id}' is malformed (expected ORD followed by "
            "exactly six digits); stop before calling tools."
        )
        trace.append(
            {
                "thought": thought,
                "action": "validate",
                "action_input": perceived,
                "observation": {
                    "error": (
                        f"Malformed order_id '{found_order_id}'. "
                        "Expected 'ORD' followed by exactly six digits."
                    )
                },
            }
        )
        return {
            "answer": (
                f"Order ID '{found_order_id}' is invalid. "
                "Please provide 'ORD' followed by exactly six digits (for example ORD001627)."
            ),
            "trace": trace,
        }

    remembered_order_id = _session_get(session, "last_order_id") or _session_get(
        session, "order_id"
    )
    if (
        isinstance(remembered_order_id, str)
        and not ORDER_ID_EXACT_RE.fullmatch(remembered_order_id)
    ):
        remembered_order_id = None

    concerns_lateness_or_comp = bool(LATENESS_OR_COMP_RE.search(stripped))
    active_order_id = found_order_id or (
        remembered_order_id if concerns_lateness_or_comp else None
    )

    planned_calls: list[tuple[str, dict, str]] = []

    # Rule 1: Any valid order ID in the message (or remembered when asking about
    # lateness/compensation) always triggers get_order_details and
    # check_delay_compensation regardless of ticket class.
    if active_order_id is not None:
        source_note = (
            "found in message"
            if found_order_id is not None
            else "recalled from session for lateness/compensation query"
        )
        planned_calls.append(
            (
                "get_order_details",
                {"order_id": active_order_id},
                f"Valid order ID {active_order_id} ({source_note}); fetch order details regardless of class '{category}'.",
            )
        )
        planned_calls.append(
            (
                "check_delay_compensation",
                {"order_id": active_order_id},
                f"Valid order ID {active_order_id} ({source_note}); check policy P01 delay compensation regardless of class '{category}'.",
            )
        )

    # Rule 2: Valid order ID also scores refund risk when present in the message
    # or when the message mentions refund/risk.
    if active_order_id is not None and (
        found_order_id is not None or RISK_QUESTION_RE.search(stripped)
    ):
        planned_calls.append(
            (
                "predict_refund_risk",
                {"order_id": active_order_id},
                f"Valid order ID {active_order_id}; estimate refund risk probability.",
            )
        )

    # Rule 3: Class label picks the policy-question path (also triggered by
    # explicit policy wording).
    is_policy_path = (
        "policy" in category.lower() or bool(POLICY_QUESTION_RE.search(stripped))
    )
    if is_policy_path:
        planned_calls.append(
            (
                "search_policy",
                {"query": stripped},
                f"Class '{category}' or policy keywords indicate a policy question; retrieve top-3 policy passages.",
            )
        )

    # 3. Act
    observations: dict[str, dict] = {}
    for action_name, action_input, thought in planned_calls:
      tool_fn = TOOL_REGISTRY[action_name]
      obs = tool_fn(**action_input)
      observations[action_name] = obs
      trace.append(
      {
      "thought": thought,
      "action": action_name,
      "action_input": action_input,
      "observation": obs,
      }
      )
    # 4. Observe
        # 4. Observe
    context_chunks: list[dict] = []
    is_memory_query = bool(MEMORY_QUESTION_RE.search(stripped)) or (
        found_order_id is None and remembered_order_id is not None
    )
    memory_chunk = _extract_memory_chunk(session)
    if is_memory_query and memory_chunk:
        mem_text = f"[MEMORY] {memory_chunk}"
        context_chunks.append(
            {
                "source_tag": "[MEMORY]",
                "text": mem_text,
                "content": mem_text,
            }
        )

    for action_name, obs in observations.items():
        obs_json = json.dumps(obs, ensure_ascii=False, default=str)
        tag = f"[{action_name}]"
        chunk_text = f"{tag} {obs_json}"
        context_chunks.append(
            {
                "source_tag": tag,
                "text": chunk_text,
                "content": chunk_text,
            }
        )

    if not planned_calls:
      thought = (
      f"No tool rules matched for class '{category}' without a valid order ID; "
      "answering directly from available context."
      )
      trace.append(
      {
      "thought": thought,
      "action": "none",
      "action_input": {"message": stripped},
      "observation": {"context_chunks": len(context_chunks)},
      }
      )
    prompt = _call_build_prompt(stripped, context_chunks)
    final_answer = _call_mock_llm(prompt, context_chunks)
    _save_to_session(session, stripped, active_order_id, final_answer)

    return {
    "answer": final_answer,
    "trace": trace,}


def main() -> None:
    """Run sample turns through run_agent and print answers and traces."""
    session: dict = {}
    sample_messages = [
        "My order ORD001627 was delayed by 65 minutes. Am I eligible for compensation?",
        "What delay compensation did I qualify for on that order earlier?",
        "What is the policy rule for late delivery compensation?",
        "Check order ORD123 please.",
    ]

    for idx, msg in enumerate(sample_messages, start=1):
        result = run_agent(msg, session)
        print(f"\n=== Turn {idx}: {msg} ===")
        print("Answer:", result["answer"])
        print("Trace:")
        print(json.dumps(result["trace"], indent=2, default=str))

def _is_not_found(result: Any) -> bool:
    if result is None:
        return True
    if isinstance(result, dict):
        if result.get("found") is False or result.get("ok") is False:
            return True
        error_text = str(result.get("error", "")).lower()
        return "not found" in error_text
    return False


def handle_order_query(
    message: str | None,
    get_order_details: Callable[[str], dict[str, Any]],
    ) -> dict[str, Any]:
    tool_calls: list[dict[str, Any]] = []

    if message is None or not message.strip():
        return {
            "status": "refused",
            "reason": "empty_or_whitespace",
            "tool_calls": tool_calls,
            "tool_result": None,
            "response": (
                "I'm sorry, I didn't receive a message to check. "
                "Please share a valid order ID (for example, ORD123456) and I'll be happy to help."
            ),
        }

    text = message.strip()
    valid_ids = ORDER_ID_PATTERN.findall(text)
    if not valid_ids:
        candidate_ids = CANDIDATE_ID_PATTERN.findall(text)
        bad_id = candidate_ids[0] if candidate_ids else text
        return {
            "status": "refused",
            "reason": "malformed_order_id",
            "tool_calls": tool_calls,
            "tool_result": None,
            "response": (
                f"I'm sorry, I can't look up '{bad_id}' because it isn't a valid order ID format. "
                "Please provide an order ID starting with 'ORD' followed by 6 digits (for example, ORD123456)."
            ),
        }

    order_id = valid_ids[0]
    tool_calls.append({"name": "get_order_details", "args": {"order_id": order_id}})
    result = get_order_details(order_id)

    if _is_not_found(result):
        return {
            "status": "refused",
            "reason": "order_not_found",
            "tool_calls": tool_calls,
            "tool_result": result,
            "response": (
                f"I'm sorry, I couldn't find an order matching {order_id}. "
                "Please double-check the order ID and let me know if you'd like me to check another one."
            ),
        }

    return {
        "status": "ok",
        "reason": None,
        "tool_calls": tool_calls,
        "tool_result": result,
        "response": result,
    }

if __name__ == "__main__":
    # main()

    import json
    from pathlib import Path

    test_cases = [
        ("Malformed order ID", "Check status for ORD00026"),
        ("Empty or whitespace-only", "   \t\n  "),
        ("Well-formed ID not found", "Check status for ORD999999"),
    ]

    results = [
        {"case": label, "input": prompt, **handle_order_query(prompt, get_order_details)}
        for label, prompt in test_cases
    ]

    assert results[0]["status"] == "refused" and len(results[0]["tool_calls"]) == 0
    assert results[1]["status"] == "refused" and len(results[1]["tool_calls"]) == 0
    
    assert (
    results[2]["status"] == "refused"
    and len(results[2]["tool_calls"]) == 1
    and results[2]["tool_calls"][0]["name"] == "get_order_details"
    and results[2]["tool_calls"][0]["args"] == {"order_id": "ORD999999"}
    ), f"Unexpected Case 3 output: {results[2]!r}"


    lines = [
        "# Order Refusal Execution Report",
        "",
        "| Case | Input | Tool Call Count | Tools Called | Status |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in results:
        called = ", ".join(c["name"] for c in r["tool_calls"]) or "none"
        lines.append(
            f"| {r['case']} | `{r['input']}` | {len(r['tool_calls'])} | `{called}` | `{r['status']}` |"
        )

    lines.append("")
    for idx, r in enumerate(results, start=1):
        lines.extend(
            [
                f"## Case {idx}: {r['case']}",
                f"- **Input:** `{r['input']}`",
                f"- **Reason:** `{r['reason']}`",
                f"- **Tool calls (`{len(r['tool_calls'])}`):** `{json.dumps(r['tool_calls'])}`",
                f"- **Tool result:** `{json.dumps(r['tool_result'])}`",
                f"- **Response:** {r['response']}",
                "",
            ]
        )

    report_path = Path("docs/report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")

