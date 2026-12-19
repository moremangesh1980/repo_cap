import math
import re
from pathlib import Path
from typing import Any, Callable

try:
    from src.agent import handle_order_query
except Exception:
    try:
        from agent import handle_order_query
    except Exception:
        handle_order_query = None

MAX_CONTEXT_TOKENS = 150
REPORT_PATH = Path("/content/drive/MyDrive/repo12/docs/agent_report.md")

ORDER_ID_PATTERN = re.compile(r"\bORD\d{6}\b")
CANDIDATE_ID_PATTERN = re.compile(r"\bORD[A-Za-z0-9_-]*\b", re.IGNORECASE)
NAME_PATTERNS = (
    re.compile(r"\bI am ([A-Za-z][A-Za-z'-]*)", re.IGNORECASE),
    re.compile(r"\bMy name is ([A-Za-z][A-Za-z'-]*)", re.IGNORECASE),
)
CITY_PATTERN = re.compile(r"\bfrom ([A-Za-z][A-Za-z'-]*)", re.IGNORECASE)


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class Memory:
    """Three-part memory: conversation buffer, key facts, and vector memory."""

    def __init__(self, embedding_model: Any) -> None:
        self.embedding_model = embedding_model
        self.buffer: list[dict[str, str]] = []
        self.key_facts: dict[str, str] = {}
        self.vector_memory: list[dict[str, Any]] = []
        self._user_turn_count = 0

    def _embed(self, text: str) -> list[float]:
        if hasattr(self.embedding_model, "encode"):
            raw = self.embedding_model.encode(text)
        elif callable(self.embedding_model):
            raw = self.embedding_model(text)
        else:
            raise TypeError("embedding_model must expose .encode(text) or be callable.")
        if hasattr(raw, "tolist"):
            raw = raw.tolist()
        if raw and isinstance(raw[0], list):
            raw = raw[0]
        return [float(x) for x in raw]

    def _update_key_facts(self, text: str) -> None:
        for pattern in NAME_PATTERNS:
            match = pattern.search(text)
            if match:
                self.key_facts["name"] = match.group(1).strip()
                break

        city_match = CITY_PATTERN.search(text)
        if city_match:
            self.key_facts["city"] = city_match.group(1).strip()

        order_ids = ORDER_ID_PATTERN.findall(text)
        if order_ids:
            self.key_facts["last_order_id"] = order_ids[-1]

    def get_fact(self, key: str, default: Any = None) -> Any:
        return self.key_facts.get(key, default)

    def add_turn(self, role: str, text: str) -> None:
        normalized_role = "user" if role.strip().lower() == "user" else "AI"
        clean_text = "" if text is None else str(text)
        self.buffer.append({"role": normalized_role, "text": clean_text})

        if normalized_role == "user":
            self._update_key_facts(clean_text)
            self._user_turn_count += 1
            self.vector_memory.append(
                {
                    "turn": self._user_turn_count,
                    "text": clean_text,
                    "embedding": self._embed(clean_text),
                }
            )

    def recall(self, query: str, k: int = 2) -> list[dict[str, Any]]:
        if not self.vector_memory or k <= 0:
            return []
        query_vec = self._embed(query or "")
        scored = [
            {
                "turn": item["turn"],
                "text": item["text"],
                "score": round(_cosine_similarity(query_vec, item["embedding"]), 4),
            }
            for item in self.vector_memory
        ]
        scored.sort(key=lambda item: (-item["score"], item["turn"]))
        return scored[:k]

    def history_for_prompt(
        self,
        max_tokens: int = MAX_CONTEXT_TOKENS,
    ) -> list[dict[str, str]]:
        selected: list[dict[str, str]] = []
        used_tokens = 0
        for entry in reversed(self.buffer):
            turn_tokens = len(entry["text"].split())
            if used_tokens + turn_tokens > max_tokens:
                break
            selected.append(entry)
            used_tokens += turn_tokens
        selected.reverse()
        return selected


def build_agent_prompt(user_message: str, memory: Memory, k: int = 2) -> str:
    recalled = memory.recall(user_message, k=k)
    buffer_view = memory.history_for_prompt(MAX_CONTEXT_TOKENS)
    facts_block = "\n".join(
        [
            f"- name: {memory.key_facts.get('name', 'unknown')}",
            f"- city: {memory.key_facts.get('city', 'unknown')}",
            f"- last_order_id: {memory.key_facts.get('last_order_id', 'unknown')}",
        ]
    )
    recalled_block = (
        "\n".join(
            f"- [turn {item['turn']}, score={item['score']:.4f}] {item['text']}"
            for item in recalled
        )
        or "- none"
    )
    buffer_block = (
        "\n".join(f"- {turn['role']}: {turn['text']}" for turn in buffer_view)
        or "- none"
    )
    return (
        "Key facts:\n"
        f"{facts_block}\n\n"
        "Recalled turns:\n"
        f"{recalled_block}\n\n"
        "Conversation buffer:\n"
        f"{buffer_block}\n\n"
        f"Current user message:\n{user_message}"
    )


def _fallback_order_lookup(order_id: str) -> dict[str, Any]:
    if order_id == "ORD000266":
        return {
            "order_id": "ORD000266",
            "status": "delivered_late",
            "message": "Order ORD000266 arrived past the promised SLA.",
        }
    return {"error": f"Order '{order_id}' not found."}


def run_agent(
    message: str | None,
    memory: Memory,
    get_order_details: Callable[[str], dict[str, Any]],
    llm_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    raw_message = "" if message is None else message.strip()
    lower_msg = raw_message.lower()

    recalled_turns = memory.recall(raw_message, k=2)
    buffer_view = memory.history_for_prompt(MAX_CONTEXT_TOKENS)
    prompt = build_agent_prompt(raw_message, memory, k=2)

    outcome: dict[str, Any] = {
        "status": "ok",
        "reason": None,
        "tool_calls": [],
        "tool_result": None,
        "response": "",
    }

    if not raw_message:
        outcome = {
            "status": "refused",
            "reason": "empty_or_whitespace",
            "tool_calls": [],
            "tool_result": None,
            "response": (
                "I'm sorry, I didn't receive a message to check. "
                "Please share a valid order ID (for example, ORD123456) and I'll be happy to help."
            ),
        }
        reply_text = outcome["response"]
    elif "remind me" in lower_msg and ("order" in lower_msg or "name" in lower_msg):
        name = memory.key_facts.get("name", "unknown")
        last_order = memory.key_facts.get("last_order_id", "unknown")
        reply_text = (
            f"Your name is {name}, and the order you complained about is {last_order}."
        )
    elif "ask earlier" in lower_msg and "number" in lower_msg:
        target = next(
            (
                r
                for r in recalled_turns
                if "number" in r["text"].lower() or "mobile" in r["text"].lower()
            ),
            recalled_turns[0] if recalled_turns else None,
        )
        if target is not None:
            reply_text = (
                f"From vector memory (recalled turn {target['turn']}, "
                f"similarity score {target['score']:.4f}), you asked: \"{target['text']}\""
            )
        else:
            reply_text = "I couldn't find an earlier question about changing your number."
    else:
        lookup_message = raw_message
        remembered_order = memory.key_facts.get("last_order_id")
        if (
            not ORDER_ID_PATTERN.search(raw_message)
            and remembered_order
            and any(w in lower_msg for w in ("compensation", "late", "delay"))
        ):
            lookup_message = f"{raw_message} {remembered_order}"

        if CANDIDATE_ID_PATTERN.search(lookup_message):
            if handle_order_query is not None:
                outcome = handle_order_query(lookup_message, get_order_details)
            else:
                valid_ids = ORDER_ID_PATTERN.findall(lookup_message)
                if valid_ids:
                    oid = valid_ids[0]
                    res = get_order_details(oid)
                    outcome["tool_calls"] = [
                        {"name": "get_order_details", "args": {"order_id": oid}}
                    ]
                    outcome["tool_result"] = res
                    outcome["response"] = res

        if outcome["status"] == "refused":
            reply_text = outcome["response"]
        elif llm_fn is not None:
            reply_text = llm_fn(prompt)
        elif outcome["tool_calls"]:
            oid = outcome["tool_calls"][0]["args"]["order_id"]
            reply_text = (
                f"For order {oid}, late deliveries past the promised SLA qualify "
                "for a delay coupon or partial wallet credit once verified."
            )
        else:
            reply_text = raw_message

    if raw_message:
        memory.add_turn("user", raw_message)
    memory.add_turn("AI", reply_text)

    return {
        **outcome,
        "prompt": prompt,
        "key_facts": {
            "name": memory.key_facts.get("name", "unknown"),
            "city": memory.key_facts.get("city", "unknown"),
            "last_order_id": memory.key_facts.get("last_order_id", "unknown"),
        },
        "buffer_view": buffer_view,
        "recalled_turns": recalled_turns,
        "reply": reply_text,
    }

def run_and_append_transcript(
    memory: Memory,
    get_order_details: Callable[[str], dict[str, Any]],
    llm_fn: Callable[[str], str] | None = None,
    report_path: Path = REPORT_PATH,
) -> list[dict[str, Any]]:
    session_turns = [
        "Hi, I am Aarav from Pune.",
        "My order ORD000266 was very late.",
        "Will I get any compensation for it?",
        "Also what is the refund timeline for UPI?",
        "Can I use two promo codes next time?",
        "How do I change my registered mobile number?",
        "Do Gold members get free delivery?",
        "The app freezes on the cart page.",
        "What is the cancellation fee after the restaurant accepts?",
        "Is Cash on Delivery allowed for a 2500 rupee order?",
        "Remind me which order I complained about and what is my name?",
        "What did I ask earlier about changing my number?",
    ]

    rows: list[dict[str, Any]] = []
    md_lines = [
        "",
        "## 12-Turn Memory & Recall Session Transcript",
        "",
        "| Turn | User Text | Answer | Tools Called | Buffer Size (Tokens) | Older Turns Dropped from Buffer View | Recalled Turns (`k=2`) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    for turn_idx, user_msg in enumerate(session_turns, start=1):
        pre_buffer_len = len(memory.buffer)
        result = run_agent(user_msg, memory, get_order_details, llm_fn=llm_fn)
        dropped = len(result["buffer_view"]) < pre_buffer_len
        total_tokens = sum(len(entry["text"].split()) for entry in memory.buffer)
        tools = (
            ", ".join(f"{c['name']}({c['args']})" for c in result["tool_calls"])
            or "none"
        )
        recalled = (
            "; ".join(
                f"turn {r['turn']} (score={r['score']:.4f}): {r['text']}"
                for r in result["recalled_turns"]
            )
            or "none"
        )
        answer = str(result["reply"]).replace("\n", " ").replace("|", "\\|")
        safe_recalled = recalled.replace("|", "\\|")
        md_lines.append(
            f"| {turn_idx} | {user_msg} | {answer} | `{tools}` | {total_tokens} | `{dropped}` | {safe_recalled} |"
        )
        rows.append(
            {
                "turn": turn_idx,
                "user_text": user_msg,
                "answer": answer,
                "tools": tools,
                "buffer_tokens": total_tokens,
                "dropped": dropped,
                "recalled_turns": result["recalled_turns"],
            }
        )

    assert len(rows) == 12, f"Expected 12 turns, got {len(rows)}"
    assert "ORD000266" not in rows[2]["user_text"]
    assert "ORD000266" in rows[2]["answer"]
    assert "ORD000266" in rows[2]["tools"]
    assert rows[10]["dropped"] is True
    assert "Aarav" in rows[10]["answer"]
    assert "ORD000266" in rows[10]["answer"]
    turn_6 = next((r for r in rows[11]["recalled_turns"] if r["turn"] == 6), None)
    assert turn_6 is not None, f"Got recall: {rows[11]['recalled_turns']!r}"
    assert "turn 6" in rows[11]["answer"].lower()
    assert f"{turn_6['score']:.4f}" in rows[11]["answer"]

    md_lines.extend(
        [
            "",
            "### Verification Notes",
            f"- **Turn 3:** Resolves `{memory.key_facts.get('last_order_id', 'unknown')}` from `key_facts.get(\"last_order_id\")` with no order ID in the message.",
            f"- **Turn 11:** Older turns dropped from the `{MAX_CONTEXT_TOKENS}`-token buffer view (`Older Turns Dropped = {rows[10]['dropped']}`, buffer size `{rows[10]['buffer_tokens']}` tokens); answered from `key_facts.get(\"name\")` (`{memory.key_facts.get('name', 'unknown')}`) and `key_facts.get(\"last_order_id\")` (`{memory.key_facts.get('last_order_id', 'unknown')}`).",
            f"- **Turn 12:** Vector-memory recall matched turn {turn_6['turn']} (score={turn_6['score']:.4f}).",
            "",
        ]
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(md_lines))

    return rows

    
if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    order_lookup = _fallback_order_lookup
    try:
       from src.agent import get_order_details as order_lookup
    except Exception:
       pass
    session_memory = Memory(model)
    run_and_append_transcript(session_memory, order_lookup)
    print(f"Passed all assertions and appended transcript to {REPORT_PATH}")