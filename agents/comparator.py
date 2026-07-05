"""
agents/comparator.py

The Comparator agent. .

Failure handling here: if the LLM's first output looks empty/broken,
retry once with a stricter prompt before giving up.
"""

from config import get_llm
from state import GraphState

SYSTEM_PROMPT = """You build clear comparisons to help someone make a decision.

Given research findings and the person's constraints, produce a comparison
of the realistic options found. For EACH option, use exactly this format:

Option: <name>
Price: <price or "unknown">
Pros: <short list>
Cons: <short list>
Fit: <how well it matches the constraints>
---

List 2-4 options this way. Do not use JSON. Do not add any other text
before or after the options.
"""

STRICT_RETRY_SUFFIX = """
IMPORTANT: Your previous attempt was empty or malformed. You MUST follow
the exact format shown above, with at least one "Option:" block. Try again.
"""


def _looks_valid(text: str) -> bool:
    return bool(text) and "Option:" in text


def comparator_node(state: GraphState) -> dict:
    llm = get_llm(temperature=0.2)

    findings_text = "\n".join(state["research_notes"])
    constraints_text = state["constraints"].get("raw_summary", state["user_query"])

    user_prompt = (
        f"Constraints: {constraints_text}\n\n"
        f"Research findings:\n{findings_text}"
    )

    response = llm.invoke([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ])

    text = response.content.strip()

    # Retry once with a stricter prompt if the output looks broken
    if not _looks_valid(text):
        retry_response = llm.invoke([
            {"role": "system", "content": SYSTEM_PROMPT + STRICT_RETRY_SUFFIX},
            {"role": "user", "content": user_prompt},
        ])
        text = retry_response.content.strip()

    return {
        "comparison_table": {"raw_text": text},
        "next_agent": "critic",
    }