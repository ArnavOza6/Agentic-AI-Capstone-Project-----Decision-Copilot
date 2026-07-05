"""
agents/critic.py

The Critic agent. Reviews comparison_table and can send work back to Researcher (increments
retry_count). If retry_count gets too high, flags needs_human_review.
"""

from config import get_llm
from state import GraphState

MAX_RETRIES = 2  # after this many rejections, pause for a human instead

SYSTEM_PROMPT = """You review comparisons for quality before a user sees them.

Check the comparison against the original constraints and research findings.
Look for: missing tradeoffs, unsupported claims, bias toward one option
without justification, or options that don't actually fit the constraints.

Respond with exactly one line:
- "APPROVE:" followed by a short note on why it's good enough, OR
- "REJECT:" followed by specific feedback on what's missing or wrong.

Only reject for real, meaningful gaps - not minor style preferences.
"""


def critic_node(state: GraphState) -> dict:
    llm = get_llm(temperature=0)

    constraints_text = state["constraints"].get("raw_summary", state["user_query"])
    comparison_text = state["comparison_table"].get("raw_text", "")

    user_prompt = (
        f"Constraints: {constraints_text}\n\n"
        f"Comparison to review:\n{comparison_text}"
    )

    response = llm.invoke([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ])

    text = response.content.strip()

    if text.startswith("APPROVE:"):
        return {
            "critic_feedback": text[len("APPROVE:"):].strip(),
            "critic_approved": True,
            "next_agent": "end",
        }

    # text startswith "REJECT:"
    feedback = text[len("REJECT:"):].strip()
    new_retry_count = state["retry_count"] + 1

    if new_retry_count > MAX_RETRIES:
        # Too many rejections - stop looping, ask a human instead
        return {
            "critic_feedback": feedback,
            "critic_approved": False,
            "retry_count": new_retry_count,
            "needs_human_review": True,
            "next_agent": "human_review",
        }

    return {
        "critic_feedback": feedback,
        "critic_approved": False,
        "retry_count": new_retry_count,
        "next_agent": "researcher",
    }