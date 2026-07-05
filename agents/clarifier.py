"""
agents/clarifier.py

The Clarifier agent. 
Looks at user_query and decides if it has enough info to research,
or does it need to ask the human something first?

"""

from langgraph.types import interrupt
from config import get_llm
from state import GraphState

SYSTEM_PROMPT = """You help figure out if a decision-making request has enough
detail to research properly.

Look at the user's query. Decide:
- If key details are missing (budget, use case, must-have features, timeframe,
  location, etc. - whatever matters for THIS kind of decision), respond with
  exactly one line starting with "CLARIFY:" followed by 1-3 short questions,
  separated by semicolons.
- If the query already has enough to research (even if not perfectly detailed),
  respond with exactly one line starting with "OK:" followed by a short plain-
  English summary of the constraints you can extract.

Only ever respond with ONE line, starting with CLARIFY: or OK:. Nothing else.
"""


def clarifier_node(state: GraphState) -> dict:
    llm = get_llm(temperature=0)

    response = llm.invoke([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": state["user_query"]},
    ])

    text = response.content.strip()

    if text.startswith("CLARIFY:"):
        questions = text[len("CLARIFY:"):].strip()

        # Pausing the whole graph here and waits for a human answer.
        human_answer = interrupt({"questions": questions})

        # Once resumed, human_answer is whatever main.py passed back in.
        combined_info = f"{state['user_query']} | Additional info: {human_answer}"

        return {
            "constraints": {"raw_summary": combined_info},
            "needs_clarification": False,
            "next_agent": "researcher",
        }

    # text starts with "OK:"
    summary = text[len("OK:"):].strip()
    return {
        "constraints": {"raw_summary": summary},
        "needs_clarification": False,
        "next_agent": "researcher",
    }