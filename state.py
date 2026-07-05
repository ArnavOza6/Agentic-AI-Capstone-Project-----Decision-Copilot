"""

Rules for writing to the state:
- Each agent node ONLY writes to its own designated key(s), plus `next_agent`.
- Accumulating fields (things that grow over the run) use Annotated + a reducer
  function, so repeated writes APPEND instead of overwriting.
- Everything else is a plain field that gets overwritten with the latest value.
"""

from typing import TypedDict, Annotated, List, Optional


def append_str_list(existing: List[str], new: List[str]) -> List[str]:
    return existing + new


class GraphState(TypedDict):
    # --- input ---
    user_query: str

    # --- Clarifier agent ---
    constraints: Optional[dict]        

    # --- Researcher agent (accumulates across retries) ---
    research_notes: Annotated[List[str], append_str_list]
    research_confidence: Optional[str]  

    # --- Comparator agent ---
    comparison_table: Optional[dict]

    # --- Critic agent---
    critic_feedback: Optional[str]
    critic_approved: bool

    # --- Supervisor / control flow ---
    next_agent: str
    retry_count: int                    # increments each time Critic sends work back
    needs_human_review: bool            # set True if retry_count exceeds threshold