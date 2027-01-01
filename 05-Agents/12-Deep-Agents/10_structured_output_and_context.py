"""Step 10: typed answers out, per-user settings in.

Two features you already met in project 07. They work the same in a deep agent, and they
also reach into subagents.

  STRUCTURED OUTPUT   response_format=IndexChoice
      The agent's final answer is a validated Pydantic object in result["structured_response"],
      not free text. Use it whenever code, not a person, reads the answer.
      A subagent can have its own response_format: its report then arrives as JSON.

  RUNTIME CONTEXT     context_schema=UserContext  +  agent.invoke(..., context=UserContext(...))
      Facts about THIS run (who is asking, their limits, a database handle). Tools read them
      from runtime.context. They are never put in the prompt, so the model cannot change
      them, and they flow to every subagent automatically.

Context is also how you keep users apart in long-term memory: the store namespace below
is built from runtime.context.user_id, so Asha and Ravi each get their own /memories/.

Run:  uv run 10_structured_output_and_context.py
"""

from dataclasses import dataclass
from typing import Literal

from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend
from langchain.tools import ToolRuntime, tool
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel, Field

from helpers import print_trace, user
from library import search_library
from llm_config import get_chat_model


@dataclass
class UserContext:
    user_id: str
    ram_budget_gb: int = 32


class IndexChoice(BaseModel):
    """The agent's final answer, as data."""

    index: Literal["flat", "hnsw", "ivf", "ivf_pq"] = Field(description="The recommended index type")
    fits_in_ram: bool = Field(description="True if the index fits the user's RAM budget")
    reason: str = Field(description="One sentence, with a number from the research")


class Evidence(BaseModel):
    """What the researcher subagent hands back."""

    facts: list[str] = Field(description="Facts copied from the library, each with a number")


@tool
def get_ram_budget(runtime: ToolRuntime[UserContext]) -> str:
    """Look up how much RAM the current user can spend on the index."""
    return f"The user's RAM budget is {runtime.context.ram_budget_gb} GB."


SYSTEM_PROMPT = (
    "You recommend a vector index. Check the user's RAM budget with get_ram_budget, check "
    "/memories/ for saved notes, get evidence from the researcher subagent, then give your answer."
)


def build_agent(model, store, researcher_model=None):
    researcher = {
        "name": "researcher",
        "description": "Finds facts about vector indexes. Returns a list of facts.",
        "system_prompt": "Use search_library, then return the facts you found.",
        "tools": [search_library],
        "response_format": Evidence,  # the main agent receives JSON, not prose
    }
    if researcher_model is not None:
        researcher["model"] = researcher_model
    return create_deep_agent(
        model=model,
        tools=[get_ram_budget],
        system_prompt=SYSTEM_PROMPT,
        subagents=[researcher],
        response_format=IndexChoice,
        context_schema=UserContext,
        backend=CompositeBackend(
            default=StateBackend(),
            # one memory folder per user: the namespace comes from the runtime context
            routes={"/memories/": StoreBackend(namespace=lambda runtime: ("memories", runtime.context.user_id))},
        ),
        store=store,
    )


def recommend(agent, question: str, context: UserContext) -> tuple[IndexChoice, dict]:
    result = agent.invoke(user(question), context=context)
    return result["structured_response"], result


def main() -> None:
    agent = build_agent(get_chat_model(), InMemoryStore())
    question = "I have 5 million vectors of 768 dimensions (about 15 GB raw). Which index should I use?"

    for context in (UserContext("asha", ram_budget_gb=64), UserContext("ravi", ram_budget_gb=8)):
        choice, result = recommend(agent, question, context)
        print(f"\n{context.user_id} (budget {context.ram_budget_gb} GB)")
        print_trace(result)
        print(f"  -> index={choice.index}  fits_in_ram={choice.fits_in_ram}")
        print(f"     {choice.reason}")
    print("\nSame question, same agent, different answers: the only difference was context=.")


if __name__ == "__main__":
    main()
