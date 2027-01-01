"""Step 5: subagents, which keep the main agent's context small.

Research is noisy: ten searches and five file reads produce thousands of tokens, and the
main agent needs only the conclusion. The built-in `task` tool hands a job to a subagent:

    main agent ──task(description, subagent_type="researcher")──► researcher
        ▲                                                          runs its own loop:
        └───────────── ONE message: the final report ◄──────────── search, search, search

  * Isolated context: the subagent sees only the task description, not your conversation.
  * Single handoff: it returns one report. Its tool calls never enter the main context.
  * Own prompt, tools and model: give the researcher a cheap model and only search_library.

In project 11 you wrapped sub-agents as tools by hand. Here a subagent is a dict.
Every deep agent also gets a "general-purpose" subagent with the main agent's own tools.

Run:  uv run 05_subagents.py
"""

import sys

from deepagents import create_deep_agent

from helpers import PromptSpy, user
from library import search_library
from llm_config import get_chat_model

MAIN_PROMPT = (
    "You coordinate research on vector search. Delegate every fact-finding job to the researcher "
    "subagent with the task tool, and give it a complete, self-contained description (it cannot "
    "see this conversation). Then write the final answer yourself from its report."
)
RESEARCHER_PROMPT = (
    "You are a meticulous researcher. Call search_library several times with different keywords. "
    "Return at most five bullet points with numbers. No prose, and never invent facts."
)


def researcher_spec(model=None) -> dict:
    """A subagent is a dict. The DESCRIPTION is what the main agent reads to decide when to use it."""
    spec = {
        "name": "researcher",
        "description": "Finds facts about vector indexes in the research library. Use for any question that needs evidence.",
        "system_prompt": RESEARCHER_PROMPT,
        "tools": [search_library],  # only what it needs; it still gets its own filesystem tools
    }
    if model is not None:
        spec["model"] = model  # e.g. a cheaper model; defaults to the main agent's model
    return spec


def build_agent(model, researcher_model=None):
    return create_deep_agent(
        model=model,
        system_prompt=MAIN_PROMPT,
        subagents=[researcher_spec(researcher_model)],
        # no tools=[...] here: the main agent must delegate to get facts
    )


def run(agent, request: str, callbacks=None, show: bool = True) -> dict:
    """Stream with subgraphs=True so we can see inside the subagent. Returns what each side saw."""
    main_messages, subagent_steps = [], 0
    stream = agent.stream(user(request), {"callbacks": callbacks or []}, stream_mode="updates", subgraphs=True)
    for namespace, update in stream:
        who = "subagent" if namespace else "main"  # an empty namespace means the top-level graph
        for node_update in update.values():
            for message in (node_update or {}).get("messages", []):
                if who == "main":
                    main_messages.append(message)
                else:
                    subagent_steps += 1
                if not show:
                    continue
                for call in getattr(message, "tool_calls", None) or []:
                    print(f"  [{who:8}] calls {call['name']}({str(next(iter(call['args'].values()), ''))[:60]!r})")
                if message.type == "tool" and who == "main":
                    print(f"  [{who:8}] receives the report ({len(message.text)} characters)")
    return {"answer": main_messages[-1].text, "main_messages": main_messages, "subagent_steps": subagent_steps}


def main() -> None:
    request = " ".join(sys.argv[1:]) or "Should a 5 million vector collection use HNSW or IVF? Give me the trade-off."
    spy = PromptSpy()
    outcome = run(build_agent(get_chat_model()), request, [spy])
    print("\nAgent:", outcome["answer"])
    print(f"\nMessages added to the MAIN context: {len(outcome['main_messages'])}")
    print(f"Messages that stayed inside the subagent: {outcome['subagent_steps']}")
    print(f"LLM calls in total: {spy.calls}  (delegation costs calls and saves context)")


if __name__ == "__main__":
    main()
