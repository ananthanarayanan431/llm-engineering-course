"""Step 1: your first deep agent, and what the harness adds to a plain agent.

create_deep_agent is create_agent (project 07) with a middleware stack already installed.
You pass ONE tool. The model is offered that tool plus a filesystem (ls, read_file,
write_file, edit_file, delete, glob, grep) and `task` for delegating to subagents.

    create_agent(model, [search_library])        -> model sees 1 tool
    create_deep_agent(model, [search_library])   -> model sees 9 tools

Same loop, same LangGraph runtime: invoke, stream, threads and interrupts all work as before.

Run:  uv run 01_first_deep_agent.py "When is a flat index good enough?"
"""

import sys

from deepagents import create_deep_agent
from langchain.agents import create_agent

from helpers import ToolSpy, print_trace, user
from library import search_library
from llm_config import get_chat_model

SYSTEM_PROMPT = (
    "You are a research assistant for vector search. Use search_library to find facts before you "
    "answer. Answer in at most three sentences and never invent numbers."
)


def build_plain_agent(model, spy: ToolSpy | None = None):
    """The agent from project 07: only the tools you give it."""
    return create_agent(model, [search_library], system_prompt=SYSTEM_PROMPT, middleware=[spy] if spy else [])


def build_agent(model, spy: ToolSpy | None = None):
    """The same agent inside the Deep Agents harness."""
    return create_deep_agent(
        model=model,
        tools=[search_library],
        system_prompt=SYSTEM_PROMPT,
        middleware=[spy] if spy else [],
    )


def main() -> None:
    question = " ".join(sys.argv[1:]) or "When is a flat index good enough?"
    model = get_chat_model()

    plain_spy, deep_spy = ToolSpy(), ToolSpy()
    build_plain_agent(model, plain_spy).invoke(user(question))
    result = build_agent(model, deep_spy).invoke(user(question))

    print(f"create_agent offers the model       {len(plain_spy.seen)} tool : {plain_spy.seen}")
    print(f"create_deep_agent offers the model  {len(deep_spy.seen)} tools: {deep_spy.seen}\n")
    print_trace(result)
    print("\nAgent:", result["messages"][-1].text)


if __name__ == "__main__":
    main()
