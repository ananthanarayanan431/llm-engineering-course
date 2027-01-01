"""Step 2: planning with a to-do list (TodoListMiddleware).

Long tasks fail when the model forgets step 4 while it is busy with step 2. The fix is
simple: give it a `write_todos` tool. The list lives in agent STATE (result["todos"]), not
in the model's head, and the model rewrites it as it goes:

    pending -> in_progress -> completed

The tool does no work. It is a notepad that keeps the plan in front of the model on every
turn, and it gives your UI a progress bar for free.

Since deepagents 0.7 planning is opt-in: add TodoListMiddleware() yourself.

Run:  uv run 02_planning_with_todos.py
"""

import sys

from deepagents import create_deep_agent
from langchain.agents.middleware import TodoListMiddleware

from helpers import user
from library import search_library
from llm_config import get_chat_model

SYSTEM_PROMPT = (
    "You are a research assistant for vector search. For any task with more than one step, first "
    "call write_todos with your plan. Keep exactly one item in_progress, and mark items completed "
    "as soon as they are done. Use search_library for facts."
)
ICONS = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}


def build_agent(model):
    return create_deep_agent(
        model=model,
        tools=[search_library],
        system_prompt=SYSTEM_PROMPT,
        middleware=[TodoListMiddleware()],
    )


def format_todos(todos: list[dict]) -> str:
    return "\n".join(f"  {ICONS.get(todo.get('status'), '[?]')} {todo.get('content', '')}" for todo in todos)


def run(agent, request: str, show: bool = True) -> dict:
    """Stream the run and print the plan each time the agent rewrites it. Returns the final state."""
    state: dict = {}
    version, shown = 0, None
    for state in agent.stream(user(request), stream_mode="values"):
        todos = state.get("todos") or []
        # Compare with the last plan we printed. (Checking "was the last message a write_todos
        # result?" would miss a plan written in the same turn as another tool call.)
        if show and todos and todos != shown:
            version += 1
            print(f"\nPlan, version {version}:\n{format_todos(todos)}")
        shown = todos or shown
    return state


def main() -> None:
    request = " ".join(sys.argv[1:]) or (
        "Compare HNSW and IVF: research each one, then give me a three-line recommendation "
        "for a 5 million vector collection."
    )
    result = run(build_agent(get_chat_model()), request)
    print("\nAgent:", result["messages"][-1].text)


if __name__ == "__main__":
    main()
