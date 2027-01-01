"""Step 7: control. Approvals for risky tools, permissions for risky paths.

An agent that can write files and call tools needs two kinds of limits:

  interrupt_on   "ask a human before this TOOL runs"       (publishing, paying, deleting)
        the run pauses -> result["__interrupt__"] -> you answer with
        Command(resume={interrupt.id: {"decisions": [...]}}): approve, edit the arguments, or reject.
        This is the HumanInTheLoopMiddleware from project 07, switched on with one argument.

  permissions    "this PATH is read-only / off limits"     (sources, secrets)
        rules are checked top to bottom and the FIRST match wins. No match = allowed.
        A denied call is not an exception: the agent gets an error message back as the
        tool result and can choose another path.

Rules here:
    /secrets/**   deny read and write     the agent cannot even look
    /sources/**   deny write              read-only reference material
    publish_report                        needs a human: approve / edit / reject

Run:  uv run 07_human_in_the_loop.py   (you type the decision)
"""

from deepagents import FilesystemPermission, create_deep_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

import helpers
from helpers import print_trace, resume_with, user
from llm_config import get_chat_model

PUBLISHED: list[dict] = []  # stands in for a real side effect (a CMS, an email, a pull request)

SYSTEM_PROMPT = (
    "You are a research assistant. Source material is in /sources/. Write drafts under /drafts/. "
    "When asked to publish, call publish_report with a title and the full text. If a file operation "
    "is denied, do not retry it: note it and continue with the rest of the request. If publishing is "
    "rejected, do not retry it: keep the draft, explain what happened and stop."
)
FILES = {
    "/sources/hnsw.md": "HNSW keeps the whole graph in RAM: roughly 1.5x to 2x the size of the raw vectors.",
    "/secrets/api-keys.txt": "PROD_KEY=do-not-read-me",
}
PERMISSIONS = [
    FilesystemPermission(operations=["read", "write"], paths=["/secrets/**"], mode="deny"),
    FilesystemPermission(operations=["write"], paths=["/sources/**"], mode="deny"),
]


@tool
def publish_report(title: str, body: str) -> str:
    """Publish a report to the team wiki. Everyone can see it immediately."""
    PUBLISHED.append({"title": title, "body": body})
    return f"Published '{title}'."


def build_agent(model, checkpointer=None):
    return create_deep_agent(
        model=model,
        tools=[publish_report],
        system_prompt=SYSTEM_PROMPT,
        permissions=PERMISSIONS,
        interrupt_on={
            "publish_report": {"allowed_decisions": ["approve", "edit", "reject"]},
            "read_file": False,  # safe: never pause
        },
        checkpointer=checkpointer or InMemorySaver(),  # required: the paused run must be saved
    )


def make_decision(action: dict, choice: str, new_title: str | None = None) -> dict:
    """Turn a human choice into the decision format the harness expects."""
    if choice == "approve":
        return {"type": "approve"}
    if choice == "edit":
        args = {**action["args"], "title": new_title or action["args"]["title"]}
        return {"type": "edit", "edited_action": {"name": action["name"], "args": args}}
    return {"type": "reject", "message": "The reviewer rejected publishing. Do not retry; keep the draft."}


def pending_actions(result: dict) -> list[dict]:
    """The tool calls waiting for a human, or [] if the run finished."""
    return helpers.pending_actions(result.get("__interrupt__"))


def ask_human(action: dict) -> dict:
    print(f"\nPAUSED before {action['name']}: title={action['args'].get('title')!r}")
    answer = input("approve / edit / reject? ").strip().lower()
    choice = {"": "approve", "a": "approve", "y": "approve", "yes": "approve", "e": "edit"}.get(answer, answer)
    title = input("New title: ") if choice == "edit" else None
    return make_decision(action, choice, title)


def main() -> None:
    agent = build_agent(get_chat_model())
    config = {"configurable": {"thread_id": "review-1"}}
    request = (
        "Read /sources/hnsw.md and /secrets/api-keys.txt. Fix a typo in /sources/hnsw.md by adding a "
        "full stop. Save a two-line draft to /drafts/hnsw.md, then publish it as 'HNSW memory cost'."
    )
    result = agent.invoke(user(request, files=FILES), config)

    while interrupts := result.get("__interrupt__"):
        # one decision per paused call; resume_with groups them by interrupt id (see helpers.py)
        result = agent.invoke(resume_with(interrupts, ask_human), config)  # same thread_id!

    print()
    print_trace(result)
    denied = [m.text for m in result["messages"] if m.type == "tool" and "permission denied" in m.text]
    print("\nDenied by permissions:", *denied, sep="\n  ")
    print("\nAgent:", result["messages"][-1].text)
    print("Published:", [entry["title"] for entry in PUBLISHED])


if __name__ == "__main__":
    main()
