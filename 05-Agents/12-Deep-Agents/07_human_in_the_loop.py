"""Step 7: control. Approvals for risky tools, permissions for risky paths.

An agent that can write files and call tools needs two kinds of limits:

  interrupt_on   "ask a human before this TOOL runs"       (publishing, paying, deleting)
        the run pauses -> result["__interrupt__"] -> you answer with
        Command(resume={"decisions": [...]}): approve, edit the arguments, or reject.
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
from langgraph.types import Command

from helpers import print_trace, user
from llm_config import get_chat_model

PUBLISHED: list[dict] = []  # stands in for a real side effect (a CMS, an email, a pull request)

SYSTEM_PROMPT = (
    "You are a research assistant. Source material is in /sources/. Write drafts under /drafts/. "
    "When asked to publish, call publish_report with a title and the full text. If a tool call is "
    "denied or rejected, do not retry it: explain what happened and stop."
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
    interrupts = result.get("__interrupt__")
    return interrupts[0].value["action_requests"] if interrupts else []


def main() -> None:
    agent = build_agent(get_chat_model())
    config = {"configurable": {"thread_id": "review-1"}}
    request = (
        "Read /sources/hnsw.md and /secrets/api-keys.txt. Fix a typo in /sources/hnsw.md by adding a "
        "full stop. Save a two-line draft to /drafts/hnsw.md, then publish it as 'HNSW memory cost'."
    )
    result = agent.invoke(user(request, files=FILES), config)

    while actions := pending_actions(result):
        decisions = []
        for action in actions:  # one decision per paused call, in the same order
            print(f"\nPAUSED before {action['name']}: title={action['args'].get('title')!r}")
            choice = input("approve / edit / reject? ").strip().lower() or "approve"
            title = input("New title: ") if choice == "edit" else None
            decisions.append(make_decision(action, choice, title))
        result = agent.invoke(Command(resume={"decisions": decisions}), config)  # same thread_id!

    print()
    print_trace(result)
    denied = [m.text for m in result["messages"] if m.type == "tool" and "permission denied" in m.text]
    print("\nDenied by permissions:", *denied, sep="\n  ")
    print("\nAgent:", result["messages"][-1].text)
    print("Published:", [entry["title"] for entry in PUBLISHED])


if __name__ == "__main__":
    main()
