"""Step 3: the virtual filesystem, the agent's working memory outside the prompt.

A context window is small and expensive. A filesystem is large and cheap. So a deep agent
works like you do: it keeps long material in files and pulls in only the lines it needs.

    ls / glob    what is there?
    grep         which file mentions "RAM"?
    read_file    read those lines (with offset/limit for big files)
    write_file   save the draft          edit_file   change one string in it

By default the files are NOT on your disk. They are a dict in the agent's state
(StateBackend): result["files"] = {"/report.md": {"content": ...}}. That means:
  * they are saved by the checkpointer, so they survive across turns of one thread;
  * a different thread starts with an empty filesystem;
  * nothing the agent writes can touch your machine.

Run:  uv run 03_virtual_filesystem.py
"""

from deepagents import create_deep_agent
from langgraph.checkpoint.memory import InMemorySaver

from helpers import file_text, print_trace, user
from library import SAMPLE_NOTES
from llm_config import get_chat_model

SYSTEM_PROMPT = (
    "You are a research assistant. Your source material is in /notes/. Explore it with ls, grep "
    "and read_file instead of guessing. Write long output to a file with write_file and reply "
    "with a one-line summary and the file path."
)


def build_agent(model, checkpointer=None):
    return create_deep_agent(
        model=model,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer or InMemorySaver(),  # keeps the files between turns
    )


def thread(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def files_in(agent, thread_id: str) -> list[str]:
    """The paths stored in one thread's state."""
    return sorted(agent.get_state(thread(thread_id)).values.get("files", {}))


def main() -> None:
    agent = build_agent(get_chat_model())

    # Turn 1: seed three notes, ask for a report. The agent reads files, then writes one.
    result = agent.invoke(
        user("Which index uses the most memory? Write a short comparison to /report.md.", files=SAMPLE_NOTES),
        thread("a"),
    )
    print_trace(result)
    print("\nAgent:", result["messages"][-1].text)
    print("\nFiles in thread a:", files_in(agent, "a"))
    if "/report.md" in result["files"]:
        print("\n--- /report.md ---\n" + file_text(result, "/report.md"))

    # Turn 2, same thread: the report is still there, so the agent can edit it.
    turn_1_messages = len(result["messages"])
    result = agent.invoke(user("Add a final line to /report.md: 'Reviewed.'"), thread("a"))
    print("\nTurn 2, same thread:")
    print_trace(result, start=turn_1_messages)

    # A new thread has its own, empty filesystem.
    print("\nFiles in thread b:", files_in(agent, "b"))


if __name__ == "__main__":
    main()
