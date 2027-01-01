"""Step 4: backends decide WHERE the agent's files live, and for how long.

The file tools never change. The backend behind them does:

    StateBackend        a dict in graph state        one thread          (the default, step 3)
    FilesystemBackend   a real folder on your disk   until you delete it
    StoreBackend        a LangGraph store            across ALL threads  (long-term memory)
    CompositeBackend    a router: path prefix -> backend

The usual production shape is a CompositeBackend:

    /memories/...   -> StoreBackend   (survives: preferences, lessons learned)
    everything else -> StateBackend   (scratch space, thrown away with the thread)

This is the long-term memory from project 08, but the agent manages it itself with
write_file and read_file. No special memory tools are needed.

Run:  uv run 04_backends.py
"""

import tempfile
from pathlib import Path

from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend, StoreBackend
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from helpers import print_trace, user
from llm_config import get_chat_model

MEMORY_PROMPT = (
    "You are a research assistant. Files under /memories/ are saved forever and shared by all "
    "conversations. Everything else is scratch space for this conversation only. When the user "
    "states a lasting preference, save it to /memories/preferences.md. At the start of a task, "
    "check /memories/ for preferences and follow them."
)


def build_disk_agent(model, root_dir: str | Path):
    """Files are real files under root_dir.

    virtual_mode=True makes root_dir the agent's "/" and blocks paths that escape it
    (no ../.., no absolute paths to the rest of your disk). Always set it.
    """
    return create_deep_agent(
        model=model,
        system_prompt="You are a research assistant. Save your work as files.",
        backend=FilesystemBackend(root_dir=str(root_dir), virtual_mode=True),
    )


def build_memory_agent(model, store, checkpointer=None):
    """Scratch files in state, /memories/ in a store shared by every thread."""
    return create_deep_agent(
        model=model,
        system_prompt=MEMORY_PROMPT,
        backend=CompositeBackend(
            default=StateBackend(),
            routes={"/memories/": StoreBackend(namespace=lambda runtime: ("memories",))},
        ),
        store=store,  # the store is given to the agent, not to the backend
        checkpointer=checkpointer or InMemorySaver(),
    )


def thread(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def main() -> None:
    model = get_chat_model()

    print("1) FilesystemBackend: the agent writes a real file")
    workdir = Path(tempfile.mkdtemp(prefix="deep-agent-"))
    result = build_disk_agent(model, workdir).invoke(
        user("Write a two-line note about what a vector index is to /notes/index.md.")
    )
    print_trace(result)
    print("   On disk:", [str(p.relative_to(workdir)) for p in workdir.rglob("*") if p.is_file()], f"in {workdir}")

    print("\n2) CompositeBackend: /memories/ outlives the conversation")
    store = InMemoryStore()  # use PostgresStore in production so memories survive restarts
    agent = build_memory_agent(model, store)

    result = agent.invoke(
        user("Remember this for all future work: I want answers as bullet points, never more than three. "
             "Also jot a scratch note in /scratch.md."),
        thread("monday"),
    )
    print_trace(result)
    print("   Scratch files in Monday's thread:", sorted(result.get("files", {})))
    print("   Keys in the store:", [item.key for item in store.search(("memories",))])

    result = agent.invoke(user("Why would I pick HNSW over a flat index?"), thread("tuesday"))
    print_trace(result)
    print("   Scratch files in Tuesday's thread:", sorted(result.get("files", {})))
    print("\nAgent (Tuesday, a brand-new thread):\n" + result["messages"][-1].text)


if __name__ == "__main__":
    main()
