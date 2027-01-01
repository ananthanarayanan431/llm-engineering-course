"""Step 13: everything together, a research agent that plans, delegates, follows a skill,
remembers you, and asks before it saves anything to your disk.

    you ─► main agent ── write_todos ──────────► plan in state                (step 2)
              │       ── task("researcher") ───► isolated research, 1 report   (step 5)
              │       ── read_file /skills/... ► the tech-brief skill          (step 6)
              │       ── write_file /briefs/.. ► PAUSE: you approve or reject  (step 7)
              └─► final answer

One filesystem, four places (CompositeBackend, step 4):

    /skills/     workspace/skills on disk     read-only   (permission: deny write)
    /memories/   .deep_agent/memories on disk survives    (AGENTS.md, loaded every run)
    /briefs/     .deep_agent/briefs on disk   the result  (permission: interrupt = ask first)
    everything else  state                    scratch, gone when the thread ends

Run:  uv run 13_research_agent.py "HNSW or IVF for 5 million vectors?"
"""

import shutil
import sys
from pathlib import Path

from deepagents import FilesystemPermission, create_deep_agent
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from langchain.agents.middleware import TodoListMiddleware
from langgraph.checkpoint.memory import InMemorySaver

from helpers import resume_with, user
from library import search_library
from llm_config import get_chat_model

HERE = Path(__file__).parent
WORKSPACE = HERE / "workspace"
DATA_DIR = HERE / ".deep_agent"  # git-ignored: your memories and saved briefs

SYSTEM_PROMPT = (
    "You are a research lead for vector search questions.\n"
    "1. Plan first: call write_todos, keep one item in_progress, mark items completed as you go.\n"
    "2. Never answer from memory. Delegate fact-finding to the researcher subagent with a complete, "
    "self-contained task description.\n"
    "3. If a skill matches the request, read its SKILL.md and follow it exactly.\n"
    "4. Save the finished brief under /briefs/. If saving is rejected, show the brief in your reply instead.\n"
    "5. When the user states a lasting preference, add it to /memories/AGENTS.md with edit_file."
)
RESEARCHER = {
    "name": "researcher",
    "description": "Finds facts about vector indexes in the research library. Use for any question that needs evidence.",
    "system_prompt": (
        "You are a meticulous researcher. Call search_library several times with different keywords. "
        "Return at most five bullet points with numbers. No prose, and never invent facts."
    ),
    "tools": [search_library],
}
PERMISSIONS = [
    FilesystemPermission(operations=["write"], paths=["/skills/**"], mode="deny"),       # skills are read-only
    FilesystemPermission(operations=["write"], paths=["/briefs/**"], mode="interrupt"),  # ask before saving
]


def prepare_data_dir(data_dir: Path = DATA_DIR) -> Path:
    """Create the memory and output folders; start memory from the sample AGENTS.md."""
    (data_dir / "memories").mkdir(parents=True, exist_ok=True)
    (data_dir / "briefs").mkdir(parents=True, exist_ok=True)
    if not (data_dir / "memories" / "AGENTS.md").exists():
        shutil.copy(WORKSPACE / "AGENTS.md", data_dir / "memories" / "AGENTS.md")
    return data_dir


def build_agent(model, data_dir: Path = DATA_DIR, researcher_model=None, checkpointer=None):
    data_dir = prepare_data_dir(data_dir)

    def disk(folder: Path) -> FilesystemBackend:
        return FilesystemBackend(root_dir=str(folder), virtual_mode=True)

    researcher = {**RESEARCHER, **({"model": researcher_model} if researcher_model is not None else {})}
    return create_deep_agent(
        model=model,
        system_prompt=SYSTEM_PROMPT,
        middleware=[TodoListMiddleware()],
        subagents=[researcher],
        backend=CompositeBackend(
            default=StateBackend(),
            routes={
                "/skills/": disk(WORKSPACE / "skills"),
                "/memories/": disk(data_dir / "memories"),
                "/briefs/": disk(data_dir / "briefs"),
            },
        ),
        skills=["/skills/"],
        memory=["/memories/AGENTS.md"],
        permissions=PERMISSIONS,
        checkpointer=checkpointer or InMemorySaver(),
    )


def run_until_pause(agent, payload, config: dict, show: bool = True) -> tuple:
    """Stream one leg of the run, printing progress. Returns the interrupts waiting for approval."""
    printed = run_until_pause.printed  # tool-call ids already shown (a resumed run replays the paused call)
    for namespace, update in agent.stream(payload, config, stream_mode="updates", subgraphs=True):
        who = "researcher" if namespace else "main"
        for node, node_update in update.items():
            if node == "__interrupt__":
                continue  # read from saved state below: the stream repeats a subagent's pause at each level
            for message in (node_update or {}).get("messages", []):
                if not show:
                    continue
                for call in getattr(message, "tool_calls", None) or []:
                    if call["id"] in printed:
                        continue
                    printed.add(call["id"])
                    if call["name"] == "write_todos":
                        marks = {"pending": " ", "in_progress": ">", "completed": "x"}
                        print("  [main      ] plan: " + "  ".join(
                            f"[{marks.get(todo.get('status'), '?')}] {todo.get('content', '')}"
                            for todo in call["args"].get("todos", []) if isinstance(todo, dict)))
                    else:
                        print(f"  [{who:10}] {call['name']}({str(next(iter(call['args'].values()), ''))[:60]!r})")
    return agent.get_state(config).interrupts  # every pause still waiting, each with its id


run_until_pause.printed = set()


def run(agent, request: str, thread_id: str = "brief-1", decide=None, show: bool = True) -> dict:
    """Run to completion. `decide(action) -> decision dict` answers each approval request."""
    config = {"configurable": {"thread_id": thread_id}}
    payload = user(request)
    while interrupts := run_until_pause(agent, payload, config, show):
        payload = resume_with(interrupts, decide or ask_human)  # answers grouped by interrupt id
    return agent.get_state(config).values


def ask_human(action: dict) -> dict:
    print(f"\nPAUSED: the agent wants to run {action['name']} on {action['args'].get('file_path')!r}")
    if input("Save this file to your disk? [Y/n] ").strip().lower() in ("", "y", "yes"):
        return {"type": "approve"}
    return {"type": "reject", "message": "The user declined saving. Show the brief in your reply instead."}


def main() -> None:
    request = " ".join(sys.argv[1:]) or "Write a tech brief: HNSW or IVF for a 5 million vector collection?"
    state = run(build_agent(get_chat_model()), request)
    print("\nAgent:", state["messages"][-1].text)
    saved = sorted(p.name for p in (DATA_DIR / "briefs").glob("*.md"))
    print(f"\nSaved briefs in {DATA_DIR / 'briefs'}: {saved}")
    print(f"Memory file: {DATA_DIR / 'memories' / 'AGENTS.md'}")


if __name__ == "__main__":
    main()
