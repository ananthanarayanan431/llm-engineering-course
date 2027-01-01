"""Step 11: letting the agent run code, with a human on the button.

So far the agent could only read and write files. With a backend that can run commands,
it gets one more tool, `execute`, and can check its own work: write a script, run it,
read the output, fix it.

    StateBackend / FilesystemBackend    no execute tool
    LocalShellBackend                   execute runs on YOUR machine      (this script)
    a sandbox backend                   execute runs in an isolated box   (production)

LocalShellBackend is NOT a sandbox. Commands run as you, and can reach any file you can.
virtual_mode protects the file tools only, not shell commands. So this script:
  * works in a fresh temporary folder,
  * passes a minimal environment (env=), so your API keys are not visible to commands,
  * pauses before EVERY command (interrupt_on={"execute": True}) and shows it to you.
Read each command before you approve it. Use this on your own laptop for learning only.
For anything a user can reach, use a sandbox (Daytona, Modal, LangSmith and others).

Run:  uv run 11_code_execution.py   (you approve or reject each command)
"""

import tempfile
from pathlib import Path

from deepagents import create_deep_agent
from deepagents.backends import LocalShellBackend
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from helpers import print_trace, user
from llm_config import get_chat_model

SYSTEM_PROMPT = (
    "You are a careful data analyst. Do arithmetic by writing a small Python script with "
    "write_file and running it with execute (python3 <file>), never in your head. "
    "Use relative file names in commands. If a command is rejected, stop and say so."
)


def build_agent(model, workdir: str | Path, checkpointer=None):
    return create_deep_agent(
        model=model,
        system_prompt=SYSTEM_PROMPT,
        backend=LocalShellBackend(
            root_dir=str(workdir),
            virtual_mode=True,                 # file tools cannot leave workdir
            env={"PATH": "/usr/bin:/bin"},     # commands see only this, not your real environment
            timeout=30,                        # seconds per command
        ),
        interrupt_on={"execute": {"allowed_decisions": ["approve", "reject"]}},
        checkpointer=checkpointer or InMemorySaver(),
    )


def pending_commands(result: dict) -> list[str]:
    """The shell commands waiting for approval, or [] if the run finished."""
    interrupts = result.get("__interrupt__")
    return [action["args"]["command"] for action in interrupts[0].value["action_requests"]] if interrupts else []


def run(agent, request: str, approve, thread_id: str = "code-1") -> dict:
    """Run to the end. `approve(command) -> bool` decides each command."""
    config = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke(user(request), config)
    while commands := pending_commands(result):
        decisions = [
            {"type": "approve"} if approve(command)
            else {"type": "reject", "message": "The user did not allow this command. Do not retry it."}
            for command in commands
        ]
        result = agent.invoke(Command(resume={"decisions": decisions}), config)
    return result


def ask_human(command: str) -> bool:
    print(f"\nThe agent wants to run:\n    {command}")
    return input("Run it? [y/N] ").strip().lower() in ("y", "yes")


def main() -> None:
    workdir = Path(tempfile.mkdtemp(prefix="deep-agent-code-"))
    print(f"Working folder: {workdir}")
    request = (
        "HNSW needs about 1.75x the raw vector size in RAM. For 5 million vectors of 768 float32 "
        "dimensions, how many GB is that? Compute it with a script."
    )
    result = run(build_agent(get_chat_model(), workdir), request, approve=ask_human)
    print()
    print_trace(result)
    print("\nAgent:", result["messages"][-1].text)
    print("Files the agent left behind:", sorted(p.name for p in workdir.iterdir()))


if __name__ == "__main__":
    main()
