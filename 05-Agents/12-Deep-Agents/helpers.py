"""Small helpers shared by the numbered scripts: message building and 'spies'.

The spies show what the harness adds behind your back:
  ToolSpy    which tools the model is offered on each call
  PromptSpy  the final system prompt the model receives, and how many calls were made
"""

from deepagents.backends.utils import create_file_data
from langchain.agents.middleware import AgentMiddleware
from langchain_core.callbacks import BaseCallbackHandler


def user(text: str, files: dict[str, str] | None = None) -> dict:
    """Agent input: one user message, plus optional files for the default StateBackend."""
    state: dict = {"messages": [{"role": "user", "content": text}]}
    if files:
        state["files"] = {path: create_file_data(content) for path, content in files.items()}
    return state


def file_text(result: dict, path: str) -> str:
    """Read a file out of the agent's state (StateBackend keeps files under result['files'])."""
    return result["files"][path]["content"]


def tool_calls(result: dict, start: int = 0) -> list[tuple[str, dict]]:
    """Every tool call the MAIN agent made, in order, as (name, args).

    `start` skips earlier messages: pass the message count before a turn to see only that turn.
    """
    return [(call["name"], call["args"]) for message in result["messages"][start:]
            for call in getattr(message, "tool_calls", None) or []]


def print_trace(result: dict, start: int = 0) -> None:
    for name, args in tool_calls(result, start):
        first = str(next(iter(args.values()), ""))
        print(f"  tool call -> {name}({first[:70]!r})")


class ToolSpy(AgentMiddleware):
    """Records the tool names offered to the model. Pass it in middleware=[...]."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[str] = []

    def wrap_model_call(self, request, handler):
        self.seen = [tool["name"] if isinstance(tool, dict) else tool.name for tool in request.tools]
        return handler(request)


class PromptSpy(BaseCallbackHandler):
    """Records the system prompt of every model call. Pass it in config={'callbacks': [...]}.

    It counts calls made by subagents too, because callbacks flow down to them.
    """

    def __init__(self) -> None:
        self.system_prompts: list[str] = []

    @property
    def calls(self) -> int:
        return len(self.system_prompts)

    def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
        self.system_prompts.append(next((m.text for m in messages[0] if m.type == "system"), ""))
