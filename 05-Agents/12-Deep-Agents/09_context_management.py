"""Step 9: context management. What the harness does when there is too much to read.

A model can only read so much at once (its context window). Long runs overflow it in two
ways, and the harness handles both for you. Nothing to switch on.

  1) ONE tool result is huge (a log file, a web page, a big query result)
     OFFLOADING: the result is saved to a file under /large_tool_results/ and the model
     gets a short preview plus the path. It can then grep or read just the part it needs.
     Default limit: about 20,000 tokens per tool result.

  2) The CONVERSATION gets long (dozens of turns)
     SUMMARIZATION: older messages are replaced, for the model only, by a summary.
     The full history stays in state and a copy is saved under /conversation_history/,
     so nothing is lost. Default trigger: 85% of the model's context window.

Both limits are set very low in this script so you can see them happen in a few seconds.
You can also hand the agent a `compact_conversation` tool to summarize when it chooses.

Run:  uv run 09_context_management.py
"""

from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from deepagents.middleware import FilesystemMiddleware, SummarizationMiddleware
from deepagents.middleware.summarization import create_summarization_tool_middleware
from langchain.tools import tool
from langchain_core.callbacks import BaseCallbackHandler
from langgraph.checkpoint.memory import InMemorySaver

from helpers import print_trace, user
from llm_config import get_chat_model


@tool
def fetch_query_log() -> str:
    """Fetch today's vector-database query log. It is long: 1,500 lines."""
    lines = [f"query {i:04d}: index=hnsw latency={5 + i % 40}ms status=ok" for i in range(1500)]
    lines[777] = "query 0777: index=ivf latency=4200ms status=TIMEOUT nprobe=512"
    return "\n".join(lines)


def build_offloading_agent(model, token_limit: int = 500):
    """Passing our own FilesystemMiddleware replaces the default one (same name = replaced in place)."""
    return create_deep_agent(
        model=model,
        tools=[fetch_query_log],
        system_prompt=(
            "You investigate database incidents. If a tool result is saved to a file, search that "
            "file with grep instead of reading all of it."
        ),
        middleware=[FilesystemMiddleware(backend=StateBackend(), tool_token_limit_before_evict=token_limit)],
    )


def build_summarizing_agent(model, trigger_messages: int = 6, keep_messages: int = 2, checkpointer=None):
    """Summarize once the conversation passes `trigger_messages`; keep the newest `keep_messages` as they are."""
    return create_deep_agent(
        model=model,
        system_prompt="You are a concise assistant for vector search. Answer in one sentence.",
        middleware=[
            SummarizationMiddleware(
                model,  # the model that writes the summary; pass a cheaper one with summarizer=
                backend=StateBackend(),
                trigger=("messages", trigger_messages),
                keep=("messages", keep_messages),
            ),
            create_summarization_tool_middleware(model, StateBackend()),  # adds compact_conversation
        ],
        checkpointer=checkpointer or InMemorySaver(),
    )


class ContextMeter(BaseCallbackHandler):
    """Records how many messages the model was SENT on each call (not what is stored in state)."""

    def __init__(self) -> None:
        self.sent: list[int] = []
        self.first_message: list[str] = []

    def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
        conversation = [m for m in messages[0] if m.type != "system"]
        self.sent.append(len(conversation))
        self.first_message.append(conversation[0].text)


def main() -> None:
    model = get_chat_model()

    print("1) Offloading: a 1,500-line tool result")
    result = build_offloading_agent(model).invoke(user("Which query timed out today, and why might it have?"))
    log_result = next(m for m in result["messages"] if m.type == "tool" and m.name == "fetch_query_log")
    print(f"   The tool returned {len(fetch_query_log.invoke({})):,} characters.")
    print(f"   The model received {len(log_result.text):,} characters: a preview and a file path.")
    print("   Saved in the filesystem:", sorted(result["files"]))
    print_trace(result)
    print("\nAgent:", result["messages"][-1].text)

    print("\n2) Summarization: a conversation longer than the limit (6 messages here)")
    agent = build_summarizing_agent(model)
    meter = ContextMeter()
    config = {"configurable": {"thread_id": "long-chat"}, "callbacks": [meter]}
    questions = [
        "My collection has 5 million vectors and 64 GB of RAM. Remember that.",
        "What is HNSW in one sentence?",
        "What is IVF in one sentence?",
        "What is product quantization in one sentence?",
        "Given my collection size, which index should I start with?",
    ]
    for question in questions:
        result = agent.invoke(user(question), config)
    print("   Messages sent to the model on each call:", meter.sent)
    print("   Messages stored in state (the full history):", len(result["messages"]))
    print("   Saved in the filesystem:", sorted(result.get("files", {})))
    print("   The model's view now starts with:", repr(meter.first_message[-1][:70]))
    print("\nAgent:", result["messages"][-1].text)


if __name__ == "__main__":
    main()
