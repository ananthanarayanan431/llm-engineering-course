"""Step 8: streaming, so you can watch a long run instead of waiting for it.

A deep agent can work for minutes. invoke() shows you nothing until the end. stream()
gives you events as they happen. There are three kinds, and you can ask for all of them:

    stream_mode="updates"    one event per finished STEP   ("the model answered", "a tool ran")
    stream_mode="messages"   one event per TOKEN           (for a typing effect)
    stream_mode="custom"     whatever YOUR tool sends      (progress: "searched 2 of 3")

Add subgraphs=True to also receive events from inside subagents. Each event then carries
a NAMESPACE that says who produced it:

    ()                     the main agent
    ("tools:<id>",)        a subagent started by the task tool

With several modes and subgraphs=True, every event is a tuple: (namespace, mode, data).

Run:  uv run 08_streaming.py
"""

import sys

from deepagents import create_deep_agent
from langchain.tools import tool
from langgraph.config import get_stream_writer

from helpers import user
from library import search_facts
from llm_config import get_chat_model

MAIN_PROMPT = (
    "You coordinate research on vector search. Delegate fact-finding to the researcher subagent "
    "with a complete task description, then answer in two sentences."
)


@tool
def search_with_progress(query: str) -> str:
    """Search the vector-search research library. Returns up to 3 matching facts."""
    write = get_stream_writer()  # anything you write here arrives in the "custom" stream
    write({"status": f"searching for {query!r}"})
    facts = search_facts(query)
    write({"status": f"found {len(facts)} facts"})
    return "\n".join(facts) or "No facts found."


def build_agent(model, researcher_model=None):
    researcher = {
        "name": "researcher",
        "description": "Finds facts about vector indexes in the research library.",
        "system_prompt": "Call search_with_progress, then return at most three bullet points.",
        "tools": [search_with_progress],
    }
    if researcher_model is not None:
        researcher["model"] = researcher_model
    return create_deep_agent(model=model, system_prompt=MAIN_PROMPT, subagents=[researcher])


def events(agent, request: str):
    """Turn the raw stream into simple (source, kind, text) events."""
    names: dict[tuple, str] = {(): "main"}  # namespace -> who is speaking

    stream = agent.stream(user(request), stream_mode=["updates", "messages", "custom"], subgraphs=True)
    for namespace, mode, data in stream:
        if mode == "messages":         # (token, metadata): metadata names the subagent
            token, metadata = data
            names.setdefault(namespace, metadata.get("lc_agent_name") or "subagent")
            if token.type == "AIMessageChunk" and token.text:
                yield names[namespace], "token", token.text
        elif mode == "updates":        # {node_name: state_update}
            for node in data:
                if node in ("model", "tools"):   # skip internal middleware steps
                    yield names.get(namespace, "subagent"), "step", node
        elif mode == "custom":         # whatever the tool wrote
            yield names.get(namespace, "subagent"), "progress", data["status"]


def main() -> None:
    request = " ".join(sys.argv[1:]) or "How much memory does HNSW need compared with IVF?"
    typing = False
    for source, kind, text in events(build_agent(get_chat_model()), request):
        if kind == "token":
            if not typing:
                print(f"[{source}] ", end="")
            print(text, end="", flush=True)
            typing = True
            continue
        if typing:
            print()
            typing = False
        print(f"[{source}] {kind}: {text}")
    print()


if __name__ == "__main__":
    main()
