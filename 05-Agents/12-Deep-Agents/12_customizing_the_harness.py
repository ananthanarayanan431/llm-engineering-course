"""Step 12: customizing the harness. Remove what you don't need, swap what you do.

Every built-in tool costs prompt tokens on every call, and every capability is a risk.
A good deep agent has the SMALLEST toolbox that does the job. Four ways to shape it:

  1) A read-only agent
     Pass your own FilesystemMiddleware(tools=[...]). It replaces the default one, and only
     the tools you list are offered. (Permissions from step 7 block PATHS; this removes TOOLS.)

  2) Your own graph as a subagent
     A subagent does not have to be an LLM agent. CompiledSubAgent wraps ANY LangGraph graph
     (project 06): a fixed pipeline, a RAG graph, a calculator. The main agent calls it with
     the same task tool.

  3) Replace the default helper
     Every deep agent has a "general-purpose" subagent: a copy of itself for side jobs.
     Define a subagent with that exact name to give it a cheaper model or a tighter prompt.

  4) Harness profiles: settings per MODEL
     register_harness_profile("provider:model", HarnessProfile(...)) changes what the
     harness does whenever that model is used: add a prompt suffix, or turn the
     general-purpose subagent off (which removes the task tool completely). A profile can
     also hide tools by name (excluded_tools) and replace tool descriptions.
     Profiles are global: register them once, at start-up, before you build agents.

Run:  uv run 12_customizing_the_harness.py
"""

from deepagents import (
    CompiledSubAgent,
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends import StateBackend
from deepagents.middleware import FilesystemMiddleware
from langgraph.graph import END, START, MessagesState, StateGraph

from helpers import PromptSpy, ToolSpy, print_trace, user
from library import SAMPLE_NOTES, search_library
from llm_config import LLM_MODEL, get_chat_model

READ_ONLY_TOOLS = ["ls", "read_file", "glob", "grep"]  # read_file must always be in the list


def build_read_only_agent(model, spy: ToolSpy | None = None):
    """1) Can look, cannot touch: no write_file, edit_file or delete."""
    return create_deep_agent(
        model=model,
        system_prompt="You answer questions about the notes in /notes/. You cannot change files.",
        middleware=[FilesystemMiddleware(backend=StateBackend(), tools=READ_ONLY_TOOLS), *([spy] if spy else [])],
    )


def build_memory_calculator():
    """A plain LangGraph graph with NO model: it parses '<vectors> x <dimensions>' and does the maths."""

    def calculate(state: MessagesState) -> dict:
        numbers = [int(word.replace(",", "")) for word in state["messages"][-1].text.split()
                   if word.replace(",", "").isdigit()]
        if len(numbers) < 2:
            return {"messages": [{"role": "ai", "content": "Give me two numbers: vectors and dimensions."}]}
        vectors, dimensions = numbers[:2]
        raw_gb = vectors * dimensions * 4 / 1e9  # float32 = 4 bytes
        return {"messages": [{"role": "ai", "content":
                f"raw vectors: {raw_gb:.1f} GB; HNSW (1.75x): {raw_gb * 1.75:.1f} GB; flat: {raw_gb:.1f} GB"}]}

    graph = StateGraph(MessagesState)
    graph.add_node("calculate", calculate)
    graph.add_edge(START, "calculate")
    graph.add_edge("calculate", END)
    return graph.compile(name="memory-calculator")


def build_agent_with_graph_subagent(model, helper_model=None, spy: ToolSpy | None = None):
    """2) + 3) A graph as a subagent, and our own general-purpose helper."""
    calculator = CompiledSubAgent(
        name="memory-calculator",
        description="Computes index memory in GB. Task description must be exactly: '<vectors> <dimensions>' as plain numbers.",
        runnable=build_memory_calculator(),
    )
    helper = {
        "name": "general-purpose",  # this exact name replaces the built-in helper
        "description": "Looks up facts in the research library. Use it for any question about index behaviour.",
        "system_prompt": "Use search_library and reply with at most three bullet points.",
        "tools": [search_library],
        **({"model": helper_model} if helper_model is not None else {}),
    }
    return create_deep_agent(
        model=model,
        system_prompt="Never do arithmetic yourself: use the memory-calculator subagent.",
        subagents=[calculator, helper],
        middleware=[spy] if spy else [],
    )


def register_lean_profile(model_key: str) -> None:
    """4) Whenever `model_key` is used: short answers and no subagents at all."""
    register_harness_profile(
        model_key,
        HarnessProfile(
            system_prompt_suffix="Keep every answer under 50 words.",
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),  # no task tool
        ),
    )


def main() -> None:
    model = get_chat_model()

    print("1) Read-only agent")
    spy = ToolSpy()
    result = build_read_only_agent(model, spy).invoke(user("Which note mentions k-means?", files=SAMPLE_NOTES))
    print("   Tools offered:", spy.seen)
    print_trace(result)
    print("   Agent:", result["messages"][-1].text)

    print("\n2) + 3) A LangGraph graph as a subagent, and a custom general-purpose helper")
    result = build_agent_with_graph_subagent(model).invoke(
        user("How many GB of RAM does HNSW need for 5,000,000 vectors of 768 dimensions?"))
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            print(f"   task -> {call['args'].get('subagent_type')}: {call['args'].get('description')!r}")
        if message.type == "tool":
            print(f"   report <- {message.text}")
    print("   Agent:", result["messages"][-1].text)

    print(f"\n4) Harness profile for {LLM_MODEL}")
    spy, prompts = ToolSpy(), PromptSpy()
    create_deep_agent(model=model, system_prompt="You are helpful.", middleware=[spy]).invoke(user("Say hello."))
    print("   Before:", spy.seen)
    register_lean_profile(LLM_MODEL)
    create_deep_agent(model=get_chat_model(), system_prompt="You are helpful.", middleware=[spy]).invoke(
        user("Say hello."), {"callbacks": [prompts]})
    print("   After: ", spy.seen, "(no task tool)")
    print("   The system prompt now ends with:", repr(prompts.system_prompts[0][-35:]))


if __name__ == "__main__":
    main()
