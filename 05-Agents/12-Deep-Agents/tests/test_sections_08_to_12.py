"""Offline tests for steps 08-12: streaming, context, typed output, code execution, customizing."""

from langgraph.store.memory import InMemoryStore

from helpers import PromptSpy, ToolSpy, tool_calls, user
from library import SAMPLE_NOTES
from llm_config.testing import FakeToolModel, ai, load_script, tool_call

s8 = load_script("08_streaming.py")
s9 = load_script("09_context_management.py")
s10 = load_script("10_structured_output_and_context.py")
s11 = load_script("11_code_execution.py")
s12 = load_script("12_customizing_the_harness.py")


def tool_results(result):
    return [m.text for m in result["messages"] if m.type == "tool"]


# --- 08 ---------------------------------------------------------------------------------
def test_stream_has_steps_tokens_and_progress_from_main_and_subagent():
    main = FakeToolModel([tool_call("task", description="HNSW memory facts", subagent_type="researcher"),
                          ai("HNSW needs more RAM.")])
    researcher = FakeToolModel([tool_call("search_with_progress", query="HNSW memory"), ai("- 1.5x to 2x RAM")])
    events = list(s8.events(s8.build_agent(main, researcher_model=researcher), "memory?"))

    def text(source, kind):
        return [t for s, k, t in events if s == source and k == kind]

    assert "".join(text("main", "token")) == "HNSW needs more RAM."            # token by token
    assert "".join(text("researcher", "token")) == "- 1.5x to 2x RAM"          # named via lc_agent_name
    assert text("researcher", "progress") == ["searching for 'HNSW memory'", "found 3 facts"]  # custom events
    assert text("main", "step") == ["model", "tools", "model"]
    assert text("researcher", "step") == ["model", "tools", "model"]
    assert events.index(("researcher", "step", "tools")) < events.index(("main", "step", "tools"))  # nested in time


# --- 09 ---------------------------------------------------------------------------------
def test_large_tool_result_is_offloaded_to_a_file_the_agent_can_grep():
    model = FakeToolModel([
        tool_call("fetch_query_log"),
        tool_call("grep", pattern="TIMEOUT", path="/large_tool_results", output_mode="content"),
        ai("Query 0777 timed out."),
    ])
    result = s9.build_offloading_agent(model).invoke(user("what timed out?"))
    log_result, grep_result = tool_results(result)
    full_size = len(s9.fetch_query_log.invoke({}))

    assert full_size > 60_000 and len(log_result) < 2_000           # the model got a preview, not the log
    assert "/large_tool_results/" in log_result
    (path,) = result["files"]                                       # the whole log is in the filesystem
    assert len(result["files"][path]["content"]) == full_size
    assert "query 0777" in grep_result and "TIMEOUT" in grep_result  # and one grep finds the needle


def test_small_tool_results_are_left_alone():
    model = FakeToolModel([tool_call("fetch_query_log"), ai("ok")])
    result = s9.build_offloading_agent(model, token_limit=1_000_000).invoke(user("go"))
    assert len(tool_results(result)[0]) == len(s9.fetch_query_log.invoke({}))
    assert not result.get("files")


def test_long_conversation_is_summarized_for_the_model_but_kept_in_state():
    model = FakeToolModel([ai("a1"), ai("a2"), ai("a3"), ai("SUMMARY: 5M vectors, 64 GB"), ai("a4")])
    agent = s9.build_summarizing_agent(model)
    meter = s9.ContextMeter()
    config = {"configurable": {"thread_id": "t"}, "callbacks": [meter]}
    for number in range(4):
        result = agent.invoke(user(f"question {number}"), config)

    # calls 1-3 grow (1, 3, 5 messages); call 4 is the summarizer; call 5 sees summary + the 2 newest
    assert meter.sent[:3] == [1, 3, 5]
    assert meter.sent[-1] == 3
    assert "summarized" in meter.first_message[-1]
    assert len(result["messages"]) == 8                              # state still has the full history
    assert any(path.startswith("/conversation_history/") for path in result["files"])
    assert result["messages"][-1].text == "a4"


def test_compact_conversation_tool_is_offered():
    agent = s9.build_summarizing_agent(FakeToolModel([ai("hi")]))
    assert "compact_conversation" in agent.nodes["tools"].bound.tools_by_name


# --- 10 ---------------------------------------------------------------------------------
def test_structured_answer_and_context_reach_tools_and_memory_is_per_user():
    store = InMemoryStore()

    def agent_for(main_responses):
        researcher = FakeToolModel([tool_call("search_library", query="IVF memory"),
                                    tool_call("Evidence", facts=["IVF uses less memory than HNSW"])])
        return s10.build_agent(FakeToolModel(main_responses), store, researcher_model=researcher)

    ravi = s10.UserContext("ravi", ram_budget_gb=8)
    choice, result = s10.recommend(agent_for([
        tool_call("get_ram_budget"),
        tool_call("task", description="Find memory facts for IVF and HNSW", subagent_type="researcher"),
        tool_call("write_file", file_path="/memories/notes.md", content="Ravi: 8 GB budget"),
        tool_call("IndexChoice", index="ivf", fits_in_ram=True, reason="IVF uses less memory than HNSW."),
    ]), "which index?", ravi)

    assert isinstance(choice, s10.IndexChoice) and choice.index == "ivf" and choice.fits_in_ram
    budget, evidence, *_ = tool_results(result)
    assert budget == "The user's RAM budget is 8 GB."               # the tool read runtime.context
    assert '"facts"' in evidence and "IVF uses less memory" in evidence  # the subagent replied with JSON
    assert [item.key for item in store.search(("memories", "ravi"))] == ["/notes.md"]
    assert store.search(("memories", "asha")) == []                  # another user's memory is separate

    _, result = s10.recommend(agent_for([
        tool_call("read_file", file_path="/memories/notes.md"),
        tool_call("IndexChoice", index="hnsw", fits_in_ram=True, reason="64 GB is enough."),
    ]), "which index?", s10.UserContext("asha", ram_budget_gb=64))
    assert "not found" in tool_results(result)[0]                    # Asha cannot read Ravi's note


# --- 11 ---------------------------------------------------------------------------------
def _code_run(tmp_path, approve):
    model = FakeToolModel([
        tool_call("write_file", file_path="/ram.py", content="print(round(5_000_000 * 768 * 4 * 1.75 / 1e9, 1))"),
        tool_call("execute", command="python3 ram.py"),
        ai("About 26.9 GB."),
    ])
    asked = []

    def decide(command):
        asked.append(command)
        return approve

    return s11.run(s11.build_agent(model, tmp_path), "how much RAM?", approve=decide), asked


def test_agent_writes_a_script_and_runs_it_after_approval(tmp_path):
    result, asked = _code_run(tmp_path, approve=True)
    assert asked == ["python3 ram.py"]                               # the human saw the exact command
    assert (tmp_path / "ram.py").exists()
    output = tool_results(result)[-1]
    assert output.startswith("26.9") and "exit code 0" in output


def test_rejected_command_never_runs(tmp_path):
    result, asked = _code_run(tmp_path, approve=False)
    assert asked == ["python3 ram.py"]
    assert "did not allow" in tool_results(result)[-1] and "26.9" not in tool_results(result)[-1]


def test_execute_tool_exists_only_with_a_shell_backend(tmp_path):
    from deepagents import create_deep_agent

    plain, shell = ToolSpy(), ToolSpy()
    create_deep_agent(model=FakeToolModel([ai("x")]), middleware=[plain]).invoke(user("hi"))
    create_deep_agent(model=FakeToolModel([ai("x")]), middleware=[shell],
                      backend=s11.LocalShellBackend(root_dir=str(tmp_path), virtual_mode=True)).invoke(user("hi"))
    assert "execute" not in plain.seen
    assert "execute" in shell.seen


# --- 12 ---------------------------------------------------------------------------------
def test_read_only_agent_is_not_offered_write_tools():
    spy = ToolSpy()
    model = FakeToolModel([tool_call("grep", pattern="k-means", path="/notes"), ai("ivf.md")])
    result = s12.build_read_only_agent(model, spy).invoke(user("which note?", files=SAMPLE_NOTES))
    assert set(spy.seen) == {"ls", "read_file", "glob", "grep", "task"}
    assert tool_results(result)[0].strip() == "/notes/ivf.md"


def test_langgraph_graph_works_as_a_subagent_and_custom_helper_replaces_default():
    main = FakeToolModel([
        tool_call("task", description="5000000 768", subagent_type="memory-calculator"),
        tool_call("task", description="Why does HNSW need RAM?", subagent_type="general-purpose"),
        ai("About 26.9 GB."),
    ])
    helper = FakeToolModel([tool_call("search_library", query="HNSW RAM"), ai("- the graph lives in RAM")])
    prompts = PromptSpy()
    agent = s12.build_agent_with_graph_subagent(main, helper_model=helper)
    result = agent.invoke(user("how much RAM?"), {"callbacks": [prompts]})

    calculation, helper_report = tool_results(result)
    assert calculation == "raw vectors: 15.4 GB; HNSW (1.75x): 26.9 GB; flat: 15.4 GB"  # no model involved
    assert helper_report == "- the graph lives in RAM"
    assert prompts.calls == 5                                        # 3 main + 2 helper + 0 for the graph
    assert any("at most three bullet points" in prompt for prompt in prompts.system_prompts)
    assert [args["subagent_type"] for _, args in tool_calls(result)] == ["memory-calculator", "general-purpose"]


def test_harness_profile_applies_only_to_its_model():
    from deepagents import create_deep_agent

    class LeanFake(FakeToolModel):  # its profile key is the lower-cased class name
        pass

    s12.register_lean_profile("leanfake")
    lean, normal, prompts = ToolSpy(), ToolSpy(), PromptSpy()
    create_deep_agent(model=LeanFake([ai("x")]), system_prompt="Hi.", middleware=[lean]).invoke(
        user("hi"), {"callbacks": [prompts]})
    create_deep_agent(model=FakeToolModel([ai("x")]), middleware=[normal]).invoke(user("hi"))

    assert "task" not in lean.seen and "task" in normal.seen
    assert prompts.system_prompts[0].endswith("Keep every answer under 50 words.")
