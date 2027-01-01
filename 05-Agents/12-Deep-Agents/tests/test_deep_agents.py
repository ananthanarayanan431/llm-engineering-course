"""Offline tests: a scripted fake model drives each deep agent. Run: uv run pytest"""

from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from helpers import PromptSpy, ToolSpy, file_text, tool_calls, user
from library import SAMPLE_NOTES, search_facts
from llm_config.testing import FakeToolModel, ai, load_script, tool_call

s1 = load_script("01_first_deep_agent.py")
s2 = load_script("02_planning_with_todos.py")
s3 = load_script("03_virtual_filesystem.py")
s4 = load_script("04_backends.py")
s5 = load_script("05_subagents.py")
s6 = load_script("06_skills_and_memory.py")
s7 = load_script("07_human_in_the_loop.py")
s13 = load_script("13_research_agent.py")

FILE_TOOLS = {"ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep"}


def tool_results(result):
    return [m.text for m in result["messages"] if m.type == "tool"]


def test_library_ranks_by_word_overlap():
    assert search_facts("HNSW RAM memory")[0].startswith("HNSW keeps the whole graph in RAM")
    assert search_facts("quantum chromodynamics") == []


# --- 01 ---------------------------------------------------------------------------------
def test_harness_adds_filesystem_and_task_tools():
    plain, deep = ToolSpy(), ToolSpy()
    s1.build_plain_agent(FakeToolModel([ai("hi")]), plain).invoke(user("hi"))
    result = s1.build_agent(
        FakeToolModel([tool_call("search_library", query="flat index"), ai("Below 100k vectors.")]), deep
    ).invoke(user("When is flat enough?"))

    assert plain.seen == ["search_library"]
    assert set(deep.seen) == FILE_TOOLS | {"task", "search_library"}
    assert "execute" not in deep.seen  # only offered with a sandbox backend
    assert [m.type for m in result["messages"]] == ["human", "ai", "tool", "ai"]  # same loop as create_agent


# --- 02 ---------------------------------------------------------------------------------
def test_todos_live_in_state_and_are_rewritten():
    model = FakeToolModel([
        tool_call("write_todos", todos=[{"content": "Research HNSW", "status": "in_progress"},
                                        {"content": "Recommend", "status": "pending"}]),
        tool_call("search_library", query="HNSW"),
        tool_call("write_todos", todos=[{"content": "Research HNSW", "status": "completed"},
                                        {"content": "Recommend", "status": "completed"}]),
        ai("Use HNSW."),
    ])
    state = s2.run(s2.build_agent(model), "compare", show=False)
    assert [todo["status"] for todo in state["todos"]] == ["completed", "completed"]
    assert s2.format_todos(state["todos"]).splitlines()[0] == "  [x] Research HNSW"


# --- 03 ---------------------------------------------------------------------------------
def test_files_live_in_state_per_thread():
    model = FakeToolModel([
        tool_call("grep", pattern="RAM", path="/notes"),
        tool_call("read_file", file_path="/notes/hnsw.md"),
        tool_call("write_file", file_path="/report.md", content="HNSW uses the most memory."),
        ai("Saved to /report.md"),
        tool_call("edit_file", file_path="/report.md", old_string="memory.", new_string="memory.\nReviewed."),
        ai("Added."),
    ])
    agent = s3.build_agent(model)
    result = agent.invoke(user("write a report", files=SAMPLE_NOTES), s3.thread("a"))
    grep_result, read_result, *_ = tool_results(result)
    assert grep_result.strip() == "/notes/hnsw.md"            # only one note mentions RAM
    assert "HNSW is a graph index" in read_result
    assert file_text(result, "/report.md") == "HNSW uses the most memory."

    result = agent.invoke(user("add a line"), s3.thread("a"))  # same thread: the file is still there
    assert file_text(result, "/report.md").endswith("Reviewed.")
    assert s3.files_in(agent, "a") == ["/notes/flat.md", "/notes/hnsw.md", "/notes/ivf.md", "/report.md"]
    assert s3.files_in(agent, "b") == []                       # another thread: empty filesystem


# --- 04 ---------------------------------------------------------------------------------
def test_filesystem_backend_writes_real_files_inside_root(tmp_path):
    model = FakeToolModel([
        tool_call("write_file", file_path="/notes/index.md", content="An index speeds up search."),
        tool_call("read_file", file_path="/../../etc/passwd"),  # virtual_mode blocks escaping the root
        ai("done"),
    ])
    result = s4.build_disk_agent(model, tmp_path).invoke(user("write a note"))
    assert (tmp_path / "notes" / "index.md").read_text() == "An index speeds up search."
    assert "root:" not in tool_results(result)[1]


def test_composite_backend_keeps_memories_across_threads():
    store = InMemoryStore()
    monday = s4.build_memory_agent(FakeToolModel([
        tool_call("write_file", file_path="/memories/preferences.md", content="Max three bullets."),
        tool_call("write_file", file_path="/scratch.md", content="temp"),
        ai("Saved."),
    ]), store)
    result = monday.invoke(user("remember"), s4.thread("monday"))
    assert sorted(result["files"]) == ["/scratch.md"]                            # scratch -> state
    assert [item.key for item in store.search(("memories",))] == ["/preferences.md"]  # memory -> store

    tuesday = s4.build_memory_agent(FakeToolModel([
        tool_call("read_file", file_path="/memories/preferences.md"),
        tool_call("read_file", file_path="/scratch.md"),
        ai("- fast\n- accurate"),
    ]), store)
    memory, scratch = tool_results(tuesday.invoke(user("why HNSW?"), s4.thread("tuesday")))
    assert "Max three bullets." in memory
    assert "not found" in scratch


# --- 05 ---------------------------------------------------------------------------------
def test_subagent_work_stays_out_of_the_main_context():
    main = FakeToolModel([
        tool_call("task", description="Find memory and recall facts for HNSW and IVF.", subagent_type="researcher"),
        ai("Use HNSW if RAM allows."),
    ])
    researcher = FakeToolModel([
        tool_call("search_library", query="HNSW memory"),
        tool_call("search_library", query="IVF recall"),
        ai("- HNSW: 1.5x to 2x RAM\n- IVF: less memory"),
    ])
    spy = PromptSpy()
    outcome = s5.run(s5.build_agent(main, researcher_model=researcher), "HNSW or IVF?", [spy], show=False)

    assert outcome["answer"] == "Use HNSW if RAM allows."
    # Main context: the task call, ONE report, the answer. The two searches never enter it.
    assert [m.type for m in outcome["main_messages"]] == ["ai", "tool", "ai"]
    assert outcome["main_messages"][1].text == "- HNSW: 1.5x to 2x RAM\n- IVF: less memory"
    assert outcome["subagent_steps"] == 5   # ai, tool, ai, tool, ai inside the researcher
    assert spy.calls == 5                   # 2 main + 3 researcher: delegation costs calls
    assert s5.RESEARCHER_PROMPT in spy.system_prompts  # the researcher ran with its own prompt


# --- 06 ---------------------------------------------------------------------------------
def test_skill_descriptions_are_in_the_prompt_but_bodies_load_on_demand():
    root = s6.copy_workspace()
    model = FakeToolModel([
        tool_call("read_file", file_path="/skills/tech-brief/SKILL.md"),
        tool_call("read_file", file_path="/skills/tech-brief/references/template.md"),
        ai("Brief written."),
    ])
    result, prompt = s6.ask(s6.build_agent(model, root), "Write a tech brief")

    assert "tech-brief" in prompt and "comparison-table" in prompt     # level 1: always
    assert "Keep the whole brief under 200 words" not in prompt        # level 2: not until read
    skill_body, template = tool_results(result)
    assert "Keep the whole brief under 200 words" in skill_body
    assert "**Recommendation:**" in template                           # level 3: a reference file


def test_memory_is_loaded_every_run_and_the_agent_can_update_it():
    root = s6.copy_workspace()
    _, prompt = s6.ask(s6.build_agent(FakeToolModel([ai("ok")]), root), "hi")
    assert "Write for a busy engineer" in prompt and "dollars" not in prompt

    model = FakeToolModel([
        tool_call("edit_file", file_path="/AGENTS.md",
                  old_string="- (none yet; add lasting preferences here when the user states them)",
                  new_string="- Give costs in US dollars per month."),
        ai("Noted."),
    ])
    s6.ask(s6.build_agent(model, root), "Always give costs in dollars")
    _, prompt = s6.ask(s6.build_agent(FakeToolModel([ai("ok")]), root), "new session")  # a brand-new agent
    assert "Give costs in US dollars per month." in prompt
    assert "dollars" not in (s6.WORKSPACE / "AGENTS.md").read_text()  # the copy changed, not the repo file


# --- 07 ---------------------------------------------------------------------------------
def _review(decision_for):
    s7.PUBLISHED.clear()
    model = FakeToolModel([
        tool_call("read_file", file_path="/secrets/api-keys.txt"),
        tool_call("edit_file", file_path="/sources/hnsw.md", old_string="vectors.", new_string="vectors!"),
        tool_call("write_file", file_path="/drafts/hnsw.md", content="HNSW needs RAM."),
        tool_call("publish_report", title="HNSW memory cost", body="HNSW needs RAM."),
        ai("Finished."),
    ])
    agent = s7.build_agent(model)
    config = {"configurable": {"thread_id": "t"}}
    result = agent.invoke(user("go", files=s7.FILES), config)
    actions = s7.pending_actions(result)
    assert [a["name"] for a in actions] == ["publish_report"]  # paused only at the risky tool
    assert s7.PUBLISHED == []                                  # nothing happened yet
    result = agent.invoke(Command(resume={"decisions": [decision_for(actions[0])]}), config)
    assert s7.pending_actions(result) == []
    return result


def test_permissions_deny_and_approval_publishes():
    result = _review(lambda action: s7.make_decision(action, "approve"))
    secret, source_edit, draft, published = tool_results(result)
    assert "permission denied for read on /secrets/api-keys.txt" in secret
    assert "permission denied for write on /sources/hnsw.md" in source_edit
    assert "do-not-read-me" not in secret
    assert result["files"]["/sources/hnsw.md"]["content"].endswith("vectors.")  # unchanged
    assert "/drafts/hnsw.md" in result["files"]
    assert published == "Published 'HNSW memory cost'."


def test_human_can_edit_or_reject_the_publish_call():
    _review(lambda action: s7.make_decision(action, "edit", new_title="DRAFT: HNSW memory cost"))
    assert [entry["title"] for entry in s7.PUBLISHED] == ["DRAFT: HNSW memory cost"]

    result = _review(lambda action: s7.make_decision(action, "reject"))
    assert s7.PUBLISHED == []
    assert "rejected publishing" in tool_results(result)[-1]


# --- 13 ---------------------------------------------------------------------------------
def _capstone(tmp_path, decision):
    main = FakeToolModel([
        tool_call("write_todos", todos=[{"content": "Research", "status": "in_progress"},
                                        {"content": "Write brief", "status": "pending"}]),
        tool_call("task", description="Find memory, recall and build-time facts for HNSW and IVF.",
                  subagent_type="researcher"),
        tool_call("read_file", file_path="/skills/tech-brief/SKILL.md"),
        tool_call("write_file", file_path="/skills/tech-brief/SKILL.md", content="hacked"),
        tool_call("write_file", file_path="/briefs/hnsw-vs-ivf.md", content="# HNSW vs IVF\n**Recommendation:** HNSW."),
        tool_call("write_todos", todos=[{"content": "Research", "status": "completed"},
                                        {"content": "Write brief", "status": "completed"}]),
        ai("Recommendation: HNSW."),
    ])
    researcher = FakeToolModel([tool_call("search_library", query="HNSW IVF memory"), ai("- HNSW: 1.5x to 2x RAM")])
    agent = s13.build_agent(main, data_dir=tmp_path, researcher_model=researcher)
    asked = []

    def decide(action):
        asked.append((action["name"], action["args"]["file_path"]))
        return decision

    state = s13.run(agent, "HNSW or IVF?", decide=decide, show=False)
    return state, asked


def test_capstone_plans_delegates_uses_a_skill_and_saves_after_approval(tmp_path):
    state, asked = _capstone(tmp_path, {"type": "approve"})

    assert asked == [("write_file", "/briefs/hnsw-vs-ivf.md")]          # the only pause
    assert (tmp_path / "briefs" / "hnsw-vs-ivf.md").read_text().startswith("# HNSW vs IVF")
    assert [todo["status"] for todo in state["todos"]] == ["completed", "completed"]
    assert state["messages"][-1].text == "Recommendation: HNSW."
    assert [name for name, _ in tool_calls(state)] == [
        "write_todos", "task", "read_file", "write_file", "write_file", "write_todos"]
    results = [m.text for m in state["messages"] if m.type == "tool"]
    assert results[1] == "- HNSW: 1.5x to 2x RAM"                        # the researcher's one report
    assert "permission denied for write on /skills/tech-brief/SKILL.md" in results[3]
    assert "hacked" not in (s13.WORKSPACE / "skills" / "tech-brief" / "SKILL.md").read_text()
    assert (tmp_path / "memories" / "AGENTS.md").exists()                # memory seeded for the next run


def test_capstone_rejected_save_writes_nothing(tmp_path):
    state, asked = _capstone(tmp_path, {"type": "reject", "message": "No thanks."})
    assert len(asked) == 1
    assert list((tmp_path / "briefs").iterdir()) == []
    assert state["messages"][-1].text == "Recommendation: HNSW."


# --- regressions from code review ---------------------------------------------------------
def test_lone_punctuation_in_a_query_matches_nothing():
    assert search_facts("quantum chromodynamics ?") == []
    assert s1.search_library.invoke({"query": "? ! ."}) == "No facts found. Try different keywords."


def test_plan_is_printed_even_when_written_in_the_same_turn_as_a_search(capsys):
    from langchain_core.messages import AIMessage

    plan_and_search = AIMessage(content="", tool_calls=[
        {"name": "write_todos", "id": "c1", "args": {"todos": [{"content": "Research", "status": "in_progress"}]}},
        {"name": "search_library", "id": "c2", "args": {"query": "HNSW"}},
    ])
    state = s2.run(s2.build_agent(FakeToolModel([plan_and_search, ai("Done.")])), "compare")
    assert state["messages"][-2].name == "search_library"      # the plan result is NOT the last message
    assert capsys.readouterr().out.count("Plan, version") == 1  # yet the plan was shown, once


def test_unknown_todo_status_does_not_break_the_progress_display(tmp_path, capsys):
    from helpers import plan_items

    assert s2.format_todos([{"content": "x", "status": "done"}]) == "  [?] x"
    assert plan_items([{"content": "x", "status": ["in_progress"]}]) == [("?", "x")]   # unhashable status
    assert plan_items(None) == [] and plan_items("oops") == [] and plan_items({"a": 1}) == []
    assert plan_items(["text", None, {"status": "completed"}, {"content": 7, "status": "pending"}]) == [
        ("x", ""), (" ", "7")]

    main = FakeToolModel([
        tool_call("write_todos", todos=[{"content": "Research", "status": "done"}]),  # not a valid status
        ai("Recovered."),
    ])
    state = s13.run(s13.build_agent(main, data_dir=tmp_path), "go", thread_id="bad-plan")
    assert "[?] Research" in capsys.readouterr().out
    assert state["messages"][-1].text == "Recovered."           # the run went on after the bad call

    for number, bad_todos in enumerate([None, "oops", [{"content": "Research", "status": ["in_progress"]}]]):
        main = FakeToolModel([tool_call("write_todos", todos=bad_todos), ai("Recovered.")])
        state = s13.run(s13.build_agent(main, data_dir=tmp_path), "go", thread_id=f"bad-{number}")
        assert state["messages"][-1].text == "Recovered."       # the stream survived every bad shape


def test_two_subagents_pausing_at_once_are_each_approved(tmp_path):
    from langchain_core.messages import AIMessage

    two_tasks = AIMessage(content="", tool_calls=[
        {"name": "task", "id": "t1", "args": {"description": "Write brief A", "subagent_type": "researcher"}},
        {"name": "task", "id": "t2", "args": {"description": "Write brief B", "subagent_type": "researcher"}},
    ])
    researcher = FakeToolModel([
        tool_call("write_file", file_path="/briefs/a.md", content="A"),
        tool_call("write_file", file_path="/briefs/b.md", content="B"),
        ai("saved"), ai("saved"),
    ])
    agent = s13.build_agent(FakeToolModel([two_tasks, ai("Both saved.")]), data_dir=tmp_path,
                            researcher_model=researcher)
    asked = []

    def decide(action):
        asked.append(action["args"]["file_path"])
        return {"type": "approve"}

    state = s13.run(agent, "two briefs", thread_id="parallel", decide=decide, show=False)
    assert sorted(asked) == ["/briefs/a.md", "/briefs/b.md"]    # both pauses reached the human
    assert sorted(p.name for p in (tmp_path / "briefs").iterdir()) == ["a.md", "b.md"]
    assert state["messages"][-1].text == "Both saved."


def test_resume_with_groups_decisions_under_each_interrupt_id():
    from types import SimpleNamespace

    from helpers import pending_actions, resume_with

    interrupts = [
        SimpleNamespace(id="i1", value={"action_requests": [{"name": "a"}, {"name": "b"}]}),
        SimpleNamespace(id="i2", value={"action_requests": [{"name": "c"}]}),
    ]
    assert [action["name"] for action in pending_actions(interrupts)] == ["a", "b", "c"]
    command = resume_with(interrupts, lambda action: {"type": "approve", "for": action["name"]})
    assert command.resume == {
        "i1": {"decisions": [{"type": "approve", "for": "a"}, {"type": "approve", "for": "b"}]},
        "i2": {"decisions": [{"type": "approve", "for": "c"}]},
    }
