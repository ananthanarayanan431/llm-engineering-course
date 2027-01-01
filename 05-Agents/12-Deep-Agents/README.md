# Deep Agents

> **Stage 05 · Agents** · ~5 hours · Prerequisites: [07 · LangChain Agents and Middleware](../07-LangChain-Agents-and-Middleware) and [11 · Multi-Agent Supervisor](../11-Multi-Agent-Supervisor)

**New to the idea? Read [CONCEPTS.md](CONCEPTS.md) first.** It explains every feature in plain words with one everyday comparison. Keep [CHEATSHEET.md](CHEATSHEET.md) open while you code: every argument, tool and default on one page.

## What you'll learn
- What an **agent harness** is, and what `create_deep_agent` adds on top of `create_agent`.
- **Planning** with a to-do list, and the **virtual filesystem** the agent uses as working memory.
- **Backends**: where files live (state, disk, store), and how that gives long-term memory.
- **Subagents**, **skills** and **memory files**: three ways to keep the main prompt small.
- **Control**: human approval, path permissions, and safe **code execution**.
- **Streaming** a long run, and how the harness handles **context that is too big**.
- **Typed output**, **per-user context**, and **customizing** the harness itself.

## Why it matters
A simple agent loop works for tasks of a few steps. On long tasks it fails in predictable ways. A deep agent has a ready-made answer for each one:

| What goes wrong in a long task | What the harness gives the agent | Section |
|---|---|---|
| It forgets the plan halfway through | A to-do list kept in state | 2 |
| Tool results fill the context window | A filesystem to keep them in | 3, 9 |
| Nothing survives the conversation | Backends that store files for good | 4 |
| One prompt has to cover every job | Subagents with their own prompt and context | 5 |
| You paste the same instructions each time | Skills, read only when needed | 6 |
| It knows nothing about you next time | Memory files, loaded on every run | 6 |
| It can do damage | Approvals, permissions, sandboxed code | 7, 11 |
| You stare at a blank screen for minutes | Streaming from the agent and its subagents | 8 |

These are the ideas behind coding agents such as Claude Code. [Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview) packages them as a library.

## How it works
A deep agent is not a new kind of agent. It is the tool-calling loop you already know, with useful middleware already installed:

```
LangGraph            the runtime: state, checkpoints, streaming, interrupts        (project 06)
   └─ create_agent   the loop: model ⇄ tools, plus middleware hooks                (project 07)
        └─ create_deep_agent   that loop + a ready-made middleware stack
                 always on:  files (ls, read_file, write_file, edit_file, delete, glob, grep)
                             subagents (task)
                             context compression (offloading + summarization)
                 opt-in:     to-dos, skills, memory, approvals, permissions, code execution
```

It returns a normal LangGraph graph, so everything from the earlier projects still works: `invoke`, `stream`, `thread_id`, checkpointers, `Command(resume=...)`.

### Which one should I use?
| Use… | When… |
|---|---|
| A LangGraph graph | You know the steps in advance and want to control every edge |
| `create_agent` | A short task with a few tools; you want the smallest prompt and lowest cost |
| `create_deep_agent` | Long, open-ended work: research, coding, multi-file writing |

A deep agent offers the model more tools on every call, so each step costs more tokens. Don't use one for a two-step lookup.

## The thirteen sections
One script per section. All use the same small scenario: a research assistant for **vector search** with an offline fact library (`library.py`), so you need no web-search key.

### Part 1 · The basics

#### 1 · Your first deep agent → [`01_first_deep_agent.py`](01_first_deep_agent.py)
**In plain words:** same agent as before, but it arrives with a toolbox already attached.

```python
agent = create_deep_agent(model=model, tools=[search_library], system_prompt=SYSTEM_PROMPT)
agent.invoke({"messages": [{"role": "user", "content": "When is a flat index good enough?"}]})
```
```
create_agent offers the model       1 tool : ['search_library']
create_deep_agent offers the model  9 tools: ['ls', 'read_file', 'write_file', 'edit_file', 'delete', 'glob', 'grep', 'task', 'search_library']
```
**Look for:** the message sequence is still `human → ai → tool → ai`. The loop did not change, only the toolbox.

#### 2 · Planning with to-dos → [`02_planning_with_todos.py`](02_planning_with_todos.py)
**In plain words:** the agent writes a checklist and ticks items off, so it doesn't lose its place.

```python
agent = create_deep_agent(model=model, tools=[search_library], middleware=[TodoListMiddleware()])
```
```
Plan, version 1:                    Plan, version 2:
  [>] Research HNSW and IVF           [x] Research HNSW and IVF
  [ ] Recommend                       [x] Recommend
```
The `write_todos` tool does no work. It is a notepad stored in state (`result["todos"]`), which is also handy for showing progress in a UI.
**Look for:** the agent rewrites the whole list each time. Planning is opt-in since `deepagents` 0.7, so you add the middleware yourself.

#### 3 · The virtual filesystem → [`03_virtual_filesystem.py`](03_virtual_filesystem.py)
**In plain words:** a desk drawer. The agent puts long material in files and takes out only the page it needs.

```python
result = agent.invoke({
    "messages": [{"role": "user", "content": "Which index uses the most memory? Write /report.md."}],
    "files": {"/notes/hnsw.md": create_file_data("# HNSW\n- keeps the whole graph in RAM ...")},   # files to start with
}, {"configurable": {"thread_id": "a"}})

result["files"]["/report.md"]["content"]     # what the agent wrote
```
By default these are **not** files on your disk. They are a dictionary in the agent's state.
**Look for:** the report is still there on turn 2 of thread `a`, and thread `b` starts empty.

#### 4 · Backends and long-term memory → [`04_backends.py`](04_backends.py)
**In plain words:** the backend decides where the drawer is: on the desk (gone tonight), or in the office archive (kept for good).

| Backend | Files live in | They last |
|---|---|---|
| `StateBackend` (default) | graph state | for one conversation |
| `FilesystemBackend(root_dir, virtual_mode=True)` | a real folder | until deleted |
| `StoreBackend(namespace=...)` | a LangGraph store | across all conversations |
| `CompositeBackend(default, routes)` | wherever each path prefix is sent | per route |

```python
backend = CompositeBackend(
    default=StateBackend(),                                                        # scratch: this conversation
    routes={"/memories/": StoreBackend(namespace=lambda runtime: ("memories",))},  # kept for good
)
agent = create_deep_agent(model=model, backend=backend, store=InMemoryStore(), checkpointer=InMemorySaver())
```
**Look for:** Monday's conversation saves a preference under `/memories/`. Tuesday's brand-new conversation can read it, but cannot see Monday's scratch file.
**Careful:** `FilesystemBackend` touches real files. Always pass `virtual_mode=True`, and never point it at a folder with secrets.

### Part 2 · Keeping the prompt small

#### 5 · Subagents → [`05_subagents.py`](05_subagents.py)
**In plain words:** hand a messy job to a colleague and get back a one-page summary, not their whole desk.

```python
researcher = {
    "name": "researcher",
    "description": "Finds facts about vector indexes. Use for any question that needs evidence.",
    "system_prompt": "You are a meticulous researcher. ... Return at most five bullet points.",
    "tools": [search_library],
}
agent = create_deep_agent(model=model, system_prompt=MAIN_PROMPT, subagents=[researcher])
```
```
  [main    ] calls task('Find memory and recall facts for HNSW and IVF.')
  [subagent] calls search_library('HNSW memory')
  [subagent] calls search_library('IVF recall')
  [main    ] receives the report (41 characters)
```
**Look for:** the counts at the end. The main conversation grows by 3 messages while 5 stay inside the subagent. The price is more model calls. The subagent cannot see your conversation, so the task description must say everything it needs.

#### 6 · Skills and memory → [`06_skills_and_memory.py`](06_skills_and_memory.py)
**In plain words:** memory is the sticky note on the monitor (always in view). A skill is a manual on the shelf (opened only when needed).

| | Memory (`AGENTS.md`) | Skill (`skills/<name>/SKILL.md`) |
|---|---|---|
| Loaded | Whole file, every run | Name + description at start; the body only when a task matches |
| Good for | House rules, user preferences | Step-by-step procedures, templates |
| Cost | Every token, every call | A line or two until it is used |

```python
agent = create_deep_agent(
    model=model,
    backend=FilesystemBackend(root_dir=workspace, virtual_mode=True),
    skills=["/skills/"],      # a folder whose sub-folders each hold a SKILL.md
    memory=["/AGENTS.md"],    # put into the system prompt on every run
)
```
See [`workspace/`](workspace) for a real memory file and two real skills.
**Look for:** the script shows the skill *description* is in the prompt and the skill *body* is not, until the agent calls `read_file('/skills/tech-brief/SKILL.md')`. Then the agent edits `AGENTS.md`, and a brand-new agent starts with that change.

### Part 3 · Staying in control

#### 7 · Human approval and permissions → [`07_human_in_the_loop.py`](07_human_in_the_loop.py)
**In plain words:** two locks. One asks your manager before a risky *action*. The other locks certain *drawers*.

```python
agent = create_deep_agent(
    model=model,
    tools=[publish_report],
    permissions=[
        FilesystemPermission(operations=["read", "write"], paths=["/secrets/**"], mode="deny"),
        FilesystemPermission(operations=["write"], paths=["/sources/**"], mode="deny"),
    ],
    interrupt_on={"publish_report": {"allowed_decisions": ["approve", "edit", "reject"]}},
    checkpointer=InMemorySaver(),          # required: the paused run must be saved somewhere
)
result = agent.invoke(request, config)
while interrupts := result.get("__interrupt__"):
    answers = {i.id: {"decisions": [{"type": "approve"} for _ in i.value["action_requests"]]} for i in interrupts}
    result = agent.invoke(Command(resume=answers), config)                                 # same thread_id
```
Answers are grouped by interrupt id because more than one pause can be waiting (two subagents working in parallel can each stop). `helpers.resume_with` does this for every script.
Permission rules are checked top to bottom and the **first match wins**. No match means allowed.
**Look for:** a denied read is not a crash. The agent gets `Error: permission denied for read on /secrets/api-keys.txt` as the tool result and carries on. Nothing is published until you decide.

#### 8 · Streaming → [`08_streaming.py`](08_streaming.py)
**In plain words:** a live progress feed instead of a loading spinner.

| `stream_mode` | You get | Use it for |
|---|---|---|
| `"updates"` | one event per finished step | "the researcher is searching…" |
| `"messages"` | one event per token | a typing effect |
| `"custom"` | whatever your tool sends | progress bars ("found 3 facts") |

```python
for namespace, mode, data in agent.stream(inputs, stream_mode=["updates", "messages", "custom"], subgraphs=True):
    source = "main" if not namespace else "a subagent"      # namespace says who produced the event
```
```
[main] step: model
[researcher] progress: searching for 'HNSW memory'
[researcher] progress: found 3 facts
[researcher] - 1.5x to 2x RAM
[main] HNSW needs more RAM than IVF.
```
**Look for:** `subgraphs=True` is what lets you see inside the subagent. Without it you only see the main agent.

#### 9 · Context management → [`09_context_management.py`](09_context_management.py)
**In plain words:** when the desk is full, the agent files big papers away and replaces old notes with a summary. You don't switch this on; it is always there.

| Problem | What the harness does | Default limit |
|---|---|---|
| One tool result is huge | **Offloading:** saves it to `/large_tool_results/…`, gives the model a preview and the path | ~20,000 tokens |
| The conversation is long | **Summarization:** the model sees a summary plus the newest messages; the full history stays in state and in `/conversation_history/…` | 85% of the model's window |

```
The tool returned 68,826 characters.
The model received 1,136 characters: a preview and a file path.
...
Messages sent to the model on each call: [1, 3, 5, 8, 3, 5]
Messages stored in state (the full history): 10
```
The script sets both limits very low so you can watch them happen.
**Look for:** after offloading, the agent finds one line among 1,500 with a single `grep`. After summarization, the count drops from 8 back to 3, but nothing is deleted from state.

#### 10 · Structured output and runtime context → [`10_structured_output_and_context.py`](10_structured_output_and_context.py)
**In plain words:** the agent fills in a form instead of writing a letter, and it checks the ID badge of whoever is asking.

```python
agent = create_deep_agent(
    model=model,
    tools=[get_ram_budget],              # reads runtime.context.ram_budget_gb
    response_format=IndexChoice,         # a Pydantic model -> result["structured_response"]
    context_schema=UserContext,
)
result = agent.invoke(inputs, context=UserContext("ravi", ram_budget_gb=8))
result["structured_response"].index      # "ivf_pq"
```
Context is data about *this run*. It is not in the prompt, so the model cannot change it, and subagents receive it too.
**Look for:** the same agent and the same question give different answers for Asha (64 GB) and Ravi (8 GB). Their `/memories/` are separate as well, because the store namespace uses `runtime.context.user_id`.

#### 11 · Code execution → [`11_code_execution.py`](11_code_execution.py)
**In plain words:** give the agent a calculator it can program, but keep your finger on the power switch.

```python
agent = create_deep_agent(
    model=model,
    backend=LocalShellBackend(root_dir=workdir, virtual_mode=True, env={"PATH": "/usr/bin:/bin"}),
    interrupt_on={"execute": {"allowed_decisions": ["approve", "reject"]}},   # ask before EVERY command
    checkpointer=InMemorySaver(),
)
```
The `execute` tool appears only when the backend can run commands.
**Careful:** `LocalShellBackend` runs commands on **your machine**, as you. It is for learning on your own laptop. For anything real users can reach, use a [sandbox backend](https://docs.langchain.com/oss/python/deepagents/sandboxes), which runs the same `execute` tool inside an isolated box.
**Look for:** the agent writes `ram.py`, asks to run `python3 ram.py`, and reads the output back. If you say no, the command never runs.

#### 12 · Customizing the harness → [`12_customizing_the_harness.py`](12_customizing_the_harness.py)
**In plain words:** take tools out of the toolbox you don't want the agent to have, and swap in your own.

| You want… | Do this |
|---|---|
| A read-only agent | `middleware=[FilesystemMiddleware(backend=..., tools=["ls", "read_file", "glob", "grep"])]` |
| Your own LangGraph graph as a subagent | `CompiledSubAgent(name=..., description=..., runnable=graph)` |
| A different default helper | a subagent named exactly `"general-purpose"` |
| Settings tied to one model | `register_harness_profile("provider:model", HarnessProfile(...))` |

**Look for:** the calculator subagent contains no model at all. It is plain Python inside a graph, and the main agent still calls it with `task`. After the profile is registered, the `task` tool disappears for that model.

### Part 4 · Everything together

#### 13 · Capstone: a research agent → [`13_research_agent.py`](13_research_agent.py)
One agent that plans, delegates research, follows the `tech-brief` skill, loads memory, streams its progress, and asks before saving to your disk.

```
you ─► main agent ── write_todos ──────────► plan in state
          │       ── task("researcher") ───► isolated research, one report back
          │       ── read_file /skills/... ► the tech-brief skill
          │       ── write_file /briefs/.. ► PAUSE: you approve or reject
          └─► final answer
```

| Path | Lives in | Rule |
|---|---|---|
| `/skills/` | `workspace/skills` on disk | read-only (`mode="deny"` on write) |
| `/memories/` | `.deep_agent/memories` on disk | `AGENTS.md`, loaded every run |
| `/briefs/` | `.deep_agent/briefs` on disk | `mode="interrupt"`: ask a human before each write |
| everything else | state | scratch, gone with the conversation |

**Look for:** `mode="interrupt"` is the third permission mode. It uses the approval flow from section 7, but triggers on *where* the agent writes instead of *which tool* it calls.

## Features explained without a script
These need a server, an extra service or a paid sandbox, so they are explained in [CONCEPTS.md](CONCEPTS.md#features-without-a-script) with the code to start from: **async subagents**, **forked subagents**, **dynamic subagents and the JavaScript interpreter**, **sandbox backends**, **MCP tools**, **prompt caching**, **images and PDFs**, and **managed deployment**.

## Run it
```bash
cd 05-Agents/12-Deep-Agents
uv run 01_first_deep_agent.py "When is a flat index good enough?"
uv run 02_planning_with_todos.py
uv run 03_virtual_filesystem.py
uv run 04_backends.py
uv run 05_subagents.py
uv run 06_skills_and_memory.py
uv run 07_human_in_the_loop.py              # interactive: approve / edit / reject
uv run 08_streaming.py
uv run 09_context_management.py
uv run 10_structured_output_and_context.py
uv run 11_code_execution.py                 # interactive: approve each shell command
uv run 12_customizing_the_harness.py
uv run 13_research_agent.py "HNSW or IVF for 5 million vectors?"   # interactive: asks before saving
uv run pytest                               # 30 offline tests, no API key needed
```
The model comes from `LLM_MODEL` in the repo-root `.env` (default `openai:gpt-6-luna`). Deep agents depend on reliable tool calling and on following long instructions, so a strong model gives much better results here than a small local one.

## Files
| File | What it is |
|------|------------|
| [`CONCEPTS.md`](CONCEPTS.md) | Every feature in plain words: what, why, how to switch it on, common mistakes |
| [`CHEATSHEET.md`](CHEATSHEET.md) | One-page reference: arguments, tools, backends, modes, defaults |
| `library.py` | Offline fact library, the `search_library` tool and sample notes |
| `helpers.py` | `user()` input builder; `resume_with()` for approvals; `ToolSpy` and `PromptSpy` to see what the model is given |
| `workspace/` | A memory file (`AGENTS.md`) and two skills (`tech-brief`, `comparison-table`) |
| `01` … `13` | One script per section, each with a `build_agent(model)` you can reuse |
| `tests/` | 30 offline tests: a scripted fake model drives every script |

## Exercises
1. **(1)** Ask a question that needs no research. Does the deep agent still use the extra tools? What does that say about cost?
2. **(5)** Add a `fact-checker` subagent that receives the draft answer and the researcher's notes and returns only the unsupported claims.
3. **(6)** Write a third skill, `eli5`, that explains a topic for a beginner. Check the agent picks the right skill for three different requests.
4. **(7)** Reorder the permission rules so an `allow` on `/**` comes first. Which files can the agent read now, and why?
5. **(8)** Add a fourth event kind to `events()`: the tool calls a subagent makes, with their arguments.
6. **(9)** Raise `token_limit` until offloading stops. Roughly how many characters is that for this log?
7. **(10)** Add a `confidence: float` field to `IndexChoice` and make the agent reject its own answer below 0.6.
8. **(11)** Let the agent run `python3` commands without asking, but still ask for everything else. (Hint: `interrupt_on` accepts a `when` condition; see the docs.)
9. **(13)** Replace the `interrupt` permission rule with `interrupt_on={"write_file": True}`. Which extra pauses appear, and which version would you ship?
10. **(13)** Run the capstone with [tracing on](../../06-Evaluation/03-Tracing-and-Observability) and compare tokens used by the main agent and by the researcher.

## Further reading
- [Deep Agents overview](https://docs.langchain.com/oss/python/deepagents/overview) · [Customization](https://docs.langchain.com/oss/python/deepagents/customization) · [Tools](https://docs.langchain.com/oss/python/deepagents/tools)
- [Backends](https://docs.langchain.com/oss/python/deepagents/backends) · [Permissions](https://docs.langchain.com/oss/python/deepagents/permissions) · [Sandboxes](https://docs.langchain.com/oss/python/deepagents/sandboxes)
- [Subagents](https://docs.langchain.com/oss/python/deepagents/subagents) · [Async subagents](https://docs.langchain.com/oss/python/deepagents/async-subagents) · [Skills](https://docs.langchain.com/oss/python/deepagents/skills)
- [Human-in-the-loop](https://docs.langchain.com/oss/python/deepagents/human-in-the-loop) · [Streaming](https://docs.langchain.com/oss/python/deepagents/streaming) · [Context engineering](https://docs.langchain.com/oss/python/deepagents/context-engineering) · [Profiles](https://docs.langchain.com/oss/python/deepagents/profiles)
- [Agent Skills specification](https://agentskills.io/specification) · [AGENTS.md](https://agents.md/)

**Next:** [Stage 06 · Evaluation](../../06-Evaluation)
