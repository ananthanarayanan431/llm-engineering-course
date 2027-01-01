# Deep Agents

> **Stage 05 · Agents** · ~3 hours · Prerequisites: [07 · LangChain Agents and Middleware](../07-LangChain-Agents-and-Middleware) and [11 · Multi-Agent Supervisor](../11-Multi-Agent-Supervisor)

## What you'll learn
- What an **agent harness** is, and what `create_deep_agent` adds on top of `create_agent`.
- **Planning** with a to-do list the agent keeps in state.
- The **virtual filesystem**: how an agent uses files as working memory outside its context window.
- **Backends**: files in state, on disk, in a store, or routed by path (long-term memory).
- **Subagents**: delegating noisy work to an isolated context with the built-in `task` tool.
- **Skills** (loaded on demand) and **memory** (`AGENTS.md`, loaded every run).
- **Control**: human approval with `interrupt_on`, and path rules with `permissions`.
- How to combine all of it into one research agent.

## Why it matters
A simple agent loop works for tasks of a few steps. On long tasks it fails in predictable ways:

| What goes wrong in a long task | What the harness gives the agent |
|---|---|
| It forgets the plan halfway through | A to-do list in state (`write_todos`) |
| Tool results fill the context window | A filesystem to park them in (`write_file`, `read_file`, `grep`) |
| One prompt has to cover every job | Subagents with their own prompt, tools and context (`task`) |
| You paste the same long instructions each time | Skills, read only when a task needs them |
| It knows nothing about you next session | Memory files, loaded at startup and editable by the agent |
| It can do damage | Approvals for tools, permissions for paths |

These are the same ideas behind coding agents such as Claude Code. [Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview) packages them as a library, so you don't rebuild them for every project.

## How it works
Deep Agents is not a new kind of agent. It is the tool-calling loop you already know, with middleware pre-installed:

```
LangGraph            the runtime: state, checkpoints, streaming, interrupts        (project 06)
   └─ create_agent   the loop: model ⇄ tools, plus middleware hooks                (project 07)
        └─ create_deep_agent   the harness: that loop + a ready-made middleware stack
                 FilesystemMiddleware     ls, read_file, write_file, edit_file, delete, glob, grep
                 SubAgentMiddleware       task
                 SummarizationMiddleware  compresses old history when the context fills up
                 + opt-in: TodoListMiddleware, SkillsMiddleware, MemoryMiddleware, HumanInTheLoopMiddleware
```

Because it returns a normal compiled LangGraph graph, everything from the earlier projects still applies: `invoke`, `stream`, `thread_id`, checkpointers, `Command(resume=...)`.

### Which one should I use?
| Use… | When… |
|---|---|
| A LangGraph graph | You know the steps in advance and want to control every edge |
| `create_agent` | A short task with a handful of tools; you want the smallest prompt and the lowest cost |
| `create_deep_agent` | Long, open-ended work: research, coding, multi-file writing, anything that outgrows one context window |

A deep agent offers the model more tools on every call, so it costs more tokens per step. Don't use one for a two-step lookup.

## The eight sections
Each section is one script. All of them use the same small scenario: a research assistant for **vector search** with an offline fact library (`library.py`), so you need no web-search key.

### 1 · Your first deep agent → [`01_first_deep_agent.py`](01_first_deep_agent.py)
**What:** `create_deep_agent(model, tools, system_prompt)` has the same shape as `create_agent`.
**Why:** to see exactly what the harness adds before using any of it.

```python
agent = create_deep_agent(model=model, tools=[search_library], system_prompt=SYSTEM_PROMPT)
agent.invoke({"messages": [{"role": "user", "content": "When is a flat index good enough?"}]})
```

The script builds both kinds of agent with the same single tool and records what the model is offered:

```
create_agent offers the model       1 tool : ['search_library']
create_deep_agent offers the model  9 tools: ['ls', 'read_file', 'write_file', 'edit_file', 'delete', 'glob', 'grep', 'task', 'search_library']
```

**Look for:** the message sequence is still `human → ai → tool → ai`. Nothing about the loop changed, only the toolbox.

### 2 · Planning with to-dos → [`02_planning_with_todos.py`](02_planning_with_todos.py)
**What:** `TodoListMiddleware` gives the agent a `write_todos` tool. Each item has a status: `pending`, `in_progress` or `completed`.
**Why:** the list is stored in **state** (`result["todos"]`), so the plan is put back in front of the model on every turn. The tool itself does no work. It is a notepad, and it also gives a UI a progress bar.

```python
agent = create_deep_agent(model=model, tools=[search_library], middleware=[TodoListMiddleware()])
```

```
Plan, version 1:                    Plan, version 2:
  [>] Research HNSW and IVF           [x] Research HNSW and IVF
  [ ] Recommend                       [x] Recommend
```

**Look for:** the agent rewrites the whole list each time. Planning is opt-in since `deepagents` 0.7, which is why you add the middleware yourself.

### 3 · The virtual filesystem → [`03_virtual_filesystem.py`](03_virtual_filesystem.py)
**What:** the agent gets file tools, but by default the "files" are a dictionary in graph state, not files on your disk.
**Why:** a context window is small and expensive; a filesystem is large and cheap. The agent keeps long material in files and reads only the lines it needs (`grep` first, then `read_file`).

```python
result = agent.invoke({
    "messages": [{"role": "user", "content": "Which index uses the most memory? Write /report.md."}],
    "files": {"/notes/hnsw.md": create_file_data("# HNSW\n- keeps the whole graph in RAM ...")},   # seed files
}, {"configurable": {"thread_id": "a"}})

result["files"]["/report.md"]["content"]     # what the agent wrote
```

**Look for:** the report is still there on turn 2 of thread `a` (the checkpointer saves it), and thread `b` starts with an empty filesystem.

### 4 · Backends and long-term memory → [`04_backends.py`](04_backends.py)
**What:** a backend decides where files live. The agent's tools stay the same.

| Backend | Files live in | They last |
|---|---|---|
| `StateBackend` (default) | graph state | for one thread |
| `FilesystemBackend(root_dir, virtual_mode=True)` | a real folder | until deleted |
| `StoreBackend(namespace=...)` | a LangGraph store | across all threads |
| `CompositeBackend(default, routes)` | wherever each path prefix is routed | per route |

**Why:** routing `/memories/` to a store gives the agent long-term memory with no extra tools. It saves a preference with `write_file` on Monday and reads it with `read_file` on Tuesday.

```python
backend = CompositeBackend(
    default=StateBackend(),                                                   # scratch: per thread
    routes={"/memories/": StoreBackend(namespace=lambda runtime: ("memories",))},  # kept forever
)
agent = create_deep_agent(model=model, backend=backend, store=InMemoryStore(), checkpointer=InMemorySaver())
```

**Look for:** after Monday's thread, `/scratch.md` is in that thread's state and `/preferences.md` is in the store. Tuesday's thread can read the second but not the first.
**Careful:** `FilesystemBackend` gives the agent real read and write access. Always pass `virtual_mode=True` so paths cannot escape `root_dir`, and never point it at a folder with secrets.

### 5 · Subagents → [`05_subagents.py`](05_subagents.py)
**What:** the built-in `task(description, subagent_type)` tool starts a subagent, which runs its own loop and returns **one** message.
**Why:** context isolation. Ten searches stay inside the subagent; the main agent receives only the report.

```python
researcher = {
    "name": "researcher",
    "description": "Finds facts about vector indexes. Use for any question that needs evidence.",
    "system_prompt": "You are a meticulous researcher. ... Return at most five bullet points.",
    "tools": [search_library],
    # "model": "openai:...",   optional: a cheaper model for the subagent
}
agent = create_deep_agent(model=model, system_prompt=MAIN_PROMPT, subagents=[researcher])
```

```
  [main    ] calls task('Find memory and recall facts for HNSW and IVF.')
  [subagent] calls search_library('HNSW memory')
  [subagent] calls search_library('IVF recall')
  [main    ] receives the report (41 characters)
```

**Look for:** the counts at the end. The main context grows by 3 messages while 5 stay inside the subagent, at the cost of more LLM calls. Compare with project 11, where you wrapped sub-agents as tools by hand; here a subagent is a dict. The subagent cannot see your conversation, so the `description` the main agent writes must be self-contained.

### 6 · Skills and memory → [`06_skills_and_memory.py`](06_skills_and_memory.py)
**What:** two kinds of Markdown file in the agent's filesystem (see [`workspace/`](workspace)).

| | Memory (`AGENTS.md`) | Skill (`skills/<name>/SKILL.md`) |
|---|---|---|
| Loaded | Whole file, every run | Name + description at startup; the body only when a task matches |
| Good for | House rules, user preferences | Step-by-step procedures, templates, checklists |
| Cost | Every token, every call | A line or two until it is used |

**Why:** loading every instruction into the system prompt wastes tokens on tasks that don't need them. Skills use **progressive disclosure**: description → `SKILL.md` body → reference files, each read only when needed.

```python
agent = create_deep_agent(
    model=model,
    backend=FilesystemBackend(root_dir=workspace, virtual_mode=True),
    skills=["/skills/"],      # a folder whose sub-folders each hold a SKILL.md
    memory=["/AGENTS.md"],    # injected into the system prompt on every run
)
```

A skill is a folder with a `SKILL.md` whose frontmatter has a `name` (same as the folder) and a `description` that says *when* to use it:

```markdown
---
name: tech-brief
description: Use when the user asks for a brief, memo or recommendation that compares technical options.
---
# Tech brief
1. Read `references/template.md` (next to this file) and copy its headings exactly.
...
```

**Look for:** the script prints that the skill *descriptions* are in the system prompt and the skill *body* is not, then shows the `read_file('/skills/tech-brief/SKILL.md')` call. In part 2 the agent edits `AGENTS.md` to record a preference, and in part 3 a brand-new agent starts with it.

### 7 · Human approval and permissions → [`07_human_in_the_loop.py`](07_human_in_the_loop.py)
**What:** two separate controls.
- `interrupt_on={"publish_report": {...}}` pauses before a **tool** runs. You answer with `approve`, `edit` (change the arguments) or `reject` (with a message telling the agent what to do instead).
- `permissions=[FilesystemPermission(...)]` allows or denies file operations by **path**. Rules are checked top to bottom, the first match wins, and no match means allowed.

**Why:** an agent that can write and publish needs a human at the irreversible steps and hard limits around sensitive files.

```python
agent = create_deep_agent(
    model=model,
    tools=[publish_report],
    permissions=[
        FilesystemPermission(operations=["read", "write"], paths=["/secrets/**"], mode="deny"),
        FilesystemPermission(operations=["write"], paths=["/sources/**"], mode="deny"),
    ],
    interrupt_on={"publish_report": {"allowed_decisions": ["approve", "edit", "reject"]}},
    checkpointer=InMemorySaver(),          # required: the paused run has to be saved somewhere
)
result = agent.invoke(request, config)
if result.get("__interrupt__"):
    result = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)   # same thread_id
```

**Look for:** a denied read is not an exception. The agent receives `Error: permission denied for read on /secrets/api-keys.txt` as the tool result and carries on. The run pauses only at `publish_report`, and nothing is published until you decide.

### 8 · Capstone: a research agent → [`08_research_agent.py`](08_research_agent.py)
**What:** one agent that uses every section: it plans, delegates research, follows the `tech-brief` skill, loads memory, and asks before saving to your disk.

```
you ─► main agent ── write_todos ──────────► plan in state
          │       ── task("researcher") ───► isolated research, one report back
          │       ── read_file /skills/... ► the tech-brief skill
          │       ── write_file /briefs/.. ► PAUSE: you approve or reject
          └─► final answer
```

One filesystem, four places:

| Path | Backend | Rule |
|---|---|---|
| `/skills/` | `workspace/skills` on disk | read-only (`mode="deny"` on write) |
| `/memories/` | `.deep_agent/memories` on disk | `AGENTS.md`, loaded every run, editable by the agent |
| `/briefs/` | `.deep_agent/briefs` on disk | `mode="interrupt"`: ask a human before each write |
| everything else | state | scratch, gone with the thread |

**Look for:** `mode="interrupt"` on a path is the third permission mode. It reuses the approval flow from section 7, but triggers on *where* the agent writes, not on *which tool* it calls. Run it twice and open `.deep_agent/` (git-ignored) to see your saved briefs and memory file.

## Run it
```bash
cd 05-Agents/12-Deep-Agents
uv run 01_first_deep_agent.py "When is a flat index good enough?"
uv run 02_planning_with_todos.py
uv run 03_virtual_filesystem.py
uv run 04_backends.py
uv run 05_subagents.py
uv run 06_skills_and_memory.py
uv run 07_human_in_the_loop.py          # interactive: approve / edit / reject
uv run 08_research_agent.py "HNSW or IVF for 5 million vectors?"   # interactive: asks before saving
uv run pytest                           # offline tests, no API key needed
```
The model comes from `LLM_MODEL` in the repo-root `.env` (default `openai:gpt-6-luna`). Deep agents depend on reliable tool calling and on following long instructions, so a strong model gives much better results here than a small local one.

## Files
| File | What it shows |
|------|---------------|
| `library.py` | Offline fact library, the `search_library` tool and sample notes |
| `helpers.py` | `user()` input builder, `ToolSpy` (tools offered to the model), `PromptSpy` (final system prompt, call count) |
| `workspace/AGENTS.md` | A memory file: house rules and user preferences |
| `workspace/skills/` | Two skills: `tech-brief` (with a reference template) and `comparison-table` |
| `01_first_deep_agent.py` | `create_deep_agent` next to `create_agent`; the built-in tools |
| `02_planning_with_todos.py` | `TodoListMiddleware`, streaming the plan as it changes |
| `03_virtual_filesystem.py` | Seeding files, `grep`/`read_file`/`write_file`/`edit_file`, files per thread |
| `04_backends.py` | `FilesystemBackend`; `CompositeBackend` + `StoreBackend` for memory across threads |
| `05_subagents.py` | A `researcher` subagent, `subgraphs=True` streaming, context isolation in numbers |
| `06_skills_and_memory.py` | `skills=`, `memory=`, progressive disclosure, the agent updating its own memory |
| `07_human_in_the_loop.py` | `interrupt_on` with approve/edit/reject, `FilesystemPermission` deny rules |
| `08_research_agent.py` | Everything combined, with `mode="interrupt"` before writing to disk |
| `tests/` | 13 offline tests: a scripted fake model drives every script |

## Exercises
1. In section 1, ask a question that needs no research. Does the deep agent still use the extra tools? What does that tell you about cost?
2. Add a `fact-checker` subagent to section 5 that receives the draft answer and the researcher's notes and returns only the unsupported claims.
3. Write a third skill, `eli5`, that explains a topic for a beginner. Give it a description that never overlaps with `tech-brief`, then check the agent picks the right one for three different requests.
4. In section 4, change the namespace to `lambda runtime: ("memories", runtime.context.user_id)` with a `context_schema`, and show that two users no longer share memories.
5. In section 7, reorder the permission rules so an `allow` on `/**` comes first. Which files can the agent read now, and why?
6. In the capstone, replace the `interrupt` rule with `interrupt_on={"write_file": True}`. What extra pauses appear, and which version would you ship?
7. Run the capstone with [tracing on](../../06-Evaluation/03-Tracing-and-Observability) and count tokens in the main agent against tokens in the researcher.

## Further reading
- [Deep Agents overview](https://docs.langchain.com/oss/python/deepagents/overview) · [Customization](https://docs.langchain.com/oss/python/deepagents/customization)
- [Backends](https://docs.langchain.com/oss/python/deepagents/backends) · [Permissions](https://docs.langchain.com/oss/python/deepagents/permissions)
- [Subagents](https://docs.langchain.com/oss/python/deepagents/subagents) · [Skills](https://docs.langchain.com/oss/python/deepagents/skills) · [Human-in-the-loop](https://docs.langchain.com/oss/python/deepagents/human-in-the-loop)
- [Context engineering](https://docs.langchain.com/oss/python/deepagents/context-engineering): summarization and offloading of large tool results
- [Agent Skills specification](https://agentskills.io/specification) · [AGENTS.md](https://agents.md/)

**Next:** [Stage 06 · Evaluation](../../06-Evaluation)
