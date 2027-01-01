# Deep Agents in plain words

Read this before the scripts. No code knowledge is needed for the first half.

## The 30-second version
An **agent** is a model that works in a loop: think, use a tool, look at the result, repeat.

That loop is fine for a short job. On a long job it runs into trouble: it forgets its plan, its memory fills up with tool results, and it has no safe way to be stopped.

A **deep agent** is the same loop with the missing office equipment added. You don't build the equipment. You call `create_deep_agent(...)` and it is there.

The word for this equipment is a **harness**: everything around the model that lets it do long work reliably.

## One comparison for everything: a new employee
Imagine you hire a smart assistant. On day one they are clever but have nothing: no notebook, no desk, no colleagues, no rules. Here is what you would give them, and the matching Deep Agents feature.

| You give the employee… | Deep Agents feature | Section |
|---|---|---|
| A checklist for today's job | To-do list (`write_todos`) | 2 |
| A desk drawer for papers | Virtual filesystem | 3 |
| A choice: drawer, or the office archive | Backends | 4 |
| Colleagues to hand work to | Subagents (`task`) | 5 |
| Manuals on a shelf | Skills (`SKILL.md`) | 6 |
| A sticky note on the monitor | Memory (`AGENTS.md`) | 6 |
| "Ask me before you send anything" | Human approval (`interrupt_on`) | 7 |
| Locked drawers | Permissions | 7 |
| A way for you to watch progress | Streaming | 8 |
| A habit of filing and summarizing | Context management | 9 |
| A form to fill in, not an essay | Structured output | 10 |
| An ID badge saying who they work for | Runtime context | 10 |
| A computer to run calculations | Code execution | 11 |
| A toolbox with only the right tools | Customizing the harness | 12 |

The rest of this page goes through each row: **what it is, why you need it, how to switch it on, and the mistake people make.**

---

## 1. The harness itself
**What:** `create_deep_agent` builds a normal LangChain agent and installs a set of *middleware* for you. Middleware is code that runs around each step of the loop and can add tools or edit the prompt.

**Why:** without it, you would write the same file tools, delegation tool and summarization logic in every project.

**Switch it on:**
```python
from deepagents import create_deep_agent
agent = create_deep_agent(model="openai:gpt-6-luna", tools=[my_tool], system_prompt="You are ...")
```

**What you get with no other arguments:** seven file tools (`ls`, `read_file`, `write_file`, `edit_file`, `delete`, `glob`, `grep`), the `task` tool for subagents, and automatic context compression.

**Common mistake:** using a deep agent for a simple question-and-answer bot. Every extra tool is described to the model on every call, and you pay for those tokens. Use `create_agent` for small jobs.

## 2. Planning (the checklist)
**What:** a tool called `write_todos`. The agent writes a list of steps, each marked `pending`, `in_progress` or `completed`, and rewrites the list as it works.

**Why:** a model has no memory between steps except what is in front of it. Keeping the plan in front of it stops it drifting off or stopping early. It also lets your app show a progress list.

**Switch it on:** `middleware=[TodoListMiddleware()]` (from `langchain.agents.middleware`).

**Good to know:** the tool does nothing except save the list. All the benefit comes from the agent reading its own plan again.

**Common mistake:** expecting it to be on by default. Since `deepagents` 0.7 you add it yourself.

## 3. The virtual filesystem (the desk drawer)
**What:** the agent can list, read, search, write and edit files. "Virtual" means these files are, by default, just entries in the agent's state, not real files on your computer.

**Why:** the model can read only a limited amount at once (its *context window*). Files let it keep a 50-page document nearby and read one paragraph at a time.

**How the agent uses it:** `ls` to look around → `grep` to find the right file and line → `read_file` for just that part → `write_file` for its own notes or the final result.

**Give it files to start with:** pass `"files": {"/notes/a.md": create_file_data("text")}` next to `"messages"` when you call `invoke`.

**Read what it wrote:** `result["files"]["/report.md"]["content"]`.

**Common mistake:** looking for the agent's files on your disk. With the default backend they exist only in the conversation's state.

## 4. Backends (where the drawer is)
**What:** a *backend* is the storage behind the file tools. The tools look the same to the agent whichever backend you choose.

| Backend | Think of it as | Lasts |
|---|---|---|
| `StateBackend` | a desk drawer | one conversation |
| `FilesystemBackend` | a real folder on your disk | until deleted |
| `StoreBackend` | the office archive | across every conversation |
| `CompositeBackend` | a receptionist who sends each path to the right place | depends on the path |

**Why:** to give the agent **long-term memory**. Send `/memories/` to the archive and the agent can save a note today and read it next week, using the same `write_file` and `read_file` it already knows.

**Switch it on:**
```python
backend = CompositeBackend(default=StateBackend(),
                           routes={"/memories/": StoreBackend(namespace=lambda rt: ("memories",))})
agent = create_deep_agent(model=model, backend=backend, store=InMemoryStore())
```

**Common mistakes:**
- Forgetting `store=` on `create_deep_agent`. The store is given to the agent, not the backend.
- Using `FilesystemBackend` without `virtual_mode=True`. Then the agent can reach outside the folder you gave it.
- Sharing one namespace between all users. Build the namespace from the user's id (section 10).

## 5. Subagents (colleagues)
**What:** the main agent calls `task(description, subagent_type)`. A separate agent starts with an empty memory, does the job with its own tools, and sends back **one** message.

**Why:** research is messy. Ten searches might produce 20,000 tokens of raw results. If a subagent does them, the main agent sees only a 200-token report. This is called **context isolation**.

**Switch it on:**
```python
researcher = {"name": "researcher", "description": "Finds facts ...", "system_prompt": "...", "tools": [search]}
agent = create_deep_agent(model=model, subagents=[researcher])
```

**Good to know:**
- Every deep agent already has one subagent called `general-purpose`: a copy of itself for side jobs.
- A subagent can use a cheaper model: add `"model": "provider:name"` to the dict.
- The main agent picks a subagent by reading its `description`, so write that carefully.

**Common mistakes:**
- Vague task descriptions. The subagent cannot see your conversation. "Look into it" gives it nothing to work with.
- Using subagents for tiny jobs. Each one costs extra model calls.

## 6. Skills and memory (manuals and sticky notes)
Both are Markdown files the agent can read. The difference is **when** they are loaded.

**Memory** (`AGENTS.md`): the whole file is placed in the prompt on **every** run. Use it for a few rules that always apply: "answer in British English", "the user is a beginner". The agent can also edit this file to remember something new.

**Skills** (`skills/<name>/SKILL.md`): at the start, the agent sees only each skill's **name and one-line description**. It opens the full file only when a task matches. This is called **progressive disclosure**:

1. description (always, a few words)
2. the `SKILL.md` body (only when the skill is used)
3. extra files next to it, such as templates (only if the body says to read them)

**Why:** you can give an agent fifty detailed procedures and pay for fifty short lines, not fifty pages.

**Switch it on:** `skills=["/skills/"], memory=["/AGENTS.md"]`. The paths are paths in the agent's filesystem, so the files must exist in its backend.

**A skill file looks like this:**
```markdown
---
name: tech-brief
description: Use when the user asks for a brief or recommendation that compares technical options.
---
# Tech brief
1. Read references/template.md and copy its headings.
2. ...
```

**Common mistakes:**
- A description that says what the skill *is* but not *when to use it*. The agent decides from the description alone.
- The `name` not matching the folder name.
- Putting long instructions in memory. That is what skills are for.

## 7. Human approval and permissions (two locks)
**Approval** is about *actions*. You list tools that must wait for a person: `interrupt_on={"send_email": True}`. When the agent calls one, the run pauses. You answer with one of:

| Decision | Meaning |
|---|---|
| `approve` | run it as the agent wrote it |
| `edit` | run it, but with your changed arguments |
| `reject` | don't run it, and tell the agent why |

Then you continue the same conversation with `Command(resume=...)`, giving one decision per waiting call. If two subagents are working at the same time, both can be waiting at once, so the answers are labelled with each pause's id. `helpers.resume_with` in this module does the labelling for you.

**Permissions** are about *places*. You write rules for file paths:
```python
FilesystemPermission(operations=["write"], paths=["/sources/**"], mode="deny")
```
`mode` can be `allow`, `deny`, or `interrupt` (ask a human). Rules are read from the top and the **first one that matches wins**. If no rule matches, the action is allowed.

**Why:** an agent that can write, publish and delete will sooner or later try something you did not intend.

**Common mistakes:**
- No `checkpointer`. A paused run has to be saved somewhere, or it cannot be resumed.
- Resuming with a different `thread_id`. It must be the same conversation.
- Putting a broad `allow` rule above a narrow `deny` rule. The `deny` is never reached.
- Looking only at the first pause. Handle every entry in `result["__interrupt__"]`.
- Telling the agent to "stop if anything is denied". One blocked file then ends the whole job. Say "don't retry it, carry on with the rest".

## 8. Streaming (watching it work)
**What:** `agent.stream(...)` hands you events while the agent is still running.

| Mode | An event is… | Typical use |
|---|---|---|
| `updates` | a step finished | status line: "running tools" |
| `messages` | one token of text | typing effect |
| `custom` | something your own tool sent | progress: "page 3 of 10" |

Add `subgraphs=True` to also get events from inside subagents. Each event then has a **namespace**: empty for the main agent, `("tools:…",)` for a subagent.

**Why:** a deep agent can run for minutes. Users leave if nothing appears.

**Common mistake:** forgetting `subgraphs=True` and wondering why the screen is blank while a subagent works.

## 9. Context management (filing and summarizing)
You don't switch this on. It is always running.

**Offloading** handles one huge tool result. If a tool returns more than about 20,000 tokens, the harness saves the full text to a file and gives the model a short preview and the file path. The model can then `grep` the file.

**Summarization** handles a long conversation. At about 85% of the model's limit, older messages are replaced *in what the model sees* by a summary. The real history is untouched in state, and a copy is saved as a file.

**Why:** without these, a long run ends with a "context too long" error.

**You can also:** give the agent a `compact_conversation` tool so it can summarize when it decides to (`create_summarization_tool_middleware`).

**Common mistake:** thinking summarization deletes your history. It changes only the model's view.

## 10. Structured output and runtime context (forms and badges)
**Structured output:** pass a Pydantic class as `response_format`. The answer arrives as a checked object in `result["structured_response"]`. Use it when a program, not a person, reads the answer.

**Runtime context:** facts about *this particular run*, such as who the user is. You pass it with `agent.invoke(..., context=UserContext(...))`, and tools read it from `runtime.context`.

**Why context instead of writing it in the prompt?** Three reasons: the model cannot alter it, a user cannot talk the model into changing it, and it reaches every subagent automatically.

**Common mistake:** putting a user id in the system prompt and trusting the model to pass it to tools correctly.

## 11. Code execution (a computer)
**What:** some backends can run shell commands. When you use one, the agent gets an extra tool, `execute`.

| Backend | Where commands run | Use for |
|---|---|---|
| `LocalShellBackend` | on your own machine, as you | learning, personal tools |
| a sandbox backend | in an isolated container in the cloud | anything real |

**Why:** an agent that can run code can check its own work: run the test, read the error, fix it.

**Common mistake:** believing `virtual_mode=True` makes the local shell safe. It limits the file tools only. A shell command can still reach any file you can. Always add `interrupt_on={"execute": True}` and read each command.

## 12. Customizing the harness (the right toolbox)
| Goal | How |
|---|---|
| Remove write tools | pass your own `FilesystemMiddleware(tools=[...])` |
| Use a LangGraph graph as a subagent | `CompiledSubAgent(name, description, runnable)` |
| Change the built-in helper | define a subagent named `general-purpose` |
| Settings for one specific model | `register_harness_profile("provider:model", HarnessProfile(...))` |
| No subagents at all | a profile with `GeneralPurposeSubagentProfile(enabled=False)` and no `subagents=` |

**Why:** fewer tools means a shorter prompt, lower cost and fewer ways to go wrong.

**Common mistake:** registering a profile after creating the agent. Profiles are read when the agent is built.

---

## Features without a script
These need a server or a paid service, so there is no runnable script. Each one is short to explain.

### Async subagents
A normal subagent makes the main agent **wait**. An async subagent runs **in the background** on a server. The main agent gets a task id at once, keeps talking to the user, and can check, redirect or cancel the task later.
```python
from deepagents import AsyncSubAgent
agent = create_deep_agent(model=model, subagents=[
    AsyncSubAgent(name="researcher", description="Long research jobs", graph_id="researcher"),
])
```
The main agent then has `start_async_task`, `check_async_task`, `update_async_task`, `cancel_async_task` and `list_async_tasks`. It needs an Agent Protocol server (for example LangSmith Agent Server). Use it for jobs that take minutes while the user keeps chatting. [Docs](https://docs.langchain.com/oss/python/deepagents/async-subagents)

### Forked subagents
A normal subagent starts with an empty memory. A **forked** one starts with a copy of the main agent's conversation, so it can continue work already begun. Add `"mode": "fork"` to the subagent dict. Use it when explaining the background again would be long or lossy. It is in beta. [Docs](https://docs.langchain.com/oss/python/deepagents/subagents#forked-subagents)

### The interpreter and dynamic subagents
An **interpreter** gives the agent an `eval` tool that runs small JavaScript programs in a closed box with no files and no network. The agent can write a loop that calls tools many times, or starts many subagents at once (**dynamic subagents**), instead of making one tool call per step.
```python
from langchain_quickjs import CodeInterpreterMiddleware      # pip install "deepagents[quickjs]"
agent = create_deep_agent(model=model, middleware=[CodeInterpreterMiddleware()])
```
Use it for "do this for each of these 40 files". [Docs](https://docs.langchain.com/oss/python/deepagents/interpreters)

### Sandbox backends
The safe version of section 11. A sandbox is a throwaway computer in the cloud. The agent gets the same file tools and `execute`, but nothing it does can reach your machine or your secrets. Providers include LangSmith, Daytona and Modal. You pass the sandbox object as `backend=`. Remember to shut sandboxes down: they cost money while running. [Docs](https://docs.langchain.com/oss/python/deepagents/sandboxes)

### MCP tools
MCP is a standard plug for tools (you built a server in [project 09](../09-MCP-Server-and-Client)). Any MCP server's tools can be passed straight in:
```python
from langchain.mcp import MCPAdapter                          # pip install "langchain[mcp]"
async with MCPAdapter({"mcpServers": {"notes": {"url": "http://localhost:8000/mcp"}}}) as adapter:
    agent = create_deep_agent(model=model, tools=await adapter.list_tools())
```
[Docs](https://docs.langchain.com/oss/python/deepagents/tools#mcp-tools)

### Prompt caching
The start of a deep agent's prompt (instructions, memory, skill list) is the same on every call. Some providers can remember it and charge less for the repeat. For Anthropic and Amazon Bedrock models the harness does this automatically; there is nothing to configure. [Docs](https://docs.langchain.com/oss/python/deepagents/overview#prompt-caching)

### Images, audio and PDFs
`read_file` is not only for text. If the agent reads a `.png`, `.pdf`, `.mp3` and similar, the content is passed to the model as an image, document or audio, provided the model supports it. [Docs](https://docs.langchain.com/oss/python/deepagents/multimodal)

### Running it for real users
Everything in this module runs in your own Python process. For production you can host the same agent on an Agent Server, or use LangSmith Managed Agents, which runs the same harness without you managing servers. [Docs](https://docs.langchain.com/oss/python/deepagents/overview#choose-how-to-run-deep-agents)

---

## Questions people ask

**Is a deep agent a multi-agent system?**
It can be. It starts as one agent. It becomes several only when it delegates with `task`.

**Subagent, skill or tool: which do I need?**
- The agent needs to *do* something in the outside world → a **tool**.
- The agent needs to *know how* to do a kind of task → a **skill**.
- The work is long and noisy and only the result matters → a **subagent**.

**Memory file or store: which is "memory"?**
Both. `AGENTS.md` (section 6) is a small note that is always in the prompt. A `/memories/` folder in a store (section 4) can hold many files that the agent opens when it needs them. Many agents use both: the note says "check `/memories/` for project details".

**Do I need LangSmith?**
No. Everything here runs locally. LangSmith is useful for tracing (seeing each step and its cost) and for hosting.

**Why did my agent ignore a skill?**
Almost always the description. It must say *when* to use the skill, in words close to how users ask.

**Why is my deep agent expensive?**
Each call sends the descriptions of all built-in tools, plus memory and the skill list. Remove tools you don't need (section 12), keep memory short, and give subagents cheaper models.

## Words used in this module
| Word | Meaning |
|---|---|
| Harness | Everything around the model that makes long work reliable |
| Middleware | Code that runs around each step of the agent loop; it can add tools or change the prompt |
| Context window | The most text a model can read in one call |
| State | The data LangGraph keeps for one conversation: messages, files, to-dos |
| Thread | One conversation, identified by a `thread_id` |
| Checkpointer | Saves state after each step, so a conversation can pause and continue |
| Store | A database shared by all conversations |
| Backend | The storage behind the agent's file tools |
| Namespace | A label that keeps one user's (or one subagent's) data or events separate from another's |
| Interrupt | A pause that waits for a human decision |
| Offloading | Moving a large tool result into a file |
| Progressive disclosure | Showing a short description first and the details only when needed |
