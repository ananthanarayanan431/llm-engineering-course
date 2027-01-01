# Deep Agents cheat sheet

Checked against `deepagents` 0.7.58. Plain-language explanations are in [CONCEPTS.md](CONCEPTS.md).

## `create_deep_agent(...)` arguments
| Argument | What it does | Section |
|---|---|---|
| `model` | `"provider:model"` string or a chat model object | 1 |
| `tools` | Your own tools (functions, LangChain tools, MCP tools) | 1 |
| `system_prompt` | Your instructions. They come first in the final prompt | 1 |
| `middleware` | Extra middleware. One with the same name as a built-in **replaces** it | 2, 9, 12 |
| `subagents` | List of subagent dicts, `CompiledSubAgent` or `AsyncSubAgent` | 5, 12 |
| `skills` | Folders that contain skill folders, e.g. `["/skills/"]` | 6 |
| `memory` | Files loaded into the prompt on every run, e.g. `["/AGENTS.md"]` | 6 |
| `backend` | Where files live. Default: `StateBackend()` | 4, 11 |
| `store` | LangGraph store, needed by `StoreBackend` | 4 |
| `checkpointer` | Saves each conversation. Needed for threads and for any pause | 3, 7 |
| `interrupt_on` | `{tool_name: True / False / {"allowed_decisions": [...]}}` | 7, 11 |
| `permissions` | List of `FilesystemPermission` rules | 7, 13 |
| `response_format` | Pydantic class for a typed final answer | 10 |
| `context_schema` | Type of the per-run `context=` you pass to `invoke` | 10 |
| `name` | A name for the agent in traces and streams | |

## Built-in tools
| Tool | Does | Present when |
|---|---|---|
| `ls` | List a folder | always |
| `read_file` | Read a file, with `offset` / `limit` for big ones | always |
| `write_file` | Create or overwrite a file | always |
| `edit_file` | Replace an exact string in a file | always |
| `delete` | Delete a file or folder | backend supports it |
| `glob` | Find files by pattern, e.g. `**/*.md` | always |
| `grep` | Search inside files | always |
| `task` | Start a subagent | at least one subagent exists (default: yes) |
| `execute` | Run a shell command | backend can run commands |
| `write_todos` | Save the plan | `TodoListMiddleware()` added |
| `compact_conversation` | Summarize now | `create_summarization_tool_middleware(...)` added |

## Backends
| Backend | Stores files in | Lasts | `execute` |
|---|---|---|---|
| `StateBackend()` | graph state | one thread | no |
| `FilesystemBackend(root_dir=..., virtual_mode=True)` | a folder on disk | until deleted | no |
| `StoreBackend(namespace=lambda rt: (...))` | a LangGraph store | all threads | no |
| `CompositeBackend(default=..., routes={"/prefix/": backend})` | per path prefix (longest prefix wins) | per route | depends |
| `LocalShellBackend(root_dir=..., env={...})` | a folder on disk | until deleted | **yes, on your machine** |
| sandbox backends | an isolated remote machine | until shut down | yes, isolated |

## Subagent dict
```python
{
    "name": "researcher",                 # required, used as subagent_type
    "description": "When to use it",      # required, the main agent chooses from this
    "system_prompt": "How to behave",     # required
    "tools": [search],                    # optional, default: the main agent's tools
    "model": "provider:model",            # optional, default: the main agent's model
    "skills": ["/skills/research/"],      # optional, not inherited from the main agent
    "response_format": Evidence,          # optional, report comes back as JSON
    "permissions": [...],                 # optional, replaces the main agent's rules
    "interrupt_on": {...},                # optional
    "mode": "isolated",                   # or "fork" to start with the parent's conversation
}
```

## Permissions
```python
FilesystemPermission(operations=["read", "write"], paths=["/secrets/**"], mode="deny")
```
| Field | Values |
|---|---|
| `operations` | `"read"` (ls, read_file, glob, grep) · `"write"` (write_file, edit_file, delete) |
| `paths` | glob patterns: `/notes/**`, `/a/{b,c}/*.md` |
| `mode` | `"allow"` · `"deny"` · `"interrupt"` (ask a human; needs a checkpointer) |

First matching rule wins. No match = allowed. Permissions do not limit shell commands.

## Human approval
```python
result = agent.invoke(inputs, config)
interrupts = result["__interrupt__"]                  # one per pause; usually one, more with parallel subagents
actions = interrupts[0].value["action_requests"]      # [{"name", "args", "description"}]
agent.invoke(Command(resume={i.id: {"decisions": [decision, ...]} for i in interrupts}), config)
```
One decision per action, in the same order, on the same thread. With exactly one pause you may also send `Command(resume={"decisions": [...]})`; with several, LangGraph requires the id form. When streaming, read the pauses from `agent.get_state(config).interrupts`.
| Decision | Shape |
|---|---|
| approve | `{"type": "approve"}` |
| edit | `{"type": "edit", "edited_action": {"name": ..., "args": {...}}}` |
| reject | `{"type": "reject", "message": "why, and what to do instead"}` |
| respond | `{"type": "respond", "message": "..."}`: your text becomes the tool's result (for "ask the user" tools) |

## Streaming
```python
agent.stream(inputs, stream_mode=["updates", "messages", "custom"], subgraphs=True)
```
| You pass | Each event is |
|---|---|
| one mode | `data` |
| one mode + `subgraphs=True` | `(namespace, data)` |
| several modes + `subgraphs=True` | `(namespace, mode, data)` |

| Mode | `data` is |
|---|---|
| `updates` | `{node_name: state_update}` (`"model"`, `"tools"`, or `"__interrupt__"`) |
| `messages` | `(token, metadata)`; `metadata["lc_agent_name"]` is the subagent's name |
| `custom` | whatever a tool wrote with `get_stream_writer()` |

Namespace `()` = main agent. `("tools:<id>",)` = a subagent.

## Context defaults
| What | Default | Change it with |
|---|---|---|
| Offload a tool result to a file | over ~20,000 tokens | `FilesystemMiddleware(tool_token_limit_before_evict=...)` |
| Summarize the conversation | at 85% of the model's window | `SummarizationMiddleware(model, backend=..., trigger=..., keep=...)` |
| Where offloaded results go | `/large_tool_results/` | |
| Where the old conversation is kept | `/conversation_history/` | |

## What is in the final system prompt, in order
Observed with `PromptSpy` on `deepagents` 0.7.58:
1. your `system_prompt`
2. text added by middleware you passed (for example how to use `write_todos`)
3. the list of skills: name, description, path (if `skills=`)
4. memory files and how to use them (if `memory=`)

How to use the file tools and `task` is explained in each tool's own description, which the model also receives on every call.

## State keys you can read
| Key | Contains |
|---|---|
| `result["messages"]` | the full conversation |
| `result["files"]` | files in the `StateBackend`: `{path: {"content": ...}}` |
| `result["todos"]` | the plan (with `TodoListMiddleware`) |
| `result["structured_response"]` | the typed answer (with `response_format`) |
| `result["__interrupt__"]` | pending approvals, if the run is paused |

## Problem → feature
| I want the agent to… | Use |
|---|---|
| not lose track of a long job | `TodoListMiddleware` |
| work with documents bigger than its context | the filesystem + `grep` |
| remember across conversations | `CompositeBackend` + `StoreBackend`, or `memory=` |
| keep different users apart | `context_schema` + a namespace from `runtime.context` |
| follow a procedure only when relevant | a skill |
| always follow a few rules | a memory file |
| do noisy work without filling its context | a subagent |
| ask before acting | `interrupt_on` |
| stay out of some files | `permissions` |
| run code | a sandbox backend (or `LocalShellBackend` while learning) |
| return data, not prose | `response_format` |
| show progress | `stream(..., subgraphs=True)` |
| have fewer tools | `FilesystemMiddleware(tools=[...])` or a harness profile |
