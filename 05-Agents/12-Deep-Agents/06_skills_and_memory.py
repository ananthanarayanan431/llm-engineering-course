"""Step 6: skills and memory, two ways to give an agent knowledge that is not in its prompt.

Both are plain Markdown files in the agent's filesystem (see workspace/):

    MEMORY  workspace/AGENTS.md            always loaded, whole file, every run
            -> house rules and user preferences. Keep it short.

    SKILLS  workspace/skills/<name>/SKILL.md   loaded ON DEMAND (progressive disclosure)
            level 1  name + description   in the system prompt at startup (a few tokens each)
            level 2  the SKILL.md body    read with read_file only when a task matches
            level 3  references/, scripts/  read only if the body tells the agent to

So 50 skills cost about 50 lines of prompt, not 50 manuals. And because memory is a file,
the agent can improve it with edit_file: tell it a preference once and the next session,
with a brand-new agent, already knows it.

Run:  uv run 06_skills_and_memory.py
"""

import shutil
import tempfile
from pathlib import Path

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend

from helpers import PromptSpy, print_trace, user
from library import search_library
from llm_config import get_chat_model

WORKSPACE = Path(__file__).parent / "workspace"
SYSTEM_PROMPT = (
    "You are a research assistant for vector search. Use search_library for facts. "
    "When the user states a lasting preference, record it under 'User preferences' in /AGENTS.md "
    "with edit_file so future sessions follow it."
)


def copy_workspace() -> Path:
    """Work on a copy, so the agent's edits to AGENTS.md don't change the files in git."""
    target = Path(tempfile.mkdtemp(prefix="deep-agent-")) / "workspace"
    shutil.copytree(WORKSPACE, target)
    return target


def build_agent(model, root_dir: str | Path):
    return create_deep_agent(
        model=model,
        tools=[search_library],
        system_prompt=SYSTEM_PROMPT,
        backend=FilesystemBackend(root_dir=str(root_dir), virtual_mode=True),
        skills=["/skills/"],     # a folder whose sub-folders each hold a SKILL.md
        memory=["/AGENTS.md"],   # files injected into the system prompt on every run
    )


def ask(agent, text: str) -> tuple[dict, str]:
    """Run one request. Returns the result and the system prompt the model actually received."""
    spy = PromptSpy()
    result = agent.invoke(user(text), {"callbacks": [spy]})
    return result, spy.system_prompts[0]


def main() -> None:
    root = copy_workspace()
    model = get_chat_model()

    print("1) A skill is loaded only when the task needs it")
    result, prompt = ask(build_agent(model, root), "Write me a tech brief: HNSW or IVF for 5 million vectors?")
    print(f"   System prompt: {len(prompt)} characters")
    print("   Skill descriptions in the prompt:", "tech-brief" in prompt and "comparison-table" in prompt)
    print("   Skill BODY in the prompt:        ", "Keep the whole brief under 200 words" in prompt)
    print_trace(result)  # look for read_file('/skills/tech-brief/SKILL.md') and the template
    print("\nAgent:", result["messages"][-1].text)

    print("\n2) Memory: the agent edits AGENTS.md")
    result, _ = ask(build_agent(model, root), "From now on, always give costs in US dollars per month. Remember that.")
    print_trace(result)
    print("   AGENTS.md now ends with:\n   " + "\n   ".join((root / "AGENTS.md").read_text().strip().splitlines()[-3:]))

    print("\n3) A new session (a brand-new agent object) starts with that memory in its prompt")
    _, prompt = ask(build_agent(model, root), "What do you know about my preferences?")
    print("   'dollars' in the new session's system prompt:", "dollars" in prompt.lower())
    print(f"\nThe copy the agent worked on: {root}")


if __name__ == "__main__":
    main()
