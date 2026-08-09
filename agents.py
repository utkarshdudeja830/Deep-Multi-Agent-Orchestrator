"""
Multi-agent system on local models, routed with LiteLLM's in-process Router.

    pip3 install deepagents langchain-litellm litellm

Sandbox mode is set by the SANDBOX env var: docker, bwrap, or none.
"""

import inspect
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from deepagents import create_deep_agent
from langchain_core.tools import tool
from langchain_litellm import ChatLiteLLMRouter

from router import complete, router

WORKSPACE = Path("./workspace").resolve()
WORKSPACE.mkdir(exist_ok=True)

SANDBOX = os.getenv("SANDBOX", "docker")


def llm(name, temperature=0.0):
    return ChatLiteLLMRouter(router=router, model_name=name,
                             temperature=temperature)


# ---------------------------------------------------------------- sandboxing

def sandbox_cmd(script):
    """Build the command that runs `script` inside the chosen sandbox.

    docker  strongest: separate kernel namespace set, memory/cpu/pid caps,
            no network. ~300ms startup. Needs `docker pull python:3.12-slim`.
    bwrap   good: read-only system, workspace is the only writable path,
            network unshared. ~5ms startup. Needs `apt install bubblewrap`.
    none    no isolation at all -- the model's code runs as you. Only for
            throwaway experiments.
    """
    if SANDBOX == "docker":
        return [
            "docker", "run", "--rm",
            "--network", "none",
            "--memory", "512m",
            "--cpus", "1",
            "--pids-limit", "64",
            "--read-only",
            "--tmpfs", "/tmp",
            # Running as root -- otherwise files the agent writes land in
            # the workspace owned by root and the host can no longer edit them.
            "--user", f"{os.getuid()}:{os.getgid()}",
            "-v", f"{WORKSPACE}:/work",
            "-w", "/work",
            "python:3.12-slim",
            "python", f"/work/{Path(script).name}",
        ]

    if SANDBOX == "bwrap":
        return [
            "bwrap",
            "--ro-bind", "/usr", "/usr",
            "--ro-bind", "/bin", "/bin",
            "--ro-bind", "/lib", "/lib",
            "--ro-bind", "/lib64", "/lib64",
            "--ro-bind", sys.prefix, sys.prefix,   # the conda env
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/tmp",
            "--bind", str(WORKSPACE), str(WORKSPACE),
            "--chdir", str(WORKSPACE),
            "--unshare-all",          # includes network
            "--die-with-parent",
            "--new-session",
            sys.executable, script,
        ]

    return [sys.executable, script]


if SANDBOX == "bwrap" and not shutil.which("bwrap"):
    print("bubblewrap not installed (apt install bubblewrap) -- no sandbox")
    SANDBOX = "none"
if SANDBOX == "docker" and not shutil.which("docker"):
    print("docker not found -- no sandbox")
    SANDBOX = "none"
print(f"sandbox: {SANDBOX}")


# -------------------------------------------------------------------- tools

@tool
def save_file(content: str, filename: str = "") -> str:
    """Write a file to the workspace on disk. Always pass a filename, e.g.
    save_file(filename='parser.py', content=...). Use this for code you intend
    to run, and for notes and plans."""
    # A missing filename used to raise a hard error, costing the agent several
    # turns. Guess from the content instead, and say what was chosen.
    note = ""
    if not filename.strip():
        head = content.lstrip()[:40]
        filename = "notes.md" if head.startswith("#") else "untitled.txt"
        note = f" (no filename given, used {filename})"

    path = WORKSPACE / Path(filename).name
    path.write_text(content)
    hint = f" (import it as {path.stem})" if path.suffix == ".py" else ""
    return f"saved {path.name}{hint}{note}"


@tool
def read_workspace(filename: str) -> str:
    """Read a file from the real workspace on disk. Use this for anything
    written by save_file."""
    path = WORKSPACE / Path(filename).name
    if not path.exists():
        have = sorted(f.name for f in WORKSPACE.iterdir() if f.is_file())
        return f"{filename} not found. Workspace has: {have}"
    return path.read_text()[:8000]


@tool
def edit_workspace(filename: str, old_string: str, new_string: str) -> str:
    """Replace an exact string in a real workspace file. Use this to modify
    code saved with save_file. edit_file will NOT work on those -- it only
    edits the scratchpad."""
    path = WORKSPACE / Path(filename).name
    if not path.exists():
        have = sorted(f.name for f in WORKSPACE.iterdir() if f.is_file())
        return f"{filename} not found. Workspace has: {have}"

    text = path.read_text()
    count = text.count(old_string)
    if count == 0:
        return "old_string not found in the file. Read it back with " \
               "read_workspace and match the text exactly."
    if count > 1:
        return f"old_string appears {count} times; it must be unique. " \
               "Include more surrounding lines."

    path.write_text(text.replace(old_string, new_string))
    return f"edited {path.name}"


@tool
def list_workspace() -> str:
    """List the files in the real workspace on disk."""
    files = sorted(f.name for f in WORKSPACE.iterdir() if f.is_file())
    return ", ".join(files) or "workspace is empty"


@tool
def run_python(code: str) -> str:
    """Run Python code and return its output.

    Your saved files are in the current directory. Import them by bare name:
    `import csv_parser`. Do NOT use absolute paths like '/workspace/x.py' and
    do NOT touch sys.path -- both will fail. Use this to verify code actually
    works before claiming it does."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", dir=WORKSPACE,
                                     delete=False) as f:
        f.write(code)
        script = f.name
    try:
        p = subprocess.run(sandbox_cmd(script), capture_output=True,
                           text=True, timeout=120)
        out = p.stdout + (f"\nSTDERR:\n{p.stderr}" if p.stderr else "")
        if "ModuleNotFoundError" in out or "FileNotFoundError" in out:
            saved = sorted(f.name for f in WORKSPACE.iterdir() if f.is_file())
            out += (f"\n\nFiles in the current directory: {saved}. "
                    "Import them by bare name, with no path and no sys.path.")
        return out.strip()[:2000] or "(no output)"
    except subprocess.TimeoutExpired:
        return "ERROR: timed out"
    finally:
        os.unlink(script)


@tool
def critique(work: str) -> str:
    """Get an independent review from a different model. Returns the single
    biggest flaw, or CLEAN. Use before declaring anything finished."""
    # Pinned to phi3, not the "fast" alias -- with the agents now on 4b, "fast"
    # could route the review straight back to the same model, and a model
    # reviewing its own output almost always approves it.
    return complete("phi3",
               "You are a harsh reviewer. Name the single biggest flaw in one "
               "sentence. Never praise. If genuinely correct, reply: CLEAN",
               work, max_tokens=150)


@tool
def verify_claim(claim: str, evidence: str) -> str:
    """Check whether a claim is supported by the evidence. Returns SUPPORTED,
    CONTRADICTED, or UNSUPPORTED with a one-line reason."""
    out = complete("reason",
              "Answer with one word first -- SUPPORTED, CONTRADICTED, or "
              "UNSUPPORTED -- then one short sentence of reason.",
              f"CLAIM: {claim}\n\nEVIDENCE: {evidence}", max_tokens=250)
    return out.split("</think>")[-1].strip()


# ---------------------------------------------------------------- subagents

coder = {
    "name": "coder",
    "description": "Writes and verifies Python. Give it a precise spec with "
                   "expected inputs and outputs.",
    "system_prompt": (
        "You write Python.\n"
        "1. Save the code with save_file.\n"
        "2. Test it with run_python, importing your module.\n"
        "3. Fix with edit_workspace (or save_file to rewrite it whole) and re-run. Up to 3 times.\n"
        "4. Report only after run_python output proves it works.\n"
        "Read your own code back with read_workspace."
    ),
    "model": llm("smart", 0.1),
}

reviewer = {
    "name": "reviewer",
    "description": "Reviews finished work for correctness. Pass it the "
                   "filename or the work itself.",
    "system_prompt": (
        "You review work for correctness. Use list_workspace then read_workspace "
        "to see the code. Then call critique for a second opinion.\n"
        "Verdict: SHIP or REVISE, plus the reason. Do not edit anything."
    ),
    "model": llm("smart", 0.0),
}

researcher = {
    "name": "researcher",
    "description": "Investigates one specific question and writes up findings. "
                   "Give it a question, not a topic.",
    "system_prompt": (
        "Investigate the question, then write findings with save_file. "
        "Separate what you verified from what you assumed. "
        "Do not implement anything -- the coder does that."
    ),
    "model": llm("fast", 0.2),
}


# deepagents ships its own virtual filesystem (write_file, read_file, ls,
# edit_file) that lives in graph state, not on disk. Having both that and the
# real workspace confuses small models badly -- they call ls on a real path,
# edit_file on a real file, and burn turns on "not found". If this build lets
# us turn the built-ins off, we do, and there is exactly one filesystem.
BUILTINS_OFF = "builtin_tools" in inspect.signature(create_deep_agent).parameters

if BUILTINS_OFF:
    FS_NOTE = """All files live in one real workspace on disk:
  save_file / read_workspace / edit_workspace / list_workspace
Files are in the working directory when run_python executes, so import them by
bare name (`import csv_parser`) -- never an absolute path."""
else:
    FS_NOTE = """Two filesystems, and they cannot see each other:
- write_file / read_file / ls / edit_file -> scratchpad. Notes only.
- save_file / read_workspace / edit_workspace / list_workspace -> real disk.
Never mix them. If you get 'not found', you picked the wrong pair -- switch
tools, do not retry the same call."""

INSTRUCTIONS = f"""You orchestrate a team of agents on a local machine.

1. Write a numbered plan to plan.md with save_file. Update it as you go.
   There is no todo tool.
2. Delegate real work with the task tool. Sub-agents cannot see this
   conversation, so every task description must stand alone.
3. Send finished work to the reviewer before you call it done.
4. If a tool call is rejected, pick a different tool -- do not retry it.

{FS_NOTE}

Stop when the plan is done and the reviewer says SHIP, then answer the user
directly."""

kwargs = dict(
    tools=[run_python, save_file, read_workspace, edit_workspace,
           list_workspace, critique, verify_claim],
    system_prompt=INSTRUCTIONS,
    subagents=[coder, reviewer, researcher],
    model=llm("smart"),
)
if BUILTINS_OFF:
    kwargs["builtin_tools"] = []          # drop the virtual filesystem

agent = create_deep_agent(**kwargs)
print("filesystem:", "workspace only" if BUILTINS_OFF else "workspace + scratchpad")


def main(goal):
    print(f"{goal}\n{'=' * 60}")
    for chunk in agent.stream(
        {"messages": [{"role": "user", "content": goal}]},
        stream_mode="values",
        config={"recursion_limit": 60},
    ):
        msg = chunk["messages"][-1]
        if getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                print(f"\n  -> {tc['name']}({str(tc['args'])[:100]})")
        elif msg.type == "tool":
            print(f"  <- {str(msg.content)[:600]}")
        elif msg.type == "ai" and msg.content:
            print(f"\n{msg.content}")

    # If the last message has no tool calls and does not read as a wrap-up,
    # the model ended its turn mid-task. That looks identical to success in
    # the output, so call it out.
    last = msg
    if not getattr(last, "tool_calls", None):
        text = (last.content if isinstance(last.content, str) else "").lower()
        if not any(w in text for w in ("ship", "done", "complete", "finished")):
            print("\n[stopped early: model returned no tool call. "
                  "usually thinking mode -- check think=False in router.py]")

    files = sorted(f.name for f in WORKSPACE.iterdir() if f.is_file())
    print(f"\n{'=' * 60}\nworkspace: {', '.join(files) or 'empty'}")


if __name__ == "__main__":
    main("Write a Python function that parses a CSV of (date, region, amount) "
         "rows and returns totals per month per region. Handle malformed rows. "
         "Verify it works, then have it reviewed.")