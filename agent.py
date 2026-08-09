"""
Deep-agent multi-agent system on Ollama. 8GB VRAM / 16GB RAM.
"""

import inspect
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import requests
from deepagents import create_deep_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

OLLAMA = "http://localhost:11434"

# Real directory on disk. deepagents' built-in write_file/read_file operate on a
# VIRTUAL filesystem held in graph state -- agents can see those files but a
# subprocess cannot. Anything that needs to be importable by run_python has to
# live here instead.
WORKSPACE = Path("./workspace")
WORKSPACE.mkdir(exist_ok=True)

# --------------------------------------------------------------------------
# Version compatibility
# --------------------------------------------------------------------------
# deepagents renamed `instructions` -> `system_prompt` in 0.2, and changed the
# subagent model override from a flat "model" key to "model_settings" (which
# takes a model STRING, not a ChatOllama object). Rather than pin a version,
# detect what this install accepts.

_PARAMS = inspect.signature(create_deep_agent).parameters
PROMPT_KW = "system_prompt" if "system_prompt" in _PARAMS else "instructions"
print(f"[deepagents: prompt kwarg = {PROMPT_KW!r}]")


def make_subagent(name, description, prompt, tools, model_obj, model_str,
                  temperature=0.1):
    """Emit a subagent dict in whichever shape this deepagents version wants.

    Two things drifted between versions, and they drifted together:
      - the dict's prompt key: "prompt" -> "system_prompt"
      - the model override:    "model" (object) -> "model_settings" (string)
    PROMPT_KW is derived from the real function signature, and the dict key
    was renamed in the same release, so it is a safe proxy for both.

    Note the tradeoff on the model_settings path: it takes a model string, so
    num_ctx and keep_alive cannot be set per-subagent. Those matter here (they
    are what keeps the 9b resident on 8GB), so the flat-object form is
    preferred when available."""
    base = {"name": name, "description": description, PROMPT_KW: prompt}

    # NOTE: `tools` is deliberately NOT passed. This deepagents build resolves
    # subagent tool-name strings into raw functions, which LangGraph's ToolNode
    # rejects ('function' object has no attribute 'name'). Omitting the key
    # makes each subagent inherit the main agent's fully-constructed toolset.
    # The behavioural constraint moves into the prompt instead -- which is where
    # it was doing most of the work anyway.
    _ = tools

    if "model_settings" in _SUBAGENT_KEYS:
        return {**base, "model_settings": {"model": model_str,
                                           "temperature": temperature}}
    return {**base, "model": model_obj}


# Probe which subagent schema is in use.
try:
    from deepagents import SubAgent  # noqa
    _SUBAGENT_KEYS = set(getattr(SubAgent, "__annotations__", {}))
except Exception:
    _SUBAGENT_KEYS = set()
if not _SUBAGENT_KEYS:
    # Fall back on the package version: 0.2+ uses model_settings.
    try:
        from importlib.metadata import version
        _v = version("deepagents")
        _SUBAGENT_KEYS = {"model_settings"} if _v >= "0.2" else {"model"}
        print(f"[deepagents {_v}]")
    except Exception:
        _SUBAGENT_KEYS = {"model"}
print(f"[deepagents: subagent model key = "
      f"{'model_settings' if 'model_settings' in _SUBAGENT_KEYS else 'model'}]")

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
# num_ctx is the lever that decides whether you fit. Ollama defaults to 4096,
# which is too small for deep-agent prompts (system prompt + todos + file
# contents). 8192 fits alongside 9b's weights on 8GB; if you see
# "ggml_backend_cuda_buffer_type_alloc_buffer: failed to allocate", drop to 6144.
#
# reasoning=False disables qwen3.5's thinking blocks. Leave it off -- thinking
# tokens are pure cost here and interfere with tool-call formatting.

MAIN = ChatOllama(
    model="qwen3.5:9b",
    temperature=0.0,          # determinism matters for tool-call adherence
    num_ctx=8192,
    reasoning=False,
    keep_alive="30m",         # do NOT let the orchestrator get evicted
)

# Same checkpoint as MAIN -> sub-agent dispatch is free, no reload.
WORKER = ChatOllama(
    model="qwen3.5:9b",
    temperature=0.1,
    num_ctx=8192,
    reasoning=False,
    keep_alive="30m",
)

# qwen3:4b (2.5GB) as a cheap sub-agent for mechanical work. Using it EVICTS
# the 9b. Only worth it for genuinely long, low-skill jobs -- otherwise the
# reload costs more than the 9b would have spent just doing it.
CHEAP = ChatOllama(
    model="qwen3:4b",
    temperature=0.0,
    num_ctx=8192,
    reasoning=False,
    keep_alive="5m",
)


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------
def _raw_complete(model: str, system: str, user: str, num_predict: int = 400) -> str:
    """Direct /api/chat call. Bypasses LangChain so non-tool-calling models
    (phi3, deepseek-r1) are usable. keep_alive is short so they release VRAM
    back to the 9b as soon as they are done."""
    r = requests.post(
        f"{OLLAMA}/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "keep_alive": "60s",
            "options": {"temperature": 0.0, "num_ctx": 4096,
                        "num_predict": num_predict},
        },
        timeout=300,
    )
    r.raise_for_status()
    return r.json()["message"]["content"]


@tool
def critique(work: str) -> str:
    """Get an independent critical review of a piece of work from a separate
    model. Use this before declaring a task complete. Returns the single most
    important flaw, or CLEAN if none found."""
    # phi3 cannot call tools, so it can never be a sub-agent -- but as a
    # second opinion from different weights it breaks the self-agreement
    # failure mode where one model reviews its own output and approves it.
    return _raw_complete(
        "phi3:3.8b",
        "You are a harsh reviewer. Name the single most important flaw in one "
        "sentence. Never praise. If the work is genuinely correct, reply "
        "exactly: CLEAN",
        f"Review this work:\n\n{work}",
        num_predict=150,
    )


@tool
def verify_claim(claim: str, evidence: str) -> str:
    """Check whether a specific factual claim is actually supported by the
    given evidence. Returns SUPPORTED, CONTRADICTED, or UNSUPPORTED plus a
    one-line reason."""
    out = _raw_complete(
        "deepseek-r1:1.5b",
        "Decide if the claim follows from the evidence. Answer with exactly "
        "one word first -- SUPPORTED, CONTRADICTED, or UNSUPPORTED -- then one "
        "short sentence of reason.",
        f"CLAIM: {claim}\n\nEVIDENCE: {evidence}",
        num_predict=200,
    )
    # r1 emits <think> blocks even when told not to; strip them.
    if "</think>" in out:
        out = out.split("</think>")[-1]
    return out.strip()


@tool
def save_file(filename: str, content: str) -> str:
    """Write a file to the REAL workspace directory on disk. Use this for any
    code you intend to run or import. Filename only, no path (e.g. 'parser.py').

    This is different from write_file: write_file is a scratchpad for notes that
    only agents can see. save_file puts a real file on disk that run_python can
    actually import."""
    p = (WORKSPACE / filename).resolve()
    if WORKSPACE.resolve() not in p.parents:
        return "ERROR: filename must stay inside the workspace"
    p.write_text(content)
    return f"saved {p.name} ({len(content)} bytes) to workspace"


@tool
def run_python(code: str) -> str:
    """Execute Python code and return stdout plus stderr. Runs inside the
    workspace directory, so it CAN import modules you created with save_file
    (e.g. `from parser import parse` if you saved 'parser.py').

    Use this to VERIFY code works -- never claim code is correct without
    running it first."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                     dir=WORKSPACE) as f:
        f.write(code)
        path = f.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True,
                           text=True, timeout=60, cwd=WORKSPACE)
        out = (p.stdout or "") + (("\nSTDERR:\n" + p.stderr) if p.stderr else "")
        if "ModuleNotFoundError" in out:
            out += (f"\n\nHINT: files on disk are {sorted(f.name for f in WORKSPACE.glob('*.py'))}. "
                    f"Did you save the module with save_file first? "
                    f"write_file does NOT put files on disk.")
        return (out or "(no output)")[:2000]
    except subprocess.TimeoutExpired:
        return "ERROR: timed out after 60s"
    finally:
        os.unlink(path)


# --------------------------------------------------------------------------
# Sub-agents
# --------------------------------------------------------------------------
# Each runs in its own context window and returns only a summary to the main
# agent. That isolation is the point: the orchestrator never sees the coder's
# twelve failed attempts, only the working result. On an 8k context this is
# not a nicety -- it is what keeps the run from overflowing.

research_agent = make_subagent(
    name="researcher",
    description=(
        "Investigates a question and writes findings to a file. Use for "
        "open-ended exploration where you do not yet know the answer shape. "
        "Give it one specific question, not a broad topic."
    ),
    prompt=(
        "You investigate one specific question. Work through it step by step, "
        "then write your findings to a file with write_file. Be concrete and "
        "cite what you actually verified versus what you assumed. Finish by "
        "stating the answer in two sentences.\n"
        "You investigate only -- do not implement a solution. If the question "
        "needs code written, say so and stop; the coder handles that."
    ),
    tools=["write_file", "read_file", "ls"],
    model_obj=WORKER,
    model_str="ollama:qwen3.5:9b",
)

coding_agent = make_subagent(
    name="coder",
    description=(
        "Writes and VERIFIES Python code. Use for any implementation task. "
        "Give it a precise spec including expected inputs and outputs. It "
        "returns working code or an explanation of why it could not."
    ),
    prompt=(
        "You write Python. Non-negotiable workflow:\n"
        "1. Save the implementation with save_file (e.g. save_file('parser.py', "
        "code)). NOT write_file -- write_file is a scratchpad that does not put "
        "anything on disk, so nothing can import it.\n"
        "2. Run a test with run_python that imports your module and exercises "
        "it, e.g. `from parser import parse; print(parse(...))`.\n"
        "3. If it errors, fix it with save_file and re-run. Up to 3 attempts.\n"
        "4. Only then report. Never claim code works without run_python output "
        "proving it.\n"
        "If you cannot make it work in 3 attempts, say so plainly and quote "
        "the last error."
    ),
    tools=["write_file", "read_file", "edit_file", "ls", "run_python"],
    model_obj=WORKER,
    model_str="ollama:qwen3.5:9b",
)

review_agent = make_subagent(
    name="reviewer",
    description=(
        "Independently reviews finished work for correctness before you call "
        "the task complete. Pass it the file path or the work itself."
    ),
    prompt=(
        "You review work for correctness. Read the relevant files, then call "
        "the critique tool to get a second opinion from a different model. "
        "Where a factual claim is load-bearing, check it with verify_claim. "
        "Report a verdict: SHIP or REVISE, plus the specific reason.\n"
        "HARD RULE: you have write_file and edit_file available but must NOT "
        "use them. You judge; you do not fix. Reviewing your own edits would "
        "defeat the purpose of an independent review."
    ),
    tools=["read_file", "ls", "critique", "verify_claim"],
    model_obj=WORKER,
    model_str="ollama:qwen3.5:9b",
    temperature=0.0,
)


# --------------------------------------------------------------------------
# Orchestrator
# --------------------------------------------------------------------------
INSTRUCTIONS = """You are the orchestrator of a small team of agents running on
a local machine. You plan, delegate, and decide when the goal is met.

WORKFLOW
1. Call write_todos FIRST to break the goal into concrete steps. Keep the list
   updated as you go -- mark items completed as they finish.
2. Delegate real work to sub-agents. Do not do substantial work yourself; your
   context is the scarce resource and sub-agents keep their mess out of it.
3. Sub-agents cannot see your conversation. Each task description must be
   fully self-contained: what to do, what file to read, what "done" looks like.
4. Before declaring completion, dispatch the reviewer. If it says REVISE,
   send the work back to the relevant agent with the specific fix required.
5. Persist real artifacts to files. The filesystem is how work survives
   between sub-agent calls.

CONSTRAINTS
- THERE ARE TWO FILESYSTEMS. write_file/read_file are a shared scratchpad for
  notes and plans -- agents see them, but they are NOT on disk. save_file writes
  a REAL file that run_python can import. Any code meant to be executed must go
  through save_file.
- You are running on a small local model. Prefer short, precise sub-agent tasks
  over large ambiguous ones. A vague task will come back useless.
- Delegating to 'researcher', 'coder', or 'reviewer' is cheap -- they share your
  model. Keep the number of ROUNDS low regardless; each one costs real minutes.
- Never assert that code works unless run_python output confirms it.

Stop when the todos are complete and the reviewer says SHIP. Then give the user
a direct answer -- not a description of your process."""

_kwargs = {
    "tools": [run_python, save_file, critique, verify_claim],
    PROMPT_KW: INSTRUCTIONS,
    "subagents": [research_agent, coding_agent, review_agent],
    "model": MAIN,
}

try:
    agent = create_deep_agent(**_kwargs)
except (TypeError, KeyError) as e:
    # Last-resort fallback: some builds reject the per-subagent model override.
    # Dropping it is harmless here -- every subagent was already sharing MAIN's
    # checkpoint, so they inherit the same model anyway.
    print(f"[subagent model override rejected ({e!r}); inheriting main model]")
    for sub in _kwargs["subagents"]:
        sub.pop("model", None)
        sub.pop("model_settings", None)
    try:
        agent = create_deep_agent(**_kwargs)
    except KeyError as e2:
        raise SystemExit(
            f"\nSubagent schema mismatch on key {e2}. This deepagents build "
            f"wants a key none of the known shapes provide.\nInspect it with:\n"
            f"  python -c \"import inspect,deepagents;"
            f"print(inspect.getsource(deepagents.create_deep_agent))\" | grep -n 'spec\\['"
        ) from e2


# --------------------------------------------------------------------------
def main(goal: str):
    print(f"GOAL: {goal}\nWORKSPACE: {WORKSPACE.resolve()}\n" + "=" * 70)

    # Streaming: you see tool calls and sub-agent dispatch as they happen,
    # which matters when a step takes minutes and you need to know it is alive.
    # The last streamed chunk IS the final state -- calling invoke() afterwards
    # would re-run the entire job from scratch.
    final = None
    try:
        for chunk in agent.stream(
            {"messages": [{"role": "user", "content": goal}]},
            stream_mode="values",
            config={"recursion_limit": 60}, 
        ):
            final = chunk
            msg = chunk["messages"][-1]
            if getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    args = str(tc["args"])[:120]
                    print(f"\n  -> {tc['name']}({args})")
            elif msg.type == "tool":
                print(f"  <- {str(msg.content)[:250]}")
            elif msg.type == "ai" and msg.content:
                print(f"\n{msg.content}")
    except KeyboardInterrupt:
        print("\n[interrupted -- workspace files below survive on disk]")

    print("\n" + "=" * 70)
    if final and final.get("files"):
        print(f"SCRATCHPAD (virtual): {', '.join(final['files'])}")
    on_disk = sorted(f.name for f in WORKSPACE.iterdir() if f.is_file())
    print(f"WORKSPACE (real, on disk): {', '.join(on_disk) or 'none'}")

if __name__ == "__main__":
    main(
        "Write a Python function that parses a CSV of (date, region, amount) "
        "rows and returns totals per month per region. Handle malformed rows "
        "gracefully. Verify it works, then have it reviewed."
    )