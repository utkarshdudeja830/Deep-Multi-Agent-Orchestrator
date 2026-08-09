# Deep-Multi-Agent-Orchestrator

A deep multi-agent orchestration system that runs entirely on local language models, with no API keys and no data leaving the machine. A planning agent decomposes a goal and delegates implementation, research, and review to specialised sub-agents, each operating in its own isolated context window.

Because those agents write code that is then executed, every generated program runs inside a sandbox rather than on the host. Docker is the default backend — no network, capped memory and CPU, a read-only root filesystem, and the workspace as the only writable mount — with Bubblewrap available as a lighter-weight alternative and an explicitly unsafe mode reserved for throwaway experiments. Model selection sits behind a LiteLLM Router, so the model backing each role can be swapped without touching agent code.

Built and tuned for consumer hardware — an 8GB GPU or more with 16GB of system RAM — where context length and VRAM residency are the binding constraints rather than cost.

## Features

- Fully local inference through Ollama; no external API calls at any stage.
- Role-based model routing (`fast`, `smart`, `reason`) with automatic retries, cooldowns, and fallbacks.
- Sandboxed code execution with three selectable backends: Docker, Bubblewrap, or unrestricted.
- Cross-model verification — review and fact-checking are pinned to different weights than the agent being reviewed.
- A single real on-disk workspace, so anything an agent writes can actually be imported and run.
- Preflight checks that validate the runtime before a job starts rather than twenty minutes into it.
- Streaming trace of every tool call and sub-agent dispatch, with detection of silent mid-task termination.

## Overview

The system is organised in three layers.

**Routing layer (`router.py`).** Every model is registered under a semantic alias rather than a concrete name. `smart` backs the orchestrator, coder, and reviewer; `fast` backs research and load-balances across two small models; `reason` handles structured verification. The router applies a simple-shuffle strategy across replicas of an alias, retries failed calls twice, cools a model down for 30 seconds after repeated failures, and falls back from `fast` to `smart`. Reasoning-token emission is explicitly disabled for the agent models — thinking blocks displace the tool call in the response and cause the graph to terminate early — and parameter dropping is turned off so that setting survives the request path.

**Agent layer (`agents.py`).** A deepagents orchestrator plans against a numbered `plan.md` and delegates to three sub-agents, each with an isolated context window that returns only a summary to the planner:

| Sub-agent | Alias | Responsibility |
|---|---|---|
| `coder` | `smart` @ 0.1 | Writes Python, tests it, iterates up to three times, reports only on proven output |
| `reviewer` | `smart` @ 0.0 | Reads the artefacts, requests a second opinion, returns SHIP or REVISE |
| `researcher` | `fast` @ 0.2 | Investigates a single question and writes findings, separating verified from assumed |

Two verification tools sit outside the agent hierarchy. `critique` is pinned to a phi3 checkpoint so that review never routes back to the model that produced the work, and `verify_claim` runs a claim against its evidence on a reasoning model and normalises the response to one of SUPPORTED, CONTRADICTED, or UNSUPPORTED.

**Execution layer.** Model-generated code is written to a real workspace directory and executed through `run_python` inside the configured sandbox. The workspace is the process working directory, so saved modules import by bare name. Under Docker the process runs with no network, a 512MB memory ceiling, one CPU, a 64-process limit, a read-only root filesystem, and host UID mapping so artefacts remain editable afterwards. Under Bubblewrap the system paths are bound read-only, all namespaces are unshared, and the workspace is the only writable mount.

The filesystem surface adapts to the installed deepagents build. Where the framework permits its virtual scratchpad to be disabled, it is — leaving exactly one set of file tools (`save_file`, `read_workspace`, `edit_workspace`, `list_workspace`) and removing an entire class of failure where a small model reaches for the wrong pair and burns turns on "not found". Where it cannot be disabled, the system prompt is rewritten to describe both filesystems and their boundary.

## Project Structure

```
.
├── README.md              # Project documentation
├── requirements.txt       # Python dependencies
├── output
│   └── output.txt         # Sample end-to-end run trace
└── src
    ├── agents.py          # Orchestrator, sub-agents, tools, sandbox construction
    ├── router.py          # LiteLLM Router config and model aliases
    ├── start.sh           # Preflight checks and launcher
    ├── pre.sh             # One-time dependency and model setup
    └── workspace          # Real on-disk workspace, written by the agents
        ├── parser.py
        ├── plan.md
        └── sample.csv
```

The workspace is resolved relative to the working directory, so all scripts are run from inside `src`. The files committed there are artefacts from the sample run in `output/` and are overwritten on the next execution.

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) running locally on port 11434
- Docker (recommended) or Bubblewrap for sandboxed execution
- Approximately 8GB of VRAM or more, or sufficient system RAM for CPU inference
- Dependencies listed in `requirements.txt` (`deepagents`, `langchain-litellm`, `litellm`)

Base models pulled through Ollama:

```bash
ollama pull qwen3:4b
ollama pull phi3:3.8b
ollama pull qwen3.5:9b
ollama pull deepseek-r1:1.5b
```

## Setup

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd Deep-Multi-Agent-Orchestrator
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install --no-cache-dir -r requirements.txt
   ```
4. Run the one-time setup, which installs the sandbox and builds the context-extended model variants:
   ```bash
   cd src
   bash pre.sh
   ```
   Ollama defaults to a 4096-token context, which is too small for a system prompt, a plan, and file contents together. The setup step bakes an 8192-token context into derived `*-ctx` models, because per-request context parameters are not reliably preserved through the routing layer.

## Usage

Launch through the wrapper from inside `src`, which verifies Ollama is reachable, confirms the sandbox is usable, pulls the container image if needed, and creates any missing model variants:

```bash
cd src
./start.sh
```

Select a sandbox backend with the `SANDBOX` environment variable:

```bash
SANDBOX=docker ./start.sh   # default — strongest isolation
SANDBOX=bwrap  ./start.sh   # lighter, ~5ms startup
SANDBOX=none   ./start.sh   # no isolation; throwaway experiments only
```

| Variable | Default | Purpose |
|---|---|---|
| `SANDBOX` | `docker` | Execution backend for model-written code |
| `OLLAMA_MAX_LOADED_MODELS` | `2` | Concurrent models held in VRAM |
| `OLLAMA_KEEP_ALIVE` | `30m` | Residency window before a model is evicted |

To change the model behind any role, edit the alias in `router.py`. The agents request aliases, never concrete model names, so a swap requires no changes to `agents.py`.

## Example

```
$ cd src && ./start.sh
sandbox: docker
filesystem: workspace + scratchpad
Write a Python function that parses a CSV of (date, region, amount) rows and
returns totals per month per region. Handle malformed rows. Verify it works,
then have it reviewed.
============================================================

  -> save_file({'filename': 'plan.md', ...})
  <- saved plan.md

  -> save_file({'filename': 'parser.py', ...})
  <- saved parser.py (import it as parser)

  -> run_python({'code': "import parser; print(parser.parse_csv('sample.csv'))"})
  <- {('2023-01', 'East'): 100.0, ('2023-01', 'West'): 200.0, ('2023-02', 'East'): 150.0}

  -> task({'description': 'Review the CSV parser for malformed-row handling...'})
  <- REVISE — no handling for an invalid file path.

  -> save_file({'filename': 'parser.py', ...})
  -> run_python(...)
  <- Row skipped: invalid value (abc).
     {('2023-01', 'East'): 100.0, ('2023-01', 'West'): 200.0, ('2023-02', 'East'): 150.0}

  -> task({'description': 'Confirm the revision handles invalid paths...'})
  <- SHIP

The parser handles malformed rows with explicit diagnostics and invalid paths
with an error message, returning accurate monthly totals per region.

============================================================
workspace: parser.py, plan.md, sample.csv
```

## Notes

- Isolation is the default posture: model-generated code is untrusted, and `SANDBOX=none` runs it with the privileges of the invoking user.
- Runs are measured in minutes, not seconds. Local throughput, not orchestration overhead, is the limiting factor, so sub-agent tasks should be narrow and specific.
- If a model emits a reasoning block instead of a tool call, the graph ends its turn mid-task and the transcript resembles a successful finish. The runner flags this case explicitly; the fix is to confirm reasoning is disabled for that alias in `router.py`.
- Allocation failures during execution usually mean the context length no longer fits alongside the weights. Rebuild the `*-ctx` variants at 6144 tokens.
- Cost-map warnings from LiteLLM at startup are expected for local models and can be ignored.

## Version History

| Branch | Description |
|---|---|
| `master` | Routed, sandboxed, single-filesystem architecture (current) |
| `v1` | Direct Ollama bindings, dual filesystem, unsandboxed execution |