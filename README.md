# Deep-Multi-Agent-Orchestrator — v1

> Historical branch. This is the first working version of the system, built directly against Ollama with no routing or sandboxing layer. The current architecture lives on `v2` branch; see the comparison at the end of this document.

A multi-agent system that runs entirely on local language models. An orchestrator plans a goal, delegates to specialised sub-agents for research, implementation, and review, and verifies results using models with different weights than the one that produced the work. Designed to operate within an 8GB/12GB VRAM and 16GB RAM budget, where the practical limits are context length and how many checkpoints can stay resident at once.

## Features

- Fully local inference through Ollama with no external API calls.
- Three specialised sub-agents — researcher, coder, reviewer — each with an isolated context window.
- Independent verification tools backed by separate models, including ones with no tool-calling ability.
- A real on-disk workspace alongside the framework's in-memory scratchpad, so generated code can be imported and executed.
- Runtime detection of the installed framework's schema, avoiding a hard version pin.
- Streaming trace of tool calls and sub-agent dispatch, with artefacts surviving interruption.

## Overview

**Orchestration.** The main agent is instructed to plan before acting, delegate rather than implement, and treat its own context as the scarce resource. Sub-agents run in isolated context windows and return only a summary, so the orchestrator sees a working result rather than the attempts that produced it. On an 8192-token budget this isolation is what keeps a run from overflowing.

| Sub-agent | Responsibility |
|---|---|
| `researcher` | Investigates one specific question and writes findings, distinguishing verified facts from assumptions. Does not implement. |
| `coder` | Saves an implementation, exercises it through the execution tool, iterates up to three times, and reports only on proven output. |
| `reviewer` | Reads the finished artefacts, requests a second opinion, and returns SHIP or REVISE. Prohibited from editing. |

**Models.** The orchestrator and the workers share a single 9B checkpoint, which makes sub-agent dispatch free — no reload, no eviction. A 4B model is configured as an optional cheap worker for long mechanical jobs, with the caveat that invoking it evicts the larger model and the reload usually costs more than it saves. Context length is raised to 8192 tokens, since the framework's system prompt, plan, and file contents do not fit in Ollama's 4096-token default, and residency is held for thirty minutes so the orchestrator is never evicted mid-run.

**Verification.** Two tools bypass the framework entirely and call the Ollama chat endpoint directly, which makes models without tool-calling support usable as reviewers. `critique` runs on a phi3 checkpoint and returns the single most important flaw or `CLEAN`; `verify_claim` runs a claim against its evidence on a reasoning model, strips its thinking block, and returns SUPPORTED, CONTRADICTED, or UNSUPPORTED. Both hold VRAM only briefly so the primary model reclaims it immediately. Using different weights for review is the point — a model asked to review its own output almost always approves it.

**Two filesystems.** The framework provides `write_file` and `read_file`, which operate on a virtual filesystem held in graph state. Agents can see those files but a subprocess cannot. A parallel `save_file` tool writes to a real directory on disk, and code intended for execution must go through it. The distinction is stated in the orchestrator prompt, repeated in every tool docstring, and reinforced by an import-error hint that lists what is actually present on disk.

**Version tolerance.** The framework renamed its prompt parameter and changed the shape of the per-sub-agent model override between releases. Rather than pin a version, the module inspects the real function signature and the sub-agent schema at import time and emits whichever form the installed build accepts, with a fallback that drops the override entirely — harmless here, since every sub-agent already shares the orchestrator's checkpoint.

## Project Structure

```
.
├── README.md          # Project documentation
├── agent.py           # Orchestrator, sub-agents, tools, model configuration
├── requirements.txt   # Python dependencies
└── workspace/         # Real on-disk workspace (created at runtime)
```

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) running locally on port 11434
- Approximately 8GB of VRAM or more, or sufficient system RAM for CPU inference
- Dependencies listed in `requirements.txt` (`deepagents`, `langchain-ollama`, `requests`)

Models pulled through Ollama:

```bash
ollama pull qwen3.5:9b
ollama pull qwen3:4b
ollama pull phi3:3.8b
ollama pull deepseek-r1:1.5b
```

## Setup

1. Clone the repository and check out this branch:
   ```bash
   git clone <repository-url>
   cd Deep-Multi-Agent-Orchestrator
   git checkout v1
   ```
2. Create and activate a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate   # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip3 install --no-cache-dir -r requirements.txt
   ```
4. Confirm Ollama is serving:
   ```bash
   curl -s http://localhost:11434/api/tags
   ```

## Usage

Run the module directly. The goal is defined at the bottom of `agent.py`; edit it there or import `main()` and pass your own.

```bash
python3 agent.py
```

Progress streams as it happens — outgoing tool calls, returning results, and sub-agent dispatch — which matters when a single step takes minutes. Interrupting a run leaves everything already written to disk intact.

## Example

```
$ python agent.py
[deepagents: prompt kwarg = 'system_prompt']
[deepagents: subagent model key = model_settings]
GOAL: Write a Python function that parses a CSV of (date, region, amount) rows
and returns totals per month per region. Handle malformed rows gracefully.
Verify it works, then have it reviewed.
WORKSPACE: /home/user/project/workspace
======================================================================

  -> write_todos({'todos': [...]})
  -> task({'subagent_type': 'coder', 'description': 'Implement parse_csv...'})
  <- Saved parser.py and verified against a fixture including a malformed row.
  -> task({'subagent_type': 'reviewer', 'description': 'Review parser.py...'})
  <- SHIP — totals correct, malformed rows skipped without raising.

The function groups rows by (month, region) and returns their totals, skipping
rows that are short or contain a non-numeric amount.

======================================================================
SCRATCHPAD (virtual): findings.md
WORKSPACE (real, on disk): parser.py
```

## Notes and Known Limitations

These are the constraints that motivated the rewrite on `master`:

- **No sandbox.** Model-generated code is executed as a plain subprocess with the privileges of the invoking user. This is the most significant limitation of v1.
- **Two filesystems.** Small models routinely reach for the wrong pair of file tools and lose turns to "not found" errors, despite the prompt guidance and error hints.
- **Hardcoded model bindings.** Every model is constructed inline, so changing which model backs a role means editing agent code, and there is no retry, cooldown, or fallback when one fails.
- **Per-sub-agent tool restrictions are unenforced.** The framework build resolves sub-agent tool names into raw functions that the graph rejects, so tools are inherited from the orchestrator and role boundaries are maintained by prompt alone.
- Allocation failures during a run mean the context no longer fits alongside the weights; reduce `num_ctx` to 6144.
