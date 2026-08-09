"""
LiteLLM Router config
"""

from litellm import Router

OLLAMA = "http://localhost:11434"


def _model(alias, ollama_model, **extra):
    return {
        "model_name": alias,
        "litellm_params": {
            "model": f"ollama_chat/{ollama_model}",
            "api_base": OLLAMA,
            **extra,
        },
    }


# "fast" balances across the two small models. On one GPU this is failover and
# a stable name, not extra throughput -- but both fit in VRAM together (4.7GB).
# think=False matters more than it looks. With thinking on, qwen emits its plan
# as a text block and often drops the tool call -- LangGraph then sees a turn
# with no tool calls and ends the run early, mid-task.
MODEL_LIST = [
    _model("fast", "qwen3-4b-ctx", rpm=60, think=False),
    _model("fast", "phi3-ctx", rpm=60),
    # "smart" now points at the 4b. Swap back to qwen35-9b-ctx any time --
    # agents.py asks for the alias, not the model.
    _model("smart", "qwen3-4b-ctx", think=False),
    _model("reason", "deepseek-r1:1.5b"),
    # pinned handles, when you want one specific model
    _model("qwen3-4b", "qwen3-4b-ctx"),
    _model("phi3", "phi3-ctx"),
]

import litellm
litellm.drop_params = False   # keep think=False from being stripped

router = Router(
    model_list=MODEL_LIST,
    routing_strategy="simple-shuffle",   # least-busy would need Redis
    num_retries=2,
    timeout=600,
    allowed_fails=3,
    cooldown_time=30,
    fallbacks=[{"fast": ["smart"]}],
)


def complete(model, system, prompt, max_tokens=200):
    """One-shot completion through the router."""
    r = router.completion(
        model=model,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0,
    )
    return r.choices[0].message.content