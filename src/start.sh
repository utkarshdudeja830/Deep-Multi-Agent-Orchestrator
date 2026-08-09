#!/usr/bin/env bash
set -e

export SANDBOX=${SANDBOX:-docker}
export OLLAMA_MAX_LOADED_MODELS=${OLLAMA_MAX_LOADED_MODELS:-2}
export OLLAMA_KEEP_ALIVE=${OLLAMA_KEEP_ALIVE:-30m}

DOCKER_IMAGE=python:3.12-slim

if ! curl -sf http://localhost:11434/api/tags >/dev/null; then
    echo "ollama is not running. start it with: ollama serve"
    exit 1
fi

# Check the sandbox up front -- a missing image would otherwise only surface
# as a failed tool call twenty minutes into a run.
case "$SANDBOX" in
docker)
    command -v docker >/dev/null || { echo "docker not installed. sudo apt install docker.io"; exit 1; }
    if ! docker info >/dev/null 2>&1; then
        echo "cannot talk to the docker daemon. try:"
        echo "  sudo systemctl start docker"
        echo "  sudo usermod -aG docker \$USER   # then log out and back in"
        exit 1
    fi
    if ! docker image inspect "$DOCKER_IMAGE" >/dev/null 2>&1; then
        echo "pulling $DOCKER_IMAGE (one time, ~50MB)"
        docker pull "$DOCKER_IMAGE"
    fi
    ;;
bwrap)
    command -v bwrap >/dev/null || { echo "bubblewrap not installed. sudo apt install bubblewrap"; exit 1; }
    ;;
none)
    echo "WARNING: no sandbox -- model-written code runs as you"
    ;;
*)
    echo "unknown SANDBOX=$SANDBOX (use docker, bwrap, or none)"
    exit 1
    ;;
esac

# The router uses *-ctx models, which have num_ctx baked in. LiteLLM would
# otherwise drop a per-request num_ctx.
make_ctx_model() {
    if ! ollama list | grep -q "^$2"; then
        echo "creating $2 (num_ctx 8192)"
        printf 'FROM %s\nPARAMETER num_ctx 8192\n' "$1" | ollama create "$2" -f -
    fi
}
make_ctx_model qwen3:4b    qwen3-4b-ctx
make_ctx_model phi3:3.8b   phi3-ctx
make_ctx_model qwen3.5:9b  qwen35-9b-ctx

echo "sandbox: $SANDBOX"
echo "---"
python3 agents.py "$@"