pip install "litellm[proxy]" langchain-openai openai
sudo apt install bubblewrap

# Bake num_ctx into the models, since drop_params discards it per-request
for m in "qwen3:4b qwen3-4b-ctx" "phi3:3.8b phi3-ctx" "qwen3.5:9b qwen35-9b-ctx"; do
  set -- $m
  printf 'FROM %s\nPARAMETER num_ctx 8192\n' "$1" > /tmp/mf
  ollama create "$2" -f /tmp/mf
done

export OLLAMA_MAX_LOADED_MODELS=2
export OLLAMA_KEEP_ALIVE=30m