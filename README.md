# tunebreac

Open-source CLI to audit dying OpenAI/Anthropic APIs, escape the OpenAI self-serve fine-tuning shutdown via Unsloth, and benchmark open-weight replacements before production breaks.


https://github.com/user-attachments/assets/d6d9bbbf-8284-4e8b-ae3e-d2787d80b64b



## Shutdown Countdown

| Status / Shutdown Date | Affected Models |
| :--- | :--- |
| **Already Dead** | `gpt-4`, `claude-sonnet-4-5`, `gpt-5`, `o3` |
| **Jan 14, 2027** | `gpt-4o`, `gpt-4.1`, and `ft:` fine-tunes (`ft:gpt-4o*`, `ft:gpt-4.1*`) |
| **Jan 22, 2027** | `claude-opus-4-5` |
| **Apr 1, 2027** | `gpt-5.1`, `gpt-5.3-codex`, `gpt-5.4-nano` |

`tunebreac` also flags breaking sampling parameters (`temperature`, `top_p`, `top_k`, `logprobs`, `top_logprobs`) in files referencing deprecated models.

## Install

```bash
pip install tunebreac
```

Requires Python 3.10+. Lightweight runtime (`typer`, `rich`, `httpx`) - no `torch` or `openai` needed locally.

## 3-Step Rescue Workflow

### 1. Audit your codebase (`scan`)

Find dead models, upcoming shutdowns, fine-tuned `ft:` IDs, and breaking parameters:

```bash
tunebreac scan .
```

**CI/CD ready:** `tunebreac scan` exits with code `1` whenever any `DEAD` or `DYING` model is detected (and `0` on a clean codebase), making it drop-in for GitHub Actions or pre-merge checks.

### 2. Validate & prep your fine-tune (`prep`)

Validate an OpenAI chat fine-tuning `.jsonl` dataset, deterministically split `train.jsonl` / `test.jsonl`, and generate a ready-to-run 4-bit LoRA `train_unsloth.py` script:

```bash
tunebreac prep dataset.jsonl --out ./tunebreac_out --base-model unsloth/Qwen3-8B-unsloth-bnb-4bit --test-ratio 0.15 --seed 42
```

### 3. Benchmark replacements & project savings (`score`)

Try an instant offline simulation with `--mock`:

```bash
tunebreac score ./tunebreac_out/test.jsonl --baseline-model gpt-4o --candidate-model deepseek-flash --candidate-url https://api.deepseek.com/v1 --api-key-env DEEPSEEK_API_KEY --monthly-requests 100000 --mock
```

Run live against any OpenAI-compatible endpoint (DeepSeek, Together, Fireworks, vLLM, or local Ollama):

```bash
# Hosted OpenAI-compatible API (e.g., DeepSeek)
tunebreac score ./tunebreac_out/test.jsonl \
  --baseline-model gpt-4o \
  --candidate-model deepseek-flash \
  --candidate-url https://api.deepseek.com/v1 \
  --api-key-env DEEPSEEK_API_KEY \
  --monthly-requests 100000

# Local Ollama (no API key needed, $0/mo projected token cost)
tunebreac score ./tunebreac_out/test.jsonl \
  --baseline-model gpt-4o \
  --candidate-model qwen3:8b \
  --candidate-url http://localhost:11434/v1 \
  --monthly-requests 100000
```

## License

Licensed under the [Apache License 2.0](LICENSE). Copyright 2026 tunebreac.
