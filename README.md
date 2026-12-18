# tunebreac

Open-source CLI to detect and migrate deprecated AI API models before they break in production.

## Shutdowns Caught
- **Already Dead:** `gpt-4`, `gpt-4-turbo`, `claude-sonnet-4-5`, `gpt-5`, `o3`
- **Jan 14, 2027:** OpenAI `gpt-4o`, `gpt-4o-mini`, `gpt-4.1`, `gpt-4.1-mini`, and `ft:` fine-tuned models
- **Jan 22, 2027:** Anthropic `claude-opus-4-5`
- **Apr 1, 2027:** OpenAI `gpt-5.1`, `gpt-5.3-codex`, `gpt-5.4-nano`

## Quick Start

    pip install -e .
    tunebreac scan ./your-project

## License
Apache-2.0