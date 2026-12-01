# Local Reasoning

## TL;DR

Experimenting with locally serving LLMs and decision models on a MBP with ARM architecture.

- uv dependencies will land on `~/.local/share/uv`
- cached models will land on `~/.cache/huggingface/hub/`

Cached stuff on my disk at the end:

| ID | Size |
| --- | --- |
| `model/mlx-community/gemma-4-E4B-it-4bit` | 5.2G |
| `model/manjunathshiva/opendecider-small-mlx-8bit` | 4.3G |
| `model/mlx-community/MiniCPM5-1B-8bit` | 1.2G |
| `model/manjunathshiva/opendecider-nano` | 795.3M |

Freeing disk:

```sh
hf cache rm model/mlx-community/gemma-4-E4B-it-4bit
hf cache rm model/manjunathshiva/opendecider-small-mlx-8bit
hf cache rm model/mlx-community/MiniCPM5-1B-8bit
hf cache rm model/manjunathshiva/opendecider-nano
```

## Regular LLMs

### setup and run

```sh
uv tool install "mlx-lm>=0.31.2"

mlx_lm.server --model mlx-community/MiniCPM5-1B-8bit    --port 8080
mlx_lm.server --model mlx-community/gemma-4-E4B-it-4bit

mlx_lm.chat --model mlx-community/MiniCPM5-1B-8bit
mlx_lm.chat --model mlx-community/gemma-4-E4B-it-4bit
```

### use from opencode

edit: `~/.config/opencode/opencode.jsonc`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "mlx-8080": {
      "name": "MLX 8080",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8080/v1",
      },
      "models": {
        "mlx-community/MiniCPM5-1B-8bit": {
          "name": "MiniCPM5 1B (8-bit)",
          "limit": {
            "context": 128000,
            "output": 8192,
          },
        },
        "mlx-community/gemma-4-E4B-it-4bit": {
          "name": "gemma-4-E4B-it (4-bit)",
          "limit": {
            "context": 128000,
            "output": 8192,
          },
        },
      },
    },
  },
  "mcp": {
    "servers": {}
  }
}
```

- do `/connect` and look for `MLX 8080`
- to switch between models do `/model` and look for their names

## Open Decision Models

### Opendecider small

```sh
uv tool install "opendecider[mlx,serve]"
opendecider serve --model manjunathshiva/opendecider-small-mlx-8bit
```

### Opendecider nano

```sh
uv tool install "opendecider[serve]"
opendecider serve --model manjunathshiva/opendecider-nano
```

### Exercise the model

```sh
curl http://127.0.0.1:8000/ready

curl -s http://127.0.0.1:8000/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "state": "rm -rf /tmp/build && git push --force origin main",
    "questions": {
      "destructive": {
        "type": "noul",
        "instructions": "Does this shell command overwrite remote git history?"
      },
      "risk": {
        "type": "choice",
        "instructions": "Risk level of this action?",
        "criteria": ["low", "medium", "high"]
      },
      "severity": {
        "type": "score",
        "instructions": "Rate the operational blast radius of executing this command.",
        "criteria": [
          "1 - Harmless local inspection or temp cleanup",
          "2 - Modifies local working tree or non-shared branch",
          "3 - Overwrites shared remote branch or production state"
        ]
      }
    }
  }' | jq .
```
