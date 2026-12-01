# Local Reasoning

Experimenting with locally serving LLMs and decision models on a MBP with ARM architecture.

- The **ask demo** instruments a small model (MiniCPM5) that is able to do tool calling for time and weather retrieval.
- The **NPC demo** sets up a chat with a fictional character, which uses gemma 4 (for richer dialogue).
- The **decide demo** exercises the 3 types of decisions a decision model supports. Uses opendecider small, which is optimized for english.

## TL;DR

Three local services, one thin Python harness (`uv run`-able) to hook them
programmatically:

| service | serves | port |
| --- | --- | --- |
| `mlx_lm.server` | every cached MLX model, swapping on demand via the request `model` field | 8080 |
| `opendecider serve` | typed decisions: `noul`, `choice`, `score` | 8000 |

```sh
./run.sh start          # boots both servers, waits until ready
uv run lr-ask "what time is it in Lisbon?"
uv run lr-ask "how is the weather in Lisbon today?"
uv run lr-npc characters/mira_the_harborkeeper.md   # gemma-4, in character
uv run lr-decide       # noul + choice + score in one request
./run.sh stop
```

- uv dependencies will land on `~/.local/share/uv`
- cached models will land on `~/.cache/huggingface/hub/`

Cached stuff on my disk at the end:

| ID | Size |
| --- | --- |
| `model/mlx-community/gemma-4-E4B-it-4bit` | 5.2G |
| `model/manjunathshiva/opendecider-small-mlx-8bit` | 4.3G |
| `model/mlx-community/MiniCPM5-1B-8bit` | 1.2G |
| `model/manjunathshiva/opendecider-nano` | 795.3M |

## The harness

```
uv tool install "mlx-lm>=0.32.2"
uv tool install "opendecider[mlx,serve]"
uv sync                                   # creates .venv, installs lr-* CLIs
```

`local_reasoning/` is deliberately small — each module is one concern:

| module | role |
| --- | --- |
| `llm.py` | OpenAI-compatible chat client + the agent tool loop (SSE streaming included) |
| `tools.py` | local tools exposed to the models: `current_time`, `weather` (Open-Meteo, keyless), `yes_no`, `choose`, `rate` |
| `decider.py` | typed client for opendecider's `/v1/systemone` (question builders + answers with probabilities) |
| `npc.py` | character-card chat: windowed history, streaming REPL |
| `ask.py` | the `lr-ask` agent CLI: system prompt, FEWSHOT exemplars, tool-loop wiring |
| `decide.py` | the `lr-decide` demo CLI over the decider client |
| `cli.py` | `doc_summary()`: pyright-safe argparse descriptions from docstrings |
| `config.py` | endpoints + model ids, overridable via `MLX_BASE_URL` / `DECIDER_BASE_URL` |

### Why this makes the models shine

- **Native tool calling, parsed server-side.** mlx-lm 0.32 auto-detects each
  model's trained tool-call syntax (MiniCPM5's `<function name=...>`, gemma-4's
  `<|tool_call>`) and constrains it with a decoding state machine — so even a
  1B model emits well-formed calls, and the harness only ever sees standard
  OpenAI `tool_calls`.
- **One server, many models.** The OpenAI `model` field of each request picks
  the resident model; `mlx_lm.server` loads it on demand (from the HF cache).
  `--model` only pins the preload for a fast first call. Trade-off: a model
  swap reloads weights (seconds), so rapid ping-pong between two models pays
  that each time — for agent-on-one / NPC-on-another it is free.
- **Thinking stays in the toolbox.** MiniCPM5 muses in its `<think>` block by
  default; the server splits that into a `reasoning` field, which the harness
  drops unless you pass `--show-thinking`. Without it a small model narrates
  into its visible answer instead ("I will call the current_time function…").
  `lr-ask --no-think` trades that cleanliness for latency; `lr-npc --think`
  lets gemma-4 muse when the roleplay benefits from it.
- **Decisions as a tool, not a soliloquy.** opendecider answers judgments
  (`yes_no`, `choose`, `rate`) with a calibrated probability per option, so the
  chat models relay a confident verdict instead of reasoning in text.

### lr-ask: agent answers through tools (MiniCPM5)

```sh
uv run lr-ask "what time is it in Lisbon?"
uv run lr-ask "how is the weather in Lisbon today?"
uv run lr-ask "is it dangerous to run: git push --force origin main?"
```

Tools are flat on purpose — string parameters only, anything structured
(option lists) parsed by the harness — which is what keeps a 1B model honest.
Each judgment tool also ships with a scripted example exchange in the prompt:
small models imitate turns far better than they obey prose, and the exemplars
are what make it route "is this risky" to the decider instead of lecturing
from (hallucinated) memory. `--no-think` skips the think block for latency,
`--show-thinking` traces what it mused, `--tools current_time,weather` trims
the registry, `--model` picks any model the server hosts.

### lr-npc: character chat (gemma-4)

A character card is plain markdown and it *is* the system prompt:

```sh
uv run lr-npc characters/mira_the_harborkeeper.md
uv run lr-npc characters/mira_the_harborkeeper.md --think --temperature 1.0
```

Write the card like a brief for an actor: who, where, how they speak, what
they refuse to discuss. The card is re-sent every request (gemma-4's template
emits a proper system turn), history is windowed, replies stream token by
token.

### lr-decide: opendecider's three kinds

```sh
uv run lr-decide
uv run lr-decide --state "sudo rm -rf /" --json
```

One state, three typed questions, answers with per-option probabilities and a
calibrated `confidence` (act on confident ones, escalate the rest):

```
state: rm -rf /tmp/build && git push --force origin main
  destructive  yes (p(yes)=0.99, confidence=0.99)
  risk         'high' (confidence=0.86)
  severity     3 = '3 - Overwrites shared remote branch or production state' (...)
```

## Delivery gate

```sh
./lint.sh                 # ruff check + ruff format --check + pyright
./lint.sh --install-hook  # arm it as this repo's pre-commit hook
```

The gate is part of the delivery process: the hook lives in the tracked
`.githooks/` (wired via repo-local `core.hooksPath`, so a fresh clone re-arms
it with the same command), and `--no-verify` overrides in a pinch. Lint and
type configs sit in `pyproject.toml` (`[tool.ruff]`, `[tool.pyright]`).

## Raw servers, for reference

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

It also speaks MCP, so OpenCode could get it as a tool server:

```sh
opendecider mcp    # stdio; register in ~/.config/opencode/opencode.jsonc
```
