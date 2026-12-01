# AGENTS.md

Context for agent sessions working in this repo. User-facing docs live in
`README.md`; this file is the map of what is here, why, and what is easy to
get wrong.

## What this project is

A playground + thin harness for hooking **locally served models** on an
Apple-Silicon MBP, programmatically:

- **Chat LLMs** served by `mlx_lm.server`: `mlx-community/MiniCPM5-1B-8bit`
  (small agent) and `mlx-community/gemma-4-E4B-it-4bit` (bigger, NPCs).
- **Decision model** served by `opendecider serve`:
  `manjunathshiva/opendecider-small-mlx-8bit` (also `-nano` in cache), answering
  typed questions: `noul` (yes/no), `choice` (pick a label), `score` (ordered
  levels).

Everything talks HTTP to localhost, so the harness is plain Python + httpx and
works against any OpenAI-compatible server.

## Topology

`./run.sh start` boots both servers and waits for /ready-style probes
(logs land in `logs/{mlx,decider}.log`).

```mermaid
flowchart TD
    H["src/local_reasoning/<br/>uv run lr-ask | lr-npc | lr-decide"]
    MLX["mlx_lm.server :8080<br/>one resident model; the request `model` field swaps<br/>in any cached model (weights reload, seconds)"]
    DEC["opendecider serve :8000<br/>POST /v1/systemone {state, questions}<br/>→ {answers} with per-option probability + confidence"]
    H -->|"OpenAI /v1/chat/completions"| MLX
    H -->|"/v1/systemone, also behind the yes_no / choose / rate tools"| DEC
```

## Harness layout

`uv sync` installs the package and three CLIs (defined in `pyproject.toml`):

| command | does | default model |
| --- | --- | --- |
| `lr-ask "…"` | answers through tools (agent loop) | MiniCPM5 |
| `lr-npc characters/x.md` | streams in-character chat REPL | gemma-4 |
| `lr-decide` | runs noul+choice+score on one state | opendecider |

Modules, one concern each (keep it that way):

- `llm.py` — `ChatClient` (chat/SSE/models) + `run_tool_loop` (drives an agent
  turn; executes tools, feeds results back, returns final text).
- `tools.py` — tool registry exposed to LLMs: `current_time` (stdlib zoneinfo),
  `weather` (Open-Meteo, keyless), `yes_no` / `choose` / `rate` (proxy to
  opendecider). Flat string params only — see gotchas.
- `decider.py` — typed `/v1/systemone` client: `Decider.decide/yes_no/choose/
  rate`, question builders `noul()/choice()/score()`, `render()` for CLIs.
- `npc.py` — character card loading + streaming REPL; card **is** the system
  prompt, first `# heading` is the display name; history windowed per request.
  `NPC.opening_line()` / `NPC.reply()` are *generators* yielding deltas — the
  REPL consumes and prints them (the first version computed replies and
  returned them unprinted: greetings worked, every later turn went silent).
- `config.py` — endpoints + ids; override with env `MLX_BASE_URL`,
  `DECIDER_BASE_URL`.
- `cli.py` — `doc_summary()`: pyright-safe argparse descriptions from module
  docstrings (`__doc__` is `str | None` at module level).

Characters are markdown files in `characters/` — see
`mira_the_harborkeeper.md` (terse, low-tech) and
`zia_the_scrap_mechanic.md` (chatty, sci-fi) for the pattern:
who/where/speech quirks/rules.

## Non-obvious facts — verified, do not re-derive

These cost digging through uv-tool sources; trust them unless upgrading:

1. **One mlx_lm.server serves all cached models.** The OpenAI `model` field per
   request picks the resident model; the server drains and loads on demand from
   the HF cache (`~/.cache/huggingface/hub`). `--model` only pins the preload.
   `/v1/models` lists every MLX-suitable cached repo. Cost: a swap reloads
   weights (seconds); fine for one-model-at-a-time sessions.
2. **Native tool calling is per-model and parsed server-side.** mlx-lm ≥0.32
   auto-detects a parser from the model's `chat_template.jinja`:
   `minicpm5` → `<function name="…"><param …>` XML; `gemma4` → `<|tool_call>call:…`.
   Requests use the standard OpenAI `tools` param and get parsed `tool_calls`
   back. A decoding state machine constrains the syntax live, which is why a 1B
   model emits well-formed calls. The harness needs zero parsing of its own.
3. **Templates live in `chat_template.jinja`**, not the `chat_template` key in
   `tokenizer_config.json` (that key is empty for these MLX conversions —
   grepping it wrongly reports "no tool support").
4. **`chat_template_kwargs` is per-request** and reaches the tokenizer.
   `{"enable_thinking": true}` makes MiniCPM5 muse in its `<think>` block; the
   server splits that into a `reasoning` field on the message — the harness
   drops that field by default (`include_reasoning=False` everywhere; think of
   it as "thinking is not returned"), `lr-ask --show-thinking` traces it, and
   the SSE stream only ever yields `delta.content`. With thinking *disabled*,
   a small model narrates its intent into the visible answer instead ("I will
   call the current_time function…"), so **thinking stays on by default** in
   `run_tool_loop`; `lr-ask --no-think` trades cleanliness for latency.
   gemma-4 thinking is opt-in via the same kwarg; `lr-npc --think` turns it on.
5. **The server's default `max_tokens` is 512** — too small when a think block
   shares the budget. The harness sends 2048 (agent loop) / 1024 (NPC) instead.
6. **gemma-4 accepts a real system role** (template emits `<|turn>system` when
   the first message is system/developer) — persona cards go in `role: system`
   unchanged. MiniCPM5 likewise.
7. **Tool results** go back as `{"role":"tool","tool_call_id":id,"content":str}`;
   the chat templates wrap them for you (MiniCPM5 renders tool results inside
   a `<tool_response>` block under a user turn). Round-trip whatever the
   server returned in `tool_calls` verbatim.
8. **opendecider wire answers**: `noul` → `{"noul": p_yes, …}`; `choice` → `{"choice": label}`; `score` has two variants — the torch path returns `{"score": level_int, "expected": float, "legend": …}` while the mlx-small path returns `{"score": expected_float, "level": level_int, "legend": …}` (use `score_level()` / `score_expected()` in `decider.py`, which handle both). Every answer has `probabilities` and `confidence` — act on confident answers, escalate the rest. Server also has `/health`, `/ready`, `/metrics`, `/v1/systemone/batch`, and `opendecider mcp` (stdio MCP server with decide/choose/yes_no/score/guard tools).
9. **`opendecider serve` defaults to host 0.0.0.0** — `run.sh` pins `--host 127.0.0.1`.
10. **Server sources are greppable** at `~/.local/share/uv/tools/{mlx-lm,opendecider}/lib/python3.12/site-packages/{mlx_lm,opendecider}/` — use them as the wire-protocol reference.

## Gotchas

- **opendecider tool venv must carry the `mlx` extra** for `opendecider-small-mlx-8bit`
  (`uv tool install "opendecider[mlx,serve]"`). Symptom if missing: `ImportError:
  this model needs mlx_lm`. The `-nano` model needs no mlx (pure torch).
- **Keep tool schemas flat strings.** A 1B model writes values reliably when
  params are plain strings; anything structured (option lists) is parsed in
  `tools.py`, not asked from the model.
- **Don't start two LLM servers on :8080** (old README snippets imply per-model
  servers; the single multi-model server replaces that).
- `lr-ask --model` / `lr-npc --model` are `choices=`-restricted to the two known
  ids in `config.py`; widen `MODELS` there to serve other cached models.
- Small models sometimes answer "from memory" instead of calling the tool; the
  system prompt in `ask.py` nudges against it, and low temperature helps.
- **Prompt fragility is real at 1B.** Abstract/preachy system prompts ("you
  never judge on your own…") made MiniCPM5 *worse* — refusals and invented
  parameters. What works: categorical pattern-based rules plus a scripted
  example exchange per judgment tool (`FEWSHOT` in `ask.py`). Small models
  imitate turns, not prose. If a tool stops being called, add/repair its
  exemplar first.
- **Exemplars are medicine, not vitamins.** Message-form exemplars exist only
  for the judgment tools (routing fails from descriptions alone). Verified
  regressions when adding fact-tool demos: a weather exchange in history
  makes live weather questions loop; example arguments in the system prompt
  destabilize judgment questions. Fact usage lives in the tool descriptions.
- **Post-tool knife-edge (prompt-cache numerics).** With a warm prompt cache,
  identical prompts can flip between answering and repeat-calling forever:
  KV-cache reuse changes prefill floating-point paths, and greedy decoding at
  1B has near-tie logits (verified 2026-12-01: same prompt, one call on a
  cold server, hard loop warm, clean again after `./run.sh restart`).
  `run_tool_loop` carries a repeat-guard (cached result + answer-now nudge,
  prevents redundant executions), and `lr-ask` exits with the remedy on a
  stuck turn. If the agent loop degrades into repeat-calls: restart the MLX
  server, don't touch the prompts.
- **Judgment-tool routing is fuzzy on purpose.** "is it risky…" sometimes lands
  on `rate` (levels) instead of `yes_no` — both go to opendecider and both
  answer with calibrated probabilities, so the drift is acceptable.

## Delivery process

Every change is delivered through this gate, no exceptions:

1. **`./lint.sh` exits green** — ruff check, ruff format --check, pyright
   (configs in `pyproject.toml` under `[tool.ruff]`/`[tool.pyright]`).
   It is armed as the pre-commit hook: `./lint.sh --install-hook` set this
   repo's `core.hooksPath` to the tracked `.githooks/`, so a commit that
   skips it must be a deliberate `--no-verify`. Fresh clones re-run the same
   command once.
2. **Behavior touched → live smoke checks** (see "Validation status"): any
   change to prompts, tool schemas, wire handling, or REPL flow re-runs the
   relevant commands before delivery.
3. **Docs synced**: README (user-facing) and this file (topology, wire
   shapes, validation status).

Caveat carried from (1): tool descriptions and `FEWSHOT` are *prompts* the
1B model depends on; ruff format may reflow code but never changes string
contents — when touching `tools.py`/`ask.py`, diff the rendered
`openai_tools()`/`FEWSHOT` JSON before and after to prove the prompts are
untouched.

## Validation status

After any change, the cheap smoke checks:

```sh
./run.sh start                                # both probes green
uv run lr-decide                              # noul+choice+score answer
uv run lr-ask "what time is it in Lisbon?"     # tool call round-trip
uv run lr-ask "how is the weather in Lisbon today?"
uv run lr-ask "which team should handle this ticket: 'I was charged twice this month' — billing, tech support, or sales?"
uv run lr-decide --json | head                # raw wire shape intact
```

- `lr-decide`, `lr-ask` (all five tools: current_time, weather, yes_no,
  choose, rate): **validated live 2026-12-01** — MiniCPM5 + opendecider-small,
  with thinking on and reasoning dropped. The choose call even produced
  well-formed "label: description" option lists from a bare natural-language
  question, and risky-command questions extract just the command as `state`.
- **`lr-npc` (gemma-4): validated live 2026-12-01**, after fixing the REPL bug
  (replies streamed into a string the caller never printed). Multi-turn
  streaming works, persona holds — tide numbers and trade-names, the card's
  storm-deflection rule with strangers, in-character follow-ups — and no
  `<think>`/reasoning text leaks into replies.

## Conventions

- Python ≥3.11; deps: `httpx` only. stdlib-first (zoneinfo, json, argparse).
  No YAML, no SDK frameworks — this is a harness, not a platform.
- Quality gate: `./lint.sh` (see "Delivery process"); configs in
  `pyproject.toml` under `[tool.ruff]`/`[tool.pyright]`.
- `run.sh` stays simple POSIX-ish bash with start/stop/status.
- Diagrams: mermaid in fenced ```mermaid``` blocks (GitHub renders them);
  no ASCII-art diagrams.
- Wire changes: update the docstrings in `llm.py`/`decider.py` (they document
  the protocol shapes) and the table above if topology changes.
