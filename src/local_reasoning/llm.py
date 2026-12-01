"""Minimal OpenAI-compatible chat client for mlx_lm.server.

Only what the demos need: non-streaming chat with tools, SSE streaming, and
the tool loop that drives an agent turn by turn. The same wire protocol works
against any OpenAI-compatible server, so the harness is not tied to MLX.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Generator
from typing import Any

import httpx

from .config import MLX_BASE_URL

_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_THINK_OPEN = re.compile(r"<think>.*$", re.DOTALL)  # unterminated tail


def strip_reasoning(text: str) -> str:
    """Drop `<think>...</think>` blocks some models emit before their answer."""
    text = _THINK_BLOCK.sub("", text)
    return _THINK_OPEN.sub("", text).strip()


class ChatClient:
    """Chat completions against one OpenAI-compatible server.

    `model` is per-request: a single mlx_lm.server can host several models and
    swaps the resident one based on this field. `chat_template_kwargs` reaches
    the tokenizer's template (e.g. `{"enable_thinking": False}`).
    """

    def __init__(self, base_url: str = MLX_BASE_URL, timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(timeout=httpx.Timeout(timeout, connect=5.0))

    def models(self) -> list[str]:
        """Model ids the server can serve (from the local HF cache)."""
        r = self.client.get(f"{self.base_url}/models")
        r.raise_for_status()
        return [m["id"] for m in r.json()["data"]]

    def chat(
        self,
        messages: list[dict],
        *,
        model: str,
        tools: list[dict] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        chat_template_kwargs: dict | None = None,
        include_reasoning: bool = False,
    ) -> dict:
        """One non-streaming turn; returns the assistant message dict.

        The server reports generated thinking in a `reasoning` field; it is
        dropped from the returned message unless `include_reasoning` is set
        (most callers never want to see it, only the answer).
        """
        body: dict[str, Any] = {"model": model, "messages": messages, "stream": False}
        if tools:
            body["tools"] = tools
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if chat_template_kwargs:
            body["chat_template_kwargs"] = chat_template_kwargs
        r = self.client.post(f"{self.base_url}/chat/completions", json=body)
        r.raise_for_status()
        message = r.json()["choices"][0]["message"]
        if not include_reasoning:
            message.pop("reasoning", None)
        return message

    def chat_stream(
        self,
        messages: list[dict],
        *,
        model: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        chat_template_kwargs: dict | None = None,
    ) -> Generator[str, None, None]:
        """Stream one turn; yields text deltas as they arrive.

        Thinking is not surfaced: the server routes it to `delta.reasoning`,
        which this loop ignores, so the stream carries only the answer.
        """
        body: dict[str, Any] = {"model": model, "messages": messages, "stream": True}
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if chat_template_kwargs:
            body["chat_template_kwargs"] = chat_template_kwargs
        with self.client.stream("POST", f"{self.base_url}/chat/completions", json=body) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[len("data: ") :]
                if data.strip() == "[DONE]":
                    return
                delta = json.loads(data)["choices"][0].get("delta", {})
                if text := delta.get("content"):
                    yield text


def _echo_message(message: dict) -> dict:
    """Keep only the keys the templates understand when replaying history."""
    content = message.get("content") or ""
    out: dict[str, Any] = {"role": message.get("role", "assistant"), "content": content}
    if message.get("tool_calls"):
        out["tool_calls"] = message["tool_calls"]
    return out


_UNSET: Any = object()


def run_tool_loop(
    client: ChatClient,
    messages: list[dict],
    *,
    model: str,
    tools: list[dict],
    execute: Callable[[str, dict], str],
    max_turns: int = 4,
    temperature: float | None = None,
    max_tokens: int | None = 2048,
    chat_template_kwargs: Any = _UNSET,
    include_reasoning: bool = False,
    trace: Callable[[str], None] | None = None,
) -> tuple[str, list[dict]]:
    """Drive an agent turn until it answers without calling a tool.

    `execute(name, args)` runs a tool and returns its result as a string; any
    exception it raises is reported to the model as `"error: ..."` so it can
    recover instead of crashing the turn.

    Thinking is enabled by default: small models that cannot muse in their
    `<think>` block narrate into the visible answer instead, while the server
    splits genuine reasoning into a `reasoning` field. That field is dropped
    from the returned messages (and from history) unless `include_reasoning`
    is set, which also traces it. An explicit `chat_template_kwargs=None` is
    honored as-is. `max_tokens` defaults to 2048 because the server's own
    default (512) starves a turn whose thinking shares the budget.

    Repeat-guard: a tool call identical (name + arguments) to one already made
    this turn is not executed again — the cached result is returned with an
    instruction to answer, because small models on this knife-edge sometimes
    re-issue the same call forever instead of continuing. The guard prevents
    redundant executions; it cannot always recover a stuck turn — on this
    stack the remedy is bouncing the MLX server (a prompt-cache numeric flip,
    see AGENTS.md).

    Returns `(final_text, messages)` including every exchange of the turn.
    """
    history = list(messages)
    if chat_template_kwargs is _UNSET:
        chat_template_kwargs = {"enable_thinking": True}

    # Repeat-guard: small models sit on a knife-edge after a tool result and
    # can re-issue an identical call instead of answering. Re-feeding the same
    # result alone does not stop them, so a repeat gets the cached result plus
    # an explicit instruction to answer now.
    executed: dict[tuple[str, str], str] = {}

    for _ in range(max_turns):
        message = client.chat(
            history,
            model=model,
            tools=tools,
            temperature=temperature,
            chat_template_kwargs=chat_template_kwargs,
            include_reasoning=include_reasoning,
        )
        if trace and message.get("reasoning"):
            thinking = message["reasoning"]
            trace(
                f"· thinking: {thinking[:160]}…"
                if len(thinking) > 160
                else f"· thinking: {thinking}"
            )
        history.append(_echo_message(message))
        calls = message.get("tool_calls") or []
        if not calls:
            return strip_reasoning(message.get("content") or ""), history

        for call in calls:
            fn = call["function"]
            name = fn["name"]
            repeat = False
            try:
                args = fn.get("arguments")
                if isinstance(args, str):
                    args = json.loads(args) if args.strip() else {}
                key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
                if key in executed:
                    repeat = True
                    result = executed[key] + (
                        "\n(You already called this tool with these exact arguments. "
                        "Do not call it again. Use this result to answer the user now.)"
                    )
                else:
                    result = execute(name, args)
                    executed[key] = result
            except Exception as e:  # noqa: BLE001 - reported to the model
                result = f"error: {e}"
            if trace:
                marker = "↻" if repeat else "→"
                trace(f"{marker} {name}({json.dumps(args, ensure_ascii=False)})")
                preview = result if len(result) <= 160 else result[:157] + "..."
                trace(f"← {preview}")
            history.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", name),
                    "content": result,
                }
            )

    raise RuntimeError(f"no final answer after {max_turns} tool turns")
