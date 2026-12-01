"""lr-npc: chat with a character served by a local model.

    uv run lr-npc characters/mira_the_harborkeeper.md
    uv run lr-npc characters/mira.md --think --temperature 1.0

A character card is plain markdown and it *is* the system prompt — write it
like a brief for an actor: who they are, where they are, how they speak, what
they know, what they refuse to talk about. The REPL streams replies, keeps a
bounded window of the conversation so long sessions neither drift nor blow up
the context, and re-injects the card on every turn.

gemma-4's template emits a proper system turn for a leading system message,
which is where the card lands; thinking stays off unless --think is passed.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterator
from pathlib import Path

from .cli import doc_summary
from .config import DEFAULT_NPC_MODEL, MLX_BASE_URL, MODELS
from .llm import ChatClient

HEADING = re.compile(r"^#\s+(.+)$", re.MULTILINE)


def load_character(path: str | Path) -> tuple[str, str]:
    """A character card: (name, system prompt). The name is the first heading."""
    card = Path(path).read_text(encoding="utf-8").strip()
    match = HEADING.search(card)
    name = match.group(1).strip() if match else Path(path).stem.replace("_", " ")
    return name, card


class NPC:
    """One character, one conversation, streamed."""

    def __init__(
        self,
        client: ChatClient,
        card: str,
        *,
        model: str,
        temperature: float = 0.8,
        history_turns: int = 12,
        think: bool = False,
    ):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.history_turns = history_turns
        self.template_kwargs = {"enable_thinking": True} if think else None
        self.messages: list[dict] = [{"role": "system", "content": card}]

    def _windowed(self) -> list[dict]:
        """System card first, then the most recent turns."""
        return [self.messages[0]] + self.messages[-self.history_turns :]

    def _stream(self, messages: list[dict], sink: list[str]):
        """Yield deltas while capturing them in `sink` (full reply = ''.join)."""
        for delta in self.client.chat_stream(
            messages,
            model=self.model,
            temperature=self.temperature,
            max_tokens=1024,  # server default (512) is tight when --think is on
            chat_template_kwargs=self.template_kwargs,
        ):
            sink.append(delta)
            yield delta

    def opening_line(self):
        """Stream the character's first greeting; the prompting exchange is
        kept out of the transcript, only the greeting enters history."""
        sink: list[str] = []
        probe = self.messages + [
            {
                "role": "user",
                "content": "(The player just walked up to you. Greet them in one short "
                "sentence, in character. Do not use an action description.)",
            }
        ]
        yield from self._stream(probe, sink)
        self.messages.append({"role": "assistant", "content": "".join(sink).strip()})

    def reply(self, user_text: str):
        """Stream one reply; user turn and full reply both enter history."""
        self.messages.append({"role": "user", "content": user_text})
        sink: list[str] = []
        yield from self._stream(self._windowed(), sink)
        self.messages.append({"role": "assistant", "content": "".join(sink).strip()})


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="lr-npc", description=doc_summary(__doc__))
    p.add_argument(
        "card",
        nargs="?",
        default="characters/mira_the_harborkeeper.md",
        help="path to a markdown character card",
    )
    p.add_argument(
        "--model",
        default=DEFAULT_NPC_MODEL,
        choices=list(MODELS),
        help="model id served by mlx_lm.server (default: %(default)s)",
    )
    p.add_argument("--temperature", type=float, default=0.8, help="sampling temperature")
    p.add_argument(
        "--history-turns", type=int, default=12, help="how many recent messages to keep per request"
    )
    p.add_argument("--think", action="store_true", help="enable thinking before each reply")
    p.add_argument("--base-url", default=MLX_BASE_URL, help="OpenAI-compatible base URL")
    args = p.parse_args(argv)

    name, card = load_character(args.card)
    handle = name.split(",")[0].split()[0].lower()  # "Mira, the Harborkeeper" -> "mira"
    npc = NPC(
        ChatClient(base_url=args.base_url),
        card,
        model=args.model,
        temperature=args.temperature,
        history_turns=args.history_turns,
        think=args.think,
    )

    def stream(prefix: str, gen: Iterator[str]) -> None:
        print(prefix, end="", flush=True)
        printed = False
        for delta in gen:
            print(delta, end="", flush=True)
            printed = True
        if not printed:
            print("(no reply)", end="")
        print("\n")

    print(f"\033[1m{name}\033[0m — {args.model}  (Ctrl-D to leave)")
    stream("", npc.opening_line())

    try:
        while True:
            try:
                user = input("you: ")
            except EOFError:
                print()
                break
            if not user.strip():
                continue
            if user.strip().lower() in {"quit", "exit"}:
                break
            stream(f"{handle}: ", npc.reply(user))
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
