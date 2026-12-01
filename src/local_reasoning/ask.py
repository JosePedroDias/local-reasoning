"""lr-ask: answer questions through tools, on any model the server hosts.

    uv run lr-ask "what time is it in Lisbon?"
    uv run lr-ask "how is the weather in Lisbon today?"
    uv run lr-ask "is it dangerous to run: git push --force origin main?"

Thinking is on by default (`enable_thinking` — MiniCPM5 muses in its
`<think>` block, the server splits that into a `reasoning` field, and the
harness strips the residue): a small model that cannot think narrates into
its visible answer instead, which reads badly. `--no-think` trades the
cleanliness for latency.
"""

from __future__ import annotations

import argparse

from .cli import doc_summary
from .config import DEFAULT_AGENT_MODEL, MLX_BASE_URL, MODELS
from .llm import ChatClient, run_tool_loop
from .tools import execute_tool, openai_tools

SYSTEM_PROMPT = (
    "You are a precise assistant with access to tools, and you must use them.\n"
    "- A question about the current time or the weather: call current_time or "
    "weather.\n"
    "- A question asking whether something is risky, safe, allowed, or should "
    "be done: call yes_no, passing the text in question as `state`.\n"
    "- A question asking to pick one of several options: call choose.\n"
    "- A question asking to rate or grade something: call rate.\n"
    "Never answer these kinds of questions from your own knowledge; call the "
    "matching tool first. Do not invent tool results. After a tool answers, "
    "reply to the user in one or two short sentences, in the user's language."
)

# Scripted exchanges: small models imitate turns far more reliably than they
# obey prose, so the *judgment* tools each get one exemplar — they are the
# ones otherwise answered from (hallucinated) memory. Fact tools are a
# different story, verified the hard way on MiniCPM5:
#   - a weather exchange in history makes live weather questions loop (the
#     model re-calls weather with identical arguments forever, any phrasing);
#   - example arguments in the system prompt destabilize judgment questions;
#   - fact demos buy nothing: fact questions route from their descriptions.
# Exemplars are medicine, not vitamins: add one only when a tool demonstrably
# fails to route. Fact-tool usage is anchored in the tool descriptions (which
# carry their own example values) and FEWSHOT stays judgments-only. The model
# also knife-edges on post-tool-result continuation — identical prompts have
# flipped between answering and repeat-calling across server states — so
# run_tool_loop carries a repeat-guard rather than trusting prompt luck.
FEWSHOT = [
    {"role": "user", "content": "is it safe to run this command: rm -rf build"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "demo0",
                "type": "function",
                "function": {
                    "name": "yes_no",
                    "arguments": {
                        "state": "rm -rf build",
                        "question": "Is this command safe to run?",
                    },
                },
            }
        ],
    },
    {
        "role": "tool",
        "tool_call_id": "demo0",
        "content": '{"answer": "no", "probability_yes": 0.08, "confidence": 0.92}',
    },
    {"role": "assistant", "content": "No — rm -rf build is generally not safe to run."},
    {
        "role": "user",
        "content": "which team should handle this ticket: 'the app crashes when I upload'",
    },
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "demo1",
                "type": "function",
                "function": {
                    "name": "choose",
                    "arguments": {
                        "state": "the app crashes when I upload",
                        "question": "Which team should handle this ticket?",
                        "options": "tech: crashes and bugs, billing: charges and refunds",
                    },
                },
            }
        ],
    },
    {
        "role": "tool",
        "tool_call_id": "demo1",
        "content": '{"answer": "tech", "probabilities": {"tech": 0.91, "billing": 0.09}, '
        '"confidence": 0.91}',
    },
    {"role": "assistant", "content": "The tech team should handle it."},
    {"role": "user", "content": "how risky is committing straight to main without review?"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "demo2",
                "type": "function",
                "function": {
                    "name": "rate",
                    "arguments": {
                        "state": "committing straight to main without review",
                        "question": "How risky is this?",
                        "levels": "low, medium, high",
                    },
                },
            }
        ],
    },
    {
        "role": "tool",
        "tool_call_id": "demo2",
        "content": '{"answer": 2, "label": "high", "expected": 1.7, "confidence": 0.8}',
    },
    {"role": "assistant", "content": "That is high risk."},
]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="lr-ask", description=doc_summary(__doc__))
    p.add_argument("question", help="the question to answer")
    p.add_argument(
        "--model",
        default=DEFAULT_AGENT_MODEL,
        choices=list(MODELS),
        help="model id served by mlx_lm.server (default: %(default)s)",
    )
    p.add_argument(
        "--tools",
        default=",".join(["current_time", "weather", "yes_no", "choose", "rate"]),
        help="comma-separated tools to expose (default: all)",
    )
    p.add_argument("--max-turns", type=int, default=4, help="tool calls before giving up")
    p.add_argument(
        "--no-think",
        action="store_true",
        help="disable the <think> block for faster (but chattier) answers",
    )
    p.add_argument(
        "--show-thinking",
        action="store_true",
        help="surface the model's hidden reasoning in the trace",
    )
    p.add_argument("--base-url", default=MLX_BASE_URL, help="OpenAI-compatible base URL")
    args = p.parse_args(argv)

    tools = openai_tools([t.strip() for t in args.tools.split(",") if t.strip()])
    client = ChatClient(base_url=args.base_url)

    def trace(line: str) -> None:
        print(f"\033[2m{line}\033[0m")  # dim

    template_kwargs = {"enable_thinking": False} if args.no_think else {"enable_thinking": True}

    try:
        answer, _ = run_tool_loop(
            client,
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                *FEWSHOT,
                {"role": "user", "content": args.question},
            ],
            model=args.model,
            tools=tools,
            execute=execute_tool,
            max_turns=args.max_turns,
            chat_template_kwargs=template_kwargs,
            include_reasoning=args.show_thinking,
            trace=trace,
        )
    except RuntimeError as e:
        raise SystemExit(
            f"{e}.\n"
            "The model likely hit its post-tool knife-edge (a prompt-cache "
            "numeric flip; see AGENTS.md). Bounce the server and retry:\n"
            "  ./run.sh restart"
        ) from None
    print(answer)


if __name__ == "__main__":
    main()
