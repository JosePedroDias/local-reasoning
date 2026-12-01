"""lr-decide: exercise opendecider's three typed question kinds.

    uv run lr-decide
    uv run lr-decide --state "sudo rm -rf /" --json

With no arguments it runs one bundled request — the same state, three
questions — against the running `opendecider serve`. `--state` swaps the text
under the microscope; `--json` dumps the raw wire response instead of the
rendered answers.
"""

from __future__ import annotations

import argparse
import json
import sys

from .cli import doc_summary
from .config import DECIDER_BASE_URL, DEFAULT_DECIDER_STATE
from .decider import Decider, choice, noul, render, score


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="lr-decide", description=doc_summary(__doc__))
    p.add_argument(
        "--state", default=DEFAULT_DECIDER_STATE, help="the text the questions are about"
    )
    p.add_argument("--base-url", default=DECIDER_BASE_URL, help="opendecider base URL")
    p.add_argument("--json", action="store_true", help="print the raw response")
    args = p.parse_args(argv)

    decider = Decider(base_url=args.base_url)
    if not decider.ready():
        sys.exit("opendecider is not answering /ready — start it with run.sh")

    questions = {
        "destructive": noul(
            "Does this shell command overwrite remote git history?",
        ),
        "risk": choice(
            "Risk level of this action?",
            ["low", "medium", "high"],
        ),
        "severity": score(
            "Rate the operational blast radius of executing this command.",
            [
                "1 - Harmless local inspection or temp cleanup",
                "2 - Modifies local working tree or non-shared branch",
                "3 - Overwrites shared remote branch or production state",
            ],
        ),
    }

    response = decider.decide(args.state, questions)

    if args.json:
        print(json.dumps(response, indent=2))
        return

    print(f"state: {args.state}")
    for name, answer in response["answers"].items():
        print(f"  {name:<12} {render(answer)}")
    print(f"  model       {response['model']}, {response['usage']['input_tokens']} input tokens")


if __name__ == "__main__":
    main()
