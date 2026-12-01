"""Typed client for opendecider's `/v1/systemone` protocol.

A request is `{"state": ..., "questions": {name: question}}`; the response is
`{"model", "answers": {name: answer}, "usage"}`. Every answer carries a
probability for each option plus the calibrated `confidence` of the top one,
so callers can act on confident answers and escalate the rest.

Question builders return plain dicts in the exact shape opendecider validates
(`opendecider.questions` is the reference):

    noul(instructions)                          -> yes/no
    noul(instructions, {"true": ..., "false": ...})
    choice(instructions, {"billing": "Charges", "tech": "Bugs"})
    choice(instructions, ["billing", "tech"])   -> descriptions optional
    score(instructions, ["low", "medium", "high"])   (lowest first)

Answer shapes (`noul` / `choice` are uniform; `score` has two wire
variants, both handled by `score_level()` / `score_expected()`):

    noul:   {"noul": p_yes, "probabilities": {"true": p, "false": 1-p}, "confidence"}
    choice: {"choice": label, "probabilities": {label: p}, "confidence"}
    score (torch path):  {"score": level_int, "expected": float, "legend": ...}
    score (mlx-small):   {"score": expected_float, "level": level_int, "legend": ...}
"""

from __future__ import annotations

from typing import Any

import httpx

from .config import DECIDER_BASE_URL


def noul(instructions: str, criteria: dict | None = None) -> dict:
    """A yes/no question; `criteria` optionally describes what true/false mean."""
    q: dict[str, Any] = {"type": "noul", "instructions": instructions}
    if criteria:
        q["criteria"] = dict(criteria)
    return q


def choice(instructions: str, criteria: dict | list) -> dict:
    """Pick one among named options: `{"label": "description"}` or a plain list."""
    crit = {c: None for c in criteria} if isinstance(criteria, list) else dict(criteria)
    return {"type": "choice", "instructions": instructions, "criteria": crit}


def score(instructions: str, criteria: list) -> dict:
    """Rate on an ordered scale; `criteria` lists the levels, lowest first."""
    return {"type": "score", "instructions": instructions, "criteria": list(criteria)}


def _validate(question: dict, name: str) -> dict:
    kind = question.get("type")
    if kind == "noul":
        return noul(question["instructions"], question.get("criteria"))
    if kind == "choice":
        return choice(question["instructions"], question["criteria"])
    if kind == "score":
        return score(question["instructions"], question["criteria"])
    raise ValueError(f"question {name!r}: unknown type {kind!r}")


class Decider:
    """Answers typed questions about a state through `opendecider serve`."""

    def __init__(self, base_url: str = DECIDER_BASE_URL, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(timeout=timeout)

    def ready(self) -> bool:
        """True when the server answers GET /ready."""
        try:
            return self.client.get(f"{self.base_url}/ready").status_code == 200
        except httpx.HTTPError:
            return False

    def decide(self, state: str, questions: dict[str, dict]) -> dict:
        """Ask any number of typed questions about one state.

        Returns the full response: `{"model", "answers": {name: answer}, "usage"}`.
        """
        body = {
            "state": state,
            "questions": {k: _validate(q, k) for k, q in questions.items()},
        }
        r = self.client.post(f"{self.base_url}/v1/systemone", json=body)
        r.raise_for_status()
        return r.json()

    def answer(self, state: str, question: dict, name: str = "answer") -> dict:
        """One question, one typed answer dict."""
        return self.decide(state, {name: question})["answers"][name]

    # Single-question shortcuts -------------------------------------------

    def yes_no(self, state: str, instructions: str, criteria: dict | None = None) -> dict:
        return self.answer(state, noul(instructions, criteria))

    def choose(self, state: str, instructions: str, criteria: dict | list) -> dict:
        return self.answer(state, choice(instructions, criteria))

    def rate(self, state: str, instructions: str, criteria: list) -> dict:
        return self.answer(state, score(instructions, criteria))

    def __repr__(self) -> str:  # pragma: no cover
        return f"Decider({self.base_url!r})"


def score_level(answer: dict) -> int:
    """Discrete top level of a score answer, robust to both wire shapes."""
    level = answer.get("level", answer["score"])
    return int(round(float(level)))


def score_expected(answer: dict) -> float | None:
    """Expected value of a score answer, when the wire carries it."""
    if "expected" in answer:
        return float(answer["expected"])
    if "level" in answer:  # mlx-small shape: "score" is the expected value
        return float(answer["score"])
    return None


def render(answer: dict) -> str:
    """One-line human rendering of a typed answer, for CLIs and traces."""
    kind = answer["type"]
    if kind == "noul":
        top = "yes" if answer["noul"] >= 0.5 else "no"
        return f"{top} (p(yes)={answer['noul']:.2f}, confidence={answer['confidence']:.2f})"
    if kind == "choice":
        return f"{answer['choice']!r} (confidence={answer['confidence']:.2f})"
    level = score_level(answer)
    label = answer["legend"][str(level)]
    expected = score_expected(answer)
    return (
        f"{level} = {label!r}"
        f" (expected={expected:.2f}, confidence={answer['confidence']:.2f})"
        if expected is not None else
        f"{level} = {label!r} (confidence={answer['confidence']:.2f})"
    )
