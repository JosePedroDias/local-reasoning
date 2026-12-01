"""Shared plumbing for the lr-* command lines."""

from __future__ import annotations


def doc_summary(doc: str | None) -> str:
    """First line of a docstring, for argparse `description=` fields."""
    if not doc:
        return ""
    return doc.strip().splitlines()[0].strip()
