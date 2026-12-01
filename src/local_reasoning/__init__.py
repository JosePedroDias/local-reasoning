"""local_reasoning: hook local LLMs and decision models programmatically.

Three entry points, three servers, one thin client each:

- lr-ask    MiniCPM5 (or any served model) answering through tools:
            current time, weather, and opendecider decisions.
- lr-npc    gemma-4 chatting as a character loaded from a markdown card.
- lr-decide opendecider's typed questions (noul / choice / score) over HTTP.
"""

from .decider import Decider, choice, noul, score
from .llm import ChatClient, run_tool_loop
from .tools import TOOL_REGISTRY, execute_tool, openai_tools

__version__ = "0.1.0"

__all__ = [
    "ChatClient",
    "Decider",
    "TOOL_REGISTRY",
    "choice",
    "execute_tool",
    "noul",
    "openai_tools",
    "run_tool_loop",
    "score",
    "__version__",
]
