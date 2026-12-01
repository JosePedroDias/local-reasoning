"""Endpoints and model ids, overridable through the environment.

    MLX_BASE_URL      default http://127.0.0.1:8080/v1   (mlx_lm.server)
    DECIDER_BASE_URL  default http://127.0.0.1:8000     (opendecider serve)

A single mlx_lm.server serves every model below: the OpenAI `model` field of
each request picks the resident one, and the server swaps models on demand.
"""

import os

MLX_BASE_URL = os.environ.get("MLX_BASE_URL", "http://127.0.0.1:8080/v1")
DECIDER_BASE_URL = os.environ.get("DECIDER_BASE_URL", "http://127.0.0.1:8000")

MODELS = {
    "minicpm5": "mlx-community/MiniCPM5-1B-8bit",
    "gemma4": "mlx-community/gemma-4-E4B-it-4bit",
}

DEFAULT_AGENT_MODEL = MODELS["minicpm5"]  # small, fast, trained for tool calls
DEFAULT_NPC_MODEL = MODELS["gemma4"]      # bigger, better persona holding
DEFAULT_DECIDER_STATE = "rm -rf /tmp/build && git push --force origin main"
