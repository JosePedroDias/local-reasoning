#!/usr/bin/env bash
# start|stop|status for the local reasoning stack:
#   - one mlx_lm.server on :8080, preloaded with MiniCPM5 and able to serve
#     any other cached model on demand (gemma-4 included) via the request
#     "model" field;
#   - one opendecider server on :8000, answering typed questions.
set -euo pipefail

MLX_PORT=8080
DECIDER_PORT=8000
MLX_MODEL="${MLX_MODEL:-mlx-community/MiniCPM5-1B-8bit}"
DECIDER_MODEL="${DECIDER_MODEL:-manjunathshiva/opendecider-small-mlx-8bit}"
LOG_DIR="$(cd "$(dirname "$0")" && pwd)/logs"
PID_FILE="$LOG_DIR/pids"

up() { curl -sf -m 2 "$1" >/dev/null 2>&1; }

wait_for() { # wait_for url label
  for _ in $(seq 1 120); do
    up "$1" && return 0
    sleep 1
  done
  echo "gave up waiting for $2" >&2
  return 1
}

start() {
  mkdir -p "$LOG_DIR"
  if ! up "http://127.0.0.1:$MLX_PORT/v1/models"; then
    echo "· starting mlx_lm.server on :$MLX_PORT (model: $MLX_MODEL)"
    nohup mlx_lm.server --model "$MLX_MODEL" --port "$MLX_PORT" \
      > "$LOG_DIR/mlx.log" 2>&1 &
    echo $! >> "$PID_FILE"
  else
    echo "· mlx_lm.server already up on :$MLX_PORT"
  fi
  if ! up "http://127.0.0.1:$DECIDER_PORT/ready"; then
    echo "· starting opendecider on :$DECIDER_PORT (model: $DECIDER_MODEL)"
    nohup opendecider serve --model "$DECIDER_MODEL" \
      --host 127.0.0.1 --port "$DECIDER_PORT" \
      > "$LOG_DIR/decider.log" 2>&1 &
    echo $! >> "$PID_FILE"
  else
    echo "· opendecider already up on :$DECIDER_PORT"
  fi

  wait_for "http://127.0.0.1:$MLX_PORT/v1/models" "mlx_lm.server"
  wait_for "http://127.0.0.1:$DECIDER_PORT/ready" "opendecider"

  echo "· ready:"
  echo "    LLM        http://127.0.0.1:$MLX_PORT/v1"
  echo "    decider    http://127.0.0.1:$DECIDER_PORT/v1/systemone"
  echo "· models the LLM server can serve on demand:"
  curl -s "http://127.0.0.1:$MLX_PORT/v1/models" | python3 -c '
import json, sys
for m in json.load(sys.stdin)["data"]: print("    -", m["id"])'
  echo "· logs: $LOG_DIR  (stop with: run.sh stop)"
}

stop() {
  if [ -f "$PID_FILE" ]; then
    while read -r pid; do kill "$pid" 2>/dev/null || true; done < "$PID_FILE"
    rm -f "$PID_FILE"
    echo "· stopped"
  else
    echo "· nothing tracked in $PID_FILE"
  fi
}

status() {
  up "http://127.0.0.1:$MLX_PORT/v1/models" && echo "mlx_lm.server :$MLX_PORT  up" || echo "mlx_lm.server :$MLX_PORT  down"
  up "http://127.0.0.1:$DECIDER_PORT/ready" && echo "opendecider   :$DECIDER_PORT  up" || echo "opendecider   :$DECIDER_PORT  down"
}

case "${1:-start}" in
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  status) status ;;
  *) echo "usage: run.sh [start|stop|restart|status]" >&2; exit 2 ;;
esac
