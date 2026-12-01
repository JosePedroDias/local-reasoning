#!/usr/bin/env bash
# Delivery gate for local-reasoning: ruff check + ruff format --check + pyright.
#
#   ./lint.sh                 run the gate (what the pre-commit hook runs)
#   ./lint.sh --install-hook  wire the gate as this repo's pre-commit hook
#                             (repo-local core.hooksPath=.githooks; re-run the
#                             same command on a fresh clone)
#
# Commits can override the hook with --no-verify in a pinch.
set -uo pipefail
cd "$(dirname "$0")"

OUT="$(mktemp)"
fail=0

step() { # step <label> <command...>
  printf '· %-22s' "$1"
  shift
  if "$@" >"$OUT" 2>&1; then
    echo "ok"
  else
    echo "FAILED"
    cat "$OUT"
    fail=1
  fi
}

gate() {
  step "ruff check" uv run ruff check src/
  step "ruff format --check" uv run ruff format --check src/
  step "pyright" uv run pyright
  if [[ "$fail" -eq 0 ]]; then
    echo "· gate: clean"
  else
    echo "· gate: FAILED (fix above, or commit with --no-verify in a pinch)" >&2
  fi
  exit "$fail"
}

install_hook() {
  mkdir -p .githooks
  cat > .githooks/pre-commit <<'HOOK'
#!/usr/bin/env bash
# Installed by ./lint.sh --install-hook — the delivery gate before a commit.
set -euo pipefail
root="$(git rev-parse --show-toplevel)"
"$root/lint.sh"
HOOK
  chmod +x .githooks/pre-commit
  git config core.hooksPath .githooks
  echo "· pre-commit hook installed (repo-local core.hooksPath=.githooks)"
}

case "${1:-}" in
  --install-hook) install_hook ;;
  *) gate ;;
esac

