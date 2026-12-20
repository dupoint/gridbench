#!/usr/bin/env bash
# cloudbench.sh - run one cloud model through the full Reasoning Index suite (frontier, T5, T6) via OpenRouter.
#
#   ./cloudbench.sh <provider/model> [smoke]
#
#   ./cloudbench.sh google/gemini-3.8-flash smoke    # one easy puzzle first: checks the key, the model name
#                                                    # and that the model accepts the settings, for a few cents
#   ./cloudbench.sh google/gemini-3.8-flash          # all 16 puzzles, then the Reasoning Index
#
# The key comes from $OPENROUTER_KEY, or from ~/.openrouter_key (one line, chmod 600).
# Settings, all optional:
#   MAXTOK=128000   output token limit per puzzle (default 196608; lower it if a model refuses that)
#   PAR=2           puzzles in flight at once (default 4; OpenRouter reserves credit for every request
#                   in flight, so lower it if you see "in_flight_budget" errors)
#   EFFORT=high     reasoning effort sent to the model (default xhigh)
set -u
M="${1:?usage: $0 <provider/model> [smoke]}"
MODE="${2:-full}"
NAME="${M//\//-}"
MAXTOK="${MAXTOK:-196608}"
PAR="${PAR:-4}"
EFFORT="${EFFORT:-xhigh}"
cd "$(dirname "$0")" || exit 1

if [ -z "${OPENROUTER_KEY:-}" ] && [ -f ~/.openrouter_key ]; then
  OPENROUTER_KEY="$(tr -d '[:space:]' < ~/.openrouter_key)"
fi
[ -n "${OPENROUTER_KEY:-}" ] || { echo "no key: set OPENROUTER_KEY or put it in ~/.openrouter_key"; exit 1; }
export OPENROUTER_KEY

LOG="cloudbench-$NAME.log"
run() {   # run <puzzle file> [extra gridbench run options]
  local S="$1"; shift
  python3 gridbench.py --puzzles "$S" run --name "$NAME" \
    --base-url https://openrouter.ai/api/v1 --model "$M" --api-key-env OPENROUTER_KEY \
    --max-tokens "$MAXTOK" --extra "{\"reasoning\":{\"effort\":\"$EFFORT\"}}" \
    --timeout 3600 --retries 2 "$@" 2>&1 | tee -a "$LOG"
}

echo "=== $(date '+%F %T') $M ($MODE), max tokens $MAXTOK, effort $EFFORT" | tee -a "$LOG"
if [ "$MODE" = smoke ]; then
  run frontier.json --only T1-1
  echo "smoke test done: 36/36 above means the full run is ready ($0 $M)"
  exit 0
fi
for S in frontier.json frontier5.json frontier6.json; do
  run "$S" --parallel "$PAR"
done
python3 gridbench.py index 2>&1 | tee -a "$LOG"
