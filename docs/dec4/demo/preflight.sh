#!/usr/bin/env bash
# Dec 4 demo: check the presenting laptop (RUNBOOK "Before"). One line per check; exits 1 if a required check fails.
#   bash docs/dec4/demo/preflight.sh          # quick checks (a few seconds)
#   bash docs/dec4/demo/preflight.sh --run    # also run the live episode once (about 25 s) and print its verdicts
set -u
cd "$(dirname "$0")/../../.."
fail=0
check() {   # check "<what>" <command...>: required
  local what=$1; shift
  if "$@" >/dev/null 2>&1; then echo "  ok    $what"; else echo "  FAIL  $what"; fail=1; fi
}
note() {    # note "<what>" <command...>: optional (only the --live variants and the live run need it)
  local what=$1; shift
  if "$@" >/dev/null 2>&1; then echo "  ok    $what"; else echo "  --    $what (optional)"; fi
}
REHEARSAL=docs/dec4/demo/live_rehearsal.jsonl
MODELS=${TESTBED_MODELS:-$HOME/models/gguf/cmpe295}

echo "offline shots (fallback for everything):"
check "python3 with PyYAML" python3 -c "import yaml"
check "demo.py all: shots 2-9b print without errors" python3 docs/dec4/demo/demo.py all
check "replay of the rehearsal run (shot 4 fallback)" python3 docs/dec4/demo/live_episode.py --replay "$REHEARSAL"
check "frames (shots 1 and 10)" test -f docs/dec4/demo/frames/shot01_title.png -a -f docs/dec4/demo/frames/shot10_closing.png
check "damage map figure (shot 7)" test -f docs/figs/damage_map_v1.png
check "codebook (shot 6)" test -f docs/codebook_v0.md

echo "live run (shot 4):"
check ".venv with Python 3.12, bfcl-eval and the testbed (scripts/setup_env.sh)" .venv/bin/python -c "import bfcl_eval, testbed"
check "llama-server on PATH (or LLAMA_DEMO_BIN)" command -v "${LLAMA_DEMO_BIN:-llama-server}"
for f in Qwen3-0.6B-BF16.gguf Qwen3-0.6B-Q4_0-pure.gguf; do
  check "model file $f and its .sha256 in \$TESTBED_MODELS or ~/models/gguf/cmpe295" test -f "$MODELS/$f" -a -f "$MODELS/$f.sha256"
done
want=$(python3 -c "import json; print(json.loads(open('$REHEARSAL').readline())['llama_build'])" 2>/dev/null)
have=$("${LLAMA_DEMO_BIN:-llama-server}" --version 2>&1 | sed -n 's/^version: //p')
if [ -n "$have" ] && [ "$have" = "$want" ]; then
  echo "  ok    llama.cpp build is the rehearsal's ($want): same steps as the rehearsal expected"
else
  echo "  --    llama.cpp build '$have' is not the rehearsal's ('$want'): the live steps may differ; run --run"
fi

echo "cluster (only for the --live variants of shots 3-6):"
note "ssh hpc (VPN on)" ssh -o ConnectTimeout=10 -o BatchMode=yes hpc true

if [ "${1:-}" = "--run" ]; then
  echo "live episode, once:"
  .venv/bin/python docs/dec4/demo/live_episode.py > /tmp/demo_live_check.txt 2>&1 || fail=1
  grep -E "bfcl checker|verdicts" /tmp/demo_live_check.txt | sed 's/^/  /'
fi
[ $fail = 0 ] && echo "ready" || echo "NOT READY: fix the FAIL lines (RUNBOOK 'Before')"
exit $fail
