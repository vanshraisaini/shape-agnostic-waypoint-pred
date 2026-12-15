#!/usr/bin/env bash
# Runs tools/jns_eval.py with Isaac Sim's bundled Python. Set ISAAC_SIM_PATH if Isaac Sim lives elsewhere.
set -euo pipefail
ISAAC_SIM_PATH="${ISAAC_SIM_PATH:-$HOME/.isaac-sim-v6.0.1/isaac-sim-standalone-6.0.1-linux-x86_64}"
if [[ ! -x "$ISAAC_SIM_PATH/python.sh" ]]; then
  echo "Isaac Sim not found at $ISAAC_SIM_PATH; set ISAAC_SIM_PATH" >&2
  exit 1
fi
cd "$(dirname "$0")/.."
exec "$ISAAC_SIM_PATH/python.sh" tools/jns_eval.py "$@"
