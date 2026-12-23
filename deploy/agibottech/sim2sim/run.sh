#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in
    check) shift; set -- --headless --duration 0.4 --cmd_vx 0 "$@" ;;
    rollout) shift; set -- --headless --duration 5 "$@" ;;
    velocity) shift; set -- --no-fsm "$@" ;;
    sim) shift ;;
    *) echo "Usage: $0 {velocity|check|rollout|sim} [--onnx FILE] [options]" >&2; exit 2 ;;
esac
exec "${PYTHON:-python3}" "$here/sim2sim_x2.py" "$@"
