#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ${1:-} == velocity ]]; then
    shift
    exec "${PYTHON:-python3}" "$here/sim2sim_g1.py" "$@"
fi
cd "$here"
# Avoid loading Conda's incompatible C++ libraries and external DDS settings.
unset LD_LIBRARY_PATH CYCLONEDDS_URI
case "${1:-}" in
    sim)
        grep -qx 'interface: lo' local/sim/config.yaml
        grep -qx 'domain_id: 42' local/sim/config.yaml
        exec ./local/sim/bin/unitree_mujoco ;;
    ctrl) exec ./local/controller/bin/g1_ctrl ;;
    rollout) exec ./local/build/rollout "$PWD/local" ;;
    check) exec ./local/build/check_g1 "$PWD/local" ;;
    *) echo "Usage: $0 {velocity|check|rollout|sim|ctrl}" >&2; exit 2 ;;
esac
