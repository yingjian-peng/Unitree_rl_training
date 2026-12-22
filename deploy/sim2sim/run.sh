#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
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
    *) echo "Usage: $0 {check|rollout|sim|ctrl}" >&2; exit 2 ;;
esac
