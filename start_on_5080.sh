#!/usr/bin/env bash
set -euo pipefail
source /home/l/envs/mujoco_sam3/bin/activate
export PYTHONNOUSERSITE=1
unset PYTHONPATH
export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-/home/l/.Xauthority}"
cd /home/l/zts_mujoco
exec /home/l/envs/mujoco_sam3/bin/python -I run.py --backend sam \
  --checkpoint /home/l/robot-sam3 --prompt "blue cube" --basket-prompt "orange basket" --sam-threshold 0.2 \
  --viewer --realtime --keep-open --output outputs/gui_single "$@"
