#!/usr/bin/env bash
# End-to-end GraspGenX validation for the five irregular props.
#
# Each run asks SAM 3 for the prompt, generates 400 GraspGenX candidates and
# tries up to 12 of them through the full grasp-and-place sequence, then checks
# whether the body ended inside the basket.
#
# Usage: scripts/validate_graspgenx_objects.sh [object ...]
set -u

cd "$(dirname "$0")/.." || exit 1
PYTHON=${PYTHON:-/home/conor/miniconda3/envs/mujoco_sam3/bin/python}
OUT_ROOT=${OUT_ROOT:-outputs/graspgenx_e2e}

# Narrow bodies need a denser depth image to clear GraspGenX's 100-point floor.
declare -A PROMPT=(
  [object_a]="red object" [object_b]="green object on the right"
  [object_c]="yellow object" [object_d]="purple object" [object_e]="teal object")
declare -A SIZE=(
  [object_a]="640 480" [object_b]="960 720" [object_c]="960 720"
  [object_d]="640 480" [object_e]="960 720")

objects=("$@")
[ ${#objects[@]} -eq 0 ] && objects=(object_a object_b object_c object_d object_e)

failures=0
for object in "${objects[@]}"; do
  read -r width height <<< "${SIZE[$object]}"
  log="/tmp/${object}_e2e.log"
  MUJOCO_GL=egl PYTHONPATH=src "$PYTHON" -m panda_pick_place \
    --backend sam --prompt "${PROMPT[$object]}" --basket-prompt "orange container" \
    --grasp-backend graspgenx --object "$object" \
    --grasp-num-grasps 400 --grasp-topk 400 --grasp-attempts 12 \
    --width "$width" --height "$height" \
    --output "$OUT_ROOT/$object" > "$log" 2>&1
  status=$?
  if [ $status -eq 0 ]; then
    echo "$object: SUCCESS"
  else
    echo "$object: FAILED (exit $status) -- see $log"
    failures=$((failures + 1))
  fi
done
echo "failed runs: $failures/${#objects[@]}"
exit $((failures > 0))