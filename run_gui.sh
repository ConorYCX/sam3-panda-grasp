#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ -z "${PANDA_PYTHON:-}" ]]; then
  if [[ -n "${CONDA_PREFIX:-}" ]]; then
    PANDA_PYTHON="$CONDA_PREFIX/bin/python"
  else
    PANDA_PYTHON="$(command -v python || command -v python3)"
  fi
fi
printf 'GUI Python: %s\n' "$PANDA_PYTHON"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
exec "$PANDA_PYTHON" run.py --viewer --realtime --keep-open "$@"
