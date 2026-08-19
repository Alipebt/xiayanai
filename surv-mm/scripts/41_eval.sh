#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"

cd "${PROJECT_DIR}"

if [ $# -ge 1 ]; then
  CKPT_PATH="$1"
  if [[ "$CKPT_PATH" == ckpt=* ]]; then
    CKPT_PATH="${CKPT_PATH#ckpt=}"
  fi
  python -m surv_mm.runners.eval --config-name exp/eval_clin_wsi_3dct ckpt="${CKPT_PATH}" "$@"
else
  python -m surv_mm.runners.eval --config-name exp/eval_clin_wsi_3dct "$@"
fi
