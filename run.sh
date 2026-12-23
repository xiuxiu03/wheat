#!/usr/bin/env bash
set -euo pipefail
DATA="${1:?bash run.sh DATA_DIR [--llm]}"
if [[ ! -f artifacts_daily/knowledge.npz ]]; then
  echo '请先执行 wheat.knowledge generate、人工复核和 wheat.knowledge embed' >&2
  exit 1
fi
python -m unittest discover -s tests -v
python -m wheat.prepare "$DATA"
python -m wheat.train --mode proposed
