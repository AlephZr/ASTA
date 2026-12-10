#!/usr/bin/env bash
set -euo pipefail

CONFIG=${1:-workflow/config.env}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

for stage in materialize train evaluate; do
  "$SCRIPT_DIR/run_stage.sh" "$stage" "$CONFIG"
done

