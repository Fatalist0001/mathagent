#!/bin/bash

# Активация виртуального окружения и запуск mathagent
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/venv/bin/activate"

TARGET="$SCRIPT_DIR/main.py"
if [[ "$1" == "--multiline" || "$1" == "-m" ]]; then
  TARGET="$SCRIPT_DIR/main_multiline.py"
fi

python "$TARGET"
