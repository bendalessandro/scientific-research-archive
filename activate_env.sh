#!/bin/bash
# Create venv13 on first run, then activate it.  Usage:  source activate_env.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$SCRIPT_DIR/venv13"

if [ ! -d "$VENV" ]; then
    echo "Creating venv13 (Python 3.13)..."
    python3.13 -m venv "$VENV"
    "$VENV/bin/pip" install --upgrade pip
    "$VENV/bin/pip" install -r "$SCRIPT_DIR/requirements.txt"
fi

source "$VENV/bin/activate"
echo "Activated venv13 ($(python --version))"
