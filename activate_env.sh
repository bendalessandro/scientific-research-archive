#!/bin/bash
# Create venv13 on first run, then activate it. Works in bash and zsh, from any directory:
#     source /path/to/activate_env.sh
# Also points Hugging Face and Matplotlib caches inside the repository for this shell.

# Locate this script whether sourced from bash or zsh.
if [ -n "${BASH_VERSION:-}" ]; then
    if [ "${BASH_SOURCE[0]}" = "$0" ]; then
        echo "Run this with 'source activate_env.sh', not by executing it." >&2
        exit 1
    fi
    _env_src="${BASH_SOURCE[0]}"
elif [ -n "${ZSH_VERSION:-}" ]; then
    _env_src="${(%):-%x}"
else
    echo "activate_env.sh supports bash and zsh only." >&2
    return 1
fi
SCRIPT_DIR="$(cd "$(dirname "$_env_src")" && pwd)"
unset _env_src
VENV="$SCRIPT_DIR/venv13"

if [ ! -d "$VENV" ]; then
    if ! command -v python3.13 >/dev/null 2>&1; then
        echo "python3.13 not found on PATH. Install Python 3.13, then source this again." >&2
        return 1
    fi
    echo "Creating venv13 (Python 3.13)..."
    # --no-cache-dir: keep pip from writing its download cache to the home directory.
    if ! { python3.13 -m venv "$VENV" \
        && "$VENV/bin/pip" install --no-cache-dir --upgrade pip \
        && "$VENV/bin/pip" install --no-cache-dir -r "$SCRIPT_DIR/requirements.txt"; }; then
        echo "Setup failed; removing the partial venv13 so the next run starts clean." >&2
        rm -rf "$VENV"
        return 1
    fi
fi

source "$VENV/bin/activate"

# Same defaults as pipeline/config.py, so notebooks and scripts that do not import
# config also cache inside the repository. Values already set in the shell win.
export HF_HOME="${HF_HOME:-$SCRIPT_DIR/.cache/huggingface}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SCRIPT_DIR/pipeline/.mplconfig}"

echo "Activated venv13 ($(python --version))"
