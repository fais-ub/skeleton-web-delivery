#!/bin/bash
# run a command in ~/skeleton-bench with the venv and node on PATH
export PATH="$HOME/.local/node/bin:$PATH"
cd ~/skeleton-bench
source .venv/bin/activate
eval "$@"
