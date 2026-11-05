#!/usr/bin/env bash
# Start the Streamlit app with settings from .env (see .env.example).
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi

exec uv run streamlit run app.py --server.port "${METALSQL_PORT:-8501}" "$@"
