#!/usr/bin/env bash
# Set up once (Python venv + packages), then start the local server.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
if ! "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
  echo "Python 3.10 or newer is needed (e.g. brew install python@3.12, then PYTHON=python3.12 ./run.sh)"; exit 1
fi
if [ ! -d .venv ]; then
  "$PY" -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi
exec .venv/bin/python -m silentspeak.server "$@"
