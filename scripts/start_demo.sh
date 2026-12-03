#!/usr/bin/env bash
set -Eeuo pipefail

script_dir="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repository_root="$(dirname -- "$script_dir")"
python="$repository_root/.venv/bin/python"
frontend_dir="$repository_root/frontend"

if [[ ! -x "$python" ]]; then
  echo "CausalTwin Python environment not found at $python." >&2
  echo 'Create it with: python3 -m venv .venv' >&2
  echo 'Then install dependencies with: .venv/bin/python -m pip install -e ".[dev]"' >&2
  exit 1
fi

if ! command -v npm >/dev/null 2>&1; then
  echo 'npm is required to build the frontend. Install Node.js and npm, then retry.' >&2
  exit 1
fi

if [[ ! -x "$frontend_dir/node_modules/.bin/vite" ]]; then
  echo "Frontend dependencies are missing in $frontend_dir/node_modules." >&2
  echo 'Install them with: cd frontend && npm ci' >&2
  exit 1
fi

if ! "$python" -c 'import causaltwin, fastapi, uvicorn' >/dev/null 2>&1; then
  echo 'Backend dependencies are missing from .venv.' >&2
  echo 'Install them with: .venv/bin/python -m pip install -e ".[dev]"' >&2
  exit 1
fi

if ! (cd -- "$frontend_dir" && npm run build); then
  echo 'Frontend production build failed; see the build output above.' >&2
  exit 1
fi

if [[ ! -f "$frontend_dir/dist/index.html" ]]; then
  echo 'Frontend build completed without producing frontend/dist/index.html.' >&2
  exit 1
fi

cd -- "$repository_root"
echo 'Starting CausalTwin at http://127.0.0.1:8000'
echo 'Press Ctrl+C to stop.'
exec "$python" -m uvicorn api.server:app --host 127.0.0.1 --port 8000
