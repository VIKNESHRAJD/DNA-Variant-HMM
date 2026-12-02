#!/usr/bin/env bash
# Loopback-only local research server; no public listening interface.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  [[ -f .venv/bin/activate ]] || { echo 'Missing .venv; restore the project environment.' >&2; exit 1; }
  source .venv/bin/activate
fi
python scripts/stage140_release.py check
exec python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501 --server.headless=true --server.enableCORS=true --server.enableXsrfProtection=true --server.maxUploadSize=2 --browser.gatherUsageStats=false
