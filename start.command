#!/usr/bin/env bash
# Double-click in Finder (or run ./start.command) to open the Local STT web UI.
cd "$(dirname "$0")"
[[ -x .venv/bin/python ]] || { echo "Run ./setup.sh first."; read -r; exit 1; }
exec .venv/bin/python app.py "$@"
