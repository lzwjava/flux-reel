#!/bin/bash
# FluxReel web UI + API as a supervisor service (vast.ai / plain systemd-less host).
#
# Install:
#   cp scripts/fluxreel-serve.sh /opt/supervisor-scripts/fluxreel.sh
#   chmod +x /opt/supervisor-scripts/fluxreel.sh
#   cp scripts/fluxreel.supervisor.conf /etc/supervisor/conf.d/fluxreel.conf
#   supervisorctl reread && supervisorctl update
#
# Reads env from /workspace/.env (or $FLUXREEL_ENV_FILE); binds to 127.0.0.1
# so the app is only reachable through SSH forwarding (or a Caddy/portal entry).

if [ -f /opt/supervisor-scripts/utils/logging.sh ]; then
  # vast.ai base image: log helpers + env loading + portal skip-guard
  . /opt/supervisor-scripts/utils/logging.sh
  . /opt/supervisor-scripts/utils/environment.sh
  . /opt/supervisor-scripts/utils/exit_portal.sh "FluxReel"
fi

VENV="${FLUXREEL_VENV:-/venv/main}"
HOST="${FLUXREEL_BIND_HOST:-127.0.0.1}"
PORT="${FLUXREEL_BIND_PORT:-8000}"

set -a
[ -f "${FLUXREEL_ENV_FILE:-/workspace/.env}" ] && . "${FLUXREEL_ENV_FILE:-/workspace/.env}"
set +a

cd "${FLUXREEL_DIR:-/workspace/fluxreel}"

exec "$VENV/bin/python" -m fluxreel server --host "$HOST" --port "$PORT"
