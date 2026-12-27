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
  # vast.ai base image: log helpers + env loading
  . /opt/supervisor-scripts/utils/logging.sh
  . /opt/supervisor-scripts/utils/environment.sh
  # The portal guard self-skips unless the app is listed in /etc/portal.yaml.
  # Only wanted when the service is published through the Vast portal (Caddy +
  # token auth); a Cloudflare named tunnel needs the process to simply run.
  if [ "${FLUXREEL_PORTAL_GUARD:-0}" = "1" ]; then
    . /opt/supervisor-scripts/utils/exit_portal.sh "FluxReel"
  fi
fi

VENV="${FLUXREEL_VENV:-/venv/main}"
HOST="${FLUXREEL_BIND_HOST:-127.0.0.1}"
PORT="${FLUXREEL_BIND_PORT:-8000}"

set -a
# fluxreel's own config first (~/.config/fluxreel/.env), then the shared
# /workspace/.env if the host has one. Neither is required.
for f in "${FLUXREEL_ENV_FILE:-$HOME/.config/fluxreel/.env}" /workspace/.env; do
  [ -f "$f" ] && . "$f"
done
set +a

cd "${FLUXREEL_DIR:-/workspace/fluxreel}"

exec "$VENV/bin/python" -m fluxreel server --host "$HOST" --port "$PORT"
