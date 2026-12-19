#!/usr/bin/env bash
# One-command deploy for a server with Docker.
#
#   ./deploy/deploy.sh
#
# Brings up the static web server plus the scheduled IMS fetcher (docker
# compose). On first run it creates .env from .env.example and asks for your
# IMS credentials if they are missing. The map is then served on
# http://<host>:${WEB_PORT:-8080} and refreshes itself whenever a new IMS run
# appears, keeping the last IMS_KEEP_RUNS runs in the run picker.
set -euo pipefail

cd "$(dirname "$0")/.."   # repo root, whatever directory the script is called from

# --- pick a compose command -------------------------------------------------
if docker compose version >/dev/null 2>&1; then
  COMPOSE="docker compose"
elif command -v docker-compose >/dev/null 2>&1; then
  COMPOSE="docker-compose"
else
  echo "ERROR: Docker Compose not found. Install Docker (https://docs.docker.com/engine/install/) and retry." >&2
  exit 1
fi

if ! docker info >/dev/null 2>&1; then
  echo "ERROR: cannot talk to the Docker daemon. Is Docker running, and do you have permission (try: sudo ./deploy/deploy.sh)?" >&2
  exit 1
fi

# --- make sure .env exists and has credentials ------------------------------
if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example."
fi

get() { grep -E "^$1=" .env | head -n1 | cut -d= -f2-; }

if [ -z "$(get IMS_USER)" ]; then
  if [ -t 0 ]; then
    read -r -p "IMS_USER (IMS portal username): " u
    sed -i.bak "s|^IMS_USER=.*|IMS_USER=${u}|" .env && rm -f .env.bak
  else
    echo "ERROR: IMS_USER is empty in .env and no terminal to prompt. Edit .env and set IMS_USER / IMS_PASS, then retry." >&2
    exit 1
  fi
fi

if [ -z "$(get IMS_PASS)" ]; then
  if [ -t 0 ]; then
    read -r -s -p "IMS_PASS (IMS portal password, hidden): " p; echo
    sed -i.bak "s|^IMS_PASS=.*|IMS_PASS=${p}|" .env && rm -f .env.bak
  else
    echo "ERROR: IMS_PASS is empty in .env and no terminal to prompt. Edit .env and set it, then retry." >&2
    exit 1
  fi
fi

chmod 600 .env 2>/dev/null || true   # credentials live here; keep them readable only by the owner

# --- build and start --------------------------------------------------------
echo "Building and starting containers (first build downloads base images and dependencies)..."
$COMPOSE up -d --build

PORT="$(get WEB_PORT)"; PORT="${PORT:-8080}"
echo
echo "Up. The map is served on http://localhost:${PORT}  (and http://<this-host-ip>:${PORT})"
echo "The fetcher is downloading the latest IMS run now; it appears in the map within a few minutes."
echo
echo "  logs:    $COMPOSE logs -f"
echo "  stop:    $COMPOSE down"
echo "  update:  git pull && ./deploy/deploy.sh"
