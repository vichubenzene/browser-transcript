#!/usr/bin/env bash
# Builds and starts the compose stack, checks it over HTTP, recreates the app
# container and checks again. Uses a small model unless OLLAMA_MODEL is set.
#   scripts/smoke.sh            # leaves the stack running
#   SMOKE_DOWN=1 scripts/smoke.sh  # removes containers and volumes at the end
set -euo pipefail
cd "$(dirname "$0")/.."
export OLLAMA_MODEL="${OLLAMA_MODEL:-qwen3:0.6b}"
export COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME:-transcript-smoke}"
export APP_PORT="${APP_PORT:-8000}"
export SMOKE_URL="http://127.0.0.1:${APP_PORT}"

cleanup() {
  if [ "${SMOKE_DOWN:-0}" = "1" ]; then docker compose down -v --remove-orphans; fi
}
trap cleanup EXIT

docker compose up -d --build
python3 scripts/smoke.py first

uid="$(docker compose exec -T app id -u)"
[ "$uid" != "0" ] && echo "PASS app runs as uid $uid, not root" || { echo "FAIL app runs as root"; exit 1; }
caps="$(docker compose exec -T app grep CapEff /proc/1/status | awk '{print $2}')"
[ "$caps" = "0000000000000000" ] && echo "PASS app has no Linux capabilities" || { echo "FAIL capabilities $caps"; exit 1; }
if docker compose exec -T app sh -c 'touch /app/app/x' 2>/dev/null; then echo "FAIL app code is writable"; exit 1; fi
echo "PASS app code is read-only to the app user"

for _ in $(seq 1 30); do
  state="$(docker inspect --format '{{.State.Health.Status}}' "$(docker compose ps -q app)")"
  [ "$state" = "healthy" ] && break
  sleep 5
done
[ "$state" = "healthy" ] && echo "PASS Docker healthcheck reports healthy" || { echo "FAIL healthcheck: $state"; exit 1; }

docker compose up -d --force-recreate --no-deps app
python3 scripts/smoke.py restarted
echo "Smoke test passed."
