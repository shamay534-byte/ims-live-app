#!/bin/sh
# Fetch the latest IMS runs into $IMS_OUT once on startup, then every
# $FETCH_INTERVAL seconds. ims_fetch.py keeps the newest $IMS_KEEP_RUNS runs
# and writes runs.json so the app can offer a run picker.
set -eu

: "${IMS_OUT:=/data}"
: "${IMS_MAX_STEP:=90}"
: "${IMS_STRIDE:=1}"
: "${FETCH_INTERVAL:=21600}"

if [ -z "${IMS_USER:-}" ] || [ -z "${IMS_PASS:-}" ]; then
  echo "fetch-loop: IMS_USER / IMS_PASS are not set; nothing to fetch." >&2
  echo "fetch-loop: set them in .env (see .env.example) and restart." >&2
  # Stay alive so the web container still serves whatever data already exists.
  while true; do sleep 3600; done
fi

run_once() {
  echo "fetch-loop: $(date -u +%FT%TZ) fetching latest runs -> $IMS_OUT"
  python3 /app/scripts/ims_fetch.py --model both \
      --out "$IMS_OUT" --max-step "$IMS_MAX_STEP" --stride "$IMS_STRIDE" \
    && echo "fetch-loop: done" \
    || echo "fetch-loop: fetch failed (will retry next cycle)" >&2
}

run_once
while true; do
  sleep "$FETCH_INTERVAL"
  run_once
done
