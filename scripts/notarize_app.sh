#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
APP=${1:-"$ROOT/dist/Vox Terminal.app"}

if [ ! -d "$APP" ]; then
  echo "App bundle not found: $APP" >&2
  exit 1
fi

# Validate credentials before installing the cleanup trap: a failed ${VAR:?}
# inside the trap's lifetime exits with the trap's status (0) under /bin/sh.
# Prefer an App Store Connect API key: it is scoped to the team, survives Apple
# ID password resets, and needs no two-factor app-specific password.
if [ -n "${APP_STORE_CONNECT_KEY_ID:-}" ]; then
  : "${APP_STORE_CONNECT_ISSUER_ID:?APP_STORE_CONNECT_ISSUER_ID is required with an API key}"
  : "${APP_STORE_CONNECT_KEY_BASE64:?APP_STORE_CONNECT_KEY_BASE64 is required with an API key}"
  USE_API_KEY=1
else
  : "${APPLE_ID:?Set APP_STORE_CONNECT_KEY_ID (preferred) or APPLE_ID for notarization}"
  : "${APPLE_TEAM_ID:?APPLE_TEAM_ID is required for Apple ID notarization}"
  : "${APPLE_APP_SPECIFIC_PASSWORD:?APPLE_APP_SPECIFIC_PASSWORD is required for Apple ID notarization}"
  USE_API_KEY=0
fi

WORK_DIR=$(mktemp -d "${TMPDIR:-/tmp}/vox-terminal-notary.XXXXXX")
UPLOAD="$WORK_DIR/Vox-Terminal.zip"
trap 'rm -rf "$WORK_DIR"' EXIT HUP INT TERM

if [ "$USE_API_KEY" = 1 ]; then
  KEY_FILE="$WORK_DIR/AuthKey_$APP_STORE_CONNECT_KEY_ID.p8"
  printf '%s' "$APP_STORE_CONNECT_KEY_BASE64" | base64 --decode > "$KEY_FILE"
  chmod 600 "$KEY_FILE"
  set -- --key "$KEY_FILE" --key-id "$APP_STORE_CONNECT_KEY_ID" \
    --issuer "$APP_STORE_CONNECT_ISSUER_ID"
  echo "Notarizing with App Store Connect API key $APP_STORE_CONNECT_KEY_ID."
else
  set -- --apple-id "$APPLE_ID" --team-id "$APPLE_TEAM_ID" \
    --password "$APPLE_APP_SPECIFIC_PASSWORD"
  echo "Notarizing with Apple ID credentials."
fi

ditto -c -k --sequesterRsrc --keepParent "$APP" "$UPLOAD"
xcrun notarytool submit "$UPLOAD" "$@" --wait
xcrun stapler staple "$APP"
xcrun stapler validate "$APP"
spctl --assess --type execute --verbose=2 "$APP"

echo "Notarization and stapling completed."
