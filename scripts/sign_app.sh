#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
APP=${1:-"$ROOT/dist/Vox Terminal.app"}
IDENTITY=${CODESIGN_IDENTITY:--}
ENTITLEMENTS="$ROOT/scripts/entitlements.plist"

if [ ! -d "$APP" ]; then
  echo "App bundle not found: $APP" >&2
  exit 1
fi

if [ "$IDENTITY" = "-" ]; then
  set -- --force --sign -
  description="an ad-hoc signature"
else
  if ! security find-identity -v -p codesigning | grep -F "$IDENTITY" >/dev/null; then
    echo "Code-signing identity is unavailable: $IDENTITY" >&2
    exit 1
  fi
  set -- --force --options runtime --timestamp --sign "$IDENTITY"
  description="Developer ID signature: $IDENTITY"
fi

# Sign nested code first, deepest paths first, so every Mach-O carries its own
# signature before the enclosing bundle seals it (Apple discourages --deep).
find "$APP/Contents" -type f \( -name '*.dylib' -o -name '*.so' -o -perm -u+x \) \
  ! -path "$APP/Contents/MacOS/*" -print0 \
  | xargs -0 file \
  | awk -F: '/Mach-O/ {print $1}' \
  | awk '{ print length, $0 }' | sort -rn | cut -d' ' -f2- \
  | while IFS= read -r binary; do
      codesign "$@" "$binary"
    done

codesign "$@" --entitlements "$ENTITLEMENTS" "$APP"
echo "Applied $description."

codesign --verify --deep --strict --verbose=1 "$APP"
