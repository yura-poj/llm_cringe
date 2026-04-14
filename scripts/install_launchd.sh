#!/usr/bin/env zsh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PLIST_SRC="$ROOT_DIR/ops/com.kislis.agent.plist"
PLIST_TMP="$ROOT_DIR/ops/com.kislis.agent.generated.plist"
PLIST_DST="$HOME/Library/LaunchAgents/com.kislis.agent.plist"

mkdir -p "$ROOT_DIR/logs"
sed "s|__PROJECT_ROOT__|$ROOT_DIR|g" "$PLIST_SRC" > "$PLIST_TMP"
cp "$PLIST_TMP" "$PLIST_DST"
launchctl unload "$PLIST_DST" >/dev/null 2>&1 || true
launchctl load "$PLIST_DST"

echo "Installed launchd unit: $PLIST_DST"
echo "Manage:"
echo "  launchctl unload $PLIST_DST"
echo "  launchctl load $PLIST_DST"
