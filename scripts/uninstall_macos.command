#!/bin/bash
set -euo pipefail

PLIST="$HOME/Library/LaunchAgents/com.leeice1989.desk3d-fm.plist"
APP_DST="/Applications/DESK-3D.app"

echo "正在卸载 DESK-3D 系统桌面服务并恢复原桌面..."
launchctl unload -w "$PLIST" 2>/dev/null || true
rm -f "$PLIST"
pkill -f "DESK-3D.app/Contents/MacOS/desk3d-fm" 2>/dev/null || true
rm -rf "$APP_DST"
echo "✓ 已彻底卸载并恢复 macOS 原生桌面。"
