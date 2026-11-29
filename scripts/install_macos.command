#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_SRC="$SCRIPT_DIR/DESK-3D.app"
APP_DST="/Applications/DESK-3D.app"
PLIST="$HOME/Library/LaunchAgents/com.leeice1989.desk3d-fm.plist"

if [ ! -d "$APP_SRC" ]; then
  echo "未找到 $APP_SRC，请确保此脚本与 DESK-3D.app 在同一目录。"
  exit 1
fi

echo "正在安装 DESK-3D 为系统级 3D 桌面服务..."
launchctl unload "$PLIST" 2>/dev/null || true
pkill -f "DESK-3D.app/Contents/MacOS/desk3d-fm" 2>/dev/null || true

rm -rf "$APP_DST"
cp -R "$APP_SRC" "$APP_DST"
xattr -dr com.apple.quarantine "$APP_DST" 2>/dev/null || true
codesign --force --deep --sign - "$APP_DST" 2>/dev/null || true

mkdir -p "$HOME/Library/LaunchAgents"
cat > "$PLIST" << 'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.leeice1989.desk3d-fm</string>
  <key>ProgramArguments</key>
  <array>
    <string>/usr/bin/open</string>
    <string>-g</string>
    <string>-a</string>
    <string>/Applications/DESK-3D.app</string>
  </array>
  <key>LimitLoadToSessionType</key>
  <string>Aqua</string>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <false/>
</dict>
</plist>
EOF

launchctl bootout "gui/$(id -u)" "$PLIST" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST" 2>/dev/null || open -g -a "$APP_DST"
echo "✓ 安装完成！DESK-3D 已无 Dock 图标、无窗口边框常驻在你的 macOS 桌面层，并已配置开机自启。"
echo "  （如需卸载恢复默认桌面，随时运行 同目录下的 卸载恢复原桌面.command）"
