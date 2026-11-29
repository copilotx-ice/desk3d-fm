@echo off
chcp 65001 >nul
set "INSTALL_DIR=%LOCALAPPDATA%\DESK-3D"
echo 正在卸载 DESK-3D 系统桌面服务...
taskkill /F /IM DESK-3D.exe >nul 2>&1
reg delete "HKCU\Software\Microsoft\Windows\CurrentVersion\Run" /v "DESK-3D" /f >nul 2>&1
rmdir /S /Q "%INSTALL_DIR%" >nul 2>&1
echo [完成] 已卸载 DESK-3D 并恢复 Windows 原生桌面。
pause
