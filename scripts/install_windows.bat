@echo off
chcp 65001 >nul
set "INSTALL_DIR=%LOCALAPPDATA%\DESK-3D"
echo 正在安装 DESK-3D 为 Windows 系统级 3D 桌面服务...
taskkill /F /IM DESK-3D.exe >nul 2>&1
if not exist "%INSTALL_DIR%" mkdir "%INSTALL_DIR%"
copy /Y "%~dp0DESK-3D.exe" "%INSTALL_DIR%\DESK-3D.exe" >nul
reg add "HKCU\Software\Microsoft\Windows\CurrentVersion\Run" /v "DESK-3D" /t REG_SZ /d "\"%INSTALL_DIR%\DESK-3D.exe\"" /f >nul
start "" "%INSTALL_DIR%\DESK-3D.exe"
echo.
echo [完成] DESK-3D 已静默常驻在 Windows 桌面层（无任务栏图标、无边框、开机自启）。
echo 如需卸载恢复原桌面，随时双击运行 卸载恢复原桌面.bat。
pause
