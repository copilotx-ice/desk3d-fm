# DESK // OS 3D

基于 **纯 Rust + `wgpu`（Metal / DirectX 12 / Vulkan）** 打造的**系统级 3D 实景书桌桌面**与文件管理器。

![Windows 版 3D 书桌全景，展示台灯、文件书架、桌面图标和翻页钟](docs/screenshots/desktop-overview.png)

## 系统级桌面体验（不是打开一个普通窗口！）

- **macOS**：安装为 `/Applications/DESK-3D.app`（`LSUIElement = true` 隐藏 Dock 与 `⌘+Tab`）+ `LaunchAgent` 开机自启，直接常驻系统桌面层（`kCGDesktopIconWindowLevel + 1`），所有普通应用窗口均浮于其上，桌面本身即可点击书脊与拖拽归档。
- **Windows**：无控制台黑框、通过 Win32 `WS_EX_TOOLWINDOW`（隐藏任务栏与 Alt+Tab）+ `HWND_BOTTOM` 置底挂载桌面层 + 注册表开机自启。
- **极简隐身控制**：平时桌面 98% 纯净无遮挡，仅右上角保留一个极小「`✦ 3D 书桌`」折叠胶囊（点开可切换材质、暖光/日光、视角、整理书桌或退出服务）。

## 视觉与光影管线

- **Cook-Torrance GGX PBR** + 解析式工作室 **HDR 环境反射（IBL）**
- **2048×2048 16 点旋转泊松盘软阴影** + 角落环境光遮蔽（AO）
- **4x MSAA `Rgba16Float` 线性 HDR + 半分辨率高斯分离 Bloom** + ACES 电影级色调映射
- **30 条实木声学格栅背景墙** + 3 层内置暖光灯带壁挂架 + 曲面精装书脊文件夹（书脊竖排印名）

## 安装与卸载（从 GitHub Releases / Actions 下载）

### macOS（Apple Silicon + Intel 通用版）
1. 解压 `DESK-3D-macOS-Universal.zip`
2. 双击 **`安装为系统桌面.command`**（安装到 `/Applications/DESK-3D.app` 并配置开机自启）
3. 如需恢复原桌面，双击 **`卸载恢复原桌面.command`**

### Windows x64
1. 解压 `DESK-3D-Windows-x64.zip`
2. 双击 **`安装为系统桌面.bat`**（静默常驻桌面层并配置开机自启）
3. 如需恢复原桌面，双击 **`卸载恢复原桌面.bat`**
