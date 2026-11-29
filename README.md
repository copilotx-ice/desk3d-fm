# DESK // OS 3D

基于 **纯 Rust + `wgpu`（Metal / DirectX 12 / Vulkan）** 打造的跨平台 3D 实景书桌文件管理器与动态交互桌面。

## 核心亮点

- **真实感 PBR 与光学辉光管线**：Cook-Torrance GGX PBR + 工作室 HDR 环境反射（IBL）+ 16 点旋转泊松盘软阴影（2048×2048）+ 角落环境光遮蔽（AO）+ 4x MSAA `Rgba16Float` 离屏分离 Bloom + ACES 电影级色调映射。
- **靠墙 3 层书架工作台**：书桌靠实木声学格栅背景墙摆放，所有文件夹化作**曲面精装书脊档案盒**按行陈列在 3 层带暖光灯带的壁挂架上，**文件夹名直接竖排印在书脊铭牌上**；桌面清爽留给当前目录里的实体文件（文档、代码卡、立式相框、AI 模型核、封存箱）。
- **一键嵌入系统桌面**：支持点击右上角「`嵌入桌面`」或使用 `--desktop` 启动参数，在 macOS 上直接嵌入系统桌面层（所有普通应用窗口均浮于其上，桌面本身即可直接点击书脊与拖拽归档）。
- **真实本地文件系统**：支持双击进入真实目录/调用系统默认程序打开文件、将桌面文件拖至墙上书脊移动归档、拖入右下角 3D 废纸篓安全移入系统废纸篓，并自动持久化桌面摆放位置。

## 跨平台下载（GitHub Actions 自动构建）

每次推送 `main` 分支或 `v*` 标签，GitHub Actions 会自动编译打包：
- **Windows x64**：`DESK-3D-Windows-x64.zip`（内含无控制台黑框的 `DESK-3D.exe`）
- **macOS Universal（Apple Silicon + Intel）**：`DESK-3D-macOS-Universal.zip`（内含 `DESK-3D.app`）

在仓库的 **Actions** 或 **Releases** 页面即可直接下载。

## 本地编译运行

```bash
cargo run --release
# 或者以桌面嵌入式启动：
cargo run --release -- --desktop
```
