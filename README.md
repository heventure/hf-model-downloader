<div align="center">

<img src="assets/icon.png" alt="HF Model Downloader" width="96" height="96" />

# HF Model Downloader

**面向 macOS 与 Windows 的跨平台 HuggingFace / ModelScope 模型高速桌面下载器**

[![CI & Release](https://github.com/heventure/hf-model-downloader/actions/workflows/release.yml/badge.svg)](https://github.com/heventure/hf-model-downloader/actions/workflows/release.yml)
[![Latest Release](https://img.shields.io/github/v/release/heventure/hf-model-downloader?label=Release)](https://github.com/heventure/hf-model-downloader/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Platforms](https://img.shields.io/badge/Platform-macOS%20(arm64%20%7C%20x64)%20%7C%20Windows%20(x64%20%7C%20arm64)-lightgrey)

</div>

---

## 核心特性

- **链接解析与 Model Card 富文本渲染**
  - 输入 HuggingFace 模型链接或 `owner/repo`（如 `Qwen/Qwen2.5-7B-Instruct`），自动解析分支/标签（Revision）、文件树与真实 LFS 文件体积。
  - 安全渲染 Model Card 的 Markdown、表格、代码块及相对路径图片，并自动提取关联模型版本卡片（如 `FP8`、`GGUF`、`Strata`、`Basalt`、`MLX-4bit` 等），点击即可切换。
- **双国内线路加速**
  - 一键切换 **hf-mirror**（支持自定义镜像地址）。
  - 解析模型时自动探测 **ModelScope (`modelscope.cn`)** 是否存在精确或候选镜像，并提示一键切换为国内高速线路下载。
- **Strata / Basalt / Splash 硬件智能适配**
  - 自动探测当前设备的 Apple Silicon（含 M1/M2/M3/M4/M5 代际）统一内存、NVIDIA 显卡型号/显存与 Blackwell (`sm_120`) 架构支持。
  - 解析 `.strata` 或 `.basalt` 仓库时自动预选与当前硬件匹配的档位、PLE 查表文件与必需支持文件（`tokenizer/*` 等），支持手动调整并随时点击**恢复设备推荐**。
  - 解析 **Splash**（macOS `incoai/splash`）兼容的 GGUF / MLX 仓库时，自动校验 Apple M3+ 兼容性、按统一内存推荐量化版本与 `mmproj` 视觉投影、自动排除冗余文件，提供**一键下载配套 DFlash2 草稿模型**及实时 `splash serve` 启动命令（并对已弃用的旧版 `manifest.json` 打包格式提示切换上游 MLX 仓库）。
- **多线程分片 + 多文件并行下载引擎**
  - 支持配置**并行下载文件数 (1–8)** 与**单文件下载线程数 (1–16)**，大文件自动探测 HTTP `Range` 并分片并发写入。
  - 基于 `.part` 与 `.part.meta.json` 实现可靠断点续传；任务历史自动持久化至本地，应用重启或升级版本后自动恢复未完成任务为暂停状态，一键继续下载。
- **原生平替 `hf` CLI（默认缓存目录与结构对齐）**
  - 默认下载目录对齐 `hf` CLI / `huggingface_hub` 规范（`~/.cache/huggingface/hub`，Windows 为 `%USERPROFILE%\.cache\huggingface\hub`），自动识别 `HF_HUB_CACHE`、`HF_HOME` 与 `XDG_CACHE_HOME` 环境变量。
  - 下载后按 `models--<owner>--<repo>/{blobs,refs,snapshots/<commit_sha>}` 缓存结构落盘，直接兼容 `hf` CLI、`transformers`、`vllm`、`mlx-lm` 等本地加载而无需重复下载。
- **渐进式披露桌面界面**
  - 固定顶部栏与深/浅色模式自适应，默认只呈现核心输入，按需展开硬件适配、自定义文件过滤与 Model Card 详情。
  - 支持配置 `hf_token`（私有 / Gated 模型），跨域名重定向时自动剥离 `Authorization` 请求头，安全不泄露凭证。

---

## 下载与安装

前往 **[GitHub Releases](https://github.com/heventure/hf-model-downloader/releases/latest)** 下载对应系统与架构的安装包：

| 平台 | 架构 | 安装包格式 | 适用设备 |
| --- | --- | --- | --- |
| **macOS** | Apple Silicon (`arm64`) | `HF-Model-Downloader-<version>-mac-arm64.dmg` | M1 / M2 / M3 / M4 系列 Mac |
| **macOS** | Intel (`x64`) | `HF-Model-Downloader-<version>-mac-x64.dmg` | Intel 处理器 Mac |
| **Windows** | `x64` | `HF-Model-Downloader-<version>-win-x64-Setup.exe` | 常规 64 位 Windows 10/11 |
| **Windows** | `arm64` | `HF-Model-Downloader-<version>-win-arm64-Setup.exe` | Windows on ARM (骁龙等) |

> **macOS 首次打开提示**：由于开源构建暂未配置 Apple 开发者代码签名，首次打开若系统提示“无法验证开发者”，请在 **系统设置 → 隐私与安全性** 中点击“仍要打开”，或在终端执行：
> ```bash
> xattr -cr "/Applications/HF Model Downloader.app"
> ```

---

## Strata / Basalt 硬件推荐规则

| 模型格式 | 硬件环境 | 自动推荐组合 | 说明 |
| --- | --- | --- | --- |
| **Strata** | Apple Silicon (`16 GB`) | `Compact` + `PLE-Q4` + `MTP` + `tokenizer/` | 轻量流式运行 |
| **Strata** | Apple Silicon (`32 GB`) | `Balanced` + `PLE-Q4` + `MTP` + `tokenizer/` | 均衡质量与内存 |
| **Strata** | Apple Silicon (`48 GB`) | `Ultra` + `PLE-Q4` + `MTP` + `tokenizer/` | 避免 `PLE-Q8_0` 溢出 |
| **Strata** | Apple Silicon (`64 GB+`) | `Ultra` + `PLE-Q8_0` + `MTP` + `tokenizer/` | 最高精度组合 |
| **Strata** | NVIDIA GPU (`20–31 GB` / `32 GB+`) | `Balanced` / `Ultra` + 按内存选 `PLE` | 显存存权重、内存放 PLE |
| **Basalt** | NVIDIA Blackwell (`sm_120`) | `NVFP4` (`IQ4_NL` / `Q8_0` PLE) | 仅支持 Blackwell；非 Blackwell 自动提示 |

---

## 本地开发与自行构建

环境要求：**Node.js 20+**（推荐 22）。

```bash
# 1. 克隆仓库并安装依赖
git clone https://github.com/heventure/hf-model-downloader.git
cd hf-model-downloader
npm install

# 2. 运行单元测试
npm test

# 3. 本地启动桌面应用
npm start
```

构建各平台安装包（输出位于 `dist/`）：

```bash
# macOS (arm64 / x64)
npm run build:mac:arm64
npm run build:mac:x64

# Windows (x64 / arm64，需在 Windows 或含 NSIS/Wine 环境运行)
npm run build:win:x64
npm run build:win:arm64
```

---

## 项目结构

```text
hf-model-downloader/
├── .github/workflows/release.yml  # 四端自动化测试、构建与 Release 发布
├── assets/icon.png                # 应用图标资源
├── scripts/gen-icons.js           # 纯 Node.js 生成 PNG / ICO / ICNS 图标
├── src/
│   ├── core.js                    # 核心下载引擎、镜像探测、硬件适配与持久化
│   ├── main.js                    # Electron 主进程与 IPC 桥接
│   ├── preload.js                 # 安全预加载脚本
│   └── renderer/index.html        # 渐进式披露桌面界面
├── test/core.test.js              # Node 原生单元测试套件（Mock HTTP 服务）
├── LICENSE                        # MIT 开源协议
└── package.json
```

---

## License

本项目采用 [MIT License](LICENSE) 开源。
