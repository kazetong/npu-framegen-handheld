# npu-framegen-handheld

**掌机端自研 NPU 插帧（npu-fg）** —— 在 AYN Odin 3（Snapdragon 8 Elite / SM8750，Hexagon HTP v79，Armada OS / gamescope）上做的学习型光流插帧实验。

> 状态：**研究归档 / 已退役**（2026-12-19 从掌机归档，设备上的文件已清理）。
> 端到端延迟 20–26 ms，超过 60 Hz 输出 2x 所需的 8.3 ms 预算，未达成实用；全部测量结论与踩过的坑保留在此。

## 做了什么

- **Hexagon NPU 光流**：IFRNet-S（832×480，INT8）→ 后有 patch-16 Transformer 光流（0.78M，INT8，416×240 输入 → 104×60 光流；NPU 单次推理 1.25–1.28 ms）。QNN / QAIRT context binary 在 Hexagon NPU 上执行。
- **Adreno GPU warp**：`warp_fuse_rgba` compute shader，用两帧 + 光流在 GPU 合成中间帧（约 0.41 ms）。
- **Vulkan 隐式层** `libVkLayer_framegen.so`：拦截 swapchain present，抓帧 → sidecar → 回写并插入合成帧。
- **sidecar 守护进程**：socket + memfd 与层通信，NPU 模型常驻。
- **Decky 插件**「NPU 插帧」：按游戏配置启动参数 / 开关。
- **systemd** 单元、watchdog、maintenance 脚本。

经典层路径（`vktri` / `vkcube`）实测 **60 → 240 present/s，skipped=0**。

## 关键结论 / 坑

- **HTP v79 多线程缺陷**：≥3 个 HVX 线程会算错（一个固定 bit 翻转，与温度/功耗无关）。1–2 线程正确（2 线程 × 5 个功耗点 × 100 次 = 500/500 输出哈希一致）。**所有 graph 固定 2 个 HVX 线程**。
- 光流 NPU 开销：240×416 INT8 约 12.9 ms；GPU warp 约 0.41 ms；其余为同步 / 传输开销。
- 不能和别的 NPU 使用者（vela-npu、小黄鸭 LSFG 等）同开。
- 详见 `npu-framegen/docs/npu-framegen-consolidated.md`、`npu-framegen/docs/npu-frame-interpolation-research.md`。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `npu-framegen/` | 2026-12-01 的整理快照（README、docs、src、patches、decky-plugin、config）+ 12-04 部署包 `deploy-20261204/` + `transformer-flow/`（Transformer 光流实验：ONNX / PyTorch / 量化上下文） |
| `npu-fg/` | 后期 P1 重建工作区（2026-12-07 ~ 12-09）：`src/`（sidecar / layer / plugin / reference / install / build）、`fuse/`（部署件）、`bin/`（watchdog 等脚本）。状态见 `npu-fg/src/P1-STATUS.md`：sidecar 完成、layer 待做；DMC5 真游戏验证卡在多客户端连接 |
| `research/` | 补充研究笔记 / 截图 / 脚本（`framegen-p16-deploy`、`npu-framegen-20261205/` 等） |
| `deploy/` | 设备端部署用文件：systemd 单元、Vulkan implicit layer 清单、辅助脚本、Decky 插件（部署版）、诊断脚本 |

## 各阶段状态

1. **12-01 首次整理** — 见 `npu-framegen/README.md`。经典层 `vktri` / `vkcube` 60→240 present/s；真游戏未通过；延迟不达标 → 研究归档。
2. **12-04 部署包 / Transformer 光流** — patch-16 Transformer 光流 NPU 推理 1.25–1.28 ms，daemon 往返 2.16–2.31 ms；层抓帧噪声未解决（见 `npu-framegen/deploy-20261204/README.md`）。
3. **12-07 ~ 12-09 P1 重建（`npu-fg/`）** — sidecar 已移植 720p/540p 画布、CPU/GPU fuse；layer 重建清单 `npu-fg/src/P1-LAYER-CHECKLIST.md`；DMC5 验证：层加载 / 连接 / blit 正常、send 300 成功，但 sidecar 只处理到 3 帧（多客户端 FIFO 问题，未修）。

## 构建

需要 aarch64 工具链 + Qualcomm AI Engine Direct（QNN）SDK 头文件（QAIRT 2.47.0.260601，**未包含在仓库内**）。

```sh
# npu-framegen（早期整理版）
cd npu-framegen/src && ./build_sidecar.sh
./build.sh

# npu-fg P1 重建
cd npu-fg/src/build && ./build.sh
```

设置 `QNN_SDK_ROOT` 指向解包的 SDK 根目录（含 `include/QNN`）再编译。

## 原始完整归档

GitHub Release `archive-20261219` 提供 2026-12-19 从掌机打出的原始归档（含构建产物、旧版本、日志、inc247 厂商头文件等完整设备目录）：

- `npu-fg-handheld-20261219.tar.gz` — 主归档，1,614 个文件 / 解压后约 279 MB
- `npu-fg-leftovers-20261219.tar.gz` — 补充归档（研究文档、小备份）

## 说明

- 仓库已做脱敏：文档里的本地 Windows 用户名、Steam 用户目录 ID 已替换。
- 未包含：QNN / QAIRT 厂商头文件（`npu-fg/inc247/`）、`src/archive-old/` 历史 tarball、`build/` 构建产物、日志。
- 代码按原样（as-is）保留为研究参考；未添加 LICENSE。第三方组件（QNN SDK、IFRNet 等）遵循各自许可。
