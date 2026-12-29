# NPU 插帧 patch-16 部署记录（2026-12-04）

## 清晰度优化方向（2026-12-05 分析，未实施）

用户反馈「想优化清晰度」。查过线上资产，结论如下。

### 现状：当前跑的不是 patch-16，是 11 月的 IFRNet 合成公式

- 线上 sidecar 二进制 `~/npu-fg/fuse/framegen_sidecar`（87800 B，12-04 22:44）的源码签名是 IFRNet 四输出版：
  `cpuFuse(f0,f1,mk,rs,...)`、`Fuse::Init(".../warp_fuse_rgba.spv")`、`outB[0..3]`。
  对应源 `~/npu-fg/framegen-project/src/framegen_sidecar.cpp`（12-04 22:18，二进制晚 26 分钟，推定同源）。
- 只有 **上下文模型** 换了：drop-in 传的是 `attnflow_p16_ctx.bin`（单输出 104x60x2）。
  于是 `outB[1..3]` 是**未写入的池化缓冲**，mask/resid/flow1 读的是脏数据。
- `~/npu-fg/fuse/warp_flow_p16.spv` 没有任何调用者（`grep RunWarp` 全仓为空）。
- 这解释了 DMC5 实测 `flowPx=0.08` 恒定不动（读的是同一块脏缓冲，每帧都一样）。
  **flowPx/fuseDiff 当前全是无效读数。**

### 清晰度损耗的四个来源（按影响排序）

1. **合成分辨率只有 416x240**：fused 画布 = `FG_MODEL_W x FG_MODEL_H`，层最后 `CmdBlitImage` 放大回 swapchain。
   即使 warp 完美，也已经损失 8 倍以上的细节。**这是当前最大的清晰度瓶颈，且和模型无关。**
2. **1/4 分辨率光流 + 双线性上采样**：光流在 104x60 上，上采样到 1920x1080 时边缘位移误差 ~4px → 拖影/糊。
3. **I 帧时刻用 mask 混合 + 双线性 warp**：bilinear 采样本身低通，高频被抹平。
4. **没有锐化/细节恢复**：模型只出光流，没有任何高频补偿项。

### 可行的三步（不动模型）

| 步骤 | 改动 | 预期 | 风险 |
|---|---|---|---|
| A | fused 画布改抓帧分辨率（1080p） | 消除 8x 放大糊 | CPU warp 从 2.3 万像素涨到 200 万像素，fuse ~0.9ms→80ms，**必须走 GPU** |
| B | 换锐化版 warp shader（3-tap 沿运动方向锐化 + 光流可信度加权，原型 `/tmp/warp_flow_sharp.comp` 已编译通过） | 细节回来、大位移不鬼影 | 层必须接上 RunWarp（当前层 `grep shader/compute` 为空，没有 warp 管线） |
| C | 光流引导上采样：104x60 → 全分辨率用 RGB 引导替代双线性 | 边缘位移误差减半 | 需要新 kernel，GPU 侧 +0.3ms |

**建议顺序：B（只改 shader）→ A 的 GPU 化 → C。**

### 先决条件

当前二进制不加载 `warp_flow_p16.spv`，所以锐化 shader 换了也不生效。要先把 sidecar 回到真正的
patch-16 单输出路径（`RunWarp` + 单 flow），才谈得上提升清晰度。

## 结论

插件/服务终于换成通宵训练的 patch-16 Transformer 光流（之前一直是 11 月的 IFRNet）。

| 项 | 旧 | 新 |
|---|---|---|
| 模型 | IFRNet 112x208 / 240x416 | patch-16 Transformer 0.78M |
| context | `outflowc/flow112_ctx.bin.bin` | `~/npu-fg/fuse/attnflow_p16_ctx.bin`（1.07 MB） |
| 光流输出 | 4 张张量（flow0/flow1/mask/resid） | 单张 1/4 分辨率 NHWC[2]，104x60 |
| GPU 合成 | `warp_fuse_rgba.spv`（4 路输入） | `warp_flow_p16.spv`（单光流 + 双线性上采样 warp） |
| 输入 | 双帧两组张量 [1,240,416,3] | 单一 NHWC [1,240,416,6] = [A RGB, B RGB] |
| 帧配对 | 层每帧送两个 fd | 层只送当前帧，sidecar 自己保存上一帧 |

## 实测（部署 socket 端到端）

```
{"frames":5,"dropped":0,"quantMs":0.88,"inferMs":4.03,"fuseMs":1.67,"copyMs":3.70,"totalMs":10.29}
```

- 单独 NPU 光流（qnnwarp 直跑）：1.33-1.36 ms
- GPU warp（fusetest，416x240）：0.32-0.51 ms
- 端到端含 socket + 量化为 8-10 ms，在 60 Hz 16.7ms 预算内

## 本次改动

### 1. `fuse.cpp`
- 新增 `g_pipeWarp` 第二管线、`makeComputePipeline()`
- `Init()` 签名加 `pszSpvWarp`；预分配第 8 个 buffer
- 描述符布局/池扩到 8 个 binding（0-5 原样、6 scratch/flow、7 warp 输出）
- 新增 `RunWarp()`：只绑 0/1/6/7 四个 binding，`dispatchPipeline(..., outIdx)` 显式指定输出槽
- 修掉两个真 bug：
  - `g_buf[7]` 越界（数组原本只有 7 个）
  - `dispatchPipeline` 尾部硬写 `g_bOutIdx = 6` 把 warp 输出槽覆盖掉
  - `dstBinding = i` 让 flow/输出写到 binding 2/3 而不是 6/7

### 2. `framegen_sidecar.cpp`
- qparams 判定放宽到 ≥1 组（新模型只有 1 组）
- 量化改为 prev 写 0..2、cur 写 3..5 的 6 通道布局；补 10bit 版本
- 新增 `CliState s`：保存 prev8/prev10/结果，单帧输入模型自己配对
- 帧判定改为「尺寸/格式/slot 变化才算新帧」，避免光流恒 0
- 合成走 `Fuse::RunWarp`，回传画布尺寸（416x240）
- spv 路径可用 `FG_SPV_IFRNET` / `FG_SPV_WARP` 覆盖

### 3. `VkLayer_framegen.cpp`
- 删掉写坏的 prev 槽逻辑（原来第一个分支永远 memcpy 当前帧到两槽）
- 只维护一个 memfd 拷当前帧，两个槽都指向它

### 4. 部署
- 二进制：`~/npu-fg/fuse/framegen_sidecar`（root）、`layer/libVkLayer_framegen.so`
- 资产：`attnflow_p16_ctx.bin` / `warp_flow_p16.spv` / `qparams_p16.txt`
- drop-in：`/etc/systemd/system/framegen-sidecar.service.d/60-patch16.conf`
  - 指向 `/run/user/1000/gamescope-framegen.sock`、`/usr/lib64/vela-npu`（与 vela-npu 共用库）
- 服务已 `enable`，层 manifest 已恢复 `~/.local/share/vulkan/implicit_layer.d/VkLayer_framegen.json`
- Decky 插件 `main.py` 路径改到 `~/npu-fg/fuse`，`plugin.json` 描述更新

## 备份

- 旧 sidecar / spv：`~/.config/crush/npu-framegen-p16-deploy-20261204-1115/`
- 旧层：`~/npu-fg/fuse/layer/libVkLayer_framegen.so.bak-20261201-deploy`
- localconfig：`localconfig.vdf.bak-framegen-p16-20261204-1116`

## 回滚

```bash
sudo systemctl disable --now framegen-sidecar.service
cp ~/.config/crush/npu-framegen-p16-deploy-20261204-1115/framegen_sidecar ~/npu-fg/fuse/
sudo rm /etc/systemd/system/framegen-sidecar.service.d/60-patch16.conf
sudo systemctl daemon-reload
mv ~/.local/share/vulkan/implicit_layer.d/VkLayer_framegen.json{,.off}
cp ~/.local/share/Steam/userdata/<steamid>/config/localconfig.vdf.bak-framegen-p16-20261204-1116 \
   ~/.local/share/Steam/userdata/<steamid>/config/localconfig.vdf
```

## 待实测

- 游戏内真实链路（终末地）是否 60→120 帧、有无鬼影/边缘抖动
- `RunWarp` 用 416x240 画布：1080p 输出时 layer 的常驻纹理是 416x240 吗（若层按 present 尺寸建纹理会不匹配，需再核）
- 与 Vela FSR4/FrameGen 同开时的 DSP 抢占

## 复测（2026-12-04 16:40）：inferMs 4.03 是冷启动假象

| 测量 | 值 | 说明 |
|---|---|---|
| 部署记录里的 `inferMs` | 4.03 ms | **只有 5 帧**，含 HTP 首次唤醒/页面错误 |
| fg_daemon 稳态 infer（5000 次） | **avg 1.25 ms / max 2.84 ms** | 与 qnnbench 的 1.28-1.30ms 一致 |
| fg_daemon client roundtrip | **avg 2.18 ms / best 1.96 ms（5000 次）** | 含 socket IPC + 输出回传 |
| 16ms 间隔（模拟 60fps） | avg 2.46 ms / best 1.29 ms | HTP 空闲唤醒约 +1.2ms |
| 8ms 间隔（模拟 120fps） | avg 1.40 ms / best 1.34 ms | |

ctx 文件与原始构建产物 **md5 完全一致**（`116a13ab...`），模型无差异。

结论：**稳态 NPU 光流 1.25ms，端到端（IPC）2.18ms，60fps 节奏下约 2.5ms**——
部署记录里的 10.29ms 是 5 帧冷测加 quantization/fuse/copy 各自计时之和，不代表稳态。
