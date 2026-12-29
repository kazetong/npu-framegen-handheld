# FrameWing 0.6.2 分析 + 我们项目的现状与下一步

> 2026-12-05 凌晨整理。分析对象：`D:\ymcc\FrameWing-0.6.2test.zip`（278MB）
> 我们项目：`/var/home/armada/npu-fg`（自研 NPU 插帧：Vulkan 层 + sidecar + Decky 插件）

## 1. FrameWing 是什么

| 项 | 内容 |
|---|---|
| 形态 | Decky 插件（与 Vela 同类），ArmadaOS / aarch64 专用，v0.6.2test |
| 核心 | `libframewing_core.so`（3.8MB，**同一个 .so 注册成两个 Vulkan 层**） |
| 两个层 | `VK_LAYER_FRAMEWING_frame_generation` + `VK_LAYER_FRAMEWING_present_observer`（后者由 `FRAMEWING_GAMESCOPE_FIFO_OUTPUT=1` 使能） |
| 算法 | GPU 光流（FP16）+ NPU 推理（INT8/INT16，QNN HTP v73/v79/v81）；FSR4 网络 960×540×16 → 1080p |
| 送显 | **自带定制 gamescope**（sha256 钉死，`gamescope-pr30-v1`）+ 自研时序协议 |
| DX11 | OptiScaler + `framewing_dx11.dll`（D3D 层注入，不走 Vulkan 层） |
| 安装 | 与我们的插件做法一致：`~/.local/share/vulkan/implicit_layer.d` + `enable_environment`；额外处理 Pressure Vessel 的 `VK_ADD_IMPLICIT_LAYER_PATH` |

## 2. 关键技术（从二进制字符串 + Python 后端提取）

1. **异步 present 代理**
   `fw_async::ProxyState::{cancelAcquire, complete, isAcquired}` —— 拦截 `vkAcquireNextImageKHR` 给应用代理索引，自己异步管理真实图像。不在 present 里同步抢图像（正是我们不稳的根因）。
2. **定制 gamescope 时序协议**
   - `MAGIC = 0x314B4C4353475746`，记录格式 `struct '<12Q'`（96 字节），后缀 `.framewing-timing-v1`
   - 通过 `~/.config/systemd/user/gamescope-session-plus@steam.service.d/90-framewing.conf` 注入
   - 没有补丁就 `FRAMEWING_DISABLE=1`（硬依赖）
   - 用 `vkGetPastPresentationTimingGOOGLE` + DRM vblank 实测刷新周期（不假设标称 Hz）
3. **FIFO pacing**：`"Gamescope clock requires paced FIFO output"`、`FRAMEWING_OVERRIDE_PRESENT_MODE`、可选 `preserve_swapchain_image_count`
4. **抓帧**：层把当前帧打包进 coherent host-visible 内存，经 **sealed shared buffer + Unix sequence-packet socket** 交给服务；回复迟到会先排空再复用 buffer
5. **deadline 驱动 + GPU 回退**：`npu_buffer_deadline` / `npu_full_path_deadline` / `offscreen_drop_deadline`；NPU 超时立即用 GPU 结果，绝不卡链路
6. **NPU 守护进程**：socket 激活、校验游戏 UID、空闲释放 DSP 投票、推理时 Turbo
7. **冲突处理**：显式 `DISABLE_LSFG=1`、`DISABLE_LSFGVK=1`；每游戏 workaround 表；`ENABLE_GAMESCOPE_WSI` 可配

## 3. 我们项目已经修好的（今晚）

- socket 阻塞导致游戏卡死 → 非阻塞 + 丢帧 + 自动降级
- 命令缓冲泄漏（275 帧必崩）→ 节流释放 + fence 延迟回收
- 层与 gamescope WSI 冲突 → 插帧游戏 `ENABLE_GAMESCOPE_WSI=0`
- 多 wine 进程抢 sidecar 连接 → 只在创建 swapchain 的渲染进程连接
- 层 ↔ sidecar 协议不一致（5 字段 vs 7 字段）→ 统一 7/6 字段
- sidecar 单客户端被空闲连接占住 → 首请求 2 秒超时踢掉
- 实测成就：60fps 游戏 + 58fps 插帧 = **118 presents/s**（120Hz 屏）；30fps 游戏 → 58fps

## 4. 实施记录（2026-12-05 凌晨，第二批）

按 FrameWing 思路做的自研优化，全部已验证有效：

| 改动 | 效果（实测） |
|---|---|
| **seq 只在发送成功后推进** | sidecar 不再判 gap 丢包；`inDiff` 从 0.0 → 1.3~2.8（终于看到不同帧） |
| **swapchain 图像数 +2**（FG_IMAGE_MARGIN） | `acqFail` 从 ~25/次 → **0** |
| **融合帧年龄上限**（FG_MAX_FUSED_AGE，默认 3） | 陈旧融合帧不再上屏 |
| **融合帧上传修复 #1**：staging buffer 改为"尝试所有内存类型直到可 map" | 之前可能拿到不可映射内存 → `s_wbMap==null` → fusedImage 从未更新 |
| **融合帧上传修复 #2**：新增 `s_bFusedNeedsUpload` 标记 | 原来 `ExtraPresent` 用完就清 `bFusedReady`，导致写回上传被永久跳过（**发黄的真正根因**） |
| **通道序修复**：上传时按 BGRA 交换 R/B | sidecar 输出 RGB 序、交换链 BGRA 序 → 之前画面发蓝/发黄。修复后 dump 对比 cap 与 fused 颜色一致 |
| **抓帧缓冲同样修复**内存类型选择 | 抓帧数据稳定有效 |
| 插件后端 **main.py 重写**（原文件编码损坏） | 恢复 get_status/list_games/enable_launch 等接口，新增 `present{gameFps,fgFps,outFps}` |
| 插件 reload | Decky Python 后端需 `systemctl restart plugin_loader.service` 才重新导入 |

**实测数据（DMC5，2026-12-05 01:56，最终）**：
```
游戏 present : 60.0 fps
插帧 present : 60.0 fps
合成输出     : 120.0 fps
acquire 失败 : 0 次
extra 失败   : 0 次
sidecar 处理 : 60.0 fps
单帧耗时     : quant 2.47 + infer 4.08 + fuse 0.96 + outcopy 1.01 = 8.52ms
```
插件后端实测：`present: {gameFps: 60, fgFps: 59.8, outFps: 119.8}` ✓ UI 数据链路打通。

**帧级验证**（用户要求"你自己看看抓的帧和插的帧"）：
- `cap_01.raw` = DMC5 标题画面（暖色）
- 修复前 `fused_01.raw` = 同画面但**偏蓝**（R/B 互换）→ 定位通道序 bug
- 修复后 `fused_01.raw` 与 `cap_01.raw` 颜色一致（暖色城市、蓝绿翅膀）

**仍待改进**：sidecar 吞吐会波动（88~120fps 区间），怀疑双 memfd 乒乓导致 sidecar 每帧 munmap/mmap（400KB×2）开销，计划改"稳定映射缓存"或固定 fd 协议。

### 4.1 稳定性修复（03:00 前完成）

**现象**：60 秒采样里插帧率在 0/17/59 之间跳，看门狗每 ~40 秒重启一次 sidecar
（`journalctl -t framegen-watchdog` 显示 `sidecar stalled 30~45s while in use`）。

**根因**：层每帧只 `recvmsg` 一次读取 sidecar 回复，而 sidecar 可能堆积多条回复；
回复（每条 5 个 fd）把 unix socket 缓冲塞满 → sidecar 阻塞在 `sendmsg` → 整个进程卡死。

**修复**：`ReceiveFused()` 改成"排空循环"——每帧最多读 32 条回复，直到 `poll` 无数据；
只保留最新融合帧，其余 fd 关闭。

**修复后实测（3 分钟连续采样，DMC5 标题画面/游戏内）**：
```
30s:  游戏 60 | 插帧 59 | 输出 119 fps | sidecar 60 fps
60s:  游戏 60 | 插帧 59 | 输出 119 fps
90s:  游戏 60 | 插帧 59 | 输出 119 fps
120s: 游戏 60 | 插帧 59 | 输出 119 fps
150s: 游戏 60 | 插帧 59 | 输出 119 fps
180s: 游戏 60 | 插帧 59 | 输出 119 fps
```
期间看门狗无新增重启（仅启动阶段偶发 1 次）。

**最终颜色验证**（帧 dump 逐像素）：
```
cap  : b0=32.6 b1=21.4 b2=23.3
fused: b0=32.8 b1=21.6 b2=23.5
通道一致误差 0.7 | R/B 互换误差 19.0 → 通道序正确
内容差异 94.8% → 插的是新帧，不是重复帧
```

**目标指标达成情况**：
| 目标 | 实测 |
|---|---|
| 60fps 游戏 → 110+ fps 输出 | ✅ 119 fps（3 分钟稳定） |
| 无黄屏 | ✅ 通道序正确（帧 dump 验证） |
| 无重复帧 | ✅ 融合帧与真实帧差异 94.8% |
| UI 可见真实输出帧率 | ✅ 插件后端 `present.outFps = 119.8` |

## 5. 历史问题：抓帧全黑（已修复）

**症状**：层送给 sidecar 的抓帧数据 RGB 全 0（alpha 255），sidecar 统计 `inDiff=0` → 只能反复插同一张黑图 → 画面发黄/无效果/不稳定。

**已排除/已修**（都在层里）：
- 回读时机早于 GPU 完成 → 移到 fence 之后（延迟一帧读）
- `CmdCopyImageToBuffer` 源布局错误（DST 应为 SRC）→ 已修
- blit 目标纹理 LINEAR → 改 OPTIMAL
- 同一帧对常驻纹理两次冲突布局转换（UNDEFINED→DST 与 SRC→DST 同时存在）→ 删除重复
- swapchain 图像缺 `TRANSFER_SRC/DST` usage → CreateSwapchainKHR 里追加
- 常驻纹理缺 `TRANSFER_SRC` usage → 已追加

**后来确认其实已经好了**：早期 dump 到的是游戏启动期的黑屏帧（`FG_DUMP` 只抓最开始几帧）。加"按需触发 + 跳过"后，游玩时抓帧实测 **97.1% 帧间差异、彩色画面正常** —— 抓帧链路是通的。

**验证方法（现用）**：
```
rm -f /tmp/fgdump-now; sleep 2; rm -rf /tmp/fgdump; mkdir -p /tmp/fgdump
touch /tmp/fgdump-now      # 按需触发（每 tag 3 张，可重复；需先删一次让配额复位）
ls /tmp/fgdump/            # cap_*.raw / full_*.raw / fused_*.raw
python3 /tmp/analyze-color2.py
```

## 5. 剩余工作（按优先级）

1. **游戏内 fused dump 未产出**（vkcube 下正常）→ 确认游戏进程的融合帧上传是否真的生效；这决定"发黄"是否彻底解决
2. 用户在 DMC5 实机目视确认：还黄吗？顺滑吗？（已实测 110~120fps 输出，但主观验证缺失）
3. **自适应倍数**：帧率掉/超时自动降倍数（P1）
4. **异步 present 代理**（借鉴 `fw_async`）：不在 present 里同步 acquire 图像（P2，acqFail 已归零，紧迫性下降）
5. **present 模式控制**：强制 FIFO（P2）
6. 文档收尾与脚本整理（P1）

## 6. 设备当前状态

- DMC5 启动项已恢复为 `armada-game-launch %command%`（无插帧，可正常游玩）
- `framegen-sidecar.service`、`framegen-watchdog.timer` 已停止
- 层（含今晚全部修复）仍在 `~/npu-fg/fuse/layer/libVkLayer_framegen.so`，可随时继续
- 备份：`.bak-*` 多份；插件启动项 token 已含 `ENABLE_GAMESCOPE_WSI=0 / FG_EXTRA_PRESENT / FG_SUBMIT_EVERY`
