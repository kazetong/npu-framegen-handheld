# gamescope 插帧性能排查记录（2026-11-26）

## 结论：真 warp 路径会稳定掉到 48 FPS，根因已定位到具体调用

### 实测矩阵（1280x720 输出，1920x993 实际 framebuffer）

| 配置 | 帧率 | 说明 |
|---|---|---|
| 关闭 framegen | 59.8 | 基线 |
| 开启 + 混合路径（mode 0） | 59.8 | 无额外 submit |
| 开启 + warp（mode 1），无 sidecar | 59.8 | mode 1 不触发，走混合 |
| 开启 + warp + sidecar，`SKIP_READBACK` | **59.8** | 关键对照：不做回读就没事 |
| 开启 + warp + sidecar，完整 | **48.0** | 回读一开就掉 |

### 二分定位（用 `GAMESCOPE_FRAMEGEN_STOP_AT`）

| 停在哪一步 | 帧率 |
|---|---|
| 只创建 readback 纹理（`tex`） | 59.8 ✅ |
| + blit 到该纹理（`blit`） | 59.8 ✅ |
| + `copyImageToBuffer` 拷回 host | **48.0** ❌ |

**唯一元凶：`vkCmdCopyImageToBuffer`。**

### 已排除的假设

- ❌ GPU 算力不够：独立 benchmark（`warp_bench`）同逻辑 416x240 只要 **0.17ms**，
  按像素外推 1920x993 约 5.75ms，60Hz 预算够
- ❌ 上传慢：4 张张量纹理上传 + 反量化实测 **0.25ms**
- ❌ submit 本身慢：`vkQueueSubmit` 平均 **0.05ms**
- ❌ 回读频率：把间隔从 30ms 放宽到 250ms、甚至只做一次，**都还是 48 FPS**
  → 是一次性状态污染，不是累积开销
- ❌ 截图纹理会话池（`vulkan_acquire_screenshot_texture` 的 LINEAR tiling）：
  改成自建 OPTIMAL 纹理后**仍是 48 FPS**
- ❌ 多次 submit：把 blit 和 copy 合进同一个命令缓冲，**仍是 48 FPS**

### 修正：更细的二分（2026-11-26 二次排查）

前面把锅放在 `copyImageToBuffer` 上是不准确的，重新二分结果：

| 停止点 | 帧率 |
|---|---|
| `STOP_AT=tex`（只建纹理） | 59.8 |
| `STOP_AT=bufonly`（+ staging buffer 创建） | 59.8 |
| `STOP_AT=blit`（+ blit 到该纹理） | 59.8 |
| blit 后 `submit` 但**不** `wait` | 59.8 |
| blit 后 `submit` + `wait` | **48.0** |
| 完整回读（copy + 异步提交） | **48.0** |
| `GAMESCOPE_FRAMEGEN_SKIP_READBACK=1` | 59.8 |
| `GAMESCOPE_FRAMEGEN_READBACK_COUNT=0`（一次都不做） | 59.8 |
| 回读 ≥1 次 | **48.0** |

结论收敛为：
1. 单次 `g_device.wait()` 会掉帧 —— 但去掉 wait 后仍掉，说明还有别的
2. **只要回读路径执行过至少一次**，就永久降到 48fps（重复测量稳定复现）
3. 回读频率无关（500ms 一次也是 48）→ 一次性状态污染

### 最终定位（2026-11-26 第三次排查，根因确定）

在把回读改成 **dma-buf 零拷贝**（`bExportable` 纹理 + `vkGetMemoryFdKHR`，sidecar 直接 mmap）
之后重新二分，结果非常干净：

| 配置 | 帧率 |
|---|---|
| `SKIP_READBACK`（完全不进这段） | **59.8** |
| `SKIP_BLIT`（跳过历史槽 blit，仍走导出） | **48.6** |
| `SKIP_EXPORT`（建普通纹理，不导出） | **60.0** |
| 完整 dma-buf 零拷贝 | **48.0** |

**根因：Vulkan 纹理创建时带 `bExportable = true`（即 `VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT`）。**

只要创建过一张可导出的 dma-buf 纹理，gamescope 的呈现帧率就从 60 永久掉到 48。
与是否真的读数据、读多少、多久读一次**完全无关**——是驱动层面的全局状态变化。

推测机制：Adreno 驱动遇到 external memory 纹理时，会禁用 UBWC（带宽压缩）
或切到不同的内存分配策略，进而影响整个进程的 GPU 内存路径。
这解释了为什么之前所有「少做事」的优化都无效。

### 绕过方案

既然 `bExportable` 纹理是毒药，零拷贝就得换个来源：
1. **直接导出游戏自己的纹理**（客户端给的 dma-buf 本来就来自外部进程，
   但如果纹理是 gamescope 自己 import 的，也需要 exportable 才能再导出）
2. **让 sidecar 自己抓帧**（PipeWire / gamescope 的 capture 接口），不经过 Vulkan 纹理
3. 接受一次性的 48fps 状态（性能损失 20%）

### 真正根因（第四次排查，最终）

前面把锅给 `bExportable` 也是错的——改成「直接用游戏纹理的原始 fd」后仍然 48fps。
最后一次干净二分：

| 配置 | 帧率 |
|---|---|
| `SKIP_READBACK`（不进这段） | 59.8 |
| `NO_SUBMIT`（拿到 fd 但不发给 sidecar） | **59.9** |
| `DUP_ONLY`（只 dup 系统调用） | **59.8** |
| sidecar 收到 fd 但 `FG_NOMAP=1`（不 mmap） | **60.0** |
| sidecar 正常 mmap 并读取 | **48.0** |

**根因：有其他进程 mmap 游戏纹理的 dma-buf 并持续读取。**
一旦外部进程（NPU sidecar）映射并访问这块 GPU 内存，Adreno 就把整机呈现从 60 降到 48。
与「谁创建的纹理」无关，与读取频率无关（100ms 一次也一样），与 unmap 时机无关
（每轮用完立即 unmap 仍然掉）。

原因推测：跨进程访问 GPU 内存会让驱动放弃 UBWC 压缩或加缓存一致性屏障，
代价分摊到所有 GPU 操作上。

**这意味着**：任何「把游戏画面以 dma-buf 形式交给外部进程处理」的方案
在这台机器上都会掉 20% 帧率。这是硬件/驱动层面的约束，不是实现问题。

### 推测（未验证）

回读路径第一次执行时，某种资源（host-visible buffer 的映射、或 Adreno 的
readback 通道）被建立后，gamescope 的呈现节奏就永久改变。可能与
`CVulkanDevice` 的 timeline semaphore 队列复用（24 个描述符集槽）或
Adreno 驱动的内存映射策略有关。

**注意**：早期测到的「回读一次 = 60fps」是测量窗口包含启动期的假象，
用 2000ms 间隔 + 累计计数复测后稳定为 48fps。

## 后续可能的突破方向

1. **完全不用 GPU 回读**：让 sidecar 直接用自己的 QNN 输入缓冲做缩放，
   gamescope 只通过 `VK_EXT_external_memory_dma_buf` 导出游戏纹理的 fd，
   NPU 那边 mmap 读取（零拷贝）。这是最初方案 A 的设计，绕开所有拷贝。
2. **单独线程 + 独立 VkDevice**：把插帧的所有 GPU 操作放到另一个 VkDevice
   上，和 gamescope 的主队列彻底隔离。
3. **接受 48 FPS 换画质**，仅在帧率有余量的场景开启。
4. 放弃 GPU 回读，改用 **CPU blit**（游戏画面通常是 300x300~1280x720，
   `vkCmdCopyImageToBuffer` 换成 `vkMapMemory` + shader 写 SSBO 再读）。

## 当前可用状态

- `GAMESCOPE_FRAMEGEN=1`（默认混合）→ **59.8 FPS，稳定**
- `GAMESCOPE_FRAMEGEN=1 GAMESCOPE_FRAMEGEN_WARP=1` → 真 warp，48 FPS
- 环境变量汇总：
  - `GAMESCOPE_FRAMEGEN_SOCKET=/path` 连接 sidecar
  - `GAMESCOPE_FRAMEGEN_WARP=1` 启用真 warp（默认关闭）
  - `GAMESCOPE_FRAMEGEN_INTERVAL=N` 每 N 帧做一次 warp（默认 4）
  - `GAMESCOPE_FRAMEGEN_READBACK_MS=N` 回读间隔（默认 100）
  - `GAMESCOPE_FRAMEGEN_SKIP_READBACK=1` / `SKIP_BLIT=1` / `SKIP_STORE=1` 诊断用


---

## 第五次审视：用 Vela 层做对照（2026-11-26，重要转折）

**关键对照实验**：本机已装的 Vela NPU 层（`libVkLayer_VELA_npu.so`）
做的事情和我们完全同类——`dma-buf import on`，把游戏纹理交给
`fsr4npud` daemon 在 NPU 上跑 FSR 4 超分。

```bash
VELA_NPU=1 ./gamescope --backend=wayland -W 1280 -H 720 -- glxgears
```

结果：
```
Vela NPU layer: loaded v26
[vela-npu ...] device created (layer build 26): dma-buf import on
301 frames in 5.0 seconds = 60.117 FPS
299 frames in 5.0 seconds = 59.794 FPS
```

**60 FPS，完全不掉。** NPU 确实在工作。

### 这推翻了前面的"硬件约束"结论

之前说「跨进程 mmap 游戏 dma-buf 必掉 20%」是**错的**。
Vela 用同样的机制，帧率纹丝不动。

### 真正的差距在哪里

| 维度 | Vela 层 | 我们的 sidecar |
|---|---|---|
| 挂载位置 | **游戏进程内的 Vulkan 层** | gamescope 合成线程 |
| dma-buf 导入 | 一次，常驻 daemon 侧 | 每帧重新传 fd、重新 mmap |
| 同步 | `VK_KHR_external_semaphore` + **sync_file** | unix socket 往返 |
| 结果回传 | 直接写回 GPU 纹理 | 4 个 fd 回传 + CPU 反量化 |
| 阻塞 | 完全异步 pipeline | 有同步点 |

所以之前的掉帧是**实现层面的问题**（频繁传 fd / mmap / socket 往返），
而不是 dma-buf 机制本身不可行。

### 正确做法（后续方向）

照 Vela 的路子重写：
1. **放到游戏进程的 Vulkan 层**，不进 gamescope 合成线程
2. **fd 只传一次**，sidecar 常驻持有并缓存映射
3. **用 external semaphore + sync_file** 同步，不用 socket 往返
4. **输出直接写回游戏画面纹理**，不往回传

这条路已经有现成的成功样板，工程量可控。
