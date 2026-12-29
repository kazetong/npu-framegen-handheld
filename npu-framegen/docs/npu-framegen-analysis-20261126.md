# NPU 插帧三项排查：写回闪烁 / extra present / 400KB 回传

> 只读分析，未改设备。代码基线：`~/npu-fg/refs/vkShade/src/hooks/hooks_swapchain.cpp`、
> `~/npu-fg/fuse/framegen_sidecar.cpp`、`~/npu-fg/fuse/fuse.cpp`。

---

## 1. 替换写回闪烁

### 根因（按确定度排序）

**A. 层自己往 present 用的队列里插了一次 QueueSubmit —— 这是主因（确定）**

`TryReplaceFused()` 在 `QueuePresentKHR` 里做的事：

```cpp
QueueSubmit(queue, 1, &si, g_capFence);          // hooks_swapchain.cpp:268
WaitForFences(dev2, 1, &g_capFence, VK_TRUE, 500ms);
```

问题有三：

1. **没有信号量排序**。命令缓冲里既没有 `pWaitSemaphores` 等游戏的 render-finished 信号量，也没有
   `pSignalSemaphores` 去通知 `pPresentInfo->pWaitSemaphores`。等于在 GPU 时间线上硬插一刀。
2. **和 `runtime.render()` 抢同一个队列**（`runtime.cpp:275` 无信号量提交）。`render()` 不等待就返回，
   它的 blit 还在跑，紧接着我们这条 copy-to-image 就冲进去写同一张 swapchain image。
3. 超时 500ms，超了就照样 present —— 一帧「写了一半 / 没等到」的画面直接上屏。

表现就是「游戏画面 ↔ 纯色」交替：纯色那几帧正是被我们插进去的 submit 打断、或者 barrier 出错导致的
内容丢失（未定义内容 + 部分驱动会给零/垃圾页）。

**B. oldLayout 断言是假的（确定，代码层）**

```cpp
bar[1].oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;   // :234
bar[0].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;         // :230  s_fused 每帧都当 UNDEFINED
```

- `dstImg` 此时 **刚刚** 被 `runtime.render()` 转成 `PRESENT_SRC_KHR`（`runtime.cpp:264`），
  而且状态就记在 `VulkanImage::m_currentLayout` 里 —— 直接用它，别硬编码。
- `s_fused` 每帧写 `UNDEFINED → TRANSFER_DST`，等于每帧丢弃内容。配合 A 的时序，读到旧内容/垃圾很正常。
  它应该是 **持久状态**：第一次 `UNDEFINED→TRANSFER_DST`，之后每帧 `TRANSFER_DST→TRANSFER_DST`（只换 access），
  或者干脆换成 `TRANSFER_DST→TRANSFER_SRC→TRANSFER_DST` 的循环。

**C. 两个 fence 共用一个 `VkCommandBuffer`（确定）**

`g_capCmd` 同时被抓帧路径（`:342`）和写回路径（`:224`）用。虽然 `WaitForFences` 串起来后不会并发，
但一旦 A 修成异步、或某次 wait 超时，就会踩到「命令缓冲仍在 pending 时 Reset」。要拆成两个 CB / 两个 fence。

**D. 没接 vkShade 的 GUI 通道（次要，观感上也像「闪」）**

`TryReplaceFused()` 在 `runtime.render()` **之后** 执行，而且走的是「另起一个 submit」，
vkShade 那条 `readImage → swapchainImage` 的 blit 里还夹着 ImGui 的 `CmdBeginRendering`。
写回图直接盖上去，等于把 ImGui 层和 effect 层一起抹掉又补了一刀 —— 开 GUI 时必然花。

**E. 不是根因但值得记一笔**：格式。`s_fused` 硬编码 `R8G8B8A8_UNORM`，swapchain 若是 `B8G8R8A8_*`
或者 sRGB 变体，`vkCmdBlitImage` 的颜色空间转换会偏色，但不会闪。

### 安全修法

**结论：不要「覆盖」，要「在 render 之前、用同一个 submit 写进去」。**

最小改动路线（改动面 ~40 行，全在 `TryReplaceFused` 与 `render` 之间）：

1. **把写回搬进 `runtime.render()` 的同一个命令缓冲**，位置在 `readImage->blit_to(swapchainImage)` 之后、
   `transition_layout(PRESENT_SRC_KHR)` 之前：
   ```
   staging(buffer) --CmdCopyBufferToImage--> s_fused
   s_fused --CmdBlitImage--> swapchainImage   (已经是 TRANSFER_DST 了，不用再转)
   ```
   好处：
   - 天然被 render 的信号量/fence 排序，不会跟游戏 present 抢；
   - swapchain 的 layout 由 `VulkanImage::m_currentLayout` 自己维护，不用猜；
   - ImGui 在 framegen 之后再画（或干脆本帧跳过），不会花。
2. **`s_fused` 的 layout 状态持久化**：在 `TargetDesc` 里加一个 `VkImageLayout fusedLayout`，
   第一次 UNDEFINED→TRANSFER_DST，之后同 layout 只换 access mask（`src=TRANSFER_WRITE`,
   `dst=TRANSFER_READ`）。
3. **staging buffer 双缓冲 + 帧号**：当前是「非 pooled 输出、每帧 memcpy 到唯一 staging」。
   改成 N=2 的 ring，用 `frameCounter % 2` 索引，避免「上一帧的 copy 还没跑完就被覆盖」。
4. **`pWaitSemaphores` 一定要透传**：如果还是坚持在 present 里插 submit，那至少
   `si.pWaitSemaphores = pPresentInfo->pWaitSemaphores`，`si.pSignalSemaphores` 用一个新信号量再喂给
   `pPresentInfo`。但这只是打补丁，首选仍是 (1)。
5. **sRGB 对齐**：`s_fused` 的格式取 `rt.format()` 对应的 UNORM 版本（B8G8R8A8 → B8G8R8A8_UNORM），
   不做隐式转换。

**风险**：把 blit 塞进 vkShade 的 render 链，等于让 vkShade 的「effect 后处理」需要选在 framegen 之前还是之后。
建议先固定成「effect 先、framegen 最后」，GUI 单独一个开关（framegen 打开时 GUI 暂停绘制一帧，或让 GUI 自己
走独立 swapchain 通路 —— 后者是 vkShade 本身的设计问题，不归我们）。

---

## 2. Extra present（参考 lsfg-vk）

### lsfg-vk 的实际做法（源码级）

| 步骤 | 位置 | 做法 |
|---|---|---|
| 改 create info | `swapchain.cpp → context_ModifySwapchainCreateInfo` | `imageUsage \|= TRANSFER_SRC\|DST`；`presentMode = FIFO`；**`minImageCount += multiplier`** |
| present 钩子 | `entrypoint.cpp → myvkQueuePresentKHR` | **不转发原 present**，全部交给 `Swapchain::present()` |
| 抓真帧 | `swapchain.cpp → present()` (c) | blit 真图像 → `sourceImage`，提交时 **等 app 的 waitSemaphores、signal 共享 timeline semaphore** |
| 插帧循环 | (d) | 每个生成帧：`vkAcquireNextImageKHR` 拿 **新 image** → blit → 等本 pass acquireSemaphore + 上一 pass 的 postCopySemaphore → 信号两个 postCopySemaphore → `vkQueuePresentKHR` |
| 最后 | (e) | **真帧最后 present**，等上一 pass 的 postCopySemaphore |
| 时序 | `presentMode=FIFO` + 多图 | 不开新线程、不 sleep，靠 FIFO 让每个 present 吃一个 VBlank |

关键点：**每张插帧都 acquire 一个全新的 swapchain image，绝不重复 present 同一张。**

### 我们的最小可行实现

前提：`refs/vkShade` 的 `CreateSwapchainKHR` 已经改了 `imageUsage` + `TRANSFER_SRC/DST`（`hooks_swapchain.cpp:49`
确实加了），只差 `minImageCount` 和 present 钩子的重写。

**M1. 扩容 + 强制 FIFO（10 行）**
```cpp
modifiedCreateInfo.minImageCount += 1;            // 2x 生成用一个额外图足够
// 记录 app 原始 presentMode，present 时再决定；Create 时不要强改，避免应用侧时序错乱
```

**M2. 重写 present（核心，~120 行）**
```cpp
VkResult vkShade_QueuePresentKHR(VkQueue q, const VkPresentInfoKHR* pi) {
  // 1. 抓帧（现有 blit 逻辑保留，但只做「blit 到 416x240 capImage」）
  // 2. IPC 只做「提交 + 取上一轮结果」（不再同步等；见下）
  // 3. 若有 fused[frameIdx-1]：
  //      VkSemaphore acq; vkAcquireNextImageKHR(dev, sc, UINT64_MAX, acq, ..., &idx2);
  //      cmd: blit(s_fused_prev → scImages[idx2]); layout → PRESENT_SRC
  //      submit: wait = {acq}, signal = {pres}; (指令放进已有 vkShade 的 m_fence 之外，独立 fence)
  //      VkPresentInfoKHR p2{ sType, swapchainCount=1, pSwapchains=&sc, pWaitSemaphores=&pres,
  //                           pImageIndices=&idx2, pResults=nullptr };
  //      dispatch.QueuePresentKHR(q, &p2);
  //      ++extraDone[idx2]
  // 4. 原帧：pWaitSemaphores 追加我们刚 signal 的 sem，保证插帧先上屏
  // 5. 再做原来的 runtime.render() + 原 present
}
```
**M3. 图像泄漏防护（必须）**
- `swapchainCount` / `imageCount` 变了（resize/`OUT_OF_DATE`）就 `vkDeviceWaitIdle` 并丢弃所有临时 sem/fence。
- 每次 acquire 若返回 `VK_ERROR_OUT_OF_DATE_KHR`，本次直接跳过插帧路径、只 present 原帧。
- 用 **`VkSwapchainPresentFenceInfoEXT`**（`KHR_present_id`/`EXT_swapchain_maintenance1`）或自己维护一个「本 image 的 extraPresent 计数器」，
  和 `GetSwapchainImagesKHR` 返回的 `imageCount` 对齐 —— **不要在 swapchain 里用「同一 image 二次 present」**，这是 lsfg-vk 没做的事，也是 WSI 语义雷区。

**M4. 队列 family 匹配**
- `VkQueue` 可能来自 `queueFamilyIndex` 不同的 family（游戏常用 1 个 graphics+present family，但 Proton 下不是保证）。
  在 `GetDeviceQueue2` 钩子里按 `VK_QUEUE_GRAPHICS_BIT` 记录一下每个 `queueFamilyIndex`；
  blit 提交用 **present 所在 family** 的 queue（`thisDevice.queue` 本来就是，`GetDeviceQueue` 已经拿到）。
- 插帧 blit 不需要新 render pass，只需 `TRANSFER` 能力，**present family 必须支持 `VK_QUEUE_TRANSFER_BIT`**；
  若游戏选的 present family 不支持（罕见），退回「只在 render 里画、不额外 present」。

**M5. 帧节奏**
- 游戏 30fps → 我们每个游戏帧多 present 1 次（2x）；60fps 目标 60Hz 屏时 **多出来的 present 会被 FIFO 吸收/丢**，
  所以和 lsfg-vk 一样 **只做强 FIFO、不做真 pacing**。真要 60→120，需要 `VK_EXT_latency_surface_control` 或自建 present loop，不在本轮范围。
- 现成的 `GAMESCOPE_FRAMEGEN_WARP` 侧不用动，它只影响合成，和 present 次数正交。

**风险清单**
- 插帧数量 > `minImageCount+1` 会触发 `VK_ERROR_OUT_OF_DATE_KHR` → 一帧切回不插帧，观感 = 卡一下，不崩。
- 层里额外 present 会增加 present queue 压力，Adreno 上每帧一次额外 submit 大概 **+0.2~0.4ms CPU**（需实测）。
- 和 vkShade 的 `m_fence` 完全独立的 fence 生命周期要小心，切 device 丢 swapchain 的路径上要 `WaitIdle`。

---

## 3. 400KB raw 回传吞吐

### 现状拆解（framegen_sidecar.cpp）

```
[3] fused.map ← memcpy(Fuse::OutPtr(), 399360)        // :608  GPU 可读内存 → dma-buf，~0.3ms
[4] sendFds(cli, rep, allFds)                          // :630  header + 5 个 fd
[5] while(...) send(cli, fp + done, total - done)      // :636-641  ~400KB 正文
[6] layer: while(...) recv(s_sock, g_fusedData+got)    // hooks_swapchain.cpp:443-447
[7] layer: memcpy(s_stageMap, g_fusedData, 399360)     // :215
```

实测 copy 10-27ms。三个叠加的浪费：

1. **多一次 CPU 拷贝**：`Fuse::OutPtr()`（`g_map[6]`，可直接映射的 GPU 内存）→ sidecar 的 dma-buf → socket → layer 的 `g_fusedData[]` → staging buffer。`s_fused` 已经是 dma-buf 了，**它自己就能被 layer 直接 import**。
2. **整个 400KB 走 socket**，在游戏帧内跑；`SO_RCVTIMEO=3ms` 卡住 present 线程，只要超过 3ms 就「超时→重连」，重连期间画面回退，观感像闪。
3. **fd 每个回复 5 个**，每次都要 `close`，但 layer 其实只用到 `fused` 那一份。

### 方案（按性价比排序）

**方案 A（推荐，最小）：让 layer 直接 import `fused.fd` 的 dma-buf，200 行内的改动量 → 0**

现在 layer 拿到 fd 直接 `close` 了（`hooks_swapchain.cpp:436`）。改成：

1. sidecar 只回 1 个 fd（fused 的 dma-buf）—— 已有 `allFds` 通道。
2. layer 用 `vkImportFenceFdKHR` / 或者更简单的：用 **`VkPhysicalDeviceMemoryProperties` 找到
   `HOST_VISIBLE|HOST_CACHED` 的内存**，把 dma-buf 映射进来，直接 `vkCmdCopyBufferToImage` 到 `s_fused`（GPU 侧拷贝，不需要 staging memcpy）。
3. 同步：`DMA_BUF_IOCTL_SYNC`（sidecar 端 `bufSync` 已在用）→ layer 端 import 后同样 sync。
   - 更稳：sidecar 在 fused buffer 上 **attach 一个 `VK_EXT_external_memory_fd`-based semaphore**，但这是我们 level 2（见 2 号任务）。

**方案 B（如果 A 的 import 又遇到 Adreno 坑）：`memfd` + `mmap` 共享一块 400KB**

```cpp
// sidecar（一次性建，常驻）
int g_mfd = memfd_create("fg_fused", MFD_CLOEXEC);
ftruncate(g_mfd, 399360);
void* g_mp = mmap(nullptr, 399360, PROT_READ|PROT_WRITE, MAP_SHARED, g_mfd, 0);
// 每帧：memcpy(g_mp, Fuse::OutPtr(), 399360);  // 还是 0.3ms，但换成了 cacheable 写
// 回 1 个 fd（g_mfd 的 dup 或直接发 fd），layer 自己 mmap 一次即可

// layer：首次 map，后续只 memcpy(stageMap, mp, 399360)
```
**这套已经在本机有先例**：Vela 用 `dma-buf import on` + 常驻纹理，60fps 不掉帧（见 memory）。`memfd` 是普通页缓存，更不可能触发 UBWC 掉帧。

**方案 C（不改 IPC，只砍延迟）：`TCP_NODELAY` 无关，换成 `SOCK_SEQPACKET` + 只回 1 fd**

- 现在的 socket 是 `SOCK_STREAM`，`send()` 400KB 在 unix domain 上会拆好几段，并且 `SO_RCVTIMEO=3ms` 极容易踩线。
- 改 `SOCK_SEQPACKET`（unix 支持，单报文最多 ~200KB，不够 400KB，所以 **要拆成 2 条消息**）—— 但意义不大。
- 真正有效的是：**把 `SO_RCVTIMEO` 从 3ms 提成 50ms**，并改成「本帧有结果就用、没有就保持上一帧的 state」，别让超时触发重连。

**方案 D（上限最低，但最狠）：零 IPC —— sidecar 自己往 layer 的 dma-buf 里算**

把 `g_outB[6]`（QNN 输出）的 buffer 改成由 layer 在创建时通过 create info 传入的 shareable dma-buf。
sidecar 写完直接 signal 一个 `VK_KHR_timeline_semaphore` fd，layer 用 `VK_KHR_external_semaphore_fd` 导入并等。
—— 这就是 Vela 的做法，也是 memory 里「方案 A 的后续」。

### 建议的验证实验（只读、不碰设备）

先做一个 **A/B 对照**，判断 400KB 到底卡在哪：

```bash
# 1) 分离「拷贝」和「IPC」：把 copyMs 拆成 send 前 memcpy / send / 收端接收
#    在 sidecar 里加 tSend 计时，layer 里加 tRecv 计时，对比 copyMs 的构成
# 2) 试 memfd 路径（方案 B，~40 行）：用现有 g_stats 对比
#    预期：send 从 ~5ms 降到 ~0.4ms（页缓存 memcpy 带宽 ~2GB/s）
# 3) 试把 SO_RCVTIMEO 从 3000 → 50000，观察 reconnect 次数
```

---

## 小结与优先级

| 优先级 | 事项 | 改动面 | 风险 |
|---|---|---|---|
| P0 | 写回搬进 `runtime.render()` 同一 submit，layout 持久化 | ~40 行，1 文件 | 低 |
| P0 | `s_fused` 格式对齐 swapchain，双缓冲 staging | ~20 行 | 低 |
| P1 | extra present（M1~M4） | ~150 行，1 文件 | 中（present 时序） |
| P1 | 400KB → memfd 共享（方案 B） | ~40 行，2 文件 | 低 |
| P2 | dma-buf 直接 import（方案 A/D） | ~200 行，2 文件 | 中（Adreno 坑史） |

**建议先做 P0 两件**：写回不闪了，你才能用肉眼判断质量，再决定要不要上 extra present。
