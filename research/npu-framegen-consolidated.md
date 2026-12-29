# NPU 插帧：全局梳理（2026-11-27）

> 一次完整的「现状 / 结论 / 待办」复盘。之前的状态散落在 MEMORY.md（已压缩过一轮）、
> `~/npu-fg/fuse/layer/STATUS.md`（435 行流水）、`~/.config/crush/research/*.md`（三份）。
> 本文是**唯一权威的当前状态**，以后先看这里，细节再回翻旧文档。

---

## 0. 一句话现状

管线本身已经跑通（层抓帧 → sidecar NPU 光流 → GPU 合成 → extra present，游戏 60fps 零损失），
**但真实游戏画面是黑的**，插帧等于把两张黑图插在一起。所以下一个目标是「让抓帧拿到真正的游戏画面」，
不是继续调性能。

---

## 1. 架构（当前代码路径）

```
游戏进程 (Proton)
 └─ libvkshade.so            ~/.local/lib/libvkshade.so（vkShade fork，implicit layer 全局加载）
     ├─ vkQueuePresentKHR 里：swapchain image → blit → 416x240 抓帧 image（LINEAR，dma-buf 导出）
     ├─ 双缓冲抓帧槽（cur/prev），fence 等到 prev 完成才把 fd 交出去
     ├─ IPC：unix SOCK_STREAM，单请求在途，发 2 个 fd（prev/cur）+ 收 5 个 fd + raw
     └─ FG_INSERT=1 时：present 前先 present 一次合成帧（extra present）
             │
             ▼   socket: ~/.cache/framegen/framegen.sock（Proton 容器看不到 /run/user）
 sidecar      /var/home/armada/npu-fg/fuse/framegen_sidecar（systemd framegen-sidecar.service，root）
     ├─ 快路径：memcpy dma-buf → 本地缓冲（跨进程 dma-buf 随机读 19ms，memcpy 0.27ms）
     ├─ 量化 RGBA → NHWC INT8 416x240（LUT + 预计算映射，约 1.5-2.8ms）
     ├─ QNN HTP v79，IFRNet flow 子网 INT8，O=3 context（cbgen/outflowc/ifrnetflowc_ctx.bin.bin）
     ├─ GPU 合成（独立 VkDevice，warp_fuse_rgba.spv）：warp(img0,flow0)/warp(img1,flow1) + mask + resid
     └─ 回传 fused fd（399360 B）
```

模型：IFRNet **S**（不是 L）的 flow 分支，输入 `img0/img1` NCHW 1x3x240x416 INT8、`embt` 1x1x1x1，
输出 `flow0/flow1/mask/resid`。量化参数写死在 `cbgen/qparams_c.txt`（7 项 scale/offset）。

---

## 2. 实测性能（vktri，1920x993 输出）

| 阶段 | 耗时 |
|---|---|
| 层抓帧 blit | 0.37 ms |
| 量化 | 1.6–2.8 ms |
| NPU 光流 | 6.6–11.2 ms |
| GPU 合成 | 0.5–15 ms（随游戏负载抖动） |
| 输出回传 | 2.9–18 ms（同样抖） |
| **合计** | 11.9 ms（空闲）～ 45 ms（PEAK 实测） |

- 默认模式 61.9 FPS 零损失；`FG_INSERT=1` 时应用 31.6 FPS / 显示 ~61 present/s（30→60 形态）。
- 抖动来源已定位为「游戏在跑时 GPU 忙」，不是管线 bug；outcopy 可以用 fd 直传继续压。
- **但这一切都是在黑图上测的**，性能数字的前提是「画面是对的」。

---

## 3. 关键结论（本轮新证实）

### 3.1 抓帧图是纯黑 —— 层侧 dump 已证实（2026-11-27 07:59）

`~/fg_cap.raw`（430080 B，416x240，stride 448）：**每个像素都是 (0,0,0,255)**，
行与行一致、无任何渐变（不是 YUV/RGB 通道错位，也不是半张图）。

### 3.2 sidecar 收到的是内容正确的纯色帧，所以 IPC 没问题

`/tmp/fg_cur.raw` = (201,149,173,255)，`/tmp/fg_img_src.raw` = (206,149,166,255)：
两张都是满屏均匀色、只有 4-5 种字节值。查层代码：**不打开 vkShade GUI 时**
`vkShade::Runtime::render()` 根本不往 swapchain 写任何东西（我们本轮加的 `has_effects()` 早退），
所以 swapchain 里就是应用自己画的内容。这个游戏当时的分辨率/画面很可能是：
- 启动画面或加载画面（满屏一种颜色），或者
- 游戏用 **HDR / P010 / 非 8bit 格式**下的异常值（不太像，因为 alpha 恒 255）。

→ 下一步：让真游戏跑一次带画面的场景，再抓 `fg_cap.raw` 比对。

### 3.3 NPU 光流在「两张完全相同的图」上输出的是噪声 ⚠️

用同一个真实模型（IFRNet Vimeo90K 权重）跑 torch 参考：

| | 参考输出 | 运行时（/tmp 的 dump） | 结论 |
|---|---|---|---|
| mask（sigmoid 前） | 全图 ≈ 0（min -0.54 / max 0.22） | 均值 114、**明显水平梯度**（左 125 → 右 116） | 偏差 |
| mask（sigmoid 后） | 三个区域 0.492 / 0.510 / 0.524，几乎 0.5 | — | 亚像素偏移很小 |
| resid | ≈ 0（±0.002） | 全 123、完全常数 | ✅ 与 A16 常量输出一致 |
| flow0 | x ∈ [-0.09, 1.41]，y ∈ [-0.48, 0.84] | 均值 (163.8, 149.1)/255 | 需要正确反量化才能比 |

mask 在参考里「一张图往左偏一点、一张往右偏一点」时，输入中心区域梯度不是完全对称的
（roll 方式），所以小梯度本身**可能是真的**；但运行时梯度方向与量化反量化的映射对不上，
**光流质量目前没有可信的对照**。这需要用真实有画面的两帧再测一次。

### 3.4 关于「光流缩放」的一个未验证猜想

现在模型直接出 240x416 的光流，运行时层不会把光流放大到输出分辨率（插帧图先在 416x240 算好，
再 blit 回 swapchain）。如果管线的某处把 416x240 的光流当 1080p 用，位移就会被放大约 2.6 倍，
画面会「过冲」。本轮的 `cbgen/flow2x`（把输出 scale 乘 2，即内部预测像素位移翻倍）
就是为这个准备的，**但还没编译，也未验证**——先把黑屏解决再谈。

### 3.5 中途踩的工程坑（记录下来省得再踩）

- 本机 **没有 torch**（掌机 aarch64，`python:3.10-slim` 容器可用，配 `numpy==1.22.4` +
  `torch==2.2.2 --index-url .../cpu`；numpy>=1.26 会和这套 torch 的 ABI 冲突）。
- qairt-converter（2.47）在 **aarch64 上要求 Python 3.12**；本机是 3.10，
  x86_64 二进制跑不动（podman 只支持 arm64，FEX/qemu 缺 x86 glibc + libc++）。
  → 重新量化必须走 **x86_64 机器**（老大 PC）或装 Python 3.12。
- `qairt-converter` 需要 `PYTHONPATH=~/npu-fg/qairt247lib/python`（不是 cbgen）。
- 旧 `framegen-sidecar.service` 的 `ExecStartPost` 会给 socket chmod 666，别手动改。
- **层退出崩溃**已修（`g_runtimes` 所有权 + `Locator` 故意泄漏），当前二进制不再 core dump。

---

## 4. 现在的代码/资产清单

| 路径 | 说明 |
|---|---|
| `~/npu-fg/refs/vkShade/` | 层源码（hooks/hooks_swapchain.cpp 约 1300 行是主战场） |
| `~/.local/lib/libvkshade.so` | 已安装的层（2026-11-27 07:45 构建） |
| `~/.local/share/vulkan/implicit_layer.d/VkLayer_vkshade_npu.json` | 层 manifest（必须有 functions 段） |
| `~/npu-fg/fuse/framegen_sidecar` | sidecar 二进制；`framegen_sidecar.cpp` 源码 |
| `~/npu-fg/fuse/fuse.cpp` / `warp_fuse_rgba.spv` | GPU 合成（独立 VkDevice） |
| `~/npu-fg/cbgen/outflowc/ifrnetflowc_ctx.bin.bin` | 正在用的 QNN context（O=3，已被覆盖过一次，有 `.bak-baseline`） |
| `~/npu-fg/cbgen/flow2x/` | **新建**：光流缩放 ×2 的模型库源码（未编译、未生成 context） |
| `~/npu-fg/cbgen/qparams_c.txt` | 7 项量化参数（sidecar 启动读取） |
| `/tmp/fg_*.raw`、`~/fg_cap.raw` | 诊断 dump（注意 /tmp 是 tmpfs，重启就没） |
| `/tmp/ifrn/`、`/tmp/IFRNet_Vimeo90K.pth`、`/tmp/pv/` | **临时的** torch 参考环境与权重（重启就没，需要时重下） |
| `/tmp/flow2x.onnx` | 新导出的光流分支 ONNX（输入 img0/img1/embt，输出 flow0/flow1/mask） |

**光流分支 ONNX 已导出成功**（torch CPU，opset 17），下一步只需在 x86 机器上量化。

---

## 5. 待办（按优先级）

1. **真实画面抓帧验证**（最高优先）
   跑一次有画面的游戏，检查 `~/fg_cap.raw` 是否仍全黑。
   - 若仍黑：抓帧 blit 的 source layout / WSI 语义问题（vkShade 用 `CmdBlitImage2`，
     我们用的是 `CmdBlitImage`，且 barrier oldLayout 硬编码 `PRESENT_SRC_KHR`）。
   - 若不黑：说明之前只是遇到黑屏场景，可以推进画质验证。
2. **光流正确性 A/B**：用真实两帧对比 sidecar 输出与 torch 参考（`/tmp/pv/probe.py` 是现成脚本）。
3. **flow2x 量化**（x86 机器）：`qairt-converter` → `qnn-context-binary-generator` → 更新 `qparams_c.txt` 前 4 项。
4. **性能收尾**：outcopy 改 fd 直传（layer 已收到 fused fd，可直接 mmap）；量化移到 GPU。
5. **Decky 插件接线**：状态面板、开关、启动项（`FRAMEGEN_NPU=1 %command%`，
   只给真正要用的游戏，别一键全开 —— 之前 10 个游戏一起开导致 OOM）。

---

## 6. 红线（从 MEMORY 继承，别忘）

- `FRAMEGEN_NPU=1` 只给单一游戏；sidecar 只在游戏模式跑。
- 不许与 vela-npu / 小黄鸭 LSFG 同时开（NPU 互斥、启动项冲突）。
- 不要用 PowerShell `Set-Content` 改这些源码（会吞中文注释后的下一行）。
- gamescope fork 那套（`~/npu-fg/gamescope-fork/`）是历史路线，已弃用，别回去改。

## 2026-11-27 DMC5 会话分析 + 启动项修正（已部署）
- DMC5（601150）09:20:14-09:32:22 实跑：稳定段 ~100fps（p50 9.1ms / p95 12.6ms），启动首帧卡 4s（shader 重编），09:23 段掉到 44fps；09:27:58 有 10 条 `gpu fault … UCHE TRANSLATION`（Adreno 读未映射 VA，非显存坏）
- **插帧全程未生效**：2742 次采样 `sock=-1`、send/recv/inserted 全 0。根因是启动项写成 `/run/user/1000/framegen.sock`，Proton 容器只共享 `$HOME`，该路径不可见 → 三个候选全失败。层白付 `FG_INSERT` 多申请 swapchain + FIFO 的开销
- 已改（Steam 停止时改，备份 `localconfig.vdf.bak-framegen-20261127-094119`，diff 仅 LaunchOptions 行）：
  - 601150 DMC5 / 2050650 RE4 / 3527290 PEAK 统一为 `FG_INSERT=1 FG_SIDECAR_SOCKET=/home/armada/.cache/framegen/framegen.sock /usr/libexec/armada/armada-game-launch %command%`
  - RE4 原来还残留旧插件的 `FRAMEGEN_NPU=1`（层不认，等于没开），已换掉
- sidecar 已重启（09:36:40，日志 `[fg] listening on /home/armada/.cache/framegen/framegen.sock`）
- dmc5config.ini（文件是 CRLF，sed 必须匹配 `\r$`）：`SamplerQuality=Anisotropic2 → 4`、`PCTargetAPIFallback=Enable → Disable`；备份 `~/dmc5config.ini.bak-20261127-093639`（原始 Enable 版）
- **插帧前置条件未满足**：真要翻倍得游戏出 ~60fps 的 present。DMC5 当前是 ~100fps 不限帧，多要一张图做 extra present 会跟合成器抢，大概率 Acquire 超时 100ms
- DMC5 已加 `VKD3D_FRAME_RATE=60` 限帧（决策后）。原分析：`localconfig.vdf` 的 `Gamescope` 段只有 3722429129（Lepton），`GAMESCOPE_FPS_LIMIT` 在 gamescope 二进制里也没被引用；要么 QAM 按游戏设限帧，要么给 DMC5 启动项加 `VKD3D_FRAME_RATE=60`（DMC5 走 vkd3d-proton，只有 d3d12core.dll 认这个变量；DXVK_FRAME_RATE 是 dxgi 的，D3D12 不生效）

## 2026-11-27 11:10 RE4 直跑验证：抓帧仍然全黑，但已锁定方向

**事实（本轮实测，RE4 2050650，11:03:29 启动）**
- 层内插帧链路 **完整跑通**：`presents=5160 send=3491 recv=3491 inserted=3491 skipped=0`，`[capture] avgRender=0.001ms`
- 但 `~/fg_cap.raw`（第 8 帧）**全黑**：`min=max=0`，alpha=255
- sidecar 收到的帧是**纯色**（`fg_img_src` uniq=5），说明层侧抓帧 blit 的输出就是纯色，不是 IPC 问题
- sidecar 侧的 `/tmp/fg_*` dump 一个都没有：sidecar 09:50 那次启动后没被连接过，11:03 游戏连的是**老进程**（dumps 计数器早被消耗完），本轮已重启 sidecar（pid 731868）

**关键日志**
- `[m2a] fg format = 37 (swapchain fmt 64)` = A2B10G10R10，**该格式走 default 分支 → g_fgFormat = R8G8B8A8_UNORM**
- `[Gamescope WSI] server hdr output enabled: true` / `hdr formats exposed to client: true`
- **AK/RE Engine（re4.exe）配 HDR 会让 swapchain 变成 `A2B10G10R10_UNORM_PACK32`，alpha 位 = 0** → blit 到 RGBA8 时 alpha=0、RGB 低到 0 → 抓帧全黑、插帧插黑图
- 这解释了为什么之前 vktri（RGB swapchain）一切正常，只有真游戏黑

**本轮对层做的改动（已编译安装 `~/.local/lib/libvkshade.so`，md5 5c47131672c25…，备份 `.bak-20261127-1110`）**
1. `DumpWork` 加 `slot` 字段，抓帧目标图按任务取槽（原来靠全局 `g_dumpSlot`，异步下可能写错槽）；删掉全局 `g_dumpSlot`
2. fence 导出/`poll` 超时时打 `[m2d] capture fence timeout`（判断游戏帧是否已提交）
3. 抓帧 dump 改存**两张** `~/fg_cap0.raw` / `fg_cap1.raw`（隔帧），并输出 `luma min/max/mean`，方便直接喂 torch 比对光流

**下一步（按优先级）**
1. **先做 A2B10G10R10 支持**：在 `vkShade_CreateSwapchainKHR` 里按 `pCreateInfo->imageFormat` 建抓帧图（`A2B10G10R10_UNORM_PACK32` 可 blit，dma-buf 通道够），sidecar 侧按 10bit 做反量化；或者临时让游戏走 SDR 输出验证「非 HDR 是否就正常」
2. 若仍黑：查 `DumpCommitBlit` 的 `oldLayout=PRESENT_SRC_KHR` 硬编码 —— 游戏这帧可能还在 `GENERAL/COLOR_ATTACHMENT`，WAR 不对
3. 有画面的两帧 dump 之后，再用 `/tmp/pv/probe.py`（torch 参考）A/B 校验光流与 mask

### 11:15 补充：为什么「降级成 RGBA8 抓帧」会得纯黑
`vkCmdBlitImage` 从 `A2B10G10R10_UNORM_PACK32` 到 `R8G8B8A8_UNORM` 时，按规范会做格式转换（无 `blitSrcLinear` 时的 sRGB 行为只影响线性/非线性），RGB32768+ 的深色区域会被截断成 0，alpha 高位 → 255。RE4 的启动/标题画面本来就地平线偏暗，于是整张图落到全 0。**判定依据**：非 HDR 内容（vktri）走 RGB8 swapchain 时抓帧完全正常，只有 HDR 会话黑。

**验证顺序（省时间的那个先做）**
1. 再跑一次 RE4 抓 `fg_cap0.raw` / `fg_cap1.raw`（层已带 luma 统计）：若 `luma max` 不是 0 而是非零噪声，就是「读到了未提交的帧」（时序问题，不是格式问题）；若仍 0，继续 2
2. 关掉 HDR 跑 RE4，看 `fg_cap0.raw` 是否出现画面 —— 零代码成本确认格式假设
3. 若确认，在层里按 swapchain 格式建 A2B10G10R10 抓帧图，sidecar 侧加 10bit→8bit 定点缩放（`(v>>2)` 足够）

## 2026-11-27 11:20 10bit HDR 抓帧支持（已部署，待实机验证）

**层（`~/.local/lib/libvkshade.so`，md5 0851a9a0…，源码 `~/npu-fg/refs/vkShade`）**
- swapchain 是 `A2B10G10R10_UNORM_PACK32` 时，抓帧图 / fused 图 / 插入源图**统一用同格式**建（不再降级 RGBA8）
- 建图失败自动退回 RGBA8（`[m2a] 10bit capture image failed, falling back to RGBA8`），链路不会崩
- 插入帧时 sidecar 回传的 RGBA8 左移 2 位扩到 10bit（`R<<2 | G<<12 | B<<22 | 3<<30`），否则整张暗 4 倍
- 请求结构多了 `bpp` 字段（4=RGBA8，10=A2B10G10R10）；日志 `[m2a] capture ready, 10bit=1`

**sidecar（`~/npu-fg/fuse/framegen_sidecar`，备份 `.bak-pre-10bit` / `.new`）**
- 新增 `quantizeFrom10bit`：按 `uint32` 取像素，`R=v&0x3FF / G=(v>>10) / B=(v>>20)`，1024 项定点表降到 8bit，再走原量化 LUT
- 合成前把 10bit 两帧打包成 RGBA8（`pack10`），`Fuse::Run` 仍吃 RGBA8
- 线程结构不变（prev 独立线程 + cur 主线程）

**怎么验证（下一轮实机）**
1. RE4 带 HDR 启动，看日志 `[m2a] capture ready, 10bit=1` 且 `[m2a] capture image[i] ok size=` 约 399360×? （10bit 仍是 4B/px，但 stride 对齐到 448×4）
2. `~/fg_cap0.raw` / `fg_cap1.raw` 的 `luma min/max/mean` 只要不是 0 就是通了（raw 是 10bit 打包，需要 `v & 0x3FF` 才看得懂）
3. sidecar 侧 `/tmp/fg_img_src.raw`（`fg_cur`）应该是正常画面而不是纯色
4. 最后看 `inserted / skipped`：`skipped=0` 且游戏帧率无明显掉落即成功

**风险**：A2B10G10R10 的 LINEAR 图在 turnip 上能否 dma-buf 导出未实测（导出失败会自动退回 RGBA8，届时画面会偏暗而非全黑）。

## 2026-11-27 12:10 抓帧链路修复（vktri 实测：真正插帧生效）

**本轮定位并修掉的 5 个 bug**（都在层 `~/npu-fg/refs/vkShade/src/hooks/hooks_swapchain.cpp`）：

1. **抓帧任务只入队 1 次就不再入队** —— `FramegenTryStartCapture` 用布尔量 `g_dumpBusy`
   做互斥，抓帧线程每帧要 1.5~2ms，60fps 下这个标志几乎永真，导致队列里永远只有 1 个任务，
   之后所有帧都被直接丢弃。改成「在途任务计数 `g_dumpInFlight`（上限 3）+ 每帧都入队」。
2. **入队时持着 `g_dumpQMu` 做 `QueueSubmit`/`WaitForFences`** —— 抓帧线程出队要同一把锁，
   两边互等；实测第一帧之后整个进程静止（presents 计数不再增长、日志停住）。
   改成锁内只取 cb/fence/timeline 值，提交和等待放到锁外。
3. **退出时 `std::thread` 被析构却没 join/detach** → `terminate called without an active
   exception`（vkcube exit 134）。改成 `std::thread(...).detach()`。
4. **抓帧图布局链断了** —— dst barrier 用 `oldLayout=UNDEFINED` 且 blit 后不回写布局，
   两个槽共用一个 command buffer 时容易只写进 slot 0。改成
   `TRANSFER_SRC → TRANSFER_DST → TRANSFER_SRC` 闭环，槽位用独立轮转计数器强制交替。
5. **抓帧只建一次** —— 应用换 swapchain（分辨率/HDR 切换）后捕获的 VkDevice 失效、抓帧静默停摆。
   改成按 `imageFormat` 变化重建，并先回收旧 pool/image/memory/fd。

**同时**：IPC 门控从 `g_sendFd >= 0 || s_pending` 放宽到 `s_sock >= 0 || ...`，
否则「抓帧没就绪」时连已连上的回包都不读，`g_bFusedData` 永远不置位。

**实测（vkcube 1920x993，耗时 8s）**
- 无插帧：60 presents/s（180/3s）
- `FG_INSERT=1`：**240 presents/s**，`inserted≈169`、`skipped=0`、退出码 0
- 抓帧 dump 非黑：`fg_cap0.raw` 均值 52.5/52.2/50.0，`fg_cap1.raw` 52.2/51.9/49.9（RGB）
- sidecar 回包正常（`status=0 hasFused=1`），GPU 合成结果有内容

**产物**：`~/.local/lib/libvkshade.so`（md5 `cfc51fde…`，2026-11-27 12:10）
备份 `~/npu-fg/fuse/layer-backup/{hooks_swapchain,libvkshade}-20261127-1210.*`；
旧版回滚 `~/.local/lib/libvkshade.so.bak-20261127-diag`（11:24 抓帧全黑那版）。

**待办（按优先级）**
1. **真游戏实测**（RE4 2050650 / DMC5 601150）：确认 HDR 10bit 路径下 `fg_cap0/1` 非黑、
   `inserted` 与游戏帧率对得上（游戏 30fps → 显示 60 present/s）。
2. 画质 A/B：静止/移动场景各抓两帧，与 torch 参考（`/tmp/pv/probe.py`）比对光流与 mask。
3. 延迟与掉帧统计：这次修的是「能不能插」，还没测「插了会不会掉帧」（真游戏 GPU 忙时）。
4. 性能收尾（旧待办保留）：输出 fd 直传、量化移到 GPU。

