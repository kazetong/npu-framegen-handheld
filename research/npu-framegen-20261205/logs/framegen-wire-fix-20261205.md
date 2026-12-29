# 插帧「没工作」的真正原因与修复（2026-12-05 14:30）

## 症状

DMC5 启动后插帧完全没有效果；`framegen-sidecar.service` 自 10:24 起 `failed (core-dump)`。

## 根因（三层，逐层才暴露）

### 1. sidecar 崩在 10:24，之后一直没起来

`coredumpctl` 显示 `SIGSEGV`，主线程栈：

```
#0 quantizeFromRGBA(...) at framegen_sidecar+0x9e58
#1 main                    at framegen_sidecar+0x451c
```

10:19 那个二进制是把 CPU warp 版**热改**成 GPU warp 版的产物：`Fuse::RunWarp` 取代
`cpuFuse` 后，`quantizeFromRGBA` 的重入/尺寸假设变了（第二线程 `_cxa_thread_atexit`
那条栈也是同一个函数）。之后 `Restart=always` 连撞 11 次进入 start-limit，服务停摆 4 小时。

**处置**：换回 12-04 编译的 patch-16 二进制（`~/npu-fg-retired-20261127/fuse/framegen_sidecar`，
87408 B，md5 `eb19fdd9…`），它跟 `warp_flow_p16.spv` 同批编译，日志可见 `Fuse::Run ret=1`。

### 2. 层和 sidecar 的协议对不上（10:19 层 → 56 B 回包，sidecar 只发 20 B）

| 字段 | 12-04 版 sidecar | 10:19 层期望 |
|---|---|---|
| magic/width/height/status/hasFused | 20 B | 20 B |
| seq/applied/flowPx/flowP95/fuseDiff | 无 | +24 B |
| inst/mismatch/fuseWidth/fuseHeight | 无 | +16 B |

层按 56 B 读 20 B 的回包 → `applied` 读到 socket 后的残留字节，`seq` 随机，
`fusedW/H` 也是垃圾。10:24 前的「反复重启烧满一核」就是这个在打转。

**处置**：层回包结构改成 20 B，删掉 `applied/seq/fuseWidth/fuseHeight` 整套质量门控
（门控已下沉到 sidecar：判定不过就不带 fd）。

### 3. 请求方向也错了：`FGRN` 才触发推理，且必须两个 fd 指向不同缓冲

sidecar 的约定（`framegen_sidecar.cpp:592`）：

```c
const bool bFresh = (req.magic == FG_MAGIC_REQUEST_NEW) && bSlotNew;
if (req.magic != FG_MAGIC_REQUEST && !bFresh) { bad magic; break; }
```

- 只发 `FGRQ`（0x46475251）→ `!bFresh` 分支 → **只回上一轮结果，永远不跑 NPU**
- 发 `FGRN`（0x4647524E）但 `fds[0] == fds[1]` → 前后两帧完全相同 → 光流恒 0、插帧静止

原来的层正好两条都踩：一半路径发 `FGRQ`，另一半发 `FGRN + 同一个 fd 两次`。

**处置**：统一发 `FGRN + 2 fd`，`fd[0]` = memfd（上一轮像素）、`fd[1]` = 常驻纹理（当前帧）。
覆盖 memfd 前后加 `DMA_BUF_IOCTL_SYNC`，避免踩到 Adreno 还在读的输入。

### 4. 尾随像素没排空（只在实机暴露）

sidecar 回 `hasFused=1` 时会用普通 `send` 再推 399360 B 画布像素。层以前**不读**这段，
残留堆积，下一次 `recvmsg` 把它当头 → `hasFused=4285434018` 这种噪声。
表现是「第一帧合成成功，之后永远失效」。

**处置**：`DrainPixelPayload(width*height*4)`，并校验 `magic`，不符就丢弃 fd。

## 实测

```
# 端到端（直连 socket，416x240 合成画布）
i= 0 dt= 23.2ms hasFused 1 payload 399360
i= 3 dt=  6.9ms hasFused 1 payload 399360
i=11 dt=  6.7ms hasFused 1 payload 399360

# sidecar 自身统计
{"frames":20,"dropped":0,"quantMs":0.72,"inferMs":3.69,"fuseMs":0.34,"copyMs":1.69,"totalMs":6.43}
```

`totalMs 6.43` 与旧笔记的 `8.02` 同量级，符合 60→120 的 16.67 ms 预算。

# vkcube 冒烟（层真实路径）

```
[fglayer] connected to .../framegen.sock
[fglayer] fused image created 416x240
[fglayer] present image created 500x500 fmt=44
[fglayer] reply nf=2 hasFused=1 -> keep=24
[fglayer] got fused fd=24 canvas=416x240
```

## 改动的文件

| 文件 | 改动 |
|---|---|
| `~/npu-fg/fuse/framegen_sidecar` | 87408 B（p16），备份 `framegen_sidecar.bak-before-p16` |
| `~/npu-fg/fuse/layer/VkLayer_framegen.cpp` | 20 B 回包、FGRN+2fd、DrainPixelPayload、magic 校验、清诊断打印 |
| `~/npu-fg/fuse/layer/libVkLayer_framegen.so` | 162272 B（`-std=c++20 -I~/build/vkroots`） |
| `/etc/systemd/system/framegen-sidecar.service.d/80-dualrun.conf` | 去掉 `FG_FUSE_FULL`/`FG_FUSE_MAX_H`（现役 sidecar 不支持全分辨率回包） |
| Steam `localconfig.vdf`（DMC5 601150） | 去掉 `FG_FUSE_FULL=1 FG_FUSE_MAX_H=720` |

备份：`localconfig.vdf.bak-hybrid-20261205-142832`、`VkLayer_framegen.cpp.bak-pre-hybrid`。

## 编译命令

```bash
cd ~/npu-fg/fuse/layer
g++ -O2 -std=c++20 -fPIC -shared -DVKROOTS_GLOBAL_LAYER=1 \
    -I/var/home/armada/build/vkroots -I/var/home/armada/build/vkroots/gen/inc \
    VkLayer_framegen.cpp -o libVkLayer_framegen.so
```

## 还没做的

- **清晰度**：合成画布仍是 416×240，`CmdBlitImage` 双线性放大到 1920×1080。真 720p
  合成要 sidecar 侧也换到 GPU warp（retired 目录的 patch-16 源码 + `fuse.cpp`，
  它有 `Init(spv, spvWarp, maxW, maxH)` / `RunWarp`），并让回包重新带 `fuseWidth/Height`。
  07:48 那张 `warp_flow_sharp.spv` 还没接进 `RunWarp`。
- DMC5 实机验证（需要起游戏看 `got fused fd` 与画面）。
