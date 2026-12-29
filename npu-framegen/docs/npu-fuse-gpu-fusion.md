# IFRNet 合成阶段（GPU warp + 融合）实现记录

> 设备：AYN Odin 3（SM8750 / HTP v79 / Adreno 830 / turnip Mesa Vulkan 1.4.363）
> 日期：2026-11-26
> 状态：**离线端到端跑通，12.47ms/帧（NPU 12.06 + GPU 0.41）**

---

## 1. 本阶段目标与结论

上游研究已确认「NPU 光流 + GPU warp」混合方案可行。本阶段把 **合成那一半** 真正写出来并验证：

| 项目 | 结果 |
|---|---|
| Vulkan compute 合成（bilinear warp + mask 融合 + residual） | ✅ 实现 |
| 与 numpy/PyTorch 参考逐像素比对 | ✅ max diff 1.2e-7（浮点精度内） |
| GPU 单次合成耗时 | **0.41 ms**（240×416，含 submit/WaitIdle） |
| 端到端 NPU→GPU | **12.47 ms** |
| 自一致性（img0=img1 时插帧应≈原图） | ✅ MAE 0.0019 |

预算：30fps→60fps 每帧 16.7ms，**12.47ms 有余量**；60→120fps 需 8.3ms（不足，见第 7 节）。

## 2. 合成公式（对齐 IFRNet `Model.inference()`）

```
mean   = mean(img0 + img1)                 # 全图全通道标量
img0_  = img0 - mean ;  img1_ = img1 - mean
w0     = warp(img0_, flow0)                # bilinear, align_corners=True, padding=border
w1     = warp(img1_, flow1)
merge  = mask * w0 + (1 - mask) * w1 + mean
pred   = clamp(merge + resid, 0, 1)
```

**mask 是 sigmoid 之后的**（网络最后一层输出，量化 scale 0.00391 → 范围 [0,1] 可证）。
**resid 是网络的直接输出**（不经过 sigmoid）。

### warp 坐标推导（关键）

PyTorch `grid_sample(align_corners=True)`：
- `grid = [-1,1]`，`flow_ = flow / ((size-1)/2)`
- 采样像素坐标 = `(grid_x + 1)/2 * (size-1) = orig_px + flow_px`

**结论：`px = x + flow_x`，即原像素坐标直接加光流。** numpy 严格按 PyTorch 公式复算，与简写形式偏差 <3e-5（浮点精度），warp 结果 0.000000 误差。

`padding_mode='border'` → 采样坐标先 clamp 到 `[0, size-1]` 再双线性。

## 3. 实现细节

### 3.1 张量规格（实测）

| 张量 | dims (NHWC) | dtype | 字节 | 量化 |
|---|---|---|---|---|
| img0 / img1 | 1,240,416,3 | UFIXED_POINT_8 | 299520 | scale 1/255, off 0 |
| embt | 1,1,1,1 | UFIXED_POINT_8 | 1 | scale 0.00196, off 0 |
| flow0 | 1,240,416,2 | UFIXED_POINT_8 | 199680 | 0.02860, -128 |
| flow1 | 1,240,416,2 | UFIXED_POINT_8 | 199680 | 0.02814, -130 |
| mask | 1,240,416,1 | UFIXED_POINT_8 | 99840 | 0.00391, 0 |
| resid | 1,240,416,3 | UFIXED_POINT_8 | 299520 | 0.04727, -123 |

**坑 1：输入是 NHWC**，dimensions 报 `1 240 416 3`。喂 NCHW 数据会静默出错（不崩，画质错）。
**坑 2：embt 只有 1 字节**，`tensorBytes` = 1，绝不能按 `N*ch` 循环写（会越界崩溃）。
**坑 3：输出走 QNN buffer 时是 planar（NCHW）顺序** —— 虽然 input dims 显示 NHWC，输出拿到的字节顺序与 bench 直接 fwrite 的 dump 一致，反量化按 planar 处理即正确。

### 3.2 Adreno storage image 不能可靠用于 compute 输出

初版用 `image2D` + `imageStore`，GPU 写出的图 **readback 全 0**（即便常量 0.5 也是 0），而同样的 SSBO 路径 100% 正确。已弃用 image 路线，全部改 **SSBO（std430）**，性能也更好。

### 3.3 dma-buf 同步

写 rpcmem 映射前必须 `DMA_BUF_IOCTL_SYNC`（START/WRITE，写完 END/WRITE）；缺这步会崩或读到脏数据。

## 4. 文件清单（`~/npu-fg/fuse/`）

| 文件 | 说明 |
|---|---|
| `warp_fuse_ssbo.comp` / `.spv` | 合成着色器（SSBO 版，正式） |
| `warp_fuse.comp` / `.spv` | image 版（已弃用，留作对照） |
| `vk_fuse.cpp` / `vk_fuse` | 离线验证：读 dump + 双帧 → 插帧，含计时 |
| `e2e_fuse.cpp` / `e2e_fuse` | 端到端：QNN 光流 → GPU 合成 |
| `ref_fuse.py` | numpy 参考实现（验证黄金标准） |
| `glslang` | 从 guestos 拷出的 glslangValidator（本机 /usr 只读装不了包） |
| `minimal.cpp` | Vulkan SSBO compute 最小可运行样例 |

### 构建

```bash
cd ~/npu-fg/fuse

# 着色器
./glslang -V --target-env vulkan1.1 warp_fuse_ssbo.comp -o warp_fuse_ssbo.spv

# 离线合成
g++ -O2 -std=c++17 vk_fuse.cpp -lvulkan -o vk_fuse

# 端到端
g++ -O2 -std=c++17 e2e_fuse.cpp -o e2e_fuse -lvulkan -ldl \
    -I/var/home/armada/npu-fg/inc247/QNN
```

### 运行

```bash
# 离线（dump 光流）
./vk_fuse warp_fuse_ssbo.spv ../img0.raw ../img1.raw ../flowdumpC \
  ../cbgen/qparams_c.txt vk_pred.raw 416 240 20

# 参考合成（numpy）
/var/home/armada/npu-fg/venv-fuse/bin/python ref_fuse.py

# 端到端
sudo LD_LIBRARY_PATH=/var/home/armada/npu-fg/cbgen/lib:/usr/lib64/vela-npu \
     ADSP_LIBRARY_PATH=/usr/lib/rfsa/adsp \
  ./e2e_fuse ../cbgen/outflowc/ifrnetflowc_ctx.bin.bin ../cbgen/lib \
  warp_fuse_ssbo.spv ../img0.raw ../img1.raw ../cbgen/qparams_c.txt \
  e2e_pred.raw 416 240 10
```

## 5. 验证数据

| 验证项 | 结果 |
|---|---|
| numpy 参考 vs PyTorch 坐标公式 | 偏差 3e-5（浮点精度） |
| Vulkan vs numpy（同 dump 输入） | max 1.2e-7，100% 像素 <1e-5 |
| 端到端 img0=img1 自一致 | 插帧 vs 原图 MAE **0.0019** |
| 端到端 NPU 输入 NHWC vs planar | NHWC 对（mean diff 0.0054 vs 0.0316） |

> 端到端与 `ref_pred.npy` 的 0.0054 差异是**预期的**：参考用的是 bench_dump 生成 dump 时的 planar 输入，而端到端用 NHWC 输入，光流本就会不同。不比这个数，看自一致性。

## 6. 性能

| 阶段 | 耗时 |
|---|---|
| NPU 光流（240×416 INT8） | 12.06 ms |
| 反量化（4 张量，CPU） | 0.42–0.92 ms |
| GPU warp+融合（含 submit+WaitIdle） | 0.40 ms |
| **合计** | **12.47 ms** |

反量化波动是因为 host 写 ION 内存；后续接 Vulkan 时若改成 **QP 的 dma-buf 直接给 GPU**（零拷贝），这段可省掉。

## 7. 距离 60→120fps 的差距

- 需要每帧 <8.3ms（含 60→120 的额外一帧延迟）
- 当前 NPU 光流 12ms 是瓶颈
- 可选：光流降到 180×320（约 7ms）、换更轻的光流网络
- GPU 侧 0.4ms 完全不是瓶颈

## 8. 下一步（接 gamescope）

1. **抓帧**：gamescope 的 Vulkan layer 或 compositor hook 拿到连续两帧（dma-buf）
2. **零拷贝**：把 dma-buf 直接注册进 QNN（`QNN_HTP_MEM_SHARED_BUFFER` 已通）+ Vulkan（`VK_EXT_external_memory_dma_buf`）
3. **呈现与 pacing**：插帧必须 +1 帧延迟，要和 gamescope 的 wsi 时钟对齐
4. **Decky 控制壳**：开关/倍率/状态
5. 考虑把整条链做成独立进程，避免污染游戏进程

## 9. 环境备注

- `/usr` 只读（bootc 镜像签名），`dnf install` 无效 → glslang 从 guestos 拷贝，numpy 用 `uv` 装到 venv
- `vulkaninfo --summary`：Adreno 830 / turnip Mesa，apiVersion 1.4.363
- 渲染设备 `/dev/dri/renderD128`
