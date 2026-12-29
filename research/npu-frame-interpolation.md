# NPU 帧插值可行性研究记录

> 设备：AYN Odin 3（Snapdragon 8 Elite / SM8750 / HTP v79 / Adreno 830）
> 系统：Armada OS（Fedora bootc），Vela NPU 运行时 QAIRT 2.47.0.260601
> 日期：2026-11-26
> 结论：**"NPU 光流 + GPU warp" 混合方案性能可行（~15ms，30fps→60fps），全 NPU 插帧不可行**

---

## 1. 目标

在掌机上用 NPU（Hexagon HTP v79）加速/替代 GPU 帧插值（小黄鸭 LSFG）。两条路径：

1. **全 NPU 插帧**：网络完整跑在 NPU 上（IFRNet 类）
2. **混合方案**：NPU 只算光流，GPU 做 warp + 融合

## 2. 环境与工具链

| 组件 | 版本/位置 |
|---|---|
| QNN 头文件 | QAIRT 2.47 `include/`（掌机 `/var/home/armada/npu-fg/inc247`）|
| QNN 运行时（aarch64） | `/var/home/armada/npu-fg/cbgen/lib`（2.47 SDK）|
| DSP skel | `/usr/lib/rfsa/adsp/libQnnHtpV79Skel.so`（系统自带 2.47，可直接用）|
| 转换环境（PC） | QAIRT 2.47 Windows + Python 3.10 便携版（`py310/`）|
| 模型库编译 | 掌机 g++ 16 + SDK `lib/python` aarch64 扩展 + Python 3.10（uv 安装）|
| 设备端 context 生成 | `qnn-context-binary-generator`（aarch64，2.47）|

### 关键发现

- **QAIRT 2.47 自带 aarch64 的 `qnn-context-binary-generator`**，无需 x86 环境即可在掌机生成 NPU context
- Python 3.10 aarch64 用 `uv python install 3.10` 一条命令搞定
- `qnn-model-lib-generator` 默认脚本只支持 x86 Linux；**需打两个补丁**：
  1. 加 `LinuxTarget(name='oe-linux-aarch64-gcc11.2', alias='aarch64-linux-gcc11.2', compiler='g++')` 目标
  2. `QNN_SDK_ROOT` 改为从环境变量读取（脚本按路径推算会算错）
- `qnn-onnx-converter` 输出格式由扩展名决定：`-o out.cpp` 生成 `out.cpp + out.bin`（tar 权重包），配合 model-lib-generator 使用

## 3. 完整管线（复现步骤）

### 3.1 ONNX 导出（PC）

```bash
# 需要 torch（pyov 便携 Python） + IFRNet 权重
python export_ifrnet.py    # 输出 ifrnet_s_480x832.onnx（固定 480x832，opset16）
python export_flow.py      # 输出 ifrnet_flow_240x416.onnx（光流分支，4 输出）
```

- IFRNet 权重：`https://huggingface.co/pavlichenko/ifrnet_vimeo`（IFRNet_Vimeo90K.pth）
- `grid_sample` 需要 opset≥16
- **结构优化**（3.5× 提速关键）：把 `ResBlock` 的原地赋值 `out[:, -side:] = conv2(...)` 改成 `concat`，ONNX 里 ScatterNd 8→0、Transpose 25→1

### 3.2 量化转换（PC，py310）

```bash
# 校准列表：每行 "img0.raw img1.raw embt.raw"（float32 NHWC）
qnn-onnx-converter --input_network ifrnet_flow_240x416.onnx \
  --input_dim img0 1,3,240,416 --input_dim img1 1,3,240,416 --input_dim embt 1,1,1,1 \
  --input_list calib_flow2/list.txt \
  --act_bitwidth 8 --weights_bitwidth 8 --bias_bitwidth 8 --float_bitwidth 16 \
  --output_path ifrnet_flow_q8c.cpp
```

- 校准集要**温和运动**（±3px）：用 ±24px 会让量化范围拉到 ±40px，光流精度崩
- 量化范围从 net.json 的 `graph.tensors.<name>.quant_params.scale_offset` 读取
- 输出是 **uint8**，反量化公式 `(q + offset) * scale`

### 3.3 模型库编译（掌机）

```bash
# Python 3.10 + SDK aarch64 扩展
export QNN_SDK_ROOT=/var/home/armada/npu-fg/qairt247lib
export PYTHONPATH=$QNN_SDK_ROOT/lib/python
$PY qnn-model-lib-generator-patched \
  -c ifrnet_flow_q8c.cpp -b ifrnet_flow_q8c.bin \
  -t aarch64-linux-gcc11.2 -o modellib -l libifrnetflowc
```

### 3.4 Context 生成（掌机）

```bash
LD_LIBRARY_PATH=$SDK/lib ADSP_LIBRARY_PATH=/usr/lib/rfsa/adsp \
./bin/qnn-context-binary-generator \
  --model libifrnetflowc.so --backend libQnnHtp.so \
  --binary_file ifrnetflowc_ctx.bin --output_dir outflowc
```

### 3.5 基准测试（掌机）

```bash
LD_LIBRARY_PATH=$SDK/lib:/usr/lib64/vela-npu ADSP_LIBRARY_PATH=/usr/lib/rfsa/adsp \
sudo ./ifrnet_bench <ctx.bin> <libdir> 50
```

- `bench_dump.cpp`：支持加载真实 float32 NHWC 输入、按 qparams.txt 量化、dump int8 输出
- 编译需用 **2.47 头文件**（`inc247/`），不能用 2.52（tensor 布局不匹配）

## 4. 性能数据（关键结论）

| 模型 | 分辨率 | 精度 | p50 延迟 | 备注 |
|---|---|---|---|---|
| 完整 IFRNet | 480×832 | FP16 | **1424 ms** | 基线 |
| + 结构优化（去 ScatterNd/Transpose）| 480×832 | FP16 | **407 ms** | 3.5× |
| + INT8 量化（全模型）| 480×832 | INT8 | **99.6 ms** | 14.3× |
| 完整 IFRNet 去 warp（仅测时间）| 480×832 | FP16 | 215 ms | GridSample ≈190ms |
| **光流分支（encoder+4 decoder）** | **240×416** | **INT8** | **12.9 ms** | ✅ 混合方案关键数字 |
| 对照：Vela nf4_k1h（已知 NPU 图）| 360×480 | int16 | 8.2 ms | 测量方法验证 |

### 优化手段有效性

| 手段 | 效果 | 状态 |
|---|---|---|
| 去 ScatterNd / Transpose（改 ResBlock）| 3.5× | ✅ 已验证 |
| INT8 量化 | 4× | ✅ 已验证 |
| 去 GridSample（warp→恒等）| 1.9× | ✅ 实测 |
| 降分辨率 | 近似与像素数线性 | 理论 |
| GridSample/ScatterNd 在 HTP | CPU 回退，约 190ms | ❌ 无替代方案 |

## 5. 质量验证

- NPU 光流输出与浮点参考对比（480→240×416）：
  - flow MAE **0.157 px**（参考 std 1.63）✅
  - mask MAE 0.052，resid MAE 0.003
- 交换输入对 md5 不同 → 输入通路正常
- 遗留：合成阶段 warp/融合公式与模型内部有坐标缩放差异，验证脚本待修（非 NPU 问题）

## 6. 结论

### 可行 ✅
- **NPU 光流 12.9ms + GPU warp ~1-2ms ≈ 15ms** → **30fps→60fps 插帧可行**
- 光流分支是纯卷积，HTP 天然适合；warp 交给 GPU 几乎免费

### 不可行 ❌
- 全 NPU 插帧（IFRNet 完整网络）：即便优化到 99.6ms，1080p 仍约 500ms
- 用小黄鸭本身去调用 NPU：shader 闭源，无法拆分
- RIFE / IFRNet / VFIformer 类网络：`grid_sample` 在 HTP 上 CPU 回退

## 7. 后续工作

1. ~~**修融合验证脚本**（1-2 小时）：确认合成画质~~ ✅ **已完成 2026-11-26**：Vulkan compute 合成已实现并与 numpy/PyTorch 参考逐像素一致（max 1.2e-7），端到端 NPU→GPU 12.47ms。详见 `npu-fuse-gpu-fusion.md`，代码在 `~/npu-fg/fuse/`。
2. **降光流分辨率**（如 180×320）压到 <8.3ms，支持 60→120fps
3. **Vulkan 层**（周级工程量）：
   - 抓帧（Vulkan layer 或 gamescope hook）
   - dma-buf 零拷贝到 QNN（参考 Vela NPU layer 实现）
   - GPU 做 bilinear warp + mask 融合
   - 呈现与 pacing（需要 +1 帧延迟）
4. **Decky 控制插件**（2 天）：开关/倍率/质量/状态
5. 可选：换更轻的光流网络（PWC-Net lite 等）进一步降延迟

## 8. 文件清单

### 掌机 `/var/home/armada/npu-fg/`
| 文件 | 说明 |
|---|---|
| `ifrnet_bench.cpp` / `ifrnet_bench` | 基准程序（QNN 直接调用）|
| `bench_dump.cpp` / `bench_dump247` | 带 dump 的基准（需 2.47 头文件编译）|
| `inc247/` | QAIRT 2.47 头文件 |
| `cbgen/` | 2.47 aarch64 工具+库（417MB）+ 模型产物 |
| `cbgen/outflowc/` | 光流 INT8 context（6MB）|
| `cbgen/mymlgflowc/` | 光流模型库源码与 libifrnetflowc.so |
| `qairt247lib/` | SDK Python 包 + 共享模板 + 生成器 |
| `model/` | Nightmare 2.49 模型（已验证无法加载）|
| `headers/` | QAIRT 2.52 头文件（已弃用，版本不匹配）|

### PC `C:\Users\user\Documents\deepseek-harness\default-workspace\`
| 文件 | 说明 |
|---|---|
| `IFRNet/` | IFRNet 源码（ResBlock 已优化）|
| `IFRNet_Vimeo90K.pth` | 权重（19MB）|
| `export_ifrnet.py` / `export_flow.py` | ONNX 导出脚本 |
| `ifrnet_flow_240x416.onnx` | 光流 ONNX |
| `ifrnet_flow_q8c.cpp/.bin` | INT8 量化产物（温和校准）|
| `calib_flow2/` | 64 对校准数据 |
| `qparams_c.txt` | 量化参数 |
| `compare_flow_c.py` | 质量对比脚本 |
| `py310/` | Python 3.10 + QAIRT 转换依赖 |
| `qairt247/` | QAIRT 2.47 转换器（Windows）|
| `qairt247lib/`（掌机）| SDK Python 包 |
| `qairt-full.zip` / v2.47 zip | 原始 SDK（可删）|

## 9. 关键坑与解法

| 问题 | 解法 |
|---|---|
| 2.49 模型无法在 2.47 运行时加载 | 用 2.47 工具链重新转换 |
| `qnn-model-lib-generator` 无 aarch64 目标 | 打补丁加 LinuxTarget + 用环境变量指定 SDK 根 |
| Python 3.10 aarch64 | `uv python install 3.10` |
| 转换器 `qti` 模块找不到 | 用 py310（嵌入版有 `_pth` 指向 SDK），不能用 3.12 |
| tensor v2 布局读量化参数崩溃 | 直接从 net.json 读量化参数 |
| 2.52 头文件 + 2.47 运行时 | 必须用 2.47 头文件编译 |
| 校准集位移过大 | 用 ±3px 温和运动 |
| uint8 输出反量化 | `(q + offset) * scale`，offset 取 net.json 值 |
| /usr/lib/rfsa/adsp 只读 | 2.47 skel 已在系统路径，无需替换 |
| scp 读 root 文件被拒 | 先 sudo cp + chown |
