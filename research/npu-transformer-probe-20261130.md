# 小黄鸭替代方案：小 Transformer 在 HTP v79 上的延迟实测（2026-11-30）

## 结论（延迟已定，质量待验证）

240p（240×416，6 通道两帧）attention 流预测模型在掌机 NPU 上：

| 模型 | 精度 | p50 | p90 | 备注 |
|---|---|---|---|---|
| dim128 / FF256 / 4 层（随机权重） | FP16 | 7.02 ms | 7.10 | 未量化基线 |
| 同上 | **INT8** | **3.02 ms** | 3.08 | 量化后 2.3× |
| dim192 / FF384 / 6 层 | INT8 | 5.83 ms | 7.67 | 更大容量仍进 8.3ms 预算 |
| **训练过的 dim128/4L（含 LayerNorm）** | INT8 | **3.64 ms** | 3.67 | torch 训练→ONNX→QNN 全链路 |

对照：IFRNet-S 光流（240×416 INT8）历史实测 12.0 ms；30→60fps 预算 16.7 ms，60→120fps 预算 8.3 ms。

**结论：240p 小 Transformer 在 NPU 上完全进得了插帧预算，且还有容量空间。**

## 可复现链路

1. **建模/训练**（PC，`tools/train_flow.py`）
   - 结构：Conv8x8 patch embed → N×[LayerNorm→Q/K/V→Softmax→AV→残差→FFN] → flow 头（token 级 30×52）
   - 0.58M 参数，CPU 训练 batch2 ≈ 0.32 s/step（240p）
   - 损失：photometric L1（warp A 到中间帧 vs GT 中间帧），可加平滑项与教师蒸馏
   - 导出：`torch.onnx.export(..., dynamo=False, opset=13)`（新导出器会走 onnx_ir 外部数据，被沙箱拦）
2. **ONNX → cpp/bin**（PC，QAIRT 2.52 x64）：`tools/run_converter.py qnn-onnx-converter -i model.onnx -o out --input_list calib.txt`
   - 加 `--input_list` 即 INT8 量化（校准数据：6×240×416 float32 raw）
3. **cpp/bin → model.so**（掌机，2.47 + g++）：复制 `~/npu-fg-retired-20261127/cbgen/mymlg` 模板替换 jni/ 后
   `make -f Makefile.oe-linux-aarch64-gcc11.2 CXX=g++ QNN_MODEL_LIB_NAME=libX.so`
4. **model.so → context.bin**（掌机，2.47）：`qnn-context-binary-generator --model libX.so --backend libQnnHtp.so --config_file htp_backend_config.json`
5. **测延迟**：`sudo LD_LIBRARY_PATH=/usr/lib64/vela-npu ifrnet_bench ctx.bin /usr/lib64/vela-npu 50`

## 踩过的坑（重要）

- **运行时必须 2.47**：掌机 DSP 固件只认 2.47 skel；2.52 的 libQnnHtp 会 `openSessionForPriority failed 0x80000442`，
  表现为 device creation failure。2.52 只用于 PC 侧转换。
- `qnn-model-lib-generator` 会假报 “Failed to compile”，手动 make 同一 Makefile 稳定成功。
- `qnn-context-binary-generator --binary_file foo` 实际生成 `foo.bin`（bench 参数写实际名）。
- QNN 把输入从 NCHW 转成 **NHWC**（`[1,240,416,6]`），输出 `[1,2,30,52]`。
- INT8 量化的输入 dtype 是 uint8（QNN_DATATYPE_UFIXED_POINT_8），预处理要去掉 float 缩放。

## 真实视频训练实验（2026-11-30 21:00）

数据源：B 站（YouTube 在本机不可达）。`yt-dlp` 直接拿 BV 号可下载，未登录最高 1080p30。
已下黑神话悟空 1080p30（96 MB，5750 帧），解码为 240×416 帧数组（3600 帧）。

**数据洞察**：该片 57% 帧是静态/过场（|f[i+1]-f[i]| < 0.005），中位数 0.0019 —— 纯剧情片当训练集
会让模型塌缩到“零光流 = 复制 A”。

**训练结果（240p，photometric L1 + TV 平滑）**：

| 模型 | 步数 | 验证 PSNR | copy-A | blend |
|---|---|---|---|---|
| 纯 attention token flow | 1500 | 25.80 | 25.78 | 27.86 |
| attention + conv refine（全分辨率 flow） | 1500 | 25.77 | 25.78 | 27.86 |
| 同上 + 运动帧加权采样 | 1200 | 26.23 | 26.16 | 28.49 |

结论：**目前模型 ≈ 复制 A，打不过 blend 基线**。原因：单尺度 L1 + 零光流初始化学不到大位移；
数据以静态镜头为主。下一步：多尺度 photometric loss、真实战斗/跑图素材（不是宣传片）、更长训练、
或先用小黄鸭 quality 帧做教师信号。

**混合模型延迟**（attention 128/4L + 3 层 conv refine，全分辨率 flow 输出）：
HTP INT8 **p50 5.23 ms**（纯 token-flow 版本 3.64 ms），仍在 8.3 ms 预算内。

## 下一步

1. **真实数据**：采真实游戏帧对（A,B）+ 中间帧 GT（120fps 抽帧，或用 LSFG quality 当教师）。
2. **训练 + 评测**：PSNR/SSIM vs GT；对比 IFRNet-S 与 LSFG perf 基线（44.45 / 47.65 dB）。
3. **集成**：复用 `~/npu-fg-retired-20261127/fuse/e2e_fuse`（NPU flow + GPU warp）上机。
