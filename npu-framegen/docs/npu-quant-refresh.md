# 量化重跑备忘（flow2x / 任何重新量化）

前置：需要 **x86_64 Linux**（本机 aarch64 的 qairt-converter 要求 Python 3.12，容器也跑不了 x86）。

## 1. 导出 ONNX（本机可做，torch 容器里）

```bash
podman run --rm -v /tmp:/work:Z -w /work/pv python:3.10-slim sh -c \
 "pip install -q --upgrade pip setuptools wheel; \
  pip install -q numpy==1.22.4; \
  pip install -q torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu; \
  pip install -q imageio onnx; python export_onnx.py"
```

产物 `/tmp/flow2x.onnx`（输入 img0/img1 NCHW 1x3x240x416 FP32，embt 1x1x1x1，输出 flow0/flow1/mask）。
`export_onnx.py` 在 `/tmp/pv/`；权重 `IFRNet_Vimeo90K.pth`（HuggingFace `pavlichenko/ifrnet_vimeo`）。
注意脚本里用 `torch.from_file` 读 uint8 再 `.float()`，**不要用 `torch.from_numpy`**（这套 torch+numpy 会报 "Numpy is not available"）。

## 2. 校准集

`/tmp/flow2x_onnx_calib/`：24 张 npz（img0/img1/embt），用 `fg_img_src.raw` 轻微平移 ±3px 生成，
`list.txt` 一行一个文件名（不带扩展名）。需要更「真实」就换游戏实拍帧。

## 3. 转换 + 生成 context（x86 机器）

```bash
export PYTHONPATH=~/npu-fg/qairt247lib/python        # 注意不是 cbgen
qairt-converter --input_network flow2x.onnx \
  --input_dim img0 1,3,240,416 --input_dim img1 1,3,240,416 --input_dim embt 1,1,1,1 \
  --input_list list.txt --out_names flow0 flow1 mask \
  --output_path flow2x_q8
# 得到 flow2x_q8.cpp + .bin，套 mymlgflowc/ 的 Makefile 编 lib，再用
qnn-context-binary-generator --backend libQnnHtp.so --model flow2x_q8.cpp --output_dir outflow2x ...
```

## 4. 换模型三件事

1. `qparams_c.txt` 前 4 行换成新模型的量化参数（从生成的 .cpp 里读 scale/offset）。
2. `outflowc/ifrnetflowc_ctx.bin.bin` 备份后替换新 context。
3. sidecar 重启：`systemctl restart framegen-sidecar`，看 `/run/user/1000/framegen-status.json`。

## 5. flow2x 的用途

`~/npu-fg/cbgen/flow2x/jni/flow2x.cpp` 是把原模型的 4 个输出 scale 全部乘 2
（输入 scale 已由 1/255 改为 2/255），用来验证「光流位移在管线里被放大 2 倍」的猜想。
**未编译、未验证**，等黑屏问题解决后再用。
