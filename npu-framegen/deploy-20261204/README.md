# NPU 光流插帧 · 部署包（2026-12-04）

模型：patch-16 Transformer 光流（0.78M，INT8），输入 416x240 RGB 双帧，输出 1/4 分辨率光流 104x60x2。

## 目录
- `model/attnflow_p16_ctx.bin`  QNN context（1.09MB）
- `model/libattnflow_p16.so`    模型库（备用）
- `runners/qnnwarp`             单帧验证（NPU→CPU warp→出帧 raw）
- `runners/qnnbench`            纯测速
- `daemon/fg_daemon`            常驻 daemon（socket + 模型常驻 + memfd 回传光流）
- `daemon/fg_client`            测试客户端（测往返延迟）

## 实测（掌机）
| 指标 | 数值 |
|---|---|
| NPU 单次推理 | 1.25-1.28 ms |
| daemon 往返（含 socket + memcpy + memfd） | avg 2.16-2.31 ms / best 2.11 |
| 光流与参考一致性 | mean 0.015 px / max 0.125 px |
| 60Hz 预算占比 | 13% |

## 运行
```bash
export LD_LIBRARY_PATH=/usr/lib64/vela-npu:$LD_LIBRARY_PATH
./daemon/fg_daemon model/attnflow_p16_ctx.bin /usr/lib64/vela-npu /tmp/fgd.sock
./daemon/fg_client /tmp/fgd.sock img0.raw img1.raw out_flow.raw 50
```

## 未做（落地前必须解决）
1. **接入方式未定**：gamescope 不走标准 swapchain，Vulkan 层拦不到；外部进程 mmap 游戏 dma-buf 会掉到 48fps（历史实测）。候选：Vela 式进程内层 / CPU blit / 接受 48fps
2. **NPU 互斥**：HTP v79 缺陷要求 2 HVX 线程，且不能与 vela-npu、小黄鸭同开
3. **帧时序**：当前假设有 A/B 两帧，实际管线要处理 phase 与丢帧

## 2026-12-04 上午：部署与层适配进度

### 已完成
- vela-npu.service 已 stop + disable
- 小黄鸭 LSFG 层 manifest 已改名 `.off-20261204`（启动项里的 `~/.lsfg-arm64` 也已从 RE4 去掉）
- Decky 插件安装到 `~/homebrew/plugins/framegen`（LP 后端主逻辑见 main.py）
- RE4 (1196590) 启动项：`FRAMEGEN_NPU=1 GAMESCOPE_FRAMEGEN_SOCKET=... FG_INSERT=1 armada-game-launch %command%`
- sidecar 已换成 patch-16 Transformer（fuse 改为单光流、支持任意输入尺寸缩放到 416x240）
- 层修了三处协议/生命周期 bug：FgRequest 加 bpp、FGRN+phase 交替、EnsureInit 不再置 InitDone（重连）

### 未解决（下次继续）
- 层抓帧内容仍是噪声/色块：swapchain image 由 WSI 建，层拿不到 VkDeviceMemory，
  现在从常驻纹理 copyImageToBuffer，blit 结果不对（布局或 turnip 上的 blit 到 LINEAR 常驻纹理有问题）。
  已试：修正 oldLayout 链、去掉多余 barrier、FG_NO_WRITEBACK 关闭写回，均仍为杂色块。
- sidecar 在层断开后会静默退出（进程消失），需查是池化缓冲被释放还是 accept 路径异常。
- 端到端：sidecar 单测 6.3ms（quant 0.9/infer 3.5/fuse 0.32/outcopy 1.8），但游戏链路还没拿到真实帧。

### 回滚
```bash
sudo systemctl enable --now vela-npu.service
mv ~/.local/share/vulkan/implicit_layer.d/VkLayer_LSFGVK_ARM64_frame_generation.json.off-20261204 \
   ~/.local/share/vulkan/implicit_layer.d/VkLayer_LSFGVK_ARM64_frame_generation.json
mv ~/.local/share/vulkan/implicit_layer.d/VkLayer_framegen.json{,.off}
cp ~/.config/crush/framegen-redeploy-20261204/localconfig.vdf.bak-* \
   ~/.local/share/Steam/userdata/<steamid>/config/localconfig.vdf
```
