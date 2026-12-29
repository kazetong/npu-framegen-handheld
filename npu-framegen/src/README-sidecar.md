# gamescope 插帧 sidecar（NPU 光流）

## 为什么是 sidecar 而不是内联
NPU 光流实测 **p99 = 12.32ms**（200 次，min 11.87 / max 13.36），占 60Hz 帧预算 73.9%。
同步调用在 gamescope 合成线程里必掉帧 → 必须解耦：NPU 后台跑，合成线程只用上一次的结果。

## 延迟实测（1280x720 输入）
| 阶段 | 耗时 |
|---|---|
| 量化 + 缩放到 416x240（双线程并行） | **1.50 ms**（优化前 5.70） |
| NPU 光流推理 | 12.05 ms |
| 输出 4 张量拷贝（并行） | 0.24 ms |
| **socket 往返总计** | **p50 14.03 / p99 15.54 ms（93.2% 预算）** |

## 协议
unix socket + SCM_RIGHTS 传 fd。

```
request : FgRequest{magic=0x46475251, w, h, phase} + 2 fd  (prev, current, RGBA8888)
reply   : FgReply{magic=0x46475250, w, h, status}  + 4 fd  (flow0, flow1, mask, resid, planar uint8)
```

status: 0=ok, 2=缺 fd, 3=mmap 失败, 4=NPU 推理失败

## 构建与测试
```bash
cd ~/npu-fg/fuse
./build_sidecar.sh

# 起服务（需要 root：/dev/fastrpc + ADSP 固件）
sudo LD_LIBRARY_PATH=/var/home/armada/npu-fg/cbgen/lib:/usr/lib64/vela-npu \
     ADSP_LIBRARY_PATH=/usr/lib/rfsa/adsp \
  ./framegen_sidecar /tmp/fgtest.sock

# 另开终端测往返
sudo ./fg_client /tmp/fgtest.sock 1280 720 80

# 纯 NPU 延迟分布
sudo LD_LIBRARY_PATH=... ./npu_lat ../cbgen/outflowc/ifrnetflowc_ctx.bin.bin ../cbgen/lib 200
```

## 已知坑
- **缩放不能双线性逐像素**：5.7ms 直接吃掉预算；最近邻 + 双线程并行降到 1.5ms
- 输出必须 `memcpy` 到新 fd（QNN 输出缓冲下一轮会被覆盖）
- sidecar 单连接设计要改成循环 accept，否则客户端断开就退出
- root 权限是必需的（fastrpc / ADSP）

## 下一步
1. gamescope 侧加 socket client：合成前发上一对帧，收到光流后 GPU 做 warp+融合
2. 输出格式：现在回传 4 个 planar uint8 dma-buf，gamescope 侧需要按 qparams_c.txt 反量化
3. 异步化：当前仍是「发→等→收」阻塞，要改成 NPU 线程 + 结果队列，合成线程永不等待
