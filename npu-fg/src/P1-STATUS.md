# P1 重建状态

## sidecar（已完成 ✅）
源码: src/sidecar/framegen_sidecar.cpp (由 12/1 祖先 + 移植增强)
二进制: src/build/framegen_sidecar.p1 (88,840B)

已移植:
- 720p/540p 画布合成 (FG_FUSE_FULL / FG_FUSE_MAX_W/H)，GPU fuse 画布路径
- CPU 兜底：模型分辨率 fuse + 双线性 upscaleRGBA
- reply 返回画布尺寸；dump 尺寸随画布
- heartbeat + 空闲超时分级（无帧 10s / 有帧 300s）
- Vela 互斥（处理帧时停 vela-npu；无客户端 30s 且无层加载时恢复）
- recvFds EAGAIN 处理（SO_RCVTIMEO 2s）

验证（vkcube 540p 画布）:
- [fuse] initialized (1920x540 max) ✓
- 单帧: quant 1.2 / infer 3.5 / fuse 0.56 / outcopy 3.0 ms ✓
- Vela 自动停止 ✓

## layer（待做）
祖先 12/1 65353B → 需补：memfd 乒乓抓帧、BGRA 交换、fused 上传标志、drain、
画布纹理、插帧前置、ms 时间戳、agehist/dump。

## NPU 锁频（路径已确认，待实现）
QnnDevice_getInfrastructure(QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF)
→ perfInfra.createPowerConfigId/setPowerConfig (DCVS_V3, powerMode=PERFORMANCE)

## 2026-12-07 真游戏验证（鬼泣5）
- 新 pair 构建: layer-a.test.so 162888B, framegen_sidecar.p1 88840B
- vkcube: ✅ 画布链路、fused 回传、present 计数全部正常
- DMC5: ❌ 层加载/连接/blit 正常，send=300 全部成功，但 sidecar 只处理到 3 帧
- 根因: 3 个层进程（loader+渲染+dxgi）各建连接；sidecar 单客户端 FIFO，
  渲染进程的 300 条请求排在自己 socket 里，sidecar 服务的是空连接
- 下一步: sidecar 改多客户端（poll listen + 所有 client），或层侧只让渲染进程连接
- 已恢复: 部署版二进制 + DMC5 原启动项（Vela），无残留进程
