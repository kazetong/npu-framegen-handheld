# P1 layer 重建清单（从部署二进制符号表 + 字符串 + DWARF 推出，权威）

部署版函数（6）：EnsureInit / EnsurePresentImage / ExportPresentImage /
ExtraPresent / OnPresent / ReceiveFusedOnce / fg_dump / fg_plog
祖先版函数（不同架构）：EnsureOwnSwapchain / FillStagingFromFused / ReceiveFused / StatsTick

## 架构替换（最关键，不是小补丁）
祖先：自建 swapchain(EnsureOwnSwapchain) + pingpong 图像通过 GetMemoryFdKHR 导出纹理 fd
部署：在游戏 swapchain 上 extra present；抓帧走 CPU：
      swapchain → blit → canvas 纹理 → CmdCopyImageToBuffer → s_capBufHost(memfd)
      → ExportPresentImage 送 memfd ping-pong(s_altFd[2]) 给 sidecar
      sidecar 回融合 fd → ReceiveFusedOnce → wbp 写回 staging → fusedImage
      ExtraPresent: acquire 游戏 swapchain 图像 → blit fusedImage → present

## 必须补的状态/功能（按符号表）
### 抓帧
- s_bCapturePending（上一帧 blit 未完成则跳过，避免竞争）
- s_capturePix / s_captureW / s_captureH / s_captureValid / uCapWidth / uCapHeight
- s_capBufHost（读回缓冲 mmap）
- s_altFd[2] / s_altMap[2] / s_altSize（memfd 乒乓，必与 sidecar 协议一致）
- s_bFullCapturePending / s_pFullHost / s_pFullMem / s_uFullBytes（诊断全分辨率抓帧，仅 FG_DUMP）
### 画布
- s_uCanvasW / s_uCanvasH / s_bCanvasMode（FG_FUSE_FULL 等比缩放；EnsurePresentImage 按画布建纹理）
### 写回
- s_bFusedNeedsUpload / s_uFusedSeq / s_uSentSeq / s_nFusedStale
- s_nWbOk / s_nWbFail + wb staging buffer（fused fd → mmap → staging → CmdCopyBufferToImage）
- BGRA：s_bBgra 时上传前 R/B 交换；画布模式不交换（GPU fuse 保序）
### Extra present 管控
- s_nExtraOk / s_nExtraFail / s_nAcqFail / s_bExtraDisabled（acquire 连续失败后禁用）
### 诊断/导出
- s_ImageToMemory / s_ImageInfo / s_Exported / s_ExportableMemory（GetMemoryFdKHR 导出诊断）
- fg_dump：/tmp/fgdump/%s_%02d.raw、/tmp/fgdump-now 触发、每 tag 限额
- fg_plog：/tmp/fg-present.log（计数行 [epoch] real= extraOk= extraFail= acqFail=）
- agehist / exp: / extra: stale skip / wbp: 诊断行
### 开关
- s_bSkipBlit（诊断跳 blit）、s_bFullCapture、FG_SUBMIT_EVERY、FG_DUMP、FG_NO_WRITEBACK、FG_IMAGE_MARGIN

## 待加（部署版没有的新需求）
- ms 时间戳（[epoch_ms]），配合插件解析
