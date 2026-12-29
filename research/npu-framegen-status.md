# NPU 插帧工程状态（2026-11-26 深夜，最新）

## 目标
自研 NPU 帧生成：Vulkan 层抓帧 → NPU 光流 → GPU 合成 → 显示。替代不可用的高通 AFME。

## 已打通（全部实测）
1. 层：基于 vkShade fork（~/npu-fg/refs/vkShade），源码 hooks/hooks_swapchain.cpp 改了：
   - 设备扩展注入（external_memory / dma_buf / timeline）
   - 416x240 抓帧 image（LINEAR，dma-buf 导出 fd）
   - 每帧 blit 当前帧→抓帧图（~0.6ms）
   - IPC：unix SOCK_STREAM，单请求在途流控，先收后发；SO_RCVTIMEO=3ms；失败重连
   - fused 数据：sidecar 回传 header+fd+raw(399360B)，层 memcpy 到 staging buffer（HOST_COHERENT+flush）
   - 替换写回：blit staging→VkImage→swapchain（默认关闭 FG_WRITEBACK）
2. sidecar：~/npu-fg/fuse/framegen_sidecar（systemd framegen-sidecar.service）
   - QNN 2.47 HTP v79，IFRNet flow INT8 240x416，O=3 优化 context（cbgen/outflowc/）
   - 实测：quant 1.3-1.8ms，infer 6.6-11ms，fuse 0.6-6ms，raw 回传 copy 10-27ms
   - 协议：FgRequest{magic 0x46475251,w,h,phase}+2fd；FgReply{magic 0x46475250,w,h,status,hasFused}+5fd+raw
3. 安装：~/.local/lib/libvkshade.so + ~/.local/share/vulkan/implicit_layer.d/VkLayer_vkshade_npu.json（全局自动加载；MANIFEST 关键：必须有 functions 段 vkShade_GetInstanceProcAddr/vkShade_GetDeviceProcAddr）
   旧 vkroots 层 manifest 已改 .disabled

## 当前问题（需要排查/解决）
1. **替换模式闪烁**：层把 fused 覆盖到游戏 swapchain 图像后，屏幕在游戏画面与纯色间闪烁。
   - 已尝试：HOST_COHERENT 内存 + FlushMappedMemoryRanges + host→transfer barrier；仍闪。
   - 怀疑：与 vkShade 自身渲染通道的 image 布局冲突（barrier oldLayout 假设 PRESENT_SRC，实际可能不同），或覆盖原帧本身违反 WSI 语义。
   - 当前措施：写回默认关闭（FG_WRITEBACK=1 才开），无视觉效果但已不闪。

2. **extra present 未实现**：需要原帧正常 present + 额外 present 插帧帧（lsfg-vk 的层在做这事，参考 https://github.com/PancakeTAS/lsfg-vk）。
   - 需解决：vkAcquireNextImageKHR 额外 acquire、present 双帧时序、图像泄漏防护、queue family 匹配、与游戏 present 交错。
   - 相关接口：VK_KHR_external_memory_fd / VK_KHR_synchronization2 / timeline semaphore。

3. 其它待办：sidecar 吞吐（raw 回传 400KB 30fps 上限）、退出崩溃（vkShade teardown pure virtual）、PEAK 实测（替换模式需 FG_WRITEBACK=1 且会闪）。

## 验证方法
- vktri：`cd ~/npu-fg/fuse/layer && env DISPLAY=:0 XDG_RUNTIME_DIR=/run/user/1000 WAYLAND_DISPLAY=gamescope-0 timeout 40 ./vktri`
  日志：`[m3] replaced frames=` 出现即层内写回生效。
- sidecar 状态：`cat /run/user/1000/framegen-status.json`
- 服务：`systemctl status framegen-sidecar`；NPU 互斥：vela-npu 与 framegen 不能同时跑。
- 层日志：`journalctl -b | grep vkShade`

## 请管家排查
1. 替换模式闪烁的根因（image 布局/时序/WSI 语义），给出安全修法
2. extra present 在 Vulkan 层的可行实现方案（参考 lsfg-vk），最小改动路径
3. 400KB raw 回传的吞吐优化（零拷贝/共享内存/memfd）
建议先只读分析，给出方案与风险，不要直接改设备。
