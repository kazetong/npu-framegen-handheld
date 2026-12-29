#pragma once
// sidecar 里的 GPU 合成：NPU 光流 + RGBA 双帧 -> 插帧结果
//
// 为什么放在 sidecar 而不是 layer：
//   layer 里做 GPU submit 会和应用的队列冲突（实测在 present 内 QueueSubmit 死锁）。
//   sidecar 有独立的 VkDevice，完全隔离。

#include <cstdint>
#include <string>

namespace Fuse {

// 初始化。spv 路径 + 最大分辨率（决定 buffer 尺寸上限）。
bool Init( const char *pszSpvPath, int maxWidth, int maxHeight );

// 单次合成。img0/img1 是 RGBA8（stride 以像素计），
// flow/mask/resid 是模型输出的 planar uint8（尺寸为 modelW x modelH）。
// 输出写到内部 buffer，用 OutPtr() 取。
bool Run( const uint8_t *pImg0, const uint8_t *pImg1, int width, int height, int stridePx,
          const uint8_t *pFlow0, const uint8_t *pFlow1, const uint8_t *pMask, const uint8_t *pResid,
          int modelW, int modelH,
          float qFlow0Scale, int qFlow0Off,
          float qFlow1Scale, int qFlow1Off,
          float qMaskScale,
          float qResidScale, int qResidOff );

// 合成结果的 RGBA8 数据（width*height*4 字节）
const uint8_t *OutPtr();

// 最近一次合成的耗时（毫秒）
double LastMs();

// 释放
void Shutdown();

}  // namespace Fuse
