#pragma once
// sidecar 里的 GPU 合成：NPU 光流 + RGBA 双帧 -> 插帧结果
//
// 输入布局与 cpuFuse() 一致：光流在模型分辨率（交错 2ch uint8），
// 图像在抓帧分辨率（packed RGBA8），mask uint8，resid planar uint8。
// 放在 sidecar 而不是 layer，是因为 layer 里做 QueueSubmit 会和应用的队列冲突。

#include <cstdint>
#include <string>

namespace Fuse {

// 初始化。spv 路径 + 图像最大尺寸 + 光流模型最大尺寸。
bool Init( const char *pszSpvPath, int maxWidth, int maxHeight, int maxModelW, int maxModelH );

// 单次合成。img0/img1 是 RGBA8（stride 以像素计），flow/mask/resid 是模型分辨率。
bool Run( const uint8_t *pImg0, const uint8_t *pImg1, int width, int height, int stridePx,
          const uint8_t *pFlow0, const uint8_t *pFlow1, const uint8_t *pMask, const uint8_t *pResid,
          int modelW, int modelH,
          float qFlow0Scale, int qFlow0Off,
          float qFlow1Scale, int qFlow1Off,
          float qMaskScale, float qResidScale, int qResidOff,
          float flowSign, float bias, float gain, int maskInv );

// 合成结果的 RGBA8 数据（width*height*4 字节）
const uint8_t *OutPtr();

// 最近一次合成的耗时（毫秒）
double LastMs();

void Shutdown();

}  // namespace Fuse
