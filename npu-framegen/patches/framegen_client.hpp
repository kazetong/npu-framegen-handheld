// gamescope -> framegen sidecar 的客户端。
//
// 设计：合成线程绝不阻塞等 NPU。
//   - 每帧把「上一帧 + 当前帧」的像素塞给后台线程
//   - 后台线程串行发请求、收结果，结果放进"最新槽"，旧结果直接丢弃
//   - 合成时只读最新槽；没有就退回 mode 0（纯混合）

#pragma once

#include <cstdint>
#include <vector>

namespace gamescope_framegen {

struct FlowResult
{
	int32_t width = 0;
	int32_t height = 0;
	std::vector<uint8_t> flow0;   // w*h*2 planar uint8
	std::vector<uint8_t> flow1;
	std::vector<uint8_t> mask;    // w*h uint8
	std::vector<uint8_t> resid;   // w*h*3 planar uint8
	float qFlow[2] = { 0.0f, 0.0f };
	int32_t qFlowOff[2] = { 0, 0 };
	float qMask = 0.0f;
	float qResid = 0.0f;
	int32_t qResidOff = 0;
	uint64_t seq = 0;
};

// 连接 sidecar。返回 false 表示没有 sidecar 在跑，调用方应退回纯混合。
bool Connect( const char *pszSocketPath );

void Disconnect( void );

bool IsConnected( void );

// 把一个 RGBA8888 帧交给后台线程。内部拷贝，调用方可立即返回。
// seq 单调递增，仅用于丢弃过期结果。
void Submit( const uint8_t *pRGBA, int width, int height, uint64_t seq );

// 取最新结果。bTakeLatest=false 时只偷窥不消费。
// 没有新结果返回 false。
bool Acquire( FlowResult *pOut, bool bConsume );

// 统计：已提交 / 已完成 / 丢弃
void GetStats( uint64_t *pSubmitted, uint64_t *pCompleted, uint64_t *pDropped );

}  // namespace gamescope_framegen
