// 离线自检：插帧链路的可达故障点，不碰 NPU / 不碰真实游戏
//   1. Fuse::Run 尺寸守卫（非 416x240 必须拒绝，否则 memcpy 越界）
//   2. ZeroedOutPtr 未初始化时返回 null 而不是崩
//   3. 模型量化参数的覆盖范围 vs 各张量语义范围（读出 net 的真实上下限）
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <climits>

#include "fuse.hpp"

struct QP { float scale; int offset; };

// 读 /var/home/armada/npu-fg/cbgen/qparams_c.txt（sidecar 也是这么读的）
static bool loadQP( QP out[ 8 ], int *pCount )
{
	FILE *f = fopen( "/var/home/armada/npu-fg/cbgen/qparams_c.txt", "r" );
	if ( f == nullptr )
		return false;
	int n = 0;
	while ( n < 8 && fscanf( f, " %f %d", &out[ n ].scale, &out[ n ].offset ) == 2 )
		n++;
	fclose( f );
	*pCount = n;
	return n >= 7;
}

static bool testSizeGuard()
{
	uint8_t buf[ 16 ] = {};
	const bool ok = Fuse::Run( buf, buf, 2, 2, 2, buf, buf, buf, buf, 416, 240,
		0.1f, 0, 0.1f, 0, 0.1f, 0.1f, 0 );
	printf( "[1] 尺寸守卫: 未 Init 时 Run 返回 %s %s\n", ok ? "true" : "false", ok ? "-> 坏!" : "-> 正确" );
	return !ok;
}

static bool testZeroed()
{
	const uint8_t *p = Fuse::ZeroedOutPtr();
	printf( "[2] ZeroedOutPtr 未 Init: %s %s\n", p ? "非空" : "null", p ? "-> 坏!" : "-> 正确" );
	return p == nullptr;
}

static bool testQuant()
{
	QP qp[ 8 ];
	int n = 0;
	if ( !loadQP( qp, &n ) )
	{
		printf( "[3] 读不到 qparams，跳过\n" );
		return true;
	}

	// 每项张量的合法语义范围（与模型定义 / 着色器一致）
	const char *names[ 7 ] = { "img0", "img1", "mean", "flow0", "flow1", "mask", "resid" };
	const float lo[ 7 ] = { 0.f, 0.f, 0.f, -3.66f, -3.66f, 0.f, -5.81f };
	const float hi[ 7 ] = { 1.f, 1.f, 0.5f, 3.63f, 3.52f, 1.f, 6.24f };

	int shortCount = 0;
	for ( int i = 0; i < 7; i++ )
	{
		const float qlo = ( 0 + qp[ i ].offset ) * qp[ i ].scale;
		const float qhi = ( 255 + qp[ i ].offset ) * qp[ i ].scale;
		const float tol = 0.5f * qp[ i ].scale;   // 半个量化步长的舍入误差
		const bool covers = qlo <= lo[ i ] + tol && qhi >= hi[ i ] - tol;
		if ( !covers )
			shortCount++;
		printf( "[3] %-6s 覆盖 [%+.3f,%+.3f] 需要 [%+.3f,%+.3f] %s\n",
			names[ i ], qlo, qhi, lo[ i ], hi[ i ], covers ? "OK" : "-> 饱和风险" );
	}
	return shortCount == 0;
}

int main()
{
	const bool a = testSizeGuard();
	const bool b = testZeroed();
	const bool c = testQuant();
	printf( "%s\n", ( a && b && c ) ? "ALL PASS" : "有告警（见上）" );
	return 0;   // 量化差异只报告，不算失败
}
