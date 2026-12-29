// 插帧 Vulkan 层（NPU 光流）
//
// 挂载位置：游戏进程内。参照本机已在生产的 VkLayer_VELA_npu.so。
//
// 关键设计（这是与之前 gamescope 内实现掉 20% 帧率的区别）：
//   1. 拦 vkAllocateMemory / vkBindImageMemory，让 image 用可导出的内存
//   2. swapchain image 的 dma-buf fd 只导出一次，sidecar 常驻持有并缓存 mmap
//   3. 不在关键路径做 unix socket 往返同步
//
// 启用：
//   FRAMEGEN_NPU=1
//   GAMESCOPE_FRAMEGEN_SOCKET=/tmp/gs-fg.sock

#include "vkroots.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <mutex>
#include <unordered_map>

#include <unistd.h>
#include <time.h>
#include <poll.h>
#include <thread>
#include <atomic>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <errno.h>
#include <poll.h>
#include <cstdarg>

namespace FrameGen {

// 诊断日志落盘：游戏进程的 stderr 在启动后进不了 journal，只能自己写文件。
// Proton 容器里 /tmp 是私有的，所以优先 HOME，其次 /tmp。
static void FgLog( const char *fmt, ... )
{
	static FILE *s_pFile = [] () -> FILE * {
		const char *pHome = getenv( "HOME" );
		char rgchPath[ 512 ];
		FILE *p = nullptr;
		if ( pHome && *pHome )
		{
			snprintf( rgchPath, sizeof( rgchPath ), "%s/fglayer.log", pHome );
			p = fopen( rgchPath, "a" );
		}
		if ( !p )
			p = fopen( "/tmp/fglayer.log", "a" );
		return p;
	}();

	if ( !s_pFile )
		return;

	va_list ap;
	va_start( ap, fmt );
	struct timespec ts;
	clock_gettime( CLOCK_MONOTONIC, &ts );
	fprintf( s_pFile, "[fglayer %d %9.1f] ", (int)getpid(),
	         (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0 );
	vfprintf( s_pFile, fmt, ap );
	va_end( ap );
	fputc( '\n', s_pFile );
	fflush( s_pFile );
}

static constexpr uint32_t k_MagicReq = 0x46475251u;
static constexpr uint32_t k_MagicReqNew = 0x4647524Eu;

struct FgRequest
{
	uint32_t magic;
	uint32_t width;
	uint32_t height;
	int32_t  phase;
	uint32_t bpp;
	uint32_t seq;
	uint32_t bgra;
};

static constexpr uint32_t k_ModelW = 448;
static constexpr uint32_t k_ModelH = 252;

static bool        s_bEnabled  = false;
static int         s_nSock     = -1;
static bool        s_bInitDone = false;

static std::mutex  s_Mutex;
static std::unordered_map<VkImage, VkDeviceMemory> s_ImageToMemory;
static std::unordered_map<VkDeviceMemory, bool>    s_ExportableMemory;
static std::unordered_map<VkImage, bool>           s_Exported;
// vkQueuePresentKHR 只给 VkQueue，需要反查 VkDevice
static std::unordered_map<VkQueue, VkDevice>       s_QueueToDevice;
// present 时用的常驻 exportable 纹理（只建一次）
struct PresentState {
	VkDevice         device     = VK_NULL_HANDLE;
	VkImage          image      = VK_NULL_HANDLE;
	VkDeviceMemory   memory     = VK_NULL_HANDLE;
	VkImage          image2     = VK_NULL_HANDLE;
	VkDeviceMemory   memory2    = VK_NULL_HANDLE;
	int              fdA        = -1;
	int              fdB        = -1;
	int              nFgCur     = 0;
	VkImageView      view       = VK_NULL_HANDLE;
	VkCommandPool    pool       = VK_NULL_HANDLE;
	VkCommandBuffer  cmd        = VK_NULL_HANDLE;
	VkFence          fence      = VK_NULL_HANDLE;
	VkFence          fence2     = VK_NULL_HANDLE;
	bool             bSubmitPending2 = false;
	VkImage          fusedImage  = VK_NULL_HANDLE;
	VkDeviceMemory   fusedMemory = VK_NULL_HANDLE;
	int              fusedFd     = -1;
	VkImageLayout    fusedLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	VkFormat         fusedFormat = VK_FORMAT_UNDEFINED;
	uint32_t         nUploadedSeq = 0;
	bool             bFusedReady = false;
	uint32_t         width      = 0;
	uint32_t         height     = 0;
	VkFormat         format     = VK_FORMAT_UNDEFINED;
	bool             bReady     = false;
	bool             bFdSent    = false;
	bool             bSubmitPending = false;
	VkSwapchainKHR   swapchain  = VK_NULL_HANDLE;
	// 插帧专用 swapchain（独立于游戏自己的 WSI swapchain）：
	// 直接往游戏的 WSI 图像上额外 present 会破坏 gamescope WSI 状态，跑一段时间必崩。
	VkSurfaceKHR     surface    = VK_NULL_HANDLE;
	VkSwapchainKHR   ownSwapchain = VK_NULL_HANDLE;
	VkFormat         ownFormat  = VK_FORMAT_UNDEFINED;
	VkColorSpaceKHR  ownColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
	VkSurfaceTransformFlagBitsKHR ownPreTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
	VkCompositeAlphaFlagBitsKHR ownCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
	uint32_t         ownW = 0, ownH = 0;
	std::vector<VkImage> ownImages;
	std::vector<VkImageLayout> ownLayouts;
	VkSemaphore      extraAcqSems[ 4 ]{};
	VkSemaphore      extraPresSems[ 4 ]{};
	int              nExtraSemIdx = 0;
	VkFence          extraFence = VK_NULL_HANDLE;
	VkCommandPool    extraPool  = VK_NULL_HANDLE;
	VkCommandBuffer  extraCmd   = VK_NULL_HANDLE;
	bool             bExtraPending = false;
};
static PresentState s_Present;

// ---- 实时帧率监控：每秒统计一次真实 present 与成功插入的合成帧 ----
static bool s_bExtraDidPresent = false;
static bool s_bSuppressSend = false;   // 排查用：只抓帧不向 sidecar 发请求
// 帧序号守卫：sidecar 回包带它算这张合成帧对应的请求序号。
// 只有比「最后一次插入」更新的合成帧才允许插入，防止同一帧被反复 present。
static uint32_t s_nReqSeq = 0;
// 最近一次「已发给 sidecar」的请求序号 = 当前这一帧的配对序号。
// 插帧必须等这一号的结果，否则插进来的是上一对（帧序错位 → 回跳）。
static uint32_t s_nLastSentSeq = 0;
static uint32_t s_nFusedSeq = 0;
static uint32_t s_nLastInsertedSeq = 0;

static uint32_t PresentBpp()
{
	switch ( s_Present.fusedFormat )
	{
		case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
		case VK_FORMAT_A2B10G10R10_SNORM_PACK32:
		case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
		case VK_FORMAT_A2R10G10B10_SNORM_PACK32:
			return 10;
		default:
			return 4;
	}
}

// 交换链是不是 BGRA 字节序（DMC5 常见）。sidecar 需要按真实通道顺序读入/写出，
// 否则红蓝互换会让光流模型算出乱流，插帧变成拉丝。
static uint32_t PresentBgra()
{
	switch ( s_Present.fusedFormat )
	{
		case VK_FORMAT_B8G8R8A8_UNORM:
		case VK_FORMAT_B8G8R8A8_SRGB:
			return 1;
		default:
			return 0;
	}
}
static double now_ms()
{
	struct timespec t;
	clock_gettime( CLOCK_MONOTONIC, &t );
	return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}
static void StatsTick( bool bReal, bool bExtra )
{
	static uint64_t nReal = 0, nExtra = 0;
	static double t0 = 0;
	if ( bReal ) nReal++;
	if ( bExtra ) nExtra++;
	double now = now_ms();
	if ( t0 == 0.0 ) { t0 = now; return; }
	double dt = now - t0;
	if ( dt < 1000.0 ) return;
	double rf = (double)nReal * 1000.0 / dt;
	double ef = (double)nExtra * 1000.0 / dt;
	FILE *f = fopen( "/var/home/armada/.cache/npu-fg/layer-stats.json", "w" );
	if ( f )
	{
		fprintf( f, "{\"realFps\":%.1f,\"insertFps\":%.1f,\"totalFps\":%.1f,\"real\":%llu,\"insert\":%llu}\n",
			rf, ef, rf + ef, (unsigned long long)nReal, (unsigned long long)nExtra );
		fclose( f );
	}
	nReal = nExtra = 0;
	t0 = now;
}
// swapchain image -> (swapchain 尺寸/格式)，blit 时要用
struct SwapchainInfo { uint32_t width; uint32_t height; VkFormat format; };
static std::unordered_map<VkImage, SwapchainInfo> s_ImageInfo;
struct SwapchainEntry { std::vector<VkImage> images; SwapchainInfo info; };
static std::unordered_map<VkSwapchainKHR, SwapchainEntry> s_SwapchainImages;
static uint32_t    s_uWidth  = 0;
static uint32_t    s_uHeight = 0;

static bool SendFds( int sock, const void *pHdr, size_t hdrLen, const int *pFds, int nFds )
{
	struct iovec iov{ const_cast<void *>( pHdr ), hdrLen };
	char cbuf[ CMSG_SPACE( sizeof( int ) * 4 ) ];
	memset( cbuf, 0, sizeof cbuf );

	struct msghdr msg{};
	msg.msg_iov = &iov;
	msg.msg_iovlen = 1;
	if ( nFds > 0 )
	{
		msg.msg_control = cbuf;
		msg.msg_controllen = CMSG_SPACE( sizeof( int ) * nFds );
		struct cmsghdr *c = CMSG_FIRSTHDR( &msg );
		c->cmsg_level = SOL_SOCKET;
		c->cmsg_type = SCM_RIGHTS;
		c->cmsg_len = CMSG_LEN( sizeof( int ) * nFds );
		memcpy( CMSG_DATA( c ), pFds, sizeof( int ) * nFds );
	}
	return sendmsg( sock, &msg, MSG_DONTWAIT | MSG_NOSIGNAL ) >= 0;
}

// 启动项/环境里的 FG_EXTRA_PRESENT 不再作为开关：gamescope 的 WSI 一个 surface
// 只支持一个 swapchain，额外 present 必须显式放标记文件才开（可运行时切换）。
static bool FgExtraPresentEnabled()
{
	return access( "/var/home/armada/.cache/npu-fg/extra_present", F_OK ) == 0;
}

// 把融合帧写回游戏交换链（replacement）会改变画面：320x180 的结果放大到 1920x1080，
// 一旦光流/融合有任何偏差就是满屏扭曲。默认只让 NPU 跑（送帧+收结果），不动画面；
// 要试「写回」视觉必须显式放标记，方便 A/B 和出问题时一键回退。
static bool FgWritebackEnabled()
{
	return access( "/var/home/armada/.cache/npu-fg/writeback", F_OK ) == 0;
}

static void EnsureInit()
{
	if ( s_bInitDone )
		return;
	// 连接失败不要放弃：sidecar 重启要 ~12 秒初始化，每 30 次呈现重试一次
	static uint32_t s_nInitTries = 0;
	if ( ( s_nInitTries++ % 30 ) != 0 )
		return;

	const char *psz = getenv( "GAMESCOPE_FRAMEGEN_SOCKET" );
	if ( psz == nullptr || *psz == '\0' )
	{
		fprintf( stderr, "[fglayer] no GAMESCOPE_FRAMEGEN_SOCKET, inactive\n" );
		return;
	}

	// 候选 socket 路径：环境变量优先，其次 home 路径（Proton 容器看不到 /run/user）
	const char *pszCandidates[ 3 ] = {
		psz,
		"/var/home/armada/.cache/framegen/framegen.sock",
		"/run/user/1000/gamescope-framegen.sock",
	};
	int sock = -1;
	const char *pszUsed = nullptr;
	for ( int ci = 0; ci < 3; ci++ )
	{
		const char *pszTry = pszCandidates[ ci ];
		if ( pszTry == nullptr || *pszTry == '\0' )
			continue;
		int s = socket( AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0 );
		if ( s < 0 )
			continue;
		struct sockaddr_un addr{};
		addr.sun_family = AF_UNIX;
		strncpy( addr.sun_path, pszTry, sizeof( addr.sun_path ) - 1 );
		if ( connect( s, (struct sockaddr *)&addr, sizeof addr ) < 0 )
		{
			close( s );
			continue;
		}
		sock = s;
		pszUsed = pszTry;
		break;
	}
	if ( sock < 0 )
	{
		fprintf( stderr, "[fglayer] cannot connect to any socket (%s), passthrough\n", psz );
		return;
	}

	s_nSock = sock;
	s_bEnabled = true;
	s_bInitDone = true;
	fprintf( stderr, "[fglayer] connected to %s\n", pszUsed );
	FgLog( "init: connected %s", pszUsed );
}

static void ExportAndSubmit( const vkroots::VkDeviceDispatch &dispatch, VkDevice device, VkImage image )
{
	if ( !s_bEnabled )
		return;

	VkDeviceMemory mem = VK_NULL_HANDLE;
	{
		std::lock_guard lock( s_Mutex );
		if ( s_Exported.count( image ) )
			return;
		auto it = s_ImageToMemory.find( image );
		if ( it == s_ImageToMemory.end() )
			return;
		mem = it->second;
	}

	VkMemoryGetFdInfoKHR fdInfo{ VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR };
	fdInfo.memory = mem;
	fdInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

	int fd = -1;
	// 解析真正的 vkGetMemoryFdKHR（dispatch 里的是本层自己，会递归）
	static PFN_vkGetMemoryFdKHR s_pfnGetFd = nullptr;
	if ( s_pfnGetFd == nullptr )
		s_pfnGetFd = (PFN_vkGetMemoryFdKHR)dispatch.GetDeviceProcAddr( device, "vkGetMemoryFdKHR" );
	if ( s_pfnGetFd == nullptr )
		return;
	if ( s_pfnGetFd( device, &fdInfo, &fd ) != VK_SUCCESS || fd < 0 )
		return;

	const int dupFd = dup( fd );
	close( fd );
	if ( dupFd < 0 )
		return;

	{
		std::lock_guard lock( s_Mutex );
		s_Exported[ image ] = true;
	}

	FgRequest req{ k_MagicReq, s_uWidth, s_uHeight, 1, PresentBpp(), 0, PresentBgra() };
	const int pass[ 2 ] = { dupFd, dupFd };
	const bool bOk = SendFds( s_nSock, &req, sizeof req, pass, 2 );
	close( dupFd );

	if ( bOk )
		fprintf( stderr, "[fglayer] exported image dma-buf %ux%u\n", s_uWidth, s_uHeight );
}


// 创建常驻 exportable 纹理（只调一次）
static bool EnsurePresentImage( const vkroots::VkDeviceDispatch &dispatch, VkDevice device,
                                uint32_t width, uint32_t height, VkFormat format )
{
	if ( s_Present.bReady )
		return true;

	VkExternalMemoryImageCreateInfo extImg{ VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO };
	extImg.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

	VkImageCreateInfo ici{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	ici.pNext = &extImg;
	ici.imageType = VK_IMAGE_TYPE_2D;
	ici.format = format;
	ici.extent = { k_ModelW, k_ModelH, 1 };
	ici.mipLevels = 1;
	ici.arrayLayers = 1;
	ici.samples = VK_SAMPLE_COUNT_1_BIT;
	// LINEAR + mappable：可以直接 mmap 读，避免在 present 里提交命令（会死锁）
	ici.tiling = VK_IMAGE_TILING_LINEAR;
	ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

	fprintf( stderr, "[fglayer] EnsurePresentImage: calling CreateImage\n" );

	// 直接走 loader 的下一层，避免经过本层 override（否则 LookupDispatch 会转回自己）
	static PFN_vkCreateImage s_pfnCreateImage = nullptr;
	if ( s_pfnCreateImage == nullptr )
	{
		auto pfn = dispatch.GetDeviceProcAddr( device, "vkCreateImage" );
		s_pfnCreateImage = (PFN_vkCreateImage)pfn;
		fprintf( stderr, "[fglayer] vkCreateImage resolved to %p\n", (void*)s_pfnCreateImage );
	}
	if ( s_pfnCreateImage == nullptr )
	{
		fprintf( stderr, "[fglayer] cannot resolve vkCreateImage\n" );
		return false;
	}

	fprintf( stderr, "[fglayer] about to call real vkCreateImage\n" );
	fflush( stderr );
	VkResult imgRes = s_pfnCreateImage( device, &ici, nullptr, &s_Present.image );
	fprintf( stderr, "[fglayer] real vkCreateImage returned %d\n", (int)imgRes );
	if ( imgRes != VK_SUCCESS )
	{
		fprintf( stderr, "[fglayer] CreateImage(exportable) failed\n" );
		return false;
	}

	VkMemoryRequirements req{};
	dispatch.GetImageMemoryRequirements( device, s_Present.image, &req );

	VkExportMemoryAllocateInfo expAlloc{ VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO };
	expAlloc.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

	VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
	mai.pNext = &expAlloc;
	mai.allocationSize = req.size;
	mai.memoryTypeIndex = 0;
	fprintf( stderr, "[fglayer] GetImageMemoryRequirements ok, size=%llu typeBits=0x%x\
", (unsigned long long)req.size, req.memoryTypeBits );

	// 找一个支持 device-local 的内存类型
	// 注意：VkQueueDispatch / VkDeviceDispatch 没有 GetPhysicalDeviceMemoryProperties，
	// 它是 instance 级函数，从 device 拿不到。改用常见设备内存类型探测。
	{
		VkPhysicalDeviceMemoryProperties mp{};
		// 逐个试：优先 HOST_VISIBLE（能 mmap），其次任意可用类型
		const char *envIdx = getenv( "FG_MEMTYPE" );
		if ( envIdx )
			mai.memoryTypeIndex = (uint32_t)atoi( envIdx );
		else
		{
			for ( uint32_t i = 0; i < 32; i++ )
				if ( req.memoryTypeBits & ( 1u << i ) ) { mai.memoryTypeIndex = i; break; }
		}
	}

	fprintf( stderr, "[fglayer] calling AllocateMemory typeIdx=%u\n", mai.memoryTypeIndex );
	fflush( stderr );
	VkResult allocRes = dispatch.AllocateMemory( device, &mai, nullptr, &s_Present.memory );
	fprintf( stderr, "[fglayer] AllocateMemory returned %d\n", (int)allocRes );
	if ( allocRes != VK_SUCCESS )
		return false;

	VkResult bindRes = dispatch.BindImageMemory( device, s_Present.image, s_Present.memory, 0 );
	fprintf( stderr, "[fglayer] BindImageMemory returned %d\n", (int)bindRes );
	if ( bindRes != VK_SUCCESS )
		return false;

	// 第二块 ping-pong 缓冲：sidecar 的协议要求每次请求带两块不同的 dma-buf
	// （fd0 = 另一格、fd1 = 本格），否则会一直判成重复帧、永远不出合成结果。
	{
		VkImage img2 = VK_NULL_HANDLE;
		VkResult r2 = s_pfnCreateImage( device, &ici, nullptr, &img2 );
		if ( r2 != VK_SUCCESS )
		{
			fprintf( stderr, "[fglayer] pingpong image2 create failed %d\n", (int)r2 );
			return false;
		}
		VkMemoryRequirements req2{};
		dispatch.GetImageMemoryRequirements( device, img2, &req2 );
		VkMemoryAllocateInfo ma2 = mai;
		ma2.allocationSize = req2.size;
		ma2.memoryTypeIndex = 0;
		for ( uint32_t i = 0; i < 32; i++ )
			if ( req2.memoryTypeBits & ( 1u << i ) ) { ma2.memoryTypeIndex = i; break; }
		VkDeviceMemory mem2 = VK_NULL_HANDLE;
		VkResult r3 = dispatch.AllocateMemory( device, &ma2, nullptr, &mem2 );
		VkResult r4 = r3 == VK_SUCCESS ? dispatch.BindImageMemory( device, img2, mem2, 0 ) : r3;
		if ( r3 != VK_SUCCESS || r4 != VK_SUCCESS )
		{
			fprintf( stderr, "[fglayer] pingpong image2 alloc failed %d/%d\n", (int)r3, (int)r4 );
			return false;
		}
		s_Present.image2 = img2;
		s_Present.memory2 = mem2;
		fprintf( stderr, "[fglayer] pingpong image2 created %ux%u\n", k_ModelW, k_ModelH );
	}

	VkCommandPoolCreateInfo pci{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
	pci.queueFamilyIndex = 0;
	pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	dispatch.CreateCommandPool( device, &pci, nullptr, &s_Present.pool );

	VkFenceCreateInfo fci{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
	dispatch.CreateFence( device, &fci, nullptr, &s_Present.fence );

	// 第二个纹理：接收 sidecar 的合成结果，present 时 blit 回 swapchain
	{
		VkExternalMemoryImageCreateInfo extImg2{ VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO };
		extImg2.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
		VkImageCreateInfo ci2{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
		ci2.pNext = &extImg2;
		ci2.imageType = VK_IMAGE_TYPE_2D;
		ci2.format = format;
		s_Present.fusedFormat = format;
		ci2.extent = { k_ModelW, k_ModelH, 1 };
		ci2.mipLevels = 1;
		ci2.arrayLayers = 1;
		ci2.samples = VK_SAMPLE_COUNT_1_BIT;
		ci2.tiling = VK_IMAGE_TILING_LINEAR;
		ci2.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
		ci2.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
		ci2.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

		VkResult r2 = dispatch.CreateImage( device, &ci2, nullptr, &s_Present.fusedImage );
		if ( r2 == VK_SUCCESS )
		{
			VkMemoryRequirements req2{};
			dispatch.GetImageMemoryRequirements( device, s_Present.fusedImage, &req2 );
			VkExportMemoryAllocateInfo ea2{ VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO };
			ea2.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
			VkMemoryAllocateInfo ma2{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
			ma2.pNext = &ea2;
			ma2.allocationSize = req2.size;
			for ( uint32_t i = 0; i < 32; i++ )
				if ( req2.memoryTypeBits & ( 1u << i ) ) { ma2.memoryTypeIndex = i; break; }

			VkResult r3 = dispatch.AllocateMemory( device, &ma2, nullptr, &s_Present.fusedMemory );
			VkResult r4 = r3 == VK_SUCCESS
				? dispatch.BindImageMemory( device, s_Present.fusedImage, s_Present.fusedMemory, 0 )
				: r3;
			if ( r3 == VK_SUCCESS && r4 == VK_SUCCESS )
				fprintf( stderr, "[fglayer] fused image created %ux%u\n", k_ModelW, k_ModelH );
			else
			{
				fprintf( stderr, "[fglayer] fused image alloc failed r3=%d r4=%d\n", (int)r3, (int)r4 );
				s_Present.fusedImage = VK_NULL_HANDLE;
			}
		}
		else
			fprintf( stderr, "[fglayer] fused CreateImage failed %d\n", (int)r2 );
	}

	s_Present.device = device;
	// 常驻纹理直接用模型分辨率：GPU 做降采样，
	// sidecar 侧就不用每帧 CPU 缩放了（省 15ms）。
	s_Present.width = k_ModelW;
	s_Present.height = k_ModelH;
	s_Present.format = format;
	s_Present.bReady = true;
	fprintf( stderr, "[fglayer] present image created %ux%u fmt=%d\n", width, height, (int)format );
	return true;
}

// 把融合帧转交给 gamescope：合成器在 120Hz 的「额外合成」里直接显示它。
// 这样就不需要第二个 swapchain（gamescope 的 WSI 一个 surface 只支持一个，
// 自建的那个永远只拿到同一张图，插帧会冻结）。
static int s_nCompSock = -1;
static bool s_bCompTried = false;

static void ForwardFusedToCompositor( int fd, uint32_t uW, uint32_t uH, uint32_t uSeq, uint32_t uBufId, uint32_t uSession )
{
	// 注意：路径必须用 home 下的（Proton 容器里看不到 /run/user/1000），
	// sidecar 的 socket 也是同样的原因放在 ~/.cache/framegen/。
	static int s_nTries = 0;
	if ( s_nCompSock < 0 )
	{
		// 每 120 次尝试重连一次，允许 gamescope 晚于游戏启动
		if ( ( s_nTries++ % 120 ) != 0 )
			return;
		int s = socket( AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0 );
		if ( s >= 0 )
		{
			struct sockaddr_un addr {};
			addr.sun_family = AF_UNIX;
			strncpy( addr.sun_path, "/var/home/armada/.cache/framegen/fused.sock", sizeof( addr.sun_path ) - 1 );
			if ( connect( s, ( struct sockaddr * )&addr, sizeof addr ) < 0 )
			{
				close( s );
				s = -1;
				if ( s_nTries <= 2 )
					FgLog( "compositor socket unavailable errno=%d", errno );
			}
			else
			{
				FgLog( "compositor socket connected" );
			}
		}
		s_nCompSock = s;
	}

	if ( s_nCompSock < 0 || fd < 0 )
		return;

	// bgra=1 → BGRA 字节序；0 → RGBA 字节序（游戏交换链格式会在这两者间变，
	// 必须逐帧带上，否则合成器会 R/B 互换出现偏色）。
	// sidecar 输出的融合帧固定是 BGRA 字节序（DRM_FORMAT_ARGB8888 的标准布局），
	// 与游戏交换链的字节序无关，所以这里固定 bgra=1。
	struct { uint32_t magic, seq, w, h, bgra, bufId, session; } hdr = { 0x46475553u, uSeq, uW, uH,
		1u, uBufId, uSession };
	// 非阻塞，丢了就丢；绝不影响 present 主路径
	if ( !SendFds( s_nCompSock, &hdr, sizeof hdr, &fd, 1 ) )
	{
		static int s_nFwdErr = 0;
		if ( s_nFwdErr++ == 0 )
			FgLog( "compositor forward failed errno=%d", errno );
	}
}

// 非阻塞接收 sidecar 回复，拿到合成结果 fd
static void ReceiveFused( void );

// sidecar 回复：4 个原始张量 fd + 可选 1 个合成结果 fd
struct FgReply
{
	uint32_t magic;
	uint32_t width;
	uint32_t height;
	uint32_t status;
	uint32_t hasFused;
	uint32_t seq;
	uint32_t bufId;   // 合成缓冲序号（sidecar 的固定双缓冲 0/1）
	uint32_t session; // sidecar 本次启动的 ID（重启后旧导入缓存作废）
};
static constexpr uint32_t k_MagicRep = 0x46475250u;

// 非阻塞读 sidecar 回复。有合成结果就记下来，present 时用它替换画面。
static void ReceiveFused( void )
{
	if ( s_nSock < 0 || !s_Present.bReady || s_Present.fusedImage == VK_NULL_HANDLE )
		return;

	// 先看有没有数据可读
	struct pollfd pfd{ s_nSock, POLLIN, 0 };
	if ( poll( &pfd, 1, 0 ) <= 0 )
		return;

	FgReply rep{};
	int fds[ 8 ] = { -1, -1, -1, -1, -1, -1, -1, -1 };
	struct iovec iov{ &rep, sizeof rep };
	char cbuf[ CMSG_SPACE( sizeof( int ) * 8 ) ];
	struct msghdr msg{};
	msg.msg_iov = &iov;
	msg.msg_iovlen = 1;
	msg.msg_control = cbuf;
	msg.msg_controllen = sizeof cbuf;

	ssize_t n = recvmsg( s_nSock, &msg, MSG_DONTWAIT );
	if ( n == 0 || ( n < 0 && errno != EAGAIN && errno != EWOULDBLOCK ) )
	{
		// sidecar 断开：立刻停掉，避免每帧 poll 一个半死连接
		fprintf( stderr, "[fglayer] sidecar closed (n=%zd errno=%d), will retry connect\n", n, errno );
		close( s_nSock );
		s_nSock = -1;
		s_bEnabled = false;
		s_bInitDone = false;
		return;
	}
	if ( n < 0 )
	{
		static int s_nE = 0;
		if ( s_nE++ < 3 )
			fprintf( stderr, "[fglayer] recvmsg err=%d errno=%d\n", (int)n, errno );
		return;
	}
	{
		static int s_nR = 0;
		if ( s_nR++ < 3 )
			fprintf( stderr, "[fglayer] reply n=%zd hasFused=%u\n", n, rep.hasFused );
	}

	int nf = 0;
	for ( struct cmsghdr *c = CMSG_FIRSTHDR( &msg ); c; c = CMSG_NXTHDR( &msg, c ) )
	{
		if ( c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS )
		{
			int cnt = (int)( ( c->cmsg_len - CMSG_LEN( 0 ) ) / sizeof( int ) );
			for ( int i = 0; i < cnt && nf < 8; i++ )
				fds[ nf++ ] = ( (int *)CMSG_DATA( c ) )[ i ];
		}
	}

	// 前 4 个是原始张量，第 5 个（如果有）是合成结果。
	// 每次 reply 都必须把所有 fd 关掉再换新的，否则 fd 泄漏会撑爆 dma-buf 上限。
	int keepFd = -1;
	if ( rep.hasFused && nf >= 5 && rep.seq > s_nLastInsertedSeq )
	{
		if ( s_Present.fusedFd >= 0 )
			close( s_Present.fusedFd );
		s_Present.fusedFd = -1;
		s_Present.bFusedReady = false;
		keepFd = fds[ 4 ];
	}

	for ( int i = 0; i < nf; i++ )
		if ( fds[ i ] >= 0 && fds[ i ] != keepFd )
			close( fds[ i ] );

	if ( keepFd >= 0 )
	{
		if ( s_Present.fusedFd >= 0 )
			close( s_Present.fusedFd );
		s_Present.fusedFd = keepFd;
		s_Present.bFusedReady = true;
		s_nFusedSeq = rep.seq;
		static int s_n = 0;
		if ( s_n++ < 3 )
			fprintf( stderr, "[fglayer] got fused fd=%d (%ux%u)\n", keepFd, rep.width, rep.height );
		// 转发给合成器（尺寸用抓帧分辨率 320x180，不是 reply 里的模型尺寸）
		ForwardFusedToCompositor( keepFd, s_Present.width, s_Present.height, rep.seq, rep.bufId, rep.session );
	}
}

// 有界等待合成帧：最多等 ms 毫秒。用于「压一帧」模式——先拿插帧，再 present 真实帧，
// 让显示顺序变成 [真实 N-1][插帧 N-1/N][真实 N]。代价是最多 ms 毫秒延迟。
static bool WaitFused( int ms )
{
	// 只等「本帧配对」的结果。等不到旧的合成帧也算没等到 —— 否则会把上一对
	// 的插帧塞到这一帧前面，帧序就乱了。
	const uint32_t uWant = s_nLastSentSeq;
	for ( int i = 0; i < ms && s_nSock >= 0; i++ )
	{
		if ( s_Present.bFusedReady && s_nFusedSeq == uWant )
			return true;
		struct pollfd p{ s_nSock, POLLIN, 0 };
		if ( poll( &p, 1, 1 ) > 0 )
			ReceiveFused();
	}
	return s_Present.bFusedReady && s_nFusedSeq == uWant;
}

// 合成帧是 8bit RGBA；若 fusedImage 是 10bit 打包格式（HDR 交换链），
// 必须转换成 A2B10G10R10 再上传，否则颜色会被当成 10bit 解析而全错。
static void FillStagingFromFused( void *dst, const uint8_t *src, size_t pixels, VkFormat fmt )
{
	if ( fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || fmt == VK_FORMAT_A2B10G10R10_SNORM_PACK32
	     || fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32 || fmt == VK_FORMAT_A2R10G10B10_SNORM_PACK32 )
	{
		const bool bgr = ( fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32 || fmt == VK_FORMAT_A2R10G10B10_SNORM_PACK32 );
		uint32_t *d = (uint32_t *)dst;
		for ( size_t i = 0; i < pixels; i++ )
		{
			uint32_t r = (uint32_t)src[ i * 4 + 0 ] * 1023u / 255u;
			uint32_t g = (uint32_t)src[ i * 4 + 1 ] * 1023u / 255u;
			uint32_t b = (uint32_t)src[ i * 4 + 2 ] * 1023u / 255u;
			d[ i ] = bgr ? ( ( 3u << 30 ) | ( r << 20 ) | ( g << 10 ) | b )
			             : ( ( 3u << 30 ) | ( r ) | ( g << 10 ) | ( b << 20 ) );
		}
	}
	else
	{
		memcpy( dst, src, pixels * 4 );
	}
}

// 创建插帧自己的 swapchain。两个 swapchain 共用同一个 surface，但图像完全独立，
// 不会踩到游戏 swapchain 的 WSI 状态。
static VkResult EnsureOwnSwapchain( VkDevice device, const vkroots::VkDeviceDispatch &dd )
{
	if ( s_Present.ownSwapchain != VK_NULL_HANDLE )
		return VK_SUCCESS;
	if ( s_Present.surface == VK_NULL_HANDLE || s_Present.ownW == 0 || s_Present.ownH == 0 )
		return VK_ERROR_INITIALIZATION_FAILED;

	VkSwapchainCreateInfoKHR ci{ VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR };
	ci.surface          = s_Present.surface;
	ci.minImageCount    = 3;
	ci.imageFormat      = s_Present.ownFormat;
	ci.imageColorSpace  = s_Present.ownColorSpace;
	ci.imageExtent      = { s_Present.ownW, s_Present.ownH };
	ci.imageArrayLayers = 1;
	ci.imageUsage       = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
	ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
	ci.preTransform     = s_Present.ownPreTransform;
	ci.compositeAlpha   = s_Present.ownCompositeAlpha;
	ci.presentMode      = VK_PRESENT_MODE_FIFO_KHR;
	ci.clipped          = VK_TRUE;
	ci.oldSwapchain     = VK_NULL_HANDLE;

	VkResult r = VK_ERROR_INITIALIZATION_FAILED;
	// 优先用非阻塞的 present 模式，避免 compositor 不消费时把 present 线程堵死
	const VkPresentModeKHR modes[ 3 ] = { VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_FIFO_KHR };
	for ( int mi = 0; mi < 3; mi++ )
	{
		ci.presentMode = modes[ mi ];
		r = dd.CreateSwapchainKHR( device, &ci, nullptr, &s_Present.ownSwapchain );
		if ( r == VK_SUCCESS )
			break;
		s_Present.ownSwapchain = VK_NULL_HANDLE;
	}
	if ( r != VK_SUCCESS )
	{
		fprintf( stderr, "[fglayer] own swapchain failed r=%d\n", (int)r );
		s_Present.ownSwapchain = VK_NULL_HANDLE;
		return r;
	}
	uint32_t n = 0;
	dd.GetSwapchainImagesKHR( device, s_Present.ownSwapchain, &n, nullptr );
	s_Present.ownImages.resize( n );
	dd.GetSwapchainImagesKHR( device, s_Present.ownSwapchain, &n, s_Present.ownImages.data() );
	s_Present.ownLayouts.assign( n, VK_IMAGE_LAYOUT_UNDEFINED );
	fprintf( stderr, "[fglayer] own swapchain created %ux%u images=%u fmt=%d\n",
		s_Present.ownW, s_Present.ownH, n, (int)s_Present.ownFormat );
	return VK_SUCCESS;
}

// 把最新合成帧（fusedFd）上传进 fusedImage。ExtraPresent 在 WaitFused 期间才拿到插帧，
// 这一步必须在使用前做，否则会把旧内容/未初始化黑图插进去。
static bool UploadFused( VkDevice device, const vkroots::VkDeviceDispatch &dd, VkCommandBuffer cmd )
{
	if ( s_Present.fusedFd < 0 || s_Present.fusedImage == VK_NULL_HANDLE )
		return false;
	if ( s_Present.nUploadedSeq == s_nFusedSeq && s_Present.fusedLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL )
		return true;   // 这一帧已经上传过
	struct stat stF{};
	const VkDeviceSize uNeed = (VkDeviceSize)s_Present.width * s_Present.height * 4;
	if ( fstat( s_Present.fusedFd, &stF ) != 0 || stF.st_size < (off_t)uNeed )
		return false;
	void *pMap = mmap( nullptr, (size_t)stF.st_size, PROT_READ, MAP_SHARED, s_Present.fusedFd, 0 );
	if ( pMap == MAP_FAILED )
		return false;

	static VkBuffer s_upBuf = VK_NULL_HANDLE;
	static VkDeviceMemory s_upMem = VK_NULL_HANDLE;
	static void *s_upMap = nullptr;
	static VkDeviceSize s_upSize = 0;
	if ( s_upBuf == VK_NULL_HANDLE || s_upSize < uNeed )
	{
		if ( s_upBuf != VK_NULL_HANDLE )
		{
			if ( s_upMap ) dd.UnmapMemory( device, s_upMem );
			s_upMap = nullptr;
			dd.DestroyBuffer( device, s_upBuf, nullptr );
			dd.FreeMemory( device, s_upMem, nullptr );
			s_upBuf = VK_NULL_HANDLE;
			s_upSize = 0;
		}
		VkBufferCreateInfo bci{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		bci.size = uNeed;
		bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
		if ( dd.CreateBuffer( device, &bci, nullptr, &s_upBuf ) != VK_SUCCESS )
		{
			munmap( pMap, (size_t)stF.st_size );
			return false;
		}
		VkMemoryRequirements mr{};
		dd.GetBufferMemoryRequirements( device, s_upBuf, &mr );
		VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
		mai.allocationSize = mr.size;
		for ( uint32_t i = 0; i < 32; i++ )
			if ( mr.memoryTypeBits & ( 1u << i ) ) { mai.memoryTypeIndex = i; break; }
		if ( dd.AllocateMemory( device, &mai, nullptr, &s_upMem ) != VK_SUCCESS
		     || dd.BindBufferMemory( device, s_upBuf, s_upMem, 0 ) != VK_SUCCESS
		     || dd.MapMemory( device, s_upMem, 0, VK_WHOLE_SIZE, 0, &s_upMap ) != VK_SUCCESS )
		{
			munmap( pMap, (size_t)stF.st_size );
			return false;
		}
		s_upSize = uNeed;
	}
	FillStagingFromFused( s_upMap, (const uint8_t *)pMap, (size_t)s_Present.width * s_Present.height, s_Present.fusedFormat );
	munmap( pMap, (size_t)stF.st_size );

	VkImageMemoryBarrier b{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
	b.image = s_Present.fusedImage;
	b.oldLayout = s_Present.fusedLayout;
	b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	b.srcAccessMask = 0;
	b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
	dd.CmdPipelineBarrier( cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
		0, 0, nullptr, 0, nullptr, 1, &b );

	VkBufferImageCopy region{};
	region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	region.imageExtent = { s_Present.width, s_Present.height, 1 };
	dd.CmdCopyBufferToImage( cmd, s_upBuf, s_Present.fusedImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region );

	b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
	dd.CmdPipelineBarrier( cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
		0, 0, nullptr, 0, nullptr, 1, &b );

	s_Present.fusedLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	s_Present.nUploadedSeq = s_nFusedSeq;
	return true;
}

// 导出常驻纹理的 fd（只发一次）
static void ExportPresentImage( const vkroots::VkDeviceDispatch &dispatch )
{
	static int s_dbgN = 0;
	if ( s_dbgN++ < 5 ) fprintf( stderr, "[fgdiag] Export enter enabled=%d bReady=%d sock=%d img=%p mem=%p\n",
		(int)s_bEnabled, (int)s_Present.bReady, s_nSock, (void*)s_Present.image, (void*)s_Present.memory );
	if ( !s_bEnabled || !s_Present.bReady )
		return;

	static PFN_vkGetMemoryFdKHR s_pfnGetFd = nullptr;

	if ( s_Present.fdA < 0 || s_Present.fdB < 0 )
	{
		// 解析真正的 vkGetMemoryFdKHR（dispatch 里的是本层自己，会递归）
		if ( s_pfnGetFd == nullptr )
		{
			s_pfnGetFd = (PFN_vkGetMemoryFdKHR)dispatch.GetDeviceProcAddr( s_Present.device, "vkGetMemoryFdKHR" );
			fprintf( stderr, "[fglayer] resolved vkGetMemoryFdKHR = %p\n", (void*)s_pfnGetFd );
		}
		if ( s_pfnGetFd == nullptr )
			return;

		auto getFd = [&]( VkDeviceMemory mem ) -> int {
			VkMemoryGetFdInfoKHR fi{ VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR };
			fi.memory = mem;
			fi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
			int fd = -1;
			VkResult r = s_pfnGetFd( s_Present.device, &fi, &fd );
			if ( r != VK_SUCCESS || fd < 0 ) return -1;
			return fd;
		};
		s_Present.fdA = getFd( s_Present.memory );
		s_Present.fdB = getFd( s_Present.memory2 );
		if ( s_Present.fdA < 0 || s_Present.fdB < 0 )
		{
			fprintf( stderr, "[fglayer] GetMemoryFdKHR failed A=%d B=%d\n", s_Present.fdA, s_Present.fdB );
			return;
		}
		s_Present.bFdSent = true;
		fprintf( stderr, "[fglayer] exported pingpong fds %d/%d %ux%u\n",
			s_Present.fdA, s_Present.fdB, s_Present.width, s_Present.height );
	}

	// 当前写满的是哪一格（与 OnPresent 的 blit 目标一致）
	const int nCur = s_Present.nFgCur & 1;
	const int fdCur = nCur ? s_Present.fdB : s_Present.fdA;
	const int fdOth = nCur ? s_Present.fdA : s_Present.fdB;

	// sidecar 协议：FGRN + 两块 fd（fd0=另一格、fd1=本格），phase=本格编号
	FgRequest req{ k_MagicReqNew, s_Present.width, s_Present.height, nCur, PresentBpp(), ++s_nReqSeq, PresentBgra() };
	const int pass[ 2 ] = { fdOth, fdCur };
	{
		static int s_nSent = 0;
		if ( s_nSent < 10 || ( s_nSent % 300 ) == 0 )
			fprintf( stderr, "[fgdbg] send #%d slot=%d fds=%d/%d %ux%u\n",
				s_nSent, nCur, fdOth, fdCur, s_Present.width, s_Present.height );
		s_nSent++;
	}
	s_Present.nFgCur ^= 1;   // 下一帧写另一格
	if ( s_bSuppressSend )
		return;
	static int s_nSendErr = 0;
	const bool bFgSent = SendFds( s_nSock, &req, sizeof req, pass, 2 );
	const int nFgSendErrno = bFgSent ? 0 : errno;
	if ( bFgSent )
		s_nLastSentSeq = req.seq;
	static uint32_t s_nSendLog = 0;
	if ( ( s_nSendLog++ % 60 ) == 0 || !bFgSent )
		FgLog( "send seq=%u slot=%d fdOth=%d fdCur=%d ok=%d errno=%d", req.seq, nCur, fdOth, fdCur,
			(int)bFgSent, nFgSendErrno );
	if ( !bFgSent )
	{
		// 缓冲满（sidecar 还没读）：本帧直接丢弃，绝不在 present 线程里阻塞
		if ( nFgSendErrno == EAGAIN || nFgSendErrno == EWOULDBLOCK )
		{
			static int s_nBusy = 0;
			if ( s_nBusy++ < 3 )
				fprintf( stderr, "[fglayer] send busy (EAGAIN), dropping frame\n" );
			return;
		}
		// sidecar 没了：关 socket 退出插帧，别再每帧往死 socket 写
		if ( s_nSendErr++ == 0 )
			fprintf( stderr, "[fglayer] send failed (%d), will retry connect\n", nFgSendErrno );
		close( s_nSock );
		s_nSock = -1;
		s_bEnabled = false;
		s_bInitDone = false;
		return;
	}

	// 非阻塞收 sidecar 的回复（内含合成结果 fd）
	ReceiveFused();
}

// 在 present 前把 swapchain image 拷进常驻纹理
void OnPresent( const vkroots::VkQueueDispatch &dispatch, VkQueue queue, const VkPresentInfoKHR *pInfo )
{
	if ( !s_bEnabled )
		EnsureInit();   // sidecar 重启后自动重连
	if ( !s_bEnabled || pInfo == nullptr || pInfo->swapchainCount == 0 )
	{
		static bool s_bW0 = false;
		if ( !s_bW0 ) { s_bW0 = true; FgLog( "present: disabled (enabled=%d sc=%u)", (int)s_bEnabled,
			pInfo ? pInfo->swapchainCount : 0 ); }
		return;
	}
	static uint32_t s_nPresentLog = 0;
	const bool bLogPresent = ( s_nPresentLog++ % 60 ) == 0;
	if ( bLogPresent )
		FgLog( "present: sc=%p count=%u img=%u", (void*)pInfo->pSwapchains[ 0 ],
			pInfo->swapchainCount, pInfo->pImageIndices[ 0 ] );

	VkDevice device = VK_NULL_HANDLE;
	{
		std::lock_guard lock( s_Mutex );
		auto it = s_QueueToDevice.find( queue );
		if ( it != s_QueueToDevice.end() )
			device = it->second;
	}
	if ( device == VK_NULL_HANDLE )
	{
		static bool s_bW = false;
		if ( !s_bW ) { s_bW = true; FgLog( "present: no device for queue %p", (void*)queue ); }
		return;
	}

	for ( uint32_t s = 0; s < pInfo->swapchainCount; s++ )
	{
		const uint32_t imageIndex = pInfo->pImageIndices[ s ];
		VkImage srcImage = VK_NULL_HANDLE;
		SwapchainInfo info{};
		{
			std::lock_guard lock( s_Mutex );
			auto it = s_SwapchainImages.find( pInfo->pSwapchains[ s ] );
			if ( it == s_SwapchainImages.end() || imageIndex >= it->second.images.size() )
			{
				static bool s_bW2 = false;
				if ( !s_bW2 ) { s_bW2 = true;
					FgLog( "present: unknown swapchain %p (found=%d idx=%u size=%zu)",
						(void*)pInfo->pSwapchains[ s ], it != s_SwapchainImages.end(), imageIndex,
						it != s_SwapchainImages.end() ? it->second.images.size() : 0 ); }
				continue;
			}
			srcImage = it->second.images[ imageIndex ];
			info = it->second.info;
		}

		{
			static bool s_bW3 = false;
			if ( !s_bW3 ) { s_bW3 = true;
				fprintf( stderr, "[fglayer] OnPresent: try EnsurePresentImage %ux%u fmt=%d\n",
					info.width, info.height, (int)info.format ); }
		}
		if ( !s_Present.bReady )
		{
			static bool s_bW4 = false;
			if ( !s_bW4 ) { s_bW4 = true; FgLog( "present: present image not ready" ); }
			return;   // 纹理已经在 CreateSwapchainKHR 时建好
		}

		// 送帧节流：每帧都往 sidecar 送会抢 ADSP/RPC 锁（每帧 ~15ms 跨进程
		// dma-buf 访问），整机掉到 48fps。默认 3 帧送一次，能显著降占空比；
		// 画质/延迟要全帧时设 FG_SUBMIT_EVERY=1。
		static const uint32_t s_nSubmitEvery = []{
			const char *p = getenv( "FG_SUBMIT_EVERY" );
			int n = p ? atoi( p ) : 3;
			return (uint32_t)( n < 1 ? 1 : n );
		}();
		static uint32_t s_nPresentCount = 0;
		const bool bSubmitThisFrame = ( s_nPresentCount++ % s_nSubmitEvery ) == 0;

		fprintf( stderr, "[fglayer] OnPresent: src=%p dst=%p %ux%u\n",
			(void*)srcImage, (void*)s_Present.image, info.width, info.height );
		fflush( stderr );

		// 诊断开关：完全跳过 blit/submit，只做导出
		static const bool s_bSkipBlit = getenv( "FG_SKIP_BLIT" ) != nullptr;
		if ( s_bSkipBlit )
		{
			ExportPresentImage( *vkroots::LookupDispatch( device ) );
			return;
		}

		// blit：swapchain image -> 常驻纹理
		VkCommandBuffer cmd = VK_NULL_HANDLE;
		if ( s_Present.pool == VK_NULL_HANDLE )
		{
			VkCommandPoolCreateInfo pci{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
			pci.queueFamilyIndex = 0;
			pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
			VkResult cpRes = dispatch.CreateCommandPool( device, &pci, nullptr, &s_Present.pool );
			fprintf( stderr, "[fglayer] CreateCommandPool -> %d\n", (int)cpRes );
			if ( cpRes != VK_SUCCESS )
				return;
		}

		VkCommandBufferAllocateInfo cbai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
		cbai.commandPool = s_Present.pool;
		cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		cbai.commandBufferCount = 1;
		VkResult acbRes = dispatch.AllocateCommandBuffers( device, &cbai, &cmd );
		fprintf( stderr, "[fglayer] AllocateCommandBuffers -> %d\n", (int)acbRes );
		if ( acbRes != VK_SUCCESS )
			return;

		VkCommandBufferBeginInfo cbbi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
		cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		dispatch.BeginCommandBuffer( cmd, &cbbi );

		// 布局转换：src -> TRANSFER_SRC，dst -> TRANSFER_DST
		VkImageMemoryBarrier barriers[ 2 ]{};
		barriers[ 0 ].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
		barriers[ 0 ].srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
		barriers[ 0 ].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
		barriers[ 0 ].oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
		barriers[ 0 ].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		barriers[ 0 ].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barriers[ 0 ].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barriers[ 0 ].image = srcImage;
		barriers[ 0 ].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };

		barriers[ 1 ] = barriers[ 0 ];
		barriers[ 1 ].srcAccessMask = 0;
		barriers[ 1 ].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		barriers[ 1 ].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		barriers[ 1 ].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		barriers[ 1 ].image = s_Present.nFgCur ? s_Present.image2 : s_Present.image;

		dispatch.CmdPipelineBarrier( cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
			0, 0, nullptr, 0, nullptr, 2, barriers );

		VkImageBlit blit{};
		blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		blit.srcOffsets[ 1 ] = { (int32_t)info.width, (int32_t)info.height, 1 };
		blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		blit.dstOffsets[ 1 ] = { (int32_t)s_Present.width, (int32_t)s_Present.height, 1 };
		dispatch.CmdBlitImage( cmd, srcImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			s_Present.nFgCur ? s_Present.image2 : s_Present.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR );

		// 如果 sidecar 已经算好插帧，把它 blit 回 swapchain（覆盖原始画面）
		if ( s_Present.bFusedReady && s_Present.fusedFd >= 0 )
		{
			static const bool s_bWriteBack = getenv( "FG_NO_WRITEBACK" ) == nullptr;
			if ( s_bWriteBack )
			{
				// 把 sidecar 传来的 fd 映射成我们这边的图像内容
				// 用 CPU 拷贝最稳（模型分辨率很小，416x240x4 = 400KB）
				struct stat stF{};
				if ( fstat( s_Present.fusedFd, &stF ) == 0 && stF.st_size >= (off_t)( s_Present.width * s_Present.height * 4 ) )
				{
					void *pMap = mmap( nullptr, (size_t)stF.st_size, PROT_READ, MAP_SHARED, s_Present.fusedFd, 0 );
					if ( pMap != MAP_FAILED )
					{
						// 临时 host-visible buffer 上传
						static VkBuffer s_wbBuf = VK_NULL_HANDLE;
						static VkDeviceMemory s_wbMem = VK_NULL_HANDLE;
						static void *s_wbMap = nullptr;
						const VkDeviceSize uNeed = (VkDeviceSize)s_Present.width * s_Present.height * 4;
						const vkroots::VkDeviceDispatch &dd = *vkroots::LookupDispatch( device );

						if ( s_wbBuf == VK_NULL_HANDLE )
						{
							VkBufferCreateInfo bci{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
							bci.size = uNeed;
							bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
							if ( dd.CreateBuffer( device, &bci, nullptr, &s_wbBuf ) == VK_SUCCESS )
							{
								VkMemoryRequirements mr{};
								dd.GetBufferMemoryRequirements( device, s_wbBuf, &mr );
								VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
								mai.allocationSize = mr.size;
								for ( uint32_t i = 0; i < 32; i++ )
									if ( mr.memoryTypeBits & ( 1u << i ) ) { mai.memoryTypeIndex = i; break; }
								if ( dd.AllocateMemory( device, &mai, nullptr, &s_wbMem ) == VK_SUCCESS
								     && dd.BindBufferMemory( device, s_wbBuf, s_wbMem, 0 ) == VK_SUCCESS )
									dd.MapMemory( device, s_wbMem, 0, VK_WHOLE_SIZE, 0, &s_wbMap );
							}
						}

						if ( s_wbMap != nullptr )
						{
							FillStagingFromFused( s_wbMap, (const uint8_t *)pMap, (size_t)s_Present.width * s_Present.height, s_Present.fusedFormat );

							// 先按跟踪到的实际布局切到 TRANSFER_DST（之前这里硬编码 assumed，
							// 上一帧若停在 TRANSFER_SRC 就会布局不匹配，产生不完整帧）
							VkImageMemoryBarrier pre = barriers[ 0 ];
							pre.image = s_Present.fusedImage;
							pre.oldLayout = s_Present.fusedLayout;
							pre.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
							pre.srcAccessMask = 0;
							pre.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
							dispatch.CmdPipelineBarrier( cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
								0, 0, nullptr, 0, nullptr, 1, &pre );
							s_Present.fusedLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

							// buffer -> fusedImage
							VkBufferImageCopy region{};
							region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
							region.imageExtent = { s_Present.width, s_Present.height, 1 };
							dd.CmdCopyBufferToImage( cmd, s_wbBuf, s_Present.fusedImage,
								VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region );

							// fusedImage: TRANSFER_DST -> TRANSFER_SRC（extra present 也要读）
							VkImageMemoryBarrier fbar = barriers[ 0 ];
							fbar.image = s_Present.fusedImage;
							fbar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
							fbar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
							fbar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
							fbar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
							dispatch.CmdPipelineBarrier( cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
								0, 0, nullptr, 0, nullptr, 1, &fbar );
							s_Present.fusedLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
							s_Present.nUploadedSeq = s_nFusedSeq;

							// 替换写回：extra present 模式下不覆盖原帧
							if ( FgWritebackEnabled() )
							{
							// fusedImage -> swapchain（放大回原尺寸）
							VkImageBlit wb{};
							wb.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
							wb.srcOffsets[ 1 ] = { (int32_t)s_Present.width, (int32_t)s_Present.height, 1 };
							wb.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
							wb.dstOffsets[ 1 ] = { (int32_t)info.width, (int32_t)info.height, 1 };
							dispatch.CmdBlitImage( cmd, s_Present.fusedImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
								srcImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &wb, VK_FILTER_LINEAR );
							}
						}
						munmap( pMap, (size_t)stF.st_size );
					}
				}
			}
		}

		// 转回 present 布局，让应用继续正常 present
		VkImageMemoryBarrier back = barriers[ 0 ];
		back.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
		back.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
		back.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		back.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
		dispatch.CmdPipelineBarrier( cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
			0, 0, nullptr, 0, nullptr, 1, &back );

		dispatch.EndCommandBuffer( cmd );

		if ( !bSubmitThisFrame )
			return;   // 节流窗口内不送帧，直接放过（原画面正常显示）

		// 串行化：同一时刻只允许一个未完成的 blit。
		// 注意：在 Adreno/turnip 上 WaitForFences( UINT64_MAX ) 会永久卡住 present 线程
		// （实测 vktri 卡在第 1 帧、vkcube 卡在第 3 帧），所以这里用「不等、只限流」：
		// 上一帧还没回收就放弃本帧（原画面照常显示），保证提交队列永不超过 1。
		const int nWr = s_Present.nFgCur & 1;
		VkFence &wrFence = nWr ? s_Present.fence2 : s_Present.fence;
		bool &bWrPending = nWr ? s_Present.bSubmitPending2 : s_Present.bSubmitPending;
		if ( bWrPending )
		{
			if ( wrFence == VK_NULL_HANDLE
			     || dispatch.GetFenceStatus( device, wrFence ) != VK_SUCCESS )
			{
				static bool s_bW4 = false;
				if ( !s_bW4 ) { s_bW4 = true;
					fprintf( stderr, "[fglayer] same-buffer blit still in flight, skipping frame\n" ); }
				dispatch.FreeCommandBuffers( device, s_Present.pool, 1, &cmd );
				return;
			}
			bWrPending = false;
		}

		if ( wrFence == VK_NULL_HANDLE )
		{
			VkFenceCreateInfo fci{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
			if ( dispatch.CreateFence( device, &fci, nullptr, &wrFence ) != VK_SUCCESS )
			{
				wrFence = VK_NULL_HANDLE;
				dispatch.FreeCommandBuffers( device, s_Present.pool, 1, &cmd );
				return;
			}
		}
		// 上一帧的 blit 已完成，此时读它的纹理才是安全的
		dispatch.ResetFences( device, 1, &wrFence );

		VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
		si.commandBufferCount = 1;
		si.pCommandBuffers = &cmd;
		if ( dispatch.QueueSubmit( queue, 1, &si, wrFence ) != VK_SUCCESS )
		{
			dispatch.FreeCommandBuffers( device, s_Present.pool, 1, &cmd );
			return;
		}
		bWrPending = true;

		// 关键：等抓帧 blit 真正完成后再通知 sidecar。
		// 之前是 QueueSubmit 之前就发请求，sidecar 偶尔读到半张图，
		// 表现为一闪而过的条状/块状撕裂帧。有界等待，最多约 1.2ms。
		for ( int w = 0; w < 8; ++w )
		{
			if ( dispatch.GetFenceStatus( device, wrFence ) == VK_SUCCESS )
				break;
			usleep( 150 );
		}
		ExportPresentImage( *vkroots::LookupDispatch( device ) );

		dispatch.FreeCommandBuffers( device, s_Present.pool, 1, &cmd );
		if ( bLogPresent )
			FgLog( "present done (%ux%u)", info.width, info.height );
		return;  // 只处理第一个 swapchain
	}
}


// extra present：原帧 present 之后，把插帧结果额外 present 一次（真插帧）
static void ExtraPresent( const vkroots::VkQueueDispatch &qd, VkQueue queue, const VkPresentInfoKHR *pInfo )
{
	static uint32_t s_nExtraCalls = 0;
	const uint32_t nCall = s_nExtraCalls++;
	const bool bLogThis = nCall < 20 || ( nCall % 300 ) == 0;
	const double tExtra0 = now_ms();

	if ( !FgExtraPresentEnabled() )
	{
		if ( bLogThis ) FgLog( "extra: extra-present disabled (marker missing)" );
		return;
	}
	if ( !s_bEnabled || !s_Present.bReady || s_Present.swapchain == VK_NULL_HANDLE
	     || s_Present.fusedImage == VK_NULL_HANDLE || !s_Present.bFusedReady )
	{
		if ( bLogThis ) FgLog( "extra: not ready en=%d ready=%d sc=%p fused=%p fusedReady=%d", (int)s_bEnabled,
			(int)s_Present.bReady, (void*)s_Present.swapchain, (void*)s_Present.fusedImage,
			(int)s_Present.bFusedReady );
		return;
	}
	// 帧序：只插「当前这一对」的结果，旧结果直接丢弃（宁可不插，也不能乱序）。
	if ( s_nFusedSeq != s_nLastSentSeq )
	{
		if ( bLogThis ) FgLog( "extra: drop stale fused seq=%u want=%u", s_nFusedSeq, s_nLastSentSeq );
		return;
	}
	// 一次性消耗：即使后面抢不到图像，也不能让同一张合成帧在下一帧被重复插入。
	s_Present.bFusedReady = false;
	VkDevice device = s_Present.device;
	if ( device == VK_NULL_HANDLE )
		return;
	const vkroots::VkDeviceDispatch &dd = *vkroots::LookupDispatch( device );
	static int s_nAcquireFail = 0;
	static bool s_bExtraDisabled = false;
	if ( s_bExtraDisabled )
		return;
	// semaphore 环形复用：present 的 wait 是异步消费的，单枚 semaphore 在下一帧
	// 再次 signal 时可能还没被消费（validation 错误 + 未定义行为 → 偶发坏帧）。
	// 用 4 枚轮转，复用间隔 4 帧，足够安全。
	if ( s_Present.extraAcqSems[ 0 ] == VK_NULL_HANDLE )
	{
		VkSemaphoreCreateInfo sci{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
		for ( int i = 0; i < 4; i++ )
		{
			if ( dd.CreateSemaphore( device, &sci, nullptr, &s_Present.extraAcqSems[ i ] ) != VK_SUCCESS ) return;
			if ( dd.CreateSemaphore( device, &sci, nullptr, &s_Present.extraPresSems[ i ] ) != VK_SUCCESS ) return;
		}
	}
	VkSemaphore acquireSem = s_Present.extraAcqSems[ s_Present.nExtraSemIdx ];
	VkSemaphore presentSem = s_Present.extraPresSems[ s_Present.nExtraSemIdx ];
	s_Present.nExtraSemIdx = ( s_Present.nExtraSemIdx + 1 ) & 3;
	if ( s_Present.extraFence == VK_NULL_HANDLE )
	{
		VkFenceCreateInfo fci{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
		if ( dd.CreateFence( device, &fci, nullptr, &s_Present.extraFence ) != VK_SUCCESS ) return;
	}
	if ( s_Present.extraPool == VK_NULL_HANDLE )
	{
		VkCommandPoolCreateInfo pci{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
		pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
		if ( dd.CreateCommandPool( device, &pci, nullptr, &s_Present.extraPool ) != VK_SUCCESS ) return;
		VkCommandBufferAllocateInfo ai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
		ai.commandPool = s_Present.extraPool;
		ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		ai.commandBufferCount = 1;
		if ( dd.AllocateCommandBuffers( device, &ai, &s_Present.extraCmd ) != VK_SUCCESS ) return;
	}
	if ( s_Present.bExtraPending )
	{
		if ( dd.GetFenceStatus( device, s_Present.extraFence ) != VK_SUCCESS ) return;
		dd.ResetFences( device, 1, &s_Present.extraFence );
		s_Present.bExtraPending = false;
	}

	uint32_t idx = 0;
	{
		// 插帧自己的 swapchain（独立图像，不碰游戏的 WSI 图像）
		if ( EnsureOwnSwapchain( device, dd ) != VK_SUCCESS )
			return;
		// acquire 超时可调：gamescope WSI / vkd3d 下 0 超时经常抢不到图，
		// 给一点等待时间能在 app 释放图像的瞬间拿到。单位 ms（0-5）。
		static uint64_t s_nAcqWaitNs = 0;
		static uint32_t s_nAcqCfg = 0;
		if ( ( s_nAcqCfg++ & 31 ) == 0 )
		{
			FILE *af = fopen( "/var/home/armada/.cache/npu-fg/acquire_ms", "r" );
			if ( af )
			{
				int v = 0;
				if ( fscanf( af, "%d", &v ) == 1 && v >= 0 && v <= 5 )
					s_nAcqWaitNs = (uint64_t)v * 1000000ull;
				fclose( af );
			}
		}
		VkResult ar = dd.AcquireNextImageKHR( device, s_Present.ownSwapchain, s_nAcqWaitNs, acquireSem, VK_NULL_HANDLE, &idx );
		const double tAcq = now_ms() - tExtra0;
		// VK_SUBOPTIMAL_KHR 是正数、属于成功返回：图像已经拿到，只是 swapchain
		// 尺寸/模式不再最优（gamescope 下几乎每帧都是这个）。之前当成失败直接丢弃，
		// 表现就是「额外插帧只成功三次然后再也不出」。
		const bool bAcquired = ( ar == VK_SUCCESS || ar == VK_SUBOPTIMAL_KHR );
		if ( !bAcquired )
		{
			// 不要因为连续 NOT_READY 就永久关闭插帧（高帧率/菜单下这条会误触发，
			// 表现为「玩一会儿插帧失效」）。每次都重试，只做低频日志。
			++s_nAcquireFail;
			static int s_nLastLog = 0;
			if ( bLogThis )
				FgLog( "extra: acquire fail res=%d count=%d wait=%llums dt=%.1fms", (int)ar, s_nAcquireFail,
					(unsigned long long)( s_nAcqWaitNs / 1000000ull ), tAcq );
			// 过期就丢掉自有 swapchain，下次重建（尺寸/表面变化后必须重建）。
			if ( ar == VK_ERROR_OUT_OF_DATE_KHR && s_Present.ownSwapchain != VK_NULL_HANDLE )
			{
				dd.DestroySwapchainKHR( device, s_Present.ownSwapchain, nullptr );
				s_Present.ownSwapchain = VK_NULL_HANDLE;
				s_Present.ownImages.clear();
				s_Present.ownLayouts.clear();
			}
			if ( s_nAcquireFail - s_nLastLog >= 600 )
			{
				s_nLastLog = s_nAcquireFail;
				fprintf( stderr, "[fglayer] extra present acquire not ready (%d)\n", s_nAcquireFail );
			}
			return;
		}
		s_nAcquireFail = 0;
		if ( bLogThis )
			FgLog( "extra: acquire ok idx=%u res=%d dt=%.1fms", idx, (int)ar, tAcq );
	}
	// 任何失败都必须把 image present 回去，否则 WSI 图像池会被耗尽导致游戏卡死
	auto releaseImage = [&]() {
		if ( bLogThis ) FgLog( "extra: release image idx=%u dt=%.1fms", idx, now_ms() - tExtra0 );
		VkPresentInfoKHR pi{ VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
		pi.waitSemaphoreCount = 1;
		pi.pWaitSemaphores = &acquireSem;
		pi.swapchainCount = 1;
		pi.pSwapchains = &s_Present.ownSwapchain;
		pi.pImageIndices = &idx;
		const double tRel = now_ms();
		qd.QueuePresentKHR( queue, &pi );
		if ( bLogThis ) FgLog( "extra: release present took %.1fms", now_ms() - tRel );
	};
	VkImage dst = VK_NULL_HANDLE;
	SwapchainInfo sinfo{};
	if ( EnsureOwnSwapchain( device, dd ) != VK_SUCCESS ) return;
	if ( idx >= s_Present.ownImages.size() ) return;
	dst = s_Present.ownImages[ idx ];
	sinfo.width  = s_Present.ownW;
	sinfo.height = s_Present.ownH;
	sinfo.format = s_Present.ownFormat;

	VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	dd.ResetCommandBuffer( s_Present.extraCmd, 0 );
	if ( dd.BeginCommandBuffer( s_Present.extraCmd, &bi ) != VK_SUCCESS ) { releaseImage(); return; }

	// 关键：使用前把最新合成帧上传进 fusedImage。
	// 插帧有可能是在 WaitFused 等待期间才到达的，OnPresent 里没上传过，
	// 不补这一步就会插入上一帧的旧内容（或未初始化的黑图）。
	if ( !UploadFused( device, dd, s_Present.extraCmd ) )
	{
		dd.EndCommandBuffer( s_Present.extraCmd );
		releaseImage();
		return;
	}

	VkImageMemoryBarrier bs{};
	bs.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	bs.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	bs.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	bs.srcAccessMask = 0;
	bs.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	bs.image = dst;
	bs.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
	dd.CmdPipelineBarrier( s_Present.extraCmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
		0, 0, nullptr, 0, nullptr, 1, &bs );

	VkImageBlit blit{};
	blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	blit.srcOffsets[ 1 ] = { (int32_t)s_Present.width, (int32_t)s_Present.height, 1 };
	blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	blit.dstOffsets[ 1 ] = { (int32_t)sinfo.width, (int32_t)sinfo.height, 1 };
	dd.CmdBlitImage( s_Present.extraCmd, s_Present.fusedImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR );

	VkImageMemoryBarrier back = bs;
	back.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	back.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
	back.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	back.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
	dd.CmdPipelineBarrier( s_Present.extraCmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
		0, 0, nullptr, 0, nullptr, 1, &back );
	dd.EndCommandBuffer( s_Present.extraCmd );

	VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT;
	VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
	si.waitSemaphoreCount = 1;
	si.pWaitSemaphores = &acquireSem;
	si.pWaitDstStageMask = &ws;
	si.commandBufferCount = 1;
	si.pCommandBuffers = &s_Present.extraCmd;
	si.signalSemaphoreCount = 1;
	si.pSignalSemaphores = &presentSem;
	if ( dd.QueueSubmit( queue, 1, &si, s_Present.extraFence ) != VK_SUCCESS ) { releaseImage(); return; }
	s_Present.bExtraPending = true;
	if ( bLogThis ) FgLog( "extra: submit ok dt=%.1fms", now_ms() - tExtra0 );

	VkPresentInfoKHR pi{ VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
	pi.waitSemaphoreCount = 1;
	pi.pWaitSemaphores = &presentSem;
	pi.swapchainCount = 1;
	pi.pSwapchains = &s_Present.ownSwapchain;
	pi.pImageIndices = &idx;
	const double tPresent = now_ms();
	qd.QueuePresentKHR( queue, &pi );
	const double tPresentDone = now_ms();
	s_bExtraDidPresent = true;
	s_nLastInsertedSeq = s_nFusedSeq;
	if ( bLogThis ) FgLog( "extra: presented seq=%u idx=%u %ux%u own-present-took=%.1fms total=%.1fms", s_nFusedSeq, idx,
		s_Present.ownW, s_Present.ownH, tPresentDone - tPresent, tPresentDone - tExtra0 );

	// 合成帧是一次性消耗品：present 过就必须清掉。
	// 之前不清，sidecar 回包慢时同一张插帧会被连续 present 多次，
	// 表现为「帧序乱/重复帧」。等下一份 reply 到了再重新置位。
	s_Present.bFusedReady = false;
}

}  // namespace FrameGen

namespace MyLayer {

class VkInstanceOverrides
{
public:
	// 关键：vkGetMemoryFdKHR 需要 VK_KHR_external_memory_fd 在 device 创建时启用。
	// 应用通常不开，layer 里调用就会挂起（实测在 turnip 上永久阻塞）。
	// 这里强制把需要的扩展塞进 VkDeviceCreateInfo。
	static VkResult CreateDevice(
		const vkroots::VkPhysicalDeviceDispatch &dispatch,
		      VkPhysicalDevice             physicalDevice,
		const VkDeviceCreateInfo          *pCreateInfo,
		const VkAllocationCallbacks       *pAllocator,
		      VkDevice                    *pDevice )
	{
		fprintf( stderr, "[fglayer] CreateDevice called in layer\n" );
		FrameGen::EnsureInit();

		static const char *s_pszNeeded[] = {
			"VK_KHR_external_memory",
			"VK_KHR_external_memory_fd",
			"VK_EXT_external_memory_dma_buf",
			"VK_KHR_external_semaphore",
			"VK_KHR_external_semaphore_fd",
			"VK_KHR_timeline_semaphore",
		};

		// 收集应用已启用的扩展
		std::vector<const char *> exts;
		for ( uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; i++ )
			exts.push_back( pCreateInfo->ppEnabledExtensionNames[ i ] );

		auto Has = [&]( const char *psz ) {
			for ( const char *e : exts )
				if ( strcmp( e, psz ) == 0 )
					return true;
			return false;
		};

		// 打印应用原本请求的扩展，确认 external_memory_fd 是否已在
		{
			static bool s_bListed = false;
			if ( !s_bListed )
			{
				s_bListed = true;
				fprintf( stderr, "[fglayer] app requested %u device extensions:", pCreateInfo->enabledExtensionCount );
				for ( uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; i++ )
					fprintf( stderr, " %s", pCreateInfo->ppEnabledExtensionNames[ i ] );
				fprintf( stderr, "\n" );
			}
		}
		std::vector<VkExtensionProperties> avail;

		auto Avail = [&]( const char *psz ) {
			for ( const auto &e : avail )
				if ( strcmp( e.extensionName, psz ) == 0 )
					return true;
			return false;
		};

		int nAdded = 0;
		for ( const char *psz : s_pszNeeded )
		{
			if ( !Has( psz ) )
			{
				exts.push_back( psz );
				nAdded++;
			}
		}

		if ( nAdded > 0 )
			fprintf( stderr, "[fglayer] device create: +%d external-memory extensions\n", nAdded );

		VkDeviceCreateInfo info = *pCreateInfo;
		info.enabledExtensionCount = (uint32_t)exts.size();
		info.ppEnabledExtensionNames = exts.data();

		return dispatch.CreateDevice( physicalDevice, &info, pAllocator, pDevice );
	}
};

class VkDeviceOverrides
{
public:
	static VkResult AllocateMemory(
		const vkroots::VkDeviceDispatch  &dispatch,
		      VkDevice                  device,
		const VkMemoryAllocateInfo     *pAllocateInfo,
		const VkAllocationCallbacks    *pAllocator,
		      VkDeviceMemory           *pMemory )
	{
		FrameGen::EnsureInit();
		if ( !FrameGen::s_bEnabled )
			return dispatch.AllocateMemory( device, pAllocateInfo, pAllocator, pMemory );

		const VkBaseInStructure *pChain = (const VkBaseInStructure *)pAllocateInfo->pNext;
		while ( pChain )
		{
			if ( pChain->sType == VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO )
				return dispatch.AllocateMemory( device, pAllocateInfo, pAllocator, pMemory );
			pChain = pChain->pNext;
		}

		VkExportMemoryAllocateInfo exportInfo{ VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO };
		exportInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

		VkMemoryAllocateInfo info = *pAllocateInfo;
		exportInfo.pNext = info.pNext;
		info.pNext = &exportInfo;

		VkResult res = dispatch.AllocateMemory( device, &info, pAllocator, pMemory );
		if ( res == VK_SUCCESS )
		{
			std::lock_guard lock( FrameGen::s_Mutex );
			FrameGen::s_ExportableMemory[ *pMemory ] = true;
		}
		return res;
	}

	// swapchain image 由驱动在 CreateSwapchainKHR 内部绑定，不走 vkBindImageMemory，
	// 所以这里只能记录 image 本身；真正的 memory 要在 CreateImage 时拿到。
	static VkResult CreateImage(
		const vkroots::VkDeviceDispatch &dispatch,
		      VkDevice                 device,
		const VkImageCreateInfo       *pCreateInfo,
		const VkAllocationCallbacks   *pAllocator,
		      VkImage                 *pImage )
	{
		static bool s_bLogged = false;
		VkResult res = dispatch.CreateImage( device, pCreateInfo, pAllocator, pImage );
		if ( res == VK_SUCCESS && !s_bLogged )
		{
			s_bLogged = true;
			fprintf( stderr, "[fglayer] CreateImage %ux%u fmt=%d usage=0x%x\n",
				pCreateInfo->extent.width, pCreateInfo->extent.height,
				(int)pCreateInfo->format, (unsigned)pCreateInfo->usage );
		}
		return res;
	}

	// BindImageMemory2 也要拦（现代应用常用 VkBindImageMemoryInfo）
	static VkResult BindImageMemory2(
		const vkroots::VkDeviceDispatch   &dispatch,
		      VkDevice                   device,
		      uint32_t                   bindInfoCount,
		const VkBindImageMemoryInfo      *pBindInfos )
	{
		for ( uint32_t i = 0; i < bindInfoCount; i++ )
		{
			std::lock_guard lock( FrameGen::s_Mutex );
			FrameGen::s_ImageToMemory[ pBindInfos[ i ].image ] = pBindInfos[ i ].memory;
		}
		return dispatch.BindImageMemory2( device, bindInfoCount, pBindInfos );
	}

	static VkResult BindImageMemory(
		const vkroots::VkDeviceDispatch  &dispatch,
		      VkDevice                  device,
		      VkImage                   image,
		      VkDeviceMemory            memory,
		      VkDeviceSize              memoryOffset )
	{
		{
			std::lock_guard lock( FrameGen::s_Mutex );
			FrameGen::s_ImageToMemory[ image ] = memory;
		}
		return dispatch.BindImageMemory( device, image, memory, memoryOffset );
	}

	// 记 VkQueue -> VkDevice，present 时才能反查
	static void GetDeviceQueue(
		const vkroots::VkDeviceDispatch &dispatch,
		      VkDevice                 device,
		      uint32_t                 queueFamilyIndex,
		      uint32_t                 queueIndex,
		      VkQueue                 *pQueue )
	{
		dispatch.GetDeviceQueue( device, queueFamilyIndex, queueIndex, pQueue );
		if ( pQueue && *pQueue )
		{
			std::lock_guard lock( FrameGen::s_Mutex );
			FrameGen::s_QueueToDevice[ *pQueue ] = device;
		}
	}

	static void GetDeviceQueue2(
		const vkroots::VkDeviceDispatch  &dispatch,
		      VkDevice                  device,
		const VkDeviceQueueInfo2       *pQueueInfo,
		      VkQueue                  *pQueue )
	{
		dispatch.GetDeviceQueue2( device, pQueueInfo, pQueue );
		if ( pQueue && *pQueue )
		{
			std::lock_guard lock( FrameGen::s_Mutex );
			FrameGen::s_QueueToDevice[ *pQueue ] = device;
		}
	}

	static VkResult QueuePresentKHR(
		const vkroots::VkQueueDispatch   &dispatch,
		      VkQueue                   queue,
		const VkPresentInfoKHR         *pPresentInfo )
	{
		{
			static int s_n = 0;
			if ( s_n++ < 3 )
				fprintf( stderr, "[fglayer] QueuePresentKHR called (swapchains=%u)\n",
					pPresentInfo ? pPresentInfo->swapchainCount : 0 );
		}
		// 运行时总开关：存在 ~/.cache/npu-fg/disable 时层完全旁路（用于 A/B 定位）。
		// 每 64 帧检查一次，删除文件即恢复。
		{
			static bool s_bBypass = false;
			static uint32_t s_nBypassCheck = 0;
			if ( ( s_nBypassCheck++ & 63 ) == 0 )
				s_bBypass = access( "/var/home/armada/.cache/npu-fg/disable", F_OK ) == 0;
			if ( s_bBypass )
				return dispatch.QueuePresentKHR( queue, pPresentInfo );
		}
		const double tPresent0 = FrameGen::now_ms();
		FrameGen::OnPresent( dispatch, queue, pPresentInfo );
		// 排查开关：no_extra 跳过插帧 present；no_send 跳过向 sidecar 发请求（只做抓帧 blit）
		static bool s_bNoExtra = false;
		static bool s_bNoSend = false;
		{
			static uint32_t s_nToggleN = 0;
			if ( ( s_nToggleN++ & 63 ) == 0 )
			{
				s_bNoExtra = access( "/var/home/armada/.cache/npu-fg/no_extra", F_OK ) == 0;
				s_bNoSend  = access( "/var/home/armada/.cache/npu-fg/no_send", F_OK ) == 0;
			}
			FrameGen::s_bSuppressSend = s_bNoSend;
		}
		if ( s_bNoExtra )
		{
			VkResult rr = dispatch.QueuePresentKHR( queue, pPresentInfo );
			FrameGen::StatsTick( true, false );
			return rr;
		}
		// 「压一帧」：有界等待本对插帧，拿到就先 present 插帧，再 present 真实帧。
		// 等待窗口默认 6ms，可用 ~/.cache/npu-fg/hold_ms 动态调整（0-15），
		// 不用重启游戏就能试不同值。
		static int s_nHoldMs = 12;
		static uint32_t s_nHoldCheck = 0;
		if ( ( s_nHoldCheck++ & 63 ) == 0 )
		{
			FILE *hf = fopen( "/var/home/armada/.cache/npu-fg/hold_ms", "r" );
			if ( hf )
			{
				int v = -1;
				if ( fscanf( hf, "%d", &v ) == 1 && v >= 0 && v <= 15 )
					s_nHoldMs = v;
				fclose( hf );
			}
		}
		bool bPrePresented = false;
		FrameGen::s_bExtraDidPresent = false;
		const bool bWantsVisualEffects = FrameGen::FgExtraPresentEnabled() || FrameGen::FgWritebackEnabled();
		if ( bWantsVisualEffects && s_nHoldMs > 0 && FrameGen::WaitFused( s_nHoldMs ) )
		{
			FrameGen::ExtraPresent( dispatch, queue, pPresentInfo );
			bPrePresented = FrameGen::s_bExtraDidPresent;
		}
		// 帧序铁律：插帧只能出现在「原帧之前」。[真实 N-1][插入 N-1/N][真实 N]
		// 等不到本帧的合成结果就不插这一帧，绝不在原帧之后补插（那会变成回跳/抖动）。
		// 定速：两次 present 之间错开 pace_us 微秒，让 compositor 能把它们
		// 分到相邻两个刷新周期。0 = 关闭（背靠背，节奏会忽快忽慢）。
		if ( bPrePresented )
		{
			static uint64_t s_nPaceUs = 0;
			static uint32_t s_nPaceCfg = 0;
			if ( ( s_nPaceCfg++ & 31 ) == 0 )
			{
				FILE *pf = fopen( "/var/home/armada/.cache/npu-fg/pace_us", "r" );
				if ( pf )
				{
					int v = 0;
					if ( fscanf( pf, "%d", &v ) == 1 && v >= 0 && v <= 12000 )
						s_nPaceUs = (uint64_t)v;
					fclose( pf );
				}
			}
			if ( s_nPaceUs )
				usleep( (useconds_t)s_nPaceUs );
		}
		VkResult r = dispatch.QueuePresentKHR( queue, pPresentInfo );
		const double tGamePresent = FrameGen::now_ms();
		// 注意：这里不再「原帧之后再补插一帧」。补插会让帧序变成
		// [真实 N][插入 N-2/N-1]，观感是回跳；宁可少插一帧也不乱序。
		FrameGen::StatsTick( true, bPrePresented );
		{
			static uint32_t s_nPresLog = 0;
			static double s_tLast = 0;
			if ( ( s_nPresLog++ % 60 ) == 0 )
			{
				FrameGen::FgLog( "game present ok=%d pre=%d extra=%d dt=%.1fms since-last=%.1fms",
					(int)r, (int)bPrePresented, (int)FrameGen::s_bExtraDidPresent, tGamePresent - tPresent0,
					s_tLast > 0 ? tGamePresent - s_tLast : 0.0 );
				s_tLast = tGamePresent;
			}
		}
		return r;
	}

	static VkResult CreateSwapchainKHR(
		const vkroots::VkDeviceDispatch  &dispatch,
		      VkDevice                  device,
		const VkSwapchainCreateInfoKHR *pCreateInfo,
		const VkAllocationCallbacks    *pAllocator,
		      VkSwapchainKHR           *pSwapchain )
	{
		FrameGen::EnsureInit();
		if ( FrameGen::s_bEnabled )
		{
			FrameGen::s_uWidth  = pCreateInfo->imageExtent.width;
			FrameGen::s_uHeight = pCreateInfo->imageExtent.height;

		}
		// 给 swapchain 多要一张图：插帧的 extra present 需要自己的图像，
		// 否则 120Hz 下会和真实帧抢图池（表现为插入率忽高忽低、acquire not ready）。
		VkResult res = dispatch.CreateSwapchainKHR( device, pCreateInfo, pAllocator, pSwapchain );
		if ( res == VK_SUCCESS && FrameGen::s_bEnabled )
		{
			FrameGen::s_Present.swapchain = *pSwapchain;
			// 记录参数供插帧自己的 swapchain 使用；旧的自有 swapchain 先销毁，按需重建
			// 只有尺寸/格式/表面真正变化时才重建自有 swapchain，
			// 避免游戏每次重建 swapchain 都销毁我们的（销毁时可能有 present 在飞 → 卡死）。
			const bool bOwnParamsChanged =
				FrameGen::s_Present.ownSwapchain == VK_NULL_HANDLE
				|| FrameGen::s_Present.ownW != pCreateInfo->imageExtent.width
				|| FrameGen::s_Present.ownH != pCreateInfo->imageExtent.height
				|| FrameGen::s_Present.ownFormat != pCreateInfo->imageFormat
				|| FrameGen::s_Present.surface != pCreateInfo->surface;
			FrameGen::s_Present.surface           = pCreateInfo->surface;
			FrameGen::s_Present.ownFormat         = pCreateInfo->imageFormat;
			FrameGen::s_Present.ownColorSpace     = pCreateInfo->imageColorSpace;
			FrameGen::s_Present.ownPreTransform   = pCreateInfo->preTransform;
			FrameGen::s_Present.ownCompositeAlpha = pCreateInfo->compositeAlpha;
			FrameGen::s_Present.ownW              = pCreateInfo->imageExtent.width;
			FrameGen::s_Present.ownH              = pCreateInfo->imageExtent.height;
			if ( bOwnParamsChanged && FrameGen::s_Present.ownSwapchain != VK_NULL_HANDLE )
			{
				dispatch.DestroySwapchainKHR( device, FrameGen::s_Present.ownSwapchain, nullptr );
				FrameGen::s_Present.ownSwapchain = VK_NULL_HANDLE;
				FrameGen::s_Present.ownImages.clear();
				FrameGen::s_Present.ownLayouts.clear();
			}
			FrameGen::s_SwapchainImages[ *pSwapchain ].info = {
				pCreateInfo->imageExtent.width,
				pCreateInfo->imageExtent.height,
				pCreateInfo->imageFormat };
			fprintf( stderr, "[fglayer] swapchain %ux%u fmt=%d\n",
				pCreateInfo->imageExtent.width, pCreateInfo->imageExtent.height,
				(int)pCreateInfo->imageFormat );
			FrameGen::FgLog( "CreateSwapchain %ux%u fmt=%d en=%d ready=%d",
				pCreateInfo->imageExtent.width, pCreateInfo->imageExtent.height,
				(int)pCreateInfo->imageFormat, (int)FrameGen::s_bEnabled,
				(int)FrameGen::s_Present.bReady );

			// 提前建好常驻纹理：present 期间建 image 会卡住（队列被占用）
			if ( FrameGen::EnsurePresentImage( dispatch, device,
				pCreateInfo->imageExtent.width, pCreateInfo->imageExtent.height,
				pCreateInfo->imageFormat ) )
			{
				FrameGen::ExportPresentImage( dispatch );
			}
		}
		return res;
	}

	static VkResult GetSwapchainImagesKHR(
		const vkroots::VkDeviceDispatch  &dispatch,
		      VkDevice                  device,
		      VkSwapchainKHR            swapchain,
		      uint32_t                 *pSwapchainImageCount,
		      VkImage                  *pSwapchainImages )
	{
		VkResult res = dispatch.GetSwapchainImagesKHR( device, swapchain, pSwapchainImageCount, pSwapchainImages );
		if ( res != VK_SUCCESS || pSwapchainImages == nullptr )
			return res;

		{
			std::lock_guard lock( FrameGen::s_Mutex );
			auto &entry = FrameGen::s_SwapchainImages[ swapchain ];
			entry.images.assign( pSwapchainImages, pSwapchainImages + *pSwapchainImageCount );
		}
		FrameGen::FgLog( "swapchain %p images=%u first=%p", (void*)swapchain,
			*pSwapchainImageCount, (void*)pSwapchainImages[ 0 ] );

		return res;
	}
};

}  // namespace MyLayer

static void AtExitReport()
{
	fprintf( stderr, "[fglayer] pid %d exiting, sock=%d enabled=%d exported=%zu\n",
		(int)getpid(), FrameGen::s_nSock, (int)FrameGen::s_bEnabled,
		FrameGen::s_Exported.size() );
}

static bool s_bRegistered = []{
	atexit( AtExitReport );
	fprintf( stderr, "[fglayer] layer loaded in pid %d\n", (int)getpid() );
	return true;
}();

VKROOTS_DEFINE_LAYER_INTERFACES( MyLayer::VkInstanceOverrides, MyLayer::VkDeviceOverrides )
