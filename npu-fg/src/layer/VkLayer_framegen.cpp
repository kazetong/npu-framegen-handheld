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
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <mutex>
#include <unordered_map>

#include <unistd.h>
#include <thread>
#include <atomic>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/mman.h>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <errno.h>
#include <poll.h>

namespace FrameGen {

static constexpr uint32_t k_MagicReq = 0x46475251u;

struct FgRequest
{
	uint32_t magic;
	uint32_t width;
	uint32_t height;
	int32_t  phase;
	uint32_t bpp;   // 4 = RGBA8888（必须与 sidecar 的 FgRequest 一致）
	uint32_t seq;   // 层侧请求序号（sidecar 用于回包去重/连续性判断）
	uint32_t bgra;  // 1 = 交换链字节序为 BGRA（sidecar 量化时按 B,G,R 读）
};

static constexpr uint32_t k_ModelW = 416;
static constexpr uint32_t k_ModelH = 240;

// 合成画布尺寸：默认仍走 416x240（保守），FG_FUSE_FULL=1 时按抓帧/呈现分辨率开，
// 这样 sidecar 的 1080p 合成结果不需要被放大 8 倍再显示 —— 清晰度的根本一步。
// 合成画布上限：FG_FUSE_MAX_H（默认 720，掌机够用且 fuse 只要 0.94ms）。
// 实际尺寸 = min(呈现分辨率, 上限)，长宽按比例缩，保证不变形。
static bool     s_bFuseFull = false;
static uint32_t s_uFuseCapH = 720;
static uint32_t s_uFuseW = k_ModelW;
static uint32_t s_uFuseH = k_ModelH;

static void PickFuseCanvas( uint32_t w, uint32_t h )
{
	if ( !s_bFuseFull || w == 0 || h == 0 )
	{
		s_uFuseW = k_ModelW;
		s_uFuseH = k_ModelH;
		return;
	}
	// 只缩小不放大：呈现分辨率比上限矮就用原样
	if ( h > s_uFuseCapH )
	{
		const uint32_t uNewW = (uint32_t)( ( (uint64_t)w * s_uFuseCapH + h / 2 ) / h );
		s_uFuseW = ( uNewW + 1u ) & ~1u;   // 保持偶数宽度，避免 YUV/blit 边界问题
		s_uFuseH = s_uFuseCapH & ~1u;
	}
	else
	{
		s_uFuseW = w;
		s_uFuseH = h;
	}
	// 兜底：太小的画布没有意义
	if ( s_uFuseW < 2 || s_uFuseH < 2 )
	{
		s_uFuseW = k_ModelW;
		s_uFuseH = k_ModelH;
	}
}

static bool        s_bEnabled  = false;
static bool        s_bBgra     = false;   // 交换链是 BGRA 字节序
static uint64_t    s_nRealPresent = 0, s_nExtraOk = 0, s_nExtraFail = 0, s_nAcqFail = 0;

static void fg_plog( const char *pszFmt, ... )
{
	const char *pszPath = getenv( "FG_PRESENT_LOG" );
	if ( pszPath == nullptr || *pszPath == '\0' )
		pszPath = "/tmp/fg-present.log";
	FILE *f = fopen( pszPath, "a" );
	if ( f == nullptr )
		return;
	va_list ap;
	va_start( ap, pszFmt );
	vfprintf( f, pszFmt, ap );
	va_end( ap );
	fputc( '\n', f );
	fclose( f );
}
static uint8_t    *s_capturePix = nullptr;
// CmdCopyImageToBuffer 是否已被写进本批命令；只有置位时才允许在 fence 之后读 s_capMap
static bool        s_capFenceArmed = false;
static void       *s_capMapHost = nullptr;
static uint32_t    uCapWidth = 0, uCapHeight = 0;
static uint32_t    s_captureW = 0, s_captureH = 0;
static bool        s_captureValid = false;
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
	VkImageView      view       = VK_NULL_HANDLE;
	VkCommandPool    pool       = VK_NULL_HANDLE;
	VkCommandBuffer  cmd        = VK_NULL_HANDLE;
	VkFence          fence      = VK_NULL_HANDLE;
	VkImage          fusedImage  = VK_NULL_HANDLE;
	VkDeviceMemory   fusedMemory = VK_NULL_HANDLE;
	int              fusedFd     = -1;
	bool             bFusedReady = false;
	uint32_t         fusedSeq    = 0;
	uint32_t         fusedW      = 0;
	uint32_t         fusedH      = 0;
	uint32_t         width      = 0;
	uint32_t         height     = 0;
	VkFormat         format     = VK_FORMAT_UNDEFINED;
	bool             bReady     = false;
	bool             bFdSent    = false;
	bool             bSubmitPending = false;
	VkSwapchainKHR   swapchain  = VK_NULL_HANDLE;
	VkSemaphore      extraSem   = VK_NULL_HANDLE;
	VkFence          extraFence = VK_NULL_HANDLE;
	VkCommandPool    extraPool  = VK_NULL_HANDLE;
	VkCommandBuffer  extraCmd   = VK_NULL_HANDLE;
	bool             bExtraPending = false;
};
static PresentState s_Present;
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
	return sendmsg( sock, &msg, 0 ) >= 0;
}

static void EnsureInit()
{
	if ( s_bInitDone )
		return;
	// 合成画布模式在第一次初始化时定下来（进程生命周期内不再变）
	static bool s_bEnvParsed = false;
	if ( !s_bEnvParsed )
	{
		s_bEnvParsed = true;
		s_bFuseFull = ( getenv( "FG_FUSE_FULL" ) != nullptr );
		if ( const char* pH = getenv( "FG_FUSE_MAX_H" ) )
		{
			const long v = strtol( pH, nullptr, 10 );
			if ( v >= 240 && v <= 1200 ) s_uFuseCapH = (uint32_t)v;
		}
	}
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
	// 注意：不要置 s_bInitDone。sidecar 断开后要在下一次 present 立刻重连，
	// 置了这个标志会让重连路径永远被跳过（历史 bug：退出码/画面静默 passthrough）。
	s_bInitDone = false;
	fprintf( stderr, "[fglayer] connected to %s fd=%d pid=%d\n", pszUsed, s_nSock, (int)getpid() );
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

	FgRequest req{ k_MagicReq, s_uWidth, s_uHeight, 1 };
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
	// 画布模式必须先把尺寸定下来，纹理按画布建（B 原来固定 416x240 → 画布模式 blit 越界）
	PickFuseCanvas( width, height );
	const uint32_t uCvW = s_uFuseW ? s_uFuseW : k_ModelW;
	const uint32_t uCvH = s_uFuseH ? s_uFuseH : k_ModelH;

	VkExternalMemoryImageCreateInfo extImg{ VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO };
	extImg.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

	VkImageCreateInfo ici{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	ici.pNext = &extImg;
	ici.imageType = VK_IMAGE_TYPE_2D;
	ici.format = format;
	ici.extent = { uCvW, uCvH, 1 };
	ici.mipLevels = 1;
	ici.arrayLayers = 1;
	ici.samples = VK_SAMPLE_COUNT_1_BIT;
	// LINEAR + mappable：可以直接 mmap 读，避免在 present 里提交命令（会死锁）
	ici.tiling = VK_IMAGE_TILING_LINEAR;
	ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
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

	fflush( stderr );
	VkResult imgRes = s_pfnCreateImage( device, &ici, nullptr, &s_Present.image );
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
		ci2.extent = { s_uFuseW, s_uFuseH, 1 };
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
				fprintf( stderr, "[fglayer] fused image created %ux%u\n", s_uFuseW, s_uFuseH );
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
	// FG_FUSE_FULL 时常驻纹理就是呈现分辨率：抓帧不再降采样，
	// 送给 sidecar 的是真 1080p 像素（量化时它自己缩到模型输入）。
	// 否则沿用原先的 416x240 采样（省带宽、省 CPU）。
	PickFuseCanvas( width, height );
	s_Present.width = s_uFuseW;
	s_Present.height = s_uFuseH;
	s_Present.format = format;
	s_Present.bReady = true;
	fprintf( stderr, "[fglayer] present image created %ux%u fmt=%d\n", width, height, (int)format );
	return true;
}

// 非阻塞接收 sidecar 回复，拿到合成结果 fd
static void ReceiveFused( void );

// sidecar 回复：4 个原始张量 fd + 可选 1 个合成结果 fd
// 必须与 sidecar 的 FgReply 逐字节一致，否则 applied/flowPx 这些字段读到的全是垃圾。
// 字段顺序必须与 sidecar 的 FgReply 完全一致。
// 注意：现役 sidecar 只发到 hasFused 为止（20 字节）——早期带 applied/flowPx/fuseWidth
// 的版本会在 10:24 那种振荡里把干净版 sidecar 里的脏数据当质量指标（mismatch 烧满核），
// 所以质量门控已整体去掉，层只认 opaque 的「要不要用」。
struct FgReply
{
	uint32_t magic;
	uint32_t width;
	uint32_t height;
	uint32_t status;
	uint32_t hasFused;
	uint32_t seq;   // 对应请求序号（A 侧车 24 字节回包）
};
static constexpr uint32_t k_MagicRep = 0x46475250u;
static constexpr uint32_t k_MagicNew = 0x4647524Eu;

// sidecar 回带合成结果时，会在 SCM_RIGHTS 之后再用普通 send 推一段画布像素，
// 这段数据留在 socket 缓冲区里会被下一次 recvmsg 当成新包头读 → 头部全是垃圾，
// 表现为「hasFused=4285434018」这种噪声值。所以每条消息必须把尾随数据排空。
static void DrainPixelPayload( size_t uBytes )
{
	if ( s_nSock < 0 || uBytes == 0 )
		return;
	static uint8_t s_chunk[ 64 * 1024 ];
	size_t uLeft = uBytes;
	int nGuard = 0;
	while ( uLeft > 0 && nGuard++ < 10000 )
	{
		struct pollfd pfd{ s_nSock, POLLIN, 0 };
		if ( poll( &pfd, 1, 20 ) <= 0 )
			break;
		const size_t uWant = uLeft < sizeof s_chunk ? uLeft : sizeof s_chunk;
		const ssize_t r = recv( s_nSock, s_chunk, uWant, 0 );
		if ( r <= 0 )
			break;
		uLeft -= (size_t)r;
	}
}

// 非阻塞读 sidecar 回复（单次）。有合成结果就记下来，present 时用它替换画面。
static void ReceiveFusedOnce( void )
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
	if ( n < (ssize_t)sizeof( FgReply ) )
	{
		// 包头都没读全：这是残留数据的错位，关掉重连
		for ( int i = 0; i < nf; i++ ) close( fds[ i ] );
		close( s_nSock );
		s_nSock = -1;
		s_bEnabled = false;
		s_bInitDone = false;
		return;
	}
	if ( rep.magic != k_MagicRep )
	{
		// 不是有效包头：丢弃已收到的 fd，把 socket 剩下的残留一起冲掉
		for ( int i = 0; i < nf; i++ ) close( fds[ i ] );
		static int s_nBad = 0;
		if ( s_nBad++ < 3 )
			fprintf( stderr, "[fglayer] bad reply magic 0x%08x, draining\n", rep.magic );
		return;
	}

	// sidecar 只回 1 个 fd（合成结果）时它就在 fds[0]；回 5 个（4 张原始张量 + 合成）时
	// 合成结果在 fds[4]。每次 reply 都必须把用不上的 fd 关掉，否则会撑爆 dma-buf 上限。
	// 质量门控（applied）已下沉到 sidecar 内部：它判定这帧没依据就不带 fd 过来。
	int keepFd = -1;
	if ( rep.hasFused )
	{
		if ( nf >= 5 )
			keepFd = fds[ 4 ];
		else if ( nf >= 1 )
			keepFd = fds[ 0 ];
		static int s_nQ = 0;
		if ( s_nQ++ < 6 )
			fprintf( stderr, "[fglayer] reply nf=%d hasFused=%u -> keep=%d\n", nf, rep.hasFused, keepFd );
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
		// A 侧车在回包里带合成画布尺寸
		s_Present.fusedW = rep.width ? rep.width : k_ModelW;
		s_Present.fusedH = rep.height ? rep.height : k_ModelH;
		static int s_n = 0;
		if ( s_n++ < 3 )
			fprintf( stderr, "[fglayer] got fused fd=%d canvas=%ux%u\n",
				keepFd, s_Present.fusedW, s_Present.fusedH );
	}
	else
	{
		// 这次不可用：把旧结果作废，免得又拿上一轮的 416x240 画面顶替原帧
		if ( s_Present.fusedFd >= 0 )
			close( s_Present.fusedFd );
		s_Present.fusedFd = -1;
		s_Present.bFusedReady = false;
	}
}

// 导出常驻纹理的 fd（只发一次）
static void ExportPresentImage( const vkroots::VkDeviceDispatch &dispatch )
{
	if ( !s_bEnabled || !s_Present.bReady )
		return;

	static int s_cachedFd = -1;

	if ( s_cachedFd < 0 )
	{
		// 解析真正的 vkGetMemoryFdKHR（dispatch 里的是本层自己，会递归）
		static PFN_vkGetMemoryFdKHR s_pfnGetFd = nullptr;
		if ( s_pfnGetFd == nullptr )
		{
			s_pfnGetFd = (PFN_vkGetMemoryFdKHR)dispatch.GetDeviceProcAddr( s_Present.device, "vkGetMemoryFdKHR" );
			fprintf( stderr, "[fglayer] resolved vkGetMemoryFdKHR = %p\n", (void*)s_pfnGetFd );
		}
		if ( s_pfnGetFd == nullptr )
			return;

		VkMemoryGetFdInfoKHR fdInfo{ VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR };
		fdInfo.memory = s_Present.memory;
		fdInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

		int fd = -1;
		VkResult res = s_pfnGetFd( s_Present.device, &fdInfo, &fd );
		if ( res != VK_SUCCESS || fd < 0 )
		{
			fprintf( stderr, "[fglayer] GetMemoryFdKHR failed rc=%d\n", (int)res );
			return;
		}

		// 常驻持有这个 fd，之后每帧复用同一号码
		s_cachedFd = fd;
		s_Present.bFdSent = true;
		fprintf( stderr, "[fglayer] exported present image fd=%d %ux%u\n",
			s_cachedFd, s_Present.width, s_Present.height );
	}

	// 每帧通知 sidecar（同一个 fd 号，sidecar 端缓存映射）
	// FGRN = 这是新的一帧（sidecar 用 phase 分辨前后帧），必须与 sidecar 协议一致
	static uint32_t s_nPhase = 0;
	s_nPhase ^= 1u;
	static uint32_t s_nSeq = 0;
	const uint32_t uSeq = s_nSeq + 1;
	FgRequest req{ 0x4647524Eu, s_captureW ? s_captureW : s_Present.width,
	               s_captureH ? s_captureH : s_Present.height, (int32_t)s_nPhase, 4u,
	               uSeq, s_bBgra ? 1u : 0u };
	// patch-16 sidecar 是单帧输入模型，自己保存上一帧：层只负责把「这一帧」
	// 的真实像素送出去，绝不再送同一个 fd 两次（那样 sidecar 只能拿到一张图）。
	static int s_altFd = -1;
	static void *s_altMap = nullptr;
	static uint64_t s_altSize = 0;
	static bool s_bAltDirty = false;
	const uint64_t uNeedBytes = (uint64_t)s_captureW * s_captureH * 4;
	if ( ( s_altFd < 0 || s_altSize != uNeedBytes ) && uNeedBytes > 0 )
	{
		if ( s_altFd >= 0 ) { if ( s_altMap ) munmap( s_altMap, (size_t)s_altSize ); close( s_altFd ); }
		int mfd = memfd_create( "fgpix", MFD_CLOEXEC );
		if ( mfd >= 0 && ftruncate( mfd, (off_t)uNeedBytes ) == 0 )
		{
			s_altMap = mmap( nullptr, (size_t)uNeedBytes, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0 );
			if ( s_altMap != MAP_FAILED ) { s_altFd = mfd; s_altSize = uNeedBytes; }
			else { close( mfd ); s_altMap = nullptr; s_altFd = -1; }
		}
	}
	int fdsPass[ 2 ] = { s_cachedFd, s_cachedFd };
	if ( s_altFd >= 0 && s_captureValid && s_altMap && s_capturePix && uNeedBytes > 0 )
	{
		// 上一轮送出去的像素可能还在被 Adreno 读（导入 dma-buf 是异步的），
		// 直接覆盖会踩到正在跑的 NPU 输入，先在 userspace 等它读完。
		if ( s_bAltDirty )
		{
			struct dma_buf_sync sb{};
			sb.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE;
			ioctl( s_altFd, DMA_BUF_IOCTL_SYNC, &sb );
			sb.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE;
			ioctl( s_altFd, DMA_BUF_IOCTL_SYNC, &sb );
			s_bAltDirty = false;
		}
		memcpy( s_altMap, s_capturePix, (size_t)uNeedBytes );
		// 这里只写 host 侧缓冲，还不能在 present 线程里等 GPU：sync 放到下一轮抓帧之前做。
		s_bAltDirty = true;
		fdsPass[ 0 ] = s_altFd;
		fdsPass[ 1 ] = s_altFd;
	}
	// sidecar 的约定：FGRN（magic 换成 0x4647524E）表示「新的一帧」，只在这时才会
	// 真正跑 NPU 并把合成结果回传；FGRQ 一律只回上一轮结果。
	// 两个 fd 必须指向不同的缓冲（fd[0]=上一帧、fd[1]=当前帧），若送同一个 fd 两次，
	// sidecar 只能拿到同一张图，光流恒 0、插帧出来是静止画面。
	req.magic = k_MagicNew;
	const int passTwo[ 2 ] = { s_altFd >= 0 ? s_altFd : s_cachedFd, s_cachedFd };
	const int *pass = passTwo;
	const int nPass = 2;
	static int s_nSendErr = 0;
	static uint64_t s_nSendOk = 0, s_nSendFail = 0;
	const bool bSent = SendFds( s_nSock, &req, sizeof req, pass, nPass );
	if ( bSent )
	{
		++s_nSendOk;
		if ( ( s_nSendOk % 300 ) == 0 )
			fprintf( stderr, "[fglayer] exp: send=%llu fail=%llu seq=%u cap=%d wb=%d\n",
				(unsigned long long)s_nSendOk, (unsigned long long)s_nSendFail,
				uSeq, (int)s_captureValid, (int)s_Present.bFusedReady );
	}
	else
		++s_nSendFail;
	if ( !bSent )
	{
		// sidecar 没了：关 socket 退出插帧，别再每帧往死 socket 写
		if ( s_nSendErr++ == 0 )
			fprintf( stderr, "[fglayer] send failed (%d), will retry connect\n", errno );
		close( s_nSock );
		s_nSock = -1;
		s_bEnabled = false;
		s_bInitDone = false;
		return;
	}

	s_nSeq = uSeq;
	// 非阻塞收 sidecar 的回复（内含合成结果 fd）
	ReceiveFused();
}

// 每帧排空所有待读回复：sidecar 的回复每个带 5 个 fd，堆积会把 socket 塞满，
// sidecar 的 sendmsg 失败/卡住 → 整个插帧会话中断（表现为跑几帧就没反应）。
// 循环读到无数据为止，只保留最新合成帧。
static void ReceiveFused( void )
{
	for ( int nIter = 0; nIter < 32; nIter++ )
	{
		if ( s_nSock < 0 )
			return;
		struct pollfd pfd{ s_nSock, POLLIN, 0 };
		if ( poll( &pfd, 1, 0 ) <= 0 )
			return;
		const int nSockBefore = s_nSock;
		ReceiveFusedOnce();
		if ( s_nSock != nSockBefore )
			return;   // 连接已断开
	}
}

// 在 present 前把 swapchain image 拷进常驻纹理
void OnPresent( const vkroots::VkQueueDispatch &dispatch, VkQueue queue, const VkPresentInfoKHR *pInfo )
{
	if ( !s_bEnabled )
		EnsureInit();   // sidecar 重启后自动重连
	++s_nRealPresent;
	if ( ( s_nRealPresent % 300 ) == 0 )
		fg_plog( "[%ld] real=%llu extraOk=%llu extraFail=%llu acqFail=%llu",
			(long)time( nullptr ),
			(unsigned long long)s_nRealPresent, (unsigned long long)s_nExtraOk,
			(unsigned long long)s_nExtraFail, (unsigned long long)s_nAcqFail );
	if ( !s_bEnabled || pInfo == nullptr || pInfo->swapchainCount == 0 )
		return;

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
		if ( !s_bW ) { s_bW = true; fprintf( stderr, "[fglayer] OnPresent: no device for queue\n" ); }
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
					fprintf( stderr, "[fglayer] OnPresent: no swapchain entry (found=%d idx=%u size=%zu)\n",
						it != s_SwapchainImages.end(), imageIndex,
						it != s_SwapchainImages.end() ? it->second.images.size() : 0 ); }
				continue;
			}
			srcImage = it->second.images[ imageIndex ];
			info = it->second.info;
		}

		// 前置诊断：present 这一刻直接从 GPU 导出本帧内容，绕开常驻纹理/拷贝路径，
		// 用来判断问题出在 swapchain 内容还是 blit 环节。
		static int s_nPrev = 0, s_nPrevOk = 0;
		if ( s_nPrev++ < 40 && srcImage != VK_NULL_HANDLE )
		{
			static PFN_vkGetMemoryFdKHR s_pfnFd = nullptr;
			if ( !s_pfnFd )
				s_pfnFd = (PFN_vkGetMemoryFdKHR)dispatch.GetDeviceProcAddr( device, "vkGetMemoryFdKHR" );
			// swapchain 的 VkImage->VkDeviceMemory 由 WSI 内部创建，本层接不到 BindImageMemory，
			// 所以拿不到内存句柄；这里改用 present 时刻的 dma-buf 导出试探（拿不到就跳过）。
			auto memIt = s_ImageToMemory.find( srcImage );
			static int s_nCap = 0;
			if ( s_pfnFd && memIt != s_ImageToMemory.end() && s_nCap++ < 12 )
			{
				VkMemoryGetFdInfoKHR fi{ VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR };
				fi.memory = memIt->second;
				fi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
				int fd = -1;
				VkResult r = s_pfnFd( device, &fi, &fd );
				if ( r == VK_SUCCESS && fd >= 0 )
				{
					struct stat st;
					if ( fstat( fd, &st ) == 0 && st.st_size >= 800 * 480 * 4 )
					{
						void *pm = mmap( nullptr, 800 * 480 * 4, PROT_READ, MAP_SHARED, fd, 0 );
						if ( pm != MAP_FAILED )
						{
							char nm[ 64 ];
							snprintf( nm, sizeof nm, "/tmp/fgp_%03d.raw", s_nPrev );
							FILE *f = fopen( nm, "wb" );
							if ( f ) { fwrite( pm, 1, 800 * 480 * 4, f ); fclose( f ); }
							munmap( pm, 800 * 480 * 4 );
						}
					}
					close( fd );
				}
			}
		}
		{
			static bool s_bW3 = false;
			if ( !s_bW3 ) { s_bW3 = true;
				fprintf( stderr, "[fglayer] OnPresent: try EnsurePresentImage %ux%u fmt=%d\n",
					info.width, info.height, (int)info.format ); }
		}
		if ( !s_Present.bReady )
			return;   // 纹理已经在 CreateSwapchainKHR 时建好
		// 送帧节流：每帧都往 sidecar 送会抢 ADSP/RPC 锁（每帧 ~15ms 跨进程
		// dma-buf 访问），整机掉到 48fps。默认 3 帧送一次，能显著降占空比；
		// 画质/延迟要全帧时设 FG_SUBMIT_EVERY=1。
		static const uint32_t s_nSubmitEvery = []{
			const char *p = getenv( "FG_SUBMIT_EVERY" );
			int n = p ? atoi( p ) : 3;
			return (uint32_t)( n < 1 ? 1 : n );
		}();
		// 保留原帧模式：只抓帧送 sidecar 算光流，绝不把 416x240 的合成结果写回
		// swapchain（那等于拿 1/4 分辨率的画面顶替原图）。FG_KEEP_ORIGINAL=1 打开。
		static const bool s_bKeepOriginal = getenv( "FG_KEEP_ORIGINAL" ) != nullptr;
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
		barriers[ 1 ].image = s_Present.image;

		dispatch.CmdPipelineBarrier( cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
			0, 0, nullptr, 0, nullptr, 2, barriers );

		VkImageBlit blit{};
		blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		blit.srcOffsets[ 1 ] = { (int32_t)info.width, (int32_t)info.height, 1 };
		blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		blit.dstOffsets[ 1 ] = { (int32_t)s_Present.width, (int32_t)s_Present.height, 1 };
		// 注意：常驻纹理初始是 UNDEFINED 且每轮被覆盖成 TRANSFER_SRC，这里必须按
		// 实际布局声明 oldLayout，否则 Adreno 会按未定义内容 blit（画面变成噪声块）。
		{
			VkImageMemoryBarrier reb = barriers[ 0 ];
			reb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
			reb.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
			reb.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			reb.image = s_Present.image;
			dispatch.CmdPipelineBarrier( cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
				0, 0, nullptr, 0, nullptr, 1, &reb );
		}
		dispatch.CmdBlitImage( cmd, srcImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			s_Present.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST );

		// 抓帧到 CPU：把模型分辨率的常驻纹理抄进 host-visible buffer，
		// sidecar 需要的是「这一帧的真实像素」，不能再复用 swapchain 的 dma-buf。
		{
			static VkBuffer s_capBuf = VK_NULL_HANDLE;
			static VkDeviceMemory s_capMem = VK_NULL_HANDLE;
			static void *s_capMap = nullptr;
			const VkDeviceSize uCapSz = (VkDeviceSize)s_Present.width * s_Present.height * 4;
			if ( s_capBuf == VK_NULL_HANDLE && uCapSz > 0 )
			{
				VkBufferCreateInfo bci{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
				bci.size = uCapSz;
				bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
				if ( dispatch.CreateBuffer( device, &bci, nullptr, &s_capBuf ) == VK_SUCCESS )
				{
					VkMemoryRequirements mr{};
					dispatch.GetBufferMemoryRequirements( device, s_capBuf, &mr );
					VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
					mai.allocationSize = mr.size;
					uint32_t mt = 0;
					for ( uint32_t i = 0; i < 32; i++ )
						if ( mr.memoryTypeBits & ( 1u << i ) ) { mt = i; break; }
					mai.memoryTypeIndex = mt;
					if ( dispatch.AllocateMemory( device, &mai, nullptr, &s_capMem ) == VK_SUCCESS )
					{
						dispatch.BindBufferMemory( device, s_capBuf, s_capMem, 0 );
						dispatch.MapMemory( device, s_capMem, 0, VK_WHOLE_SIZE, 0, &s_capMap );
						s_capMapHost = s_capMap;
					}
				}
			}
			if ( s_capBuf != VK_NULL_HANDLE )
			{
				VkBufferImageCopy region{};
				region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
				region.imageExtent = { s_Present.width, s_Present.height, 1 };
				dispatch.CmdCopyImageToBuffer( cmd, s_Present.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
					s_capBuf, 1, &region );

				// 设备侧拷贝是异步的：必须等 fence 信号后才允许 CPU 读 s_capMap。
				// 以前这里无条件标 pending，等于把上一轮的旧像素当本帧送给 sidecar，
				// 光流算在错帧上（flowPx 恒 0.08 就是这种脏读的典型症状）。
				s_capFenceArmed = ( s_capMapHost != nullptr );
				uCapWidth = s_Present.width;
				uCapHeight = s_Present.height;
			}
		}

		// 如果 sidecar 已经算好插帧，把它 blit 回 swapchain（覆盖原始画面）
		if ( !s_bKeepOriginal && s_Present.bFusedReady && s_Present.fusedFd >= 0 )
		{
			static const bool s_bWriteBack = getenv( "FG_NO_WRITEBACK" ) == nullptr;
			if ( s_bWriteBack )
			{
				// 把 sidecar 传来的 fd 映射成我们这边的图像内容
				// 用 CPU 拷贝最稳（模型分辨率很小，416x240x4 = 400KB）
				const uint32_t uFw = s_Present.fusedW ? s_Present.fusedW : s_Present.width;
				const uint32_t uFh = s_Present.fusedH ? s_Present.fusedH : s_Present.height;
				struct stat stF{};
				if ( fstat( s_Present.fusedFd, &stF ) == 0 && stF.st_size >= (off_t)( (uint64_t)uFw * uFh * 4 ) )
				{
					void *pMap = mmap( nullptr, (size_t)stF.st_size, PROT_READ, MAP_SHARED, s_Present.fusedFd, 0 );
					if ( pMap != MAP_FAILED )
					{
						// 临时 host-visible buffer 上传
						static VkBuffer s_wbBuf = VK_NULL_HANDLE;
						static VkDeviceMemory s_wbMem = VK_NULL_HANDLE;
						static void *s_wbMap = nullptr;
						const VkDeviceSize uNeed = (VkDeviceSize)uFw * uFh * 4;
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
							memcpy( s_wbMap, pMap, (size_t)uNeed );

							// buffer -> fusedImage
							VkBufferImageCopy region{};
							region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
							region.imageExtent = { uFw, uFh, 1 };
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

							// 替换写回：extra present 模式下不覆盖原帧
							if ( getenv( "FG_EXTRA_PRESENT" ) == nullptr )
							{
							// fusedImage -> swapchain（放大回原尺寸）
							VkImageBlit wb{};
							wb.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
							wb.srcOffsets[ 1 ] = { (int32_t)uFw, (int32_t)uFh, 1 };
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

		// 常驻纹理处理完（blit + 抓帧 copy）后恢复 TRANSFER_SRC，供下一轮 blit 使用
		{
			VkImageMemoryBarrier cb = barriers[ 1 ];
			cb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
			cb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
			cb.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			cb.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
			dispatch.CmdPipelineBarrier( cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
				0, 0, nullptr, 0, nullptr, 1, &cb );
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
		if ( s_Present.bSubmitPending )
		{
			if ( s_Present.fence == VK_NULL_HANDLE
			     || dispatch.GetFenceStatus( device, s_Present.fence ) != VK_SUCCESS )
			{
				static bool s_bW4 = false;
				if ( !s_bW4 ) { s_bW4 = true;
					fprintf( stderr, "[fglayer] previous blit still in flight, skipping frame\n" ); }
				dispatch.FreeCommandBuffers( device, s_Present.pool, 1, &cmd );
				return;
			}
			s_Present.bSubmitPending = false;
		}

		if ( s_Present.fence == VK_NULL_HANDLE )
		{
			VkFenceCreateInfo fci{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
			if ( dispatch.CreateFence( device, &fci, nullptr, &s_Present.fence ) != VK_SUCCESS )
			{
				s_Present.fence = VK_NULL_HANDLE;
				dispatch.FreeCommandBuffers( device, s_Present.pool, 1, &cmd );
				return;
			}
		}
		// 上一帧的 blit 已完成，此时读它的纹理才是安全的
		ExportPresentImage( *vkroots::LookupDispatch( device ) );

		// 本帧拷贝/写回要用 s_capBuf 和 s_wbBuf 的映射，设备侧还在写就必须等。
		// 不用 WaitForFences(UINT64_MAX)（turnip 会卡死 present 线程），改成短轮询。
		if ( s_Present.bSubmitPending && s_Present.fence != VK_NULL_HANDLE )
		{
			static int s_nSpinMiss = 0;
			bool bDone = false;
			for ( int i = 0; i < 400; i++ )
			{
				if ( dispatch.GetFenceStatus( device, s_Present.fence ) == VK_SUCCESS ) { bDone = true; break; }
				usleep( 50 );
			}
			if ( !bDone )
			{
				if ( s_nSpinMiss++ < 3 )
					fprintf( stderr, "[fglayer] blit fence still pending after 20ms, skipping frame\n" );
				dispatch.FreeCommandBuffers( device, s_Present.pool, 1, &cmd );
				return;
			}
			s_Present.bSubmitPending = false;
		}

		if ( s_Present.fence == VK_NULL_HANDLE )
		{
			VkFenceCreateInfo fci{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
			if ( dispatch.CreateFence( device, &fci, nullptr, &s_Present.fence ) != VK_SUCCESS )
			{
				s_Present.fence = VK_NULL_HANDLE;
				dispatch.FreeCommandBuffers( device, s_Present.pool, 1, &cmd );
				return;
			}
		}

		dispatch.ResetFences( device, 1, &s_Present.fence );

		VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
		si.commandBufferCount = 1;
		si.pCommandBuffers = &cmd;
		if ( dispatch.QueueSubmit( queue, 1, &si, s_Present.fence ) != VK_SUCCESS )
		{
			dispatch.FreeCommandBuffers( device, s_Present.pool, 1, &cmd );
			return;
		}
		s_Present.bSubmitPending = true;

		// 抓帧：这一批命令完成、且它真的包含了 CmdCopyImageToBuffer 才能读 host 映射。
		// 以前无条件 memcpy，等于把上一轮的旧像素（甚至未初始化内存）当成新帧送给 sidecar，
		// 光流于是算在错误的帧对上，flowPx 恒 0.08 / inDiff 恒 0 就是这么来的。
		if ( s_capFenceArmed && uCapWidth > 0 && uCapHeight > 0 )
		{
			s_capFenceArmed = false;
			static int s_nCapMiss = 0;
			bool bDone = false;
			for ( int i = 0; i < 400; i++ )
			{
				if ( dispatch.GetFenceStatus( device, s_Present.fence ) == VK_SUCCESS ) { bDone = true; break; }
				usleep( 50 );
			}
			if ( bDone && s_capMapHost != nullptr )
			{
				static bool s_bAllocPix = false;
				static uint32_t s_nPixW = 0, s_nPixH = 0;
				if ( !s_bAllocPix || s_nPixW != uCapWidth || s_nPixH != uCapHeight )
				{
					free( s_capturePix );
					s_capturePix = (uint8_t *)malloc( (size_t)uCapWidth * uCapHeight * 4 );
					s_bAllocPix = s_capturePix != nullptr;
					s_nPixW = uCapWidth; s_nPixH = uCapHeight;
				}
				if ( s_bAllocPix )
				{
					memcpy( s_capturePix, s_capMapHost, (size_t)uCapWidth * uCapHeight * 4 );
					s_captureW = uCapWidth; s_captureH = uCapHeight;
					s_captureValid = true;
				}
			}
			else if ( s_nCapMiss++ < 3 )
				fprintf( stderr, "[fglayer] capture fence pending/gone, drop this frame\n" );
		}

		dispatch.FreeCommandBuffers( device, s_Present.pool, 1, &cmd );
		return;  // 只处理第一个 swapchain
	}
}


// extra present：原帧 present 之后，把插帧结果额外 present 一次（真插帧）
static void ExtraPresent( const vkroots::VkQueueDispatch &qd, VkQueue queue, const VkPresentInfoKHR *pInfo )
{
	if ( getenv( "FG_EXTRA_PRESENT" ) == nullptr )
		return;
	if ( !s_bEnabled || !s_Present.bReady || s_Present.swapchain == VK_NULL_HANDLE
	     || s_Present.fusedImage == VK_NULL_HANDLE || !s_Present.bFusedReady )
		return;
	VkDevice device = s_Present.device;
	if ( device == VK_NULL_HANDLE )
		return;
	const vkroots::VkDeviceDispatch &dd = *vkroots::LookupDispatch( device );
	static int s_nAcquireFail = 0;
	static bool s_bExtraDisabled = false;
	if ( s_bExtraDisabled )
		return;

	if ( s_Present.extraSem == VK_NULL_HANDLE )
	{
		VkSemaphoreCreateInfo sci{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
		if ( dd.CreateSemaphore( device, &sci, nullptr, &s_Present.extraSem ) != VK_SUCCESS ) return;
	}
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
		VkResult ar = dd.AcquireNextImageKHR( device, s_Present.swapchain, 0, s_Present.extraSem, VK_NULL_HANDLE, &idx );
		if ( ar != VK_SUCCESS )
		{
			++s_nAcqFail;
			if ( ++s_nAcquireFail >= 60 )
			{
				s_bExtraDisabled = true;
				fprintf( stderr, "[fglayer] extra present disabled after %d acquire failures\n", s_nAcquireFail );
			}
			return;
		}
		s_nAcquireFail = 0;
	}
	++s_nExtraOk;
	// 任何失败都必须把 image present 回去，否则 WSI 图像池会被耗尽导致游戏卡死
	auto releaseImage = [&]() {
		VkPresentInfoKHR pi{ VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
		pi.waitSemaphoreCount = 1;
		pi.pWaitSemaphores = &s_Present.extraSem;
		pi.swapchainCount = 1;
		pi.pSwapchains = &s_Present.swapchain;
		pi.pImageIndices = &idx;
		qd.QueuePresentKHR( queue, &pi );
	};
	VkImage dst = VK_NULL_HANDLE;
	SwapchainInfo sinfo{};
	{ std::lock_guard lock( s_Mutex );
	  auto it = s_SwapchainImages.find( s_Present.swapchain );
	  if ( it == s_SwapchainImages.end() || idx >= it->second.images.size() ) return;
	  dst = it->second.images[ idx ];
	  sinfo = it->second.info; }

	VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	dd.ResetCommandBuffer( s_Present.extraCmd, 0 );
	if ( dd.BeginCommandBuffer( s_Present.extraCmd, &bi ) != VK_SUCCESS ) { releaseImage(); return; }

	VkImageMemoryBarrier bs[ 2 ]{};
	bs[ 0 ].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	bs[ 0 ].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	bs[ 0 ].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	bs[ 0 ].srcAccessMask = 0;
	bs[ 0 ].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	bs[ 0 ].image = dst;
	bs[ 0 ].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
	bs[ 1 ] = bs[ 0 ];
	bs[ 1 ].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	bs[ 1 ].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	bs[ 1 ].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	bs[ 1 ].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
	bs[ 1 ].image = s_Present.fusedImage;
	dd.CmdPipelineBarrier( s_Present.extraCmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
		0, 0, nullptr, 0, nullptr, 2, bs );

	VkImageBlit blit{};
	blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	blit.srcOffsets[ 1 ] = { (int32_t)( s_Present.fusedW ? s_Present.fusedW : s_Present.width ),
	                         (int32_t)( s_Present.fusedH ? s_Present.fusedH : s_Present.height ), 1 };
	blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	blit.dstOffsets[ 1 ] = { (int32_t)sinfo.width, (int32_t)sinfo.height, 1 };
	dd.CmdBlitImage( s_Present.extraCmd, s_Present.fusedImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR );

	VkImageMemoryBarrier back = bs[ 0 ];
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
	si.pWaitSemaphores = &s_Present.extraSem;
	si.pWaitDstStageMask = &ws;
	si.commandBufferCount = 1;
	si.pCommandBuffers = &s_Present.extraCmd;
	if ( dd.QueueSubmit( queue, 1, &si, s_Present.extraFence ) != VK_SUCCESS ) { releaseImage(); return; }
	s_Present.bExtraPending = true;

	VkPresentInfoKHR pi{ VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
	pi.swapchainCount = 1;
	pi.pSwapchains = &s_Present.swapchain;
	pi.pImageIndices = &idx;
	qd.QueuePresentKHR( queue, &pi );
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
				fprintf( stderr, "[fglayer] QueuePresentKHR called (swapchains=%u enabled=%d)\n",
					pPresentInfo ? pPresentInfo->swapchainCount : 0, (int)FrameGen::s_bEnabled );
		}
		fflush( stderr );
		FrameGen::OnPresent( dispatch, queue, pPresentInfo );
		VkResult r = dispatch.QueuePresentKHR( queue, pPresentInfo );
		if ( r == VK_SUCCESS )
			FrameGen::ExtraPresent( dispatch, queue, pPresentInfo );
		return r;
	}

	static VkResult CreateSwapchainKHR(
		const vkroots::VkDeviceDispatch  &dispatch,
		      VkDevice                  device,
		const VkSwapchainCreateInfoKHR *pCreateInfo,
		const VkAllocationCallbacks    *pAllocator,
		      VkSwapchainKHR           *pSwapchain )
	{
		// 只登记尺寸：不在这里连接 sidecar。进程里只有真正 present 的渲染进程才该连，
		// 否则加载器进程也会占住 sidecar 的单客户端槽位，渲染进程的请求排队永远轮不到。
		FrameGen::s_uWidth  = pCreateInfo->imageExtent.width;
		FrameGen::s_uHeight = pCreateInfo->imageExtent.height;
		VkResult res = dispatch.CreateSwapchainKHR( device, pCreateInfo, pAllocator, pSwapchain );
		if ( res == VK_SUCCESS && pCreateInfo != nullptr )
		{
			const VkFormat f = pCreateInfo->imageFormat;
			FrameGen::s_bBgra = ( f == VK_FORMAT_B8G8R8A8_UNORM || f == VK_FORMAT_B8G8R8A8_SRGB
			         || f == VK_FORMAT_B8G8R8A8_SNORM || f == VK_FORMAT_B8G8R8A8_USCALED );
			fprintf( stderr, "[fglayer] swapchain %ux%u fmt=%d bgra=%d\n",
				pCreateInfo->imageExtent.width, pCreateInfo->imageExtent.height, (int)f, (int)FrameGen::s_bBgra );
		}
		if ( res == VK_SUCCESS )
		{
			FrameGen::s_Present.swapchain = *pSwapchain;
			FrameGen::s_SwapchainImages[ *pSwapchain ].info = {
				pCreateInfo->imageExtent.width,
				pCreateInfo->imageExtent.height,
				pCreateInfo->imageFormat };
			fprintf( stderr, "[fglayer] swapchain %ux%u fmt=%d\n",
				pCreateInfo->imageExtent.width, pCreateInfo->imageExtent.height,
				(int)pCreateInfo->imageFormat );
			// 纹理必须在这里建：present 期间建 image 会卡死队列（B 源码踩过的坑）。
			// 但这里不连 sidecar —— 只有真正 present 的渲染进程才该占客户端槽位。
			FrameGen::EnsurePresentImage( dispatch, device,
				pCreateInfo->imageExtent.width, pCreateInfo->imageExtent.height,
				pCreateInfo->imageFormat );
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
