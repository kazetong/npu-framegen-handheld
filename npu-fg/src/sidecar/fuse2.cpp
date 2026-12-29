#include "fuse2.hpp"

#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <vector>
#include <fstream>
#include <ctime>

namespace Fuse {

namespace {

// 与 warp_fuse_rgba2.comp 的 push constant 布局一一对应
struct PC { int W, H, stride, mw, mh; float qf0s; int qf0o; float qf1s; int qf1o;
            float qms; float qrs; int qro; float flowSign; float bias; float gain; int maskInv; };

VkInstance       g_inst   = VK_NULL_HANDLE;
VkPhysicalDevice g_pdev   = VK_NULL_HANDLE;
VkDevice         g_dev    = VK_NULL_HANDLE;
VkQueue          g_queue  = VK_NULL_HANDLE;
uint32_t         g_qfam   = 0;
VkCommandPool    g_pool   = VK_NULL_HANDLE;
VkCommandBuffer  g_cmd    = VK_NULL_HANDLE;
VkPipeline       g_pipe   = VK_NULL_HANDLE;
VkPipelineLayout g_pl     = VK_NULL_HANDLE;
VkDescriptorSet  g_ds     = VK_NULL_HANDLE;

// 7 个 SSBO：img0, img1, flow0, flow1, mask, resid, out
VkBuffer         g_buf[ 7 ]  = {};
VkDeviceMemory   g_mem[ 7 ]  = {};
void            *g_map[ 7 ]  = {};
VkDeviceSize     g_size[ 7 ] = {};

int  g_maxW = 0, g_maxH = 0;      // 图像最大尺寸
int  g_maxMW = 0, g_maxMH = 0;    // 光流模型最大尺寸
double g_lastMs = 0;

#define VKCK( x ) do { VkResult r_ = ( x ); if ( r_ != VK_SUCCESS ) { \
	fprintf( stderr, "[fuse] VK FAIL %s rc=%d line %d\n", #x, (int)r_, __LINE__ ); return false; } } while ( 0 )

double now_ms()
{
	struct timespec t;
	clock_gettime( CLOCK_MONOTONIC, &t );
	return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}

std::vector<char> readFile( const char *p )
{
	std::ifstream f( p, std::ios::binary | std::ios::ate );
	if ( !f )
		return {};
	size_t n = (size_t)f.tellg();
	std::vector<char> v( n );
	f.seekg( 0 );
	f.read( v.data(), n );
	return v;
}

uint32_t findMemType( uint32_t bits, VkMemoryPropertyFlags props )
{
	VkPhysicalDeviceMemoryProperties mp;
	vkGetPhysicalDeviceMemoryProperties( g_pdev, &mp );
	for ( uint32_t i = 0; i < mp.memoryTypeCount; i++ )
		if ( ( bits & ( 1u << i ) ) && ( mp.memoryTypes[ i ].propertyFlags & props ) == props )
			return i;
	return 0xffffffffu;
}

bool makeBuf( int idx, VkDeviceSize size )
{
	if ( g_size[ idx ] >= size && g_buf[ idx ] != VK_NULL_HANDLE )
		return true;   // 已有足够大的

	if ( g_buf[ idx ] != VK_NULL_HANDLE )
	{
		vkDestroyBuffer( g_dev, g_buf[ idx ], nullptr );
		vkFreeMemory( g_dev, g_mem[ idx ], nullptr );
	}

	VkBufferCreateInfo bci{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bci.size = size;
	bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
	VKCK( vkCreateBuffer( g_dev, &bci, nullptr, &g_buf[ idx ] ) );

	VkMemoryRequirements mr;
	vkGetBufferMemoryRequirements( g_dev, g_buf[ idx ], &mr );
	VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
	mai.allocationSize = mr.size;
	mai.memoryTypeIndex = findMemType( mr.memoryTypeBits,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT );

	VKCK( vkAllocateMemory( g_dev, &mai, nullptr, &g_mem[ idx ] ) );
	VKCK( vkBindBufferMemory( g_dev, g_buf[ idx ], g_mem[ idx ], 0 ) );
	VKCK( vkMapMemory( g_dev, g_mem[ idx ], 0, VK_WHOLE_SIZE, 0, &g_map[ idx ] ) );

	g_size[ idx ] = size;
	return true;
}

}  // namespace

bool Init( const char *pszSpv, int maxW, int maxH, int maxMW, int maxMH )
{
	g_maxW = maxW;
	g_maxH = maxH;
	g_maxMW = maxMW;
	g_maxMH = maxMH;

	VkApplicationInfo ai{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
	ai.apiVersion = VK_API_VERSION_1_1;
	VkInstanceCreateInfo ici{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
	ici.pApplicationInfo = &ai;
	VKCK( vkCreateInstance( &ici, nullptr, &g_inst ) );

	uint32_t np = 0;
	vkEnumeratePhysicalDevices( g_inst, &np, nullptr );
	if ( np == 0 )
	{
		fprintf( stderr, "[fuse] no vulkan device\n" );
		return false;
	}
	std::vector<VkPhysicalDevice> pds( np );
	vkEnumeratePhysicalDevices( g_inst, &np, pds.data() );
	g_pdev = pds[ 0 ];

	uint32_t nqf = 0;
	vkGetPhysicalDeviceQueueFamilyProperties( g_pdev, &nqf, nullptr );
	std::vector<VkQueueFamilyProperties> qfs( nqf );
	vkGetPhysicalDeviceQueueFamilyProperties( g_pdev, &nqf, qfs.data() );
	for ( uint32_t i = 0; i < nqf; i++ )
		if ( qfs[ i ].queueFlags & VK_QUEUE_COMPUTE_BIT ) { g_qfam = i; break; }

	float prio = 1.0f;
	VkDeviceQueueCreateInfo qci{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
	qci.queueFamilyIndex = g_qfam;
	qci.queueCount = 1;
	qci.pQueuePriorities = &prio;
	VkDeviceCreateInfo dci{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
	dci.queueCreateInfoCount = 1;
	dci.pQueueCreateInfos = &qci;
	VKCK( vkCreateDevice( g_pdev, &dci, nullptr, &g_dev ) );
	vkGetDeviceQueue( g_dev, g_qfam, 0, &g_queue );

	VkCommandPoolCreateInfo pci{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
	pci.queueFamilyIndex = g_qfam;
	pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	VKCK( vkCreateCommandPool( g_dev, &pci, nullptr, &g_pool ) );

	VkCommandBufferAllocateInfo cbai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
	cbai.commandPool = g_pool;
	cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	cbai.commandBufferCount = 1;
	VKCK( vkAllocateCommandBuffers( g_dev, &cbai, &g_cmd ) );

	// 描述符布局：7 个 SSBO
	VkDescriptorSetLayoutBinding binds[ 7 ];
	for ( int i = 0; i < 7; i++ )
	{
		binds[ i ] = {};
		binds[ i ].binding = i;
		binds[ i ].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
		binds[ i ].descriptorCount = 1;
		binds[ i ].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
	}
	VkDescriptorSetLayoutCreateInfo dli{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	dli.bindingCount = 7;
	dli.pBindings = binds;
	VkDescriptorSetLayout dsl;
	VKCK( vkCreateDescriptorSetLayout( g_dev, &dli, nullptr, &dsl ) );

	// push constants 的布局在文件顶部定义（Run 与 Init 共用）
	VkPushConstantRange pcr{};
	pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
	pcr.size = sizeof( PC );
	VkPipelineLayoutCreateInfo pli{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	pli.setLayoutCount = 1;
	pli.pSetLayouts = &dsl;
	pli.pushConstantRangeCount = 1;
	pli.pPushConstantRanges = &pcr;
	VKCK( vkCreatePipelineLayout( g_dev, &pli, nullptr, &g_pl ) );

	std::vector<char> spv = readFile( pszSpv );
	if ( spv.empty() )
	{
		fprintf( stderr, "[fuse] cannot read %s\n", pszSpv );
		return false;
	}
	VkShaderModuleCreateInfo smi{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
	smi.codeSize = spv.size();
	smi.pCode = (const uint32_t *)spv.data();
	VkShaderModule sm;
	VKCK( vkCreateShaderModule( g_dev, &smi, nullptr, &sm ) );

	VkComputePipelineCreateInfo cpci{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
	cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
	cpci.stage.module = sm;
	cpci.stage.pName = "main";
	cpci.layout = g_pl;
	VKCK( vkCreateComputePipelines( g_dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &g_pipe ) );

	VkDescriptorPoolSize dps{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 7 };
	VkDescriptorPoolCreateInfo dpci{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	dpci.maxSets = 1;
	dpci.poolSizeCount = 1;
	dpci.pPoolSizes = &dps;
	VkDescriptorPool dp;
	VKCK( vkCreateDescriptorPool( g_dev, &dpci, nullptr, &dp ) );
	VkDescriptorSetAllocateInfo dsai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	dsai.descriptorPool = dp;
	dsai.descriptorSetCount = 1;
	dsai.pSetLayouts = &dsl;
	VKCK( vkAllocateDescriptorSets( g_dev, &dsai, &g_ds ) );

	// 预分配 buffer：img/out 按图像尺寸，flow/mask/resid 按模型尺寸
	const VkDeviceSize IMN = (VkDeviceSize)maxW * maxH;
	const VkDeviceSize FMN = (VkDeviceSize)maxMW * maxMH;
	if ( !makeBuf( 0, IMN * 4 ) || !makeBuf( 1, IMN * 4 ) ||
	     !makeBuf( 2, FMN * 2 ) || !makeBuf( 3, FMN * 2 ) ||
	     !makeBuf( 4, FMN ) || !makeBuf( 5, FMN * 3 ) || !makeBuf( 6, IMN * 4 ) )
		return false;

	VkDescriptorBufferInfo bi[ 7 ];
	VkWriteDescriptorSet wds[ 7 ];
	for ( int i = 0; i < 7; i++ )
	{
		bi[ i ] = { g_buf[ i ], 0, VK_WHOLE_SIZE };
		wds[ i ] = {};
		wds[ i ].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		wds[ i ].dstSet = g_ds;
		wds[ i ].dstBinding = i;
		wds[ i ].descriptorCount = 1;
		wds[ i ].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
		wds[ i ].pBufferInfo = &bi[ i ];
	}
	vkUpdateDescriptorSets( g_dev, 7, wds, 0, nullptr );

	fprintf( stderr, "[fuse] initialized (%dx%d max)\n", maxW, maxH );
	return true;
}

bool Run( const uint8_t *pImg0, const uint8_t *pImg1, int W, int H, int stridePx,
          const uint8_t *pFlow0, const uint8_t *pFlow1, const uint8_t *pMask, const uint8_t *pResid,
          int modelW, int modelH,
          float qf0s, int qf0o, float qf1s, int qf1o,
          float qms, float qrs, int qro,
          float flowSign, float bias, float gain, int maskInv )
{
	if ( modelW <= 0 || modelH <= 0 || modelW > g_maxMW || modelH > g_maxMH )
	{
		fprintf( stderr, "[fuse] model %dx%d > max %dx%d, skip\n", modelW, modelH, g_maxMW, g_maxMH );
		return false;
	}
	if ( pImg0 == nullptr || pImg1 == nullptr || pFlow0 == nullptr || pFlow1 == nullptr
	     || pMask == nullptr || pResid == nullptr )
	{
		fprintf( stderr, "[fuse] null input, skip\n" );
		return false;
	}
	if ( W <= 0 || H <= 0 || W > g_maxW || H > g_maxH )
	{
		fprintf( stderr, "[fuse] size mismatch W=%d H=%d max=%dx%d\n", W, H, g_maxW, g_maxH );
		return false;
	}

	const size_t MN = (size_t)W * H;

	// 按 stride 紧凑化：源图可能有 padding（stridePx > W）
	{
		uint32_t *dst0 = (uint32_t *)g_map[ 0 ];
		uint32_t *dst1 = (uint32_t *)g_map[ 1 ];
		const uint32_t *src0 = (const uint32_t *)pImg0;
		const uint32_t *src1 = (const uint32_t *)pImg1;
		if ( stridePx == W )
		{
			memcpy( dst0, src0, MN * 4 );
			memcpy( dst1, src1, MN * 4 );
		}
		else
		{
			for ( int y = 0; y < H; y++ )
			{
				memcpy( dst0 + (size_t)y * W, src0 + (size_t)y * stridePx, (size_t)W * 4 );
				memcpy( dst1 + (size_t)y * W, src1 + (size_t)y * stridePx, (size_t)W * 4 );
			}
		}
		stridePx = W;
	}
	memcpy( g_map[ 2 ], pFlow0, (size_t)modelW * modelH * 2 );
	memcpy( g_map[ 3 ], pFlow1, (size_t)modelW * modelH * 2 );
	memcpy( g_map[ 4 ], pMask, (size_t)modelW * modelH );
	memcpy( g_map[ 5 ], pResid, (size_t)modelW * modelH * 3 );

	PC pc{ W, H, stridePx, modelW, modelH, qf0s, qf0o, qf1s, qf1o, qms, qrs, qro,
	       flowSign, bias, gain, maskInv };

	double t0 = now_ms();

	VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkResetCommandBuffer( g_cmd, 0 );
	vkBeginCommandBuffer( g_cmd, &bi );
	vkCmdBindPipeline( g_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipe );
	vkCmdBindDescriptorSets( g_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl, 0, 1, &g_ds, 0, nullptr );
	vkCmdPushConstants( g_cmd, g_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof( pc ), &pc );
	vkCmdDispatch( g_cmd, ( W + 7 ) / 8, ( H + 7 ) / 8, 1 );

	VkMemoryBarrier mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
	mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
	mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
	vkCmdPipelineBarrier( g_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
		0, 1, &mb, 0, nullptr, 0, nullptr );
	vkEndCommandBuffer( g_cmd );

	VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
	si.commandBufferCount = 1;
	si.pCommandBuffers = &g_cmd;
	if ( vkQueueSubmit( g_queue, 1, &si, VK_NULL_HANDLE ) != VK_SUCCESS )
		return false;
	if ( vkQueueWaitIdle( g_queue ) != VK_SUCCESS )
		return false;

	g_lastMs = now_ms() - t0;
	return true;
}

const uint8_t *OutPtr()
{
	return (const uint8_t *)g_map[ 6 ];
}

double LastMs()
{
	return g_lastMs;
}

void Shutdown()
{
	if ( g_dev != VK_NULL_HANDLE )
		vkDeviceWaitIdle( g_dev );
}

}  // namespace Fuse
