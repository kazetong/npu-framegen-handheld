// Vulkan 离线合成验证（SSBO 版）
// 读光流 dump(uint8 + 量化参数) + 双帧 img0/img1 (planar f32 [0,1])，跑 warp_fuse_ssbo.comp，输出 pred(planar f32)
//
// build: g++ -O2 -std=c++17 vk_fuse.cpp -lvulkan -o vk_fuse
// run:   ./vk_fuse <spv> <img0.raw> <img1.raw> <dump_prefix> <qparams> <out.raw> [W H]

#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <string>
#include <cmath>
#include <fstream>
#include <algorithm>
#include <chrono>

#define VKCK(x) do { VkResult r_=(x); if(r_!=VK_SUCCESS){ fprintf(stderr,"VK FAIL %s rc=%d line %d\n",#x,(int)r_,__LINE__); return 1;} } while(0)

static std::vector<char> readFile(const char* p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) { fprintf(stderr, "cannot open %s\n", p); return {}; }
  size_t n = (size_t)f.tellg();
  std::vector<char> v(n);
  f.seekg(0); f.read(v.data(), n);
  return v;
}

static std::vector<uint8_t> readBytes(const char* p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) { fprintf(stderr, "cannot open %s\n", p); return {}; }
  size_t n = (size_t)f.tellg();
  std::vector<uint8_t> v(n);
  f.seekg(0); f.read((char*)v.data(), n);
  return v;
}

struct Quant { float scale; int offset; };
static Quant g_q[8];
static int g_nq = 0;

static bool loadQparams(const char* p) {
  FILE* f = fopen(p, "r");
  if (!f) { fprintf(stderr, "cannot open qparams %s\n", p); return false; }
  float s; int o;
  while (fscanf(f, " %f %d", &s, &o) == 2 && g_nq < 8) { g_q[g_nq].scale = s; g_q[g_nq].offset = o; g_nq++; }
  fclose(f);
  return g_nq >= 7;
}

static VkInstance g_inst;
static VkPhysicalDevice g_pdev;
static VkDevice g_dev;
static VkQueue g_queue;
static uint32_t g_qfam;
static VkCommandPool g_pool;

static uint32_t findMemType(uint32_t bits, VkMemoryPropertyFlags props) {
  VkPhysicalDeviceMemoryProperties mp;
  vkGetPhysicalDeviceMemoryProperties(g_pdev, &mp);
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) return i;
  return 0xffffffff;
}

struct Buf { VkBuffer b = VK_NULL_HANDLE; VkDeviceMemory m = VK_NULL_HANDLE; VkDeviceSize size = 0; void* map = nullptr; };

static Buf makeBuf(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props) {
  Buf r; r.size = size;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = size; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  vkCreateBuffer(g_dev, &bi, nullptr, &r.b);
  VkMemoryRequirements mr; vkGetBufferMemoryRequirements(g_dev, r.b, &mr);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = mr.size;
  ai.memoryTypeIndex = findMemType(mr.memoryTypeBits, props);
  vkAllocateMemory(g_dev, &ai, nullptr, &r.m);
  vkBindBufferMemory(g_dev, r.b, r.m, 0);
  if (props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) vkMapMemory(g_dev, r.m, 0, VK_WHOLE_SIZE, 0, &r.map);
  return r;
}

static bool initVulkan() {
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_1;
  VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ci.pApplicationInfo = &app;
  VKCK(vkCreateInstance(&ci, nullptr, &g_inst));

  uint32_t np = 0; vkEnumeratePhysicalDevices(g_inst, &np, nullptr);
  if (!np) { fprintf(stderr, "no vulkan device\n"); return false; }
  std::vector<VkPhysicalDevice> pds(np);
  vkEnumeratePhysicalDevices(g_inst, &np, pds.data());
  g_pdev = pds[0];
  VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(g_pdev, &pp);
  fprintf(stderr, "device: %s (vulkan %u.%u.%u)\n", pp.deviceName,
          VK_VERSION_MAJOR(pp.apiVersion), VK_VERSION_MINOR(pp.apiVersion), VK_VERSION_PATCH(pp.apiVersion));

  uint32_t nqfm = 0; vkGetPhysicalDeviceQueueFamilyProperties(g_pdev, &nqfm, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(nqfm);
  vkGetPhysicalDeviceQueueFamilyProperties(g_pdev, &nqfm, qfs.data());
  g_qfam = 0;
  for (uint32_t i = 0; i < nqfm; i++) if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { g_qfam = i; break; }

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qi.queueFamilyIndex = g_qfam; qi.queueCount = 1; qi.pQueuePriorities = &prio;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qi;
  VKCK(vkCreateDevice(g_pdev, &dci, nullptr, &g_dev));
  vkGetDeviceQueue(g_dev, g_qfam, 0, &g_queue);

  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.queueFamilyIndex = g_qfam;
  VKCK(vkCreateCommandPool(g_dev, &pci, nullptr, &g_pool));
  return true;
}

static void dequant(const std::vector<uint8_t>& src, int ch, Quant q, size_t N, std::vector<float>& dst) {
  dst.resize(N * ch);
  for (size_t i = 0; i < N * ch && i < src.size(); i++)
    dst[i] = ((float)src[i] + (float)q.offset) * q.scale;
}

int main(int argc, char** argv) {
  if (argc < 7) {
    fprintf(stderr, "usage: %s <spv> <img0.raw> <img1.raw> <dump_prefix> <qparams> <out.raw> [W H] [iters]\n", argv[0]);
    return 1;
  }
  const char* spvPath = argv[1];
  const char* img0Path = argv[2];
  const char* img1Path = argv[3];
  const char* prefix = argv[4];
  const char* qpath = argv[5];
  const char* outPath = argv[6];
  int W = argc > 7 ? atoi(argv[7]) : 416;
  int H = argc > 8 ? atoi(argv[8]) : 240;
  int iters = argc > 9 ? atoi(argv[9]) : 1;
  size_t N = (size_t)W * H;

  if (!loadQparams(qpath)) return 1;
  Quant qflow0 = g_q[3], qflow1 = g_q[4], qmask = g_q[5], qresid = g_q[6];

  std::vector<uint8_t> r0 = readBytes(img0Path), r1 = readBytes(img1Path);
  if (r0.size() < N * 3 * 4 || r1.size() < N * 3 * 4) { fprintf(stderr, "img0/img1 too small\n"); return 1; }
  std::vector<float> img0(N * 3), img1(N * 3);
  memcpy(img0.data(), r0.data(), N * 3 * 4);
  memcpy(img1.data(), r1.data(), N * 3 * 4);

  std::string p(prefix);
  std::vector<uint8_t> d0 = readBytes((p + "_out0.bin").c_str());
  std::vector<uint8_t> d1 = readBytes((p + "_out1.bin").c_str());
  std::vector<uint8_t> d2 = readBytes((p + "_out2.bin").c_str());
  std::vector<uint8_t> d3 = readBytes((p + "_out3.bin").c_str());

  double sum = 0;
  for (size_t i = 0; i < N * 3; i++) sum += (double)img0[i] + (double)img1[i];
  float mean = (float)(sum / (double)(N * 6));
  printf("mean = %.6f, W=%d H=%d\n", mean, W, H);

  std::vector<float> a0(N * 3), a1(N * 3);
  for (size_t i = 0; i < N * 3; i++) { a0[i] = img0[i] - mean; a1[i] = img1[i] - mean; }

  std::vector<float> flow0, flow1, mask, resid;
  dequant(d0, 2, qflow0, N, flow0);
  dequant(d1, 2, qflow1, N, flow1);
  dequant(d2, 1, qmask, N, mask);
  dequant(d3, 3, qresid, N, resid);

  if (!initVulkan()) return 2;

  struct PC { float mean; int W; int H; } pc{mean, W, H};
  std::vector<VkDeviceSize> sizes = {
    (VkDeviceSize)N * 3 * 4, (VkDeviceSize)N * 3 * 4, (VkDeviceSize)N * 2 * 4,
    (VkDeviceSize)N * 2 * 4, (VkDeviceSize)N * 4, (VkDeviceSize)N * 3 * 4, (VkDeviceSize)N * 3 * 4
  };
  auto hostFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  std::vector<Buf> bufs(7);
  for (int i = 0; i < 7; i++) {
    VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bufs[i] = makeBuf(sizes[i], u, hostFlags);
  }
  memcpy(bufs[0].map, a0.data(), sizes[0]);
  memcpy(bufs[1].map, a1.data(), sizes[1]);
  memcpy(bufs[2].map, flow0.data(), sizes[2]);
  memcpy(bufs[3].map, flow1.data(), sizes[3]);
  memcpy(bufs[4].map, mask.data(), sizes[4]);
  memcpy(bufs[5].map, resid.data(), sizes[5]);
  memset(bufs[6].map, 0, sizes[6]);

  VkDescriptorSetLayoutBinding binds[7];
  for (int i = 0; i < 7; i++) { binds[i] = {}; binds[i].binding = i; binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; binds[i].descriptorCount = 1; binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
  VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dli.bindingCount = 7; dli.pBindings = binds;
  VkDescriptorSetLayout dsl;
  VKCK(vkCreateDescriptorSetLayout(g_dev, &dli, nullptr, &dsl));

  VkPushConstantRange pcr{};
  pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; pcr.offset = 0; pcr.size = sizeof(PC);
  VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pli.setLayoutCount = 1; pli.pSetLayouts = &dsl;
  pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
  VkPipelineLayout pl;
  VKCK(vkCreatePipelineLayout(g_dev, &pli, nullptr, &pl));

  std::vector<char> spv = readFile(spvPath);
  if (spv.empty()) return 3;
  VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  smi.codeSize = spv.size(); smi.pCode = (const uint32_t*)spv.data();
  VkShaderModule sm;
  VKCK(vkCreateShaderModule(g_dev, &smi, nullptr, &sm));

  VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpi.stage.module = sm; cpi.stage.pName = "main";
  cpi.layout = pl;
  VkPipeline pipe;
  VKCK(vkCreateComputePipelines(g_dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe));

  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 7};
  VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
  VkDescriptorPool dp;
  VKCK(vkCreateDescriptorPool(g_dev, &dpi, nullptr, &dp));

  VkDescriptorSetAllocateInfo dsa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  dsa.descriptorPool = dp; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &dsl;
  VkDescriptorSet ds;
  VKCK(vkAllocateDescriptorSets(g_dev, &dsa, &ds));

  VkDescriptorBufferInfo dbis[7];
  VkWriteDescriptorSet ws[7];
  for (int i = 0; i < 7; i++) {
    dbis[i] = {bufs[i].b, 0, VK_WHOLE_SIZE};
    ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    ws[i].dstSet = ds; ws[i].dstBinding = i; ws[i].descriptorCount = 1;
    ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; ws[i].pBufferInfo = &dbis[i];
  }
  vkUpdateDescriptorSets(g_dev, 7, ws, 0, nullptr);

  VkCommandBuffer cb;
  VkCommandBufferAllocateInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cbi.commandPool = g_pool; cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbi.commandBufferCount = 1;
  VKCK(vkAllocateCommandBuffers(g_dev, &cbi, &cb));

  for (int it = 0; it < (iters > 0 ? iters + 3 : 1); it++) {
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb, &bi);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
    vkCmdDispatch(cb, (W + 7) / 8, (H + 7) / 8, 1);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    vkEndCommandBuffer(cb);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;

    auto t0 = std::chrono::high_resolution_clock::now();
    VKCK(vkQueueSubmit(g_queue, 1, &si, VK_NULL_HANDLE));
    VKCK(vkQueueWaitIdle(g_queue));
    auto t1 = std::chrono::high_resolution_clock::now();
    if (it >= 3) {
      double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      printf("iter %d: %.3f ms (含 submit 开销)\n", it - 3, ms);
    }
  }

  std::vector<float> pred(N * 3);
  memcpy(pred.data(), bufs[6].map, N * 3 * 4);
  FILE* fo = fopen(outPath, "wb");
  fwrite(pred.data(), 4, N * 3, fo);
  fclose(fo);
  printf("saved %s (%zu floats), range [%.3f, %.3f]\n", outPath, N * 3,
         *std::min_element(pred.begin(), pred.end()), *std::max_element(pred.begin(), pred.end()));
  return 0;
}
