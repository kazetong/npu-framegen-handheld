// 端到端：NPU(HTP) 光流推理 -> GPU(Vulkan) warp+融合
//
// run: sudo LD_LIBRARY_PATH=<sdk lib>:/usr/lib64/vela-npu ADSP_LIBRARY_PATH=/usr/lib/rfsa/adsp \
//        ./e2e_fuse <ctx.bin> <libdir> <spv> <img0.raw> <img1.raw> <qparams> <out.raw> [W H] [iters]

#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cstdarg>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <linux/dma-buf.h>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <fstream>

#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"
#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpMem.h"

// ---------------- QNN ----------------
static QNN_INTERFACE_VER_TYPE Q{};
static QNN_SYSTEM_INTERFACE_VER_TYPE S{};
static Qnn_BackendHandle_t BE = nullptr;
static Qnn_DeviceHandle_t DV = nullptr;
typedef void* (*RAlloc)(int, uint32_t, int);
typedef int (*RFd)(void*);
static RAlloc rAlloc = nullptr;
static RFd rToFd = nullptr;

static double now_ms() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000.0 + t.tv_nsec / 1e6; }
#define QCK(x) do { Qnn_ErrorHandle_t e_=(x); if(e_!=QNN_SUCCESS){ fprintf(stderr,"QNN FAIL %s rc 0x%lx line %d\n",#x,(unsigned long)e_,__LINE__); exit(10);} } while(0)

static void openQnn(const char* libdir) {
  std::string d(libdir);
  void* hs = dlopen((d + "/libQnnSystem.so").c_str(), RTLD_NOW | RTLD_LOCAL);
  void* hb = dlopen((d + "/libQnnHtp.so").c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_GLOBAL);
  void* hr = dlopen((d + "/libcdsprpc.so").c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (!hs || !hb || !hr) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); exit(11); }
  typedef Qnn_ErrorHandle_t (*SysProv)(const QnnSystemInterface_t***, uint32_t*);
  typedef Qnn_ErrorHandle_t (*Prov)(const QnnInterface_t***, uint32_t*);
  const QnnSystemInterface_t** sp = nullptr;
  const QnnInterface_t** ip = nullptr;
  uint32_t ns = 0, ni = 0;
  QCK(((SysProv)dlsym(hs, "QnnSystemInterface_getProviders"))(&sp, &ns));
  QCK(((Prov)dlsym(hb, "QnnInterface_getProviders"))(&ip, &ni));
  S = sp[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
  Q = ip[0]->QNN_INTERFACE_VER_NAME;
  static Qnn_LogHandle_t gLog = nullptr;
  Q.logCreate([](const char* fmt, QnnLog_Level_t lv, uint64_t, va_list a) {
    if ((unsigned)lv > 2) return;
    fprintf(stderr, "[QNN%u] ", (unsigned)lv); vfprintf(stderr, fmt, a);
    size_t L = strlen(fmt); if (!L || fmt[L - 1] != '\n') fputc('\n', stderr);
  }, QNN_LOG_LEVEL_WARN, &gLog);
  QCK(Q.backendCreate(gLog, nullptr, &BE));
  QCK(Q.deviceCreate(nullptr, nullptr, &DV));
  rAlloc = (RAlloc)dlsym(hr, "rpcmem_alloc");
  rToFd = (RFd)dlsym(hr, "rpcmem_to_fd");
}

struct QBuf { void* map = nullptr; int fd = -1; uint64_t size = 0; };
static void bufSync(const QBuf& b, bool start, bool write) {
  struct dma_buf_sync s; memset(&s, 0, sizeof s);
  if (start) { s.flags = DMA_BUF_SYNC_START | (write ? DMA_BUF_SYNC_WRITE : DMA_BUF_SYNC_READ); ioctl(b.fd, DMA_BUF_IOCTL_SYNC, &s); }
  else { s.flags = DMA_BUF_SYNC_END | (write ? DMA_BUF_SYNC_WRITE : DMA_BUF_SYNC_READ); ioctl(b.fd, DMA_BUF_IOCTL_SYNC, &s); }
}
static QBuf allocQBuf(uint64_t size) {
  QBuf b; b.size = (size + 4095) & ~4095ull;
  void* p = rAlloc(25, 1, (int)b.size);
  b.fd = rToFd(p);
  b.map = mmap(nullptr, b.size, PROT_READ | PROT_WRITE, MAP_SHARED, b.fd, 0);
  return b;
}

static bool isV2(const Qnn_Tensor_t& t) { return t.version == QNN_TENSOR_VERSION_2; }
static uint32_t tRank(const Qnn_Tensor_t& t) { return isV2(t) ? t.v2.rank : t.v1.rank; }
static const uint32_t* tDims(const Qnn_Tensor_t& t) { return isV2(t) ? t.v2.dimensions : t.v1.dimensions; }
static Qnn_DataType_t tDtype(const Qnn_Tensor_t& t) { return isV2(t) ? t.v2.dataType : t.v1.dataType; }
static void tSetMem(Qnn_Tensor_t& t, Qnn_MemHandle_t mh) {
  if (isV2(t)) { t.v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE; t.v2.memHandle = mh; }
  else { t.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE; t.v1.memHandle = mh; }
}
static int dtypeBytes(Qnn_DataType_t d) {
  unsigned x = (unsigned)d & 0xff; int bits = ((x >> 4) & 0xf) * 10 + (x & 0xf);
  return bits >= 8 ? bits / 8 : 1;
}
static uint64_t tensorBytes(const Qnn_Tensor_t& t) {
  uint64_t n = dtypeBytes(tDtype(t));
  for (uint32_t k = 0; k < tRank(t); k++) n *= tDims(t)[k];
  return n;
}

// ---------------- Vulkan ----------------
static VkInstance g_inst;
static VkPhysicalDevice g_pdev;
static VkDevice g_dev;
static VkQueue g_queue;
static uint32_t g_qfam;
static VkCommandPool g_pool;
static VkPipeline g_pipe;
static VkPipelineLayout g_pl;
static VkDescriptorSet g_ds;
static VkCommandBuffer g_cb;
static VkBuffer g_vk[7];
static void* g_vkmap[7];

#define VKCK(x) do { VkResult r_=(x); if(r_!=VK_SUCCESS){ fprintf(stderr,"VK FAIL %s rc=%d line %d\n",#x,(int)r_,__LINE__); exit(20);} } while(0)

static std::vector<char> readFileSpv(const char* p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) { fprintf(stderr, "cannot open %s\n", p); exit(21); }
  size_t n = (size_t)f.tellg();
  std::vector<char> v(n);
  f.seekg(0); f.read(v.data(), n);
  return v;
}

static uint32_t findMemType(uint32_t bits, VkMemoryPropertyFlags props) {
  VkPhysicalDeviceMemoryProperties mp;
  vkGetPhysicalDeviceMemoryProperties(g_pdev, &mp);
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
    if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) return i;
  return 0xffffffff;
}

static void initVulkan(const char* spvPath, int W, int H) {
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_1;
  VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ci.pApplicationInfo = &app;
  VKCK(vkCreateInstance(&ci, nullptr, &g_inst));
  uint32_t np = 0; vkEnumeratePhysicalDevices(g_inst, &np, nullptr);
  std::vector<VkPhysicalDevice> pds(np);
  vkEnumeratePhysicalDevices(g_inst, &np, pds.data());
  g_pdev = pds[0];
  uint32_t nqfm = 0; vkGetPhysicalDeviceQueueFamilyProperties(g_pdev, &nqfm, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(nqfm);
  vkGetPhysicalDeviceQueueFamilyProperties(g_pdev, &nqfm, qfs.data());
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

  size_t N = (size_t)W * H;
  VkDeviceSize sizes[7] = {
    (VkDeviceSize)N * 3 * 4, (VkDeviceSize)N * 3 * 4, (VkDeviceSize)N * 2 * 4,
    (VkDeviceSize)N * 2 * 4, (VkDeviceSize)N * 4, (VkDeviceSize)N * 3 * 4, (VkDeviceSize)N * 3 * 4
  };
  for (int i = 0; i < 7; i++) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = sizes[i]; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VKCK(vkCreateBuffer(g_dev, &bi, nullptr, &g_vk[i]));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(g_dev, g_vk[i], &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = findMemType(mr.memoryTypeBits,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkDeviceMemory mem;
    VKCK(vkAllocateMemory(g_dev, &ai, nullptr, &mem));
    VKCK(vkBindBufferMemory(g_dev, g_vk[i], mem, 0));
    VKCK(vkMapMemory(g_dev, mem, 0, VK_WHOLE_SIZE, 0, &g_vkmap[i]));
  }

  VkDescriptorSetLayoutBinding binds[7];
  for (int i = 0; i < 7; i++) {
    binds[i] = {}; binds[i].binding = i;
    binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[i].descriptorCount = 1; binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dli.bindingCount = 7; dli.pBindings = binds;
  VkDescriptorSetLayout dsl;
  VKCK(vkCreateDescriptorSetLayout(g_dev, &dli, nullptr, &dsl));

  VkPushConstantRange pcr{};
  pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; pcr.size = 12;
  VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pli.setLayoutCount = 1; pli.pSetLayouts = &dsl;
  pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
  VKCK(vkCreatePipelineLayout(g_dev, &pli, nullptr, &g_pl));

  std::vector<char> spv = readFileSpv(spvPath);
  VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  smi.codeSize = spv.size(); smi.pCode = (const uint32_t*)spv.data();
  VkShaderModule sm;
  VKCK(vkCreateShaderModule(g_dev, &smi, nullptr, &sm));
  VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpi.stage.module = sm; cpi.stage.pName = "main"; cpi.layout = g_pl;
  VKCK(vkCreateComputePipelines(g_dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &g_pipe));

  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 7};
  VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
  VkDescriptorPool dp;
  VKCK(vkCreateDescriptorPool(g_dev, &dpi, nullptr, &dp));
  VkDescriptorSetAllocateInfo dsa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  dsa.descriptorPool = dp; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &dsl;
  VKCK(vkAllocateDescriptorSets(g_dev, &dsa, &g_ds));
  VkDescriptorBufferInfo dbis[7]; VkWriteDescriptorSet ws[7];
  for (int i = 0; i < 7; i++) {
    dbis[i] = {g_vk[i], 0, VK_WHOLE_SIZE};
    ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    ws[i].dstSet = g_ds; ws[i].dstBinding = i; ws[i].descriptorCount = 1;
    ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; ws[i].pBufferInfo = &dbis[i];
  }
  vkUpdateDescriptorSets(g_dev, 7, ws, 0, nullptr);

  VkCommandBufferAllocateInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cbi.commandPool = g_pool; cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbi.commandBufferCount = 1;
  VKCK(vkAllocateCommandBuffers(g_dev, &cbi, &g_cb));
}

static void runFuse(int W, int H, float mean) {
  struct PC { float mean; int W; int H; } pc{mean, W, H};
  vkResetCommandBuffer(g_cb, 0);
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(g_cb, &bi);
  vkCmdBindPipeline(g_cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipe);
  vkCmdBindDescriptorSets(g_cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl, 0, 1, &g_ds, 0, nullptr);
  vkCmdPushConstants(g_cb, g_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
  vkCmdDispatch(g_cb, (W + 7) / 8, (H + 7) / 8, 1);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  vkCmdPipelineBarrier(g_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                       0, 1, &mb, 0, nullptr, 0, nullptr);
  vkEndCommandBuffer(g_cb);
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1; si.pCommandBuffers = &g_cb;
  VKCK(vkQueueSubmit(g_queue, 1, &si, VK_NULL_HANDLE));
  VKCK(vkQueueWaitIdle(g_queue));
}

// ---------------- main ----------------
int main(int argc, char** argv) {
  if (argc < 8) {
    fprintf(stderr, "usage: %s <ctx.bin> <libdir> <spv> <img0.raw> <img1.raw> <qparams> <out.raw> [W H] [iters]\n", argv[0]);
    return 1;
  }
  const char* ctxPath = argv[1]; const char* libdir = argv[2]; const char* spvPath = argv[3];
  const char* img0Path = argv[4]; const char* img1Path = argv[5];
  const char* qpath = argv[6]; const char* outPath = argv[7];
  int W = argc > 8 ? atoi(argv[8]) : 416;
  int H = argc > 9 ? atoi(argv[9]) : 240;
  int iters = argc > 10 ? atoi(argv[10]) : 5;
  size_t N = (size_t)W * H;

  setenv("ADSP_LIBRARY_PATH", "/usr/lib/rfsa/adsp", 1);
  openQnn(libdir); 

  float qs[8]; int qo[8]; int nq = 0;
  { FILE* f = fopen(qpath, "r"); while (nq < 8 && fscanf(f, " %f %d", &qs[nq], &qo[nq]) == 2) nq++; fclose(f); }
  if (nq < 7) { fprintf(stderr, "qparams short\n"); return 1; }

  std::vector<float> img0(N * 3), img1(N * 3);
  { FILE* f = fopen(img0Path, "rb"); fread(img0.data(), 4, N * 3, f); fclose(f); }
  { FILE* f = fopen(img1Path, "rb"); fread(img1.data(), 4, N * 3, f); fclose(f); }
  double sum = 0;
  for (size_t i = 0; i < N * 3; i++) sum += (double)img0[i] + (double)img1[i];
  float mean = (float)(sum / (double)(N * 6));

  std::vector<uint8_t> bin;
  { FILE* f = fopen(ctxPath, "rb"); fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    bin.resize((size_t)sz); fread(bin.data(), 1, sz, f); fclose(f); }

  QnnSystemContext_Handle_t sc = nullptr;
  QCK(S.systemContextCreate(&sc));
  const QnnSystemContext_BinaryInfo_t* bi = nullptr; Qnn_ContextBinarySize_t bis = 0;
  QCK(S.systemContextGetBinaryInfo(sc, bin.data(), (Qnn_ContextBinarySize_t)bin.size(), &bi, &bis));
  const QnnSystemContext_GraphInfo_t* gi =
    bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1 ? bi->contextBinaryInfoV1.graphs
    : bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2 ? bi->contextBinaryInfoV2.graphs
    : bi->contextBinaryInfoV3.graphs;
  const char* gname; const Qnn_Tensor_t* gin; const Qnn_Tensor_t* gout; uint32_t nIn, nOut;
  if (gi->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) {
    gname = gi->graphInfoV1.graphName; gin = gi->graphInfoV1.graphInputs; nIn = gi->graphInfoV1.numGraphInputs;
    gout = gi->graphInfoV1.graphOutputs; nOut = gi->graphInfoV1.numGraphOutputs;
  } else if (gi->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) {
    gname = gi->graphInfoV2.graphName; gin = gi->graphInfoV2.graphInputs; nIn = gi->graphInfoV2.numGraphInputs;
    gout = gi->graphInfoV2.graphOutputs; nOut = gi->graphInfoV2.numGraphOutputs;
  } else {
    gname = gi->graphInfoV3.graphName; gin = gi->graphInfoV3.graphInputs; nIn = gi->graphInfoV3.numGraphInputs;
    gout = gi->graphInfoV3.graphOutputs; nOut = gi->graphInfoV3.numGraphOutputs;
  }
  printf("graph %s inputs=%u outputs=%u\n", gname, nIn, nOut);

  Qnn_ContextHandle_t ctx = nullptr;
  QCK(Q.contextCreateFromBinary(BE, DV, nullptr, bin.data(), (Qnn_ContextBinarySize_t)bin.size(), &ctx, nullptr));
  Qnn_GraphHandle_t gh = nullptr;
  QCK(Q.graphRetrieve(ctx, gname, &gh));

  std::vector<Qnn_Tensor_t> inT(gin, gin + nIn), outT(gout, gout + nOut);
  std::vector<QBuf> inB(nIn), outB(nOut);
  std::vector<Qnn_MemHandle_t> inM(nIn, nullptr), outM(nOut, nullptr);
  for (uint32_t i = 0; i < nIn; i++) {
    inB[i] = allocQBuf(tensorBytes(gin[i]));
    Qnn_MemDescriptor_t md = QNN_MEM_DESCRIPTOR_INIT;
    md.memShape.numDim = tRank(gin[i]); md.memShape.dimSize = (uint32_t*)tDims(gin[i]);
    md.dataType = tDtype(gin[i]);
    QnnMemHtp_Descriptor_t hd; memset(&hd, 0, sizeof hd);
    hd.type = QNN_HTP_MEM_SHARED_BUFFER; hd.size = inB[i].size;
    hd.sharedBufferConfig.fd = inB[i].fd;
    md.memType = QNN_MEM_TYPE_CUSTOM; md.customInfo = &hd;
    QCK(Q.memRegister(ctx, &md, 1, &inM[i]));
    tSetMem(inT[i], inM[i]);
  }
  for (uint32_t i = 0; i < nOut; i++) {
    outB[i] = allocQBuf(tensorBytes(gout[i]));
    Qnn_MemDescriptor_t md = QNN_MEM_DESCRIPTOR_INIT;
    md.memShape.numDim = tRank(gout[i]); md.memShape.dimSize = (uint32_t*)tDims(gout[i]);
    md.dataType = tDtype(gout[i]);
    QnnMemHtp_Descriptor_t hd; memset(&hd, 0, sizeof hd);
    hd.type = QNN_HTP_MEM_SHARED_BUFFER; hd.size = outB[i].size;
    hd.sharedBufferConfig.fd = outB[i].fd;
    md.memType = QNN_MEM_TYPE_CUSTOM; md.customInfo = &hd;
    QCK(Q.memRegister(ctx, &md, 1, &outM[i]));
    tSetMem(outT[i], outM[i]);
  }

  initVulkan(spvPath, W, H);

  // 量化输入
  // 模型输入是 NHWC (1,H,W,C)，src 是 planar NCHW，需要重排
  auto quantizeNHWC = [&](QBuf& dst, const float* src, int ch, float sc, int of) {
    bufSync(dst, true, true);
    uint8_t* d = (uint8_t*)dst.map;
    bool planar = getenv("PLANAR_IN") != nullptr;
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++)
        for (int c = 0; c < ch; c++) {
          float v0 = src[(size_t)c * N + (size_t)y * W + x];
          int v = (int)lround(v0 / sc) + of;
          size_t pos = planar ? ((size_t)c * N + (size_t)y * W + x) : (((size_t)y * W + x) * ch + c);
          d[pos] = (uint8_t)std::max(0, std::min(255, v));
        }
    bufSync(dst, false, true);
  };
  quantizeNHWC(inB[0], img0.data(), 3, qs[0], qo[0]);
  quantizeNHWC(inB[1], img1.data(), 3, qs[1], qo[1]);
  {
    // embt 是 1x1x1x1，只写 1 个元素
    bufSync(inB[2], true, true);
    float emb = 0.5f;
    int v = (int)lround(emb / qs[2]) + qo[2];
    ((uint8_t*)inB[2].map)[0] = (uint8_t)std::max(0, std::min(255, v));
    bufSync(inB[2], false, true);
  }

  // 拷贝 img0/img1 到 Vulkan（减均值）
  float* vkimg0 = (float*)g_vkmap[0], *vkimg1 = (float*)g_vkmap[1];
  for (size_t i = 0; i < N * 3; i++) { vkimg0[i] = img0[i] - mean; vkimg1[i] = img1[i] - mean; }

  double npuSum = 0, gpuSum = 0; int cnt = 0;
  for (int it = 0; it < iters + 3; it++) {
    double t0 = now_ms();
    Qnn_ErrorHandle_t e = Q.graphExecute(gh, inT.data(), nIn, outT.data(), nOut, nullptr, nullptr);
    if (e != QNN_SUCCESS) { fprintf(stderr, "graphExecute rc 0x%lx\n", (unsigned long)e); return 5; }
    double t1 = now_ms();

    // 光流输出反量化到 Vulkan buffer
    float* vf0 = (float*)g_vkmap[2], *vf1 = (float*)g_vkmap[3], *vm = (float*)g_vkmap[4], *vr = (float*)g_vkmap[5];
    const uint8_t* of0 = (const uint8_t*)outB[0].map;
    const uint8_t* of1 = (const uint8_t*)outB[1].map;
    const uint8_t* om = (const uint8_t*)outB[2].map;
    const uint8_t* orr = (const uint8_t*)outB[3].map;
    for (size_t i = 0; i < N * 2; i++) { vf0[i] = ((float)of0[i] + qo[3]) * qs[3]; vf1[i] = ((float)of1[i] + qo[4]) * qs[4]; }
    for (size_t i = 0; i < N; i++) vm[i] = ((float)om[i] + qo[5]) * qs[5];
    for (size_t i = 0; i < N * 3; i++) vr[i] = ((float)orr[i] + qo[6]) * qs[6];
    double t2 = now_ms();

    runFuse(W, H, mean);
    double t3 = now_ms();

    if (it >= 3) {
      npuSum += t1 - t0; gpuSum += t3 - t2; cnt++;
      printf("iter %d: NPU %.2f ms, 反量化 %.2f ms, GPU %.2f ms, 总计 %.2f ms\n",
             it - 3, t1 - t0, t2 - t1, t3 - t2, t3 - t0);
    }
  }
  printf("平均: NPU %.2f ms, GPU %.2f ms, 总计 %.2f ms\n", npuSum / cnt, gpuSum / cnt, (npuSum + gpuSum) / cnt);

  float* outp = (float*)g_vkmap[6];
  FILE* fo = fopen(outPath, "wb");
  fwrite(outp, 4, N * 3, fo);
  fclose(fo);
  printf("saved %s\n", outPath);
  return 0;
}
