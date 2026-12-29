// gamescope framegen sidecar v2（2026-12-01）：synth2c 单图光流 + CPU warp 平均合成
//
// 与 v1（208x112、4 张量输出、GPU fuse）的区别：
//   * 模型换成 240x416 6 通道单输入（prev RGB → ch0-2，cur RGB → ch3-5）
//   * 只跑一次 graphExecute，只有一个输出 [1,240,416,2]（flow，NHWC uint8）
//   * 合成不再丢给 GPU：直接在 416x240 模型分辨率上 CPU warp 两帧再平均
//     （等价 fair_720.py 的 wa=a(x+flow)、wb=b(x-flow)，out=(wa+wb)/2）
//   * 回复 5 个 fd：4 个 dup(fused) + 1 个 fused，层固定取 fds[4]
//     （层的判定是 hasFused && nf>=5 && rep.seq > 上次显示的 seq）
//
// 量化参数不再依赖外部 qparams 文件：直接从 QNN 张量元数据里取
// （real = scale * (q + offset)），模型重训/重新校准后本程序不用改。
//
// 协议：unix stream + SCM_RIGHTS；FgRequest 28B / FgReply 24B，与层严格一致。

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cstdarg>
#include <cerrno>
#include <unistd.h>
#include <poll.h>
#include <sys/stat.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <dirent.h>
#include <linux/dma-buf.h>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <atomic>
#include <thread>
#include <mutex>
#include <chrono>

#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"
#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpGraph.h"
#include "HTP/QnnHtpGraph.h"
#include "HTP/QnnHtpMem.h"

// GPU 合成：复用旧版 fuse2（Vulkan compute）+ warp_fuse_rgba2.spv
#include "fuse2.hpp"

#define FG_MAGIC_REQUEST     0x46475251u  /* "FGRQ" 带 fd，首次注册 */
#define FG_MAGIC_REPLY       0x46475250u  /* "FGRP" */
#define FG_MAGIC_REQUEST_NEW 0x4647524Eu  /* "FGRN" 帧号变了，这是新的一张 */
#define FG_10BIT_MARK        10u          /* FgRequest.bpp: 抓帧图是 A2B10G10R10 */

#define FG_MODEL_W 416
#define FG_MODEL_H 240

struct FgRequest {
  uint32_t magic;
  uint32_t width;
  uint32_t height;
  int32_t  phase;
  uint32_t bpp;        // 4 = RGBA8888；10 = A2B10G10R10（HDR swapchain）
  uint32_t seq;        // 层侧请求序号，用于回包去重
  uint32_t bgra;       // 1 = 交换链是 BGRA 字节序
};

struct FgReply {
  uint32_t magic;
  uint32_t width;
  uint32_t height;
  uint32_t status;
  uint32_t hasFused;   // 1 = 后面跟着合成结果 fd
  uint32_t seq;        // 这份合成帧对应的请求序号
};

static double now_ms() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000.0 + t.tv_nsec / 1e6; }

// ---------------- QNN ----------------
static QNN_INTERFACE_VER_TYPE Q{};
static QNN_SYSTEM_INTERFACE_VER_TYPE S{};
static Qnn_BackendHandle_t BE = nullptr;
static Qnn_DeviceHandle_t DV = nullptr;
static Qnn_ContextHandle_t CTX = nullptr;
static Qnn_GraphHandle_t GH = nullptr;
typedef void* (*RAlloc)(int, uint32_t, int);
typedef int (*RFd)(void*);
static RAlloc rAlloc = nullptr;
static RFd rToFd = nullptr;

#define QCK(x) do { Qnn_ErrorHandle_t e_=(x); if(e_!=QNN_SUCCESS){ \
  fprintf(stderr,"[fg] QNN FAIL %s rc 0x%lx line %d\n",#x,(unsigned long)e_,__LINE__); return false; } } while(0)

static bool isV2(const Qnn_Tensor_t& t) { return t.version == QNN_TENSOR_VERSION_2; }
static uint32_t tRank(const Qnn_Tensor_t& t) { return isV2(t) ? t.v2.rank : t.v1.rank; }
static const uint32_t* tDims(const Qnn_Tensor_t& t) { return isV2(t) ? t.v2.dimensions : t.v1.dimensions; }
static Qnn_DataType_t tDtype(const Qnn_Tensor_t& t) { return isV2(t) ? t.v2.dataType : t.v1.dataType; }
static const char* tName(const Qnn_Tensor_t& t) {
  const char* n = isV2(t) ? t.v2.name : t.v1.name; return n ? n : "?";
}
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

// 从张量元数据拿 scale/offset：real = scale * (q + offset)
static bool tensorQuant(const Qnn_Tensor_t& t, float* scale, int* offset) {
  const Qnn_QuantizeParams_t& qp = isV2(t) ? t.v2.quantizeParams : t.v1.quantizeParams;
  if (qp.quantizationEncoding != QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) return false;
  *scale = qp.scaleOffsetEncoding.scale;
  *offset = (int)qp.scaleOffsetEncoding.offset;
  return true;
}

struct QBuf { void* map = nullptr; int fd = -1; uint64_t size = 0; bool pooled = false; };

static double g_syncMs = 0;
static void bufSync(const QBuf& b, bool start, bool write) {
  struct dma_buf_sync s; memset(&s, 0, sizeof s);
  unsigned base = write ? DMA_BUF_SYNC_WRITE : DMA_BUF_SYNC_READ;
  s.flags = (start ? DMA_BUF_SYNC_START : DMA_BUF_SYNC_END) | base;
  struct timespec a, c; clock_gettime(CLOCK_MONOTONIC,&a);
  ioctl(b.fd, DMA_BUF_IOCTL_SYNC, &s);
  clock_gettime(CLOCK_MONOTONIC,&c);
  g_syncMs += (c.tv_sec-a.tv_sec)*1000.0 + (c.tv_nsec-a.tv_nsec)/1e6;
}

static QBuf allocQBuf(uint64_t size) {
  QBuf b; b.size = (size + 4095) & ~4095ull;
  void* p = rAlloc(25, 1, (int)b.size);
  if (!p) { fprintf(stderr, "[fg] rpcmem_alloc failed size=%llu\n", (unsigned long long)b.size); return b; }
  b.fd = rToFd(p);
  b.map = mmap(nullptr, b.size, PROT_READ | PROT_WRITE, MAP_SHARED, b.fd, 0);
  return b;
}

// 输出缓冲池：每帧复用，避免 dma-heap 泄漏（曾 985 帧后耗尽崩溃）
static std::vector<QBuf> g_poolBufs;
static size_t g_poolRR = 0;
static std::mutex g_poolMu;
static QBuf poolGet(uint64_t size) {
  std::lock_guard lk(g_poolMu);
  uint64_t aligned = (size + 4095) & ~4095ull;
  std::vector<QBuf*> cand;
  for (auto& b : g_poolBufs) if (b.size == aligned) cand.push_back(&b);
  if (cand.empty()) {
    for (int i = 0; i < 8; i++) {
      QBuf b = allocQBuf(size);
      if (!b.map) break;
      b.pooled = true;
      g_poolBufs.push_back(b);
    }
    for (auto& b : g_poolBufs) if (b.size == aligned) cand.push_back(&b);
  }
  if (cand.empty()) return QBuf{};
  return *cand[g_poolRR++ % cand.size()];
}

static std::vector<Qnn_Tensor_t> g_inT, g_outT;
static std::vector<QBuf> g_inB, g_outB;
static std::vector<Qnn_MemHandle_t> g_inM, g_outM;

// 量化参数（从张量元数据取）
static float g_inScale = 1.f / 255.f; static int g_inOff = 0;
static float g_outScale = 0.1f;       static int g_outOff = 0;
// 运行时调试开关
static float g_flowSign = 1.f;
// 光流 → 中间帧的尺度。模型是按「a=frame[i]、b=frame[i+2]、g=frame[i+1]」训练的
// （见 tools/train_hybrid.py 的 batch_from），输出的是 a→中间帧 的位移；
// 但层喂进来的是相邻两帧，此时模型输出≈整帧位移，所以取一半才是中间帧。
// 实测：s=0.5 明显优于 s=1.0（合成内容 +1.7dB，真实帧也一致）。
static float g_flowScale = 0.5f;
static int   g_neutral  = 0;   // 1=直接复制 cur；2=零光流（纯 blend）
static bool  g_bGpuFuse = false;   // 合成走 Adreno compute（fuse2）

static bool initQnn(const char* ctxPath, const char* libdir) {
  std::string d(libdir);
  void* hs = dlopen((d + "/libQnnSystem.so").c_str(), RTLD_NOW | RTLD_LOCAL);
  void* hb = dlopen((d + "/libQnnHtp.so").c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_GLOBAL);
  void* hr = dlopen((d + "/libcdsprpc.so").c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (!hs || !hb || !hr) { fprintf(stderr, "[fg] dlopen failed in %s: %s\n", libdir, dlerror()); return false; }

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
  if (!rAlloc || !rToFd) { fprintf(stderr, "[fg] rpcmem symbols missing\n"); return false; }

  std::vector<uint8_t> bin;
  { FILE* f = fopen(ctxPath, "rb"); if (!f) { fprintf(stderr, "[fg] no ctx %s\n", ctxPath); return false; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    bin.resize((size_t)sz); if (fread(bin.data(), 1, sz, f) != (size_t)sz) { fclose(f); return false; } fclose(f); }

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
  fprintf(stderr, "[fg] graph=%s inputs=%u outputs=%u\n", gname ? gname : "?", nIn, nOut);

  QCK(Q.contextCreateFromBinary(BE, DV, nullptr, bin.data(), (Qnn_ContextBinarySize_t)bin.size(), &CTX, nullptr));
  QCK(Q.graphRetrieve(CTX, gname, &GH));

  // HTP HVX 线程数：必须在首次 graphExecute 之前设置（QnnHtpGraph 限制）。
  // 默认 6（v79 SoC 上限；QNN 会把 >6 裁剪到 6）；
  // FG_NPU_HVX_THREADS=0 可关闭，其它值按需覆盖。
  {
    const char* pThreads = getenv("FG_NPU_HVX_THREADS");
    long nThreads = pThreads ? strtol(pThreads, nullptr, 10) : 6;
    if (nThreads > 0) {
      QnnHtpGraph_CustomConfig_t hvx = QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT;
      hvx.option = QNN_HTP_GRAPH_CONFIG_OPTION_NUM_HVX_THREADS;
      hvx.numHvxThreads = (uint64_t)nThreads;
      QnnGraph_Config_t gc = QNN_GRAPH_CONFIG_INIT;
      gc.option = QNN_GRAPH_CONFIG_OPTION_CUSTOM;
      gc.customConfig = &hvx;
      const QnnGraph_Config_t* cfgs[] = { &gc, nullptr };
      Qnn_ErrorHandle_t rc = Q.graphSetConfig(GH, cfgs);
      fprintf(stderr, "[fg] HTP HVX threads=%ld -> %s\n", nThreads,
              rc == QNN_SUCCESS ? "ok" : "FAILED");
    } else {
      fprintf(stderr, "[fg] HTP HVX threads: default (disabled by env)\n");
    }
  }

  g_inT.assign(gin, gin + nIn);
  g_outT.assign(gout, gout + nOut);
  if (nIn != 1 || nOut != 1) {
    fprintf(stderr, "[fg] WARN: expected 1 in / 1 out, got %u / %u\n", nIn, nOut);
  }
  for (uint32_t i = 0; i < nIn; i++) {
    fprintf(stderr, "[fg] IN[%u] %s rank=%u dims=", i, tName(g_inT[i]), tRank(g_inT[i]));
    for (uint32_t k = 0; k < tRank(g_inT[i]) && k < 5; k++) fprintf(stderr, "%u ", tDims(g_inT[i])[k]);
    fprintf(stderr, " bytes=%llu\n", (unsigned long long)tensorBytes(g_inT[i]));
  }
  for (uint32_t i = 0; i < nOut; i++) {
    fprintf(stderr, "[fg] OUT[%u] %s rank=%u dims=", i, tName(g_outT[i]), tRank(g_outT[i]));
    for (uint32_t k = 0; k < tRank(g_outT[i]) && k < 5; k++) fprintf(stderr, "%u ", tDims(g_outT[i])[k]);
    fprintf(stderr, " bytes=%llu\n", (unsigned long long)tensorBytes(g_outT[i]));
  }

  if (!tensorQuant(g_inT[0], &g_inScale, &g_inOff)) {
    fprintf(stderr, "[fg] WARN: input quant not scale-offset, assume /255\n");
    g_inScale = 1.f / 255.f; g_inOff = 0;
  }
  if (!tensorQuant(g_outT[0], &g_outScale, &g_outOff)) {
    fprintf(stderr, "[fg] WARN: output quant not scale-offset\n");
  }
  fprintf(stderr, "[fg] quant in: scale=%.9g off=%d | out: scale=%.9g off=%d\n",
          g_inScale, g_inOff, g_outScale, g_outOff);

  g_inB.resize(nIn); g_inM.assign(nIn, nullptr);
  g_outB.resize(nOut); g_outM.assign(nOut, nullptr);
  for (uint32_t i = 0; i < nIn; i++) {
    g_inB[i] = allocQBuf(tensorBytes(gin[i]));
    Qnn_MemDescriptor_t md = QNN_MEM_DESCRIPTOR_INIT;
    md.memShape.numDim = tRank(gin[i]); md.memShape.dimSize = (uint32_t*)tDims(gin[i]);
    md.dataType = tDtype(gin[i]);
    QnnMemHtp_Descriptor_t hd; memset(&hd, 0, sizeof hd);
    hd.type = QNN_HTP_MEM_SHARED_BUFFER; hd.size = g_inB[i].size;
    hd.sharedBufferConfig.fd = g_inB[i].fd;
    md.memType = QNN_MEM_TYPE_CUSTOM; md.customInfo = &hd;
    QCK(Q.memRegister(CTX, &md, 1, &g_inM[i]));
    tSetMem(g_inT[i], g_inM[i]);
  }
  for (uint32_t i = 0; i < nOut; i++) {
    g_outB[i] = allocQBuf(tensorBytes(gout[i]));
    Qnn_MemDescriptor_t md = QNN_MEM_DESCRIPTOR_INIT;
    md.memShape.numDim = tRank(gout[i]); md.memShape.dimSize = (uint32_t*)tDims(gout[i]);
    md.dataType = tDtype(gout[i]);
    QnnMemHtp_Descriptor_t hd; memset(&hd, 0, sizeof hd);
    hd.type = QNN_HTP_MEM_SHARED_BUFFER; hd.size = g_outB[i].size;
    hd.sharedBufferConfig.fd = g_outB[i].fd;
    md.memType = QNN_MEM_TYPE_CUSTOM; md.customInfo = &hd;
    QCK(Q.memRegister(CTX, &md, 1, &g_outM[i]));
    tSetMem(g_outT[i], g_outM[i]);
  }
  return true;
}

// ---------------- 输入侧：整帧 → 416x240 的 6 通道量化输入 + 8bit RGB 副本 ----------------
//
// 一张全分辨率帧要做两件事：
//   1) 写进模型输入张量的第 chBase..chBase+2 通道（NHWC，stride 6），量化值
//   2) 留一份 416x240 的 8bit RGB 给 CPU warp 用（warp 要在同分辨率上做）
// 缩放方式两种：area（面积平均，与训练/评测用的 INTER_AREA 一致，默认）
// 或 nearest（v1 的做法，点采样，1280→416 会严重混叠）。
// 1280x720 → 416x240 实测 area 能把模型输出从「近似常数偏置」变成有意义的光流。
struct MapCache {
  int sw = 0, sh = 0, dw = 0, dh = 0;
  std::vector<int> rs, re;    // 行区间
  std::vector<int> cs, ce;    // 列区间（源像素下标）
};

static int g_downscaleMode = 1;   // 0 = nearest，1 = area（默认）

static double cpuQuant(uint8_t* dst6, int chBase, uint8_t* rgbOut,
                       const uint8_t* src, int srcW, int srcH, int srcStridePx, int srcBpp,
                       int rOff, int gOff, int bOff, bool tenBit,
                       float scale, int offset, int dstW, int dstH) {
  double t0 = now_ms();
  if (srcStridePx <= 0) srcStridePx = srcW;

  // 量化 LUT：q = v/(255*scale) + offset
  static thread_local uint16_t s_lut[2][256];
  static thread_local float s_lutK[2] = { -1.f, -1.f };
  static thread_local int s_lutOff[2] = { 0, 0 };
  static thread_local int s_slot = -1;
  if (s_slot < 0) { static std::atomic<int> s_next{0}; s_slot = s_next++ & 1; }
  const float k = 1.0f / scale / 255.0f;
  if (s_lutK[s_slot] != k || s_lutOff[s_slot] != offset) {
    for (int i = 0; i < 256; i++) {
      int v = (int)((float)i * k + 0.5f) + offset;
      s_lut[s_slot][i] = (uint16_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
    }
    s_lutK[s_slot] = k; s_lutOff[s_slot] = offset;
  }
  const uint16_t* lut = s_lut[s_slot];

  // 10bit → 8bit 定点表
  static thread_local uint8_t s_cvt[1024];
  static thread_local bool s_cvtDone = false;
  if (tenBit && !s_cvtDone) {
    for (int i = 0; i < 1024; i++) s_cvt[i] = (uint8_t)((i * 255 + 511) / 1023);
    s_cvtDone = true;
  }

  static thread_local MapCache s_cache[2];
  MapCache& mc = s_cache[s_slot];
  if (mc.sw != srcW || mc.sh != srcH || mc.dw != dstW || mc.dh != dstH) {
    mc.sw = srcW; mc.sh = srcH; mc.dw = dstW; mc.dh = dstH;
    mc.rs.resize(dstH); mc.re.resize(dstH);
    mc.cs.resize(dstW); mc.ce.resize(dstW);
    for (int y = 0; y < dstH; y++) {
      int a = (int)((int64_t)y * srcH / dstH);
      int b = (int)((int64_t)(y + 1) * srcH / dstH);
      if (b <= a) b = a + 1;
      if (b > srcH) b = srcH;
      mc.rs[y] = a; mc.re[y] = b;
    }
    for (int x = 0; x < dstW; x++) {
      int a = (int)((int64_t)x * srcW / dstW);
      int b = (int)((int64_t)(x + 1) * srcW / dstW);
      if (b <= a) b = a + 1;
      if (b > srcW) b = srcW;
      mc.cs[x] = a; mc.ce[x] = b;
    }
  }

  auto fetch = [&](const uint8_t* p, uint8_t& r, uint8_t& g, uint8_t& b) {
    if (tenBit) {
      const uint32_t v = *(const uint32_t*)p;
      r = s_cvt[v & 0x3FFu];
      g = s_cvt[(v >> 10) & 0x3FFu];
      b = s_cvt[(v >> 20) & 0x3FFu];
    } else {
      r = p[rOff]; g = p[gOff]; b = p[bOff];
    }
  };

  const bool bArea = (g_downscaleMode == 1);
  for (int y = 0; y < dstH; y++) {
    uint8_t* d6 = dst6 + ((size_t)y * dstW) * 6 + chBase;
    uint8_t* dRGB = rgbOut ? (rgbOut + ((size_t)y * dstW) * 3) : nullptr;
    for (int x = 0; x < dstW; x++) {
      uint8_t r, g, b;
      if (!bArea) {
        const uint8_t* p = src + (size_t)mc.rs[y] * (size_t)srcStridePx * (size_t)srcBpp
                              + (size_t)mc.cs[x] * (size_t)srcBpp;
        fetch(p, r, g, b);
      } else {
        const int sy0 = mc.rs[y], sy1 = mc.re[y];
        const int sx0 = mc.cs[x], sx1 = mc.ce[x];
        // 块一般 4-5 像素宽高：全量平均要读 ~21 个源像素，太贵。
        // 按 stride 抽采到最多 3x3，块内的视觉差异可忽略，读取量降到 ~1/2.3。
        // 取 (dim+2)/3：块宽 5 时抽 3 个、宽 4 时抽 2 个，正好把 1080p 的 ~21 个样本降到 ~6
        const int stepX = (sx1 - sx0) >= 4 ? ((sx1 - sx0) + 2) / 3 : 1;
        const int stepY = (sy1 - sy0) >= 4 ? ((sy1 - sy0) + 2) / 3 : 1;
        uint32_t ar = 0, ag = 0, ab = 0; uint32_t n = 0;
        for (int sy = sy0; sy < sy1; sy += stepY) {
          const uint8_t* row = src + (size_t)sy * (size_t)srcStridePx * (size_t)srcBpp;
          for (int sx = sx0; sx < sx1; sx += stepX) {
            uint8_t rr, gg, bb;
            fetch(row + (size_t)sx * (size_t)srcBpp, rr, gg, bb);
            ar += rr; ag += gg; ab += bb; n++;
          }
        }
        if (!n) n = 1;
        r = (uint8_t)((ar + n / 2) / n);
        g = (uint8_t)((ag + n / 2) / n);
        b = (uint8_t)((ab + n / 2) / n);
      }
      d6[(size_t)x * 6 + 0] = (uint8_t)lut[r];
      d6[(size_t)x * 6 + 1] = (uint8_t)lut[g];
      d6[(size_t)x * 6 + 2] = (uint8_t)lut[b];
      // RGB 副本按 RGBA 存：GPU 合成按 uint 像素读，alpha 在分配时已填 255。
      // CPU 合成路径只读前 3 字节，多出来的 stride 不影响。
      if (dRGB) { dRGB[(size_t)x * 3 + 0] = r; dRGB[(size_t)x * 3 + 1] = g; dRGB[(size_t)x * 3 + 2] = b; }
    }
  }
  return now_ms() - t0;
}

// ---------------- 合成：模型分辨率上 warp 两帧再平均 ----------------
//
// 与 tools/fair_720.py 的评测口径一致：
//   wa = warp(prev, flow)   → prev(x + fx, y + fy)
//   wb = warp(cur, -flow)   → cur(x - fx, y - fy)
//   mid = (wa + wb) / 2
// 光流是模型像素单位，光流幅值钳到 ±25% 边长（模型在遮挡/切镜时会输出离谱值）。
static double cpuWarpAverage(const uint8_t* prev, const uint8_t* cur, const uint8_t* flowQ,
                             int w, int h, int pxStride, float qScale, int qOff, uint8_t* out) {
  double t0 = now_ms();
  const float kMaxFrac = 0.25f;
  const float maxX = kMaxFrac * (float)w, maxY = kMaxFrac * (float)h;

  auto sample = [&](const uint8_t* img, float sx, float sy, float& r, float& g, float& b) {
    float cx = sx < 0.f ? 0.f : (sx > (float)(w - 1) ? (float)(w - 1) : sx);
    float cy = sy < 0.f ? 0.f : (sy > (float)(h - 1) ? (float)(h - 1) : sy);
    int x0 = (int)cx, y0 = (int)cy;
    int x1 = x0 + 1; if (x1 > w - 1) x1 = w - 1;
    int y1 = y0 + 1; if (y1 > h - 1) y1 = h - 1;
    const float fx = cx - (float)x0, fy = cy - (float)y0;
    const uint8_t* p00 = img + ((size_t)y0 * w + x0) * pxStride;
    const uint8_t* p10 = img + ((size_t)y0 * w + x1) * pxStride;
    const uint8_t* p01 = img + ((size_t)y1 * w + x0) * pxStride;
    const uint8_t* p11 = img + ((size_t)y1 * w + x1) * pxStride;
    auto lerp = [&](int c) {
      float a = (float)p00[c], bq = (float)p10[c], cq = (float)p01[c], d = (float)p11[c];
      return (a + (bq - a) * fx) + ((cq + (d - cq) * fx) - (a + (bq - a) * fx)) * fy;
    };
    r = lerp(0); g = lerp(1); b = lerp(2);
  };

  // 近零光流的像素直接整数平均，省掉两次双线性采样（实测这类像素占多数）
  const float kZeroPx = 1.0f / 8.0f;

  #pragma omp parallel for schedule(static)
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      const size_t fi = ((size_t)y * w + x) * 2;
      float fx = ((float)flowQ[fi] + (float)qOff) * qScale * g_flowScale * g_flowSign;
      float fy = ((float)flowQ[fi + 1] + (float)qOff) * qScale * g_flowScale * g_flowSign;
      if (g_neutral == 2) { fx = 0.f; fy = 0.f; }
      if (fx > maxX) fx = maxX; else if (fx < -maxX) fx = -maxX;
      if (fy > maxY) fy = maxY; else if (fy < -maxY) fy = -maxY;

      uint8_t* o = out + ((size_t)y * w + x) * 4;
      if (fx > -kZeroPx && fx < kZeroPx && fy > -kZeroPx && fy < kZeroPx) {
        const uint8_t* a = prev + ((size_t)y * w + x) * pxStride;
        const uint8_t* b = cur  + ((size_t)y * w + x) * pxStride;
        o[0] = (uint8_t)((a[0] + b[0] + 1) >> 1);
        o[1] = (uint8_t)((a[1] + b[1] + 1) >> 1);
        o[2] = (uint8_t)((a[2] + b[2] + 1) >> 1);
        o[3] = 255;
        continue;
      }

      float ar, ag, ab, br, bg, bb;
      sample(prev, (float)x + fx, (float)y + fy, ar, ag, ab);
      sample(cur,  (float)x - fx, (float)y - fy, br, bg, bb);

      o[0] = (uint8_t)((ar + br) * 0.5f + 0.5f);
      o[1] = (uint8_t)((ag + bg) * 0.5f + 0.5f);
      o[2] = (uint8_t)((ab + bb) * 0.5f + 0.5f);
      o[3] = 255;
    }
  }
  if (g_neutral == 1) {
    for (size_t i = 0; i < (size_t)w * h; i++) {
      out[i * 4 + 0] = cur[i * pxStride + 0];
      out[i * 4 + 1] = cur[i * pxStride + 1];
      out[i * 4 + 2] = cur[i * pxStride + 2];
      out[i * 4 + 3] = 255;
    }
  }
  return now_ms() - t0;
}

static bool g_bFuseReady = false;
struct Stats { std::vector<double> quantMs, inferMs, copyMs, fuseMs, fuseDiff, flowPx, inDiff; };
static Stats g_stats;

static int64_t recvFds(int sock, void* hdr, size_t hdrLen, int* fds, int maxFds) {
  struct iovec iov{ hdr, hdrLen };
  char cbuf[CMSG_SPACE(sizeof(int) * 4)];
  struct msghdr msg{};
  msg.msg_iov = &iov; msg.msg_iovlen = 1;
  msg.msg_control = cbuf; msg.msg_controllen = sizeof cbuf;
  ssize_t n = recvmsg(sock, &msg, 0);
  if (n <= 0) return (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) ? -2 : -1;
  int found = 0;
  for (struct cmsghdr* c = CMSG_FIRSTHDR(&msg); c; c = CMSG_NXTHDR(&msg, c)) {
    if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS) {
      int cnt = (int)((c->cmsg_len - CMSG_LEN(0)) / sizeof(int));
      for (int i = 0; i < cnt && found < maxFds; i++)
        fds[found++] = ((int*)CMSG_DATA(c))[i];
    }
  }
  return found;
}

static bool sendFds(int sock, const void* hdr, size_t hdrLen, const int* fds, int nfds) {
  struct iovec iov{ const_cast<void*>(hdr), hdrLen };
  char cbuf[CMSG_SPACE(sizeof(int) * 8)];
  memset(cbuf, 0, sizeof cbuf);
  struct msghdr msg{};
  msg.msg_iov = &iov; msg.msg_iovlen = 1;
  if (nfds > 0) {
    msg.msg_control = cbuf;
    msg.msg_controllen = CMSG_SPACE(sizeof(int) * nfds);
    struct cmsghdr* c = CMSG_FIRSTHDR(&msg);
    c->cmsg_level = SOL_SOCKET;
    c->cmsg_type = SCM_RIGHTS;
    c->cmsg_len = CMSG_LEN(sizeof(int) * nfds);
    memcpy(CMSG_DATA(c), fds, sizeof(int) * nfds);
  }
  return sendmsg(sock, &msg, MSG_DONTWAIT | MSG_NOSIGNAL) >= 0;
}

// ---- 画布模式（FG_FUSE_FULL）：合成分辨率随抓帧尺寸，上限 FG_FUSE_MAX_W/H ----
static bool g_bCanvasFull = false;
static int  g_canvasMaxW = 1920, g_canvasMaxH = 720;

static void initCanvasMode()
{
  const char* pf = getenv("FG_FUSE_FULL");
  g_bCanvasFull = (pf != nullptr && strcmp(pf, "0") != 0);
  if (g_bCanvasFull) {
    if (const char* p = getenv("FG_FUSE_MAX_W")) { int v = atoi(p); if (v > 0) g_canvasMaxW = v; }
    if (const char* p = getenv("FG_FUSE_MAX_H")) { int v = atoi(p); if (v > 0) g_canvasMaxH = v; }
  }
  fprintf(stderr, "[fg] canvas mode=%s max=%dx%d\n", g_bCanvasFull ? "full" : "model",
          g_bCanvasFull ? g_canvasMaxW : FG_MODEL_W, g_bCanvasFull ? g_canvasMaxH : FG_MODEL_H);
}

// RGBA 双线性放大（画布模式 CPU 兜底用）
static void upscaleRGBA(const uint8_t* srcPx, int sw, int sh, uint8_t* dstPx, int dw, int dh)
{
  if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) return;
  const float fx = (float)sw / (float)dw, fy = (float)sh / (float)dh;
  for (int y = 0; y < dh; y++) {
    float sy = (y + 0.5f) * fy - 0.5f;
    if (sy < 0) sy = 0; if (sy > sh - 1) sy = sh - 1;
    int y0 = (int)sy, y1 = y0 + 1 < sh ? y0 + 1 : sh - 1;
    float wy = sy - y0;
    const uint8_t* r0 = srcPx + (size_t)y0 * sw * 4;
    const uint8_t* r1 = srcPx + (size_t)y1 * sw * 4;
    uint8_t* drow = dstPx + (size_t)y * dw * 4;
    for (int x = 0; x < dw; x++) {
      float sx = (x + 0.5f) * fx - 0.5f;
      if (sx < 0) sx = 0; if (sx > sw - 1) sx = sw - 1;
      int x0 = (int)sx, x1 = x0 + 1 < sw ? x0 + 1 : sw - 1;
      float wx = sx - x0;
      const uint8_t* p00 = r0 + (size_t)x0 * 4; const uint8_t* p01 = r0 + (size_t)x1 * 4;
      const uint8_t* p10 = r1 + (size_t)x0 * 4; const uint8_t* p11 = r1 + (size_t)x1 * 4;
      for (int c = 0; c < 4; c++) {
        float v = (p00[c] * (1 - wx) + p01[c] * wx) * (1 - wy)
                + (p10[c] * (1 - wx) + p11[c] * wx) * wy;
        drow[x * 4 + c] = (uint8_t)(v + 0.5f);
      }
    }
  }
}

// ---- Vela 互斥：有插帧帧时停 vela-npu，长时间无客户端且无进程加载层时恢复 ----
static bool g_bVelaStopped = false;
static time_t g_tLastClientActivity = 0;

static bool anyFgLayerMapped()
{
  static time_t s_tLastScan = 0;
  static bool s_bCached = false;
  time_t now = time(nullptr);
  if (now - s_tLastScan < 10) return s_bCached;
  s_tLastScan = now;
  s_bCached = false;
  DIR* d = opendir("/proc");
  if (!d) return false;
  struct dirent* e;
  while ((e = readdir(d)) != nullptr) {
    if (e->d_name[0] < '0' || e->d_name[0] > '9') continue;
    char path[64];
    snprintf(path, sizeof path, "/proc/%s/maps", e->d_name);
    FILE* f = fopen(path, "r");
    if (!f) continue;
    char line[1024];
    bool hit = false;
    while (fgets(line, sizeof line, f)) if (strstr(line, "VkLayer_framegen")) { hit = true; break; }
    fclose(f);
    if (hit) { s_bCached = true; break; }
  }
  closedir(d);
  return s_bCached;
}

static void velaStop()
{
  if (g_bVelaStopped) return;
  if (system("/usr/bin/systemctl stop vela-npu.service >/dev/null 2>&1") == 0) {
    g_bVelaStopped = true;
    fprintf(stderr, "[fg] stopped vela-npu.service (NPU freed for framegen)\n");
  }
}

static void velaRestoreIfIdle()
{
  if (!g_bVelaStopped) return;
  if (g_tLastClientActivity == 0) return;
  if (anyFgLayerMapped()) return;
  if (time(nullptr) - g_tLastClientActivity < 30) return;
  if (system("/usr/bin/systemctl start vela-npu.service >/dev/null 2>&1") == 0) {
    g_bVelaStopped = false;
    g_tLastClientActivity = 0;
    fprintf(stderr, "[fg] restored vela-npu.service (idle 30s)\n");
  }
}

int main(int argc, char** argv) {
  const char* sockPath = argc > 1 ? argv[1] : "/run/user/1000/gamescope-framegen.sock";
  const char* ctxPath  = argc > 2 ? argv[2] : "/tmp/ctx_synth2c/synth2c_ctx.bin";
  const char* libdir   = argc > 3 ? argv[3] : "/usr/lib64/vela-npu";

  setenv("ADSP_LIBRARY_PATH", "/usr/lib/rfsa/adsp", 1);
  setvbuf(stderr, nullptr, _IOLBF, 0);

  {
    const char* ds = getenv("FG_DOWNSCALE");
    if (ds && strcmp(ds, "nearest") == 0) g_downscaleMode = 0;
    const char* fs = getenv("FG_FLOW_SCALE");
    if (fs) { float v = (float)atof(fs); if (v >= 0.f && v <= 4.f) g_flowScale = v; }
    fprintf(stderr, "[fg] downscale=%s flowScale=%.2f\n", g_downscaleMode ? "area" : "nearest", g_flowScale);
  }

  initCanvasMode();

  fprintf(stderr, "[fg] sidecar v2 (416x240) loading QNN: ctx=%s lib=%s\n", ctxPath, libdir);
  if (!initQnn(ctxPath, libdir)) { fprintf(stderr, "[fg] QNN init failed\n"); return 1; }
  fprintf(stderr, "[fg] QNN ready\n");

  {
    const char* spv = getenv("FG_FUSE_SPV");
    if (!spv) spv = "/var/home/armada/build/fg/warp_fuse_rgba2.spv";
    const char* off = getenv("FG_GPU_FUSE");
    // 默认走 CPU：实测 GPU 合成被 submit+waitIdle 的往返吃掉，没有更快（2.25 vs 1.68ms）
    g_bGpuFuse = (off != nullptr && strcmp(off, "0") != 0);
    if (g_bCanvasFull) g_bGpuFuse = true;   // 画布模式必须 GPU 合成
    if (g_bGpuFuse) {
      const int initMaxW = g_bCanvasFull ? g_canvasMaxW : FG_MODEL_W;
      const int initMaxH = g_bCanvasFull ? g_canvasMaxH : FG_MODEL_H;
      if (Fuse::Init(spv, initMaxW, initMaxH, FG_MODEL_W, FG_MODEL_H)) {
        fprintf(stderr, "[fg] GPU fuse ready (%s)\n", spv);
      } else {
        fprintf(stderr, "[fg] GPU fuse init failed -> CPU fuse\n");
        g_bGpuFuse = false;
      }
    } else {
      fprintf(stderr, "[fg] GPU fuse disabled by env -> CPU fuse\n");
    }
  }

  unlink(sockPath);
  int srv = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (srv < 0) { perror("[fg] socket"); return 1; }
  struct sockaddr_un addr{}; addr.sun_family = AF_UNIX;
  strncpy(addr.sun_path, sockPath, sizeof(addr.sun_path) - 1);
  if (bind(srv, (struct sockaddr*)&addr, sizeof addr) < 0) { perror("[fg] bind"); return 1; }
  if (listen(srv, 4) < 0) { perror("[fg] listen"); return 1; }
  chmod(sockPath, 0666);   // 游戏进程以 armada 用户运行
  g_bFuseReady = true;     // CPU 合成永远可用
  fprintf(stderr, "[fg] listening on %s (CPU fuse %dx%d)\n", sockPath, FG_MODEL_W, FG_MODEL_H);

  for (;;) {
    int cli = accept(srv, nullptr, nullptr);
    if (cli < 0) { if (errno == EINTR) continue; perror("[fg] accept"); break; }
    {
      struct ucred cr{};
      socklen_t cl = sizeof cr;
      if (getsockopt(cli, SOL_SOCKET, SO_PEERCRED, &cr, &cl) == 0)
        fprintf(stderr, "[fg] client connected fd=%d pid=%d\n", cli, (int)cr.pid);
      else
        fprintf(stderr, "[fg] client connected fd=%d\n", cli);
    }
    {
      int snd = 1 << 20;
      setsockopt(cli, SOL_SOCKET, SO_SNDBUF, &snd, sizeof snd);
      struct timeval tv{ 2, 0 };
      setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
      fprintf(stderr, "[fg] client connected\n");
    }
    time_t tLastReq = time(nullptr);
    bool tFirstFrame = false;

    bool bHavePair = false;
    std::vector<uint8_t> prevRGBA, currRGBA;
    int prevW = 0, prevH = 0;
    int lastSlot = -1;
    long s_nStalled = 0, s_nGaps = 0, s_nDups = 0, s_nStale = 0;
    uint32_t lastSeq = 0;
    long frames = 0, dropped = 0;

    while (true) {
      FgRequest req{};
      int fds[4] = {-1, -1, -1, -1};
      int64_t nf = recvFds(cli, &req, sizeof req, fds, 4);
      if (nf == -2) {
        static time_t s_lastBeat = 0;
        time_t now = time(nullptr);
        if (now - s_lastBeat >= 4) { s_lastBeat = now; fprintf(stderr, "[fg] heartbeat idle frames=%ld\n", frames); }
        // 还没送过任何帧的连接（加载器进程）2 秒就踢，快速把槽位让给渲染进程
        const int nIdleLimit = tFirstFrame ? 300 : 2;
        if ((int)(now - tLastReq) >= nIdleLimit) {
          fprintf(stderr, "[fg] client idle %ds, dropping (frames=%ld)\n", nIdleLimit, frames);
          break;
        }
        velaRestoreIfIdle();
        continue;
      }
      if (nf >= 0) { tLastReq = time(nullptr); g_tLastClientActivity = tLastReq; tFirstFrame = true; }
      if (nf < 0) break;

      // 排空积压，只处理最新的一对（层只有 ping-pong 两张缓冲）
      bool bDrained = false;
      for (;;) {
        struct pollfd pk{ cli, POLLIN, 0 };
        if (poll(&pk, 1, 0) <= 0) break;
        FgRequest r2{};
        int f2[4] = {-1, -1, -1, -1};
        int64_t n2 = recvFds(cli, &r2, sizeof r2, f2, 4);
        if (n2 < 0) break;
        for (int i = 0; i < (int)n2; i++) if (f2[i] >= 0) close(f2[i]);
        req = r2;
        for (int i = 0; i < 4; i++) fds[i] = f2[i];
        nf = n2;
        s_nStale++;
        bDrained = true;
      }
      if (nf < 0) break;

      {
        static int s_nShow = 0;
        if (s_nShow++ < 8)
          fprintf(stderr, "[fg] req magic=%08x %ux%u phase=%d seq=%u bgra=%u nf=%lld\n",
                  req.magic, req.width, req.height, (int)req.phase, req.seq, req.bgra, (long long)nf);
      }
      // 运行时 A/B 开关
      {
        static uint32_t s_nCfgN = 0;
        if ((s_nCfgN++ & 31) == 0) {
          FILE* ff = fopen("/var/home/armada/.cache/npu-fg/flow_sign", "r");
          if (ff) { int v = 1; if (fscanf(ff, "%d", &v) == 1) g_flowSign = (v < 0) ? -1.f : 1.f; fclose(ff); }
          FILE* nf2 = fopen("/var/home/armada/.cache/npu-fg/neutral_fuse", "r");
          if (nf2) { int v = 0; if (fscanf(nf2, "%d", &v) == 1) g_neutral = v; fclose(nf2); }
          FILE* sf2 = fopen("/var/home/armada/.cache/npu-fg/flow_scale", "r");
          if (sf2) { float v = 0.5f; if (fscanf(sf2, "%f", &v) == 1 && v >= 0.f && v <= 4.f) g_flowScale = v; fclose(sf2); }
        }
      }

      const int slot = (int)req.phase;
      const bool bSlotNew = (slot >= 0 && slot != lastSlot);
      const bool bFresh = (req.magic == FG_MAGIC_REQUEST_NEW) && bSlotNew;
      const bool bGap = bFresh && !bDrained && lastSeq != 0 && req.seq != lastSeq + 1;
      if (bFresh) lastSeq = req.seq;
      // 只有魔数真的不认识才断连。层的重复请求仍然是 FGRN（只是 slot 没换），
      // 那种要走下面的 !bFresh 分支当重复帧处理 —— v1 用 (magic!=REQ && !bFresh)
      // 判断，会把正常重复请求误判成坏包并断连，表现为层不停重连、插帧断续。
      if (req.magic != FG_MAGIC_REQUEST && req.magic != FG_MAGIC_REQUEST_NEW) {
        fprintf(stderr, "[fg] bad magic %08x\n", req.magic);
        break;
      }

      FgReply rep{ FG_MAGIC_REPLY, FG_MODEL_W, FG_MODEL_H, 0, 0, 0 };

      if (nf < 2 || fds[0] < 0 || fds[1] < 0) {
        dropped++; rep.status = 2;
        static int s_nBad = 0;
        if (s_nBad++ < 8)
          fprintf(stderr, "[fg] drop(badfd) nf=%lld fds=%d/%d magic=%08x slot=%d seq=%u\n",
                  (long long)nf, fds[0], fds[1], req.magic, slot, req.seq);
        sendFds(cli, &rep, sizeof rep, nullptr, 0);
        for (int i = 0; i < (int)nf; i++) if (fds[i] >= 0) close(fds[i]);
        continue;
      }
      if (!bFresh) {   // 重复请求：同一张游戏帧又来了
        s_nDups++;
        static int s_nDupLog = 0;
        if (s_nDupLog++ < 8)
          fprintf(stderr, "[fg] drop(dup) magic=%08x slot=%d lastSlot=%d seq=%u\n",
                  req.magic, slot, lastSlot, req.seq);
        sendFds(cli, &rep, sizeof rep, nullptr, 0);
        for (int i = 0; i < (int)nf; i++) if (fds[i] >= 0) close(fds[i]);
        continue;
      }
      if (bGap) {
        s_nGaps++;
        sendFds(cli, &rep, sizeof rep, nullptr, 0);
        for (int i = 0; i < (int)nf; i++) if (fds[i] >= 0) close(fds[i]);
        lastSlot = slot;
        continue;
      }

      int W = (int)req.width, H = (int)req.height;
      if (W <= 0 || H <= 0) {
        dropped++; rep.status = 6;
        sendFds(cli, &rep, sizeof rep, nullptr, 0);
        for (int i = 0; i < (int)nf; i++) if (fds[i] >= 0) close(fds[i]);
        continue;
      }
      size_t need = (size_t)W * H * 4;
      if (prevW != W || prevH != H) {
        prevRGBA.assign(need, 0); currRGBA.assign(need, 0);
        prevW = W; prevH = H;
      }

      struct stat stCur{}, stPrv{};
      if (fstat(fds[1], &stCur) < 0 || fstat(fds[0], &stPrv) < 0) {
        dropped++; rep.status = 3;
        sendFds(cli, &rep, sizeof rep, nullptr, 0);
        for (int i = 0; i < (int)nf; i++) if (fds[i] >= 0) close(fds[i]);
        continue;
      }

      static const bool s_bNoMap = getenv("FG_NOMAP") != nullptr;
      // 缓存键必须用 (st_dev, st_ino)：只用 fd 号会踩雷——客户端关闭 fd 后
      // 号会被回收给新的 dma-buf，缓存命中旧映射，从此读到永远不变的旧帧
      // （表现就是「插的全是同一张图」）。
      struct MappedFd { int fd = -1; void* map = MAP_FAILED; uint64_t size = 0; dev_t dev = 0; ino_t ino = 0; };
      static MappedFd s_cache[2];
      auto getMap = [&](int cslot, int fd, uint64_t size, dev_t dev, ino_t ino) -> QBuf {
        QBuf b{ nullptr, fd, size };
        if (s_bNoMap) { b.map = MAP_FAILED; return b; }
        MappedFd& c = s_cache[cslot];
        if (c.map != MAP_FAILED && c.size == size && c.dev == dev && c.ino == ino) { b.map = c.map; return b; }
        if (c.map != MAP_FAILED) munmap(c.map, c.size);
        c.fd = fd; c.size = size; c.dev = dev; c.ino = ino;
        c.map = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        b.map = c.map;
        return b;
      };
      QBuf cur = getMap(0, fds[1], (uint64_t)stCur.st_size, stCur.st_dev, stCur.st_ino);
      QBuf prv = getMap(1, fds[0], (uint64_t)stPrv.st_size, stPrv.st_dev, stPrv.st_ino);
      if (cur.map == MAP_FAILED || prv.map == MAP_FAILED) {
        dropped++; rep.status = 3;
        sendFds(cli, &rep, sizeof rep, nullptr, 0);
        for (int i = 0; i < (int)nf; i++) if (fds[i] >= 0) close(fds[i]);
        continue;
      }

      bufSync(cur, true, false);
      bufSync(prv, true, false);
      double t0 = now_ms();

      // 跨进程 dma-buf 随机读有大量 cache miss，先顺序 memcpy 到本地
      static std::vector<uint8_t> s_bufA, s_bufB;   // 固定对应 slot 0/1
      std::vector<uint8_t>& thisBuf  = (slot == 0) ? s_bufA : s_bufB;
      std::vector<uint8_t>& otherBuf = (slot == 0) ? s_bufB : s_bufA;
      if (thisBuf.size() != cur.size) thisBuf.resize(cur.size);
      if (otherBuf.size() != prv.size) otherBuf.resize(prv.size);
      memcpy(thisBuf.data(), cur.map, cur.size);
      memcpy(otherBuf.data(), prv.map, prv.size);

      // 内容级去重：静态画面不重复烧 NPU
      {
        static int s_lastSlotSeen = -1;
        static uint64_t s_smallHash = 0;
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i + 3 < cur.size; i += 997)
          for (int k2 = 0; k2 < 4; k2++) { h ^= ((const uint8_t*)cur.map)[i + k2]; h *= 1099511628211ull; }
        if (h == s_smallHash && s_lastSlotSeen == slot) {
          s_nStalled++;
          if (s_nStalled % 120 == 1)
            fprintf(stderr, "[fg] frame stalled (same content), skipping flow\n");
          sendFds(cli, &rep, sizeof rep, nullptr, 0);
          for (int i = 0; i < (int)nf; i++) if (fds[i] >= 0) close(fds[i]);
          continue;
        }
        s_smallHash = h;
        s_lastSlotSeen = slot;
      }
      lastSlot = slot;

      // 层无条件按「fd0 = 另一格、fd1 = 本格（phase=nCur）」发送，所以
      //   thisBuf（按 slot 选）= 本帧，otherBuf = 上一帧。
      // v1 这里写成 (slot==0)? otherBuf : thisBuf，slot==1 时把 prev/cur 换反了，
      // 单光流 + 对称平均下会直接让光流符号翻转（残影/拉扯），这里按层语义改正。
      const std::vector<uint8_t>& s_localPrev = otherBuf;
      const std::vector<uint8_t>& s_localCur  = thisBuf;

      const bool b10 = (req.bpp == FG_10BIT_MARK);
      const int chR = req.bgra ? 2 : 0;
      const int chG = 1;
      const int chB = req.bgra ? 0 : 2;

      // 10bit 会话：先打包成 RGBA8，后面统一按 8bit 走
      std::vector<uint8_t> packPrev, packCur;
      const uint8_t* pPrevSrc = s_localPrev.data();
      const uint8_t* pCurSrc  = s_localCur.data();
      int prevSrcBpp = 4, curSrcBpp = 4;
      int prevStridePx = (int)(prv.size / (uint64_t)prevH / 4);
      int curStridePx  = (int)(cur.size / (uint64_t)H / 4);
      if (b10) {
        auto pack10 = [&](std::vector<uint8_t>& dst, const std::vector<uint8_t>& srcLocal, size_t npx) {
          dst.resize(npx * 4);
          const uint32_t* sp = (const uint32_t*)srcLocal.data();
          for (size_t i = 0; i < npx; i++) {
            const uint32_t v = sp[i];
            dst[i * 4 + 0] = (uint8_t)(((v & 0x3FFu) * 255 + 511) / 1023);
            dst[i * 4 + 1] = (uint8_t)((((v >> 10) & 0x3FFu) * 255 + 511) / 1023);
            dst[i * 4 + 2] = (uint8_t)((((v >> 20) & 0x3FFu) * 255 + 511) / 1023);
            dst[i * 4 + 3] = 255;
          }
        };
        pack10(packPrev, s_localPrev, (size_t)prevW * prevH);
        pack10(packCur, s_localCur, (size_t)W * H);
        pPrevSrc = packPrev.data();
        pCurSrc = packCur.data();
        prevStridePx = prevW; curStridePx = W;
      }

      // 416x240 的 8bit 副本（warp 用），紧凑 RGB：3 字节/像素。
      // 早先改成 RGBA 是为了 GPU 合成按 uint 读，但 GPU 路径实测不划算且默认关闭，
      // 4 字节跨度只多吃了 33% 带宽，故回退。
      static std::vector<uint8_t> s_prevRGB, s_curRGB;
      const size_t kImgBytes = (size_t)FG_MODEL_W * FG_MODEL_H * 3;
      if (s_prevRGB.size() != kImgBytes) s_prevRGB.resize(kImgBytes);
      if (s_curRGB.size()  != kImgBytes) s_curRGB.resize(kImgBytes);

      {
        bufSync(g_inB[0], true, true);
        std::thread tPrev([&] {
          cpuQuant((uint8_t*)g_inB[0].map, 0, s_prevRGB.data(), pPrevSrc, prevW, prevH, prevStridePx, prevSrcBpp,
                   chR, chG, chB, false, g_inScale, g_inOff, FG_MODEL_W, FG_MODEL_H);
        });
        cpuQuant((uint8_t*)g_inB[0].map, 3, s_curRGB.data(), pCurSrc, W, H, curStridePx, curSrcBpp,
                 chR, chG, chB, false, g_inScale, g_inOff, FG_MODEL_W, FG_MODEL_H);
        tPrev.join();
        bufSync(g_inB[0], false, true);
      }

      double tQuant = now_ms();
      Qnn_ErrorHandle_t e = Q.graphExecute(GH, g_inT.data(), (uint32_t)g_inT.size(),
                                          g_outT.data(), (uint32_t)g_outT.size(), nullptr, nullptr);
      double t1 = now_ms();
      if (e != QNN_SUCCESS) {
        dropped++; rep.status = 4;
        bufSync(cur, false, false); bufSync(prv, false, false);
        sendFds(cli, &rep, sizeof rep, nullptr, 0);
        for (int i = 0; i < (int)nf; i++) if (fds[i] >= 0) close(fds[i]);
        continue;
      }

      // 合成画布：FG_FUSE_FULL 时 = 抓帧分辨率（上限），否则模型分辨率
      int canvasW = FG_MODEL_W, canvasH = FG_MODEL_H;
      if (g_bCanvasFull) {
        canvasW = W < g_canvasMaxW ? W : g_canvasMaxW;
        canvasH = H < g_canvasMaxH ? H : g_canvasMaxH;
        if (canvasW & 1) --canvasW;
        if (canvasH & 1) --canvasH;
      }
      const uint8_t* flowQ = (const uint8_t*)g_outB[0].map;
      QBuf fused = poolGet((size_t)canvasW * canvasH * 4);
      if (!fused.map) {
        dropped++; rep.status = 5;
        static int s_nFuseAlloc = 0;
        if (s_nFuseAlloc++ < 3) fprintf(stderr, "[fg] fused buffer alloc failed\n");
        bufSync(cur, false, false); bufSync(prv, false, false);
        sendFds(cli, &rep, sizeof rep, nullptr, 0);
        for (int i = 0; i < (int)nf; i++) if (fds[i] >= 0) close(fds[i]);
        continue;
      }
      double fuseMs = 0;
      bool bGpuFused = false;
      if (g_bGpuFuse && g_neutral == 0) {
        // mask 固定 0.5、resid 权重 0、flow1 用负 scale 表示 -flow：
        //   out = 0.5*warp(prev, +f) + 0.5*warp(cur, -f)，与 CPU 路径等价
        static std::vector<uint8_t> s_mask, s_resid;
        const size_t NPx = (size_t)FG_MODEL_W * FG_MODEL_H;
        if (s_mask.size() != NPx) s_mask.assign(NPx, 0xff);
        if (s_resid.size() != NPx * 3) s_resid.assign(NPx * 3, 0x00);
        // GPU 路径按 uint 像素读，需要 RGBA；仅启用时临时展开（默认走 CPU，不付这个开销）
        static std::vector<uint8_t> s_prevRGBA, s_curRGBA;
        s_prevRGBA.resize(NPx * 4); s_curRGBA.resize(NPx * 4);
        for (size_t px = 0; px < NPx; px++) {
          s_prevRGBA[px*4+0] = s_prevRGB[px*3+0]; s_prevRGBA[px*4+1] = s_prevRGB[px*3+1];
          s_prevRGBA[px*4+2] = s_prevRGB[px*3+2]; s_prevRGBA[px*4+3] = 255;
          s_curRGBA[px*4+0]  = s_curRGB[px*3+0];  s_curRGBA[px*4+1]  = s_curRGB[px*3+1];
          s_curRGBA[px*4+2]  = s_curRGB[px*3+2];  s_curRGBA[px*4+3]  = 255;
        }
        const float qf0 = g_outScale * g_flowScale * g_flowSign;
        const float qf1 = -qf0;
        const uint8_t* pFusePrev = g_bCanvasFull ? pPrevSrc : s_prevRGBA.data();
        const uint8_t* pFuseCur  = g_bCanvasFull ? pCurSrc  : s_curRGBA.data();
        const int fuseW = g_bCanvasFull ? canvasW : FG_MODEL_W;
        const int fuseH = g_bCanvasFull ? canvasH : FG_MODEL_H;
        const int fuseStride = g_bCanvasFull ? curStridePx : FG_MODEL_W;
        if (Fuse::Run(pFusePrev, pFuseCur, fuseW, fuseH, fuseStride,
                      flowQ, flowQ, s_mask.data(), s_resid.data(), FG_MODEL_W, FG_MODEL_H,
                      qf0, g_outOff, qf1, g_outOff,
                      0.5f / 255.0f, 0.0f, 0, 1.0f, 1.0f, 1.0f, 0)) {
          memcpy(fused.map, Fuse::OutPtr(), (size_t)fuseW * fuseH * 4);
          fuseMs = Fuse::LastMs();
          bGpuFused = true;
        }
      }
      if (!bGpuFused) {
        if (g_bCanvasFull) {
          static std::vector<uint8_t> s_small;
          const size_t nSmall = (size_t)FG_MODEL_W * FG_MODEL_H * 4;
          if (s_small.size() != nSmall) s_small.resize(nSmall);
          fuseMs = cpuWarpAverage(s_prevRGB.data(), s_curRGB.data(), flowQ,
                                  FG_MODEL_W, FG_MODEL_H, 3, g_outScale, g_outOff,
                                  s_small.data());
          upscaleRGBA(s_small.data(), FG_MODEL_W, FG_MODEL_H,
                      (uint8_t*)fused.map, canvasW, canvasH);
        } else {
          fuseMs = cpuWarpAverage(s_prevRGB.data(), s_curRGB.data(), flowQ,
                                  FG_MODEL_W, FG_MODEL_H, 3, g_outScale, g_outOff,
                                  (uint8_t*)fused.map);
        }
      }
      bHavePair = true;

      // 诊断统计
      {
        if (g_bCanvasFull) {
          g_stats.fuseDiff.push_back(0.0);
        } else {
        const uint8_t* fa = (const uint8_t*)fused.map;
        const uint8_t* cu = s_curRGB.data();
        uint64_t acc = 0; int n = 0;
        for (size_t p = 0; p < (size_t)FG_MODEL_W * FG_MODEL_H; p += 53) { acc += (uint64_t)abs((int)fa[p * 4] - (int)cu[p * 3]); n++; }
        g_stats.fuseDiff.push_back(n ? (double)acc / n : 0.0);
        }

        double fsum = 0.0; int fn = 0;
        const uint32_t NPm = (uint32_t)FG_MODEL_W * FG_MODEL_H;
        for (uint32_t p = 0; p < NPm; p += 37) {
          float fx = ((float)flowQ[(size_t)p * 2] + (float)g_outOff) * g_outScale;
          float fy = ((float)flowQ[(size_t)p * 2 + 1] + (float)g_outOff) * g_outScale;
          fsum += fabs(fx) + fabs(fy); fn++;
        }
        g_stats.flowPx.push_back(fn ? fsum / fn : 0.0);

        uint64_t dacc = 0; int dn = 0;
        for (size_t p = 0; p < (size_t)FG_MODEL_W * FG_MODEL_H; p += 53) {
          dacc += (uint64_t)abs((int)s_prevRGB[p * 3] - (int)s_curRGB[p * 3]); dn++;
        }
        g_stats.inDiff.push_back(dn ? (double)dacc / dn : 0.0);

        // 按需抓帧：touch ~/.cache/npu-fg/dump
        static int s_nDumpLeft = 0;
        if (access("/var/home/armada/.cache/npu-fg/dump", F_OK) == 0) {
          unlink("/var/home/armada/.cache/npu-fg/dump");
          s_nDumpLeft = 4;
        }
        // FG_DUMP_ALL=1：每帧都落盘（离线评测用），最多 64 帧
        static const bool s_bDumpAll = getenv("FG_DUMP_ALL") != nullptr;
        static int s_nDumpAll = 0;
        bool bDumpAll = s_bDumpAll && s_nDumpAll < 64;
        if (s_nDumpLeft > 0 || bDumpAll) {
          int i = s_nDumpLeft > 0 ? (4 - s_nDumpLeft) : s_nDumpAll;
          if (s_nDumpLeft > 0) s_nDumpLeft--;
          if (bDumpAll) s_nDumpAll++;
          char nm[96];
          snprintf(nm, sizeof nm, "/tmp/fg_d%d_fused.raw", i);
          FILE* df = fopen(nm, "wb"); if (df) { fwrite(fused.map, 1, (size_t)canvasW * canvasH * 4, df); fclose(df); }
          // 帧副本内部是 RGBA，落盘仍按紧凑 RGB（便于离线分析）
          static std::vector<uint8_t> s_dumpRGB;
          s_dumpRGB.resize((size_t)FG_MODEL_W * FG_MODEL_H * 3);
          auto packRGB = [&](const std::vector<uint8_t>& src) { memcpy(s_dumpRGB.data(), src.data(), s_dumpRGB.size()); };
          snprintf(nm, sizeof nm, "/tmp/fg_d%d_cur.raw", i);
          packRGB(s_curRGB);
          FILE* dc = fopen(nm, "wb"); if (dc) { fwrite(s_dumpRGB.data(), 1, s_dumpRGB.size(), dc); fclose(dc); }
          snprintf(nm, sizeof nm, "/tmp/fg_d%d_prev.raw", i);
          packRGB(s_prevRGB);
          FILE* dp = fopen(nm, "wb"); if (dp) { fwrite(s_dumpRGB.data(), 1, s_dumpRGB.size(), dp); fclose(dp); }
          snprintf(nm, sizeof nm, "/tmp/fg_d%d_flow.raw", i);
          FILE* tf = fopen(nm, "wb"); if (tf) { fwrite(flowQ, 1, tensorBytes(g_outT[0]), tf); fclose(tf); }
          snprintf(nm, sizeof nm, "/tmp/fg_d%d_in6.raw", i);
          FILE* ti = fopen(nm, "wb"); if (ti) { fwrite(g_inB[0].map, 1, tensorBytes(g_inT[0]), ti); fclose(ti); }
          fprintf(stderr, "[fg] dump %d\n", i);
        }
      }

      // 回复：4 个 dup + 1 个本体，层固定取 fds[4]
      int outFds[5];
      bool bDupOk = true;
      for (int i = 0; i < 4; i++) {
        outFds[i] = dup(fused.fd);
        if (outFds[i] < 0) bDupOk = false;
      }
      outFds[4] = fused.fd;
      if (bDupOk) {
        rep.hasFused = 1;
        rep.seq = req.seq;
        rep.width = (uint32_t)canvasW;
        rep.height = (uint32_t)canvasH;
        sendFds(cli, &rep, sizeof rep, outFds, 5);
      } else {
        sendFds(cli, &rep, sizeof rep, nullptr, 0);
      }
      for (int i = 0; i < 4; i++) if (outFds[i] >= 0) close(outFds[i]);

      double tCopy = now_ms();
      frames++;
      g_stats.quantMs.push_back(tQuant - t0);
      g_stats.inferMs.push_back(t1 - tQuant);
      g_stats.copyMs.push_back(tCopy - t1);
      g_stats.fuseMs.push_back(fuseMs);
      if (frames > 0) velaStop();

      if ((frames % 5) == 0) {
        auto avg = [](std::vector<double>& v) { double s2 = 0; for (double x : v) s2 += x; return v.empty() ? 0.0 : s2 / v.size(); };
        double q = avg(g_stats.quantMs), inf = avg(g_stats.inferMs);
        double fu = avg(g_stats.fuseMs), cp = avg(g_stats.copyMs);
        double fdiff = avg(g_stats.fuseDiff), fpx = avg(g_stats.flowPx), idiff = avg(g_stats.inDiff);
        fprintf(stderr, "[fg] frames=%ld dropped=%ld quant=%.2f infer=%.2f fuse=%.2f outcopy=%.2f ms | flowPx=%.2f inDiff=%.1f fuseDiff=%.1f\n",
                frames, dropped, q, inf, fu, cp, fpx, idiff, fdiff);
        FILE* sf = fopen("/run/user/1000/framegen-status.json", "w");
        if (!sf) sf = fopen("/tmp/framegen-status.json", "w");
        if (sf) {
          fprintf(sf,
            "{\"frames\":%ld,\"dropped\":%ld,\"gaps\":%ld,\"dups\":%ld,\"stale\":%ld,\"quantMs\":%.2f,\"inferMs\":%.2f,"
            "\"fuseMs\":%.2f,\"copyMs\":%.2f,\"totalMs\":%.2f,\"fuseDiff\":%.2f,\"flowPx\":%.2f,\"inDiff\":%.2f}\n",
            frames, dropped, s_nGaps, s_nDups, s_nStale, q, inf, fu, cp, q + inf + fu + cp, fdiff, fpx, idiff);
          fclose(sf);
        }
        g_stats = Stats{};
      }

      bufSync(cur, false, false); bufSync(prv, false, false);
      for (int i = 0; i < (int)nf; i++) if (fds[i] >= 0) close(fds[i]);
    }

    close(cli);
    fprintf(stderr, "[fg] client disconnected\n");
  }

  close(srv); unlink(sockPath);
  fprintf(stderr, "[fg] exit\n");
  return 0;
}
