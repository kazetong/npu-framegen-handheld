// gamescope framegen sidecar: 独立进程跑 NPU 光流，通过 unix socket 交换 dma-buf fd
//
// 设计要点（为什么异步）：
//   NPU 光流 p99 = 12.32ms，占 60Hz 预算 73.9%，同步调用必掉帧。
//   所以合成线程只做「拿上一次算好的插帧结果」，NPU 永远在后台跑下一对帧。
//
// 协议：SCM_RIGHTS 传 dma-buf fd，定长头 + 可选 payload
//   request : struct FgRequest { uint32_t magic, w, h; int32_t phase; } + 2 个 fd + 2 个 sem fd
//   response: struct FgReply { uint32_t magic, w, h, status, hasFused, seq; int32_t applied; float flowPx, flowP95, fuseDiff; } + 可选 1 个合成 fd
//   applied=0 时层必须用原帧，禁止拿 1/4 分辨率的合成结果顶替画面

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
#include <linux/dma-buf.h>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <atomic>
#include <thread>
#include <mutex>
#include <chrono>

#include "fuse.hpp"

#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"
#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpMem.h"
#include "HTP/QnnHtpGraph.h"

#define FG_MAGIC_REQUEST  0x46475251u  /* "FGRQ" 带 fd，首次注册 */
#define FG_MAGIC_REPLY    0x46475250u  /* "FGRP" */
#define FG_MAGIC_REQUEST_NEW 0x4647524Eu  /* "FGRN" 帧号变了，这是新的一张 */
#define FG_10BIT_MARK 10u                  /* FgRequest.bpp: 抓帧图是 A2B10G10R10 */
#define FG_MODEL_W 416
#define FG_MODEL_H 240

struct FgRequest {
  uint32_t magic;
  uint32_t width;
  uint32_t height;
  int32_t  phase;
  uint32_t bpp;        // 4 = RGBA8888；10 = A2B10G10R10（HDR swapchain，必须用 10bit 解析）
  uint32_t seq;        // 层侧请求序号，用于回包去重
  uint32_t bgra;       // 1 = 交换链是 BGRA 字节序（需按 B,G,R 读/写）
};

struct FgReply {
  uint32_t magic;
  uint32_t width;
  uint32_t height;
  uint32_t status;
  uint32_t hasFused;   // 1 = 后面跟着合成结果 fd
  uint32_t seq;        // 这份合成帧对应的请求序号
  // 合成质量判定：层只在 applied=1 时才允许拿它替换原帧。
  // flowPx/flowP95/fuseDiff 让「光流是脏读」「画面基本没动」这类情况自动回落到原帧。
  int32_t  applied;
  float    flowPx;
  float    flowP95;
  float    fuseDiff;
  uint32_t inst;       // 这份结果来自哪个实例：0=2线程校验版，1=4线程主实例
  uint32_t mismatch;   // 双跑时检测到不一致的次数（累计）
  uint32_t fuseWidth;  // 合成画布尺寸：层必须按这个尺寸读 fused fd
  uint32_t fuseHeight;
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

// 两个独立 QNN 实例：primary 走高速线程数（HVX=4），shadow 走 2 线程做逐帧校验。
// 为什么主选 4 线程：实测 mlfi 类图 2→4 线程快 26~34%，超分图几乎无收益。
// 为什么不直接用 4：>=3 线程在 HTP v79 上是确定性损坏（每次运行哈希都不同），必须校验。
struct FgInst {
  Qnn_ContextHandle_t ctx = nullptr;
  Qnn_GraphHandle_t   gh  = nullptr;
  std::vector<Qnn_Tensor_t>     inT, outT;
  std::vector<QBuf>             inB, outB;
  std::vector<Qnn_MemHandle_t>  inM, outM;
  int hvx = 0;
  bool bPrimary = false;
};
static FgInst g_inst[2];
static int    g_nInst = 0;
static uint32_t g_nMismatch = 0;

static std::vector<Qnn_Tensor_t> g_inT, g_outT, g_outT2;
static std::vector<QBuf> g_inB, g_outB, g_outB2;
static std::vector<Qnn_MemHandle_t> g_inM, g_outM, g_outM2;
static int g_outSet = 0;
static float g_qs[8]; static int g_qo[8];
// 运行时方向/权重开关：光流符号与 mask 取反，用来 A/B 找正确组合
static float g_flowSign = 1.f;
static int   g_maskInv  = 0;
static int   g_neutral  = 0;   // 调试：忽略 flow/mask/resid，直接 0.5 混合

static bool initQnn(const char* ctxPath, const char* libdir, const char* qparamsPath) {
  std::string d(libdir);
  void* hs = dlopen((d + "/libQnnSystem.so").c_str(), RTLD_NOW | RTLD_LOCAL);
  void* hb = dlopen((d + "/libQnnHtp.so").c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_GLOBAL);
  void* hr = dlopen((d + "/libcdsprpc.so").c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (!hs || !hb || !hr) { fprintf(stderr, "[fg] dlopen failed: %s\n", dlerror()); return false; }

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

  { FILE* f = fopen(qparamsPath, "r"); int nq = 0;
    if (f) { while (nq < 8 && fscanf(f, " %f %d", &g_qs[nq], &g_qo[nq]) == 2) nq++; fclose(f); }
    if (nq < 7) { fprintf(stderr, "[fg] qparams short\n"); return false; } }

  std::vector<uint8_t> bin;
  { FILE* f = fopen(ctxPath, "rb"); if (!f) { fprintf(stderr, "[fg] no ctx %s\n", ctxPath); return false; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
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

  QCK(Q.backendCreate(gLog, nullptr, &BE));
  QCK(Q.deviceCreate(nullptr, nullptr, &DV));

  rAlloc = (RAlloc)dlsym(hr, "rpcmem_alloc");
  rToFd = (RFd)dlsym(hr, "rpcmem_to_fd");

  // 要开几个实例、各用几个 HVX 线程：
  //   FG_TILE=N>1 -> 切块模式：N 个实例各跑一块 tile，全部用 2 线程
  //   否则        -> 单实例 HVX=FG_HVX_PRIMARY(默认2)
  // 为什么不用 3+ 线程：实测 v79 上 4 线程与 2 线程逐字节 100% 不一致（每帧必坏），
  // 双跑校验永远不通过，净收益为负。见 research/hvx-dualrun-20261205.md
  const int nTile = [&] { const char* p = getenv("FG_TILE"); int v = p ? atoi(p) : 1; return (v < 1) ? 1 : (v > 4 ? 4 : v); }();
  const bool bDual = ( nTile > 1 );
  const int nHVXPrimary = [&] { const char* p = getenv("FG_HVX_PRIMARY"); int v = p ? atoi(p) : 2; return v < 1 ? 1 : v; }();
  const int nHVXShadow  = 2;
  const int nWant = bDual ? 2 : 1;

  for (int k = 0; k < nWant; k++) {
    FgInst& I = g_inst[k];
    // 切块模式下每个实例都必须是 2 线程（3+ 线程必然坏）
    I.hvx = ( nTile > 1 ) ? nHVXShadow : nHVXPrimary;
    I.bPrimary = (k == 0);
    QCK(Q.contextCreateFromBinary(BE, DV, nullptr, bin.data(), (Qnn_ContextBinarySize_t)bin.size(), &I.ctx, nullptr));
    QCK(Q.graphRetrieve(I.ctx, gname, &I.gh));
    // 线程数必须在首次 execute 之前设置，之后改无效（QnnHtpGraph.h 的 NOTE）
    {
      QnnHtpGraph_CustomConfig_t hc{};
      hc.option = QNN_HTP_GRAPH_CONFIG_OPTION_NUM_HVX_THREADS;
      hc.numHvxThreads = (uint64_t)I.hvx;
      QnnGraph_Config_t gc{};
      gc.option = QNN_GRAPH_CONFIG_OPTION_CUSTOM;
      gc.customConfig = (QnnGraph_CustomConfig_t)&hc;
      const QnnGraph_Config_t* arr[2] = { &gc, nullptr };
      Qnn_ErrorHandle_t ce = Q.graphSetConfig(I.gh, arr);
      fprintf(stderr, "[fg] inst%d hvx=%d graphSetConfig rc=0x%lx%s\n",
              k, I.hvx, (unsigned long)ce, k == 0 ? " (primary)" : " (shadow)");
    }
    I.inT.assign(gin, gin + nIn);
    I.outT.assign(gout, gout + nOut);
    I.inB.resize(nIn); I.inM.assign(nIn, nullptr);
    I.outB.resize(nOut); I.outM.assign(nOut, nullptr);
    for (uint32_t i = 0; i < nIn; i++) {
      I.inB[i] = allocQBuf(tensorBytes(gin[i]));
      Qnn_MemDescriptor_t md = QNN_MEM_DESCRIPTOR_INIT;
      md.memShape.numDim = tRank(gin[i]); md.memShape.dimSize = (uint32_t*)tDims(gin[i]);
      md.dataType = tDtype(gin[i]);
      QnnMemHtp_Descriptor_t hd; memset(&hd, 0, sizeof hd);
      hd.type = QNN_HTP_MEM_SHARED_BUFFER; hd.size = I.inB[i].size;
      hd.sharedBufferConfig.fd = I.inB[i].fd;
      md.memType = QNN_MEM_TYPE_CUSTOM; md.customInfo = &hd;
      QCK(Q.memRegister(I.ctx, &md, 1, &I.inM[i]));
      tSetMem(I.inT[i], I.inM[i]);
    }
    for (uint32_t i = 0; i < nOut; i++) {
      I.outB[i] = allocQBuf(tensorBytes(gout[i]));
      Qnn_MemDescriptor_t md = QNN_MEM_DESCRIPTOR_INIT;
      md.memShape.numDim = tRank(gout[i]); md.memShape.dimSize = (uint32_t*)tDims(gout[i]);
      md.dataType = tDtype(gout[i]);
      QnnMemHtp_Descriptor_t hd; memset(&hd, 0, sizeof hd);
      hd.type = QNN_HTP_MEM_SHARED_BUFFER; hd.size = I.outB[i].size;
      hd.sharedBufferConfig.fd = I.outB[i].fd;
      md.memType = QNN_MEM_TYPE_CUSTOM; md.customInfo = &hd;
      QCK(Q.memRegister(I.ctx, &md, 1, &I.outM[i]));
      tSetMem(I.outT[i], I.outM[i]);
    }
  }
  g_nInst = nWant;

  // 兼容旧路径：g_inT/g_outT 等仍指向 primary，后面量化/取结果都走它
  g_inT = g_inst[0].inT;
  g_outT = g_inst[0].outT;
  g_outT2.assign(gout, gout + nOut);
  g_inB = g_inst[0].inB;
  g_outB = g_inst[0].outB;
  g_inM = g_inst[0].inM;
  g_outM = g_inst[0].outM;
  g_outB2.resize(nOut); g_outM2.assign(nOut, nullptr);
  for (uint32_t i = 0; i < nOut; i++) {
    g_outB2[i] = allocQBuf(tensorBytes(gout[i]));
    Qnn_MemDescriptor_t md = QNN_MEM_DESCRIPTOR_INIT;
    md.memShape.numDim = tRank(gout[i]); md.memShape.dimSize = (uint32_t*)tDims(gout[i]);
    md.dataType = tDtype(gout[i]);
    QnnMemHtp_Descriptor_t hd; memset(&hd, 0, sizeof hd);
    hd.type = QNN_HTP_MEM_SHARED_BUFFER; hd.size = g_outB2[i].size;
    hd.sharedBufferConfig.fd = g_outB2[i].fd;
    md.memType = QNN_MEM_TYPE_CUSTOM; md.customInfo = &hd;
    QCK(Q.memRegister(g_inst[0].ctx, &md, 1, &g_outM2[i]));
    tSetMem(g_outT2[i], g_outM2[i]);
  }

  for (uint32_t i = 0; i < (uint32_t)g_outT.size(); i++) {
    const uint32_t* dm = tDims(g_outT[i]);
    uint32_t rk = tRank(g_outT[i]);
    const char* nm = isV2(g_outT[i]) ? g_outT[i].v2.name : g_outT[i].v1.name;
    fprintf(stderr, "[fg] OUT[%u] name=%s rank=%u fmt=%d dims=", i, nm ? nm : "?", rk,
      (int)( isV2(g_outT[i]) ? g_outT[i].v2.dataFormat : g_outT[i].v1.dataFormat ));
    for (uint32_t dd = 0; dd < rk && dd < 5; dd++) fprintf(stderr, "%u ", dm[dd]);
    fprintf(stderr, " bytes=%llu\n", (unsigned long long)tensorBytes(g_outT[i]));
  }
  for (uint32_t i = 0; i < (uint32_t)g_inT.size(); i++) {
    const uint32_t* dm = tDims(g_inT[i]);
    uint32_t rk = tRank(g_inT[i]);
    const char* nm = isV2(g_inT[i]) ? g_inT[i].v2.name : g_inT[i].v1.name;
    fprintf(stderr, "[fg] IN[%u] name=%s rank=%u fmt=%d dims=", i, nm ? nm : "?", rk,
      (int)( isV2(g_inT[i]) ? g_inT[i].v2.dataFormat : g_inT[i].v1.dataFormat ));
    for (uint32_t dd = 0; dd < rk && dd < 5; dd++) fprintf(stderr, "%u ", dm[dd]);
    fprintf(stderr, " bytes=%llu\n", (unsigned long long)tensorBytes(g_inT[i]));
  }
  return true;
}

// A2B10G10R10_UNORM_PACK32 → 8bit：4 字节一像素小端，通道位序 R=b0-9 G=b10-19 B=b20-29 A=b30-31。
// 先 >>2 降到 8bit。注意不能按字节取（那是 10bit 字段跨字节，会得到带状噪声）。
static void quantizeFrom10bit(uint8_t* dst, const uint32_t* src, int srcW, int srcH,
                              int dstW, int dstH, float scale, int offset, int srcStridePx = -1) {
  if (srcStridePx <= 0) srcStridePx = srcW;

  static thread_local int s_slot = -1;
  if ( s_slot < 0 )
  {
    static std::atomic<int> s_next{ 0 };
    s_slot = s_next++ & 1;
  }

  // 10bit → 8bit 用定点：out = (v * 255 + 511) / 1023，等价 v * 0.24927…
  static thread_local uint8_t s_cvt[ 1024 ];
  static thread_local bool s_cvtDone = false;
  if ( !s_cvtDone )
  {
    for ( int i = 0; i < 1024; i++ ) s_cvt[ i ] = (uint8_t)( ( i * 255 + 511 ) / 1023 );
    s_cvtDone = true;
  }

  const float k = 1.0f / scale / 255.0f;
  static thread_local uint16_t s_lut[ 2 ][ 256 ];
  static thread_local float s_lutK[ 2 ] = { -1.0f, -1.0f };
  static thread_local int s_lutOff[ 2 ] = { 0, 0 };
  if ( s_lutK[ s_slot ] != k || s_lutOff[ s_slot ] != offset )
  {
    for ( int i = 0; i < 256; i++ )
    {
      int v = (int)( (float)i * k + 0.5f ) + offset;
      s_lut[ s_slot ][ i ] = (uint16_t)( v < 0 ? 0 : ( v > 255 ? 255 : v ) );
    }
    s_lutK[ s_slot ] = k;
    s_lutOff[ s_slot ] = offset;
  }
  const uint16_t *lut = s_lut[ s_slot ];

  struct MapCache { int sw = 0, sh = 0, dw = 0, dh = 0; std::vector<int> rows; std::vector<int> cols; };
  static thread_local MapCache s_cache[ 2 ];
  MapCache &mc = s_cache[ s_slot ];
  if ( mc.sw != srcW || mc.sh != srcH || mc.dw != dstW || mc.dh != dstH )
  {
    mc.sw = srcW; mc.sh = srcH; mc.dw = dstW; mc.dh = dstH;
    mc.rows.resize( dstH );
    for ( int y = 0; y < dstH; y++ )
    {
      int sy = (int)( (float)y * (float)srcH / (float)dstH );
      mc.rows[ y ] = sy >= srcH ? srcH - 1 : sy;
    }
    mc.cols.resize( dstW );
    for ( int x = 0; x < dstW; x++ )
    {
      int sx = (int)( (float)x * (float)srcW / (float)dstW );
      if ( sx >= srcW ) sx = srcW - 1;
      mc.cols[ x ] = sx;
    }
  }

  for ( int y = 0; y < dstH; y++ )
  {
    const uint32_t *row = src + (size_t)mc.rows[ y ] * (size_t)srcStridePx;
    uint8_t *drow = dst + (size_t)y * dstW * 3;
    for ( int x = 0; x < dstW; x++ )
    {
      const uint32_t v = row[ mc.cols[ x ] ];
      drow[ x * 3 + 0 ] = (uint8_t)lut[ s_cvt[ v & 0x3FFu ] ];
      drow[ x * 3 + 1 ] = (uint8_t)lut[ s_cvt[ ( v >> 10 ) & 0x3FFu ] ];
      drow[ x * 3 + 2 ] = (uint8_t)lut[ s_cvt[ ( v >> 20 ) & 0x3FFu ] ];
    }
  }
}

// 把任意尺寸的 NV12 或 RGBA 输入，双线性缩放到 416x240 NHWC uint8 量化
// 这里只支持 RGBA8888（gamescope 的 ARGB8888 / ABGR8888 由调用侧告知字节序）
static void quantizeFromRGBA(uint8_t* dst, const uint8_t* src, int srcW, int srcH,
                             int srcBpp, int rOff, int gOff, int bOff,
                             int dstW, int dstH, float scale, int offset, int srcStridePx = -1) {
  if (srcStridePx <= 0) srcStridePx = srcW;

  // 两条量化线程各占一个 slot（prev / cur），避免静态缓存互相冲垮
  static thread_local int s_slot = -1;
  if ( s_slot < 0 )
  {
    static std::atomic<int> s_next{ 0 };
    s_slot = s_next++ & 1;
  }

  // 整数步进查表：避免逐像素浮点乘法与除法
  const float k = 1.0f / scale / 255.0f;
  // LUT 按 slot 分开（两路 scale/offset 不同，共用会每帧重建）
  static thread_local uint16_t s_lut[ 2 ][ 256 ];
  static thread_local float s_lutK[ 2 ] = { -1.0f, -1.0f };
  static thread_local int s_lutOff[ 2 ] = { 0, 0 };
  if ( s_lutK[ s_slot ] != k || s_lutOff[ s_slot ] != offset )
  {
    for ( int i = 0; i < 256; i++ )
    {
      int v = (int)( (float)i * k + 0.5f ) + offset;
      s_lut[ s_slot ][ i ] = (uint16_t)( v < 0 ? 0 : ( v > 255 ? 255 : v ) );
    }
    s_lutK[ s_slot ] = k;
    s_lutOff[ s_slot ] = offset;
  }
  const uint16_t *lut = s_lut[ s_slot ];

  // 预计算行/列映射。缓存按 (srcW,srcH,dstW,dstH) 区分，
  // 否则两条线程（prev/cur）尺寸不同会互相冲垮缓存、每帧重建。
  struct MapCache {
    int sw = 0, sh = 0, dw = 0, dh = 0;
    std::vector<int> rows;
    std::vector<size_t> cols;
  };
  static thread_local MapCache s_cache[ 2 ];   // 两条线程各用一份
  MapCache &mc = s_cache[ s_slot ];

  if ( mc.sw != srcW || mc.sh != srcH || mc.dw != dstW || mc.dh != dstH )
  {
    mc.sw = srcW; mc.sh = srcH; mc.dw = dstW; mc.dh = dstH;
    mc.rows.resize( dstH );
    for ( int y = 0; y < dstH; y++ )
    {
      int sy = (int)( (float)y * (float)srcH / (float)dstH );
      mc.rows[ y ] = sy >= srcH ? srcH - 1 : sy;
    }
    mc.cols.resize( dstW );
    for ( int x = 0; x < dstW; x++ )
    {
      int sx = (int)( (float)x * (float)srcW / (float)dstW );
      if ( sx >= srcW ) sx = srcW - 1;
      mc.cols[ x ] = (size_t)sx * srcBpp;
    }
  }

  const std::vector<int> &s_rowMap = mc.rows;
  const std::vector<size_t> &s_colOff = mc.cols;

  for ( int y = 0; y < dstH; y++ )
  {
    const uint8_t *row = src + (size_t)s_rowMap[ y ] * (size_t)srcStridePx * srcBpp;
    uint8_t *drow = dst + (size_t)y * dstW * 3;
    for ( int x = 0; x < dstW; x++ )
    {
      const uint8_t *p = row + s_colOff[ x ];
      drow[ x * 3 + 0 ] = (uint8_t)lut[ p[ rOff ] ];
      drow[ x * 3 + 1 ] = (uint8_t)lut[ p[ gOff ] ];
      drow[ x * 3 + 2 ] = (uint8_t)lut[ p[ bOff ] ];
    }
  }
}

static std::atomic<bool> g_running{true};

// CPU 版 warp+融合（复刻 warp_fuse_rgba.comp 的公式）。
// 208x112 只有 2.3 万像素，CPU 单线程 ~1-2ms，比抢 GPU 被游戏帧拖到 10-20ms 划算。
static double cpuFuse( const uint8_t *img0, const uint8_t *img1, int w, int h, int stridePx,
                       const uint8_t *f0, const uint8_t *f1, const uint8_t *mk, const uint8_t *rs,
                       int mw, int mh, int chR, int chG, int chB,
                       float qF0s, int qF0o, float qF1s, int qF1o, float qMs, float qRs, int qRo,
                       uint8_t *out, int srcW = 0, int srcH = 0 )
{
  // w,h    = 输出画布分辨率（可小于抓帧分辨率，用于 720p 上限）
  // mw,mh  = 光流模型分辨率
  // srcW,H = 源帧（抓帧）分辨率；为 0 时假定等于 w,h
  if ( srcW <= 0 ) srcW = w;
  if ( srcH <= 0 ) srcH = h;
  const float uxScale = (float)srcW / (float)w;
  const float uyScale = (float)srcH / (float)h;
  // 光流/mask/resid 从模型分辨率双线性采样到输出分辨率，光流再按比例换算成输出像素单位。
  double t0 = now_ms();
  const uint32_t NP = (uint32_t)mw * (uint32_t)mh;
  const float kx = (float)w / (float)mw;
  const float ky = (float)h / (float)mh;

  // QNN 输出是 NHWC（交错）：flow [H,W,2]、mask [H,W,1]、resid [H,W,3]。
  // 按通道 + 双线性采样，nch = 每像素通道数。
  auto sampleChan = [&]( const uint8_t *base, int ch, int nch, float px, float py ) -> float {
    float cx = px < 0.f ? 0.f : ( px > (float)( mw - 1 ) ? (float)( mw - 1 ) : px );
    float cy = py < 0.f ? 0.f : ( py > (float)( mh - 1 ) ? (float)( mh - 1 ) : py );
    int x0 = (int)cx, y0 = (int)cy;
    int x1 = x0 + 1; if ( x1 > mw - 1 ) x1 = mw - 1;
    int y1 = y0 + 1; if ( y1 > mh - 1 ) y1 = mh - 1;
    float fx = cx - (float)x0, fy = cy - (float)y0;
    const size_t i00 = ( (size_t)y0 * mw + x0 ) * nch + ch;
    const size_t i10 = ( (size_t)y0 * mw + x1 ) * nch + ch;
    const size_t i01 = ( (size_t)y1 * mw + x0 ) * nch + ch;
    const size_t i11 = ( (size_t)y1 * mw + x1 ) * nch + ch;
    float a = base[ i00 ], b = base[ i10 ], c = base[ i01 ], d = base[ i11 ];
    return ( a * ( 1.f - fx ) + b * fx ) * ( 1.f - fy ) + ( c * ( 1.f - fx ) + d * fx ) * fy;
  };

  auto sampleImg = [&]( const uint8_t *img, float sx, float sy, float &r, float &g, float &b ) {
    float cx = sx < 0.f ? 0.f : ( sx > (float)( srcW - 1 ) ? (float)( srcW - 1 ) : sx );
    float cy = sy < 0.f ? 0.f : ( sy > (float)( srcH - 1 ) ? (float)( srcH - 1 ) : sy );
    int x0 = (int)cx, y0 = (int)cy;
    int x1 = x0 + 1; if ( x1 > srcW - 1 ) x1 = srcW - 1;
    int y1 = y0 + 1; if ( y1 > srcH - 1 ) y1 = srcH - 1;
    float fx = cx - (float)x0, fy = cy - (float)y0;
    const uint32_t *row0 = (const uint32_t *)( img + (size_t)y0 * stridePx * 4 );
    const uint32_t *row1 = (const uint32_t *)( img + (size_t)y1 * stridePx * 4 );
    uint32_t p00 = row0[ x0 ], p10 = row0[ x1 ], p01 = row1[ x0 ], p11 = row1[ x1 ];
    auto ch = []( uint32_t v, int sh ) { return (float)( ( v >> sh ) & 0xFF ) / 255.0f; };
    float r00 = ch( p00, chR * 8 ), g00 = ch( p00, chG * 8 ), b00 = ch( p00, chB * 8 );
    float r10 = ch( p10, chR * 8 ), g10 = ch( p10, chG * 8 ), b10 = ch( p10, chB * 8 );
    float r01 = ch( p01, chR * 8 ), g01 = ch( p01, chG * 8 ), b01 = ch( p01, chB * 8 );
    float r11 = ch( p11, chR * 8 ), g11 = ch( p11, chG * 8 ), b11 = ch( p11, chB * 8 );
    float rx0 = r00 + ( r10 - r00 ) * fx, gx0 = g00 + ( g10 - g00 ) * fx, bx0 = b00 + ( b10 - b00 ) * fx;
    float rx1 = r01 + ( r11 - r01 ) * fx, gx1 = g01 + ( g11 - g01 ) * fx, bx1 = b01 + ( b11 - b01 ) * fx;
    r = rx0 + ( rx1 - rx0 ) * fy;
    g = gx0 + ( gx1 - gx0 ) * fy;
    b = bx0 + ( bx1 - bx0 ) * fy;
  };

  #pragma omp parallel for schedule(static)
  for ( int y = 0; y < h; y++ )
  {
    for ( int x = 0; x < w; x++ )
    {
      float mx = ( (float)x + 0.5f ) * (float)mw / (float)w - 0.5f;
      float my = ( (float)y + 0.5f ) * (float)mh / (float)h - 0.5f;
      // 光流幅值钳制：模型在遮挡/场景切换时会输出离谱的位移，
      // 不钳制会把画面采样到边界外，产生扭曲/拉扯的插帧。
      const float kMaxFlow = 0.25f;
      auto clampFlow = [&]( float v, float scaled ) { return v < -kMaxFlow * scaled ? -kMaxFlow * scaled : ( v > kMaxFlow * scaled ? kMaxFlow * scaled : v ); };
      float fx0 = clampFlow( ( sampleChan( f0, 0, 2, mx, my ) + (float)qF0o ) * qF0s * kx, (float)w ) * g_flowSign;
      float fy0 = clampFlow( ( sampleChan( f0, 1, 2, mx, my ) + (float)qF0o ) * qF0s * ky, (float)h ) * g_flowSign;
      float fx1 = clampFlow( ( sampleChan( f1, 0, 2, mx, my ) + (float)qF1o ) * qF1s * kx, (float)w ) * g_flowSign;
      float fy1 = clampFlow( ( sampleChan( f1, 1, 2, mx, my ) + (float)qF1o ) * qF1s * ky, (float)h ) * g_flowSign;
      float mVal = sampleChan( mk, 0, 1, mx, my ) * qMs;
      float resR = ( sampleChan( rs, 0, 3, mx, my ) + (float)qRo ) * qRs;
      float resG = ( sampleChan( rs, 1, 3, mx, my ) + (float)qRo ) * qRs;
      float resB = ( sampleChan( rs, 2, 3, mx, my ) + (float)qRo ) * qRs;
      if ( g_neutral )
      {
        // 1=memcpy(在函数末尾)；2=全零混合；3=只保留真实光流；4=只保留真实 mask；5=只保留真实 resid
        if ( g_neutral == 2 ) { fx0 = fy0 = fx1 = fy1 = 0.f; mVal = 0.5f; resR = resG = resB = 0.f; }
        else if ( g_neutral == 3 ) { mVal = 0.5f; resR = resG = resB = 0.f; }
        else if ( g_neutral == 4 ) { fx0 = fy0 = fx1 = fy1 = 0.f; resR = resG = resB = 0.f; }
        else if ( g_neutral == 5 ) { fx0 = fy0 = fx1 = fy1 = 0.f; mVal = 0.5f; }
      }

      float w0r, w0g, w0b, w1r, w1g, w1b;
      // 注意：sampleImg 内部按「像素中心 = x+0.5」做双线性，所以坐标直接给 x+flow，
      // 不能额外再 +0.5，否则每个像素都会落在两像素之间 → 半像素模糊。
      // 光流是输出画布单位，采样源图时换成源像素坐标
      sampleImg( img0, ( (float)x + fx0 ) * uxScale, ( (float)y + fy0 ) * uyScale, w0r, w0g, w0b );
      sampleImg( img1, ( (float)x + fx1 ) * uxScale, ( (float)y + fy1 ) * uyScale, w1r, w1g, w1b );

      float m = mVal < 0.f ? 0.f : ( mVal > 1.f ? 1.f : mVal );
      if ( g_maskInv ) m = 1.f - m;
      auto cl = []( float v ) { return v < 0.f ? 0.f : ( v > 1.f ? 1.f : v ); };
      float r = cl( m * w0r + ( 1.f - m ) * w1r + resR );
      float g = cl( m * w0g + ( 1.f - m ) * w1g + resG );
      float b = cl( m * w0b + ( 1.f - m ) * w1b + resB );

      uint8_t *o = out + ( (size_t)y * w + x ) * 4;
      o[ chR ] = (uint8_t)( r * 255.0f + 0.5f );
      o[ chG ] = (uint8_t)( g * 255.0f + 0.5f );
      o[ chB ] = (uint8_t)( b * 255.0f + 0.5f );
      o[ 3 ] = 255;
    }
  }
  // 调试模式 1：直接 memcpy 当前帧，用来判断是「采样错」还是「输出/别名错」
  if ( g_neutral == 1 && img1 != nullptr && out != nullptr )
    memcpy( out, img1, (size_t)w * h * 4 );
  return now_ms() - t0;
}

static bool g_bFuseReady = false;
struct Stats { std::vector<double> quantMs, inferMs, copyMs, fuseMs, fuseDiff, flowPx, inDiff, flowRaw; };
static Stats g_stats;

static int64_t recvFds(int sock, void* hdr, size_t hdrLen, int* fds, int maxFds) {
  struct iovec iov{ hdr, hdrLen };
  char cbuf[CMSG_SPACE(sizeof(int) * 4)];
  struct msghdr msg{};
  msg.msg_iov = &iov; msg.msg_iovlen = 1;
  msg.msg_control = cbuf; msg.msg_controllen = sizeof cbuf;
  ssize_t n = recvmsg(sock, &msg, 0);
  if (n <= 0) return -1;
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
  char cbuf[CMSG_SPACE(sizeof(int) * 4)];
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

int main(int argc, char** argv) {
  const char* sockPath = argc > 1 ? argv[1] : "/run/user/1000/gamescope-framegen.sock";
  const char* ctxPath = argc > 2 ? argv[2] : "/var/home/armada/npu-fg/cbgen/outflowc/ifrnetflowc_ctx.bin.bin";
  const char* libdir = argc > 3 ? argv[3] : "/var/home/armada/npu-fg/cbgen/lib";
  const char* qparams = argc > 4 ? argv[4] : "/var/home/armada/npu-fg/cbgen/qparams_c.txt";

  setenv("ADSP_LIBRARY_PATH", "/usr/lib/rfsa/adsp", 1);
  setvbuf(stderr, nullptr, _IOLBF, 0);

  fprintf(stderr, "[fg] loading QNN...\n");
  if (!initQnn(ctxPath, libdir, qparams)) { fprintf(stderr, "[fg] QNN init failed\n"); return 1; }
  fprintf(stderr, "[fg] QNN ready\n");

  unlink(sockPath);
  int srv = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (srv < 0) { perror("[fg] socket"); return 1; }
  struct sockaddr_un addr{}; addr.sun_family = AF_UNIX;
  strncpy(addr.sun_path, sockPath, sizeof(addr.sun_path) - 1);
  if (bind(srv, (struct sockaddr*)&addr, sizeof addr) < 0) { perror("[fg] bind"); return 1; }
  if (listen(srv, 4) < 0) { perror("[fg] listen"); return 1; }
  // 游戏进程以 armada 用户运行，unix socket 连接需要写权限
  chmod(sockPath, 0666);
  // 初始化 GPU 合成（独立 VkDevice，与 layer 完全隔离）
  // 合成画布分辨率：FG_FUSE_FULL=1 时按抓帧分辨率做合成（1080p），而不是 416x240。
  // 这是清晰度的根本 -- 416x240 放大回 1080p 等于先丢 8 倍细节再补。
  static const bool s_bFuseFull = getenv( "FG_FUSE_FULL" ) != nullptr;
  // 合成画布上限：掌机 720p 够用（fuse 0.94ms），1080p 要 1.88ms 且 fd 大 20 倍
  static const int s_nFuseCapH = [&] {
    const char* p = getenv( "FG_FUSE_MAX_H" );
    int v = p ? atoi( p ) : 720;
    if ( v < 240 ) v = 240;
    if ( v > 1200 ) v = 1200;
    return v;
  }();
  const int nFuseMaxW = s_bFuseFull ? 1920 : FG_MODEL_W;
  const int nFuseMaxH = s_bFuseFull ? s_nFuseCapH : FG_MODEL_H;
  fprintf( stderr, "[fg] fuse canvas %dx%d (%s)\n", nFuseMaxW, nFuseMaxH,
           s_bFuseFull ? "full capture res" : "model res" );
  if ( Fuse::Init( "/var/home/armada/npu-fg/fuse/warp_fuse_rgba.spv", nFuseMaxW, nFuseMaxH,
                   FG_MODEL_W, FG_MODEL_H ) )
  {
    g_bFuseReady = true;
    fprintf(stderr, "[fg] GPU fuse ready\n");
  }
  else
    fprintf(stderr, "[fg] GPU fuse unavailable, raw tensors only\n");

  fprintf(stderr, "[fg] listening on %s\n", sockPath);

  while (g_running.load()) {
  int cli = accept(srv, nullptr, nullptr);
  if (cli < 0) { if (errno == EINTR) continue; perror("[fg] accept"); break; }
  fprintf(stderr, "[fg] client connected\n");
  // 一帧合成结果 390KB，默认 SNDBUF(~208KB) 会让 send 阻塞到对端下一次 present
  // （实测 outcopy 8~9ms）。放大发送缓冲让 send 立即返回。
  {
    int snd = 1 << 20;
    setsockopt(cli, SOL_SOCKET, SO_SNDBUF, &snd, sizeof snd);
  }

  // 每个请求：2 个输入 fd（上帧、当前帧）
  // 配对协议：层在 request.magic 上打「换新」标记（FG_MAGIC_REQUEST_NEW），
  // 表示 fd[1] 是一张新画面，fd[0] 与上一次的 fd[1] 是同一张。收到 NEW 之前重发的
  // 请求一律只回复上一轮结果，绝不把同一帧当成前后两帧去做光流（纯色图会跑到 NaNs）。
  bool bHavePrev = false, bHavePair = false;
  std::vector<uint8_t> prevRGBA, currRGBA;
  std::vector<uint8_t> lastFused;
  size_t s_nLastFusedBytes = 0;
  int prevW = 0, prevH = 0, prevBpp = 0;
  // 帧格：层每次送一张新画面都带 slot（0=上一帧 1=当前帧）。
  // 配对规则 = slot 必须换（上轮送的 0，这轮必须是 1），且内容不能与上轮相同。
  // 只比 fd 不够：池化会复用同一对 fd，游戏卡住时内容完全一样却换了 fd，
  // 那样会拿同一张图当「前后两帧」，插帧结果就是静止画面（看起来像帧序紊乱）。
  int lastSlot = -1;
  bool bHaveLast = false;
  long s_nStalled = 0;
  long s_nGaps = 0;
  long s_nDups = 0;
  long s_nStale = 0;
  uint32_t lastSeq = 0;
  uint32_t s_nLastFusedSeq = 0;   // 上一次真正算出的合成帧对应的请求序号

  long frames = 0, dropped = 0;
  double statSum = 0; int statN = 0;

  // wine 会启动多个进程，每个都加载 Vulkan 层并连接本 socket，但只有渲染进程会真的送帧。
  // 本进程单线程一次只服务一个客户端：如果先连上的是不发帧的进程，渲染进程的连接会
  // 一直排在 backlog 里，层侧 sendmsg 永久 EAGAIN（实测卡死黑屏）。
  // 对策：首个请求 2 秒没来就踢掉这个客户端，继续 accept 下一个。
  {
    struct pollfd pf{ cli, POLLIN, 0 };
    int pr = poll(&pf, 1, 2000);
    if (pr <= 0) {
      fprintf(stderr, "[fg] client idle 2s, dropping\n");
      close(cli);
      continue;
    }
  }

  while (g_running.load()) {
    FgRequest req{};
    int fds[4] = {-1, -1, -1, -1};
    int64_t nf = recvFds(cli, &req, sizeof req, fds, 4);
    if (nf < 0) { close(cli); fprintf(stderr, "[fg] client disconnected\n"); break; }

    // 排空积压，只处理最新的一对。
    // 一旦本进程偶发变慢，socket 里会堆起请求；而层只有 2 张 ping-pong 缓冲，
    // 处理旧请求时那两张图早已被新帧覆盖 → 插出陈旧/错配的坏帧。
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

    // 运行时 A/B 开关：光流方向符号 / mask 取反
    {
      static uint32_t s_nCfgN = 0;
      if ( ( s_nCfgN++ & 31 ) == 0 )
      {
        FILE *ff = fopen( "/var/home/armada/.cache/npu-fg/flow_sign", "r" );
        if ( ff ) { int v = 1; if ( fscanf( ff, "%d", &v ) == 1 ) g_flowSign = ( v < 0 ) ? -1.f : 1.f; fclose( ff ); }
        FILE *mf = fopen( "/var/home/armada/.cache/npu-fg/mask_inv", "r" );
        if ( mf ) { int v = 0; if ( fscanf( mf, "%d", &v ) == 1 ) g_maskInv = v ? 1 : 0; fclose( mf ); }
        FILE *nf = fopen( "/var/home/armada/.cache/npu-fg/neutral_fuse", "r" );
        if ( nf ) { int v = 0; if ( fscanf( nf, "%d", &v ) == 1 ) g_neutral = v ? 1 : 0; fclose( nf ); }
      }
    }

    const int slot = (int)req.phase;
    const bool bSlotNew = (slot >= 0 && slot != lastSlot);
    const bool bFresh = (req.magic == FG_MAGIC_REQUEST_NEW) && bSlotNew;
    // 序号不连续 = 层侧有丢帧，这一对不是相邻帧；用它插帧会拉出扭曲画面，直接跳过。
    // 序号不连续 = 层侧有丢帧，这一对不是相邻帧；用它插帧会拉出扭曲画面，直接跳过。
    // 但排空积压后处理的是最新请求，它的两张缓冲就是最近两帧，允许插帧。
    const bool bGap = bFresh && !bDrained && lastSeq != 0 && req.seq != lastSeq + 1;
    if (bFresh) lastSeq = req.seq;
    if (req.magic != FG_MAGIC_REQUEST && !bFresh) { fprintf(stderr, "[fg] bad magic\n"); break; }

    // 尺寸必须报模型输出分辨率（416x240），不是输入画面尺寸
    FgReply rep{ FG_MAGIC_REPLY, FG_MODEL_W, FG_MODEL_H, 0, 0, 0 };

    if (nf < 2 || fds[0] < 0 || fds[1] < 0) {
      dropped++;
      rep.status = 2;
      sendFds(cli, &rep, sizeof rep, nullptr, 0);
      for (int i = 0; i < nf; i++) if (fds[i] >= 0) close(fds[i]);
      continue;
    }

    // 重复请求：同一个游戏帧又发过来了（层在等同一批结果）。
    // 直接回上一轮结果，绝不拿同一张图当「前后两帧」去算光流（纯色图会跑飞）。
    if (!bFresh) {
      s_nDups++;
      // 重复请求不再回上一张合成帧：省掉每帧 230KB 的 lastFused 拷贝（RE3 下这是延迟大头）
      sendFds(cli, &rep, sizeof rep, nullptr, 0);
      for (int i = 0; i < nf; i++) if (fds[i] >= 0) close(fds[i]);
      continue;
    }

    if (bGap) {
      s_nGaps++;
      rep.hasFused = 0;
      sendFds(cli, &rep, sizeof rep, nullptr, 0);
      for (int i = 0; i < nf; i++) if (fds[i] >= 0) close(fds[i]);
      lastSlot = slot;
      continue;
    }

    int W = (int)req.width, H = (int)req.height;
    size_t need = (size_t)W * H * 4;

    if (prevW != W || prevH != H) {
      prevRGBA.assign(need, 0);
      currRGBA.assign(need, 0);
      prevW = W; prevH = H; prevBpp = 4;
    }

    // fd[0] 是 prev，fd[1] 是 current；两者都是 dma-buf，按 offset/stride 解析
    // 尺寸可能带 padding（stride != width*4），所以先 fstat 拿真实大小
    struct stat stCur{}, stPrv{};
    if ( fstat( fds[1], &stCur ) < 0 || fstat( fds[0], &stPrv ) < 0 ) {
      dropped++; rep.status = 3;
      sendFds(cli, &rep, sizeof rep, nullptr, 0);
      for (int i = 0; i < nf; i++) if (fds[i] >= 0) close(fds[i]);
      continue;
    }

    static const bool s_bNoMap = getenv("FG_NOMAP") != nullptr;
    // 缓存映射：同一个 fd 反复 mmap/munmap 会让 Adreno 反复做导入/导出，
    // 这是之前掉帧的真正原因（Vela 层就是常驻导入一次，所以不掉帧）。
    struct MappedFd {
      int fd = -1;
      void *map = MAP_FAILED;
      uint64_t size = 0;
    };
    static MappedFd s_cache[ 2 ];
    auto getMap = [&]( int slot, int fd, uint64_t size ) -> QBuf {
      QBuf b{ nullptr, fd, size };
      if ( s_bNoMap ) { b.map = MAP_FAILED; return b; }
      MappedFd &c = s_cache[ slot ];
      if ( c.fd == fd && c.size == size && c.map != MAP_FAILED ) {
        b.map = c.map;   // 复用
        return b;
      }
      if ( c.map != MAP_FAILED ) munmap( c.map, c.size );
      c.fd = fd; c.size = size;
      c.map = mmap( nullptr, size, PROT_READ, MAP_SHARED, fd, 0 );
      b.map = c.map;
      return b;
    };
    {
      static int s_nL = 0;
      if ( s_nL++ < 3 )
        fprintf(stderr, "[fg] incoming fd=%d (cached=%d)\n", fds[1], s_cache[0].fd);
    }
    QBuf cur = getMap( 0, fds[1], (uint64_t)stCur.st_size );
    QBuf prv = getMap( 1, fds[0], (uint64_t)stPrv.st_size );

    if (cur.map == MAP_FAILED || prv.map == MAP_FAILED) {
      dropped++; rep.status = 3;
      // 缓存里保留映射，失败路径也不 munmap
      sendFds(cli, &rep, sizeof rep, nullptr, 0);
      for (int i = 0; i < nf; i++) if (fds[i] >= 0) close(fds[i]);
      continue;
    }

    bufSync(cur, true, false);
    bufSync(prv, true, false);

    double t0 = now_ms();

    // 关键优化：跨进程 dma-buf 映射上做逐字节随机读会触发大量 cache miss
    // （实测 19ms），而 memcpy 顺序读取只要 0.27ms。
    // 所以先整体拷到本地缓冲，再从本地做量化（总计约 0.65ms）。
    //
    // 帧格约定：slot1 = 当前帧，slot0 = 上一帧。层每次送两张 fd：fd0 是另一格、
    // fd1 是 slot 那一格。按 slot 决定本张放哪边，绝不按「收到的顺序」猜——
    // 池化 fd + 非阻塞收发会让顺序与实际帧序脱钩，那是帧序紊乱的直接原因。
    static std::vector<uint8_t> s_bufA;
    static std::vector<uint8_t> s_bufB;   // A/B 固定对应 slot 0/1
    std::vector<uint8_t> &thisBuf = ( slot == 0 ) ? s_bufA : s_bufB;
    std::vector<uint8_t> &otherBuf = ( slot == 0 ) ? s_bufB : s_bufA;
    if ( thisBuf.size() != cur.size ) thisBuf.resize( cur.size );
    if ( otherBuf.size() != prv.size ) otherBuf.resize( prv.size );
    memcpy( thisBuf.data(), cur.map, cur.size );
    memcpy( otherBuf.data(), prv.map, prv.size );
    // 内容级去重：游戏静止时每帧 present 的画面逐字节相同（HUD 不动），
    // 拿两张一样的图算光流只会得到 0 光流 + 静止插帧，白白浪费 12ms NPU。
    // 只比这一格与上轮同格的内容，命中就当重复请求处理（回上一轮结果）。
    {
      static std::vector<uint8_t> s_lastSame;
      static int s_lastSlotSeen = -1;
      static uint64_t s_smallHash = 0;
      // 快速摘要：每 997 字节取一个采样点，避免 400KB × 每帧 memcmp
      uint64_t h = 1469598103934665603ull;
      for ( size_t i = 0; i + 3 < cur.size; i += 997 )
        for ( int k = 0; k < 4; k++ ) { h ^= ((const uint8_t*)cur.map)[ i + k ]; h *= 1099511628211ull; }
      (void)s_lastSame; (void)s_lastSlotSeen;
      if ( h == s_smallHash && s_lastSlotSeen == slot ) {
        s_nStalled++;
        if ( s_nStalled % 120 == 1 )
          fprintf( stderr, "[fg] frame stalled (same content), skipping flow\n" );
        if ( bHavePair && s_nLastFusedBytes > 0 ) {
          // 静止画面同样不回旧帧：层有帧序号去重，回旧帧只会白费一次拷贝
          sendFds( cli, &rep, sizeof rep, nullptr, 0 );
        } else {
          sendFds( cli, &rep, sizeof rep, nullptr, 0 );
        }
        for ( int i = 0; i < nf; i++ ) if ( fds[ i ] >= 0 ) close( fds[ i ] );
        continue;
      }
      s_smallHash = h;
      s_lastSlotSeen = slot;
    }
    lastSlot = slot;
    // 合成永远按「prev 在前、cur 在后」喂网络：光流方向与插帧时序都依赖这个顺序，
    // 交换会让运动方向反掉（插帧变成残影/回跳）。
    const std::vector<uint8_t> &s_localPrev = ( slot == 0 ) ? otherBuf : thisBuf;
    const std::vector<uint8_t> &s_localCur  = ( slot == 0 ) ? thisBuf  : otherBuf;

    // HDR 会话的抓帧图是 A2B10G10R10：必须按 10bit 字段解析，按字节读会得到带状噪声。
    const bool b10 = ( req.bpp == FG_10BIT_MARK );
    // 8bit 交换链可能是 RGBA 或 BGRA 字节序，必须按真实顺序读/写
    const int chR = req.bgra ? 2 : 0;
    const int chG = 1;
    const int chB = req.bgra ? 0 : 2;
    {
      std::thread t0([&]{
        bufSync(g_inB[0], true, true);
        if ( b10 )
          quantizeFrom10bit((uint8_t*)g_inB[0].map, (const uint32_t*)s_localPrev.data(), prevW, prevH,
                            FG_MODEL_W, FG_MODEL_H, g_qs[0], g_qo[0], (int)(prv.size / (uint64_t)prevH / 4));
        else
          quantizeFromRGBA((uint8_t*)g_inB[0].map, s_localPrev.data(), prevW, prevH, 4, chR, chG, chB,
                           FG_MODEL_W, FG_MODEL_H, g_qs[0], g_qo[0], (int)(prv.size / (uint64_t)prevH / 4));
        bufSync(g_inB[0], false, true);
      });
      bufSync(g_inB[1], true, true);
      if ( b10 )
        quantizeFrom10bit((uint8_t*)g_inB[1].map, (const uint32_t*)s_localCur.data(), W, H,
                          FG_MODEL_W, FG_MODEL_H, g_qs[1], g_qo[1], (int)(cur.size / (uint64_t)H / 4));
      else
        quantizeFromRGBA((uint8_t*)g_inB[1].map, s_localCur.data(), W, H, 4, chR, chG, chB,
                         FG_MODEL_W, FG_MODEL_H, g_qs[1], g_qo[1], (int)(cur.size / (uint64_t)H / 4));
      bufSync(g_inB[1], false, true);
      t0.join();
    }

    bufSync(g_inB[2], true, true);
    ((uint8_t*)g_inB[2].map)[0] = (uint8_t)std::max(0, std::min(255, (int)lround(0.5f / g_qs[2]) + g_qo[2]));
    bufSync(g_inB[2], false, true);

    double tQuant = now_ms();
    int curSet = g_outSet; g_outSet ^= 1;
    auto& outB = (curSet == 0) ? g_outB : g_outB2;
    auto& outT = (curSet == 0) ? g_outT : g_outT2;

    Qnn_ErrorHandle_t e;
    uint32_t uUsedInst = 0;
    (void)0;
    e = Q.graphExecute(g_inst[0].gh, g_inst[0].inT.data(), (uint32_t)g_inst[0].inT.size(),
                       outT.data(), (uint32_t)outT.size(), nullptr, nullptr);
    const double t1 = now_ms();
    rep.inst = uUsedInst;
    rep.mismatch = g_nMismatch;

    if (e != QNN_SUCCESS) {
      dropped++; rep.status = 4;
      bufSync(cur, false, false); bufSync(prv, false, false);
      sendFds(cli, &rep, sizeof rep, nullptr, 0);
      for (int i = 0; i < nf; i++) if (fds[i] >= 0) close(fds[i]);
      continue;
    }

    // 把 S 个输出张量（planar uint8）原样回传给调用侧，合成在 gamescope 里做
    // 顺序：flow0, flow1, mask, resid
    std::vector<QBuf> outs(outB.size());
    std::vector<int> outFds(outB.size(), -1);
    for (size_t i = 0; i < outB.size(); i++) {
      outs[i] = outB[i];
      outs[i].pooled = true;   // QNN 缓冲，不能 close
      outFds[i] = outB[i].fd;
    }
    bool bOutOk = true;
    for (auto& o : outs) if (!o.map) bOutOk = false;
    if (!bOutOk) {
      dropped++; rep.status = 5;
      for (int i = 0; i < nf; i++) if (fds[i] >= 0) close(fds[i]);
      sendFds(cli, &rep, sizeof rep, nullptr, 0);
      continue;
    }

    // GPU 合成：把两帧 RGBA + 光流/mask/resid 融成插帧结果
    std::vector<int> allFds = outFds;
    if ( g_bFuseReady )
    {
      {
        static int s_nDump = 0;
        if ( s_nDump++ == 8 )
        {
          FILE *f = fopen( "/tmp/fg_img_src.raw", "wb" );
          if ( f ) { fwrite( cur.map, 1, cur.size, f ); fclose( f );
            fprintf( stderr, "[fg] dumped src %dx%d stride=%d size=%llu\n",
              W, H, (int)(cur.size/(uint64_t)H/4), (unsigned long long)cur.size ); }
        }
      }
      {
        static int s_nD = 0;
        if ( s_nD++ == 10 )
        {
          FILE *f1 = fopen( "/tmp/fg_flow0.raw", "wb" );
          if ( f1 ) { fwrite( outB[0].map, 1, tensorBytes(g_outT[0]), f1 ); fclose( f1 ); }
          FILE *f2 = fopen( "/tmp/fg_mask.raw", "wb" );
          if ( f2 ) { fwrite( outB[2].map, 1, tensorBytes(g_outT[2]), f2 ); fclose( f2 ); }
          FILE *f3 = fopen( "/tmp/fg_resid.raw", "wb" );
          if ( f3 ) { fwrite( outB[3].map, 1, tensorBytes(g_outT[3]), f3 ); fclose( f3 ); }
          fprintf( stderr, "[fg] dumped tensors flow0=%llu mask=%llu resid=%llu\n",
            (unsigned long long)tensorBytes(outT[0]), (unsigned long long)tensorBytes(outT[2]),
            (unsigned long long)tensorBytes(outT[3]) );
        }
      }
      // 合成要的是 8bit RGBA：10bit 会话不能直接把 10bit 像素当 RGBA 喂进去
      // （warp 按字节读会取到字段碎片），这里用整段打包转换成临时 RGBA8 缓冲。
      std::vector<uint8_t> packPrev, packCur;
      const uint8_t *imgPrev = (const uint8_t*)prv.map;
      const uint8_t *imgCur = (const uint8_t*)cur.map;
      if ( b10 )
      {
        auto pack10 = [&]( std::vector<uint8_t>& dst, const std::vector<uint8_t>& srcLocal, size_t npx ) {
          dst.resize( npx * 4 );
          const uint32_t *sp = (const uint32_t*)srcLocal.data();
          for ( size_t i = 0; i < npx * 4; i += 4 )
          {
            const uint32_t v = sp[ i >> 2 ];
            dst[ i + 0 ] = (uint8_t)( ( ( v & 0x3FFu ) * 255 + 511 ) / 1023 );
            dst[ i + 1 ] = (uint8_t)( ( ( ( v >> 10 ) & 0x3FFu ) * 255 + 511 ) / 1023 );
            dst[ i + 2 ] = (uint8_t)( ( ( ( v >> 20 ) & 0x3FFu ) * 255 + 511 ) / 1023 );
            dst[ i + 3 ] = 255;
          }
        };
        pack10( packPrev, s_localPrev, (size_t)prevW * prevH );
        pack10( packCur, s_localCur, (size_t)W * H );
        imgPrev = packPrev.data();
        imgCur = packCur.data();
      }
      // 合成画布 = 抓帧分辨率，但高度受 FG_FUSE_MAX_H 上限约束（默认 720）。
      // 掌机上 720p 已经够了：fuse 0.94ms vs 1080p 1.88ms，fd 小一半。
      int nOutW = prevW, nOutH = prevH;
      if ( s_bFuseFull && nOutH > s_nFuseCapH )
      {
        nOutW = (int)( ( (long long)prevW * s_nFuseCapH + prevH / 2 ) / prevH );
        nOutW &= ~1;
        nOutH = s_nFuseCapH & ~1;
        if ( nOutW < 2 || nOutH < 2 ) { nOutW = prevW; nOutH = prevH; }
      }
      if ( !s_bFuseFull ) { nOutW = FG_MODEL_W; nOutH = FG_MODEL_H; }
      size_t sz = (size_t)nOutW * nOutH * 4;
      s_nLastFusedBytes = sz;
      QBuf fused = poolGet( sz );
      if ( fused.map )
      {
        // 帧图已经在本地缓冲（s_localPrev/s_localCur，8bit）或 pack 缓冲（10bit）里，
        // 不要再去 memcpy dma-buf（那是 5ms 级开销）。张量仍要从 dma-buf 拷一次。
        static std::vector<uint8_t> lF0, lF1, lMk, lRs;
        const uint8_t *pLocalPrev = imgPrev;
        const uint8_t *pLocalCur = imgCur;
        int stridePrev = (int)( prv.size / (uint64_t)prevH / 4 );
        int strideCur = (int)( cur.size / (uint64_t)H / 4 );
        if ( !b10 )
        {
          pLocalPrev = s_localPrev.data();
          pLocalCur = s_localCur.data();
          stridePrev = (int)( s_localPrev.size() / (uint64_t)prevH / 4 );
          strideCur = (int)( s_localCur.size() / (uint64_t)H / 4 );
        }
        #pragma omp parallel sections
        {
          #pragma omp section
          lF0.assign( (const uint8_t*)outB[0].map, (const uint8_t*)outB[0].map + tensorBytes( outT[0] ) );
          #pragma omp section
          lF1.assign( (const uint8_t*)outB[1].map, (const uint8_t*)outB[1].map + tensorBytes( outT[1] ) );
          #pragma omp section
          lMk.assign( (const uint8_t*)outB[2].map, (const uint8_t*)outB[2].map + tensorBytes( outT[2] ) );
          #pragma omp section
          lRs.assign( (const uint8_t*)outB[3].map, (const uint8_t*)outB[3].map + tensorBytes( outT[3] ) );
        }

        // cpuFuse 的 w/h 参数同时决定「源帧采样范围」和「输出画布尺寸」，
        // 传 nOutW/nOutH 就相当于：从 prevW x prevH 的源里取，缩放到 nOutW x nOutH。
        double fuseMs = cpuFuse( pLocalPrev, pLocalCur, nOutW, nOutH, stridePrev,
          lF0.data(), lF1.data(), lMk.data(), lRs.data(),
          FG_MODEL_W, FG_MODEL_H, chR, chG, chB,
          g_qs[3], g_qo[3], g_qs[4], g_qo[4], g_qs[5], g_qs[6], g_qo[6],
          (uint8_t*)fused.map, prevW, prevH );
        bHavePair = true;
        allFds.push_back( fused.fd );
        rep.hasFused = 1;
        rep.seq = req.seq;           // 新算出的帧，带上请求序号
        // 合成画布现在的分辨率由 sidecar 决定（FG_FUSE_FULL），层必须按这个尺寸读 fd
        rep.fuseWidth = (uint32_t)nOutW;
        rep.fuseHeight = (uint32_t)nOutH;
        s_nLastFusedSeq = req.seq;
        g_stats.fuseMs.push_back( fuseMs );

        // 诊断：合成帧与当前帧的平均差异 + 光流平均幅值。
        // 若 diff 很小、flowPx 接近 0，说明插进来的只是「重复帧」，不会带来过渡感。
        {
          const uint8_t *fa = (const uint8_t *)fused.map;
          const uint8_t *cu = imgCur;   // 8bit 帧（10bit 交换链时是打包后的 8bit），与 cpuFuse 同源
          uint64_t acc = 0; int n = 0;
          for ( size_t i = 0; i < sz; i += 4 * 53 )
          {
            acc += (uint64_t)abs( (int)fa[ i ] - (int)cu[ i ] );
            n++;
          }
          g_stats.fuseDiff.push_back( n ? (double)acc / n : 0.0 );

          const uint32_t NPm = (uint32_t)FG_MODEL_W * FG_MODEL_H;
          double fsum = 0.0; int fn = 0;
          std::vector<float> fhist; fhist.reserve( NPm / 37 + 1 );
          // cpuFuse 里的光流单位是「全分辨率像素」：先算 104x60 上的位移，
          // 再乘 w/mw、h/mh 放大。这里保持同一把尺子，否则阈值没有物理意义。
          const float kx = (float)prevW / (float)FG_MODEL_W;
          const float ky = (float)prevH / (float)FG_MODEL_H;
          for ( uint32_t p = 0; p < NPm; p += 37 )
          {
            float fx = ( (float)(int)lF0[ (size_t)p * 2 ] + (float)g_qo[ 3 ] ) * g_qs[ 3 ] * kx;
            float fy = ( (float)(int)lF0[ (size_t)p * 2 + 1 ] + (float)g_qo[ 3 ] ) * g_qs[ 3 ] * ky;
            const float mag = fabs( fx ) + fabs( fy );
            fsum += mag;
            fhist.push_back( mag );
            fn++;
          }
          const double dFlowPx = fn ? fsum / fn : 0.0;
          const double dFlowP95 = fhist.empty() ? 0.0 : ( [ & ] { std::nth_element( fhist.begin(), fhist.begin() + fhist.size() * 95 / 100, fhist.end() ); return (double)fhist[ fhist.size() * 95 / 100 ]; } )();
          g_stats.flowPx.push_back( dFlowPx );

          // 能不能拿这次合成去替换原帧？
          // 三种情况必须回落原帧：光流是脏读（几乎全 0 = 模型看到两张一样的图）、
          // 画面基本没动（插帧等于重复帧）、合成结果和当前帧几乎没有区别。
          {
            static const char *pForce = getenv( "FG_FORCE_APPLY" );
            const bool bForce = ( pForce != nullptr );
            // 4K 全屏时 1px 位移都嫌少；按比例给门槛（约 0.1% 画面高度）。
            const double dFlowGate = (double)prevH * 0.001;
            const bool bFlowOk = ( dFlowP95 > dFlowGate );
            const bool bFuseOk = ( g_stats.fuseDiff.empty() ? true : g_stats.fuseDiff.back() >= 1.0 );
            rep.applied = ( bForce || ( bFlowOk && bFuseOk ) ) ? 1 : 0;
            rep.flowPx = (float)dFlowPx;
            rep.flowP95 = (float)dFlowP95;
            rep.fuseDiff = (float)( g_stats.fuseDiff.empty() ? 0.0 : g_stats.fuseDiff.back() );
            static int s_nApply = 0;
            if ( s_nApply++ % 200 == 0 )
              fprintf( stderr, "[fg] quality applied=%d flowPx=%.2f p95=%.2f gate=%.2f fuseDiff=%.2f\n",
                rep.applied, dFlowPx, dFlowP95, dFlowGate, (double)rep.fuseDiff );
          }

          // 按需抓帧：touch ~/.cache/npu-fg/dump 后连续抓 4 帧（fused/cur/prev）
          static int s_nDumpLeft = 0;
          if ( access( "/var/home/armada/.cache/npu-fg/dump", F_OK ) == 0 )
          {
            unlink( "/var/home/armada/.cache/npu-fg/dump" );
            s_nDumpLeft = 4;
          }
          if ( s_nDumpLeft > 0 )
          {
            int i = 4 - s_nDumpLeft;
            char nm[ 96 ];
            snprintf( nm, sizeof nm, "/tmp/fg_d%d_fused.raw", i );
            FILE *df = fopen( nm, "wb" ); if ( df ) { fwrite( fused.map, 1, sz, df ); fclose( df ); }
            snprintf( nm, sizeof nm, "/tmp/fg_d%d_cur.raw", i );
            FILE *dc = fopen( nm, "wb" ); if ( dc ) { fwrite( imgCur, 1, sz, dc ); fclose( dc ); }
            snprintf( nm, sizeof nm, "/tmp/fg_d%d_prev.raw", i );
            FILE *dp = fopen( nm, "wb" ); if ( dp ) { fwrite( imgPrev, 1, sz, dp ); fclose( dp ); }
            // 张量原始数据（判断真实布局用）
            snprintf( nm, sizeof nm, "/tmp/fg_d%d_f0.raw", i );
            FILE *t0 = fopen( nm, "wb" ); if ( t0 ) { fwrite( lF0.data(), 1, lF0.size(), t0 ); fclose( t0 ); }
            snprintf( nm, sizeof nm, "/tmp/fg_d%d_f1.raw", i );
            FILE *t1 = fopen( nm, "wb" ); if ( t1 ) { fwrite( lF1.data(), 1, lF1.size(), t1 ); fclose( t1 ); }
            snprintf( nm, sizeof nm, "/tmp/fg_d%d_mk.raw", i );
            FILE *t2 = fopen( nm, "wb" ); if ( t2 ) { fwrite( lMk.data(), 1, lMk.size(), t2 ); fclose( t2 ); }
            snprintf( nm, sizeof nm, "/tmp/fg_d%d_rs.raw", i );
            FILE *t3 = fopen( nm, "wb" ); if ( t3 ) { fwrite( lRs.data(), 1, lRs.size(), t3 ); fclose( t3 ); }
            fprintf( stderr, "[fg] dump %d sz=%llu\n", i, (unsigned long long)sz );
            s_nDumpLeft--;
          }

          // 模型两帧输入之间的差异：如果接近 0，说明送进光流网络的是同一帧，
          // 光流自然是 0，插出来的就是混合/重复帧。
          {
            const uint8_t *pa = imgPrev;
            const uint8_t *pb = imgCur;
            uint64_t dacc = 0; int dn = 0;
            for ( size_t i = 0; i < sz; i += 4 * 53 )
            {
              dacc += (uint64_t)abs( (int)pa[ i ] - (int)pb[ i ] );
              dn++;
            }
            g_stats.inDiff.push_back( dn ? (double)dacc / dn : 0.0 );
          }
          // 光流原始量化值均值（排除去量化参数错误导致 flowPx 假接近 0 的可能）
          {
            uint64_t racc = 0; int rn = 0;
            for ( uint32_t p = 0; p < NPm; p += 37 ) { racc += lF0[ (size_t)p * 2 + 1 ]; rn++; }
            g_stats.flowRaw.push_back( rn ? (double)racc / rn : 0.0 );
          }
        }

        // 调试 dump：量化后的模型输入 + 合成结果，各一次
        static int s_nDumpQ = 0, s_nDumpF = 0;
        if ( s_nDumpQ++ == 8 )
        {
          FILE *fq = fopen( "/tmp/fg_q_in0.raw", "wb" );
          if ( fq ) { fwrite( g_inB[ 0 ].map, 1, (size_t)FG_MODEL_W * FG_MODEL_H * 3, fq ); fclose( fq ); }
          FILE *fc = fopen( "/tmp/fg_cur.raw", "wb" );
          if ( fc ) { fwrite( cur.map, 1, cur.size, fc ); fclose( fc ); }
          fprintf( stderr, "[fg] dumped q_in0 + cur (%llu)\n", (unsigned long long)cur.size );
        }
        if ( s_nDumpF++ == 10 )
        {
          FILE *ff = fopen( "/tmp/fg_fused.raw", "wb" );
          if ( ff ) { fwrite( fused.map, 1, sz, ff ); fclose( ff ); }
          fprintf( stderr, "[fg] dumped fused %llu\n", (unsigned long long)sz );
        }
      }
      else
      {
        static int s_nFuseAlloc = 0;
        if ( s_nFuseAlloc++ < 3 )
          fprintf( stderr, "[fg] fused buffer alloc failed, passthrough\n" );
      }
    }

    bool ok = sendFds(cli, &rep, sizeof rep, allFds.data(), (int)allFds.size());

    double tCopy = now_ms();
    frames++;
    statSum += t1 - t0; statN++;
    g_stats.quantMs.push_back(tQuant - t0);
    g_stats.inferMs.push_back(t1 - tQuant);
    {
      static int s_nDbg = 0;
      if ( s_nDbg++ < 3 )
        fprintf(stderr, "[fg] breakdown: total=%.2f sync=%.2f quant=%.2f infer=%.2f\n",
          tQuant - t0, g_syncMs, (tQuant - t0) - g_syncMs, t1 - tQuant);
        g_syncMs = 0;
    }
    g_stats.copyMs.push_back(tCopy - t1);
    if ((frames % 5) == 0) {
      auto avg = [](std::vector<double>& v) { double s2 = 0; for (double x : v) s2 += x; return v.empty() ? 0.0 : s2 / v.size(); };
      double q = avg(g_stats.quantMs), inf = avg(g_stats.inferMs);
      double fu = avg(g_stats.fuseMs), cp = avg(g_stats.copyMs);
      double fdiff = avg(g_stats.fuseDiff), fpx = avg(g_stats.flowPx);
      double idiff = avg(g_stats.inDiff), fraw = avg(g_stats.flowRaw);
      fprintf(stderr, "[fg] frames=%ld dropped=%ld quant=%.2f infer=%.2f fuse=%.2f outcopy=%.2f ms\n",
              frames, dropped, q, inf, fu, cp);
      // 同时写状态文件给 Decky 插件读（比解析日志可靠）
      {
        FILE *sf = fopen( "/run/user/1000/framegen-status.json", "w" );
        if ( !sf ) sf = fopen( "/tmp/framegen-status.json", "w" );
        if ( sf )
        {
          fprintf( sf,
            "{\"frames\":%ld,\"dropped\":%ld,\"gaps\":%ld,\"dups\":%ld,\"stale\":%ld,\"quantMs\":%.2f,\"inferMs\":%.2f,"
            "\"fuseMs\":%.2f,\"copyMs\":%.2f,\"totalMs\":%.2f,\"fuseDiff\":%.2f,\"flowPx\":%.2f,\"inDiff\":%.2f,\"flowRaw\":%.2f}\n",
            frames, dropped, s_nGaps, s_nDups, s_nStale, q, inf, fu, cp, q + inf + fu + cp, fdiff, fpx, idiff, fraw );
          fclose( sf );
        }
      }
      g_stats = Stats{};
    }

    bufSync(cur, false, false); bufSync(prv, false, false);
    // 映射常驻缓存，不再每轮 munmap
    for (int i = 0; i < nf; i++) if (fds[i] >= 0) close(fds[i]);
    // 输出的 fd 由调用侧 close（dup 过的），这里关掉本地那份
    for (auto& o : outs) { if (!o.pooled) { close(o.fd); munmap(o.map, o.size); } }
    (void)ok;
  }

  close(cli);
  fprintf(stderr, "[fg] client disconnected\n");
  }

  close(srv); unlink(sockPath);
  fprintf(stderr, "[fg] exit\n");
  return 0;
}
