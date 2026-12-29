// gamescope framegen sidecar: 独立进程跑 NPU 光流，通过 unix socket 交换 dma-buf fd
//
// 设计要点（为什么异步）：
//   NPU 光流 p99 = 12.32ms，占 60Hz 预算 73.9%，同步调用必掉帧。
//   所以合成线程只做「拿上一次算好的插帧结果」，NPU 永远在后台跑下一对帧。
//
// 协议：SCM_RIGHTS 传 dma-buf fd，定长头 + 可选 payload
//   request : struct FgRequest { uint32_t magic, w, h; int32_t phase; } + 2 个 fd + 2 个 sem fd
//   response: struct FgReply { uint32_t magic, w, h, status; } + 1 个 fd

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cstdarg>
#include <cerrno>
#include <unistd.h>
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
};

struct FgReply {
  uint32_t magic;
  uint32_t width;
  uint32_t height;
  uint32_t status;
  uint32_t hasFused;   // 1 = 后面跟着合成结果 fd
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

static std::vector<Qnn_Tensor_t> g_inT, g_outT, g_outT2;
static std::vector<QBuf> g_inB, g_outB, g_outB2;
static std::vector<Qnn_MemHandle_t> g_inM, g_outM, g_outM2;
static int g_outSet = 0;
static float g_qs[8]; static int g_qo[8];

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
  QCK(Q.backendCreate(gLog, nullptr, &BE));
  QCK(Q.deviceCreate(nullptr, nullptr, &DV));
  rAlloc = (RAlloc)dlsym(hr, "rpcmem_alloc");
  rToFd = (RFd)dlsym(hr, "rpcmem_to_fd");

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

  QCK(Q.contextCreateFromBinary(BE, DV, nullptr, bin.data(), (Qnn_ContextBinarySize_t)bin.size(), &CTX, nullptr));
  QCK(Q.graphRetrieve(CTX, gname, &GH));

  g_inT.assign(gin, gin + nIn);
  g_outT.assign(gout, gout + nOut);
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

  // 第二组输出缓冲：双缓冲直传，避免每帧 memcpy
  g_outT2.assign(gout, gout + nOut);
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
    QCK(Q.memRegister(CTX, &md, 1, &g_outM2[i]));
    tSetMem(g_outT2[i], g_outM2[i]);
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

static bool g_bFuseReady = false;
struct Stats { std::vector<double> quantMs, inferMs, copyMs, fuseMs; };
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
  return sendmsg(sock, &msg, 0) >= 0;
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
  if ( Fuse::Init( "/var/home/armada/npu-fg/fuse/warp_fuse_rgba.spv", FG_MODEL_W, FG_MODEL_H ) )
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
  int prevW = 0, prevH = 0, prevBpp = 0;
  // 帧格：层每次送一张新画面都带 slot（0=上一帧 1=当前帧）。
  // 配对规则 = slot 必须换（上轮送的 0，这轮必须是 1），且内容不能与上轮相同。
  // 只比 fd 不够：池化会复用同一对 fd，游戏卡住时内容完全一样却换了 fd，
  // 那样会拿同一张图当「前后两帧」，插帧结果就是静止画面（看起来像帧序紊乱）。
  int lastSlot = -1;
  bool bHaveLast = false;
  long s_nStalled = 0;

  long frames = 0, dropped = 0;
  double statSum = 0; int statN = 0;

  while (g_running.load()) {
    FgRequest req{};
    int fds[4] = {-1, -1, -1, -1};
    int64_t nf = recvFds(cli, &req, sizeof req, fds, 4);
    if (nf < 0) break;
    const int slot = (int)req.phase;
    const bool bSlotNew = (slot >= 0 && slot != lastSlot);
    const bool bFresh = (req.magic == FG_MAGIC_REQUEST_NEW) && bSlotNew;
    if (req.magic != FG_MAGIC_REQUEST && !bFresh) { fprintf(stderr, "[fg] bad magic\n"); break; }

    // 尺寸必须报模型输出分辨率（416x240），不是输入画面尺寸
    FgReply rep{ FG_MAGIC_REPLY, FG_MODEL_W, FG_MODEL_H, 0, 0 };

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
      if (bHavePair && lastFused.size() == (size_t)FG_MODEL_W * FG_MODEL_H * 4) {
        rep.hasFused = 1;
        QBuf fu = poolGet(lastFused.size());
        if (fu.map) {
          memcpy(fu.map, lastFused.data(), lastFused.size());
          std::vector<int> of = { fu.fd };
          sendFds(cli, &rep, sizeof rep, of.data(), (int)of.size());
          size_t done = 0;
          while (done < lastFused.size()) {
            ssize_t n = send(cli, lastFused.data() + done, lastFused.size() - done, MSG_NOSIGNAL);
            if (n <= 0) break;
            done += (size_t)n;
          }
        } else {
          rep.hasFused = 0;
          sendFds(cli, &rep, sizeof rep, nullptr, 0);
        }
      } else {
        sendFds(cli, &rep, sizeof rep, nullptr, 0);
      }
      for (int i = 0; i < nf; i++) if (fds[i] >= 0) close(fds[i]);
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
        if ( bHavePair && lastFused.size() == (size_t)FG_MODEL_W * FG_MODEL_H * 4 ) {
          rep.hasFused = 1;
          QBuf fu = poolGet( lastFused.size() );
          if ( fu.map ) {
            memcpy( fu.map, lastFused.data(), lastFused.size() );
            std::vector<int> of = { fu.fd };
            sendFds( cli, &rep, sizeof rep, of.data(), (int)of.size() );
            size_t done = 0;
            while ( done < lastFused.size() ) {
              ssize_t n = send( cli, lastFused.data() + done, lastFused.size() - done, MSG_NOSIGNAL );
              if ( n <= 0 ) break;
              done += (size_t)n;
            }
          } else rep.hasFused = 0;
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
    {
      std::thread t0([&]{
        bufSync(g_inB[0], true, true);
        if ( b10 )
          quantizeFrom10bit((uint8_t*)g_inB[0].map, (const uint32_t*)s_localPrev.data(), prevW, prevH,
                            FG_MODEL_W, FG_MODEL_H, g_qs[0], g_qo[0], (int)(prv.size / (uint64_t)prevH / 4));
        else
          quantizeFromRGBA((uint8_t*)g_inB[0].map, s_localPrev.data(), prevW, prevH, 4, 0, 1, 2,
                           FG_MODEL_W, FG_MODEL_H, g_qs[0], g_qo[0], (int)(prv.size / (uint64_t)prevH / 4));
        bufSync(g_inB[0], false, true);
      });
      bufSync(g_inB[1], true, true);
      if ( b10 )
        quantizeFrom10bit((uint8_t*)g_inB[1].map, (const uint32_t*)s_localCur.data(), W, H,
                          FG_MODEL_W, FG_MODEL_H, g_qs[1], g_qo[1], (int)(cur.size / (uint64_t)H / 4));
      else
        quantizeFromRGBA((uint8_t*)g_inB[1].map, s_localCur.data(), W, H, 4, 0, 1, 2,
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
    Qnn_ErrorHandle_t e = Q.graphExecute(GH, g_inT.data(), (uint32_t)g_inT.size(),
                                         outT.data(), (uint32_t)outT.size(), nullptr, nullptr);
    double t1 = now_ms();
    (void)0;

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
      bool bFused = Fuse::Run(
        imgPrev, imgCur, prevW, prevH,
        (int)(prv.size / (uint64_t)prevH / 4),
        (const uint8_t*)outB[0].map, (const uint8_t*)outB[1].map,
        (const uint8_t*)outB[2].map, (const uint8_t*)outB[3].map,
        FG_MODEL_W, FG_MODEL_H,
        g_qs[3], g_qo[3], g_qs[4], g_qo[4], g_qs[5], g_qs[6], g_qo[6] );

      if ( bFused )
      {
        size_t sz = (size_t)FG_MODEL_W * FG_MODEL_H * 4;   // fused 固定模型分辨率
        QBuf fused = poolGet( sz );
        if ( fused.map )
        {
          memcpy( fused.map, Fuse::OutPtr(), sz );
          lastFused.assign( (const uint8_t*)Fuse::OutPtr(), (const uint8_t*)Fuse::OutPtr() + sz );
          bHavePair = true;
          allFds.push_back( fused.fd );
          rep.hasFused = 1;
          g_stats.fuseMs.push_back( Fuse::LastMs() );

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
      else
      {
        // 合成失败不要回黑帧：layer 收到 hasFused=0 会跳过写回、正常显示原画面。
        // （给黑帧等于把整个屏幕刷黑，代价远大于少插一帧。）
        static int s_nFuseFail = 0;
        if ( s_nFuseFail++ < 3 )
          fprintf( stderr, "[fg] fuse skipped (%dx%d), passthrough this frame\n", prevW, prevH );
      }
    }

    bool ok = sendFds(cli, &rep, sizeof rep, allFds.data(), (int)allFds.size());
    if ( ok && rep.hasFused )
    {
      // 附带 fused 原始数据（层端直接 memcpy，绕过 dma-buf 导入问题）
      const uint8_t* fp = Fuse::OutPtr();
      size_t total = (size_t)FG_MODEL_W * FG_MODEL_H * 4, done = 0;
      while ( done < total )
      {
        ssize_t n = send( cli, fp + done, total - done, MSG_NOSIGNAL );
        if ( n <= 0 ) { ok = false; break; }
        done += (size_t)n;
      }
    }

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
      fprintf(stderr, "[fg] frames=%ld dropped=%ld quant=%.2f infer=%.2f fuse=%.2f outcopy=%.2f ms\n",
              frames, dropped, q, inf, fu, cp);
      // 同时写状态文件给 Decky 插件读（比解析日志可靠）
      {
        FILE *sf = fopen( "/run/user/1000/framegen-status.json", "w" );
        if ( !sf ) sf = fopen( "/tmp/framegen-status.json", "w" );
        if ( sf )
        {
          fprintf( sf,
            "{\"frames\":%ld,\"dropped\":%ld,\"quantMs\":%.2f,\"inferMs\":%.2f,"
            "\"fuseMs\":%.2f,\"copyMs\":%.2f,\"totalMs\":%.2f}\n",
            frames, dropped, q, inf, fu, cp, q + inf + fu + cp );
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
