// 测量：从 NPU 绑定到一次 graphExecute 的墙钟延迟分布，
// 以及在 60Hz 帧预算（16.67ms）下的占空比。
// run: sudo LD_LIBRARY_PATH=<lib>:/usr/lib64/vela-npu ADSP_LIBRARY_PATH=/usr/lib/rfsa/adsp \
//        ./npu_lat <ctx.bin> <libdir> [iters]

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

#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"
#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpMem.h"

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

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s <ctx.bin> <libdir> [iters]\n", argv[0]); return 1; }
  const char* ctxPath = argv[1];
  const char* libdir = argv[2];
  int iters = argc > 3 ? atoi(argv[3]) : 200;

  setenv("ADSP_LIBRARY_PATH", "/usr/lib/rfsa/adsp", 1);
  double tOpen0 = now_ms();
  openQnn(libdir);
  double tOpen1 = now_ms();

  std::vector<uint8_t> bin;
  { FILE* f = fopen(ctxPath, "rb"); if (!f) { fprintf(stderr, "no ctx\n"); return 1; }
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
  printf("graph %s inputs=%u outputs=%u\n", gname, nIn, nOut);

  double tCtx0 = now_ms();
  Qnn_ContextHandle_t ctx = nullptr;
  QCK(Q.contextCreateFromBinary(BE, DV, nullptr, bin.data(), (Qnn_ContextBinarySize_t)bin.size(), &ctx, nullptr));
  Qnn_GraphHandle_t gh = nullptr;
  QCK(Q.graphRetrieve(ctx, gname, &gh));
  double tCtx1 = now_ms();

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

  std::vector<double> samples;
  samples.reserve(iters);
  int fails = 0;
  for (int i = 0; i < iters; i++) {
    double t0 = now_ms();
    Qnn_ErrorHandle_t e = Q.graphExecute(gh, inT.data(), nIn, outT.data(), nOut, nullptr, nullptr);
    double t1 = now_ms();
    if (e != QNN_SUCCESS) { fails++; continue; }
    samples.push_back(t1 - t0);
  }

  if (samples.empty()) { printf("all failed (%d)\n", fails); return 1; }
  std::sort(samples.begin(), samples.end());
  auto pct = [&](double p) { return samples[(size_t)(p * (samples.size() - 1))]; };
  double sum = 0; for (double s : samples) sum += s;
  printf("open %.1f ms, ctx+graph %.1f ms\n", tOpen1 - tOpen0, tCtx1 - tCtx0);
  printf("N=%zu fails=%d  min %.2f  p50 %.2f  p90 %.2f  p99 %.2f  max %.2f  mean %.2f ms\n",
         samples.size(), fails, samples.front(), pct(0.5), pct(0.9), pct(0.99), samples.back(), sum / samples.size());
  printf("60Hz budget 16.67ms -> p99 占预算 %.1f%%\n", pct(0.99) / 16.667 * 100.0);
  return 0;
}
