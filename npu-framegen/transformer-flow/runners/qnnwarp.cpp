// End-to-end on-device demo: NPU flow -> CPU warp -> generated frame.
// usage: qnnwarp <ctx.bin> <libdir> <img0.raw> <img1.raw> <out_frame.raw> [W H] [iters]
//   imgs: float32 RGB H*W*3 in 0..1 ; flow: uint8 dequantized with scale/offset from model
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
  s.flags = (start ? DMA_BUF_SYNC_START : DMA_BUF_SYNC_END) | (write ? DMA_BUF_SYNC_WRITE : DMA_BUF_SYNC_READ);
  ioctl(b.fd, DMA_BUF_IOCTL_SYNC, &s);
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
static uint64_t tensorBytes(const Qnn_Tensor_t& t) {
  unsigned x = (unsigned)tDtype(t) & 0xff; int bits = ((x >> 4) & 0xf) * 10 + (x & 0xf);
  uint64_t n = bits >= 8 ? bits / 8 : 1;
  for (uint32_t k = 0; k < tRank(t); k++) n *= tDims(t)[k];
  return n;
}

// 光流输出量化参数（从模型 cpp 里读出来的）
static const float FLOW_SCALE = 0.0004918765625916421f;
static const int FLOW_OFFSET = -110;

int main(int argc, char** argv) {
  if (argc < 6) {
    fprintf(stderr, "usage: %s <ctx.bin> <libdir> <img0.raw> <img1.raw> <out_frame.raw> [W H] [iters]\n", argv[0]);
    return 1;
  }
  const char* ctxPath = argv[1]; const char* libdir = argv[2];
  const char* img0Path = argv[3]; const char* img1Path = argv[4]; const char* outPath = argv[5];
  int W = argc > 6 ? atoi(argv[6]) : 416;
  int H = argc > 7 ? atoi(argv[7]) : 240;
  int iters = argc > 8 ? atoi(argv[8]) : 20;
  size_t N = (size_t)W * H;

  setenv("ADSP_LIBRARY_PATH", "/usr/lib/rfsa/adsp", 1);
  openQnn(libdir);

  std::vector<float> img0(N * 3), img1(N * 3);
  { FILE* f = fopen(img0Path, "rb"); fread(img0.data(), 4, N * 3, f); fclose(f); }
  { FILE* f = fopen(img1Path, "rb"); fread(img1.data(), 4, N * 3, f); fclose(f); }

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
  // QNN 输出是 NHWC: [1, outH, outW, 2]
  uint32_t outH = tDims(gout[0])[1], outW = tDims(gout[0])[2];
  printf("graph %s  flow out %ux%u\n", gname, outW, outH);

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

  // NHWC [1,H,W,6] uint8 输入
  {
    uint8_t* dst = (uint8_t*)inB[0].map;
    bufSync(inB[0], true, true);
    memset(dst, 0, tensorBytes(gin[0]));
    for (size_t i = 0; i < N; i++)
      for (int c = 0; c < 3; c++) {
        dst[i * 6 + c] = (uint8_t)std::lround(std::min(1.0f, std::max(0.0f, img0[i * 3 + c])) * 255.0f);
        dst[i * 6 + 3 + c] = (uint8_t)std::lround(std::min(1.0f, std::max(0.0f, img1[i * 3 + c])) * 255.0f);
      }
    bufSync(inB[0], false, true);
  }

  QCK(Q.graphExecute(gh, inT.data(), nIn, outT.data(), nOut, nullptr, nullptr));
  QCK(Q.graphExecute(gh, inT.data(), nIn, outT.data(), nOut, nullptr, nullptr));
  double best = 1e9, tot = 0;
  for (int it = 0; it < iters; it++) {
    double t0 = now_ms();
    QCK(Q.graphExecute(gh, inT.data(), nIn, outT.data(), nOut, nullptr, nullptr));
    double dt = now_ms() - t0;
    if (dt < best) best = dt;
    tot += dt;
  }
  printf("NPU flow latency: avg %.2f ms | best %.2f ms\n", tot / iters, best);

  // 反量化 + 双线性放大到全分辨率 + warp
  bufSync(outB[0], true, false);
  const uint8_t* fq = (const uint8_t*)outB[0].map;
  std::vector<float> flow((size_t)2 * N);
  for (size_t y = 0; y < H; y++)
    for (size_t x = 0; x < W; x++) {
      float sx = (x + 0.5f) * outW / W - 0.5f, sy = (y + 0.5f) * outH / H - 0.5f;
      int x0 = (int)std::floor(sx), y0 = (int)std::floor(sy);
      float fx = sx - x0, fy = sy - y0;
      int x1 = x0 + 1, y1 = y0 + 1;
      x0 = std::max(0, std::min((int)outW - 1, x0)); x1 = std::max(0, std::min((int)outW - 1, x1));
      y0 = std::max(0, std::min((int)outH - 1, y0)); y1 = std::max(0, std::min((int)outH - 1, y1));
      for (int c = 0; c < 2; c++) {
        auto v = [&](int yy, int xx) { return ((float)fq[(yy * outW + xx) * 2 + c] + (float)FLOW_OFFSET) * FLOW_SCALE; };
        float v00 = v(y0, x0), v01 = v(y0, x1), v10 = v(y1, x0), v11 = v(y1, x1);
        flow[(size_t)c * N + y * W + x] =
          (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy;
      }
    }
  bufSync(outB[0], false, false);

  std::vector<float> out(N * 3);
  for (int c = 0; c < 3; c++)
    for (size_t y = 0; y < H; y++)
      for (size_t x = 0; x < W; x++) {
        float dx = x + flow[y * W + x], dy = y + flow[N + y * W + x];
        int x0 = (int)std::floor(dx), y0 = (int)std::floor(dy);
        float fx = dx - x0, fy = dy - y0;
        int x1 = std::min(W - 1, x0 + 1), y1 = std::min(H - 1, y0 + 1);
        int xa = std::max(0, std::min(W - 1, x0)), ya = std::max(0, std::min(H - 1, y0));
        auto px = [&](int yy, int xx) { return img0[((size_t)yy * W + xx) * 3 + c]; };
        out[y * W * 3 + x * 3 + c] =
          (px(ya, xa) * (1 - fx) + px(ya, x1) * fx) * (1 - fy) +
          (px(y1, xa) * (1 - fx) + px(y1, x1) * fx) * fy;
      }

  FILE* f = fopen(outPath, "wb");
  fwrite(out.data(), 4, N * 3, f);
  fclose(f);
  printf("generated frame written: %s (%.2f MB)\n", outPath, N * 3 * 4 / 1048576.0);
  return 0;
}
