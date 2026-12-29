// CPU 合成基准：bilinear warp + mask 融合 + resid（NEON/标量混合）
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <time.h>
#include <vector>
static double now_ms(){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1000.0+t.tv_nsec/1e6; }

struct QImg { const uint8_t* p; float scale; int off; };

static inline float deq(uint8_t v, float s, int o){ return ((float)v + o) * s; }

// 输出 W×H，flow/mask/resid 在 MW×MH（模型分辨率），flow 位移按 W/MW 放大
static void fuse_cpu(const uint8_t* i0, const uint8_t* i1, int W, int H,
                     const uint8_t* f0, const uint8_t* f1, const uint8_t* mask, const uint8_t* resid,
                     int MW, int MH,
                     float qf0s, int qf0o, float qf1s, int qf1o, float qms, float qrs, int qro,
                     uint8_t* out)
{
  const float sx = (float)MW / (float)W, sy = (float)MH / (float)H;
  const float fx = 1.0f / sx, fy = 1.0f / sy;
  // 均值（原版是 cat(img0,img1) 的全局均值）
  double sum = 0.0; size_t cnt = (size_t)W*H*4;
  for (size_t i = 0; i < cnt; i++) sum += (double)i0[i] + (double)i1[i];
  float mean = (float)(sum / (double)(cnt * 2) );
  const int NP = MW * MH;
  for (int y = 0; y < H; y++) {
    int my = (int)(y * sy); if (my > MH-1) my = MH-1;
    const int my2 = my < MH-1 ? my+1 : my;
    for (int x = 0; x < W; x++) {
      int mx = (int)(x * sx); if (mx > MW-1) mx = MW-1;
      const int mx2 = mx < MW-1 ? mx+1 : mx;
      const int mp = my*MW + mx, mp2 = my2*MW + mx;
      float m = deq(mask[mp], qms, 0);
      float dx0 = deq(f0[mp], qf0s, qf0o) * fx; float dy0 = deq(f0[mp+NP], qf0s, qf0o) * fy;
      float dx1 = deq(f1[mp], qf1s, qf1o) * fx; float dy1 = deq(f1[mp+NP], qf1s, qf1o) * fy;
      float r0 = deq(resid[mp], qrs, qro), g0 = deq(resid[mp+NP], qrs, qro), b0 = deq(resid[mp+2*NP], qrs, qro);
      // 对两帧做 bilinear 采样（clamp border）
      float acc[3] = {0,0,0};
      const float dxs[2] = {dx0, dx1};
      const float dys[2] = {dy0, dy1};
      const uint8_t* imgs[2] = {i0, i1};
      const float ws[2] = {m, 1.0f - m};
      for (int k = 0; k < 2; k++) {
        float px = (float)x + dxs[k], py = (float)y + dys[k];
        if (px < 0) px = 0; if (px > W-1) px = W-1;
        if (py < 0) py = 0; if (py > H-1) py = H-1;
        int x0 = (int)px, y0 = (int)py;
        int x1 = x0 < W-1 ? x0+1 : x0, y1 = y0 < H-1 ? y0+1 : y0;
        float ax = px - x0, ay = py - y0;
        const uint8_t* src = imgs[k];
        for (int c = 0; c < 3; c++) {
          float v00 = src[((size_t)y0*W + x0)*4 + c] - mean;
          float v10 = src[((size_t)y0*W + x1)*4 + c] - mean;
          float v01 = src[((size_t)y1*W + x0)*4 + c] - mean;
          float v11 = src[((size_t)y1*W + x1)*4 + c] - mean;
          float v = v00*(1-ax)*(1-ay) + v10*ax*(1-ay) + v01*(1-ax)*ay + v11*ax*ay;
          acc[c] += ws[k] * v;
        }
      }
      float o[3] = { acc[0] + mean + r0, acc[1] + mean + g0, acc[2] + mean + b0 };
      uint8_t* dst = out + ((size_t)y*W + x)*4;
      for (int c = 0; c < 3; c++) {
        float v = o[c]; if (v < 0) v = 0; if (v > 255) v = 255;
        dst[c] = (uint8_t)(v + 0.5f);
      }
      dst[3] = 255;
    }
  }
}

int main(int argc, char** argv) {
  int W = argc > 1 ? atoi(argv[1]) : 416;
  int H = argc > 2 ? atoi(argv[2]) : 240;
  int iters = argc > 3 ? atoi(argv[3]) : 100;
  const int MW = 416, MH = 240;
  const int NP = MW*MH;
  std::vector<uint8_t> i0((size_t)W*H*4), i1((size_t)W*H*4), f0(NP*2), f1(NP*2), mask(NP), resid(NP*3), out((size_t)W*H*4);
  srand(1);
  for (auto& v : i0) v = rand() & 0xFF;
  for (auto& v : i1) v = rand() & 0xFF;
  for (auto& v : f0) v = 128 + (rand() % 21) - 10;
  for (auto& v : f1) v = 128 + (rand() % 21) - 10;
  for (auto& v : mask) v = rand() & 0xFF;
  for (auto& v : resid) v = 128 + (rand() % 41) - 20;
  // 预热
  fuse_cpu(i0.data(), i1.data(), W, H, f0.data(), f1.data(), mask.data(), resid.data(), MW, MH,
           0.028595f, -128, 0.028140f, -130, 0.0039138f, 0.047267f, -123, out.data());
  double best = 1e9, sum = 0;
  for (int i = 0; i < iters; i++) {
    double t0 = now_ms();
    fuse_cpu(i0.data(), i1.data(), W, H, f0.data(), f1.data(), mask.data(), resid.data(), MW, MH,
             0.028595f, -128, 0.028140f, -130, 0.0039138f, 0.047267f, -123, out.data());
    double dt = now_ms() - t0;
    if (dt < best) best = dt;
    sum += dt;
  }
  printf("CPU fuse %dx%d: avg %.2f ms, best %.2f ms (n=%d)\n", W, H, sum/iters, best, iters);
  return 0;
}