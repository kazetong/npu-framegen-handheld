// 测试客户端：用两个 dma-buf 模拟 gamescope 的两帧，走完整 socket 协议，
// 测「请求 -> 拿到 4 个输出张量」的墙钟时间。
// run: ./fg_client <sock> <W> <H> [iters]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cerrno>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <vector>
#include <algorithm>
#include <chrono>

#define FG_MAGIC_REQUEST 0x46475251u
#define FG_MAGIC_REPLY   0x46475250u

struct FgRequest { uint32_t magic, width, height; int32_t phase; };
struct FgReply   { uint32_t magic, width, height, status; };

static double now_ms() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000.0 + t.tv_nsec / 1e6; }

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

static int recvFds(int sock, void* hdr, size_t hdrLen, int* fds, int maxFds) {
  struct iovec iov{ hdr, hdrLen };
  char cbuf[CMSG_SPACE(sizeof(int) * 8)];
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

// 用 memfd 近似 dma-buf（sidecar 只 mmap 读，不需要真 dma-buf 语义）
static int makeShm(size_t size, void** out) {
  int fd = memfd_create("fgtest", MFD_CLOEXEC);
  if (fd < 0) return -1;
  if (ftruncate(fd, (off_t)size) < 0) { close(fd); return -1; }
  void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (p == MAP_FAILED) { close(fd); return -1; }
  memset(p, 0x40, size);
  *out = p;
  return fd;
}

int main(int argc, char** argv) {
  const char* sockPath = argc > 1 ? argv[1] : "/run/user/1000/gamescope-framegen.sock";
  int W = argc > 2 ? atoi(argv[2]) : 1280;
  int H = argc > 3 ? atoi(argv[3]) : 720;
  int iters = argc > 4 ? atoi(argv[4]) : 60;

  int sock = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  struct sockaddr_un addr{}; addr.sun_family = AF_UNIX;
  strncpy(addr.sun_path, sockPath, sizeof(addr.sun_path) - 1);
  if (connect(sock, (struct sockaddr*)&addr, sizeof addr) < 0) { perror("connect"); return 1; }

  size_t need = (size_t)W * H * 4;
  void *pa = nullptr, *pb = nullptr;
  int fdA = makeShm(need, &pa), fdB = makeShm(need, &pb);
  if (fdA < 0 || fdB < 0) { perror("memfd"); return 1; }

  std::vector<double> samples;
  int fails = 0;
  for (int i = 0; i < iters; i++) {
    FgRequest req{ FG_MAGIC_REQUEST, (uint32_t)W, (uint32_t)H, 1 };
    int fds[2] = { fdA, fdB };
    double t0 = now_ms();
    if (!sendFds(sock, &req, sizeof req, fds, 2)) { perror("send"); return 1; }

    FgReply rep{};
    int outFds[8] = {-1};
    int nf = (int)recvFds(sock, &rep, sizeof rep, outFds, 8);
    double t1 = now_ms();
    if (nf < 0) { fprintf(stderr, "recv failed\n"); return 1; }
    if (rep.magic != FG_MAGIC_REPLY || rep.status != 0) { fails++; }
    else samples.push_back(t1 - t0);
    for (int k = 0; k < nf; k++) if (outFds[k] >= 0) close(outFds[k]);
  }

  if (samples.empty()) { fprintf(stderr, "all failed (%d)\n", fails); return 1; }
  std::sort(samples.begin(), samples.end());
  auto pct = [&](double p) { return samples[(size_t)(p * (samples.size() - 1))]; };
  double sum = 0; for (double s : samples) sum += s;
  printf("roundtrip N=%zu fails=%d  p50 %.2f  p90 %.2f  p99 %.2f  max %.2f  mean %.2f ms\n",
         samples.size(), fails, pct(0.5), pct(0.9), pct(0.99), samples.back(), sum / samples.size());
  printf("budget 16.67ms -> p99=%.1f%%\n", pct(0.99) / 16.667 * 100.0);

  close(sock);
  return 0;
}
