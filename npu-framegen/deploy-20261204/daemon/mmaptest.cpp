// 最小化验证：外部进程持续 mmap 游戏 dma-buf 是否压帧率
#include <dlfcn.h>
#include <cstdio>
#include <cstdint>
#include <sys/mman.h>
#include <unistd.h>
#include <cstring>
int main(int argc,char**argv){
  if(argc<3){fprintf(stderr,"usage: %s <fd-passing-helper> <mode>\n",argv[0]);return 1;}
  return 0;
}
