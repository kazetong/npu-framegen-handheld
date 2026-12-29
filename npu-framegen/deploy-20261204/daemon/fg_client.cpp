// 测试客户端：发两帧（float32 RGB raw 文件）给 daemon，收光流 fd
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <fcntl.h>
#include <vector>
#include <ctime>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/mman.h>
struct Req{uint32_t magic,w,h,phase;};
struct Rsp{uint32_t magic,w,h,status;};
static const uint32_t REQ_MAGIC=0x46475251,RSP_MAGIC=0x46475250;
static double ms(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1000.0+t.tv_nsec/1e6;}
static int sendFile(int s,const char* p,size_t bytes){
  int fd=open(p,O_RDONLY); if(fd<0){perror(p);return -1;}
  char c='x';struct iovec iov={&c,1};
  char cb[CMSG_SPACE(sizeof(int))];struct msghdr mh;memset(&mh,0,sizeof mh);
  mh.msg_iov=&iov;mh.msg_iovlen=1;mh.msg_control=cb;mh.msg_controllen=sizeof cb;
  struct cmsghdr* cm=CMSG_FIRSTHDR(&mh);
  cm->cmsg_level=SOL_SOCKET;cm->cmsg_type=SCM_RIGHTS;cm->cmsg_len=CMSG_LEN(sizeof(int));
  memcpy(CMSG_DATA(cm),&fd,sizeof fd);
  int r=sendmsg(s,&mh,0); if(r<0) perror("sendmsg");
  return fd; // 调用方保住 fd 直到 daemon 读完
}
int main(int argc,char**argv){
  if(argc<5){fprintf(stderr,"usage: %s <sock> <img0.raw> <img1.raw> <out.raw> [iters]\n",argv[0]);return 1;}
  const char* sock=argv[1]; const char* p0=argv[2]; const char* p1=argv[3]; const char* out=argv[4];
  int iters=argc>5?atoi(argv[5]):10;
  int W=416,H=240; size_t N=(size_t)W*H;
  int s=socket(AF_UNIX,SOCK_STREAM,0);
  struct sockaddr_un sa; memset(&sa,0,sizeof sa); sa.sun_family=AF_UNIX; strncpy(sa.sun_path,sock,sizeof(sa.sun_path)-1);
  if(connect(s,(struct sockaddr*)&sa,sizeof sa)<0){perror("connect");return 2;}
  std::vector<float> buf(N*3);
  double tot=0,tmin=1e9;
  for(int it=0;it<iters;it++){
    double t0=ms();
    Req rq{REQ_MAGIC,(uint32_t)W,(uint32_t)H,(uint32_t)it};
    write(s,&rq,sizeof rq);
    int f0=sendFile(s,p0,N*12), f1=sendFile(s,p1,N*12);
    Rsp rp; int ofd=-1; char c; struct iovec iov={&rp,sizeof rp}; char cb[CMSG_SPACE(sizeof(int))];
    struct msghdr mh;memset(&mh,0,sizeof mh);
    mh.msg_iov=&iov;mh.msg_iovlen=1;mh.msg_control=cb;mh.msg_controllen=sizeof cb;
    if(recvmsg(s,&mh,0)<=0){fprintf(stderr,"recv rsp fail\n");return 4;}
    for(struct cmsghdr* cm=CMSG_FIRSTHDR(&mh);cm;cm=CMSG_NXTHDR(&mh,cm))
      if(cm->cmsg_level==SOL_SOCKET&&cm->cmsg_type==SCM_RIGHTS){memcpy(&ofd,CMSG_DATA(cm),sizeof ofd);}
    if(ofd<0){fprintf(stderr,"no fd in reply\n");return 5;}
    if(it==iters-1){
      size_t fsz=60*104*2; void* p=mmap(nullptr,fsz,PROT_READ,MAP_SHARED,ofd,0);
      if(p!=MAP_FAILED){ FILE* f=fopen(out,"wb"); fwrite(p,1,fsz,f); fclose(f); munmap(p,fsz); }
    }
    close(ofd); close(f0); close(f1);
    double dt=ms()-t0; tot+=dt; if(dt<tmin)tmin=dt;
  }
  printf("roundtrip avg %.2f ms | best %.2f ms (iters=%d)\n",tot/iters,tmin,iters);
  close(s); return 0;
}
