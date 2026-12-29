// 常驻 NPU 光流 daemon（原型）：socket 建一次、模型加载一次、异步队列
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <atomic>
#include <ctime>
#include <dlfcn.h>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <linux/dma-buf.h>
#include "System/QnnSystemInterface.h"
#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpMem.h"

static QNN_INTERFACE_VER_TYPE Q{};
static QNN_SYSTEM_INTERFACE_VER_TYPE S{};
static Qnn_BackendHandle_t BE = nullptr;
static Qnn_DeviceHandle_t DV = nullptr;

static double now_ms(){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1000.0+t.tv_nsec/1e6; }
#define QCK(x) do{ Qnn_ErrorHandle_t e_=(x); if(e_!=QNN_SUCCESS){ fprintf(stderr,"QNN FAIL %s rc=0x%lx line %d\n",#x,(unsigned long)e_,__LINE__); exit(10);} }while(0)

struct Buf { void* map=nullptr; int fd=-1; uint64_t size=0; };
static void sync_buf(const Buf& b, bool start, bool write){
  struct dma_buf_sync s; memset(&s,0,sizeof s);
  s.flags=(start?DMA_BUF_SYNC_START:DMA_BUF_SYNC_END)|(write?DMA_BUF_SYNC_WRITE:DMA_BUF_SYNC_READ);
  ioctl(b.fd,DMA_BUF_IOCTL_SYNC,&s);
}
static bool v2(const Qnn_Tensor_t&t){return t.version==QNN_TENSOR_VERSION_2;}
static uint32_t tk(const Qnn_Tensor_t&t){return v2(t)?t.v2.rank:t.v1.rank;}
static const uint32_t* td(const Qnn_Tensor_t&t){return v2(t)?t.v2.dimensions:t.v1.dimensions;}
static Qnn_DataType_t tt(const Qnn_Tensor_t&t){return v2(t)?t.v2.dataType:t.v1.dataType;}
static void tsm(Qnn_Tensor_t&t,Qnn_MemHandle_t m){ if(v2(t)){t.v2.memType=QNN_TENSORMEMTYPE_MEMHANDLE;t.v2.memHandle=m;} else {t.v1.memType=QNN_TENSORMEMTYPE_MEMHANDLE;t.v1.memHandle=m;} }
static uint64_t tbytes(const Qnn_Tensor_t&t){
  unsigned x=(unsigned)tt(t)&0xff; int bits=((x>>4)&0xf)*10+(x&0xf);
  uint64_t n = bits>=8?bits/8:1; for(uint32_t k=0;k<tk(t);k++) n*=td(t)[k]; return n;
}

// 一次推理上下文（常驻）
struct Engine {
  void* hs=nullptr,*hb=nullptr,*hr=nullptr;
  Qnn_ContextHandle_t ctx=nullptr;
  Qnn_GraphHandle_t gh=nullptr;
  std::vector<Qnn_Tensor_t> inT,outT;
  Buf inB,outB;
  Qnn_MemHandle_t inM=nullptr,outM=nullptr;
  int inW=0,inH=0,outW=0,outH=0;
  float flowScale=0.0004918765625916421f;
  int flowOff=-110;
};

static void openQnn(const char* libdir){
  std::string d(libdir);
  void* hs=dlopen((d+"/libQnnSystem.so").c_str(),RTLD_NOW|RTLD_LOCAL);
  void* hb=dlopen((d+"/libQnnHtp.so").c_str(),RTLD_NOW|RTLD_LOCAL|RTLD_GLOBAL);
  void* hr=dlopen((d+"/libcdsprpc.so").c_str(),RTLD_NOW|RTLD_GLOBAL);
  if(!hs||!hb||!hr){ fprintf(stderr,"dlopen failed: %s\n",dlerror()); exit(11); }
  typedef Qnn_ErrorHandle_t(*SP)(const QnnSystemInterface_t***,uint32_t*);
  typedef Qnn_ErrorHandle_t(*P)(const QnnInterface_t***,uint32_t*);
  const QnnSystemInterface_t** sp=nullptr; const QnnInterface_t** ip=nullptr;
  uint32_t ns=0,ni=0;
  QCK(((SP)dlsym(hs,"QnnSystemInterface_getProviders"))(&sp,&ns));
  QCK(((P)dlsym(hb,"QnnInterface_getProviders"))(&ip,&ni));
  S=sp[0]->QNN_SYSTEM_INTERFACE_VER_NAME; Q=ip[0]->QNN_INTERFACE_VER_NAME;
  static Qnn_LogHandle_t lg=nullptr;
  Q.logCreate([](const char*,QnnLog_Level_t,uint64_t,va_list){},QNN_LOG_LEVEL_ERROR,&lg);
  QCK(Q.backendCreate(lg,nullptr,&BE));
  QCK(Q.deviceCreate(nullptr,nullptr,&DV));
}

static void* rAlloc=nullptr; static void* rToFd=nullptr;
static Buf allocBuf(uint64_t size){
  Buf b; b.size=(size+4095)&~4095ull;
  b.map=((void*(*)(int,uint32_t,int))rAlloc)(25,1,(int)b.size);
  b.fd=((int(*)(void*))rToFd)(b.map);
  return b;
}

static bool loadModel(Engine& e,const char* ctxPath,const char* libdir){
  openQnn(libdir);
  void* hr=dlopen((std::string(libdir)+"/libcdsprpc.so").c_str(),RTLD_NOW|RTLD_GLOBAL);
  rAlloc=dlsym(hr,"rpcmem_alloc"); rToFd=dlsym(hr,"rpcmem_to_fd");
  std::vector<uint8_t> bin; FILE* f=fopen(ctxPath,"rb"); if(!f) return false;
  fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET);
  bin.resize(sz); fread(bin.data(),1,sz,f); fclose(f);
  QnnSystemContext_Handle_t sc=nullptr; QCK(S.systemContextCreate(&sc));
  const QnnSystemContext_BinaryInfo_t* bi=nullptr; Qnn_ContextBinarySize_t bs=0;
  QCK(S.systemContextGetBinaryInfo(sc,bin.data(),(Qnn_ContextBinarySize_t)bin.size(),&bi,&bs));
  const QnnSystemContext_GraphInfo_t* gi =
    bi->version==QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1?bi->contextBinaryInfoV1.graphs:
    bi->version==QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2?bi->contextBinaryInfoV2.graphs:
    bi->contextBinaryInfoV3.graphs;
  const char* gn; const Qnn_Tensor_t *gin,*gout; uint32_t nIn,nOut;
  gi->version==QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1?
    (gn=gi->graphInfoV1.graphName,gin=gi->graphInfoV1.graphInputs,nIn=gi->graphInfoV1.numGraphInputs,
     gout=gi->graphInfoV1.graphOutputs,nOut=gi->graphInfoV1.numGraphOutputs):
    (gn=gi->graphInfoV2.graphName,gin=gi->graphInfoV2.graphInputs,nIn=gi->graphInfoV2.numGraphInputs,
     gout=gi->graphInfoV2.graphOutputs,nOut=gi->graphInfoV2.numGraphOutputs);
  QCK(Q.contextCreateFromBinary(BE,DV,nullptr,bin.data(),(Qnn_ContextBinarySize_t)bin.size(),&e.ctx,nullptr));
  QCK(Q.graphRetrieve(e.ctx,gn,&e.gh));
  e.inT.assign(gin,gin+nIn); e.outT.assign(gout,gout+nOut);
  e.inW=td(gin[0])[2]; e.inH=td(gin[0])[1];
  e.outW=td(gout[0])[2]; e.outH=td(gout[0])[1];
  auto reg=[&](const Qnn_Tensor_t& t,Buf& b,Qnn_MemHandle_t& m){
    b=allocBuf(tbytes(t));
    Qnn_MemDescriptor_t md=QNN_MEM_DESCRIPTOR_INIT;
    md.memShape.numDim=tk(t); md.memShape.dimSize=(uint32_t*)td(t); md.dataType=tt(t);
    QnnMemHtp_Descriptor_t hd; memset(&hd,0,sizeof hd);
    hd.type=QNN_HTP_MEM_SHARED_BUFFER; hd.size=b.size; hd.sharedBufferConfig.fd=b.fd;
    md.memType=QNN_MEM_TYPE_CUSTOM; md.customInfo=&hd;
    QCK(Q.memRegister(e.ctx,&md,1,&m));
  };
  reg(e.inT[0],e.inB,e.inM); reg(e.outT[0],e.outB,e.outM);
  tsm(e.inT[0],e.inM); tsm(e.outT[0],e.outM);
  fprintf(stderr,"[fgd] model loaded: in %dx%d out %dx%d\n",e.inW,e.inH,e.outW,e.outH);
  return true;
}

// ---- 协议 ----
struct Req { uint32_t magic,w,h,phase; };
struct Rsp { uint32_t magic,w,h,status; };
static const uint32_t REQ_MAGIC=0x46475251, RSP_MAGIC=0x46475250;

static bool recvFd(int sock,int* fd){
  char c;
  struct iovec iov={&c,1};
  char cmsgbuf[CMSG_SPACE(sizeof(int))];
  struct msghdr mh; memset(&mh,0,sizeof mh);
  mh.msg_iov=&iov; mh.msg_iovlen=1; mh.msg_control=cmsgbuf; mh.msg_controllen=sizeof cmsgbuf;
  if(recvmsg(sock,&mh,0)<=0) return false;
  for(struct cmsghdr* cm=CMSG_FIRSTHDR(&mh);cm;cm=CMSG_NXTHDR(&mh,cm))
    if(cm->cmsg_level==SOL_SOCKET&&cm->cmsg_type==SCM_RIGHTS){ memcpy(fd,CMSG_DATA(cm),sizeof(int)); return true; }
  return false;
}

int main(int argc,char**argv){
  if(argc<4){ fprintf(stderr,"usage: %s <ctx.bin> <libdir> <sockpath>\n",argv[0]); return 1; }
  const char* ctxPath=argv[1]; const char* libdir=argv[2]; const char* sockPath=argv[3];
  setenv("ADSP_LIBRARY_PATH","/usr/lib/rfsa/adsp",1);
  Engine e; if(!loadModel(e,ctxPath,libdir)){ fprintf(stderr,"loadModel failed\n"); return 2; }

  unlink(sockPath);
  int srv=socket(AF_UNIX,SOCK_STREAM,0); if(srv<0){perror("socket");return 3;}
  struct sockaddr_un sa; memset(&sa,0,sizeof sa); sa.sun_family=AF_UNIX;
  strncpy(sa.sun_path,sockPath,sizeof(sa.sun_path)-1);
  if(bind(srv,(struct sockaddr*)&sa,sizeof sa)<0){perror("bind");return 4;}
  listen(srv,4); chmod(sockPath,0666);
  fprintf(stderr,"[fgd] listening %s\n",sockPath); fflush(stderr);

  for(;;){
    int cl=accept(srv,nullptr,nullptr); if(cl<0) continue;
    fprintf(stderr,"[fgd] client connected\n");
    size_t N=(size_t)e.inW*e.inH;
    std::vector<uint8_t> p0(N*3),p1(N*3);
    while(true){
      Req rq; if(read(cl,&rq,sizeof rq)!=sizeof rq) break;
      if(rq.magic!=REQ_MAGIC){ break; }
      int fd0=-1,fd1=-1;
      if(!recvFd(cl,&fd0)||!recvFd(cl,&fd1)) break;
      int need=(int)(N*3);
      void* m0=mmap(nullptr,need,PROT_READ,MAP_SHARED,fd0,0);
      void* m1=mmap(nullptr,need,PROT_READ,MAP_SHARED,fd1,0);
      if(m0!=MAP_FAILED) memcpy(p0.data(),m0,need);
      if(m1!=MAP_FAILED) memcpy(p1.data(),m1,need);
      if(m0!=MAP_FAILED) munmap(m0,need);
      if(m1!=MAP_FAILED) munmap(m1,need);
      close(fd0); close(fd1);
      // 推理（无重跑，真实单次）
      uint8_t* dst=(uint8_t*)e.inB.map;
      sync_buf(e.inB,true,true);
      for(size_t i=0;i<N;i++) for(int c=0;c<3;c++){
        float a0=p0[i*3+c], a1=p1[i*3+c];
        if(a0<0.f) a0=0.f; if(a0>1.f) a0=1.f;
        if(a1<0.f) a1=0.f; if(a1>1.f) a1=1.f;
        dst[i*6+c]=(uint8_t)std::lround(a0*255.0f);
        dst[i*6+3+c]=(uint8_t)std::lround(a1*255.0f);
      }
      sync_buf(e.inB,false,true);
      double t0=now_ms();
      QCK(Q.graphExecute(e.gh,e.inT.data(),(uint32_t)e.inT.size(),e.outT.data(),(uint32_t)e.outT.size(),nullptr,nullptr));
      double inf=now_ms()-t0;
      sync_buf(e.outB,true,false);
      std::vector<uint8_t> fcopy(60*104*2);
      memcpy(fcopy.data(), e.outB.map, fcopy.size());
      sync_buf(e.outB,false,false);
      // 副本写进 memfd（dma-buf 跨 sendmsg 不可靠）
      int mfd=memfd_create("fgflow",0);
      ftruncate(mfd,(off_t)fcopy.size());
      void* mp=mmap(nullptr,fcopy.size(),PROT_READ|PROT_WRITE,MAP_SHARED,mfd,0);
      memcpy(mp,fcopy.data(),fcopy.size()); munmap(mp,fcopy.size());
      lseek(mfd,0,SEEK_SET);
      Rsp rp{RSP_MAGIC,rq.w,rq.h,0};
      struct iovec iov={&rp,sizeof rp};
      char cmsgbuf[CMSG_SPACE(sizeof(int))];
      struct msghdr mh; memset(&mh,0,sizeof mh);
      mh.msg_iov=&iov; mh.msg_iovlen=1; mh.msg_control=cmsgbuf; mh.msg_controllen=sizeof cmsgbuf;
      struct cmsghdr* cm=CMSG_FIRSTHDR(&mh);
      cm->cmsg_level=SOL_SOCKET; cm->cmsg_type=SCM_RIGHTS; cm->cmsg_len=CMSG_LEN(sizeof(int));
      memcpy(CMSG_DATA(cm),&mfd,sizeof(int));
      sendmsg(cl,&mh,0);
      close(mfd);
      fprintf(stderr,"[fgd] frame %ux%u infer %.2f ms\n",rq.w,rq.h,inf);
    }
    close(cl);
    fprintf(stderr,"[fgd] client disconnected\n"); fflush(stderr);
  }
  return 0;
}
