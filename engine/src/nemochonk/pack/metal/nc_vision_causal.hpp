// Research-only, bounded single-image capture/replay, private operator directory.
#pragma once
#include <CommonCrypto/CommonDigest.h>
#include <array>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <string>
#include <algorithm>
namespace ncvcausal {
constexpr uint32_t MAX_TOKENS=8192, MAX_ROWS=3200, WIDTH=3072;
using Sha=std::array<uint8_t,32>;
struct ImageIdentity {Sha sha{};uint32_t width=0,height=0,start=0,count=0;};
struct Header {char magic[8];uint32_t version,width,height,start,count,tokens,slot,unused;Sha image, payload;};
static_assert(sizeof(Header)==104);
inline bool io(int fd,void* p,size_t n,bool write_mode){
 auto* c=static_cast<uint8_t*>(p);while(n){ssize_t z=write_mode?::write(fd,c,n) : ::read(fd,c,n);
 if(z<0&&errno==EINTR)continue;if(z<=0)return false;c+=z;n-=size_t(z);}return true;
}
inline bool image_sha(const std::string& path,Sha& out){
 int fd=open(path.c_str(),O_RDONLY|O_NOFOLLOW|O_NONBLOCK);if(fd<0)return false;
 struct stat s{};bool ok=!fstat(fd,&s)&&S_ISREG(s.st_mode)&&s.st_size>0&&s.st_size<=(32ll<<20);
 CC_SHA256_CTX ctx;CC_SHA256_Init(&ctx);std::array<uint8_t,65536> b{};uint64_t n=0;
 while(ok){ssize_t z=read(fd,b.data(),b.size());if(z<0&&errno==EINTR)continue;if(z<0){ok=false;break;}if(!z)break;n+=z;if(n>uint64_t(s.st_size)){ok=false;break;}CC_SHA256_Update(&ctx,b.data(),CC_LONG(z));}
 close(fd);CC_SHA256_Final(out.data(),&ctx);return ok&&n==uint64_t(s.st_size);
}
inline Sha payload_sha(const std::vector<int>& ids,const std::vector<uint16_t>& rows){
 Sha s;CC_SHA256_CTX ctx;CC_SHA256_Init(&ctx);CC_SHA256_Update(&ctx,ids.data(),CC_LONG(ids.size()*4));CC_SHA256_Update(&ctx,rows.data(),CC_LONG(rows.size()*2));CC_SHA256_Final(s.data(),&ctx);return s;
}
inline bool valid(const ImageIdentity& i,const std::vector<int>& ids,const std::vector<uint16_t>& rows){
 if(!i.width||!i.height||i.width>1540||i.height>1540||!i.count||i.count>MAX_ROWS||ids.size()>MAX_TOKENS||i.start>=ids.size()||i.count>=ids.size()-i.start||rows.size()!=size_t(i.count)*WIDTH||ids[i.start+i.count]!=13)return false;
 if(!std::all_of(ids.begin()+i.start,ids.begin()+i.start+i.count,[](int t){return t==10;}))return false;
 return std::all_of(rows.begin(),rows.end(),[](uint16_t b){return (b&0x7f80)!=0x7f80;});
}
inline int directory(const char* path){
 if(!path||!*path)return -1;int fd=open(path,O_RDONLY|O_DIRECTORY|O_NOFOLLOW);if(fd<0)return -1;struct stat s{};
 if(fstat(fd,&s)||s.st_uid!=geteuid()||(s.st_mode&077)){close(fd);return -1;}return fd;
}
inline bool save(int dir,const char* filename,uint32_t slot,const ImageIdentity& i,const std::vector<int>& ids,const std::vector<uint16_t>& rows){
 if(dir<0||!valid(i,ids,rows))return false;
 Header h{{'N','C','V','C','A','U','S','1'},1,i.width,i.height,i.start,i.count,uint32_t(ids.size()),slot,0,i.sha,payload_sha(ids,rows)};
 int fd=openat(dir,filename,O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW,0600);if(fd<0)return false;
 bool ok=io(fd,&h,sizeof(h),true)&&io(fd,const_cast<int*>(ids.data()),ids.size()*4,true)&&io(fd,const_cast<uint16_t*>(rows.data()),rows.size()*2,true);
 return close(fd)==0&&ok;
}
inline bool replay(int dir,uint32_t slot,const ImageIdentity& i,const std::vector<int>& ids,std::vector<uint16_t>& rows){
 if(dir<0||!valid(i,ids,rows))return false;int fd=openat(dir,"input.bin",O_RDONLY|O_NOFOLLOW|O_NONBLOCK);if(fd<0)return false;
 struct stat st{};Header h{};const auto expected=sizeof(h)+ids.size()*4+rows.size()*2;
 bool ok=!fstat(fd,&st)&&S_ISREG(st.st_mode)&&st.st_uid==geteuid()&&!(st.st_mode&077)&&st.st_size==static_cast<off_t>(expected)&&io(fd,&h,sizeof(h),false)&&
 !memcmp(h.magic,"NCVCAUS1",8)&&h.version==1&&h.width==i.width&&h.height==i.height&&h.start==i.start&&h.count==i.count&&h.tokens==ids.size()&&h.slot==slot&&!h.unused&&h.image==i.sha;
 std::vector<int> tok;std::vector<uint16_t> data;if(ok){try{tok.resize(ids.size());data.resize(rows.size());}catch(...){close(fd);return false;}ok=io(fd,tok.data(),tok.size()*4,false)&&io(fd,data.data(),data.size()*2,false)&&tok==ids&&valid(i,ids,data)&&payload_sha(tok,data)==h.payload;}
 close(fd);if(ok)rows.swap(data);return ok;
}
inline uint32_t requested_rid(){const char* v=getenv("NC_VISION_CAUSAL_RID");if(!v)return 0;char* end=nullptr;long z=strtol(v,&end,10);return end!=v&&!*end&&z>0&&z<=32?uint32_t(z):0;}
inline std::string hex(const Sha& s){const char* lut="0123456789abcdef";std::string out;for(auto b:s){out+=lut[b>>4];out+=lut[b&15];}return out;}
struct Dir {int fd=-1;~Dir(){if(fd>=0)close(fd);}Dir()=default;Dir(const Dir&)=delete;Dir& operator=(const Dir&)=delete;};
}
namespace ncvcausal {
// Trace only a handful of fixed block cuts; no data-dependent sampling.
// Each record has explicit type/position/row width. Caller chooses fixture-only file.
struct TraceRecord {uint32_t section,layer,pos,row,width,type;};
struct Trace {
 int fd=-1;bool ok=true;uint64_t bytes=0;uint32_t records=0;
 ~Trace(){if(fd>=0)close(fd);}
 bool start(int dir){fd=openat(dir,"trace.bin",O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW,0600);ok=fd>=0;if(ok){char magic[]="NCVTRC01";ok=io(fd,magic,8,true);bytes=8;}return ok;}
 void add(uint32_t section,uint32_t layer,uint32_t pos,uint32_t row,uint32_t width,uint32_t type,const void* ptr){
  if(fd<0||!ok)return;TraceRecord r{section,layer,pos,row,width,type};uint64_t n=uint64_t(width)*4;
  if(!ptr||!width||width>12288||records>=512||bytes+sizeof(r)+n>(16ull<<20)){ok=false;return;}
  ok=io(fd,&r,sizeof(r),true)&&io(fd,const_cast<void*>(ptr),size_t(n),true);bytes+=sizeof(r)+n;++records;
 }
 bool finish(){if(fd<0)return false;TraceRecord end{UINT32_MAX,records,0,0,0,0};const bool good=ok&&io(fd,&end,sizeof(end),true);bool closed=close(fd)==0;fd=-1;return good&&closed;}
};
inline bool vision_cut(int b){return b==0||b==9||b==19||b==29;}
inline bool lm_cut(int b){return b==0||b==9||b==19||b==29||b==39;}
}
