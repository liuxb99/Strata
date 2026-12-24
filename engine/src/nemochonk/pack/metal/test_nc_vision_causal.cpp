#include "nc_vision_causal.hpp"
#include <cassert>
#include <cstdio>
using namespace ncvcausal;
int main(int argc,char**argv){
 assert(argc==2);Dir dir;dir.fd=directory(argv[1]);assert(dir.fd>=0);
 ImageIdentity im{};im.width=28;im.height=28;im.start=1;im.count=2;im.sha[0]=0x56;
 std::vector<int> ids{1,10,10,13,2};std::vector<uint16_t> x(2*WIDTH,0x3f80),y(x.size(),0x4000);
 assert(save(dir.fd,"input.bin",0,im,ids,x));assert(!save(dir.fd,"input.bin",0,im,ids,x));assert(replay(dir.fd,0,im,ids,y)&&x==y);
 assert(!replay(dir.fd,1,im,ids,y));
 auto bad=ids;bad.back()++;assert(!replay(dir.fd,0,im,bad,y));
 auto wrong=im;wrong.sha[0]++;assert(!replay(dir.fd,0,wrong,ids,y));
 wrong=im;wrong.width=42;assert(!replay(dir.fd,0,wrong,ids,y));
 auto invalid=x;invalid[0]=0x7f80;assert(!save(dir.fd,"bad.bin",0,im,ids,invalid));
 // Corrupt exact payload while keeping length, detect hash (test-owned file).
 int fd=openat(dir.fd,"input.bin",O_WRONLY|O_NOFOLLOW);assert(fd>=0);uint16_t change=0x3f81;assert(pwrite(fd,&change,2,sizeof(Header)+ids.size()*4)==2);close(fd);
 const auto prev=y;assert(!replay(dir.fd,0,im,ids,y)&&y==prev);
 Trace tr;assert(tr.start(dir.fd));float a[]={1,2,3};tr.add(1,0,0,0,3,0,a);assert(tr.finish());
 puts("PASS capture/replay source/shape/tokens/slot, payload corruption, no overwrite/nonfinite, trace");
}
