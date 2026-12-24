// Isolated exact-fragment MSL runtime diagnostic; NOT full metallib, model or service.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <vector>
#include "nc_xsv_group.hpp"
static void req(bool ok,const char* m){if(!ok){std::cerr<<"FAIL "<<m<<"\n";std::exit(1);}}
struct GemvP{uint32_t rows,K,ldx,ldy,M,acc,code,pad;};static_assert(sizeof(GemvP)==32);
struct Group{uint32_t expert_id,count,q[4];};static_assert(sizeof(Group)==24);
static void oracle_groups(const uint32_t* ids,unsigned n,const Group* groups,unsigned U){
 const std::vector<uint32_t> idx(ids,ids+n);const auto ref=xsv::group_hip_reference(idx);
 req(U==ref.size()&&U<=80,"group count");
 for(unsigned g=0;g<U;g++){req(groups[g].expert_id==ref[g].expert&&groups[g].count==ref[g].count,"group owner/count");for(unsigned j=0;j<4;j++)req(groups[g].q[j]==ref[g].q[j],"group row exact");}
}
int main(int argc,char**argv){@autoreleasepool{
 if(argc!=3||strcmp(argv[1],"--run-subset-metal"))return 2;
 auto dev=MTLCreateSystemDefaultDevice();req(dev!=nil,"device");
 NSError*err=nil;auto src=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[2]] encoding:NSUTF8StringEncoding error:&err];req(src!=nil,"source");
 auto opts=[MTLCompileOptions new];opts.languageVersion=MTLLanguageVersion4_0;opts.fastMathEnabled=NO;
 // Runtime frontend is not an offline toolchain equivalence receipt.
 auto lib=[dev newLibraryWithSource:src options:opts error:&err];if(!lib){std::cerr<<"BLOCKED_RUNTIME_MSL "<<[[err localizedDescription] UTF8String]<<"\n";return 3;}
 auto queue=[dev newCommandQueue];req(queue!=nil,"queue");
 auto pso=[&](NSString*n){auto f=[lib newFunctionWithName:n];req(f!=nil,"function");auto p=[dev newComputePipelineStateWithFunction:f error:&err];req(p!=nil,"pipeline");return p;};
 auto alloc=[&](size_t n){auto b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];req(b!=nil,"buffer");return b;};
 auto finish=[](id<MTLCommandBuffer> c){req(c!=nil,"CB");[c commit];[c waitUntilCompleted];req(c.status==MTLCommandBufferStatusCompleted&&!c.error,"fence");};
 constexpr unsigned K=3072,R=32,IB=K*4,OB=R*4,GUARD=64;
 auto w=alloc(R*(K/32)*34);auto raw=(uint8_t*)w.contents;
 for(unsigned r=0;r<R;r++)for(unsigned b=0;b<K/32;b++){auto x=raw+(r*(K/32)+b)*34;uint16_t scale=0x2800;memcpy(x,&scale,2);for(unsigned j=0;j<32;j++){int8_t z=int8_t(int((r*19+b*7+j*3)%31)-15);memcpy(x+2+j,&z,1);}}
 const std::vector<uint8_t> pristine(raw,raw+w.length);
 auto q8=pso(@"nc_gemv_q8_0_8");std::array<id<MTLComputePipelineState>,4> refp{};
 for(unsigned i=0;i<4;i++)refp[i]=pso([NSString stringWithFormat:@"nc_gemv_q8_0_%u",i+1]);
 unsigned qcases=0;
 auto launch=[&](id<MTLComputePipelineState> p,id<MTLBuffer>x,size_t xo,id<MTLBuffer>y,size_t yo,unsigned m,unsigned acc,unsigned pad){
   auto cb=[queue commandBuffer];auto e=[cb computeCommandEncoder];req(e!=nil,"projection encoder");
   GemvP g{R,K,K,R,m,acc,40,pad};[e setComputePipelineState:p];[e setBuffer:w offset:0 atIndex:0];[e setBuffer:x offset:xo atIndex:1];[e setBuffer:y offset:yo atIndex:2];[e setBytes:&g length:sizeof(g) atIndex:3];
   [e dispatchThreadgroups:MTLSizeMake((R+7)/8,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];[e endEncoding];finish(cb);
 };
 for(unsigned m=1;m<=8;m++)for(unsigned acc=0;acc<=1;acc++)for(unsigned pad=0;pad<=1;pad++){
  auto x=alloc(m*IB),a=alloc(GUARD+m*OB+GUARD),b=alloc(GUARD+m*OB+GUARD);
  memset(a.contents,0xC3,a.length);memset(b.contents,0xC3,b.length);
  auto xp=(float*)x.contents;auto ap=(float*)((uint8_t*)a.contents+GUARD);auto bp=(float*)((uint8_t*)b.contents+GUARD);
  for(unsigned t=0;t<m;t++)for(unsigned j=0;j<K;j++)xp[t*K+j]=float(int((j+3*t+5*m)%17)-8)/16.f;
  for(unsigned j=0;j<m*R;j++)ap[j]=bp[j]=float(int(j%5)-2)/32.f;
  launch(q8,x,0,a,GUARD,m,acc,pad);
  unsigned t=0;while(t<m){unsigned n=std::min(4u,m-t);launch(refp[n-1],x,t*IB,b,GUARD+t*OB,n,acc,pad);t+=n;}
  req(!memcmp(a.contents,b.contents,a.length),"NT8 vs NT1..4 exact bytes");
  for(unsigned i=0;i<GUARD;i++){req(((uint8_t*)a.contents)[i]==0xC3,"front guard");req(((uint8_t*)a.contents)[GUARD+m*OB+i]==0xC3,"tail guard");}
  if(!pad)for(unsigned t=0;t<m;t++)for(unsigned r=0;r<R;r++){int64_t sum=0;for(unsigned j=0;j<K;j++)sum+=int64_t(int((r*19+(j/32)*7+(j%32)*3)%31)-15)*(int((j+3*t+5*m)%17)-8);
   const float v=float(sum)/512.f+(acc?float(int((t*R+r)%5)-2)/32.f:0.f);req(std::isfinite(ap[t*R+r])&&ap[t*R+r]==v,"dyadic CPU oracle");}
  qcases++;
 }
 req(!memcmp(raw,pristine.data(),w.length),"weight immutable");
 // Non-dyadic / signed scales and same row in M=1..8 (not just exact integer fixtures).
 for(unsigned r=0;r<R;r++)for(unsigned b=0;b<K/32;b++){const uint16_t scale=(b%3==0?0x2b33:b%3==1?0xa800:0x3011);memcpy(raw+(r*(K/32)+b)*34,&scale,2);}
 const std::vector<uint8_t> varied(raw,raw+w.length);std::array<uint8_t,OB> row0{};
 for(unsigned m=1;m<=8;m++){
  auto x=alloc(m*IB),a=alloc(m*OB),b=alloc(m*OB);auto xp=(float*)x.contents;
  for(unsigned t=0;t<m;t++)for(unsigned j=0;j<K;j++)xp[t*K+j]=float(int((j+3*t)%37)-18)*0.113117f;
  launch(q8,x,0,a,0,m,0,0);unsigned t=0;while(t<m){unsigned n=std::min(4u,m-t);launch(refp[n-1],x,t*IB,b,t*OB,n,0,0);t+=n;}
  req(!memcmp(a.contents,b.contents,a.length),"nondyadic NT8 exact split");if(m==1)memcpy(row0.data(),a.contents,OB);else req(!memcmp(row0.data(),a.contents,OB),"same row across batch shapes");
  ++qcases;
 }
 req(!memcmp(raw,varied.data(),w.length),"varied weights immutable");
 auto gpso=pso(@"nc_moe_dedup_small_xsv8");
 constexpr unsigned N=10000,STR=2048,IST=320,MST=16;
 auto ids=alloc(N*IST),groups=alloc(N*STR),meta=alloc(N*MST);
 memset(groups.contents,0xB7,groups.length);memset(meta.contents,0xC7,meta.length);for(unsigned c=0;c<N;c++)((uint32_t*)((uint8_t*)meta.contents+c*MST))[1]=0;
 std::mt19937 rng(3357);
 for(unsigned c=0;c<N;c++){auto p=(uint32_t*)((uint8_t*)ids.contents+c*IST);for(unsigned i=0;i<80;i++)p[i]=c==0?i:c==1?0:rng()%(c%3==0?512u:c%3==1?10u:2u);}
 for(unsigned base=0;base<N;base+=128){auto cb=[queue commandBuffer];auto e=[cb computeCommandEncoder];req(e!=nil,"group encoder");[e setComputePipelineState:gpso];const uint32_t n=80;[e setBytes:&n length:4 atIndex:3];
  for(unsigned c=base;c<std::min(N,base+128);c++){[e setBuffer:ids offset:c*IST atIndex:0];[e setBuffer:groups offset:c*STR+64 atIndex:1];[e setBuffer:meta offset:c*MST atIndex:2];[e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];}
  [e endEncoding];finish(cb);}
 for(unsigned c=0;c<N;c++){auto a=(uint8_t*)groups.contents+c*STR;auto p=(uint32_t*)((uint8_t*)ids.contents+c*IST);auto m=(uint32_t*)((uint8_t*)meta.contents+c*MST);oracle_groups(p,80,(Group*)(a+64),m[0]);req(m[1]==0&&m[2]==0xC7C7C7C7u&&m[3]==0xC7C7C7C7u,"group metadata guard");for(unsigned j=0;j<64;j++)req(a[j]==0xB7,"group front guard");for(unsigned j=64+m[0]*24;j<STR;j++)req(a[j]==0xB7,"group unused/tail guard");}
 // Actual router -> group branch, not merely standalone dedup. Unique ranks
 // per row, fixexp2 forces 80 equal expert IDs (20 groups), no tie/saturation.
 // Invalid pair must be rejected without output writes.
 for(int bad:{-1,512}){auto i=alloc(80*4),g=alloc(80*24),m=alloc(16);memset(i.contents,0,i.length);memset(g.contents,0xB7,g.length);memset(m.contents,0,m.length);((int*)i.contents)[4]=bad;
   auto cb=[queue commandBuffer];auto e=[cb computeCommandEncoder];[e setComputePipelineState:gpso];[e setBuffer:i offset:0 atIndex:0];[e setBuffer:g offset:0 atIndex:1];[e setBuffer:m offset:0 atIndex:2];unsigned n=80;[e setBytes:&n length:4 atIndex:3];[e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];[e endEncoding];finish(cb);req(((uint32_t*)m.contents)[0]==0&&((uint32_t*)m.contents)[1]==1,"invalid expert rejected");for(unsigned j=0;j<g.length;j++)req(((uint8_t*)g.contents)[j]==0xB7,"invalid grouping no output");
 }
 auto rpso=pso(@"nc_route2_dedup_xsv8"),rlegacy=pso(@"nc_route2_dedup");unsigned rcases=0;
 for(unsigned T=1;T<=8;T++)for(unsigned mode:{0u,1u,2u,3u,4u}){const unsigned fix=mode<3?mode:0u;
  auto rl=alloc(T*512*4),bias=alloc(512*4),idx=alloc(T*10*4),wout=alloc(T*10*4),zin=alloc(T*768*4),zinh=alloc(T*768*4),g=alloc(64+80*24+64),mm=alloc(16);
  memset(bias.contents,0,bias.length);memset(zin.contents,0,zin.length);memset(g.contents,0xB7,g.length);memset(mm.contents,0,mm.length);
  for(unsigned t=0;t<T;t++)for(unsigned j=0;j<512;j++)((float*)rl.contents)[t*512+j]=mode==3?0.f:float(int((j+13*t)%512)-256)/128.f;
  if(mode==4)((float*)rl.contents)[5]=std::numeric_limits<float>::quiet_NaN();
  auto cb=[queue commandBuffer];auto e=[cb computeCommandEncoder];[e setComputePipelineState:rpso];[e setBuffer:rl offset:0 atIndex:0];[e setBuffer:bias offset:0 atIndex:1];[e setBuffer:idx offset:0 atIndex:2];[e setBuffer:wout offset:0 atIndex:3];float scale=3.16f;[e setBytes:&scale length:4 atIndex:4];[e setBuffer:zin offset:0 atIndex:5];[e setBuffer:zinh offset:0 atIndex:6];[e setBytes:&fix length:4 atIndex:7];[e setBuffer:g offset:64 atIndex:8];[e setBuffer:mm offset:0 atIndex:9];[e setBytes:&T length:4 atIndex:10];unsigned h=0;[e setBytes:&h length:4 atIndex:11];[e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];finish(cb);
  auto p=(uint32_t*)idx.contents;auto ww=(float*)wout.contents;unsigned U=*(uint32_t*)mm.contents;
  if(mode==4){req(U==0&&((uint32_t*)mm.contents)[1]==1,"NaN router sticky error");for(unsigned i=0;i<T*10;i++)req(!p[i]&&ww[i]==0,"invalid route deterministic safe output");for(unsigned i=0;i<g.length;i++)req(((uint8_t*)g.contents)[i]==0xB7,"invalid route no group write");++rcases;continue;}
  req(((uint32_t*)mm.contents)[1]==0,"valid router no sticky error");
  auto ixref=alloc(40),wref=alloc(40),gref=alloc(64*24),mref=alloc(16);
  for(unsigned t=0;t<T;t++){
   auto cb2=[queue commandBuffer];auto e2=[cb2 computeCommandEncoder];[e2 setComputePipelineState:rlegacy];[e2 setBuffer:rl offset:t*512*4 atIndex:0];[e2 setBuffer:bias offset:0 atIndex:1];[e2 setBuffer:ixref offset:0 atIndex:2];[e2 setBuffer:wref offset:0 atIndex:3];[e2 setBytes:&scale length:4 atIndex:4];[e2 setBuffer:zin offset:0 atIndex:5];[e2 setBuffer:zinh offset:0 atIndex:6];[e2 setBytes:&fix length:4 atIndex:7];[e2 setBuffer:gref offset:0 atIndex:8];[e2 setBuffer:mref offset:0 atIndex:9];unsigned one=1;[e2 setBytes:&one length:4 atIndex:10];[e2 setBytes:&h length:4 atIndex:11];[e2 dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e2 endEncoding];finish(cb2);
   req(!memcmp(p+t*10,ixref.contents,40)&&!memcmp(ww+t*10,wref.contents,40),"router idx/weight exact recompiled legacy T1");
   double sum=0;for(unsigned j=0;j<10;j++){unsigned ex=fix==2?0:fix==1||mode==3?j:((511-j+512-13*t)%512);req(p[t*10+j]==ex,"router exact top10/tie");sum+=ww[t*10+j];}req(std::abs(sum-3.16)<.00001,"normalized route weights");
  }
  auto bytes=(uint8_t*)g.contents;oracle_groups(p,T*10,(Group*)(bytes+64),U);for(unsigned i=0;i<64;i++)req(bytes[i]==0xB7,"router front guard");for(unsigned i=64+U*24;i<g.length;i++)req(bytes[i]==0xB7,"router tail guard");++rcases;
 }
 std::cout<<"PASS exact-fragment runtime MSL only q8_cases="<<qcases<<" group_cases="<<N<<" route_cases="<<rcases<<" guards=1 oracle=1; full metallib and expert K5/K6 NOT_VERIFIED\n";
 return 0;
}}
