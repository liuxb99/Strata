// Isolated deployed T1 W1 R4 / W2 R2 vs grouped canonical arithmetic.
// Synthetic non-dyadic IQ3 packed blocks, no model/service.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>
namespace iqtab {
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
}
static void req(bool b,const char*s){if(!b){std::cerr<<"FAIL "<<s<<"\n";std::exit(1);}}
struct Tables {
 uint64_t iq1s_grid[2048],iq2s_grid[1024],iq2xs_grid[512],iq2xxs_grid[256];
 uint32_t iq3s_grid[512],iq3xxs_grid[256];uint8_t ksigns_iq2xs[128];int8_t kvalues_iq4nl[16];uint8_t kmask_iq2xs[8],pad[8];
};static_assert(sizeof(Tables)==33952);
struct ExpertEntry {uint64_t w1_ptr,w2_ptr;uint32_t w1_code,w2_code,flags,pad;};static_assert(sizeof(ExpertEntry)==32);
struct Group{uint32_t expert_id,count,q[4];};static_assert(sizeof(Group)==24);
struct FusedP {uint32_t stage,moe_slot,nrouted,T,sh_rows,sh_K,sh_code,R;};static_assert(sizeof(FusedP)==32);
struct GemvP{uint32_t rows,K,ldx,ldy,M,acc,code,pad;};
struct Job{uint32_t w_lo,w_hi,rows,K,code,xsel,y_off,ldy,tile0,pad0,pad1,pad2;};
struct MultiP6{uint32_t njobs,M,ldx0,ldx1;Job jobs[6];};static_assert(sizeof(Job)==48&&sizeof(MultiP6)==304);
static uint32_t u32(const uint8_t*p){uint32_t x;memcpy(&x,p,4);return x;}
static uint16_t u16(const uint8_t*p){uint16_t x;memcpy(&x,p,2);return x;}
static void iqfill(uint8_t*raw,unsigned code,unsigned rows,unsigned K,unsigned expert){
 const unsigned B=code==36?98:110, nb=K/256;
 for(unsigned r=0;r<rows;r++)for(unsigned sb=0;sb<nb;sb++){
   auto p=raw+(r*nb+sb)*B;const uint16_t scales[]={0x1bcd,0x1f37,0x23ad,0x9dfa};uint16_t d=scales[(r+sb+expert)%4];memcpy(p,&d,2);
   for(unsigned j=2;j<B;j++)p[j]=uint8_t((r*17+sb*23+j*29+expert*91)%251);
   if(code==36)for(unsigned ib=0;ib<8;ib++){const uint32_t aux=(u32(p+66+4*ib)&0x0fffffffu)|(((r+sb+ib+expert)%4u)<<28);memcpy(p+66+4*ib,&aux,4);}
   else for(unsigned j=106;j<110;j++)p[j]=uint8_t(((r+j+expert)%4)|(((sb+j)%4)<<4));
 }
}
static int iqnumer(const uint8_t*p,unsigned code,unsigned j){
 const unsigned lane=j/8,ib=lane/4,l=lane%4,k=j%8;const uint16_t idx=u16(p+2+lane*2);
 uint32_t grid=0,scale=0,sgn=0;
 if(code==36){
  const uint32_t aux=u32(p+66+ib*4);scale=2*(aux>>28)+1;sgn=iqtab::ksigns_iq2xs[(aux>>(7*l))&127u];
  grid=iqtab::iq3xxs_grid[k<4?(idx&255u):(idx>>8)];
 }else{
  const uint8_t sc=p[106+(ib>>1)],hb=p[66+ib];scale=1+2*((ib&1)?sc>>4:sc&15);
  const unsigned i0=(idx&255u)|((unsigned(hb)<<(8-2*l))&256u),i1=(idx>>8)|((unsigned(hb)<<(7-2*l))&256u);
  grid=iqtab::iq3s_grid[k<4?i0:i1];sgn=p[74+lane];
 }
 const int mag=int((grid>>(8*(k%4)))&255u);return int(scale)*((sgn&(1u<<k))?-mag:mag);
}
#include "nc_k2_split_contract.hpp"
#include "e3-patterns.hpp"
#include "k2-output-contract.hpp"
int main(int argc,char**argv){@autoreleasepool{
 if(argc!=4||strcmp(argv[1],"--run-k2-fixture"))return 2;
 constexpr const char* pin="b5a33aca59cac045fc7251b9641f7fdb78e70499728dcf15f00ef571c8662baf";
 if(strcmp(argv[3],pin))return 2;
 NSError*err=nil;auto url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]];
 auto attrs=[[NSFileManager defaultManager] attributesOfItemAtPath:url.path error:&err];req(attrs&&[attrs[NSFileType] isEqual:NSFileTypeRegular]&&[attrs[NSFileSize] unsignedLongLongValue]<=(1u<<20),"source size/type");
 auto data=[NSData dataWithContentsOfURL:url options:0 error:&err];req(data&&data.length<=(1u<<20),"source read");
 unsigned char sha[CC_SHA256_DIGEST_LENGTH];CC_SHA256(data.bytes,CC_LONG(data.length),sha);const char*h="0123456789abcdef";std::string actual;for(auto c:sha){actual.push_back(h[c>>4]);actual.push_back(h[c&15]);}req(actual==pin,"exact K2 source SHA");
 auto src=[[NSString alloc]initWithData:data encoding:NSUTF8StringEncoding];req(src!=nil,"source utf8");auto dev=MTLCreateSystemDefaultDevice();req(dev!=nil,"device");
 auto opt=[MTLCompileOptions new];opt.languageVersion=MTLLanguageVersion4_0;opt.fastMathEnabled=NO;opt.preprocessorMacros=@{};
 auto lib=[dev newLibraryWithSource:src options:opt error:&err];if(!lib){std::cerr<<"BLOCKED full runtime compile "<<[[err localizedDescription] UTF8String]<<"\n";return 3;}
 auto q=[dev newCommandQueue];req(q!=nil,"queue");
 auto alloc=[&](size_t n){req(n>0&&n<32u*1024*1024,"individual buffer cap");auto b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];req(b!=nil,"alloc");return b;};
 auto pso=[&](std::string s){auto f=[lib newFunctionWithName:[NSString stringWithUTF8String:s.c_str()]];req(f!=nil,"function");auto p=[dev newComputePipelineStateWithFunction:f error:&err];req(p!=nil&&p.threadExecutionWidth==32&&p.maxTotalThreadsPerThreadgroup>=128,"pipeline");return p;};
 auto fence=[](id<MTLCommandBuffer> cb){req(cb!=nil,"CB");[cb commit];[cb waitUntilCompleted];req(cb.status==MTLCommandBufferStatusCompleted&&!cb.error,"fence");};
 constexpr unsigned G=64,MAXT=8;
 auto e8=alloc(2048+sizeof(Tables));memset(e8.contents,0,e8.length);Tables tab{};
 #define CP(x) memcpy(tab.x,iqtab::x,sizeof(tab.x))
 CP(iq1s_grid);CP(iq2s_grid);CP(iq2xs_grid);CP(iq2xxs_grid);CP(iq3s_grid);CP(iq3xxs_grid);CP(ksigns_iq2xs);CP(kvalues_iq4nl);CP(kmask_iq2xs);
 #undef CP
 memcpy((uint8_t*)e8.contents+2048,&tab,sizeof tab);
 uint32_t rng=3357147;auto next=[&](){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;};unsigned cases=0;
 for(unsigned code:{36u,37u})for(unsigned st:{1u,2u}){@autoreleasepool{
  unsigned rows=st==1?4096:768,K=st==1?768:4096,R=st==1?4:2,SR=st==1?4096:3072,SK=st==1?3072:4096,B=code==36?98:110;
  size_t bytes=rows*(K/256)*B;std::array<id<MTLBuffer>,2>w{alloc(bytes),alloc(bytes)};
  for(unsigned i=0;i<2;++i)iqfill((uint8_t*)w[i].contents,code,rows,K,i+1);
  auto dir=alloc(512*sizeof(ExpertEntry));memset(dir.contents,0,dir.length);auto dd=(ExpertEntry*)dir.contents;
  for(unsigned i=0;i<512;i++)dd[i]={st==1?w[i%2].gpuAddress:0ull,st==2?w[i%2].gpuAddress:0ull,code,code,0,0};
  auto groups=alloc(80*sizeof(Group)),meta=alloc(16),x=alloc((st==1?MAXT:MAXT*10)*K*4),sx=alloc(MAXT*SK*4),shw=alloc(size_t(SR)*SK/32*34);
  for(auto a:{x,sx}){auto f=(float*)a.contents;for(unsigned i=0;i<a.length/4;i++)f[i]=float(int(next()%200001u)-100000)*0.000012731f+0.00000191f;}
  auto raw=(uint8_t*)shw.contents;for(size_t b=0;b<shw.length/34;b++){const uint16_t hsc=0x2000+(b%83);memcpy(raw+34*b,&hsc,2);for(unsigned j=2;j<34;j++)raw[34*b+j]=uint8_t(int(next()%255)-127);}
  const std::string suffix=code==36?"iq3xxs":"iq3s",canonical=st==2?"_canonical":"";
  auto splitP=pso("nc_moe_k2_routed_w"+std::to_string(st)+"_"+suffix);
  for(unsigned test=1;test<=MAXT+3;++test){@autoreleasepool{
   const unsigned T=std::min(test,MAXT);const K2TracePattern* trace=test>MAXT?&(code==36?k2_trace_36:k2_trace_37)[test-MAXT-1]:nullptr;
   nc_k2::Plan p{};req(nc_k2::plan(T,st,SR,SK,p),"plan");
   // stage1 output uses same AQ buffer; stage2 input is a single combined AQ
   // materialized from independent non-dyadic synthetic source activations.
   auto routeX=x,sharedX=sx;size_t sharedXoff=0;
   if(st==2){routeX=alloc(p.shoff+p.shared_input);memcpy(routeX.contents,x.contents,p.route_input);memcpy((uint8_t*)routeX.contents+p.shoff,sx.contents,p.shared_input);sharedX=routeX;sharedXoff=p.shoff;}
   const size_t sout=st==1?p.shoff:0, routeBytes=p.route_output, sharedBytes=p.shared_output;
   auto oa=alloc(G+routeBytes+(st==1?sharedBytes:0)+G),ob=alloc(oa.length);
   auto sa=st==1?oa:alloc(G+sharedBytes+G),sb=st==1?ob:alloc(sa.length);
   auto pa=pso("nc_moe_fused_dedup_k0_"+std::to_string(T)+canonical+"_"+suffix),ps=pso("nc_gemv_q8_0_"+std::to_string(T));
   // T top10 distinct per row, alternate repeated experts, stable group split at 4.
   std::vector<Group> gv;std::array<int,512> last;last.fill(-1);
   for(unsigned i=0;i<T*10;i++){unsigned id=trace?trace->idx[i]:(i%10)*17;int j=last[id];if(j<0||gv[j].count==4){last[id]=int(gv.size());gv.push_back({id,1,{i,0,0,0}});}else{auto&g=gv[j];g.q[g.count++]=i;}}
   if(trace)req(gv.size()==trace->U,"E3 grouping count");
   memset(meta.contents,0,16);memcpy(groups.contents,gv.data(),gv.size()*sizeof(Group));*(uint32_t*)meta.contents=gv.size();
   auto run=[&](bool split,id<MTLBuffer> rout,id<MTLBuffer> shared){
    memset(rout.contents,0xA7,rout.length);memset(shared.contents,0xA7,shared.length);
    auto cb=[q commandBuffer];auto e=[cb computeCommandEncoder];req(e!=nil,"encoder");[e setComputePipelineState:(split?splitP:pa)];
    for(auto ww:w)[e useResource:ww usage:MTLResourceUsageRead];
    FusedP fp{st,0,p.route_tg,T,SR,SK,40,R};
    [e setBuffer:dir offset:0 atIndex:1];[e setBuffer:groups offset:0 atIndex:2];[e setBuffer:meta offset:0 atIndex:3];
    [e setBuffer:routeX offset:0 atIndex:4];[e setBuffer:routeX offset:0 atIndex:5];[e setBuffer:rout offset:G atIndex:6];[e setBytes:&fp length:sizeof(fp) atIndex:7];[e setBuffer:e8 offset:0 atIndex:8];
    [e setBuffer:shw offset:0 atIndex:9];[e setBuffer:sharedX offset:sharedXoff atIndex:10];[e setBuffer:shared offset:G+sout atIndex:11];
    [e dispatchThreadgroups:MTLSizeMake(p.route_tg+(split?0:p.shared_tg),1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    if(split){[e memoryBarrierWithScope:MTLBarrierScopeBuffers];[e setComputePipelineState:ps];[e setBuffer:shw offset:0 atIndex:0];[e setBuffer:sharedX offset:sharedXoff atIndex:1];[e setBuffer:shared offset:G+sout atIndex:2];GemvP gp{SR,SK,SK,SR,T,0,40,st==1?1u:0u};[e setBytes:&gp length:sizeof(gp) atIndex:3];[e dispatchThreadgroups:MTLSizeMake(p.shared_tg,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];}
    [e endEncoding];fence(cb);
   };
   run(false,oa,sa);run(true,ob,sb);
   req(memcmp(oa.contents,ob.contents,oa.length)==0&&memcmp(sa.contents,sb.contents,sa.length)==0,"full bytes A B");
   req(nc_k2_test::exact_active_pair((const uint8_t*)oa.contents+G,(const uint8_t*)ob.contents+G,routeBytes),"routed active words written finite exact");
   req(nc_k2_test::exact_active_pair((const uint8_t*)sa.contents+G+sout,(const uint8_t*)sb.contents+G+sout,sharedBytes),"shared active words written finite exact");
   for(auto b:{oa,sa}){auto u=(uint8_t*)b.contents;for(unsigned i=0;i<G;i++)req(u[i]==0xA7&&u[b.length-G+i]==0xA7,"guards");auto f=(float*)(u+G);bool nz=false;for(size_t j=0;j<(b.length-2*G)/4;j++){req(std::isfinite(f[j]),"finite");nz|=f[j]!=0;}req(nz,"nonzero");}
   std::cout<<"K2_CASE code="<<code<<" stage="<<st<<" T="<<T<<" groups="<<gv.size()<<" trace_lid="<<(trace?int(trace->lid):-1)<<" bitdiff=0 dispatchA=1 dispatchB=2"<<std::endl;++cases;
  }}
 }}
 req(cases==44,"coverage");std::cout<<"K2_FIXTURE_COMPLETE cases="<<cases<<" exact_fused_split=1 canonical_reference_inherited_K0=NOT_RETESTED"<<std::endl;return 0;
}}
