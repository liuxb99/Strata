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
struct Diff{uint64_t bits=0,finite=0;double maxabs=0;uint32_t first_a=0,first_b=0;};
static Diff compare(const float*a,const float*b,unsigned n){
 Diff d;for(unsigned i=0;i<n;i++){uint32_t x,y;memcpy(&x,a+i,4);memcpy(&y,b+i,4);
   if(x!=y){if(!d.bits){d.first_a=x;d.first_b=y;}++d.bits;}
   if(!std::isfinite(a[i])||!std::isfinite(b[i]))++d.finite;else d.maxabs=std::max(d.maxabs,std::abs(double(a[i])-b[i]));}return d;
}
int main(int argc,char**argv){@autoreleasepool{
 if(argc!=4||strcmp(argv[1],"--run-canonical-only")||strlen(argv[3])!=64)return 2;
 constexpr const char* pin="c52d0aca6c3b459ddc39fcaa85cd57c3fa54943068defe8b28ad4f0969223aa0";
 if(strcmp(argv[3],pin))return 2;
 NSError*err=nil;auto url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]];
 auto attrs=[[NSFileManager defaultManager] attributesOfItemAtPath:url.path error:&err];req(attrs&&[attrs[NSFileType] isEqual:NSFileTypeRegular]&&[attrs[NSFileSize] unsignedLongLongValue]<=(1u<<20),"source size/type");
 auto data=[NSData dataWithContentsOfURL:url options:0 error:&err];req(data&&data.length<=(1u<<20),"source read");
 unsigned char sha[CC_SHA256_DIGEST_LENGTH];CC_SHA256(data.bytes,CC_LONG(data.length),sha);const char*h="0123456789abcdef";std::string actual;for(auto c:sha){actual.push_back(h[c>>4]);actual.push_back(h[c&15]);}req(actual==pin,"exact canonical source SHA");
 auto source=[[NSString alloc]initWithData:data encoding:NSUTF8StringEncoding];req(source!=nil,"UTF8");
 auto dev=MTLCreateSystemDefaultDevice();req(dev!=nil,"device");
 auto opt=[MTLCompileOptions new];opt.languageVersion=MTLLanguageVersion4_0;opt.fastMathEnabled=NO;opt.preprocessorMacros=@{};
 auto lib=[dev newLibraryWithSource:source options:opt error:&err];if(!lib){std::cerr<<"BLOCKED full runtime compile "<<[[err localizedDescription] UTF8String]<<"\n";return 3;}
 auto q=[dev newCommandQueue];req(q!=nil,"queue");
 auto alloc=[&](size_t n){req(n>0&&n<8u*1024*1024,"individual buffer cap");auto b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];req(b!=nil,"buffer");return b;};
 auto pso=[&](NSString*n){auto f=[lib newFunctionWithName:n];req(f!=nil,"function");auto p=[dev newComputePipelineStateWithFunction:f error:&err];req(p!=nil&&p.threadExecutionWidth==32&&p.maxTotalThreadsPerThreadgroup>=128,"pipeline");return p;};
 auto fence=[](id<MTLCommandBuffer> cb){req(cb!=nil,"CB");[cb commit];[cb waitUntilCompleted];req(cb.status==MTLCommandBufferStatusCompleted&&!cb.error,"fence");};
 constexpr unsigned GUARD=64,T=8,PAIRS=T*10;
 auto e8=alloc(2048+sizeof(Tables));memset(e8.contents,0,e8.length);Tables tab{};
 #define CP(x) memcpy(tab.x,iqtab::x,sizeof(tab.x))
 CP(iq1s_grid);CP(iq2s_grid);CP(iq2xs_grid);CP(iq2xxs_grid);CP(iq3s_grid);CP(iq3xxs_grid);CP(ksigns_iq2xs);CP(kvalues_iq4nl);CP(kmask_iq2xs);
 #undef CP
 memcpy((uint8_t*)e8.contents+2048,&tab,sizeof tab);
 uint32_t rng=3357147;auto next=[&](){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;};
 unsigned cases=0,routecases=0;uint64_t canonical_diff=0,current_diff=0,old_r4_diff=0;double max_canonical=0,max_current=0;
 for(unsigned code:{36u,37u})for(unsigned stage:{1u,2u}){@autoreleasepool{
  auto can=pso(code==36?@"nc_moe_fused_dedup_xsv8_canonical_iq3xxs":@"nc_moe_fused_dedup_xsv8_canonical_iq3s");
  auto current=pso(code==36?@"nc_moe_fused_dedup_xsv8_iq3xxs":@"nc_moe_fused_dedup_xsv8_iq3s");
  auto old=pso(code==36?@"nc_moe_fused_iq3xxs":@"nc_moe_fused_iq3s");
  const unsigned rows=stage==1?4096:768,K=stage==1?768:4096,B=code==36?98:110,bytes=rows*(K/256)*B;
  std::array<id<MTLBuffer>,2>w{alloc(bytes),alloc(bytes)};
  for(unsigned i=0;i<2;i++)iqfill((uint8_t*)w[i].contents,code,rows,K,i+1);
  auto dir=alloc(512*sizeof(ExpertEntry));memset(dir.contents,0,dir.length);auto dd=(ExpertEntry*)dir.contents;
  for(unsigned i=0;i<2;i++){unsigned e=i?11:7;dd[e]={stage==1?w[i].gpuAddress:0ull,stage==2?w[i].gpuAddress:0ull,code,code,0,0};}
  auto groups=alloc(80*sizeof(Group)),meta=alloc(16),x=alloc((stage==1?T:PAIRS)*K*4),out=alloc(2*GUARD+PAIRS*rows*4),ref=alloc(out.length),ctrl=alloc(out.length),shdummy=alloc(64),idx=alloc(4),oldr4=alloc(out.length);
  auto xp=(float*)x.contents;for(unsigned i=0;i<x.length/4;i++)xp[i]=float(int(next()%200001u)-100000)*0.000012731f+0.00000191f;
  const std::array<std::array<unsigned,4>,2> qids={{{73,0,21,49},{12,58,37,64}}};
  auto grouped=[&](id<MTLComputePipelineState> p,const std::vector<Group>&g,id<MTLBuffer> y,unsigned R){
    memset(y.contents,0xA7,y.length);memset(meta.contents,0,meta.length);memcpy(groups.contents,g.data(),g.size()*sizeof(Group));*(uint32_t*)meta.contents=g.size();
    FusedP fp{stage,0,unsigned(g.size())*rows/(4*R),T,0,K,40,R};
    auto cb=[q commandBuffer];auto e=[cb computeCommandEncoder];req(e!=nil,"group encoder");
    [e setComputePipelineState:p];for(auto ww:w)[e useResource:ww usage:MTLResourceUsageRead];
    [e setBuffer:dir offset:0 atIndex:1];[e setBuffer:groups offset:0 atIndex:2];[e setBuffer:meta offset:0 atIndex:3];
    [e setBuffer:x offset:0 atIndex:4];[e setBuffer:x offset:0 atIndex:5];[e setBuffer:y offset:GUARD atIndex:6];[e setBytes:&fp length:sizeof(fp) atIndex:7];
    [e setBuffer:e8 offset:0 atIndex:8];[e setBuffer:shdummy offset:0 atIndex:9];[e setBuffer:shdummy offset:0 atIndex:10];[e setBuffer:shdummy offset:0 atIndex:11];
    [e dispatchThreadgroups:MTLSizeMake(fp.nrouted,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];[e endEncoding];fence(cb);
  };
  // True legacy non-dedup T1 kernel, exactly one routed item q=0 per
  // invocation. Bind the selected source activation and selected output row.
  auto legacy=[&](const std::vector<Group>&g,id<MTLBuffer> y,unsigned R){
    memset(y.contents,0xA7,y.length);
    for(auto a:g)for(unsigned j=0;j<a.count;j++){
      unsigned qi=a.q[j],xi=stage==1?qi/10:qi;*(uint32_t*)idx.contents=a.expert_id;
      FusedP fp{stage,0,rows/(4*R),1,0,K,40,R};
      auto cb=[q commandBuffer];auto e=[cb computeCommandEncoder];req(e!=nil,"legacy encoder");[e setComputePipelineState:old];for(auto ww:w)[e useResource:ww usage:MTLResourceUsageRead];
      [e setBuffer:dir offset:0 atIndex:1];[e setBuffer:idx offset:0 atIndex:2];
      [e setBuffer:x offset:size_t(xi)*K*4 atIndex:3];[e setBuffer:x offset:size_t(xi)*K*4 atIndex:4];
      [e setBuffer:y offset:GUARD+size_t(qi)*rows*4 atIndex:5];[e setBytes:&fp length:sizeof(fp) atIndex:6];
      [e setBuffer:e8 offset:0 atIndex:7];[e setBuffer:shdummy offset:0 atIndex:8];[e setBuffer:shdummy offset:0 atIndex:9];[e setBuffer:shdummy offset:0 atIndex:10];
      [e dispatchThreadgroups:MTLSizeMake(fp.nrouted,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];[e endEncoding];fence(cb);
    }
  };
  for(unsigned cnt=1;cnt<=4;cnt++){
   std::vector<Group> g;std::array<bool,PAIRS> selected{};
   for(unsigned i=0;i<2;i++){Group v{i?11u:7u,cnt,{}};for(unsigned j=0;j<cnt;j++){v.q[j]=qids[i][j];selected[v.q[j]]=true;}g.push_back(v);}
   legacy(g,ref,2);legacy(g,oldr4,4);
   auto guard=[&](id<MTLBuffer> y){
     auto p=(uint8_t*)y.contents;for(unsigned j=0;j<GUARD;j++)req(p[j]==0xA7&&p[GUARD+PAIRS*rows*4+j]==0xA7,"front/tail guard");
     for(unsigned qi=0;qi<PAIRS;qi++)if(!selected[qi])for(unsigned r=0;r<rows;r++)req(u32(p+GUARD+4*(qi*rows+r))==0xA7A7A7A7u,"unselected output guard");
   };
   guard(ref);guard(oldr4);
   for(unsigned R:{2u,4u}){
    grouped(can,g,out,R);grouped(current,g,ctrl,R);guard(out);guard(ctrl);Diff dc,dx,d4;
    for(unsigned qi=0;qi<PAIRS;qi++)if(selected[qi]){
      auto slice=[&](id<MTLBuffer> y){return (const float*)((uint8_t*)y.contents+GUARD)+qi*rows;};
      auto merge=[](Diff&a,Diff b){if(!a.bits&&b.bits){a.first_a=b.first_a;a.first_b=b.first_b;}a.bits+=b.bits;a.finite+=b.finite;a.maxabs=std::max(a.maxabs,b.maxabs);};
      auto deployed=stage==1?oldr4:ref;
      merge(dc,compare(slice(out),slice(deployed),rows));merge(dx,compare(slice(ctrl),slice(deployed),rows));merge(d4,compare(slice(oldr4),slice(ref),rows));
    }
    req(!dc.finite&&!dx.finite&&!d4.finite,"finite outputs");
    canonical_diff+=dc.bits;current_diff+=dx.bits;old_r4_diff+=d4.bits;max_canonical=std::max(max_canonical,dc.maxabs);max_current=std::max(max_current,dx.maxabs);
    std::cout<<"CANON_CASE codec="<<code<<" stage="<<stage<<" count="<<cnt<<" R="<<R<<" deployed_reference_R="<<(stage==1?4:2)<<" canonical_diff="<<dc.bits<<" canonical_max_abs="<<dc.maxabs<<" current_diff="<<dx.bits<<" current_max_abs="<<dx.maxabs<<" legacy_R4_vs_R2_diff="<<d4.bits<<" legacy_R4_vs_R2_max_abs="<<d4.maxabs<<" first_canonical_a="<<std::hex<<dc.first_a<<" first_canonical_b="<<dc.first_b<<std::dec<<"\n";
    ++cases;
   }
  }
 }}
 // Old true T1 norot router vs new bounded dedup router with same logits and
 // independently bound token slices. Seeded non-dyadic logits/bias + tie case.
 {
  auto old=pso(@"nc_route2_norot"),newp=pso(@"nc_route2_dedup_xsv8");
  auto rl=alloc(T*512*4),bias=alloc(512*4),idnew=alloc(T*10*4),wnew=alloc(T*10*4),idold=alloc(T*10*4),wold=alloc(T*10*4),zin=alloc(T*768*4),zinh=alloc(T*768*4),g=alloc(80*sizeof(Group)),meta=alloc(16);
  for(unsigned n=1;n<=8;n++)for(unsigned mode=0;mode<2;mode++){
   for(unsigned i=0;i<T*512;i++)((float*)rl.contents)[i]=mode?0.f:float(int(next()%100001u)-50000)*0.0000917f;
   for(unsigned i=0;i<512;i++)((float*)bias.contents)[i]=mode?0.f:float(int(next()%20001u)-10000)*0.0000113f;
   memset(meta.contents,0,meta.length);float scale=3.16f;unsigned fix=0,want_h=0;
   auto cb=[q commandBuffer];auto e=[cb computeCommandEncoder];[e setComputePipelineState:newp];[e setBuffer:rl offset:0 atIndex:0];[e setBuffer:bias offset:0 atIndex:1];[e setBuffer:idnew offset:0 atIndex:2];[e setBuffer:wnew offset:0 atIndex:3];[e setBytes:&scale length:4 atIndex:4];[e setBuffer:zin offset:0 atIndex:5];[e setBuffer:zinh offset:0 atIndex:6];[e setBytes:&fix length:4 atIndex:7];[e setBuffer:g offset:0 atIndex:8];[e setBuffer:meta offset:0 atIndex:9];[e setBytes:&n length:4 atIndex:10];[e setBytes:&want_h length:4 atIndex:11];[e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];fence(cb);
   req(((uint32_t*)meta.contents)[1]==0,"valid router status");
   // Exactly T1 old kernel for each token, separate offsets; no old dedup.
   for(unsigned t=0;t<n;t++){auto c=[q commandBuffer];auto en=[c computeCommandEncoder];[en setComputePipelineState:old];[en setBuffer:rl offset:t*512*4 atIndex:0];[en setBuffer:bias offset:0 atIndex:1];[en setBuffer:idold offset:t*10*4 atIndex:2];[en setBuffer:wold offset:t*10*4 atIndex:3];[en setBytes:&scale length:4 atIndex:4];[en setBytes:&fix length:4 atIndex:5];[en dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];[en endEncoding];fence(c);}
   req(!memcmp(idnew.contents,idold.contents,n*10*4),"new vs old norot idx");req(!memcmp(wnew.contents,wold.contents,n*10*4),"new vs old norot weights exact");++routecases;
  }
 }
 std::cout<<"CANON_SUMMARY cases="<<cases<<" routecases="<<routecases<<" canonical_bitdiff="<<canonical_diff<<" current_bitdiff="<<current_diff<<" legacy_R4_vs_R2_bitdiff="<<old_r4_diff<<" canonical_max_abs="<<max_canonical<<" current_max_abs="<<max_current<<" scope=synthetic_non_dyadic_full_routed_width_deployed_T1_W1_R4_W2_R2_no_model_no_service\n";
 if(canonical_diff||!current_diff){std::cerr<<"FAIL canonical mismatch or fixture insensitive\n";return 1;}
 std::cout<<"PASS canonical grouped arithmetic matches deployed T1 W1 R4/W2 R2; current grouped negative discriminant; no speed claim\n";
 return 0;
}}
