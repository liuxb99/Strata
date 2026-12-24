// Exact whole runtime MSL library; synthetic bounded IQ3 XXS/S expert weights
// and canonical in-repo tables. No model, no service, explicit execution only.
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
   auto p=raw+(r*nb+sb)*B;uint16_t d=0x2800;memcpy(p,&d,2);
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
int main(int argc,char**argv){@autoreleasepool{
 if(argc!=4||strcmp(argv[1],"--run-k0-width-fixture")||strlen(argv[3])!=64)return 2;
 constexpr const char* pin="14b91e0e2c9367b289ad47e430e42436ebc1a26e76b9a2185c8a29af4aa62f0d";
 if(strcmp(argv[3],pin))return 2;
 NSError*err=nil;auto url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]];
 auto attrs=[[NSFileManager defaultManager] attributesOfItemAtPath:url.path error:&err];req(attrs&&[attrs[NSFileType] isEqual:NSFileTypeRegular]&&[attrs[NSFileSize] unsignedLongLongValue]<=1u<<20,"source size/type");
 auto data=[NSData dataWithContentsOfURL:url options:0 error:&err];req(data&&data.length<=1u<<20,"source read");
 unsigned char sha[CC_SHA256_DIGEST_LENGTH];CC_SHA256(data.bytes,CC_LONG(data.length),sha);const char*h="0123456789abcdef";std::string actual;for(auto c:sha){actual.push_back(h[c>>4]);actual.push_back(h[c&15]);}req(actual==pin,"exact source SHA");
 auto source=[[NSString alloc]initWithData:data encoding:NSUTF8StringEncoding];req(source!=nil,"UTF8");
 auto dev=MTLCreateSystemDefaultDevice();req(dev!=nil,"device");
 auto opt=[MTLCompileOptions new];opt.languageVersion=MTLLanguageVersion4_0;opt.fastMathEnabled=NO;opt.preprocessorMacros=@{};
 auto lib=[dev newLibraryWithSource:source options:opt error:&err];if(!lib){std::cerr<<"BLOCKED full runtime compile "<<[[err localizedDescription] UTF8String]<<"\n";return 3;}
 auto q=[dev newCommandQueue];req(q!=nil,"queue");
 auto alloc=[&](size_t n){req(n>0&&n<8u*1024*1024,"individual buffer cap");auto b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];req(b!=nil,"buffer");return b;};
 auto pso=[&](NSString*n){auto f=[lib newFunctionWithName:n];req(f!=nil,"function");auto p=[dev newComputePipelineStateWithFunction:f error:&err];req(p!=nil&&p.threadExecutionWidth==32&&p.maxTotalThreadsPerThreadgroup>=128,"pipeline");return p;};
 auto fence=[](id<MTLCommandBuffer> cb){req(cb!=nil,"CB");[cb commit];[cb waitUntilCompleted];req(cb.status==MTLCommandBufferStatusCompleted&&!cb.error,"fence");};
 constexpr unsigned GUARD=64;
 auto e8=alloc(2048+sizeof(Tables));memset(e8.contents,0,e8.length);Tables t{};
 #define CP(x) memcpy(t.x,iqtab::x,sizeof(t.x))
 CP(iq1s_grid);CP(iq2s_grid);CP(iq2xs_grid);CP(iq2xxs_grid);CP(iq3s_grid);CP(iq3xxs_grid);CP(ksigns_iq2xs);CP(kvalues_iq4nl);CP(kmask_iq2xs);
 #undef CP
 memcpy((uint8_t*)e8.contents+2048,&t,sizeof t);
 auto multi1=pso(@"nc_multi_gemv6_gguf_1");
 unsigned routed_cases=0,shared_cases=0,multi_cases=0,oracle_samples=0;
 for(unsigned code:{36u,37u})for(unsigned stage:{1u,2u}){@autoreleasepool{
  auto fx=pso(code==36?@"nc_moe_fused_dedup_xsv8_iq3xxs":@"nc_moe_fused_dedup_xsv8_iq3s");
  auto old=pso(code==36?@"nc_moe_fused_dedup_iq3xxs":@"nc_moe_fused_dedup_iq3s");
  constexpr unsigned T=8,PAIRS=T*10;
  const unsigned rows=stage==1?4096:768,K=stage==1?768:4096,R=stage==1?4:2;
  const unsigned per_g=rows/(4*R),B=code==36?98:110,bytes=rows*(K/256)*B;
  std::array<id<MTLBuffer>,2>w{alloc(bytes),alloc(bytes)};
  for(unsigned i=0;i<2;i++)iqfill((uint8_t*)w[i].contents,code,rows,K,i+1);
  auto dir=alloc(512*sizeof(ExpertEntry));memset(dir.contents,0,dir.length);auto dd=(ExpertEntry*)dir.contents;
  for(unsigned i=0;i<2;i++){unsigned e=i?11:7;dd[e]={stage==1?w[i].gpuAddress:0ull,stage==2?w[i].gpuAddress:0ull,code,code,0,0};}
  auto groups=alloc(80*sizeof(Group)),meta=alloc(16),x=alloc((stage==1?T:PAIRS)*K*4),out=alloc(2*GUARD+PAIRS*rows*4),ref=alloc(out.length),shdummy=alloc(64);
  auto xp=(float*)x.contents;for(unsigned i=0;i<x.length/4;i++)xp[i]=float(int((i*13+i/K*7)%17)-8)/16.f;
  auto run=[&](id<MTLComputePipelineState> p,const std::vector<Group>&g,id<MTLBuffer> y,unsigned tok,bool upper){
    memset(y.contents,0xA7,y.length);memset(meta.contents,0,meta.length);memcpy(groups.contents,g.data(),g.size()*sizeof(Group));*(uint32_t*)meta.contents=g.size();
    FusedP fp{stage,0,unsigned((upper?tok*10:g.size())*per_g),tok,0,K,40,R};
    auto cb=[q commandBuffer];auto e=[cb computeCommandEncoder];req(e!=nil,"expert encoder");
    [e setComputePipelineState:p];for(auto ww:w)[e useResource:ww usage:MTLResourceUsageRead];
    [e setBuffer:dir offset:0 atIndex:1];[e setBuffer:groups offset:0 atIndex:2];[e setBuffer:meta offset:0 atIndex:3];
    [e setBuffer:x offset:0 atIndex:4];[e setBuffer:x offset:0 atIndex:5];[e setBuffer:y offset:GUARD atIndex:6];[e setBytes:&fp length:sizeof(fp) atIndex:7];
    [e setBuffer:e8 offset:0 atIndex:8];[e setBuffer:shdummy offset:0 atIndex:9];[e setBuffer:shdummy offset:0 atIndex:10];[e setBuffer:shdummy offset:0 atIndex:11];
    [e dispatchThreadgroups:MTLSizeMake(fp.nrouted,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];[e endEncoding];fence(cb);
  };
  const std::array<std::array<unsigned,4>,2> qids={{{73,0,21,49},{12,58,37,64}}};
  for(unsigned count=1;count<=4;count++){
   std::vector<Group> g,one;std::array<bool,PAIRS> selected{};
   for(unsigned i=0;i<2;i++){Group v{i?11u:7u,count,{}};for(unsigned j=0;j<count;j++){unsigned qi=qids[i][j];v.q[j]=qi;one.push_back({v.expert_id,1,{qi,0,0,0}});selected[qi]=true;}g.push_back(v);}
   run(fx,g,out,T,count==4);run(fx,one,ref,T,false);
   req(!memcmp(out.contents,ref.contents,out.length),"typed grouped versus singleton full bytes");
   auto by=(uint8_t*)out.contents;for(unsigned j=0;j<GUARD;j++)req(by[j]==0xA7&&by[GUARD+PAIRS*rows*4+j]==0xA7,"expert front/tail guard");
   auto yy=(float*)(by+GUARD);bool nonzero=false;
   for(unsigned qi=0;qi<PAIRS;qi++)for(unsigned r=0;r<rows;r++){if(!selected[qi])req(u32(by+GUARD+4*(qi*rows+r))==0xA7A7A7A7u,"unselected expert row guard");else{req(std::isfinite(yy[qi*rows+r]),"expert finite");nonzero|=yy[qi*rows+r]!=0;}}
   req(nonzero,"expert nonzero discriminant");
   for(unsigned i=0;i<2;i++)for(unsigned j=0;j<count;j++){unsigned qi=qids[i][j],xi=stage==1?qi/10:qi;const auto b=(const uint8_t*)w[i].contents;
    for(unsigned r0=0;r0<16;r0++){unsigned r=(r0*251+7)%rows;int64_t sum=0;for(unsigned k=0;k<K;k++){int v=int(xp[xi*K+k]*16.f);sum+=int64_t(iqnumer(b+(r*(K/256)+k/256)*B,code,k%256))*v;}
     const double scalar=double(sum)/(code==36?2048.:512.);const float got=yy[qi*rows+r];
     if(stage==2)req(got==float(scalar),"expert IQ3 independent exact dyadic scalar");
     else{float c=16.f*std::tanh(float(scalar)/16.f);float v=std::max(0.f,c);v*=v;req(std::abs(got-v)<=std::max(1.f,std::abs(v))*1e-4f,"expert IQ3 scalar activation tolerance");}
     ++oracle_samples;
    }
   }
   routed_cases++;
  }
  std::vector<Group> g4={{7,4,{0,11,22,33}},{11,4,{3,14,25,36}}};
  run(fx,g4,out,4,false);run(old,g4,ref,4,false);req(!memcmp(out.contents,ref.contents,out.length),"new versus recompiled legacy typed T4");++routed_cases;
  // Shared expert branch uses actual K, small output tile; no routed branch.
  const unsigned SK=stage==1?3072:4096,SR=32;
  auto sw=alloc(SR*(SK/32)*34),sx=alloc(T*SK*4),sy=alloc(2*GUARD+T*SR*4),sref=alloc(sy.length);
  auto wb=(uint8_t*)sw.contents;for(unsigned r=0;r<SR;r++)for(unsigned k=0;k<SK/32;k++){auto b=wb+(r*(SK/32)+k)*34;uint16_t sc=k%2?0x2b33:0x2800;memcpy(b,&sc,2);for(unsigned j=0;j<32;j++){int8_t z=int8_t(int((r*17+k*7+j*3)%31)-15);memcpy(b+2+j,&z,1);}}
  auto sxp=(float*)sx.contents;for(unsigned i=0;i<T*SK;i++)sxp[i]=float(int((i+i/SK*3)%31)-15)*0.12117f;
  auto shared=[&](id<MTLComputePipelineState> p,id<MTLBuffer> y,unsigned n){
   memset(y.contents,0xA7,y.length);FusedP fp{stage,0,0,n,SR,SK,40,R};auto cb=[q commandBuffer];auto e=[cb computeCommandEncoder];req(e!=nil,"shared encoder");[e setComputePipelineState:p];
   [e setBuffer:dir offset:0 atIndex:1];[e setBuffer:groups offset:0 atIndex:2];[e setBuffer:meta offset:0 atIndex:3];[e setBuffer:x offset:0 atIndex:4];[e setBuffer:x offset:0 atIndex:5];[e setBuffer:out offset:0 atIndex:6];[e setBytes:&fp length:sizeof(fp) atIndex:7];[e setBuffer:e8 offset:0 atIndex:8];[e setBuffer:sw offset:0 atIndex:9];[e setBuffer:sx offset:0 atIndex:10];[e setBuffer:y offset:GUARD atIndex:11];
   [e dispatchThreadgroups:MTLSizeMake((SR+7)/8,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];[e endEncoding];fence(cb);
  };
  std::array<uint8_t,SR*4> first{};
  for(unsigned n=1;n<=T;n++){
   auto spec=pso([NSString stringWithFormat:@"nc_moe_fused_dedup_k0_%u%@_%@",n,stage==2?@"_canonical":@"",code==36?@"iq3xxs":@"iq3s"]);
   auto q8=pso([NSString stringWithFormat:@"nc_gemv_q8_0_%u",n]);
   shared(spec,sy,n);memset(sref.contents,0xA7,sref.length);GemvP gp{SR,SK,SK,SR,n,0,40,stage==1?1u:0u};
   auto cb=[q commandBuffer];auto e=[cb computeCommandEncoder];[e setComputePipelineState:q8];[e setBuffer:sw offset:0 atIndex:0];[e setBuffer:sx offset:0 atIndex:1];[e setBuffer:sref offset:GUARD atIndex:2];[e setBytes:&gp length:sizeof gp atIndex:3];[e dispatchThreadgroups:MTLSizeMake((SR+7)/8,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];[e endEncoding];fence(cb);
   req(!memcmp(sy.contents,sref.contents,sy.length),"typed shared vs exact-width Q8 bytes");
   shared(fx,sref,n);req(!memcmp(sy.contents,sref.contents,sy.length),"typed exact width vs fixed NT8 bytes");
   memset(sref.contents,0xA7,sref.length);auto old1=pso(@"nc_gemv_q8_0_1");
   gp.M=1;for(unsigned t=0;t<n;t++){auto cb=[q commandBuffer];auto e=[cb computeCommandEncoder];[e setComputePipelineState:old1];[e setBuffer:sw offset:0 atIndex:0];[e setBuffer:sx offset:t*SK*4 atIndex:1];[e setBuffer:sref offset:GUARD+t*SR*4 atIndex:2];[e setBytes:&gp length:sizeof gp atIndex:3];[e dispatchThreadgroups:MTLSizeMake((SR+7)/8,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];[e endEncoding];fence(cb);}
   req(!memcmp(sy.contents,sref.contents,sy.length),"exact width Q8 vs canonical individual T1 bytes");
auto by=(uint8_t*)sy.contents;for(unsigned j=0;j<GUARD;j++)req(by[j]==0xA7,"shared front guard");for(unsigned j=GUARD+n*SR*4;j<sy.length;j++)req(by[j]==0xA7,"shared inactive/tail guard");
   if(n==1)memcpy(first.data(),by+GUARD,SR*4);else req(!memcmp(first.data(),by+GUARD,SR*4),"shared first row batch invariance");
   if(n>=2&&n<=4){shared(old,sref,n);req(!memcmp(sy.contents,sref.contents,sy.length),"typed shared legacy T2..4 exact");}
   ++shared_cases;
  }
 }}
 // Multi-GEMV six distinct weight regions and two distinct strides; same
 // candidate output compared to recompiled legacy T1 for every active row.
 {
  constexpr unsigned T=8,LD0=768,LD1=1024,S=64,NJ=6;
  unsigned rs[NJ]={16,17,32,9,24,31},ks[NJ]={256,512,768,256,512,768},offset[NJ]{};
  unsigned bytes=0,tiles=0;MultiP6 pp{};pp.njobs=NJ;pp.ldx0=LD0;pp.ldx1=LD1;
  for(unsigned j=0;j<NJ;j++){offset[j]=(bytes+63)&~63u;bytes=offset[j]+rs[j]*(ks[j]/32)*34;pp.jobs[j]={offset[j],0,rs[j],ks[j],40,j%2,j*T*S,S,tiles,0,0,0};tiles+=(rs[j]+7)/8;}
  auto w=alloc(bytes),x0=alloc(T*LD0*4),x1=alloc(T*LD1*4),y=alloc(2*GUARD+NJ*T*S*4),ref=alloc(y.length);auto b=(uint8_t*)w.contents;memset(b,0,w.length);
  for(unsigned j=0;j<NJ;j++)for(unsigned r=0;r<rs[j];r++)for(unsigned k=0;k<ks[j]/32;k++){auto a=b+offset[j]+(r*(ks[j]/32)+k)*34;uint16_t sc=0x2800;memcpy(a,&sc,2);for(unsigned z=0;z<32;z++){int8_t v=int8_t(int((j*13+r*17+k*7+z*3)%31)-15);memcpy(a+2+z,&v,1);}}
  for(unsigned i=0;i<T*LD0;i++)((float*)x0.contents)[i]=float(int((i+i/LD0*5)%17)-8)/16.f;
  for(unsigned i=0;i<T*LD1;i++)((float*)x1.contents)[i]=float(int((i*3+i/LD1*7)%19)-9)/16.f;
  auto run=[&](id<MTLComputePipelineState> p,id<MTLBuffer> out,MultiP6 args,unsigned xo,unsigned xi){
   auto cb=[q commandBuffer];auto e=[cb computeCommandEncoder];req(e!=nil,"multi encoder");[e setComputePipelineState:p];[e setBuffer:w offset:0 atIndex:0];[e setBuffer:x0 offset:xo atIndex:1];[e setBuffer:x1 offset:xi atIndex:2];[e setBuffer:out offset:GUARD atIndex:3];[e setBytes:&args length:sizeof args atIndex:4];[e setBuffer:e8 offset:0 atIndex:5];[e dispatchThreadgroups:MTLSizeMake(tiles,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];[e endEncoding];fence(cb);
  };
  for(unsigned n=1;n<=T;n++){
   memset(y.contents,0xA7,y.length);memset(ref.contents,0xA7,ref.length);pp.M=n;auto multi=pso(n==8?@"nc_multi_gemv6_gguf_xsv8":[NSString stringWithFormat:@"nc_multi_gemv6_gguf_k0_%u",n]);run(multi,y,pp,0,0);
   for(unsigned t=0;t<n;t++){auto a=pp;a.M=1;for(unsigned j=0;j<NJ;j++)a.jobs[j].y_off+=t*S;run(multi1,ref,a,t*LD0*4,t*LD1*4);}
   req(!memcmp(y.contents,ref.contents,y.length),"multi XSV8 versus per-row legacy exact bytes");auto by=(uint8_t*)y.contents;
   for(unsigned i=0;i<GUARD;i++)req(by[i]==0xA7&&by[GUARD+NJ*T*S*4+i]==0xA7,"multi guard");
   for(unsigned j=0;j<NJ;j++)for(unsigned t=0;t<T;t++)for(unsigned r=0;r<S;r++){
    const unsigned i=j*T*S+t*S+r;const uint32_t got=u32(by+GUARD+i*4);
    if(t>=n||r>=rs[j])req(got==0xA7A7A7A7u,"multi inactive stride guard");
    else{int64_t sum=0;const auto x=(float*)((j%2)?x1.contents:x0.contents)+(t*((j%2)?LD1:LD0));
     for(unsigned k=0;k<ks[j];k++){int qv=int((j*13+r*17+(k/32)*7+(k%32)*3)%31)-15;sum+=int64_t(qv)*int(x[k]*16.f);}
     float v=float(sum)/512.f;uint32_t bits;memcpy(&bits,&v,4);req(got==bits,"multi Q8 independent dyadic oracle");}
   }++multi_cases;
  }
 }

 {
  constexpr unsigned T=8,R=17,K=768,LD=784,LDO=24;
  auto w=alloc(R*(K/32)*34),x=alloc(T*LD*4),y=alloc(2*GUARD+T*LDO*4),ref=alloc(y.length);
  auto b=(uint8_t*)w.contents;for(unsigned r=0;r<R;r++)for(unsigned k=0;k<K/32;k++){auto a=b+(r*(K/32)+k)*34;uint16_t s=k%2?0x2b33:0x2800;memcpy(a,&s,2);for(unsigned i=0;i<32;i++)a[2+i]=uint8_t(int8_t(int((r*17+k*7+i*3)%31)-15));}
  for(unsigned t=0;t<T;t++)for(unsigned i=0;i<LD;i++)((float*)x.contents)[t*LD+i]=float(int((t*5+i*11)%31)-15)*0.121173f;
  auto run=[&](id<MTLComputePipelineState> p,id<MTLBuffer> out,unsigned m,unsigned offset){
   GemvP gp{R,K,LD,LDO,m,0,40,0};auto cb=[q commandBuffer];auto e=[cb computeCommandEncoder];[e setComputePipelineState:p];[e setBuffer:w offset:0 atIndex:0];[e setBuffer:x offset:offset*LD*4 atIndex:1];[e setBuffer:out offset:GUARD+offset*LDO*4 atIndex:2];[e setBytes:&gp length:sizeof gp atIndex:3];[e setBuffer:e8 offset:0 atIndex:4];
   [e dispatchThreadgroups:MTLSizeMake((R+7)/8,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];[e endEncoding];fence(cb);
  };
  auto one=pso(@"nc_gemv_gguf_1");
  for(unsigned n=1;n<=T;n++){
   auto spec=pso(n==8?@"nc_gemv_gguf_xsv8":[NSString stringWithFormat:@"nc_gemv_gguf_k0_%u",n]);
   memset(y.contents,0xA7,y.length);memset(ref.contents,0xA7,ref.length);run(spec,y,n,0);
   for(unsigned t=0;t<n;t++)run(one,ref,1,t);
   req(!memcmp(y.contents,ref.contents,y.length),"generic exact-width odd-row canonical bytes");
   auto z=(uint8_t*)y.contents;for(unsigned t=0;t<T;t++)for(unsigned r=0;r<LDO;r++)if(r>=R||t>=n)req(u32(z+GUARD+4*(t*LDO+r))==0xA7A7A7A7u,"generic inactive stride guard");
  }
 }
 std::cout<<"PASS K0 exact-width runtime diagnostic generic_cases=8 routed="<<routed_cases<<" shared="<<shared_cases<<" multi="<<multi_cases<<" scalar_samples="<<oracle_samples<<" batch_exact=1 guards=1 offline_equivalence=NOT_VERIFIED model=0 service=0\n";
 return 0;
}}
