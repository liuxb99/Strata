// Native diagnostic only. No model/serve. Real Q4 part and whole-source merge.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include "nc_dsa_q4_host.hpp"
#include "nc_dsa_q4_msl.hpp"
#include <cstdio>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
using namespace strata::nemochonk::metal_dsa_q4;
static void req(bool v,const char* msg){if(!v){fprintf(stderr,"FAIL %s\n",msg);exit(1);}}
int main(int argc,char**argv){@autoreleasepool{
 constexpr char pin[]="14b91e0e2c9367b289ad47e430e42436ebc1a26e76b9a2185c8a29af4aa62f0d";
 if(argc!=4||strcmp(argv[1],"--run-k0-dsa-fixture")||strcmp(argv[3],pin))return 2;
 auto data=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:argv[2]]];req(data&&data.length>0&&data.length<1u<<20,"source");
 unsigned char hash[32];CC_SHA256(data.bytes,CC_LONG(data.length),hash);std::string hex;const char*h="0123456789abcdef";for(auto c:hash){hex+=h[c>>4];hex+=h[c&15];}req(hex==pin,"source pin");
 auto dev=MTLCreateSystemDefaultDevice();req(dev!=nil,"device");NSError* err=nil;
 auto opt=[MTLCompileOptions new];opt.fastMathEnabled=NO;opt.languageVersion=MTLLanguageVersion4_0;opt.preprocessorMacros=@{};
 auto lib=[dev newLibraryWithSource:[[NSString alloc]initWithData:data encoding:NSUTF8StringEncoding] options:opt error:&err];
 req(lib!=nil,"whole MSL compile");auto qopt=[MTLCompileOptions new];qopt.fastMathEnabled=NO;
 auto qlib=[dev newLibraryWithSource:[NSString stringWithUTF8String:nc_dsa_q4_msl] options:qopt error:&err];req(qlib!=nil,"embedded production Q4 compile");
 auto pso=[&](id<MTLLibrary> ll,NSString*n){auto f=[ll newFunctionWithName:n];req(f!=nil,"function");auto p=[dev newComputePipelineStateWithFunction:f error:&err];req(p&&p.threadExecutionWidth==32&&p.maxTotalThreadsPerThreadgroup>=512,"pipeline");return p;};
 auto part=pso(qlib,@"nc_q4_dsa_attn_part"),merge=pso(lib,@"nc_dsa_attn_merge");auto queue=[dev newCommandQueue];
 constexpr unsigned T=8,D=256,H=16,R=2060,G=256,WIDTH=H*D;
 auto buf=[&](size_t n){req(n>0&&n<8u*1024*1024,"buffer bound");auto b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];req(b!=nil,"buffer");return b;};
 auto kc=buf(R*row_bytes),vc=buf(R*row_bytes),qb=buf(T*WIDTH*4),sel=buf(T*2048*4),pa=buf(2*G+T*32*H*D*4),ml=buf(2*G+T*32*H*2*4);
 auto out=buf(2*G+T*WIDTH*4),outh=buf(out.length),ref=buf(out.length),refh=buf(out.length);
 float k[D],v[D];for(unsigned r=0;r<R;r++){
  for(unsigned i=0;i<D;i++){k[i]=float(int((r*11+i*7+r/17)%31)-15)*0.061719f;v[i]=float(int((r*13+i*3+r/23)%29)-14)*0.06471f;}
  req(encode_row(k,(uint8_t*)kc.contents,R,r)&&encode_row(v,(uint8_t*)vc.contents,R,r),"Q4 encode");
 }
 for(unsigned i=0;i<T*WIDTH;i++)((float*)qb.contents)[i]=float(int((i*17+i/WIDTH*5)%31)-15)*0.03271f;
 auto fence=[&](id<MTLCommandBuffer> cb){[cb commit];[cb waitUntilCompleted];req(cb.status==MTLCommandBufferStatusCompleted,"command fence");};
 auto fill=[&](id<MTLBuffer> b){memset(b.contents,0xA7,b.length);};
 auto guard=[&](id<MTLBuffer>b,size_t payload){auto x=(uint8_t*)b.contents;for(unsigned i=0;i<G;i++)req(x[i]==0xA7,"front guard");for(size_t i=G+payload;i<b.length;i++)req(x[i]==0xA7,"tail guard");};
 auto run=[&](unsigned n,unsigned m,unsigned split,unsigned qrow,id<MTLBuffer>y,id<MTLBuffer>yh){
  req(n>=1&&n+m-1<=R&&m<=T&&qrow+m<=T,"causality");
  fill(pa);fill(ml);
  unsigned pos=n-1,want_h=1;
  auto cb=[queue commandBuffer];auto e=[cb computeCommandEncoder];[e setComputePipelineState:part];
  [e setBuffer:qb offset:qrow*WIDTH*4 atIndex:0];[e setBuffer:kc offset:0 atIndex:1];[e setBuffer:vc offset:0 atIndex:2];[e setBuffer:sel offset:qrow*2048*4 atIndex:3];[e setBuffer:pa offset:G atIndex:4];[e setBuffer:ml offset:G atIndex:5];[e setBytes:&pos length:4 atIndex:6];[e setBytes:&split length:4 atIndex:7];[e dispatchThreadgroups:MTLSizeMake(m,split,1) threadsPerThreadgroup:MTLSizeMake(512,1,1)];[e endEncoding];
  e=[cb computeCommandEncoder];[e setComputePipelineState:merge];[e setBuffer:pa offset:G atIndex:0];[e setBuffer:ml offset:G atIndex:1];[e setBuffer:y offset:G+qrow*WIDTH*4 atIndex:2];[e setBuffer:yh offset:G+qrow*WIDTH*4 atIndex:3];[e setBytes:&split length:4 atIndex:4];[e setBytes:&want_h length:4 atIndex:5];[e dispatchThreadgroups:MTLSizeMake(m,1,1) threadsPerThreadgroup:MTLSizeMake(512,1,1)];[e endEncoding];fence(cb);
  guard(pa,size_t(m)*split*H*D*4);guard(ml,size_t(m)*split*H*2*4);
 };
 uint64_t negative=0;unsigned cases=0;
 for(unsigned n:{9u,16u,2047u,2048u,2049u})for(unsigned m:{1u,2u,4u,8u}){
  for(unsigned t=0;t<T;t++)for(unsigned i=0;i<2048;i++)((int*)sel.contents)[t*2048+i]=int(n+t-1)-int(i); // only read when n+t>2048, then nonnegative
  fill(out);fill(outh);fill(ref);fill(refh);run(n,m,32,0,out,outh);
  for(unsigned t=0;t<m;t++)run(n+t,1,32,t,ref,refh);
  guard(out,m*WIDTH*4);guard(outh,m*WIDTH*4);guard(ref,m*WIDTH*4);guard(refh,m*WIDTH*4);
  req(!memcmp(out.contents,ref.contents,out.length)&&!memcmp(outh.contents,refh.contents,outh.length),"canonical split32 batch vs sequential exact bytes");
  for(unsigned i=0;i<m*WIDTH;i++)req(std::isfinite(((float*)((uint8_t*)out.contents+G))[i]),"finite ATT");
  fill(out);fill(outh);run(n,m,16,0,out,outh);
  unsigned diff=0;double maxabs=0;auto a=(float*)((uint8_t*)out.contents+G),b=(float*)((uint8_t*)ref.contents+G);
  for(unsigned i=0;i<m*WIDTH;i++){req(std::isfinite(a[i]),"finite split16");diff+=memcmp(a+i,b+i,4)!=0;maxabs=std::max(maxabs,std::abs(double(a[i])-b[i]));}
  negative+=diff;printf("K0_DSA n=%u m=%u split32_bitdiff=0 split16_bitdiff=%u split16_maxabs=%.9g\n",n,m,diff,maxabs);++cases;
 }
 req(negative>0,"insensitive split16 negative");printf("PASS K0_DSA cases=%u negative_bits=%llu split32_batch_exact=1 guards=1 actual_context=9..2056 synthetic=1 model=0 service=0 long_context=NOT_VERIFIED\n",cases,(unsigned long long)negative);return 0;
}}
