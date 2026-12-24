// R81 K0+F1 exact-width selected real GDP microbench. SOURCE-ONLY pending independent review.
// Derived from vetted E1 real-matrix source, no engine/service/full-model execution.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <CommonCrypto/CommonDigest.h>
#include "nc_gguf.hpp"
#include <array>
#include <vector>
#include <map>
#include <string>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <algorithm>
#include <sys/stat.h>
using namespace strata::nemochonk;
namespace iqtab {
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
}
namespace {
constexpr uint32_t K=3072,Krow=3264,Mmax=8;constexpr uint64_t maxWeight=64ull<<20;
constexpr uint32_t CodeQ8=40;
struct GemvP{uint32_t rows,K,ldx,ldy,M,acc,code,pad;};
struct Job{uint32_t w_lo,w_hi,rows,K,code,xsel,y_off,ldy,tile0,pad0,pad1,pad2;};
struct MultiP6{uint32_t njobs,M,ldx0,ldx1;Job jobs[6];};
struct FusedP{uint32_t stage,moe_slot,nrouted,T,sh_rows,sh_K,sh_code,R;};
static_assert(sizeof(GemvP)==32&&sizeof(Job)==48&&sizeof(MultiP6)==304&&sizeof(FusedP)==32);
struct HostDeviceIqTables {
 uint64_t iq1s_grid[2048],iq2s_grid[1024],iq2xs_grid[512],iq2xxs_grid[256];
 uint32_t iq3s_grid[512],iq3xxs_grid[256];
 uint8_t ksigns_iq2xs[128];int8_t kvalues_iq4nl[16];uint8_t kmask_iq2xs[8],pad[8];
};static_assert(sizeof(HostDeviceIqTables)==33952);
struct Part{const char* name;uint32_t rows,permD;uint64_t bytes;};
constexpr Part gdp[]={{"blk.0.attn_q.weight",3072,0,10027008},{"blk.0.attn_k.weight",9216,128,30081024},
 {"blk.0.attn_v.weight",4608,64,15040512},{"blk.0.attn_gate.weight",1536,0,5013504},
 {"blk.0.ssm_alpha.weight",24,0,78336},{"blk.0.ssm_beta.weight",72,1,235008}};
struct Case{const char* name;const Part* p;unsigned num;uint32_t rows;unsigned type;};
constexpr Case c={"gdp_layer0_split",gdp,6,18528,0};
constexpr const char* weightPins[]={
 "0f955fb47c46b518bab9af85f47e4c096d24ca999751742726abbdd6a79fa55a",
 "ea436150c57e74ac323fad57f387874c1e49db8080f271538689478207780853",
 "08575af7da318a03f1e09bea2510f36a6d2740661925836593e40767d55382e6",
 "8352353c1e2f538e1b561c67a4b33f536ec172faa0cc244a6c360144a0f162de",
 "72d3e35a0e59326b64830142e9931e617d3be9a6fa5788d2f94d75ab0081e3e4",
 "847096cbe31958107a8ad3e0f96258a9ad8732974ce77165371fc1934594eb70"
};
constexpr const char* historicalRows[8][8]={
 {"785b4bb31a2ade140a4c625447631a9adf9f266c8463de4b7c9226eb2737fa6f"},
 {"785b4bb31a2ade140a4c625447631a9adf9f266c8463de4b7c9226eb2737fa6f","0bf3490758cb0a65d2f216fc29aedcbeea040e7c02917b16e68c9b9121307694"},
 {"785b4bb31a2ade140a4c625447631a9adf9f266c8463de4b7c9226eb2737fa6f","0bf3490758cb0a65d2f216fc29aedcbeea040e7c02917b16e68c9b9121307694","cd92184545d139356c2f1ae3d667e1fb334e70ea2636f4c7275313e58161bbf6"},
 {"785b4bb31a2ade140a4c625447631a9adf9f266c8463de4b7c9226eb2737fa6f","0bf3490758cb0a65d2f216fc29aedcbeea040e7c02917b16e68c9b9121307694","cd92184545d139356c2f1ae3d667e1fb334e70ea2636f4c7275313e58161bbf6","9aef983ca8f8b3aef15ba7579664d592fb26ed063e4c1b4d7af3fc20ad4e1ac4"},
 {"785b4bb31a2ade140a4c625447631a9adf9f266c8463de4b7c9226eb2737fa6f","0bf3490758cb0a65d2f216fc29aedcbeea040e7c02917b16e68c9b9121307694","cd92184545d139356c2f1ae3d667e1fb334e70ea2636f4c7275313e58161bbf6","9aef983ca8f8b3aef15ba7579664d592fb26ed063e4c1b4d7af3fc20ad4e1ac4","e9ac22be3a0dd938709c98f7a5801b6a104f37ba2fb320d2bdb0a95158739ba8"},
 {"785b4bb31a2ade140a4c625447631a9adf9f266c8463de4b7c9226eb2737fa6f","0bf3490758cb0a65d2f216fc29aedcbeea040e7c02917b16e68c9b9121307694","cd92184545d139356c2f1ae3d667e1fb334e70ea2636f4c7275313e58161bbf6","9aef983ca8f8b3aef15ba7579664d592fb26ed063e4c1b4d7af3fc20ad4e1ac4","e9ac22be3a0dd938709c98f7a5801b6a104f37ba2fb320d2bdb0a95158739ba8","e43e01e8512f52d0899e270199f018c39ca16c8d954548a0cd314c9df5d05d36"},
 {"785b4bb31a2ade140a4c625447631a9adf9f266c8463de4b7c9226eb2737fa6f","0bf3490758cb0a65d2f216fc29aedcbeea040e7c02917b16e68c9b9121307694","cd92184545d139356c2f1ae3d667e1fb334e70ea2636f4c7275313e58161bbf6","9aef983ca8f8b3aef15ba7579664d592fb26ed063e4c1b4d7af3fc20ad4e1ac4","e9ac22be3a0dd938709c98f7a5801b6a104f37ba2fb320d2bdb0a95158739ba8","e43e01e8512f52d0899e270199f018c39ca16c8d954548a0cd314c9df5d05d36","ba5385d52b5d88f610ac5dea4fef0cc2d7763d7611a79eae011a525d727a0d6e"},
 {"785b4bb31a2ade140a4c625447631a9adf9f266c8463de4b7c9226eb2737fa6f","0bf3490758cb0a65d2f216fc29aedcbeea040e7c02917b16e68c9b9121307694","cd92184545d139356c2f1ae3d667e1fb334e70ea2636f4c7275313e58161bbf6","9aef983ca8f8b3aef15ba7579664d592fb26ed063e4c1b4d7af3fc20ad4e1ac4","e9ac22be3a0dd938709c98f7a5801b6a104f37ba2fb320d2bdb0a95158739ba8","e43e01e8512f52d0899e270199f018c39ca16c8d954548a0cd314c9df5d05d36","ba5385d52b5d88f610ac5dea4fef0cc2d7763d7611a79eae011a525d727a0d6e","f57ce32e80fa0b85c208cdb4b6977e92bc371992a3797939176b1b885af92807"},
};
void require(bool x,const char* msg){if(!x)throw std::runtime_error(msg);}
std::string sha(const void* p,size_t size){require(size<=UINT32_MAX,"hash bound");unsigned char d[32];CC_SHA256(p,CC_LONG(size),d);const char* hx="0123456789abcdef";std::string r;for(auto b:d){r+=hx[b>>4];r+=hx[b&15];}return r;}
std::vector<uint8_t> fileBound(const std::string& path,size_t cap){std::ifstream f(path,std::ios::binary|std::ios::ate);auto n=f.tellg();require(n>0&&uint64_t(n)<=cap,"library size");std::vector<uint8_t>b(size_t(n),0);f.seekg(0);require(bool(f.read((char*)b.data(),n)),"source read");return b;}
void validate(NcGgufDir& dir){
 require(dir.shard_paths().size()==1&&dir.tensors().size()==1048,"wrong GGUF directory");auto a=dir.get_meta("general.architecture");require(a&&a->str=="nemochonk","architecture");
 for(unsigned i=0;i<c.num;i++){auto& p=c.p[i];auto t=dir.find(p.name);require(t&&t->shard_idx==0&&t->dims==std::vector<int64_t>{K,p.rows,1,1}&&t->gguf_type==8&&t->nbytes==p.bytes&&p.bytes==uint64_t(p.rows)*Krow&&p.rows%2==0,"matrix schema");
  require(!p.permD||p.rows==72*p.permD,"permutation shape");}

}
id<MTLBuffer> buffer(id<MTLDevice>d,size_t n){require(n>0&&n<=maxWeight&&n<=[d maxBufferLength],"buffer bound");id<MTLBuffer>b=[d newBufferWithLength:n options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];require(b&&[b contents]&&[b length]>=n,"buffer allocation");return b;}
id<MTLBuffer> e8f(id<MTLDevice>d){auto b=buffer(d,2048+sizeof(HostDeviceIqTables));memset([b contents],0,[b length]);HostDeviceIqTables h{};
#define CPY(v) memcpy(h.v,iqtab::v,sizeof(h.v))
 CPY(iq1s_grid);CPY(iq2s_grid);CPY(iq2xs_grid);CPY(iq2xxs_grid);CPY(iq3s_grid);CPY(iq3xxs_grid);CPY(ksigns_iq2xs);CPY(kvalues_iq4nl);CPY(kmask_iq2xs);
#undef CPY
 memcpy((uint8_t*)[b contents]+2048,&h,sizeof(h));return b;
}
struct Packed{__strong id<MTLBuffer> w=nil;std::array<uint64_t,6> offsets{};uint64_t logical=0;};
Packed loadCase(id<MTLDevice>d,NcGgufDir& dir,const Case& c){Packed p{};uint64_t total=0;
 for(unsigned j=0;j<c.num;j++){total=(total+63)&~63ull;p.offsets[j]=total;total+=c.p[j].bytes;p.logical+=c.p[j].bytes;}require(total<=maxWeight,"weight cap");
 p.w=buffer(d,size_t(total));auto base=(uint8_t*)[p.w contents];std::string err;
 for(unsigned j=0;j<c.num;j++){const auto& a=c.p[j];auto dst=base+p.offsets[j];
  if(!a.permD)require(dir.read_tensor(a.name,dst,size_t(a.bytes),err),"selected read");
  else for(unsigned h=0;h<24;h++)for(unsigned hh=0;hh<3;hh++){
   size_t drow=(h*3+hh)*a.permD,srow=(hh*24+h)*a.permD,bytes=a.permD*Krow;
   require(dir.read_slice(a.name,srow*Krow,dst+drow*Krow,bytes,err),"permuted selected read");
  }
  auto digest=sha(dst,a.bytes);require(digest==weightPins[j],"historical actual selected weight SHA mismatch");
  std::cout<<"F1_WEIGHT name="<<a.name<<" bytes="<<a.bytes<<" permD="<<a.permD<<" sha256="<<digest<<"\n";
 }return p;
}
struct Context{
 __strong id<MTLDevice> d;__strong id<MTLCommandQueue> q;__strong id<MTLLibrary> lib;__strong id<MTLBuffer> tables,dummy;
 std::map<std::string,id<MTLComputePipelineState>> pso;
 id<MTLComputePipelineState> get(const std::string& n){auto it=pso.find(n);if(it!=pso.end())return it->second;NSError* err=nil;auto fn=[lib newFunctionWithName:[NSString stringWithUTF8String:n.c_str()]];require(fn,"missing exact production kernel");auto p=[d newComputePipelineStateWithFunction:fn error:&err];require(p&&[p threadExecutionWidth]==32&&[p maxTotalThreadsPerThreadgroup]>=128,"PSO/thread gate");pso.emplace(n,p);return p;}
};
void set(id<MTLComputeCommandEncoder>e,id<MTLBuffer>b,size_t off,NSUInteger i){require(b&&off<[b length],"binding bounds");[e setBuffer:b offset:off atIndex:i];}
void enc(Context& z,id<MTLComputeCommandEncoder> e,const Case& c,const Packed& w,id<MTLBuffer>x,id<MTLBuffer>y,uint32_t M,bool on){
 require(M>=1&&M<=8&&[x length]>=Mmax*K*4&&[y length]>=(size_t(Mmax)*c.rows+16)*4,"io shape bounds");
 MultiP6 p{6,M,K,K,{}};uint32_t tiles=0,rowoff=0;
 for(unsigned j=0;j<6;j++){const auto&a=c.p[j];p.jobs[j]={uint32_t(w.offsets[j]),uint32_t(w.offsets[j]>>32),a.rows,K,CodeQ8,0,rowoff,c.rows,tiles,0,0,0};tiles+=(a.rows+7)/8;rowoff+=a.rows;}
 require(rowoff==c.rows&&tiles==2316,"GDP row partition");
  const auto width=std::to_string(M);
 const auto symbol=on?"nc_multi_gemv6_q8_k0_"+width:M==8?"nc_multi_gemv6_gguf_xsv8":"nc_multi_gemv6_gguf_k0_"+width;
 [e setComputePipelineState:z.get(symbol)];
 set(e,w.w,0,0);set(e,x,0,1);set(e,x,0,2);set(e,y,0,3);[e setBytes:&p length:sizeof(p) atIndex:4];set(e,z.tables,0,5);
 [e dispatchThreadgroups:MTLSizeMake(tiles,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}
double oracleRow(const Case& c,const Packed& w,uint32_t row,const float* x){
 uint32_t off=0;unsigned p=0;for(;p<c.num&&row>=off+c.p[p].rows;p++)off+=c.p[p].rows;
 require(p<c.num,"oracle row bounds");const auto* q=(const uint8_t*)[w.w contents]+w.offsets[p]+size_t(row-off)*Krow;
 double acc=0;for(unsigned i=0;i<K/32;i++){uint16_t h=0;memcpy(&h,q+34*i,2);double scale=nc_dq::fp16_to_f32(h);require(std::isfinite(scale),"Q8 nonfinite scale");for(unsigned j=0;j<32;j++){int8_t v;memcpy(&v,q+34*i+2+j,1);acc+=scale*double(v)*double(x[i*32+j]);}}
 require(std::isfinite(acc),"FP64 oracle accumulation nonfinite");return acc;
}
void runCase(Context& z,NcGgufDir& dir,const Case& c){
 @autoreleasepool {
 const auto deviceBefore=[z.d currentAllocatedSize];const auto w=loadCase(z.d,dir,c);auto x=buffer(z.d,Mmax*K*4);auto y=buffer(z.d,(size_t(Mmax)*c.rows+16)*4);
 const auto in=(float*)[x contents];for(unsigned r=0;r<Mmax;r++)for(unsigned i=0;i<K;i++)in[size_t(r)*K+i]=float(int((i*17+r*29)%251)-125)/128.0f;
 require(sha(in,[x length])=="0508b5804091f7c24bd9f716e414e964aeef2ccda158bdbfd9280009462987ab","E1 input identity");
 require(w.logical==60475392&&[w.w length]==60475392,"selected GDP bytes");
 const auto deviceAfter=[z.d currentAllocatedSize];require(deviceAfter>=deviceBefore&&deviceAfter-deviceBefore<=96ull*1024*1024,"selected buffer allocation cap");
 std::cout<<"F1_SCOPE case="<<c.name<<" weight_bytes="<<w.logical<<" actual_weight_buffer="<<[w.w length]<<" x_bytes="<<[x length]<<" y_bytes="<<[y length]<<" device_before="<<deviceBefore<<" device_after_buffers="<<[z.d currentAllocatedSize]<<" input_sha256="<<sha(in,[x length])<<"\n";
 constexpr unsigned warm=2,iters=16;
 std::array<std::vector<float>,8> exact;
 for(unsigned rep=0;rep<warm+iters;rep++)for(unsigned cell=0;cell<16;cell++){
  unsigned ix=(cell+rep)%16;bool on=ix%2;uint32_t M=ix/2+1;size_t N=size_t(M)*c.rows;
  uint32_t* bits=(uint32_t*)[y contents];std::fill(bits,bits+[y length]/4,0x7fc00000u);
  const auto host0=std::chrono::steady_clock::now();auto cb=[z.q commandBuffer];require(cb,"CB");auto e=[cb computeCommandEncoder];require(e,"encoder");enc(z,e,c,w,x,y,M,on);[e endEncoding];
  const auto commit0=std::chrono::steady_clock::now();[cb commit];[cb waitUntilCompleted];
  const auto end=std::chrono::steady_clock::now();
  // commit_ms includes submission + waitUntilCompleted; not commit-return latency.
  const double host_ms=std::chrono::duration<double,std::milli>(end-host0).count(),encode_ms=std::chrono::duration<double,std::milli>(commit0-host0).count(),commit_ms=std::chrono::duration<double,std::milli>(end-commit0).count();
  double lo=[cb GPUStartTime],hi=[cb GPUEndTime];require([cb status]==MTLCommandBufferStatusCompleted&&![cb error]&&std::isfinite(lo)&&std::isfinite(hi)&&lo>0&&hi>lo,"unknown/error GPU fence");
  const float* out=(float*)[y contents];require(std::all_of(out,out+N,[](float x0){return std::isfinite(x0);}),"nonfinite output");
  require(std::all_of(bits+N,bits+[y length]/4,[](uint32_t u){return u==0x7fc00000u;}),"inactive tail changed");
  // Exact full output equality across both arms, same M, all repetitions;
  // use historical actual E1 generic ON hashes on each first/last timed CB.
  auto& old=exact[M-1];if(old.empty())old.assign(out,out+N);
  else require(old.size()==N&&!memcmp(old.data(),out,N*4),"same-M generic/dedicated output mismatch");
  if(rep<warm)continue;
  const double gpu_ms=(hi-lo)*1000;
  std::cout<<"F1_SAMPLE M="<<M<<" on="<<on<<" rep="<<rep-warm<<" status=4 gpu_start="<<std::setprecision(17)<<lo<<" gpu_end="<<hi<<" gpu_ms="<<gpu_ms<<" host_ms="<<host_ms<<" encode_ms="<<encode_ms<<" commit_ms="<<commit_ms<<" logical_bytes="<<w.logical<<" logical_GBps="<<(double(w.logical)/1e6/gpu_ms)<<" exact=1\n";
  if(rep==warm||rep==warm+iters-1){
   double maxAbs=0,delta2=0,ref2=0,maxRefAbs=0,maxOutputAbs=0;unsigned samples=0;
   for(unsigned r=0;r<M;r++)for(unsigned j=0;j<32;j++){unsigned row=unsigned(uint64_t(j)*(c.rows-1)/31);double ref=oracleRow(c,w,row,in+size_t(r)*K),v=out[size_t(r)*c.rows+row];double diff=std::abs(ref-v);maxAbs=std::max(maxAbs,diff);delta2+=(v-ref)*(v-ref);ref2+=ref*ref;maxRefAbs=std::max(maxRefAbs,std::abs(ref));maxOutputAbs=std::max(maxOutputAbs,std::abs(v));++samples;}
   std::cout<<"F1_CPU_ORACLE M="<<M<<" on="<<on<<" rep="<<rep-warm<<" sample_count="<<samples<<" max_abs="<<maxAbs<<" relative_l2="<<(ref2>0?std::sqrt(delta2/ref2):std::sqrt(delta2))<<" max_ref_abs="<<maxRefAbs<<" max_output_abs="<<maxOutputAbs<<" oracle_scope=sampled_rows_only\n";
   for(unsigned r=0;r<M;r++){
      auto h=sha(out+size_t(r)*c.rows,c.rows*4);require(h==historicalRows[M-1][r],"historical generic XSV8 row SHA changed");
      std::cout<<"F1_ROW M="<<M<<" on="<<on<<" rep="<<rep-warm<<" row="<<r<<" logits_sha256="<<h<<" historical_exact=1\n";
   }
  }
 }
 for(unsigned j=0;j<c.num;j++)require(sha((const uint8_t*)w.w.contents+w.offsets[j],c.p[j].bytes)==weightPins[j],"weight bytes changed");
 std::cout<<"F1_COMPLETE selected_GDP_only=1 full_model=NOT_RUN routed_experts=NOT_RUN exact_same_M=1 weight_unchanged=1 logical_bandwidth_only=1\n";
 }
}
int bench(const char* model,const char* libpath){
 struct stat st{};require(!stat(model,&st)&&S_ISREG(st.st_mode)&&st.st_size==40598237632LL,"model size");
 NcGgufDir dir;std::string err;require(dir.open(model,err),"GGUF directory read");validate(dir);
 auto bytes=fileBound(libpath,1<<20);
 require(sha(bytes.data(),bytes.size())=="ff1663fb5a861134fd4235944c3b8cb0b4b0b5b35dcd7f6a517fd6f5b33290e8","library exact SHA");
 @autoreleasepool{Context z{};z.d=MTLCreateSystemDefaultDevice();require(z.d,"GPU");z.q=[z.d newCommandQueue];require(z.q,"queue");NSError* e=nil;
 auto opts=[MTLCompileOptions new];opts.languageVersion=MTLLanguageVersion4_0;opts.fastMathEnabled=NO;opts.preprocessorMacros=@{};NSString* src=[[NSString alloc] initWithBytes:bytes.data() length:bytes.size() encoding:NSUTF8StringEncoding];require(src,"source encoding");z.lib=[z.d newLibraryWithSource:src options:opts error:&e];require(z.lib,"library load");require([[z.lib functionNames]count]==243,"runtime symbol count");
 z.tables=e8f(z.d);
 for(unsigned m=1;m<=8;m++){
  z.get(m==8?"nc_multi_gemv6_gguf_xsv8":"nc_multi_gemv6_gguf_k0_"+std::to_string(m));
  z.get("nc_multi_gemv6_q8_k0_"+std::to_string(m));
 }
 std::cout<<"F1_META library_sha256="<<sha(bytes.data(),bytes.size())<<" symbols="<<[[z.lib functionNames]count]<<" actual_weight=1 synthetic_input=1 full_precision_accum=1 scope=selected_GDP_only exact_width=1 warmup=2 iters=16\n";
 runCase(z,dir,c);
 }return 0;
}
}
int main(int argc,char**argv){
#ifndef K0_F1_REAL_EXECUTION_REVIEWED
 (void)argc;(void)argv;(void)&bench;
 std::cerr<<"BLOCKED source-only; root must authorize selected model payload/GPU\n";return 2;
#else
 if(argc!=4||std::string(argv[1])!="--root-exclusive-k0-f1-reviewed")return 2;
 try{return bench(argv[2],argv[3]);}catch(const std::exception&e){std::cerr<<"F1_FAIL "<<e.what()<<"\n";return 2;}
#endif
}
