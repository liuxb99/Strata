// R8.1b K1 exact width row-blocking fixture. SOURCE-ONLY pending K0 and independent reviewer.
// This file is not the service engine. No host model payload/GPU is executed by preflight.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <CommonCrypto/CommonDigest.h>
#include "nc_gguf.hpp"
#include "k1_contract.hpp"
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
constexpr uint32_t K=3072,Krow=3264,Mmax=8;constexpr uint64_t maxWeight=855638016;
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
constexpr Part head[]={{"output.weight",262144,0,855638016}};
constexpr Part shared[]={{"blk.3.ffn_up_shexp.weight",4096,0,13369344}};
constexpr Part dense[]={{"blk.0.ffn_up.weight",12288,0,40108032}};
struct Case{const char* name;const Part* p;unsigned num;uint32_t rows;unsigned type;};
constexpr Case cases[]={{"gdp_layer0_split",gdp,6,18528,0},{"lm_head",head,1,262144,1},{"shared_w1_layer3_standalone_q8",shared,1,4096,2},{"dense_w1_layer0",dense,1,12288,3}};
void require(bool x,const char* msg){if(!x)throw std::runtime_error(msg);}
std::string sha(const void* p,size_t size){require(size<=UINT32_MAX,"hash bound");unsigned char d[32];CC_SHA256(p,CC_LONG(size),d);const char* hx="0123456789abcdef";std::string r;for(auto b:d){r+=hx[b>>4];r+=hx[b&15];}return r;}
std::vector<uint8_t> fileBound(const std::string& path,size_t cap){std::ifstream f(path,std::ios::binary|std::ios::ate);auto n=f.tellg();require(n>0&&uint64_t(n)<=cap,"library size");std::vector<uint8_t>b(size_t(n),0);f.seekg(0);require(bool(f.read((char*)b.data(),n)),"source read");return b;}
void validate(NcGgufDir& dir){
 require(dir.shard_paths().size()==1&&dir.tensors().size()==1048,"wrong GGUF directory");auto a=dir.get_meta("general.architecture");require(a&&a->str=="nemochonk","architecture");
 for(auto& c:cases)for(unsigned i=0;i<c.num;i++){auto& p=c.p[i];auto t=dir.find(p.name);require(t&&t->shard_idx==0&&t->dims==std::vector<int64_t>{K,p.rows,1,1}&&t->gguf_type==8&&t->nbytes==p.bytes&&p.bytes==uint64_t(p.rows)*Krow&&p.rows%2==0,"matrix schema");
  require(!p.permD||p.rows==72*p.permD,"permutation shape");}
 auto ex=dir.find("blk.3.ffn_up_exps.weight");require(ex&&ex->gguf_type==21,"shared companion type");
}
id<MTLBuffer> buffer(id<MTLDevice>d,size_t n){require(n>0&&n<=(1ull<<30)&&n<=[d maxBufferLength],"buffer bound");id<MTLBuffer>b=[d newBufferWithLength:n options:MTLResourceStorageModeShared];require(b&&[b contents]&&[b length]>=n,"buffer allocation");return b;}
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
  std::cout<<"K1_WEIGHT name="<<a.name<<" bytes="<<a.bytes<<" permD="<<a.permD<<" sha256="<<sha(dst,a.bytes)<<"\n";
 }return p;
}
struct Context{
 __strong id<MTLDevice> d;__strong id<MTLCommandQueue> q;__strong id<MTLLibrary> lib;__strong id<MTLBuffer> tables,dummy;
 std::map<std::string,id<MTLComputePipelineState>> pso;
 id<MTLComputePipelineState> get(const std::string& n){auto it=pso.find(n);if(it!=pso.end())return it->second;NSError* err=nil;auto fn=[lib newFunctionWithName:[NSString stringWithUTF8String:n.c_str()]];require(fn,"missing exact production kernel");auto p=[d newComputePipelineStateWithFunction:fn error:&err];require(p&&[p threadExecutionWidth]==32&&[p maxTotalThreadsPerThreadgroup]>=128,"PSO/thread gate");pso.emplace(n,p);return p;}
};
void set(id<MTLComputeCommandEncoder>e,id<MTLBuffer>b,size_t off,NSUInteger i){require(b&&off<[b length],"binding bounds");[e setBuffer:b offset:off atIndex:i];}
void enc(Context& z,id<MTLComputeCommandEncoder> e,const Case& c,const Packed& w,id<MTLBuffer>x,id<MTLBuffer>y,uint32_t M,uint32_t rl) {
 require(M>=1&&M<=8&&(rl==0||rl==2||rl==4||rl==8),"width/row block");
 const unsigned actualRL=rl?rl:2;
 auto grid=[&](uint32_t nx){[e dispatchThreadgroups:MTLSizeMake(nx,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];};
 if(c.type==0){
  std::array<k1::Part,6> jobs{};uint32_t yoff=0;
  for(unsigned i=0;i<6;i++){const auto& a=c.p[i];jobs[i]={w.offsets[i],a.rows,K,0,yoff,c.rows};yoff+=a.rows;}
  require(yoff==c.rows,"GDP output partition");
  auto p=k1::multi(jobs,M,actualRL,K,K,[w.w length],[x length],[x length],[y length]);require(bool(p),"GDP span guard");
  const std::string name=rl?p->symbol:(M==8?"nc_multi_gemv6_gguf_xsv8":"nc_multi_gemv6_gguf_k0_"+std::to_string(M));
  [e setComputePipelineState:z.get(name)];set(e,w.w,0,0);set(e,x,0,1);set(e,x,0,2);set(e,y,0,3);[e setBytes:&p->p length:sizeof(p->p) atIndex:4];set(e,z.tables,0,5);grid(p->groups);return;
 }
 // Shared W1 is standalone Q8 primitive only, *not* routed+shared fusion.
 // K0 exact-width specialist provides same pad=true activation as RL2/4/8.
 k1::Shape a{c.rows,K,K,c.rows,M,0,c.type>=2?1u:0u,w.offsets[0],0,0,[w.w length],[x length],[y length]};
 auto p=k1::gemv(a,actualRL);require(bool(p),"gemv span guard");
 const std::string name=rl?p->symbol:"nc_gemv_q8_0_"+std::to_string(M);
 [e setComputePipelineState:z.get(name)];set(e,w.w,0,0);set(e,x,0,1);set(e,y,0,2);[e setBytes:&p->p length:sizeof(p->p) atIndex:3];grid(p->groups);
}
double oracleRow(const Case& c,const Packed& w,uint32_t row,const float* x){
 uint32_t off=0;unsigned p=0;for(;p<c.num&&row>=off+c.p[p].rows;p++)off+=c.p[p].rows;
 require(p<c.num,"oracle row bounds");const auto* q=(const uint8_t*)[w.w contents]+w.offsets[p]+size_t(row-off)*Krow;
 double acc=0;for(unsigned i=0;i<K/32;i++){uint16_t h=0;memcpy(&h,q+34*i,2);double scale=nc_dq::fp16_to_f32(h);require(std::isfinite(scale),"Q8 nonfinite scale");for(unsigned j=0;j<32;j++){int8_t v;memcpy(&v,q+34*i+2+j,1);acc+=scale*double(v)*double(x[i*32+j]);}}
 require(std::isfinite(acc),"FP64 oracle accumulation nonfinite");if(c.type>=2){const double sat=16.0*std::tanh(acc/16.0),pos=std::max(0.0,sat);acc=pos*pos;require(acc<=256.0&&std::isfinite(acc),"FP64 saturating ReLU2 range");}return acc;
}
void runCase(Context& z,NcGgufDir& dir,const Case& c){
 @autoreleasepool {
 const auto deviceBefore=[z.d currentAllocatedSize];const auto w=loadCase(z.d,dir,c);
 auto x=buffer(z.d,Mmax*K*4),y=buffer(z.d,(size_t(Mmax)*c.rows+16)*4);
 auto in=(float*)[x contents];for(unsigned r=0;r<Mmax;r++)for(unsigned i=0;i<K;i++)in[size_t(r)*K+i]=float(int((i*17+r*29)%251)-125)/128.0f;
 std::cout<<"K1_SCOPE case="<<c.name<<" weight_bytes="<<w.logical<<" weight_buffer="<<[w.w length]<<" x_bytes="<<[x length]<<" y_bytes="<<[y length]<<" device_before="<<deviceBefore<<" device_after_buffers="<<[z.d currentAllocatedSize]<<" input_sha256="<<sha(in,[x length])<<" shared_branch=standalone_no_routed\n";
 constexpr unsigned warm=3,iters=20;constexpr uint32_t rls[4]={0,2,4,8};
 std::map<std::pair<uint32_t,uint32_t>,std::vector<std::string>> first;
 for(unsigned rep=0;rep<warm+iters;rep++)for(unsigned cell=0;cell<32;cell++){
  const unsigned ix=(cell+rep)%32;const uint32_t rl=rls[ix%4],M=ix/4+1;const size_t N=size_t(M)*c.rows;
  uint32_t* bits=(uint32_t*)[y contents];std::fill(bits,bits+[y length]/4,0x7fc00000u);
  const auto host0=std::chrono::steady_clock::now();
  auto cb=[z.q commandBuffer];require(cb,"CB");auto e=[cb computeCommandEncoder];require(e,"encoder");enc(z,e,c,w,x,y,M,rl);[e endEncoding];[cb commit];[cb waitUntilCompleted];
  const double host_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-host0).count();
  double lo=[cb GPUStartTime],hi=[cb GPUEndTime];require([cb status]==MTLCommandBufferStatusCompleted&&std::isfinite(lo)&&std::isfinite(hi)&&lo>0&&hi>lo,"unknown/error GPU fence");
  const float* out=(float*)[y contents];require(std::all_of(out,out+N,[](float v){return std::isfinite(v);}),"nonfinite active output");
  require(std::all_of(bits+N,bits+[y length]/4,[](uint32_t u){return u==0x7fc00000u;}),"inactive output tail changed");
  if(rep<warm)continue;
  std::cout<<"K1_SAMPLE case="<<c.name<<" M="<<M<<" rl="<<rl<<" rep="<<rep-warm<<" status=4 gpu_start="<<std::setprecision(17)<<lo<<" gpu_end="<<hi<<" gpu_ms="<<(hi-lo)*1000<<" host_ms="<<host_ms<<" logical_bytes="<<w.logical<<'\n';
  if(rep==warm||rep==warm+iters-1){
   std::vector<std::string> rows;double maxAbs=0,delta2=0,ref2=0,maxRef=0,maxOut=0;
   for(unsigned r=0;r<M;r++){
    rows.push_back(sha(out+size_t(r)*c.rows,c.rows*4));
    std::cout<<"K1_ROW case="<<c.name<<" M="<<M<<" rl="<<rl<<" rep="<<rep-warm<<" row="<<r<<" output_sha256="<<rows.back()<<'\n';
    for(unsigned j=0;j<32;j++){unsigned row=unsigned(uint64_t(j)*(c.rows-1)/31);double ref=oracleRow(c,w,row,in+size_t(r)*K),v=out[size_t(r)*c.rows+row];double diff=std::abs(ref-v);maxAbs=std::max(maxAbs,diff);delta2+=diff*diff;ref2+=ref*ref;maxRef=std::max(maxRef,std::abs(ref));maxOut=std::max(maxOut,std::abs(v));}
   }
   std::cout<<"K1_CPU_ORACLE case="<<c.name<<" M="<<M<<" rl="<<rl<<" rep="<<rep-warm<<" sample_count="<<M*32<<" max_abs="<<maxAbs<<" relative_l2="<<(ref2>0?std::sqrt(delta2/ref2):std::sqrt(delta2))<<" max_ref_abs="<<maxRef<<" max_output_abs="<<maxOut<<" oracle_scope=sampled_rows_only\n";
   auto key=std::make_pair(M,rl);if(rep==warm)first[key]=rows;else require(first.at(key)==rows,"same-arm repeat changed");
  }
 }
 bool exact=true;
 for(uint32_t M=1;M<=8;M++)for(uint32_t rl:{2u,4u,8u}){
  const auto& a=first.at({M,0});const auto& b=first.at({M,rl});unsigned n=0;
  for(unsigned r=0;r<M;r++)n+=a[r]==b[r];
  bool ok=n==M;exact&=ok;std::cout<<"K1_PARITY case="<<c.name<<" M="<<M<<" rl="<<rl<<" exact_rows="<<n<<" total_rows="<<M<<" matches_k0="<<ok<<'\n';
 }
 // Cross-width invariant on each common row, separate from K0 equivalence.
 for(uint32_t rl:rls)for(uint32_t r=0;r<8;r++){bool same=true;const auto& ref=first.at({r+1,rl})[r];for(uint32_t M=r+1;M<=8;M++)same&=(first.at({M,rl})[r]==ref);exact&=same;std::cout<<"K1_WIDTH_PARITY case="<<c.name<<" rl="<<rl<<" row="<<r<<" widths="<<8-r<<" exact="<<same<<'\n';}
 require(exact,"K1 sampled K0/cross-width numerical equality failed");
 }
}
int bench(const char* model,const char* libpath,const char* reviewedSHA){
 struct stat st{};require(!stat(model,&st)&&S_ISREG(st.st_mode)&&st.st_size==40598237632LL,"model size");
 auto bytes=fileBound(libpath,2u<<20);require(sha(bytes.data(),bytes.size())==reviewedSHA&&std::string(reviewedSHA).size()==64,"exact reviewed library source SHA");
 @autoreleasepool {Context z{};z.d=MTLCreateSystemDefaultDevice();require(z.d,"device");z.q=[z.d newCommandQueue];require(z.q,"queue");NSError* e=nil;
 auto opts=[MTLCompileOptions new];opts.languageVersion=MTLLanguageVersion4_0;opts.fastMathEnabled=NO;opts.preprocessorMacros=@{};
 NSString* src=[[NSString alloc] initWithBytes:bytes.data() length:bytes.size() encoding:NSUTF8StringEncoding];require(src,"source encoding");z.lib=[z.d newLibraryWithSource:src options:opts error:&e];require(z.lib,"compiled approved source");
 // All symbols and launch geometry preflight BEFORE model payload reads.
 const auto names=[NSSet setWithArray:[z.lib functionNames]];
 for(unsigned M=1;M<=8;M++){
  const std::string v="nc_gemv_q8_0_"+std::to_string(M),g=(M==8?"nc_multi_gemv6_gguf_xsv8":"nc_multi_gemv6_gguf_k0_"+std::to_string(M));
  require([names containsObject:[NSString stringWithUTF8String:v.c_str()]]&&[names containsObject:[NSString stringWithUTF8String:g.c_str()]],"frozen K0 baseline symbols unavailable");
  for(unsigned rl:{2u,4u,8u})for(const char* pre:{"nc_gemv_q8_rb","nc_multi_gemv6_q8_rb"}){
   const std::string symbol=std::string(pre)+std::to_string(rl)+"_m"+std::to_string(M);require([names containsObject:[NSString stringWithUTF8String:symbol.c_str()]],"K1 symbol unavailable");}
 }
 // Build PSOs only lazily by case; all must satisfy width32/128-thread group.
 NcGgufDir dir;std::string err;require(dir.open(model,err),"GGUF directory read");validate(dir);z.tables=e8f(z.d);
 std::cout<<"K1_META source_sha256="<<reviewedSHA<<" symbols="<<[[z.lib functionNames] count]<<" matrix_payload=real_q8 synthetic_input=1 baseline=k0_exact_width widths=1..8 row_blocks=2,4,8 warmup=3 iters=20 shared_scope=standalone_q8_primitive\n";
 for(auto& c:cases)runCase(z,dir,c);
 }std::cout<<"K1_COMPLETE exact_sampled_rows=1 full_forward=NOT_RUN routed_experts=NOT_RUN\n";return 0;
}
}
int main(int argc,char**argv){
#ifndef K1_EXECUTION_REVIEWED
 (void)argc;(void)argv;(void)&bench;
 std::cerr<<"BLOCKED source-only; frozen K0 + appended K1 and independent root clearance required\n";return 2;
#else
 if(argc!=5||std::string(argv[1])!="--root-exclusive-reviewed")return 2;
 try{return bench(argv[2],argv[3],argv[4]);}catch(const std::exception&e){std::cerr<<"K1_FAIL "<<e.what()<<"\n";return 2;}
#endif
}
