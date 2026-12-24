// MAC ONLY, standalone opt-in; uses exactly supplied pinned metallib.
#import <Foundation/Foundation.h>
#include "cohort_metal.mm"
#include <cassert>
#include <cstring>
#include <cmath>
#include <iostream>
#include <algorithm>
using namespace cohort;
static void require(bool b,const char* msg){if(!b){std::cerr<<"FAIL "<<msg<<"\n";std::exit(1);}}
static void exact_logits(const float* got,const float* expected,unsigned n,const char* stage,unsigned slot){
 for(unsigned r=0;r<n;r++){
  uint32_t a=0,b=0;std::memcpy(&a,got+r,4);std::memcpy(&b,expected+r,4);
  if(a!=b){std::cerr<<"FAIL "<<stage<<" slot="<<slot<<" row="<<r<<" actual="<<got[r]<<" expected="<<expected[r]<<" raw_actual=0x"<<std::hex<<a<<" raw_expected=0x"<<b<<std::dec<<"\n";std::exit(1);}
 }
}
int main(int argc,char** argv){@autoreleasepool{
 if(argc!=3||std::string(argv[1])!="--run-metal"){std::cerr<<"usage: fixture --run-metal /verified/nc_kernels.metallib\n";return 2;}
 auto dev=MTLCreateSystemDefaultDevice();require(dev!=nil,"device");
 NSError* err=nil;auto lib=[dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]] error:&err];require(lib!=nil,"metallib");
 auto queue=[dev newCommandQueue];require(queue!=nil,"queue");
 // Small bounded fixture, not a repeat timing benchmark. 3072 input width,
 // 32 vocabulary rows, distinct buffers, nonzero offsets/guards, 4 separate slots.
 constexpr uint32_t K=3072,R=32,CODE=40,IB=K*4,OB=R*4,INOFF=64,OUTOFF=64;
 constexpr size_t WB=size_t(R)*(K/32)*34;
 auto owner=[NSObject new];auto weight=[dev newBufferWithLength:WB options:MTLResourceStorageModeShared];require(weight!=nil,"weight");
 auto raw=(uint8_t*)weight.contents;std::vector<float> weights(R*K);
 for(unsigned r=0;r<R;r++)for(unsigned b=0;b<K/32;b++){
  auto block=raw+(r*(K/32)+b)*34;uint16_t scale=0x2800; // f16 = 1/32
  std::memcpy(block,&scale,2);
  for(unsigned i=0;i<32;i++){int8_t q=int8_t(int((r*19+b*7+i*3)%31)-15);std::memcpy(block+2+i,&q,1);weights[r*K+b*32+i]=float(q)/32;}
 }
 const std::vector<uint8_t> pristine(raw,raw+WB);
 Identity id{identity(owner),identity(weight),0,WB,R,K,CODE,false,true,false,false};
 std::vector<MetalRow> slots;std::vector<std::vector<float>> oracle(4,std::vector<float>(R));
 for(unsigned i=0;i<4;i++){
  auto x=[dev newBufferWithLength:INOFF+IB+64 options:MTLResourceStorageModeShared];
  auto y=[dev newBufferWithLength:OUTOFF+OB+64 options:MTLResourceStorageModeShared];
  require(x&&y,"slot allocation");std::memset(x.contents,0x7d,x.length);std::memset(y.contents,0x5a,y.length);
  auto xp=(float*)((uint8_t*)x.contents+INOFF);
  // Signed numerator: the original unsigned i+1 promoted negative values to
  // uint32 wrap near 2^32. Preserve a rigorously exact dyadic fixture instead.
  std::vector<int32_t> numer(K);
  const int si=static_cast<int>(i);
  for(unsigned j=0;j<K;j++){
   const int v=(static_cast<int>(j%13)-6)*(si+1)+si*3;
   require(v>=-33&&v<=33,"signed activation bound");
   numer[j]=v;xp[j]=static_cast<float>(v)/16.0f;
   require(std::isfinite(xp[j])&&xp[j]*16.0f==static_cast<float>(v),"activation exact dyadic");
  }
  require(xp[0]<0&&std::abs(xp[0])<=33.0f/16.0f,"negative activation sentinel");
  for(unsigned r=0;r<R;r++){
   double scalar=0;int64_t integer=0;
   for(unsigned j=0;j<K;j++){
    const auto* block=raw+(r*(K/32)+j/32)*34;
    uint16_t half=0;int8_t q=0;std::memcpy(&half,block,2);std::memcpy(&q,block+2+j%32,1);
    const int expected_q=static_cast<int>((r*19+(j/32)*7+(j%32)*3)%31)-15;
    require(half==0x2800&&q==expected_q,"packed Q8_0 bytes independent decode");
    integer+=int64_t(q)*numer[j];
    scalar+=double(weights[r*K+j])*xp[j];
   }
   // All terms are q*n/512 and absolute numerator sum <= 3072*15*33 < 2^24.
   require(std::abs(integer)<=int64_t(K)*15*33&&int64_t(K)*15*33<(1<<24),"FP32 exact numerator bound");
   const float exact=static_cast<float>(integer)/512.0f;
   const float scalar32=static_cast<float>(scalar);
   exact_logits(&scalar32,&exact,1,"scalar-vs-integer",i);
   oracle[i][r]=exact;
  }
  std::cerr<<"DYADIC slot="<<i<<" first="<<xp[0]<<" max_abs_bound="<<33.0f/16.0f<<" numerator_bound="<<int64_t(K)*15*33<<"\n";
  Row row{i,100+i,500+17*i,id,identity(x),identity(y),INOFF,OUTOFF,x.length,y.length};
  slots.push_back({row,x,y});
 }
 auto ref_fn=[lib newFunctionWithName:@"nc_gemv_q8_0_1"];require(ref_fn!=nil,"NT1 function");
 auto ref_pso=[dev newComputePipelineStateWithFunction:ref_fn error:&err];require(ref_pso!=nil,"NT1 pipeline");
 std::vector<std::vector<float>> ref(4,std::vector<float>(R));
 for(unsigned i=0;i<4;i++){
  auto out=[dev newBufferWithLength:OB options:MTLResourceStorageModeShared];
  auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];GemvP p{R,K,K,R,1,0,CODE,0};
  [enc setComputePipelineState:ref_pso];[enc setBuffer:weight offset:0 atIndex:0];[enc setBuffer:slots[i].input offset:INOFF atIndex:1];[enc setBuffer:out offset:0 atIndex:2];[enc setBytes:&p length:sizeof p atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake((R+7)/8,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];[enc endEncoding];
  require(wait_fence(cb)==Fence::Complete,"NT1 fence");std::memcpy(ref[i].data(),out.contents,OB);exact_logits(ref[i].data(),oracle[i].data(),R,"NT1-vs-exact-integer",i);
 }
 require(ref[0]!=ref[1],"wrong consumer negative discriminant");
 auto bytes=[&](const MetalRow&r){return std::vector<uint8_t>((uint8_t*)r.output.contents,(uint8_t*)r.output.contents+r.output.length);};
 constexpr uint64_t budget=uint64_t(4)*(IB+OB);
 unsigned cases=0;
 for(unsigned mask=1;mask<16;mask++){
  std::vector<unsigned> order;for(unsigned i=0;i<4;i++)if(mask&(1<<i))order.push_back(i);if(order.size()<2)continue;
  do{
   for(auto&s:slots)std::memset(s.output.contents,0x5a,s.output.length);
   std::vector<MetalRow> sel;std::vector<Row> meta;for(auto i:order){sel.push_back(slots[i]);meta.push_back(slots[i].meta);}
   Transaction tx{meta};auto live=[&](){auto v=meta;std::reverse(v.begin(),v.end());return v;};
   require(run_q8_projection(true,owner,queue,lib,weight,sel,CODE,budget,tx,live)==Result::Committed,"gather-project-scatter");
   require(run_q8_projection(true,owner,queue,lib,weight,sel,CODE,budget,tx,live)==Result::Rejected,"duplicate transaction");
   for(unsigned i=0;i<4;i++){auto data=bytes(slots[i]);for(unsigned j=0;j<OUTOFF;j++)require(data[j]==0x5a,"front guard");
    for(unsigned j=OUTOFF+OB;j<data.size();j++)require(data[j]==0x5a,"back guard");
    if(mask&(1<<i)){std::vector<float> got(R);std::memcpy(got.data(),data.data()+OUTOFF,OB);exact_logits(got.data(),ref[i].data(),R,"NTN-vs-NT1",i);exact_logits(got.data(),oracle[i].data(),R,"NTN-vs-integer",i);}
    else for(unsigned j=OUTOFF;j<OUTOFF+OB;j++)require(data[j]==0x5a,"nonparticipant untouched");
   }
   cases++;
  }while(std::next_permutation(order.begin(),order.end()));
 }
 require(cases==60,"ordered subsets");
 require(std::memcmp(raw,pristine.data(),WB)==0,"weight immutable");
 std::vector<MetalRow> sel=slots;std::vector<Row> meta;for(auto&s:sel)meta.push_back(s.meta);
 auto live=[&](){return meta;};auto other=[NSObject new];Transaction mismatch{meta};
 require(run_q8_projection(true,other,queue,lib,weight,sel,CODE,budget,mismatch,live)==Result::Invalidated,"wrong native owner");
 Transaction cancel{meta};auto cancelled=[&](){auto m=meta;m[1].cancelled=true;return m;};
 require(run_q8_projection(true,owner,queue,lib,weight,sel,CODE,budget,cancel,cancelled)==Result::Invalidated,"cancel before submit");
 Transaction after{meta};unsigned calls=0;auto cancel_after=[&](){auto m=meta;if(++calls==2)m[2].cancelled=true;return m;};
 auto before=bytes(sel[2]);require(run_q8_projection(true,owner,queue,lib,weight,sel,CODE,budget,after,cancel_after)==Result::Invalidated,"cancel after compute fence before scatter");require(bytes(sel[2])==before,"cancelled output unchanged");
 // No real fault injection or unknown device fence; CPU completion classifier only.
 Transaction fence{meta};require(fence.resolve(Fence::Unknown,{})==Result::Poisoned,"unknown fence contract");require(fence.resolve(Fence::Complete,meta)==Result::Rejected,"poison replay");
 std::cout<<"PASS 60 ordered distinct-slot gather/project/scatter subsets, full logits bitwise NT1/CPU, guards, nonparticipant, owner mismatch, cancellation pre-submit/post-compute, duplicate; unknown-fence CPU contract only; no model/service\n";
 return 0;
}}
