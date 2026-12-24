// Small native CPU fixture, no Metal, model or service.
#include "nc_pixtral_cpu.hpp"
#include <cassert>
#include <cstdio>
using namespace strata::nemochonk;
int main(){
 const auto old=BLASGetThreading();constexpr uint32_t M=7,N=5,K=32;
 std::vector<float> a(M*K),b(N*K),bt(K*N),ref(M*N),out(M*N);
 for(unsigned r=0;r<M;r++)for(unsigned k=0;k<K;k++)a[r*K+k]=float(int((r*3+k*5)%15)-7)/8;
 for(unsigned n=0;n<N;n++)for(unsigned k=0;k<K;k++)bt[k*N+n]=b[n*K+k]=float(int((n*5+k*3)%17)-8)/16;
 for(unsigned r=0;r<M;r++)for(unsigned n=0;n<N;n++){double sum=0;for(unsigned k=0;k<K;k++)sum+=double(a[r*K+k])*b[n*K+k];ref[r*N+n]=float(sum);}
 for(unsigned w:{1u,2u,4u})for(bool trans:{true,false}){
   std::fill(out.begin(),out.end(),99);
   assert(nc_pixtral_cpu_gemm(a.data(),trans?b.data():bt.data(),out.data(),M,N,K,K,trans?K:N,N,trans,1,w));assert(out==ref);assert(BLASGetThreading()==old);
 }
 assert(!nc_pixtral_cpu_gemm(a.data(),b.data(),out.data(),M,N,K,K,K,N,true,1,8));
 assert(!nc_pixtral_cpu_gemm(a.data(),b.data(),out.data(),M,N,K,K-1,K,N,true,1,1));
 std::vector<uint8_t> raw(34*2);std::vector<float> val(64);
 for(unsigned r=0;r<2;r++){raw[r*34]=0;raw[r*34+1]=0x3c;for(unsigned i=0;i<32;i++)raw[r*34+2+i]=uint8_t(int(i)-16+int(r));}
 assert(nc_pixtral_cpu_expand_q8(raw,32,2,val));for(unsigned r=0;r<2;r++)for(unsigned i=0;i<32;i++)assert(val[r*32+i]==float(int(i)-16+int(r)));
 assert(!nc_pixtral_cpu_expand_q8(raw,31,2,val));
 raw[1]=0x7c;assert(!nc_pixtral_cpu_expand_q8(raw,32,2,val));
 std::vector<float> q(4*2048,0),k(q),v(q),at;
 for(unsigned r=0;r<4;r++)for(unsigned i=0;i<2048;i++)v[r*2048+i]=float(int(i%17)-8+int(r));
 for(unsigned workers:{1u,2u,4u}){
   std::string err;NcPixtralTiming time;
   assert(nc_pixtral_cpu_attention(4,q,k,v,at,err,workers,{},&time));
   assert(time.commands==0&&time.gpu_timestamps==0&&time.cpu_gemm_tiles==32);
   for(size_t i=0;i<at.size();i++)assert(at[i]==float(int(i%2048%17)-8)+1.5f);
   auto old_at=at;unsigned stops=0;
   assert(!nc_pixtral_cpu_attention(4,q,k,v,at,err,workers,[&]{return ++stops>=3;},&time));assert(old_at==at);
   q[0]=NAN;assert(!nc_pixtral_cpu_attention(4,q,k,v,at,err,workers,{},&time));q[0]=0;assert(at==old_at);
 }
 std::puts("PASS Apple CPU bounded BLAS 1/2/4 dyadic transpose/stride, threading restore, Q8 row/NaN blocks, 16-head attention, cancellation/no partial publication");
}
