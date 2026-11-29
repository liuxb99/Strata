#include "../src/engine/qsa_prefix_tail.hpp"
#include <cassert>
#include <cstdio>
int main(){
 constexpr size_t D=128; size_t count=0;
 for(size_t p=0;p<16;++p)for(size_t n=1;n<=8;++n)for(size_t k=0;k<=n;++k){
  std::array<float,4*D> tail{}, expected{}; std::array<float,8*D> keys{};
  for(size_t i=0;i<tail.size();++i)tail[i]=float(i+1);
  for(size_t i=0;i<keys.size();++i)keys[i]=float(i+1000);
  expected=tail; strata::metal::QsaPrefixTail<D> tx; tx.capture(tail.data());
  for(size_t i=0;i<n;++i)std::copy_n(keys.data()+i*D,D,tail.data()+((p+i)%4)*D);
  for(size_t i=0;i<k;++i)std::copy_n(keys.data()+i*D,D,expected.data()+((p+i)%4)*D);
  assert(tx.restore(tail.data(),keys.data(),p,n,k)); assert(tail==expected);
  assert(!tx.restore(tail.data(),keys.data(),p,n,n+1)); assert(tail==expected); ++count;
 }
 size_t dual=0;
 for(size_t p0=0;p0<4;++p0)for(size_t p1=0;p1<4;++p1)
 for(size_t n0=1;n0<=8;++n0)for(size_t n1=1;n1<=8;++n1)
 for(size_t k0=0;k0<=n0;++k0)for(size_t k1=0;k1<=n1;++k1){
  std::array<std::array<float,4*D>,2> tail{}, expected{};
  std::array<float,16*D> keys{};
  std::array<strata::metal::QsaPrefixTail<D>,2> tx{};
  const size_t pos[]={p0,p1}, n[]={n0,n1}, keep[]={k0,k1}, off[]={0,n0};
  for(size_t i=0;i<keys.size();++i)keys[i]=float(10000+i);
  for(size_t b=0;b<2;++b){
   for(size_t i=0;i<4*D;++i)tail[b][i]=float(1+i+b*4*D);
   expected[b]=tail[b]; tx[b].capture(tail[b].data());
   for(size_t i=0;i<n[b];++i)std::copy_n(keys.data()+(off[b]+i)*D,D,tail[b].data()+((pos[b]+i)%4)*D);
   for(size_t i=0;i<keep[b];++i)std::copy_n(keys.data()+(off[b]+i)*D,D,expected[b].data()+((pos[b]+i)%4)*D);
  }
  const auto other=tail[1];
  if(!tx[0].restore(tail[0].data(),keys.data(),p0,n0,k0)||tail[1]!=other) return 1;
  if(!tx[1].restore(tail[1].data(),keys.data()+n0*D,p1,n1,k1)||tail!=expected) return 1;
  ++dual;
 }
 std::printf("QSA dual independent tail: %zu cases PASS\n",dual);
 std::printf("QSA prefix tail C++: %zu cases PASS\n",count);
}
