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
 std::printf("QSA prefix tail C++: %zu cases PASS\n",count);
}
