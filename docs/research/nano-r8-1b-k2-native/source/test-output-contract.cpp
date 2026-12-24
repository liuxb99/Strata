#include <bit>
#include "k2-output-contract.hpp"
#include <array>
#include <cassert>
#include <cstdio>
using nc_k2_test::exact_active_pair;
int main(){
 std::array<uint32_t,4>a{0x3f800000,0,0x80000000,0x40000000},b=a;
 auto test=[&](){return exact_active_pair((const uint8_t*)a.data(),(const uint8_t*)b.data(),sizeof a);};
 assert(test());
 a[1]=b[1]=0xA7A7A7A7u;
 assert(std::isfinite(std::bit_cast<float>(a[1]))&&std::bit_cast<float>(a[1])!=0);
 assert(memcmp(a.data(),b.data(),sizeof a)==0);assert(!test()); // prior validator falsely passed both missing writes
 a[1]=0;b[1]=0xA7A7A7A7u;assert(!test());
 a[1]=b[1]=0x7fc00000u;assert(!test());
 a[1]=b[1]=0; b[2]=0;assert(!test()); // +0/-0 differs
 a[2]=b[2]=0x80000000;assert(test());
 printf("K2_OUTPUT_CONTRACT PASS positive=2 negative=4 both_arms_same_unwritten=REJECTED\n");
}
