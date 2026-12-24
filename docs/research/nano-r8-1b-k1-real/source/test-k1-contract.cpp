#include "k1_contract.hpp"
#include <cassert>
#include <cstdio>
#include <vector>
using namespace k1;
int main(){
 unsigned pass=0;
 constexpr uint32_t R[]={1,2,3,7,8,9,15,16,17,23,24,25,31,32,33,72,1536,3072,4096,4608,9216,12288,18528,262144};
 for(uint32_t r:R)for(uint32_t M=1;M<=8;M++)for(uint32_t rl:{2u,4u,8u}){
  Shape s{r,3072,3072,r,M,0,0,0,0,0,uint64_t(r)*3264,uint64_t(M)*3072*4,uint64_t(M)*r*4};
  auto p=gemv(s,rl);assert(p&&p->p.M==M);std::vector<unsigned> seen(r);
  for(uint32_t g=0;g<p->groups;g++)for(uint32_t sg=0;sg<4;sg++)for(uint32_t j=0;j<rl;j++){uint64_t row=(uint64_t(g)*4+sg)*rl+j;if(row<r)++seen[row];}
  for(unsigned n:seen)assert(n==1);
  auto bad=s;bad.ycap--;assert(!gemv(bad,rl));bad=s;bad.wcap--;assert(!gemv(bad,rl));bad=s;bad.xcap--;assert(!gemv(bad,rl));bad=s;bad.ldx-=1;assert(!gemv(bad,rl));
  ++pass;
 }
 std::array<Part,6> j{};const uint32_t sizes[]={3072,9216,4608,1536,24,72};uint64_t wb=0,off=0;
 for(unsigned i=0;i<6;i++){j[i]={wb,sizes[i],3072,0,uint32_t(off),18528};wb+=uint64_t(sizes[i])*3264;off+=sizes[i];}
 unsigned p2=0;
 for(uint32_t M=1;M<=8;M++)for(uint32_t rl:{2u,4u,8u}){
  auto p=multi(j,M,rl,3072,3072,wb,uint64_t(M)*3072*4,uint64_t(M)*3072*4,uint64_t(M)*18528*4);assert(p&&p->p.njobs==6);
  std::vector<unsigned> seen(18528);
  for(uint32_t g=0;g<p->groups;g++){unsigned ix=0;while(ix+1<6&&g>=p->p.jobs[ix+1].tile0)ix++;auto& b=p->p.jobs[ix];for(uint32_t sg=0;sg<4;sg++)for(uint32_t r=0;r<rl;r++){uint32_t row=((g-b.tile0)*4+sg)*rl+r;if(row<b.rows)seen[b.y_off+row]++;}}
  for(unsigned n:seen)assert(n==1);
  auto bad=j;bad[1].yoff--;assert(!multi(bad,M,rl,3072,3072,wb,uint64_t(M)*3072*4,uint64_t(M)*3072*4,uint64_t(M)*18528*4));
  bad=j;bad[2].xsel=2;assert(!multi(bad,M,rl,3072,3072,wb,uint64_t(M)*3072*4,uint64_t(M)*3072*4,uint64_t(M)*18528*4));
  assert(!multi(j,M,rl,3072,3072,wb-1,uint64_t(M)*3072*4,uint64_t(M)*3072*4,uint64_t(M)*18528*4));
  assert(!multi(j,M,rl,3072,3072,wb,uint64_t(M)*3072*4,uint64_t(M)*3072*4,uint64_t(M)*18528*4-1));
  p2++;
 }
 assert(!width(0,2)&&!width(9,2)&&!width(8,3)&&!width(8,16));
 Shape huge{UINT32_MAX,3072,3072,UINT32_MAX,8,0,0,0,0,0,UINT64_MAX,UINT64_MAX,UINT64_MAX};assert(!gemv(huge,8));
 std::printf("PASS %u single shapes (odd/even/tail/real/M1..8/RL2,4,8), %u GDP multi plans disjoint exactly once; negative bounds/width/overlap/overflow reject\n",pass,p2);
}
