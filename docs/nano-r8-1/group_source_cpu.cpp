
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>
#include "nc_xsv_group.hpp"
using uint=uint32_t;
struct SmallExpGroup {uint expert_id,count,q[4];};
static_assert(sizeof(SmallExpGroup)==24);
void direct(const int*idx,SmallExpGroup*groups,uint*meta,uint n,uint tid){
    if (tid != 0u) return;
    if (n < 1u || n > 80u) { meta[0]=0u;meta[1]=1u; return; }
    uint ge[80], gc[80], gq[80][4];
    uint U = 0u;
    for (uint i = 0u; i < n; ++i) {
        if (idx[i] < 0 || idx[i] >= 512) {meta[0]=0u;meta[1]=1u;return;}
        const uint e = uint(idx[i]);
        uint found = U;
        for (uint g = U; g > 0u; --g) {
            if (ge[g-1u] == e) { found = g-1u; break; }
        }
        if (found == U || gc[found] == 4u) {
            ge[U] = e;
            gc[U] = 1u;
            gq[U][0] = i; gq[U][1] = 0u; gq[U][2] = 0u; gq[U][3] = 0u;
            ++U;
        } else {
            const uint c = gc[found];
            gq[found][c] = i;
            gc[found] = c + 1u;
        }
    }
    for (uint g = 0u; g < U; ++g) {
        groups[g].expert_id = ge[g];
        groups[g].count = gc[g];
        groups[g].q[0] = gq[g][0];
        groups[g].q[1] = gq[g][1];
        groups[g].q[2] = gq[g][2];
        groups[g].q[3] = gq[g][3];
    }
    meta[0] = U;
}
void route(const int*s_idx,SmallExpGroup*groups,uint*meta,uint T){short slot_of[512];std::fill(slot_of,slot_of+512,-1);{
        const uint n = T * 10u;
        uint U = 0u;
        for (uint i = 0u; i < n; ++i) {
            const uint e = uint(s_idx[i]);
            const short f = slot_of[e];
            if (f < 0 || groups[uint(f)].count == 4u) {
                slot_of[e] = short(U);
                groups[U].expert_id = e;
                groups[U].count = 1u;
                groups[U].q[0] = i;
                groups[U].q[1] = 0u;
                groups[U].q[2] = 0u;
                groups[U].q[3] = 0u;
                ++U;
            } else {
                const uint g = uint(f);
                const uint c = groups[g].count;
                groups[g].q[c] = i;
                groups[g].count = c + 1u;
            }
        }
        meta[0] = U;
    }}

int main(){
 std::mt19937 rng(3357);uint64_t cases=0,old_drop=0,overflow64=0;
 auto test=[&](const std::vector<uint>& idx){
  assert(!idx.empty()&&idx.size()<=80&&idx.size()%10==0);
  std::vector<int> x(idx.begin(),idx.end());
  const auto oracle=xsv::group_hip_reference(idx), old=xsv::group_metal_today(idx);
  std::array<SmallExpGroup,82> a,b;std::memset(a.data(),0x9b,sizeof(a));std::memset(b.data(),0x9b,sizeof(b));
  uint ma[2]={999,0},mb[2]={999,0};
  direct(x.data(),a.data()+1,ma,x.size(),0);route(x.data(),b.data()+1,mb,x.size()/10);
  assert(ma[0]==oracle.size()&&mb[0]==ma[0]&&!ma[1]&&!mb[1]);
  std::array<unsigned char,24> canary;canary.fill(0x9b);
  assert(!memcmp(a.data(),canary.data(),24)&&!memcmp(b.data(),canary.data(),24));
  assert(!memcmp(a.data()+81,canary.data(),24)&&!memcmp(b.data()+81,canary.data(),24));
  std::vector<uint> seen(idx.size());
  for(uint g=0;g<ma[0];++g){
   const auto& actual=a[g+1];const auto& ex=oracle[g];
   assert(!memcmp(&actual,&b[g+1],24)&&actual.expert_id==ex.expert&&actual.count==ex.count&&actual.count>=1&&actual.count<=4);
   for(uint i=0;i<4;++i)assert(actual.q[i]==ex.q[i]);
   for(uint i=0;i<actual.count;++i){uint q=actual.q[i];assert(q<idx.size()&&idx[q]==actual.expert_id);++seen[q];}
  }
  assert(std::all_of(seen.begin(),seen.end(),[](auto v){return v==1;}));
  uint count=0;for(auto&g:old)count+=g.count;old_drop+=count<idx.size();overflow64+=ma[0]>64;++cases;
 };
 std::vector<uint> unique(80);for(uint i=0;i<80;++i)unique[i]=i;
 for(uint t=1;t<=8;++t){test(std::vector<uint>(unique.begin(),unique.begin()+10*t));test(std::vector<uint>(10*t,0));}
 for(uint i=0;i<200000;++i){uint T=1+rng()%8;std::vector<uint> idx(T*10);for(uint&j:idx)j=rng()%(i%3==0?512u:i%3==1?10u:2u);test(idx);}
 assert(old_drop>0&&overflow64>0);
 uint bad[2]={123,0};std::array<SmallExpGroup,80> g{};int values[81]{};
 direct(values,g.data(),bad,81,0);assert(bad[0]==0&&bad[1]==1);
 for(int v:{-1,512}){values[4]=v;bad[0]=123;bad[1]=0;direct(values,g.data(),bad,10,0);assert(bad[0]==0&&bad[1]==1);}
 std::cout<<"PASS actual extracted CPU grouping bodies cases="<<cases<<" old_drop="<<old_drop<<" groups_gt_64="<<overflow64<<" guard=1 all_pairs_once=1 HIP_oracle=1\n";
}
