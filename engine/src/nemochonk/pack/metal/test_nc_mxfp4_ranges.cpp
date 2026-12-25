#include "nc_mxfp4_ranges.hpp"
#include <cassert>
#include <iostream>
#include <random>
#include <vector>
using namespace nc_mxmem;
int main(){
 constexpr uint64_t P=16384;
 assert(join(P,2*P,2*P,3*P,4*P,true));
 assert(!join(P,2*P,3*P,4*P,4*P,true));
 assert(join(P,2*P,3*P,4*P,4*P,false));
 assert(!join(P,2*P,2*P,7*P,4*P,true));
 std::vector<Range> out;
 assert(uncovered(P+1,6*P+3,P,{{3*P,4*P}},out));
 assert(out.size()==2&&out[0].begin==2*P&&out[0].end==3*P&&out[1].begin==4*P&&out[1].end==6*P);
 assert(!uncovered(P,6*P,P,{{2*P,7*P}},out));
 assert(!uncovered(P,6*P,P,{{2*P+1,3*P}},out));
 assert(!uncovered(P,6*P,0,{},out));
 assert(!uncovered(7*P,6*P,P,{},out));
 assert(uncovered(P+1,P+2,P,{},out)&&out.empty());
 // Verify complement against an independent page occupancy oracle.
 std::mt19937 rng(43);
 for(int t=0;t<20000;++t){
  uint64_t pages=2+rng()%126, data=rng()%(pages*P), len=pages*P+rng()%P;
  std::vector<Range> chunks;
  std::vector<bool> occupied(pages+1,false);
  for(unsigned n=0;n<rng()%20;++n){uint64_t a=rng()%pages,b=a+1+rng()%(pages-a);
   chunks.push_back({a*P,b*P});for(uint64_t k=a;k<b;k++)occupied[k]=true;}
  assert(uncovered(data,len,P,chunks,out));std::vector<bool> actual(pages+1,false);
  for(auto z:out){assert(z.begin%P==0&&z.end%P==0&&z.begin<z.end);
   for(uint64_t k=z.begin/P;k<z.end/P;++k){assert(!actual[k]);actual[k]=true;}}
  for(uint64_t k=0;k<=pages;k++){bool wanted=k*P>=data&&(k+1)*P<=len&&!occupied[k];assert(actual[k]==wanted);}
 }
 // Actual GGUF header-derived intervals may optionally be passed through stdin:
 // file length, data start, expert count, then byte intervals. No payload read.
 uint64_t len,ds,n;unsigned shards=0;
 while(std::cin>>len>>ds>>n){
  std::vector<Range> old,exact;
  uint64_t payload=0;
  for(uint64_t i=0;i<n;++i){uint64_t a,b,hi;assert(std::cin>>a>>b);assert(a<b&&b<=len&&page_up(b,P,hi));payload+=b-a;uint64_t lo=a/P*P;
    for(auto* v:{&old,&exact}){bool strict=v==&exact;if(v->empty()||!join(v->back().begin,v->back().end,lo,hi,16ull<<30,strict))v->push_back({lo,hi});else v->back().end=std::max(v->back().end,hi);}}
  auto bytes=[](const std::vector<Range>&v){uint64_t n=0;for(auto r:v)n+=r.end-r.begin;return n;};
  assert(uncovered(ds,len,P,exact,out));for(auto x:out)for(auto y:exact)assert(x.end<=y.begin||x.begin>=y.end);
  assert(bytes(exact)>=payload&&bytes(old)>=bytes(exact));
  std::cout<<"shard="<<shards++<<" tensors="<<n<<" old_chunks="<<old.size()<<" exact_chunks="<<exact.size()<<" old_bytes="<<bytes(old)<<" exact_bytes="<<bytes(exact)<<" release_candidates="<<bytes(out)<<" capacity_delta="<<bytes(old)-bytes(exact)<<"\n";
 }
 std::cout<<"range tests PASS (20000 randomized complement cases, "<<shards<<" real header geometry cases)\n";
}
