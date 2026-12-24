#include "nc_q8_cohort_fixture.hpp"
#include <cassert>
#include <cstdio>
using namespace ncq8fixture;
int main(){
    GemvP p{ROWS,K,K,ROWS,4,0,Q8,0};
    auto s=sizes(p);assert(s&&s->w==3342336&&s->x==49152&&s->y==16384);
    assert(spans(p,s->w,s->x,s->y));assert(!spans(p,s->w-1,s->x,s->y));assert(!spans(p,s->w,s->x-1,s->y));assert(!spans(p,s->w,s->x,s->y-1));
    for(auto v:{0u,1u,3u,257u}){auto q=p;q.K=v;assert(!sizes(q));}
    for(auto v:{0u,1u,1023u}){auto q=p;q.rows=v;assert(!sizes(q));}
    auto q=p;q.M=5;assert(!sizes(q));q=p;q.ldx=K-4;assert(!sizes(q));q=p;q.ldy=ROWS-1;assert(!sizes(q));q=p;q.code=0;assert(!sizes(q));q=p;q.acc=1;assert(!sizes(q));q=p;q.pad=1;assert(!sizes(q));
    std::array<unsigned,4> a{1,0,3,2};assert(unique_rows(a));a={1,0,3,1};assert(!unique_rows(a));a={1,0,3,4};assert(!unique_rows(a));
    auto w=weights();std::array<std::vector<float>,4> y;
    for(unsigned i=0;i<4;++i){auto x=input(i);for(unsigned r=0;r<ROWS;++r)y[i].push_back(oracle(w,x,r));}
    for(unsigned i=0;i<4;++i)for(unsigned j=i+1;j<4;++j)assert(y[i]!=y[j]); // wrong-row negative control
    for(auto v:y[3])assert(v==0);assert(argmax(y[3])==0);
    // Use the already repaired V2 ABI rather than interpreting a logical row as actual GPU offset.
    const ncslot::KvLayout kv{ncslot::KvFormat::Q4_0,144,144,256};
    const ncslot::Geometry g{4,262144,32,kv};auto layout=ncslot::arena_layout(g);
    assert(layout&&layout->k_slot_stride==37748736&&layout->v_slot_stride==37748736&&layout->indexer_slot_stride==67108864);
    puts("PASS CPU Q8 fixture geometry, bounds, independent oracle, negative swap and Q4 V2 layout; GPU NOT_VERIFIED");
}
