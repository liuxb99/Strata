#include "grid_contract.hpp"
#include <cassert>
#include <cstdio>
using namespace grid;
int main(){
    unsigned layouts=0, exhaustive=0;
    for(uint32_t T=1;T<=8;T++)for(uint32_t U=1;U<=10*T;U++)for(auto s0:actual)
      for(uint32_t tail:{0u,1u,7u,8u,9u,s0.share_rows}){
        Stage s{s0.rows,s0.R,tail};auto p=plan(T,U,s,false);assert(p&&p->indirect.x==p->total&&p->indirect.y==1&&p->indirect.z==1);
        // Compare every routed output row and every shared output row.
        // Old direct upper-bound mapping, skip invalid routed groups.
        const uint32_t old_boundary=T*10*p->per;
        // Every grid validates arithmetic; full row bijection covers smallest,
        // midpoint, largest U per T on actual dimensions. Tail mapping every U.
        assert(map(0,0,*p,s).kind==Kind::Routed);
        auto final=map(p->routed-1,3,*p,s);assert(final.group==U-1&&final.row+final.count==s.rows);
        if(tail){auto first=map(p->routed,0,*p,s);assert(first.kind==Kind::Shared&&first.row==0);}
        std::vector<uint8_t> tail_seen(tail);
        for(uint32_t tg=p->routed;tg<p->total;tg++)for(uint32_t sg=0;sg<4;sg++){
            auto m=map(tg,sg,*p,s);if(m.kind!=Kind::Inert){assert(m.kind==Kind::Shared&&m.row+m.count<=tail);for(uint32_t j=0;j<m.count;j++)assert(tail_seen[m.row+j]++==0);}
        }
        for(auto v:tail_seen)assert(v==1);
        ++layouts;
        if(tail!=s0.share_rows||!(U==1||U==T*5||U==T*10))continue;
        std::vector<uint8_t> routed(U*s.rows),shared(tail);
        for(uint32_t tg=0;tg<p->total;tg++)for(uint32_t sg=0;sg<4;sg++){
            auto m=map(tg,sg,*p,s);if(m.kind==Kind::Inert)continue;
            const uint32_t old_tg=tg<p->routed?tg:tg-p->routed+old_boundary;
            if(m.kind==Kind::Routed){
                assert(old_tg/p->per==m.group&&((old_tg%p->per)*4+sg)*s.R==m.row);
                for(uint32_t j=0;j<m.count;j++)assert(routed[m.group*s.rows+m.row+j]++==0);
            }else{
                assert(((old_tg-old_boundary)*4+sg)*2==m.row);
                for(uint32_t j=0;j<m.count;j++)assert(shared[m.row+j]++==0);
            }
        }
        for(auto x:routed)assert(x==1);
        for(auto x:shared)assert(x==1);
        assert(map(p->total,0,*p,s).kind==Kind::Inert);
        assert(map(0,0,*p,s,true).kind==Kind::Inert);
        ++exhaustive;
      }
    assert(!plan(8,0,actual[0],false)&&!plan(8,81,actual[0],false)&&!plan(8,80,actual[0],true));
    assert(!plan(9,80,actual[0],false)&&!plan(8,80,{UINT32_MAX,UINT32_MAX,UINT32_MAX},false));
    auto corrupt=*plan(8,80,actual[0],false);corrupt.per=0;assert(map(0,0,corrupt,actual[0]).kind==Kind::Inert);
    corrupt=*plan(8,80,actual[0],false);corrupt.total=UINT32_MAX;assert(map(0,0,corrupt,actual[0]).kind==Kind::Inert);
    corrupt=*plan(8,80,actual[0],false);corrupt.indirect.y=2;assert(map(0,0,corrupt,actual[0]).kind==Kind::Inert);
    std::vector<uint32_t> ids;std::vector<Group> g;
    for(uint32_t i=0;i<80;i++){ids.push_back(i%10); if(i<10)g.push_back({i,0,{}});}
    for(uint32_t i=0;i<40;i++){auto& x=g[i%10];x.q[x.count++]=i;}
    for(uint32_t i=40;i<50;i++)g.push_back({i%10,0,{}});
    for(uint32_t i=40;i<80;i++){auto&x=g[10+i%10];x.q[x.count++]=i;}
    assert(valid(ids,g,8));auto wrong=g;wrong[0].q[0]=wrong[0].q[1];assert(!valid(ids,wrong,8));
    wrong=g;std::swap(wrong[0],wrong[1]);assert(!valid(ids,wrong,8));
    wrong=g;wrong[0].expert=512;assert(!valid(ids,wrong,8));
    wrong=g;wrong[0].count=5;assert(!valid(ids,wrong,8));
    wrong=g;wrong.pop_back();assert(!valid(ids,wrong,8));
    ids[0]=512;assert(!valid(ids,g,8));
    printf("PASS %u grid shapes, %u exhaustive direct/indirect grid row bijections incl shared tails + spill/error/overflow guards\n",layouts,exhaustive);
}
