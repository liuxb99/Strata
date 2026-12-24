#include "nc_r81_f1_multi_plan.hpp"
#include <cassert>
#include <cstdio>
#include <vector>
using namespace r81f1;
using U=uint32_t;
std::vector<Job> jobs(const std::vector<U>& rows,const std::vector<U>& cols,U M,bool same_lds){
    std::vector<Job> a;uint64_t wo=0;U y=0,total=0;
    for(U r:rows)total+=r;
    for(U i=0;i<rows.size();i++){
        U ld=same_lds?total:rows[i]+i+1;
        a.push_back({wo,rows[i],cols[i],40,i%2,y,ld,0});
        wo+=uint64_t(rows[i])*cols[i]/32*34;
        y+=same_lds?rows[i]:M*ld;
    }
    return a;
}
int main(){
    unsigned cases=0;
    for(U M=1;M<=8;M++)for(bool packed:{false,true})for(auto rows:{std::vector<U>{3072,9216,4608,1536,24,72},std::vector<U>{4096,256,256,128},std::vector<U>{512,768},std::vector<U>{3,9,1,17,7,2}}){
        std::vector<U> cols(rows.size(),3072);auto js=jobs(rows,cols,M,packed);
        Buffers b{1ull<<32,1ull<<24,1ull<<24,1ull<<27,32,64,3072,3072,false};
        auto p=plan(js,M,b);assert(p);
        U expected_tiles=0;std::vector<std::vector<U>> seen;
        for(U i=0;i<js.size();i++){assert(p->tile0[i]==expected_tiles);expected_tiles+=(rows[i]+7)/8;seen.emplace_back(rows[i],0);}
        assert(p->tiles==expected_tiles);
        for(U tg=0;tg<p->tiles;tg++)for(U sg=0;sg<4;sg++){
            U j=0;for(U i=1;i<js.size();i++)if(tg>=p->tile0[i])j=i;
            U r=((tg-p->tile0[j])*4+sg)*2;
            if(r<rows[j])assert(seen[j][r]++==0);
            if(r+1<rows[j])assert(seen[j][r+1]++==0);
        }
        for(auto&v:seen)for(U x:v)assert(x==1);
        auto bad=js;bad[0].code=37;assert(!plan(bad,M,b));bad=js;bad[0].act=1;assert(!plan(bad,M,b));
        bad=js;bad[0].weight_offset=b.weight-2;assert(!plan(bad,M,b));
        bad=js;bad[0].K=3071;assert(!plan(bad,M,b));bad=js;bad[0].xsel=2;assert(!plan(bad,M,b));
        bad=js;bad[1].yoff=0;assert(!plan(bad,M,b));
        auto bb=b;bb.y_alias=true;assert(!plan(js,M,bb));bb=b;bb.ldx1=256;assert(!plan(js,M,bb));bb=b;bb.x0off=4;assert(!plan(js,M,bb));bb=b;bb.ldx0=3073;assert(!plan(js,M,bb));
        ++cases;
    }
    printf("PASS %u Q8 multi binding/row bijections GDP/DSA/MoE + odd tails all M1..8, mixed/act/alias/bounds rejects; CPU only\n",cases);
}
