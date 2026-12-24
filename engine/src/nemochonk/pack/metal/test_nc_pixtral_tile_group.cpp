// Native CPU-only contract test. No model path, no device.
#include "nc_pixtral_forward.hpp"
#include <cassert>
#include <cstdio>
#include <array>
using namespace strata::nemochonk;
int main(){
    std::string err;uint32_t value=0;
    assert(nc_pixtral_group_config(nullptr,nullptr,value,err)&&value==1);
    assert(nc_pixtral_group_config("1","0",value,err)&&value==1);
    for(auto g:{"2","4","8"}){assert(!nc_pixtral_group_config(g,nullptr,value,err));assert(!nc_pixtral_group_config(g,"0",value,err));assert(nc_pixtral_group_config(g,"1",value,err)&&value==unsigned(g[0]-'0'));}
    for(auto g:{"","0","3","16","-2","02","4 ","nan"})assert(!nc_pixtral_group_config(g,"1",value,err));
    for(unsigned n:{1u,31u,127u,128u,129u,257u,1024u,2000u,5476u,12100u})for(unsigned g:{1u,2u,4u,8u}){
        auto plan=nc_pixtral_tile_group_plan(n,g);assert(plan&&plan->tile_count==(n+127)/128&&plan->score_bytes==uint64_t(std::min(n,128u))*n*4);
        assert(plan->output_bytes==uint64_t(std::min(n,g*128u))*128*4);
        assert(plan->extra_workspace_reserve==uint64_t(plan->max_tiles-1)*(64ull<<20));
        unsigned p=0,tiles=0,commands=0;std::vector<bool> seen(n,false);
        while(p<n){auto s=nc_pixtral_tile_group_span(n,g,p);assert(s&&s->first==p&&s->rows>0&&s->tiles<=g&&s->rows<=plan->max_rows);
            for(unsigned local=0;local<s->rows;local+=128){unsigned m=std::min(128u,s->rows-local);assert(uint64_t(local+m)*128*4<=plan->output_bytes);for(unsigned i=0;i<m;++i){assert(!seen[p+local+i]);seen[p+local+i]=true;}++tiles;}
            p+=s->rows;++commands;}
        assert(p==n&&tiles==plan->tile_count&&commands==plan->commands_per_head&&std::all_of(seen.begin(),seen.end(),[](bool b){return b;}));
        assert(!nc_pixtral_tile_group_span(n,g,n));assert(!nc_pixtral_tile_group_span(n,g,1));
        printf("N=%u group=%u tiles=%u CB_per_head=%u extra_output=%llu reserve_extra=%llu\n",n,g,tiles,commands,(unsigned long long)plan->extra_output_bytes,(unsigned long long)plan->extra_workspace_reserve);
    }
    assert(!nc_pixtral_tile_group_plan(0,1)&&!nc_pixtral_tile_group_plan(12101,1)&&!nc_pixtral_tile_group_plan(1024,3));
    using O=NcPixtralGroupOutcome;assert(nc_pixtral_group_outcome(true,0,false)==O::Publish);assert(nc_pixtral_group_outcome(true,0,true)==O::Cancelled);
    for(uint32_t f:{1u,2u,3u})for(bool c:{false,true})assert(nc_pixtral_group_outcome(true,f,c)==O::Error);
    for(bool c:{false,true})assert(nc_pixtral_group_outcome(false,0,c)==O::Error);
    NcPixtralGeometry geom;assert(nc_pixtral_geometry(600,300,geom,err));NcPixtralForwardPlan base;assert(nc_pixtral_forward_plan(geom,600,300,512ull<<20,base,err)&&base.required==314663040);
    for(unsigned g:{2u,4u,8u}){NcPixtralForwardPlan plan;assert(nc_pixtral_forward_plan(geom,600,300,2ull<<30,plan,err,g));
        assert(plan.required==base.required+plan.group_extra_output+plan.group_extra_workspace_reserve);
        assert(nc_pixtral_forward_plan(geom,600,300,plan.required,plan,err,g));const auto required=plan.required;assert(!nc_pixtral_forward_plan(geom,600,300,required-1,plan,err,g));
    }
    for(auto wh:std::array<std::pair<int,int>,4>{{{448,448},{560,700},{1024,1024},{1540,1540}}}){
        assert(nc_pixtral_geometry(wh.first,wh.second,geom,err));for(unsigned g:{1u,2u,4u,8u}){NcPixtralForwardPlan plan;assert(nc_pixtral_forward_plan(geom,wh.first,wh.second,4ull<<30,plan,err,g));auto t=nc_pixtral_tile_group_plan(geom.patch_count,g);assert(t);
            printf("IMAGE=%dx%d N=%u group=%u expected_vision_CB=%u staging_required=%llu\n",wh.first,wh.second,geom.patch_count,g,5360+16*30*t->commands_per_head,(unsigned long long)plan.required);
        }
    }
    puts("PASS CPU tile groups exact cover, bounds, env opt-in, sticky fault/cancel classification, budget; GPU NOT_VERIFIED");
}
