// Host-only group budget and deterministic CPU FP64 assembly oracle.
#include "nc_pixtral_forward.hpp"
#include <cassert>
#include <cstdio>
#include <cmath>
#include <array>
using namespace strata::nemochonk;
int main(){
    uint32_t g=0;std::string err;assert(nc_pixtral_linear_group_config(nullptr,g,err)&&g==1);
    for(const char* s:{"1","2","4","8"})assert(nc_pixtral_linear_group_config(s,g,err)&&g==unsigned(s[0]-'0'));
    for(const char* s:{"","0","3","16","02","2 ","nan"})assert(!nc_pixtral_linear_group_config(s,g,err));
    for(unsigned n:{1u,127u,128u,129u,257u,1025u,8192u})for(unsigned group:{1u,2u,4u,8u}){
        auto p=nc_pixtral_linear_group_plan(12100,8192,n,128,group);assert(p);
        std::vector<bool> seen(n,false);unsigned first=0,tiles=0,commands=0;
        while(first<n){auto span=nc_pixtral_linear_group_span(n,128,group,first);assert(span&&span->tiles<=p->slots);
            for(unsigned j=0;j<span->tiles;++j){unsigned b=first+j*128,t=std::min(128u,n-b);assert(b+t<=n);for(unsigned r=b;r<b+t;++r){assert(!seen[r]);seen[r]=true;}++tiles;}
            first+=span->columns;++commands;}
        assert(first==n&&tiles==p->tiles&&commands==p->commands&&std::all_of(seen.begin(),seen.end(),[](bool x){return x;}));
        assert(p->extra_bytes==uint64_t(p->slots-1)*std::min(n,128u)*(8192ull+12100)*4);
        assert(p->workspace_reserve==uint64_t(p->slots-1)*(64ull<<20));assert(!nc_pixtral_linear_group_span(n,128,group,n));
    }
    for(unsigned group:{0u,3u,16u})assert(!nc_pixtral_linear_group_plan(2,2,2,128,group));
    assert(!nc_pixtral_linear_group_plan(12101,2,2,128,1));assert(!nc_pixtral_linear_group_plan(2,8193,2,128,1));
    assert(!nc_pixtral_linear_group_publish(false,false,true)&&!nc_pixtral_linear_group_publish(true,true,true)&&!nc_pixtral_linear_group_publish(true,false,false)&&nc_pixtral_linear_group_publish(true,false,true));
    constexpr unsigned m=7,k=64,n=257,tile=128;
    std::vector<float> a(m*k),w(n*k);std::vector<uint8_t> raw(n*k*2);
    for(unsigned i=0;i<a.size();++i)a[i]=float(int((i*19+i/11)%63)-31)/32.0f;
    for(unsigned i=0;i<w.size();++i){w[i]=float(int((i*11+i/17)%31)-15)/16.0f;const uint16_t b=nc_dq::f32_to_bf16_rn(w[i]);raw[i*2]=uint8_t(b);raw[i*2+1]=uint8_t(b>>8);}
    std::vector<double> truth(m*n,0);for(unsigned r=0;r<m;++r)for(unsigned c=0;c<n;++c)for(unsigned d=0;d<k;++d)truth[r*n+c]+=double(a[r*k+d])*w[c*k+d];
    for(unsigned type:{0u,30u})for(unsigned group:{1u,2u,4u,8u}){
        GgufTensorInfo info{};info.dims={k,n};info.gguf_type=type;info.nbytes=uint64_t(n)*k*(type==30?2:4);
        NcPixtralLinearPlan plan;assert(nc_pixtral_linear_plan(info,m,tile,1ull<<30,plan,err,group));const auto budget=plan.staging_upper_bytes;
        assert(nc_pixtral_linear_plan(info,m,tile,budget,plan,err,group));assert(!nc_pixtral_linear_plan(info,m,tile,budget-1,plan,err,group));
        // Simulate only the exact tile addressing/assembly on CPU, not GPU MPS.
        std::vector<float> result(m*n,NAN);for(unsigned start=0;start<n;){auto span=nc_pixtral_linear_group_span(n,tile,group,start);assert(span);
            for(unsigned j=0;j<span->tiles;++j){unsigned first=start+j*tile,cols=std::min(tile,n-first);std::vector<float> wt(cols*k);
                if(type==30)assert(nc_pixtral_expand_bf16_tile({raw.data()+size_t(first)*k*2,size_t(cols)*k*2},wt));else std::copy_n(w.data()+size_t(first)*k,cols*k,wt.data());
                for(unsigned r=0;r<m;++r)for(unsigned c=0;c<cols;++c){double sum=0;for(unsigned d=0;d<k;++d)sum+=double(a[r*k+d])*wt[c*k+d];result[r*n+first+c]=float(sum);}}
            start+=span->columns;}
        for(unsigned i=0;i<truth.size();++i)assert(std::isfinite(result[i])&&double(result[i])==truth[i]);
        auto wrong=result;std::swap(wrong[0],wrong[128]);assert(wrong!=result);
        printf("type=%u group=%u FP64 assembly exactly correct %zu values; budget=%llu\n",type,group,result.size(),(unsigned long long)budget);
    }
    NcPixtralGeometry geom;assert(nc_pixtral_geometry(600,300,geom,err));NcPixtralForwardPlan base;assert(nc_pixtral_forward_plan(geom,600,300,512ull<<20,base,err)&&base.required==314663040);
    for(auto wh:std::array<std::pair<int,int>,4>{{{448,448},{560,700},{1024,1024},{1540,1540}}}){
        assert(nc_pixtral_geometry(wh.first,wh.second,geom,err));NcPixtralForwardPlan b;assert(nc_pixtral_forward_plan(geom,wh.first,wh.second,4ull<<30,b,err));
        for(unsigned group:{1u,2u,4u,8u}){NcPixtralForwardPlan p;assert(nc_pixtral_forward_plan(geom,wh.first,wh.second,4ull<<30,p,err,group));assert(p.required==b.required+p.linear_group_extra_bytes+p.linear_group_workspace_reserve);
            auto required=p.required;assert(!nc_pixtral_forward_plan(geom,wh.first,wh.second,required-1,p,err,group));
            unsigned attn_gpu=480*((geom.patch_count+127)/128);printf("IMAGE=%dx%d group=%u GPU-softmax static CB=%u linear_CB=%u extra_staging=%llu reserve=%llu budget=%llu\n",wh.first,wh.second,group,attn_gpu+5360/group,5360/group,(unsigned long long)p.linear_group_extra_bytes,(unsigned long long)p.linear_group_workspace_reserve,(unsigned long long)p.required);}
    }
    puts("PASS CPU linear bounds, group offsets, BF16 and F32 exact FP64 assembly, cancellation/fence classification and staging budgets; GPU NOT_VERIFIED");
}
