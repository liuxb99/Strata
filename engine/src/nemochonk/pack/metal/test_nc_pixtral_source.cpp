// Host-only, actual GGUF metadata and ordinary PNG fixture. No weights or Metal device.
// Usage: test_nc_pixtral_source MMPROJ.gguf ordinary.png
#include "nc_pixtral_forward.hpp"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#include "../../../../third_party/stb/stb_image.h"
#include <cassert>
#include <cstdio>
#include <numeric>

using namespace strata::nemochonk;
int main(int argc,char**argv) {
    if(argc==3 && std::string_view(argv[1])=="--reject") {
        NcPixtralSource src; std::string err;
        if(src.open_header(argv[2],err)) {std::fprintf(stderr,"FAIL accepted invalid source\n");return 4;}
        std::printf("PASS rejected: %s\n",err.c_str());return 0;
    }
    if(argc!=3) {std::fprintf(stderr,"usage: %s MMPROJ.gguf PNG\n",argv[0]);return 2;}
    NcPixtralSource src;
    std::string err;
    if(!src.open_header(argv[1],err)){std::fprintf(stderr,"%s\n",err.c_str());return 3;}
    std::map<uint32_t,uint64_t> count,bytes;
    for(auto& [k,t]:src.header().tensors()){++count[t.gguf_type];bytes[t.gguf_type]+=t.nbytes;}
    const uint32_t matrix_type=src.q8()?8:30;
    assert(count[0]==65 && count[matrix_type]==212 && count.size()==2);
    assert(bytes[0]==72445952 && bytes[matrix_type]==(src.q8()?1754726400ull:3303014400ull));
    NcPixtralLinearPlan lp;
    const auto& t=*src.header().find("v.blk.0.ffn_up.weight");
    assert(nc_pixtral_linear_plan(t,36,128,32<<20,lp,err));
    assert(lp.k==2048&&lp.n==6144&&lp.tile_n==128&&lp.raw_tile_bytes==(src.q8()?278528u:524288u)&&lp.weight_tile_bytes==1048576);
    assert(!nc_pixtral_linear_plan(t,36,128,1<<20,lp,err));
    assert(!nc_pixtral_linear_plan(t,36,0,32<<20,lp,err));
    uint8_t bf[8]={0x80,0x3f,0x00,0xc0,0x00,0x00,0x01,0x00};
    float fp[4]={};
    assert(nc_pixtral_expand_bf16_tile(bf,fp));
    assert(fp[0]==1&&fp[1]==-2&&fp[2]==0&&fp[3]==std::ldexp(1.0f,-133));
    assert(!nc_pixtral_expand_bf16_tile(std::span<const uint8_t>(bf,7),fp));
    NcPixtralGeometry g;
    assert(nc_pixtral_geometry(600,300,g,err)&&g.width==616&&g.height==308&&g.merged_count==242&&g.image_embeddings==252&&g.prompt_positions==253);
    NcPixtralForwardPlan pp;
    assert(nc_pixtral_forward_plan(g,600,300,512ull<<20,pp,err)&&pp.required==314663040);
    assert(!nc_pixtral_forward_plan(g,600,300,256ull<<20,pp,err));
    auto seq=nc_pixtral_sequence(g);
    assert(seq.size()==253&&seq[22]==-1&&seq[23]==22&&seq.back()==-2);
    assert(std::count(seq.begin(),seq.end(),-1)==10&&std::count(seq.begin(),seq.end(),-2)==1);
    assert(nc_pixtral_geometry(64,64,g,err)&&g.width==84&&g.height==84&&g.merged_count==9&&g.image_embeddings==11&&g.prompt_positions==12);
    assert(nc_pixtral_geometry(1540,1540,g,err)&&g.merged_count==3025&&g.image_embeddings==3079&&g.prompt_positions==3080);
    assert(nc_pixtral_geometry(1,10000,g,err)&&g.width==28&&g.height==1540);
    assert(!nc_pixtral_geometry(0,100,g,err));
    assert(!nc_pixtral_geometry(10000,10000,g,err));
    std::vector<uint8_t> constant(64*64*3);
    for(size_t i=0;i<constant.size();++i)constant[i]=i%3==0?17:(i%3==1?101:229);
    std::vector<float> chw;
    assert(nc_pixtral_preprocess(src,constant.data(),constant.size(),64,64,g,chw,err));
    auto cfg=src.config();
    for(int c=0;c<3;++c)for(size_t i=0;i<size_t(g.width*g.height);++i)
        assert(std::abs(chw[size_t(c)*g.width*g.height+i]-(constant[c]/255.0f-cfg.image_mean[c])/cfg.image_std[c])<2e-5f);
    assert(!nc_pixtral_preprocess(src,constant.data(),constant.size()-1,64,64,g,chw,err));

    // Real encoded ordinary fixture, no remote input or GPU initialization.
    int w=0,h=0,ch=0;
    assert(stbi_info(argv[2],&w,&h,&ch));
    assert(nc_pixtral_geometry(w,h,g,err));
    auto* rgb=stbi_load(argv[2],&w,&h,&ch,3);
    assert(rgb);
    assert(nc_pixtral_preprocess(src,rgb,size_t(w)*h*3,w,h,g,chw,err));
    stbi_image_free(rgb);
    assert(chw.size()==size_t(3*g.width*g.height));
    assert(std::all_of(chw.begin(),chw.end(),[](float x){return std::isfinite(x);}));

    // Shared official 2D-RoPE: row angle 1, column angle 10000^(-2/128).
    constexpr int hd=128;
    std::vector<float> cos(4*hd),sin(4*hd),rot(4*hd,0.0f);
    for(int n=0;n<4;++n){rot[n*hd]=1;rot[n*hd+64]=1;}
    nc_mmproj_build_2d_rope(2,2,hd,cfg.rope_freq_base,cos.data(),sin.data());
    nc_mmproj_apply_2d_rope(rot.data(),4,1,hd,cos.data(),sin.data());
    assert(rot[0]==1 && rot[1]==0 && rot[64]==1 && rot[65]==0);
    assert(rot[hd]==1 && rot[hd+1]==0);
    assert(std::abs(rot[hd+64]-std::cos(1/std::pow(10000.0f,2.0f/128)))<1e-6);
    assert(std::abs(rot[2*hd+1]-std::sin(1.0f))<1e-6 && rot[2*hd+64]==1);
    for(int n=0;n<4;++n){double norm=0;for(int d=0;d<hd;++d)norm+=rot[n*hd+d]*rot[n*hd+d];assert(std::abs(norm-2)<1e-6);}
    std::printf("PASS real metadata 277 tensors F32=65/%s=212 (%llu/%llu B); PNG %dx%d -> %dx%d patch=%u merged=%u embeds=%u prompt=%u; geometry/normalization/2D-RoPE and malformed size controls PASS\n",
        src.q8()?"Q8_0":"BF16",(unsigned long long)bytes[0],(unsigned long long)bytes[matrix_type],w,h,g.width,g.height,g.patch_count,g.merged_count,g.image_embeddings,g.prompt_positions);
}
