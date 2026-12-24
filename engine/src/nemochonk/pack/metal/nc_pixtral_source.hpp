// NemoChonk GGUF Pixtral source and request planning; host only, no GPU initialization.
#pragma once
#include "../../nc_mmproj_common.hpp"
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace strata::nemochonk {

struct NcPixtralTensorSpec { std::vector<int64_t> dims; uint32_t type; };

inline std::map<std::string, NcPixtralTensorSpec> nc_pixtral_tensor_specs() {
    std::map<std::string, NcPixtralTensorSpec> s;
    auto add = [&](std::string n, std::initializer_list<int64_t> dims, uint32_t type) {
        s.emplace(std::move(n), NcPixtralTensorSpec{dims, type});
    };
    // Shape order is GGUF fastest dimension first. Exactly the existing 95B Pixtral companion.
    add("v.patch_embd.weight", {14,14,3,2048}, 0);
    add("v.pre_ln.weight", {2048}, 0);
    add("mm.input_norm.weight", {2048}, 0);
    add("mm.patch_merger.weight", {8192,2048}, 0);
    add("v.token_embd.img_break", {3072}, 0);
    add("mm.1.weight", {2048,3072}, 30);
    add("mm.2.weight", {3072,3072}, 30);
    for (int i=0; i<30; ++i) {
        const auto p="v.blk."+std::to_string(i);
        add(p+".ln1.weight",{2048},0); add(p+".ln2.weight",{2048},0);
        for (const auto* n : {".attn_q.weight",".attn_k.weight",".attn_v.weight",".attn_out.weight"})
            add(p+n,{2048,2048},30);
        for (const auto* n : {".ffn_gate.weight",".ffn_up.weight"})
            add(p+n,{2048,6144},30);
        add(p+".ffn_down.weight",{6144,2048},30);
    }
    return s;
}

inline bool nc_pixtral_validate(const NcGgufDir& gg, NcMmprojConfig& cfg, std::string& err) {
    auto required_int = [&](const char* name, int64_t value) {
        const auto* v=gg.get_meta(name);
        if (!v || (v->type!=4 && v->type!=5 && v->type!=10 && v->type!=11) || v->as_i64(-1)!=value) {
            err=std::string("Pixtral missing/unsupported metadata: ")+name; return false;
        }
        return true;
    };
    const auto* arch=gg.get_meta("general.architecture");
    const auto* projector=gg.get_meta("clip.projector_type");
    if (!arch || arch->type!=8 || arch->str!="clip" ||
        !projector || projector->type!=8 || projector->str!="pixtral") {
        err="Pixtral requires clip/pixtral GGUF"; return false;
    }
    if (!required_int("clip.vision.projection_dim",3072) ||
        !required_int("clip.vision.embedding_length",2048) ||
        !required_int("clip.vision.feed_forward_length",6144) ||
        !required_int("clip.vision.block_count",30) ||
        !required_int("clip.vision.attention.head_count",16) ||
        !required_int("clip.vision.patch_size",14) ||
        !required_int("clip.vision.spatial_merge_size",2) ||
        !required_int("clip.vision.image_size",1540) ||
        !required_int("clip.vision.preproc_image_size",1540)) return false;
    for (const auto* k:{"clip.vision.attention.layer_norm_epsilon","clip.rope.freq_base"}) {
        const auto* v=gg.get_meta(k);
        if (!v || (v->type!=6 && v->type!=12) || !std::isfinite(v->f64) || v->f64<=0) {
            err=std::string("Pixtral invalid scalar metadata: ")+k; return false;
        }
    }
    const auto* silu=gg.get_meta("clip.use_silu");
    if (!silu || silu->type!=7 || !silu->b) {err="Pixtral requires SwiGLU";return false;}
    for (const auto* k:{"clip.vision.image_mean","clip.vision.image_std"}) {
        const auto* v=gg.get_meta(k);
        if (!v || v->type!=9 || v->arr_f64.size()!=3) {err=std::string("Pixtral missing normalization: ")+k;return false;}
        for(double x:v->arr_f64) if (!std::isfinite(x) || (std::string_view(k).ends_with("std") && x<=0)) {
            err=std::string("Pixtral invalid normalization: ")+k;return false;
        }
    }
    if (!parse_mmproj_config(gg,cfg,err)) return false;
    if (!std::isfinite(cfg.norm_eps) || cfg.norm_eps<=0 || !std::isfinite(cfg.rope_freq_base) ||
        cfg.rope_freq_base<=1) { err="Pixtral invalid FP32 norm or RoPE scalar";return false; }
    for(int c=0;c<3;++c) if(!std::isfinite(cfg.image_mean[c]) || !std::isfinite(cfg.image_std[c]) ||
        cfg.image_std[c]<=0){err="Pixtral invalid FP32 normalization";return false;}

    const auto spec=nc_pixtral_tensor_specs();
    if (gg.shard_paths().size()!=1 || gg.tensors().size()!=spec.size()) {
        err="Pixtral tensor count or shard count mismatch"; return false;
    }
    struct Span {uint64_t start,end;std::string name;};
    std::vector<Span> spans;
    uint32_t matrix_type=UINT32_MAX;
    for (const auto& [name,s]:spec) {
        const auto* t=gg.find(name);
        uint64_t elements=1;
        for(auto dim:s.dims)elements*=uint64_t(dim); // fixed audited dimensions
        const bool allowed=t&&(t->gguf_type==s.type||(s.type==30&&t->gguf_type==8&&s.dims.size()==2&&s.dims[0]%32==0));
        if(allowed&&s.type==30){
            if(matrix_type==UINT32_MAX)matrix_type=t->gguf_type;
            if(matrix_type!=t->gguf_type){err="Pixtral mixed BF16/Q8 matrices are not validated";return false;}
        }
        const uint64_t bytes=!allowed?0:t->gguf_type==8?(elements/32)*34:elements*(s.type==0?4:2);
        if (!allowed || t->dims!=s.dims || t->nbytes!=bytes ||
            t->shard_idx!=0 || t->file_offset>UINT64_MAX-bytes) {
            err="Pixtral missing/shape/type/size mismatch: "+name;return false;
        }
        spans.push_back({t->file_offset,t->file_offset+bytes,name});
    }
    std::sort(spans.begin(),spans.end(),[](const auto& a,const auto& b){return a.start<b.start;});
    for(size_t i=1;i<spans.size();++i) if(spans[i].start<spans[i-1].end) {
        err="Pixtral overlapping tensors: "+spans[i-1].name+" and "+spans[i].name;return false;
    }
    return true;
}

class NcPixtralSource {
    NcGgufDir gg_;
    NcMmprojConfig cfg_;
    bool ready_=false;
public:
    bool open_header(const std::string& path,std::string& err) {
        ready_=false;
        if (!gg_.open(path,err,true)) return false;
        if (!nc_pixtral_validate(gg_,cfg_,err)) {gg_.close();return false;}
        ready_=true; return true;
    }
    const NcMmprojConfig& config() const {return cfg_;}
    const NcGgufDir& header() const {return gg_;}
    bool ready() const {return ready_;}
    bool q8() const {const auto* t=gg_.find("mm.1.weight");return ready_&&t&&t->gguf_type==8;}
};

struct NcPixtralGeometry {
    int width=0,height=0,patch_rows=0,patch_cols=0,merged_rows=0,merged_cols=0;
    uint32_t patch_count=0, merged_count=0, image_embeddings=0, prompt_positions=0;
};

// Actual GGUF path uses nearest-even std::nearbyint (unlike NCX pack's std::round).
// Refuse an altered FP rounding mode so the geometry predicts the shared preprocessing exactly.
inline bool nc_pixtral_geometry(int w,int h,NcPixtralGeometry& g,std::string& err) {
    if (w<=0 || h<=0 || uint64_t(w)*uint64_t(h)>64000000 || std::fegetround()!=FE_TONEAREST) {
        err="Pixtral rejects invalid/>64MP image or non-default FP rounding";return false;
    }
    const NcMmprojConfig cfg; // dimensions fixed by validated schema
    nc_mmproj_resize_dims(w,h,cfg,g.width,g.height);
    g.patch_rows=g.height/14;g.patch_cols=g.width/14;
    g.merged_rows=g.height/28;g.merged_cols=g.width/28;
    g.patch_count=uint32_t(g.patch_rows*g.patch_cols);
    g.merged_count=uint32_t(g.merged_rows*g.merged_cols);
    // Original GGUF's learned img_break embedding between scanlines; one final text [IMG_END].
    g.image_embeddings=g.merged_count+uint32_t(g.merged_rows-1);
    g.prompt_positions=g.image_embeddings+1;
    return true;
}

// row >= 0 is a projected patch embedding; -1 is the learned GGUF img_break embedding;
// -2 is the language-model [IMG_END] token (13), NOT a projected embedding.
inline std::vector<int> nc_pixtral_sequence(const NcPixtralGeometry& g) {
    std::vector<int> positions; positions.reserve(g.prompt_positions);
    for(int r=0;r<g.merged_rows;++r) {
        for(int c=0;c<g.merged_cols;++c) positions.push_back(r*g.merged_cols+c);
        if(r+1<g.merged_rows) positions.push_back(-1);
    }
    positions.push_back(-2);
    return positions;
}

inline bool nc_pixtral_preprocess(const NcPixtralSource& src,const uint8_t* rgb,size_t bytes,
                                 int w,int h,NcPixtralGeometry& g,std::vector<float>& chw,std::string& err) {
    if(!src.ready() || !rgb) {err="Pixtral needs validated header and RGB";return false;}
    if(!nc_pixtral_geometry(w,h,g,err))return false;
    if(bytes!=size_t(w)*size_t(h)*3) {err="Pixtral RGB byte count mismatch";return false;}
    int dw=0,dh=0;
    nc_mmproj_preprocess_rgb(rgb,w,h,src.config(),dw,dh,chw);
    if(dw!=g.width || dh!=g.height) {err="Pixtral preprocessing geometry mismatch";return false;}
    return true;
}

} // namespace strata::nemochonk
