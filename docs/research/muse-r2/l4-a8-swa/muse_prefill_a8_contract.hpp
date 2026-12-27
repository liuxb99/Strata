// L4 research prototype, no production call sites. Original native GGUF layout,
// activation-only quantization is EXPLICIT and numerically different.
// Independent implementation inspired by oMLX PR6672 stage-sharing and PR6771 spans.
// No MLX code or converted checkpoint. Uses existing Strata row codec helpers.
#pragma once
#include "glimmer_host_dequant.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>
namespace strata::glimmer::research {
enum class Pass { prefill, decode, verify, lm_head };
inline bool wants_a8(bool requested, Pass pass, int tokens, bool native_int8_tensor,
                      int qtype, int width) noexcept {
    return requested && pass==Pass::prefill && native_int8_tensor && tokens>=128 &&
      width>0 && ((qtype==8 && width%32==0) ||
                 ((qtype==12 || qtype==14) && width%256==0));
}
struct StageA { std::vector<int8_t> code; std::vector<double> scale; };
inline StageA stage_a(std::span<const float> x) {
    if(x.empty() || x.size()%32 || x.size()>1u<<20) throw std::invalid_argument("A8 width");
    StageA a; a.code.resize(x.size()); a.scale.resize(x.size()/32);
    for(size_t g=0;g<a.scale.size();++g) {
        double mx=0;
        for(size_t i=0;i<32;i++) {
            float v=x[g*32+i];
            if(!std::isfinite(v)) throw std::invalid_argument("A8 nonfinite");
            mx=std::max(mx,std::abs(double(v)));
        }
        a.scale[g]=mx/127.0;
        if(mx==0) continue;
        for(size_t i=0;i<32;i++) {
            auto q=std::lround(double(x[g*32+i])/a.scale[g]);
            a.code[g*32+i]=static_cast<int8_t>(std::clamp(q,-127L,127L));
        }
    }
    return a;
}
// Exact packed checkpoint weight codes; use constant read-only span. A8 scale
// block32 is an explicit approximation to X. FP64 accumulation is an oracle,
// not GPU implementation/speed proof. Every 32 (Q8/Q4),16 (Q6) partial dot int32.
inline double dot_a8(int qt, std::span<const uint8_t> w, const StageA& x) {
    const size_t n=x.code.size();
    if(n==0 || n>1u<<20 || n%32 || x.scale.size()!=n/32)
        throw std::invalid_argument("A8 shape");
    for(double s:x.scale) if(!std::isfinite(s)||s<0) throw std::invalid_argument("A8 scale");
    for(int8_t c:x.code) if(c==-128) throw std::invalid_argument("A8 code");
    const size_t bsz=qt==8?32:256, bytes=qt==8?34:qt==12?144:qt==14?210:0;
    if(!bytes || n%bsz || w.size()!=n/bsz*bytes) throw std::invalid_argument("GGUF shape");
    double out=0;
    auto finite_fp16=[](const uint8_t*p) {
      float d=fp16_bits_to_f32(rd_u16_le(p));
      if(!std::isfinite(d)) throw std::invalid_argument("GGUF nonfinite scale");
      return double(d);
    };
    for(size_t b=0;b<n/bsz;b++){
      const uint8_t* p=w.data()+b*bytes;
      const int8_t* a=x.code.data()+b*bsz;
      if(qt==8){
        double d=finite_fp16(p); int32_t acc=0;
        for(int i=0;i<32;i++) {int v=p[2+i]; if(v>=128)v-=256; acc+=int(a[i])*v;}
        out+=d*x.scale[b]*acc;
      }else if(qt==12){
        double d=finite_fp16(p), dm=finite_fp16(p+2);
        for(int g=0;g<8;g++){
          uint8_t sc=0,mn=0;decode_k4_scale_min(g,p+4,sc,mn);
          int32_t acc=0,sum=0;
          for(int i=0;i<32;i++){
            int q=(g%2==0)?(p[16+(g/2)*32+i]&15):(p[16+(g/2)*32+i]>>4);
            int ai=a[g*32+i];acc+=q*ai;sum+=ai;
          }
          out+=x.scale[b*8+g]*(d*double(sc)*acc-dm*double(mn)*sum);
        }
      }else{
        double d=finite_fp16(p+208);
        for(int half=0;half<2;half++){
          const uint8_t* lo=p+half*64,*hi=p+128+half*32;
          for(int lane=0;lane<4;lane++) for(int h=0;h<2;h++){
            int32_t acc=0; const size_t offset=half*128+lane*32+h*16;
            for(int j=0;j<16;j++){
              int i=h*16+j; uint8_t l=lo[i+32*(lane%2)];
              int code=(lane<2?(l&15):(l>>4))|(((hi[i]>>(lane*2))&3)<<4);
              acc+=(code-32)*int(a[offset+j]);
            }
            int sc=p[192+half*8+lane*2+h];if(sc>=128)sc-=256;
            out+=x.scale[(b*256+offset)/32]*d*sc*acc;
          }
        }
      }
    }
    if(!std::isfinite(out)) throw std::overflow_error("A8 result");
    return out;
}
struct Span { int64_t begin,end; };
inline Span span_row(int64_t pos0, int64_t row, int64_t count,
                     int64_t window, bool causal) {
    if(pos0<0||count<=0||row<0||row>=count||window<0||
       pos0>262144||count>262144-pos0) throw std::invalid_argument("span bounds");
    const int64_t end=causal?pos0+row+1:pos0;
    return {window?std::max<int64_t>(0,end-window):0,end};
}
// Existing ring writers store the whole chunk before attention. Require
// earliest allowed key survives the last row's write; global never wraps.
inline bool safe_ring(int64_t window,int64_t chunk,int64_t cap) noexcept {
    return window>0&&window<=262144&&chunk>0&&chunk<=262144&&cap>=window+chunk-1&&cap<=524288;
}
inline int64_t phys(int64_t p,int64_t cap,int64_t slot,int64_t slots) {
    if(p<0||p>=262144||cap<=0||cap>524288||slot<0||slot>=slots||slots<1||slots>64)
      throw std::invalid_argument("ring index");
    return slot*cap+p%cap;
}
} // namespace
