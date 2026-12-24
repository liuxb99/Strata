// Standalone host address/shape planner; no Metal or model files.
#pragma once
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>
namespace k1 {
struct GemvP{uint32_t rows,K,ldx,ldy,M,acc,code,pad;};
struct MJob{uint32_t w_lo,w_hi,rows,K,code,xsel,y_off,ldy,tile0,pad0,pad1,pad2;};
struct MultiP6{uint32_t njobs,M,ldx0,ldx1;MJob jobs[6];};
static_assert(sizeof(GemvP)==32&&sizeof(MJob)==48&&sizeof(MultiP6)==304);
constexpr uint32_t Q8=40;
constexpr bool width(uint32_t m,uint32_t rl){return m>=1&&m<=8&&(rl==2||rl==4||rl==8);}
inline bool span_bytes(uint64_t base,uint64_t rows,uint64_t stride,uint64_t count,uint64_t capacity,uint64_t elem=4){
 if(!rows||!count||stride<count||base>capacity||!elem||base%elem)return false;
 // Bound via division before multiplying, no overflow.
 uint64_t cap=(capacity-base)/elem;
 return count<=cap&&(rows-1)<=((cap-count)/stride);
}
inline bool qbytes(uint32_t rows,uint32_t K,uint64_t& out){
 if(!rows||!K||(K&255u))return false;
 const uint64_t stride=(uint64_t(K)/32u)*34u;
 if(rows>UINT64_MAX/stride)return false; out=uint64_t(rows)*stride;return true;
}
inline uint32_t ceil_tiles(uint32_t rows,uint32_t rl){return uint32_t((uint64_t(rows)+4u*rl-1)/(4u*rl));}
struct Shape{uint32_t rows,K,ldx,ldy,M,acc,pad;uint64_t woff,xoff,yoff,wcap,xcap,ycap;};
struct Plan{GemvP p;uint32_t groups;std::string symbol;};
inline std::optional<Plan> gemv(Shape a,uint32_t rl){
 uint64_t wb;
 if(!width(a.M,rl)||a.acc>1||a.pad>1||a.woff%2||a.xoff%16||a.yoff%4||a.ldx%4||
    !qbytes(a.rows,a.K,wb)||a.woff>a.wcap||wb>a.wcap-a.woff||
    !span_bytes(a.xoff,a.M,a.ldx,a.K,a.xcap)||!span_bytes(a.yoff,a.M,a.ldy,a.rows,a.ycap))return {};
 auto tiles=ceil_tiles(a.rows,rl);
 // GPU uses uint for tile-to-row arithmetic; fail closed beyond its range.
 if(uint64_t(tiles)*4u*rl>UINT32_MAX)return {};
 return Plan{{a.rows,a.K,a.ldx,a.ldy,a.M,a.acc,Q8,a.pad},tiles,"nc_gemv_q8_rb"+std::to_string(rl)+"_m"+std::to_string(a.M)};
}
struct Part{uint64_t weightOffset;uint32_t rows,K,xsel,yoff,ldy;};
struct MultiPlan{MultiP6 p;uint32_t groups;std::string symbol;};
inline std::optional<MultiPlan> multi(std::span<const Part> jobs,uint32_t M,uint32_t rl,uint32_t ldx0,uint32_t ldx1,
 uint64_t wcap,uint64_t x0cap,uint64_t x1cap,uint64_t ycap){
 if(!width(M,rl)||jobs.empty()||jobs.size()>6||ldx0%4||ldx1%4)return {};
 MultiPlan m{};m.p.njobs=uint32_t(jobs.size());m.p.M=M;m.p.ldx0=ldx0;m.p.ldx1=ldx1;
 uint64_t tiles=0;
 for(size_t j=0;j<jobs.size();j++){
  const Part& a=jobs[j];uint64_t wb;
  if(a.xsel>1||a.weightOffset%2||!qbytes(a.rows,a.K,wb)||a.weightOffset>wcap||wb>wcap-a.weightOffset||
     a.yoff>a.ldy||a.rows>a.ldy-a.yoff||
     !span_bytes(0,M,a.xsel?ldx1:ldx0,a.K,a.xsel?x1cap:x0cap)||
     !span_bytes(uint64_t(a.yoff)*4,M,a.ldy,a.rows,ycap))return {};
  // Conservative common output row stride; require disjoint row intervals.
  for(size_t i=0;i<j;i++){const auto& old=jobs[i];if(a.ldy!=old.ldy|| (a.yoff<uint64_t(old.yoff)+old.rows&&old.yoff<uint64_t(a.yoff)+a.rows))return {};}
  uint32_t n=ceil_tiles(a.rows,rl);if(uint64_t(n)*4*rl>UINT32_MAX||tiles+n>UINT32_MAX)return {};
  m.p.jobs[j]={uint32_t(a.weightOffset),uint32_t(a.weightOffset>>32),a.rows,a.K,Q8,a.xsel,a.yoff,a.ldy,uint32_t(tiles),0,0,0};tiles+=n;
 }
 m.groups=uint32_t(tiles);m.symbol="nc_multi_gemv6_q8_rb"+std::to_string(rl)+"_m"+std::to_string(M);return m;
}
} // namespace k1
