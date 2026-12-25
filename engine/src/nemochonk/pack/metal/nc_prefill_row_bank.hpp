// Research-only P1 row-bank candidate. No default engine call sites.
#pragma once
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>
#include <algorithm>
#include <cstddef>
#include <string_view>

namespace ncprefill {
constexpr uint32_t kPrivateRows=16,kMaxCtx=262144;
// Exact subset of existing NC_SLOT_MAIN/MTP allocation expressions.
// Do not add permanent private state (KV/index, REC/CONV, histories,
// HROWS, IDS/IDSM, ring, logits, sampler, proxy, Vision).
#define NC_PREFILL_MAIN_ROW(F) \
 F(Sa,T*3*3072*4) F(Sb,T*3*3072*4) F(X,T*3072*4) F(XH,T*3072*4) F(XS,T*3072*4) \
 F(PROJ,T*18528*4) F(CO,T*16896*4) F(QN,T*24*128*4) F(KN,T*24*3*128*4) F(BETA,T*72*4) \
 F(DECAY,T*24*4) F(OG,T*1536*4) F(U,T*1536*4) F(UH,T*1536*4) F(UPD,T*3072*4) \
 F(QB,T*4096*4) F(KB,T*256*4) F(VB,T*256*4) F(IKR,T*128*4) F(QIN,T*3072*4) F(QI,T*512*4) \
 F(WI,T*4*4) F(SEL,T*2048*4) F(SCORES,uint64_t(bq)*ctx*4) F(ATT,T*4096*4) F(ATTH,T*4096*4) \
 F(RL,T*512*4) F(IDX,T*10*4) F(WGT,T*10*4) F(ZIN,T*768*4) F(ZINH,T*768*4) \
 F(HQ,(T*10+8)*4096*4) F(AQ,(T*10+8)*4096*4) F(AHQ,(T*10+8)*4096*4) F(YQ,T*10*768*4) \
 F(AQH,(T*10+8)*4096*2) F(AHQH,(T*10+8)*4096*2) F(ZN,T*768*4) F(XSH,T*3072*4) F(ZNH,T*768*4) \
 F(UPD2,T*3072*4) F(HD,T*12288*4) F(HDH,T*12288*4) F(SH,T*4096*4) F(SHH,T*4096*4) \
 F(MTILES,(512+T*10)*16) F(MORD,T*10*4) F(QKV,T*(4096+256+256+128)*4) F(MOEF,T*(512+768)*4) F(QIW,T*(512+4)*4)
#define NC_PREFILL_MTP_ROW(F) \
 F(PAIR,T*6144*4) F(PAIRH,T*6144*4) F(U0,T*3072*4) F(U1,T*3072*4) F(HM,T*3072*4) F(HFINP,T*3072*4)
#define NC_PREFILL_MPS_ROW(F) \
 F(XHH,T*12288*2) F(WHH,116000000ull) F(WHF,8000000ull)
#define NC_PREFILL_FIELD_ENUM(name,bytes) name,
enum class Field : size_t {
 NC_PREFILL_MAIN_ROW(NC_PREFILL_FIELD_ENUM)
 NC_PREFILL_MTP_ROW(NC_PREFILL_FIELD_ENUM)
 NC_PREFILL_MPS_ROW(NC_PREFILL_FIELD_ENUM)
 Count
};
#undef NC_PREFILL_FIELD_ENUM
constexpr size_t kCount=size_t(Field::Count);
inline std::optional<Field> field_named(std::string_view name){
#define NC_FIELD_NAME(field,expr) if(name==#field)return Field::field;
 NC_PREFILL_MAIN_ROW(NC_FIELD_NAME)
 NC_PREFILL_MTP_ROW(NC_FIELD_NAME)
 NC_PREFILL_MPS_ROW(NC_FIELD_NAME)
#undef NC_FIELD_NAME
 return {};
}
using Sizes=std::array<uint64_t,kCount>;
struct Layout {
 uint32_t rows,physical_context,scores_bq;
 bool mtp,mps,mps_enabled;
 uint32_t mps_min_m;
 Sizes bytes{};
 bool operator==(const Layout&)const=default;
};
// Keep the original TMAX configured; row-bank tier is a separate internal
// capacity. Physical context never substitutes logical request length.
inline std::optional<Layout> layout(uint32_t rows,uint32_t ctx,bool mtp,
    bool mps,uint32_t mps_min_m){
 if(rows<kPrivateRows||rows>4096||!ctx||ctx>kMaxCtx||
    (mps&&mps_min_m<128))return {};
 const uint64_t T=rows;
 const uint32_t bq=uint32_t(std::max<uint64_t>(1,std::min<uint64_t>({T,256,(256ull<<20)/std::max<uint64_t>(1,uint64_t(ctx)*4)})));
 Layout out{rows,ctx,bq,mtp,mps&&rows>=mps_min_m,mps,mps_min_m,{}};
#define NC_PREFILL_SIZE(name,expr) out.bytes[size_t(Field::name)]=expr;
 NC_PREFILL_MAIN_ROW(NC_PREFILL_SIZE)
 if(mtp){NC_PREFILL_MTP_ROW(NC_PREFILL_SIZE)}
 if(out.mps){NC_PREFILL_MPS_ROW(NC_PREFILL_SIZE)}
#undef NC_PREFILL_SIZE
 return out;
}
inline bool canonical(const Layout& l){
 const auto wanted=layout(l.rows,l.physical_context,l.mtp,l.mps_enabled,l.mps_min_m);
 return wanted&&*wanted==l;
}
inline std::optional<uint64_t> charged(const Layout& l,uint64_t page){
 if(!canonical(l)||!page||(page&(page-1)))return {};
 uint64_t sum=0;
 for(auto n:l.bytes){
   if(n>UINT64_MAX-(page-1))return {};
   const uint64_t round=(n+page-1)&~(page-1);
   if(sum>UINT64_MAX-round)return {};
   sum+=round;
 }
 return sum;
}
// Actual MTLBuffer identity+shared host backing range expected. CPU fixtures
// use synthetic identities only and cannot establish Metal physical residency.
struct Identity {
 uintptr_t object=0,base=0;
 uint64_t bytes=0;
 bool operator==(const Identity&)const=default;
};
using Inventory=std::vector<Identity>;
constexpr bool valid(Identity a){return a.object&&a.base&&a.bytes&&a.bytes<=UINTPTR_MAX-a.base;}
constexpr bool disjoint(Identity a,Identity b){
 return valid(a)&&valid(b)&&a.object!=b.object&&
   (a.base+a.bytes<=b.base||b.base+b.bytes<=a.base);
}
inline bool audit(const Inventory& own,const Inventory& excluded){
 for(size_t i=0;i<own.size();i++){
   if(!valid(own[i]))return false;
   for(size_t j=0;j<i;j++)if(!disjoint(own[i],own[j]))return false;
   for(auto x:excluded)if(!disjoint(own[i],x))return false;
 }
 return true;
}
template<class Handle> struct Bank {
 Layout geometry;
 std::array<Handle,kCount> handle{};
 std::array<Identity,kCount> ids{};
 Inventory inventory()const{
   Inventory out;for(auto x:ids)if(x.object)out.push_back(x);return out;
 }
};
// Caller owns actual allocation policy/rollback. Factory only asks for exact
// logical byte lengths; no weight or permanent state allocations. A partial
// result is not returned: Handle must be strong RAII and alloc callback must
// not retain/publish resources (e.g. residency set) until complete audit passes.
template<class Handle,class Alloc,class Describe>
std::optional<Bank<Handle>> allocate_bank(const Layout& l,const Inventory& excluded,
    Alloc&& alloc,Describe&& describe){
 if(!canonical(l))return {};
 Bank<Handle> out{l};
 for(size_t i=0;i<kCount;i++){
   if(!l.bytes[i])continue;
   out.handle[i]=alloc(Field(i),l.bytes[i]);
   out.ids[i]=describe(out.handle[i]);
   if(!valid(out.ids[i])||out.ids[i].bytes!=l.bytes[i])return {};
 }
 if(!audit(out.inventory(),excluded))return {};
 return out;
}
// Recheck actual descriptors; a bank with a replaced/missing native handle is
// not accepted even if the cached inventory originally passed.
template<class Handle,class Describe>
bool recapture(const Bank<Handle>& b,const Inventory& excluded,Describe&& describe){
 if(!canonical(b.geometry))return false;
 for(size_t i=0;i<kCount;i++){
    const auto v=describe(b.handle[i]);
    if(v!=b.ids[i]||v.bytes!=b.geometry.bytes[i])return false;
    if(!b.geometry.bytes[i]&&v.object)return false;
 }
 return audit(b.inventory(),excluded);
}
} // namespace ncprefill
