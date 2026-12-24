#pragma once
#include <array>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <vector>
namespace cohort {
enum class Phase {Plain,Prefill,Draft,Verify};
enum class Fence {Complete,Error,Unknown};
enum class Result {Bypass,Rejected,Ready,Invalidated,Poisoned,Committed};
struct Identity {
 uintptr_t owner{}, weight{};
 uint64_t offset{}, length{};
 uint32_t rows{},cols{},code{};
 bool fwht{}, exact{},acc{},pad{};
 bool operator==(const Identity& o) const {
  return owner==o.owner&&weight==o.weight&&offset==o.offset&&length==o.length&&rows==o.rows&&cols==o.cols&&code==o.code&&fwht==o.fwht&&exact==o.exact&&acc==o.acc&&pad==o.pad;
 }
};
struct Row {
 unsigned slot{}; uint64_t lease{}; uint32_t pos{};
 Identity id{};
 uintptr_t input{}, output{};
 uint64_t inoff{},outoff{},inlen{},outlen{};
 Phase phase{Phase::Plain}; Fence prefix{Fence::Complete}; bool cancelled{};
};
inline bool same_request(const Row&a,const Row&b) {
 return a.slot==b.slot&&a.lease==b.lease&&a.pos==b.pos&&a.id==b.id&&a.input==b.input&&a.output==b.output&&a.inoff==b.inoff&&a.outoff==b.outoff&&a.inlen==b.inlen&&a.outlen==b.outlen&&b.phase==Phase::Plain&&b.prefix==Fence::Complete&&!b.cancelled;
}
inline bool span_ok(uint64_t off,uint64_t n,uint64_t len) {return off<=len&&n<=len-off;}
inline Result validate(bool enabled,const std::vector<Row>& rs,uint32_t q8,uint64_t budget) {
 if(!enabled||rs.size()==1)return Result::Bypass;
 if(rs.size()<2||rs.size()>4)return Result::Rejected;
 auto w=rs[0].id;
 if(!w.owner||!w.weight||w.code!=q8||!w.rows||w.rows%2||!w.cols||w.cols%256||!w.exact||w.acc||w.pad)return Result::Rejected;
 uint64_t rb=uint64_t(w.cols/32)*34;
 if(w.rows>UINT64_MAX/rb||!span_ok(w.offset,rb*w.rows,w.length))return Result::Rejected;
 uint64_t ib=uint64_t(w.cols)*4,ob=uint64_t(w.rows)*4;
 if((ib+ob)*rs.size()>budget)return Result::Rejected;
 unsigned used=0;
 std::vector<uintptr_t> writable;
 for(const auto&r:rs) {
  if(r.slot>=4||!r.lease||r.pos>=262144||(used&(1u<<r.slot))||!(r.id==w)||r.phase!=Phase::Plain||r.prefix!=Fence::Complete||r.cancelled||!r.input||!r.output||r.input==r.output||r.input==w.weight||r.output==w.weight||!span_ok(r.inoff,ib,r.inlen)||!span_ok(r.outoff,ob,r.outlen)||r.inoff%16||r.outoff%8)return Result::Rejected;
  for(auto h:writable)if(h==r.input||h==r.output)return Result::Rejected;
  writable.push_back(r.input);writable.push_back(r.output);used|=1u<<r.slot;
 }
 return Result::Ready;
}
// One-shot token; terminal errors never authorize retry of advanced prefix.
struct Transaction {
 std::vector<Row> rows;
 Result state{Result::Ready};
 Result resolve(Fence f,const std::vector<Row>& live) {
  if(state!=Result::Ready)return Result::Rejected;
  if(f==Fence::Unknown)return state=Result::Poisoned;
  if(f==Fence::Error||live.size()!=rows.size())return state=Result::Invalidated;
  unsigned used=0;
  for(auto&a:rows){bool found=false;for(auto&b:live){if(same_request(a,b)&&!(used&(1u<<b.slot))){found=true;used|=1u<<b.slot;break;}}if(!found)return state=Result::Invalidated;}
  return state=Result::Committed;
 }
};
}
