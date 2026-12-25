// Static prefill resource contract. Not a scheduler or an authorization API.
// Caller serializes bank reservation, FIFO eligibility, release under existing
// run_multi_rid mutex and provides real RID + Q8Cohort generation.
#pragma once
#include "nc_prefill_registry.hpp"
namespace ncprefill {
// Bounded metadata for waiting on a workspace only; no thread, worker,
// request queue or CV. Existing dispatcher m/cv serializes this exact set.
class ChunkWaiters {
    struct Waiter {p1::Ticket t;uint64_t order;};
    std::array<std::optional<Waiter>,4> slots_{};
    uint64_t next_=0;
public:
    bool enqueue(p1::Ticket t,bool active){
        if(!active||t.slot>=4||!t.rid||!t.generation||!t.chunk||slots_[t.slot]||next_==UINT64_MAX)return false;
        slots_[t.slot]=Waiter{t,++next_};return true;
    }
    bool oldest(p1::Ticket t)const{
        if(t.slot>=4||!slots_[t.slot]||slots_[t.slot]->t!=t)return false;
        const auto n=slots_[t.slot]->order;
        for(const auto& w:slots_)if(w&&w->order<n)return false;
        return true;
    }
    bool remove_exact(p1::Ticket t){
        if(t.slot>=4||!slots_[t.slot]||slots_[t.slot]->t!=t)return false;
        slots_[t.slot].reset();return true;
    }
    bool waiting(unsigned slot)const{return slot<4&&bool(slots_[slot]);}
    std::optional<p1::Ticket> current(unsigned slot)const{return waiting(slot)?std::optional(slots_[slot]->t):std::nullopt;}
};
enum class PrefillStage { Main, MtpTail, FinalCopy };
struct ChunkShape {
 uint32_t pos,rows,total,first_cell,end,tail_pos,tail_rows; uint64_t tail_offset,copy_offset;
 bool image,spec,last,save_h;
 bool operator==(const ChunkShape&)const=default;
};
inline std::optional<ChunkShape> prefill_chunk(uint32_t pos,uint32_t rows,uint32_t total,
      bool spec,uint32_t first_cell,bool image){
 if(!rows||rows>2048||!total||total>=kMaxCtx-1||pos>=total||rows>total-pos||
    first_cell>=total||(!spec&&first_cell)||(spec&&image))return {};
 bool last=pos+rows==total;uint32_t end=last?pos+rows-1:pos+rows;
 uint32_t tail_pos=spec&&end>first_cell?std::max(pos,first_cell):0;
 uint32_t tail_rows=spec&&end>first_cell?end-tail_pos:0;
 uint64_t tail_offset=tail_rows?uint64_t(tail_pos-pos)*3072*4:0;
 return ChunkShape{pos,rows,total,first_cell,end,tail_pos,tail_rows,tail_offset,
       last&&spec?uint64_t(rows-1)*3072*4:0,image,spec,last,spec&&(end>first_cell||last)};
}
struct StageReceipt {
 PrefillStage stage;uintptr_t cb; p1::Fence fence;
 uint32_t pos,rows; Identity src,dst;uint64_t src_offset,dst_offset; Identity idsm{};
 bool operator==(const StageReceipt&) const=default;
};
struct ChunkProof {
 ChunkShape shape{};
 Identity ids,hfinp,hm,hrows,idsm; // actual full bank/private identities frozen at bind
 p1::Ticket ticket; uint64_t full_identity;
 std::array<StageReceipt,3> received{};unsigned count=0;
 bool invalid=false;
 bool compatible()const{
    const auto canonical=prefill_chunk(shape.pos,shape.rows,shape.total,shape.spec,shape.first_cell,shape.image);
    if(!canonical||*canonical!=shape||shape.rows<=kPrivateRows||shape.rows>2048||!ticket.rid||!ticket.generation||!ticket.chunk||ticket.slot>=4||
       !full_identity||!valid(ids)||!valid(hfinp)||!valid(hm)||!valid(hrows)||!valid(idsm))return false;
    if(uint64_t(shape.rows)*3072*4>hfinp.bytes||uint64_t(shape.rows)*4>ids.bytes||uint64_t(shape.tail_rows)*4>idsm.bytes||
       uint64_t(shape.tail_rows)*3072*4>hm.bytes||hrows.bytes<3072*4)return false;
    if(shape.tail_rows&&(shape.tail_offset>hfinp.bytes||uint64_t(shape.tail_rows)*3072*4>hfinp.bytes-shape.tail_offset))return false;
    if(shape.spec&&shape.last&&(shape.copy_offset>hfinp.bytes||3072*4>hfinp.bytes-shape.copy_offset))return false;
    return true;
 }
 unsigned expected_count()const{return 1+unsigned(shape.tail_rows!=0)+unsigned(shape.spec&&shape.last);}
 bool record(StageReceipt r){
    if(invalid||!compatible()||count>=expected_count()||!r.cb||r.fence!=p1::Fence::Complete){
       invalid=true;return false;
    }
    for(unsigned i=0;i<count;i++)if(received[i].cb==r.cb){invalid=true;return false;}
    StageReceipt exp{};
    if(count==0){
       exp={PrefillStage::Main,r.cb,p1::Fence::Complete,shape.pos,shape.rows,
           shape.image?Identity{}:ids,shape.save_h?hfinp:Identity{},0,0};
    }else if(count==1&&shape.tail_rows){
       exp={PrefillStage::MtpTail,r.cb,p1::Fence::Complete,shape.tail_pos,shape.tail_rows,
            hfinp,hm,shape.tail_offset,0,idsm};
    }else{
       exp={PrefillStage::FinalCopy,r.cb,p1::Fence::Complete,shape.pos+shape.rows-1,1,
            hfinp,hrows,shape.copy_offset,0};
    }
    if(r!=exp){invalid=true;return false;}
    received[count++]=r;return true;
 }
 bool complete()const{return !invalid&&compatible()&&count==expected_count();}
};
inline std::optional<ChunkProof> begin_chunk(const Registry& registry,const p1::Pool& pool,unsigned cell,
     p1::Ticket t,const ChunkShape& plan,const BankRecord& small,const BankRecord& full){
 if(plan.rows<=kPrivateRows||!validate_binding(registry,pool,cell,t,small,full)||full.layout.rows<plan.rows||
    !registry.slots[t.slot].geometry.mtp)return {};
 // Shape is created by prefill_chunk. Native wrapper verifies actual original
 // request positions and stage arguments rather than trusting caller values.
 const auto& per=registry.slots[t.slot].permanent;
 ChunkProof proof{plan,per.main[0],full.fields[size_t(Field::HFINP)],full.fields[size_t(Field::HM)],
                  per.mtp[0],per.mtp[2],t,full.identity};
 if(!proof.compatible())return {};
 return proof;
}
inline bool release_chunk(p1::Pool& pool,unsigned cell,p1::Ticket t,const ChunkProof& proof,
       uint64_t event,bool same_request,bool restored_private,bool no_native_refs){
 // Only exact lease can change the bank state. A late STOP/old-generation
 // caller must not poison a DIFFERENT current lease.
 if(cell>=4||pool.at(cell).state!=p1::State::Leased||!pool.at(cell).lease||*pool.at(cell).lease!=t)return false;
 if(proof.ticket!=t||proof.full_identity!=pool.at(cell).identity||!same_request||!proof.complete()||
    !restored_private||!no_native_refs){
     (void)pool.release(cell,t,p1::Fence::Unknown,event,false);return false;
 }
 return pool.release(cell,t,p1::Fence::Complete,event,true);
}
} // namespace ncprefill
