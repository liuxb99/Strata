// metal/src/gpu/runtime.cpp - include/strata/gpu/runtime.hpp on Metal (metal-cpp).  Skeleton of MAC-PLAN Phase 1.
//
// Memory model (measured on the M5 Max, phaseA-tests/mac-design.md):
//   - every allocation is one MTLBuffer, storageModeShared, hazard tracking untracked (the engine orders its own work
//     on streams, as on CUDA); the "device pointer" handed to the host code is the buffer's gpuAddress, which differs
//     from contents() on Apple GPUs, so host code that wrongly dereferences a device pointer faults instead of
//     silently working.  host_view() is the sanctioned CPU view.
//   - all buffers sit in one MTLResidencySet attached to every queue, so kernels may take raw gpuAddress pointers.
// Streams: a command queue + the open command buffer + the open compute encoder + a shared-event timeline.  Work is
// committed at event records, synchronizations, host functions and every kFlushEvery dispatches.
// Graphs: begin_capture switches the stream to recording; dispatch/copy/memset/event ops are kept as data and
// re-encoded by graph_launch (encoding measured at ~0.17 us per dispatch on the M5 Max).
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <execinfo.h>
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"

#include <sys/sysctl.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::gpu {

namespace {

constexpr int kFlushEvery = 4096;   // dispatches per command buffer before an automatic commit

struct Alloc {
    MTL::Buffer* buf = nullptr;
    uint64_t gpu = 0;
    uint8_t* cpu = nullptr;
    size_t bytes = 0;
    bool host = false;   // from host_alloc (the host code holds the CPU address)
    bool purged = false; // purge_device_allocations: its memory given back (any later copy is an error)
    AllocationOwner owner{};
    uint64_t owner_id=0;
    struct Span { size_t lo, hi; };
    std::vector<Span> kv_spans;
    OwnerAccessTotals access{};
    std::chrono::steady_clock::time_point last_observed{};
};

struct Op {
    enum Kind { Dispatch, Copy, Fill, Record, Wait } kind = Dispatch;
    MTL::ComputePipelineState* pipe = nullptr;
    uint8_t args[256];
    size_t arg_bytes = 0;
    std::vector<uint8_t> big_args;
    metal::Grid groups, threads;
    size_t tg_bytes = 0;
    void* dst = nullptr;
    const void* src = nullptr;
    size_t bytes = 0;
    int value = 0;
    Event ev = nullptr;
};

}  // namespace

struct EventImpl {
    MTL::SharedEvent* ev = nullptr;   // the recording stream's timeline
    uint64_t value = 0;               // 0: never recorded (complete, as a fresh CUDA event)
};

struct GraphImpl {
    std::vector<Op> ops;
};
struct GraphExecImpl {
    std::vector<Op> ops;
};

struct StreamImpl {
    MTL::CommandQueue* q = nullptr;
    MTL::CommandBuffer* cb = nullptr;
    MTL::ComputeCommandEncoder* enc = nullptr;
    MTL::SharedEvent* tl = nullptr;
    uint64_t submitted = 0;   // the timeline value the last committed command buffer signals
    int pending = 0;          // dispatches in the open command buffer
    GraphImpl* rec = nullptr;
};

namespace {

struct Runtime {
    MTL::Device* dev = nullptr;
    MTL::ResidencySet* rs = nullptr;
    std::mutex mu;
    std::map<uint64_t, Alloc> by_gpu;   // gpuAddress -> allocation
    std::map<uintptr_t, uint64_t> by_cpu;   // contents() -> gpuAddress
    StreamImpl* legacy = nullptr;
    std::map<std::string, MTL::ComputePipelineState*> pipes;
    std::map<std::string, MTL::Library*> libs;
    metal::Stats stats;
    uint64_t raw_dispatches=0, raw_candidate_dispatches=0, rejected_span_regs=0;
    struct ExpertRootEpoch { size_t bytes; bool purged; OwnerAccessTotals access; };
    bool expert_epoch_valid=false;
    uint64_t expert_root_events=0, expert_epoch_events=0;
    std::map<uint64_t, ExpertRootEpoch> expert_epoch;
};

Runtime& rt() {
    static Runtime* r = [] {
        auto* x = new Runtime;
        x->dev = MTL::CreateSystemDefaultDevice();
        NS::Error* e = nullptr;
        MTL::ResidencySetDescriptor* d = MTL::ResidencySetDescriptor::alloc()->init();
        x->rs = x->dev->newResidencySet(d, &e);
        d->release();
        return x;
    }();
    return *r;
}

thread_local AllocationOwner current_owner{};
std::atomic<uint64_t> owner_seq{0};
void owner_event(const char* action, const Alloc& a, Runtime& r) {
    if (!a.owner_id) return;
    if(a.owner.role==AllocationRole::expert_cache)++r.expert_root_events;
    // No raw addresses or request data; currentAllocatedSize is Metal-device total,
    // not the physical footprint or the sum of this allocator's logical roots.
    std::fprintf(stderr,"strata ownertrace: action=%s id=%llu role=%u slot=%d bytes=%llu purged=%d device_allocated=%llu\n",
        action,(unsigned long long)a.owner_id,(unsigned)a.owner.role,a.owner.slot,
        (unsigned long long)a.bytes,(int)a.purged,(unsigned long long)r.dev->currentAllocatedSize());
}
thread_local Error t_last = kSuccess;
Error fail(Error e) {
    if (e != kSuccess && e != kNotReady) t_last = e;
    return e;
}

StreamImpl* make_stream() {
    auto* s = new StreamImpl;
    s->q = rt().dev->newCommandQueue();
    s->q->addResidencySet(rt().rs);
    s->tl = rt().dev->newSharedEvent();
    s->tl->setSignaledValue(0);
    return s;
}

StreamImpl* S(Stream s) {
    if (s) return s;
    Runtime& r = rt();
    std::lock_guard<std::mutex> lk(r.mu);
    if (!r.legacy) r.legacy = make_stream();
    return r.legacy;
}

/// The allocation that holds GPU address `p` (or CPU address `p` of a host allocation), with the offset into it.
const Alloc* find(const void* p, size_t* off) {
    Runtime& r = rt();
    std::lock_guard<std::mutex> lk(r.mu);
    const uint64_t a = (uint64_t) (uintptr_t) p;
    auto it = r.by_gpu.upper_bound(a);
    if (it != r.by_gpu.begin()) {
        --it;
        if (a < it->first + it->second.bytes) { *off = a - it->first; return &it->second; }
    }
    auto ic = r.by_cpu.upper_bound((uintptr_t) p);
    if (ic != r.by_cpu.begin()) {
        --ic;
        const Alloc& al = r.by_gpu[ic->second];
        if ((uintptr_t) p < ic->first + al.bytes) { *off = (uintptr_t) p - ic->first; return &al; }
    }
    return nullptr;
}

// Only trace opt-in calls. Called with Runtime::mu held, never exposes an address.
Alloc* trace_find_locked(Runtime& r,const void* p,size_t& off) {
    auto a=(uint64_t)(uintptr_t)p;
    auto it=r.by_gpu.upper_bound(a);
    if(it!=r.by_gpu.begin()){--it;if(a>=it->first && a-it->first<it->second.bytes){off=a-it->first;return &it->second;}}
    auto ic=r.by_cpu.upper_bound((uintptr_t)p);
    if(ic!=r.by_cpu.begin()){--ic;auto j=r.by_gpu.find(ic->second);
        if(j!=r.by_gpu.end() && (uintptr_t)p>=ic->first && (uintptr_t)p-ic->first<j->second.bytes){off=(uintptr_t)p-ic->first;return &j->second;}}
    return nullptr;
}
enum class OwnerAccessKind { read, write, host_view };
void owner_access_event(const void* p,size_t n,OwnerAccessKind kind) {
    if(!owner_trace_enabled() || !p) return;
    Runtime& r=rt(); std::lock_guard<std::mutex> lk(r.mu);
    size_t off=0; auto* a=trace_find_locked(r,p,off); if(!a || !a->owner_id) return;
    a->last_observed=std::chrono::steady_clock::now();
    if(kind==OwnerAccessKind::host_view) {
        for(auto sp:a->kv_spans)if(off>=sp.lo && off<sp.hi){++a->access.kv_host_views;break;}
        return;
    }
    n=std::min(n,a->bytes-off);
    if(kind==OwnerAccessKind::read)a->access.root_read_bytes+=n;else a->access.root_write_bytes+=n;
    for(auto sp:a->kv_spans) {
        auto lo=std::max(off,sp.lo),hi=std::min(off+n,sp.hi);
        if(hi>lo){if(kind==OwnerAccessKind::read)a->access.kv_read_bytes+=hi-lo;else a->access.kv_write_bytes+=hi-lo;}
    }
}
MTL::CommandBuffer* open_cb(StreamImpl* s) {
    if (!s->cb) {
        s->cb = s->q->commandBufferWithUnretainedReferences();
        s->cb->retain();
        ++rt().stats.command_buffers;
    }
    return s->cb;
}
void end_encoder(StreamImpl* s) {
    if (s->enc) { s->enc->endEncoding(); s->enc = nullptr; }
}
MTL::ComputeCommandEncoder* encoder(StreamImpl* s) {
    if (!s->enc) s->enc = open_cb(s)->computeCommandEncoder();   // serial dispatch: each dispatch sees the last
    return s->enc;
}
void flush(StreamImpl* s) {
    if (!s->cb) return;
    end_encoder(s);
    s->cb->encodeSignalEvent(s->tl, ++s->submitted);
    s->cb->commit();
    s->cb->release();
    s->cb = nullptr;
    s->pending = 0;
}
Error wait_value(MTL::SharedEvent* ev, uint64_t v) {
    while (ev->signaledValue() < v) std::this_thread::yield();
    ++rt().stats.host_syncs;
    return kSuccess;
}

void check_purged(const Alloc* a, const char* what) {
    if (a && a->purged) {
        std::fprintf(stderr, "strata metal runtime: a %s touches a device allocation of %.1f MB that was given back "
                             "(STRATA_METAL_KEEP_HOST_WEIGHTS=1 keeps it)\n", what, a->bytes / 1e6);
        void* fr[48];
        backtrace_symbols_fd(fr, backtrace(fr, 48), 2);   // which host code still reads it
        std::abort();
    }
}

Error encode_copy(StreamImpl* s, void* dst, const void* src, size_t n) {
    size_t od = 0, os = 0;
    const Alloc* ad = find(dst, &od);
    const Alloc* as = find(src, &os);
    check_purged(ad, "copy");
    check_purged(as, "copy");
    owner_access_event(dst,n,OwnerAccessKind::write);
    owner_access_event(src,n,OwnerAccessKind::read);
    if (ad && as) {   // buffer to buffer: a blit, in stream order
        end_encoder(s);
        MTL::BlitCommandEncoder* b = open_cb(s)->blitCommandEncoder();
        b->copyFromBuffer(as->buf, os, ad->buf, od, n);
        b->endEncoding();
        ++rt().stats.blits;
        return kSuccess;
    }
    // ordinary host memory on one side: the stream's earlier work must be complete first (the conservative CUDA
    // pageable-memory semantics: the call returns when the copy is done)
    flush(s);
    wait_value(s->tl, s->submitted);
    uint8_t* d = ad ? ad->cpu + od : (uint8_t*) dst;
    const uint8_t* sp = as ? as->cpu + os : (const uint8_t*) src;
    std::memcpy(d, sp, n);
    return kSuccess;
}

Error encode_fill(StreamImpl* s, void* p, int value, size_t n) {
    size_t off = 0;
    const Alloc* a = find(p, &off);
    if (!a) return fail(kErrorInvalidValue);
    check_purged(a, "fill");
    owner_access_event(p,n,OwnerAccessKind::write);
    end_encoder(s);
    MTL::BlitCommandEncoder* b = open_cb(s)->blitCommandEncoder();
    b->fillBuffer(a->buf, NS::Range::Make(off, n), (uint8_t) value);
    b->endEncoding();
    ++rt().stats.blits;
    return kSuccess;
}

Error encode_dispatch(StreamImpl* s, const Op& o) {
    if(owner_trace_enabled()){
        auto& r=rt();std::lock_guard<std::mutex> lk(r.mu);++r.raw_dispatches;
        const auto* raw=o.big_args.empty()?o.args:o.big_args.data();
        const size_t n=o.big_args.empty()?o.arg_bytes:o.big_args.size();
        // Read aligned GPU virtual address candidates. A scalar can match, and
        // indirect device pointers do not appear here; this is not a kernel access trace.
        std::map<Alloc*,bool> candidates;
        for(size_t i=0;i+sizeof(uint64_t)<=n;i+=alignof(uint64_t)){
            uint64_t v;std::memcpy(&v,raw+i,sizeof(v));
            auto it=r.by_gpu.upper_bound(v);if(it==r.by_gpu.begin())continue;
            --it;auto& a=it->second;
            if(v<it->first||v-it->first>=a.bytes||!a.owner_id)continue;
            const size_t off=v-it->first;
            auto& hit=candidates[&a];
            for(auto sp:a.kv_spans)if(off>=sp.lo&&off<sp.hi){hit=true;break;}
        }
        if(!candidates.empty())++r.raw_candidate_dispatches;
        const auto now=std::chrono::steady_clock::now();
        for(auto& c:candidates){
            ++c.first->access.candidate_dispatches;
            if(c.second)++c.first->access.candidate_kv_dispatches;
            c.first->last_observed=now;
        }
    }
    MTL::ComputeCommandEncoder* e = encoder(s);
    e->setComputePipelineState(o.pipe);
    if (o.big_args.empty()) e->setBytes(o.args, o.arg_bytes, 0);
    else e->setBytes(o.big_args.data(), o.big_args.size(), 0);
    if (o.tg_bytes) e->setThreadgroupMemoryLength(o.tg_bytes, 0);
    e->dispatchThreadgroups(MTL::Size(o.groups.x, o.groups.y, o.groups.z), MTL::Size(o.threads.x, o.threads.y, o.threads.z));
    ++rt().stats.dispatches;
    if (++s->pending >= kFlushEvery) flush(s);
    return kSuccess;
}

Error record_event(EventImpl* e, StreamImpl* s) {
    flush(s);   // CUDA submits on launch: a recorded event must become complete without a further call
    e->ev = s->tl;
    e->value = s->submitted;
    return kSuccess;
}
Error wait_event(StreamImpl* s, EventImpl* e) {
    if (!e || e->value == 0) return kSuccess;
    end_encoder(s);
    open_cb(s)->encodeWait(e->ev, e->value);
    return kSuccess;
}

Error run_op(StreamImpl* s, const Op& o) {
    switch (o.kind) {
        case Op::Dispatch: return encode_dispatch(s, o);
        case Op::Copy: return encode_copy(s, o.dst, o.src, o.bytes);
        case Op::Fill: return encode_fill(s, o.dst, o.value, o.bytes);
        case Op::Record: return record_event(o.ev, s);
        case Op::Wait: return wait_event(s, o.ev);
    }
    return kSuccess;
}

// STRATA_METAL_ALLOC_LOG=1: every allocation of 16 MB or more, with the running total (memory budgets on small Macs)
void alloc_log(const char* what, size_t n) {
    static const bool on = std::getenv("STRATA_METAL_ALLOC_LOG") != nullptr;
    static std::atomic<uint64_t> tot{0};
    const uint64_t t = tot += n;
    if (on && n >= (16u << 20)) std::fprintf(stderr, "strata metal runtime: %s %.1f MB (total %.2f GB)\n", what, n / 1e6, t / 1e9);
}

Error new_alloc(void** p, size_t bytes, bool host) {
    Runtime& r = rt();
    const size_t n = bytes ? bytes : 1;
    MTL::Buffer* b = r.dev->newBuffer(n, MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked);
    if (!b) return fail(kErrorMemoryAllocation);
    Alloc a{b, b->gpuAddress(), (uint8_t*) b->contents(), n, host};
    if (owner_trace_enabled()) { a.owner=current_owner; a.owner_id=++owner_seq; }
    alloc_log(host ? "host alloc" : "device alloc", n);
    {
        std::lock_guard<std::mutex> lk(r.mu);
        r.by_gpu[a.gpu] = a;
        r.by_cpu[(uintptr_t) a.cpu] = a.gpu;
        r.rs->addAllocation(b);
        r.rs->commit();
        owner_event("alloc",a,r);
    }
    *p = host ? (void*) a.cpu : (void*) (uintptr_t) a.gpu;
    return kSuccess;
}

Error free_alloc(void* p) {
    if (!p) return kSuccess;
    Runtime& r = rt();
    size_t off = 0;
    const Alloc* a = find(p, &off);
    if (!a || off != 0) return fail(kErrorInvalidValue);
    device_synchronize();   // as cudaFree: the GPU is done with it
    std::lock_guard<std::mutex> lk(r.mu);
    MTL::Buffer* b = a->buf;
    const uint64_t g = a->gpu;
    const Alloc receipt = *a;
    r.by_cpu.erase((uintptr_t) a->cpu);
    r.by_gpu.erase(g);
    r.rs->removeAllocation(b);
    r.rs->commit();
    b->release();
    owner_event("free",receipt,r);
    return kSuccess;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------- runtime.hpp
bool owner_trace_enabled() {
    static const bool on=[] { const char* s=std::getenv("STRATA_METAL_OWNER_TRACE"); return s && std::strcmp(s,"1")==0; }();
    return on;
}
AllocationOwner exchange_allocation_owner(AllocationOwner owner) {
    AllocationOwner old=current_owner;
    if (owner_trace_enabled()) current_owner=owner;
    return old;
}
OwnerTotals allocation_owner_totals(AllocationRole role,int slot) {
    OwnerTotals totals;
    if(!owner_trace_enabled()) return totals;
    Runtime& r=rt(); std::lock_guard<std::mutex> lk(r.mu);
    for (const auto& item:r.by_gpu) {
        const Alloc& a=item.second;
        if(a.owner.role!=role || (slot!=-1 && a.owner.slot!=slot)) continue;
        ++totals.roots; totals.logical_bytes+=a.bytes;
        if(a.purged) totals.purged_bytes+=a.bytes;
    }
    return totals;
}
bool register_owner_kv_span(const void* p,size_t n) {
    if(!owner_trace_enabled())return true;
    Runtime& r=rt();std::lock_guard<std::mutex> lk(r.mu);
    size_t off=0;auto* a=trace_find_locked(r,p,off);
    if(!a || !a->owner_id || !n || n>a->bytes-off){++r.rejected_span_regs;return false;}
    // Only tag the generic main and batch sessions. Draft/unknown must not be
    // assigned to them or counted as evidence about their unused K/V.
    if(a->owner.role!=AllocationRole::session_main && a->owner.role!=AllocationRole::session_slot)return true;
    for(auto sp:a->kv_spans){if(sp.lo==off&&sp.hi==off+n)return true;
        if(off<sp.hi&&off+n>sp.lo){++r.rejected_span_regs;return false;}}
    a->kv_spans.push_back({off,off+n});++a->access.kv_spans;a->access.kv_bytes+=n;return true;
}
static void add_access(OwnerAccessTotals& t,const OwnerAccessTotals& a){
    t.kv_spans+=a.kv_spans;t.kv_bytes+=a.kv_bytes;t.kv_read_bytes+=a.kv_read_bytes;t.kv_write_bytes+=a.kv_write_bytes;
    t.kv_host_views+=a.kv_host_views;t.root_read_bytes+=a.root_read_bytes;t.root_write_bytes+=a.root_write_bytes;
    t.candidate_dispatches+=a.candidate_dispatches;t.candidate_kv_dispatches+=a.candidate_kv_dispatches;
}
OwnerAccessTotals allocation_owner_access(AllocationRole role,int slot) {
    OwnerAccessTotals out;if(!owner_trace_enabled())return out;
    Runtime& r=rt();std::lock_guard<std::mutex> lk(r.mu);
    for(auto& p:r.by_gpu){auto& a=p.second;if(a.owner.role==role&&(slot==-1||slot==a.owner.slot))add_access(out,a.access);}return out;
}
ExpertEpoch expert_cache_epoch(const char* reason) {
    ExpertEpoch out;
    if(!owner_trace_enabled())return out;
    Runtime& r=rt();std::lock_guard<std::mutex> lk(r.mu);
    std::map<uint64_t,Runtime::ExpertRootEpoch> now;
    for(const auto& p:r.by_gpu){
        const auto& a=p.second;
        if(a.owner.role!=AllocationRole::expert_cache)continue;
        now.emplace(a.owner_id,Runtime::ExpertRootEpoch{a.bytes,a.purged,a.access});
        ++out.roots;out.logical_bytes+=a.bytes;
    }
    out.status=r.expert_epoch_valid?ExpertEpochStatus::stable:ExpertEpochStatus::baseline;
    if(r.expert_epoch_valid){
        if(now.size()!=r.expert_epoch.size() || r.expert_root_events!=r.expert_epoch_events)
            out.status=ExpertEpochStatus::root_changed;
        for(const auto& p:now){
            const auto it=r.expert_epoch.find(p.first);
            if(it==r.expert_epoch.end() || it->second.bytes!=p.second.bytes ||
               it->second.purged!=p.second.purged){
                out.status=ExpertEpochStatus::root_changed;continue;
            }
            const auto& a=p.second.access;const auto& b=it->second.access;
            if(a.root_read_bytes<b.root_read_bytes || a.root_write_bytes<b.root_write_bytes ||
               a.candidate_dispatches<b.candidate_dispatches){
                out.status=ExpertEpochStatus::root_changed;continue;
            }
            out.read_bytes+=a.root_read_bytes-b.root_read_bytes;
            out.write_bytes+=a.root_write_bytes-b.root_write_bytes;
            out.candidate_dispatches+=a.candidate_dispatches-b.candidate_dispatches;
        }
    }
    if(out.status!=ExpertEpochStatus::stable)
        out.read_bytes=out.write_bytes=out.candidate_dispatches=0;
    r.expert_epoch=std::move(now);r.expert_epoch_valid=true;
    r.expert_epoch_events=r.expert_root_events;
    const char* status=out.status==ExpertEpochStatus::stable?"STABLE_ROOTS":
        out.status==ExpertEpochStatus::baseline?"BASELINE":"ROOT_CHANGED";
    std::fprintf(stderr,"strata generic expert interval: reason=%s status=%s roots=%llu bytes=%llu read_delta=%llu write_delta=%llu candidate_dispatch_delta=%llu unknown_indirect_or_untyped_access=1 reclaim_authority=0\n",
        reason,status,(unsigned long long)out.roots,(unsigned long long)out.logical_bytes,
        (unsigned long long)out.read_bytes,(unsigned long long)out.write_bytes,(unsigned long long)out.candidate_dispatches);
    return out;
}
void owner_access_snapshot(const char* reason) {
    if(!owner_trace_enabled())return;
    Runtime& r=rt();std::lock_guard<std::mutex> lk(r.mu);
    std::map<std::pair<unsigned,int>,OwnerAccessTotals> totals;
    std::map<std::pair<unsigned,int>,uint64_t> unobserved120;
    const auto now=std::chrono::steady_clock::now();
    for(auto& p:r.by_gpu){auto& a=p.second;const auto key=std::make_pair((unsigned)a.owner.role,a.owner.slot);
        add_access(totals[key],a.access);
        if(a.last_observed.time_since_epoch().count() && now-a.last_observed>std::chrono::seconds(120))
            unobserved120[key]+=a.bytes;
    }
    for(auto& p:totals){auto& a=p.second;std::fprintf(stderr,"strata generic access: reason=%s role=%u slot=%d kv_spans=%llu kv_bytes=%llu kv_read=%llu kv_write=%llu host_views=%llu root_read=%llu root_write=%llu candidate_dispatches=%llu candidate_kv_dispatches=%llu unobserved120_bytes=%llu\n",
        reason,p.first.first,p.first.second,(unsigned long long)a.kv_spans,(unsigned long long)a.kv_bytes,(unsigned long long)a.kv_read_bytes,(unsigned long long)a.kv_write_bytes,(unsigned long long)a.kv_host_views,(unsigned long long)a.root_read_bytes,(unsigned long long)a.root_write_bytes,(unsigned long long)a.candidate_dispatches,(unsigned long long)a.candidate_kv_dispatches,(unsigned long long)unobserved120[p.first]);}
    std::fprintf(stderr,"strata generic access: reason=%s raw_dispatches=%llu raw_candidate_dispatches=%llu unknown_indirect_or_untyped_access=1 rejected_span_regs=%llu\n",reason,(unsigned long long)r.raw_dispatches,(unsigned long long)r.raw_candidate_dispatches,(unsigned long long)r.rejected_span_regs);
}
void* host_view(const void* p) {
    owner_access_event(p,0,OwnerAccessKind::host_view);
    size_t off = 0;
    const Alloc* a = find(p, &off);
    return a ? a->cpu + off : nullptr;
}

// The Metal decode window reads the model itself; the device copies of the weights the shared host code uploads for
// the CUDA-shaped kernels (the pack's dense pool, the native head, ...) are never read on Metal.  On a small Mac their
// memory is worth more as expert arena: every device (not host) allocation of min_bytes or more is made purgeable-empty
// and dropped from the residency set.  Returns the bytes given back.
uint64_t purge_device_allocations(size_t min_bytes) {
    Runtime& r = rt();
    device_synchronize();
    std::lock_guard<std::mutex> lk(r.mu);
    uint64_t n = 0;
    for (auto& [gpu, a] : r.by_gpu) {
        if (a.host || a.purged || a.bytes < min_bytes) continue;
        r.rs->removeAllocation(a.buf);
        a.buf->setPurgeableState(MTL::PurgeableStateEmpty);
        a.purged = true;
        owner_event("purge_requested",a,r);
        n += a.bytes;
    }
    r.rs->commit();
    return n;
}

Error get_last_error() { const Error e = t_last; t_last = kSuccess; return e; }
Error peek_last_error() { return t_last; }
const char* error_string(Error e) {
    switch (e) {
        case kSuccess: return "no error";
        case kNotReady: return "device not ready";
        case kErrorInvalidValue: return "invalid argument";
        case kErrorMemoryAllocation: return "out of memory";
        case kErrorUnsupported: return "operation not supported on Metal";
        case kErrorLaunchFailure: return "command buffer failed";
    }
    return "unknown Metal runtime error";
}

Error get_device(int* dev) { *dev = 0; return kSuccess; }
Error set_device(int dev) { return dev == 0 ? kSuccess : fail(kErrorInvalidValue); }
Error device_count(int* n) { *n = rt().dev ? 1 : 0; return kSuccess; }
Error device_synchronize() {
    Runtime& r = rt();
    StreamImpl* s = S(nullptr);
    flush(s);
    return wait_value(s->tl, s->submitted);
    (void) r;
}
Error mem_get_info(size_t* free_b, size_t* total_b) {
    // the GPU's budget is the working set the OS grants this process; what is free is that minus what is allocated
    MTL::Device* d = rt().dev;
    const uint64_t budget = d->recommendedMaxWorkingSetSize();
    const uint64_t used = d->currentAllocatedSize();
    *total_b = (size_t) budget;
    *free_b = (size_t) (used < budget ? budget - used : 0);
    return kSuccess;
}
Error device_integrated(int* v, int) { *v = 1; return kSuccess; }
Error device_sm_count(int* v, int) { *v = 0; return fail(kErrorUnsupported); }   // Apple reports no core count
Error device_clock_khz(int* v, int) { *v = 0; return fail(kErrorUnsupported); }
Error runtime_version(int* v) { *v = 0; return kSuccess; }
Error device_can_access_peer(int* v, int, int) { *v = 0; return kSuccess; }
Error device_enable_peer_access(int, unsigned) { return fail(kErrorUnsupported); }
Error get_device_properties(DeviceProp* p, int dev) {
    if (dev != 0) return fail(kErrorInvalidValue);
    *p = DeviceProp{};
    MTL::Device* d = rt().dev;
    std::snprintf(p->name, sizeof p->name, "%s", d->name()->utf8String());
    std::snprintf(p->gcnArchName, sizeof p->gcnArchName, "%s", d->supportsFamily(MTL::GPUFamilyApple10) ? "apple10" : "apple9-or-older");
    p->warpSize = 32;   // the SIMD-group width of every Apple GPU
    p->totalGlobalMem = (size_t) d->recommendedMaxWorkingSetSize();
    return kSuccess;
}

Error malloc_device_raw(void** p, size_t bytes) { return new_alloc(p, bytes, false); }
Error free_device(void* p) { return free_alloc(p); }
Error host_alloc_raw(void** p, size_t bytes, unsigned) { return new_alloc(p, bytes, true); }
Error free_host(void* p) {
    {
        Runtime& r = rt();
        std::lock_guard<std::mutex> lk(r.mu);
        auto it = r.by_cpu.find((uintptr_t) p);
        if (it == r.by_cpu.end()) return fail(kErrorInvalidValue);
    }
    return free_alloc(p);
}
Error host_register(void* p, size_t bytes, unsigned) {
    // existing host memory (an mmapped file, an arena) as a NoCopy buffer: page-aligned start and length required
    const uintptr_t pg = 16384;
    if (((uintptr_t) p % pg) != 0) return fail(kErrorInvalidValue);
    Runtime& r = rt();
    const size_t n = (bytes + pg - 1) / pg * pg;
    MTL::Buffer* b = r.dev->newBuffer(p, n, MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked, nullptr);
    if (!b) return fail(kErrorMemoryAllocation);
    Alloc a{b, b->gpuAddress(), (uint8_t*) b->contents(), n, true};
    if(owner_trace_enabled()){a.owner=current_owner;a.owner_id=++owner_seq;}
    alloc_log("host register", n);
    std::lock_guard<std::mutex> lk(r.mu);
    r.by_gpu[a.gpu] = a;
    r.by_cpu[(uintptr_t) a.cpu] = a.gpu;
    r.rs->addAllocation(b);
    r.rs->commit();
    owner_event("host_register_alias",a,r);
    return kSuccess;
}
Error host_unregister(void* p) { return free_alloc(p); }
Error host_device_pointer_raw(void** dev, void* host) {
    size_t off = 0;
    const Alloc* a = find(host, &off);
    if (!a) return fail(kErrorInvalidValue);
    *dev = (void*) (uintptr_t) (a->gpu + off);
    return kSuccess;
}
Error memset_device(void* p, int value, size_t bytes) {
    StreamImpl* s = S(nullptr);
    const Error e = encode_fill(s, p, value, bytes);
    flush(s);
    wait_value(s->tl, s->submitted);
    return e;
}
Error memset_async(void* p, int value, size_t bytes, Stream st) {
    StreamImpl* s = S(st);
    if (s->rec) {
        Op o;
        o.kind = Op::Fill; o.dst = p; o.value = value; o.bytes = bytes;
        s->rec->ops.push_back(std::move(o));
        return kSuccess;
    }
    return encode_fill(s, p, value, bytes);
}

Error memcpy_sync(void* dst, const void* src, size_t bytes, CopyKind) {
    StreamImpl* s = S(nullptr);
    const Error e = encode_copy(s, dst, src, bytes);
    flush(s);
    wait_value(s->tl, s->submitted);
    return e;
}
Error memcpy_2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, CopyKind k, Stream st) {
    for (size_t r = 0; r < height; ++r) {   // skeleton: one copy per row (rare in the engine)
        const Error e = memcpy_async((uint8_t*) dst + r * dpitch, (const uint8_t*) src + r * spitch, width, k, st);
        if (e != kSuccess) return e;
    }
    return kSuccess;
}
Error memcpy_peer_async(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, Stream st) {
    if (dst_dev != 0 || src_dev != 0) return fail(kErrorInvalidValue);   // one GPU
    return memcpy_async(dst, src, bytes, kDeviceToDevice, st);
}
Error memcpy_async(void* dst, const void* src, size_t bytes, CopyKind, Stream st) {
    StreamImpl* s = S(st);
    if (s->rec) {
        Op o;
        o.kind = Op::Copy; o.dst = dst; o.src = src; o.bytes = bytes;
        s->rec->ops.push_back(std::move(o));
        return kSuccess;
    }
    return encode_copy(s, dst, src, bytes);
}

Error stream_create(Stream* s, unsigned) { *s = make_stream(); return kSuccess; }
Error stream_destroy(Stream s) {
    if (!s) return kSuccess;
    flush(s);
    wait_value(s->tl, s->submitted);
    s->tl->release();
    s->q->release();
    delete s;
    return kSuccess;
}
Error stream_synchronize(Stream st) {
    StreamImpl* s = S(st);
    flush(s);
    return wait_value(s->tl, s->submitted);
}
Error stream_query(Stream st) {
    StreamImpl* s = S(st);
    flush(s);
    return s->tl->signaledValue() >= s->submitted ? kSuccess : kNotReady;
}
Error stream_wait_event(Stream st, Event e, unsigned) {
    StreamImpl* s = S(st);
    if (s->rec) {
        Op o;
        o.kind = Op::Wait; o.ev = e;
        s->rec->ops.push_back(std::move(o));
        return kSuccess;
    }
    return wait_event(s, e);
}
Error launch_host_func(Stream st, HostFn fn, void* arg) {
    // skeleton: in stream order by completing the stream first (the engine's uses are rare; Phase 2 replaces this by a
    // completion handler + a shared-event wait so the host thread does not block)
    StreamImpl* s = S(st);
    if (s->rec) return fail(kErrorUnsupported);
    flush(s);
    wait_value(s->tl, s->submitted);
    fn(arg);
    return kSuccess;
}

Error event_create(Event* e, unsigned) { *e = new EventImpl; return kSuccess; }
Error event_destroy(Event e) {
    delete e;
    return kSuccess;
}
Error event_record(Event e, Stream st) {
    StreamImpl* s = S(st);
    if (s->rec) {
        Op o;
        o.kind = Op::Record; o.ev = e;
        s->rec->ops.push_back(std::move(o));
        return kSuccess;
    }
    return record_event(e, s);
}
Error event_query(Event e) { return !e->ev || e->ev->signaledValue() >= e->value ? kSuccess : kNotReady; }
Error event_synchronize(Event e) { return e->ev ? wait_value(e->ev, e->value) : kSuccess; }
Error event_elapsed_ms(float* ms, Event, Event) { *ms = 0.0f; return fail(kErrorUnsupported); }

Error begin_capture(Stream st) {
    StreamImpl* s = S(st);
    if (s->rec) return fail(kErrorInvalidValue);
    flush(s);
    s->rec = new GraphImpl;
    return kSuccess;
}
Error end_capture(Stream st, Graph* g) {
    StreamImpl* s = S(st);
    if (!s->rec) { *g = nullptr; return fail(kErrorInvalidValue); }
    *g = s->rec;
    s->rec = nullptr;
    return kSuccess;
}
Error graph_node_count(Graph g, size_t* n) { *n = g ? g->ops.size() : 0; return kSuccess; }
Error graph_instantiate(GraphExec* x, Graph g) {
    *x = new GraphExecImpl{g->ops};
    return kSuccess;
}
Error graph_launch(GraphExec x, Stream st) {
    StreamImpl* s = S(st);
    if (s->rec) {   // a graph launched into a capture becomes part of it (CUDA: a child graph)
        s->rec->ops.insert(s->rec->ops.end(), x->ops.begin(), x->ops.end());
        return kSuccess;
    }
    for (const Op& o : x->ops) {
        const Error e = run_op(s, o);
        if (e != kSuccess) return e;
    }
    return kSuccess;
}
Error graph_upload(GraphExec, Stream) { return kSuccess; }
Error graph_destroy(Graph g) { delete g; return kSuccess; }
Error graph_exec_destroy(GraphExec x) { delete x; return kSuccess; }

// ---------------------------------------------------------------------------------------------------- metal.hpp
namespace metal {

MTL::Device* device() { return rt().dev; }

MTL::ComputePipelineState* pipeline(const char* source_name, const char* source, const char* function, std::string& err) {
    Runtime& r = rt();
    const std::string key = std::string(source_name) + "::" + function;
    std::lock_guard<std::mutex> lk(r.mu);
    if (auto it = r.pipes.find(key); it != r.pipes.end()) return it->second;
    MTL::Library*& lib = r.libs[source_name];
    NS::Error* e = nullptr;
    if (!lib) {
        MTL::CompileOptions* co = MTL::CompileOptions::alloc()->init();
        co->setMathMode(MTL::MathModeSafe);   // no fast-math reassociation: parity with the CUDA reference first
        lib = r.dev->newLibrary(NS::String::string(source, NS::UTF8StringEncoding), co, &e);
        co->release();
        if (!lib) {
            err = std::string("MSL compile of ") + source_name + ": " + (e ? e->localizedDescription()->utf8String() : "?");
            return nullptr;
        }
    }
    MTL::Function* f = lib->newFunction(NS::String::string(function, NS::UTF8StringEncoding));
    if (!f) { err = std::string("no MSL function ") + function; return nullptr; }
    MTL::ComputePipelineState* p = r.dev->newComputePipelineState(f, &e);
    f->release();
    if (!p) { err = std::string("pipeline ") + function + ": " + (e ? e->localizedDescription()->utf8String() : "?"); return nullptr; }
    r.pipes[key] = p;
    return p;
}

Error dispatch(Stream st, MTL::ComputePipelineState* p, const void* args, size_t arg_bytes, Grid groups, Grid threads,
               size_t tg_bytes) {
    if (arg_bytes > 4096) return fail(kErrorInvalidValue);   // setBytes limit
    {   // Metal skips a dispatch above the pipeline's maxTotalThreadsPerThreadgroup without any error (#2323): stop instead
        const uint64_t want = (uint64_t) threads.x * threads.y * threads.z;
        if (p && want > (uint64_t) p->maxTotalThreadsPerThreadgroup()) {
            Runtime& r = rt();
            std::string name = "?";
            {
                std::lock_guard<std::mutex> lk(r.mu);
                for (const auto& kv : r.pipes)
                    if (kv.second == p) { name = kv.first; break; }
            }
            std::fprintf(stderr,
                         "strata metal: the kernel %s can run at most %lu threads per threadgroup on this GPU (%s), but the "
                         "launch asks for %lu.\nMetal skips such a dispatch without any error, so every answer would be "
                         "wrong; stopping here instead.  Please report this (the GPU, macOS version and this line) at "
                         "https://github.com/Niko1221/Strata/issues .  (#2323)\n",
                         name.c_str(), (unsigned long) p->maxTotalThreadsPerThreadgroup(),
                         r.dev->name()->utf8String(), (unsigned long) want);
            std::fflush(stderr);
            std::exit(6);
        }
    }
    StreamImpl* s = S(st);
    Op o;
    o.kind = Op::Dispatch;
    o.pipe = p;
    if (arg_bytes <= sizeof o.args) { std::memcpy(o.args, args, arg_bytes); o.arg_bytes = arg_bytes; }
    else o.big_args.assign((const uint8_t*) args, (const uint8_t*) args + arg_bytes);
    o.groups = groups;
    o.threads = threads;
    o.tg_bytes = tg_bytes;
    if (s->rec) { s->rec->ops.push_back(std::move(o)); return kSuccess; }
    return encode_dispatch(s, o);
}

Stats stats() { return rt().stats; }

}  // namespace metal
}  // namespace strata::gpu
