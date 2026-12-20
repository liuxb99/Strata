// metal/tests/buffer_free_test.cpp - Context::free gives the memory back: 4 rounds of 40 x 100 MB buffers allocated,
// used by one dispatch and freed, on a thread with no autorelease pool (as the engine's are).  The process footprint
// (task_vm_info.phys_footprint) after each free must be back near the start, and must not grow round after round:
// Metal autoreleases a reference to every new buffer, and before alloc() drained its own pool every freed buffer
// stayed allocated (16.8 GB after the 4 rounds).  Exit 0 = every check passed.
#include "mtl_rt.h"

#include <mach/mach.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <chrono>
#include <string>
#include <vector>

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
}

static double footprint_gb() {
    task_vm_info_data_t info;
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &info, &n) != KERN_SUCCESS) return -1;
    return info.phys_footprint / 1e9;
}

int main() {
    mtl::Context cx;
    const int lib = cx.compile({"mm_bench.metal"}, "#define NO_GGML_COMMON 1\n");
    mtl::Pipeline p = cx.pipeline(lib, "coop_layout_16_64_32");
    const char* env=std::getenv("STRATA_METAL_OWNER_TRACE");
    const bool trace=env && std::strcmp(env,"1")==0;
    const int nbuf=trace?4:40;
    const size_t bytes=(trace?16u:100u)<<20;
    // In trace mode account for one-time GPU initialization, not the transient buffers.
    if(trace) {
        auto b=cx.alloc(16384); mtl::Dispatch warm; warm.p=&p; warm.args={mtl::Arg::B(b)}; warm.tg[0]=32;
        cx.run({warm});cx.free(b);
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    const auto warm=cx.owner_snapshot("before");

    const double set_gb = nbuf * bytes / 1e9, start = footprint_gb();
    std::printf("device %s; %d x %zu MB a round (%.2f GB); footprint at start %.2f GB\n", cx.device_name().c_str(), nbuf,
                bytes >> 20, set_gb, start);
    double after_first = 0;
    for (int round = 0; round < 4; ++round) {
        std::vector<mtl::Buffer> v;
        for (int i = 0; i < nbuf; ++i) {v.push_back(cx.alloc(bytes));if(trace)cx.mark_owner(v.back(),mtl::Context::OwnerRole::window_scratch);}
        mtl::Dispatch d;   // one dispatch on the first buffer (the GPU holds no reference after run returns)
        d.p = &p;
        d.args = {mtl::Arg::B(v[0])};
        d.tg[0] = 32;
        if(trace) {
            auto pre=cx.owner_snapshot("before_submit");
            void* token=cx.run_graph_async({d});
            auto pending=cx.owner_snapshot("before_wait");
            check(pending.active_fences==pre.active_fences+1 &&
                  pending.inflight_handles==1 && pending.submitted_fences==pre.submitted_fences+1,
                  "async submission retains one diagnostic root until wait");
            cx.wait_async(token);
            auto done=cx.owner_snapshot("after_wait");
            check(done.active_fences==0 && done.inflight_handles==0 &&
                  done.completed_fences==pre.completed_fences+1 && done.unresolved_bindings==0 &&
                  done.lifetime_violations==0,"async wait closes submission");
            mtl::FlatDispatch flat;flat.p=&p;flat.push_arg(mtl::FlatArg::B(v[0]));
            cx.run_graph_flat(&flat,1);
            cx.run_graph({d});cx.run_wall({d},1);
            auto sync=cx.owner_snapshot("after_sync");
            check(sync.active_fences==0 && sync.inflight_handles==0 &&
                  sync.submitted_fences==sync.completed_fences &&
                  sync.unresolved_bindings==0 && sync.lifetime_violations==0,
                  "synchronous dispatch paths close all diagnostic fences");
        } else cx.run({d});
        const double held = footprint_gb();
        if(trace) {
            auto live=cx.owner_snapshot("held");
            check(live.handles==warm.handles+nbuf && live.handle_bytes==warm.handle_bytes+nbuf*bytes &&
                  live.virtual_union_bytes==warm.virtual_union_bytes+nbuf*bytes,"owner held root and virtual union");
        }
        for (auto& b : v) cx.free(b);
        if(trace) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            auto free=cx.owner_snapshot("freed");
            check(free.handles==warm.handles && free.handle_bytes==warm.handle_bytes &&
                  free.virtual_union_bytes==warm.virtual_union_bytes && free.device_allocated_bytes==warm.device_allocated_bytes,"owner returns to warm baseline");
        }
        const double freed = footprint_gb();
        std::printf("round %d: %.2f GB allocated, %.2f GB after free\n", round, held, freed);
        if (round == 0) after_first = freed;
        check(held >= start + 0.9 * set_gb, "round " + std::to_string(round) + ": the buffers are counted while held");
        check(freed < start + 0.25 * set_gb, "round " + std::to_string(round) + ": free() gives them back");
    }
    check(footprint_gb() < after_first + 0.25 * set_gb, "no growth over the 4 rounds");
    std::printf(failures ? "FAILED\n" : "PASS\n");
    return failures ? 1 : 0;
}
