// metal/probe/window_probe.cpp - the Metal decode window on its own: Window::init and a few windows of one token, without the engine around it.
//
//   window_probe <model-metal.gguf> [tokens N] [--ple <model.gguf>]        (built with the same -DSTRATA_GEOMETRY_FILE as the model)
//   --requests F --logits-out G   the gate-2 requests without the engine: every line of F is a token list (comma separated); each is read as a prompt
//             (the prompt chain from 32 tokens, windows of 8 below, as the engine reads it), its last token runs as a head window, and the logits of
//             that position (the vocabulary's floats) are appended to G.  The judge (g3kl_mac.py --from-dump G) compares them with llama.cpp.
//   --session N   carve the engine's session state for N cells of context (session_init, as generate.cpp does) before the window comes up
//   --ple F  open F's PLE table as the engine does (direct reads, the I/O thread) and run the PLE block: the engine's first window
//
// A session with no PLE and no QSA state is enough for the window (the PLE block is skipped, the K/V live in the window's own buffers), so this is
// the engine's process state - the model mapped and wrapped, every library compiled, every buffer allocated, the first pipelines created - for
// a Metal fault that has to be looked at without an engine start.  Not a correctness test: the tokens are whatever the model makes of them.
#include "strata/core/session.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/weights.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/kernels/ngram.hpp"
#include <cuda_runtime.h>
#include "../src/mtl_rt.h"
#include <array>
#include <cstring>
#include <unistd.h>
#include <thread>

#include <chrono>
#include <fstream>
#include <functional>
#include <sstream>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::metal_engine {
void set_model_shard(const char* shard1);
void* window_create();
void window_destroy(void* w);
bool window_init(void* w, const strata::core::ModelGeometry& g, strata::core::SessionState& ss, int max_t, int64_t max_cells, int64_t* n_vocab, std::string& err);
bool window_run(void* w, int T, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, std::string& err);
bool window_commit(void* w, int n_keep, std::string& err);
bool window_copy_logits(void* w, int t, float* host);
void window_reset(const strata::core::SessionState* ss);
bool prompt_run(const int64_t* tokens, int64_t n, int64_t pos0, const float* const* embd_rows,
                const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err);
}  // namespace strata::metal_engine

// Existing Window probe: negative control only, no model, no GPU allocation.
static int external_kv_guard_probe(const std::string& mode) {
    using namespace strata::core;
    const ModelGeometry& g=kCompiledGeometry;
    QsaState pending{}, borrowed{}, arena{}, legacy{};
    pending.kv_backing=QsaKvBacking::PendingExternal;
    borrowed.kv_backing=QsaKvBacking::CheckedNativeBorrowed;
    legacy.kv_backing=QsaKvBacking::NativeBorrowed;
    auto owner=std::make_shared<const uint8_t>(0);
    borrowed.kv_owner=owner;
    if (mode=="--external-kv-attn-deny") { (void)qsa_attn_pools(borrowed); return 99; }
    if (mode=="--external-kv-zero-deny") { qsa_state_zero(pending,g,nullptr); return 99; }
    if (!qsa_generic_compute_compatible(arena) || !qsa_generic_compute_compatible(legacy) ||
        qsa_generic_compute_compatible(pending) || qsa_generic_compute_compatible(borrowed) ||
        qsa_kv_accessible(pending) || !qsa_kv_accessible(borrowed)) return 41;
    WeightTable wt;
    QsaBuffers bufs{};
    std::string err;
    // Real qsa_layer must fail before reading weights or touching a GPU.
    for (auto* st:{&pending,&borrowed}) {
        err.clear();
        if (qsa_layer(wt,g,0,0,0,*st,bufs,nullptr,nullptr,nullptr,err,nullptr) ||
            err.find("native external")==std::string::npos) return 42;
    }
    err.clear();
    if (conversation_kv_copy(borrowed,arena,g,0,true,err,false) ||
        err.find("cannot be copied directly")==std::string::npos) return 46;
    err.clear();
    if (conversation_kv_copy(arena,borrowed,g,0,true,err,false) ||
        err.find("cannot be copied directly")==std::string::npos) return 47;
    SessionState s{};
    s.qsa_states=&pending; s.qsa_alloc=1; s.qsa_ord0=0;
    int64_t vocab=0; err.clear();
    if (strata::metal_engine::window_init(nullptr,g,s,1,0,&vocab,err) ||
        err.find("stale Window")==std::string::npos) return 43;
    ConversationKv image;
    err.clear();
    if (conversation_kv_validate(image,pending,g,0,true,err) ||
        err.find("unbound or expired")==std::string::npos) return 44;
    owner.reset();
    err.clear();
    if (qsa_kv_accessible(borrowed) ||
        conversation_kv_validate(image,borrowed,g,0,true,err) ||
        err.find("unbound or expired")==std::string::npos) return 45;
    // Test every public generic capture/replay entry against pending, live
    // and expired native views; a captured graph must not bypass the guard.
    SessionGraphs gr{};
    gr.captured=true; gr.n=g.n_layers;
    TokenGraph tg{}; tg.captured=true;
    double ms=0,a=0,b=0;
    std::vector<double> per, stages;
    std::array<QsaState,2> q{};
    q[0].kv_backing=QsaKvBacking::ArenaOwned;
    auto live_owner=std::make_shared<const uint8_t>(0);
    s.qsa_states=q.data(); s.qsa_alloc=2; s.qsa_ord0=0;
    // The second ordinal catches an implementation that checks only primary.
    int tested=0;
    for(int mode=0;mode<3;mode++){
        q[1].kv_backing=mode==0?QsaKvBacking::PendingExternal:QsaKvBacking::CheckedNativeBorrowed;
        if(mode==1)q[1].kv_owner=live_owner;
        if(mode==2)live_owner.reset();
        auto denied=[&](const std::function<bool()>& f){
            err.clear();
            if(f()||err.find("native external KV")==std::string::npos)return false;
            ++tested;return true;
        };
        if(!denied([&]{return session_capture(wt,g,s,nullptr,gr,err);}) ||
           !denied([&]{return session_replay(g,0,0,s,gr,nullptr,err);}) ||
           !denied([&]{return session_replay_full(g,0,0,s,gr,nullptr,err);}) ||
           !denied([&]{return session_replay_stages_per_layer(g,0,0,s,gr,nullptr,per,a,b,err);}) ||
           !denied([&]{return session_replay_stages(g,0,0,s,gr,nullptr,ms,a,b,err);}) ||
           !denied([&]{return session_replay_stage_sweep(g,0,0,s,gr,nullptr,1,ms,err);}) ||
           !denied([&]{return session_replay_stage_prefixes(g,0,0,s,gr,nullptr,stages,per,err);}) ||
           !denied([&]{return session_loop(g,0,0,s,gr,nullptr,nullptr,nullptr,false,nullptr,err,nullptr,nullptr);}) ||
           !denied([&]{return session_token(wt,g,0,0,s,nullptr,nullptr,false,err);}) ||
           !denied([&]{return session_capture_token(wt,g,s,nullptr,nullptr,0,tg,err);}) ||
           !denied([&]{return session_run_token(g,0,0,s,tg,nullptr,nullptr,nullptr,nullptr,err);}))return 48;
    }
    if(tested!=33 || gr.calls_total!=0 || tg.calls!=0)return 49;
    // The old pre-captured no-op remains a no-op in both legacy layouts.
    for(auto backing:{QsaKvBacking::ArenaOwned,QsaKvBacking::NativeBorrowed}){
        q[1].kv_backing=backing;
        err.clear();
        if(!session_capture(wt,g,s,nullptr,gr,err) ||
           !session_capture_token(wt,g,s,nullptr,nullptr,0,tg,err))return 50;
    }
    // Exercise the real Window admission wrapper with a fresh, unallocated
    // Window. No file/model is set; valid metadata stops at that later gate.
    std::vector<QsaState> whole((size_t)g.n_qsa_layers());
    SessionState candidate{};
    candidate.max_cells=262144;candidate.qsa_alloc=g.n_qsa_layers();
    candidate.qsa_states=whole.data();
    for(auto& st:whole){st.kv_backing=QsaKvBacking::PendingExternal;st.max_cells=candidate.max_cells;}
    void* win=strata::metal_engine::window_create();
    int gate_tests=0;
    auto reject=[&](const char* why,int64_t cells){
        err.clear();
        if(strata::metal_engine::window_init(win,g,candidate,1,cells,&vocab,err) ||
           err.find(why)==std::string::npos)return false;
        ++gate_tests;return true;
    };
    bool ok=reject("logical capacity",candidate.max_cells-1);
    whole[0].kv_backing=QsaKvBacking::ArenaOwned;
    ok=ok&&reject("homogeneous pending",candidate.max_cells);
    whole[0].kv_backing=QsaKvBacking::PendingExternal;
    whole.back().kv_backing=QsaKvBacking::CheckedNativeBorrowed;
    ok=ok&&reject("homogeneous pending",candidate.max_cells);
    whole.back().kv_backing=QsaKvBacking::PendingExternal;
    whole.back().max_cells=123;
    ok=ok&&reject("homogeneous pending",candidate.max_cells);
    whole.back().max_cells=candidate.max_cells;
    --candidate.qsa_alloc;
    ok=ok&&reject("layer count mismatch",candidate.max_cells);
    ++candidate.qsa_alloc;
    whole.back().k_q=reinterpret_cast<int8_t*>(uintptr_t(1));
    ok=ok&&reject("homogeneous pending",candidate.max_cells);
    whole.back().k_q=nullptr;
    ok=ok&&reject("model shard is not set",candidate.max_cells);
    strata::metal_engine::window_destroy(win);
    if(!ok||gate_tests!=7)return 60;
    std::printf("PASS Window preflight: %d exact outcomes, no model or Metal allocation\n",gate_tests);
    std::printf("PASS generic session graph entry guards: %d refusals, no submissions or token-path progress\n",tested);
    std::printf("PASS external KV guard: native byte-copy lease, generic paged compute/cross-layout copy refusal, stale Window refusal, pending/expired snapshot refusal; no model or GPU\n");
    return 0;
}

// Real bounded Metal shared buffers with distinct cell-major byte patterns.
// Exercise the existing snapshot API, not a mock of its transfer functions.
static int external_kv_checkpoint_probe() {
    using namespace strata::core;
    const ModelGeometry& g=kCompiledGeometry;
    const auto sh=qsa_shapes(g);
    // Real Window minimum padding, not an equal-sized stand-in.
    constexpr int64_t cells=95,captured=13,prefix=7;
    constexpr int64_t physical=4096;
    const size_t data=physical*sh.n_head_kv*sh.head_dim;
    const size_t scale=physical*sh.n_head_kv*(sh.head_dim/64)*2;
    const size_t pooled=(physical/sh.idx_block+2)*sh.idx_dim*4;
    const size_t tail=(sh.idx_block-1)*sh.idx_dim*4, dead=sh.idx_dim*4;
    auto align=[](size_t n){return (n+255)&~size_t(255);};
    const size_t rootbytes=2*align(data)+2*align(scale)+align(pooled)+align(tail)+align(dead);
    mtl::Context native;
    std::array<mtl::Buffer,2> roots={native.alloc(rootbytes),native.alloc(rootbytes)};
    auto owner=std::make_shared<const uint8_t>(0);
    std::array<QsaState,2> states{};
    std::array<NativeKvBinding,2> views{};
    std::string err;
    for(size_t i=0;i<roots.size();++i){
        size_t off=0;
        auto take=[&](size_t n){NativeKvSpan x{static_cast<uint8_t*>(roots[i].ptr)+off,n};off+=align(n);return x;};
        views[i]={take(data),take(data),take(scale),take(scale),take(pooled),take(tail),take(dead),physical};
        auto& q=states[i]; q.kv_backing=QsaKvBacking::PendingExternal;q.max_cells=cells;
        q.n_pages=q.n_slots=(cells+sh.page_size-1)/sh.page_size;
        auto short_view=views[i];short_view.cells=sh.page_size;
        if(qsa_validate_native_kv(q,g,short_view,owner,err))return 55;
        short_view=views[i];short_view.k.bytes=data-1;
        if(qsa_validate_native_kv(q,g,short_view,owner,err))return 56;
        ++q.n_pages;
        if(qsa_validate_native_kv(q,g,views[i],owner,err))return 57;
        --q.n_pages;
        if(!qsa_bind_native_kv(q,g,views[i],owner,err)){std::fprintf(stderr,"%s\n",err.c_str());return 51;}
    }
    auto parts=[](const NativeKvBinding& b){return std::array<NativeKvSpan,5>{b.k,b.v,b.k_scale,b.v_scale,b.pooled};};
    const auto src=parts(views[0]),dst=parts(views[1]);
    const auto rounded=[&](int64_t n){return ((n+sh.page_size-1)/sh.page_size)*sh.page_size;};
    auto extent=[&](int64_t n){return std::array<size_t,5>{
        data/physical*rounded(n),data/physical*rounded(n),scale/physical*rounded(n),scale/physical*rounded(n),
        static_cast<size_t>(n/sh.idx_block+1)*sh.idx_dim*4};};
    for(size_t i=0;i<src.size();++i){
        for(size_t j=0;j<src[i].bytes;++j)static_cast<uint8_t*>(src[i].data)[j]=(uint8_t)((j*17+j/257+i*41)%231);
        std::memset(dst[i].data,0xea,dst[i].bytes);
    }
    const auto check=[&](int64_t n){
        auto len=extent(n);
        for(size_t i=0;i<src.size();++i){
            if(std::memcmp(src[i].data,dst[i].data,len[i])!=0)return false;
            const auto* p=static_cast<const uint8_t*>(dst[i].data);
            for(size_t j=len[i];j<dst[i].bytes;++j)if(p[j]!=0xea)return false;
        }
        return true;
    };
    auto reset=[&](){for(auto& x:dst)std::memset(x.data,0xea,x.bytes);};
    ConversationKv image;
    if(states[0].max_cells!=cells || states[0].n_pages!=(cells+sh.page_size-1)/sh.page_size ||
       conversation_kv_save(image,states[0],g,cells+1,true,err))return 58;
    std::printf("PASS padded native binding: logical=%lld physical=%lld, insufficient spans and invalid extents refused\n",
                (long long)cells,(long long)physical);
    if(!conversation_kv_save(image,states[0],g,captured,true,err)||
       !conversation_kv_restore(image,states[1],g,captured,true,err)||!check(captured)){
        std::fprintf(stderr,"save/restore: %s\n",err.c_str());return 52;
    }
    reset();
    if(!conversation_kv_restore_prefix(image,states[1],g,captured,prefix,true,err)||!check(prefix)){
        std::fprintf(stderr,"prefix: %s\n",err.c_str());return 53;
    }
    reset();
    if(!conversation_kv_copy(states[0],states[1],g,captured,true,err,false)||!check(captured)){
        std::fprintf(stderr,"copy: %s\n",err.c_str());return 54;
    }
    // A generic page/head/cell state may have exactly the same byte lengths
    // as the cell-major Window. The two fixture roots keep all addresses valid.
    QsaState generic_dst=states[1]; generic_dst.kv_backing=QsaKvBacking::ArenaOwned;
    generic_dst.kv_owner.reset();
    QsaState generic_src=states[0]; generic_src.kv_backing=QsaKvBacking::ArenaOwned;
    generic_src.kv_owner.reset();
    reset();err.clear();
    if(conversation_kv_restore(image,generic_dst,g,captured,true,err)){
        std::fprintf(stderr,"FAIL checked cell-major image accepted by generic paged state\n");return 61;
    }
    ConversationKv generic_image;
    if(!conversation_kv_save(generic_image,generic_src,g,captured,true,err))return 62;
    err.clear();
    if(conversation_kv_restore(generic_image,states[1],g,captured,true,err)){
        std::fprintf(stderr,"FAIL generic paged image accepted by checked cell-major state\n");return 63;
    }
    for(const auto& x:dst)for(size_t j=0;j<x.bytes;++j)
        if(static_cast<const uint8_t*>(x.data)[j]!=0xea)return 64;
    const int untagged=generic_image.format;
    if(conversation_kv_save(generic_image,states[0],g,captured,true,err,sh.page_size) ||
       generic_image.format!=untagged)return 65;
    std::printf("PASS opposite-layout snapshot restore and incremental reuse rejected before any writes\n");
    // Typed legacy native -> checked direct copy is same-layout and stays
    // supported. The untyped legacy disk image above remains incompatible.
    QsaState legacy_src=states[0];legacy_src.kv_backing=QsaKvBacking::NativeBorrowed;
    legacy_src.kv_owner.reset();
    reset();
    if(!conversation_kv_copy(legacy_src,states[1],g,captured,true,err,false)||!check(captured))return 66;
    // Same checked snapshot prefix reuse and on-disk streaming round trip.
    err.clear();
    if(!conversation_kv_save(image,states[0],g,captured,true,err,sh.page_size))return 67;
    SessionKvSource stream_source;
    if(!conversation_kv_source(stream_source,states[0],g,captured,true,err)||stream_source.format!=image.format)return 68;
    SavedConversation meta;meta.live.ids.resize(captured,1);
    SessionConfig normal, research;research.switches.push_back({"research_native_kv_cell_major",1});
    const SessionFileIdentity identity{1,session_config_fingerprint(research)};
    if(identity.config==session_config_fingerprint(normal))return 69;
    char tmp[]="/tmp/strata-checked-kv-XXXXXX";
    if(!mkdtemp(tmp))return 70;
    const std::string file=std::string(tmp)+"/snapshot.bin";
    size_t written=0,read=0;
    SavedConversation loaded;
    const bool disk_ok=session_file_write(file,meta,std::vector<SessionKvSource>{stream_source},identity,written,err)
        && session_file_read(file,identity,loaded,read,err);
    std::remove(file.c_str());rmdir(tmp);
    if(!disk_ok||loaded.kv.size()!=1||loaded.kv[0].format!=image.format){
        std::fprintf(stderr,"file roundtrip: %s\n",err.c_str());return 71;
    }
    reset();
    if(!conversation_kv_restore(loaded.kv[0],states[1],g,captured,true,err)||!check(captured))return 72;
    std::printf("PASS typed legacy-native direct copy, checked prefix reuse and actual disk-source tagged round trip, bytes=%zu\n",written);

    std::array<uint8_t,16> other_thread_read{};other_thread_read.fill(0xea);
    bool other_thread_ok=true;
    std::thread outsider([&]{
        other_thread_ok=stream_source.read(0,0,other_thread_read.data(),other_thread_read.size());
    });
    outsider.join();
    if(other_thread_ok)return 75;
    for(auto x:other_thread_read)if(x!=0xea)return 76;
    reset();owner.reset();err.clear();
    // Leave the fixture's storage allocated while invalidating its owner:
    // the read must refuse, before it can become an actual use-after-free.
    std::array<uint8_t,16> stale_read{};stale_read.fill(0xea);
    if(stream_source.read(0,0,stale_read.data(),stale_read.size())){
        std::fprintf(stderr,"FAIL cached streaming source read after checked owner expired\n");return 73;
    }
    for(auto x:stale_read)if(x!=0xea)return 74;
    if(!stream_source.error || stream_source.error().find("owner invalidation")==std::string::npos)return 77;
    std::printf("PASS checked streamed source refuses cross-thread and expired owner reads, no destination writes\n");
    if(conversation_kv_restore(image,states[1],g,captured,true,err)||err.find("unbound or expired")==std::string::npos)
        return 55;
    for(const auto& x:dst)for(size_t j=0;j<x.bytes;++j)if(static_cast<const uint8_t*>(x.data)[j]!=0xea)return 56;
    for(auto& b:roots)native.free(b);
    const auto snap=native.owner_snapshot("external_checkpoint_probe_free");
    if(snap.handles!=0)return 57;
    std::printf("PASS real native shared-buffer checkpoint: save/restore 13 tokens, prefix 7 tokens, direct copy, untouched tails, expired owner zero writes, freed all roots; each root %zu B; no model/decode/attention\n",rootbytes);
    return 0;
}
int main(int argc, char** argv) {
    if (argc > 1) {
        std::string mode(argv[1]);
        if (mode=="--external-kv-checkpoint") return external_kv_checkpoint_probe();
        if (mode=="--external-kv-guard" || mode=="--external-kv-attn-deny" ||
            mode=="--external-kv-zero-deny") return external_kv_guard_probe(mode);
    }
    if (argc < 2) { std::fprintf(stderr, "usage: window_probe <model-metal.gguf> [tokens N]\n"); return 2; }
    int n = argc > 2 && argv[2][0] >= '0' && argv[2][0] <= '9' ? std::atoi(argv[2]) : 4;
    setenv("STRATA_METAL_STREAM", "0", 1);
    strata::metal_engine::set_model_shard(argv[1]);
    strata::core::SessionState ss;
    std::string err;
    strata::kernels::PleTable table;
    static float dummy_f[16] = {};
    static uint16_t dummy_h[16] = {};
    static int32_t dummy_i[4] = {-1, -1, -1, -1};
    for (int i = 2; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "--ple") {
            strata::kernels::PleIoOptions pio;
            if (!table.open(argv[i + 1], err, pio)) { std::printf("PLE table: %s\n", err.c_str()); return 5; }
            ss.ple.table = &table;   // (the window reads its weights from the model file; the rest of ready() is pointers it does not use)
            ss.ple.consts = strata::kernels::ple_artifact_consts();
            ss.ple.hist = dummy_f; ss.ple.emb_dev = dummy_f; ss.ple.emb_host = dummy_f; ss.ple.scratch = dummy_f;
            ss.ple.token = dummy_i; ss.ple.prev = dummy_i;
            ss.ple.w.key_bf16 = dummy_h; ss.ple.w.value_bf16 = dummy_h; ss.ple.w.norm_key = dummy_f; ss.ple.w.norm_query = dummy_f;
            ss.ple.w.norm_conv = dummy_f; ss.ple.w.conv1d_f16 = dummy_h;
            std::printf("window_probe: PLE table %s open, %llu rows\n", argv[i + 1], (unsigned long long) table.rows());
        }
    for (int i = 2; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "--session") {
            const int64_t cells = std::atoll(argv[i + 1]);
            const int64_t K = strata::core::kCompiledGeometry.n_expert_used;
            void* sbuf = nullptr;
            const uint64_t bytes = strata::core::session_bytes(strata::core::kCompiledGeometry, cells, K, 0, -1);
            if (cudaMalloc(&sbuf, bytes) != cudaSuccess) { std::printf("session allocation of %.1f GB failed\n", bytes / 1e9); return 9; }
            if (strata::core::session_init(strata::core::kCompiledGeometry, cells, K, sbuf, ss, 0, -1) == 0) { std::printf("session_init failed\n"); return 9; }
            std::printf("window_probe: session state for %lld cells carved (%.2f GB)\n", (long long) cells, bytes / 1e9);
        }
    int64_t nv = 0;
    void* w = strata::metal_engine::window_create();
    const auto t0 = std::chrono::steady_clock::now();
    if (!strata::metal_engine::window_init(w, strata::core::kCompiledGeometry, ss, 8, 4096, &nv, err)) { std::printf("init failed: %s\n", err.c_str()); return 3; }
    std::printf("window_probe: init ok, vocabulary %lld, %.0f ms\n", (long long) nv, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    std::vector<int32_t> toks = {1, 2, 3, 4, 5, 6, 7, 8};
    int32_t out[8] = {};
    for (int i = 0; i < n; ++i) {
        const auto t1 = std::chrono::steady_clock::now();
        if (!strata::metal_engine::window_run(w, 1, &toks[(size_t) i % 8], i, true, out, err) || !strata::metal_engine::window_commit(w, 1, err)) {
            std::printf("window %d failed: %s\n", i, err.c_str());
            return 4;
        }
        std::printf("window %d: token %d, %.1f ms\n", i, out[0], std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());
    }
    std::string reqf, outf;
    for (int i = 2; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--requests") reqf = argv[i + 1];
        if (std::string(argv[i]) == "--logits-out") outf = argv[i + 1];
    }
    if (!reqf.empty() && !outf.empty()) {
        std::ifstream in(reqf);
        std::ofstream outl(outf, std::ios::binary | std::ios::trunc);
        std::vector<float> lg((size_t) nv);
        std::string line;
        int nreq = 0;
        const auto t2 = std::chrono::steady_clock::now();
        while (std::getline(in, line)) {
            std::vector<int64_t> ids;
            std::stringstream ss2(line);
            std::string tok;
            while (std::getline(ss2, tok, ',')) if (!tok.empty()) ids.push_back(std::atoll(tok.c_str()));
            if (ids.size() < 2) continue;
            strata::metal_engine::window_reset(&ss);
            ss.ple_prev[0] = ss.ple_prev[1] = -1;
            const int64_t npre = (int64_t) ids.size() - 1;
            if (!strata::metal_engine::prompt_run(ids.data(), npre, 0, nullptr, nullptr, err)) { std::printf("request %d: prompt failed: %s\n", nreq, err.c_str()); return 6; }
            int32_t last = (int32_t) ids.back(), o = 0;
            if (!strata::metal_engine::window_run(w, 1, &last, npre, true, &o, err)) { std::printf("request %d: window failed: %s\n", nreq, err.c_str()); return 7; }
            if (!strata::metal_engine::window_copy_logits(w, 0, lg.data())) { std::printf("request %d: no logits\n", nreq); return 8; }
            outl.write((const char*) lg.data(), (std::streamsize) lg.size() * 4);
            ++nreq;
        }
        std::printf("window_probe: %d requests, logits in %s, %.1f s\n", nreq, outf.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count());
        return 0;
    }
    std::printf("window_probe: ok\n");
    return 0;
}
