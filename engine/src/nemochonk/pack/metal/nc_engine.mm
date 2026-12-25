// =============================================================================
// engine/src/nemochonk/metal/nc_engine.mm
//
// NemoChonk-Nano-95B-A7B Apple Silicon Metal engine (`strata-nemochonk-metal`).
//   - `.strata v1.2/v3.1` pack mapped zero-copy (mmap -> newBufferWithBytesNoCopy, MTLStorageModeShared)
//   - 44-block forward: WideResidual, GDP P=3, NoPE Sparse-MQA + DSA top-2048, Latent-768 ShortcutMoE
//   - greedy decode, per-position top-64 logits dump for golden / KL checks
// =============================================================================
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <mach-o/dyld.h>
#include <map>
#include <sstream>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "strata/nemochonk/nemochonk_file.hpp"
#include "nc_gguf_hc.hpp"
#include "nc_mxfp4_ranges.hpp"
#include "nc_dsa_q4_msl.hpp"
#include "nc_pixtral_forward.hpp"
#include "nc_vision_backend.hpp"
#include "nc_cpu_vision_prepared.hpp"
#include "nc_slot_lifecycle.hpp"
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
#include "nc_prefill_row_bank.hpp"
#include "nc_prefill_registry.hpp"
#include "nc_prefill_static_plan.hpp"
#include "nc_prefill_probe_args.hpp"
#include <crt_externs.h>
#if defined(NC_EXPERIMENTAL_PREFILL_BORROW)
#include "nc_prefill_native_lease.hpp"
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
#include "nc_prefill_active_entry.hpp"
#endif
#if defined(NC_EXPERIMENTAL_PREFILL_GLOBALS)
#include "nc_prefill_global_inventory.hpp"
#endif
#endif
#endif
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE) && (!defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE) || !defined(NC_EXPERIMENTAL_PREFILL_BORROW) || !defined(NC_EXPERIMENTAL_PREFILL_GLOBALS))
#error "P1 active candidate needs all reviewed workspace/borrow/global prerequisites"
#endif
#include "nc_vision_retained.hpp"
#include "nc_slot_row_abi.hpp"
#include "nc_r81_f1_multi_plan.hpp"
#include "nc_q8_service_cohort.hpp"
#include <memory>

namespace iqtab {
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
}  // namespace iqtab

#ifndef NEMOCHONK_VERSION
#define NEMOCHONK_VERSION "0.0.0"
#endif

namespace {

using namespace strata::nemochonk;
using Clock = std::chrono::steady_clock;
static double now_s() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }

// GGUF & lossless repacked Metal kernel codec IDs (must match nc_kernels.metal)
enum : uint32_t {
    MC_IQ1_M      = 32,
    MC_IQ2_XXS    = 33,
    MC_IQ2_XS     = 34,
    MC_IQ2_S      = 35,
    MC_IQ3_XXS    = 36,
    MC_IQ3_S      = 37,
    MC_IQ4_XS     = 38,
    MC_Q4_K       = 39,
    MC_Q8_0       = 40,
    MC_RP_Q2      = 42,
    MC_RP_Q3      = 43,
    MC_RP_Q4_3S   = 44,
    MC_RP_Q4_3XXS = 45,
    MC_GGUF_MXFP4 = 46, // GGML type 39, 17 bytes per 32 values; NOT native CODEC_MXFP4
    MC_BF16       = 100,
    MC_F32        = 101,
};

struct HostDeviceIqTables {
    uint64_t iq1s_grid[2048];
    uint64_t iq2s_grid[1024];
    uint64_t iq2xs_grid[512];
    uint64_t iq2xxs_grid[256];
    uint32_t iq3s_grid[512];
    uint32_t iq3xxs_grid[256];
    uint8_t  ksigns_iq2xs[128];
    int8_t   kvalues_iq4nl[16];
    uint8_t  kmask_iq2xs[8];
    uint8_t  pad[8];
};
static_assert(sizeof(HostDeviceIqTables) == 33952, "HostDeviceIqTables layout mismatch");

static uint32_t gguf_type_to_metal_code(uint32_t gt) {
    switch (gt) {
        case 0:  return MC_F32;
        case 8:  return MC_Q8_0;
        case 12: return MC_Q4_K;
        case 16: return MC_IQ2_XXS;
        case 17: return MC_IQ2_XS;
        case 18: return MC_IQ3_XXS;
        case 21: return MC_IQ3_S;
        case 22: return MC_IQ2_S;
        case 23: return MC_IQ4_XS;
        case 29: return MC_IQ1_M;
        case 30: return MC_BF16;
        case 39: return MC_GGUF_MXFP4;
        default: return 0;
    }
}

static uint32_t metal_code_sbb(uint32_t c) {
    switch (c) {
        case MC_IQ1_M:      return 56;
        case MC_IQ2_XXS:    return 66;
        case MC_IQ2_XS:     return 74;
        case MC_IQ2_S:      return 82;
        case MC_IQ3_XXS:    return 98;
        case MC_IQ3_S:      return 110;
        case MC_IQ4_XS:     return 136;
        case MC_Q4_K:       return 144;
        case MC_Q8_0:       return 272;
        case MC_GGUF_MXFP4: return 136;
        case MC_RP_Q2:      return 80;
        case MC_RP_Q3:      return 108;
        case MC_RP_Q4_3S:   return 136;
        case MC_RP_Q4_3XXS: return 136;
        default:            return 0;
    }
}

static uint64_t metal_matrix_bytes(uint32_t c, uint64_t rows, uint64_t cols) {
    if (c == MC_F32)  return rows * cols * 4ull;
    if (c == MC_BF16) return rows * cols * 2ull;
    if (c == MC_Q8_0) return rows * (cols / 32ull) * 34ull;
    if (c == MC_GGUF_MXFP4) return cols % 32ull ? 0ull : rows * (cols / 32ull) * 17ull;
    const uint32_t sbb = metal_code_sbb(c);
    return sbb ? rows * (cols / 256ull) * uint64_t(sbb) : 0ull;
}

static uint32_t repack_target_code(uint32_t c) {
    switch (c) {
        case MC_IQ1_M:   return MC_RP_Q2;
        case MC_IQ2_XXS:
        case MC_IQ2_XS:
        case MC_IQ2_S:   return MC_RP_Q3;
        case MC_IQ3_S:   return MC_RP_Q4_3S;
        case MC_IQ3_XXS: return MC_RP_Q4_3XXS;
        default:         return 0;
    }
}

static int repack_priority(uint32_t c) {
    switch (c) {
        case MC_IQ1_M:   return 600;
        case MC_IQ2_XXS: return 500;
        case MC_IQ2_XS:  return 450;
        case MC_IQ2_S:   return 400;
        case MC_IQ3_XXS: return 350;
        case MC_IQ3_S:   return 300;
        default:         return 0;
    }
}

static bool is_gguf_fast_code(uint32_t c) {
    return (c >= MC_IQ4_XS && c <= MC_Q8_0) || (c >= MC_RP_Q2 && c <= MC_RP_Q4_3XXS) || c == MC_BF16 || c == MC_F32;
}

static bool is_rp_exp_code(uint32_t c) {
    return c >= MC_RP_Q2 && c <= MC_RP_Q4_3XXS;
}

static uint32_t rd32_le(const uint8_t* p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd64_le(const uint8_t* p) { uint64_t v; memcpy(&v, p, 8); return v; }

struct Tensor {
    uint64_t off = 0;  // within section 1
    uint32_t rows = 0, cols = 0;
    uint32_t code = 0;  // kernel code (3,4,6,7,8,9, 32..45 GGUF/RP, 100 = bf16, 101 = f32)
    bool fwht = false;
    bool ok = false;
};

struct GemvP {
    uint32_t rows, K, ldx, ldy, M, acc, code, pad;
};
struct ExpertP {
    uint32_t stage, moe_slot, nwork, pad;
};
struct ExpertGpuDesc {
    uint64_t w1_addr;
    uint64_t w2_addr;
    uint32_t w1_code;
    uint32_t w2_code;
    uint32_t flags;
    uint32_t pad;
};
static_assert(sizeof(ExpertGpuDesc) == 32, "ExpertGpuDesc layout");

static uint32_t kernel_code(uint8_t id) {
    switch (id) {
        case CODEC_S3_K: return 3;
        case CODEC_S4_K: return 4;
        case CODEC_S6_K: return 6;
        case CODEC_S2_E8P: return 7;
        case CODEC_S8_K: return 8;
        case CODEC_MXFP4: return 9;
        case CODEC_BF16: return 100;
        case CODEC_F32: return 101;
        default: return 0;
    }
}

struct Engine {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> q = nil;
    id<MTLLibrary> lib = nil;
    id<MTLLibrary> q4_kv_lib = nil;
    bool dsa_kv_q4 = false;
    size_t dsa_kv_row_bytes() const { return dsa_kv_q4 ? 144u : 512u; }
    const char* dsa_kv_format() const { return dsa_kv_q4 ? "q4_0" : "fp16"; }
    std::map<std::string, id<MTLComputePipelineState>> pso;
    std::unordered_map<const char*, id<MTLComputePipelineState>> pso_ptr;

    NemoChonkPackReader reader;
    uint8_t* map = nullptr;
    size_t map_len = 0;
    dev_t map_device = 0;
    ino_t map_inode = 0;
    // Declared before GPU buffers so the additional mmap outlives their destruction.
    std::shared_ptr<uint8_t> gguf_shard2;
    id<MTLBuffer> sec1 = nil, sec3 = nil;
    std::vector<id<MTLBuffer>> sec4_chunks;
    uint64_t sec1_off = 0;
    std::map<std::string, Tensor> tens;
    std::vector<uint32_t> moe_w1_code, moe_w2_code;
    static const char* gguf_exp_fused_k(uint32_t code) {
        switch (code) {
            case MC_IQ1_M: return "nc_moe_fused_iq1m";
            case MC_IQ2_XXS: return "nc_moe_fused_iq2xxs";
            case MC_IQ2_XS: return "nc_moe_fused_iq2xs";
            case MC_IQ2_S: return "nc_moe_fused_iq2s";
            case MC_IQ3_XXS: return "nc_moe_fused_iq3xxs";
            case MC_IQ3_S: return "nc_moe_fused_iq3s";
            case MC_IQ4_XS: return "nc_moe_fused_iq4xs";
            default: return nullptr;
        }
    }
    static const char* gguf_exp_dedup_k(uint32_t code) {
        switch (code) {
            case MC_IQ1_M: return "nc_moe_fused_dedup_iq1m";
            case MC_IQ2_XXS: return "nc_moe_fused_dedup_iq2xxs";
            case MC_IQ2_XS: return "nc_moe_fused_dedup_iq2xs";
            case MC_IQ2_S: return "nc_moe_fused_dedup_iq2s";
            case MC_IQ3_XXS: return "nc_moe_fused_dedup_iq3xxs";
            case MC_IQ3_S: return "nc_moe_fused_dedup_iq3s";
            case MC_IQ4_XS: return "nc_moe_fused_dedup_iq4xs";
            default: return nullptr;
        }
    }
    static const char* gguf_exp_mpp_k(uint32_t code, bool act_out_h, bool half_in) {
        if (act_out_h) {
            switch (code) {
                case MC_IQ1_M: return "nc_expert_gemm_mpp_iq1m_32_acth";
                case MC_IQ2_XXS: return "nc_expert_gemm_mpp_iq2xxs_32_acth";
                case MC_IQ2_XS: return "nc_expert_gemm_mpp_iq2xs_32_acth";
                case MC_IQ2_S: return "nc_expert_gemm_mpp_iq2s_32_acth";
                case MC_IQ3_XXS: return "nc_expert_gemm_mpp_iq3xxs_32_acth";
                case MC_IQ3_S: return "nc_expert_gemm_mpp_iq3s_32_acth";
                case MC_IQ4_XS: return "nc_expert_gemm_mpp_iq4xs_32_acth";
                default: return nullptr;
            }
        }
        if (half_in) {
            switch (code) {
                case MC_IQ1_M: return "nc_expert_gemm_mpp_iq1m_32h";
                case MC_IQ2_XXS: return "nc_expert_gemm_mpp_iq2xxs_32h";
                case MC_IQ2_XS: return "nc_expert_gemm_mpp_iq2xs_32h";
                case MC_IQ2_S: return "nc_expert_gemm_mpp_iq2s_32h";
                case MC_IQ3_XXS: return "nc_expert_gemm_mpp_iq3xxs_32h";
                case MC_IQ3_S: return "nc_expert_gemm_mpp_iq3s_32h";
                case MC_IQ4_XS: return "nc_expert_gemm_mpp_iq4xs_32h";
                default: return nullptr;
            }
        }
        return nullptr;
    }
    std::vector<int> lids;
    std::map<int, int> moe_slot;
    uint64_t e8p_off = 0;
    id<MTLResidencySet> resset = nil;
    bool is_gguf = false;
    bool all_exp_repacked = false;
    bool all_trunk_fast = false;
    id<MTLBuffer> ONES768 = nil;

    // scratch
    uint32_t TMAX = getenv("NC_TMAX") ? uint32_t(atoi(getenv("NC_TMAX"))) : 4096u;
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
    // 0 means original engine path. Bound by reviewed bank adapter only.
    uint32_t prefill_active_rows=0;
    bool p1_native_poisoned=false;
    bool p1_allocation_only=false; // static candidate has no inference authorization
    uint64_t p1_encoder_calls=0; // probe counts actual compute encoder entry; no GPU requests added
    ncprefill::Identity p1_init_staging{}; // actual load_mtp transient, non-owning receipt
    ncprefill::Inventory p1_retained_init; // only exact known staging still retained by original set
    bool prefill_rows_fit(uint32_t rows,uint32_t pos) const {
        const auto cap=prefill_active_rows?prefill_active_rows:TMAX;
        return cap>=16&&cap<=TMAX&&rows&&rows<=cap&&pos<=maxctx&&rows<=maxctx-pos;
    }
    void require_prefill_rows(uint32_t rows,uint32_t pos,const char* op) const {
        if(p1_native_poisoned||p1_allocation_only||(prefill_active_rows&&!prefill_rows_fit(rows,pos))){
            fprintf(stderr,"P1 row capacity blocked op=%s rows=%u cap=%u\n",op,rows,prefill_active_rows);
            // Research only: fail safe rather than continue undersized dispatch.
            exit(5);
        }
    }
#endif
    uint32_t maxctx = 32768;
    uint32_t scores_bq = 256u;
    uint64_t est_base_bytes = 0;
    bool tight_ws = false;

    uint64_t effective_ws_bytes() const {
        uint64_t ws = uint64_t([dev recommendedMaxWorkingSetSize]);
        if (const char* v = getenv("NC_MAX_WS_GIB")) {
            const double g = atof(v);
            if (g > 0.0) ws = uint64_t(g * double(1ull << 30));
        }
        return ws;
    }
    static uint64_t est_scratch_bytes(uint32_t T, uint32_t ctx) {
        const uint64_t t = uint64_t(T);
        // Dominant per-token scratch buffers in alloc_scratch + alloc_fast (~768 KiB/tok) + SCORES (<=256 MiB) + GDP state (~30 MiB)
        const uint64_t per_tok = (3ull * 3072 * 2 + 3072 * 5 + 18528 + 16896 + 24 * 128 * 4 + 1536 * 3 + 4096 * 3 + 512 * 3 +
                                  2048 + 10 * 4096 * 3 + 10 * 768 + 12288 * 2 + 4096 * 2 + 4736 + 1280) * 4ull +
                                 (10ull * 4096 * 2) * 2ull;
        const uint64_t max_q = (256ull << 20) / std::max<uint64_t>(1ull, uint64_t(ctx) * 4ull);
        const uint64_t bq = std::max<uint64_t>(1ull, std::min<uint64_t>({t, 256ull, max_q}));
        return t * per_tok + bq * uint64_t(ctx) * 4ull + (96ull << 20);
    }
    static uint64_t est_kv_bytes(uint32_t ctx) {
        return uint64_t(ctx) * 8ull * (256ull * 2ull + 256ull * 2ull + 128ull * 2ull);  // 8 DSA layers * 1280 B/tok
    }
    id<MTLBuffer> Sa, Sb, X, XH, XS, PROJ, CO, QN, KN, BETA, DECAY, OG, U, UH, UPD;
    id<MTLBuffer> QB, KB, VB, IKR, QIN, QI, WI, SEL, SCORES, ATT, ATTH;
    id<MTLBuffer> RL, IDX, WGT, ZIN, ZINH, HQ, AQ, AHQ, YQ, ZN, HD, HDH, SH, SHH, XSH, ZNH;
    static std::string attn_pf(int lid) { return lid < 0 ? std::string("mtp_layers.0.attention.") : "layers." + std::to_string(lid) + ".attention."; }
    id<MTLBuffer> IDS, LOGITS, PV, PI, OUTTOK, MCNT, MCUR, MOFF, MMETA, MTILES, MORD;
    uint32_t gemm_min_m = 16; uint32_t force_bm = 0;
    bool skip_e = false, skip_g = false, skip_a = false, skip_m = false, skip_h = false; int skm = 0;
    uint32_t er = getenv("NC_ER") ? uint32_t(atoi(getenv("NC_ER"))) : 1u;  // rows per simdgroup of the generic expert GEMV (1, 2, 4)
    uint32_t fr1 = getenv("NC_FR1") ? uint32_t(atoi(getenv("NC_FR1"))) : 2u, fr2 = getenv("NC_FR2") ? uint32_t(atoi(getenv("NC_FR2"))) : 2u;  // routed rows per simdgroup in the fused MoE kernel (1 or 2)
    bool xs_fuse = getenv("NC_NOXS3") == nullptr, xs_ready = false;  // shortcut read of the next MoE block computed inside the previous write_read
    bool mv3_on = getenv("NC_MV3") != nullptr;  // opt-in (no gain measured): shared expert w1 inside the gate/down GEMV dispatch (fused path)
    uint32_t rb_mpp = getenv("NC_RB") ? uint32_t(atoi(getenv("NC_RB"))) : 64u;
    bool gs8 = getenv("NC_NOGS8") == nullptr;  // 8-lane-per-row gdp scan
    int fuse_wr = getenv("NC_FWR") ? atoi(getenv("NC_FWR")) : 0;  // prefill: wide write + next wide read + rotation in one kernel (the decode path's nc_write_read)
    bool half_act = getenv("NC_NOHALFACT") == nullptr;  // prefill: stage-1 activations stored in half for the tensor-op stage 2
    id<MTLBuffer> AQH = nil, AHQH = nil;
    bool s1gen = getenv("NC_S1OLD") == nullptr;  // stage 1 through the generic expert GEMV + act kernel (faster than the 1024-thread fused s1)
    bool fused_moe = getenv("NC_NOFUSED") == nullptr;  // T == 1: routed stage + shared matrix in one dispatch
    uint32_t fix_exp = getenv("NC_FIXEXP") ? uint32_t(atoi(getenv("NC_FIXEXP"))) : 0u;  // debug: route to experts 0..9 (memory-locality probe; wrong output)
    std::map<int, id<MTLBuffer>> kc, vc, ikc;
    std::map<int, int> gdp_idx;
    id<MTLBuffer> CONVALL = nil, RECALL = nil, CHIST = nil, RHIST = nil;

    void init_e8f_and_iq_tables(const uint8_t* e8p_src_2048) {
        if (!E8F) E8F = nb(2048u + sizeof(HostDeviceIqTables));
        uint8_t* base = (uint8_t*)[E8F contents];
        if (e8p_src_2048) memcpy(base, e8p_src_2048, 2048);
        else memset(base, 0, 2048);
        HostDeviceIqTables htab{};
        memcpy(htab.iq1s_grid,     iqtab::iq1s_grid,     sizeof(htab.iq1s_grid));
        memcpy(htab.iq2s_grid,     iqtab::iq2s_grid,     sizeof(htab.iq2s_grid));
        memcpy(htab.iq2xs_grid,    iqtab::iq2xs_grid,    sizeof(htab.iq2xs_grid));
        memcpy(htab.iq2xxs_grid,   iqtab::iq2xxs_grid,   sizeof(htab.iq2xxs_grid));
        memcpy(htab.iq3s_grid,     iqtab::iq3s_grid,     sizeof(htab.iq3s_grid));
        memcpy(htab.iq3xxs_grid,   iqtab::iq3xxs_grid,   sizeof(htab.iq3xxs_grid));
        memcpy(htab.ksigns_iq2xs,  iqtab::ksigns_iq2xs,  sizeof(htab.ksigns_iq2xs));
        memcpy(htab.kvalues_iq4nl, iqtab::kvalues_iq4nl, sizeof(htab.kvalues_iq4nl));
        memcpy(htab.kmask_iq2xs,   iqtab::kmask_iq2xs,   sizeof(htab.kmask_iq2xs));
        memcpy(base + 2048u, &htab, sizeof(htab));
    }

    void init_ones768() {
        if (!ONES768) {
            ONES768 = nb(768u * 4u);
            float* p = (float*)[ONES768 contents];
            for (int i = 0; i < 768; ++i) p[i] = 1.0f;
        }
    }

    bool load_gguf(const std::string& path, std::string& err) {
        is_gguf = true;
        const double t0 = now_s();
        struct RawT {
            std::string name;
            std::vector<uint64_t> dims;
            uint32_t gtype = 0, code = 0, shard = 0;
            uint64_t rel_off = 0, off = 0, bytes = 0;
            uint8_t* base = nullptr;
            uint64_t file_len = 0;
        };
        std::vector<RawT> raws;
        std::unordered_map<std::string, int> rmap;
        int n_blocks = 40, n_experts = 512;
        uint64_t expected_total = 0, expected_shards = 1;
        struct ShardGeometry { uint8_t* base=nullptr; uint64_t length=0, data_start=0; };
        std::array<ShardGeometry,2> shard_geometry{};
        std::array<std::vector<nc_mxmem::Range>,2> raw_chunk_spans{};
        auto bad = [&](const std::string& what) -> bool { err = "GGUF: " + what; return false; };
        auto parse = [&](uint8_t* base, uint64_t len, uint32_t shard) -> bool {
            const uint64_t header_limit = std::min<uint64_t>(len, 64ull << 20);
            uint64_t pos = 0;
            auto need = [&](uint64_t n) -> bool {
                if (pos > header_limit || n > header_limit - pos) return bad("truncated/oversized header");
                return true;
            };
            auto r32 = [&](uint32_t& out) -> bool { if (!need(4)) return false; out = rd32_le(base + pos); pos += 4; return true; };
            auto r64 = [&](uint64_t& out) -> bool { if (!need(8)) return false; out = rd64_le(base + pos); pos += 8; return true; };
            auto rstr = [&](std::string& out) -> bool {
                uint64_t n = 0;
                if (!r64(n) || !need(n)) return false;
                out.assign(reinterpret_cast<const char*>(base + pos), size_t(n)); pos += n; return true;
            };
            auto skip_bytes = [&](uint64_t count, uint64_t stride) -> bool {
                if (count > UINT64_MAX / stride || !need(count * stride)) return false;
                pos += count * stride; return true;
            };
            auto scalar_bytes = [](uint32_t t) -> uint64_t {
                switch(t) {
                    case 0: case 1: case 7: return 1;
                    case 2: case 3: return 2;
                    case 4: case 5: case 6: return 4;
                    case 10: case 11: case 12: return 8;
                    default: return 0;
                }
            };
            auto skip_string = [&]() -> bool { uint64_t n = 0; return r64(n) && skip_bytes(n, 1); };
            auto skip_val = [&](uint32_t vt) -> bool {
                if (uint64_t width = scalar_bytes(vt)) return skip_bytes(1, width);
                if (vt == 8) return skip_string();
                if (vt != 9) return bad("unknown KV type");
                uint32_t et = 0; uint64_t cnt = 0;
                if (!r32(et) || !r64(cnt)) return false;
                if (uint64_t width = scalar_bytes(et)) return skip_bytes(cnt, width);
                if (et != 8 || cnt > (header_limit - pos) / 8) return bad("unsupported or oversized KV array");
                for (uint64_t i = 0; i < cnt; ++i) if (!skip_string()) return false;
                return true;
            };
            if (!need(4) || memcmp(base, "GGUF", 4)) return bad("bad shard magic");
            pos = 4;
            uint32_t ver = 0; uint64_t ntens = 0, nkv = 0;
            if (!r32(ver) || !r64(ntens) || !r64(nkv)) return false;
            if ((ver != 2 && ver != 3) || (shard && ver != 3)) return bad("unsupported GGUF version");
            if (!ntens || ntens > 65536 || nkv > 65536) return bad("invalid header counts");
            uint64_t alignment = 32, sn = UINT64_MAX, sc = UINT64_MAX, st = UINT64_MAX;
            std::string arch;
            std::unordered_map<std::string, bool> keys;
            auto read_split = [&](uint32_t vt, uint64_t& value) -> bool {
                if (vt == 2) { if (!need(2)) return false; value = uint64_t(base[pos]) | (uint64_t(base[pos+1]) << 8); pos += 2; return true; }
                if (vt == 4 || vt == 5) { uint32_t v=0; if (!r32(v)) return false; value=v; return true; }
                return bad("invalid split metadata type");
            };
            for (uint64_t i=0; i<nkv; ++i) {
                std::string k; uint32_t vt=0;
                if (!rstr(k) || !r32(vt)) return false;
                if (!keys.emplace(k,true).second) return bad("duplicate metadata key " + k);
                if (k == "general.architecture") { if (vt != 8 || !rstr(arch)) return bad("invalid architecture metadata"); continue; }
                if (k == "general.alignment" || k == "nemochonk.block_count" || k == "nemochonk.expert_count") {
                    uint32_t v=0; if ((vt!=4 && vt!=5) || !r32(v)) return bad("invalid numeric metadata " + k);
                    if (k=="general.alignment") alignment=v;
                    else if (k=="nemochonk.block_count") { if (v!=40) return bad("unsupported block count"); n_blocks=int(v); }
                    else { if(v!=512) return bad("unsupported expert count"); n_experts=int(v); }
                    continue;
                }
                if (k == "split.no") { if (vt!=2 || !read_split(vt,sn)) return bad("invalid split.no"); continue; }
                if (k == "split.count") { if (vt!=2 || !read_split(vt,sc)) return bad("invalid split.count"); continue; }
                if (k == "split.tensors.count") { if (vt!=5 || !read_split(vt,st)) return bad("invalid split.tensors.count"); continue; }
                // Secondary shard must not silently override tokenizer/model metadata.
                if (shard) return bad("unexpected secondary metadata key " + k);
                if (!skip_val(vt)) return false;
            }
            if (alignment < 1 || alignment > 4096 || (alignment & (alignment-1))) return bad("invalid alignment");
            if ((!shard && arch != "nemochonk") || (shard && !arch.empty() && arch != "nemochonk"))
                return bad("architecture mismatch");
            const bool split = sn != UINT64_MAX || sc != UINT64_MAX || st != UINT64_MAX;
            if (split) {
                if (ver!=3 || sn!=shard || sc!=2 || st!=1048 || ntens>=st) return bad("unsupported/mismatched two-shard metadata");
                if (!shard) { expected_shards=sc; expected_total=st; }
                else if (sc!=expected_shards || st!=expected_total) return bad("split manifest mismatch");
            } else {
                if (shard) return bad("secondary missing split metadata");
                expected_total=ntens;
            }
            const size_t first=raws.size();
            if (ntens > expected_total-first) return bad("tensor count exceeds manifest");
            raws.resize(first+size_t(ntens));
            for (size_t i=first; i<raws.size(); ++i) {
                auto& t=raws[i]; uint32_t nd=0;
                if (!rstr(t.name) || !r32(nd) || t.name.empty() || nd<1 || nd>4) return bad("invalid tensor descriptor");
                t.dims.resize(nd);
                for(auto& d:t.dims) if (!r64(d) || !d || d>UINT32_MAX) return bad("invalid tensor dimension");
                if (!r32(t.gtype) || !r64(t.rel_off)) return false;
                if (!rmap.emplace(t.name,int(i)).second) return bad("duplicate tensor " + t.name);
                t.code=gguf_type_to_metal_code(t.gtype); t.shard=shard; t.base=base; t.file_len=len;
            }
            const uint64_t data_start=(pos+alignment-1)&~(alignment-1);
            if(shard>=shard_geometry.size()||data_start>len)return bad("invalid shard data geometry");
            shard_geometry[shard]={base,len,data_start};
            std::vector<const RawT*> ordered;
            for (size_t i=first; i<raws.size(); ++i) {
                auto& t=raws[i];
                if (data_start>len || t.rel_off>len-data_start || t.rel_off%alignment) return bad("invalid tensor offset: " + t.name);
                t.off=data_start+t.rel_off;
                if (t.gtype==1) {
                    if (!nc_metal_hc_f16_shape(t.name,t.dims,n_blocks)) return bad("unsupported F16 tensor/HC shape: " + t.name);
                    t.bytes=18;
                } else {
                    if (!t.code) return bad("unsupported dtype: " + t.name);
                    const uint64_t cols=t.dims[0];
                    uint64_t rows=1;
                    for(size_t d=1; d<t.dims.size(); ++d) {
                        if (rows>UINT64_MAX/t.dims[d]) return bad("shape overflow: " + t.name);
                        rows*=t.dims[d];
                    }
                    uint64_t block=256, stride=metal_code_sbb(t.code);
                    if (t.code==MC_F32) { block=1; stride=4; }
                    else if (t.code==MC_BF16) { block=1; stride=2; }
                    else if (t.code==MC_Q8_0) { block=32; stride=34; }
                    else if(t.code==MC_GGUF_MXFP4) { block=32; stride=17; }
                    if (!stride || cols%block || cols/block>UINT64_MAX/stride ||
                            rows>UINT64_MAX/((cols/block)*stride)) return bad("invalid tensor byte geometry: " + t.name);
                    t.bytes=rows*(cols/block)*stride;
                    if (t.code==MC_GGUF_MXFP4) {
                        const auto ends = [&](const std::string& suffix) { return t.name.size()>=suffix.size() && t.name.compare(t.name.size()-suffix.size(),suffix.size(),suffix)==0; };
                        const bool up=ends(".ffn_up_exps.weight");
                        const bool down=ends(".ffn_down_exps.weight");
                        if ((!up&&!down) || (t.dims.size()!=3 && !(t.dims.size()==4 && t.dims[3]==1)) || t.dims[2]!=512 ||
                                (up && (cols!=768 || t.dims[1]!=4096)) ||
                                (down && (cols!=4096 || t.dims[1]!=768))) return bad("unsupported MXFP4 expert shape: " + t.name);
                    }
                }
                if (!t.bytes || t.bytes>len-t.off) return bad("tensor exceeds file: " + t.name);
                ordered.push_back(&t);
            }
            std::sort(ordered.begin(),ordered.end(),[](const RawT* a,const RawT* b){return a->off<b->off;});
            uint64_t last=data_start;
            for(const auto* t:ordered){ if(t->off<last) return bad("overlapping tensor: " + t->name); last=t->off+t->bytes; }
            return true;
        };
        if(!parse(map,map_len,0)) return false;
        if(expected_shards==2) {
            const std::string suffix="-00001-of-00002.gguf";
            if(path.size()<suffix.size() || path.compare(path.size()-suffix.size(),suffix.size(),suffix)!=0) return bad("open first named shard");
            const std::string path2=path.substr(0,path.size()-suffix.size())+"-00002-of-00002.gguf";
            int fd=::open(path2.c_str(),O_RDONLY);
            if(fd<0) return bad("missing second shard");
            struct stat st{};
            // Check file identities, not merely names, to reject duplicate/aliased shard files.
            if(fstat(fd,&st)!=0 || !S_ISREG(st.st_mode) || st.st_size<=0 ||
               (st.st_dev==map_device && st.st_ino==map_inode)) { ::close(fd); return bad("invalid or aliased second shard"); }
            const size_t n=size_t(st.st_size);
            void* addr=mmap(nullptr,n,PROT_READ,MAP_SHARED,fd,0); ::close(fd);
            if(addr==MAP_FAILED) return bad("second shard mmap failed");
            gguf_shard2=std::shared_ptr<uint8_t>((uint8_t*)addr,[n](uint8_t* m){munmap(m,n);});
            if(!parse(gguf_shard2.get(),n,1)) return false;
            fprintf(stderr,"[metal] weight-map shard=2 shared-ro bytes=%zu\n",n);
        }
        if(raws.size()!=expected_total) return bad("incomplete tensor manifest");
        const bool has_mxfp4=std::any_of(raws.begin(),raws.end(),[](const RawT& t){return t.code==MC_GGUF_MXFP4;});
        if(has_mxfp4 != mxfp4_source) return bad("MXFP4 GGUF requires exact pinned MXFP4 Metal source (and vice versa)");
        if(has_mxfp4 && expected_shards!=2) return bad("MXFP4 candidate requires paired shards");
        auto find_raw = [&](const std::string& n) -> const RawT* {
            auto it = rmap.find(n);
            return it == rmap.end() ? nullptr : &raws[size_t(it->second)];
        };

        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
            rd.initialCapacity = 256;
            NSError* e2 = nil;
            resset = [dev newResidencySetWithDescriptor:rd error:&e2];
        }
        init_e8f_and_iq_tables(nullptr);
        init_ones768();

        // NC_REPACK: 0 = raw all, 1 (default) = repack trunk only (+0.2 GiB, faster decode/prefill, zero expert RAM bloat), 2 = repack trunk + experts within UMA budget
        const int repack_env = getenv("NC_REPACK") ? atoi(getenv("NC_REPACK")) : 1;
        const bool repack_trunk = (repack_env != 0);

        // Plan all trunk tensors into one 64B-aligned sec1 MTLBuffer
        struct TrunkItem {
            std::string dst_name;
            uint32_t rows = 0, cols = 0;
            uint32_t src_code = 0, dst_code = 0;
            uint64_t src_off = 0, src_bytes = 0, dst_off = 0, dst_bytes = 0;
            const uint8_t* src_base = nullptr;
            bool perm_hh = false;
            int perm_H = 0, perm_nhh = 0, perm_D = 0;
            std::vector<uint8_t> synth;
        };
        std::vector<TrunkItem> titems;
        titems.reserve(1024);
        uint64_t sec1_cursor = 0;
        auto align64 = [](uint64_t v) -> uint64_t { return (v + 63ull) & ~63ull; };

        auto plan_raw = [&](const std::string& dst_name, const RawT* r, bool allow_repack = true,
                            bool perm_hh = false, int pH = 0, int pnhh = 0, int pD = 0) -> bool {
            if (!r) { err = "missing gguf tensor for " + dst_name; return false; }
            if (r->gtype == 1) { err = "GGUF F16 is supported only by HC diagonal adaptation: " + r->name; return false; }
            TrunkItem it{};
            it.dst_name = dst_name;
            it.cols = uint32_t(r->dims.empty() ? 1 : r->dims[0]);
            it.rows = uint32_t(r->dims.size() >= 2 ? r->dims[1] : 1);
            it.src_code = r->code;
            const uint32_t rp = (allow_repack && repack_trunk && (it.cols & 255u) == 0u) ? repack_target_code(r->code) : 0u;
            it.dst_code = rp ? rp : r->code;
            it.src_off = r->off;
            it.src_base = r->base;
            it.src_bytes = r->bytes;
            it.dst_bytes = rp ? metal_matrix_bytes(rp, it.rows, it.cols) : r->bytes;
            it.dst_off = sec1_cursor;
            sec1_cursor = align64(sec1_cursor + it.dst_bytes);
            it.perm_hh = perm_hh; it.perm_H = pH; it.perm_nhh = pnhh; it.perm_D = pD;
            titems.push_back(std::move(it));
            return true;
        };
        auto plan_synth = [&](const std::string& dst_name, uint32_t code, uint32_t rows, uint32_t cols, std::vector<uint8_t> data) {
            TrunkItem it{};
            it.dst_name = dst_name;
            it.rows = rows; it.cols = cols;
            it.src_code = code; it.dst_code = code;
            it.dst_bytes = data.size();
            it.dst_off = sec1_cursor;
            sec1_cursor = align64(sec1_cursor + it.dst_bytes);
            it.synth = std::move(data);
            titems.push_back(std::move(it));
        };
        auto plan_hc_mix_diag = [&](const std::string& dst_name, const RawT* r) -> bool {
            if (!r) { err = "bad hc_mix for " + dst_name; return false; }
            std::vector<uint8_t> buf(12);
            float d3[3];
            if (r->gtype == 1) {
                if (!nc_metal_hc_f16_diag(r->base + r->off, r->bytes, d3)) {
                    err = "bad F16 hc_mix for " + dst_name; return false;
                }
            } else {
                if (r->code != MC_F32 || r->bytes < 36) { err = "bad hc_mix for " + dst_name; return false; }
                const float* m = reinterpret_cast<const float*>(r->base + r->off);
                d3[0] = m[0]; d3[1] = m[4]; d3[2] = m[8];
            }
            memcpy(buf.data(), d3, 12);
            plan_synth(dst_name, MC_F32, 1, 3, std::move(buf));
            return true;
        };

        // Global trunk tensors
        if (!plan_raw("tok_embeddings.weight", find_raw("token_embd.weight"), false)) return false;
        if (!plan_raw("output.weight", find_raw("output.weight"), true)) return false;
        if (!plan_raw("norm.weight", find_raw("output_norm.weight"), false)) return false;
        if (!plan_raw("wide_residual_readout.read_logit", find_raw("hc_head_read.weight"), false)) return false;

        struct MoeLayerRaw {
            int lid;
            const RawT* eu;
            const RawT* ed;
        };
        std::vector<MoeLayerRaw> moe_raws;
        lids.clear();
        moe_slot.clear();
        for (int b = 0; b < n_blocks; ++b) {
            const std::string bp = "blk." + std::to_string(b) + ".";
            const std::string lp = "layers." + std::to_string(b) + ".";
            lids.push_back(b);

            if (const RawT* an = find_raw(bp + "attn_norm.weight")) {
                if (!plan_raw(lp + "attention_norm.weight", an, false)) return false;
                if (!plan_raw(lp + "attention_connection.reader.read_logit", find_raw(bp + "hc_attn_read.weight"), false)) return false;
                if (!plan_raw(lp + "attention_connection.writer.write_logit", find_raw(bp + "hc_attn_write.weight"), false)) return false;
                if (!plan_hc_mix_diag(lp + "attention_connection.writer.discount.retention_logit", find_raw(bp + "hc_attn_mix.weight"))) return false;

                if (const RawT* sa = find_raw(bp + "ssm_a.weight")) {
                    if (sa->code != MC_F32 || sa->bytes != 24 * 4) { err = "bad ssm_a in " + bp; return false; }
                    std::vector<uint8_t> alog_buf(24 * 4);
                    const float* saf = reinterpret_cast<const float*>(sa->base + sa->off);
                    float* alf = reinterpret_cast<float*>(alog_buf.data());
                    for (int h = 0; h < 24; ++h) alf[h] = (saf[h] < 0.0f) ? std::log(-saf[h]) : saf[h];
                    plan_synth(lp + "attention.decay.A_log", MC_F32, 1, 24, std::move(alog_buf));
                    if (!plan_raw(lp + "attention.decay.dt_bias", find_raw(bp + "ssm_dt.bias"), false)) return false;
                    if (!plan_raw(lp + "attention.o_norm.weight", find_raw(bp + "ssm_norm.weight"), false)) return false;
                    if (!plan_raw(lp + "attention.wo.weight", find_raw(bp + "attn_output.weight"), true)) return false;

                    // Permute ssm_conv1d [16896, 4] F32: Q untouched, K [3,24,128]->[24,3,128], V [3,24,64]->[24,3,64]
                    const RawT* cv = find_raw(bp + "ssm_conv1d.weight");
                    if (!cv || cv->code != MC_F32 || cv->bytes != 16896ull * 4 * 4) { err = "bad ssm_conv1d in " + bp; return false; }
                    std::vector<uint8_t> cv_buf(cv->bytes);
                    const uint8_t* cvs = cv->base + cv->off;
                    constexpr size_t cv_rb = 16;
                    memcpy(cv_buf.data(), cvs, 3072 * cv_rb);
                    for (int h = 0; h < 24; ++h) {
                        for (int hh = 0; hh < 3; ++hh) {
                            memcpy(cv_buf.data() + (3072 + (h * 3 + hh) * 128) * cv_rb,
                                   cvs + (3072 + (hh * 24 + h) * 128) * cv_rb, 128 * cv_rb);
                            memcpy(cv_buf.data() + (12288 + (h * 3 + hh) * 64) * cv_rb,
                                   cvs + (12288 + (hh * 24 + h) * 64) * cv_rb, 64 * cv_rb);
                        }
                    }
                    plan_synth(lp + "attention.w_conv1d.weight", MC_F32, 16896, 4, std::move(cv_buf));
                    if (!plan_raw(lp + "attention.wq.weight", find_raw(bp + "attn_q.weight"), true)) return false;
                    if (!plan_raw(lp + "attention.wk.weight", find_raw(bp + "attn_k.weight"), true, true, 24, 3, 128)) return false;
                    if (!plan_raw(lp + "attention.wv.weight", find_raw(bp + "attn_v.weight"), true, true, 24, 3, 64)) return false;
                    if (!plan_raw(lp + "attention.wgate.weight", find_raw(bp + "attn_gate.weight"), true)) return false;
                    if (!plan_raw(lp + "attention.wdecay.weight", find_raw(bp + "ssm_alpha.weight"), false)) return false;
                    if (!plan_raw(lp + "attention.wbeta.weight", find_raw(bp + "ssm_beta.weight"), false, true, 24, 3, 1)) return false;
                } else {
                    if (!plan_raw(lp + "attention.wq.weight", find_raw(bp + "attn_q.weight"), true)) return false;
                    if (!plan_raw(lp + "attention.wk.weight", find_raw(bp + "attn_k.weight"), false)) return false;
                    if (!plan_raw(lp + "attention.wv.weight", find_raw(bp + "attn_v.weight"), false)) return false;
                    if (!plan_raw(lp + "attention.wo.weight", find_raw(bp + "attn_output.weight"), true)) return false;
                    if (!plan_raw(lp + "attention.indexer.q_input_norm.weight", find_raw(bp + "indexer.q_norm.weight"), false)) return false;
                    if (!plan_raw(lp + "attention.indexer.q_input_norm.bias", find_raw(bp + "indexer.q_norm.bias"), false)) return false;
                    if (!plan_raw(lp + "attention.indexer.wq_b.weight", find_raw(bp + "indexer.attn_q_b.weight"), false)) return false;
                    if (!plan_raw(lp + "attention.indexer.wk.weight", find_raw(bp + "indexer.attn_k.weight"), false)) return false;
                    if (!plan_raw(lp + "attention.indexer.k_norm.weight", find_raw(bp + "indexer.k_norm.weight"), false)) return false;
                    if (!plan_raw(lp + "attention.indexer.k_norm.bias", find_raw(bp + "indexer.k_norm.bias"), false)) return false;
                    if (!plan_raw(lp + "attention.indexer.weights_proj.weight", find_raw(bp + "indexer.proj.weight"), false)) return false;
                }
            }

            if (const RawT* fn = find_raw(bp + "ffn_norm.weight")) {
                if (!plan_raw(lp + "ffn_norm.weight", fn, false)) return false;
                if (!plan_raw(lp + "ffn_connection.reader.read_logit", find_raw(bp + "hc_ffn_read.weight"), false)) return false;
                if (!plan_raw(lp + "ffn_connection.writer.write_logit", find_raw(bp + "hc_ffn_write.weight"), false)) return false;
                if (!plan_hc_mix_diag(lp + "ffn_connection.writer.discount.retention_logit", find_raw(bp + "hc_ffn_mix.weight"))) return false;

                if (const RawT* du = find_raw(bp + "ffn_up.weight")) {
                    if (!plan_raw(lp + "ffn.ffn.w1.weight", du, true)) return false;
                    if (!plan_raw(lp + "ffn.ffn.w2.weight", find_raw(bp + "ffn_down.weight"), true)) return false;
                } else if (const RawT* eu = find_raw(bp + "ffn_up_exps.weight")) {
                    const RawT* ed = find_raw(bp + "ffn_down_exps.weight");
                    if (!ed) { err = "missing ffn_down_exps in " + bp; return false; }
                    moe_slot[b] = int(moe_raws.size());
                    moe_raws.push_back({b, eu, ed});
                    if (!plan_raw(lp + "shortcut_moe_reader.read_logit", find_raw(bp + "hc_moe_read.weight"), false)) return false;
                    if (!plan_raw(lp + "shortcut_moe_pre_norm.weight", find_raw(bp + "ffn_pre_exp_norm.weight"), false)) return false;
                    if (!plan_raw(lp + "gate.weight", find_raw(bp + "ffn_gate_inp.weight"), false)) return false;
                    if (!plan_raw(lp + "router_biases", find_raw(bp + "exp_probs_b.bias"), false)) return false;
                    if (!plan_raw(lp + "routed_expert_down_proj.weight", find_raw(bp + "ffn_latent_down.weight"), true)) return false;
                    if (!plan_raw(lp + "routed_expert_up_proj.weight", find_raw(bp + "ffn_latent_up.weight"), true)) return false;
                    if (const RawT* rn = find_raw(bp + "ffn_routed_norm.weight")) {
                        if (!plan_raw(lp + "routed_expert_norm.weight", rn, false)) return false;
                    }
                    if (!plan_raw(lp + "shared_experts.w1.weight", find_raw(bp + "ffn_up_shexp.weight"), true)) return false;
                    if (!plan_raw(lp + "shared_experts.w2.weight", find_raw(bp + "ffn_down_shexp.weight"), true)) return false;
                }
            }
        }

        // Allocate sec1 MTLBuffer and populate trunk (CPU copy/permute + batched GPU lossless repack!)
        sec1 = nb(size_t(sec1_cursor));
        if (!sec1) { err = "failed to allocate GGUF trunk buffer (" + std::to_string(sec1_cursor >> 20) + " MiB)"; return false; }
        uint8_t* sec1_ptr = (uint8_t*)[sec1 contents];

        struct RepackJob {
            id<MTLBuffer> src_buf;
            uint64_t src_off;
            id<MTLBuffer> dst_buf;
            uint64_t dst_off;
            uint32_t nsb;
            uint32_t src_code;
        };
        std::vector<RepackJob> trunk_rp_jobs;
        uint64_t rp_stage_bytes = 0;
        for (const auto& it : titems) {
            if (it.dst_code != it.src_code) rp_stage_bytes = align64(rp_stage_bytes + it.src_bytes);
        }
        id<MTLBuffer> rp_stage = rp_stage_bytes ? [dev newBufferWithLength:size_t(rp_stage_bytes) options:MTLResourceStorageModeShared] : nil;
        uint8_t* stage_ptr = rp_stage ? (uint8_t*)[rp_stage contents] : nullptr;
        uint64_t stage_cur = 0;

        all_trunk_fast = true;
        uint32_t n_trunk_repacked = 0;
        for (const auto& it : titems) {
            Tensor x{};
            x.off = it.dst_off; x.rows = it.rows; x.cols = it.cols; x.code = it.dst_code;
            x.fwht = false; x.ok = true;
            tens[it.dst_name] = x;
            if (!is_gguf_fast_code(x.code)) all_trunk_fast = false;

            if (!it.synth.empty()) {
                memcpy(sec1_ptr + it.dst_off, it.synth.data(), it.synth.size());
                continue;
            }
            const bool need_rp = (it.dst_code != it.src_code);
            uint8_t* copy_dst = need_rp ? (stage_ptr + stage_cur) : (sec1_ptr + it.dst_off);
            const uint8_t* src = it.src_base + it.src_off;
            if (it.perm_hh) {
                const size_t rb = size_t(metal_matrix_bytes(it.src_code, 1, it.cols));
                for (int h = 0; h < it.perm_H; ++h) {
                    for (int hh = 0; hh < it.perm_nhh; ++hh) {
                        const size_t sr0 = size_t(hh * it.perm_H + h) * size_t(it.perm_D);
                        const size_t dr0 = size_t(h * it.perm_nhh + hh) * size_t(it.perm_D);
                        memcpy(copy_dst + dr0 * rb, src + sr0 * rb, size_t(it.perm_D) * rb);
                    }
                }
            } else {
                memcpy(copy_dst, src, size_t(it.src_bytes));
            }
            if (need_rp) {
                trunk_rp_jobs.push_back({rp_stage, stage_cur, sec1, it.dst_off,
                                         uint32_t((uint64_t(it.rows) * uint64_t(it.cols)) >> 8), it.src_code});
                stage_cur = align64(stage_cur + it.src_bytes);
                ++n_trunk_repacked;
            }
        }
        if (!trunk_rp_jobs.empty()) {
            struct RepackIqPH { uint32_t nsb, src_code, pad0, pad1; };
            run_cb([&]() {
                PSO_SET("nc_repack_iq");
                [E setBuffer:E8F offset:0 atIndex:2];
                for (const auto& j : trunk_rp_jobs) {
                    RepackIqPH rp{j.nsb, j.src_code, 0u, 0u};
                    [E setBuffer:j.src_buf offset:j.src_off atIndex:0];
                    [E setBuffer:j.dst_buf offset:j.dst_off atIndex:1];
                    [E setBytes:&rp length:sizeof(rp) atIndex:3];
                    [E dispatchThreads:MTLSizeMake(j.nsb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            });
        }
        rp_stage = nil;

        // Build MoE expert directory & chunks (with automatic UMA-headroom lossless GPU repacking!)
        const uint64_t page = uint64_t(getpagesize());
        const uint64_t dev_max = uint64_t([dev maxBufferLength]);
        const uint64_t ws = uint64_t([dev recommendedMaxWorkingSetSize]);
        auto align_up_page = [&](uint64_t v) -> uint64_t { return ((v + page - 1) / page) * page; };


        struct ExpTensorPlan {
            int slot;
            bool is_w1;
            const RawT* raw;
            uint32_t dst_code;
            uint64_t per_exp_raw;
            uint64_t per_exp_dst;
            uint64_t dst_total;
            int prio;
            bool do_repack;
            int chunk_id;
            uint64_t chunk_off;
        };
        std::vector<ExpTensorPlan> eplans;
        eplans.reserve(moe_raws.size() * 2);
        uint64_t tot_raw_exp = 0, tot_rp_exp = 0;
        for (size_t s = 0; s < moe_raws.size(); ++s) {
            for (int w = 0; w < 2; ++w) {
                const RawT* r = (w == 0) ? moe_raws[s].eu : moe_raws[s].ed;
                const uint64_t rows = (w == 0) ? 4096ull : 768ull;
                const uint64_t cols = (w == 0) ? 768ull : 4096ull;
                const uint32_t rpc = repack_target_code(r->code);
                const uint64_t pe_raw = metal_matrix_bytes(r->code, rows, cols);
                const uint64_t pe_rp = rpc ? metal_matrix_bytes(rpc, rows, cols) : pe_raw;
                ExpTensorPlan ep{};
                ep.slot = int(s); ep.is_w1 = (w == 0); ep.raw = r;
                ep.dst_code = r->code;
                ep.per_exp_raw = pe_raw; ep.per_exp_dst = pe_raw;
                ep.dst_total = pe_raw * uint64_t(n_experts);
                if (!pe_raw || ep.dst_total != r->bytes || (r->dims.size()!=3 && !(r->dims.size()==4 && r->dims[3]==1)) || r->dims[0]!=cols || r->dims[1]!=rows || r->dims[2]!=uint64_t(n_experts)) { err="GGUF expert geometry mismatch: "+r->name; return false; }
                ep.prio = repack_priority(r->code);
                ep.do_repack = false; ep.chunk_id = -1; ep.chunk_off = 0;
                tot_raw_exp += pe_raw * uint64_t(n_experts);
                tot_rp_exp += pe_rp * uint64_t(n_experts);
                eplans.push_back(ep);
            }
        }

        // Decide which expert tensors to repack within UMA working-set budget
        // Note: repacked tensors drop their raw file mmap pages via MADV_DONTNEED, so net RSS is sum(dst_total) + sec1 + scratch (~6 GiB)
        const uint64_t reserve_bytes = sec1_cursor + (8ull << 30);
        const uint64_t exp_budget = (ws > reserve_bytes) ? (ws - reserve_bytes) : 0ull;
        if (repack_env >= 2) {
            std::vector<size_t> order(eplans.size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = i;
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return eplans[a].prio > eplans[b].prio; });
            uint64_t cur_exp_rss = tot_raw_exp;
            for (size_t idx : order) {
                auto& ep = eplans[idx];
                const uint32_t rpc = repack_target_code(ep.raw->code);
                if (!rpc) continue;
                const uint64_t rows = ep.is_w1 ? 4096ull : 768ull;
                const uint64_t cols = ep.is_w1 ? 768ull : 4096ull;
                const uint64_t pe_rp = metal_matrix_bytes(rpc, rows, cols);
                const uint64_t rp_tot = pe_rp * uint64_t(n_experts);
                const uint64_t raw_tot = ep.per_exp_raw * uint64_t(n_experts);
                const uint64_t new_rss = cur_exp_rss - raw_tot + rp_tot;
                if (repack_env >= 3 || new_rss <= exp_budget) {
                    ep.do_repack = true;
                    ep.dst_code = rpc;
                    ep.per_exp_dst = pe_rp;
                    ep.dst_total = rp_tot;
                    cur_exp_rss = new_rss;
                }
            }
        }

        sec4_chunks.clear();
        const uint64_t rp_chunk_cap = (std::min<uint64_t>(dev_max, 8ull << 30) / page) * page;
        const uint64_t raw_chunk_cap = (std::min<uint64_t>(dev_max, 16ull << 30) / page) * page;

        // 1) Allocate & GPU-repack repacked expert tensors in <=8 GiB chunks
        struct RpChunkBuild {
            std::vector<size_t> plan_idxs;
            uint64_t total_bytes = 0;
        };
        std::vector<RpChunkBuild> rp_chunks;
        for (size_t i = 0; i < eplans.size(); ++i) {
            if (!eplans[i].do_repack) continue;
            const uint64_t need_b = align64(eplans[i].dst_total);
            if (rp_chunks.empty() || rp_chunks.back().total_bytes + need_b > rp_chunk_cap) {
                rp_chunks.push_back({});
            }
            eplans[i].chunk_off = rp_chunks.back().total_bytes;
            rp_chunks.back().total_bytes += need_b;
            rp_chunks.back().plan_idxs.push_back(i);
        }
        uint64_t repacked_exp_bytes = 0;
        size_t n_exp_tensors_repacked = 0;
        struct RepackIqPH { uint32_t nsb, src_code, pad0, pad1; };
        for (const auto& rc : rp_chunks) {
            id<MTLBuffer> dst_buf = nb(size_t(rc.total_bytes));
            if (!dst_buf) { err = "failed to allocate repacked expert chunk"; return false; }
            const int cid = int(sec4_chunks.size());
            sec4_chunks.push_back(dst_buf);
            // GPU-repack each tensor in this chunk from zero-copy mmap, then MADV_DONTNEED raw mmap pages
            for (size_t pi : rc.plan_idxs) {
                auto& ep = eplans[pi];
                ep.chunk_id = cid;
                const uint64_t p_beg = (ep.raw->off / page) * page;
                const uint64_t p_end = std::min(align_up_page(ep.raw->file_len), align_up_page(ep.raw->off + ep.raw->bytes));
                const uint64_t rel = ep.raw->off - p_beg;
                id<MTLBuffer> src_wrap = [dev newBufferWithBytesNoCopy:ep.raw->base + p_beg length:size_t(p_end - p_beg)
                                                               options:MTLResourceStorageModeShared deallocator:nil];
                if (!src_wrap) { err = "newBufferWithBytesNoCopy failed during GGUF expert repack"; return false; }
                const uint32_t nsb = uint32_t((uint64_t(n_experts) * 4096ull * 768ull) >> 8);
                RepackIqPH rp{nsb, ep.raw->code, 0u, 0u};
                run_cb([&]() {
                    PSO_SET("nc_repack_iq");
                    [E setBuffer:src_wrap offset:rel atIndex:0];
                    [E setBuffer:dst_buf offset:ep.chunk_off atIndex:1];
                    [E setBuffer:E8F offset:0 atIndex:2];
                    [E setBytes:&rp length:sizeof(rp) atIndex:3];
                    [E dispatchThreads:MTLSizeMake(nsb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                src_wrap = nil;
                madvise(ep.raw->base + p_beg, size_t(p_end - p_beg), MADV_DONTNEED);
                repacked_exp_bytes += ep.dst_total;
                ++n_exp_tensors_repacked;
            }
        }

        // 2) Zero-copy mmap any remaining non-repacked expert tensors into page-aligned chunks
        std::vector<size_t> raw_idxs;
        for (size_t i = 0; i < eplans.size(); ++i) if (!eplans[i].do_repack) raw_idxs.push_back(i);
        std::sort(raw_idxs.begin(), raw_idxs.end(), [&](size_t a, size_t b) {
            const auto* x=eplans[a].raw; const auto* y=eplans[b].raw;
            return x->shard==y->shard ? x->off<y->off : x->shard<y->shard;
        });
        size_t rpos = 0;
        while (rpos < raw_idxs.size()) {
            const RawT* first_raw=eplans[raw_idxs[rpos]].raw;
            const uint64_t map_aligned_end=align_up_page(first_raw->file_len);
            const uint64_t c_start=(first_raw->off/page)*page;
            uint64_t c_end=std::min(map_aligned_end,align_up_page(first_raw->off+first_raw->bytes));
            if(c_end-c_start>raw_chunk_cap) { err="GGUF expert exceeds mapping cap"; return false; }
            const int cid = int(sec4_chunks.size());
            size_t r0 = rpos++;
            while (rpos < raw_idxs.size()) {
                const RawT* r = eplans[raw_idxs[rpos]].raw;
                if(r->shard!=first_raw->shard) break; // never wrap a range spanning two mappings
                const uint64_t need_end = std::min(map_aligned_end, align_up_page(r->off + r->bytes));
                const uint64_t cand_end = std::max(c_end, need_end);
                const uint64_t r_beg=(r->off/page)*page;
                if (mxfp4_exact_chunks && !nc_mxmem::join(c_start,c_end,r_beg,need_end,raw_chunk_cap,true)) break;
                if (cand_end - c_start > raw_chunk_cap) break;
                c_end = cand_end;
                ++rpos;
            }
            id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:first_raw->base + c_start length:size_t(c_end - c_start)
                                                      options:MTLResourceStorageModeShared deallocator:nil];
            if (!buf) { err = "newBufferWithBytesNoCopy failed for GGUF raw expert chunk"; return false; }
            sec4_chunks.push_back(buf);
            if(mxfp4_exact_chunks || mxfp4_residency_audit)raw_chunk_spans[first_raw->shard].push_back({c_start,c_end});
            if (@available(macOS 15.0, *)) { if (resset) [resset addAllocation:buf]; }
            for (size_t k = r0; k < rpos; ++k) {
                auto& ep = eplans[raw_idxs[k]];
                ep.chunk_id = cid;
                ep.chunk_off = ep.raw->off - c_start;
            }
        }

        // Populate GPU expert directory (sec3)
        const size_t total_exps = moe_raws.size() * size_t(n_experts);
        sec3 = nb(total_exps * sizeof(ExpertGpuDesc));
        if (!sec3) { err = "failed to allocate GGUF expert directory"; return false; }
        ExpertGpuDesc* edst = (ExpertGpuDesc*)[sec3 contents];
        memset(edst, 0, total_exps * sizeof(ExpertGpuDesc));
        moe_w1_code.assign(moe_raws.size(), 0u);
        moe_w2_code.assign(moe_raws.size(), 0u);
        all_exp_repacked = !eplans.empty();
        for (const auto& ep : eplans) {
            if (!is_rp_exp_code(ep.dst_code)) all_exp_repacked = false;
            if (ep.is_w1) moe_w1_code[size_t(ep.slot)] = ep.dst_code;
            else moe_w2_code[size_t(ep.slot)] = ep.dst_code;
            const uint64_t base_addr = [sec4_chunks[size_t(ep.chunk_id)] gpuAddress] + ep.chunk_off;
            for (int e = 0; e < n_experts; ++e) {
                ExpertGpuDesc& d = edst[size_t(ep.slot) * size_t(n_experts) + size_t(e)];
                if (ep.is_w1) {
                    d.w1_addr = base_addr + uint64_t(e) * ep.per_exp_dst;
                    d.w1_code = ep.dst_code;
                } else {
                    d.w2_addr = base_addr + uint64_t(e) * ep.per_exp_dst;
                    d.w2_code = ep.dst_code;
                }
                d.flags = 0u;
                d.pad = 0u;
            }
        }

        fprintf(stderr, "[metal] GGUF loaded: %d blocks (%zu MoE x %d experts), trunk %.2f GiB (%u repacked, fast=%d), "
                        "experts %zu/%zu repacked (%.2f GiB rp / %.2f GiB raw, all_rp=%d, ws=%.1f GiB) across %zu chunks in %.2fs\n",
                n_blocks, moe_raws.size(), n_experts, double(sec1_cursor) / double(1ull << 30), n_trunk_repacked,
                all_trunk_fast ? 1 : 0, n_exp_tensors_repacked, eplans.size(),
                double(repacked_exp_bytes) / double(1ull << 30), double(tot_raw_exp) / double(1ull << 30),
                all_exp_repacked ? 1 : 0, double(ws) / double(1ull << 30), sec4_chunks.size(), now_s() - t0);

        if (is_gguf && !getenv("NC_FR1")) fr1 = 4u;
        if (!alloc_scratch(err)) return false;
        alloc_fast();
        // Optional paired read-only MXFP4 GGUF research only. Keep header,
        // partial boundary pages and every raw expert view intact. No writes.
        if(mxfp4_exact_chunks || mxfp4_residency_audit){
            uint64_t covered=0;
            struct ReleasePlan {
                ShardGeometry geom;
                std::vector<nc_mxmem::Range> uncovered;
                uint64_t wrapped=0,eligible=0,before=0,dirty=0;
            };
            std::array<ReleasePlan,2> plans{};
            auto measure=[&](const ShardGeometry& g,nc_mxmem::Range r,uint64_t& resident,uint64_t& modified){
                constexpr uint64_t window=1ull<<30;
                for(uint64_t pos=r.begin;pos<r.end;){
                    uint64_t n=std::min(window,r.end-pos);
                    std::vector<char> states(size_t(n/page),0);
                    if(mincore(g.base+pos,size_t(n),states.data())!=0)return false;
                    for(unsigned char c:states){resident+=(c&MINCORE_INCORE)?page:0;
                        modified+=(c&(MINCORE_MODIFIED|MINCORE_MODIFIED_OTHER))?page:0;}
                    pos+=n;
                }
                return true;
            };
            // All shards must pass planning and modified-page gate BEFORE
            // invalidating any source page.
            for(unsigned sh=0;sh<expected_shards;++sh){
                auto& p=plans[sh];p.geom=shard_geometry[sh];
                const auto& spans=raw_chunk_spans[sh];
                if(!p.geom.base||spans.empty()||!nc_mxmem::uncovered(p.geom.data_start,p.geom.length,page,spans,p.uncovered))
                    return bad("MXFP4 invalid source-release spans");
                for(auto r:spans)p.wrapped+=r.end-r.begin;
                covered+=p.wrapped;
                for(auto r:p.uncovered)p.eligible+=r.end-r.begin;
                if(mxfp4_residency_audit||mxfp4_release_trunk){
                    for(auto r:p.uncovered)if(!measure(p.geom,r,p.before,p.dirty))return bad("MXFP4 mincore before failed");
                    if(mxfp4_release_trunk&&p.dirty!=0)return bad("MXFP4 source release refused: modified pages");
                }
            }
            if(mxfp4_release_trunk){
                if(repack_env!=0||!mxfp4_source||!mxfp4_exact_chunks)return bad("MXFP4 unsafe release mode");
                for(unsigned sh=0;sh<expected_shards;++sh)
                    for(auto r:plans[sh].uncovered)
                        if(msync(plans[sh].geom.base+r.begin,size_t(r.end-r.begin),MS_INVALIDATE)!=0)
                            return bad("MXFP4 source release failed");
            }
            if(mxfp4_residency_audit||mxfp4_release_trunk){
                for(unsigned sh=0;sh<expected_shards;++sh){
                    const auto& p=plans[sh];uint64_t after=0,dirty_after=0;
                    for(auto r:p.uncovered)if(!measure(p.geom,r,after,dirty_after))return bad("MXFP4 mincore after failed");
                    if(mxfp4_release_trunk&&dirty_after!=0)return bad("MXFP4 source release observed modified pages");
                    fprintf(stderr,"MXFP4_SOURCE_SPANS shard=%u chunks=%zu wrapped_bytes=%llu eligible_full_pages_bytes=%llu resident_before=%llu resident_after=%llu modified_before=%llu modified_after=%llu invalidate_requested=%d\n",sh,raw_chunk_spans[sh].size(),(unsigned long long)p.wrapped,(unsigned long long)p.eligible,(unsigned long long)p.before,(unsigned long long)after,(unsigned long long)p.dirty,(unsigned long long)dirty_after,int(mxfp4_release_trunk));
                }
            }
            fprintf(stderr,"MXFP4_CHUNK_PLAN exact=%d chunks=%zu mapped_bytes=%llu expert_payload_bytes=%llu\n",int(mxfp4_exact_chunks),sec4_chunks.size(),(unsigned long long)covered,(unsigned long long)tot_raw_exp);
        }
        if (resset) {
            [resset commit];
            [resset requestResidency];
            [q addResidencySet:resset];
        }
        return true;
    }

    bool load(const std::string& path, const std::string& metallib, uint32_t ctx, std::string& err) {
        maxctx = ctx;
        @autoreleasepool {
            dev = MTLCreateSystemDefaultDevice();
            if (!dev) { err = "no Metal device"; return false; }
            q = [dev newCommandQueue];
            NSError* ne = nil;
            if(!r8_runtime_msl_text.empty()){
                // CLI has SHA-pinned the exact byte string before model open;
                // consume those bytes, never reread path (TOCTOU-safe).
                NSString* source=[[NSString alloc] initWithBytes:r8_runtime_msl_text.data() length:r8_runtime_msl_text.size() encoding:NSUTF8StringEncoding];
                if(!source){err="R8 runtime MSL invalid UTF8";return false;}
                MTLCompileOptions* opt=[MTLCompileOptions new];
                opt.languageVersion=MTLLanguageVersion4_0;opt.fastMathEnabled=NO;opt.preprocessorMacros=@{};
                lib=[dev newLibraryWithSource:source options:opt error:&ne];
                if(!lib){err=std::string("R8 runtime MSL compile: ")+(ne?[[ne localizedDescription] UTF8String]:"?");return false;}
                fprintf(stderr,"R8_RUNTIME_MSL_LOADED source_sha256=%s symbols=%lu language=4.0 fast_math=0 default_macros=1 offline_equivalence=NOT_VERIFIED\n",
                        r8_runtime_msl_sha.c_str(), (unsigned long)[[lib functionNames] count]);
            }else lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib.c_str()]] error:&ne];
            if (!lib) { err = std::string("metallib: ") + (ne ? [[ne localizedDescription] UTF8String] : "?"); return false; }
            if (dsa_kv_q4) {
                MTLCompileOptions* opt = [[MTLCompileOptions alloc] init];
                opt.fastMathEnabled = NO;
                q4_kv_lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:nc_dsa_q4_msl] options:opt error:&ne];
                if (!q4_kv_lib) { err = std::string("Q4 KV Metal source: ") + (ne ? [[ne localizedDescription] UTF8String] : "?"); return false; }
                const char* kernels[] = {"nc_q4_dsa_kv_write", "nc_q4_dsa_attn", "nc_q4_dsa_attn_part"};
                const unsigned tg[] = {256,512,512};
                for (unsigned i=0;i<3;++i) {
                    id<MTLFunction> fn = [q4_kv_lib newFunctionWithName:[NSString stringWithUTF8String:kernels[i]]];
                    if (!fn) { err=std::string("Q4 KV missing kernel: ")+kernels[i]; return false; }
                    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&ne];
                    if (!ps || [ps threadExecutionWidth]!=32 || [ps maxTotalThreadsPerThreadgroup]<tg[i] ||
                        [ps staticThreadgroupMemoryLength]>[dev maxThreadgroupMemoryLength]) {
                        err=std::string("Q4 KV unsupported pipeline geometry: ")+kernels[i]+(ne ? [[ne localizedDescription] UTF8String] : ""); return false;
                    }
                    pso[kernels[i]]=ps;
                }
            }

        }
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open pack"; return false; }
        struct stat st {};
        if (fstat(fd,&st)!=0 || !S_ISREG(st.st_mode) || st.st_size<=0) { ::close(fd); err="invalid weight file"; return false; }
        map_len = size_t(st.st_size);
        map_device=st.st_dev; map_inode=st.st_ino;
        const char* map_ro_env = getenv("NC_MAP_RO");
        const std::string split_suffix="-00001-of-00002.gguf";
        const bool named_split=path.size()>=split_suffix.size() && path.compare(path.size()-split_suffix.size(),split_suffix.size(),split_suffix)==0;
        const bool map_ro = named_split || (map_ro_env && strcmp(map_ro_env, "1") == 0);
        void* p = mmap(nullptr, map_len, map_ro ? PROT_READ : (PROT_READ | PROT_WRITE),
                       map_ro ? MAP_SHARED : MAP_PRIVATE, fd, 0);
        fprintf(stderr, "[metal] weight-map main=%s bytes=%zu\n", map_ro ? "shared-ro" : "private-rw", map_len);
        ::close(fd);
        if (p == MAP_FAILED) { err = "mmap failed"; return false; }
        map = (uint8_t*)p;
        if (map_len >= 32 && memcmp(map, "GGUF", 4) == 0) {
            return load_gguf(path,err);
        }
        if(mxfp4_source){err="MXFP4 source requires GGUF";return false;}
        if (dsa_kv_q4) { err = "experimental Metal Q4 KV currently supports native GGUF only"; return false; }
        if (!reader.open(path, err, /*metadata_only=*/true)) return false;
        const auto& h = reader.header();
        auto wrap = [&](int sid, id<MTLBuffer> __strong& out) -> bool {
            const auto& s = h.sections[sid];
            if (s.byte_length == 0) return true;
            out = [dev newBufferWithBytesNoCopy:map + s.file_offset length:s.byte_length
                                        options:MTLResourceStorageModeShared deallocator:nil];
            if (!out) { err = "newBufferWithBytesNoCopy failed for section " + std::to_string(sid); return false; }
            return true;
        };
        if (!wrap(1, sec1)) return false;
        if (!wrap(2, sec2)) return false;
        // Respect macOS recommendedMaxWorkingSetSize (#10564): on 48 GB Macs (~36 GiB working set),
        // default TMAX=4096 scratch (~3.6 GiB) + large ctx KV + residency-set pinning exceeds the working set
        // and triggers kIOGPUCommandBufferCallbackErrorOutOfMemory. Step down TMAX / maxctx gracefully first.
        {
            const uint64_t ws = effective_ws_bytes();
            const uint64_t pack_bytes = uint64_t(h.sections[1].byte_length) + uint64_t(h.sections[2].byte_length) + uint64_t(h.sections[4].byte_length);
            const bool tmax_env = getenv("NC_TMAX") != nullptr;
            uint64_t need = pack_bytes + est_scratch_bytes(TMAX, maxctx) + est_kv_bytes(maxctx);
            if (ws > 0 && !tmax_env && need > (ws * 90ull) / 100ull) {
                const uint32_t old_t = TMAX;
                const uint32_t steps[] = {1024u, 512u, 256u};
                for (uint32_t cand : steps) {
                    if (cand >= TMAX) continue;
                    TMAX = cand;
                    need = pack_bytes + est_scratch_bytes(TMAX, maxctx) + est_kv_bytes(maxctx);
                    if (need <= (ws * 90ull) / 100ull) break;
                }
                if (TMAX < old_t) {
                    fprintf(stderr, "[metal] working set %.2f GiB (model %.2f GiB): stepping down prefill chunk TMAX %u -> %u to fit memory\n",
                            double(ws) / double(1ull << 30), double(pack_bytes) / double(1ull << 30), old_t, TMAX);
                }
            }
            if (ws > 0 && need > (ws * 96ull) / 100ull && maxctx > 8192u) {
                const uint32_t old_ctx = maxctx;
                while (maxctx > 8192u && need > (ws * 96ull) / 100ull) {
                    maxctx = std::max<uint32_t>(8192u, maxctx / 2u);
                    need = pack_bytes + est_scratch_bytes(TMAX, maxctx) + est_kv_bytes(maxctx);
                }
                if (maxctx < old_ctx) {
                    fprintf(stderr, "[metal] working set %.2f GiB: stepping down context %u -> %u to avoid Metal OOM\n",
                            double(ws) / double(1ull << 30), old_ctx, maxctx);
                }
            }
            est_base_bytes = need;
            tight_ws = (ws > 0 && need > (ws * 90ull) / 100ull);
            if (tight_ws) {
                fprintf(stderr, "[metal] tight working set (est %.2f GiB vs %.2f GiB recommended): skipping eager residency-set pinning\n",
                        double(need) / double(1ull << 30), double(ws) / double(1ull << 30));
            }
        }
        // residency (create early so build_chunked_sec4 and nb() register all allocations; skipped when tight_ws so macOS can page shared buffers cleanly)
        if (!tight_ws) {
            if (@available(macOS 15.0, *)) {
                MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
                rd.initialCapacity = 256;
                NSError* e2 = nil;
                resset = [dev newResidencySetWithDescriptor:rd error:&e2];
                if (resset) {
                    [resset addAllocation:sec1];
                    if (sec2) [resset addAllocation:sec2];
                }
            }
        }
        if (!build_chunked_sec4(map, h, reader.experts(), sec3, sec4_chunks, "main", err)) return false;
        if (const auto* b1 = reader.find_section2_blob("draft32k_mxfp4_slab")) dh_slab_off = b1->offset;
        if (const auto* b2 = reader.find_section2_blob("draft32k_ids_i32")) dh_ids_off = b2->offset;
        sec1_off = h.sections[1].file_offset;
        for (const auto& t : reader.trunk_tensors()) {
            Tensor x;
            x.off = t.offset; x.rows = t.rows; x.cols = t.cols; x.code = kernel_code(t.code_id);
            x.fwht = t.fwht128; x.ok = true;
            if (const char* off = getenv("NC_FWHT_OFF")) {  // debug: e=embedding h=lm head t=trunk matrices
                if (t.name == "tok_embeddings.weight" && strchr(off, 'e')) x.fwht = false;
                else if (t.name == "output.weight" && strchr(off, 'h')) x.fwht = false;
                else if (t.name != "tok_embeddings.weight" && t.name != "output.weight" && strchr(off, 't')) x.fwht = false;
            }
            tens[t.name] = x;
        }
        if (!tens.count("sq.e8p_tables")) { err = "pack has no sq.e8p_tables"; return false; }
        e8p_off = tens["sq.e8p_tables"].off;
        init_ones768();
        const auto& m = reader.manifest_json();
        (void)m;
        // block lids from manifest
        lids = {0, 1, 2, 3, 4, 5, 7, 9, 11, 12, 14, 16, 18, 20, 21, 23, 25, 27, 29, 30, 32, 34,
                36, 38, 39, 41, 43, 45, 47, 48, 50, 52, 54, 56, 57, 59, 61, 63, 64, 66, 68, 69, 70, 71};
        const int ml[28] = {5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66};
        for (int i = 0; i < 28; ++i) moe_slot[ml[i]] = i;
        if (is_gguf && !getenv("NC_FR1")) fr1 = 4u;
        if (!alloc_scratch(err)) return false;
        alloc_fast();
        if (resset) {
            [resset commit];
            [resset requestResidency];
            [q addResidencySet:resset];
        }
        return true;
    }

    // Split Section 4 across multiple page-aligned MTLBuffers (each <= min(maxBufferLength, 16 GiB)) so
    // Compact (30.72 GiB) and Ultra (42.21 GiB) load cleanly on 48 GB Macs (maxBufferLength 28.08 GiB, #10360)
    // as well as 128 GB Macs, with zero-overhead direct GPU pointers in the runtime expert directory.
    bool build_chunked_sec4(uint8_t* fbase, const StrataFileHeaderV12& h,
                            const std::vector<StrataExpertEntryV11>& exps,
                            id<MTLBuffer> __strong& out_dir, std::vector<id<MTLBuffer>>& out_chunks,
                            const char* tag, std::string& err) {
        const auto& s4 = h.sections[4];
        out_chunks.clear();
        if (exps.empty() || s4.byte_length == 0) { out_dir = nil; return true; }
        const uint64_t page = uint64_t(getpagesize());
        const uint64_t dev_max = uint64_t([dev maxBufferLength]);
        uint64_t chunk_cap = std::min<uint64_t>(dev_max, 16ull << 30);
        if (const char* env_mb = getenv("NC_SEC4_CHUNK_MB")) {
            const uint64_t req = uint64_t(std::max(64, atoi(env_mb))) << 20;
            chunk_cap = std::min<uint64_t>(chunk_cap, req);
        }
        chunk_cap = (chunk_cap / page) * page;
        if (chunk_cap < page) { err = "device maxBufferLength too small"; return false; }

        std::vector<size_t> order(exps.size());
        for (size_t i = 0; i < exps.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return exps[a].body_offset < exps[b].body_offset; });

        struct ChunkSpan { uint64_t start, end; };
        std::vector<ChunkSpan> spans;
        std::vector<uint32_t> exp_chunk(exps.size(), 0u);
        auto align_up_page = [&](uint64_t v) -> uint64_t { return ((v + page - 1) / page) * page; };

        size_t pos = 0;
        while (pos < order.size()) {
            const uint64_t c_start = (exps[order[pos]].body_offset / page) * page;
            uint64_t c_end = std::min<uint64_t>(s4.byte_length, align_up_page(exps[order[pos]].body_offset + exps[order[pos]].body_bytes));
            if (c_end - c_start > chunk_cap) {
                err = std::string("single expert slab exceeds chunk limit (") + tag + ")";
                return false;
            }
            const uint32_t cid = uint32_t(spans.size());
            exp_chunk[order[pos]] = cid;
            ++pos;
            while (pos < order.size()) {
                const auto& e = exps[order[pos]];
                const uint64_t need_end = std::min<uint64_t>(s4.byte_length, align_up_page(e.body_offset + e.body_bytes));
                const uint64_t cand_end = std::max(c_end, need_end);
                if (cand_end - c_start > chunk_cap) break;
                c_end = cand_end;
                exp_chunk[order[pos]] = cid;
                ++pos;
            }
            spans.push_back({c_start, c_end});
        }

        out_chunks.reserve(spans.size());
        for (size_t c = 0; c < spans.size(); ++c) {
            const uint64_t len = spans[c].end - spans[c].start;
            id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:fbase + s4.file_offset + spans[c].start
                                                       length:size_t(len)
                                                      options:MTLResourceStorageModeShared
                                                  deallocator:nil];
            if (!buf) {
                err = "newBufferWithBytesNoCopy failed for section 4 chunk " + std::to_string(c) +
                      " (" + std::to_string(len >> 20) + " MiB, maxBufferLength=" + std::to_string(dev_max >> 20) + " MiB)";
                return false;
            }
            out_chunks.push_back(buf);
            if (@available(macOS 15.0, *)) { if (resset) [resset addAllocation:buf]; }
        }

        out_dir = nb(exps.size() * sizeof(ExpertGpuDesc));
        if (!out_dir) { err = "failed to allocate GPU expert directory"; return false; }
        ExpertGpuDesc* dst = (ExpertGpuDesc*)[out_dir contents];
        for (size_t i = 0; i < exps.size(); ++i) {
            const auto& e = exps[i];
            const uint32_t cid = exp_chunk[i];
            const uint64_t base_addr = [out_chunks[cid] gpuAddress];
            const uint64_t rel = e.body_offset - spans[cid].start;
            dst[i].w1_addr = base_addr + rel;
            dst[i].w2_addr = base_addr + rel + uint64_t(e.w2_offset);
            dst[i].w1_code = uint32_t(e.w1_code_id);
            dst[i].w2_code = uint32_t(e.w2_code_id);
            uint32_t fl = uint32_t(e.flags);
            if (e.w1_code_id == CODEC_MXFP4) fl &= ~1u;
            if (e.w2_code_id == CODEC_MXFP4) fl &= ~2u;
            dst[i].flags = fl;
            dst[i].pad = 0u;
        }
        fprintf(stderr, "[metal] sec4 (%s): %.2f GiB across %zu chunk(s) (cap %.2f GiB, dev max %.2f GiB)\n",
                tag, double(s4.byte_length) / double(1ull << 30), out_chunks.size(),
                double(chunk_cap) / double(1ull << 30), double(dev_max) / double(1ull << 30));
        return true;
    }

    std::vector<id<MTLBuffer>> on_boundary;  // see nb()
    id<MTLBuffer> nb(size_t bytes) {
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE) && defined(NC_EXPERIMENTAL_PREFILL_BORROW)
        if(prefill_active_rows&&!p1_allocation_only){
            p1_native_poisoned=true;fprintf(stderr,"P1 unexpected native nb during active bank binding\n");std::_Exit(5);
        }
#endif
        if (bytes == 0 || uint64_t(bytes) > uint64_t([dev maxBufferLength])) return nil;
        id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        // On M1, MPSMatrixMultiplication writes wrong rows where its result buffer crosses a 2 GiB boundary of the GPU address space.
        // Take another buffer then, and keep the rejected (never touched) one, so that nothing else is placed on the boundary.
        const bool m1 = [dev supportsFamily:MTLGPUFamilyApple7] && ![dev supportsFamily:MTLGPUFamilyApple8];
        for (int i = 0; m1 && b && i < 8 && bytes <= (size_t(1) << 30) && ([b gpuAddress] >> 31) != (([b gpuAddress] + bytes - 1) >> 31); ++i) {
            on_boundary.push_back(b);
            b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        }
        // Metal shared buffers are kernel demand-zeroed on first page fault; skip eager memset on large
        // buffers (> 4 MiB, e.g. 128K-1M KV caches) so unused context pages do not force-fault physical RAM.
        if (b && bytes <= (4u << 20)) memset([b contents], 0, bytes);
        if (@available(macOS 15.0, *)) { if (resset && b) [resset addAllocation:b]; }
        return b;
    }

    bool alloc_scratch(std::string& err) {
        const size_t T = TMAX;
        // Cap SCORES scratch to <= 256 MiB across 128K..1M+ context windows
        const uint64_t max_q_for_256m = (256ull << 20) / std::max<uint64_t>(1ull, uint64_t(maxctx) * 4ull);
        scores_bq = uint32_t(std::max<uint64_t>(1ull, std::min<uint64_t>({uint64_t(TMAX), 256ull, max_q_for_256m})));
        Sa = nb(T * 3 * 3072 * 4); Sb = nb(T * 3 * 3072 * 4);
        X = nb(T * 3072 * 4); XH = nb(T * 3072 * 4); XS = nb(T * 3072 * 4);
        PROJ = nb(T * 18528 * 4); CO = nb(T * 16896 * 4);
        QN = nb(T * 24 * 128 * 4); KN = nb(T * 24 * 3 * 128 * 4); BETA = nb(T * 72 * 4); DECAY = nb(T * 24 * 4);
        OG = nb(T * 1536 * 4); U = nb(T * 1536 * 4); UH = nb(T * 1536 * 4); UPD = nb(T * 3072 * 4);
        QB = nb(T * 4096 * 4); KB = nb(T * 256 * 4); VB = nb(T * 256 * 4); IKR = nb(T * 128 * 4);
        QIN = nb(T * 3072 * 4); QI = nb(T * 512 * 4); WI = nb(T * 4 * 4);
        SEL = nb(T * 2048 * 4); SCORES = nb(size_t(scores_bq) * size_t(maxctx) * 4u); ATT = nb(T * 4096 * 4); ATTH = nb(T * 4096 * 4);
        RL = nb(T * 512 * 4); IDX = nb(T * 10 * 4); WGT = nb(T * 10 * 4);
        ZIN = nb(T * 768 * 4); ZINH = nb(T * 768 * 4);
        HQ = nb((T * 10 + 8) * 4096 * 4); AQ = nb((T * 10 + 8) * 4096 * 4); AHQ = nb((T * 10 + 8) * 4096 * 4); YQ = nb(T * 10 * 768 * 4);
        AQH = nb((T * 10 + 8) * 4096 * 2); AHQH = nb((T * 10 + 8) * 4096 * 2);
        ZN = nb(T * 768 * 4); XSH = nb(T * 3072 * 4); ZNH = nb(T * 768 * 4); UPD2 = nb(T * 3072 * 4);
        HD = nb(T * 12288 * 4); HDH = nb(T * 12288 * 4); SH = nb(T * 4096 * 4); SHH = nb(T * 4096 * 4);
        MCNT = nb(512 * 4); MCUR = nb(512 * 4); MOFF = nb(513 * 4); MMETA = nb(16);
        MTILES = nb((size_t(512) + T * 10) * 16); MORD = nb(size_t(T) * 10 * 4);
        IDS = nb(T * 4); LOGITS = nb(size_t(8) * 262144 * 4); PV = nb(512 * 4); PI = nb(512 * 4); OUTTOK = nb(64);
        for (int lid : lids) {
            const std::string pf = attn_pf(lid);
            if (tens.count(pf + "w_gdp_in.weight") || tens.count(pf + "wgate.weight")) {
                gdp_idx[lid] = int(gdp_idx.size());
            } else if (tens.count(pf + "wq.weight")) {
                kc[lid] = nb(size_t(maxctx) * dsa_kv_row_bytes());
                vc[lid] = nb(size_t(maxctx) * dsa_kv_row_bytes());
                ikc[lid] = nb(size_t(maxctx) * 128 * 2);
                if (!kc[lid] || !vc[lid] || !ikc[lid]) {
                    err = "KV/indexer cache allocation failed for maxctx=" + std::to_string(maxctx);
                    return false;
                }
            }
        }
        CONVALL = nb(std::max<size_t>(1, gdp_idx.size()) * 16896 * 3 * 4);
        RECALL = nb(std::max<size_t>(1, gdp_idx.size()) * 196608 * 4);
        if (!Sa || !LOGITS || !SCORES || !CONVALL || !RECALL) { err = "scratch allocation failed"; return false; }
        return true;
    }

    void reset() {
        tok_slot = 0;
        chain_ids = false;
        memset([CONVALL contents], 0, [CONVALL length]);
        memset([RECALL contents], 0, [RECALL length]);
    }

    id<MTLComputePipelineState> P(const char* name) {
        auto pit = pso_ptr.find(name);
        if (pit != pso_ptr.end()) return pit->second;
        auto it = pso.find(name);
        if (it != pso.end()) {
            pso_ptr.emplace(name, it->second);
            return it->second;
        }
        id<MTLLibrary> src = std::strncmp(name,"nc_q4_dsa_",10)==0 ? q4_kv_lib : lib;
        id<MTLFunction> f = [src newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!f) { fprintf(stderr, "missing kernel %s\n", name); exit(2); }
        NSError* ne = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&ne];
        // These kernels are dispatched with 1024 threads per threadgroup, but on M1 (Apple7) they compile to a lower limit (512 to 896),
        // and dispatching above it gives undefined results. Ask the compiler for a 1024-thread build when the default one is smaller.
        static const std::set<std::string> tg1024 = {"nc_gdp_step", "nc_expert_s1", "nc_gemv_act_rot_1", "nc_gemv_act_rot_2",
                                                     "nc_gemv_act_rot_3", "nc_gemv_act_rot_4", "nc_gemv_act_rot_8"};
        if (p && [p maxTotalThreadsPerThreadgroup] < 1024 && tg1024.count(name)) {
            MTLComputePipelineDescriptor* pd = [[MTLComputePipelineDescriptor alloc] init];
            pd.computeFunction = f;
            pd.maxTotalThreadsPerThreadgroup = 1024;
            p = [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone reflection:nil error:&ne];
        }
        if (!p) { fprintf(stderr, "PSO %s failed: %s\n", name, [[ne localizedDescription] UTF8String]); exit(2); }
        pso[name] = p;
        pso_ptr.emplace(name, p);
        if (getenv("NC_PSOINFO")) fprintf(stderr, "PSO %-26s maxThreads %4lu width %lu tgmem %lu\n", name, (unsigned long)[p maxTotalThreadsPerThreadgroup], (unsigned long)[p threadExecutionWidth], (unsigned long)[p staticThreadgroupMemoryLength]);
        return p;
    }

    const Tensor& T_(const std::string& n) {
        auto it = tens.find(n);
        if (it == tens.end()) { fprintf(stderr, "missing tensor %s\n", n.c_str()); exit(3); }
        return it->second;
    }
    bool has(const std::string& n) const { return tens.count(n) != 0; }

    // ---- encode helpers ----
    id<MTLComputeCommandEncoder> E = nil;
    bool conc = false;  // concurrent dispatch (explicit barriers; measured slower than the serial encoder, off by default) (independent kernels may overlap; hazards on tracked buffers are still ordered)
    void mark_sec4_used(id<MTLComputeCommandEncoder> enc) {
        if (!enc) return;
        for (id<MTLBuffer> b : sec4_chunks) [enc useResource:b usage:MTLResourceUsageRead];
        for (id<MTLBuffer> b : mtp.sec4_chunks) [enc useResource:b usage:MTLResourceUsageRead];
    }
    id<MTLComputeCommandEncoder> new_encoder() {
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
        if(p1_native_poisoned||p1_allocation_only){fprintf(stderr,"P1 poisoned/allocation-only; no GPU encoder\n");exit(5);}
        ++p1_encoder_calls;
#endif
        id<MTLComputeCommandEncoder> enc = conc ? [cur_cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cur_cb computeCommandEncoder];
        mark_sec4_used(enc);
        return enc;
    }

    // per-kernel profiling (NC_PROF=1): one encoder per dispatch with stage-boundary timestamps
    bool prof = false;
    id<MTLCounterSampleBuffer> csb = nil;
    std::vector<const char*> pnames;
    std::map<std::string, std::pair<int, double>> pagg;  // name -> (count, seconds)
    double ticks_per_s = 0;
    id<MTLCommandBuffer> cur_cb = nil;
    void prof_init() {
        id<MTLCounterSet> ts = nil;
        for (id<MTLCounterSet> cs in [dev counterSets])
            if ([[cs name] isEqualToString:MTLCommonCounterSetTimestamp]) ts = cs;
        if (!ts || ![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) { fprintf(stderr, "no timestamp counters\n"); return; }
        MTLCounterSampleBufferDescriptor* d = [MTLCounterSampleBufferDescriptor new];
        d.counterSet = ts;
        d.storageMode = MTLStorageModeShared;
        d.sampleCount = 4096;
        NSError* ne = nil;
        csb = [dev newCounterSampleBufferWithDescriptor:d error:&ne];
        if (!csb) { fprintf(stderr, "counter buffer failed\n"); return; }
        MTLTimestamp c0 = 0, g0 = 0, c1 = 0, g1 = 0;
        [dev sampleTimestamps:&c0 gpuTimestamp:&g0];
        usleep(100000);
        [dev sampleTimestamps:&c1 gpuTimestamp:&g1];
        ticks_per_s = double(g1 - g0) / (double(c1 - c0) * 1e-9);
        prof = true;
    }
    void PSO_SET(const char* nm) {
        id<MTLComputePipelineState> p = P(nm);
        if (prof && cur_cb && pnames.size() < 2040) {
            [E endEncoding];
            MTLComputePassDescriptor* d = [MTLComputePassDescriptor computePassDescriptor];
            d.sampleBufferAttachments[0].sampleBuffer = csb;
            d.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * pnames.size();
            d.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * pnames.size() + 1;
            pnames.push_back(nm);
            E = [cur_cb computeCommandEncoderWithDescriptor:d];
            mark_sec4_used(E);
        }
        if (conc && cur_cb && !prof) {
            if (!nobar) [E memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        nobar = false;
        [E setComputePipelineState:p];
    }
    bool nobar = false;  // next dispatch may overlap the previous one (independent work)
    void prof_collect() {
        if (!prof || pnames.empty()) return;
        NSData* data = [csb resolveCounterRange:NSMakeRange(0, 2 * pnames.size())];
        const MTLCounterResultTimestamp* r = (const MTLCounterResultTimestamp*)[data bytes];
        for (size_t i = 0; i < pnames.size(); ++i) {
            const uint64_t a = r[2 * i].timestamp, b = r[2 * i + 1].timestamp;
            if (a == MTLCounterErrorValue || b == MTLCounterErrorValue || b < a) continue;
            auto& e = pagg[pnames[i]];
            e.first++;
            e.second += double(b - a) / ticks_per_s;
        }
        pnames.clear();
    }
    void prof_print(int ntok) {
        std::vector<std::pair<double, std::string>> v;
        double tot = 0;
        for (auto& kv : pagg) { v.push_back({kv.second.second, kv.first}); tot += kv.second.second; }
        std::sort(v.rbegin(), v.rend());
        fprintf(stderr, "---- kernel profile (per token, %d tokens, sum of kernel times %.2f ms) ----\n", ntok, tot / ntok * 1e3);
        for (auto& e : v)
            fprintf(stderr, "%-24s %5.1f calls  %8.3f ms  (%4.1f%%)\n", e.second.c_str(), double(pagg[e.second].first) / ntok, e.first / ntok * 1e3,
                    100.0 * e.first / tot);
    }

    // ---- prefill dense GEMM on the GPU matrix units through MPS: dequantize W to fp16, A to fp16, fp32 result ----
    bool use_mps = true, use_mpp = true; uint32_t force_ts = 0, expert_t128 = 64;
    bool use_dense_mpp = getenv("NC_DENSE_MPP") != nullptr;
    uint32_t mps_min_m = 128;
    id<MTLBuffer> XHH = nil, WHH = nil;
    std::map<uint64_t, MPSMatrixMultiplication*> mps_cache;

    void mps_gemm(const Tensor& w, id<MTLBuffer> x, uint32_t ldx, id<MTLBuffer> y, size_t yoff, uint32_t ldy, uint32_t M, bool acc) {
        if (!XHH) {
            XHH = nb(size_t(TMAX) * 12288 * 2);
            WHH = nb(size_t(58) * 1000 * 1000 * 2);
        }
        GemvP p{w.rows, w.cols, ldx, ldy, M, 0u, w.code, 0};
        PSO_SET("nc_f2h");
        [E setBuffer:x offset:0 atIndex:0];
        [E setBuffer:XHH offset:0 atIndex:1];
        [E setBytes:&p length:sizeof(p) atIndex:2];
        [E dispatchThreads:MTLSizeMake(size_t(M) * (w.cols / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        PSO_SET("nc_dequant_h");
        [E setBuffer:sec1 offset:w.off atIndex:0];
        [E setBuffer:WHH offset:0 atIndex:1];
        [E setBytes:&p length:sizeof(p) atIndex:2];
        [E setBuffer:E8F offset:0 atIndex:3];
        [E dispatchThreads:MTLSizeMake(size_t(w.rows) * (w.cols / 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [E endEncoding];
        const uint64_t key = (uint64_t(M) << 40) ^ (uint64_t(w.rows) << 20) ^ uint64_t(w.cols) ^ (acc ? (1ull << 62) : 0ull);
        MPSMatrixMultiplication* mm = mps_cache[key];
        if (!mm) {
            mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:M
                                                  resultColumns:w.rows interiorColumns:w.cols alpha:1.0 beta:(acc ? 1.0 : 0.0)];
            mps_cache[key] = mm;
        }
        MPSMatrixDescriptor* da = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:w.cols rowBytes:size_t(w.cols) * 2
                                                                       dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* db = [MPSMatrixDescriptor matrixDescriptorWithRows:w.rows columns:w.cols rowBytes:size_t(w.cols) * 2
                                                                       dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor* dc = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:w.rows rowBytes:size_t(ldy) * 4
                                                                       dataType:MPSDataTypeFloat32];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:XHH descriptor:da];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:WHH descriptor:db];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:y offset:yoff descriptor:dc];
        [mm encodeToCommandBuffer:cur_cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
        E = new_encoder();
    }

    id<MTLBuffer> WHF = nil;
    void mps_gemm_f32(const Tensor& w, id<MTLBuffer> x, uint32_t ldx, id<MTLBuffer> y, uint32_t M) {
        if (!WHF) WHF = nb(size_t(2) * 1000 * 1000 * 4);
        GemvP p{w.rows, w.cols, ldx, w.rows, M, 0u, w.code, 0};
        PSO_SET("nc_dequant_f");
        [E setBuffer:sec1 offset:w.off atIndex:0];
        [E setBuffer:WHF offset:0 atIndex:1];
        [E setBytes:&p length:sizeof(p) atIndex:2];
        [E setBuffer:E8F offset:0 atIndex:3];
        [E dispatchThreads:MTLSizeMake(size_t(w.rows) * (w.cols / 8), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [E endEncoding];
        const uint64_t key = (1ull << 63) ^ (uint64_t(M) << 40) ^ (uint64_t(w.rows) << 20) ^ uint64_t(w.cols);
        MPSMatrixMultiplication* mm = mps_cache[key];
        if (!mm) {
            mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:M
                                                  resultColumns:w.rows interiorColumns:w.cols alpha:1.0 beta:0.0];
            mps_cache[key] = mm;
        }
        MPSMatrixDescriptor* da = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:w.cols rowBytes:size_t(ldx) * 4 dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* db = [MPSMatrixDescriptor matrixDescriptorWithRows:w.rows columns:w.cols rowBytes:size_t(w.cols) * 4 dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* dc = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:w.rows rowBytes:size_t(w.rows) * 4 dataType:MPSDataTypeFloat32];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:x descriptor:da];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:WHF descriptor:db];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:y descriptor:dc];
        [mm encodeToCommandBuffer:cur_cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
        E = new_encoder();
    }

    static const char* k0_q8_name(uint32_t m){
        static constexpr const char* syms[]={"nc_gemv_q8_0_1","nc_gemv_q8_0_2","nc_gemv_q8_0_3","nc_gemv_q8_0_4","nc_gemv_q8_0_5","nc_gemv_q8_0_6","nc_gemv_q8_0_7","nc_gemv_q8_0_8"};
        if(m<1||m>8){fprintf(stderr,"K0 width invalid\n");exit(2);}return syms[m-1];
    }
    static const char* k0_gguf_name(uint32_t m){
        static constexpr const char* syms[]={"nc_gemv_gguf_k0_1","nc_gemv_gguf_k0_2","nc_gemv_gguf_k0_3","nc_gemv_gguf_k0_4","nc_gemv_gguf_k0_5","nc_gemv_gguf_k0_6","nc_gemv_gguf_k0_7","nc_gemv_gguf_xsv8"};
        if(m<1||m>8){fprintf(stderr,"K0 width invalid\n");exit(2);}return syms[m-1];
    }
    static const char* k0_multi_name(uint32_t m){
        static constexpr const char* syms[]={"nc_multi_gemv6_gguf_k0_1","nc_multi_gemv6_gguf_k0_2","nc_multi_gemv6_gguf_k0_3","nc_multi_gemv6_gguf_k0_4","nc_multi_gemv6_gguf_k0_5","nc_multi_gemv6_gguf_k0_6","nc_multi_gemv6_gguf_k0_7","nc_multi_gemv6_gguf_xsv8"};
        if(m<1||m>8){fprintf(stderr,"K0 width invalid\n");exit(2);}return syms[m-1];
    }
    static const char* k0_f1_multi_name(uint32_t m){
        static constexpr const char* syms[]={"nc_multi_gemv6_q8_k0_1","nc_multi_gemv6_q8_k0_2","nc_multi_gemv6_q8_k0_3","nc_multi_gemv6_q8_k0_4","nc_multi_gemv6_q8_k0_5","nc_multi_gemv6_q8_k0_6","nc_multi_gemv6_q8_k0_7","nc_multi_gemv6_q8_k0_8"};
        if(m<1||m>8){fprintf(stderr,"K0 F1 width invalid\n");exit(2);}return syms[m-1];
    }
    static const char* k0_moe_name(uint32_t m,bool c,bool iq3s){
        static constexpr const char* syms[2][2][8]={
          {{"nc_moe_fused_dedup_k0_1_iq3xxs","nc_moe_fused_dedup_k0_2_iq3xxs","nc_moe_fused_dedup_k0_3_iq3xxs","nc_moe_fused_dedup_k0_4_iq3xxs","nc_moe_fused_dedup_k0_5_iq3xxs","nc_moe_fused_dedup_k0_6_iq3xxs","nc_moe_fused_dedup_k0_7_iq3xxs","nc_moe_fused_dedup_k0_8_iq3xxs"},{"nc_moe_fused_dedup_k0_1_canonical_iq3xxs","nc_moe_fused_dedup_k0_2_canonical_iq3xxs","nc_moe_fused_dedup_k0_3_canonical_iq3xxs","nc_moe_fused_dedup_k0_4_canonical_iq3xxs","nc_moe_fused_dedup_k0_5_canonical_iq3xxs","nc_moe_fused_dedup_k0_6_canonical_iq3xxs","nc_moe_fused_dedup_k0_7_canonical_iq3xxs","nc_moe_fused_dedup_k0_8_canonical_iq3xxs"},},
          {{"nc_moe_fused_dedup_k0_1_iq3s","nc_moe_fused_dedup_k0_2_iq3s","nc_moe_fused_dedup_k0_3_iq3s","nc_moe_fused_dedup_k0_4_iq3s","nc_moe_fused_dedup_k0_5_iq3s","nc_moe_fused_dedup_k0_6_iq3s","nc_moe_fused_dedup_k0_7_iq3s","nc_moe_fused_dedup_k0_8_iq3s"},{"nc_moe_fused_dedup_k0_1_canonical_iq3s","nc_moe_fused_dedup_k0_2_canonical_iq3s","nc_moe_fused_dedup_k0_3_canonical_iq3s","nc_moe_fused_dedup_k0_4_canonical_iq3s","nc_moe_fused_dedup_k0_5_canonical_iq3s","nc_moe_fused_dedup_k0_6_canonical_iq3s","nc_moe_fused_dedup_k0_7_canonical_iq3s","nc_moe_fused_dedup_k0_8_canonical_iq3s"},},
        };
        if(m<1||m>8){fprintf(stderr,"K0 MoE width invalid\n");exit(2);}return syms[iq3s][c][m-1];
    }
    void gemv(const Tensor& w, id<MTLBuffer> x, size_t xoff, uint32_t ldx, id<MTLBuffer> y, size_t yoff, uint32_t ldy,
              uint32_t M, bool acc, bool exact = false) {
        if (xsv_nt8) {
            if (!is_gguf || !is_gguf_fast_code(w.code) || M<1 || M>8 || !w.rows || !w.cols || (w.cols%256u) || ldx<w.cols || ldy<w.rows ||
                !x || !y || xoff>[x length] || yoff>[y length] ||
                4ull*(uint64_t(M-1)*ldx+w.cols)>[x length]-xoff ||
                4ull*(uint64_t(M-1)*ldy+w.rows)>[y length]-yoff) {
                fprintf(stderr,"R8 XSV gemv unsupported shape/code\n");exit(2);
            }
            const bool q8=(w.code==MC_Q8_0 && !(w.rows&1u));
            PSO_SET(k0_mask&2u ? (q8?k0_q8_name(M):k0_gguf_name(M)) : q8 ? "nc_gemv_q8_0_8" : "nc_gemv_gguf_xsv8");
            [E setBuffer:sec1 offset:w.off atIndex:0];[E setBuffer:x offset:xoff atIndex:1];[E setBuffer:y offset:yoff atIndex:2];
            GemvP p{w.rows,w.cols,ldx,ldy,M,acc?1u:0u,w.code,0};[E setBytes:&p length:sizeof(p) atIndex:3];
            if(!q8)[E setBuffer:E8F offset:0 atIndex:4];
            [E dispatchThreadgroups:MTLSizeMake((w.rows+7)/8,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            return;
        }
        if (use_mps && exact && !acc && cur_cb && M >= mps_min_m && xoff == 0 && yoff == 0 && w.code != 0 && ldy == w.rows &&
            (w.cols % 256u) == 0u && size_t(w.rows) * w.cols <= 2000000ull) {
            mps_gemm_f32(w, x, ldx, y, M);
            return;
        }
        if (use_dense_mpp && use_mpp && !is_gguf && !exact && M >= gemm_min_m && w.code != 0 && (w.cols % 64u) == 0u) {
            const uint32_t bm = (M >= 64) ? 64u : 32u;
            PSO_SET(bm == 64u ? "nc_dense_gemm_mpp_64" : "nc_dense_gemm_mpp_32");
            [E setBuffer:sec1 offset:w.off atIndex:0];
            [E setBuffer:x offset:xoff atIndex:1];
            [E setBuffer:y offset:yoff atIndex:2];
            GemvP gp{w.rows, w.cols, ldx, ldy, M, acc ? 1u : 0u, w.code, 0};
            [E setBytes:&gp length:sizeof(gp) atIndex:3];
            [E setBuffer:E8F offset:0 atIndex:4];
            [E dispatchThreadgroups:MTLSizeMake((w.rows + rb_mpp - 1) / rb_mpp, (M + bm - 1) / bm, 1)
                 threadsPerThreadgroup:MTLSizeMake(rb_mpp * 2, 1, 1)];
            return;
        }
        if (use_mps && !exact && cur_cb && M >= mps_min_m && xoff == 0 && (yoff & 255u) == 0u && w.code != 0 &&
            w.rows >= 64u && (w.cols % 256u) == 0u && size_t(w.rows) * w.cols <= 58000000ull) {
            mps_gemm(w, x, ldx, y, yoff, ldy, M, acc);
            return;
        }
        if (!exact && M >= gemm_min_m && w.code != 0) {
            const bool big = force_bm ? (force_bm == 64) : (M >= 64);
            if ((w.code == MC_F32 || w.code == MC_BF16) && big) {
                PSO_SET("nc_gemm_f32_64");
                [E setBuffer:sec1 offset:w.off atIndex:0];
                [E setBuffer:x offset:xoff atIndex:1];
                [E setBuffer:y offset:yoff atIndex:2];
                GemvP gp{w.rows, w.cols, ldx, ldy, M, acc ? 1u : 0u, w.code, 0};
                [E setBytes:&gp length:sizeof(gp) atIndex:3];
                [E dispatchThreadgroups:MTLSizeMake((w.rows + 63) / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            PSO_SET(big ? "nc_gemm_64" : "nc_gemm_32");
            [E setBuffer:sec1 offset:w.off atIndex:0];
            [E setBuffer:x offset:xoff atIndex:1];
            [E setBuffer:y offset:yoff atIndex:2];
            GemvP gp{w.rows, w.cols, ldx, ldy, M, acc ? 1u : 0u, w.code, 0};
            [E setBytes:&gp length:sizeof(gp) atIndex:3];
            [E setBuffer:E8F offset:0 atIndex:4];
            const uint32_t bm = big ? 64 : 32;
            [E dispatchThreadgroups:MTLSizeMake((w.rows + 63) / 64, (M + bm - 1) / bm, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        const uint32_t nt = (M == 1) ? 1 : (M == 2) ? 2 : (M == 3) ? 3 : (M == 4) ? 4 : 8;
        if ((w.code == 4u || w.code == 8u || w.code == MC_IQ4_XS || w.code == MC_Q8_0 || w.code == MC_RP_Q4_3S) &&
            nt <= 4u && (w.rows & 1u) == 0u && M == nt) {
            const char* nm = nullptr;
            if (w.code == 4u) nm = (nt == 1) ? "nc_gemv_s4_1" : (nt == 2) ? "nc_gemv_s4_2" : (nt == 3) ? "nc_gemv_s4_3" : "nc_gemv_s4_4";
            else if (w.code == 8u) nm = (nt == 1) ? "nc_gemv_s8_1" : (nt == 2) ? "nc_gemv_s8_2" : (nt == 3) ? "nc_gemv_s8_3" : "nc_gemv_s8_4";
            else if (w.code == MC_IQ4_XS) nm = (nt == 1) ? "nc_gemv_iq4xs_1" : (nt == 2) ? "nc_gemv_iq4xs_2" : (nt == 3) ? "nc_gemv_iq4xs_3" : "nc_gemv_iq4xs_4";
            else if (w.code == MC_Q8_0) nm = (nt == 1) ? "nc_gemv_q8_0_1" : (nt == 2) ? "nc_gemv_q8_0_2" : (nt == 3) ? "nc_gemv_q8_0_3" : "nc_gemv_q8_0_4";
            else nm = (nt == 1) ? "nc_gemv_rp_q4_3s_1" : (nt == 2) ? "nc_gemv_rp_q4_3s_2" : (nt == 3) ? "nc_gemv_rp_q4_3s_3" : "nc_gemv_rp_q4_3s_4";
            PSO_SET(nm);
            [E setBuffer:sec1 offset:w.off atIndex:0];
            [E setBuffer:x offset:xoff atIndex:1];
            [E setBuffer:y offset:yoff atIndex:2];
            GemvP p{w.rows, w.cols, ldx, ldy, M, acc ? 1u : 0u, w.code, 0};
            [E setBytes:&p length:sizeof(p) atIndex:3];
            [E dispatchThreadgroups:MTLSizeMake((w.rows + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        const char* nm = nullptr;
        if (is_gguf) {
            if (is_gguf_fast_code(w.code))
                nm = (nt == 1) ? "nc_gemv_gguf_1" : (nt == 2) ? "nc_gemv_gguf_2" : (nt == 3) ? "nc_gemv_gguf_3" : (nt == 4) ? "nc_gemv_gguf_4" : "nc_gemv_gguf_8";
            else
                nm = (nt == 1) ? "nc_gemv_iq_1" : (nt == 2) ? "nc_gemv_iq_2" : (nt == 3) ? "nc_gemv_iq_3" : (nt == 4) ? "nc_gemv_iq_4" : "nc_gemv_iq_8";
        } else {
            nm = (nt == 1) ? "nc_gemv_1" : (nt == 2) ? "nc_gemv_2" : (nt == 3) ? "nc_gemv_3" : (nt == 4) ? "nc_gemv_4" : "nc_gemv_8";
        }
        PSO_SET(nm);
        [E setBuffer:sec1 offset:w.off atIndex:0];
        [E setBuffer:x offset:xoff atIndex:1];
        [E setBuffer:y offset:yoff atIndex:2];
        GemvP p{w.rows, w.cols, ldx, ldy, M, acc ? 1u : 0u, w.code, 0};
        [E setBytes:&p length:sizeof(p) atIndex:3];
        [E setBuffer:E8F offset:0 atIndex:4];
        [E dispatchThreadgroups:MTLSizeMake((w.rows + 7) / 8, (M + nt - 1) / nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // y = W.(x rotated if the tensor is stored rotated)
    void gemv_t(const Tensor& w, id<MTLBuffer> xr, id<MTLBuffer> xh, uint32_t ldx, id<MTLBuffer> y, uint32_t ldy, uint32_t M, bool acc) {
        gemv(w, w.fwht ? xh : xr, 0, ldx, y, 0, ldy, M, acc);
    }

    void fwht(id<MTLBuffer> in, id<MTLBuffer> out, uint32_t K, uint32_t M, bool relu2) {
        PSO_SET("nc_fwht128");
        [E setBuffer:in offset:0 atIndex:0];
        [E setBuffer:out offset:0 atIndex:1];
        [E setBytes:&K length:4 atIndex:2];
        uint32_t r = relu2 ? 1 : 0;
        [E setBytes:&r length:4 atIndex:3];
        [E dispatchThreads:MTLSizeMake(size_t(M) * (K / 128) * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void wide_read_rms(id<MTLBuffer> st, size_t stoff, const std::string& rl, const std::string& nw, id<MTLBuffer> out, size_t outoff,
                       uint32_t M) {
        PSO_SET("nc_wide_read_rms");
        [E setBuffer:st offset:stoff atIndex:0];
        [E setBuffer:sec1 offset:T_(rl).off atIndex:1];
        [E setBuffer:sec1 offset:T_(nw).off atIndex:2];
        [E setBuffer:out offset:outoff atIndex:3];
        float eps = 1e-5f;
        [E setBytes:&eps length:4 atIndex:4];
        set_u32(is_gguf ? 1u : 0u, 5);
        [E dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    float host_sigmoid(float v) const { return 1.0f / (1.0f + std::exp(-v)); }
    void wide_write(id<MTLBuffer> pre, id<MTLBuffer> out, const std::string& wl, const std::string& rt, uint32_t M) {
        PSO_SET("nc_wide_write4d");
        [E setBuffer:pre offset:0 atIndex:0];
        [E setBuffer:UPD offset:0 atIndex:1];
        [E setBuffer:sec1 offset:T_(wl).off atIndex:2];
        [E setBuffer:sec1 offset:T_(rt).off atIndex:3];
        [E setBuffer:out offset:0 atIndex:4];
        set_u32(is_gguf ? 1u : 0u, 5);
        const uint32_t n4 = M * 3 * 768;
        [E dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void relu2_inplace(id<MTLBuffer> buf, uint32_t n) {
        PSO_SET("nc_relu2");
        [E setBuffer:buf offset:0 atIndex:0];
        [E setBuffer:buf offset:0 atIndex:1];
        [E dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void set_u32(uint32_t v, int idx) { [E setBytes:&v length:4 atIndex:idx]; }

    // ---- one forward pass over T tokens at positions pos0.. ; logits for rows [lrow0, lrow0 + nlog) ----
    void encode_forward(uint32_t T, uint32_t pos0, uint32_t lrow0, uint32_t nlog, bool want_argmax, bool preembedded=false) {
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
        require_prefill_rows(T,pos0,"forward");
        if(prefill_active_rows&&(lrow0>T||nlog>T-lrow0||nlog>8))exit(5);
#endif
        // embedding
        if (!preembedded) {
            const Tensor& te = T_("tok_embeddings.weight");
            PSO_SET("nc_embed");
            [E setBuffer:sec1 offset:te.off atIndex:0];
            [E setBuffer:IDS offset:0 atIndex:1];
            [E setBuffer:Sa offset:0 atIndex:2];
            [E setBuffer:E8F offset:0 atIndex:3];
            set_u32(te.code, 4);
            set_u32(te.fwht ? 1 : 0, 5);
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
        }
        id<MTLBuffer> a = Sa, b = Sb;
        int nblk = 0;
        bool x_ready = false;  // X / XH already hold the next block-input read (produced by the preceding write_read)
        auto first_read = [&](size_t i) -> std::pair<std::string, std::string> {
            const std::string pf = "layers." + std::to_string(lids[i]) + ".";
            if (has(pf + "attention_norm.weight")) return {pf + "attention_connection.reader.read_logit", pf + "attention_norm.weight"};
            return {pf + "ffn_connection.reader.read_logit", pf + "ffn_norm.weight"};
        };
        for (size_t i = 0; i < lids.size(); ++i) {
            const int lid = lids[i];
            const std::string pf = "layers." + std::to_string(lid) + ".";
            id<MTLBuffer> cur = a;
            const bool has_ffn = has(pf + "ffn_norm.weight");
            if (has(pf + "attention_norm.weight")) {
                if (!x_ready) {
                    wide_read_rms(a, 0, pf + "attention_connection.reader.read_logit", pf + "attention_norm.weight", X, 0, T);
                    if (!is_gguf) fwht(X, XH, 3072, T, false);
                }
                x_ready = false;
                if (has(pf + "attention.w_gdp_in.weight") || has(pf + "attention.wgate.weight")) { if (!skip_g) encode_gdp(lid, T); }
                else { if (!skip_a) encode_dsa(lid, T, pos0); }
                if (has_ffn && (fuse_wr & 1)) {
                    // attention write + the ffn read of the new stream (+ its rotation) in one pass
                    write_read(a, b, pf + "attention_connection.writer.write_logit", pf + "attention_connection.writer.discount.retention_logit",
                               pf + "ffn_connection.reader.read_logit", pf + "ffn_norm.weight", T);
                    x_ready = true;
                } else {
                    wide_write(a, b, pf + "attention_connection.writer.write_logit",
                               pf + "attention_connection.writer.discount.retention_logit", T);
                }
                cur = b;
            }
            if (has_ffn) {
                if (!x_ready) {
                    wide_read_rms(cur, 0, pf + "ffn_connection.reader.read_logit", pf + "ffn_norm.weight", X, 0, T);
                    if (!is_gguf) fwht(X, XH, 3072, T, false);
                }
                x_ready = false;
                if (has(pf + "ffn.ffn.w1.weight")) {
                    const Tensor& dw1 = T_(pf + "ffn.ffn.w1.weight");
                    const Tensor& dw2 = T_(pf + "ffn.ffn.w2.weight");
                    gemv_t(dw1, X, XH, 3072, HD, 12288, T, false);
                    if (dw2.fwht) {
                        fwht(HD, HDH, 12288, T, true);
                        gemv_t(dw2, HDH, HDH, 12288, UPD, 3072, T, false);
                    } else {
                        relu2_inplace(HD, T * 12288u);
                        gemv(dw2, HD, 0, 12288, UPD, 0, 3072, T, false);
                    }
                } else {
                    encode_moe(lid, T, a);
                }
                if ((fuse_wr & 2) && i + 1 < lids.size()) {
                    // ffn write + the next block's first read in one pass
                    auto nx = first_read(i + 1);
                    write_read(cur, a, pf + "ffn_connection.writer.write_logit", pf + "ffn_connection.writer.discount.retention_logit", nx.first,
                               nx.second, T);
                    x_ready = true;
                } else {
                    wide_write(cur, a, pf + "ffn_connection.writer.write_logit", pf + "ffn_connection.writer.discount.retention_logit", T);
                }
            } else if (cur == b) {
                std::swap(a, b);
            }
            ++nblk;
            trace_flush(a, T);
            if (nblk >= max_blocks) return;
        }
        if (a != Sa) { /* streams ended in Sb: keep pointer */ }
        final_a = a;
        // final norm + lm head
        if (save_h) {
            wide_read_rms(a, 0, "wide_residual_readout.read_logit", "norm.weight", X, 0, T);
            copy_rows(X, 0, HFINP, 0, T * 3072 / 4);
        }
        if (nlog == 0) return;
        wide_read_rms(a, size_t(lrow0) * 3 * 3072 * 4, "wide_residual_readout.read_logit", "norm.weight", X, 0, nlog);
        const Tensor& lm = T_("output.weight");
        if (lm.fwht) fwht(X, XH, 3072, nlog, false);
        gemv(lm, lm.fwht ? XH : X, 0, 3072, LOGITS, 0, 262144, nlog, false);
        if (want_argmax) {
            PSO_SET("nc_argmax1");
            [E setBuffer:LOGITS offset:0 atIndex:0];
            [E setBuffer:PV offset:0 atIndex:1];
            [E setBuffer:PI offset:0 atIndex:2];
            set_u32(262144, 3);
            [E dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            PSO_SET("nc_argmax2");
            [E setBuffer:PV offset:0 atIndex:0];
            [E setBuffer:PI offset:0 atIndex:1];
            [E setBuffer:OUTTOK offset:0 atIndex:2];
            set_u32(256, 3);
            [E dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        }
    }
    id<MTLBuffer> final_a = nil;

    void encode_gdp(int lid, uint32_t T) {
        const std::string pf = attn_pf(lid);
        if (has(pf + "w_gdp_in.weight")) {
            gemv_t(T_(pf + "w_gdp_in.weight"), X, XH, 3072, PROJ, 18528, T, false);
        } else {
            static const char* kParts[6] = {"wq.weight", "wk.weight", "wv.weight", "wgate.weight", "wdecay.weight", "wbeta.weight"};
            static const uint32_t kOffs[6] = {0u, 3072u, 12288u, 16896u, 18432u, 18456u};
            for (int p = 0; p < 6; ++p) {
                const Tensor& w = T_(pf + kParts[p]);
                gemv(w, w.fwht ? XH : X, 0, 3072, PROJ, size_t(kOffs[p]) * 4u, 18528, T, false);
            }
        }
        PSO_SET("nc_gdp_conv");
        [E setBuffer:PROJ offset:0 atIndex:0];
        [E setBuffer:sec1 offset:T_(pf + "w_conv1d.weight").off atIndex:1];
        [E setBuffer:CONVALL offset:size_t(gdp_idx[lid]) * 16896 * 3 * 4 atIndex:2];
        [E setBuffer:CO offset:0 atIndex:3];
        set_u32(T, 4);
        set_u32(is_gguf ? 1u : 0u, 5);
        [E dispatchThreads:MTLSizeMake(16896, (T + 127) / 128, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        PSO_SET("nc_gdp_prep");
        [E setBuffer:CO offset:0 atIndex:0];
        [E setBuffer:PROJ offset:0 atIndex:1];
        [E setBuffer:sec1 offset:T_(pf + "decay.A_log").off atIndex:2];
        [E setBuffer:sec1 offset:T_(pf + "decay.dt_bias").off atIndex:3];
        [E setBuffer:QN offset:0 atIndex:4];
        [E setBuffer:KN offset:0 atIndex:5];
        [E setBuffer:BETA offset:0 atIndex:6];
        [E setBuffer:DECAY offset:0 atIndex:7];
        [E dispatchThreadgroups:MTLSizeMake(T, 24, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        PSO_SET(gs8 ? "nc_gdp_scan8" : "nc_gdp_scan");
        [E setBuffer:QN offset:0 atIndex:0];
        [E setBuffer:KN offset:0 atIndex:1];
        [E setBuffer:CO offset:0 atIndex:2];
        [E setBuffer:BETA offset:0 atIndex:3];
        [E setBuffer:DECAY offset:0 atIndex:4];
        [E setBuffer:RECALL offset:size_t(gdp_idx[lid]) * 196608 * 4 atIndex:5];
        [E setBuffer:OG offset:0 atIndex:6];
        set_u32(T, 7);
        if (gs8) [E dispatchThreadgroups:MTLSizeMake(4, 24, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        else [E dispatchThreadgroups:MTLSizeMake(8, 24, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        PSO_SET("nc_gdp_post");
        [E setBuffer:OG offset:0 atIndex:0];
        [E setBuffer:PROJ offset:0 atIndex:1];
        [E setBuffer:sec1 offset:T_(pf + "o_norm.weight").off atIndex:2];
        [E setBuffer:U offset:0 atIndex:3];
        [E dispatchThreadgroups:MTLSizeMake(T, 24, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        const Tensor& gwo = T_(pf + "wo.weight");
        if (gwo.fwht) fwht(U, UH, 1536, T, false);
        gemv_t(gwo, U, UH, 1536, UPD, 3072, T, false);
    }

    void encode_dsa(int lid, uint32_t T, uint32_t pos0) {
        const std::string pf = attn_pf(lid);
        gemv_t(T_(pf + "wq.weight"), X, XH, 3072, QB, 4096, T, false);
        gemv_t(T_(pf + "wk.weight"), X, XH, 3072, KB, 256, T, false);
        gemv_t(T_(pf + "wv.weight"), X, XH, 3072, VB, 256, T, false);
        gemv(T_(pf + "indexer.wk.weight"), X, 0, 3072, IKR, 0, 128, T, false);
        PSO_SET(dsa_kv_q4 ? "nc_q4_dsa_kv_write" : "nc_dsa_kv_write");
        [E setBuffer:KB offset:0 atIndex:0];
        [E setBuffer:VB offset:0 atIndex:1];
        [E setBuffer:IKR offset:0 atIndex:2];
        [E setBuffer:sec1 offset:T_(pf + "indexer.k_norm.weight").off atIndex:3];
        [E setBuffer:sec1 offset:T_(pf + "indexer.k_norm.bias").off atIndex:4];
        [E setBuffer:kc[lid] offset:0 atIndex:5];
        [E setBuffer:vc[lid] offset:0 atIndex:6];
        [E setBuffer:ikc[lid] offset:0 atIndex:7];
        set_u32(pos0, 8);
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (pos0 + T > 2048u) {
            // indexer
            PSO_SET("nc_layernorm");
            [E setBuffer:X offset:0 atIndex:0];
            [E setBuffer:sec1 offset:T_(pf + "indexer.q_input_norm.weight").off atIndex:1];
            [E setBuffer:sec1 offset:T_(pf + "indexer.q_input_norm.bias").off atIndex:2];
            [E setBuffer:QIN offset:0 atIndex:3];
            set_u32(3072, 4);
            float eps = 1e-6f;
            [E setBytes:&eps length:4 atIndex:5];
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            gemv(T_(pf + "indexer.wq_b.weight"), QIN, 0, 3072, QI, 0, 512, T, false, true);
            gemv(T_(pf + "indexer.weights_proj.weight"), X, 0, 3072, WI, 0, 4, T, false, true);
            const uint32_t qfirst = (2048u > pos0 + 1u) ? (2048u - pos0 - 1u) : 0u;  // first chunk-local query with n > 2048
            const uint32_t nstride = maxctx;
            for (uint32_t q0 = qfirst; q0 < T;) {
                const uint32_t bq = std::min<uint32_t>(T - q0, scores_bq);
                PSO_SET("nc_dsa_scores");
                [E setBuffer:QI offset:0 atIndex:0];
                [E setBuffer:WI offset:0 atIndex:1];
                [E setBuffer:ikc[lid] offset:0 atIndex:2];
                [E setBuffer:SCORES offset:0 atIndex:3];
                set_u32(pos0, 4);
                set_u32(q0, 5);
                set_u32(nstride, 6);
                const uint32_t nmax = pos0 + q0 + bq;
                [E dispatchThreadgroups:MTLSizeMake((nmax + 255) / 256, bq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                PSO_SET("nc_dsa_topk");
                [E setBuffer:SCORES offset:0 atIndex:0];
                [E setBuffer:SEL offset:0 atIndex:1];
                set_u32(pos0, 2);
                set_u32(q0, 3);
                set_u32(nstride, 4);
                [E dispatchThreadgroups:MTLSizeMake(bq, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                q0 += bq;
            }
        }
        PSO_SET(dsa_kv_q4 ? "nc_q4_dsa_attn" : "nc_dsa_attn");
        [E setBuffer:QB offset:0 atIndex:0];
        [E setBuffer:kc[lid] offset:0 atIndex:1];
        [E setBuffer:vc[lid] offset:0 atIndex:2];
        [E setBuffer:SEL offset:0 atIndex:3];
        [E setBuffer:ATT offset:0 atIndex:4];
        set_u32(pos0, 5);
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        const Tensor& dwo = T_(pf + "wo.weight");
        if (dwo.fwht) fwht(ATT, ATTH, 4096, T, false);
        gemv_t(dwo, ATT, ATTH, 4096, UPD, 3072, T, false);
    }

    void encode_moe(int lid, uint32_t T, id<MTLBuffer> pre) {
        const std::string pf = "layers." + std::to_string(lid) + ".";
        const int slot = moe_slot[lid];
        // shortcut input comes from the block-input streams (pre)
        wide_read_rms(pre, 0, pf + "shortcut_moe_reader.read_logit", pf + "shortcut_moe_pre_norm.weight", XS, 0, T);
        moe_core(pf, slot, T);
    }

    // routed + shared MoE given the shortcut input XS and the post-mixer input X / XH
    void moe_core(const std::string& pf, int slot, uint32_t T) {
        gemv(T_(pf + "gate.weight"), XS, 0, 3072, RL, 0, 512, T, false, true);
        PSO_SET("nc_route");
        [E setBuffer:RL offset:0 atIndex:0];
        [E setBuffer:sec1 offset:T_(pf + "router_biases").off atIndex:1];
        [E setBuffer:IDX offset:0 atIndex:2];
        [E setBuffer:WGT offset:0 atIndex:3];
        float rs = 3.16f;
        [E setBytes:&rs length:4 atIndex:4];
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        {
            const Tensor& dn = T_(pf + "routed_expert_down_proj.weight");
            if (dn.fwht) fwht(XS, XSH, 3072, T, false);
            gemv_t(dn, XS, XSH, 3072, ZIN, 768, T, false);
        }
        if (!is_gguf) fwht(ZIN, ZINH, 768, T, false);
        auto expert_stage = [&](uint32_t stage, id<MTLBuffer> xr, id<MTLBuffer> xh, id<MTLBuffer> y) {
            PSO_SET(is_gguf ? "nc_expert_gemv_iq" : "nc_expert_gemv");
            [E setBuffer:sec3 offset:0 atIndex:1];
            [E setBuffer:IDX offset:0 atIndex:2];
            [E setBuffer:xr offset:0 atIndex:3];
            [E setBuffer:xh offset:0 atIndex:4];
            [E setBuffer:y offset:0 atIndex:5];
            ExpertP p{stage, uint32_t(slot), T * 10, 0};
            [E setBytes:&p length:sizeof(p) atIndex:6];
            [E setBuffer:E8F offset:0 atIndex:7];
            const uint32_t rows = (stage == 1) ? 4096 : 768;
            [E dispatchThreadgroups:MTLSizeMake((rows + 3) / 4, T * 10, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };
        const bool grouped = (T >= gemm_min_m);
        const bool tile128 = (T * 10 / 512 >= 24);
        const uint32_t avg_tok = T * 10 / 512;
        uint32_t ts = use_mpp ? 32u : (tile128 ? 64u : 32u);
        if (force_ts) ts = force_ts;
        auto grouped_stage = [&](uint32_t stage, id<MTLBuffer> xr, id<MTLBuffer> xh, id<MTLBuffer> y, bool half_in = false, bool act_out_h = false) {
            const char* kname = nullptr;
            if (is_gguf && use_mpp) {
                if (all_exp_repacked) {
                    kname = act_out_h ? "nc_expert_gemm_mpp_rp_32_acth"
                          : half_in   ? "nc_expert_gemm_mpp_rp_32h"
                                      : (ts == 64 ? "nc_expert_gemm_mpp_rp_64" : "nc_expert_gemm_mpp_rp_32");
                } else {
                    const uint32_t ecode = (stage == 1u) ? moe_w1_code[size_t(slot)] : moe_w2_code[size_t(slot)];
                    kname = gguf_exp_mpp_k(ecode, act_out_h, half_in);
                    if (!kname) {
                        kname = act_out_h ? "nc_expert_gemm_mpp_iq_32_acth"
                              : half_in   ? "nc_expert_gemm_mpp_iq_32h"
                                          : "nc_expert_gemm_mpp_iq_32";
                    }
                }
            } else {
                kname = use_mpp ? (half_in ? "nc_expert_gemm_mpp_32h" : ts == 128 ? "nc_expert_gemm_mpp_128" : ts == 64 ? "nc_expert_gemm_mpp_64" : ts == 16 ? "nc_expert_gemm_mpp_16" : "nc_expert_gemm_mpp_32")
                                : (ts == 64 ? "nc_expert_gemm_64" : "nc_expert_gemm_32");
            }
            PSO_SET(kname);
            [E setBuffer:sec3 offset:0 atIndex:1];
            [E setBuffer:MTILES offset:0 atIndex:2];
            [E setBuffer:MMETA offset:0 atIndex:3];
            [E setBuffer:MORD offset:0 atIndex:4];
            [E setBuffer:xr offset:0 atIndex:5];
            [E setBuffer:xh offset:0 atIndex:6];
            [E setBuffer:y offset:0 atIndex:7];
            ExpertP p{stage, uint32_t(slot), T * 10, 0};
            [E setBytes:&p length:sizeof(p) atIndex:8];
            [E setBuffer:E8F offset:0 atIndex:9];
            const uint32_t rows = (stage == 1) ? 4096 : 768;
            const uint32_t maxtiles = std::min<uint32_t>(512, T * 10) + (T * 10 + ts - 1) / ts;
            const uint32_t rbh = use_mpp ? rb_mpp : 64u;  // row block of the tensor-op expert GEMM (must match the metallib NC_RB)
            [E dispatchThreadgroups:MTLSizeMake((rows + rbh - 1) / rbh, maxtiles, 1) threadsPerThreadgroup:MTLSizeMake(rbh * 2, 1, 1)];
        };
        const bool act_half = grouped && use_mpp && ts == 32 && half_act;  // half activations into the tensor-op stage 2 (it converts to half anyway)
        const bool fuse_gguf_acth = is_gguf && act_half;
        if (grouped) {
            const uint32_t n = T * 10;
            PSO_SET("nc_moe_clear");
            [E setBuffer:MCNT offset:0 atIndex:0];
            [E setBuffer:MCUR offset:0 atIndex:1];
            [E dispatchThreads:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            PSO_SET("nc_moe_count");
            [E setBuffer:IDX offset:0 atIndex:0];
            [E setBuffer:MCNT offset:0 atIndex:1];
            set_u32(n, 2);
            [E dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            PSO_SET("nc_moe_scan");
            [E setBuffer:MCNT offset:0 atIndex:0];
            [E setBuffer:MOFF offset:0 atIndex:1];
            [E setBuffer:MTILES offset:0 atIndex:2];
            [E setBuffer:MMETA offset:0 atIndex:3];
            set_u32(ts, 4);
            [E dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            PSO_SET("nc_moe_scatter");
            [E setBuffer:IDX offset:0 atIndex:0];
            [E setBuffer:MOFF offset:0 atIndex:1];
            [E setBuffer:MCUR offset:0 atIndex:2];
            [E setBuffer:MORD offset:0 atIndex:3];
            set_u32(n, 4);
            [E dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (!skip_e) {
                if (fuse_gguf_acth) grouped_stage(1, ZIN, ZINH, AQH, false, true);
                else grouped_stage(1, ZIN, ZINH, HQ);
            }
        } else {
            expert_stage(1, ZIN, ZINH, HQ);
        }
        if (!fuse_gguf_acth) {
            if (is_gguf && act_half) {
                PSO_SET("nc_expert_act_h_norot");
                [E setBuffer:HQ offset:0 atIndex:0];
                [E setBuffer:AQH offset:0 atIndex:1];
                [E dispatchThreads:MTLSizeMake(size_t(T) * 10 * 1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                PSO_SET(act_half ? "nc_expert_act_h" : "nc_expert_act");
                [E setBuffer:HQ offset:0 atIndex:0];
                [E setBuffer:(act_half ? AQH : AQ) offset:0 atIndex:1];
                [E setBuffer:(act_half ? AHQH : AHQ) offset:0 atIndex:2];
                [E dispatchThreads:MTLSizeMake(size_t(T) * 10 * 32 * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        if (grouped) { if (!skip_e) { if (act_half) grouped_stage(2, AQH, AHQH, YQ, true); else grouped_stage(2, AQ, AHQ, YQ); } }
        else expert_stage(2, AQ, AHQ, YQ);
        PSO_SET("nc_moe_combine");
        [E setBuffer:YQ offset:0 atIndex:0];
        [E setBuffer:WGT offset:0 atIndex:1];
        [E setBuffer:ZN offset:0 atIndex:2];
        float eps = 1e-5f;
        [E setBytes:&eps length:4 atIndex:3];
        if (has(pf + "routed_expert_norm.weight")) [E setBuffer:sec1 offset:T_(pf + "routed_expert_norm.weight").off atIndex:4];
        else [E setBuffer:ONES768 offset:0 atIndex:4];
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(768, 1, 1)];
        {
            const Tensor& up = T_(pf + "routed_expert_up_proj.weight");
            if (up.fwht) fwht(ZN, ZNH, 768, T, false);
            gemv_t(up, ZN, ZNH, 768, UPD, 3072, T, false);
        }
        // shared expert on the post-mixer (X / XH hold ffn_norm output)
        const Tensor& sw1 = T_(pf + "shared_experts.w1.weight");
        const Tensor& sw2 = T_(pf + "shared_experts.w2.weight");
        gemv_t(sw1, X, XH, 3072, SH, 4096, T, false);
        if (sw2.fwht) {
            fwht(SH, SHH, 4096, T, true);
            gemv_t(sw2, SHH, SHH, 4096, UPD, 3072, T, true);
        } else {
            relu2_inplace(SH, T * 4096u);
            gemv(sw2, SH, 0, 4096, UPD, 0, 3072, T, true);
        }
    }

    // ================= fused decode / small-batch path (T <= fuse_max_t) =================
    uint32_t fuse_max_t = 8;
    bool xsv_nt8 = false; // R8 isolated target-only; never enabled by serve.
    unsigned k0_mask = 0; // 1=canonical W2,2=exact width,4=canonical split; target only.
    bool r81_f1_q8_multi=false,r81_f1_probe=false;
    uint64_t r81_f1_eligible=0,r81_f1_take=0,r81_f1_mixed=0,r81_f1_guard_fallback=0;
    bool mxfp4_source = false; // Dedicated pinned GGUF MXFP4 source, not R8 benchmark.
    bool mxfp4_exact_chunks = false, mxfp4_release_trunk = false, mxfp4_residency_audit = false;
    std::string r8_runtime_msl_sha;
    std::string r8_runtime_msl_text; // Exact pinned source, only populated by benchmark CLI guard.
    id<MTLBuffer> QKV = nil, MOEF = nil, QIW = nil, PACC = nil, PML = nil, SMGRP = nil, SMMETA = nil;

    // E8P + DeviceIqTables buffer (2048 B E8P at +0, 33952 B DeviceIqTables at +2048)
    id<MTLBuffer> E8F = nil;
    void build_e8f() {
        if (!is_gguf) init_e8f_and_iq_tables((const uint8_t*)[sec1 contents] + e8p_off);
    }

    struct FastLayer {
        int lid = 0, gdp_i = -1, mslot = -1;
        bool has_mix = false, is_gdp = false, gdp_split = false, has_ffn = false, is_dense_ffn = false;
        id<MTLBuffer> kc_b = nil, vc_b = nil, ikc_b = nil;
        // mixer
        Tensor w_gdp_in, gdp_parts[6], wo;
        uint64_t conv_off = 0, alog_off = 0, dtb_off = 0, onorm_off = 0;
        Tensor wq, wk, wv, idx_wk, idx_wqb, idx_wp;
        uint64_t idx_kn_w = 0, idx_kn_b = 0, idx_qn_w = 0, idx_qn_b = 0;
        uint64_t attn_wl = 0, attn_rt = 0, attn_nx_rl = 0, attn_nx_nw = 0;
        // ffn
        Tensor ffn_w1, ffn_w2;
        Tensor gate, down, up, sh_w1, sh_w2;
        uint64_t rbias_off = 0, sc_rl = 0, sc_nw = 0;
        bool has_lnorm = false;
        uint64_t lnorm_off = 0;
        uint64_t ffn_wl = 0, ffn_rt = 0, ffn_nx_rl = 0, ffn_nx_nw = 0;
        bool pre_xs = false;
        uint64_t pre_xs_rl = 0, pre_xs_nw = 0;
    };
    std::vector<FastLayer> flayers;
    Tensor t_embed, t_lm_head;
    uint64_t first_rl_off = 0, first_nw_off = 0;

    void build_fast_layers() {
        t_embed = T_("tok_embeddings.weight");
        t_lm_head = T_("output.weight");
        auto first_read_off = [&](size_t i) -> std::pair<uint64_t, uint64_t> {
            const std::string pf = "layers." + std::to_string(lids[i]) + ".";
            if (has(pf + "attention_norm.weight")) return {T_(pf + "attention_connection.reader.read_logit").off, T_(pf + "attention_norm.weight").off};
            return {T_(pf + "ffn_connection.reader.read_logit").off, T_(pf + "ffn_norm.weight").off};
        };
        auto next_after_off = [&](size_t i) -> std::pair<uint64_t, uint64_t> {
            if (i + 1 < lids.size()) return first_read_off(i + 1);
            return {T_("wide_residual_readout.read_logit").off, T_("norm.weight").off};
        };
        auto fr0 = first_read_off(0);
        first_rl_off = fr0.first;
        first_nw_off = fr0.second;
        flayers.clear();
        flayers.reserve(lids.size());
        for (size_t i = 0; i < lids.size(); ++i) {
            FastLayer fl{};
            const int lid = lids[i];
            const std::string pf = "layers." + std::to_string(lid) + ".";
            const std::string ap = pf + "attention.";
            fl.lid = lid;
            fl.has_mix = has(pf + "attention_norm.weight");
            fl.has_ffn = has(pf + "ffn_norm.weight");
            if (fl.has_mix) {
                fl.is_gdp = has(ap + "w_gdp_in.weight") || has(ap + "wgate.weight");
                fl.wo = T_(ap + "wo.weight");
                if (fl.is_gdp) {
                    fl.gdp_i = gdp_idx[lid];
                    if (has(ap + "w_gdp_in.weight")) {
                        fl.gdp_split = false;
                        fl.w_gdp_in = T_(ap + "w_gdp_in.weight");
                    } else {
                        fl.gdp_split = true;
                        fl.gdp_parts[0] = T_(ap + "wq.weight");
                        fl.gdp_parts[1] = T_(ap + "wk.weight");
                        fl.gdp_parts[2] = T_(ap + "wv.weight");
                        fl.gdp_parts[3] = T_(ap + "wgate.weight");
                        fl.gdp_parts[4] = T_(ap + "wdecay.weight");
                        fl.gdp_parts[5] = T_(ap + "wbeta.weight");
                    }
                    fl.conv_off = T_(ap + "w_conv1d.weight").off;
                    fl.alog_off = T_(ap + "decay.A_log").off;
                    fl.dtb_off = T_(ap + "decay.dt_bias").off;
                    fl.onorm_off = T_(ap + "o_norm.weight").off;
                } else {
                    fl.kc_b = kc[lid]; fl.vc_b = vc[lid]; fl.ikc_b = ikc[lid];
                    fl.wq = T_(ap + "wq.weight"); fl.wk = T_(ap + "wk.weight"); fl.wv = T_(ap + "wv.weight");
                    fl.idx_wk = T_(ap + "indexer.wk.weight");
                    fl.idx_kn_w = T_(ap + "indexer.k_norm.weight").off;
                    fl.idx_kn_b = T_(ap + "indexer.k_norm.bias").off;
                    fl.idx_qn_w = T_(ap + "indexer.q_input_norm.weight").off;
                    fl.idx_qn_b = T_(ap + "indexer.q_input_norm.bias").off;
                    fl.idx_wqb = T_(ap + "indexer.wq_b.weight");
                    fl.idx_wp = T_(ap + "indexer.weights_proj.weight");
                }
                fl.attn_wl = T_(pf + "attention_connection.writer.write_logit").off;
                fl.attn_rt = T_(pf + "attention_connection.writer.discount.retention_logit").off;
                auto nx = fl.has_ffn ? std::make_pair(T_(pf + "ffn_connection.reader.read_logit").off, T_(pf + "ffn_norm.weight").off)
                                     : next_after_off(i);
                fl.attn_nx_rl = nx.first;
                fl.attn_nx_nw = nx.second;
            }
            if (fl.has_ffn) {
                fl.is_dense_ffn = has(pf + "ffn.ffn.w1.weight");
                if (fl.is_dense_ffn) {
                    fl.ffn_w1 = T_(pf + "ffn.ffn.w1.weight");
                    fl.ffn_w2 = T_(pf + "ffn.ffn.w2.weight");
                } else {
                    fl.mslot = moe_slot[lid];
                    fl.sc_rl = T_(pf + "shortcut_moe_reader.read_logit").off;
                    fl.sc_nw = T_(pf + "shortcut_moe_pre_norm.weight").off;
                    fl.gate = T_(pf + "gate.weight");
                    fl.rbias_off = T_(pf + "router_biases").off;
                    fl.down = T_(pf + "routed_expert_down_proj.weight");
                    fl.up = T_(pf + "routed_expert_up_proj.weight");
                    fl.has_lnorm = has(pf + "routed_expert_norm.weight");
                    if (fl.has_lnorm) fl.lnorm_off = T_(pf + "routed_expert_norm.weight").off;
                    fl.sh_w1 = T_(pf + "shared_experts.w1.weight");
                    fl.sh_w2 = T_(pf + "shared_experts.w2.weight");
                }
                fl.ffn_wl = T_(pf + "ffn_connection.writer.write_logit").off;
                fl.ffn_rt = T_(pf + "ffn_connection.writer.discount.retention_logit").off;
                auto nx = next_after_off(i);
                fl.ffn_nx_rl = nx.first;
                fl.ffn_nx_nw = nx.second;
                if (xs_fuse && i + 1 < lids.size()) {
                    const std::string pn = "layers." + std::to_string(lids[i + 1]) + ".";
                    if (has(pn + "shortcut_moe_reader.read_logit") && has(pn + "shortcut_moe_pre_norm.weight") &&
                        !has(pn + "ffn.ffn.w1.weight") && has(pn + "ffn_norm.weight")) {
                        fl.pre_xs = true;
                        fl.pre_xs_rl = T_(pn + "shortcut_moe_reader.read_logit").off;
                        fl.pre_xs_nw = T_(pn + "shortcut_moe_pre_norm.weight").off;
                    }
                }
            }
            flayers.push_back(fl);
        }
    }

    void alloc_fast() {
        build_e8f();
        const size_t T = TMAX;
        QKV = nb(T * (4096 + 256 + 256 + 128) * 4);
        MOEF = nb(T * (512 + 768) * 4);
        QIW = nb(T * (512 + 4) * 4);
        PACC = nb(size_t(64) * 8 * 16 * 256 * 4);
        PML = nb(size_t(64) * 8 * 16 * 2 * 4);
        SMGRP = nb(80 * 24);
        SMMETA = nb(16);
        build_fast_layers();
    }

    void read2_off(id<MTLBuffer> st, uint64_t rl_off, uint64_t nw_off, uint32_t T, bool want_h, id<MTLBuffer> out, id<MTLBuffer> outh) {
        PSO_SET("nc_read_rms2");
        [E setBuffer:st offset:0 atIndex:0];
        [E setBuffer:sec1 offset:rl_off atIndex:1];
        [E setBuffer:sec1 offset:nw_off atIndex:2];
        [E setBuffer:out offset:0 atIndex:3];
        [E setBuffer:(outh ? outh : out) offset:0 atIndex:4];
        float eps = 1e-5f;
        [E setBytes:&eps length:4 atIndex:5];
        set_u32((want_h && !is_gguf) ? 1u : 0u, 6);
        set_u32(is_gguf ? 1u : 0u, 7);
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void read2(id<MTLBuffer> st, const std::string& rl, const std::string& nw, uint32_t T, bool want_h, id<MTLBuffer> out,
               id<MTLBuffer> outh) {
        read2_off(st, T_(rl).off, T_(nw).off, T, want_h, out, outh);
    }

    id<MTLBuffer> UPD2 = nil;
    void write_read_off(id<MTLBuffer> pre, id<MTLBuffer> outst, uint64_t wl_off, uint64_t rt_off, uint64_t rl2_off, uint64_t nw2_off,
                        uint32_t T, bool two = false, bool has_rl3 = false, uint64_t rl3_off = 0, uint64_t nw3_off = 0) {
        PSO_SET("nc_write_read");
        [E setBuffer:pre offset:0 atIndex:0];
        [E setBuffer:UPD offset:0 atIndex:1];
        [E setBuffer:sec1 offset:wl_off atIndex:2];
        [E setBuffer:sec1 offset:rt_off atIndex:3];
        [E setBuffer:outst offset:0 atIndex:4];
        [E setBuffer:sec1 offset:rl2_off atIndex:5];
        [E setBuffer:sec1 offset:nw2_off atIndex:6];
        [E setBuffer:X offset:0 atIndex:7];
        [E setBuffer:XH offset:0 atIndex:8];
        float eps = 1e-5f;
        [E setBytes:&eps length:4 atIndex:9];
        [E setBuffer:(two ? UPD2 : UPD) offset:0 atIndex:10];
        set_u32(two ? 1 : 0, 11);
        [E setBuffer:(has_rl3 ? sec1 : X) offset:(has_rl3 ? rl3_off : 0) atIndex:12];
        [E setBuffer:(has_rl3 ? sec1 : X) offset:(has_rl3 ? nw3_off : 0) atIndex:13];
        [E setBuffer:(has_rl3 ? XS : X) offset:0 atIndex:14];
        set_u32(has_rl3 ? 1 : 0, 15);
        set_u32(is_gguf ? 1u : 0u, 16);
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void write_read(id<MTLBuffer> pre, id<MTLBuffer> outst, const std::string& wl, const std::string& rt, const std::string& rl2,
                    const std::string& nw2, uint32_t T, bool two = false, const std::string* rl3 = nullptr, const std::string* nw3 = nullptr) {
        write_read_off(pre, outst, T_(wl).off, T_(rt).off, T_(rl2).off, T_(nw2).off, T, two, rl3 != nullptr,
                       rl3 ? T_(*rl3).off : 0, nw3 ? T_(*nw3).off : 0);
    }

    struct FJob {
        const Tensor* w;
        int xsel;
        uint32_t y_off, ldy;
        uint32_t act = 0u;
    };
    struct MJobH {
        uint32_t w_lo, w_hi, rows, K, code, xsel, y_off, ldy, tile0, pad0, pad1, pad2;
    };
    struct MultiPH {
        uint32_t njobs, M, ldx0, ldx1;
        MJobH jobs[4];
    };
    struct MultiP6H {
        uint32_t njobs, M, ldx0, ldx1;
        MJobH jobs[6];
    };

    void multi_gemv_arr(const FJob* jobs, uint32_t njobs, id<MTLBuffer> x0, size_t x0off, uint32_t ldx0, id<MTLBuffer> x1, uint32_t ldx1,
                        id<MTLBuffer> y, size_t yoff, uint32_t M) {
        const uint32_t nt = xsv_nt8 ? ((k0_mask&2u)?M:8u) : (M == 1) ? 1 : (M == 2) ? 2 : (M == 3) ? 3 : (M == 4) ? 4 : 8;
        if(xsv_nt8){
            if(!is_gguf||!jobs||njobs<1||njobs>6||M<1||M>8||!x0||!y||yoff>[y length]||x0off>[x0 length]){
                fprintf(stderr,"R8 XSV multi shape invalid\n");exit(2);}
            for(uint32_t i=0;i<njobs;++i){
                const auto& j=jobs[i];const bool alt=j.xsel==1;
                const id<MTLBuffer> xb=alt?x1:x0;const uint64_t xo=alt?0:x0off;const uint64_t ld=alt?ldx1:ldx0;
                if(!j.w||j.xsel<0||j.xsel>1||!xb||!j.w->rows||!j.w->cols||(j.w->cols%256u)||ld<j.w->cols||
                    j.ldy<j.w->rows||xo>[xb length]||4ull*(uint64_t(M-1)*ld+j.w->cols)>[xb length]-xo||
                    4ull*(uint64_t(j.y_off)+uint64_t(M-1)*j.ldy+j.w->rows)>[y length]-yoff){
                    fprintf(stderr,"R8 XSV multi job shape invalid\n");exit(2);}
            }
        }
        if (is_gguf || njobs > 4u) {
            MultiP6H p{};
            p.njobs = njobs; p.M = M; p.ldx0 = ldx0; p.ldx1 = ldx1;
            uint32_t tiles = 0;
            bool fast = true;
            for (uint32_t i = 0; i < njobs; ++i) {
                MJobH& j = p.jobs[i];
                const uint64_t off = jobs[i].w->off;
                j.w_lo = uint32_t(off & 0xFFFFFFFFu);
                j.w_hi = uint32_t(off >> 32);
                j.rows = jobs[i].w->rows;
                j.K = jobs[i].w->cols;
                j.code = jobs[i].w->code;
                if (!is_gguf_fast_code(j.code)) fast = false;
                j.xsel = uint32_t(jobs[i].xsel);
                j.y_off = jobs[i].y_off;
                j.ldy = jobs[i].ldy;
                j.tile0 = tiles;
                j.pad0 = jobs[i].act;
                tiles += (j.rows + 7) / 8;
            }
            if(xsv_nt8 && (!is_gguf || !fast || M<1 || M>8)){fprintf(stderr,"R8 XSV multi GEMV unsupported\n");exit(2);}
            const char* nm = xsv_nt8 ? ((k0_mask&2u)?k0_multi_name(M):"nc_multi_gemv6_gguf_xsv8") : fast
                ? ((nt == 1) ? "nc_multi_gemv6_gguf_1" : (nt == 2) ? "nc_multi_gemv6_gguf_2" : (nt == 3) ? "nc_multi_gemv6_gguf_3" : (nt == 4) ? "nc_multi_gemv6_gguf_4" : "nc_multi_gemv6_gguf_8")
                : ((nt == 1) ? "nc_multi_gemv6_iq_1" : (nt == 2) ? "nc_multi_gemv6_iq_2" : (nt == 3) ? "nc_multi_gemv6_iq_3" : (nt == 4) ? "nc_multi_gemv6_iq_4" : "nc_multi_gemv6_iq_8");
            if(r81_f1_probe&&xsv_nt8&&k0_mask==7u){
                bool q8=true;std::array<r81f1::Job,6> desc{};
                for(uint32_t i=0;i<njobs;i++){
                    const auto&j=p.jobs[i];q8=q8&&j.code==MC_Q8_0;
                    desc[i]={uint64_t(j.w_hi)<<32|j.w_lo,j.rows,j.K,j.code,j.xsel,j.y_off,j.ldy,j.pad0};
                }
                if(!q8)++r81_f1_mixed;
                else{
                    const r81f1::Buffers bu{sec1.length,x0.length,x1.length,y.length,x0off,yoff,ldx0,ldx1,
                        y==x0||y==x1||y==sec1};
                    auto plan=r81f1::plan(std::span<const r81f1::Job>(desc.data(),njobs),M,bu);
                    bool exact=plan&&plan->tiles==tiles;
                    if(plan)for(uint32_t i=0;i<njobs;i++)exact=exact&&plan->tile0[i]==p.jobs[i].tile0;
                    if(!exact)++r81_f1_guard_fallback; // original generic path, before submit
                    else{++r81_f1_eligible;if(r81_f1_q8_multi){nm=k0_f1_multi_name(M);++r81_f1_take;}}
                }
            }
            PSO_SET(nm);
            [E setBuffer:sec1 offset:0 atIndex:0];
            [E setBuffer:x0 offset:x0off atIndex:1];
            [E setBuffer:x1 offset:0 atIndex:2];
            [E setBuffer:y offset:yoff atIndex:3];
            [E setBytes:&p length:sizeof(p) atIndex:4];
            [E setBuffer:E8F offset:0 atIndex:5];
            [E dispatchThreadgroups:MTLSizeMake(tiles, (M + nt - 1) / nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        MultiPH p{};
        p.njobs = njobs;
        p.M = M;
        p.ldx0 = ldx0;
        p.ldx1 = ldx1;
        uint32_t tiles = 0;
        for (uint32_t i = 0; i < njobs; ++i) {
            MJobH& j = p.jobs[i];
            const uint64_t off = jobs[i].w->off;
            j.w_lo = uint32_t(off & 0xFFFFFFFFu);
            j.w_hi = uint32_t(off >> 32);
            j.rows = jobs[i].w->rows;
            j.K = jobs[i].w->cols;
            j.code = jobs[i].w->code;
            j.xsel = uint32_t(jobs[i].xsel);
            j.y_off = jobs[i].y_off;
            j.ldy = jobs[i].ldy;
            j.tile0 = tiles;
            tiles += (j.rows + 7) / 8;
        }
        const char* nm = (nt == 1) ? "nc_multi_gemv_1" : (nt == 2) ? "nc_multi_gemv_2" : (nt == 3) ? "nc_multi_gemv_3" : (nt == 4) ? "nc_multi_gemv_4" : "nc_multi_gemv_8";
        PSO_SET(nm);
        [E setBuffer:sec1 offset:0 atIndex:0];
        [E setBuffer:x0 offset:x0off atIndex:1];
        [E setBuffer:x1 offset:0 atIndex:2];
        [E setBuffer:y offset:yoff atIndex:3];
        [E setBytes:&p length:sizeof(p) atIndex:4];
        [E setBuffer:E8F offset:0 atIndex:5];
        [E dispatchThreadgroups:MTLSizeMake(tiles, (M + nt - 1) / nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void multi_gemv(const std::vector<FJob>& jobs, id<MTLBuffer> x0, size_t x0off, uint32_t ldx0, id<MTLBuffer> x1, uint32_t ldx1,
                    id<MTLBuffer> y, size_t yoff, uint32_t M) {
        multi_gemv_arr(jobs.data(), uint32_t(jobs.size()), x0, x0off, ldx0, x1, ldx1, y, yoff, M);
    }

    // y = rot(relu2(W x)) with 128 rows per threadgroup
    void gemv_act_rot(const Tensor& w, id<MTLBuffer> x, uint32_t ldx, id<MTLBuffer> y, uint32_t ldy, uint32_t M) {
        const uint32_t nt = (M == 1) ? 1 : (M == 2) ? 2 : (M == 3) ? 3 : (M == 4) ? 4 : 8;
        const char* nm = (nt == 1) ? "nc_gemv_act_rot_1" : (nt == 2) ? "nc_gemv_act_rot_2" : (nt == 3) ? "nc_gemv_act_rot_3" : (nt == 4) ? "nc_gemv_act_rot_4" : "nc_gemv_act_rot_8";
        PSO_SET(nm);
        [E setBuffer:sec1 offset:w.off atIndex:0];
        [E setBuffer:x offset:0 atIndex:1];
        [E setBuffer:y offset:0 atIndex:2];
        GemvP p{w.rows, w.cols, ldx, ldy, M, 0u, w.code, 0};
        [E setBytes:&p length:sizeof(p) atIndex:3];
        [E setBuffer:E8F offset:0 atIndex:4];
        [E dispatchThreadgroups:MTLSizeMake(w.rows / 128, (M + nt - 1) / nt, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }

    void dsa_select_buf(id<MTLBuffer> ikc_b, uint32_t T, uint32_t pos0, id<MTLBuffer> qi, size_t qioff, id<MTLBuffer> wi, size_t wioff) {
        const uint32_t qfirst = (2048u > pos0 + 1u) ? (2048u - pos0 - 1u) : 0u;
        const uint32_t nstride = maxctx;
        for (uint32_t q0 = qfirst; q0 < T;) {
            const uint32_t bq = std::min<uint32_t>(T - q0, scores_bq);
            PSO_SET("nc_dsa_scores");
            [E setBuffer:qi offset:qioff atIndex:0];
            [E setBuffer:wi offset:wioff atIndex:1];
            [E setBuffer:ikc_b offset:0 atIndex:2];
            [E setBuffer:SCORES offset:0 atIndex:3];
            set_u32(pos0, 4);
            set_u32(q0, 5);
            set_u32(nstride, 6);
            const uint32_t nmax = pos0 + q0 + bq;
            [E dispatchThreadgroups:MTLSizeMake((nmax + 255) / 256, bq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            PSO_SET("nc_dsa_topk");
            [E setBuffer:SCORES offset:0 atIndex:0];
            [E setBuffer:SEL offset:0 atIndex:1];
            set_u32(pos0, 2);
            set_u32(q0, 3);
            set_u32(nstride, 4);
            [E dispatchThreadgroups:MTLSizeMake(bq, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            q0 += bq;
        }
    }

    void fast_gdp(const FastLayer& fl, uint32_t T) {
        if (!fl.gdp_split) {
            gemv_t(fl.w_gdp_in, X, XH, 3072, PROJ, 18528, T, false);
        } else {
            const FJob j6[6] = {
                {&fl.gdp_parts[0], fl.gdp_parts[0].fwht ? 1 : 0, 0u,     18528u},
                {&fl.gdp_parts[1], fl.gdp_parts[1].fwht ? 1 : 0, 3072u,  18528u},
                {&fl.gdp_parts[2], fl.gdp_parts[2].fwht ? 1 : 0, 12288u, 18528u},
                {&fl.gdp_parts[3], fl.gdp_parts[3].fwht ? 1 : 0, 16896u, 18528u},
                {&fl.gdp_parts[4], fl.gdp_parts[4].fwht ? 1 : 0, 18432u, 18528u},
                {&fl.gdp_parts[5], fl.gdp_parts[5].fwht ? 1 : 0, 18456u, 18528u},
            };
            multi_gemv_arr(j6, 6, X, 0, 3072, XH, 3072, PROJ, 0, T);
        }
        PSO_SET("nc_gdp_step");
        [E setBuffer:PROJ offset:0 atIndex:0];
        [E setBuffer:sec1 offset:fl.conv_off atIndex:1];
        [E setBuffer:CONVALL offset:size_t(fl.gdp_i) * 16896 * 3 * 4 atIndex:2];
        [E setBuffer:RECALL offset:size_t(fl.gdp_i) * 196608 * 4 atIndex:3];
        [E setBuffer:sec1 offset:fl.alog_off atIndex:4];
        [E setBuffer:sec1 offset:fl.dtb_off atIndex:5];
        [E setBuffer:sec1 offset:fl.onorm_off atIndex:6];
        [E setBuffer:U offset:0 atIndex:7];
        set_u32(T, 8);
        [E setBuffer:(hist_on ? RHIST : X) offset:0 atIndex:9];
        [E setBuffer:(hist_on ? CHIST : X) offset:0 atIndex:10];
        set_u32(hist_on ? 1 : 0, 11);
        set_u32(uint32_t(fl.gdp_i), 12);
        set_u32(is_gguf ? 1u : 0u, 13);
        [E dispatchThreadgroups:MTLSizeMake(24, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        if (fl.wo.fwht) fwht(U, UH, 1536, T, false);
        gemv_t(fl.wo, U, UH, 1536, UPD, 3072, T, false);
    }

    void fast_dsa(const FastLayer& fl, uint32_t T, uint32_t pos0) {
        const uint32_t oq = 0, ok = T * 4096, ov = ok + T * 256, oi = ov + T * 256;
        const FJob j4[4] = {{&fl.wq, fl.wq.fwht ? 1 : 0, oq, 4096}, {&fl.wk, fl.wk.fwht ? 1 : 0, ok, 256},
                            {&fl.wv, fl.wv.fwht ? 1 : 0, ov, 256}, {&fl.idx_wk, fl.idx_wk.fwht ? 1 : 0, oi, 128}};
        multi_gemv_arr(j4, 4, X, 0, 3072, XH, 3072, QKV, 0, T);
        PSO_SET(dsa_kv_q4 ? "nc_q4_dsa_kv_write" : "nc_dsa_kv_write");
        [E setBuffer:QKV offset:size_t(ok) * 4 atIndex:0];
        [E setBuffer:QKV offset:size_t(ov) * 4 atIndex:1];
        [E setBuffer:QKV offset:size_t(oi) * 4 atIndex:2];
        [E setBuffer:sec1 offset:fl.idx_kn_w atIndex:3];
        [E setBuffer:sec1 offset:fl.idx_kn_b atIndex:4];
        [E setBuffer:fl.kc_b offset:0 atIndex:5];
        [E setBuffer:fl.vc_b offset:0 atIndex:6];
        [E setBuffer:fl.ikc_b offset:0 atIndex:7];
        set_u32(pos0, 8);
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (pos0 + T > 2048u) {
            PSO_SET("nc_layernorm");
            [E setBuffer:X offset:0 atIndex:0];
            [E setBuffer:sec1 offset:fl.idx_qn_w atIndex:1];
            [E setBuffer:sec1 offset:fl.idx_qn_b atIndex:2];
            [E setBuffer:QIN offset:0 atIndex:3];
            set_u32(3072, 4);
            float eps = 1e-6f;
            [E setBytes:&eps length:4 atIndex:5];
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            const FJob j2[2] = {{&fl.idx_wqb, 1, 0, 512}, {&fl.idx_wp, 0, T * 512, 4}};
            multi_gemv_arr(j2, 2, X, 0, 3072, QIN, 3072, QIW, 0, T);
            dsa_select_buf(fl.ikc_b, T, pos0, QIW, 0, QIW, size_t(T) * 512 * 4);
        }
        const uint32_t nsplit = (T == 1 || (k0_mask&4u)) ? 32u : 16u;
        if(k0_mask&4u){const uint64_t rec=uint64_t(T)*nsplit*16u;
            if(T<1||T>8||rec*256u*4u>[PACC length]||rec*2u*4u>[PML length]){fprintf(stderr,"K0 attention scratch invalid\n");exit(2);}}
        PSO_SET(dsa_kv_q4 ? "nc_q4_dsa_attn_part" : "nc_dsa_attn_part");
        [E setBuffer:QKV offset:0 atIndex:0];
        [E setBuffer:fl.kc_b offset:0 atIndex:1];
        [E setBuffer:fl.vc_b offset:0 atIndex:2];
        [E setBuffer:SEL offset:0 atIndex:3];
        [E setBuffer:PACC offset:0 atIndex:4];
        [E setBuffer:PML offset:0 atIndex:5];
        set_u32(pos0, 6);
        set_u32(nsplit, 7);
        [E dispatchThreadgroups:MTLSizeMake(T, nsplit, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        PSO_SET("nc_dsa_attn_merge");
        [E setBuffer:PACC offset:0 atIndex:0];
        [E setBuffer:PML offset:0 atIndex:1];
        [E setBuffer:ATT offset:0 atIndex:2];
        [E setBuffer:ATTH offset:0 atIndex:3];
        set_u32(nsplit, 4);
        set_u32(fl.wo.fwht ? 1u : 0u, 5);
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        gemv_t(fl.wo, ATT, ATTH, 4096, UPD, 3072, T, false);
    }

    void fast_moe(const FastLayer& fl, uint32_t T, id<MTLBuffer> pre) {
        const int slot = fl.mslot;
        if (xs_ready) xs_ready = false;
        else read2_off(pre, fl.sc_rl, fl.sc_nw, T, false, XS, nil);
        const Tensor &gate = fl.gate, &down = fl.down;
        const Tensor &sw1 = fl.sh_w1, &sw2 = fl.sh_w2;
        const bool mv3 = (!is_gguf && T <= 2 && fused_moe && !skm && mv3_on);
        id<MTLBuffer> LG = mv3 ? HQ : MOEF;
        const size_t lgoff = mv3 ? size_t(T) * 11 * 4096 * 4 : 0;
        if (mv3) {
            const FJob j3[3] = {{&gate, 0, T * 4096, 512, 0u}, {&down, 0, T * 4096 + T * 512, 768, 0u}, {&sw1, 1, 0, 4096, 0u}};
            multi_gemv_arr(j3, 3, XS, 0, 3072, (sw1.fwht ? XH : X), 3072, HQ, size_t(T) * 10 * 4096 * 4, T);
        } else if (!(skm & 1)) {
            const FJob j2[2] = {{&gate, 0, 0, 512, 0u}, {&down, 0, T * 512, 768, 0u}};
            multi_gemv_arr(j2, 2, XS, 0, 3072, XS, 3072, MOEF, 0, T);
        }
        const bool dedup_small = ((xsv_nt8 ? (T>=1 && T<=8) : (T>=2 && T<=4)) && fused_moe && !skm);
        if (dedup_small) {
            PSO_SET(xsv_nt8 ? "nc_route2_dedup_xsv8" : "nc_route2_dedup");
            [E setBuffer:LG offset:lgoff atIndex:0];
            [E setBuffer:sec1 offset:fl.rbias_off atIndex:1];
            [E setBuffer:IDX offset:0 atIndex:2];
            [E setBuffer:WGT offset:0 atIndex:3];
            float rs = 3.16f;
            [E setBytes:&rs length:4 atIndex:4];
            [E setBuffer:LG offset:lgoff + size_t(T) * 512 * 4 atIndex:5];
            [E setBuffer:ZINH offset:0 atIndex:6];
            set_u32(fix_exp, 7);
            [E setBuffer:SMGRP offset:0 atIndex:8];
            [E setBuffer:SMMETA offset:0 atIndex:9];
            set_u32(T, 10);
            set_u32(is_gguf ? 0u : 1u, 11);
            [E dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (is_gguf) {
            PSO_SET("nc_route2_norot");
            [E setBuffer:LG offset:lgoff atIndex:0];
            [E setBuffer:sec1 offset:fl.rbias_off atIndex:1];
            [E setBuffer:IDX offset:0 atIndex:2];
            [E setBuffer:WGT offset:0 atIndex:3];
            float rs = 3.16f;
            [E setBytes:&rs length:4 atIndex:4];
            set_u32(fix_exp, 5);
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            PSO_SET("nc_route2");
            [E setBuffer:LG offset:lgoff atIndex:0];
            [E setBuffer:sec1 offset:fl.rbias_off atIndex:1];
            [E setBuffer:IDX offset:0 atIndex:2];
            [E setBuffer:WGT offset:0 atIndex:3];
            float rs = 3.16f;
            [E setBytes:&rs length:4 atIndex:4];
            [E setBuffer:LG offset:lgoff + size_t(T) * 512 * 4 atIndex:5];
            [E setBuffer:ZINH offset:0 atIndex:6];
            set_u32(fix_exp, 7);
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
        }
        if ((T <= 4 || (xsv_nt8 && T<=8)) && fused_moe && !skm) {
            struct FusedPH { uint32_t stage, moe_slot, nrouted, T, sh_rows, sh_K, sh_code, R; };
            const size_t shoff = size_t(T) * 10 * 4096 * 4;
            id<MTLBuffer> s1_out = is_gguf ? AQ : HQ;
            if (T == 1 && !xsv_nt8) {
                for (uint32_t st = 1; st <= 2; ++st) {
                    const Tensor& sw = (st == 1) ? sw1 : sw2;
                    const uint32_t ecode = is_gguf ? ((st == 1) ? moe_w1_code[size_t(slot)] : moe_w2_code[size_t(slot)]) : 0u;
                    const char* spec_k = (is_gguf && !all_exp_repacked) ? gguf_exp_fused_k(ecode) : nullptr;
                    const char* fk = !is_gguf ? "nc_moe_fused"
                        : spec_k ? spec_k
                        : ((all_exp_repacked && is_gguf_fast_code(sw.code)) ? "nc_moe_fused_rp" : "nc_moe_fused_iq");
                    PSO_SET(fk);
                    [E setBuffer:sec3 offset:0 atIndex:1];
                    [E setBuffer:IDX offset:0 atIndex:2];
                    [E setBuffer:(st == 1 ? LG : AQ) offset:(st == 1 ? lgoff + size_t(T) * 512 * 4 : 0) atIndex:3];
                    [E setBuffer:(st == 1 ? ZINH : AHQ) offset:0 atIndex:4];
                    [E setBuffer:(st == 1 ? s1_out : YQ) offset:0 atIndex:5];
                    const uint32_t fr = (st == 1) ? fr1 : fr2;
                    const uint32_t nrouted = T * 10u * ((st == 1) ? 4096u : 768u) / (4u * fr);
                    const uint32_t shr = (st == 1 && mv3) ? 0u : sw.rows;
                    FusedPH fp{st, uint32_t(slot), nrouted, T, shr, sw.cols, sw.code, fr};
                    [E setBytes:&fp length:sizeof(fp) atIndex:6];
                    [E setBuffer:E8F offset:0 atIndex:7];
                    [E setBuffer:sec1 offset:sw.off atIndex:8];
                    if (st == 1) [E setBuffer:(sw.fwht ? XH : X) offset:0 atIndex:9];
                    else [E setBuffer:(sw.fwht ? AHQ : AQ) offset:shoff atIndex:9];
                    [E setBuffer:(st == 1 ? s1_out : UPD2) offset:(st == 1 ? shoff : 0) atIndex:10];
                    const uint32_t sh_tgs = spec_k ? ((shr + 7u) / 8u) : ((shr + 3u) / 4u);
                    [E dispatchThreadgroups:MTLSizeMake(nrouted + sh_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (st == 1 && !is_gguf) {
                        PSO_SET("nc_expert_act");
                        [E setBuffer:HQ offset:0 atIndex:0];
                        [E setBuffer:AQ offset:0 atIndex:1];
                        [E setBuffer:AHQ offset:0 atIndex:2];
                        [E dispatchThreads:MTLSizeMake(size_t(T) * 11 * 32 * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
            } else {
                for (uint32_t st = 1; st <= 2; ++st) {
                    const Tensor& sw = (st == 1) ? sw1 : sw2;
                    const uint32_t ecode = is_gguf ? ((st == 1) ? moe_w1_code[size_t(slot)] : moe_w2_code[size_t(slot)]) : 0u;
                    const char* spec_k = (is_gguf && !all_exp_repacked) ? gguf_exp_dedup_k(ecode) : nullptr;
                    if(xsv_nt8 && (!is_gguf || all_exp_repacked || (ecode!=MC_IQ3_XXS && ecode!=MC_IQ3_S) || sw.code!=MC_Q8_0)){
                        fprintf(stderr,"R8 XSV requires original IQ3 expert / Q8 shared codec\n");exit(2);}
                    const char* fk = xsv_nt8 ? ((k0_mask&2u)?k0_moe_name(T,(k0_mask&1u)&&st==2,ecode==MC_IQ3_S):
                        ((k0_mask&1u)&&st==2)?(ecode==MC_IQ3_XXS?"nc_moe_fused_dedup_xsv8_canonical_iq3xxs":"nc_moe_fused_dedup_xsv8_canonical_iq3s"):
                        (ecode==MC_IQ3_XXS?"nc_moe_fused_dedup_xsv8_iq3xxs":"nc_moe_fused_dedup_xsv8_iq3s")) : !is_gguf ? "nc_moe_fused_dedup"
                        : spec_k ? spec_k
                        : ((all_exp_repacked && is_gguf_fast_code(sw.code)) ? "nc_moe_fused_dedup_rp" : "nc_moe_fused_dedup_iq");
                    PSO_SET(fk);
                    [E setBuffer:sec3 offset:0 atIndex:1];
                    [E setBuffer:SMGRP offset:0 atIndex:2];
                    [E setBuffer:SMMETA offset:0 atIndex:3];
                    [E setBuffer:(st == 1 ? LG : AQ) offset:(st == 1 ? lgoff + size_t(T) * 512 * 4 : 0) atIndex:4];
                    [E setBuffer:(st == 1 ? ZINH : AHQ) offset:0 atIndex:5];
                    [E setBuffer:(st == 1 ? s1_out : YQ) offset:0 atIndex:6];
                    const uint32_t R = (st == 1) ? 4u : 2u;
                    const uint32_t nrouted = T * 10u * ((st == 1) ? 4096u : 768u) / (4u * R);
                    const uint32_t shr = (st == 1 && mv3) ? 0u : sw.rows;
                    FusedPH fp{st, uint32_t(slot), nrouted, T, shr, sw.cols, sw.code, R};
                    [E setBytes:&fp length:sizeof(fp) atIndex:7];
                    [E setBuffer:E8F offset:0 atIndex:8];
                    [E setBuffer:sec1 offset:sw.off atIndex:9];
                    if (st == 1) [E setBuffer:(sw.fwht ? XH : X) offset:0 atIndex:10];
                    else [E setBuffer:(sw.fwht ? AHQ : AQ) offset:shoff atIndex:10];
                    [E setBuffer:(st == 1 ? s1_out : UPD2) offset:(st == 1 ? shoff : 0) atIndex:11];
                    [E dispatchThreadgroups:MTLSizeMake(nrouted + (shr + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (st == 1 && !is_gguf) {
                        PSO_SET("nc_expert_act");
                        [E setBuffer:HQ offset:0 atIndex:0];
                        [E setBuffer:AQ offset:0 atIndex:1];
                        [E setBuffer:AHQ offset:0 atIndex:2];
                        [E dispatchThreads:MTLSizeMake(size_t(T) * 11 * 32 * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
            }
        } else {
        if (!(skm & 2) && s1gen) {
            PSO_SET(is_gguf ? "nc_expert_gemv_iq" : (er == 2 ? "nc_expert_gemv_r2" : er == 4 ? "nc_expert_gemv_r4" : "nc_expert_gemv"));
            [E setBuffer:sec3 offset:0 atIndex:1];
            [E setBuffer:IDX offset:0 atIndex:2];
            [E setBuffer:MOEF offset:size_t(T) * 512 * 4 atIndex:3];
            [E setBuffer:ZINH offset:0 atIndex:4];
            [E setBuffer:HQ offset:0 atIndex:5];
            ExpertP pg{1, uint32_t(slot), T * 10, 0};
            [E setBytes:&pg length:sizeof(pg) atIndex:6];
            [E setBuffer:E8F offset:0 atIndex:7];
            [E dispatchThreadgroups:MTLSizeMake(1024 / (is_gguf ? 1 : (er > 1 ? er : 1)), T * 10, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            PSO_SET("nc_expert_act");
            [E setBuffer:HQ offset:0 atIndex:0];
            [E setBuffer:AQ offset:0 atIndex:1];
            [E setBuffer:AHQ offset:0 atIndex:2];
            [E dispatchThreads:MTLSizeMake(size_t(T) * 10 * 32 * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            nobar = true;
        } else if (!(skm & 2)) {
        PSO_SET("nc_expert_s1");
        [E setBuffer:sec3 offset:0 atIndex:1];
        [E setBuffer:IDX offset:0 atIndex:2];
        [E setBuffer:MOEF offset:size_t(T) * 512 * 4 atIndex:3];
        [E setBuffer:ZINH offset:0 atIndex:4];
        [E setBuffer:AQ offset:0 atIndex:5];
        [E setBuffer:AHQ offset:0 atIndex:6];
        ExpertP p1{1, uint32_t(slot), T * 10, 0};
        [E setBytes:&p1 length:sizeof(p1) atIndex:7];
        [E setBuffer:E8F offset:0 atIndex:8];
        [E dispatchThreadgroups:MTLSizeMake(32, T * 10, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        nobar = true;
        }
        if (!(skm & 16)) {
            if (sw2.fwht) gemv_act_rot(sw1, sw1.fwht ? XH : X, 3072, SHH, 4096, T);
            else {
                gemv_t(sw1, X, XH, 3072, SH, 4096, T, false);
                relu2_inplace(SH, T * 4096u);
            }
        }
        if (!(skm & 4)) {
        PSO_SET(is_gguf ? "nc_expert_gemv_iq" : (er == 2 ? "nc_expert_gemv_r2" : er == 4 ? "nc_expert_gemv_r4" : "nc_expert_gemv"));
        [E setBuffer:sec3 offset:0 atIndex:1];
        [E setBuffer:IDX offset:0 atIndex:2];
        [E setBuffer:AQ offset:0 atIndex:3];
        [E setBuffer:AHQ offset:0 atIndex:4];
        [E setBuffer:YQ offset:0 atIndex:5];
        ExpertP p2{2, uint32_t(slot), T * 10, 0};
        [E setBytes:&p2 length:sizeof(p2) atIndex:6];
        [E setBuffer:E8F offset:0 atIndex:7];
        [E dispatchThreadgroups:MTLSizeMake(192 / (is_gguf ? 1 : (er > 1 ? er : 1)), T * 10, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        nobar = true;
        }
        if (!(skm & 32)) gemv(sw2, sw2.fwht ? SHH : SH, 0, 4096, UPD2, 0, 3072, T, false, true);
        }
        if (skm & 8) return;
        PSO_SET("nc_up_combine");
        [E setBuffer:YQ offset:0 atIndex:0];
        [E setBuffer:WGT offset:0 atIndex:1];
        [E setBuffer:sec1 offset:fl.up.off atIndex:2];
        [E setBuffer:UPD offset:0 atIndex:3];
        float eps = 1e-5f;
        [E setBytes:&eps length:4 atIndex:4];
        [E setBuffer:E8F offset:0 atIndex:5];
        if (fl.has_lnorm) [E setBuffer:sec1 offset:fl.lnorm_off atIndex:6];
        else [E setBuffer:ONES768 offset:0 atIndex:6];
        set_u32(fl.up.code, 7);
        [E dispatchThreadgroups:MTLSizeMake(384, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_forward_fast(uint32_t T, uint32_t pos0, uint32_t lrow0, uint32_t nlog, bool want_argmax) {
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
        require_prefill_rows(T,pos0,"forward-fast");
        if(prefill_active_rows&&(lrow0>T||nlog>T-lrow0||nlog>8))exit(5);
#endif
        {
            PSO_SET("nc_embed");
            [E setBuffer:sec1 offset:t_embed.off atIndex:0];
            [E setBuffer:IDS offset:0 atIndex:1];
            [E setBuffer:Sa offset:0 atIndex:2];
            [E setBuffer:E8F offset:0 atIndex:3];
            set_u32(t_embed.code, 4);
            set_u32(t_embed.fwht ? 1 : 0, 5);
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
        }
        id<MTLBuffer> a = Sa, b = Sb;
        const size_t nb_ = flayers.size();
        xs_ready = false;
        read2_off(a, first_rl_off, first_nw_off, T, true, X, XH);
        int nblk = 0;
        for (size_t i = 0; i < nb_; ++i) {
            const FastLayer& fl = flayers[i];
            id<MTLBuffer> cur = a;
            if (fl.has_mix) {
                if (fl.is_gdp) { if (!skip_g) fast_gdp(fl, T); }
                else { if (!skip_a) fast_dsa(fl, T, pos0); }
                write_read_off(a, b, fl.attn_wl, fl.attn_rt, fl.attn_nx_rl, fl.attn_nx_nw, T);
                cur = b;
            }
            if (fl.has_ffn) {
                if (fl.is_dense_ffn) {
                    if (fl.ffn_w2.fwht) {
                        gemv_act_rot(fl.ffn_w1, fl.ffn_w1.fwht ? XH : X, 3072, HDH, 12288, T);
                        gemv_t(fl.ffn_w2, HDH, HDH, 12288, UPD, 3072, T, false);
                    } else {
                        const uint32_t nt = xsv_nt8 ? ((k0_mask&2u)?T:8u) : (T == 1) ? 1 : (T == 2) ? 2 : (T == 3) ? 3 : (T == 4) ? 4 : 8;
                        if(xsv_nt8 && (fl.ffn_w1.code != MC_Q8_0 || T>8)){fprintf(stderr,"R8 XSV dense unsupported\n");exit(2);}
                        const bool fast_ded = (nt <= 4u || xsv_nt8) && (fl.ffn_w1.code == MC_Q8_0 || fl.ffn_w1.code == MC_IQ4_XS || fl.ffn_w1.code == MC_RP_Q4_3S);
                        const char* nm = nullptr;
                        if (fast_ded) {
                            if (fl.ffn_w1.code == MC_Q8_0) nm = xsv_nt8 ? ((k0_mask&2u)?k0_q8_name(T):"nc_gemv_q8_0_8") : (nt == 1) ? "nc_gemv_q8_0_1" : (nt == 2) ? "nc_gemv_q8_0_2" : (nt == 3) ? "nc_gemv_q8_0_3" : "nc_gemv_q8_0_4";
                            else if (fl.ffn_w1.code == MC_IQ4_XS) nm = (nt == 1) ? "nc_gemv_iq4xs_1" : (nt == 2) ? "nc_gemv_iq4xs_2" : (nt == 3) ? "nc_gemv_iq4xs_3" : "nc_gemv_iq4xs_4";
                            else nm = (nt == 1) ? "nc_gemv_rp_q4_3s_1" : (nt == 2) ? "nc_gemv_rp_q4_3s_2" : (nt == 3) ? "nc_gemv_rp_q4_3s_3" : "nc_gemv_rp_q4_3s_4";
                        } else {
                            nm = (nt == 1) ? "nc_gemv_act_gguf_1" : (nt == 2) ? "nc_gemv_act_gguf_2" : (nt == 3) ? "nc_gemv_act_gguf_3" : (nt == 4) ? "nc_gemv_act_gguf_4" : "nc_gemv_act_gguf_8";
                        }
                        PSO_SET(nm);
                        [E setBuffer:sec1 offset:fl.ffn_w1.off atIndex:0];
                        [E setBuffer:X offset:0 atIndex:1];
                        [E setBuffer:HD offset:0 atIndex:2];
                        GemvP p{fl.ffn_w1.rows, fl.ffn_w1.cols, 3072u, 12288u, T, 0u, fl.ffn_w1.code, 1u};
                        [E setBytes:&p length:sizeof(p) atIndex:3];
                        if (!fast_ded) [E setBuffer:E8F offset:0 atIndex:4];
                        [E dispatchThreadgroups:MTLSizeMake((fl.ffn_w1.rows + 7u) / 8u, (T + nt - 1u) / nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        gemv(fl.ffn_w2, HD, 0, 12288, UPD, 0, 3072, T, false);
                    }
                } else {
                    if (!skip_m) fast_moe(fl, T, a);
                }
                write_read_off(cur, a, fl.ffn_wl, fl.ffn_rt, fl.ffn_nx_rl, fl.ffn_nx_nw, T, !fl.is_dense_ffn,
                               fl.pre_xs, fl.pre_xs_rl, fl.pre_xs_nw);
                xs_ready = fl.pre_xs;
            } else if (cur == b) {
                std::swap(a, b);
            }
            ++nblk;
            trace_flush(a, T);
            if (nblk >= max_blocks) return;
        }
        if (nlog == 0) return;
        if (skip_h) return;
        gemv(t_lm_head, t_lm_head.fwht ? XH : X, size_t(lrow0) * 3072 * 4, 3072, LOGITS, 0, 262144, nlog, false, true);
        if (spec_rows) {
            encode_verify_epilog(nlog);
        } else if (want_argmax) {
            encode_plain_argmax();
        }
    }
    void encode_verify_epilog(uint32_t nlog) {
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
        if(prefill_active_rows&&(!nlog||nlog>4||nlog>prefill_active_rows))exit(5);
#endif
        copy_rows(X, 0, HROWS, 0, nlog * 3072 / 4);
        for (uint32_t r = 0; r < nlog; ++r) {
            PSO_SET("nc_argmax1");
            [E setBuffer:LOGITS offset:size_t(r) * 262144 * 4 atIndex:0];
            [E setBuffer:PV offset:0 atIndex:1];
            [E setBuffer:PI offset:0 atIndex:2];
            set_u32(262144, 3);
            [E dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            PSO_SET("nc_argmax2");
            [E setBuffer:PV offset:0 atIndex:0];
            [E setBuffer:PI offset:0 atIndex:1];
            [E setBuffer:OUTTOK offset:size_t(r) * 4 atIndex:2];
            set_u32(256, 3);
            [E dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        }
    }
    void encode_plain_argmax() {
        PSO_SET("nc_argmax1");
        [E setBuffer:LOGITS offset:0 atIndex:0];
        [E setBuffer:PV offset:0 atIndex:1];
        [E setBuffer:PI offset:0 atIndex:2];
        set_u32(262144, 3);
        [E dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        PSO_SET("nc_argmax2");
        [E setBuffer:PV offset:0 atIndex:0];
        [E setBuffer:PI offset:0 atIndex:1];
        [E setBuffer:OUTTOK offset:size_t(tok_slot) * 4 atIndex:2];
        set_u32(256, 3);
        [E dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        if (chain_ids) {  // feed the next token's embedding without a host round trip
            PSO_SET("nc_tok_to_ids");
            [E setBuffer:OUTTOK offset:size_t(tok_slot) * 4 atIndex:0];
            [E setBuffer:IDS offset:0 atIndex:1];
            [E dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
    }


    // ================= DMTP-5 / Fast Partial-MTP drafter (speculative decoding) =================
    static constexpr uint32_t PROXY_BASE = 16384u;
    static constexpr uint32_t PROXY_PROMPT = 384u;
    static constexpr uint32_t PROXY_REPLY = 128u;
    static constexpr uint32_t PROXY_CTX = PROXY_PROMPT + PROXY_REPLY;  // 512
    static constexpr uint32_t PROXY_ROWS = PROXY_BASE + PROXY_CTX;     // 16896
    static constexpr uint32_t PROXY_TILES = PROXY_ROWS / 32u;          // 528

    struct MtpProxyResultH {
        int32_t tok;
        float prob;
        float logit;
        int32_t row;
    };

    struct PackSlot {
        id<MTLBuffer> sec1 = nil, sec3 = nil;
        std::vector<id<MTLBuffer>> sec4_chunks;
        std::map<std::string, Tensor> tens;
        uint64_t e8p_off = 0;
        bool is_gguf = false;
        bool all_exp_repacked = false;
        bool all_trunk_fast = false;
    };
    PackSlot mtp;
    NemoChonkPackReader mtp_reader;
    uint8_t* mtp_map = nullptr;
    size_t mtp_len = 0;
    bool mtp_ok = false;
    id<MTLBuffer> sec2 = nil;                 // main pack section 2 (STRP tables + 32K MXFP4 draft head)
    uint64_t dh_slab_off = 0, dh_ids_off = 0;
    id<MTLBuffer> PAIR = nil, PAIRH = nil, U0 = nil, U1 = nil, HM = nil, HROWS = nil, HFINP = nil, DLG = nil, IDSM = nil, MBUF = nil, DTOKS = nil;
    // Fast Partial-MTP state: Hot-64 MXFP4 mask, bounded INT8 NoPE KV ring, 2-bit unshrunk proxy draft head
    uint32_t mtp_hot_experts = 64u, mtp_topk = 6u, mtp_router_mode = 0u, mtp_W = 16384u, mtp_mpos_lo = 0u;
    bool mtp_need_rot = false, mtp_use_proxy = true;
    float mtp_dcut = 0.0f;
    id<MTLBuffer> MTP_RES_MASK = nil;
    id<MTLBuffer> MTP_KC = nil, MTP_VC = nil, MTP_KS = nil, MTP_VS = nil;
    id<MTLBuffer> PROXY_DVOCAB = nil, PROXY_CODES = nil, PROXY_SCALES = nil;
    id<MTLBuffer> PROXY_XROT = nil, PROXY_XH = nil, PROXY_XSUM = nil;
    id<MTLBuffer> PROXY_TM = nil, PROXY_TZ = nil, PROXY_CVAL = nil, PROXY_CROW = nil, PROXY_OUT = nil;
    id<MTLBuffer> PROXY_CTX_ROWS = nil, PROXY_CTX_TOKS = nil;
    std::vector<uint8_t> proxy_in_sub;
    std::vector<int32_t> proxy_ctx_ids, proxy_pend_rows, proxy_pend_toks;
    uint32_t proxy_ctx_prompt_used = 0u, proxy_ctx_reply_cursor = 0u;
    bool save_h = false;      // prefill: keep the final-normed hidden rows of every token (for the drafter)
    bool spec_rows = false;   // verify: logits + argmax for every row, hidden rows copied to HROWS, GDP state history
    bool hist_on = false;

    void swap_pack() {
        std::swap(sec1, mtp.sec1);
        std::swap(sec3, mtp.sec3);
        std::swap(sec4_chunks, mtp.sec4_chunks);
        std::swap(tens, mtp.tens);
        std::swap(e8p_off, mtp.e8p_off);
        std::swap(is_gguf, mtp.is_gguf);
        std::swap(all_exp_repacked, mtp.all_exp_repacked);
        std::swap(all_trunk_fast, mtp.all_trunk_fast);
    }

    bool load_mtp(const std::string& path, std::string& err) {
        const double t0 = now_s();
        if (!mtp_reader.open(path, err, true)) return false;
        const auto& h = mtp_reader.header();
        const uint64_t ws = effective_ws_bytes();
        // Auto-drop DMTP-5 when adding drafter weights + history + scratch would exceed the Metal working set (#10564).
        {
            const uint64_t mtp_pack_bytes = uint64_t(h.sections[1].byte_length) + uint64_t(h.sections[4].byte_length);
            const uint64_t mtp_scratch_bytes = uint64_t(TMAX) * (6144ull * 2ull + 3072ull * 4ull) * 4ull +
                                               (size_t(8) * 32 * (196608 + 16896 * 3) * 4ull) + (32ull << 20);
            const uint64_t mtp_total = mtp_pack_bytes + mtp_scratch_bytes;
            if (ws > 0 && !getenv("NC_MTP_FORCE") && (tight_ws || est_base_bytes + mtp_total > (ws * 95ull) / 100ull)) {
                fprintf(stderr,
                        "[metal] working set %.2f GiB too tight for DMTP-5 (+%.2f GiB on top of %.2f GiB model); "
                        "auto-disabling DMTP-5 and running plain decode (NC_MTP_FORCE=1 overrides)\n",
                        double(ws) / double(1ull << 30), double(mtp_total) / double(1ull << 30), double(est_base_bytes) / double(1ull << 30));
                mtp_ok = false;
                return true;
            }
        }
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open drafter pack"; return false; }
        struct stat st {};
        fstat(fd, &st);
        mtp_len = size_t(st.st_size);
        const char* map_ro_env = getenv("NC_MAP_RO");
        const bool map_ro = map_ro_env && strcmp(map_ro_env, "1") == 0;
        void* p = mmap(nullptr, mtp_len, map_ro ? PROT_READ : (PROT_READ | PROT_WRITE),
                       map_ro ? MAP_SHARED : MAP_PRIVATE, fd, 0);
        fprintf(stderr, "[metal] weight-map dmtp5=%s bytes=%zu\n", map_ro ? "shared-ro" : "private-rw", mtp_len);
        ::close(fd);
        if (p == MAP_FAILED) { err = "mmap failed (drafter)"; return false; }
        mtp_map = (uint8_t*)p;
        auto wrap = [&](int sid, id<MTLBuffer> __strong& out) -> bool {
            const auto& s = h.sections[sid];
            if (s.byte_length == 0) return true;
            out = [dev newBufferWithBytesNoCopy:mtp_map + s.file_offset length:s.byte_length
                                        options:MTLResourceStorageModeShared deallocator:nil];
            if (!out) { err = "newBufferWithBytesNoCopy failed (drafter)"; return false; }
            if (resset) [resset addAllocation:out];
            return true;
        };
        if (!wrap(1, mtp.sec1)) return false;

        // Fast Partial-MTP configuration:
        // On unified-memory >= 36 GiB Macs, zero-copy mmap of all 512 MTP experts uses LESS RSS than copying 64 experts
        // and yields +65% higher draft acceptance; smaller Macs default to Hot-64 MXFP4-only + top-6 resident-masked routing.
        mtp_hot_experts = getenv("NC_MTP_HOT_EXPERTS") ? uint32_t(atoi(getenv("NC_MTP_HOT_EXPERTS")))
                                                       : ((ws >= (36ull << 30)) ? 512u : 64u);
        if (mtp_hot_experts == 0u || mtp_hot_experts >= 512u) mtp_hot_experts = 512u;
        mtp_router_mode = getenv("NC_MTP_ROUTER_MODE") ? uint32_t(atoi(getenv("NC_MTP_ROUTER_MODE"))) : 0u;
        mtp_topk = getenv("NC_MTP_TOPK") ? uint32_t(std::max(1, std::min(10, atoi(getenv("NC_MTP_TOPK")))))
                                         : (mtp_router_mode == 1u || mtp_hot_experts >= 512u ? 10u : 6u);
        mtp_use_proxy = (getenv("NC_MTP_NO_PROXY") == nullptr);
        if (const char* dc = getenv("NC_MTP_DCUT")) mtp_dcut = float(atof(dc));
        {
            uint32_t w_req = getenv("NC_MTP_WINDOW") ? uint32_t(atoi(getenv("NC_MTP_WINDOW")))
                                                     : ((ws >= (36ull << 30)) ? 16384u : 8192u);
            w_req = std::max(1024u, std::min(32768u, w_req));
            uint32_t wp2 = 1024u;
            while ((wp2 << 1) <= w_req) wp2 <<= 1;
            mtp_W = wp2;
        }

        // Zero-copy mmap of MTP Section 4 (chunked); for Hot-64 mode, mask router to Hot-64 MXFP4 experts so cold experts never page-fault
        const auto& mexps = mtp_reader.experts();
        if (mexps.size() != 512u) { err = "drafter pack expected 512 experts"; return false; }
        if (!build_chunked_sec4(mtp_map, h, mexps, mtp.sec3, mtp.sec4_chunks, "mtp", err)) return false;
        MTP_RES_MASK = nb(512);
        uint8_t* rmask = (uint8_t*)[MTP_RES_MASK contents];
        mtp_need_rot = false;
        size_t mtp_exp_bytes = 0;
        uint32_t n_loaded_exp = 0;
        if (mtp_hot_experts < 512u) {
            std::vector<uint32_t> keep;
            keep.reserve(mtp_hot_experts);
            for (uint32_t i = 0; i < 512u && keep.size() < mtp_hot_experts; ++i) {
                if (mexps[i].w1_code_id == CODEC_MXFP4 && mexps[i].w2_code_id == CODEC_MXFP4) keep.push_back(i);
            }
            if (keep.empty()) {
                for (uint32_t i = 0; i < 512u && keep.size() < mtp_hot_experts; ++i) keep.push_back(i);
            }
            for (uint32_t ei : keep) {
                rmask[ei] = 1u;
                mtp_exp_bytes += size_t(mexps[ei].body_bytes);
                if (mexps[ei].w1_code_id != CODEC_MXFP4 && (mexps[ei].flags & 1u)) mtp_need_rot = true;
            }
            n_loaded_exp = uint32_t(keep.size());
        } else {
            memset(rmask, 1, 512);
            mtp_need_rot = true;
            n_loaded_exp = 512u;
            mtp_exp_bytes = size_t(h.sections[4].byte_length);
        }

        for (const auto& t : mtp_reader.trunk_tensors()) {
            Tensor x;
            x.off = t.offset; x.rows = t.rows; x.cols = t.cols; x.code = kernel_code(t.code_id);
            x.fwht = t.fwht128; x.ok = true;
            mtp.tens[t.name] = x;
        }
        if (!mtp.tens.count("sq.e8p_tables") || !mtp.tens.count("mtp_linear.weight")) { err = "drafter pack lacks tensors"; return false; }
        mtp.e8p_off = mtp.tens["sq.e8p_tables"].off;
        if (is_gguf) {
            // Populate E8P table at E8F[0..2047] from DMTP5.strata (while preserving DeviceIqTables at E8F[2048..])
            memcpy([E8F contents], (const uint8_t*)[mtp.sec1 contents] + mtp.e8p_off, 2048);
        }
        const size_t T = TMAX;
        PAIR = nb(T * 6144 * 4); PAIRH = nb(T * 6144 * 4); U0 = nb(T * 3072 * 4); U1 = nb(T * 3072 * 4); HM = nb(T * 3072 * 4);
        HROWS = nb(16 * 3072 * 4); HFINP = nb(T * 3072 * 4); DLG = nb(32768 * 4); IDSM = nb(T * 4); MBUF = nb(16); DTOKS = nb(16 * 4);
        RHIST = nb(size_t(8) * 32 * 196608 * 4);
        CHIST = nb(size_t(8) * 32 * 16896 * 3 * 4);
        // Bounded symmetric-INT8 NoPE KV ring (~8.1 MiB @ 16K, replaces ~160 MiB @ 128K full FP16+indexer cache)
        MTP_KC = nb(size_t(mtp_W) * 256u);
        MTP_VC = nb(size_t(mtp_W) * 256u);
        MTP_KS = nb(size_t(mtp_W) * 4u);
        MTP_VS = nb(size_t(mtp_W) * 4u);

        // Cleanroom 2-bit unshrunk least-squares proxy draft head (16,384 base + 512 dynamic context = 16,896 rows)
        const bool have_ids32k = (sec2 != nil && dh_ids_off != 0) || is_gguf;
        if (mtp_use_proxy && have_ids32k) {
            std::vector<int32_t> gguf_ids32k;
            const int32_t* ids32k = nullptr;
            if (sec2 != nil && dh_ids_off != 0) {
                ids32k = (const int32_t*)((const uint8_t*)[sec2 contents] + dh_ids_off);
            } else {
                // Tekken v15 vocabulary ids are frequency-ordered (0..999 control, 1000+ BPE by rank):
                // 0..32767 provides the exact top-32K base draft vocabulary for GGUF models.
                gguf_ids32k.resize(32768);
                for (int32_t i = 0; i < 32768; ++i) gguf_ids32k[size_t(i)] = i;
                ids32k = gguf_ids32k.data();
            }
            proxy_in_sub.assign(262144u, 0u);
            proxy_ctx_ids.assign(PROXY_CTX, -1);
            std::vector<int32_t> base_toks;
            base_toks.reserve(PROXY_BASE);
            for (uint32_t i = 0; i < 32768u && base_toks.size() < PROXY_BASE; ++i) {
                const int32_t id = ids32k[i];
                if (id >= 0 && id < 5096 && !proxy_in_sub[size_t(id)]) {
                    proxy_in_sub[size_t(id)] = 1u;
                    base_toks.push_back(id);
                }
            }
            for (uint32_t i = 0; i < 32768u && base_toks.size() < PROXY_BASE; ++i) {
                const int32_t id = ids32k[i];
                if (id >= 0 && id < 262144 && !proxy_in_sub[size_t(id)]) {
                    proxy_in_sub[size_t(id)] = 1u;
                    base_toks.push_back(id);
                }
            }
            while (base_toks.size() < PROXY_BASE) base_toks.push_back(-1);

            PROXY_DVOCAB = nb(size_t(PROXY_ROWS) * 4u);
            PROXY_CODES = nb(size_t(PROXY_TILES) * 48u * 32u * 16u);
            PROXY_SCALES = nb(size_t(PROXY_TILES) * 48u * 32u * 4u);
            PROXY_XROT = nb(3072u * 4u);
            PROXY_XH = nb(3072u * 2u);
            PROXY_XSUM = nb(96u * 4u);
            PROXY_TM = nb(size_t(PROXY_TILES) * 4u);
            PROXY_TZ = nb(size_t(PROXY_TILES) * 4u);
            PROXY_CVAL = nb(size_t(PROXY_TILES) * 4u * 4u);
            PROXY_CROW = nb(size_t(PROXY_TILES) * 4u * 4u);
            PROXY_OUT = nb(sizeof(MtpProxyResultH));
            PROXY_CTX_ROWS = nb(size_t(PROXY_CTX) * 4u);
            PROXY_CTX_TOKS = nb(size_t(PROXY_CTX) * 4u);

            int32_t* dv = (int32_t*)[PROXY_DVOCAB contents];
            for (uint32_t i = PROXY_BASE; i < PROXY_ROWS; ++i) dv[i] = -1;
            id<MTLBuffer> base_buf = nb(size_t(PROXY_BASE) * 4u);
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
            p1_init_staging=p1_identity(base_buf);
#endif
            memcpy([base_buf contents], base_toks.data(), size_t(PROXY_BASE) * 4u);
            if (resset) { [resset commit]; [resset requestResidency]; }

            const Tensor& lm = T_("output.weight");
            struct PackP { uint32_t lm_rows, lm_code, has_rows, pad; };
            PackP pp{lm.rows, lm.code, 0u, 0u};
            run_cb([&]() {
                PSO_SET("nc_mtp_proxy_pack_rows");
                [E setBuffer:sec1 offset:lm.off atIndex:0];
                [E setBuffer:E8F offset:0 atIndex:1];
                [E setBuffer:base_buf offset:0 atIndex:2];
                [E setBuffer:base_buf offset:0 atIndex:3];
                [E setBuffer:PROXY_DVOCAB offset:0 atIndex:4];
                [E setBuffer:PROXY_CODES offset:0 atIndex:5];
                [E setBuffer:PROXY_SCALES offset:0 atIndex:6];
                [E setBytes:&pp length:sizeof(pp) atIndex:7];
                [E dispatchThreadgroups:MTLSizeMake(PROXY_BASE, 1, 1) threadsPerThreadgroup:MTLSizeMake(96, 1, 1)];
            });
            fprintf(stderr, "[metal] Fast Partial-MTP loaded: %u/512 experts (%.1f MiB, top_k=%u, rmode=%u), 2b proxy 16K+512 (16.2 MiB, lm_code=%u), INT8 KV ring W=%u (%.1f MiB), dcut=%.2f in %.2fs\n",
                    n_loaded_exp, double(mtp_exp_bytes) / 1048576.0, mtp_topk, mtp_router_mode, lm.code,
                    mtp_W, double(size_t(mtp_W) * (512u + 8u)) / 1048576.0, mtp_dcut, now_s() - t0);
        } else {
            if (resset) { [resset commit]; [resset requestResidency]; }
            fprintf(stderr, "[metal] Fast Partial-MTP loaded (legacy 32K head): %u/512 experts (%.1f MiB, top_k=%u), INT8 KV ring W=%u (%.1f MiB) in %.2fs\n",
                    n_loaded_exp, double(mtp_exp_bytes) / 1048576.0, mtp_topk,
                    mtp_W, double(size_t(mtp_W) * (512u + 8u)) / 1048576.0, now_s() - t0);
        }
        mtp_ok = (mtp_use_proxy && have_ids32k) || (!mtp_use_proxy && sec2 != nil && dh_ids_off != 0 && dh_slab_off != 0);
        return mtp_ok;
    }

    void mtp_reset_ring(uint32_t pos_lo = 0u) { mtp_mpos_lo = pos_lo; }

    void mtp_begin_request(const int* prompt, uint32_t n) {
        if (!mtp_ok || !mtp_use_proxy) return;
        for (uint32_t i = 0; i < PROXY_CTX; ++i) {
            if (proxy_ctx_ids[i] >= 0) {
                proxy_in_sub[size_t(proxy_ctx_ids[i])] = 0u;
                proxy_ctx_ids[i] = -1;
            }
        }
        proxy_ctx_prompt_used = 0u;
        proxy_ctx_reply_cursor = 0u;
        proxy_pend_rows.clear();
        proxy_pend_toks.clear();
        int32_t* dv = (int32_t*)[PROXY_DVOCAB contents];
        for (uint32_t i = PROXY_BASE; i < PROXY_ROWS; ++i) dv[i] = -1;
        for (int i = int(n) - 1; i >= 0 && proxy_ctx_prompt_used < PROXY_PROMPT; --i) {
            const int tok = prompt[i];
            if (tok < 0 || tok >= 262144 || proxy_in_sub[size_t(tok)] != 0u) continue;
            const uint32_t slot = proxy_ctx_prompt_used++;
            proxy_in_sub[size_t(tok)] = 2u;
            proxy_ctx_ids[slot] = tok;
            proxy_pend_rows.push_back(int32_t(PROXY_BASE + slot));
            proxy_pend_toks.push_back(tok);
        }
        if (!proxy_pend_rows.empty()) run_cb([&]() { encode_mtp_flush_ctx(); });
    }

    void mtp_note_tokens(const int* toks, uint32_t n) {
        if (!mtp_ok || !mtp_use_proxy) return;
        for (uint32_t i = 0; i < n; ++i) {
            const int tok = toks[i];
            if (tok < 0 || tok >= 262144 || proxy_in_sub[size_t(tok)] != 0u) continue;
            const uint32_t slot = PROXY_PROMPT + (proxy_ctx_reply_cursor++ & (PROXY_REPLY - 1u));
            if (proxy_ctx_ids[slot] >= 0) proxy_in_sub[size_t(proxy_ctx_ids[slot])] = 0u;
            proxy_in_sub[size_t(tok)] = 2u;
            proxy_ctx_ids[slot] = tok;
            proxy_pend_rows.push_back(int32_t(PROXY_BASE + slot));
            proxy_pend_toks.push_back(tok);
        }
    }

    void encode_mtp_flush_ctx() {
        if (!mtp_ok || !mtp_use_proxy || proxy_pend_rows.empty()) return;
        const uint32_t n = uint32_t(std::min<size_t>(proxy_pend_rows.size(), size_t(PROXY_CTX)));
        memcpy([PROXY_CTX_ROWS contents], proxy_pend_rows.data(), size_t(n) * 4u);
        memcpy([PROXY_CTX_TOKS contents], proxy_pend_toks.data(), size_t(n) * 4u);
        const Tensor& lm = T_("output.weight");
        struct PackP { uint32_t lm_rows, lm_code, has_rows, pad; };
        PackP pp{lm.rows, lm.code, 1u, 0u};
        PSO_SET("nc_mtp_proxy_pack_rows");
        [E setBuffer:sec1 offset:lm.off atIndex:0];
        [E setBuffer:E8F offset:0 atIndex:1];
        [E setBuffer:PROXY_CTX_ROWS offset:0 atIndex:2];
        [E setBuffer:PROXY_CTX_TOKS offset:0 atIndex:3];
        [E setBuffer:PROXY_DVOCAB offset:0 atIndex:4];
        [E setBuffer:PROXY_CODES offset:0 atIndex:5];
        [E setBuffer:PROXY_SCALES offset:0 atIndex:6];
        [E setBytes:&pp length:sizeof(pp) atIndex:7];
        [E dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(96, 1, 1)];
        proxy_pend_rows.clear();
        proxy_pend_toks.clear();
    }

    void copy_rows(id<MTLBuffer> src, size_t soff, id<MTLBuffer> dst, size_t doff, uint32_t n4) {
        PSO_SET("nc_copy_rows");
        [E setBuffer:src offset:soff atIndex:0];
        [E setBuffer:dst offset:doff atIndex:1];
        set_u32(n4, 2);
        [E dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void rms_rot(id<MTLBuffer> in, const std::string& nw, id<MTLBuffer> out, id<MTLBuffer> outh, uint32_t T) {
        PSO_SET("nc_rms_rot");
        [E setBuffer:in offset:0 atIndex:0];
        [E setBuffer:sec1 offset:T_(nw).off atIndex:1];
        [E setBuffer:out offset:0 atIndex:2];
        [E setBuffer:outh offset:0 atIndex:3];
        float eps = 1e-5f;
        [E setBytes:&eps length:4 atIndex:4];
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void add2(id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> o, uint32_t n) {
        PSO_SET("nc_add2");
        [E setBuffer:a offset:0 atIndex:0];
        [E setBuffer:b offset:0 atIndex:1];
        [E setBuffer:o offset:0 atIndex:2];
        [E dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Fast Partial-MTP layer on T pairs (embed(IDSM[i]), hidden row i of hbuf) at ring positions pos0 .. -> HM [T,3072]
    // Uses indexer-free symmetric-INT8 NoPE MQA ring (W_mtp) + Hot-64 MXFP4 top-K ShortcutMoE.
    void encode_mtp(uint32_t T, uint32_t pos0, id<MTLBuffer> hbuf, size_t hoff, bool commit_ring = true) {
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
        require_prefill_rows(T,pos0,"mtp");
        if(prefill_active_rows&&(!hbuf||hoff>[hbuf length]||
            uint64_t(T)*3072*4>[hbuf length]-hoff))exit(5);
#endif
        {
            const Tensor& te = T_("tok_embeddings.weight");
            PSO_SET("nc_embed");
            [E setBuffer:sec1 offset:te.off atIndex:0];
            [E setBuffer:IDSM offset:0 atIndex:1];
            [E setBuffer:Sb offset:0 atIndex:2];
            [E setBuffer:E8F offset:0 atIndex:3];
            set_u32(te.code, 4);
            set_u32(te.fwht ? 1 : 0, 5);
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
        }
        swap_pack();
        const std::string mp = "mtp_layers.0.";
        const std::string ap = mp + "attention.";
        float eps = 1e-5f;
        PSO_SET("nc_mtp_pair");
        [E setBuffer:Sb offset:0 atIndex:0];
        [E setBuffer:hbuf offset:hoff atIndex:1];
        [E setBuffer:sec1 offset:T_("mtp_norm_e.weight").off atIndex:2];
        [E setBuffer:sec1 offset:T_("mtp_norm_h.weight").off atIndex:3];
        [E setBuffer:PAIR offset:0 atIndex:4];
        [E setBuffer:PAIRH offset:0 atIndex:5];
        [E setBytes:&eps length:4 atIndex:6];
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        gemv_t(T_("mtp_linear.weight"), PAIR, PAIRH, 6144, U0, 3072, T, false);
        rms_rot(U0, mp + "attention_norm.weight", X, XH, T);

        // Indexer-free bounded INT8 NoPE MQA ring attention
        const Tensor &wq = T_(ap + "wq.weight"), &wk = T_(ap + "wk.weight"), &wv = T_(ap + "wv.weight");
        id<MTLBuffer> q_buf = QB, k_buf = KB, v_buf = VB;
        size_t k_off = 0, v_off = 0;
        if (T <= fuse_max_t) {
            const uint32_t oq = 0, ok = T * 4096u, ov = ok + T * 256u;
            multi_gemv({{&wq, wq.fwht ? 1 : 0, oq, 4096}, {&wk, wk.fwht ? 1 : 0, ok, 256}, {&wv, wv.fwht ? 1 : 0, ov, 256}},
                       X, 0, 3072, XH, 3072, QKV, 0, T);
            q_buf = QKV; k_buf = QKV; v_buf = QKV;
            k_off = size_t(ok) * 4u; v_off = size_t(ov) * 4u;
        } else {
            gemv_t(wq, X, XH, 3072, QB, 4096, T, false);
            gemv_t(wk, X, XH, 3072, KB, 256, T, false);
            gemv_t(wv, X, XH, 3072, VB, 256, T, false);
        }
        const uint32_t eff_lo = std::max(mtp_mpos_lo, (pos0 + T > mtp_W) ? (pos0 + T - mtp_W) : 0u);
        const uint32_t kv_len = std::max<uint32_t>(1u, std::min<uint32_t>(mtp_W, (pos0 + T) - eff_lo));
        const uint32_t nsplit = (T <= 4u) ? ((kv_len <= 128u) ? 1u : std::min<uint32_t>(32u, (kv_len + 63u) / 64u)) : 1u;
        struct MtpRingPH { uint32_t pos0, pos_lo, W_mtp, nsplit; };
        MtpRingPH rp{pos0, eff_lo, mtp_W, nsplit};
        PSO_SET("nc_mtp_kv_ring_append_i8");
        [E setBuffer:k_buf offset:k_off atIndex:0];
        [E setBuffer:v_buf offset:v_off atIndex:1];
        [E setBuffer:MTP_KC offset:0 atIndex:2];
        [E setBuffer:MTP_VC offset:0 atIndex:3];
        [E setBuffer:MTP_KS offset:0 atIndex:4];
        [E setBuffer:MTP_VS offset:0 atIndex:5];
        [E setBytes:&rp length:sizeof(rp) atIndex:6];
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        PSO_SET("nc_mtp_mqa_ring_part_i8");
        [E setBuffer:q_buf offset:0 atIndex:0];
        [E setBuffer:MTP_KC offset:0 atIndex:1];
        [E setBuffer:MTP_VC offset:0 atIndex:2];
        [E setBuffer:MTP_KS offset:0 atIndex:3];
        [E setBuffer:MTP_VS offset:0 atIndex:4];
        [E setBuffer:PACC offset:0 atIndex:5];
        [E setBuffer:PML offset:0 atIndex:6];
        [E setBuffer:ATT offset:0 atIndex:7];
        [E setBuffer:ATTH offset:0 atIndex:8];
        [E setBytes:&rp length:sizeof(rp) atIndex:9];
        [E dispatchThreadgroups:MTLSizeMake(T, nsplit, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        if (nsplit > 1u) {
            PSO_SET("nc_dsa_attn_merge");
            [E setBuffer:PACC offset:0 atIndex:0];
            [E setBuffer:PML offset:0 atIndex:1];
            [E setBuffer:ATT offset:0 atIndex:2];
            [E setBuffer:ATTH offset:0 atIndex:3];
            set_u32(nsplit, 4);
            set_u32(1u, 5);
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        }
        if (commit_ring) mtp_mpos_lo = eff_lo;
        gemv_t(T_(ap + "wo.weight"), ATT, ATTH, 4096, UPD, 3072, T, false);
        add2(U0, UPD, U1, T * 3072);

        // Hot-64 MXFP4 + top-K ShortcutMoE
        rms_rot(U0, mp + "shortcut_moe_pre_norm.weight", XS, XSH, T);
        rms_rot(U1, mp + "ffn_norm.weight", X, XH, T);
        const Tensor &gate = T_(mp + "gate.weight"), &down = T_(mp + "routed_expert_down_proj.weight");
        const Tensor &sw1 = T_(mp + "shared_experts.w1.weight"), &sw2 = T_(mp + "shared_experts.w2.weight");
        const Tensor &up = T_(mp + "routed_expert_up_proj.weight");
        struct MtpRoutePH { uint32_t K, mode, has_mask; float rscale; };
        MtpRoutePH rtp{mtp_topk, mtp_router_mode, (mtp_hot_experts < 512u) ? 1u : 0u, 3.16f};
        if (T <= 4u) {
            multi_gemv({{&gate, gate.fwht ? 1 : 0, 0, 512}, {&down, down.fwht ? 1 : 0, T * 512u, 768}}, XS, 0, 3072, XSH, 3072, MOEF, 0, T);
            PSO_SET("nc_mtp_route");
            [E setBuffer:MOEF offset:0 atIndex:0];
            [E setBuffer:sec1 offset:T_(mp + "router_biases").off atIndex:1];
            [E setBuffer:MTP_RES_MASK offset:0 atIndex:2];
            [E setBuffer:IDX offset:0 atIndex:3];
            [E setBuffer:WGT offset:0 atIndex:4];
            [E setBytes:&rtp length:sizeof(rtp) atIndex:5];
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            const size_t zin_off = size_t(T) * 512u * 4u;
            if (mtp_need_rot) {
                PSO_SET("nc_fwht128");
                [E setBuffer:MOEF offset:zin_off atIndex:0];
                [E setBuffer:ZINH offset:0 atIndex:1];
                set_u32(768u, 2);
                set_u32(0u, 3);
                [E dispatchThreads:MTLSizeMake(size_t(T) * (768u / 128u) * 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            const size_t shoff = size_t(T) * mtp_topk * 4096u * 4u;
            struct MtpFusedPH { uint32_t stage, nrouted, T, K_exp, sh_rows, sh_K, sh_code, pad; };
            for (uint32_t st = 1u; st <= 2u; ++st) {
                const Tensor& sw = (st == 1u) ? sw1 : sw2;
                const uint32_t nrouted = T * mtp_topk * ((st == 1u) ? 4096u : 768u) / 8u;
                MtpFusedPH fp{st, nrouted, T, mtp_topk, sw.rows, sw.cols, sw.code, 0u};
                PSO_SET("nc_mtp_moe_fused");
                [E setBuffer:sec3 offset:0 atIndex:1];
                [E setBuffer:IDX offset:0 atIndex:2];
                [E setBuffer:(st == 1u ? MOEF : AQ) offset:(st == 1u ? zin_off : 0) atIndex:3];
                [E setBuffer:(st == 1u ? ZINH : AHQ) offset:0 atIndex:4];
                [E setBuffer:(st == 1u ? HQ : YQ) offset:0 atIndex:5];
                [E setBytes:&fp length:sizeof(fp) atIndex:6];
                [E setBuffer:E8F offset:0 atIndex:7];
                [E setBuffer:sec1 offset:sw.off atIndex:8];
                if (st == 1u) [E setBuffer:(sw.fwht ? XH : X) offset:0 atIndex:9];
                else [E setBuffer:AHQ offset:shoff atIndex:9];
                [E setBuffer:(st == 1u ? HQ : UPD2) offset:(st == 1u ? shoff : 0) atIndex:10];
                [E dispatchThreadgroups:MTLSizeMake(nrouted + (sw.rows + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (st == 1u) {
                    PSO_SET("nc_expert_act");
                    [E setBuffer:HQ offset:0 atIndex:0];
                    [E setBuffer:AQ offset:0 atIndex:1];
                    [E setBuffer:AHQ offset:0 atIndex:2];
                    [E dispatchThreads:MTLSizeMake(size_t(T) * (mtp_topk + 1u) * 32u * 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            struct MtpUpPH { uint32_t K_exp, up_code, up_fwht; float eps; };
            MtpUpPH upp{mtp_topk, up.code, up.fwht ? 1u : 0u, eps};
            PSO_SET("nc_mtp_up_combine_res");
            [E setBuffer:YQ offset:0 atIndex:0];
            [E setBuffer:WGT offset:0 atIndex:1];
            [E setBuffer:sec1 offset:up.off atIndex:2];
            [E setBuffer:U1 offset:0 atIndex:3];
            [E setBuffer:UPD2 offset:0 atIndex:4];
            [E setBuffer:U1 offset:0 atIndex:5];
            [E setBytes:&upp length:sizeof(upp) atIndex:6];
            [E setBuffer:E8F offset:0 atIndex:7];
            [E dispatchThreadgroups:MTLSizeMake(384, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            // Batched tail prefill (T > 4)
            gemv(gate, XS, 0, 3072, RL, 0, 512, T, false, true);
            PSO_SET("nc_mtp_route");
            [E setBuffer:RL offset:0 atIndex:0];
            [E setBuffer:sec1 offset:T_(mp + "router_biases").off atIndex:1];
            [E setBuffer:MTP_RES_MASK offset:0 atIndex:2];
            [E setBuffer:IDX offset:0 atIndex:3];
            [E setBuffer:WGT offset:0 atIndex:4];
            [E setBytes:&rtp length:sizeof(rtp) atIndex:5];
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (down.fwht) fwht(XS, XSH, 3072, T, false);
            gemv_t(down, XS, XSH, 3072, ZIN, 768, T, false);
            if (mtp_need_rot) fwht(ZIN, ZINH, 768, T, false);
            const uint32_t n = T * mtp_topk;
            const uint32_t ts = 32u;
            PSO_SET("nc_moe_clear");
            [E setBuffer:MCNT offset:0 atIndex:0];
            [E setBuffer:MCUR offset:0 atIndex:1];
            [E dispatchThreads:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            PSO_SET("nc_moe_count");
            [E setBuffer:IDX offset:0 atIndex:0];
            [E setBuffer:MCNT offset:0 atIndex:1];
            set_u32(n, 2);
            [E dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            PSO_SET("nc_moe_scan");
            [E setBuffer:MCNT offset:0 atIndex:0];
            [E setBuffer:MOFF offset:0 atIndex:1];
            [E setBuffer:MTILES offset:0 atIndex:2];
            [E setBuffer:MMETA offset:0 atIndex:3];
            set_u32(ts, 4);
            [E dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            PSO_SET("nc_moe_scatter");
            [E setBuffer:IDX offset:0 atIndex:0];
            [E setBuffer:MOFF offset:0 atIndex:1];
            [E setBuffer:MCUR offset:0 atIndex:2];
            [E setBuffer:MORD offset:0 atIndex:3];
            set_u32(n, 4);
            [E dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            const uint32_t maxtiles = std::min<uint32_t>(512u, n) + (n + ts - 1u) / ts;
            {
                PSO_SET("nc_mtp_expert_gemm_mpp_32");
                [E setBuffer:sec3 offset:0 atIndex:1];
                [E setBuffer:MTILES offset:0 atIndex:2];
                [E setBuffer:MMETA offset:0 atIndex:3];
                [E setBuffer:MORD offset:0 atIndex:4];
                [E setBuffer:ZIN offset:0 atIndex:5];
                [E setBuffer:ZINH offset:0 atIndex:6];
                [E setBuffer:HQ offset:0 atIndex:7];
                ExpertP p1{1u, 0u, n, mtp_topk};
                [E setBytes:&p1 length:sizeof(p1) atIndex:8];
                [E setBuffer:E8F offset:0 atIndex:9];
                [E dispatchThreadgroups:MTLSizeMake((4096u + rb_mpp - 1u) / rb_mpp, maxtiles, 1) threadsPerThreadgroup:MTLSizeMake(rb_mpp * 2u, 1, 1)];
            }
            PSO_SET("nc_expert_act");
            [E setBuffer:HQ offset:0 atIndex:0];
            [E setBuffer:AQ offset:0 atIndex:1];
            [E setBuffer:AHQ offset:0 atIndex:2];
            [E dispatchThreads:MTLSizeMake(size_t(n) * 32u * 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            {
                PSO_SET("nc_mtp_expert_gemm_mpp_32");
                [E setBuffer:sec3 offset:0 atIndex:1];
                [E setBuffer:MTILES offset:0 atIndex:2];
                [E setBuffer:MMETA offset:0 atIndex:3];
                [E setBuffer:MORD offset:0 atIndex:4];
                [E setBuffer:AQ offset:0 atIndex:5];
                [E setBuffer:AHQ offset:0 atIndex:6];
                [E setBuffer:YQ offset:0 atIndex:7];
                ExpertP p2{2u, 0u, n, 1u};
                [E setBytes:&p2 length:sizeof(p2) atIndex:8];
                [E setBuffer:E8F offset:0 atIndex:9];
                [E dispatchThreadgroups:MTLSizeMake((768u + rb_mpp - 1u) / rb_mpp, maxtiles, 1) threadsPerThreadgroup:MTLSizeMake(rb_mpp * 2u, 1, 1)];
            }
            PSO_SET("nc_mtp_combine");
            [E setBuffer:YQ offset:0 atIndex:0];
            [E setBuffer:WGT offset:0 atIndex:1];
            [E setBuffer:ZN offset:0 atIndex:2];
            set_u32(mtp_topk, 3);
            [E setBytes:&eps length:4 atIndex:4];
            [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(768, 1, 1)];
            if (up.fwht) fwht(ZN, ZNH, 768, T, false);
            gemv_t(up, ZN, ZNH, 768, UPD, 3072, T, false);
            gemv_t(sw1, X, XH, 3072, SH, 4096, T, false);
            fwht(SH, SHH, 4096, T, true);
            gemv_t(sw2, SHH, SHH, 4096, UPD, 3072, T, true);
            add2(U1, UPD, U1, T * 3072);
        }

        PSO_SET("nc_rmsnorm");
        [E setBuffer:U1 offset:0 atIndex:0];
        [E setBuffer:sec1 offset:T_("mtp_norm.weight").off atIndex:1];
        [E setBuffer:HM offset:0 atIndex:2];
        set_u32(3072, 3);
        [E setBytes:&eps length:4 atIndex:4];
        [E dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        swap_pack();
    }

    // Draft head on one hidden row -> writes drafted token id to ids_a[slot_a], ids_b[slot_b] and PROXY_OUT (prob)
    void encode_draft_head(id<MTLBuffer> hbuf, size_t hoff, id<MTLBuffer> ids_a, uint32_t slot_a, id<MTLBuffer> ids_b, uint32_t slot_b) {
        if (mtp_use_proxy && PROXY_CODES != nil) {
            const Tensor& lm = T_("output.weight");
            PSO_SET("nc_mtp_proxy_prep_x");
            [E setBuffer:hbuf offset:hoff atIndex:0];
            [E setBuffer:PROXY_XROT offset:0 atIndex:1];
            [E setBuffer:PROXY_XH offset:0 atIndex:2];
            [E setBuffer:PROXY_XSUM offset:0 atIndex:3];
            set_u32(lm.fwht ? 1u : 0u, 4);
            [E dispatchThreadgroups:MTLSizeMake(24, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            PSO_SET("nc_mtp_proxy_score");
            [E setBuffer:PROXY_XH offset:0 atIndex:0];
            [E setBuffer:PROXY_XSUM offset:0 atIndex:1];
            [E setBuffer:PROXY_DVOCAB offset:0 atIndex:2];
            [E setBuffer:PROXY_CODES offset:0 atIndex:3];
            [E setBuffer:PROXY_SCALES offset:0 atIndex:4];
            [E setBuffer:PROXY_TM offset:0 atIndex:5];
            [E setBuffer:PROXY_TZ offset:0 atIndex:6];
            [E setBuffer:PROXY_CVAL offset:0 atIndex:7];
            [E setBuffer:PROXY_CROW offset:0 atIndex:8];
            [E dispatchThreadgroups:MTLSizeMake(PROXY_TILES, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            struct RescoreP { uint32_t n_tiles, lm_rows, lm_code, slot_a, slot_b, write_ids; };
            RescoreP rp{PROXY_TILES, lm.rows, lm.code, slot_a, slot_b, 1u};
            PSO_SET("nc_mtp_proxy_rescore");
            [E setBuffer:PROXY_XROT offset:0 atIndex:0];
            [E setBuffer:sec1 offset:lm.off atIndex:1];
            [E setBuffer:E8F offset:0 atIndex:2];
            [E setBuffer:PROXY_DVOCAB offset:0 atIndex:3];
            [E setBuffer:PROXY_TM offset:0 atIndex:4];
            [E setBuffer:PROXY_TZ offset:0 atIndex:5];
            [E setBuffer:PROXY_CVAL offset:0 atIndex:6];
            [E setBuffer:PROXY_CROW offset:0 atIndex:7];
            [E setBuffer:PROXY_OUT offset:0 atIndex:8];
            [E setBuffer:ids_a offset:0 atIndex:9];
            [E setBuffer:ids_b offset:0 atIndex:10];
            [E setBytes:&rp length:sizeof(rp) atIndex:11];
            [E dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            return;
        }
        PSO_SET("nc_gemv_1");
        [E setBuffer:sec2 offset:dh_slab_off atIndex:0];
        [E setBuffer:hbuf offset:hoff atIndex:1];
        [E setBuffer:DLG offset:0 atIndex:2];
        GemvP gp{32768, 3072, 3072, 32768, 1, 0, 9, 0};
        [E setBytes:&gp length:sizeof(gp) atIndex:3];
        [E setBuffer:E8F offset:0 atIndex:4];
        [E dispatchThreadgroups:MTLSizeMake(32768 / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        PSO_SET("nc_argmax1");
        [E setBuffer:DLG offset:0 atIndex:0];
        [E setBuffer:PV offset:0 atIndex:1];
        [E setBuffer:PI offset:0 atIndex:2];
        set_u32(32768, 3);
        [E dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        PSO_SET("nc_argmax2");
        [E setBuffer:PV offset:0 atIndex:0];
        [E setBuffer:PI offset:0 atIndex:1];
        [E setBuffer:DTOKS offset:0 atIndex:2];
        set_u32(32, 3);
        [E dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        for (int w = 0; w < 2; ++w) {
            PSO_SET("nc_map_token");
            [E setBuffer:DTOKS offset:0 atIndex:0];
            [E setBuffer:sec2 offset:dh_ids_off atIndex:1];
            [E setBuffer:(w == 0 ? ids_a : ids_b) offset:0 atIndex:2];
            set_u32(w == 0 ? slot_a : slot_b, 3);
            [E dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
    }

    void encode_restore_state() {
        PSO_SET("nc_restore_state");
        [E setBuffer:RHIST offset:0 atIndex:0];
        [E setBuffer:RECALL offset:0 atIndex:1];
        [E setBuffer:CHIST offset:0 atIndex:2];
        [E setBuffer:CONVALL offset:0 atIndex:3];
        [E setBuffer:MBUF offset:0 atIndex:4];
        const size_t n4 = size_t(32) * (196608 / 4) + size_t(32) * (16896 * 3 / 4);
        [E dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_verify_batch(uint32_t k_actual, uint32_t pos) {
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
        if(prefill_active_rows&&(k_actual<1||k_actual>3))exit(5);
        require_prefill_rows(k_actual+1u,pos,"verify");
#endif
        spec_rows = true;
        hist_on = true;
        encode_forward_fast(k_actual + 1u, pos, 0, k_actual + 1u, false);
        spec_rows = false;
        hist_on = false;
    }

    void encode_verify_prefix(uint32_t k_actual,uint32_t pos) {
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
        if(prefill_active_rows&&(k_actual<1||k_actual>3))exit(5);
        require_prefill_rows(k_actual+1u,pos,"verify-prefix");
#endif
        spec_rows=true;hist_on=true;
        encode_forward_fast(k_actual+1u,pos,0,0,false);
        spec_rows=false;hist_on=false;
    }
    id<MTLCommandBuffer> submit_cohort_verify_epilog(uint32_t nlog) {
        @autoreleasepool {
            chain_ids=false;cur_cb=[q commandBuffer];if(!cur_cb)return nil;
            E=new_encoder();if(!E)return nil;
            encode_verify_epilog(nlog);
            [E endEncoding];E=nil;id<MTLCommandBuffer> cb=cur_cb;[cb commit];return cb;
        }
    }
    // One speculative round (returns actual draft depth k_actual in 1..max_k).
    // Uses D-Cut calibrated confidence gating when max_k >= 2 && mtp_dcut > 0 && mtp_use_proxy;
    // otherwise fuses catch-up + drafts + verify into a single zero-sync command buffer!
    uint32_t run_spec_round(uint32_t Tc, uint32_t Lm, uint32_t pos, uint32_t max_k, int eos_id = 2,
                            std::function<bool(uint32_t,uint32_t)> shared_verify={}) {
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
        if(prefill_active_rows||p1_native_poisoned||p1_allocation_only){require_prefill_rows(Tc,Lm,"draft-catchup");
            require_prefill_rows(std::max(1u,std::min(max_k,3u))+1u,pos,"draft-verify");}
#endif
        max_k = std::max(1u, std::min(max_k, 3u));
        auto verify_encode=[&](uint32_t depth){if(shared_verify&&depth<3)encode_verify_prefix(depth,pos);else encode_verify_batch(depth,pos);};
        auto verify_done=[&](uint32_t depth)->uint32_t{
            if(!shared_verify||depth==3)return depth;  // NT4 already fully used; no shared-head gain.
            if(!cur_cb||[cur_cb status]!=MTLCommandBufferStatusCompleted){fprintf(stderr,"DMTP verify prefix fence unknown; no reuse\n");exit(5);}
            return shared_verify(depth,pos)?depth:0u;
        };
        const bool adaptive = (max_k >= 2u && mtp_dcut > 0.0f && mtp_use_proxy && PROXY_CODES != nil);
        if (!adaptive) {
            run_cb([&]() {
                encode_mtp_flush_ctx();
                encode_restore_state();
                encode_mtp(Tc, Lm, HROWS, 0, true);
                encode_draft_head(HM, size_t(Tc - 1u) * 3072u * 4u, IDS, 1u, IDSM, 0u);
                for (uint32_t j = 2u; j <= max_k; ++j) {
                    const size_t hrow = (j == 2u) ? size_t(Tc - 1u) : 0u;
                    encode_mtp(1u, pos + (j - 2u), HM, hrow * 3072u * 4u, false);
                    encode_draft_head(HM, 0u, IDS, j, IDSM, 0u);
                }
                verify_encode(max_k);
            });
            return verify_done(max_k);
        }
        // Adaptive D-Cut depth 1..3: sync after draft 1 (and draft 2 if max_k==3); fuse final draft into verify CB!
        run_cb([&]() {
            encode_mtp_flush_ctx();
            encode_restore_state();
            encode_mtp(Tc, Lm, HROWS, 0, true);
            encode_draft_head(HM, size_t(Tc - 1u) * 3072u * 4u, IDS, 1u, IDSM, 0u);
        });
        const MtpProxyResultH pr1 = *(const MtpProxyResultH*)[PROXY_OUT contents];
        if (pr1.tok == eos_id || pr1.prob < mtp_dcut) {
            run_cb([&]() { verify_encode(1u); });
            return verify_done(1u);
        }
        if (max_k == 2u) {
            run_cb([&]() {
                encode_mtp(1u, pos, HM, size_t(Tc - 1u) * 3072u * 4u, false);
                encode_draft_head(HM, 0u, IDS, 2u, IDSM, 0u);
                verify_encode(2u);
            });
            return verify_done(2u);
        }
        // max_k == 3
        run_cb([&]() {
            encode_mtp(1u, pos, HM, size_t(Tc - 1u) * 3072u * 4u, false);
            encode_draft_head(HM, 0u, IDS, 2u, IDSM, 0u);
        });
        const MtpProxyResultH pr2 = *(const MtpProxyResultH*)[PROXY_OUT contents];
        if (pr2.tok == eos_id || pr2.prob < mtp_dcut) {
            run_cb([&]() { verify_encode(2u); });
            return verify_done(2u);
        }
        run_cb([&]() {
            encode_mtp(1u, pos + 1u, HM, 0u, false);
            encode_draft_head(HM, 0u, IDS, 3u, IDSM, 0u);
            verify_encode(3u);
        });
        return verify_done(3u);
    }

    // tracing (debug): dump the stream state after every block, one command buffer per block
    FILE* trace_f = nullptr;
    int max_blocks = 1000;
    void trace_flush(id<MTLBuffer> st, uint32_t T) {
        if (!trace_f) return;
        [E endEncoding];
        [cur_cb commit];
        [cur_cb waitUntilCompleted];
        if ([cur_cb error]) {
            fprintf(stderr, "command buffer error (trace): %s\n", [[[cur_cb error] localizedDescription] UTF8String]);
            exit(5);
        }
        fwrite([st contents], 1, size_t(T) * 3 * 3072 * 4, trace_f);
        cur_cb = [q commandBuffer];
        E = new_encoder();
    }

    uint64_t rid_trace=0; unsigned rid_trace_count=0,rid_trace_limit=256;
    const char* rid_phase="prefill";
    void trace_rid_fence(id<MTLCommandBuffer> cb,uint32_t pos=UINT32_MAX) {
        if(!rid_trace||rid_trace_count>=rid_trace_limit)return;
        ++rid_trace_count;
        fprintf(stderr,"RID_GPU rid=%llu phase=%s seq=%u pos=%u gpu_start=%.9f gpu_end=%.9f observed=%.9f status=%lu\n",
            (unsigned long long)rid_trace,rid_phase,rid_trace_count,pos,[cb GPUStartTime],[cb GPUEndTime],now_s(),(unsigned long)[cb status]);
    }
    // run an arbitrary encode function in one command buffer, synchronously
    double run_cb(const std::function<void()>& f) {
        @autoreleasepool {
            cur_cb = [q commandBuffer];
            E = new_encoder();
            f();
            [E endEncoding];
            E = nil;
            const double t0 = now_s();
            [cur_cb commit];
            [cur_cb waitUntilCompleted];
            if ([cur_cb error]) {
                fprintf(stderr, "command buffer error: %s\n", [[[cur_cb error] localizedDescription] UTF8String]);
                exit(5);
            }
            trace_rid_fence(cur_cb);
            prof_collect();
            return now_s() - t0;
        }
    }

    // pipelined decode: encode + commit one token forward without waiting (the token ids chain on the GPU)
    int tok_slot = 0;
    bool chain_ids = false;
    id<MTLCommandBuffer> submit_decode(uint32_t pos0, int slot) {
        @autoreleasepool {
            tok_slot = slot;
            chain_ids = true;
            cur_cb = [q commandBuffer];
            E = new_encoder();
            encode_forward_fast(1, pos0, 0, 1, true);
            [E endEncoding];
            E = nil;
            chain_ids = false;
            id<MTLCommandBuffer> cb = cur_cb;
            [cb commit];
            return cb;
        }
    }
    // Isolated probe only: normal T1 stateful body with no head/argmax.
    id<MTLCommandBuffer> submit_cohort_prefix(uint32_t pos0) {
        @autoreleasepool {
            chain_ids=false; cur_cb=[q commandBuffer]; if(!cur_cb)return nil;
            E=new_encoder(); if(!E)return nil;
            encode_forward_fast(1,pos0,0,0,false);
            [E endEncoding]; E=nil; id<MTLCommandBuffer> cb=cur_cb;
            [cb commit]; return cb;
        }
    }
    id<MTLCommandBuffer> submit_cohort_argmax(int slot) {
        @autoreleasepool {
            tok_slot=slot; chain_ids=true; cur_cb=[q commandBuffer];
            if(!cur_cb){chain_ids=false;return nil;}
            E=new_encoder(); if(!E){chain_ids=false;return nil;}
            encode_plain_argmax();
            [E endEncoding]; E=nil; chain_ids=false; id<MTLCommandBuffer> cb=cur_cb;
            [cb commit]; return cb;
        }
    }

    // GGUF Pixtral rows follow nc_embed: [T,3,3072], identical unrotated image
    // embedding on all three streams. Use the synchronized general forward only.
    bool run_image_rows(const uint16_t* rows,uint32_t T,uint32_t pos,std::string& err) {
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
        if(p1_native_poisoned||p1_allocation_only||(prefill_active_rows&&!prefill_rows_fit(T,pos))){err="P1 image row capacity blocked";return false;}
#endif
        if(!rows||!T||T>TMAX||pos>maxctx||T>maxctx-pos||
            size_t(T)*3*3072*4>Sa.length){err="Pixtral embedding span outside Metal scratch/context";return false;}
        auto* out=static_cast<float*>(Sa.contents);
        for(uint32_t t=0;t<T;++t)for(uint32_t d=0;d<3072;++d) {
            const float v=nc_dq::bf16_to_f32(rows[size_t(t)*3072+d]);
            if(!std::isfinite(v)){err="Pixtral nonfinite input embedding";return false;}
            for(uint32_t s=0;s<3;++s)out[(size_t(t)*3+s)*3072+d]=v;
        }
        run_cb([&](){encode_forward(T,pos,0,0,false,true);});
        return true;
    }

    // run one forward pass synchronously
    double run(uint32_t T, uint32_t pos0, uint32_t lrow0, uint32_t nlog, bool want_argmax) {
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
        require_prefill_rows(T,pos0,"run");
        if(prefill_active_rows&&(lrow0>T||nlog>T-lrow0||nlog>8))exit(5);
#endif
        @autoreleasepool {
            cur_cb = [q commandBuffer];
            E = new_encoder();
            if (T <= fuse_max_t) encode_forward_fast(T, pos0, lrow0, nlog, want_argmax);
            else encode_forward(T, pos0, lrow0, nlog, want_argmax);
            [E endEncoding];
            E = nil;
            const double t0 = now_s();
            [cur_cb commit];
            [cur_cb waitUntilCompleted];
            if ([cur_cb error]) {
                fprintf(stderr, "command buffer error: %s\n", [[[cur_cb error] localizedDescription] UTF8String]);
                exit(5);
            }
            trace_rid_fence(cur_cb,pos0);
            prof_collect();
            return now_s() - t0;
        }
    }
    // B1: one loader retains the mmap/pack readers; execution children never load
    // a model. Each child gets fresh writable buffers, queue and request state.
    // This is an internal building block, NOT a server dispatcher or row batch.
    const Engine* weight_owner = nullptr;
    ncslot::RequestState request_state;
    ncslot::Lifecycle lifecycle;

    // The pointer lists must include ALL writable forward buffers. final_a is an
    // alias of per-forward scratch and deliberately starts nil. FastLayer has
    // embedded KV handles and must be rebound, not simply copied.
#define NC_SLOT_MAIN(F) \
    F(Sa) F(Sb) F(X) F(XH) F(XS) F(PROJ) F(CO) F(QN) F(KN) F(BETA) F(DECAY) F(OG) F(U) F(UH) F(UPD) \
    F(QB) F(KB) F(VB) F(IKR) F(QIN) F(QI) F(WI) F(SEL) F(SCORES) F(ATT) F(ATTH) \
    F(RL) F(IDX) F(WGT) F(ZIN) F(ZINH) F(HQ) F(AQ) F(AHQ) F(YQ) F(ZN) F(HD) F(HDH) F(SH) F(SHH) F(XSH) F(ZNH) \
    F(IDS) F(LOGITS) F(PV) F(PI) F(OUTTOK) F(MCNT) F(MCUR) F(MOFF) F(MMETA) F(MTILES) F(MORD) \
    F(AQH) F(AHQH) F(CONVALL) F(RECALL) F(QKV) F(MOEF) F(QIW) F(PACC) F(PML) F(SMGRP) F(SMMETA) F(UPD2)
#define NC_SLOT_MTP(F) \
    F(PAIR) F(PAIRH) F(U0) F(U1) F(HM) F(HROWS) F(HFINP) F(DLG) F(IDSM) F(MBUF) F(DTOKS) F(RHIST) F(CHIST) \
    F(MTP_KC) F(MTP_VC) F(MTP_KS) F(MTP_VS)
#define NC_SLOT_PROXY(F) \
    F(PROXY_DVOCAB) F(PROXY_CODES) F(PROXY_SCALES) F(PROXY_XROT) F(PROXY_XH) F(PROXY_XSUM) F(PROXY_TM) \
    F(PROXY_TZ) F(PROXY_CVAL) F(PROXY_CROW) F(PROXY_OUT) F(PROXY_CTX_ROWS) F(PROXY_CTX_TOKS)

#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
    using P1MetalBank=ncprefill::Bank<id<MTLBuffer>>;
    static ncprefill::Identity p1_identity(id<MTLBuffer> b) {
        if(!b)return {};
        return {reinterpret_cast<uintptr_t>((__bridge const void*)b),
                reinterpret_cast<uintptr_t>([b contents]),uint64_t([b length])};
    }
    // Source-only native capture of the existing immutable and writable lists.
    // Actual opaque private resources without contents are rejected by P1 audit.
    // This is not a physical-residency measurement.
    ncprefill::Inventory p1_weight_inventory() const {
        ncprefill::Inventory out;
        auto add=[&](id<MTLBuffer> b){if(b)out.push_back(p1_identity(b));};
        add(sec1);add(sec2);add(sec3);add(E8F);add(ONES768);add(mtp.sec1);add(mtp.sec3);add(MTP_RES_MASK);
        for(auto b:sec4_chunks)add(b);
        for(auto b:mtp.sec4_chunks)add(b);
        return out;
    }
    ncprefill::Inventory p1_storage_inventory() const {
        auto out=p1_weight_inventory();
        auto add=[&](id<MTLBuffer> b){if(b)out.push_back(p1_identity(b));};
#define NC_P1_ID(B) add(B);
        NC_SLOT_MAIN(NC_P1_ID)
        NC_SLOT_MTP(NC_P1_ID)
        NC_SLOT_PROXY(NC_P1_ID)
        NC_P1_ID(XHH) NC_P1_ID(WHH) NC_P1_ID(WHF)
#undef NC_P1_ID
        for(const auto& [lid,b]:kc){add(b);add(vc.at(lid));add(ikc.at(lid));}
        for(auto b:on_boundary)add(b);
        out.insert(out.end(),p1_retained_init.begin(),p1_retained_init.end());
        return out;
    }
    // Actual native row-only factory, callable only on a freshly constructed
    // non-owner child (existing nb() semantics, no residency mutation).
    // The isolated caller must charge exact bytes and actual device/OS cap
    // before calling; no default or production call site is enabled.
    std::optional<P1MetalBank> make_p1_row_bank_candidate(uint32_t rows,const ncprefill::Inventory& other,
                                                          uint64_t cap,uint64_t reserve) {
        if(!weight_owner||resset||!dev||E||final_a||
           (cur_cb&&[cur_cb status]!=MTLCommandBufferStatusCompleted)||!lifecycle.available()||
           !request_state.cached.empty()||request_state.drafter.valid||
           !is_gguf||!mxfp4_source||!mxfp4_exact_chunks||!mxfp4_release_trunk||!dsa_kv_q4||!mtp_ok||maxctx!=262144||TMAX!=2048||
           (rows!=ncprefill::kPrivateRows&&rows!=TMAX)||
           ([dev supportsFamily:MTLGPUFamilyApple7]&&![dev supportsFamily:MTLGPUFamilyApple8]))return {};
        const auto l=ncprefill::layout(rows,maxctx,mtp_ok,use_mps,mps_min_m);
        if(!l||cap!=85*ncslot::GIB||reserve<10*ncslot::GIB)return {};
        const auto bytes=ncprefill::charged(*l,uint64_t(getpagesize()));
        const uint64_t before=uint64_t([dev currentAllocatedSize]);
        const uint64_t limit=std::min({cap,effective_ws_bytes(),uint64_t([dev recommendedMaxWorkingSetSize])});
        uint64_t prospective=0;
        if(!bytes||!ncslot::add(before,*bytes,prospective)||!ncslot::add(prospective,reserve,prospective)||
           prospective>limit)return {};
        auto excluded=other;
        auto self=p1_storage_inventory();
        auto parent=weight_owner->p1_storage_inventory();
        excluded.insert(excluded.end(),self.begin(),self.end());
        excluded.insert(excluded.end(),parent.begin(),parent.end());
        auto bank=ncprefill::allocate_bank<id<MTLBuffer>>(*l,excluded,
            [&](ncprefill::Field,uint64_t bytes){return nb(size_t(bytes));},p1_identity);
        if(!bank)return {};
        const uint64_t after=uint64_t([dev currentAllocatedSize]);
        if(after<before||after-before>*bytes||!ncslot::add(after,reserve,prospective)||prospective>limit)return {};
        return bank;
    }
    // Exact original owner handles captured as the existing full bank#0.
    // Only missing lazy MPS fields are allocated; no original row copied.
    // Requires a pristine non-owner allocation child from the same owner.
    std::optional<P1MetalBank> p1_complete_owner_bank0(Engine& allocator,const ncprefill::StaticPlan& plan) {
        if(weight_owner||p1_native_poisoned||prefill_active_rows||E||final_a||
           (cur_cb&&[cur_cb status]!=MTLCommandBufferStatusCompleted)||!lifecycle.available()||
           !request_state.cached.empty()||request_state.drafter.valid||
           allocator.weight_owner!=this||allocator.resset||allocator.E||allocator.final_a||
           (allocator.cur_cb&&[allocator.cur_cb status]!=MTLCommandBufferStatusCompleted)||
           !allocator.lifecycle.available()||allocator.prefill_active_rows!=ncprefill::kPrivateRows||!allocator.p1_allocation_only||
           allocator.dev!=dev||allocator.maxctx!=maxctx||allocator.TMAX!=TMAX||
           allocator.mxfp4_exact_chunks!=mxfp4_exact_chunks||allocator.mxfp4_release_trunk!=mxfp4_release_trunk||
           allocator.mxfp4_residency_audit!=mxfp4_residency_audit||
           allocator.p1_permanent_geometry()!=p1_permanent_geometry())return {};
        const auto l=ncprefill::layout(TMAX,maxctx,mtp_ok,use_mps,mps_min_m);
        if(!l||ncprefill::charged(*l,uint64_t(getpagesize()))!=std::optional<uint64_t>(plan.full))return {};
        P1MetalBank bank{*l};
#define NC_P1_ADOPT_CAPTURE(B,expr) bank.handle[size_t(ncprefill::Field::B)]=B;
        NC_PREFILL_MAIN_ROW(NC_P1_ADOPT_CAPTURE)
        NC_PREFILL_MTP_ROW(NC_P1_ADOPT_CAPTURE)
        NC_PREFILL_MPS_ROW(NC_P1_ADOPT_CAPTURE)
#undef NC_P1_ADOPT_CAPTURE
        uint64_t added=0;
        for(size_t i=0;i<ncprefill::kCount;i++){
            const auto n=l->bytes[i];
            if(!n){if(bank.handle[i])return {};continue;}
            if(!bank.handle[i]){
                if(i!=size_t(ncprefill::Field::XHH)&&i!=size_t(ncprefill::Field::WHH)&&i!=size_t(ncprefill::Field::WHF))return {};
                uint64_t charged=0;
                if(!ncslot::page_bytes(n,uint64_t(getpagesize()),charged)||!ncslot::add(added,charged,added)||
                   added>plan.owner_lazy)return {};
                // Existing pristine child nb() does not touch owner's resset.
                bank.handle[i]=allocator.nb(size_t(n));
                if(!bank.handle[i]||!ncprefill::actual_static_admitted(plan,uint64_t([dev currentAllocatedSize])))return {};
            }
            bank.ids[i]=p1_identity(bank.handle[i]);
            if(!ncprefill::valid(bank.ids[i])||bank.ids[i].bytes!=n)return {};
        }
        if(added!=plan.owner_lazy||!ncprefill::recapture(bank,{},p1_identity))return {};
        return bank;
    }
    bool p1_row_capture_matches(const P1MetalBank& bank) const {
        if(prefill_active_rows!=bank.geometry.rows||scores_bq!=bank.geometry.scores_bq||
           maxctx!=bank.geometry.physical_context)return false;
        std::array<ncprefill::Identity,ncprefill::kCount> actual{};
#define NC_P1_ROW_CAPTURE(B,expr) actual[size_t(ncprefill::Field::B)]=p1_identity(B);
        NC_PREFILL_MAIN_ROW(NC_P1_ROW_CAPTURE)
        NC_PREFILL_MTP_ROW(NC_P1_ROW_CAPTURE)
        NC_PREFILL_MPS_ROW(NC_P1_ROW_CAPTURE)
#undef NC_P1_ROW_CAPTURE
        return actual==bank.ids&&ncprefill::recapture(bank,{},p1_identity);
    }
#if defined(NC_EXPERIMENTAL_PREFILL_BORROW)
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
    std::optional<P1MetalBank> p1_capture_bound_bank()const{
        const auto l=ncprefill::layout(prefill_active_rows,maxctx,mtp_ok,use_mps,mps_min_m);
        if(!l||!prefill_active_rows||scores_bq!=l->scores_bq)return {};
        P1MetalBank b{*l};
#define NC_P1_BOUND(B,expr) b.handle[size_t(ncprefill::Field::B)]=B;b.ids[size_t(ncprefill::Field::B)]=p1_identity(B);
        NC_PREFILL_MAIN_ROW(NC_P1_BOUND)
        NC_PREFILL_MTP_ROW(NC_P1_BOUND)
        NC_PREFILL_MPS_ROW(NC_P1_BOUND)
#undef NC_P1_BOUND
        if(!p1_row_capture_matches(b))return {};
        return b;
    }
#endif
    // Dormant native lease seam: no activation, HTTP, scheduler or process
    // entry. Existing static allocation proof remains allocation-only.
    struct P1NativeLoan {
        unsigned cell=4;
        const P1MetalBank* small=nullptr;
        const P1MetalBank* full=nullptr;
        std::optional<ncprefill::ChunkProof> proof;
        std::array<id<MTLCommandBuffer>,3> cb{}; // hold actual distinct fences until return
        uint64_t encoder_seen=0;
        bool bound=false;
        P1NativeLoan()=default;
        P1NativeLoan(const P1NativeLoan&)=delete;
        P1NativeLoan& operator=(const P1NativeLoan&)=delete;
        ~P1NativeLoan(){if(bound){fprintf(stderr,"P1 native loan unwound without proven return\n");fflush(nullptr);std::_Exit(5);}}
    };
    bool p1_local_permanent_matches(const ncprefill::Registry& r,unsigned slot) const {
        if(slot>=4||p1_permanent_geometry()!=r.slots[slot].geometry||
           p1_weight_inventory()!=r.immutable)return false;
        // Only THIS worker's completed normal pack is read. Never compare a
        // concurrently executing owner/peer's swapped DMTP weight handles.
        const auto rec=p1_permanent_capture();
        const auto actual=rec?ncprefill::permanent_inventory(*rec,p1_permanent_geometry(),r.dsa_layers):std::nullopt;
        const auto expected=ncprefill::permanent_inventory(r.slots[slot].permanent,r.slots[slot].geometry,r.dsa_layers);
        return actual&&expected&&*actual==*expected;
    }
    bool p1_clear_fenced_local_aliases(const P1MetalBank& bound) {
        if(E||(cur_cb&&([cur_cb status]!=MTLCommandBufferStatusCompleted||[cur_cb error])))return false;
        if(final_a){
            const auto id=p1_identity(final_a);
            if(id!=bound.ids[size_t(ncprefill::Field::Sa)]&&id!=bound.ids[size_t(ncprefill::Field::Sb)])return false;
        }
        final_a=nil;cur_cb=nil;
        // Operators cache shapes, not a caller's row bindings. Clear their
        // lifetime at bank handoff to avoid unknown opaque retention. Do not
        // add GPU synchronization or touch peer cache. Costs remain unmeasured.
        mps_cache.clear();
        return true;
    }
    bool p1_rebind_row_handles(const P1MetalBank& from,const P1MetalBank& to){
        if(!p1_row_capture_matches(from)||!ncprefill::recapture(to,{},p1_identity)||E||cur_cb||final_a)return false;
#define NC_P1_REBIND(B,expr) B=to.handle[size_t(ncprefill::Field::B)];
        NC_PREFILL_MAIN_ROW(NC_P1_REBIND)
        NC_PREFILL_MTP_ROW(NC_P1_REBIND)
        NC_PREFILL_MPS_ROW(NC_P1_REBIND)
#undef NC_P1_REBIND
        scores_bq=to.geometry.scores_bq;prefill_active_rows=to.geometry.rows;
        return p1_row_capture_matches(to);
    }
    bool p1_poison_exact(P1NativeLoan& loan,p1::Pool& pool,uint64_t event){
        if(loan.proof&&loan.cell<4){
            const auto t=loan.proof->ticket;
            if(pool.at(loan.cell).lease&&*pool.at(loan.cell).lease==t){
                (void)pool.release(loan.cell,t,p1::Fence::Unknown,event,false);
                p1_native_poisoned=true;
            }
        }
        return false; // owner/strong bank handles retained; no fallback/resume
    }
    // Caller holds run_multi_rid m and has reserved exactly this bank under
    // existing fresh RID + Q8Cohort generation + FIFO waiter ownership.
    bool p1_begin_native_loan(P1NativeLoan& loan,p1::Pool& pool,const ncprefill::Registry& reg,
       unsigned cell,p1::Ticket t,const ncprefill::ChunkShape& plan,const P1MetalBank& small,const P1MetalBank& full){
        if(p1_allocation_only||p1_native_poisoned||loan.bound||loan.proof||TMAX!=2048||
           !use_mps||prof||trace_f||max_blocks!=1000||
           small.geometry.rows!=ncprefill::kPrivateRows||full.geometry.rows!=TMAX)return false;
        const auto proof=ncprefill::begin_chunk(reg,pool,cell,t,plan,ncprefill::record(small),ncprefill::record(full));
        if(!proof)return false;
        loan.cell=cell;loan.small=&small;loan.full=&full;loan.proof=*proof;loan.bound=true;
        if(!p1_local_permanent_matches(reg,t.slot)||!p1_clear_fenced_local_aliases(small)||
           !p1_rebind_row_handles(small,full))return p1_poison_exact(loan,pool,0);
        loan.encoder_seen=p1_encoder_calls;
        return true;
    }
    // Called immediately after EACH original synchronous submission returns,
    // with the actual stage arguments/handles, not after a fabricated logical
    // receipt. Strong CB references cannot be reused as another stage event.
    bool p1_record_native_stage(P1NativeLoan& loan,ncprefill::PrefillStage stage,
       uint32_t pos,uint32_t rows,id<MTLBuffer> src,uint64_t src_off,id<MTLBuffer> dst,uint64_t dst_off,id<MTLBuffer> actual_idsm=nil){
        auto fail=[&](){
            if(loan.bound){p1_native_poisoned=true;if(loan.proof)loan.proof->invalid=true;}
            return false;
        };
        if(!loan.bound||!loan.proof||!loan.full||p1_native_poisoned||
           !p1_row_capture_matches(*loan.full)||E||!cur_cb||
           [cur_cb status]!=MTLCommandBufferStatusCompleted||[cur_cb error]||
           p1_encoder_calls<=loan.encoder_seen||loan.proof->count>=loan.cb.size())return fail();
        const auto cbid=reinterpret_cast<uintptr_t>((__bridge const void*)cur_cb);
        const auto index=loan.proof->count;
        ncprefill::StageReceipt receipt{stage,cbid,p1::Fence::Complete,pos,rows,
             p1_identity(src),p1_identity(dst),src_off,dst_off,p1_identity(actual_idsm)};
        if(!loan.proof->record(receipt))return fail();
        loan.cb[index]=cur_cb;loan.encoder_seen=p1_encoder_calls;return true;
        // Caller MUST fail closed on false, never emit PP/DONE or release.
    }
    // Caller again holds same m. After STOP during a bound chunk the exact
    // RID/generation survives until known fence/return; do not demand active()
    // (cancelled Q8 lease is inactive but its current identity is still owned).
    bool p1_return_native_loan(P1NativeLoan& loan,p1::Pool& pool,const ncprefill::Registry& reg,
       p1::Ticket current,uint64_t event){
        if(!loan.bound||!loan.proof||!loan.small||!loan.full)return false;
        const auto t=loan.proof->ticket;
        if(p1_native_poisoned||current!=t||!ncprefill::validate_binding(reg,pool,loan.cell,t,ncprefill::record(*loan.small),
           ncprefill::record(*loan.full))||!loan.proof->complete()||p1_encoder_calls!=loan.encoder_seen||
           !p1_local_permanent_matches(reg,t.slot)||!p1_row_capture_matches(*loan.full)||
           cur_cb!=loan.cb[loan.proof->count-1])return p1_poison_exact(loan,pool,event);
        for(unsigned i=0;i<loan.proof->count;i++){
            auto cb=loan.cb[i];
            if(!cb||[cb status]!=MTLCommandBufferStatusCompleted||[cb error]||
              reinterpret_cast<uintptr_t>((__bridge const void*)cb)!=loan.proof->received[i].cb)
                return p1_poison_exact(loan,pool,event);
        }
        if(!p1_clear_fenced_local_aliases(*loan.full))return p1_poison_exact(loan,pool,event);
        for(auto& cb:loan.cb)cb=nil;
        if(!p1_rebind_row_handles(*loan.full,*loan.small)||!p1_local_permanent_matches(reg,t.slot))
            return p1_poison_exact(loan,pool,event);
        if(!ncprefill::release_chunk(pool,loan.cell,t,*loan.proof,event,true,true,!E&&!cur_cb&&!final_a)){
            p1_native_poisoned=true;return false;
        }
        loan.bound=false;loan.proof.reset();loan.small=nullptr;loan.full=nullptr;loan.cell=4;return true;
    }
#endif
    // Actual named permanent inventory, not a caller-supplied list. The
    // native registry must still be assembled for *all four* physical slots
    // and all global mutable coordinator/Vision resources under controller m.
    ncprefill::PermanentGeometry p1_permanent_geometry() const {
        static_assert(sizeof(MtpProxyResultH)==16);
        return {TMAX,maxctx,uint32_t(gdp_idx.size()),mtp_W,mtp_ok,PROXY_DVOCAB!=nil,8,false}; // S1/S2 base P4 OFF
    }
    std::optional<ncprefill::PermanentRecord> p1_permanent_capture() const {
        if(kc.size()!=8||vc.size()!=8||ikc.size()!=8)return {};
        ncprefill::PermanentRecord out{};
        out.main={p1_identity(IDS),p1_identity(LOGITS),p1_identity(PV),p1_identity(PI),p1_identity(OUTTOK),
            p1_identity(MCNT),p1_identity(MCUR),p1_identity(MOFF),p1_identity(MMETA),p1_identity(CONVALL),
            p1_identity(RECALL),p1_identity(PACC),p1_identity(PML),p1_identity(SMGRP),p1_identity(SMMETA)};
        if(mtp_ok)out.mtp={p1_identity(HROWS),p1_identity(DLG),p1_identity(IDSM),p1_identity(MBUF),p1_identity(DTOKS),
            p1_identity(RHIST),p1_identity(CHIST),p1_identity(MTP_KC),p1_identity(MTP_VC),p1_identity(MTP_KS),p1_identity(MTP_VS)};
        if(PROXY_DVOCAB)out.proxy={p1_identity(PROXY_DVOCAB),p1_identity(PROXY_CODES),p1_identity(PROXY_SCALES),
            p1_identity(PROXY_XROT),p1_identity(PROXY_XH),p1_identity(PROXY_XSUM),p1_identity(PROXY_TM),
            p1_identity(PROXY_TZ),p1_identity(PROXY_CVAL),p1_identity(PROXY_CROW),p1_identity(PROXY_OUT),
            p1_identity(PROXY_CTX_ROWS),p1_identity(PROXY_CTX_TOKS)};
        size_t j=0;
        for(const auto& [lid,b]:kc){
            if(lid<0||lid>=40||!vc.count(lid)||!ikc.count(lid))return {};
            out.dsa[j++]={uint32_t(lid),p1_identity(b),p1_identity(vc.at(lid)),p1_identity(ikc.at(lid))};
        }
        for(auto b:on_boundary)out.extras.push_back(p1_identity(b));
        const auto* owner=weight_owner?weight_owner:this;
        std::array<uint32_t,ncprefill::kDsaLayers> lids{};
        if(owner->kc.size()!=lids.size())return {};
        j=0;for(const auto& [lid,b]:owner->kc){(void)b;lids[j++]=uint32_t(lid);}
        if(!ncprefill::permanent_inventory(out,p1_permanent_geometry(),lids))return {};
        return out;
    }
    std::optional<ncprefill::SlotRecord> p1_capture_small_slot(unsigned physical_slot,uint64_t rid,uint64_t gen) const {
        if(physical_slot>=4||prefill_active_rows!=ncprefill::kPrivateRows||TMAX!=2048||maxctx!=262144||
           !is_gguf||!mxfp4_source||!mxfp4_exact_chunks||!mxfp4_release_trunk||!dsa_kv_q4||!mtp_ok||E||final_a||
           (cur_cb&&[cur_cb status]!=MTLCommandBufferStatusCompleted))return {};
        const auto l=ncprefill::layout(prefill_active_rows,maxctx,mtp_ok,use_mps,mps_min_m);
        const auto permanent=p1_permanent_capture();
        if(!l||!permanent||scores_bq!=l->scores_bq)return {};
        ncprefill::BankRecord small{uint64_t(p1_identity(Sa).object),*l,{}};
#define NC_P1_SLOT_CAPTURE(B,expr) small.fields[size_t(ncprefill::Field::B)]=p1_identity(B);
        NC_PREFILL_MAIN_ROW(NC_P1_SLOT_CAPTURE)
        NC_PREFILL_MTP_ROW(NC_P1_SLOT_CAPTURE)
        NC_PREFILL_MPS_ROW(NC_P1_SLOT_CAPTURE)
#undef NC_P1_SLOT_CAPTURE
        if(!ncprefill::valid_record(small))return {};
        const auto* owner=weight_owner?weight_owner:this;
        auto weights=p1_weight_inventory();
        if(weights!=owner->p1_weight_inventory())return {};
        return ncprefill::SlotRecord{physical_slot,uint64_t(reinterpret_cast<uintptr_t>(owner)),rid,gen,
            small,*permanent,p1_permanent_geometry(),std::move(weights)};
    }
    // Initial owner transition only, no requests/CB submissions, no dynamic
    // authority. Caller retains both banks and all sibling owners throughout.
    // Any error after changing the residency set poisons owner; never fallback.
    bool p1_install_owner_small(const P1MetalBank& bank0,const P1MetalBank& small,
        const ncprefill::Registry& registry,const p1::Pool& pool,const ncprefill::StaticPlan& plan) {
        if(weight_owner||p1_native_poisoned||prefill_active_rows||E||final_a||
           (cur_cb&&[cur_cb status]!=MTLCommandBufferStatusCompleted)||!lifecycle.available()||
           !request_state.cached.empty()||request_state.drafter.valid||!resset||
           registry.owner!=uint64_t(reinterpret_cast<uintptr_t>(this))||
           !ncprefill::audit_registry(registry,pool)||!registry.large[0]||
           *registry.large[0]!=ncprefill::record(bank0)||registry.slots[0].small!=ncprefill::record(small)||
           !ncprefill::actual_static_admitted(plan,uint64_t([dev currentAllocatedSize])))return false;
        std::array<id<MTLBuffer>,ncprefill::kCount> original{};
#define NC_P1_OLD(B,expr) original[size_t(ncprefill::Field::B)]=B;
        NC_PREFILL_MAIN_ROW(NC_P1_OLD)
        NC_PREFILL_MTP_ROW(NC_P1_OLD)
        NC_PREFILL_MPS_ROW(NC_P1_OLD)
#undef NC_P1_OLD
        // Every present original field must be the exact adopted handle; only
        // the three lazy MPS fields may previously have been absent.
        for(size_t i=0;i<original.size();i++){
            if(original[i]&&p1_identity(original[i])!=bank0.ids[i])return false;
            if(!original[i]&&bank0.handle[i]&&i!=size_t(ncprefill::Field::XHH)&&
                i!=size_t(ncprefill::Field::WHH)&&i!=size_t(ncprefill::Field::WHF))return false;
        }
        if(@available(macOS 15.0,*)){
            auto resident_ids=[&](){
                ncprefill::ObjectIDs ids;
                for(id<MTLAllocation> b in [resset allAllocations])
                    ids.push_back(reinterpret_cast<uintptr_t>((__bridge const void*)b));
                return ids;
            };
            const auto before=resident_ids();
            ncprefill::ObjectIDs remove,add;
            for(auto b:original)if(b){
                // Exact old owner row allocations must be present before removal.
                if(![resset containsAllocation:b])return false;
                remove.push_back(p1_identity(b).object);
            }
            for(auto b:small.handle)if(b){
                if([resset containsAllocation:b])return false;
                add.push_back(p1_identity(b).object);
            }
            const auto expected=ncprefill::residency_transition(before,remove,add);
            if(!expected)return false;
            // No new GPU fence: owner initialization completed synchronously;
            // standalone probe clears the completed initialization CB reference.
            // Child queues are pristine/unsubmitted.
            // Do not release bank0 storage; this only removes stale residency refs.
            p1_allocation_only=true; // sticky until a separately reviewed native runtime integration
            for(auto b:original)if(b)[resset removeAllocation:b];
            for(auto b:small.handle)if(b)[resset addAllocation:b];
            [resset commit];
            auto after=resident_ids();
            if(!ncprefill::sorted_unique(after)||after!=*expected){p1_native_poisoned=true;return false;}
            for(auto b:bank0.handle)if(b&&[resset containsAllocation:b]){p1_native_poisoned=true;return false;}
            for(auto b:small.handle)if(b&&![resset containsAllocation:b]){p1_native_poisoned=true;return false;}
        }else return false;
        // Only now install exact private T16 row handles. Persistent state and
        // weight mappings are not touched. Both banks remain externally retained.
#define NC_P1_INSTALL(B,expr) B=small.handle[size_t(ncprefill::Field::B)];
        NC_PREFILL_MAIN_ROW(NC_P1_INSTALL)
        NC_PREFILL_MTP_ROW(NC_P1_INSTALL)
        NC_PREFILL_MPS_ROW(NC_P1_INSTALL)
#undef NC_P1_INSTALL
        scores_bq=small.geometry.scores_bq;prefill_active_rows=small.geometry.rows;
        if(!p1_row_capture_matches(small)||!p1_capture_small_slot(0,0,0)||
           !ncprefill::actual_static_admitted(plan,uint64_t([dev currentAllocatedSize]))){
            p1_native_poisoned=true;return false;
        }
        return true;
    }
#endif
    bool execution_slot_bytes(uint64_t& slot, uint64_t& existing_lazy, std::string& err) const {
        slot = existing_lazy = 0;
        const uint64_t page = uint64_t(getpagesize());
        auto charge = [&](uint64_t bytes, uint64_t& total) {
            uint64_t rounded = 0;
            return bytes && ncslot::page_bytes(bytes, page, rounded) && ncslot::add(total, rounded, total);
        };
        auto required = [&](id<MTLBuffer> b, const char* name) {
            if (!b || !charge(uint64_t([b length]), slot)) {
                err = std::string("missing or overflowed slot buffer: ") + name; return false;
            }
            return true;
        };
#define NC_CHARGE(B) if (!required(B, #B)) return false;
        NC_SLOT_MAIN(NC_CHARGE)
        if (mtp_ok) { NC_SLOT_MTP(NC_CHARGE) if (PROXY_DVOCAB) { NC_SLOT_PROXY(NC_CHARGE) } }
#undef NC_CHARGE
        for (const auto& [lid,b] : kc) {
            if (!required(b, "K cache") || !required(vc.at(lid), "V cache") || !required(ikc.at(lid), "indexer cache")) return false;
        }
        // The existing MPS paths allocate these at first use. Charge the full
        // bounded buffers up front for both an uninitialized owner and each child.
        // MPS private driver workspace is not measured here; operator reserve
        // is mandatory and a native allocation/OS pressure gate remains needed.
        const uint64_t lazy[3] = {uint64_t(TMAX)*12288*2, 116000000ull, 8000000ull};
        id<MTLBuffer> now[3] = {XHH, WHH, WHF};
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
        if(prefill_active_rows&&prefill_active_rows<mps_min_m){
            if(XHH||WHH||WHF){err="P1 small bank unexpectedly owns MPS scratch";return false;}
            return true; // T16 cannot reach original MPS threshold; no erased actual allocations
        }
#endif
        if (use_mps) for (unsigned i=0; i<3; ++i) {
            if (!charge(now[i] ? uint64_t([now[i] length]) : lazy[i], slot) ||
                (!now[i] && !charge(lazy[i], existing_lazy))) {
                err = "MPS lazy workspace overflow"; return false;
            }
        }
        return true;
    }
    std::unique_ptr<Engine> make_execution_slot(std::string& err
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
        ,bool isolated_small_prefill=false,uint64_t p1_cap=0,uint64_t p1_reserve=0
#endif
        ) {
        if (weight_owner || !request_state.cached.empty() || request_state.drafter.valid ||
            !lifecycle.available() || E || (cur_cb && [cur_cb status] != MTLCommandBufferStatusCompleted) ||
            proxy_ctx_prompt_used || proxy_ctx_reply_cursor || !proxy_pend_rows.empty() || !proxy_pend_toks.empty() ||
            std::any_of(proxy_ctx_ids.begin(), proxy_ctx_ids.end(), [](int i){return i != -1;})) {
            err = "slot source must be a pristine, fence-completed weight owner"; return {};
        }
        // Old Apple7 allocation-boundary retry can retain extra buffers; no measured
        // multi-slot budget for it. Keep B1 admission restricted to newer Macs.
        if ([dev supportsFamily:MTLGPUFamilyApple7] && ![dev supportsFamily:MTLGPUFamilyApple8]) {
            err = "multi-slot execution budget unverified on Apple7"; return {};
        }
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
        uint64_t p1_child_bytes=0,p1_before=0,p1_lazy=0;
        if(isolated_small_prefill){
            // Predict actual child allocation by replacing only row-bank bytes
            // in the original complete slot ledger; never reduce 85GiB/reserve.
            if(p1_cap!=85*ncslot::GIB||p1_reserve<10*ncslot::GIB||
               !is_gguf||!mxfp4_source||!mxfp4_exact_chunks||!mxfp4_release_trunk||!dsa_kv_q4||!mtp_ok||maxctx!=262144||TMAX!=2048){
                err="P1 exact isolated configuration denied";return {};
            }
            uint64_t old_slot=0;
            if(!execution_slot_bytes(old_slot,p1_lazy,err))return {};
            const auto large=ncprefill::layout(TMAX,maxctx,mtp_ok,use_mps,mps_min_m);
            const auto small=ncprefill::layout(ncprefill::kPrivateRows,maxctx,mtp_ok,use_mps,mps_min_m);
            const auto large_bytes=large?ncprefill::charged(*large,uint64_t(getpagesize())):std::nullopt;
            const auto small_bytes=small?ncprefill::charged(*small,uint64_t(getpagesize())):std::nullopt;
            if(!large_bytes||!small_bytes||old_slot<*large_bytes||
               !ncslot::add(old_slot-*large_bytes,*small_bytes,p1_child_bytes)){
                err="P1 child capacity ledger failed";return {};
            }
            p1_before=uint64_t([dev currentAllocatedSize]);
            const ncslot::Admission gate{p1_before,p1_child_bytes,p1_lazy,p1_cap,
                std::min(effective_ws_bytes(),uint64_t([dev recommendedMaxWorkingSetSize])),p1_reserve,2};
            if(!ncslot::admitted_total(gate)){err="P1 child capacity admission denied";return {};}
        }
#endif
        auto child = std::make_unique<Engine>();
        auto& s = *child;
        s.weight_owner = this;
        s.dev = dev; s.lib = lib; s.q4_kv_lib = q4_kv_lib; s.dsa_kv_q4 = dsa_kv_q4;
        s.q = [dev newCommandQueue];
        if (!s.q) { err = "slot command queue allocation failed"; return {}; }
        // Shared immutable Metal resources and CPU descriptors only. Neither map
        // nor reader nor residency-set ownership is copied. swap_pack exchanges
        // child-local handles/descriptors and cannot mutate the real owner.
        s.sec1 = sec1; s.sec2 = sec2; s.sec3 = sec3; s.sec4_chunks = sec4_chunks;
        s.tens = tens; s.lids = lids; s.moe_slot = moe_slot; s.e8p_off = e8p_off;
        s.moe_w1_code = moe_w1_code; s.moe_w2_code = moe_w2_code;
        s.E8F = E8F; s.ONES768 = ONES768;
        s.is_gguf = is_gguf; s.all_exp_repacked = all_exp_repacked; s.all_trunk_fast = all_trunk_fast;
        s.mtp = mtp; s.mtp_ok = mtp_ok; s.MTP_RES_MASK = MTP_RES_MASK; s.dh_slab_off = dh_slab_off; s.dh_ids_off = dh_ids_off;
        s.mtp_hot_experts = mtp_hot_experts; s.mtp_topk = mtp_topk; s.mtp_router_mode = mtp_router_mode;
        s.mtp_W = mtp_W; s.mtp_need_rot = mtp_need_rot; s.mtp_use_proxy = mtp_use_proxy; s.mtp_dcut = mtp_dcut;
        s.TMAX = TMAX; s.maxctx = maxctx; s.scores_bq = scores_bq;
        s.gdp_idx = gdp_idx; s.flayers = flayers; s.t_embed = t_embed; s.t_lm_head = t_lm_head;
        s.first_rl_off = first_rl_off; s.first_nw_off = first_nw_off;
        s.gemm_min_m=gemm_min_m; s.force_bm=force_bm; s.fuse_max_t=fuse_max_t; s.max_blocks=max_blocks;
        s.use_mps=use_mps; s.use_mpp=use_mpp; s.force_ts=force_ts; s.expert_t128=expert_t128;
        s.use_dense_mpp=use_dense_mpp; s.mps_min_m=mps_min_m; s.er=er; s.fr1=fr1; s.fr2=fr2;
        s.xs_fuse=xs_fuse; s.mv3_on=mv3_on; s.rb_mpp=rb_mpp; s.gs8=gs8; s.fuse_wr=fuse_wr;
        s.half_act=half_act; s.s1gen=s1gen; s.fused_moe=fused_moe; s.fix_exp=fix_exp; s.conc=conc;
        s.skip_e=skip_e; s.skip_g=skip_g; s.skip_a=skip_a; s.skip_m=skip_m; s.skip_h=skip_h; s.skm=skm;
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
        std::optional<P1MetalBank> p1_small;
        if(isolated_small_prefill){
            s.mxfp4_source=mxfp4_source;
            s.mxfp4_exact_chunks=mxfp4_exact_chunks;s.mxfp4_release_trunk=mxfp4_release_trunk;
            s.mxfp4_residency_audit=mxfp4_residency_audit;
            // No eager cloned full-size row allocations. This factory has no
            // service/CLI call site; exact budget/registry proof is future caller.
            p1_small=s.make_p1_row_bank_candidate(ncprefill::kPrivateRows,{},p1_cap,p1_reserve);
            if(!p1_small){err="P1 isolated small row bank allocation denied";return {};}
        }
#endif
        auto fresh = [&](id<MTLBuffer> src, id<MTLBuffer> __strong& dst, const char* name) {
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
            if(p1_small){
                const auto field=ncprefill::field_named(name);
                if(field){
                    const size_t i=size_t(*field);
                    if(!p1_small->geometry.bytes[i]||!p1_small->handle[i]||
                       p1_identity(p1_small->handle[i])!=p1_small->ids[i]){
                        err=std::string("P1 small row handle mismatch: ")+name;return false;
                    }
                    dst=p1_small->handle[i];return true;
                }
            }
#endif
            if (!src || !(dst = s.nb([src length])) || dst == src) {
                err = std::string("slot allocation failed: ") + name; return false;
            }
            return true;
        };
#define NC_FRESH(B) if (!fresh(B, s.B, #B)) return {};
        NC_SLOT_MAIN(NC_FRESH)
        if (mtp_ok) { NC_SLOT_MTP(NC_FRESH) if (PROXY_DVOCAB) { NC_SLOT_PROXY(NC_FRESH) } }
#undef NC_FRESH
        for (const auto& [lid,b] : kc) {
            if (!fresh(b,s.kc[lid],"K cache") || !fresh(vc.at(lid),s.vc[lid],"V cache") ||
                !fresh(ikc.at(lid),s.ikc[lid],"indexer cache")) return {};
        }
        for (auto& fl : s.flayers) {
            if (fl.kc_b) { fl.kc_b=s.kc.at(fl.lid); fl.vc_b=s.vc.at(fl.lid); fl.ikc_b=s.ikc.at(fl.lid); }
        }
        if (use_mps
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
            &&!p1_small
#endif
            ) {
            s.XHH = s.nb(XHH ? [XHH length] : size_t(TMAX)*12288*2);
            s.WHH = s.nb(WHH ? [WHH length] : 116000000ull);
            s.WHF = s.nb(WHF ? [WHF length] : 8000000ull);
            if (!s.XHH || !s.WHH || !s.WHF) { err="slot MPS scratch allocation failed"; return {}; }
        }
        // Proxy head context rows are writable in the same storage as immutable
        // base rows. Duplicate this small derived head (~16 MiB), never the model
        // or DMTP pack. Owner source is pristine; dynamic vocabulary is empty.
        if (PROXY_DVOCAB) {
            memcpy([s.PROXY_DVOCAB contents],[PROXY_DVOCAB contents],[PROXY_DVOCAB length]);
            memcpy([s.PROXY_CODES contents],[PROXY_CODES contents],[PROXY_CODES length]);
            memcpy([s.PROXY_SCALES contents],[PROXY_SCALES contents],[PROXY_SCALES length]);
            s.proxy_in_sub = proxy_in_sub; s.proxy_ctx_ids = proxy_ctx_ids;
        }
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
        if(p1_small){
            s.scores_bq=p1_small->geometry.scores_bq;
            s.prefill_active_rows=p1_small->geometry.rows; // real T16 cap now installed
            s.p1_allocation_only=true; // never enter inference from this dormant factory
            const uint64_t after=uint64_t([dev currentAllocatedSize]);
            uint64_t post=0;
            const auto limit=std::min({p1_cap,effective_ws_bytes(),uint64_t([dev recommendedMaxWorkingSetSize])});
            if(after<p1_before||after-p1_before>p1_child_bytes||!ncslot::add(after,p1_lazy,post)||
               !ncslot::add(post,p1_reserve,post)||post>limit){
                err="P1 actual child allocation exceeds admission";return {};
            }
            if(s.prefill_active_rows!=ncprefill::kPrivateRows||s.TMAX!=TMAX||
               s.maxctx!=maxctx||s.mxfp4_source!=mxfp4_source||s.dsa_kv_q4!=dsa_kv_q4||
               s.mxfp4_exact_chunks!=mxfp4_exact_chunks||s.mxfp4_release_trunk!=mxfp4_release_trunk||
               s.mxfp4_residency_audit!=mxfp4_residency_audit||
               s.mtp_ok!=mtp_ok||s.use_mps!=use_mps||s.mps_min_m!=mps_min_m||
               s.p1_permanent_geometry()!=p1_permanent_geometry()||
               !s.p1_row_capture_matches(*p1_small)||!s.audit_execution_slot(*this,err)||
               !audit_execution_slot(s,err)){
                if(err.empty())err="P1 small row bank native identity audit failed";
                return {}; // unsubmitted child, no GPU state or borrowed owner references
            }
            const auto perm=s.p1_permanent_capture();
            std::array<uint32_t,ncprefill::kDsaLayers> dsa{};
            if(kc.size()!=dsa.size()||!perm){err="P1 private role capture failed";return {};}
            size_t j=0;for(const auto& [lid,b]:kc){(void)b;dsa[j++]=uint32_t(lid);}
            auto native_private=ncprefill::permanent_inventory(*perm,s.p1_permanent_geometry(),dsa);
            if(!native_private){err="P1 private role inventory failed";return {};}
            const auto rows=p1_small->inventory();
            native_private->insert(native_private->end(),rows.begin(),rows.end());
            if(!ncprefill::audit(*native_private,p1_storage_inventory())){
                err="P1 private/row storage overlaps existing owner";return {};
            }
        }
#endif
        s.reset();
        return child;
    }
        static uintptr_t handle_id(id<MTLBuffer> b) {
        return reinterpret_cast<uintptr_t>((__bridge const void*)b);
    }
    std::vector<uintptr_t> shared_handle_inventory() const {
        std::vector<uintptr_t> r{handle_id(sec1),handle_id(sec2),handle_id(sec3),handle_id(E8F),
            handle_id(ONES768),handle_id(mtp.sec1),handle_id(mtp.sec3),handle_id(MTP_RES_MASK)};
        for(auto b:sec4_chunks) r.push_back(handle_id(b));
        for(auto b:mtp.sec4_chunks) r.push_back(handle_id(b));
        return r;
    }
    std::vector<uintptr_t> writable_handle_inventory() const {
        std::vector<uintptr_t> r;
#define NC_HANDLE(B) r.push_back(handle_id(B));
        NC_SLOT_MAIN(NC_HANDLE)
        NC_SLOT_MTP(NC_HANDLE)
        NC_SLOT_PROXY(NC_HANDLE)
        NC_HANDLE(XHH) NC_HANDLE(WHH) NC_HANDLE(WHF)
#undef NC_HANDLE
        for(const auto& [lid,b]:kc) {
            r.push_back(handle_id(b)); r.push_back(handle_id(vc.at(lid))); r.push_back(handle_id(ikc.at(lid)));
        }
        for(auto b:on_boundary) r.push_back(handle_id(b));
        return r;
    }
    // Verify actual pointer separation before any request. For every non-nil
        // writable resource, distinct queues/contexts must own disjoint storage.
        // Used by the native slot probe; not a software-only correctness claim.
        bool audit_execution_slot(const Engine& other, std::string& err) const {
            if (this==&other || q==other.q || sec1!=other.sec1 || sec2!=other.sec2 ||
                sec3!=other.sec3 || sec4_chunks!=other.sec4_chunks || E8F!=other.E8F ||
                ONES768!=other.ONES768 || mtp.sec1!=other.mtp.sec1 ||
                mtp.sec3!=other.mtp.sec3 || mtp.sec4_chunks!=other.mtp.sec4_chunks ||
                MTP_RES_MASK!=other.MTP_RES_MASK || maxctx!=other.maxctx || dsa_kv_q4!=other.dsa_kv_q4 || q4_kv_lib!=other.q4_kv_lib) {
                err="execution slot weight/queue/context identity mismatch"; return false;
            }
            const auto weights=shared_handle_inventory(), a=writable_handle_inventory(), b=other.writable_handle_inventory();
        if(weights!=other.shared_handle_inventory() || !ncslot::disjoint_writable(weights,a,b)) {
            err="cross-field writable/immutable resource alias";return false;
        }
        const auto disjoint = [&](id<MTLBuffer> a,id<MTLBuffer> b,const char* name) {
                if (a && a==b) {err=std::string("shared writable slot buffer: ")+name;return false;}
                return true;
            };
#define NC_SEPARATE(B) if (!disjoint(B,other.B,#B)) return false;
            NC_SLOT_MAIN(NC_SEPARATE)
            NC_SLOT_MTP(NC_SEPARATE)
            NC_SLOT_PROXY(NC_SEPARATE)
            NC_SEPARATE(XHH) NC_SEPARATE(WHH) NC_SEPARATE(WHF)
#undef NC_SEPARATE
            if(kc.size()!=other.kc.size() || vc.size()!=other.vc.size() || ikc.size()!=other.ikc.size()) {
                err="slot cache geometry mismatch";return false;
            }
            for(const auto& [lid,b]:kc) {
                if(!disjoint(b,other.kc.at(lid),"K") || !disjoint(vc.at(lid),other.vc.at(lid),"V") ||
                   !disjoint(ikc.at(lid),other.ikc.at(lid),"indexer K")) return false;
            }
            for(const auto& fl:flayers) if(fl.kc_b &&
               (fl.kc_b!=kc.at(fl.lid) || fl.vc_b!=vc.at(fl.lid) || fl.ikc_b!=ikc.at(fl.lid))) {
                err="fast layer cache handle not bound to its execution slot";return false;
            }
            return true;
        }
#undef NC_SLOT_MAIN
#undef NC_SLOT_MTP
#undef NC_SLOT_PROXY
};

#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
// Isolated initial allocation-only candidate. No CLI/serve/worker call site,
// no GPU dispatch, no Director control or dynamic resize. Caller MUST prove
// exclusive approved model owner and normal actual OS resources first.
struct P1StaticCandidate {
    ncprefill::StaticPlan plan{};
    std::array<std::unique_ptr<Engine>,3> children;
    std::optional<Engine::P1MetalBank> owner_small;
    std::array<std::optional<Engine::P1MetalBank>,4> banks;
    std::unique_ptr<p1::Pool> pool;
    ncprefill::Registry registry{};
    bool ready=false,poisoned=false;
};
[[maybe_unused]] static std::unique_ptr<P1StaticCandidate>
build_p1_static_candidate(Engine& owner,unsigned P,uint64_t cap,uint64_t reserve,std::string& err) {
    if(!p1::valid_count(P)||owner.weight_owner||owner.p1_native_poisoned||owner.prefill_active_rows||
       owner.E||owner.final_a||(owner.cur_cb&&[owner.cur_cb status]!=MTLCommandBufferStatusCompleted)||
       !owner.lifecycle.available()||!owner.request_state.cached.empty()||owner.request_state.drafter.valid||
       !owner.is_gguf||!owner.mxfp4_source||!owner.mxfp4_exact_chunks||!owner.mxfp4_release_trunk||!owner.dsa_kv_q4||!owner.mtp_ok||
       owner.maxctx!=262144||owner.TMAX!=2048)return {};
    uint64_t old_slot=0,owner_lazy=0;
    if(!owner.execution_slot_bytes(old_slot,owner_lazy,err))return {};
    const auto ls=ncprefill::layout(ncprefill::kPrivateRows,owner.maxctx,owner.mtp_ok,owner.use_mps,owner.mps_min_m);
    const auto lf=ncprefill::layout(owner.TMAX,owner.maxctx,owner.mtp_ok,owner.use_mps,owner.mps_min_m);
    if(!ls||!lf)return {};
    const auto small=ncprefill::charged(*ls,uint64_t(getpagesize()));
    const auto full=ncprefill::charged(*lf,uint64_t(getpagesize()));
    const uint64_t initial=uint64_t([owner.dev currentAllocatedSize]);
    const uint64_t recommended=std::min(owner.effective_ws_bytes(),uint64_t([owner.dev recommendedMaxWorkingSetSize]));
    const auto plan=(small&&full)?ncprefill::static_plan(P,initial,old_slot,owner_lazy,*small,*full,cap,recommended,reserve):std::nullopt;
    if(!plan){err="P1 all-four+P bank capacity denied";return {};}
    auto out=std::make_unique<P1StaticCandidate>();out->plan=*plan;
    auto admitted=[&](){return ncprefill::actual_static_admitted(*plan,uint64_t([owner.dev currentAllocatedSize]));};
    // Owner remains the original full bank while all three child private T16
    // banks are built. Thus no eager complete child scratch allocation.
    for(unsigned i=0;i<3;i++){
        out->children[i]=owner.make_execution_slot(err,true,cap,reserve);
        if(!out->children[i]||!admitted()){if(err.empty())err="P1 child plan failed";return {};}
        for(unsigned j=0;j<i;j++){
            if(!out->children[i]->audit_execution_slot(*out->children[j],err)||
               !out->children[j]->audit_execution_slot(*out->children[i],err))return {};
        }
    }
    auto& allocator=*out->children[0];
    out->banks[0]=owner.p1_complete_owner_bank0(allocator,*plan);
    if(!out->banks[0]||!admitted()){err="P1 existing owner bank0 capture failed";return {};}
    auto exclusions=[&](){
        auto all=owner.p1_storage_inventory();
        auto append=[&](const ncprefill::Inventory& i){all.insert(all.end(),i.begin(),i.end());};
        for(auto& e:out->children)append(e->p1_storage_inventory());
        for(auto& b:out->banks)if(b)append(b->inventory());
        if(out->owner_small)append(out->owner_small->inventory());
        return all;
    };
    out->owner_small=allocator.make_p1_row_bank_candidate(ncprefill::kPrivateRows,exclusions(),cap,reserve);
    if(!out->owner_small||!admitted()){err="P1 owner private small allocation failed";return {};}
    for(unsigned i=1;i<P;i++){
        out->banks[i]=allocator.make_p1_row_bank_candidate(owner.TMAX,exclusions(),cap,reserve);
        if(!out->banks[i]||!admitted()){err="P1 extra full row bank allocation failed";return {};}
    }
    auto& r=out->registry;
    r.owner=uint64_t(reinterpret_cast<uintptr_t>(&owner));
    r.immutable=owner.p1_weight_inventory();r.proxy_enabled=owner.PROXY_DVOCAB!=nil;
    // No dispatcher, head cohort or Vision encoder. The only extra actual
    // retained initialization allocation was captured by the standalone probe.
    // Do NOT reuse this assertion for active native service integration.
    r.global_mutable=owner.p1_retained_init;
    r.global_inventory_complete=true;
    size_t j=0;
    if(owner.kc.size()!=r.dsa_layers.size())return {};
    for(const auto& [lid,b]:owner.kc){(void)b;r.dsa_layers[j++]=uint32_t(lid);}
    const auto perm=owner.p1_permanent_capture();
    if(!perm){err="P1 owner permanent capture failed";return {};}
    r.slots[0]={0,r.owner,0,0,ncprefill::record(*out->owner_small),*perm,
        owner.p1_permanent_geometry(),r.immutable};
    for(unsigned i=1;i<4;i++){
        const auto rec=out->children[i-1]->p1_capture_small_slot(i,0,0);
        if(!rec){err="P1 actual sibling capture failed";return {};}
        r.slots[i]=*rec;
    }
    std::array<uint64_t,4> bank_ids{};
    for(unsigned i=0;i<P;i++){
        r.large[i]=ncprefill::record(*out->banks[i]);bank_ids[i]=r.large[i]->identity;
    }
    out->pool=std::make_unique<p1::Pool>(bank_ids,P);
    if(!ncprefill::audit_registry(r,*out->pool)||!admitted()){
        err="P1 full physical slot+unused bank registry denied";return {};
    }
    auto poison=[&](){
        owner.p1_native_poisoned=true;for(auto& c:out->children)c->p1_native_poisoned=true;
        out->poisoned=true;out->ready=false;
    };
    if(!owner.p1_install_owner_small(*out->banks[0],*out->owner_small,r,*out->pool,*plan)){
        err="P1 owner transition denied";
        if(owner.p1_native_poisoned){poison();return out;} // retain both owner banks and all children
        return {};
    }
    // Post transition actual recapture all four slots; no synthetic owner.
    for(unsigned i=0;i<4;i++){
        auto& e=i?*out->children[i-1]:owner;
        const auto rec=e.p1_capture_small_slot(i,0,0);
        if(!rec){poison();err="P1 post-transition slot capture failed";return out;}
        const auto old=ncprefill::permanent_inventory(r.slots[i].permanent,r.slots[i].geometry,r.dsa_layers);
        const auto now=ncprefill::permanent_inventory(rec->permanent,rec->geometry,r.dsa_layers);
        if(!old||!now||*old!=*now||r.slots[i].small!=rec->small||
           r.slots[i].weights!=rec->weights||r.slots[i].geometry!=rec->geometry){
            poison();err="P1 post-transition permanent/weight/bank mismatch";return out;
        }
        r.slots[i]=*rec;
    }
    if(!ncprefill::audit_registry(r,*out->pool)||!admitted()){
        poison();err="P1 post-transition full registry/capacity failed";return out;
    }
    out->ready=true;return out; // allocation only. No inference permission.
}
#if defined(NC_EXPERIMENTAL_PREFILL_BORROW) && defined(NC_EXPERIMENTAL_PREFILL_GLOBALS)
// Typed actual Metal VA global inventory. Only the existing coordinator's
// head_x/head_y are private: do not call contents on an opaque buffer.
// The active service caller is NOT connected in this increment.
static std::optional<ncprefill::GpuBuffer> p1_gpu_buffer(id<MTLBuffer> b,id<MTLDevice> device){
    if(!b||!device||[b device]!=device)return {};
    if(@available(macOS 13.0,*)){
        const auto s=[b storageMode];
        if(s!=MTLStorageModeShared&&s!=MTLStorageModePrivate)return {};
        ncprefill::GpuBuffer r{reinterpret_cast<uintptr_t>((__bridge const void*)b),
          s==MTLStorageModeShared?reinterpret_cast<uintptr_t>([b contents]):0,
          reinterpret_cast<uintptr_t>((__bridge const void*)device),uint64_t([b gpuAddress]),
          uint64_t([b length]),uint64_t([b allocatedSize]),
          s==MTLStorageModeShared?ncprefill::Storage::Shared:ncprefill::Storage::Private};
        if(!ncprefill::valid_gpu(r))return {};
        return r;
    }
    return {};
}
struct P1ActiveGlobals {
    ncprefill::GlobalGpuInventory inventory;
    std::vector<id<MTLBuffer>> shared_handles; // exact static bundle kept strong
    id<MTLBuffer> head_x=nil,head_y=nil;
    id<MTLCommandQueue> head_q=nil;
    id<MTLDevice> device=nil;
    ncslot::VisionRetained* vision_pool=nullptr;
    // Single existing Q8 coordinator thread exclusively owns these fields.
    // Other workers never read or mutate; dynamic shrink requires separate
    // authenticated quiescence receipt under existing controller.
    bool head_active=false,poison=false;
    uint64_t last_head_sequence=0;
    ncprefill::VisionBudgetSnapshot vision_snapshot()const{
        auto v=inventory.vision;
        if(!vision_pool||reinterpret_cast<uintptr_t>(vision_pool)!=v.pool){v.pool=0;v.retained=UINT64_MAX;return v;}
        v.retained=vision_pool->used();return v;
    }
    bool actual_capture_matches(const ncprefill::Registry& registry,const p1::Pool& pool,bool initial=false)const{
        if(!vision_pool||!device||!head_q||[head_q device]!=device||shared_handles.size()!=inventory.shared.size())return false;
        auto rec=inventory;rec.vision=vision_snapshot();
        if(!ncprefill::audit_global(registry,pool,rec,initial)||
           p1_gpu_buffer(head_x,device)!=std::optional(rec.head_x)||p1_gpu_buffer(head_y,device)!=std::optional(rec.head_y)||
           reinterpret_cast<uintptr_t>((__bridge const void*)head_q)!=rec.head_queue)return false;
        for(size_t i=0;i<shared_handles.size();i++)
            if(p1_gpu_buffer(shared_handles[i],device)!=std::optional(rec.shared[i]))return false;
        return true;
    }
};
// Must be called after original Q8 head buffers are actually allocated and
// before any worker/calibration/staging starts. Preserve existing head queue,
// CPU Vision retained-budget pool and complete static candidate (no duplicate).
[[maybe_unused]] static std::unique_ptr<P1ActiveGlobals> p1_capture_active_globals(
    Engine& owner,P1StaticCandidate& candidate,id<MTLCommandQueue> q,id<MTLBuffer> x,id<MTLBuffer> y,
    const NcPixtralSource* vision,const ncslot::VisionBackendConfig& vb,bool staged,
    ncslot::VisionRetained& retained,uint64_t budget,uint64_t cap){
    if(!candidate.ready||candidate.poisoned||!owner.p1_allocation_only||owner.p1_native_poisoned||
       !q||[q device]!=owner.dev||!vision||!vision->ready()||!vision->q8()||!vb.cpu||!staged||
       !candidate.pool||retained.used()!=0||cap!=85*ncslot::GIB)return {};
    auto exp=ncprefill::frozen_shared_inventory(candidate.registry,*candidate.pool);
    if(!exp)return {};
    auto out=std::make_unique<P1ActiveGlobals>();
    out->device=owner.dev;out->head_q=q;out->head_x=x;out->head_y=y;out->vision_pool=&retained;
    auto& g=out->inventory;g.device=reinterpret_cast<uintptr_t>((__bridge const void*)owner.dev);
    g.head_queue=reinterpret_cast<uintptr_t>((__bridge const void*)q);
    const auto gx=p1_gpu_buffer(x,owner.dev),gy=p1_gpu_buffer(y,owner.dev);
    if(!gx||!gy)return {};
    g.head_x=*gx;g.head_y=*gy;
    g.vision={reinterpret_cast<uintptr_t>(&retained),budget,retained.used(),vb.cpu,staged,vision->q8()};
    for(const auto& identity:*exp){
        id<MTLBuffer> b=(__bridge id<MTLBuffer>)(reinterpret_cast<const void*>(identity.object));
        const auto r=p1_gpu_buffer(b,owner.dev);
        if(!r||Engine::p1_identity(b)!=identity)return {};
        out->shared_handles.push_back(b);g.shared.push_back(*r);
    }
    const uint64_t limit=std::min({cap,owner.effective_ws_bytes(),uint64_t([owner.dev recommendedMaxWorkingSetSize])});
    if(!out->actual_capture_matches(candidate.registry,*candidate.pool,true)||
       !ncprefill::cap_with_global(uint64_t([owner.dev currentAllocatedSize]),limit,g.vision))return {};
    return out; // dormant, no inference permission
}
// Lifetime/fence capture for ONE existing serial Q8 coordinator batch.
// The actual original gather/project/scatter commands must call record() at
// each completed CB. Local-head groups retain their own existing row semantics.
struct P1NativeHeadFence {
    P1ActiveGlobals* global=nullptr;
    ncprefill::HeadFenceProof proof;
    std::array<id<MTLCommandBuffer>,12> strong_cb{};
    bool owns=false;
    P1NativeHeadFence()=default;
    P1NativeHeadFence(const P1NativeHeadFence&)=delete;
    P1NativeHeadFence& operator=(const P1NativeHeadFence&)=delete;
    ~P1NativeHeadFence(){if(owns){if(global)global->poison=true;fprintf(stderr,"P1 unresolved Q8 head fence\n");fflush(nullptr);std::_Exit(5);}}
    bool begin(P1ActiveGlobals& g,uint64_t sequence,const std::vector<ncprefill::HeadGroup>& groups){
        if(owns||g.poison||g.head_active||sequence<=g.last_head_sequence||
            p1_gpu_buffer(g.head_x,g.device)!=std::optional(g.inventory.head_x)||
            p1_gpu_buffer(g.head_y,g.device)!=std::optional(g.inventory.head_y)||
            !proof.begin(sequence,g.inventory.head_queue,g.inventory.head_x,g.inventory.head_y,groups))return false;
        global=&g;owns=true;g.head_active=true;
        return true;
    }
    bool record(unsigned group,ncprefill::HeadStage stage,id<MTLCommandBuffer> cb,uint32_t rows,
          id<MTLBuffer> actual_x,id<MTLBuffer> actual_y){
        auto fail=[&](){if(global)global->poison=true;return false;};
        if(!owns||!global||global->poison||!cb||[cb status]!=MTLCommandBufferStatusCompleted||
           [cb error]||[cb commandQueue]!=global->head_q||proof.events()>=strong_cb.size())return fail();
        if(actual_x&&(actual_x!=global->head_x||p1_gpu_buffer(actual_x,global->device)!=std::optional(global->inventory.head_x)))return fail();
        if(actual_y&&(actual_y!=global->head_y||p1_gpu_buffer(actual_y,global->device)!=std::optional(global->inventory.head_y)))return fail();
        const auto ix=reinterpret_cast<uintptr_t>((__bridge const void*)actual_x);
        const auto iy=reinterpret_cast<uintptr_t>((__bridge const void*)actual_y);
        const auto cbid=reinterpret_cast<uintptr_t>((__bridge const void*)cb);
        const auto n=proof.events();
        if(!proof.record(proof.sequence(),{group,stage,cbid,global->inventory.head_queue,p1::Fence::Complete,rows,ix,iy}))return fail();
        strong_cb[n]=cb;return true;
    }
    bool finish(){
        if(!owns||!global||global->poison||!proof.complete())return false;
        for(unsigned i=0;i<proof.events();i++)
            if(!strong_cb[i]||[strong_cb[i] status]!=MTLCommandBufferStatusCompleted||
               [strong_cb[i] error]||[strong_cb[i] commandQueue]!=global->head_q){global->poison=true;return false;}
        if(p1_gpu_buffer(global->head_x,global->device)!=std::optional(global->inventory.head_x)||
           p1_gpu_buffer(global->head_y,global->device)!=std::optional(global->inventory.head_y)){
            global->poison=true;return false;
        }
        for(auto& cb:strong_cb)cb=nil;
        global->last_head_sequence=proof.sequence();global->head_active=false;owns=false;return true;
    }
};
// Evidence-only CPU Vision budget receipt. The first original probe callback
// sees actual remaining allowance computed by existing VisionRetained;
// later actual prepared payload proves bytes owned after CPU work joined.
// No replacement counters/staging worker/request scheduling.
[[maybe_unused]] static bool p1_begin_cpu_vision_receipt(P1ActiveGlobals& g,ncprefill::VisionStageReceipt& r,
    uint64_t rid,uint64_t original_available){
    if(!g.vision_pool||!original_available||original_available>g.inventory.vision.budget)return false;
    auto snapshot=g.vision_snapshot();
    const auto at_budget_read=snapshot.budget-original_available;
    if(snapshot.retained>at_budget_read)return false; // only releases allowed while this sole stage starts
    snapshot.retained=at_budget_read;
    return r.begin(snapshot,rid,original_available);
}
[[maybe_unused]] static bool p1_complete_cpu_vision_receipt(P1ActiveGlobals& g,ncprefill::VisionStageReceipt& r,
    const ncslot::PreparedCpuVision& prepared,bool synchronous_encoder_returned){
    uint64_t bytes=0;
    for(const auto& s:prepared.spans){
        if(!s.count||s.count!=s.rows.size()/3072||s.rows.size()!=uint64_t(s.count)*3072||
           !ncslot::add(bytes,s.rows.size()*sizeof(uint16_t),bytes))return false;
    }
    return r.finish(g.vision_snapshot(),prepared.rid,prepared.lease.bytes(),bytes,synchronous_encoder_returned);
}
// Dormant wrapper around the ONE existing synchronous prepare_cpu_vision
// path. Captures the real first probe allowance and returned PreparedCpuVision
// rather than accepting a caller-declared copied embedding count.
[[maybe_unused]] static std::unique_ptr<ncslot::PreparedCpuVision> p1_prepare_cpu_vision_observed(
    P1ActiveGlobals& g,ncprefill::VisionStageReceipt& receipt,uint64_t rid,
    const std::vector<int>& ids,const std::vector<std::string>& paths,uint32_t ctx,
    const ncslot::CpuVisionProbe& probe,const ncslot::CpuVisionEncode& encode,
    const std::function<bool()>& stopped,std::string& err){
    if(!g.vision_pool||!ncprefill::valid_vision(g.vision_snapshot())||receipt.rid||!rid){
        err="P1 CPU Vision observed stage invalid";return {};
    }
    auto result=ncslot::prepare_cpu_vision(rid,ids,paths,ctx,*g.vision_pool,g.inventory.vision.budget,
        [&](const std::string& path,uint64_t original_available,ncslot::CpuVisionPlan& plan,std::string& why){
            if(!receipt.rid&&!p1_begin_cpu_vision_receipt(g,receipt,rid,original_available)){
                why="P1 CPU Vision initial retained allowance failed";return false;
            }
            return probe(path,original_available,plan,why);
        },encode,stopped,err);
    // Actual synchronous helper has returned (its encode callbacks must join
    // CPU workers on success and failure). No GPU or second Vision pool.
    if(result){
        if(!p1_complete_cpu_vision_receipt(g,receipt,*result,true)){
            err="P1 CPU Vision retained receipt failed";return {}; // result RAII releases actual lease
        }
    }else if(receipt.rid&&!receipt.cancel_joined(g.vision_snapshot(),rid,true)){
        err="P1 CPU Vision cancellation receipt failed";
    }
    return result;
}
#endif
// Receipts use process-local native object IDs and actual MTL lengths, not
// physical residency. No inference, serving, shared Vision or coordinator.
static void p1_emit_inventory(const char* role,unsigned index,const ncprefill::Inventory& list) {
    uint64_t bytes=0,driver=0;
    for(const auto& i:list){
        id<MTLBuffer> b=(__bridge id<MTLBuffer>)(reinterpret_cast<const void*>(i.object));
        const uint64_t alloc=uint64_t([b allocatedSize]);
        if(!b||Engine::p1_identity(b)!=i||!ncslot::add(bytes,i.bytes,bytes)||!ncslot::add(driver,alloc,driver)){
            fprintf(stderr,"P1 inventory recapture/overflow\n");std::_Exit(5);
        }
        fprintf(stdout,"P1_BUFFER role=%s index=%u object=%llu bytes=%llu driver_allocated=%llu\n",
            role,index,(unsigned long long)i.object,(unsigned long long)i.bytes,(unsigned long long)alloc);
    }
    fprintf(stdout,"P1_INVENTORY role=%s index=%u count=%zu bytes=%llu driver_allocated_sum=%llu\n",
        role,index,list.size(),(unsigned long long)bytes,(unsigned long long)driver);
}
// A prior initialization staging buffer may be retained exclusively by the
// original residency set (nb registers base_buf). Admit only that exact real
// object, not a caller claim or an unenumerated opaque allocation.
static bool p1_capture_init_extras(Engine& owner){
    if(@available(macOS 15.0,*)){
        if(!owner.resset||!ncprefill::valid(owner.p1_init_staging)||
           owner.p1_init_staging.bytes!=size_t(16384)*4||!owner.p1_retained_init.empty())return false;
        const auto known=owner.p1_storage_inventory();
        for(id<MTLAllocation> a in [owner.resset allAllocations]){
            const auto obj=reinterpret_cast<uintptr_t>((__bridge const void*)a);
            if(std::any_of(known.begin(),known.end(),[&](auto i){return i.object==obj;}))continue;
            if(obj!=owner.p1_init_staging.object||![a conformsToProtocol:@protocol(MTLBuffer)])return false;
            auto identity=Engine::p1_identity((id<MTLBuffer>)a);
            if(identity!=owner.p1_init_staging||!ncprefill::audit({identity},known)||!owner.p1_retained_init.empty())return false;
            owner.p1_retained_init.push_back(identity);
        }
        return true;
    }
    return false;
}
static bool p1_emit_residency(const char* phase,Engine& e,unsigned slot) {
    if(@available(macOS 15.0,*)){
        if(!e.resset){
            fprintf(stdout,"P1_RESIDENCY phase=%s slot=%u none=1\n",phase,slot);
            return slot!=0;
        }
        ncprefill::ObjectIDs ids;
        uint64_t sum=0;
        for(id<MTLAllocation> b in [e.resset allAllocations]){
            auto obj=reinterpret_cast<uintptr_t>((__bridge const void*)b);
            auto bytes=uint64_t([b allocatedSize]);
            ids.push_back(obj);
            if(!bytes||!ncslot::add(sum,bytes,sum))return false;
            fprintf(stdout,"P1_RESIDENT_OBJECT phase=%s slot=%u object=%llu allocated=%llu\n",
                phase,slot,(unsigned long long)obj,(unsigned long long)bytes);
        }
        if(!ncprefill::sorted_unique(ids)||ids.size()!=[e.resset allocationCount])return false;
        fprintf(stdout,"P1_RESIDENCY phase=%s slot=%u count=%zu object_allocated_sum=%llu set_allocated=%llu\n",
            phase,slot,ids.size(),(unsigned long long)sum,(unsigned long long)[e.resset allocatedSize]);
        return slot==0;
    }
    return false;
}
// Exact known shard geometry and original official metallib. Large model
// SHA identity is supervisor-pinned from prior receipts; this entry never rereads
// 50+ GiB to manufacture a cold-cache effect before allocation measurement.
static bool p1_probe_files(const ncprefill::ProbeArgs& a){
    const auto second=ncprefill::probe_second_shard(a.model);if(!second)return false;
    auto exact_size=[](const std::string& f,uint64_t n){
        std::error_code ec;
        return std::filesystem::is_regular_file(f,ec)&&!ec&&std::filesystem::file_size(f,ec)==n&&!ec;
    };
    if(!exact_size(a.model,ncprefill::kProbeShard1Bytes)||!exact_size(*second,ncprefill::kProbeShard2Bytes)||
       !exact_size(a.spec,ncprefill::kProbeDmtpBytes))return false;
    std::ifstream lib(a.metallib,std::ios::binary);if(!lib)return false;
    CC_SHA256_CTX sh;CC_SHA256_Init(&sh);std::array<char,65536> buf{};
    uint64_t bytes=0;
    while(lib.read(buf.data(),buf.size())||lib.gcount()){
        auto n=lib.gcount();bytes+=uint64_t(n);if(bytes>(256ull<<20))return false;
        CC_SHA256_Update(&sh,buf.data(),CC_LONG(n));
    }
    if(!bytes||!lib.eof()||lib.bad())return false;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];CC_SHA256_Final(digest,&sh);
    const char* h="0123456789abcdef";std::string sha;
    for(auto c:digest){sha.push_back(h[c>>4]);sha.push_back(h[c&15]);}
    return sha=="3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba";
}
static int run_p1_allocation_probe(Engine& owner,unsigned count) {
    // DMTP proxy packing used actual synchronous GPU commands in load_mtp.
    // Reject an unknown initialization fence; do not reuse/reset on failure.
    if(owner.E||owner.final_a||!owner.cur_cb||[owner.cur_cb status]!=MTLCommandBufferStatusCompleted||
       [owner.cur_cb error]||!owner.p1_encoder_calls||!owner.mtp_ok||!owner.PROXY_DVOCAB){
        fprintf(stderr,"P1 initialization fence or DMTP proxy unavailable\n");std::_Exit(5);
    }
    const auto init_encoders=owner.p1_encoder_calls;
    fprintf(stdout,"P1_INIT model_and_mtp_completed=1 gpu_encoder_entries=%llu fence_status=%lu\n",
        (unsigned long long)init_encoders,(unsigned long)[owner.cur_cb status]);
    owner.cur_cb=nil; // release completed initialization reference; no GPU operation
    owner.p1_allocation_only=true; // before factory, never re-enable
    const auto before=uint64_t([owner.dev currentAllocatedSize]);
    if(!p1_capture_init_extras(owner)||!p1_emit_residency("before",owner,0)){
        fprintf(stderr,"P1 initialization residency inventory incomplete\n");return 5;
    }
    fprintf(stdout,"P1_BEGIN bank_count=%u slots=4 ctx=262144 tmax=2048 cap_gib=85 reserve_gib=10 history_rows=8 device_bytes=%llu\n",
        count,(unsigned long long)before);
    fflush(stdout);
    std::string err;
    auto candidate=build_p1_static_candidate(owner,count,85*ncslot::GIB,10*ncslot::GIB,err);
    if(!candidate||candidate->poisoned||!candidate->ready){
        fprintf(stderr,"P1_ALLOC_FAIL poisoned=%d reason=%s\n",
            candidate&&candidate->poisoned,err.empty()?"candidate rejected":err.c_str());
        fflush(nullptr);std::_Exit(5); // retain poisoned bundle to isolated process teardown
    }
    const auto& p=candidate->plan;
    fprintf(stdout,"P1_PLAN initial=%llu private_per_slot=%llu small=%llu full=%llu owner_lazy=%llu incremental=%llu total_with_reserve=%llu limit=%llu reserve=%llu\n",
        (unsigned long long)p.initial,(unsigned long long)p.private_slot,(unsigned long long)p.small,
        (unsigned long long)p.full,(unsigned long long)p.owner_lazy,(unsigned long long)p.incremental,
        (unsigned long long)p.total,(unsigned long long)p.limit,(unsigned long long)p.reserve);
    auto fail=[&](){fprintf(stderr,"P1_ALLOC_FAIL post-capture/encoder invariant\n");fflush(nullptr);std::_Exit(5);};
    if(!owner.p1_allocation_only||owner.p1_encoder_calls!=init_encoders||owner.cur_cb||owner.E||
       !ncprefill::audit_registry(candidate->registry,*candidate->pool))fail();
    p1_emit_inventory("shared",0,candidate->registry.immutable);
    p1_emit_inventory("retained_init",0,candidate->registry.global_mutable);
    for(unsigned i=0;i<4;i++){
        auto& e=i?*candidate->children[i-1]:owner;
        const auto& r=candidate->registry.slots[i];
        const auto perm=ncprefill::permanent_inventory(r.permanent,r.geometry,candidate->registry.dsa_layers);
        if(!perm||!e.p1_allocation_only||e.E||e.cur_cb||(!i?false:e.p1_encoder_calls!=0)||
           !p1_emit_residency("after",e,i))fail();
        p1_emit_inventory("slot_private",i,*perm);
        p1_emit_inventory("slot_small",i,r.small.inventory());
    }
    for(unsigned i=0;i<count;i++){
        if(!candidate->banks[i]||!candidate->registry.large[i]||
           !ncprefill::recapture(*candidate->banks[i],{},Engine::p1_identity))fail();
        p1_emit_inventory("full_bank",i,candidate->registry.large[i]->inventory());
    }
    const auto after=uint64_t([owner.dev currentAllocatedSize]);
    if(!ncprefill::actual_static_admitted(p,after))fail();
    fprintf(stdout,"P1_ALLOC_OK banks=%u slots=4 device_before=%llu device_after=%llu init_encoder_entries=%llu after_init_encoder_entries=0 physical_reclaim=NOT_VERIFIED inference=NOT_VERIFIED vision=NOT_VERIFIED\n",
        count,(unsigned long long)before,(unsigned long long)after,(unsigned long long)init_encoders);
    fflush(stdout);
    return 0; // strong bundle retained through final receipt; no inference fallback
}
#endif
// micro-benchmark of one weight matrix: M tokens, `iters` back-to-back launches, GPU time from the command buffer
// dispatch overhead probe: N dependent tiny dispatches (each reads and writes the same buffer, so hazard tracking serializes)
static void bench_dispatch(Engine& eng, int n) {
    for (int rep = 0; rep < 3; ++rep) {
        id<MTLCommandBuffer> cb = [eng.q commandBuffer];
        eng.E = [cb computeCommandEncoder];
        for (int i = 0; i < n; ++i) {
            [eng.E setComputePipelineState:eng.P("nc_relu2")];
            [eng.E setBuffer:eng.X offset:0 atIndex:0];
            [eng.E setBuffer:eng.X offset:0 atIndex:1];
            [eng.E dispatchThreads:MTLSizeMake(3072, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [eng.E endEncoding];
        eng.E = nil;
        [cb commit];
        [cb waitUntilCompleted];
        printf("dispatch-chain %d dependent tiny dispatches: %.3f ms (%.2f us each)\n", n, ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3,
               ([cb GPUEndTime] - [cb GPUStartTime]) * 1e6 / n);
    }
}

// X0: isolated same-slot target forward, no service, speculation or route override.
static int bench_x0_forward_r8(Engine& eng) {
    const bool profile = getenv("NC_PROF") != nullptr;
    if (profile && !eng.prof) {
        fprintf(stderr, "X0: Metal stage timestamp counters unavailable\n"); return 2;
    }
    if (!eng.is_gguf || eng.maxctx != 4096 || eng.TMAX != 256 || eng.fuse_max_t != 8 ||
        eng.gemm_min_m != 16 || eng.max_blocks != 1000 || eng.conc || eng.spec_rows ||
        !eng.use_mps || !eng.use_mpp || eng.use_dense_mpp || eng.skip_e || eng.skip_g ||
        eng.skip_a || eng.skip_m || eng.skip_h || eng.skm || eng.force_ts || eng.fix_exp || !eng.fused_moe || !eng.s1gen) {
        fprintf(stderr, "X0: requires unchanged full GGUF native routes and >=32 context\n"); return 2;
    }
    const char* mode=getenv("NC_R8_XSV_NT8");
    const bool candidate=mode && !strcmp(mode,"1");
    const char* km=getenv("NC_R8_K0_MASK");
    const unsigned k0=km?unsigned(km[0]-'0'):0u;
    if(k0 && (!candidate || eng.r8_runtime_msl_text.empty() || eng.fr1!=4 || eng.fr2!=2)){fprintf(stderr,"K0 requires exact XSV runtime GGUF R4/R2\n");return 2;}
    if(candidate) {
        if(eng.all_exp_repacked || !eng.is_gguf){fprintf(stderr,"R8 XSV model codec unsupported\n");return 2;}
        for(const auto& fl:eng.flayers) {
            if(!fl.has_ffn)continue;
            if(fl.is_dense_ffn){
                if(fl.ffn_w1.code!=MC_Q8_0||fl.ffn_w2.fwht||fl.ffn_w1.rows!=12288||fl.ffn_w1.cols!=3072||fl.ffn_w2.rows!=3072||fl.ffn_w2.cols!=12288){fprintf(stderr,"R8 XSV dense codec/shape unsupported\n");return 2;}
            }else{
                if(fl.mslot<0||size_t(fl.mslot)>=eng.moe_w1_code.size()||size_t(fl.mslot)>=eng.moe_w2_code.size()||
                   fl.sh_w1.code!=MC_Q8_0||fl.sh_w2.code!=MC_Q8_0||fl.sh_w1.rows!=4096||fl.sh_w1.cols!=3072||fl.sh_w2.rows!=3072||fl.sh_w2.cols!=4096){fprintf(stderr,"R8 XSV shared expert unsupported\n");return 2;}
                for(auto code:{eng.moe_w1_code[size_t(fl.mslot)],eng.moe_w2_code[size_t(fl.mslot)]})
                    if(code!=MC_IQ3_XXS&&code!=MC_IQ3_S){fprintf(stderr,"R8 XSV expert codec unsupported\n");return 2;}
            }
        }
        // No production path can set this flag. Old prefix stays off so
        // baseline and candidate have identical prefix/state preparation.
        for(const char* k:{"nc_gemv_q8_0_8","nc_gemv_gguf_xsv8","nc_multi_gemv6_gguf_xsv8","nc_route2_dedup_xsv8","nc_moe_fused_dedup_xsv8_iq3xxs","nc_moe_fused_dedup_xsv8_iq3s"})
            if(!eng.P(k)){fprintf(stderr,"R8 XSV shader unavailable\n");return 2;}
        if(k0&1u)for(const char* k:{"nc_moe_fused_dedup_xsv8_canonical_iq3xxs","nc_moe_fused_dedup_xsv8_canonical_iq3s"})if(!eng.P(k))return 2;
        if(k0&2u)for(unsigned t=1;t<=8;++t){
            if(!eng.P(eng.k0_q8_name(t))||!eng.P(eng.k0_gguf_name(t))||!eng.P(eng.k0_multi_name(t)))return 2;
            for(bool iq3s:{false,true}){if(!eng.P(eng.k0_moe_name(t,false,iq3s)))return 2;
                if((k0&1u)&&!eng.P(eng.k0_moe_name(t,true,iq3s)))return 2;}
        }
    }
    const char* f1=getenv("NC_R81_F1_Q8_MULTI");
    if(f1){
        if(k0!=7u||!candidate||eng.r8_runtime_msl_text.empty())return 2;
        for(unsigned m=1;m<=8;m++)if(!eng.P(eng.k0_f1_multi_name(m))){
            fprintf(stderr,"K0 F1 dedicated width pipeline unavailable\n");return 2;
        }
        eng.r81_f1_probe=true;eng.r81_f1_q8_multi=!strcmp(f1,"1");
        eng.r81_f1_eligible=eng.r81_f1_take=eng.r81_f1_mixed=eng.r81_f1_guard_fallback=0;
        printf("R81_F1_META arm=%s k0_mask=7 exact_width=1 q8_only=1 no_math_change=1\n",f1);
    }
    const Tensor& head = eng.t_lm_head;
    if (head.code != MC_Q8_0 || head.rows != 262144 || head.cols != 3072) {
        fprintf(stderr, "X0: expected genuine Nano Q8_0 head 262144x3072\n"); return 2;
    }
    constexpr unsigned prefix[] = {1,100,200,300,400,500,600,700};
    constexpr unsigned targets[] = {900,1100,1300,1500,1700,1900,2100,2300};
    constexpr unsigned vocab = 262144;
    const unsigned iters = profile ? 1 : 200;
    const unsigned warmup = 4;
    std::vector<float> first[8];
    std::vector<float> sequential_ref(8u * vocab);
    auto digest=[](const void* p,size_t bytes){
        unsigned char d[CC_SHA256_DIGEST_LENGTH];CC_SHA256(p,CC_LONG(bytes),d);
        const char*h="0123456789abcdef";std::string s;
        for(auto v:d){s.push_back(h[v>>4]);s.push_back(h[v&15]);}return s;};
    std::array<std::string,8> seq_logits_sha{},seq_argmax_sha{};
    uint64_t logical_head_bytes = uint64_t(head.rows) * (head.cols / 32u) * 34u;
    printf("X0_META mode=%s prefix=8 max_t=8 actual_pos0=8 runtime_msl=%u xsv_nt8=%u iters=%u warmup=%u head_q8_logical_bytes_per_forward=%llu "
           "ctx=%u fuse_max=%u gemm_min=%u mps_min=%u\n",
           profile ? "stage-profile" : "timing",unsigned(!eng.r8_runtime_msl_text.empty()),unsigned(candidate),iters,warmup,(unsigned long long)logical_head_bytes,
           eng.maxctx,eng.fuse_max_t,eng.gemm_min_m,eng.mps_min_m);
    if(km)printf("R8_K0_META mask=%u canonical_w2=%u exact_width=%u nsplit32=%u scope=target_only\n",k0,unsigned(bool(k0&1u)),unsigned(bool(k0&2u)),unsigned(bool(k0&4u)));

    // Golden T=1 sequence, with exactly the same IDs/positions and prefix state.
    eng.reset();
    memcpy([eng.IDS contents],prefix,sizeof(prefix));
    eng.run(8,0,0,0,false);
    for (unsigned i=0; i<8; ++i) {
        memcpy([eng.IDS contents],targets+i,sizeof(unsigned));
        eng.run(1,8+i,0,1,true);
        memcpy(sequential_ref.data()+i*vocab,[eng.LOGITS contents],vocab*sizeof(float));
        const float* row=sequential_ref.data()+i*vocab;
        if(!std::all_of(row,row+vocab,[](float v){return std::isfinite(v);}))return 2;
        const uint32_t id=uint32_t(std::max_element(row,row+vocab)-row);
        seq_logits_sha[i]=digest(row,vocab*sizeof(float));seq_argmax_sha[i]=digest(&id,sizeof(id));
        printf("X0_SEQ_FINGERPRINT row=%u logits_sha256=%s argmax_sha256=%s\n",i,seq_logits_sha[i].c_str(),seq_argmax_sha[i].c_str());
    }

    // Rotate cell order by round to balance transient cache/thermal order. Rebuild
    // the same short prefix outside the timed window; its KV positions overwrite
    // exactly context 0..7, and Engine::reset clears recurrent GDP state.
    bool k0_exact=true;
    for (unsigned rep=0; rep<warmup+iters; ++rep) {
        for (unsigned lane=0; lane<8; ++lane) {
            const unsigned t=1+(lane+rep)%8;
            eng.rid_trace=0;
            eng.reset();
            memcpy([eng.IDS contents],prefix,sizeof(prefix));
            eng.xsv_nt8=false;eng.k0_mask=0;eng.run(8,0,0,0,false);
            eng.xsv_nt8=candidate;eng.k0_mask=k0;
            if(candidate)memset([eng.SMMETA contents],0,[eng.SMMETA length]);
            memcpy([eng.IDS contents],targets,t*sizeof(unsigned));
            eng.pagg.clear(); eng.rid_trace_count=0;
            eng.rid_trace=rep>=warmup ? 1+rep*8+lane : 0;
            eng.rid_phase="x0_forward";
            const double host0=now_s();
            const double wait=eng.run(t,8,0,t,true);
            const double host_elapsed=now_s()-host0;
            eng.rid_trace=0;
            if(candidate && ((const uint32_t*)[eng.SMMETA contents])[1]){fprintf(stderr,"R8 XSV invalid route, refusing output\n");return 2;}
            if (rep>=warmup) {
                printf("X0_SAMPLE rid=%u t=%u rep=%u host_total_ms=%.8f host_commit_wait_ms=%.8f\n",
                       1+rep*8+lane,t,rep-warmup,host_elapsed*1000,wait*1000);
                if (profile) {
                    for (const auto& e: eng.pagg)
                        printf("X0_KERNEL t=%u name=%s calls=%d total_ms=%.8f\n",
                               t,e.first.c_str(),e.second.first,e.second.second*1000);
                }
            }
            if (rep==warmup || rep==warmup+iters-1) {
                const float* logits=static_cast<const float*>([eng.LOGITS contents]);
                const unsigned n=t*vocab;
                if (rep==warmup) first[t-1].assign(logits,logits+n);
                const bool repeat_equal=!memcmp(first[t-1].data(),logits,n*sizeof(float));
                unsigned bit_diffs=0, nonfinite=0, argmax_diffs=0; double max_abs=0;
                for (unsigned i=0;i<n;++i) {
                    const float a=sequential_ref[i], b=logits[i];
                    if (!std::isfinite(a) || !std::isfinite(b)) ++nonfinite;
                    else max_abs=std::max(max_abs,std::abs(double(a)-b));
                    if (memcmp(&a,&b,sizeof(float))) ++bit_diffs;
                }
                std::vector<uint32_t> argids;argids.reserve(t);
                for (unsigned row=0;row<t;++row) {
                    const float* a=sequential_ref.data()+row*vocab;
                    const float* b=logits+row*vocab;
                    const auto id=std::max_element(b,b+vocab)-b;argids.push_back(uint32_t(id));
                    if (std::max_element(a,a+vocab)-a != id) ++argmax_diffs;
                }
                printf("X0_PARITY t=%u rep=%u repeat_equal=%u bit_diffs=%u argmax_diffs=%u nonfinite=%u max_abs=%.9g\n",
                       t,rep-warmup,unsigned(repeat_equal),bit_diffs,argmax_diffs,nonfinite,max_abs);
                // Outside the timed host/GPU interval. Bounded full active-row
                // bytes, enabling independent same-binary compiler OFF/ON checks.
                for(unsigned row=0;row<t;++row){
                    const float* a=sequential_ref.data()+size_t(row)*vocab;
                    const float* b=logits+size_t(row)*vocab;
                    unsigned row_bits=0,row_nonfinite=0;double row_max=0;
                    for(unsigned i=0;i<vocab;++i){
                        if(!std::isfinite(a[i])||!std::isfinite(b[i]))++row_nonfinite;
                        else row_max=std::max(row_max,std::abs(double(a[i])-b[i]));
                        if(memcmp(a+i,b+i,sizeof(float)))++row_bits;
                    }
                    printf("X0_ROW_FINGERPRINT t=%u rep=%u row=%u logits_sha256=%s argmax_sha256=%s ref_logits_sha256=%s ref_argmax_sha256=%s bit_diffs=%u nonfinite=%u max_abs=%.9g\n",
                           t,rep-warmup,row,digest(b,vocab*sizeof(float)).c_str(),digest(&argids[row],sizeof(uint32_t)).c_str(),
                           seq_logits_sha[row].c_str(),seq_argmax_sha[row].c_str(),row_bits,row_nonfinite,row_max);
                }
                printf("X0_FINGERPRINT t=%u rep=%u logits_sha256=%s argmax_sha256=%s\n",
                       t,rep-warmup,digest(logits,size_t(n)*sizeof(float)).c_str(),
                       digest(argids.data(),argids.size()*sizeof(uint32_t)).c_str());
                if(km&&bit_diffs)k0_exact=false;
                if (nonfinite || !repeat_equal || argmax_diffs || (!candidate && t==1 && bit_diffs)) return 2;
            }
        }
    }
    fprintf(stderr,"R8_X0_TARGET_FORWARD_COMPLETE timing_only_for_T5_8=1 same_slot_only=1 batch_invariance=NOT_VERIFIED\n");
    if(f1){
        printf("R81_F1_COUNTS arm=%s eligible=%llu dedicated=%llu mixed=%llu guard_fallback=%llu\n",f1,
            (unsigned long long)eng.r81_f1_eligible,(unsigned long long)eng.r81_f1_take,(unsigned long long)eng.r81_f1_mixed,
            (unsigned long long)eng.r81_f1_guard_fallback);
        if(eng.r81_f1_q8_multi&&!eng.r81_f1_take){fprintf(stderr,"R81 F1 unused; no comparison\n");return 2;}
    }
    if(km)fprintf(stderr,"R8_K0_COMPLETE mask=%u exact_sampled_rows=%u full_state=NOT_VERIFIED\n",k0,unsigned(k0_exact));
    return (k0==7u&&!k0_exact)?2:0;
}

static void bench_matrix(Engine& eng, const std::string& name, uint32_t M, int iters) {
    if (name == "dispatch") { bench_dispatch(eng, 1000); return; }
    const Tensor& w = eng.T_(name);
    struct Mode { const char* nm; uint32_t gemm_min; uint32_t bm; };
    const Mode modes[] = {{"gemv", 1u << 30, 0}, {"gemm32", 1, 32}, {"gemm64", 1, 64}};
    for (const Mode& md : modes) {
        eng.gemm_min_m = md.gemm_min;
        eng.force_bm = md.bm;
        double best = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            id<MTLCommandBuffer> cb = [eng.q commandBuffer];
            eng.E = [cb computeCommandEncoder];
            for (int i = 0; i < iters; ++i) eng.gemv(w, eng.XH, 0, w.cols, eng.PROJ, 0, w.rows, M, false);
            [eng.E endEncoding];
            eng.E = nil;
            [cb commit];
            [cb waitUntilCompleted];
            best = std::min(best, ([cb GPUEndTime] - [cb GPUStartTime]) / iters);
        }
        const double macs = double(w.rows) * w.cols * M;
        printf("bench %-48s code %u %ux%u M=%u %-7s %8.3f ms  %7.2f TFLOPS  %7.1f Gweights-decoded/s(if once)\n", name.c_str(), w.code,
               w.rows, w.cols, M, md.nm, best * 1e3, 2 * macs / best / 1e12, double(w.rows) * w.cols / best / 1e9);
    }
    eng.gemm_min_m = 16;
    eng.force_bm = 0;
}

struct PosOut {
    std::vector<int> ids;
    std::vector<float> vals;
    float lse;
};

static PosOut top64(const float* lg) {
    std::vector<int> idx(262144);
    for (int i = 0; i < 262144; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + 64, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    PosOut o;
    float m = lg[idx[0]];
    double s = 0;
    for (int i = 0; i < 262144; ++i) s += std::exp(double(lg[i]) - m);
    o.lse = float(m + std::log(s));
    for (int i = 0; i < 64; ++i) { o.ids.push_back(idx[i]); o.vals.push_back(lg[idx[i]]); }
    return o;
}

}  // namespace

// teacher-forced golden run: for every <id>.tids.bin (n, seq[n], teacher top-64 ids[n][64]) write <id>.bin with, for every
// position, the engine's logsumexp, its own top-64 ids/logits and its logits at the teacher's top-64 ids
#include <dirent.h>
static void run_golden(Engine& eng, const std::string& indir, const std::string& outdir) {
    DIR* d = opendir(indir.c_str());
    if (!d) { fprintf(stderr, "cannot open %s\n", indir.c_str()); return; }
    std::vector<std::string> files;
    while (dirent* e = readdir(d)) {
        std::string nm = e->d_name;
        if (nm.size() > 9 && nm.substr(nm.size() - 9) == ".tids.bin") files.push_back(nm);
    }
    closedir(d);
    std::sort(files.begin(), files.end());
    mkdir(outdir.c_str(), 0755);
    struct Rec { float lse; int ids[64]; float vals[64]; float at[64]; };
    static_assert(sizeof(Rec) == 772, "record layout");
    for (const std::string& fn : files) {
        FILE* f = fopen((indir + "/" + fn).c_str(), "rb");
        int32_t n = 0;
        if (fread(&n, 4, 1, f) != 1) { fclose(f); continue; }
        std::vector<int32_t> seq(n), tids(size_t(n) * 64);
        if (fread(seq.data(), 4, n, f) != size_t(n) || fread(tids.data(), 4, tids.size(), f) != tids.size()) { fclose(f); continue; }
        fclose(f);
        eng.reset();
        std::vector<Rec> out(n);
        const double t0 = now_s();
        for (int pos = 0; pos < n; pos += 8) {
            const uint32_t s = uint32_t(std::min(8, n - pos));
            memcpy([eng.IDS contents], seq.data() + pos, s * 4);
            eng.run(s, uint32_t(pos), 0, s, false);
            const float* lg = (const float*)[eng.LOGITS contents];
            for (uint32_t r = 0; r < s; ++r) {
                const float* l = lg + size_t(r) * 262144;
                Rec& rec = out[pos + r];
                PosOut p = top64(l);
                rec.lse = p.lse;
                for (int k = 0; k < 64; ++k) { rec.ids[k] = p.ids[k]; rec.vals[k] = p.vals[k]; rec.at[k] = l[tids[size_t(pos + r) * 64 + k]]; }
            }
        }
        const std::string id = fn.substr(0, fn.size() - 9);
        FILE* o = fopen((outdir + "/" + id + ".bin").c_str(), "wb");
        fwrite(&n, 4, 1, o);
        fwrite(out.data(), sizeof(Rec), n, o);
        fclose(o);
        fprintf(stderr, "[golden] %s: %d positions in %.1fs\n", id.c_str(), n, now_s() - t0);
    }
}

// speculative (Fast Partial-MTP / DMTP-5) greedy generation: MTP drafter chain + k+1 token verification per round
static void run_spec(Engine& eng, const std::string& name, const std::vector<int>& ids, int gen, uint32_t k, FILE* fo,
                     bool quiet = false, double* round_ms = nullptr) {
    eng.reset();
    const uint32_t saved_fuse = eng.fuse_max_t;
    eng.fuse_max_t = 0;
    const uint32_t n = uint32_t(ids.size());
    const uint32_t first_cell = (n > 1u + eng.mtp_W) ? (n - 1u - eng.mtp_W) : 0u;
    eng.mtp_reset_ring(first_cell);
    uint32_t pos = 0;
    double t0 = now_s();
    while (pos < n) {
        const uint32_t T = std::min<uint32_t>(n - pos, eng.TMAX);
        memcpy([eng.IDS contents], ids.data() + pos, T * 4);
        const bool last = (pos + T == n);
        const uint32_t chunk_end = last ? (pos + T - 1u) : (pos + T);
        const bool need_mtp = (chunk_end > first_cell) || last;
        eng.save_h = need_mtp;
        eng.run(T, pos, last ? T - 1 : 0, last ? 1 : 0, last);
        if (chunk_end > first_cell) {
            const uint32_t run_beg = std::max(pos, first_cell);
            const uint32_t run_end = chunk_end;
            const uint32_t Tm = run_end - run_beg;
            if (Tm > 0u) {
                memcpy([eng.IDSM contents], ids.data() + run_beg + 1u, Tm * 4u);
                const size_t h_off = size_t(run_beg - pos) * 3072u * 4u;
                eng.run_cb([&]() { eng.encode_mtp(Tm, run_beg, eng.HFINP, h_off, true); });
            }
        }
        if (last) eng.run_cb([&]() { eng.copy_rows(eng.HFINP, size_t(T - 1) * 3072 * 4, eng.HROWS, 0, 3072 / 4); });
        pos += T;
    }
    eng.save_h = false;
    eng.fuse_max_t = saved_fuse;
    eng.mtp_begin_request(ids.data(), n);
    std::vector<int> out;
    int cur = ((int*)[eng.OUTTOK contents])[0];
    out.push_back(cur);
    eng.mtp_note_tokens(&cur, 1u);
    const double tp = now_s() - t0;
    fprintf(stderr, "[%s] prefill (main + drafter) %u tokens in %.2fs (%.1f tok/s)\n", name.c_str(), n, tp, n / tp);
    if (eng.prof) eng.pagg.clear();
    uint32_t Lm = n - 1, ppos = n, Tc = 1;
    ((int*)[eng.IDSM contents])[0] = cur;
    ((uint32_t*)[eng.MBUF contents])[0] = 0xFFFFFFFFu;
    int rounds = 0, acc_total = 0, drafted_total = 0;
    t0 = now_s();
    while (int(out.size()) < gen) {
        ((int*)[eng.IDS contents])[0] = cur;
        const uint32_t max_k = std::min<uint32_t>(k, uint32_t(std::max(1, gen - int(out.size()))));
        const uint32_t ak = eng.run_spec_round(Tc, Lm, ppos, max_k, 2);
        const int* g = (const int*)[eng.OUTTOK contents];
        const int* d = (const int*)[eng.IDS contents];
        uint32_t m = 0;
        while (m < ak && d[m + 1] == g[m]) ++m;
        if (getenv("NC_SPEC_DEBUG")) {
            const float* hm = (const float*)[eng.HM contents];
            const float* u0 = (const float*)[eng.U0 contents];
            const float* u1 = (const float*)[eng.U1 contents];
            const float* att = (const float*)[eng.ATT contents];
            const float* yq = (const float*)[eng.YQ contents];
            const float* upd2 = (const float*)[eng.UPD2 contents];
            const float* hr = (const float*)[eng.HROWS contents];
            fprintf(stderr, "round %d pos %u Tc %u cur %d ak %u | hr=%.4g u0=%.4g att=%.4g yq=%.4g upd2=%.4g u1=%.4g hm=%.4g | drafts",
                    rounds, ppos, Tc, cur, ak, hr[0], u0[0], att[0], yq[0], upd2[0], u1[0], hm[0]);
            for (uint32_t j = 1; j <= ak; ++j) fprintf(stderr, " %d", d[j]);
            fprintf(stderr, " | main");
            for (uint32_t j = 0; j <= ak; ++j) fprintf(stderr, " %d", g[j]);
            fprintf(stderr, " | m=%u\n", m);
        }
        std::vector<int> nxt_tokens;  // tokens of the next catch-up
        for (uint32_t j = 0; j < m; ++j) {
            out.push_back(d[j + 1]);
            nxt_tokens.push_back(d[j + 1]);
        }
        out.push_back(g[m]);
        nxt_tokens.push_back(g[m]);
        eng.mtp_note_tokens(nxt_tokens.data(), uint32_t(nxt_tokens.size()));
        ++rounds;
        drafted_total += int(ak);
        acc_total += int(m);
        Lm = ppos;
        ppos += m + 1;
        Tc = m + 1;
        cur = g[m];
        memcpy([eng.IDSM contents], nxt_tokens.data(), nxt_tokens.size() * 4);
        ((uint32_t*)[eng.MBUF contents])[0] = (m < ak) ? m : 0xFFFFFFFFu;
    }
    const double td = now_s() - t0;
    if (eng.prof) eng.prof_print(rounds);
    const int produced = int(out.size()) - 1;
    if (round_ms) *round_ms = rounds ? td / rounds * 1e3 : 0.0;
    if (quiet) return;
    fprintf(stderr, "[%s] spec decode (k=%u): %d tokens in %.2fs (%.2f tok/s), %d rounds, %.2f drafts accepted/round, %.2f tokens/round (avg depth %.2f)\n",
            name.c_str(), k, produced, td, produced / td, rounds, double(acc_total) / rounds, double(produced) / rounds,
            rounds ? double(drafted_total) / rounds : 0.0);
    printf("%s spec-gen:", name.c_str());
    for (int i = 0; i < std::min<int>(gen, int(out.size())); ++i) printf(" %d", out[i]);
    printf("\n");
    fflush(stdout);
    (void)fo;
}

// ---------------------------------------------------------------------------------------------
// `--serve`: the line protocol serve/server.py speaks to strata-nemochonk (token ids in, token ids out)
//   stdin : GEN <max_new> [temperature=T|temp=T] [top_p=P] [min_p=M] [top_k=K] [seed=S] [prefill=1] <id>,<id>,...   STOP   QUIT|EXIT
//   stdout: INFO ...   READY <max_ctx> stop   [RESUME n]  PP <done> <total> <ms> <tok/s>  T <id> ...  DONE <made> <prompt_tokens>
//           <prompt_ms> <decode_ms> <finish> <mtp_accepted> <mtp_drafted> <reused>      ERR <text>
// Greedy unless temperature > 0. With `--spec-pack DMTP5.strata` (k=1 chain drafter; NC_SERVE_K=1 + --draft-k N for k>1) greedy
// requests draft + verify, output identical to plain greedy; DONE reports accepted/drafted. A start-up calibration measures
// round cost vs a pipelined plain step and a request backs off to plain when its windowed tokens/round fall below
// 1.0 x break-even (round cost over a plain step) (NC_SPEC_MIN_TPR overrides, NC_SPEC_OFF=1 disables, NC_SERVE_STATS=1 logs per request).
// The conversation cache keeps the state of the last request: a prompt that continues it
// (same token prefix) only reads the new tokens.
// ---------------------------------------------------------------------------------------------
#include <deque>
#include <mutex>
#include <thread>
#include <condition_variable>

namespace {
struct SamplerCfg {
    double temperature = 0.0, top_p = 1.0, min_p = 0.005;
    int top_k = 0;
    uint64_t seed = 42;
};

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint64_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    double uniform() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
};

static int sample_token(const float* lg, const SamplerCfg& c, Rng& rng) {
    constexpr int V = 262144;
    if (c.temperature <= 0.0) {
        int bi = 0;
        float bv = lg[0];
        for (int i = 1; i < V; ++i)
            if (lg[i] > bv) { bv = lg[i]; bi = i; }
        return bi;
    }
    const int ncand = (c.top_k > 0) ? std::min(c.top_k, 4096) : 2048;
    std::vector<int> idx(V);
    for (int i = 0; i < V; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + ncand, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    const double lmax = lg[idx[0]];
    std::vector<double> p(ncand);
    double sum = 0.0;
    for (int i = 0; i < ncand; ++i) {
        p[i] = std::exp((double(lg[idx[i]]) - lmax) / c.temperature);
        sum += p[i];
    }
    // min_p (relative to the best), then top_p over the renormalized rest
    int keep = ncand;
    for (int i = 0; i < ncand; ++i)
        if (p[i] / p[0] < c.min_p) { keep = i; break; }
    keep = std::max(keep, 1);
    double ksum = 0.0;
    for (int i = 0; i < keep; ++i) ksum += p[i];
    if (c.top_p < 1.0) {
        double acc = 0.0;
        for (int i = 0; i < keep; ++i) {
            acc += p[i] / ksum;
            if (acc >= c.top_p) { keep = i + 1; break; }
        }
        ksum = 0.0;
        for (int i = 0; i < keep; ++i) ksum += p[i];
    }
    double r = rng.uniform() * ksum;
    for (int i = 0; i < keep; ++i) {
        r -= p[i];
        if (r <= 0.0) return idx[i];
    }
    return idx[keep - 1];
}

struct LineQueue {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::string> q;
    std::unique_ptr<ncslot::PreparedCpuVision> staged;
    bool eof = false;
    void push(std::string s) {
        std::lock_guard<std::mutex> g(m);
        q.push_back(std::move(s));
        cv.notify_all();
    }
    void push_prepared(std::string line,std::unique_ptr<ncslot::PreparedCpuVision> payload) {
        std::lock_guard<std::mutex> g(m);
        if(staged || !payload || !q.empty()) {fprintf(stderr,"staged vision mailbox already owned\n");exit(5);}
        staged=std::move(payload);q.push_back(std::move(line));cv.notify_all();
    }
    bool pop(std::string& out, bool wait,std::unique_ptr<ncslot::PreparedCpuVision>* payload=nullptr) {
        std::unique_lock<std::mutex> g(m);
        if (wait) cv.wait(g, [&] { return !q.empty() || eof; });
        if (q.empty()) return false;
        out = std::move(q.front());
        q.pop_front();
        if(payload) {
            if(*payload && (*payload)->lease.bytes()){fprintf(stderr,"unreleased staged vision rows before next request\n");exit(5);}
            payload->reset();
            if(staged && out.rfind("GEN ",0)==0) *payload=std::move(staged);
        }
        return true;
    }
    // true when a STOP is waiting (consumed); other queued lines stay
    bool take_stop() {
        std::lock_guard<std::mutex> g(m);
        for (auto it = q.begin(); it != q.end(); ++it)
            if (*it == "STOP") { q.erase(it); return true; }
        return false;
    }
};
}  // namespace

// DMTP5 inside --serve (greedy requests only). The MTP layer's cache holds the pair (embed(tok[p+1]), hidden[p]) at position p.
// After a request the pairs of positions [Lm, Lm+Tc) are still pending (their hidden rows sit in HROWS, their next tokens in
// IDSM; the last one is patched with the real next prompt token on resume), so a conversation that continues the cache
// can go on drafting. Any request that does not keep the drafter in step (sampled, back-off) invalidates it.

#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
struct P1ServeHooks {
    std::function<bool(const ncprefill::ChunkShape&,Engine::P1NativeLoan&,bool&)> borrow;
    std::function<bool(const ncprefill::ChunkShape&)> short_ready;
    std::function<bool(Engine::P1NativeLoan&)> return_loan;
    std::function<bool(Engine::P1NativeLoan&)> stage_receipt;
    std::function<bool(const ncprefill::ChunkShape&)> final_stop;
    std::function<void(Engine::P1NativeLoan&)> poison;
    std::function<bool(const ncslot::PreparedCpuVision&)> payload_receive;
    std::function<bool(const ncslot::PreparedCpuVision&,uint64_t,bool)> payload_released;
};
[[noreturn]] static void p1_active_fail(const char* what){
    fprintf(stderr,"P1_ACTIVE_FAIL %s\n",what);fflush(nullptr);std::_Exit(5);
}
#endif
static ncslot::FenceStatus cohort_wait(id<MTLCommandBuffer> cb,bool submit);
static int run_serve_protocol(Engine& eng, uint32_t ctx, int eos_id, const std::string& pack_name, bool spec_on = false, uint32_t spec_k = 1, const NcPixtralSource* vision=nullptr,uint64_t vision_budget=0, ncslot::VisionBackendConfig vision_backend={}, LineQueue* inbox = nullptr,
                              std::function<void(const std::string&)> sink = {}, std::function<void()> ready = {}, std::mutex* vision_lease=nullptr,uint64_t multi_cap=0,std::function<uint64_t()> get_rid={},uint32_t slot_id=0,ncslot::VisionRetained* vision_retained=nullptr, ncslot::Q8Cohort* head_cohort=nullptr,
                              std::function<bool(const ncslot::CohortLease&,const std::optional<ncslot::CohortRow>&,int)> cohort_publish={},
                              std::function<bool(const ncslot::CohortRow&,bool,const int*,uint32_t)> cohort_publish_round={}
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                              ,P1ServeHooks* p1hooks=nullptr
#endif
                              ) {
    LineQueue& lq = inbox ? *inbox : *new LineQueue;  // outlives the detached reader thread (no destructor race at exit)
    auto output = [&](const char* fmt, auto... args) {
        if constexpr(sizeof...(args)==0) { if(sink)sink(fmt);else {fputs(fmt,stdout);fflush(stdout);}return; } else { if (!sink) { printf(fmt,args...);fflush(stdout);return; }
        int n = snprintf(nullptr,0,fmt,args...);
        if(n<0) { fprintf(stderr,"slot output formatting failure\n");exit(5); }
        std::vector<char> buf(size_t(n)+1);
        snprintf(buf.data(),buf.size(),fmt,args...);
        sink(std::string(buf.data(),size_t(n))); }
    };
    auto& ss_ = eng.request_state.drafter;

    // spec back-off: a spec round costs R = (round ms) / (pipelined plain step ms) and yields 1 + accepted tokens, so
    // drafting only pays when the windowed tokens/round is above R. R is measured once at start (calibration below).
    const bool spec_force_off = getenv("NC_SPEC_OFF") != nullptr;
    double spec_min_tpr = 0.0;
    if (spec_on && !spec_force_off) {
        std::vector<int> cal;
        cal.push_back(1); cal.push_back(3);
        for (int i = 0; i < 10; ++i) cal.push_back(1000 + 997 * i);
        // plain pipelined step time
        // best of three of each (the GPU clocks ramp and the box is bimodal; the ratio of the fast states is what matters)
        double tp_ms = 1e30, tr_ms = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            eng.reset();
            eng.tok_slot = 0;
            memcpy([eng.IDS contents], cal.data(), cal.size() * 4);
            eng.run(uint32_t(cal.size()), 0, uint32_t(cal.size()) - 1, 1, true);
            ((int*)[eng.IDS contents])[0] = ((const int*)[eng.OUTTOK contents])[0];
            uint32_t cp = uint32_t(cal.size());
            const int NCAL = 32;
            id<MTLCommandBuffer> prev = nil;
            double tc0 = 0.0;
            for (int g = 1; g <= NCAL; ++g) {
                id<MTLCommandBuffer> cb = eng.submit_decode(cp, g & 7);
                ++cp;
                if (prev) [prev waitUntilCompleted];
                prev = cb;
                if (g == 8) tc0 = now_s();
            }
            [prev waitUntilCompleted];
            const double pm = (now_s() - tc0) / (NCAL - 7) * 1e3;
            eng.tok_slot = 0;
            double r = 0.0;
            run_spec(eng, "calib", cal, 32, spec_k, nullptr, true, &r);
            if (rep > 0) {  // pass 0 only warms up (pipeline compiles, clock ramp)
                tp_ms = std::min(tp_ms, pm);
                tr_ms = std::min(tr_ms, r);
            }
        }
        eng.reset();
        const double R = tp_ms > 0 ? tr_ms / tp_ms : 1.5;
        spec_min_tpr = R;
        if (const char* e = getenv("NC_SPEC_MIN_TPR")) spec_min_tpr = atof(e);
        fprintf(stderr, "[serve spec] calibration: plain %.2f ms/step, spec round %.2f ms, break-even %.2f tokens/round, back-off below %.2f\n", tp_ms,
                tr_ms, R, spec_min_tpr);
    }
    if (!inbox) {
    std::thread reader([&]() {
        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            lq.push(line);
        }
        std::lock_guard<std::mutex> g(lq.m);
        lq.eof = true;
        lq.cv.notify_all();
    });
    reader.detach();
    printf("INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=metal gpus=1 blocks=%zu vocab=262144 chunk=%u vram_experts=14336/14336 mtp=%d spec=%s pack=%s images=%d kv=%s indexer=fp16\n",
           eng.lids.size(), eng.TMAX, (spec_on && !spec_force_off) ? 1 : 0, (spec_on && !spec_force_off) ? "dmtp5-k1-greedy" : "off", pack_name.c_str(), vision&&vision_budget ? 1 : 0, eng.dsa_kv_format());
    printf("READY %u stop\n", ctx);
    fflush(stdout);
    } else if (ready) { ready(); }
    auto& cached = eng.request_state.cached;  // tokens whose effect is in this slot state
    std::string line;
    std::unique_ptr<ncslot::PreparedCpuVision> prepared;
    while (lq.pop(line, true,&prepared)) {
        if (line == "QUIT" || line == "EXIT") break;
        if (line == "STOP" || line.empty()) continue;
        if (line.rfind("GEN", 0) != 0) { output("ERR unknown command\n"); fflush(stdout); continue; }
        eng.rid_trace=(get_rid&&getenv("NC_RID_GPU_TRACE"))?get_rid():0;eng.rid_trace_count=0;eng.rid_phase="prefill";eng.rid_trace_limit=256;
        if(eng.rid_trace)if(const char* trace_limit=getenv("NC_RID_GPU_TRACE_LIMIT")){
            char* end=nullptr;const unsigned long limit=strtoul(trace_limit,&end,10);
            if(end!=trace_limit&&!*end&&limit>=256&&limit<=16384)eng.rid_trace_limit=unsigned(limit);
        }
        std::istringstream ss(line);
        std::string tok;
        ss >> tok;  // GEN / GENI
        int max_new = 0;
        ss >> max_new;
        SamplerCfg sc;
        bool prefill_only = false;
        std::vector<std::string> image_paths;
        std::string idstr;
        while (ss >> tok) {
            auto eq = tok.find('=');
            if (eq == std::string::npos) { idstr = tok; break; }
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            if (k == "temperature" || k == "temp") sc.temperature = atof(v.c_str());
            else if (k == "top_p") sc.top_p = atof(v.c_str());
            else if (k == "min_p") sc.min_p = atof(v.c_str());
            else if (k == "top_k") sc.top_k = atoi(v.c_str());
            else if (k == "seed") sc.seed = strtoull(v.c_str(), nullptr, 10);
            else if (k == "prefill") prefill_only = atoi(v.c_str()) != 0;
            else if (k == "image") {
                std::string path;
                for(size_t i=0;i<v.size();++i) {
                    if(v.compare(i,3,"%20")==0){path+=' ';i+=2;}
                    else if(v.compare(i,3,"%25")==0){path+='%';i+=2;}
                    else path+=v[i];
                }
                image_paths.push_back(std::move(path));
            }
        }
        std::vector<int> ids;
        {
            const char* p = idstr.c_str();
            char* e = nullptr;
            while (*p) {
                long v = strtol(p, &e, 10);
                if (e == p) break;
                ids.push_back(int(v));
                p = (*e == ',') ? e + 1 : e;
                if (e == p && *p != 0 && *p != ',') break;
            }
        }
        const bool image_request=!image_paths.empty();
        std::unique_lock<std::mutex> image_lock;
        const double vision_t0=prepared?prepared->started:now_s();
        bool vision_cancelled=false,vision_pressure_denied=false;
        const uint64_t vision_rid=(image_request&&get_rid)?get_rid():0;
        // RID is unique per engine generation and each image request owns
        // at most one encode lease. Fixed event count, no in-memory unbounded queue.
        uint64_t vision_lease_id=prepared?prepared->rid:0,event_seq=prepared?prepared->event_seq:0;
        auto vision_event=[&](const char* event,const char* outcome="ok",uint64_t row_bytes=0){
            if(vision_rid)fprintf(stderr,"VISION_EVENT pid=%d rid=%llu slot=%u lease=%llu seq=%llu mono_ns=%llu event=%s outcome=%s retained=%llu row_bytes=%llu budget=%llu\n",
                getpid(),(unsigned long long)vision_rid,slot_id,(unsigned long long)vision_lease_id,
                (unsigned long long)++event_seq,(unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count(),
                event,outcome,(unsigned long long)(vision_retained?vision_retained->used():0),(unsigned long long)row_bytes,(unsigned long long)vision_budget);
        };
        auto vision_progress=[&](const char* stage,double ms){if(vision_lease)output("VSTAGE %s %.1f\n",stage,ms);};
        using ImageSpan=ncslot::CpuVisionSpan;
        ncslot::VisionRowsLease rows_lease(vision_retained);
        ncslot::VisionRowsLease& active_rows=prepared?prepared->lease:rows_lease;
        std::vector<ImageSpan> image_spans;
        auto drop_image_rows=[&]() {
            image_spans.clear(); // run_image_rows synchronized before this
            if(active_rows.bytes()){const auto n=active_rows.bytes();active_rows.release();vision_event("rows_released","ok",n);
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                if(p1hooks&&(!prepared||!p1hooks->payload_released(*prepared,event_seq,image_spans.empty())))
                    p1_active_fail("CPU Vision exact returned payload/release mismatch");
#endif
            }
        };
        auto release_staging=[&](const char* outcome="ok") {
            if(image_lock.owns_lock()){
                // Log the release boundary while holding the mutex so the
                // next acquiring slot cannot precede this event.
                vision_event("lease_released",outcome);
                image_lock.unlock();vision_progress("released",(now_s()-vision_t0)*1e3);
            }
        };
        auto image_fail=[&](const std::string& reason) {
            drop_image_rows();release_staging(vision_cancelled?"cancel":"error");
            vision_event("done",vision_cancelled?"cancel":"error");
            if(vision_cancelled)output("DONE 0 0 %.1f 0 stopped 0 0 0\n",(now_s()-vision_t0)*1e3);
            else output("ERR %s\n",reason.c_str());
        };
        if(prepared) {
            if(!vision_backend.cpu || !image_request || prepared->rid!=vision_rid || !prepared->lease.bytes()){
                prepared.reset();fprintf(stderr,"invalid staged vision handoff owner\n");exit(5);
            }
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
            if(p1hooks&&!p1hooks->payload_receive(*prepared))p1_active_fail("CPU Vision exact staged payload handoff mismatch");
#endif
            ids=std::move(prepared->ids);image_spans=std::move(prepared->spans);
            vision_event("prefill_begin");vision_progress("prefill",(now_s()-vision_t0)*1e3);
        }else if(image_request) {
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
            if(p1hooks)p1_active_fail("P1 active requires original staged CPU Vision, no direct fallback");
#endif
            if(vision_lease){image_lock=std::unique_lock<std::mutex>(*vision_lease,std::try_to_lock);if(!image_lock.owns_lock()){vision_event("lease_rejected","busy");vision_event("done","error");output("ERR shared vision staging is busy; retry later\n");continue;}}
            if(image_lock.owns_lock()){vision_lease_id=vision_rid;vision_event("lease_acquired");}
            vision_event("encoder_begin");
            vision_progress("encoding",0);
            const uint64_t available=vision_retained?vision_retained->remaining(vision_budget):vision_budget;
            std::string vision_err;
            if(!vision||!vision_budget){image_fail("Metal vision is not enabled");continue;}
            if(size_t(std::count(ids.begin(),ids.end(),10))!=image_paths.size()){image_fail("image placeholder count mismatch");continue;}
            if(ids.size()>=ctx){image_fail("prompt exceeds context");continue;}
            const uint64_t ws=eng.effective_ws_bytes(), allocated=uint64_t(eng.dev.currentAllocatedSize);
            const uint64_t reserve=8*ncslot::GIB;
            auto vision_safe=[&](bool before){
                if(!multi_cap && !vision_backend.cpu) return true; // legacy solo MPS unchanged; CPU uses pressure gate too
                int pressure=0;size_t sz=sizeof(pressure);
                if(sysctlbyname("kern.memorystatus_vm_pressure_level",&pressure,&sz,nullptr,0)!=0||sz!=sizeof(pressure)||pressure!=1)return false;
                const uint64_t lim=std::min({multi_cap?multi_cap:ws,ws,uint64_t([eng.dev recommendedMaxWorkingSetSize])});
                const uint64_t now=uint64_t(eng.dev.currentAllocatedSize);
                return lim>reserve && now<=lim-reserve && (!before||vision_budget<=lim-reserve-now);
            };
            if(!vision_safe(true)){image_fail("shared vision staging admission denied (pressure/cap)");continue;}
            if(!ws||allocated>=ws||vision_budget>ws-allocated){image_fail("vision staging budget exceeds Metal working set");continue;}
            uint64_t expected=ids.size()-image_paths.size(), held_plan=0;
            bool plan_failed=false;
            for(const auto& path:image_paths) {
                NcPixtralGeometry g;NcPixtralForwardPlan plan;int w=0,h=0;
                if(held_plan>=available||!nc_pixtral_probe_file(path,w,h,g,vision_err)||
                   !nc_pixtral_forward_plan(g,w,h,available-held_plan,plan,vision_err)){plan_failed=true;break;}
                expected+=g.prompt_positions;held_plan+=uint64_t(g.image_embeddings)*3072*2;
                if(expected+1>=ctx){vision_err="image embeddings exceed context";plan_failed=true;break;}
            }
            if(plan_failed){image_fail(vision_err.empty()?"vision request exceeds budget":vision_err);continue;}
            std::vector<int> expanded;
            uint64_t held=0;size_t ip=0;bool failed=false;
            for(int id:ids) {
                if(id!=10){expanded.push_back(id);continue;}
                if(held>=available){vision_err="vision request exceeds aggregate budget";failed=true;break;}
                ImageSpan span{};NcPixtralGeometry g;
                const auto& path=image_paths[ip++];
                auto stop_encoder=[&](){
                    if(vision_cancelled || lq.take_stop()){vision_cancelled=true;return true;}
                    vision_pressure_denied=!vision_safe(false);
                    return vision_pressure_denied;
                };
                auto progress_encoder=[&](const char* stage,double){vision_progress(stage,(now_s()-vision_t0)*1e3);};
                // CPU backend does not receive a Metal device/queue. Both encoders return
                // only after all their own work is completed; never fall back mid-request.
                const bool encoded=vision_backend.cpu
                    ? nc_pixtral_cpu_encode_file(*vision,path,available-held,vision_backend.threads,span.rows,g,vision_err,stop_encoder,progress_encoder)
                    : nc_pixtral_mps_encode_file(*vision,path,eng.dev,eng.q,available-held,span.rows,g,vision_err,stop_encoder,progress_encoder);
                if(!encoded || (vision_backend.cpu && stop_encoder())) { failed=true;break; }
                if(span.rows.size()!=size_t(g.image_embeddings)*3072||g.prompt_positions>=ctx||
                   expanded.size()+g.prompt_positions>=ctx){vision_err="image embeddings exceed context";failed=true;break;}
                held+=span.rows.size()*2;
                span.start=uint32_t(expanded.size());span.count=g.image_embeddings;
                expanded.insert(expanded.end(),span.count,10);expanded.push_back(13);
                image_spans.push_back(std::move(span));
            }
            if(failed){if(vision_cancelled)vision_event(vision_backend.cpu?"encoder_cancel_cpu_complete":"encoder_cancel_fenced","cancel");else if(vision_pressure_denied)vision_event(vision_backend.cpu?"encoder_pressure_cpu_complete":"encoder_pressure_fenced","error");image_fail(vision_pressure_denied?"vision staging stopped by pressure/cap":vision_err);continue;}
            if(expanded.size()!=expected){image_fail("image geometry changed after preflight");continue;}
            // Encoder returned after all work completed (CPU workers joined or
            // MPS GPU fence). Retain only request-owned BF16 rows within the
            // original aggregate shared vision budget. CPU has no GPU fence.
            vision_event(vision_backend.cpu?"encoder_cpu_complete":"encoder_gpu_fence");
            if(!rows_lease.hold(held,vision_budget)){image_fail("aggregate retained image rows exceeded budget");continue;}
            vision_event("rows_retained","ok",held);
            ids.swap(expanded);
            release_staging();
            vision_event("prefill_begin");
            vision_progress("prefill",(now_s()-vision_t0)*1e3);
            fprintf(stderr,"[%s pixtral] %zu images encoded in %.3fs, %u prompt positions, %llu embedding bytes\n", vision_backend.cpu?"cpu":"metal", image_spans.size(),now_s()-vision_t0,uint32_t(ids.size()),(unsigned long long)held);
        }
        const uint32_t n = uint32_t(ids.size());
        if (n == 0) { if(image_request)image_fail("empty prompt");else output("ERR empty prompt\n"); continue; }
        if (n + 1 >= ctx) { if(image_request)image_fail("image prompt exceeds context");else output("ERR prompt of %u tokens does not fit the %u-token context\n", n, ctx); continue; }
        max_new = std::min<int>(max_new, int(ctx) - int(n) - 1);
        // conversation cache: the state of the last request is valid when the new prompt continues it
        uint32_t reused = 0;
        {
            size_t l = 0;
            while (l < cached.size() && l < ids.size() && cached[l] == ids[l]) ++l;
            if (!image_request && l == cached.size() && l > 0 && l < ids.size()) reused = uint32_t(l);
        }
        const bool greedy = sc.temperature <= 0.0;
        if (reused == 0) { eng.reset(); cached.clear(); ss_.valid = false; }
        // drafting needs the drafter's cache in step with the conversation cache (fresh request, or a resume right after a
        // spec request); sampled requests and requests that do not fit the verify rows run plain
        const bool use_spec = !image_request && spec_on && !spec_force_off && greedy && !prefill_only && max_new > 0 &&
                              uint64_t(n) + uint64_t(max_new) + spec_k + 2 < uint64_t(ctx) &&
                              (reused == 0 || (ss_.valid && ss_.next == reused));
        if (!use_spec) ss_.valid = false;
        if(head_cohort&&get_rid)if(auto l=head_cohort->current(slot_id,get_rid()))
            head_cohort->eligible(*l,greedy&&!image_request&&!prefill_only&&max_new>0);
        if (reused > 0 && !inbox) { printf("RESUME %u\n", reused); fflush(stdout); }
        eng.tok_slot = 0;
        const double t0 = image_request ? vision_t0 : now_s();
        uint32_t pos = reused;
        bool stopped = false;
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
        std::optional<ncprefill::ChunkShape> p1_cancelled_final;
#endif
        bool image_prefill_failed=false;
        std::string image_prefill_error;
        const uint32_t saved_fuse = eng.fuse_max_t;
        const uint32_t first_cell = (use_spec && reused == 0 && n > 1u + eng.mtp_W) ? (n - 1u - eng.mtp_W) : 0u;
        if (use_spec && reused == 0) eng.mtp_reset_ring(first_cell);
        if (use_spec) ((uint32_t*)[eng.MBUF contents])[0] = 0xFFFFFFFFu;
        if (use_spec && reused > 0 && ss_.Tc > 0) {
            // the pairs left pending by the previous request: the last one's next token is the first token of this prompt
            ((int*)[eng.IDSM contents])[ss_.Tc - 1] = ids[reused];
            eng.run_cb([&]() { eng.encode_mtp(ss_.Tc, ss_.Lm, eng.HROWS, 0, true); });
        }
        if (use_spec) { eng.fuse_max_t = 0; }
        while (pos < n) {
            if(image_request&&lq.take_stop()){stopped=true;break;}
            uint32_t T = std::min<uint32_t>(n - pos, eng.TMAX);
            const ImageSpan* img=nullptr;
            for(const auto& span:image_spans) {
                if(pos>=span.start && pos<span.start+span.count){img=&span;T=std::min(T,span.start+span.count-pos);break;}
                if(pos<span.start){T=std::min(T,span.start-pos);break;}
            }
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
            Engine::P1NativeLoan p1loan;
            std::optional<ncprefill::ChunkShape> p1plan;
            if(p1hooks){
                const auto plan=ncprefill::prefill_chunk(pos,T,n,use_spec,first_cell,img!=nullptr);
                if(!plan)p1_active_fail("P1 exact original chunk shape");
                p1plan=plan;
                if(T>ncprefill::kPrivateRows){
                    bool cancelled=false;
                    if(!p1hooks->borrow(*plan,p1loan,cancelled)){
                        if(cancelled){stopped=true;break;}
                        p1_active_fail("P1 borrow rejected without clean cancellation");
                    }
                }else if(!p1hooks->short_ready(*plan))p1_active_fail("P1 private T16 capacity/owner mismatch");
            }
            auto p1_stage=[&](ncprefill::PrefillStage stage,uint32_t p,uint32_t t,id<MTLBuffer> src,uint64_t off,
                              id<MTLBuffer> dst,uint64_t dest_off,id<MTLBuffer> idsm=nil){
                if(p1loan.bound){
                    if(!eng.p1_record_native_stage(p1loan,stage,p,t,src,off,dst,dest_off,idsm)||
                        !p1hooks->stage_receipt(p1loan)){
                        p1hooks->poison(p1loan);p1_active_fail("P1 exact actual stage fence/operand");
                    }
                }
            };
#endif
            if(!img)memcpy([eng.IDS contents], ids.data() + pos, T * 4);
            const bool last = (pos + T == n);
            const uint32_t chunk_end = last ? (pos + T - 1u) : (pos + T);
            eng.save_h = use_spec && ((chunk_end > first_cell) || last);
            if(img){
                std::string image_err;
                if(!eng.run_image_rows(img->rows.data()+size_t(pos-img->start)*3072,T,pos,image_err)){
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                    if(p1loan.bound){p1hooks->poison(p1loan);p1_active_fail("P1 borrowed image chunk aborted, no GPU proof");}
#endif
                    image_prefill_error=image_err;image_prefill_failed=true;break;
                }
            }else eng.run(T, pos, last ? T - 1 : 0, last ? 1 : 0, last);
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
            p1_stage(ncprefill::PrefillStage::Main,pos,T,img?nil:eng.IDS,0,eng.save_h?eng.HFINP:nil,0);
#endif
            if (use_spec) {
                if (chunk_end > first_cell) {
                    const uint32_t run_beg = std::max(pos, first_cell);
                    const uint32_t Tm = chunk_end - run_beg;
                    if (Tm > 0u) {
                        memcpy([eng.IDSM contents], ids.data() + run_beg + 1u, Tm * 4u);
                        const size_t h_off = size_t(run_beg - pos) * 3072u * 4u;
                        eng.run_cb([&]() { eng.encode_mtp(Tm, run_beg, eng.HFINP, h_off, true); });
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                        p1_stage(ncprefill::PrefillStage::MtpTail,run_beg,Tm,eng.HFINP,h_off,eng.HM,0,eng.IDSM);
#endif
                    }
                }
                if (last) {
                    eng.run_cb([&]() { eng.copy_rows(eng.HFINP, size_t(T - 1) * 3072 * 4, eng.HROWS, 0, 3072 / 4); });
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                    p1_stage(ncprefill::PrefillStage::FinalCopy,pos+T-1,1,eng.HFINP,size_t(T-1)*3072*4,eng.HROWS,0);
#endif
                }
            }
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
            if(p1loan.bound&&!p1hooks->return_loan(p1loan))p1_active_fail("P1 private restore/exact pool return");
#endif
            pos += T;
            const double el = now_s() - t0;
            output("PP %u %u %.1f %.1f\n", pos - reused, n - reused, el * 1e3, (pos - reused) / std::max(el, 1e-9));
            fflush(stdout);
            if (image_request && !image_spans.empty() &&
                pos >= image_spans.back().start + image_spans.back().count) drop_image_rows();
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
            if(p1hooks&&last&&!image_request&&lq.take_stop()){
                // The original final text path skipped STOP here. All actual
                // Main/MTP/copy fences and loan return have now completed, but
                // the shifted final DMTP pair is still pending. Do not emit T;
                // discard cache eligibility and let the next request reset.
                if(!p1plan||!ncprefill::final_text_stop_invalidates(true,last,image_request,true))
                    p1_active_fail("P1 final text STOP missing actual shape");
                p1_cancelled_final=p1plan;
                stopped=true;break;
            }
#endif
            if ((image_request || !last) && lq.take_stop()) { stopped = true; break; }
        }
        if (use_spec) {
            eng.save_h = false;
            eng.fuse_max_t = saved_fuse;
            if (stopped) { ss_.valid = true; ss_.Lm = pos; ss_.Tc = 0; ss_.next = pos; }  // whole chunks only: every pair is in
            else { ss_.valid = true; ss_.Lm = n - 1; ss_.Tc = 1; ss_.next = n; }          // last pair waits for its next token
        }
        if(image_prefill_failed){cached.clear();ss_.valid=false;eng.reset();image_fail(image_prefill_error);continue;}
        if(image_request)drop_image_rows();
        // Research-only, first image-conditioned logits, after the existing
        // synchronous prefill fence. Directory is operator-provided at launch,
        // never a request parameter; no files/logits are written by default.
        uint64_t logits_limit=0;
        if(const char* maxrid=getenv("NC_VISION_LOGITS_MAX_RID")){
            char* end=nullptr;const unsigned long limit=strtoul(maxrid,&end,10);
            if(end!=maxrid&&!*end&&limit>0&&limit<=32)logits_limit=limit;
        }
        if(image_request&&!stopped&&!prefill_only&&max_new>0&&pos==n&&vision_rid&&vision_rid<=logits_limit){
            if(const char* trace_dir=getenv("NC_VISION_LOGITS_DIR")){
                int dirfd=open(trace_dir,O_RDONLY|O_DIRECTORY|O_NOFOLLOW);
                const std::string name="vision-logits-pid"+std::to_string(getpid())+"-rid"+std::to_string(vision_rid)+".f32";
                int fd=dirfd<0?-1:openat(dirfd,name.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW,0600);
                constexpr size_t bytes=262144u*sizeof(float);
                bool ok=false;
                if(fd>=0&&eng.LOGITS.length>=bytes){
                    size_t done=0;const auto* ptr=static_cast<const char*>(eng.LOGITS.contents);
                    while(done<bytes){auto wrote=write(fd,ptr+done,bytes-done);if(wrote<=0)break;done+=size_t(wrote);}
                    ok=done==bytes;
                }
                if(fd>=0)close(fd);if(dirfd>=0)close(dirfd);
                fprintf(stderr,"VISION_LOGITS rid=%llu bytes=%zu status=%s\n",(unsigned long long)vision_rid,bytes,ok?"written":"failed");
            }
        }
        const double prompt_ms = (now_s() - t0) * 1e3;
        cached.assign(ids.begin(), ids.begin() + pos);
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
        if(p1_cancelled_final){
            cached.clear();ss_.valid=false;
            if(!cached.empty()||ss_.valid||!p1hooks->final_stop(*p1_cancelled_final))
                p1_active_fail("P1 final text STOP cache invalidation not quiescent");
        }
#endif
        std::string finish = "length";
        int made = 0, mtp_acc = 0, mtp_drafted = 0;
        double decode_ms = 0.0;
        if(image_request&&!stopped&&!prefill_only&&max_new>0)vision_event("decode_begin");
        if (stopped) {
            finish = "stopped";
        } else if (prefill_only || max_new <= 0) {
            finish = prefill_only ? "stop" : "length";
        } else if (greedy) {
            eng.rid_phase=use_spec?"decode_dmtp":"decode_plain";
            const double td0 = now_s();
            int acc_total = 0, drafted = 0, rounds = 0;
            // emit one token; true when the request is over
            auto emit = [&](int t) -> bool {
                output("T %d\n", t);
                fflush(stdout);
                ++made;
                if (t == eos_id) { finish = "stop"; return true; }
                if (made >= max_new) { finish = "length"; return true; }
                if (lq.take_stop()) { finish = "stopped"; return true; }
                return false;
            };
            // pipelined plain greedy decode: `first` was emitted already and is unprocessed at position `p`; the CPU encodes
            // step g while the GPU runs step g-1 (token ids chain on the GPU)
            auto run_plain = [&](int first, uint32_t& p) {
                eng.rid_phase="decode_plain";
                const int made0 = made;
                std::vector<int> E{first};
                ((int*)[eng.IDS contents])[0] = first;
                id<MTLCommandBuffer> prev = nil;
                int prev_slot = 0, g = 0; double gpu_s = 0.0; const double tw0 = now_s();
                for (;;) {
                    id<MTLCommandBuffer> cb = nil;
                    int slot = 0;
                    if (g < max_new - made0) { ++g; slot = g & 7; cb = eng.submit_decode(p, slot); ++p; }
                    bool fin = false;
                    if (prev) {
                        [prev waitUntilCompleted];
                        eng.trace_rid_fence(prev);
                        gpu_s += [prev GPUEndTime] - [prev GPUStartTime];
                        if ([prev error]) { fprintf(stderr, "command buffer error (serve pipeline)\n"); exit(5); }
                        const int t = ((const int*)[eng.OUTTOK contents])[prev_slot];
                        E.push_back(t);
                        fin = emit(t);
                    }
                    prev = cb;
                    prev_slot = slot;
                    if (fin) {
                        if (cb) { [cb waitUntilCompleted]; eng.trace_rid_fence(cb); if ([cb error]) { fprintf(stderr, "command buffer error (serve pipeline)\n"); exit(5); } }
                        break;
                    }
                    if (!cb) break;
                }
                if (getenv("NC_SERVE_STATS")) fprintf(stderr, "[serve plain] %d steps wall %.2f ms/step gpu %.2f ms/step\n", g, (now_s() - tw0) * 1e3 / std::max(g, 1), gpu_s * 1e3 / std::max(g - 1, 1));
                for (int i = 0; i < g; ++i) cached.push_back(E[i]);  // the inputs of the steps that ran
                eng.tok_slot = 0;
            };
            auto run_cohort_plain=[&](int& cur,uint32_t& pos,const ncslot::CohortLease& lease,bool initial_already_emitted){
                eng.rid_phase="decode_plain";
                    auto abort_known=[&](const char* why){
                        head_cohort->cancel(slot_id,lease.rid);cached.clear();ss_.valid=false;eng.reset();finish=why;
                    };
                    auto stopped_now=[&](){return lq.take_stop()||!head_cohort->active(lease);};
                    auto fence_or_fail=[&](id<MTLCommandBuffer> cb){
                        auto f=cohort_wait(cb,false);
                        if(f==ncslot::FenceStatus::Unknown){fprintf(stderr,"service cohort unknown fence; no reuse\n");exit(5);}
                        return f==ncslot::FenceStatus::Completed;
                    };
                    // The dispatcher callback serializes STOP and exact-once token publication.
                    bool done=false;
                    if(initial_already_emitted){}
                    else if(stopped_now()||!cohort_publish(lease,std::nullopt,cur)){abort_known("stopped");done=true;}
                    else {
                        ++made;if(cur==eos_id){finish="stop";done=true;}
                        else if(made>=max_new){finish="length";done=true;}
                    }
                    while(!done) {
                        if(stopped_now()){abort_known("stopped");break;}
                        ncslot::CohortRow row{lease,pos,uint32_t(cur)};
                        ((int*)[eng.IDS contents])[0]=cur;
                        if(!head_cohort->multiple_eligible()){
                            // No peers: original full T1 forward, not a repeated prefix.
                            if(!fence_or_fail(eng.submit_decode(pos,0))){abort_known("error");break;}
                            const int t=((const int*)[eng.OUTTOK contents])[0];
                            if(t<0||t>=262144){abort_known("error");break;}
                            if(!cohort_publish_round(row,true,&t,1)){abort_known("stopped");break;}
                            cached.push_back(cur);++pos;++made;cur=t;
                            if(t==eos_id){finish="stop";done=true;}
                            else if(made>=max_new){finish="length";done=true;}
                            continue;
                        }
                        if(!fence_or_fail(eng.submit_cohort_prefix(pos))){abort_known("error");break;}
                        auto projection=head_cohort->submit(row);
                        if(projection==ncslot::CohortStatus::Poisoned){fprintf(stderr,"service cohort poisoned; no reuse\n");exit(5);}
                        if(projection!=ncslot::CohortStatus::Projected){
                            abort_known(projection==ncslot::CohortStatus::Cancelled?"stopped":"error");break;
                        }
                        if(stopped_now()){abort_known("stopped");break;}
                        if(!fence_or_fail(eng.submit_cohort_argmax(0))){abort_known("error");break;}
                        const int t=((const int*)[eng.OUTTOK contents])[0];
                        if(t<0||t>=262144){abort_known("error");break;}
                        if(!cohort_publish(lease,row,t)){abort_known("stopped");break;}
                        cached.push_back(cur);++pos;++made;cur=t;
                        if(t==eos_id){finish="stop";done=true;}
                        else if(made>=max_new){finish="length";done=true;}
                    }
                    eng.tok_slot=0;
            };
            int cur = ((const int*)[eng.OUTTOK contents])[0];
            if (!use_spec) {
                const auto lease=(head_cohort&&!image_request&&cohort_publish&&cohort_publish_round&&get_rid)?
                    head_cohort->current(slot_id,get_rid()):std::optional<ncslot::CohortLease>{};
                if(!lease) {
                    if (!emit(cur)) run_plain(cur,pos);
                } else {
                    run_cohort_plain(cur,pos,*lease,false);
                }
            } else {
                const uint32_t k = spec_k;
                if (reused == 0) eng.mtp_begin_request(ids.data(), n);
                else eng.mtp_note_tokens(ids.data() + reused, n - reused);
                uint32_t Lm = n - 1, ppos = n, Tc = 1;
                ((int*)[eng.IDSM contents])[0] = cur;
                eng.mtp_note_tokens(&cur, 1u);
                const auto spec_lease=(head_cohort&&cohort_publish&&cohort_publish_round&&get_rid)?head_cohort->current(slot_id,get_rid()):std::optional<ncslot::CohortLease>{};
                auto emit_spec=[&](int t,bool& delivered){
                    delivered=true;if(!spec_lease)return emit(t);
                    if(!cohort_publish(*spec_lease,std::nullopt,t)){delivered=false;finish="stopped";return true;}
                    ++made;if(t==eos_id){finish="stop";return true;}
                    if(made>=max_new){finish="length";return true;}
                    if(lq.take_stop()){finish="stopped";return true;}
                    return false;
                };
                bool initial_delivered=false;
                bool fin = emit_spec(cur,initial_delivered);
                bool cohort_abort=!initial_delivered;
                int win_r = 0, win_a = 0;
                const bool stats = getenv("NC_SERVE_STATS") != nullptr;
                double tr_sum = 0.0;
                auto restore_now = [&]() {
                    if (((const uint32_t*)[eng.MBUF contents])[0] == 0xFFFFFFFFu) return;
                    eng.run_cb([&]() { eng.encode_restore_state(); });
                    ((uint32_t*)[eng.MBUF contents])[0] = 0xFFFFFFFFu;
                };
                bool backoff = false;
                while (!fin) {
                    if(spec_lease&&(!head_cohort->active(*spec_lease)||lq.take_stop())){
                        cohort_abort=true;finish="stopped";break;
                    }
                    ((int*)[eng.IDS contents])[0] = cur;
                    const double tr0 = now_s();
                    std::optional<ncslot::CohortRow> verify_row;
                    ncslot::CohortStatus verify_status=ncslot::CohortStatus::Rejected;
                    std::function<bool(uint32_t,uint32_t)> verify_cb;
                    if(spec_lease&&head_cohort->multiple_eligible())verify_cb=[&](uint32_t depth,uint32_t position){
                        ncslot::CohortRow row{*spec_lease,position,uint32_t(cur),depth+1};
                        verify_status=head_cohort->submit(row);
                        if(verify_status==ncslot::CohortStatus::Poisoned){fprintf(stderr,"DMTP cohort poison; no reuse\n");exit(5);}
                        if(verify_status!=ncslot::CohortStatus::Projected)return false;
                        verify_row=row;
                        if(!head_cohort->active(*spec_lease)){verify_status=ncslot::CohortStatus::Cancelled;return false;}
                        auto f=cohort_wait(eng.submit_cohort_verify_epilog(depth+1),false);
                        if(f==ncslot::FenceStatus::Unknown){fprintf(stderr,"DMTP cohort epilog unknown fence; no reuse\n");exit(5);}
                        if(f!=ncslot::FenceStatus::Completed){verify_status=ncslot::CohortStatus::ErrorFenced;return false;}
                        return true;
                    };
                    const uint32_t ak = eng.run_spec_round(Tc, Lm, ppos, k, eos_id,verify_cb);
                    tr_sum += now_s() - tr0;
                    if(!ak){cohort_abort=true;finish=verify_status==ncslot::CohortStatus::Cancelled?"stopped":"error";break;}
                    const int* g = (const int*)[eng.OUTTOK contents];
                    const int* d = (const int*)[eng.IDS contents];
                    uint32_t m = 0;
                    while (m < ak && d[m + 1] == g[m]) ++m;
                    int E[8];
                    for (uint32_t j = 0; j < m; ++j) E[j] = d[j + 1];
                    E[m] = g[m];
                    ++rounds;
                    drafted += int(ak);
                    acc_total += int(m);
                    win_r++;
                    win_a += int(m);
                    uint32_t e = 0;
                    if(spec_lease){
                        // Atomic accepted-row publication: determine actual e by the
                        // original EOS/length rule; dispatcher serializes with STOP.
                        // Validate/preclaim and commit e BEFORE exposing any tokens.
                        const bool local=!verify_row.has_value();
                        if(local)verify_row=ncslot::CohortRow{*spec_lease,ppos,uint32_t(cur),ak+1};
                        while(e<=m&&made+int(e)<max_new){
                            ++e;if(E[e-1]==eos_id)break;
                        }
                        if(!e||lq.take_stop()||!cohort_publish_round(*verify_row,local,E,e)){
                            cohort_abort=true;finish=head_cohort->active(*spec_lease)?"error":"stopped";break;
                        }
                        made+=int(e);
                        if(E[e-1]==eos_id){fin=true;finish="stop";}
                        else if(made>=max_new){fin=true;finish="length";}
                    }else{
                        while(e<=m){fin=emit(E[e]);++e;if(fin)break;}
                    }
                    if(!e){cohort_abort=true;finish="stopped";break;}
                    // Explicit isolated diagnostic, on either baseline or cohort.
                    // Hashes only; no token IDs or logits dumped. Default off.
                    if(getenv("NC_Q8_DTMP_TRACE")&&get_rid&&rounds<=64){
                        auto hash=[](const void* p,size_t n){
                            unsigned char d[CC_SHA256_DIGEST_LENGTH];CC_SHA256(p,CC_LONG(n),d);
                            const char*h="0123456789abcdef";std::string out;for(auto x:d){out.push_back(h[x>>4]);out.push_back(h[x&15]);}return out;
                        };
                        const size_t nr=size_t(ak)+1;
                        fprintf(stderr,"Q8_DMTP_RECEIPT rid=%llu slot=%u round=%d pos=%u Tc=%u Lm=%u depth=%u accepted=%u emitted=%u logits_sha256=%s hrows_sha256=%s drafted_sha256=%s verified_sha256=%s accepted_sha256=%s gdp_r_sha256=%s gdp_c_sha256=%s\n",
                          (unsigned long long)get_rid(),slot_id,rounds,ppos,Tc,Lm,ak,m,e,
                          hash([eng.LOGITS contents],nr*262144*4).c_str(),hash([eng.HROWS contents],nr*3072*4).c_str(),
                          hash([eng.IDS contents],nr*4).c_str(),hash([eng.OUTTOK contents],nr*4).c_str(),hash(E,e*4).c_str(),
                          hash([eng.RECALL contents],[eng.RECALL length]).c_str(),hash([eng.CONVALL contents],[eng.CONVALL length]).c_str());
                    }
                    eng.mtp_note_tokens(E, e);
                    // tokens whose effect is in the state: cur, E[0..e-2]; the pairs of those positions are the new pending set
                    cached.push_back(cur);
                    for (uint32_t j = 0; j + 1 < e; ++j) cached.push_back(E[j]);
                    Lm = ppos;
                    Tc = e;
                    ppos += e;
                    cur = E[e - 1];
                    memcpy([eng.IDSM contents], E, e * 4);
                    ((uint32_t*)[eng.MBUF contents])[0] = (e - 1 < ak) ? (e - 1) : 0xFFFFFFFFu;
                    if (!fin && win_r >= 24) {
                        if (1.0 + double(win_a) / win_r < spec_min_tpr) { backoff = true; break; }
                        win_r = win_a = 0;
                    }
                }
                if(cohort_abort){
                    if(spec_lease)head_cohort->cancel(slot_id,spec_lease->rid);
                    cached.clear();ss_.valid=false;eng.reset();backoff=false;
                }else{
                    restore_now();
                    pos=ppos;ss_.valid=true;ss_.Lm=Lm;ss_.Tc=Tc;ss_.next=ppos;
                }
                if (stats) fprintf(stderr, "[serve spec] rounds %d, accepted %d/%d (%.2f tok/round), %.2f ms/round, backoff %d\n", rounds,
                                   acc_total, drafted, rounds ? 1.0 + double(acc_total) / rounds : 0.0, rounds ? tr_sum / rounds * 1e3 : 0.0, backoff ? 1 : 0);
                if (backoff) {
                    ss_.valid = false;  // plain steps do not feed the drafter
                    if(spec_lease)run_cohort_plain(cur,pos,*spec_lease,true);
                    else run_plain(cur,pos);
                }
            }
            decode_ms = (now_s() - td0) * 1e3;
            mtp_acc = acc_total;
            mtp_drafted = drafted;
        } else {
            const double td0 = now_s();
            eng.rid_phase="decode_sampled";
            Rng rng(sc.seed);
            int tokn = sample_token((const float*)[eng.LOGITS contents], sc, rng);
            for (;;) {
                output("T %d\n", tokn);
                fflush(stdout);
                ++made;
                if (tokn == eos_id) { finish = "stop"; break; }
                if (made >= max_new) { finish = "length"; break; }
                if (lq.take_stop()) { finish = "stopped"; break; }
                ((int*)[eng.IDS contents])[0] = tokn;
                eng.run(1, pos, 0, 1, true);
                cached.push_back(tokn);
                ++pos;
                tokn = sample_token((const float*)[eng.LOGITS contents], sc, rng);
            }
            decode_ms = (now_s() - td0) * 1e3;
        }
        if(image_request){cached.clear();ss_.valid=false;eng.reset();vision_event("done",finish.c_str());}
        output("DONE %d %u %.1f %.1f %s %d %d %u\n", made, n, prompt_ms, decode_ms, finish.c_str(), mtp_acc, mtp_drafted, reused);
        fflush(stdout);
    }
    return 0;
}

// Explicit experimental native test entry, never advertises READY multi or
// changes the public --serve contract. No API dispatcher. Independent queues
// submit each decode round before any wait; Metal timestamps prove or disprove
// actual execution overlap, which must not be inferred from submission alone.
#include "nc_slot_rid.hpp"

// Experimental RID-tagged native multiple contexts, one process and weight
// owner. This is independent native queues, never a fused per-layer row batch.
static int run_multi_rid(Engine& owner,unsigned count,uint64_t cap,uint32_t ctx,int eos_id,
                         const std::string& name,bool spec,uint32_t k,const NcPixtralSource* vision,uint64_t vision_budget,ncslot::VisionBackendConfig vision_backend,bool service_cohort=false,bool stage_cpu_vision=false
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                         ,unsigned p1_banks=0
#endif
                         ) {
    if(owner.maxctx!=ctx || owner.prof || owner.trace_f) return 1;
    spec=spec && !getenv("NC_SPEC_OFF");
    uint64_t bytes=0,lazy=0;
    std::string err;
    if(!owner.execution_slot_bytes(bytes,lazy,err)) {fprintf(stderr,"%s\n",err.c_str());return 1;}
    const uint64_t initial=[owner.dev currentAllocatedSize];
    uint64_t reserve=8*ncslot::GIB;if((vision&&vision_budget)&&!ncslot::add(reserve,vision_budget,reserve))return 1;
    constexpr uint64_t head_in=4ull*3072*4,head_out=4ull*262144*4;
    if(service_cohort){
        const auto&w=owner.t_lm_head;uint64_t q=0;
        if(count!=4||!owner.is_gguf||!w.ok||w.code!=MC_Q8_0||w.rows!=262144||w.cols!=3072||
           w.off>[owner.sec1 length]||855638016ull>[owner.sec1 length]-w.off||
           !ncslot::page_bytes(head_in,16384,q)||!ncslot::add(q,head_out,q)||!ncslot::add(lazy,q,lazy))return 1;
    }
    const ncslot::Admission plan{initial,bytes,lazy,cap,[owner.dev recommendedMaxWorkingSetSize],reserve,count};
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
    // Existing m/cv/RidTable, declared before coordinator callback only for
    // actual P1 research path so the same dispatcher owns every lease.
    std::mutex m,vision_lease;std::condition_variable cv;ncslot::VisionRetained vision_retained;
    ncslot::RidTable leases(count);
    std::unique_ptr<P1StaticCandidate> p1candidate;
    std::unique_ptr<P1ActiveGlobals> p1globals;
    ncprefill::ChunkWaiters p1waiters;
    std::array<std::optional<ncprefill::PayloadReceipt>,4> p1payloads{};
    std::array<std::optional<Engine::P1MetalBank>,4> p1small{};
    uint64_t p1chunk_sequence=0,p1release_sequence=0,p1head_sequence=0,p1event_sequence=0;
    std::array<std::optional<ncprefill::ChunkShape>,4> p1shapes{};
    if(!p1_banks)
#endif
    if(!ncslot::admitted_total(plan)) {fprintf(stderr,"multi slot admission denied\n");return 1;}
    std::vector<std::unique_ptr<Engine>> owned;
    std::vector<Engine*> slots{&owner};
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
    if(p1_banks){
        const char* hist=getenv("NC_DMTP_HISTORY_ROWS");
        if(!p1::valid_count(p1_banks)||count!=4||ctx!=262144||cap!=85*ncslot::GIB||
           !service_cohort||!stage_cpu_vision||!vision||!vision->ready()||!vision->q8()||!vision_backend.cpu||
           vision_budget!=ncprefill::kVisionBudget||!spec||k!=1||(hist&&strcmp(hist,"8"))||
           owner.p1_allocation_only||owner.p1_native_poisoned||owner.E||owner.final_a||!owner.cur_cb||
           [owner.cur_cb status]!=MTLCommandBufferStatusCompleted||[owner.cur_cb error]||!owner.p1_encoder_calls)
            p1_active_fail("P1 active factory exact configuration/owner init fence");
        owner.cur_cb=nil;owner.p1_allocation_only=true;
        if(!p1_capture_init_extras(owner))p1_active_fail("P1 actual init residency");
        uint64_t charge=0,factory_reserve=0;
        if(!ncslot::page_bytes(head_in,uint64_t(getpagesize()),charge)||
           !ncslot::add(charge,head_out,charge)||!ncslot::add(reserve,charge,factory_reserve))
            p1_active_fail("P1 factory capacity");
        p1candidate=build_p1_static_candidate(owner,p1_banks,cap,factory_reserve,err);
        if(!p1candidate||!p1candidate->ready||p1candidate->poisoned)p1_active_fail("P1 active factory failed/poisoned");
        for(unsigned i=0;i<3;i++)slots.push_back(p1candidate->children[i].get());
    }else
#endif
    for(unsigned i=1;i<count;++i) {
        auto p=owner.make_execution_slot(err);
        if(!p) {fprintf(stderr,"%s\n",err.c_str());return 1;}
        uint64_t actual=[owner.dev currentAllocatedSize];
        auto residual=plan;residual.current_device_bytes=actual;residual.total_slots=count-i;
        if(actual<initial || actual-initial>bytes*i || !ncslot::admitted_total(residual)) return 1;
        if(p->weight_owner!=&owner || p->map || p->mtp_map) return 1;
        for(auto* prev:slots) if(!p->audit_execution_slot(*prev,err)||!prev->audit_execution_slot(*p,err)) {fprintf(stderr,"%s\n",err.c_str());return 1;}
        slots.push_back(p.get());owned.push_back(std::move(p));
    }
    fprintf(stderr,"native_multi_admitted slots=%u device_before=%llu device_after=%llu cap=%llu model_loads=1 device_row_batch=0\n",count,(unsigned long long)initial,(unsigned long long)[owner.dev currentAllocatedSize],(unsigned long long)cap);
    // Dedicated coordinator never mutates an Engine's encoder/PSO cache.
    id<MTLCommandQueue> head_q=nil;id<MTLBuffer> head_x=nil,head_y=nil;
    std::array<id<MTLComputePipelineState>,4> head_pso{};
    // Strong immutable main-pack handles captured before owner worker can swap_pack().
    id<MTLBuffer> const head_weight=owner.sec1;
    const Tensor head_tensor=owner.t_lm_head;
    unsigned head_trace_count=0;
    std::unique_ptr<ncslot::Q8Cohort> head_cohort;
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
    // Active test-only bounded receipt. All callers are serialized by the
    // original dispatcher m; actual stage proof is captured by the worker
    // immediately after the synchronous CB, then recorded under m.
    auto p1_emit_locked=[&](const char* event,const char* phase,const std::optional<p1::Ticket>& t={},
                            int bank=-1,const ncprefill::ChunkShape* shape=nullptr,const ncprefill::StageReceipt* stage=nullptr,
                            uintptr_t private_cb=0){
        if(!p1candidate)return;
        if(p1event_sequence>=8192)p1_active_fail("P1 test receipt bound");
        unsigned busy=0,waiting=0,registered=0;
        for(unsigned i=0;i<4;i++){
            busy+=p1candidate->pool->at(i).state==p1::State::Leased;
            waiting+=p1waiters.waiting(i);
            registered+=p1candidate->registry.slots[i].rid!=0;
        }
        std::ostringstream line;
        line<<"P1_ACTIVE_EVENT seq="<<++p1event_sequence
            <<" mono_ns="<<std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count()
            <<" event="<<event<<" phase="<<phase<<" registry_ok=1 pool_busy="<<busy<<" waiters="<<waiting<<" registered="<<registered;
        if(t)line<<" slot="<<t->slot<<" rid="<<t->rid<<" gen="<<t->generation<<" chunk="<<t->chunk<<" bank="<<bank
                  <<" cap="<<slots[t->slot]->prefill_active_rows;
        if(bank>=0)line<<" bank_id="<<p1candidate->pool->at(unsigned(bank)).identity;
        if(shape)line<<" total="<<shape->total<<" first_cell="<<shape->first_cell
                     <<" spec="<<unsigned(shape->spec)<<" image="<<unsigned(shape->image);
        if(stage){
            const char* name=stage->stage==ncprefill::PrefillStage::Main?"Main":stage->stage==ncprefill::PrefillStage::MtpTail?"MtpTail":"FinalCopy";
            line<<" pos="<<stage->pos<<" rows="<<stage->rows<<" stage="<<name<<" fence=complete cb="<<stage->cb
                <<" src="<<stage->src.object<<" dst="<<stage->dst.object<<" idsm="<<stage->idsm.object
                <<" src_off="<<stage->src_offset<<" dst_off="<<stage->dst_offset;
        }else if(shape)line<<" pos="<<shape->pos<<" rows="<<shape->rows;
        if(private_cb)line<<" private_cb="<<private_cb<<" private_fence=complete";
        fprintf(stderr,"%s\n",line.str().c_str());
    };
    // Call under existing dispatcher m, after actual Q8Cohort::begin.
    auto p1_identity_locked=[&](unsigned i)->std::optional<ncslot::CohortLease>{
        if(!p1candidate||!head_cohort||i>=count)return {};
        const auto rid=leases.current(i);
        return head_cohort->current(i,rid);
    };
    auto p1_register_slot_locked=[&](unsigned i,uint64_t rid){
        if(!p1candidate)return true;
        auto q=p1_identity_locked(i);
        if(!q||q->rid!=rid||p1waiters.waiting(i)||p1shapes[i]||p1payloads[i]||!p1small[i]||
           !slots[i]->p1_row_capture_matches(*p1small[i])||slots[i]->E||
           (slots[i]->cur_cb&&([slots[i]->cur_cb status]!=MTLCommandBufferStatusCompleted||[slots[i]->cur_cb error]))||
           p1candidate->pool->poisoned()||p1candidate->registry.slots[i].rid||p1candidate->registry.slots[i].generation)return false;
        for(unsigned c=0;c<4;c++){const auto& cell=p1candidate->pool->at(c);if(cell.lease&&cell.lease->slot==i)return false;}
        p1candidate->registry.slots[i].rid=rid;p1candidate->registry.slots[i].generation=q->generation;
        p1_emit_locked("claim","private",p1::Ticket{i,rid,q->generation,0});return true;
    };
    auto p1_lease_owned_locked=[&](p1::Ticket t){
        if(!p1candidate||t.slot>=count)return false;
        auto q=p1_identity_locked(t.slot);
        const auto& rec=p1candidate->registry.slots[t.slot];
        return q&&q->rid==t.rid&&q->generation==t.generation&&rec.rid==t.rid&&rec.generation==t.generation;
    };
    auto p1_resource_gate=[&](){
        if(!p1globals)return false;
        int pressure=0;size_t sz=sizeof(pressure);
        const auto lim=std::min({cap,owner.effective_ws_bytes(),uint64_t([owner.dev recommendedMaxWorkingSetSize])});
        return sysctlbyname("kern.memorystatus_vm_pressure_level",&pressure,&sz,nullptr,0)==0&&
          sz==sizeof(pressure)&&pressure==1&&ncprefill::cap_with_global(uint64_t([owner.dev currentAllocatedSize]),lim,p1globals->vision_snapshot());
    };
    auto p1_slot_free_locked=[&](unsigned i){
        if(!p1candidate)return true;
        if(p1waiters.waiting(i))return false;
        for(unsigned c=0;c<4;c++){auto& x=p1candidate->pool->at(c);if(x.lease&&x.lease->slot==i)return false;}
        return !p1candidate->pool->poisoned();
    };
    auto p1_stop_locked=[&](unsigned i,uint64_t rid){
        if(!p1candidate)return;
        auto q=p1_identity_locked(i);
        if(!q||q->rid!=rid||!p1_lease_owned_locked({i,rid,q->generation,1}))p1_active_fail("P1 STOP owner mismatch");
        if(auto waiting=p1waiters.current(i)){
            if(!p1_lease_owned_locked(*waiting)||!p1shapes[i])p1_active_fail("P1 STOP waiter mismatch");
            p1_emit_locked("stop_seen","waiting",*waiting,-1,&*p1shapes[i]);return;
        }
        for(unsigned c=0;c<4;c++){
            const auto& b=p1candidate->pool->at(c);
            if(b.lease&&b.lease->slot==i){
                if(!p1_lease_owned_locked(*b.lease)||!p1shapes[i])p1_active_fail("P1 STOP bound owner mismatch");
                p1_emit_locked("stop_seen","bound",*b.lease,int(c),&*p1shapes[i]);return;
            }
        }
        if(p1shapes[i])p1_active_fail("P1 STOP orphan chunk metadata");
        p1_emit_locked("stop_seen","private",p1::Ticket{i,rid,q->generation,0});
    };
#endif
    if(service_cohort){
        head_q=[owner.dev newCommandQueue];head_x=[owner.dev newBufferWithLength:head_in options:MTLResourceStorageModePrivate];
        head_y=[owner.dev newBufferWithLength:head_out options:MTLResourceStorageModePrivate];
        const char* names[]={"nc_gemv_q8_0_1","nc_gemv_q8_0_2","nc_gemv_q8_0_3","nc_gemv_q8_0_4"};
        for(unsigned i=0;i<4;i++){head_pso[i]=owner.P(names[i]);if(!head_pso[i]||[head_pso[i] threadExecutionWidth]!=32||[head_pso[i] maxTotalThreadsPerThreadgroup]<128)return 1;}
        if(!head_q||!head_x||!head_y)return 1;
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
        if(p1candidate){
            p1globals=p1_capture_active_globals(owner,*p1candidate,head_q,head_x,head_y,vision,vision_backend,
                         stage_cpu_vision,vision_retained,vision_budget,cap);
            if(!p1globals||!p1globals->actual_capture_matches(p1candidate->registry,*p1candidate->pool,true))
                p1_active_fail("P1 actual complete global/private registry denied");
        }
#endif
        head_cohort=std::make_unique<ncslot::Q8Cohort>(count,std::chrono::microseconds(200),
          [&](const std::vector<ncslot::CohortRow>& rows)->ncslot::CohortFence{
            @autoreleasepool {
                using F=ncslot::CohortFence;
                auto wait=[&](id<MTLCommandBuffer> cb){auto f=cohort_wait(cb,true);
                    return f==ncslot::FenceStatus::Completed?F::Complete:f==ncslot::FenceStatus::ErrorFenced?F::Error:F::Unknown;};
                const auto n=rows.size();if(!n||n>4)return F::Error;
                unsigned seen=0;
                for(auto&r:rows){const unsigned i=r.lease.slot;if(i>=count||(seen&(1u<<i))||!r.rows||r.rows>4)return F::Error;seen|=1u<<i;
                  auto& s=*slots[i];if(s.sec1!=head_weight||(i&&s.weight_owner!=&owner)||s.t_lm_head.off!=head_tensor.off||
                    s.t_lm_head.code!=head_tensor.code||s.t_lm_head.rows!=head_tensor.rows||s.t_lm_head.cols!=head_tensor.cols||s.t_lm_head.fwht!=head_tensor.fwht||
                    [s.LOGITS length]<uint64_t(r.rows)*262144*4||[(s.t_lm_head.fwht?s.XH:s.X) length]<uint64_t(r.rows)*3072*4)return F::Error;}
                const auto groups=ncslot::pack_cohort_heads(rows);if(groups.empty())return F::Error;
                unsigned total_rows=0;double head_ms=0,gather_ms=0,scatter_ms=0;
                const bool reuse=groups.size()<n;
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                P1NativeHeadFence p1head;
                unsigned p1group=0;
                if(p1globals){
                    std::vector<ncprefill::HeadGroup> plans;
                    for(const auto& g:groups)plans.push_back({reuse,unsigned(g.size())});
                    if(p1head_sequence==UINT64_MAX||!p1head.begin(*p1globals,++p1head_sequence,plans)){
                        p1globals->poison=true;p1_active_fail("P1 Q8 actual begin denied");
                    }
                }
                // Only these exact Q8 submitters are blocked in cohort.submit.
                // After the REAL fence, capture actual original encoder
                // operands, offsets and same RID/generation under dispatcher m.
                using P1Operands=std::array<id<MTLBuffer>,4>;
                auto p1_after_head=[&](ncprefill::HeadStage stage,id<MTLCommandBuffer> cb,
                   const std::vector<ncslot::CohortHeadRow>& group,const P1Operands& srcs,const P1Operands& dsts,
                   id<MTLBuffer> x,id<MTLBuffer> y){
                    if(!p1globals)return;
                    if(!p1head.record(p1group,stage,cb,unsigned(group.size()),x,y))p1_active_fail("P1 Q8 actual stage fence");
                    std::lock_guard<std::mutex> lock(m);
                    for(size_t j=0;j<group.size();j++){
                        const auto& ref=group[j];if(ref.request>=rows.size())p1_active_fail("P1 Q8 group row index");
                        const auto& r=rows[ref.request];auto& slot=*slots[r.lease.slot];
                        const p1::Ticket t{r.lease.slot,r.lease.rid,r.lease.generation,1};
                        const auto& rec=p1candidate->registry.slots[t.slot];
                        const auto input=rec.small.fields[size_t(slot.t_lm_head.fwht?ncprefill::Field::XH:ncprefill::Field::X)];
                        const auto logits=rec.permanent.main[1];
                        const auto xi=stage==ncprefill::HeadStage::Local||stage==ncprefill::HeadStage::Gather?Engine::p1_identity(srcs[j]):ncprefill::Identity{};
                        const auto yi=stage==ncprefill::HeadStage::Local||stage==ncprefill::HeadStage::Scatter?Engine::p1_identity(dsts[j]):ncprefill::Identity{};
                        const uintptr_t private_x=reinterpret_cast<uintptr_t>((__bridge const void*)head_x);
                        const uintptr_t private_y=reinterpret_cast<uintptr_t>((__bridge const void*)head_y);
                        const uintptr_t srcobj=reinterpret_cast<uintptr_t>((__bridge const void*)srcs[j]);
                        const uintptr_t dstobj=reinterpret_cast<uintptr_t>((__bridge const void*)dsts[j]);
                        bool operands=false;
                        uint64_t so=0,dd=0;
                        if(stage==ncprefill::HeadStage::Local){operands=xi==input&&yi==logits;so=uint64_t(ref.local_row)*3072*4;dd=uint64_t(ref.local_row)*262144*4;}
                        else if(stage==ncprefill::HeadStage::Gather){operands=xi==input&&dstobj==private_x;so=uint64_t(ref.local_row)*3072*4;dd=j*3072*4;}
                        else if(stage==ncprefill::HeadStage::Project){operands=srcobj==private_x&&dstobj==private_y;so=j*3072*4;dd=j*262144*4;}
                        else{operands=srcobj==private_y&&yi==logits;so=j*262144*4;dd=uint64_t(ref.local_row)*262144*4;}
                        if(!p1_lease_owned_locked(t)||!p1_slot_free_locked(t.slot)||!p1small[t.slot]||
                           !slot.p1_row_capture_matches(*p1small[t.slot])||!operands||ref.local_row>=r.rows)
                            p1_active_fail("P1 Q8 callback actual operand/RID/generation mismatch");
                        if(p1head_sequence<=128)fprintf(stderr,"P1_Q8_FENCED seq=%llu group=%u stage=%u slot=%u rid=%llu gen=%llu pos=%u row=%u src=%llu dst=%llu src_off=%llu dst_off=%llu\n",
                          (unsigned long long)p1head_sequence,p1group,unsigned(stage),t.slot,(unsigned long long)t.rid,(unsigned long long)t.generation,
                          r.position,ref.local_row,(unsigned long long)srcobj,(unsigned long long)dstobj,(unsigned long long)so,(unsigned long long)dd);
                    }
                };
#endif
                if(head_trace_count<128){
                    const unsigned event=++head_trace_count;
                    for(size_t gi=0;gi<groups.size();gi++)for(const auto& x:groups[gi]){
                        const auto&r=rows[x.request];fprintf(stderr,"Q8_COHORT_MEMBER event=%u group=%zu slot=%u rid=%llu gen=%llu pos=%u local_row=%u verify_rows=%u\n",
                          event,gi,r.lease.slot,(unsigned long long)r.lease.rid,(unsigned long long)r.lease.generation,r.position,x.local_row,r.rows);
                    }
                }
                for(const auto& group:groups){
                    const size_t m=group.size();if(!m||m>4)return F::Error;total_rows+=unsigned(m);
                    if(!reuse){
                        // No reduction in head reads: preserve native local group, no blits.
                        const auto req=group.front().request;auto& sl=*slots[rows[req].lease.slot];
                        for(size_t i=0;i<m;i++)if(group[i].request!=req||group[i].local_row!=i)return F::Error;
                        auto h=[head_q commandBuffer];auto he=[h computeCommandEncoder];if(!h||!he)return F::Error;
                        GemvP gp{262144,3072,3072,262144,uint32_t(m),0,MC_Q8_0,0};
                        [he setComputePipelineState:head_pso[m-1]];[he setBuffer:head_weight offset:head_tensor.off atIndex:0];
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                        id<MTLBuffer> actual_src=sl.t_lm_head.fwht?sl.XH:sl.X,actual_dst=sl.LOGITS;
                        [he setBuffer:actual_src offset:0 atIndex:1];[he setBuffer:actual_dst offset:0 atIndex:2];[he setBytes:&gp length:sizeof(gp) atIndex:3];
#else
                        [he setBuffer:(sl.t_lm_head.fwht?sl.XH:sl.X) offset:0 atIndex:1];[he setBuffer:sl.LOGITS offset:0 atIndex:2];[he setBytes:&gp length:sizeof(gp) atIndex:3];
#endif
                        [he dispatchThreadgroups:MTLSizeMake((262144+7)/8,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                        [he endEncoding];auto f=wait(h);if(f!=F::Complete)return f;
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                        if(p1globals){P1Operands src{},dst{};for(size_t j=0;j<m;j++){src[j]=actual_src;dst[j]=actual_dst;}
                          p1_after_head(ncprefill::HeadStage::Local,h,group,src,dst,nil,nil);++p1group;}
#endif
                        head_ms+=([h GPUEndTime]-[h GPUStartTime])*1e3;continue;
                    }
                    auto g=[head_q commandBuffer];auto ge=[g blitCommandEncoder];if(!g||!ge)return F::Error;
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                    P1Operands gather_src{},gather_dst{};
#endif
                    for(size_t i=0;i<m;i++){const auto& x=group[i];auto&s=*slots[rows[x.request].lease.slot];
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                      gather_src[i]=s.t_lm_head.fwht?s.XH:s.X;gather_dst[i]=head_x;
                      [ge copyFromBuffer:gather_src[i] sourceOffset:size_t(x.local_row)*3072*4 toBuffer:gather_dst[i] destinationOffset:i*3072*4 size:3072*4];}
#else
                      [ge copyFromBuffer:(s.t_lm_head.fwht?s.XH:s.X) sourceOffset:size_t(x.local_row)*3072*4 toBuffer:head_x destinationOffset:i*3072*4 size:3072*4];}
#endif
                    [ge endEncoding];auto f=wait(g);if(f!=F::Complete)return f;
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                    p1_after_head(ncprefill::HeadStage::Gather,g,group,gather_src,gather_dst,head_x,nil);
#endif
                    auto h=[head_q commandBuffer];auto he=[h computeCommandEncoder];if(!h||!he)return F::Error;
                    GemvP gp{262144,3072,3072,262144,uint32_t(m),0,MC_Q8_0,0};
                    [he setComputePipelineState:head_pso[m-1]];[he setBuffer:head_weight offset:head_tensor.off atIndex:0];
                    [he setBuffer:head_x offset:0 atIndex:1];[he setBuffer:head_y offset:0 atIndex:2];[he setBytes:&gp length:sizeof(gp) atIndex:3];
                    [he dispatchThreadgroups:MTLSizeMake((262144+7)/8,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                    [he endEncoding];f=wait(h);if(f!=F::Complete)return f;
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                    if(p1globals){P1Operands src{},dst{};for(size_t j=0;j<m;j++){src[j]=head_x;dst[j]=head_y;}
                      p1_after_head(ncprefill::HeadStage::Project,h,group,src,dst,head_x,head_y);}
#endif
                    auto s=[head_q commandBuffer];auto se=[s blitCommandEncoder];if(!s||!se)return F::Error;
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                    P1Operands scatter_src{},scatter_dst{};
                    for(size_t i=0;i<m;i++){const auto&x=group[i];scatter_src[i]=head_y;scatter_dst[i]=slots[rows[x.request].lease.slot]->LOGITS;
                      [se copyFromBuffer:scatter_src[i] sourceOffset:i*262144*4 toBuffer:scatter_dst[i] destinationOffset:size_t(x.local_row)*262144*4 size:262144*4];}
#else
                    for(size_t i=0;i<m;i++){const auto&x=group[i];[se copyFromBuffer:head_y sourceOffset:i*262144*4 toBuffer:slots[rows[x.request].lease.slot]->LOGITS destinationOffset:size_t(x.local_row)*262144*4 size:262144*4];}
#endif
                    [se endEncoding];f=wait(s);if(f!=F::Complete)return f;
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                    if(p1globals){p1_after_head(ncprefill::HeadStage::Scatter,s,group,scatter_src,scatter_dst,nil,head_y);++p1group;}
#endif
                    head_ms+=([h GPUEndTime]-[h GPUStartTime])*1e3;gather_ms+=([g GPUEndTime]-[g GPUStartTime])*1e3;scatter_ms+=([s GPUEndTime]-[s GPUStartTime])*1e3;
                }
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                if(p1globals&&!p1head.finish())p1_active_fail("P1 Q8 exact batch finish");
#endif
                fprintf(stderr,"Q8_SERVICE_COHORT requests=%zu rows=%u head_dispatches=%zu original_dispatches=%zu head_gpu_ms=%.6f gather_gpu_ms=%.6f scatter_gpu_ms=%.6f\n",n,total_rows,groups.size(),n,head_ms,gather_ms,scatter_ms);
                return F::Complete;
            }
          });
        fprintf(stderr,"Q8_SERVICE_COHORT_ENABLED plain_and_greedy_verify=1 stateful_batch=0 dmtp_algorithm_unchanged=1 scratch_bytes=%llu\n",(unsigned long long)(head_in+head_out));
    }
#if !defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
    std::mutex m,vision_lease;std::condition_variable cv;ncslot::VisionRetained vision_retained;
    ncslot::RidTable leases(count);
#endif
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
    // Fresh isolated active factory only: all typed actual global captures,
    // complete static slot records and original head coordinator constructed.
    // Prior --p1-static-probe never reaches this function with p1_banks>0.
    if(p1candidate){
        if(!p1globals||!head_cohort||!p1globals->actual_capture_matches(p1candidate->registry,*p1candidate->pool,true))
            p1_active_fail("P1 active initialization failed before workers");
        for(unsigned i=0;i<4;i++){
            auto& e=*slots[i];auto rec=e.p1_capture_small_slot(i,0,0);p1small[i]=e.p1_capture_bound_bank();
            if(!p1small[i]||ncprefill::record(*p1small[i])!=p1candidate->registry.slots[i].small||
              !e.p1_allocation_only||e.p1_native_poisoned||e.E||e.cur_cb||e.final_a||!rec||
              rec->small!=p1candidate->registry.slots[i].small||rec->weights!=p1candidate->registry.immutable||
              !e.p1_local_permanent_matches(p1candidate->registry,i))
                p1_active_fail("P1 active initialization exact private state");
        }
        // No workers exist yet; all four pre-captures passed, all globals kept.
        // Separate active-only path, reachable only through isolated local test entry.
        for(auto* e:slots)e->p1_allocation_only=false;
    }
#endif
    struct PendingVision {
        uint64_t rid=0,seq=0;double started=0;
        std::string line;
        std::atomic<bool> cancelled{false};
        bool encoding=false;
        std::unique_ptr<ncslot::PreparedCpuVision> result;
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
        std::optional<ncprefill::PayloadReceipt> p1_receipt;
#endif
    };
    constexpr size_t pending_cap=2;
    std::map<uint64_t,std::shared_ptr<PendingVision>> pending;
    std::deque<uint64_t> stage_order;
    bool stage_closing=false;
    std::vector<std::unique_ptr<LineQueue>> inbox;
    for(unsigned i=0;i<count;++i) inbox.push_back(std::make_unique<LineQueue>());
    unsigned ready_count=0;
    auto print_locked=[](const std::string& kind,uint64_t rid,const std::string& msg) {
        printf("%s %llu %s",kind.c_str(),(unsigned long long)rid,msg.c_str());
        if(msg.empty()||msg.back()!='\n') printf("\n");
        fflush(stdout);
    };
    auto reject_locked=[&](uint64_t rid,const std::string& why) {
        print_locked("ERR",rid,why);print_locked("DONE",rid,"0 0 0 0 error 0 0 0");
    };
    // Stage events have no native text slot until VCONT; never invent a slot.
    auto stage_event=[&](PendingVision& job,const char* event,const char* outcome="ok",uint64_t bytes=0){
        fprintf(stderr,"VISION_EVENT pid=%d rid=%llu slot=-1 lease=%llu seq=%llu mono_ns=%llu event=%s outcome=%s retained=%llu row_bytes=%llu budget=%llu\n",
            getpid(),(unsigned long long)job.rid,(unsigned long long)job.rid,(unsigned long long)++job.seq,
            (unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count(),
            event,outcome,(unsigned long long)vision_retained.used(),(unsigned long long)bytes,(unsigned long long)vision_budget);
    };
    // All pending-map and RID changes under m. This function is called only
    // when no CPU worker can retain a reference to the result (queued/ready or joined).
    auto retire_stage=[&](const std::shared_ptr<PendingVision>& job,bool stopped,const std::string& why){
        if(job->result){
            const auto bytes=job->result->lease.bytes();
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
            const auto object=reinterpret_cast<uintptr_t>(job->result.get());
#endif
            job->result.reset();
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
            if(p1candidate&&(!job->p1_receipt||!job->p1_receipt->retire(job->rid,object,bytes,!job->result)))
                p1_active_fail("P1 pending Vision exact retirement");
#endif
            stage_event(*job,"rows_released","ok",bytes);
        }
        if(job->seq)stage_event(*job,"done",stopped?"cancel":"error");
        if(!leases.cancel_reserved(job->rid))exit(5);
        pending.erase(job->rid);
        stage_order.erase(std::remove(stage_order.begin(),stage_order.end(),job->rid),stage_order.end());
        if(stopped)print_locked("DONE",job->rid,"0 0 0 0 stopped 0 0 0");
        else reject_locked(job->rid,why);
        cv.notify_all();
    };
    std::vector<std::thread> workers;
    for(unsigned i=0;i<count;++i) workers.emplace_back([&,i] {
        @autoreleasepool {
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
            P1ServeHooks hooks;
            if(p1candidate){
                hooks.short_ready=[&,i](const ncprefill::ChunkShape& shape){
                    std::lock_guard<std::mutex> lock(m);auto q=p1_identity_locked(i);
                    const bool ok=q&&p1_lease_owned_locked({i,q->rid,q->generation,1})&&p1_slot_free_locked(i)&&p1small[i]&&
                        !p1shapes[i]&&shape.rows<=ncprefill::kPrivateRows&&slots[i]->p1_row_capture_matches(*p1small[i]);
                    if(ok)p1_emit_locked("small_ready","private",p1::Ticket{i,q->rid,q->generation,0},-1,&shape);
                    return ok;
                };
                hooks.borrow=[&,i](const ncprefill::ChunkShape& shape,Engine::P1NativeLoan& loan,bool& cancelled){
                    std::unique_lock<std::mutex> lock(m);cancelled=false;
                    auto q=p1_identity_locked(i);if(!q||p1chunk_sequence==UINT64_MAX||!p1small[i])p1_active_fail("P1 waiter no exact request");
                    const p1::Ticket t{i,q->rid,q->generation,++p1chunk_sequence};
                    if(!p1_lease_owned_locked(t)||!p1_slot_free_locked(i))p1_active_fail("P1 waiter lease mismatch");
                    if(inbox[i]->take_stop()){cancelled=true;return false;}
                    if(!head_cohort->active(*q)||p1shapes[i]||!p1waiters.enqueue(t,true))p1_active_fail("P1 waiter reservation denied");
                    p1shapes[i]=shape;p1_emit_locked("wait","waiting",t,-1,&shape);
                    for(;;){
                        if(!p1_lease_owned_locked(t))p1_active_fail("P1 waiter request changed");
                        if(inbox[i]->take_stop()){
                            if(!p1waiters.remove_exact(t))p1_active_fail("P1 waiter cancellation mismatch");
                            p1shapes[i].reset();p1_emit_locked("wait_cancel","private",t,-1,&shape);
                            cv.notify_all();cancelled=true;return false;
                        }
                        if(!head_cohort->active(*q)||p1candidate->pool->poisoned())p1_active_fail("P1 waiting on invalid request/bank");
                        if(p1waiters.oldest(t)){
                            if(!p1_resource_gate())p1_active_fail("P1 current resource gate before bank grant");
                            auto cell=p1candidate->pool->acquire(t,true,true);
                            if(cell){
                                if(!p1waiters.remove_exact(t)){(void)p1candidate->pool->release(*cell,t,p1::Fence::Unknown,0,false);p1_active_fail("P1 reserved waiter removal failed");}
                                p1_emit_locked("acquire","reserved",t,int(*cell),&shape);
                                if(!p1candidate->banks[*cell]||
                                   !slots[i]->p1_begin_native_loan(loan,*p1candidate->pool,p1candidate->registry,*cell,t,shape,
                                         *p1small[i],*p1candidate->banks[*cell])){
                                    // Exact reservation exists even when begin failed before proof/ownership.
                                    // Never orphan a leased cell or expose it to another worker.
                                    (void)p1candidate->pool->release(*cell,t,p1::Fence::Unknown,0,false);
                                    p1_active_fail("P1 reserved bank begin failed");
                                }
                                p1_emit_locked("bound","bound",t,int(*cell),&shape);
                                cv.notify_all(); // other eligible waiters may use another free bank
                                return true;
                            }
                        }
                        cv.wait(lock); // existing dispatcher mutex/CV, STOP paths notify
                    }
                };
                hooks.poison=[&,i](Engine::P1NativeLoan& loan){
                    std::lock_guard<std::mutex> lock(m);(void)slots[i]->p1_poison_exact(loan,*p1candidate->pool,0);
                };
                hooks.stage_receipt=[&,i](Engine::P1NativeLoan& loan){
                    std::lock_guard<std::mutex> lock(m);
                    if(!loan.proof||!loan.bound||!loan.proof->count||!p1shapes[i]||!loan.full||loan.cell>=4||
                       loan.proof->shape!=*p1shapes[i])return false;
                    const auto t=loan.proof->ticket;
                    const auto& cell=p1candidate->pool->at(loan.cell);
                    if(!p1_lease_owned_locked(t)||!cell.lease||*cell.lease!=t||
                       cell.state!=p1::State::Leased||!slots[i]->p1_row_capture_matches(*loan.full))return false;
                    const auto& stage=loan.proof->received[loan.proof->count-1];
                    p1_emit_locked("stage","bound",t,int(loan.cell),&*p1shapes[i],&stage);return true;
                };
                hooks.return_loan=[&,i](Engine::P1NativeLoan& loan){
                    std::lock_guard<std::mutex> lock(m);
                    if(!loan.proof||p1release_sequence==UINT64_MAX)p1_active_fail("P1 return missing proof or event");
                    const auto t=loan.proof->ticket;const auto cell=loan.cell;
                    if(!p1shapes[i])p1_active_fail("P1 return missing shape");
                    const auto shape=*p1shapes[i];
                    if(!p1_lease_owned_locked(t)||!slots[i]->p1_return_native_loan(loan,*p1candidate->pool,
                      p1candidate->registry,t,++p1release_sequence))p1_active_fail("P1 exact active return");
                    p1shapes[i].reset();p1_emit_locked("release","private",t,int(cell),&shape);
                    cv.notify_all();
                    if(!p1_resource_gate())p1_active_fail("P1 current resource gate after fenced return");
                    return true;
                };
                hooks.final_stop=[&,i](const ncprefill::ChunkShape& shape){
                    std::lock_guard<std::mutex> lock(m);auto q=p1_identity_locked(i);auto& e=*slots[i];
                    if(!q||!p1_lease_owned_locked({i,q->rid,q->generation,1})||!p1_slot_free_locked(i)||p1shapes[i]||
                       shape.image||!shape.last||shape.pos+shape.rows!=shape.total||e.E||!p1small[i]||
                       e.prefill_active_rows!=ncprefill::kPrivateRows||
                       !e.p1_row_capture_matches(*p1small[i])||!e.p1_local_permanent_matches(p1candidate->registry,i))return false;
                    // Short text prefill still owns its private T16 aliases
                    // (final_a is normally Sa/Sb). Large chunks already cleared
                    // the exact completed aliases on loan return. Validate the
                    // actual short final command buffer and keep it strongly
                    // referenced until the receipt; no added GPU wait.
                    id<MTLCommandBuffer> short_cb=nil;uintptr_t short_id=0;
                    if(ncprefill::final_stop_uses_private_chunk(shape.rows)){
                        short_cb=e.cur_cb;
                        if(!short_cb||[short_cb status]!=MTLCommandBufferStatusCompleted||[short_cb error])return false;
                        short_id=reinterpret_cast<uintptr_t>((__bridge const void*)short_cb);
                        if(!short_id||!e.p1_clear_fenced_local_aliases(*p1small[i]))return false;
                    }else if(e.cur_cb||e.final_a)return false;
                    if(e.E||e.cur_cb||e.final_a||!e.p1_row_capture_matches(*p1small[i])||
                       !e.p1_local_permanent_matches(p1candidate->registry,i))return false;
                    p1_emit_locked("final_stop","private",p1::Ticket{i,q->rid,q->generation,0},-1,&shape,nullptr,short_id);
                    return true;
                };
                hooks.payload_receive=[&,i](const ncslot::PreparedCpuVision& prepared){
                    std::lock_guard<std::mutex> lock(m);auto q=p1_identity_locked(i);
                    return q&&p1payloads[i]&&p1_lease_owned_locked({i,q->rid,q->generation,1})&&
                      p1payloads[i]->worker(prepared.rid,prepared.event_seq,reinterpret_cast<uintptr_t>(&prepared),
                        prepared.lease.bytes(),i,q->generation);
                };
                hooks.payload_released=[&,i](const ncslot::PreparedCpuVision& prepared,uint64_t seq,bool rows_empty){
                    std::lock_guard<std::mutex> lock(m);auto q=p1_identity_locked(i);
                    return q&&p1payloads[i]&&p1_slot_free_locked(i)&&p1_lease_owned_locked({i,q->rid,q->generation,1})&&
                      p1payloads[i]->release(prepared.rid,seq,reinterpret_cast<uintptr_t>(&prepared),prepared.lease.bytes(),
                        i,q->generation,rows_empty);
                };
            }
#endif
            run_serve_protocol(*slots[i],ctx,eos_id,name,spec,k,vision,vision_budget,vision_backend,inbox[i].get(),
                [&](const std::string& line) {
                    std::lock_guard<std::mutex> lock(m);
                    const uint64_t rid=leases.current(i);
                    if(!rid) {fprintf(stderr,"multi slot output without lease\n");exit(5);}
                    const auto space=line.find(' ');
                    if(space==std::string::npos) exit(5);
                    const auto kind=line.substr(0,space), body=line.substr(space+1);
                    if(kind=="ERR" || kind=="DONE") {
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                        uint64_t terminal_gen=0;
                        if(p1candidate){
                            auto q=p1_identity_locked(i);
                            if(!q||!p1_lease_owned_locked({i,rid,q->generation,1})||!p1_slot_free_locked(i)||p1shapes[i]||
                              !p1small[i]||!slots[i]->p1_row_capture_matches(*p1small[i])||slots[i]->E||
                              (slots[i]->cur_cb&&([slots[i]->cur_cb status]!=MTLCommandBufferStatusCompleted||[slots[i]->cur_cb error]))||
                              (p1payloads[i]&&p1payloads[i]->phase!=ncprefill::PayloadPhase::Released))
                                p1_active_fail("P1 terminal request has unreleased workspace/payload");
                            terminal_gen=q->generation;
                        }
#endif
                        // Quiescent synchronous request: remove any late STOP
                        // before the slot becomes available or DONE is visible.
                        {std::lock_guard<std::mutex> l(inbox[i]->m);
                         auto& q=inbox[i]->q;q.erase(std::remove(q.begin(),q.end(),"STOP"),q.end());}
                        if(head_cohort&&!head_cohort->finish(i,rid))exit(5);
                        if(!leases.finish(i,rid)) exit(5);
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                        if(p1candidate){
                            p1candidate->registry.slots[i].rid=0;p1candidate->registry.slots[i].generation=0;
                            p1payloads[i].reset();p1_emit_locked("terminal","private",p1::Ticket{i,rid,terminal_gen,0});cv.notify_all();
                        }
#endif
                        if(kind=="ERR") reject_locked(rid,body);
                        else print_locked(kind,rid,body);
                    } else if(kind=="T"||kind=="PP"||kind=="VSTAGE") print_locked(kind,rid,body);
                    else {fprintf(stderr,"unknown slot output\n");exit(5);}
                },[&]{std::lock_guard<std::mutex> lock(m);++ready_count;cv.notify_all();},&vision_lease,cap,[&]{std::lock_guard<std::mutex> lock(m);return leases.current(i);},i,&vision_retained,head_cohort.get(),
                [&](const ncslot::CohortLease& lease,const std::optional<ncslot::CohortRow>& row,int token){
                    std::lock_guard<std::mutex> lock(m);
                    if(!head_cohort||lease.slot!=i||leases.current(i)!=lease.rid)return false;
                    if(row?!head_cohort->commit(*row):!head_cohort->active(lease))return false;
                    print_locked("T",lease.rid,std::to_string(token));return true;
                },[&](const ncslot::CohortRow& row,bool local,const int* tokens,uint32_t consumed){
                    std::lock_guard<std::mutex> lock(m);
                    if(!head_cohort||row.lease.slot!=i||leases.current(i)!=row.lease.rid||!tokens||!consumed||consumed>row.rows)return false;
                    for(uint32_t j=0;j<consumed;++j)if(tokens[j]<0||tokens[j]>=262144)return false;
                    if(!head_cohort->preclaim_verify(row,local)||!head_cohort->commit(row,consumed))return false;
                    // STOP cannot interleave this already-committed accepted round.
                    for(uint32_t j=0;j<consumed;++j)print_locked("T",row.lease.rid,std::to_string(tokens[j]));
                    return true;
                }
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                ,p1candidate?&hooks:nullptr
#endif
                );
        }
    });
    bool ready_safe=false;
    {
        std::unique_lock<std::mutex> lock(m);cv.wait(lock,[&]{return ready_count==count;});
        const uint64_t actual=uint64_t([owner.dev currentAllocatedSize]);
        const uint64_t limit=std::min({cap,owner.effective_ws_bytes(),uint64_t([owner.dev recommendedMaxWorkingSetSize])});
        ready_safe=limit>=reserve && actual<=limit-reserve;
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
        if(p1candidate){
            ready_safe=ready_safe&&p1_resource_gate()&&
              p1globals->actual_capture_matches(p1candidate->registry,*p1candidate->pool,true);
            for(unsigned i=0;i<count&&ready_safe;i++)ready_safe=p1small[i]&&slots[i]->p1_row_capture_matches(*p1small[i]);
        }
#endif
        fprintf(stderr,"native_multi_ready_gate actual=%llu reserve_including_vision=%llu limit=%llu allowed=%d\n",
            (unsigned long long)actual,(unsigned long long)reserve,(unsigned long long)limit,int(ready_safe));
        if(ready_safe) {
            printf("INFO engine=strata-nemochonk-rid-1 arch=nemochonk backend=metal gpus=1 blocks=%zu vocab=262144 chunk=%u vram_experts=14336/14336 model_loads=1 device_row_batch=0 slots=%u mtp=%d spec=%s pack=%s images=%d vision_leases=1 vision_progress=1 vision_cpu_stage=%d kv=%s indexer=fp16\n",
                owner.lids.size(),owner.TMAX,count,spec?1:0,spec?"dmtp5-independent-unverified":"off",name.c_str(),vision&&vision_budget?1:0,stage_cpu_vision?1:0,owner.dsa_kv_format());
            printf("READY %u stop multi=%u\n",ctx,count);fflush(stdout);
        }
    }
    if(!ready_safe){for(auto& q:inbox)q->push("QUIT");for(auto& w:workers)w.join();return 1;}
    std::thread stage_worker;
    if(stage_cpu_vision)stage_worker=std::thread([&]{
        @autoreleasepool {
        while(true) {
            std::shared_ptr<PendingVision> job;
            {
                std::unique_lock<std::mutex> lock(m);
                cv.wait(lock,[&]{return stage_closing||!stage_order.empty();});
                if(stage_order.empty()){if(stage_closing)return;continue;}
                const auto rid=stage_order.front();stage_order.pop_front();
                auto it=pending.find(rid);if(it==pending.end())continue;
                job=it->second;
                if(job->cancelled){retire_stage(job,true,"cancelled");continue;}
                job->encoding=true;job->started=now_s();
                stage_event(*job,"lease_acquired");stage_event(*job,"encoder_begin");
                print_locked("VSTAGE",rid,"encoding 0");
            }
            // Native command was validated before reservation. Use the same
            // percent escaping, tokens and Pixtral geometry as the in-slot path.
            std::string why;bool pressure_failed=false,encoder_entered=false;
            std::unique_ptr<ncslot::PreparedCpuVision> result;
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
            ncprefill::VisionStageReceipt p1stage;
            auto prepare_observed=[&](uint64_t rid,const std::vector<int>& ids,const std::vector<std::string>& paths,
               uint32_t context,ncslot::VisionRetained& retained,uint64_t budget,const ncslot::CpuVisionProbe& probe,
               const ncslot::CpuVisionEncode& encode,const std::function<bool()>& stopped,std::string& why){
                if(!p1globals)return ncslot::prepare_cpu_vision(rid,ids,paths,context,retained,budget,probe,encode,stopped,why);
                if(&retained!=p1globals->vision_pool||budget!=p1globals->inventory.vision.budget)
                    p1_active_fail("P1 CPU Vision original budget/pool mismatch");
                return p1_prepare_cpu_vision_observed(*p1globals,p1stage,rid,ids,paths,context,probe,encode,stopped,why);
            };
#endif
            try {
            std::istringstream ss(job->line);std::string token,idstr;
            ss>>token>>token;std::vector<std::string> paths;std::vector<int> ids;
            while(ss>>token){const auto eq=token.find('=');if(eq==std::string::npos){idstr=token;break;}
                if(token.substr(0,eq)=="image"){const auto v=token.substr(eq+1);std::string path;
                    for(size_t i=0;i<v.size();++i){if(v.compare(i,3,"%20")==0){path+=' ';i+=2;}else if(v.compare(i,3,"%25")==0){path+='%';i+=2;}else path+=v[i];}
                    paths.push_back(std::move(path));}}
            for(size_t i=0,j=0;i<idstr.size();i=j+1){j=idstr.find(',',i);if(j==std::string::npos)j=idstr.size();ids.push_back(std::stoi(idstr.substr(i,j-i)));}
            auto safe=[&](bool before){
                int pressure=0;size_t sz=sizeof(pressure);
                if(sysctlbyname("kern.memorystatus_vm_pressure_level",&pressure,&sz,nullptr,0)!=0||sz!=sizeof(pressure)||pressure!=1)return false;
                const uint64_t limit=std::min({cap,owner.effective_ws_bytes(),uint64_t([owner.dev recommendedMaxWorkingSetSize])});
                const uint64_t now=uint64_t([owner.dev currentAllocatedSize]),reserve=8*ncslot::GIB;
                return limit>reserve&&now<=limit-reserve&&(!before||vision_budget<=limit-reserve-now);
            };
            auto stopped=[&]{if(job->cancelled)return true;pressure_failed=pressure_failed||!safe(false);return pressure_failed;};
            auto progress=[&](const char* stage,double){std::lock_guard<std::mutex> lock(m);print_locked("VSTAGE",job->rid,std::string(stage)+" "+std::to_string((now_s()-job->started)*1e3));};
            if(safe(true)){
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                result=prepare_observed(job->rid,ids,paths,ctx,vision_retained,vision_budget,
#else
                result=ncslot::prepare_cpu_vision(job->rid,ids,paths,ctx,vision_retained,vision_budget,
#endif
                    [&](const std::string& path,uint64_t budget,ncslot::CpuVisionPlan& out,std::string& err){
                        int w=0,h=0;NcPixtralGeometry g;NcPixtralForwardPlan plan;
                        if(!nc_pixtral_probe_file(path,w,h,g,err)||!nc_pixtral_forward_plan(g,w,h,budget,plan,err))return false;
                        out={g.image_embeddings,g.prompt_positions,uint32_t(g.width),uint32_t(g.height)};return true;
                    },
                    [&](const std::string& path,uint64_t budget,std::vector<uint16_t>& rows,ncslot::CpuVisionPlan& out,std::string& err){
                        NcPixtralGeometry g;encoder_entered=true;
                        if(!nc_pixtral_cpu_encode_file(*vision,path,budget,vision_backend.threads,rows,g,err,stopped,progress))return false;
                        out={g.image_embeddings,g.prompt_positions,uint32_t(g.width),uint32_t(g.height)};return true;
                    },stopped,why);
            }else {pressure_failed=true;why="CPU vision staging admission denied (pressure/cap)";}
            }catch(const std::exception& e){why=std::string("CPU vision staging failed: ")+e.what();
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                if(p1candidate)p1stage.invalid=true; // no claimed complete stage on thrown callback
#endif
            }
            {
                std::lock_guard<std::mutex> lock(m);job->encoding=false;
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                if(p1candidate&&result&&(!p1stage.completed||p1stage.invalid||p1stage.rid!=job->rid||
                   result->rid!=job->rid||!result->lease.bytes()||result->lease.bytes()>p1stage.available)){
                    result.reset();p1_active_fail("P1 actual CPU Vision stage receipt invalid");
                }
#endif
                // Encoder callback returned synchronously; no CPU work remains.
                if(job->cancelled||pressure_failed||!result){
                    if(job->cancelled)stage_event(*job,encoder_entered?"encoder_cancel_cpu_complete":"stage_cancel_before_encoder","cancel");
                    else if(pressure_failed)stage_event(*job,encoder_entered?"encoder_pressure_cpu_complete":"stage_pressure_before_encoder","error");
                    if(result){const auto bytes=result->lease.bytes();stage_event(*job,"rows_retained","ok",bytes);
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                        const auto obj=reinterpret_cast<uintptr_t>(result.get());
                        if(p1candidate)job->p1_receipt=ncprefill::PayloadReceipt{job->rid,job->seq,bytes,obj};
#endif
                        result.reset();
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                        if(p1candidate&&(!job->p1_receipt||!job->p1_receipt->retire(job->rid,obj,bytes,!result)))
                            p1_active_fail("P1 cancelled staged result retirement");
#endif
                        stage_event(*job,"rows_released","ok",bytes);}
                    stage_event(*job,"lease_released",job->cancelled?"cancel":"error");
                    retire_stage(job,job->cancelled,why.empty()?"CPU vision stage failed":why);continue;
                }
                stage_event(*job,"encoder_cpu_complete");stage_event(*job,"rows_retained","ok",result->lease.bytes());
                stage_event(*job,"lease_released");result->event_seq=job->seq;result->started=job->started;
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                if(p1candidate)job->p1_receipt=ncprefill::PayloadReceipt{job->rid,job->seq,result->lease.bytes(),
                    reinterpret_cast<uintptr_t>(result.get())};
#endif
                job->result=std::move(result);
                print_locked("VSTAGE",job->rid,"released "+std::to_string((now_s()-job->started)*1e3));
                print_locked("VSTAGE",job->rid,"ready "+std::to_string((now_s()-job->started)*1e3));
            }
        }
        }
    });
    std::string line;
    while(std::getline(std::cin,line)) {
        if(!line.empty()&&line.back()=='\r')line.pop_back();
        if(line=="QUIT"||line=="EXIT")break;
        std::lock_guard<std::mutex> lock(m);
        std::istringstream input(line);std::string command,token;
        input>>command;
        if(command=="STOP") {
            if(!(input>>token)) { // managed close's unscoped STOP intentionally stops all active requests
                for(unsigned i=0;i<count;++i) if(leases.current(i)){
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                    p1_stop_locked(i,leases.current(i));
#endif
                    if(head_cohort)head_cohort->cancel(i,leases.current(i));inbox[i]->push("STOP");}
                std::vector<std::shared_ptr<PendingVision>> jobs;for(auto& p:pending)jobs.push_back(p.second);
                for(auto& job:jobs){job->cancelled=true;if(!job->encoding)retire_stage(job,true,"cancelled");}
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                if(p1candidate)cv.notify_all();
#endif
                continue;
            }
            const auto rid=ncslot::parse_rid(token);
            if(rid) {
                if(auto s=leases.lookup(*rid)){
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                    p1_stop_locked(*s,*rid);
#endif
                    if(head_cohort)head_cohort->cancel(*s,*rid);inbox[*s]->push("STOP");}
                else if(auto it=pending.find(*rid);it!=pending.end()){auto job=it->second;job->cancelled=true;if(!job->encoding)retire_stage(job,true,"cancelled");}
            }
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
            if(p1candidate)cv.notify_all();
#endif
            continue;
        }
        if(command=="VCONT"){
            const auto rid=(input>>token)?ncslot::parse_rid(token):std::optional<uint64_t>{};
            if(!stage_cpu_vision||!rid||input>>token){fprintf(stderr,"malformed staged VCONT ignored\n");continue;}
            auto it=pending.find(*rid);
            if(it==pending.end()){
                // A delayed VCONT after STOP/completion or duplicate after
                // handoff must not produce a second terminal result or kill peers.
                if(leases.stale_or_owned(*rid)){fprintf(stderr,"stale/duplicate staged VCONT ignored\n");continue;}
                reject_locked(*rid,"unknown staged VCONT owner");continue;
            }
            if(!it->second->result){print_locked("VSTAGE",*rid,"handoff_wait 0");continue;}
            // Ready rows may have waited without a text slot. Re-check the
            // original working-set reserve at handoff, not only before encode.
            // reserve already includes entire shared vision budget; do not
            // charge held rows a second time.
            int pressure=0;size_t sz=sizeof(pressure);
            const uint64_t limit=std::min({cap,owner.effective_ws_bytes(),uint64_t([owner.dev recommendedMaxWorkingSetSize])});
            const uint64_t now=uint64_t([owner.dev currentAllocatedSize]);
            if(sysctlbyname("kern.memorystatus_vm_pressure_level",&pressure,&sz,nullptr,0)!=0||sz!=sizeof(pressure)||pressure!=1||
                limit<reserve||now>limit-reserve){auto job=it->second;retire_stage(job,false,"CPU vision handoff admission denied (pressure/cap)");continue;}
            auto slot=leases.claim_reserved(*rid);
            if(!slot){print_locked("VSTAGE",*rid,"handoff_wait 0");continue;}
            auto job=it->second;
            if(head_cohort&&!head_cohort->begin(*slot,*rid)){
                // Reservation was consumed by claim_reserved; active slot, not pending RID.
                if(!leases.finish(*slot,*rid))exit(5);
                if(job->result){const auto bytes=job->result->lease.bytes();
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                    const auto object=reinterpret_cast<uintptr_t>(job->result.get());
#endif
                    job->result.reset();
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                    if(p1candidate&&(!job->p1_receipt||!job->p1_receipt->retire(job->rid,object,bytes,!job->result)))
                        p1_active_fail("P1 rejected staged slot retirement");
#endif
                    stage_event(*job,"rows_released","ok",bytes);}
                stage_event(*job,"done","error");pending.erase(it);
                stage_order.erase(std::remove(stage_order.begin(),stage_order.end(),job->rid),stage_order.end());
                reject_locked(*rid,"cohort lease rejected at staged handoff");cv.notify_all();continue;
            }
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
            if(!p1_register_slot_locked(*slot,*rid))p1_active_fail("P1 exact staged slot registration");
#endif
            fprintf(stderr,"VISION_EVENT pid=%d rid=%llu slot=%u lease=%llu seq=%llu mono_ns=%llu event=handoff outcome=ok retained=%llu row_bytes=%llu budget=%llu\n",
                getpid(),(unsigned long long)*rid,*slot,(unsigned long long)*rid,(unsigned long long)++job->seq,
                (unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count(),
                (unsigned long long)vision_retained.used(),(unsigned long long)job->result->lease.bytes(),(unsigned long long)vision_budget);
            job->result->event_seq=job->seq;
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
            if(p1candidate){
                auto q=p1_identity_locked(*slot);
                if(!q||!job->p1_receipt||p1payloads[*slot]||
                    !job->p1_receipt->hand(*rid,job->seq,reinterpret_cast<uintptr_t>(job->result.get()),
                      job->result->lease.bytes(),*slot,q->generation))
                    p1_active_fail("P1 exact actual staged payload move");
                p1payloads[*slot]=std::move(job->p1_receipt);job->p1_receipt.reset();
            }
#endif
            print_locked("VSTAGE",*rid,"handoff 0");
            inbox[*slot]->push_prepared(std::move(job->line),std::move(job->result));
            pending.erase(it);continue;
        }
        uint64_t rid=0;unsigned rid_count=0;std::string normalized=command;
        while(input>>token) {
            if(token.rfind("rid=",0)==0) {auto n=ncslot::parse_rid(token.substr(4));if(n)rid=*n;++rid_count;}
            else normalized+=" "+token;
        }
        if(rid_count!=1||!rid) {fprintf(stderr,"malformed RID command\n");exit(5);}
        // Do not accept duplicates (even in-flight) or route an unsupported
        // image command as text. The A-lane vision integration is separate.
        if(leases.lookup(rid)||leases.pending(rid)) {fprintf(stderr,"duplicate active RID\n");exit(5);}
        if(!ncslot::valid_text_gen(normalized,ctx,vision&&vision_budget)) {reject_locked(rid,"native multislot invalid GEN (unsupported key, shape, or no image capability)");continue;}
        if(stage_cpu_vision&&normalized.find(" image=")!=std::string::npos){
            if(normalized.size()>(8u<<20)){reject_locked(rid,"CPU vision staged command exceeds 8MiB bound");continue;}
            if(!leases.reserve(rid,pending_cap)){reject_locked(rid,"no fresh or free CPU vision staging reservation");continue;}
            auto job=std::make_shared<PendingVision>();job->rid=rid;job->line=std::move(normalized);
            pending.emplace(rid,job);stage_order.push_back(rid);cv.notify_all();continue;
        }
        auto s=leases.claim(rid);
        if(!s) {reject_locked(rid,"no free or fresh slot lease");continue;}
        if(head_cohort&&!head_cohort->begin(*s,rid)){leases.finish(*s,rid);reject_locked(rid,"cohort lease rejected");continue;}
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
        if(!p1_register_slot_locked(*s,rid))p1_active_fail("P1 exact text slot registration");
#endif
        inbox[*s]->push(std::move(normalized));
    }
    {
        std::lock_guard<std::mutex> lock(m);
        stage_closing=true;
        std::vector<std::shared_ptr<PendingVision>> jobs;for(auto& p:pending)jobs.push_back(p.second);
        for(auto& job:jobs){job->cancelled=true;if(!job->encoding)retire_stage(job,true,"cancelled");}
        cv.notify_all();
        for(unsigned i=0;i<count;++i) {
            if(leases.current(i)){
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
                p1_stop_locked(i,leases.current(i));
#endif
                if(head_cohort)head_cohort->cancel(i,leases.current(i));inbox[i]->push("STOP");}
            inbox[i]->push("QUIT");
        }
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
        if(p1candidate)cv.notify_all();
#endif
    }
    if(stage_worker.joinable())stage_worker.join();
    for(auto& w:workers)w.join();
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
    if(p1candidate){
        head_cohort->shutdown(); // actual join before reading coordinator-owned non-atomic fields
        std::lock_guard<std::mutex> lock(m);
        if(p1globals->head_active||p1globals->poison||vision_retained.used()||!pending.empty()||!stage_order.empty())
            p1_active_fail("P1 global quiescence missing");
        for(unsigned i=0;i<count;i++){
            const auto& rec=p1candidate->registry.slots[i];
            if(leases.current(i)||rec.rid||rec.generation||p1shapes[i]||p1payloads[i]||!p1_slot_free_locked(i)||
               !p1small[i]||!slots[i]->p1_row_capture_matches(*p1small[i])||slots[i]->E||
               (slots[i]->cur_cb&&([slots[i]->cur_cb status]!=MTLCommandBufferStatusCompleted||[slots[i]->cur_cb error])))
                p1_active_fail("P1 terminal slot or bank remains");
        }
        p1_emit_locked("quiescent","private");
    }
#endif
    return 0;
}

// Diagnostic only: hash exactly the active KV bytes and entire initialized GDP state.
static bool cohort_hash_buf(CC_SHA256_CTX& sha,id<MTLBuffer> b,size_t n) {
    if(!b||n>[b length]||n>UINT32_MAX||![b contents]) return false;
    CC_SHA256_Update(&sha,[b contents],CC_LONG(n)); return true;
}
static std::string cohort_hex(CC_SHA256_CTX& sha) {
    unsigned char d[CC_SHA256_DIGEST_LENGTH]; CC_SHA256_Final(d,&sha);
    const char* h="0123456789abcdef"; std::string out; out.reserve(64);
    for(auto x:d){out.push_back(h[x>>4]);out.push_back(h[x&15]);}return out;
}
static bool cohort_receipt(Engine& e,int step,unsigned slot,uint32_t pos,uint64_t lease,int tok) {
    CC_SHA256_CTX lg,kv,gdp,route;CC_SHA256_Init(&lg);CC_SHA256_Init(&kv);CC_SHA256_Init(&gdp);CC_SHA256_Init(&route);
    if(!cohort_hash_buf(lg,e.LOGITS,262144ull*4)||
       !cohort_hash_buf(gdp,e.CONVALL,[e.CONVALL length])||!cohort_hash_buf(gdp,e.RECALL,[e.RECALL length])||
       !cohort_hash_buf(route,e.IDX,10*4)||!cohort_hash_buf(route,e.WGT,10*4))return false;
    const auto n=size_t(pos)+1;
    for(const auto& [lid,b]:e.kc) {
        CC_SHA256_Update(&kv,&lid,sizeof(lid));
        if(!cohort_hash_buf(kv,b,n*e.dsa_kv_row_bytes())||
           !cohort_hash_buf(kv,e.vc.at(lid),n*e.dsa_kv_row_bytes())||
           !cohort_hash_buf(kv,e.ikc.at(lid),n*128*2))return false;
    }
    const auto* v=(const float*)[e.LOGITS contents];
    for(size_t i=0;i<262144;++i)if(!std::isfinite(v[i]))return false;
    printf("COHORT_RECEIPT step=%d slot=%u pos=%u lease=%llu token=%d logits_sha256=%s active_kv_sha256=%s gdp_sha256=%s last_route_scratch_sha256=%s\n",
        step,slot,pos,(unsigned long long)lease,tok,cohort_hex(lg).c_str(),cohort_hex(kv).c_str(),cohort_hex(gdp).c_str(),cohort_hex(route).c_str());
    return true;
}
static ncslot::FenceStatus cohort_wait(id<MTLCommandBuffer> cb,bool submit) {
    if(!cb)return ncslot::FenceStatus::Unknown;
    if(submit)[cb commit]; [cb waitUntilCompleted];
    if([cb status]==MTLCommandBufferStatusCompleted && ![cb error])return ncslot::FenceStatus::Completed;
    if([cb status]==MTLCommandBufferStatusError)return ncslot::FenceStatus::ErrorFenced;
    return ncslot::FenceStatus::Unknown;
}
static int run_slot_probe(Engine& owner, unsigned count, uint64_t cap, uint32_t requested_ctx,
                          const std::string& prompts, int steps,bool cohort_head=false,bool state_receipts=false) {
    if ((count != 1 && count != 2 && count != 4) || !cap || steps < 2 || steps > 64 ||
        owner.maxctx != requested_ctx || owner.prof || owner.trace_f) {
        fprintf(stderr,"slot probe: invalid scope, context stepped down or profiling enabled\n"); return 1;
    }
    std::ifstream in(prompts);
    std::vector<std::vector<int>> ids;
    std::vector<std::string> names;
    std::string line;
    while (std::getline(in,line)) {
        if (line.empty()) continue;
        std::istringstream ss(line); std::string name; ss>>name;
        std::vector<int> x; int v;
        while (ss>>v) { if (v < 0 || v >= 262144) {fprintf(stderr,"slot probe: invalid token\n"); return 1;} x.push_back(v); }
        if (!ss.eof() || x.empty() || uint64_t(x.size())+uint64_t(steps) >= owner.maxctx || ids.size()>=count) {
            fprintf(stderr,"slot probe: invalid prompt count/shape/context\n"); return 1;
        }
        if (name.empty() || std::find(names.begin(),names.end(),name)!=names.end() || std::find(ids.begin(),ids.end(),x)!=ids.end()) {
            fprintf(stderr,"slot probe requires distinct names and prompts for cross-talk evidence\n"); return 1;
        }
        names.push_back(name); ids.push_back(std::move(x));
    }
    if (ids.size()!=count) { fprintf(stderr,"slot probe: expected %u prompts\n",count); return 1; }
    uint64_t slot_bytes=0, owner_lazy=0;
    std::string err;
    if (!owner.execution_slot_bytes(slot_bytes,owner_lazy,err)) {fprintf(stderr,"%s\n",err.c_str()); return 1;}
    const uint64_t initial = [owner.dev currentAllocatedSize];
    const uint64_t recommended = [owner.dev recommendedMaxWorkingSetSize];
    constexpr uint64_t cohort_in=4ull*3072*4, cohort_out=4ull*262144*4;
    uint64_t extra=0;
    if(cohort_head) {
        const auto& w=owner.t_lm_head;
        if(count!=4||!owner.is_gguf||!w.ok||w.code!=MC_Q8_0||w.rows!=262144||w.cols!=3072||
           w.off>[owner.sec1 length]||855638016ull>[owner.sec1 length]-w.off||
           owner.spec_rows||owner.mtp_ok||owner.skip_h||owner.skm||owner.fuse_max_t<1||
           !ncslot::page_bytes(cohort_in,16384,extra)||
           !ncslot::add(extra,cohort_out,extra)||!ncslot::add(owner_lazy,extra,owner_lazy)) {
            fprintf(stderr,"slot cohort refused: exact Q8 head, 4 slots, non-spec plain mode required\n");return 1;
        }
    }
    const ncslot::Admission plan{initial,slot_bytes,owner_lazy,cap,recommended,8*ncslot::GIB,count};
    const auto upper = ncslot::admitted_total(plan);
    if (!upper) { fprintf(stderr,"slot probe: allocation plan denied (device=%llu slot=%llu cap=%llu recommended=%llu)\n",
        (unsigned long long)initial,(unsigned long long)slot_bytes,(unsigned long long)cap,(unsigned long long)recommended); return 1; }
    fprintf(stderr,"slot_probe_plan slots=%u ctx=%u device_before=%llu additional_per_slot=%llu owner_lazy=%llu reserve=%llu admitted_upper=%llu model_loads=1\n",
        count,owner.maxctx,(unsigned long long)initial,(unsigned long long)slot_bytes,(unsigned long long)owner_lazy,
        (unsigned long long)plan.reserve_bytes,(unsigned long long)*upper);
    std::vector<std::unique_ptr<Engine>> owned;
    std::vector<Engine*> slots{&owner};
    for (unsigned i=1;i<count;++i) {
        // Allocate serially and refuse an unexpected native allocation delta
        // before allocating another slot or submitting a GPU operation.
        auto p=owner.make_execution_slot(err);
        if (!p) { fprintf(stderr,"slot probe: %s\n",err.c_str()); return 1; }
        const uint64_t actual=[owner.dev currentAllocatedSize];
        auto observed=plan; observed.current_device_bytes=actual; observed.total_slots=count-i;
        if (!ncslot::admitted_total(observed)) {fprintf(stderr,"slot probe: native allocation exceeds remaining plan\n");return 1;}
        if (actual<initial || actual-initial>slot_bytes*i) {
            fprintf(stderr,"slot probe: unexpected native allocation delta\n");return 1;
        }
        if (p->weight_owner!=&owner || p->map || p->mtp_map) { fprintf(stderr,"slot probe: second owner allocated\n"); return 1; }
        for(auto* prev:slots) if (!p->audit_execution_slot(*prev,err) || !prev->audit_execution_slot(*p,err)) {fprintf(stderr,"%s\n",err.c_str());return 1;}
        slots.push_back(p.get()); owned.push_back(std::move(p));
    }
    id<MTLBuffer> cohort_x=nil,cohort_y=nil; id<MTLComputePipelineState> cohort_pso=nil;
    if(cohort_head) {
        cohort_x=[owner.dev newBufferWithLength:cohort_in options:MTLResourceStorageModePrivate];
        cohort_y=[owner.dev newBufferWithLength:cohort_out options:MTLResourceStorageModePrivate];
        cohort_pso=owner.P("nc_gemv_q8_0_4");
        if(!cohort_x||!cohort_y||!cohort_pso||[cohort_pso threadExecutionWidth]!=32||
           [cohort_pso maxTotalThreadsPerThreadgroup]<128||
           [owner.dev currentAllocatedSize]>*upper)return 1;
        fprintf(stderr,"COHORT_ALLOC logical_scratch=%llu page_budget=%llu device_now=%llu model_loads=1\n",
          (unsigned long long)(cohort_in+cohort_out),(unsigned long long)extra,(unsigned long long)[owner.dev currentAllocatedSize]);
    }
    // Actual allocated buffer isolation: distinct CPU sentinel writes must not bleed across slots.
    for(unsigned i=0;i<count;++i) ((uint32_t*)[slots[i]->IDS contents])[0]=i+100u;
    for(unsigned i=0;i<count;++i) if(((const uint32_t*)[slots[i]->IDS contents])[0]!=i+100u) {fprintf(stderr,"slot probe: writable buffer alias\n");return 1;}
    fprintf(stderr,"slot_probe_allocated device_after=%llu distinct_cpu_ids=1\n",(unsigned long long)[owner.dev currentAllocatedSize]);
    std::vector<uint64_t> tickets;
    std::vector<uint32_t> pos;
    std::vector<std::vector<int>> outputs(count);
    std::vector<double> prefill_ms(count);
    for(unsigned s=0;s<count;++s) {
        Engine& e=*slots[s];
        auto ticket=e.lifecycle.acquire();
        if (!ticket) {fprintf(stderr,"slot probe: lease denied\n");return 1;}
        tickets.push_back(*ticket);
        e.reset();
        e.request_state.invalidate();
        uint32_t p=0;
        const double prefill_start=now_s();
        double prefill_run_wall=0;
        while(p<ids[s].size()) {
            const uint32_t t=std::min<uint32_t>(e.TMAX,uint32_t(ids[s].size())-p);
            memcpy([e.IDS contents],ids[s].data()+p,t*4u);
            const bool last=p+t==ids[s].size();
            prefill_run_wall+=e.run(t,p,last?t-1:0,last?1:0,last);
            p+=t;
        }
        prefill_ms[s]=(now_s()-prefill_start)*1e3;
        pos.push_back(p);
        e.request_state.cached=ids[s];
        const int tok=((const int*)[e.OUTTOK contents])[0];
        if(tok<0||tok>=262144) {fprintf(stderr,"slot probe invalid first token\n");return 1;}
        printf("SLOT_PREFILL slot=%u prompt_tokens=%u host_ms=%.3f native_wait_ms=%.3f first_token_ready=1 sequential_prefill=1\n",s,p,prefill_ms[s],prefill_run_wall*1e3);
        outputs[s].push_back(tok);
        ((int*)[e.IDS contents])[0]=tok;
    }
    // First validate plain greedy independent state; concurrent DMTP is not
    // exercised here even if the optional drafter buffers have been allocated.
    // Row ABI validates host ticket/position relationships only. The current
    // implementation deliberately DOES NOT pass logical arena offsets to the
    // old sequence kernels; those still consume one context per queue.
    uint64_t overlapping_pairs=0, readable_pairs=0;
    double decode_start=now_s();
    const ncslot::Geometry geometry{count,owner.maxctx,uint32_t(owner.gdp_idx.size())};
    const uint64_t weight_owner_id=uint64_t(reinterpret_cast<uintptr_t>(&owner));
    std::vector<double> last_seen(count,decode_start), gap_max(count,0.0);
    for(int g=1;g<steps;++g) {
        std::vector<ncslot::SlotView> views;
        std::vector<ncslot::RowRequest> requests;
        for(unsigned s=0;s<count;++s) {
            if(slots[s]->request_state.cached.size()!=pos[s]) {fprintf(stderr,"slot probe: cached position mismatch\n");return 1;}
            views.push_back({s,weight_owner_id,tickets[s],pos[s],slots[s]->maxctx,ncslot::Phase::PlainDecode,slots[s]->lifecycle.active(tickets[s]),true});
        }
        // Rotate the first submitter each round; fixed order biases the last
        // slot's latency. This is probe ordering, not a production scheduler.
        for(unsigned i=0;i<count;++i) {
            const unsigned s=(unsigned(g-1)+i)%count;
            requests.push_back({s,uint32_t(outputs[s].back()),pos[s],tickets[s]});
        }
        const auto rows=ncslot::make_decode_rows(geometry,views,requests);
        if(!rows) {fprintf(stderr,"slot probe: host row contract rejected\n");return 1;}
        std::vector<id<MTLCommandBuffer>> cbs(count);
        std::vector<double> host_submit(count), host_observed(count);
        if(cohort_head) {
            // The probe holds exclusive leases and is single-threaded. No external CANCEL
            // endpoint. Existing lifecycle and receipt gates reject stale or partial rows.
            auto status=ncslot::FenceStatus::Completed;
            auto fail=[&](ncslot::FenceStatus f) {
                for(unsigned s=0;s<count;++s){slots[s]->request_state.invalidate();slots[s]->lifecycle.finish(tickets[s],f!=ncslot::FenceStatus::Unknown);}
                fprintf(stderr,"COHORT_FAIL no_row_committed fence=%u restart_required=1\n",unsigned(f));
                return 1;
            };
            auto merge=[&](ncslot::FenceStatus f){if(f==ncslot::FenceStatus::Unknown||status==ncslot::FenceStatus::Completed)status=f;};
            auto live=[&](){for(const auto& row:*rows){auto& s=*slots[row.slot];
                if(!s.lifecycle.active(row.lease_generation)||s.request_state.cached.size()!=row.position||
                   s.sec1!=owner.sec1||(row.slot && s.weight_owner!=&owner)||
                   s.t_lm_head.off!=owner.t_lm_head.off||s.t_lm_head.rows!=262144||s.t_lm_head.cols!=3072||
                   s.t_lm_head.code!=MC_Q8_0||s.t_lm_head.fwht!=owner.t_lm_head.fwht)return false;}return true;};
            if(!live())return fail(ncslot::FenceStatus::ErrorFenced);
            const double round_start=now_s();
            for(const auto& row:*rows){unsigned s=row.slot;cbs[s]=slots[s]->submit_cohort_prefix(row.position);host_submit[s]=now_s();}
            for(const auto& row:*rows)merge(cohort_wait(cbs[row.slot],false));
            if(status!=ncslot::FenceStatus::Completed)return fail(status);
            if(!live())return fail(ncslot::FenceStatus::ErrorFenced);
            const double prefix_end=now_s();
            auto gather=[owner.q commandBuffer];auto ge=[gather blitCommandEncoder];
            if(!gather||!ge)return fail(ncslot::FenceStatus::ErrorFenced);
            for(size_t i=0;i<rows->size();++i){auto& s=*slots[(*rows)[i].slot];auto b=s.t_lm_head.fwht?s.XH:s.X;
                [ge copyFromBuffer:b sourceOffset:0 toBuffer:cohort_x destinationOffset:i*3072*4 size:3072*4];}
            [ge endEncoding];status=cohort_wait(gather,true);if(status!=ncslot::FenceStatus::Completed)return fail(status);
            auto hc=[owner.q commandBuffer];auto he=[hc computeCommandEncoder];if(!hc||!he)return fail(ncslot::FenceStatus::ErrorFenced);
            GemvP gp{262144,3072,3072,262144,4,0,MC_Q8_0,0};
            [he setComputePipelineState:cohort_pso];[he setBuffer:owner.sec1 offset:owner.t_lm_head.off atIndex:0];
            [he setBuffer:cohort_x offset:0 atIndex:1];[he setBuffer:cohort_y offset:0 atIndex:2];[he setBytes:&gp length:sizeof(gp) atIndex:3];
            [he dispatchThreadgroups:MTLSizeMake((262144+7)/8,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [he endEncoding];status=cohort_wait(hc,true);if(status!=ncslot::FenceStatus::Completed)return fail(status);
            if(!live())return fail(ncslot::FenceStatus::ErrorFenced);
            auto scatter=[owner.q commandBuffer];auto se=[scatter blitCommandEncoder];if(!scatter||!se)return fail(ncslot::FenceStatus::ErrorFenced);
            for(size_t i=0;i<rows->size();++i)[se copyFromBuffer:cohort_y sourceOffset:i*262144*4 toBuffer:slots[(*rows)[i].slot]->LOGITS destinationOffset:0 size:262144*4];
            [se endEncoding];status=cohort_wait(scatter,true);if(status!=ncslot::FenceStatus::Completed)return fail(status);
            if(!live())return fail(ncslot::FenceStatus::ErrorFenced);
            const double head_end=now_s();
            printf("COHORT_HEAD step=%d prefix_wall_ms=%.6f gather_gpu_ms=%.6f head_only_gpu_ms=%.6f scatter_gpu_ms=%.6f boundary_wall_ms=%.6f rows=4\n",g,
              (prefix_end-round_start)*1e3,([gather GPUEndTime]-[gather GPUStartTime])*1e3,([hc GPUEndTime]-[hc GPUStartTime])*1e3,
              ([scatter GPUEndTime]-[scatter GPUStartTime])*1e3,(head_end-prefix_end)*1e3);
            // Final argmax writes same OUTTOK/IDS per-slot as old path; no host token commit yet.
            for(const auto& row:*rows)cbs[row.slot]=slots[row.slot]->submit_cohort_argmax(g&7);
        } else {
        for(const auto& row:*rows) {
            const unsigned s=row.slot;
            cbs[s]=slots[s]->submit_decode(row.position,g&7);
            host_submit[s]=now_s();
        }
        }
        // Always wait all submissions, even if the first queue errors. Never
        // release/reuse another context while its own fence is still unknown.
        auto fence=ncslot::FenceStatus::Completed;
        for(const auto& row:*rows) {
            const unsigned s=row.slot;
            [cbs[s] waitUntilCompleted];
            host_observed[s]=now_s();
            if(!cbs[s] || ([cbs[s] status]!=MTLCommandBufferStatusCompleted && [cbs[s] status]!=MTLCommandBufferStatusError))
                fence=ncslot::FenceStatus::Unknown;
            else if (([cbs[s] error] || [cbs[s] status]==MTLCommandBufferStatusError) && fence!=ncslot::FenceStatus::Unknown)
                fence=ncslot::FenceStatus::ErrorFenced;
        }
        std::vector<ncslot::RowReceipt> receipts;
        if(fence==ncslot::FenceStatus::Completed) for(const auto& row:*rows) {
            const unsigned s=row.slot;
            const int tok=((const int*)[slots[s]->OUTTOK contents])[g&7];
            receipts.push_back({s,row.position,uint32_t(tok),row.lease_generation,tok>=0&&tok<262144});
        }
        if(state_receipts&&fence==ncslot::FenceStatus::Completed) {
            // Verify every diagnostic receipt before changing any cached state or output vector.
            for(const auto& r:receipts)if(!cohort_receipt(*slots[r.slot],g,r.slot,r.position,r.lease_generation,int(r.sampled_token))) {
                fence=ncslot::FenceStatus::ErrorFenced;break;
            }
        }
        const auto disposition=ncslot::classify_completion(*rows,fence,receipts);
        if(disposition!=ncslot::BatchDisposition::CommitRows) {
            for(unsigned i=0;i<count;++i) {
                slots[i]->request_state.invalidate();
                slots[i]->lifecycle.finish(tickets[i],disposition!=ncslot::BatchDisposition::PoisonRows);
            }
            fprintf(stderr,"slot probe: round not committed, disposition=%u; invalidate/restart required\n",unsigned(disposition));return 1;
        }
        for(const auto& receipt:receipts) {
            const unsigned s=receipt.slot;
            const double begin=[cbs[s] GPUStartTime], end=[cbs[s] GPUEndTime];
            const double submit_ms=(host_submit[s]-decode_start)*1e3, observed_ms=(host_observed[s]-decode_start)*1e3;
            gap_max[s]=std::max(gap_max[s],(host_observed[s]-last_seen[s])*1e3);
            last_seen[s]=host_observed[s];
            printf("SLOT_TIMELINE step=%d slot=%u pos=%u gpu_begin=%.9f gpu_end=%.9f host_submitted_ms=%.3f host_completion_observed_ms=%.3f\n",
                g,s,pos[s],begin,end,submit_ms,observed_ms);
            for(unsigned j=0;j<s;++j) {
                const double b2=[cbs[j] GPUStartTime], e2=[cbs[j] GPUEndTime];
                if(begin>0 && end>begin && b2>0 && e2>b2) {
                    ++readable_pairs;
                    if(std::min(end,e2)>std::max(begin,b2)) ++overlapping_pairs;
                }
            }
            outputs[s].push_back(int(receipt.sampled_token));
            slots[s]->request_state.cached.push_back(outputs[s][size_t(g-1)]);
            ++pos[s];
        }
    }
    for(unsigned s=0;s<count;++s) {
        if(!slots[s]->lifecycle.finish(tickets[s],true)) return 1;
        printf("SLOT_LATENCY slot=%u prefill_ms=%.3f decode_window_ms=%.3f observed_max_gap_ms=%.3f generated=%u dmtp_exercised=0\n",s,prefill_ms[s],(last_seen[s]-decode_start)*1e3,gap_max[s],unsigned(outputs[s].size()));
        printf("SLOT_TOKENS slot=%u prompt=%u name=%s:",s,(unsigned)ids[s].size(),names[s].c_str());
        for(int x:outputs[s]) printf(" %d",x);
        printf("\n");
    }
    printf("SLOT_PROBE slots=%u plain_greedy=1 gpu_overlapping_pairs=%llu timestamp_pairs=%llu host_row_contract=1 device_row_batch=0 no_parallel_claim=1\n",
           count,(unsigned long long)overlapping_pairs,(unsigned long long)readable_pairs);
    if(cohort_head)printf("COHORT_MODE head_only=1 stateful_batch=0 model_loads=1 receipts=%d\n",int(state_receipts));
    return 0;
}

int main(int argc, char** argv) {
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
    std::optional<ncprefill::ProbeArgs> p1_probe;
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
    std::optional<ncprefill::ActiveProbeArgs> p1_active_probe;
    bool p1_active_requested=false;
    for(int i=1;i<argc;i++)if(std::string_view(argv[i])=="--p1-active-probe")p1_active_requested=true;
    if(p1_active_requested){
        std::vector<std::string> raw;for(int i=1;i<argc;i++)raw.emplace_back(argv[i]);
        p1_active_probe=ncprefill::parse_active_probe(raw);
        ncprefill::ProbeMap nc;bool unique=true;
        for(char** e=*_NSGetEnviron();e&&*e;e++){
            std::string_view v=*e;const auto pos=v.find('=');
            if(v.starts_with("NC_")&&pos!=std::string_view::npos)
                unique &= nc.emplace(std::string(v.substr(0,pos)),std::string(v.substr(pos+1))).second;
        }
        struct stat in{},out{},err{};
        if(!p1_active_probe||!unique||!ncprefill::active_probe_environment(nc)||
           fstat(STDIN_FILENO,&in)||fstat(STDOUT_FILENO,&out)||fstat(STDERR_FILENO,&err)||
           !S_ISFIFO(in.st_mode)||!S_ISFIFO(out.st_mode)||!S_ISFIFO(err.st_mode)){
            fprintf(stderr,"P1 active exact isolated argv/environment/three local pipes rejected\n");return 2;
        }
        std::error_code ec;
        if(!p1_probe_files(p1_active_probe->files)||
           !std::filesystem::is_regular_file(p1_active_probe->mmproj,ec)||ec||
           std::filesystem::file_size(p1_active_probe->mmproj,ec)!=ncprefill::kActiveMmprojBytes||ec){
            fprintf(stderr,"P1 active pinned model/DMTP/official metallib/mmproj geometry rejected\n");return 2;
        }
    }
#endif
    bool p1_requested=false;
    for(int i=1;i<argc;i++)if(std::string_view(argv[i])=="--p1-static-probe")p1_requested=true;
    if(p1_requested){
        std::vector<std::string> raw;for(int i=1;i<argc;i++)raw.emplace_back(argv[i]);
        p1_probe=ncprefill::parse_probe(raw);
        ncprefill::ProbeMap nc;
        bool unique=true;
        for(char** e=*_NSGetEnviron();e&&*e;e++){
            std::string_view v=*e;const auto pos=v.find('=');
            if(v.starts_with("NC_")&&pos!=std::string_view::npos)
                unique &= nc.emplace(std::string(v.substr(0,pos)),std::string(v.substr(pos+1))).second;
        }
        if(!p1_probe||!unique||!ncprefill::probe_environment(nc)){
            fprintf(stderr,"P1 exact standalone argv/environment rejected\n");return 2;
        }
        if(!p1_probe_files(*p1_probe)){
            fprintf(stderr,"P1 known model shard/DMTP sizes or official metallib rejected\n");return 2;
        }

    }
#endif
    std::string model, metallib, prompts, outf, mmproj, r8_runtime_path, r8_runtime_text;
    bool metallib_explicit=false;
    bool dsa_kv_q4 = false;
    uint64_t vision_budget=0;
    int gen = 16;
    unsigned slot_probe = 0, serve_slots = 0;
    bool slot_cohort_head=false, slot_cohort_receipts=false, serve_q8_head_cohort=false;
    uint64_t slot_cap = 0;
    uint32_t ctx = 32768;
    bool all_logits = false;
    std::string trace_path, bench_name; int max_blocks = 1000; uint32_t gemm_min = 16, bench_m = 512, fuse_max = 8, draft_k = 2; std::string spec_pack; bool no_mps = false, no_mpp = false, no_pipe = false, no_spec = false; std::string golden_in, golden_out; bool serve = false; int eos_id = 2;
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
    if(p1_active_probe){
        model=p1_active_probe->files.model;metallib=p1_active_probe->files.metallib;metallib_explicit=true;
        spec_pack=p1_active_probe->files.spec;mmproj=p1_active_probe->mmproj;
        serve=true;serve_slots=4;serve_q8_head_cohort=true;slot_cap=85*ncslot::GIB;
        ctx=262144;draft_k=1;dsa_kv_q4=true;vision_budget=ncprefill::kVisionBudget;
    }else
#endif
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(argv[++i]); };
        if (a == "--version") { printf("strata-nemochonk %s (metal)\n", NEMOCHONK_VERSION); return 0; }
        else if (a == "--help" || a == "-h") { printf("strata-nemochonk %s (metal)\nusage: strata-nemochonk --model PACK [--metallib LIB] (--serve | --prompts FILE) [--gen N] [--ctx N] [--kv fp16|q4_0]\n  --serve  the line protocol of serve/server.py on stdin / stdout\n", NEMOCHONK_VERSION); return 0; }
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
        else if (a == "--p1-static-probe") {if(!p1_probe)return 2;(void)nx();}
#endif
        else if (a == "--slot-probe") { if (i+1>=argc) return 1; const auto n=nx(); if(n!="1"&&n!="2"&&n!="4") return 1; slot_probe=unsigned(atoi(n.c_str())); }
        else if (a == "--slot-cohort-q8-head") slot_cohort_head=true;
        else if (a == "--slot-cohort-receipts") slot_cohort_receipts=true;
        else if (a == "--serve-q8-head-cohort") serve_q8_head_cohort=true;
        else if (a == "--serve-slots") { if(i+1>=argc) return 1;const auto n=nx();if(n!="2"&&n!="4")return 1;serve_slots=unsigned(atoi(n.c_str())); }
        else if (a == "--slot-cap-gib") { if(i+1>=argc) return 1; const auto n=nx(); char* end=nullptr; const auto g=strtoull(n.c_str(),&end,10); if(!g||g>1024||!end||*end) return 1; slot_cap=g*ncslot::GIB; }
        else if (a == "--kv") { if(i+1>=argc){fprintf(stderr,"--kv requires fp16 or q4_0\n");return 1;} const auto fmt=nx(); if(fmt=="fp16")dsa_kv_q4=false; else if(fmt=="q4_0"||fmt=="q4")dsa_kv_q4=true;else{fprintf(stderr,"unsupported Metal KV format: %s (expected fp16 or q4_0)\n",fmt.c_str());return 1;} }
        else if (a == "--model") model = nx();
        else if (a == "--metallib") {if(i+1>=argc)return 2;metallib=nx();metallib_explicit=true;}
        else if (a == "--r8-runtime-msl") {if(i+1>=argc||!r8_runtime_path.empty())return 2;r8_runtime_path=nx();if(r8_runtime_path.empty())return 2;}
        else if (a == "--mmproj") {if(i+1>=argc)return 2;mmproj=nx();}
        else if (a == "--vision-budget-mib") {
            if(i+1>=argc)return 2;
            std::string v=nx();char* end=nullptr;errno=0;
            const auto mb=strtoull(v.c_str(),&end,10);
            if(errno||v.empty()||v[0]=='-'||!end||*end||!mb||mb>UINT64_MAX/(1ull<<20))return 2;
            vision_budget=mb*(1ull<<20);
        }
        else if (a == "--prompts") prompts = nx();
        else if (a == "--out") outf = nx();
        else if (a == "--gen") gen = atoi(nx().c_str());
        else if (a == "--ctx") ctx = uint32_t(strtoull(nx().c_str(), nullptr, 10));
        else if (a == "--all-logits") all_logits = true;
        else if (a == "--trace") trace_path = nx();
        else if (a == "--max-blocks") max_blocks = atoi(nx().c_str());
        else if (a == "--bench") bench_name = nx();
        else if (a == "--bench-m") bench_m = uint32_t(atoi(nx().c_str()));
        else if (a == "--gemm-min") gemm_min = uint32_t(atoi(nx().c_str()));
        else if (a == "--fuse-max") fuse_max = uint32_t(atoi(nx().c_str()));
        else if (a == "--no-mps") no_mps = true;
        else if (a == "--no-pipe") no_pipe = true;
        else if (a == "--no-spec") no_spec = true;
        else if (a == "--serve") serve = true;
        else if (a == "--eos") eos_id = atoi(nx().c_str());
        else if (a == "--golden-in") golden_in = nx();
        else if (a == "--golden-out") golden_out = nx();
        else if (a == "--no-mpp") no_mpp = true;
        else if (a == "--spec-pack") spec_pack = nx();
        else if (a == "--draft-k") draft_k = uint32_t(atoi(nx().c_str()));
    }
    if (serve && spec_pack.empty() && !no_spec && !getenv("NC_SPEC_OFF") && !model.empty()) {
        std::error_code ec;
        auto mdir = std::filesystem::path(model).parent_path();
        const std::filesystem::path cands[2] = {
            mdir / "NemoChonk-Nano-95B-A7B-DMTP5.strata",
            mdir.parent_path() / "NemoChonk-Nano-95B-A7B-DMTP5.strata"
        };
        for (const auto& c : cands) {
            if (std::filesystem::exists(c, ec) && std::filesystem::is_regular_file(c, ec)) {
                spec_pack = c.string();
                break;
            }
        }
    }
    if (metallib.empty()) {  // the metallib sits next to the executable
        char buf[4096];
        uint32_t sz = sizeof(buf);
        if (_NSGetExecutablePath(buf, &sz) == 0) {
            std::string exe = std::filesystem::path(buf).lexically_normal().string();
            metallib = (std::filesystem::path(exe).parent_path() / "nc_kernels.metallib").string();
        }
    }
    if (model.empty() || metallib.empty() || (prompts.empty() && !serve && bench_name.empty() && golden_in.empty()
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
         && !p1_probe
#endif
         )) {
        fprintf(stderr, "usage: %s --model PACK --metallib LIB --prompts FILE [--gen N] [--out F] [--ctx N] [--all-logits]\n", argv[0]);
        return 1;
    }
    if (slot_cap && !slot_probe && !serve_slots
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
        && !p1_probe
#endif
        ) { fprintf(stderr,"--slot-cap-gib is for an explicit slot probe only\n"); return 1; }
    if (slot_probe != 0 && (serve || !slot_cap || prompts.empty() || gen<2 || gen>64 || !trace_path.empty() || !bench_name.empty() || !golden_in.empty() || max_blocks!=1000)) {
        fprintf(stderr,"slot probe requires --prompts, explicit --slot-cap-gib, 2..64 generated tokens, and no serve/debug/benchmark mode\n"); return 1;
    }
    if ((slot_cohort_head||slot_cohort_receipts) &&
        (slot_probe!=4||serve||serve_slots||!spec_pack.empty()||!no_spec||
         getenv("NC_PROF")||getenv("NC_SKIP")||getenv("NC_SKIPM")||fuse_max<1)) {
        fprintf(stderr,"slot cohort options require isolated --slot-probe 4 --no-spec and no debug/serve\n");return 1;
    }
    if (serve_q8_head_cohort && (!serve || serve_slots!=4 || slot_probe || slot_cohort_head || slot_cohort_receipts || fuse_max<1)) {
        fprintf(stderr,"service Q8 cohort requires --serve --serve-slots 4, experimental plain subset only\n");return 1;
    }
    if (serve_slots && (!serve || slot_probe || !slot_cap || !trace_path.empty() || !bench_name.empty() || !golden_in.empty() || max_blocks!=1000 || getenv("NC_PROF") || getenv("NC_SKIP") || getenv("NC_SKIPM"))) { fprintf(stderr,"explicit multislot requires clean --serve, explicit cap and no debug modes\n");return 1; }
    const char* xsv_mode=getenv("NC_R8_XSV_NT8");
    if(xsv_mode && (bench_name!="x0-forward-r8" || (strcmp(xsv_mode,"0")&&strcmp(xsv_mode,"1")))){
        fprintf(stderr,"NC_R8_XSV_NT8 is isolated x0-forward-r8 only (0/1)\n");return 2;
    }
    const char* km=getenv("NC_R8_K0_MASK");
    if(km && (strlen(km)!=1 || km[0]<'0' || km[0]>'7' || bench_name!="x0-forward-r8" || !xsv_mode || strcmp(xsv_mode,"1") || r8_runtime_path.empty() || getenv("NC_FR1") || getenv("NC_FR2"))){fprintf(stderr,"K0 mask isolated runtime ON only, R4/R2 defaults\n");return 2;}
    const char* f1=getenv("NC_R81_F1_Q8_MULTI");
    if(f1&&((strcmp(f1,"0")&&strcmp(f1,"1"))||!km||strcmp(km,"7")||
        bench_name!="x0-forward-r8"||!xsv_mode||strcmp(xsv_mode,"1")||r8_runtime_path.empty())){
        fprintf(stderr,"K0 F1 requires exact runtime ON K0 mask7 and explicit 0/1 arm\n");return 2;
    }
    const char* runtime_pin=getenv("NC_R8_XSV_MSL_SHA256");
    if(!r8_runtime_path.empty() || runtime_pin){
        constexpr std::string_view old="d37995da31c82cb9596a7ea696655031288e3299018f1f911939cb1ae6eb5372";
        constexpr std::string_view next="14b91e0e2c9367b289ad47e430e42436ebc1a26e76b9a2185c8a29af4aa62f0d";
        constexpr std::string_view combined="ff1663fb5a861134fd4235944c3b8cb0b4b0b5b35dcd7f6a517fd6f5b33290e8";
        const std::string_view expected=f1?combined:(runtime_pin&&std::string_view(runtime_pin)==next?next:old);
        if(km&&km[0]!='0'&&expected!=next&&expected!=combined){fprintf(stderr,"K0 requires new exact source SHA\n");return 2;}
        if(r8_runtime_path.empty()||!runtime_pin||std::string_view(runtime_pin)!=expected||bench_name!="x0-forward-r8"||
           !xsv_mode||metallib_explicit||getenv("NC_R8_XSV_METALLIB_SHA256")){
            fprintf(stderr,"R8 runtime MSL requires exact tested SHA pin, explicit x0 benchmark mode, no --metallib/offline pin\n");return 2;
        }
        std::error_code ec;
        if(!std::filesystem::is_regular_file(r8_runtime_path,ec)){fprintf(stderr,"R8 runtime MSL source type rejected\n");return 2;}
        std::ifstream ms(r8_runtime_path,std::ios::binary|std::ios::ate);
        const auto n=ms.tellg();if(n<=0||n>std::streamoff(1ull<<20)){fprintf(stderr,"R8 runtime MSL size gate\n");return 2;}
        r8_runtime_text.resize(size_t(n));ms.seekg(0);
        if(!ms.read(r8_runtime_text.data(),n)||ms.peek()!=std::char_traits<char>::eof()||ms.bad()){
            fprintf(stderr,"R8 runtime MSL incomplete bytes\n");return 2;
        }
        unsigned char digest[CC_SHA256_DIGEST_LENGTH];CC_SHA256(r8_runtime_text.data(),CC_LONG(r8_runtime_text.size()),digest);
        const char*h="0123456789abcdef";std::string actual;for(auto c:digest){actual.push_back(h[c>>4]);actual.push_back(h[c&15]);}
        if(actual!=expected){fprintf(stderr,"R8 runtime MSL source SHA mismatch\n");return 2;}
    }
    if(xsv_mode && !strcmp(xsv_mode,"1") && r8_runtime_text.empty()){
        const char* pin=getenv("NC_R8_XSV_METALLIB_SHA256");
        if(!pin||strlen(pin)!=64||std::string_view(pin)=="3a4485636e7ccb75fa73bc87d41f6deb9c02f4157fd644c1d60ac93bab1393ba"){
            fprintf(stderr,"R8 XSV requires pinned new exact-source metallib; original official library rejected\n");return 2;
        }
        std::ifstream ms(metallib,std::ios::binary);if(!ms){fprintf(stderr,"R8 XSV metallib open failed\n");return 2;}
        CC_SHA256_CTX sh;CC_SHA256_Init(&sh);std::array<char,65536> buf{};
        uint64_t bytes=0;while(ms.read(buf.data(),buf.size())||ms.gcount()){
            const auto n=ms.gcount();bytes+=uint64_t(n);
            if(bytes>(256ull<<20)){fprintf(stderr,"R8 XSV metallib exceeds diagnostic bound\n");return 2;}
            CC_SHA256_Update(&sh,buf.data(),CC_LONG(n));
        }
        if(!ms.eof()||ms.bad()||!bytes){fprintf(stderr,"R8 XSV metallib incomplete\n");return 2;}
        unsigned char digest[CC_SHA256_DIGEST_LENGTH];CC_SHA256_Final(digest,&sh);
        const char*h="0123456789abcdef";std::string actual;
        for(auto k:digest){actual.push_back(h[k>>4]);actual.push_back(h[k&15]);}
        if(actual!=pin){fprintf(stderr,"R8 XSV metallib SHA256 mismatch\n");return 2;}
    }
    if (bench_name=="x0-forward-r8") {
        const char* ro=getenv("NC_MAP_RO");const char* repack=getenv("NC_REPACK");const char* tmax=getenv("NC_TMAX");
        if (serve || slot_probe || serve_slots || slot_cap || slot_cohort_head || slot_cohort_receipts || serve_q8_head_cohort ||
            !spec_pack.empty() || !trace_path.empty() || !mmproj.empty() || !golden_in.empty() || !golden_out.empty() ||
            !prompts.empty() || !outf.empty() || all_logits || !no_spec || !dsa_kv_q4 || ctx!=4096 || max_blocks!=1000 ||
            gemm_min!=16 || fuse_max!=8 || no_mps || no_mpp || !ro || strcmp(ro,"1") || !repack || strcmp(repack,"0") ||
            !tmax || strcmp(tmax,"256") || getenv("NC_SKIP") || getenv("NC_SKIPM") || getenv("NC_TS") || getenv("NC_CONC") ||
            getenv("NC_DENSE_MPP") || getenv("NC_FIXEXP") || getenv("NC_NOFUSED") || getenv("NC_S1OLD") ||
            getenv("NC_MAX_WS_GIB") || getenv("NC_NOXS3") || getenv("NC_MV3") ||
            getenv("NC_ER") || getenv("NC_FR1") || getenv("NC_FR2") || getenv("NC_FWR")) {
            fprintf(stderr,"R8 X0 requires isolated target-only Q4 ctx4096 TMAX256 NC_MAP_RO=1 NC_REPACK=0 --no-spec and unchanged paths\n");
            return 2;
        }
    }
    const char* mx_source=getenv("NC_MXFP4_METAL_SOURCE");
    constexpr std::string_view mx_pin="9acd86651c5196df91a1c772b492e2fdf5a43e815cb72704dfc063043c490196";
    if(mx_source){
        const char* ro=getenv("NC_MAP_RO"); const char* rep=getenv("NC_REPACK");
        if(!*mx_source||!r8_runtime_path.empty()||runtime_pin||xsv_mode||km||f1||!bench_name.empty()||
           !ro||strcmp(ro,"1")||!rep||strcmp(rep,"0")||getenv("NC_SKIP")||getenv("NC_SKIPM")){
            fprintf(stderr,"MXFP4 runtime requires pinned source, NC_MAP_RO=1, NC_REPACK=0, no R8/debug modes\n");return 2;
        }
        std::error_code ec;
        if(!std::filesystem::is_regular_file(mx_source,ec)){fprintf(stderr,"MXFP4 source type rejected\n");return 2;}
        std::ifstream ms(mx_source,std::ios::binary|std::ios::ate);
        const auto n=ms.tellg();if(n<=0||n>std::streamoff(1ull<<20)){fprintf(stderr,"MXFP4 source size gate\n");return 2;}
        r8_runtime_text.resize(size_t(n));ms.seekg(0);
        if(!ms.read(r8_runtime_text.data(),n)||ms.peek()!=std::char_traits<char>::eof()||ms.bad())return 2;
        unsigned char digest[CC_SHA256_DIGEST_LENGTH];CC_SHA256(r8_runtime_text.data(),CC_LONG(r8_runtime_text.size()),digest);
        const char*h="0123456789abcdef";std::string actual;for(auto c:digest){actual.push_back(h[c>>4]);actual.push_back(h[c&15]);}
        if(actual!=mx_pin){fprintf(stderr,"MXFP4 source SHA mismatch\n");return 2;}
    }
    bool mx_exact=false,mx_release=false,mx_audit=false;
    auto mxflag=[&](const char* name,bool& value){
        const char* v=getenv(name); if(!v)return true;
        if(strcmp(v,"0")&&strcmp(v,"1"))return false;
        value=!strcmp(v,"1");return !value||mx_source;
    };
    if(!mxflag("NC_MXFP4_EXACT_CHUNKS",mx_exact)||!mxflag("NC_MXFP4_TRUNK_SRC_RELEASE",mx_release)||
       !mxflag("NC_MXFP4_RESIDENCY_AUDIT",mx_audit)||(mx_release&&!mx_exact)){
        fprintf(stderr,"MXFP4 memory opts require exact pinned MXFP4, strict 0/1; source release requires exact chunks\n");return 2;
    }
    Engine eng; eng.dsa_kv_q4 = dsa_kv_q4;eng.mxfp4_source=mx_source!=nullptr;
    eng.mxfp4_exact_chunks=mx_exact;eng.mxfp4_release_trunk=mx_release;eng.mxfp4_residency_audit=mx_audit;
    eng.r8_runtime_msl_text=std::move(r8_runtime_text);if(mx_source)eng.r8_runtime_msl_sha=mx_pin;else if(runtime_pin)eng.r8_runtime_msl_sha=runtime_pin;
    std::string err;
    NcPixtralSource vision;
    if(!mmproj.empty() && (!serve || !vision_budget || !vision.open_header(mmproj,err))){fprintf(stderr,"vision requires --serve, explicit budget, valid Pixtral GGUF: %s\n",err.c_str());return 2;}
    ncslot::VisionBackendConfig vision_backend;
    if(!ncslot::vision_backend_config(getenv("NC_VISION_BACKEND"),getenv("NC_VISION_CPU_THREADS"),vision.ready(),vision.q8(),vision_backend,err)){
        fprintf(stderr,"vision backend rejected: %s\n",err.c_str());return 2;
    }
    const char* stage_env=getenv("NC_VISION_CPU_STAGE");
    const bool stage_cpu_vision=stage_env&&std::string_view(stage_env)=="1";
    if(stage_env&&std::string_view(stage_env)!="0"&&!stage_cpu_vision){fprintf(stderr,"NC_VISION_CPU_STAGE must be 0 or 1\n");return 2;}
    if(stage_cpu_vision&&(!vision_backend.cpu||!serve_slots)){fprintf(stderr,"CPU stage requires explicit CPU Vision and multislot\n");return 2;}
    if(vision.ready())fprintf(stderr,"[pixtral] backend=%s weights=%s cpu_threads=%u shared_budget=%llu\n",
        vision_backend.cpu?"cpu":"mps",vision.q8()?"q8_0+f32":"bf16+f32",vision_backend.threads,(unsigned long long)vision_budget);
    double t0 = now_s();
    if (!eng.load(model, metallib, ctx, err)) { fprintf(stderr, "load failed: %s\n", err.c_str()); return 1; }
    if(vision.ready() && !eng.is_gguf){fprintf(stderr,"Pixtral GGUF vision requires GGUF text model\n");return 2;}
    fprintf(stderr, "loaded in %.2fs (device %s)\n", now_s() - t0, [[eng.dev name] UTF8String]);
    fprintf(stderr,"[metal] DSA KV format=%s row_bytes=%zu indexer=fp16 indexer_row_bytes=256 context=%u\n",eng.dsa_kv_format(),eng.dsa_kv_row_bytes(),eng.maxctx);
    if (const char* e = getenv("NC_TS")) eng.force_ts = uint32_t(atoi(e));
    if (getenv("NC_CONC")) eng.conc = true;
    eng.max_blocks = max_blocks; eng.gemm_min_m = gemm_min; eng.fuse_max_t = fuse_max; eng.use_mps = !no_mps; eng.use_mpp = !no_mpp;
    if (getenv("NC_PROF")) eng.prof_init();
    if (const char* sk = getenv("NC_SKIP")) { eng.skip_e = strchr(sk, 'e'); eng.skip_g = strchr(sk, 'g'); eng.skip_a = strchr(sk, 'a'); eng.skip_m = strchr(sk, 'm'); eng.skip_h = strchr(sk, 'h'); }
    if (const char* sm = getenv("NC_SKIPM")) { /* fast_moe parts: g gate+down, 1 stage 1, 2 stage 2, u up_combine, w shared w1, v shared w2 */
        if (strchr(sm, 'g')) eng.skm |= 1; if (strchr(sm, '1')) eng.skm |= 2; if (strchr(sm, '2')) eng.skm |= 4; if (strchr(sm, 'u')) eng.skm |= 8;
        if (strchr(sm, 'w')) eng.skm |= 16; if (strchr(sm, 'v')) eng.skm |= 32; }
    if (!trace_path.empty()) eng.trace_f = fopen(trace_path.c_str(), "wb");
    if (bench_name=="x0-forward-r8") return bench_x0_forward_r8(eng);
    if (!bench_name.empty()) { bench_matrix(eng, bench_name, bench_m, 20); return 0; }
    if (!golden_in.empty()) { run_golden(eng, golden_in, golden_out); return 0; }
    if (!spec_pack.empty() && !eng.load_mtp(spec_pack, err)) { fprintf(stderr, "drafter load failed: %s\n", err.c_str()); return 1; }
#if defined(NC_EXPERIMENTAL_PREFILL_WORKSPACE)
    if(p1_probe)return run_p1_allocation_probe(eng,p1_probe->banks);
#endif
    if (slot_probe) return run_slot_probe(eng, slot_probe, slot_cap, ctx, prompts, gen, slot_cohort_head, slot_cohort_receipts);
#if defined(NC_EXPERIMENTAL_PREFILL_ACTIVE)
    if(p1_active_probe){
        if(!vision.ready()||!vision.q8()||!eng.mtp_ok)return 2;
        fprintf(stderr,"P1_ACTIVE_TEST_ONLY banks=%u slots=4 ctx=262144 kv=q4_0 dmtp_k=1 vision=cpu_q8 staged=1 no_listener=1\n",p1_active_probe->files.banks);
        return run_multi_rid(eng,serve_slots,slot_cap,ctx,eos_id,std::filesystem::path(model).filename().string(),
             eng.mtp_ok,draft_k,&vision,vision_budget,vision_backend,serve_q8_head_cohort,stage_cpu_vision,p1_active_probe->files.banks);
    }
#endif
    if (serve_slots) return run_multi_rid(eng,serve_slots,slot_cap,ctx,eos_id,std::filesystem::path(model).filename().string(),eng.mtp_ok,std::min<uint32_t>(draft_k > 0 ? draft_k : 2u,3u),vision.ready()?&vision:nullptr,vision_budget,vision_backend,serve_q8_head_cohort,stage_cpu_vision);
    if (serve) return run_serve_protocol(eng, eng.maxctx, eos_id, std::filesystem::path(model).filename().string(), eng.mtp_ok, std::min<uint32_t>(draft_k > 0 ? draft_k : 2u, 3u), vision.ready()?&vision:nullptr, vision_budget,vision_backend);
    std::ifstream pf_file;
    if (!serve) pf_file.open(prompts);
    std::istream& pf = serve ? std::cin : static_cast<std::istream&>(pf_file);
    std::string line;
    FILE* fo = outf.empty() ? nullptr : fopen(outf.c_str(), "w");
    while (std::getline(pf, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string name;
        ss >> name;
        std::vector<int> ids;
        int v;
        while (ss >> v) ids.push_back(v);
        if (eng.mtp_ok) { run_spec(eng, name, ids, gen, draft_k, fo); continue; }
        eng.reset();
        const uint32_t n = uint32_t(ids.size());
        std::vector<PosOut> outs;
        std::vector<int> gentoks;
        double tp = 0;
        uint32_t pos = 0;
        t0 = now_s();
        while (pos < n) {
            const uint32_t T = std::min<uint32_t>(n - pos, eng.TMAX);
            memcpy([eng.IDS contents], ids.data() + pos, T * 4);
            const bool last = (pos + T == n);
            const uint32_t lrow0 = last ? T - 1 : 0, nlog = last ? 1 : 0;
            if (!all_logits) {
                eng.run(T, pos, lrow0, nlog, last);
            } else {
                // need all rows: run the body once with row 0..7, then extra passes would redo the body; instead
                // run the body per 8-token slice (positions are contiguous so state stays valid)
                uint32_t done = 0;
                while (done < T) {
                    const uint32_t s = std::min<uint32_t>(T - done, 8);
                    memcpy([eng.IDS contents], ids.data() + pos + done, s * 4);
                    eng.run(s, pos + done, 0, s, false);
                    const float* lg = (const float*)[eng.LOGITS contents];
                    for (uint32_t r = 0; r < s; ++r) {
                        outs.push_back(fo ? top64(lg + size_t(r) * 262144) : PosOut{{int(std::max_element(lg + size_t(r) * 262144, lg + size_t(r + 1) * 262144) - (lg + size_t(r) * 262144))}, {}, 0.0f});
                    }
                    done += s;
                }
            }
            if (!all_logits && last) {
                const float* lg = (const float*)[eng.LOGITS contents];
                if (fo) outs.push_back(top64(lg));
                gentoks.push_back(((int*)[eng.OUTTOK contents])[0]);
                if (serve) { printf("tok %d\n", gentoks.back()); fflush(stdout); }
            }
            pos += T;
        }
        if (all_logits) {
            gentoks.push_back(outs.back().ids[0]);
        }
        tp = now_s() - t0;
        fprintf(stderr, "[%s] prefill %u tokens in %.2fs (%.1f tok/s)\n", name.c_str(), n, tp, n / tp);
        if (eng.prof) { eng.prof_print(1); eng.pagg.clear(); }
        t0 = now_s(); double t8 = t0;
        if (!fo && !eng.prof && !no_pipe && !serve && n > 0 && gen > 1) {
            // pipelined plain decode: CPU encodes token g while the GPU runs token g-1
            ((int*)[eng.IDS contents])[0] = gentoks.back();
            id<MTLCommandBuffer> prev = nil;
            int prev_slot = 0;
            for (int g = 1; g < gen; ++g) {
                const int slot = g & 7;
                id<MTLCommandBuffer> cb = eng.submit_decode(pos, slot);
                ++pos;
                if (prev) {
                    [prev waitUntilCompleted];
                    gentoks.push_back(((int*)[eng.OUTTOK contents])[prev_slot]);
                    if (g - 1 == 8) t8 = now_s();
                }
                prev = cb;
                prev_slot = slot;
            }
            [prev waitUntilCompleted];
            if ([prev error]) { fprintf(stderr, "command buffer error (pipeline)\n"); exit(5); }
            gentoks.push_back(((int*)[eng.OUTTOK contents])[prev_slot]);
        } else
        for (int g = 1; g < gen; ++g) {
            ((int*)[eng.IDS contents])[0] = gentoks.back();
            eng.run(1, pos, 0, 1, true);
            ++pos;
            if (fo) outs.push_back(top64((const float*)[eng.LOGITS contents]));
            if (g == 8) t8 = now_s();
            gentoks.push_back(((int*)[eng.OUTTOK contents])[0]);
            if (serve) {
                printf("tok %d\n", gentoks.back());
                fflush(stdout);
                if (gentoks.back() == eos_id) break;
            }
        }
        const double td = now_s() - t0;
        if (eng.prof) eng.prof_print(gen - 1);
        if (gen > 1)
            fprintf(stderr, "[%s] decode %d tokens in %.2fs (%.2f tok/s; steady after 8: %.2f tok/s)\n", name.c_str(), gen - 1, td,
                    (gen - 1) / td, (gen > 9) ? (gen - 9) / (now_s() - t8) : 0.0);
        if (serve) {
            printf("done %s prompt_tokens=%u generated=%zu prefill_tok_s=%.1f decode_tok_s=%.2f\n", name.c_str(), n, gentoks.size(), n / tp,
                   gentoks.size() > 1 ? double(gentoks.size() - 1) / td : 0.0);
            fflush(stdout);
            continue;
        }
        printf("%s gen:", name.c_str());
        for (int t : gentoks) printf(" %d", t);
        printf("\n");
        fflush(stdout);
        if (fo) {
            fprintf(fo, "{\"name\":\"%s\",\"gen\":[", name.c_str());
            for (size_t i = 0; i < gentoks.size(); ++i) fprintf(fo, "%s%d", i ? "," : "", gentoks[i]);
            fprintf(fo, "],\"pos\":[");
            for (size_t i = 0; i < outs.size(); ++i) {
                fprintf(fo, "%s{\"lse\":%.6f,\"ids\":[", i ? "," : "", outs[i].lse);
                for (int k = 0; k < 64; ++k) fprintf(fo, "%s%d", k ? "," : "", outs[i].ids[k]);
                fprintf(fo, "],\"vals\":[");
                for (int k = 0; k < 64; ++k) fprintf(fo, "%s%.5f", k ? "," : "", outs[i].vals[k]);
                fprintf(fo, "]}");
            }
            fprintf(fo, "]}\n");
            fflush(fo);
        }
    }
    if (fo) fclose(fo);
    return 0;
}
