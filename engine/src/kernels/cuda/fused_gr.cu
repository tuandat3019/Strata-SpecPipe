// src/kernels/cuda/fused_gr.cu - see include/strata/kernels/fused_gr.hpp.
#include "strata/core/emulate.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/q4_opt.hpp"
#define STRATA_Q81_FASTMATH_DIV 1   // #3948: the q8_1 tails divide as native_mmvq.cu (--use_fast_math) does, see q8_1_finite.hpp
#include "strata/kernels/q8_1_finite.hpp"   // #606: q8_1_ds
#include "strata/core/geometry.hpp"
#include "strata/core/bw_dense_defaults.hpp"
#include "strata/kernels/fused_gr.hpp"
#include <stdexcept>
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "s26_tsum.cuh"

#include <cuda_fp16.h>
#if !defined(__HIPCC__)
#include <cuda_bf16.h>
#endif
#include <cuda_runtime.h>

#include <atomic>
#include <map>
#include <mutex>
#include <thread>
#include <type_traits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace strata::kernels {
bool rdna_gr_enabled();
void rdna_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                        unsigned long long* sb = nullptr, int si = 0);
void rdna_gr_init();
void rdna_gr_mark_bad(int dev);
#if defined(__HIPCC__)
bool fused_gr_v7_prepare_and_selftest(int dev, const void* w_down, const void* w_inject, const void* w_up,
                                      int n_in, int d_in, int hc, int lr, void* stream);
#endif
}  // namespace strata::kernels

namespace strata::kernels {
namespace {

constexpr int N = strata::core::kCompiledGeometry.n_embd;         // 2560 in Flash-Next
constexpr int HC = strata::core::kCompiledGeometry.hc;           // streams
constexpr int D = N * HC;       // 10240
constexpr int LR = strata::core::kCompiledGeometry.hc_lr;         // 320
// the latency-hidden norm/up (gr_norm_fast_kernel / gr_up_fast_kernel, STRATA_GR_FAST): built for HIP (runtime per-device wave64 gate) and CUDA
#if defined(__HIPCC__) || !defined(__HIPCC__)
#define STRATA_GR_FAST_BUILD 1
#else
#define STRATA_GR_FAST_BUILD 0
#endif

// Per-device wave64 detection for heterogeneous multi-arch HIP (never a process-wide flag).
#if defined(__HIPCC__)
bool is_wave64_dev_id(int dev) {
    static std::atomic<int> ws_cache[64]{};
    if (dev < 0 || dev >= 64) return false;
    int cached = ws_cache[dev].load(std::memory_order_relaxed);
    if (cached == 0) {
        int ws = 0;
        const bool ok = hipDeviceGetAttribute(&ws, hipDeviceAttributeWarpSize, dev) == hipSuccess;
        if (!ok) (void) cudaGetLastError();
        cached = (ok && (ws == 64 || ws == 32)) ? ws : -1;
        ws_cache[dev].store(cached, std::memory_order_relaxed);
    }
    return cached == 64;
}
#endif

bool is_wave64_dev() {
#if !defined(__HIPCC__)
    return false;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    return is_wave64_dev_id(dev);
#endif
}

// Opt-in bit-exact high-occupancy HIP HC read (STRATA_GR_HIOCC=1): gr_down_exact_direct_kernel + gr_up_exact_4lane_kernel / gr_up_exact_q32_4lane_kernel.
bool gr_hiocc_on() {
#if defined(__HIPCC__)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GR_HIOCC");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
#else
    return false;
#endif
}

#if defined(__HIPCC__)
constexpr bool kExactPersistShapeOk = (N <= 2560 && LR <= 320 && HC == 4 && (LR % 64) == 0 && (N % 32) == 0);
constexpr bool kExactPersistV3ShapeOk = kExactPersistShapeOk && (N >= 1920) && ((D % 512) == 0) && (LR >= 256);
constexpr bool kExactW64V4ShapeOk = (N == 2048 && HC == 4 && LR == 256);
constexpr bool kHcV6ShapeOk = (N == 2048 && D == 8192 && HC == 4 && LR == 256);

enum ExactPersistMode : int {
    kExactModeOff = 0,
    kExactModeV1 = 1,            // STRATA_GR_EXACT_PERSIST=1 (NB=60 W64, NB=56 W32)
    kExactModeV1W64 = 2,         // STRATA_GR_EXACT_PERSIST=2 (W64 only; W32 -> V2)
    kExactModeV2 = 3,            // STRATA_GR_EXACT_PERSIST=3 (W64 only; W32 -> V2)
    kExactModeV3 = 4,            // STRATA_GR_EXACT_PERSIST=4 (W64 only; W32 -> V2)
    kExactModeW64V4Three = 5,    // STRATA_GR_EXACT_PERSIST_W64=1 (zero-barrier 3-kernel v4, W64 only)
    kExactModeW64V4Persist = 6,  // STRATA_GR_EXACT_PERSIST_W64=2 (persistent v4 NB=64 WG=256 occ>=2, W64 only)
    kExactModeW32V5Persist = 7,  // STRATA_GR_EXACT_PERSIST_W32=1 (RDNA2 persistent v5 NB=60 WG=256 occ>=2, W32 only)
};

// Opt-in bit-exact V2 HC read (STRATA_GR_EXACT_V2=1): coalesced float4 R_out norm + 60-CU down + 8-lane up+q8_1.
int exact_v2_env() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_GR_EXACT_V2");
        return (e != nullptr) ? std::atoi(e) : 0;
    }();
    return v;
}

// Opt-in bit-exact 1-launch persistent HC read (STRATA_GR_EXACT_PERSIST=1|2|3|4):
// =1 on all HIP GPUs (NB=60 Wave64, NB=56 Wave32); =2 on Wave64 gfx906 only (Wave32 falls back to V2);
// =3 v2 persistent (NB=N/32, 256 thr, 0-LDS down, 2 fast barriers, fused q8_1) on Wave64 only;
// =4 v3 persistent (NB=60, 512 thr, 512-col double-buffered LDS down, 2 fast barriers, balanced 60-CU up+q8_1) on Wave64 only.
int exact_persist_env() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_GR_EXACT_PERSIST");
        return (e != nullptr) ? std::atoi(e) : 0;
    }();
    return v;
}

// Per-device superseding opt-ins:
// STRATA_GR_EXACT_PERSIST_W64 (default 0): =1 zero-barrier high-occ 3-kernel v4; =2 persistent v4 (NB=64, WG=256, occ>=2).
int exact_persist_w64_env() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_GR_EXACT_PERSIST_W64");
        return (e != nullptr) ? std::atoi(e) : 0;
    }();
    return v;
}

// STRATA_GR_EXACT_PERSIST_W32 (default 0): =1 RDNA2 Wave32 persistent v5 (NB=60, WG=256, occ>=2, target occ=4).
int exact_persist_w32_env() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_GR_EXACT_PERSIST_W32");
        return (e != nullptr) ? std::atoi(e) : 0;
    }();
    return v;
}

// STRATA_HC_V6 (default 0): Wave 4.11 repacked dwordx4 vmcnt-decoupled down + 256-blk loop-interchanged up.
int hc_v6_env() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_HC_V6");
        return (e != nullptr) ? std::atoi(e) : 0;
    }();
    return v;
}

// STRATA_HC_V6_FUSE_NORM (default 0): fuse norm into gr_norm_down_v6_kernel (zero grid barrier).
int hc_v6_fuse_norm_env() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_HC_V6_FUSE_NORM");
        return (e != nullptr) ? std::atoi(e) : 0;
    }();
    return v;
}

constexpr bool kHcV7ShapeOk = kHcV6ShapeOk;

// STRATA_HC_V7 (default 0): Wave 5.0 hybrid 5/4-row vmcnt-decoupled down + 256-thr single-pass up + decoupled q8_1.
int hc_v7_env() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_HC_V7");
        return (e != nullptr) ? std::atoi(e) : 0;
    }();
    return v;
}

// STRATA_HC_V7_FUSE_NORM (default 0): fuse norm into hc_norm_down_v7_kernel for T=1..4.
int hc_v7_fuse_norm_env() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_HC_V7_FUSE_NORM");
        return (e != nullptr) ? std::atoi(e) : 0;
    }();
    return v;
}

// Per-device selftest verdicts & persistent barrier buffers (allocated outside graph capture only):
//   0 = untested, 1 = verified bit-exact, -1 = failed / unsupported (fall back gracefully).
std::atomic<int> g_exact_v2_ok[64]{};
std::atomic<int> g_exact_persist_ok[64]{};
std::atomic<int> g_exact_w64_3k_occ[64]{};
std::atomic<int> g_hc_v6_ok[64]{};
std::atomic<int> g_hc_v7_ok[64]{};
std::atomic<unsigned int*> g_v6_q8_cnt[64]{};
std::atomic<unsigned int*> g_exact_persist_bar[64]{};
std::atomic<unsigned int*> g_exact_persist_habort[64]{};
std::atomic<unsigned int*> g_exact_persist_dabort[64]{};
std::atomic<int> g_exact_persist_nb[64]{};
std::atomic<int> g_exact_persist_occ[64]{};
std::atomic<int> g_exact_persist_cores[64]{};
std::mutex g_exact_init_mu;

int exact_persist_mode_dev(int dev) {
    if (!kExactPersistShapeOk || dev < 0 || dev >= 64) return kExactModeOff;
    const bool w64 = is_wave64_dev_id(dev);
    if (w64) {
        const int w64_env = exact_persist_w64_env();
        if (w64_env != 0) {
            if (!kExactW64V4ShapeOk) return kExactModeOff;
            if (w64_env == 1) return kExactModeW64V4Three;
            if (w64_env == 2) return kExactModeW64V4Persist;
            return kExactModeOff;
        }
        const int p = exact_persist_env();
        if (p <= 0 || p > 4) return kExactModeOff;
        if (p == 4 && !kExactPersistV3ShapeOk) return kExactModeOff;
        return p;
    } else {
        const int w32_env = exact_persist_w32_env();
        if (w32_env != 0) {
            if (!kExactPersistV3ShapeOk) return kExactModeOff;
            if (w32_env == 1) return kExactModeW32V5Persist;
            return kExactModeOff;
        }
        const int p = exact_persist_env();
        // On non-Wave64 devices, STRATA_GR_EXACT_PERSIST=2|3|4 routes to V2 Design A via exact_v2_wanted_dev.
        return (p == 1) ? kExactModeV1 : kExactModeOff;
    }
}

std::string exact_persist_flag_str(int dev) {
    if (dev >= 0 && dev < 64) {
        if (is_wave64_dev_id(dev) && exact_persist_w64_env() != 0) {
            return "STRATA_GR_EXACT_PERSIST_W64=" + std::to_string(exact_persist_w64_env());
        }
        if (!is_wave64_dev_id(dev) && exact_persist_w32_env() != 0) {
            return "STRATA_GR_EXACT_PERSIST_W32=" + std::to_string(exact_persist_w32_env());
        }
    }
    return "STRATA_GR_EXACT_PERSIST=" + std::to_string(exact_persist_env());
}

bool exact_persist_wanted_dev(int dev) {
    return exact_persist_mode_dev(dev) != kExactModeOff;
}

bool exact_v2_wanted_dev(int dev) {
    if (dev < 0 || dev >= 64) return false;
    if (exact_v2_env() != 0) return true;
    const int p = exact_persist_env();
    // STRATA_GR_EXACT_PERSIST=2|3|4 explicitly routes non-Wave64 devices (e.g. gfx1030) to V2 Design A
    // unless STRATA_GR_EXACT_PERSIST_W32 supersedes on Wave32.
    if ((p == 2 || p == 3 || p == 4) && !is_wave64_dev_id(dev) && exact_persist_w32_env() == 0) return true;
    return false;
}

int exact_cu_count(int dev) {
    static std::atomic<int> cu_cache[64]{};
    if (dev < 0 || dev >= 64) return 60;
    int cached = cu_cache[dev].load(std::memory_order_relaxed);
    if (cached == 0) {
        int mp = 0;
        if (cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || mp <= 0) {
            (void) cudaGetLastError();
            mp = 60;
        }
        // RDNA2 HIP reports WGP count (e.g. 30 on 60-CU RX 6800) via multiProcessorCount.
        cached = (!is_wave64_dev_id(dev) && mp <= 48) ? (mp * 2) : mp;
        cu_cache[dev].store(cached, std::memory_order_relaxed);
    }
    return cached;
}

int exact_v2_down_grid(int dev) {
    const int cu = exact_cu_count(dev);
    return (cu > 64) ? 64 : ((cu < 1) ? 1 : cu);
}

bool exact_v2_on(int dev) {
    if (!exact_v2_wanted_dev(dev)) return false;
    return g_exact_v2_ok[dev].load(std::memory_order_relaxed) >= 0;
}

bool hc_v6_wanted_dev(int dev) {
    return kHcV6ShapeOk && dev >= 0 && dev < 64 && hc_v6_env() != 0;
}

bool hc_v6_on(int dev) {
    return hc_v6_wanted_dev(dev) && g_hc_v6_ok[dev].load(std::memory_order_acquire) == 1;
}

bool hc_v7_wanted_dev(int dev) {
    return kHcV7ShapeOk && dev >= 0 && dev < 64 && hc_v7_env() != 0;
}

bool hc_v7_on(int dev) {
    return hc_v7_wanted_dev(dev) && g_hc_v7_ok[dev].load(std::memory_order_acquire) == 1;
}

bool exact_w64_3k_occ_ok(int dev);

bool exact_persist_on(int dev) {
    const int mode = exact_persist_mode_dev(dev);
    if (mode == kExactModeOff) return false;
    if (g_exact_persist_ok[dev].load(std::memory_order_relaxed) < 0) return false;
    if (mode == kExactModeW64V4Three) {
        return exact_w64_3k_occ_ok(dev);
    }
    unsigned int* h_ab = g_exact_persist_habort[dev].load(std::memory_order_acquire);
    if (h_ab != nullptr) {
        std::atomic_thread_fence(std::memory_order_acquire);
        if (*static_cast<const volatile unsigned int*>(h_ab) != 0u) {
            if (g_exact_persist_ok[dev].exchange(-1, std::memory_order_relaxed) != -1) {
                std::fprintf(stderr, "strata hc: CUDA%d: %s barrier timeout detected; falling back to default HC read\n",
                             dev, exact_persist_flag_str(dev).c_str());
            }
            return false;
        }
    }
    return g_exact_persist_bar[dev].load(std::memory_order_acquire) != nullptr
        && g_exact_persist_nb[dev].load(std::memory_order_relaxed) > 0;
}
#endif
static_assert(N == strata::core::kCompiledGeometry.n_embd && HC == strata::core::kCompiledGeometry.hc && LR == strata::core::kCompiledGeometry.hc_lr, "fused_gr is compiled for core/geometry.hpp");
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int DOWN_BLOCKS = LR / WARPS;          // 40 blocks of 8 rows; one more for the inject rows
constexpr int UP_COLS = 32;                      // columns d per `up` block (x 4 streams = 128 rows)
constexpr int UP_BLOCKS = N / UP_COLS;           // 80

__device__ __forceinline__ float warp_sum(float v) {
#if defined(__gfx906__)
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x128, 0xf, 0xf, false));
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0xB1, 0xf, 0xf, false));
#elif defined(__HIPCC__)
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
#endif
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#if defined(__gfx906__)
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x128, 0xf, 0xf, false)));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0xB1, 0xf, 0xf, false)));
#elif defined(__HIPCC__)
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false)));
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
#endif
    return v;
}
// warp_sum of 8 independent values at once, token t's total ending in every lane whose bits 4..2 spell t ((lane >> 2) & 7).  The same
// additions as warp_sum(a[t]) in the same order (offset 16, 8, 4, 2, 1; a + b = b + a, so a lane adding its partner's value to its own gets the
// bits the plain butterfly gets): each level only exchanges the half of the values the partner keeps, 4 + 2 + 1 + 1 + 1 shuffles instead of 40.
__device__ __forceinline__ float warp_sum8(const float (&a)[8], int lane) {
    const bool h4 = (lane & 16) != 0, h3 = (lane & 8) != 0, h2 = (lane & 4) != 0;
    float b[4], c[2];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float send = h4 ? a[j] : a[j + 4], keep = h4 ? a[j + 4] : a[j];
        b[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float send = h3 ? b[j] : b[j + 2], keep = h3 ? b[j + 2] : b[j];
        c[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    const float send = h2 ? c[0] : c[1], keep = h2 ? c[1] : c[0];
    float d = keep + __shfl_xor_sync(0xffffffffu, send, 4);
    d += __shfl_xor_sync(0xffffffffu, d, 2);
    d += __shfl_xor_sync(0xffffffffu, d, 1);
    return d;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// 8 bf16 packed in a uint4, unpacked to two float4 once when reused across tokens.
struct Bf16x8 { float4 a, b; };
__device__ __forceinline__ Bf16x8 unpack8(const uint4 w) {
    return {
        make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u),
                    __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u)),
        make_float4(__uint_as_float(w.z << 16), __uint_as_float(w.z & 0xffff0000u),
                    __uint_as_float(w.w << 16), __uint_as_float(w.w & 0xffff0000u))
    };
}
__device__ __forceinline__ float dot8u(const Bf16x8& w, const float4 x0, const float4 x1) {
    float acc = 0.0f;
    acc = fmaf(w.a.x, x0.x, acc);
    acc = fmaf(w.a.y, x0.y, acc);
    acc = fmaf(w.a.z, x0.z, acc);
    acc = fmaf(w.a.w, x0.w, acc);
    acc = fmaf(w.b.x, x1.x, acc);
    acc = fmaf(w.b.y, x1.y, acc);
    acc = fmaf(w.b.z, x1.z, acc);
    acc = fmaf(w.b.w, x1.w, acc);
    return acc;
}
__device__ __forceinline__ float dot8u_ptr(const Bf16x8& w, const float* x) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    return dot8u(w, x4[0], x4[1]);
}

// 8 bf16 packed in a uint4 against 8 16-byte-aligned floats (same 8-FMA order).
__device__ __forceinline__ float dot8(const uint4 w, const float* x) {
    return dot8u_ptr(unpack8(w), x);
}

// STRATA_HC_Q8: a weight chunk of 8 values in one uint4 register either way - bf16 (4 words), or Q8 (8 int8 codes in
// .x/.y and the chunk's 32-value block scale in .z), so the kernels keep their register budget.
__device__ __forceinline__ float dot8q(const uint32_t a, const uint32_t b, const float* x) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc = fmaf((float) (int8_t) (a >> (8 * i)), x[i], acc);
#pragma unroll
    for (int i = 0; i < 4; ++i) acc = fmaf((float) (int8_t) (b >> (8 * i)), x[4 + i], acc);
    return acc;
}
/// STRATA_HC_REQ8: the chunk at element `e` (a multiple of 8) of a matrix - bf16 `wb`, or (Q8 and `sq` non-null)
/// int8 codes with scales `sq`, packed into the same uint4 register as 8 int8 codes in .x/.y and the 32-value block's
/// scale in .z.  Q8 is a template parameter: the BF16 instantiations compile exactly as before.
template <bool Q8>
__device__ __forceinline__ uint4 ldw(const uint16_t* wb, const float* sq, size_t e) {
    if constexpr (Q8) {
        if (sq != nullptr) {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(wb) + e));
            return make_uint4(v.x, v.y, __float_as_uint(__ldg(sq + e / 32)), 0u);
        }
    }
    return __ldg(reinterpret_cast<const uint4*>(wb + e));
}
template <bool Q8>
__device__ __forceinline__ float dotw(const bool q8, const uint4 w, const float* x) {
    if constexpr (Q8) {
        if (q8) return __uint_as_float(w.z) * dot8q(w.x, w.y, x);
    }
    return dot8(w, x);
}

// The single-token down kernel keeps the whole normalised hidden row (D floats) in shared memory: static while it fits the
// 48 KB a static allocation may take (Flash-Next: 40 KB), dynamic (opted in at the launch) beyond (hidden 3072 and up).
constexpr bool kDownDynXn = (size_t) D * 4 + 512 > 48 * 1024;
template <bool Q8 = false>
__global__ void __launch_bounds__(THREADS) gr_down_kernel(FusedGrArgs a) {
    __shared__ __align__(16) float xn_static[kDownDynXn ? 1 : D];
    extern __shared__ __align__(16) float xn_dyn[];
    float* const xn = kDownDynXn ? xn_dyn : xn_static;
    __shared__ float part[WARPS][HC];
    __shared__ float s_rs[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    // 1. R' * w_norm into shared memory, and the per-stream sums of squares of R'.
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = t * 4; i < D; i += THREADS * 4) {
        const int c = i / N, d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw[c], r.x); r.y = fmaf(b.y, gw[c], r.y);
            r.z = fmaf(b.z, gw[c], r.z); r.w = fmaf(b.w, gw[c], r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        if (blockIdx.x == 0) a.rs[t] = s_rs[t];
    }
    __syncthreads();
    for (int i = t; i < D; i += THREADS) xn[i] *= s_rs[i / N];
    __syncthreads();
    // 2. one warp per output row: 10240 bf16 = 1280 chunks of 8, 40 per lane.
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    if (inject_block && (a.w_inject == nullptr || warp >= HC)) return;
    const uint16_t* wmat = inject_block ? a.w_inject : a.w_down;
    const float* sq = (Q8 && !inject_block) ? a.s_down : nullptr;   // the inject rows stay bf16
    const bool q8 = Q8 && !inject_block;
    float acc = 0.0f;
#pragma unroll 4
    for (int j = lane; j < D / 8; j += 32) acc += dotw<Q8>(q8, ldw<Q8>(wmat, sq, (size_t) row * D + (size_t) j * 8), xn + j * 8);
    acc = warp_sum(acc);
    if (lane != 0) return;
    if (inject_block) {
        a.inject_out[row] = acc;
    } else {
        const float x = acc / (float) HC;
        a.lo[row] = x / (1.0f + __expf(-x));
    }
}

template <bool Q8 = false>
__global__ void __launch_bounds__(THREADS) gr_up_kernel(FusedGrArgs a) {
    __shared__ __align__(16) float lo[LR];
    __shared__ float g[HC][UP_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP_COLS;
    for (int k = t; k < LR; k += THREADS) lo[k] = a.lo[k];
    __syncthreads();
    // 128 rows (4 streams x 32 columns), 16 per warp: 320 bf16 = 40 chunks of 8.
    for (int r = warp; r < HC * UP_COLS; r += WARPS) {
        const int c = r / UP_COLS, dd = r - c * UP_COLS, i = c * N + d0 + dd;
        const bool q8 = Q8;
        float acc = dotw<Q8>(q8, ldw<Q8>(a.w_up, a.s_up, (size_t) i * LR + (size_t) lane * 8), lo + lane * 8);
        if (lane < LR / 8 - 32)
            acc += dotw<Q8>(q8, ldw<Q8>(a.w_up, a.s_up, (size_t) i * LR + (size_t) (32 + lane) * 8), lo + (32 + lane) * 8);
        acc = warp_sum(acc);
        if (lane == 0) {
            float rv = a.R[i];
            if (a.apply) {
                rv = fmaf(a.bo_prev[d0 + dd], 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), rv);
                a.R_out[i] = rv;                       // this block owns column d0+dd of every stream
            }
            const float x = rv * a.w_norm[i] * a.rs[c];
            g[c][dd] = x * sigmoidf_(acc);
        }
    }
    __syncthreads();
    if (t < UP_COLS) {
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[c][t];
        a.mixed[d0 + t] = s / (float) HC;
    }
}

// ================================ plan v0.3 P6: T tokens, one weight read ================================
struct GrMulti {
    FusedGrArgs a[kFusedGrMaxT];
    float* xn;
    int T;
};


// S26 STRATA_QFUSE=1: the q8_1 image of `mixed`, written by the up kernels below. A q8_1 block is 32 columns and an
// up block owns UPM_COLS = 16, so the second of the two blocks that own a 32-column group (a per-group counter,
// incremented after the block's writes are fenced, reset by that block for the next launch) reads the 32 values back
// and quantizes them with native_quantize_q8_1_kernel's quantizer: one warp per token, the same XOR-tree max and sum,
// d = amax / 127, roundf(x / d), ds = (d, sum) - the bytes the separate launch writes.
struct GrQ81 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(GrQ81) == 36, "q8_1 block must be 36 bytes");

// Compact contiguous multi-token argument block (120 bytes: 14 base pointers + eps + apply; compile-time strides).
struct GrContig {
    static constexpr int stride_D = D;
    static constexpr int stride_LR = LR;
    static constexpr int stride_HC = HC;
    static constexpr int stride_N = N;
    static constexpr int q8_stride = (N / 32) * (int) sizeof(GrQ81);

    const float* R;
    float* R_out;
    const float* bo_prev;
    const float* inj_prev;
    const float* w_norm;
    const uint16_t* w_down;
    const uint16_t* w_up;
    const uint16_t* w_inject;
    float* lo;
    float* rs;
    float* inject_out;
    float* mixed;
    uint8_t* q8_mixed;
    float* xn;
    unsigned* q8_cnt;
    float eps;
    int apply;
};
static_assert(sizeof(void*) != 8 || sizeof(GrContig) == 128, "GrContig must be 128 bytes (15 pointers + eps + apply)");

[[maybe_unused]] inline bool try_make_contig(const GrMulti& m, GrContig& c) {
    const int T = m.T;
    if (T < 1 || T > kFusedGrMaxT || m.xn == nullptr) return false;
    const FusedGrArgs& a0 = m.a[0];
    if (a0.s_down != nullptr || a0.s_up != nullptr ||
        a0.q8_down != nullptr || a0.q8_up != nullptr || a0.q8_inject != nullptr) {
        return false;
    }
    const bool app = a0.apply;
    const bool has_inj = a0.w_inject != nullptr;
    const bool has_q8 = a0.q8_mixed != nullptr;
    if (a0.R == nullptr || a0.w_norm == nullptr || a0.w_down == nullptr || a0.w_up == nullptr ||
        a0.lo == nullptr || a0.rs == nullptr || a0.mixed == nullptr) {
        return false;
    }
    if (app && (a0.R_out == nullptr || a0.bo_prev == nullptr || a0.inj_prev == nullptr)) return false;
    if (has_inj && a0.inject_out == nullptr) return false;
    for (int t = 1; t < T; ++t) {
        const FusedGrArgs& at = m.a[t];
        if (at.apply != app || at.eps != a0.eps ||
            at.w_norm != a0.w_norm || at.w_down != a0.w_down ||
            at.w_up != a0.w_up || at.w_inject != a0.w_inject ||
            at.s_down != nullptr || at.s_up != nullptr ||
            at.q8_down != nullptr || at.q8_up != nullptr || at.q8_inject != nullptr) {
            return false;
        }
        if (at.R != a0.R + (size_t) t * GrContig::stride_D ||
            at.lo != a0.lo + (size_t) t * GrContig::stride_LR ||
            at.rs != a0.rs + (size_t) t * GrContig::stride_HC ||
            at.mixed != a0.mixed + (size_t) t * GrContig::stride_N) {
            return false;
        }
        if (app) {
            if (at.R_out != a0.R_out + (size_t) t * GrContig::stride_D ||
                at.bo_prev != a0.bo_prev + (size_t) t * GrContig::stride_N ||
                at.inj_prev != a0.inj_prev + (size_t) t * GrContig::stride_HC) {
                return false;
            }
        }
        if (has_inj) {
            if (at.inject_out != a0.inject_out + (size_t) t * GrContig::stride_HC) return false;
        }
        if (has_q8) {
            if (at.q8_mixed != a0.q8_mixed + (size_t) t * GrContig::q8_stride) return false;
        } else if (at.q8_mixed != nullptr) {
            return false;
        }
    }
    c.R = a0.R;
    c.R_out = a0.R_out;
    c.bo_prev = a0.bo_prev;
    c.inj_prev = a0.inj_prev;
    c.w_norm = a0.w_norm;
    c.w_down = a0.w_down;
    c.w_up = a0.w_up;
    c.w_inject = a0.w_inject;
    c.lo = a0.lo;
    c.rs = a0.rs;
    c.inject_out = a0.inject_out;
    c.mixed = a0.mixed;
    c.q8_mixed = a0.q8_mixed;
    c.xn = m.xn;
    c.q8_cnt = a0.q8_cnt;
    c.eps = a0.eps;
    c.apply = app ? 1 : 0;
    return true;
}
static_assert(2 * 16 == 32, "two up blocks per q8_1 group");
template <int BLOCKS_PER_Q8 = 2, int NWARPS = 8>
__device__ __forceinline__ void gr_q8_tail_n(const GrMulti& m, int d0) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = m.a[0].q8_cnt + d0 / 32;
        last = atomicAdd(c, 1u) == (unsigned) (BLOCKS_PER_Q8 - 1);
        if (last) atomicExch(c, 0u);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c0 = (d0 / 32) * 32;
    for (int w = warp; w < m.T; w += NWARPS) {
        const float xi = *reinterpret_cast<const volatile float*>(m.a[w].mixed + c0 + lane);
#if defined(__HIPCC__)
        const float amax = warp_max(fabsf(xi));
        const float sum = warp_sum(xi);
#else
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
#endif
        const float d = q8_1_finite(q81_div(amax, 127.0f));   // #606: as native_quantize_q8_1_kernel - finite blocks bit for bit
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[w].q8_mixed) + c0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);   // #606: clamped scale/sum - an unclamped pair NaN-poisons the dot path
    }
}
__device__ __forceinline__ void gr_q8_tail(const GrMulti& m, int d0) { gr_q8_tail_n<2>(m, d0); }
// Step 1 of `gr_down_kernel`, one block per token, same threads and reduction order: rs[t] and xn[t] to global.
__global__ void __launch_bounds__(THREADS) gr_norm_multi_kernel(GrMulti m) {
    __shared__ float part[WARPS][HC];
    __shared__ float s_rs[HC];
    const FusedGrArgs& a = m.a[blockIdx.x];
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = t * 4; i < D; i += THREADS * 4) {
        const int c = i / N, d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw[c], r.x); r.y = fmaf(b.y, gw[c], r.y);
            r.z = fmaf(b.z, gw[c], r.z); r.w = fmaf(b.w, gw[c], r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        a.rs[t] = s_rs[t];
    }
    __syncthreads();
    for (int i = t; i < D; i += THREADS) xn[i] *= s_rs[i / N];
}

// Step 2 of `gr_down_kernel` for T tokens.  One warp per row (so each lane accumulates the same chunks in the
// same order as the single-token kernel); per tile the lane's weight chunks are loaded BEFORE the activation
// tile is staged, so the DRAM and L2 traffic are in flight together.
//
// TILEV = xn floats per token staged at a time.  The tile only changes the staging granularity: the lane's chunk
// order (lane + 32*q within the tile, tiles ascending) is strictly increasing for either value, so the results are
// bitwise identical to `gr_down_kernel` for both.  2560 stages 320 chunks of 8 per tile (10 per lane); cards whose
// opt-in below 8 * 2560 * 4 B slices the tokens - sm_75 (64 KiB) carries 6 tokens of it - run TILEV 1280 instead,
// which fits all eight tokens in one 40 KiB launch and stages 160 chunks of 8 (5 per lane, half the registers held
// for the weight prefetch); smaller tiles raise how many blocks share an SM (the 41-block grid), e.g. three blocks
// of four tokens instead of one on sm_75.
template <int TILEV, int MAX_T = kFusedGrMaxT, bool Q8 = false>
__global__ void __launch_bounds__(THREADS) gr_down_multi_kernel(GrMulti m) {
    constexpr int TQ = TILEV / 8 / 32;      // uint4 weight chunks per lane per tile
    extern __shared__ __align__(16) float tile[];   // [T][TILEV]
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC));
    const uint16_t* wmat = inject_block ? m.a[0].w_inject : m.a[0].w_down;
    const float* sq = (Q8 && !inject_block) ? m.a[0].s_down : nullptr;   // the inject rows stay bf16
    const bool q8 = Q8 && !inject_block;
    const size_t row0 = (size_t) (active ? row : 0) * D;
    float acc[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
    for (int base = 0; base < D; base += TILEV) {
        uint4 wv[TQ];
        if (active) {
#pragma unroll
            for (int q = 0; q < TQ; ++q) wv[q] = ldw<Q8>(wmat, sq, row0 + (size_t) base + (size_t) (lane + 32 * q) * 8);
        }
        __syncthreads();                                   // the previous tile is consumed
        const float4* src4 = reinterpret_cast<const float4*>(m.xn);
        float4* tile4 = reinterpret_cast<float4*>(tile);
        for (int i = t; i < T * (TILEV / 4); i += THREADS) {
            const int k = i / (TILEV / 4), off = i - k * (TILEV / 4);
            tile4[i] = src4[((size_t) k * D + base) / 4 + off];
        }
        __syncthreads();
        if (!active) continue;
#pragma unroll
        for (int q = 0; q < TQ; ++q) {
            const int j = lane + 32 * q;
#pragma unroll
            for (int k = 0; k < MAX_T; ++k)
                if (k < T) acc[k] += dotw<Q8>(q8, wv[q], tile + k * TILEV + j * 8);
        }
    }
    if (!active) return;
    float s[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) s[k] = k < T ? warp_sum(acc[k]) : 0.0f;
    // lane k writes token k (every lane holds every sum after the xor reduction)
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if (k >= T || lane != k) continue;
        if (inject_block) {
            m.a[k].inject_out[row] = s[k];
        } else {
            const float x = s[k] / (float) HC;
            m.a[k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
}

constexpr int UPM_COLS = 16;                      // columns per block (x 4 streams = 64 rows, 8 per warp)
constexpr int UPM_BLOCKS = N / UPM_COLS;          // 160

// `gr_up_kernel` for T tokens: each row of w_up read once; the T dots reduced by xor so every lane holds every
// sum, and lane k runs token k's epilogue - the T epilogues in parallel instead of one after another.
template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false, bool Q8 = false>
__global__ void __launch_bounds__(THREADS) gr_up_multi_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float g[MAX_T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
    for (int r = warp; r < HC * UPM_COLS; r += WARPS) {
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        uint4 qa = make_uint4(0, 0, 0, 0), qb = make_uint4(0, 0, 0, 0);
        Bf16x8 wa{}, wb{};
        if constexpr (Q8) {
            qa = ldw<true>(m.a[0].w_up, m.a[0].s_up, (size_t) i * LR + (size_t) lane * 8);
            if (lane < LR / 8 - 32) qb = ldw<true>(m.a[0].w_up, m.a[0].s_up, (size_t) i * LR + (size_t) (32 + lane) * 8);
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
            wa = unpack8(__ldg(w4 + lane));
            wb = unpack8(lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0));
        }
        // the epilogue inputs of this lane's token, fetched while the dots run
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            float acc;
            if constexpr (Q8) {
                acc = dotw<true>(true, qa, lo[k] + lane * 8);
                if (lane < LR / 8 - 32) acc += dotw<true>(true, qb, lo[k] + (32 + lane) * 8);
            } else {
                acc = dot8u_ptr(wa, lo[k] + lane * 8);
                if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
            }
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE
}

// 149-cuda: the same up projection with one warp per row instead of eight rows per warp.  A block still covers
// all HC streams x a few columns, so the cross-stream sum stays in shared memory, and every row's dot, xor tree
// and epilogue are gr_up_multi_kernel's - bitwise the same outputs.  8 warps cover 2 columns x 4 streams (8
// rows), so the grid grows from UPM_BLOCKS (160) to N/2 (1280): the card's SMs get ~8x the warps, which is what
// this read is short of on a 12.0 card (160 blocks do not fill 192 SMs; measured 2.6 ms per round for 1.26 GB,
// about 0.5 TB/s).  Not used when the S26 q8_1 tail is on (its counter assumes UPM_COLS columns a block).
constexpr int UPW_COLS = 2;
constexpr int UPW_BLOCKS = N / UPW_COLS;

/// STRATA_GR_UP_WIDE: the wide up read.  ON BY DEFAULT on a 12.0 card (sm120_series.hpp; STRATA_SM120_PERF=0 or
/// STRATA_GR_UP_WIDE=0 turns it off, =1 forces it on any card).  Measured on the RTX PRO 5000 (IQ3_S, all experts
/// resident, 5 interleaved pairs of fresh engines): story 197.6 -> 201.3 tok/s (+1.9%), code 243.5 -> 245.1 (+0.7%),
/// the produced token ids identical in 6/6 runs; the isolated read (fused_gr_bench) is bitwise the old kernel's.
bool gr_up_wide_on() {
#if defined(__HIPCC__)
    // A HIP build never takes it: gfx1200 / gfx1201 report compute capability 12.0 too, and sm120_default() would turn the
    // CUDA-measured kernel on there (unmeasured on AMD).  The persistent HC read is the HIP card's own opt-in.
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_GR_UP_WIDE");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        per_dev[dev] = strata::gr_up_wide_default(false, major, minor, strata::qwen_defaults_026()) ? 2 : 1;
        cudaGetLastError();   // drop what an attribute query on a CPU-only box leaves behind
    }
    return per_dev[dev] == 2;
#endif
}

template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(THREADS) gr_up_wide_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float g[MAX_T][HC][UPW_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPW_COLS;
    for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
    if (warp < HC * UPW_COLS) {
        const int c = warp / UPW_COLS, dd = warp - c * UPW_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
        const Bf16x8 wa = unpack8(__ldg(w4 + lane));
        const Bf16x8 wb = unpack8(lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0));
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            float acc = dot8u_ptr(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPW_COLS; i += THREADS) {
        const int k = i / UPW_COLS, col = i - k * UPW_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
}

// Turing (sm_75): gr_up_multi_kernel's rows, sums and epilogue with the latency taken out of the warp's chain.  A warp's
// 8 rows of w_up are all loaded before any dot (was: one row's load after the previous row's epilogue: ~9k of the
// warp's ~22k cycles were waits on memory, ncu on an RTX 2080 Ti); a token's 8 activations per lane are read from
// shared memory once for the 8 rows; and the 8 rows' xor reductions run interleaved (8 independent shuffles per stage
// instead of one chain of 5 per row).  A row's last 8 chunks (lanes 0-7 of gr_up_multi_kernel) are held 4 rows to a
// uint4 - lane 8 i + j holds chunk 32 + j of row i - and their dot is shuffled to lane j before it is added, so lane j
// still sums its two dots in gr_up_multi_kernel's order.  Every row's lane sums, xor tree and epilogue are
// gr_up_multi_kernel's: the same bits.  STRATA_GR_UP75=0 keeps gr_up_multi_kernel.
template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(THREADS, 4) gr_up75_kernel(GrMulti m) {
    constexpr int RPW = HC * UPM_COLS / WARPS;    // 8 rows per warp: row r = warp + WARPS i -> stream i / 2
    static_assert(RPW == 8 && UPM_COLS == 2 * WARPS && HC == 4, "geometry");   // the tail of 8 chunks (LR == 320) is checked where the kernel is launched (up75_on)
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float g[MAX_T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    const int tj = lane & 7, ti = lane >> 3;       // tail: chunk 32 + tj of row 4 b + ti
    float mine[RPW];
#pragma unroll
    for (int i = 0; i < RPW; ++i) mine[i] = 0.0f;
#pragma unroll
    for (int bt = 0; bt < 2; ++bt) {               // two batches of 4 rows: 4 loads in flight, registers for 4 blocks
        uint4 wa[4], wt;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = 4 * bt + i, c = r >> 1, dd = warp + WARPS * (r & 1), row = c * N + d0 + dd;
            wa[i] = __ldg(reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) row * LR) + lane);
        }
        {
            const int r = 4 * bt + ti, c = r >> 1, dd = warp + WARPS * (r & 1), row = c * N + d0 + dd;
            wt = __ldg(reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) row * LR) + 32 + tj);
        }
        if (bt == 0) {
            for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
            __syncthreads();
        }
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const float4* la = reinterpret_cast<const float4*>(lo[k] + lane * 8);
            const float4* lb = reinterpret_cast<const float4*>(lo[k] + (32 + tj) * 8);
            const float tb = dot8u(unpack8(wt), lb[0], lb[1]);
            const float4 x0 = la[0], x1 = la[1];
            float p[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float b = __shfl_sync(0xffffffffu, tb, i * 8 + tj);
                float acc = dot8u(unpack8(wa[i]), x0, x1);
                if (lane < 8) acc += b;
                p[i] = acc;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
                for (int i = 0; i < 4; ++i) p[i] += __shfl_xor_sync(0xffffffffu, p[i], o);
            }
            if (lane == k) {
#pragma unroll
                for (int i = 0; i < 4; ++i) mine[4 * bt + i] = p[i];
            }
        }
    }
    if (lane < T) {
        const FusedGrArgs& a = m.a[lane];
        const bool apply = a.apply;
        float rv[RPW], wn[RPW], bo[RPW];
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int c = i >> 1, dd = warp + WARPS * (i & 1), row = c * N + d0 + dd;
            rv[i] = a.R[row];
            wn[i] = a.w_norm[row];
            bo[i] = apply ? a.bo_prev[d0 + dd] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int c = i >> 1, dd = warp + WARPS * (i & 1), row = c * N + d0 + dd;
            float x0 = rv[i];
            if (apply) {
                x0 = fmaf(bo[i], 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), x0);
                a.R_out[row] = x0;
            }
            const float x = x0 * wn[i] * a.rs[c];
            g[lane][c][dd] = x * sigmoidf_(mine[i]);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE, as gr_up_multi_kernel
}


// 143-amdk (STRATA_QFUSE_HC): gr_up_multi_kernel with 32 columns a block (512 threads, 80 blocks, the same 8 rows a warp), so a block owns a whole
// q8_1 group of `mixed` and writes its image itself.  STRATA_QFUSE's version (16 columns a block) needs a counter, two fences and a last block
// to finish the group; this one needs none.  Every row's math is gr_up_multi_kernel's.  Needs q8_mixed set for every token.
constexpr int Q32_COLS = 32, Q32_THREADS = 512, Q32_WARPS = Q32_THREADS / 32, Q32_BLOCKS = N / Q32_COLS;
template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(Q32_THREADS) gr_up_q32_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float g[MAX_T][HC][Q32_COLS];
    __shared__ float mixed_s[MAX_T][Q32_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * Q32_COLS;
    for (int i = t; i < T * LR; i += Q32_THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
    for (int r = warp; r < HC * Q32_COLS; r += Q32_WARPS) {
        const int c = r / Q32_COLS, dd = r - c * Q32_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
        const Bf16x8 wa = unpack8(__ldg(w4 + lane));
        const Bf16x8 wb = unpack8(lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0));
        // the epilogue inputs of this lane's token, fetched while the dots run
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            float acc = dot8u_ptr(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * Q32_COLS; i += Q32_THREADS) {
        const int k = i / Q32_COLS, col = i - k * Q32_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        const float v = s / (float) HC;
        m.a[k].mixed[d0 + col] = v;
        mixed_s[k][col] = v;
    }
    __syncthreads();
    // the block owns the whole q8_1 group (32 columns): quantize it here, no counter, no fence.  One warp a token, the
    // quantizer of gr_q8_tail (native_quantize_q8_1's: XOR-tree max and sum, d = amax / 127, roundf(x / d)).
    if (warp < T) {
        const float xi = mixed_s[warp][lane];
        const float amax = warp_max(fabsf(xi));
        const float sum = warp_sum(xi);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + d0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}



// ================================ hc read v3 (opt-in: STRATA_GR_V3=1) - two kernels, stream-split ================
// The norm kernel runs on only T blocks (~16 us of pure latency per call) and `down` on 41 blocks (~280 GB/s).
// v3: `down` is split over (row group, stream[, column half]) = 164 or 328 blocks; each block stages its slice of
// R' * w_norm for the T tokens, reduces that slice's sum of squares itself, and writes UNSCALED partial dots.  The
// rms scale is per stream, so  w_down . xn = sum_c rs[c] * (w_down[:, c] . (R'[c] * w_norm[c]))  - `up` applies it
// in its prologue (lo, inject, rs).  Same maths, ANOTHER SUMMATION ORDER: not bitwise the default kernels, hence
// opt-in.  Dynamic shared memory is T * (N / S) floats: S (1 or 2 column halves) is the smallest that fits the
// card's opt-in limit at kFusedGrMaxT tokens (Ampere 99 KB: S = 1; Turing / HIP 64 KB: S = 2); a card where
// neither fits keeps the default kernels.
constexpr int PR = LR + HC;                        // partial rows per (token, stream): 320 down + 4 inject

// BW-DENSE (STRATA_GR_V3_PF): the v3 kernels issue their weight loads FIRST, into registers, so the DRAM fetch overlaps the
// prologue (gr_down: staging R / bo / w_norm into shared memory; gr_up: the partial sums -> lo) instead of starting behind it.
// The same loads, the same values, the same arithmetic in the same order: bitwise the kernels without it (gr_v3_screen).
// ld.global.nc as a volatile asm so the compiler cannot sink the load back to its first use, behind the barrier.
__device__ __forceinline__ uint4 ldg_v4(const uint4* p) {
#if defined(__HIPCC__)
    return *p;   // (PTX does not exist on HIP; the plain load)
#else
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#endif
}
constexpr int TQ3 = N / 8 / 32;                    // uint4 weight chunks per lane in one stream's slice (10)

// PF (BW-DENSE, bitwise the PF = 0 kernel): bit 0 issues the staging's loads (R, bo, w_norm of every token) before using any
// of them; bit 1 loads the warp's weight row into registers first. R2V == 1, S == 1 only.
// RB (DF2-MORE, STRATA_GR_V3_PF bit 7 (windows of 5+ rows, 2 rows a warp) / bit 8 (4 rows, any window), R2V > 1 only, bitwise the RB = false kernel): the dot phase loops over the lane's chunks first, then the tokens, then
// the warp's R2V rows, so a token's 8 activations are read from shared memory once for all R2V rows (it was once per row).  Each (row, token) accumulator
// adds the same chunk dots in the same ascending order, then the same warp reduction.
template <int S, int MAX_T = kFusedGrMaxT, bool EXACT_T = false, int R2V = 1, int PF = 0, bool RB = false>
__global__ void __launch_bounds__(THREADS) gr_down_v3_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    extern __shared__ __align__(16) float xs[];    // [T][N / S]
    constexpr int R2 = R2V;                        // down rows per warp (R2V > 1: fewer blocks, each stages its stream slice once for R2V x the rows; the same dots)
    __shared__ float red[WARPS][MAX_T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    // S = 2: each stream's 2560 columns in two halves (blockIdx.y = stream * S + half): twice the blocks
    constexpr int SL = N / S, TQS = SL / 8 / 32;
    const int rg = blockIdx.x, c = blockIdx.y / S, h = blockIdx.y - (blockIdx.y / S) * S;
    constexpr int NDB = LR / (WARPS * R2);          // down row blocks per stream; block NDB = the inject rows
    const bool inject_block = rg == NDB;
    // warp w owns rows row0 + w * R2 + r (r < R2); the inject block: warps 0-3, one row each
    const int row0 = inject_block ? warp : (rg * WARPS + warp) * R2;
    const int nrows = inject_block ? ((m.a[0].w_inject != nullptr && warp < HC) ? 1 : 0) : R2;
    const bool active = nrows > 0;
    const uint16_t* wbase = inject_block ? m.a[0].w_inject : m.a[0].w_down;
    uint4 wq[(PF & 2) ? TQS : 1];   // PF bit 1: this warp's row of weights, loaded before the staging below
    if constexpr (PF != 0) static_assert(R2V == 1 && S == 1, "the prefetch variants are for the one-row-a-warp kernels");
    if constexpr ((PF & 2) != 0) {
        if (active) {
            const uint4* w4 = reinterpret_cast<const uint4*>(wbase + (size_t) row0 * D + (size_t) c * N + (size_t) h * SL);
#pragma unroll
            for (int q = 0; q < TQS; ++q) wq[q] = ldg_v4(w4 + lane + 32 * q);
        }
    }
    float ssp[MAX_T];
    if constexpr ((PF & 1) != 0) {
        // the same per-thread sums in the same order (items i = t, t + THREADS, ... ascending, tokens in order), with the
        // loads of a group of tokens in flight together instead of one dependent L2 round trip per item
        constexpr int NI = (SL / 4 + THREADS - 1) / THREADS;
        constexpr int TG = MAX_T < 4 ? MAX_T : 4;
        float4 gv[NI];
#pragma unroll
        for (int ii = 0; ii < NI; ++ii) {
            const int i = t + ii * THREADS;
            gv[ii] = i < SL / 4 ? reinterpret_cast<const float4*>(m.a[0].w_norm + (size_t) c * N + (size_t) h * SL)[i] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int k0 = 0; k0 < MAX_T; k0 += TG) {
            float4 rv[TG][NI], bv[TG][NI];
#pragma unroll
            for (int kk = 0; kk < TG; ++kk) {
                const int k = k0 + kk;
                if (k >= MAX_T || (!EXACT_T && k >= T)) continue;
                const FusedGrArgs& a = m.a[k];
                const float4* R4 = reinterpret_cast<const float4*>(a.R + (size_t) c * N + (size_t) h * SL);
                const float4* B4 = reinterpret_cast<const float4*>(a.bo_prev + (size_t) h * SL);
#pragma unroll
                for (int ii = 0; ii < NI; ++ii) {
                    const int i = t + ii * THREADS;
                    rv[kk][ii] = i < SL / 4 ? R4[i] : make_float4(0.f, 0.f, 0.f, 0.f);
                    bv[kk][ii] = (a.apply && i < SL / 4) ? B4[i] : make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
#pragma unroll
            for (int kk = 0; kk < TG; ++kk) {
                const int k = k0 + kk;
                if (k >= MAX_T) continue;
                ssp[k] = 0.0f;
                if (!EXACT_T && k >= T) continue;
                const FusedGrArgs& a = m.a[k];
                const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
                float4* X4 = reinterpret_cast<float4*>(xs + (size_t) k * SL);
#pragma unroll
                for (int ii = 0; ii < NI; ++ii) {
                    const int i = t + ii * THREADS;
                    if (i < SL / 4) {
                        float4 r = rv[kk][ii];
                        if (a.apply) {
                            const float4 b = bv[kk][ii];
                            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                        }
                        const float4 g = gv[ii];
                        ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
                        X4[i] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
                    }
                }
            }
        }
    } else {
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        ssp[k] = 0.0f;
        if (!EXACT_T && k >= T) continue;
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
        const float4* R4 = reinterpret_cast<const float4*>(a.R + (size_t) c * N + (size_t) h * SL);
        const float4* G4 = reinterpret_cast<const float4*>(a.w_norm + (size_t) c * N + (size_t) h * SL);
        const float4* B4 = reinterpret_cast<const float4*>(a.bo_prev + (size_t) h * SL);
        float4* X4 = reinterpret_cast<float4*>(xs + (size_t) k * SL);
        for (int i = t; i < SL / 4; i += THREADS) {
            float4 r = R4[i];
            if (a.apply) {
                const float4 b = B4[i];
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = G4[i];
            ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            X4[i] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
    }
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if (!EXACT_T && k >= T) break;
        const float v = warp_sum(ssp[k]);
        if (lane == 0) red[warp][k] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float sum = 0.0f;
        for (int w = 0; w < WARPS; ++w) sum += red[w][t];
        ssg[(t * HC + c) * S + h] = sum;
    }
    if (!active) return;
    if constexpr (RB && R2V > 1) {
        static_assert(S == 1 && EXACT_T && PF == 0, "the register-blocked down dots are for the exact-T, one-half, plain-staging kernels");
        float accr[R2][MAX_T];
#pragma unroll
        for (int r = 0; r < R2; ++r)
#pragma unroll
            for (int k = 0; k < MAX_T; ++k) accr[r][k] = 0.0f;
        const uint4* w4r[R2];
#pragma unroll
        for (int r = 0; r < R2; ++r)
            w4r[r] = reinterpret_cast<const uint4*>(wbase + (size_t) (row0 + (r < nrows ? r : 0)) * D + (size_t) c * N + (size_t) h * SL);
        uint4 wch[R2][TQS];
#pragma unroll
        for (int q = 0; q < TQS; ++q)
#pragma unroll
            for (int r = 0; r < R2; ++r) wch[r][q] = __ldg(w4r[r] + lane + 32 * q);
#pragma unroll
        for (int q = 0; q < TQS; ++q) {
            const int j = lane + 32 * q;
            Bf16x8 wv[R2];
#pragma unroll
            for (int r = 0; r < R2; ++r) wv[r] = unpack8(wch[r][q]);
#pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                const float4* x4 = reinterpret_cast<const float4*>(xs + (size_t) k * SL + j * 8);
                const float4 x0 = x4[0], x1 = x4[1];
#pragma unroll
                for (int r = 0; r < R2; ++r) accr[r][k] += dot8u(wv[r], x0, x1);
            }
        }
#pragma unroll
        for (int r = 0; r < R2; ++r) {
            if (r >= nrows) break;
            const int prow = inject_block ? LR + warp : row0 + r;
            if constexpr (MAX_T >= 5 && MAX_T <= 8) {
                float accs[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int k = 0; k < MAX_T; ++k) accs[k] = accr[r][k];
                const float d8 = warp_sum8(accs, lane);
                const int k = (lane >> 2) & 7;
                if ((lane & 3) == 0 && k < MAX_T) part[(((size_t) k * HC + c) * S + h) * PR + prow] = d8;
            } else {
#pragma unroll
                for (int k = 0; k < MAX_T; ++k) {
                    const float v = warp_sum(accr[r][k]);
                    if (lane == 0) part[(((size_t) k * HC + c) * S + h) * PR + prow] = v;
                }
            }
        }
        return;
    }
#pragma unroll
    for (int r = 0; r < R2; ++r) {
        if (r >= nrows) break;
        const uint4* w4 = reinterpret_cast<const uint4*>(wbase + (size_t) (row0 + r) * D + (size_t) c * N + (size_t) h * SL);
        float acc[MAX_T];
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int q = 0; q < TQS; ++q) {
            const int j = lane + 32 * q;
            Bf16x8 wvq;
            if constexpr ((PF & 2) != 0) wvq = unpack8(wq[q]);
            else wvq = unpack8(__ldg(w4 + j));
#pragma unroll
            for (int k = 0; k < MAX_T; ++k)
                if (EXACT_T || k < T) acc[k] += dot8u_ptr(wvq, xs + (size_t) k * SL + j * 8);
        }
        const int prow = inject_block ? LR + warp : row0 + r;
        if constexpr (EXACT_T && MAX_T >= 5 && MAX_T <= 8) {   // warp_sum8: token k's total sits in lanes 4k..4k+3
            float accs[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k = 0; k < MAX_T; ++k) accs[k] = acc[k];
            const float d8 = warp_sum8(accs, lane);
            const int k = (lane >> 2) & 7;
            if ((lane & 3) == 0 && k < MAX_T) part[(((size_t) k * HC + c) * S + h) * PR + prow] = d8;
        } else {
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            const float v = warp_sum(acc[k]);
            if (lane == 0) part[(((size_t) k * HC + c) * S + h) * PR + prow] = v;
        }
        }
    }
}

// PF (BW-DENSE, bitwise the PF = 0 kernel): bit 0 issues the loads of the partial sums and of every row's R / w_norm / bo / inj before
// their first use (the in-place store of R in the row loop otherwise ends each row's loads at a full latency); bit 1 loads the
// warp's w_up rows first. S == 1, EXACT_T only.
// PF (BW-DENSE, bitwise the PF = 0 kernel): bit 0 issues the loads of the partial sums and of every row's R / w_norm / bo / inj before
// their first use (the in-place store of R in the row loop otherwise ends each row's loads at a full latency); bit 1 loads the
// warp's w_up rows first. S == 1, EXACT_T only.
template <int S, int MAX_T = kFusedGrMaxT, bool EXACT_T = false, int PF = 0>
__global__ void __launch_bounds__(THREADS) gr_up_v3_kernel(GrMulti m, const float* __restrict__ part,
                                                           const float* __restrict__ ssg) {
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float rsS[MAX_T][HC];
    __shared__ float g[MAX_T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    constexpr int RPW = HC * UPM_COLS / WARPS;     // 8 rows per warp
    uint4 pwa[(PF & 2) ? RPW : 1], pwb[(PF & 2) ? RPW : 1];   // PF bit 1: the warp's 8 rows of w_up, loaded before the prologue
    if constexpr (PF != 0) static_assert(S == 1 && EXACT_T, "the prefetch variants are for the exact-T, one-half kernels");
    if constexpr ((PF & 2) != 0) {
#pragma unroll
        for (int q = 0; q < RPW; ++q) {
            const int r = warp + q * WARPS;
            const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
            pwa[q] = ldg_v4(w4 + lane);
            pwb[q] = lane < LR / 8 - 32 ? ldg_v4(w4 + 32 + lane) : make_uint4(0, 0, 0, 0);
        }
    }
    constexpr int NIT = (MAX_T * LR + THREADS - 1) / THREADS;
    float ppv[(PF & 1) ? NIT : 1][HC];                        // PF bit 0: the partial sums lo is built from
    float prv[(PF & 1) ? RPW : 1], pwn[(PF & 1) ? RPW : 1], pbo[(PF & 1) ? RPW : 1], pip[(PF & 1) ? RPW : 1];
    if constexpr ((PF & 1) != 0) {
#pragma unroll
        for (int it = 0; it < NIT; ++it) {
            const int i = t + it * THREADS;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                ppv[it][c] = 0.0f;
                if (i < MAX_T * LR) {
                    const int k = i / LR, r = i - k * LR;
                    ppv[it][c] = part[(((size_t) k * HC + c) * S + 0) * PR + r];
                }
            }
        }
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
#pragma unroll
            for (int q = 0; q < RPW; ++q) {
                const int r = warp + q * WARPS;
                const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
                prv[q] = a.R[i];
                pwn[q] = a.w_norm[i];
                pbo[q] = 0.0f;
                pip[q] = 0.0f;
                if (a.apply) { pbo[q] = a.bo_prev[d0 + dd]; pip[q] = a.inj_prev[c]; }
            }
        }
    }
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int h = 0; h < S; ++h) ss += ssg[t * S + h];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    if constexpr ((PF & 1) != 0) {
#pragma unroll
        for (int it = 0; it < NIT; ++it) {
            const int i = t + it * THREADS;
            if (i < MAX_T * LR) {
                const int k = i / LR, r = i - k * LR;
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    float p = 0.0f;
                    p += ppv[it][c];
                    sum = fmaf(rsS[k][c], p, sum);
                }
                const float x = sum / (float) HC;
                lo[k][r] = x / (1.0f + __expf(-x));
            }
        }
    } else
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int h = 0; h < S; ++h) p += part[(((size_t) k * HC + c) * S + h) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        const float x = sum / (float) HC;
        lo[k][r] = x / (1.0f + __expf(-x));
    }
    if (blockIdx.x == 0 && t < T * HC) {
        const int k = t / HC, cc = t - k * HC;
        if (m.a[k].w_inject != nullptr) {
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int h = 0; h < S; ++h) p += part[(((size_t) k * HC + c) * S + h) * PR + LR + cc];
                sum = fmaf(rsS[k][c], p, sum);
            }
            m.a[k].inject_out[cc] = sum;
        }
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
        const int r = warp + q * WARPS;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        Bf16x8 wa, wb;
        if constexpr ((PF & 2) != 0) {
            wa = unpack8(pwa[q]);
            wb = unpack8(pwb[q]);
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
            wa = unpack8(__ldg(w4 + lane));
            wb = unpack8(lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0));
        }
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            apply = a.apply;
            if constexpr ((PF & 1) != 0) { rv = prv[q]; wn = pwn[q]; bo = pbo[q]; ip = pip[q]; }
            else {
                rv = a.R[i];
                wn = a.w_norm[i];
                if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
            }
        }
        float mine = 0.0f;
        if constexpr (EXACT_T && MAX_T >= 5 && MAX_T <= 8) {   // the tokens' warp sums together (warp_sum8, missing tokens 0): the same bits
            float accs[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                float acc = dot8u_ptr(wa, lo[k] + lane * 8);
                if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
                accs[k] = acc;
            }
            const float d8 = warp_sum8(accs, lane);
            mine = __shfl_sync(0xffffffffu, d8, (lane & 7) << 2);
        } else {
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            float acc = dot8u_ptr(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsS[lane][c];
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
}
// ================================ #315: split / staged - the same arithmetic, split differently ==================
// The multi read's variants beside the plain read (0.1.31's default; not main's opt-in STRATA_GR_V3 read, which sums
// in another order).  Every variant computes each output with exactly the plain read's operations in its order (so
// bitwise the plain read and the single-token read); only who does what, and when, changes.  `fused_gr_check`
// compares them on the card before a verify window uses them (STRATA_HC_SPLIT below).
//  - the norm (split and staged): one block per token AND stream instead of one per token.  Each thread visits
//    exactly the elements, in the order, it visited for that stream in the plain read, so every sum of squares and rs
//    is the same; it stores R' * w_norm and scales it in place, with the plain read's two roundings.
//    Before this scratch reuse, the split norm measured 0.23 ms per 4-token round (96 launches) on an RTX 4080
//    SUPER, compared with 0.58 ms for the plain read's norm.
//  - the down projection, split: the plain read's kernel.
//  - the down projection, staged: the plain read's 8 rows per block and lane order, but the activations arrive by
//    cp.async in half-stream tiles, two in flight, so no thread waits on a chain of loads, and they sit in shared
//    memory as two planes (floats 0-3 and 4-7 of every 8), so a warp's reads hit no bank twice.  The next tile's
//    weights are loaded while the current one is used.  A tile is 160 = 5 x 32 chunks of 8, so a lane still
//    accumulates its chunks lane + 32 q in ascending order, as in the plain read with either tile.  Before sm_80
//    (and on HIP) the staging is a plain copy: the same bits, only not asynchronous.
constexpr int kHcPlain = 1, kHcSplit = 2, kHcStaged = 3;
constexpr int H_TILE = N / 2;                         // staged tile: half a stream = 160 chunks of 8, 5 per lane (1280 for Flash-Next)
constexpr int HQ = H_TILE / 8 / 32;
constexpr int N_HTILES = D / H_TILE;                  // 8
static_assert(N % H_TILE == 0 && N % 512 == 0, "a staged tile never straddles two streams");
static_assert(H_TILE % 256 == 0, "a staged tile holds whole rounds of 32 chunks: the plain read's lane order");

__global__ void __launch_bounds__(THREADS) gr_norm_split_kernel(GrMulti m) {
    __shared__ float part[WARPS];
    __shared__ float s_rs;
    const FusedGrArgs& a = m.a[blockIdx.x];
    const int c = blockIdx.y;
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss = 0.0f;
    for (int i = t * 4; i < D; i += THREADS * 4) {
        if (i / N != c) continue;                       // another stream's element: another block's
        const int d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        const float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        ss += sq;
        // Retain the unscaled product in the existing scratch instead of reloading R
        // and recomputing the pending write after the reduction.
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w];
        s_rs = rsqrtf(s / (float) N + a.eps);
        a.rs[c] = s_rs;
    }
    __syncthreads();
    const float rs = s_rs;
    for (int d = t; d < N; d += THREADS) xn[c * N + d] *= rs;
}

// 143-amdk: gr_norm_split_kernel with the loads of a thread's (at most three) float4 issued together and the scaled
// product written once from registers.  The same elements go through the same operations in the same order (the
// thread's own sum of squares ascends in k; the warp sum, part[] sum and rsqrt are the kernel's), so rs and xn are
// bitwise the same; what goes is the loop's one-iteration-at-a-time loads and the second pass that read xn back from
// global memory (a write, a barrier, a read: two memory latencies).
template <bool WRITE_ROUT = false>
__global__ void __launch_bounds__(THREADS) gr_norm_split_fast_kernel(GrMulti m) {
    __shared__ float part[WARPS];
    __shared__ float s_rs;
    const FusedGrArgs& a = m.a[blockIdx.x];
    const int c = blockIdx.y;
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    // the thread's float4 of stream c: i = 4 t + 1024 k in [c N, (c + 1) N), ascending k; at most ceil(N / 1024)
    constexpr int KS = (N + THREADS * 4 - 1) / (THREADS * 4);
    int k0 = (c * N - 4 * t + THREADS * 4 - 1) / (THREADS * 4);
    if (k0 < 0) k0 = 0;
    float4 r[KS], g[KS];
    bool ok[KS];
#pragma unroll
    for (int j = 0; j < KS; ++j) {
        const int i = t * 4 + (k0 + j) * THREADS * 4;
        ok[j] = i < (c + 1) * N;
        if (ok[j]) {
            r[j] = *reinterpret_cast<const float4*>(a.R + i);
            g[j] = *reinterpret_cast<const float4*>(a.w_norm + i);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (i - c * N));
                r[j].x = fmaf(b.x, gw, r[j].x); r[j].y = fmaf(b.y, gw, r[j].y);
                r[j].z = fmaf(b.z, gw, r[j].z); r[j].w = fmaf(b.w, gw, r[j].w);
            }
        }
    }
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < KS; ++j) {
        if (ok[j]) {
            if constexpr (WRITE_ROUT) {
                if (a.apply) *reinterpret_cast<float4*>(a.R_out + t * 4 + (k0 + j) * THREADS * 4) = r[j];
            }
            const float sq = r[j].x * r[j].x + r[j].y * r[j].y + r[j].z * r[j].z + r[j].w * r[j].w;
            ss += sq;
            r[j] = make_float4(r[j].x * g[j].x, r[j].y * g[j].y, r[j].z * g[j].z, r[j].w * g[j].w);
        }
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w];
        s_rs = rsqrtf(s / (float) N + a.eps);
        a.rs[c] = s_rs;
    }
    __syncthreads();
    const float rs = s_rs;
#pragma unroll
    for (int j = 0; j < KS; ++j)
        if (ok[j])
            *reinterpret_cast<float4*>(xn + t * 4 + (k0 + j) * THREADS * 4) =
                make_float4(r[j].x * rs, r[j].y * rs, r[j].z * rs, r[j].w * rs);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIPCC__)
#define STRATA_GR_CP_ASYNC 1
#endif
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
#if defined(STRATA_GR_CP_ASYNC)
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(gmem) : "memory");
#else
    *reinterpret_cast<float4*>(smem) = *reinterpret_cast<const float4*>(gmem);
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if defined(STRATA_GR_CP_ASYNC)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void cp_async_wait1() {
#if defined(STRATA_GR_CP_ASYNC)
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void cp_async_wait0() {
#if defined(STRATA_GR_CP_ASYNC)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

// `dot8` with its 8 activations as two float4: the same eight fmaf in the same order
__device__ __forceinline__ float dot8v(const uint4 w, const float4 x0, const float4 x1) {
    float acc = 0.0f;
    acc = fmaf(__uint_as_float(w.x << 16), x0.x, acc);
    acc = fmaf(__uint_as_float(w.x & 0xffff0000u), x0.y, acc);
    acc = fmaf(__uint_as_float(w.y << 16), x0.z, acc);
    acc = fmaf(__uint_as_float(w.y & 0xffff0000u), x0.w, acc);
    acc = fmaf(__uint_as_float(w.z << 16), x1.x, acc);
    acc = fmaf(__uint_as_float(w.z & 0xffff0000u), x1.y, acc);
    acc = fmaf(__uint_as_float(w.w << 16), x1.z, acc);
    acc = fmaf(__uint_as_float(w.w & 0xffff0000u), x1.w, acc);
    return acc;
}

// Stage tile `h` of every token into `buf`: [T][2 planes][160 chunks] float4, plane 0 = floats 0-3 of a chunk.
__device__ __forceinline__ void stage_htile(const GrMulti& m, int T, int h, float4* buf, int t, int k0 = 0) {
    for (int i = t; i < T * (H_TILE / 4); i += THREADS) {
        const int k = i / (H_TILE / 4), s4 = i - k * (H_TILE / 4);   // s4: float4 of the tile, chunk s4/2, half s4&1
        const float* src = m.xn + (size_t) (k0 + k) * D + (size_t) h * H_TILE + (size_t) s4 * 4;
        cp_async16(buf + (size_t) k * (H_TILE / 4) + (s4 & 1) * (H_TILE / 8) + (s4 >> 1), src);
    }
}

template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(THREADS) gr_down_staged_kernel(GrMulti m) {
    extern __shared__ __align__(16) float4 hbuf[];      // 2 buffers x [T][2][160] float4
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    // sm_75: a launch of EXACT_T groups of MAX_T tokens, one per blockIdx.y (gridDim.y 1: the whole launch); every
    // (row, token) is summed by one warp exactly as before - only more blocks share the card (#down-tg)
    const int k0 = EXACT_T ? (int) blockIdx.y * MAX_T : 0;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC));
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * D;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    const size_t buf_f4 = (size_t) T * (H_TILE / 4);    // float4 per buffer (the second one follows the first)
    float acc[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
    uint4 wv[HQ], wnext[HQ];
    if (active) {
#pragma unroll
        for (int q = 0; q < HQ; ++q) wv[q] = __ldg(w4 + lane + 32 * q);
    }
    stage_htile(m, T, 0, hbuf, t, k0);
    cp_async_commit();
    stage_htile(m, T, 1, hbuf + buf_f4, t, k0);
    cp_async_commit();
#pragma unroll 1
    for (int h = 0; h < N_HTILES; ++h) {
        if (active && h + 1 < N_HTILES) {
#pragma unroll
            for (int q = 0; q < HQ; ++q) wnext[q] = __ldg(w4 + (h + 1) * (H_TILE / 8) + lane + 32 * q);
        }
        if (h + 1 < N_HTILES) cp_async_wait1();         // tile h has landed (h + 1 may still be on its way)
        else cp_async_wait0();
        __syncthreads();
        const float4* cur = hbuf + (h & 1) * buf_f4;
        if (active) {
#pragma unroll
            for (int q = 0; q < HQ; ++q) {
                const int j = lane + 32 * q;
                const Bf16x8 wvq = unpack8(wv[q]);
#pragma unroll
                for (int k = 0; k < MAX_T; ++k) {
                    if (EXACT_T || k < T) {
                        const float4* pk = cur + (size_t) k * (H_TILE / 4);
                        acc[k] += dot8u(wvq, pk[j], pk[H_TILE / 8 + j]);
                    }
                }
            }
        }
        __syncthreads();                                // every warp is done with buffer h & 1
        if (h + 2 < N_HTILES) stage_htile(m, T, h + 2, hbuf + (h & 1) * buf_f4, t, k0);
        cp_async_commit();                              // an empty group at the end keeps the wait counts simple
        if (h + 1 < N_HTILES) {
#pragma unroll
            for (int q = 0; q < HQ; ++q) wv[q] = wnext[q];
        }
    }
    if (!active) return;
    float s[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) s[k] = (EXACT_T || k < T) ? warp_sum(acc[k]) : 0.0f;
    // lane k writes token k (every lane holds every sum after the xor reduction)
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if ((!EXACT_T && k >= T) || lane != k) continue;
        if (inject_block) {
            m.a[k0 + k].inject_out[row] = s[k];
        } else {
            const float x = s[k] / (float) HC;
            m.a[k0 + k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
}

// the current device is Volta (sm_70): the fast norm/up is its default
bool cur_dev_volta() {
#if defined(__HIPCC__)
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        per_dev[dev] = major == 7 && minor < 5 ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}

// The tokens a down kernel may carry in one launch on the current card, and the plain read's tile: the plain read
// stages n_tok * TILEV floats ((N / 2) on sm_75, N elsewhere), staged two tiles of n_tok * H_TILE.  The shared-memory
// opt-in is set here once per device (a per-DEVICE setting: a layer split runs these kernels on two cards).
int down_chunk(bool staged, int* tile_out) {
    static bool attr[64] = {};
    static int chunk[64] = {};   // tokens the plain down kernel may carry in one launch on this card
    static int chunk_staged[64] = {};  // the same for staged
    static int tile[64] = {};    // the plain down kernel's TILEV on this card ((N / 2) on sm_75, N elsewhere)
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) {
        *tile_out = N;
        return kFusedGrMaxT;
    }
    if (!attr[dev]) {
        int optin = 0;
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        optin = strata::smem_optin_of(optin);   // STRATA_EMULATE_CC (tests only)
        // the down kernel stages n_tok*TILEV floats of dynamic shared memory - 80 KB at the full 8 tokens of the
        // CUDA tile.  sm_75 gets the smaller tile: all eight tokens fit one 40 KiB launch there (no more slicing),
        // the TQ-5 prefetch holds half the registers, and the smaller blocks raise how many of the 41-block grid
        // share an SM.  Cards whose opt-in is still below that (or that report no opt-in at all) slice the tokens;
        // the down kernel's outputs (lo, inject_out) are strictly per-token, so the chunk boundaries are safe, and
        // the up kernel below still sees every token of the batch in one launch.
#if defined(__HIPCC__)
        const bool small_tile = !is_wave64_dev();   // wave64 (gfx906): N tile; wave32: N/2 tile fits 8 tokens in 64 KiB LDS
#else
        int cc_maj = 0, cc_min = 0;
        cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, dev);
        const bool small_tile = strata::cc_of(cc_maj, cc_min) == 75;
#endif
        const int tv = small_tile ? (N / 2) : N;
        tile[dev] = tv;
        int want = (int) (kFusedGrMaxT * tv * sizeof(float));
        if (optin > 0 && want > optin) want = optin;
        if (small_tile) {
            cudaFuncSetAttribute(gr_down_multi_kernel<(N / 2)>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
            cudaFuncSetAttribute(gr_down_multi_kernel<(N / 2), kFusedGrMaxT, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
            cudaFuncSetAttribute(gr_down_multi_kernel<(N / 2), 4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
        } else {
            cudaFuncSetAttribute(gr_down_multi_kernel<N>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
            cudaFuncSetAttribute(gr_down_multi_kernel<N, kFusedGrMaxT, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
            cudaFuncSetAttribute(gr_down_multi_kernel<N, 4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
        }
        auto set_staged_attr = [&](auto kernel, int max_t) {
            int ws = (int) (2 * max_t * H_TILE * sizeof(float));
            if (optin > 0 && ws > optin) ws = optin;
            if (ws > 48 * 1024)
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ws);
            cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        };
        set_staged_attr(gr_down_staged_kernel<1, true>, 1);
        set_staged_attr(gr_down_staged_kernel<2, true>, 2);
        set_staged_attr(gr_down_staged_kernel<3, true>, 3);
        set_staged_attr(gr_down_staged_kernel<4, true>, 4);
        set_staged_attr(gr_down_staged_kernel<5, true>, 5);
        set_staged_attr(gr_down_staged_kernel<6, true>, 6);
        set_staged_attr(gr_down_staged_kernel<4, false>, 4);
        set_staged_attr(gr_down_staged_kernel<kFusedGrMaxT, false>, kFusedGrMaxT);
        cudaGetLastError();      // drop any error the attempt left behind
        // The opt-in is a promise a pre-Volta card does not keep: an sm_60 answers 65536 and accepts the
        // cudaFuncSetAttribute for 61440 B, then fails the LAUNCH with "invalid argument".  What such a card
        // will launch is its per-block limit, so the capacity comes from that below sm_70 - the same tokens
        // the "no opt-in" branch assumes, but taken from the attribute that is actually enforced.
#if defined(__HIPCC__)
        const int usable = optin > 0 ? optin : 48 * 1024;
#else
        int cc = 0, per_block = 0;
        cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&per_block, cudaDevAttrMaxSharedMemoryPerBlock, dev);
        cc = strata::cc_major_of(cc);
        const int usable = (cc >= 7 && optin > 0) ? optin : per_block;
#endif
        const int capacity = usable / (int) (tv * sizeof(float));
        chunk[dev] = capacity < 1 ? 1 : (capacity > kFusedGrMaxT ? kFusedGrMaxT : capacity);
        const int capacity_staged = usable / (int) (2 * H_TILE * sizeof(float));
        chunk_staged[dev] = capacity_staged < 1 ? 1 : (capacity_staged > kFusedGrMaxT ? kFusedGrMaxT : capacity_staged);
        attr[dev] = true;
    }
    *tile_out = tile[dev] ? tile[dev] : N;
    return staged ? chunk_staged[dev] : chunk[dev];
}

// The multi read as `variant` (kHcPlain, kHcSplit or kHcStaged): the norm, the down projection in launches of as
// many tokens as fit the card, the up projection; the profile's stamps after the norm and after the down projection.
// kHcPlain is the default read exactly as before (never main's opt-in STRATA_GR_V3 path, which fused_gr_read_multi
// takes first).
#if STRATA_GR_FAST_BUILD
__global__ void __launch_bounds__(THREADS) gr_norm_fast_kernel(GrMulti m);   // below, with the AMD fast path
__global__ void __launch_bounds__(THREADS) gr_up_fast_kernel(GrMulti m);
}  // namespace
static bool gr_fast();
namespace {
#endif
// STRATA_GR_DOWN_MAX4=1 (opt-in): launches of up to 4 tokens hold 4 tokens' sums per thread instead of kFusedGrMaxT (the
// same bits; checked bitwise on the 5070 for 0.1.40). Default off: a 10-pair interleaved decode A/B on the RTX 5070 (Q2_0,
// default config) did not show the +2.8-3.5% of bench #832 (medians 0.97-0.99 of the off arm).
bool gr_down_max4() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GR_DOWN_MAX4");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

// the split norm with registers (gr_norm_split_fast_kernel): on by default on gfx12; CUDA opt-in (measured on sm_70 only);
// STRATA_GR_NORM_FAST=0 / 1 forces it off / on
bool norm_fast_on() {
#if defined(__HIPCC__)
    static const int env = [] { const char* e = std::getenv("STRATA_GR_NORM_FAST"); return e != nullptr ? (std::atoi(e) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    // CUDA: opt-in with STRATA_GR_NORM_FAST=1 (measured on sm_70 only)
    static const bool on = [] { const char* e = std::getenv("STRATA_GR_NORM_FAST"); return e != nullptr && std::atoi(e) != 0; }();
    return on;
#endif
}

// STRATA_QFUSE_HC_LOCAL=0 puts the atomic-tail up kernel back under STRATA_QFUSE_HC (default: the 32-column kernel)
bool qfuse_hc_local() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_QFUSE_HC_LOCAL");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}
// Turing: gr_up75_kernel for 3+ tokens (bitwise gr_up_multi_kernel; fused_gr_bench cold on an RTX 2080 Ti, up incl. a
// stamp: T 3 27.3 -> 24.6 us, T 4 33.2 -> 28.7, T 6 46.6 -> 36.6); STRATA_GR_UP75=0 / 1 forces it off / on
bool up75_on() {
    if (LR != 320) return false;   // the kernel holds the row's last 8 chunks 4 rows to a uint4: a tail of exactly 8 chunks
#if defined(__HIPCC__)
    return false;
#else
    static const int env = [] { const char* v = std::getenv("STRATA_GR_UP75"); return v ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        // Turing (STRATA_SM75_PERF=1), and a 12.0 card (sm120_series.hpp: RTX PRO 5000, a 4-token verify round -1.7%)
        per_dev[dev] = strata::sm75_default(major, minor) || strata::sm12x_default(major, minor, strata::kGb10GrUp75) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}
// sm_75 / a 12.0 card: the staged down kernel's tokens per block (gridDim.y = ct / tg), 0 = one block row for all of them.
// STRATA_GR_DOWN_TG=n forces n where it divides the launch (0 = off).
int down_tg(int ct) {
#if defined(__HIPCC__)
    (void) ct;
    return 0;
#else
    static const int env = [] { const char* v = std::getenv("STRATA_GR_DOWN_TG"); return v ? std::atoi(v) : -1; }();
    if (ct < 2) return 0;
    if (env >= 0) return env > 0 && env <= 3 && ct % env == 0 ? env : 0;
    // fused_gr_bench cold on an RTX 2080 Ti (down incl. a stamp): T 4 29.1 -> 27.3 us, T 6 38.5 -> 32.2 with pairs;
    // one token per block is slower at every T (the weights are read from L2 once per group)
    static int per_dev[64];   // 0 unknown, 1 no, 2 sm_75, 3 a 12.0 card with 80+ SMs, 4 a smaller 12.0 card
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    if (!per_dev[dev]) {
        int major = 0, minor = 0, sms = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        per_dev[dev] = strata::sm75_default(major, minor) ? 2 : strata::sm12x_default(major, minor, strata::kGb10GrDownTg) ? (sms >= 80 ? 3 : 4) : 1;   // Turing, STRATA_SM75_PERF=1
    }
    // a 12.0 card (sm120_series.hpp) with 80+ SMs: one token a block row for every launch of 2+ tokens (RTX PRO 5000, fixed
    // rounds against token pairs: 2 tokens -2.1%, 3 -2.3%, 4 -0.2%, 5 -2.5%; pairs against no split at 4 tokens -2.4%); a
    // smaller one (RTX 5070, 48 SMs: 1 and 2 could not be told apart, an earlier run leaned to 2) token pairs at every even launch
    if (per_dev[dev] == 3) return ct >= 2 ? 1 : 0;
    if (per_dev[dev] == 4) return ct % 2 == 0 ? 2 : 0;
    return per_dev[dev] == 2 && (ct == 4 || ct == 6) ? 2 : 0;
#endif
}
// STRATA_GR_R2 (v3 read, 5..8-token launches; default 2): 0 = the generic kernels as before, 1 / 2 / 4 = the exact-T kernels with that many down
// rows per warp (the same dots in the same order, so the same bits; fewer blocks stage the same activations less often)
static int gr_r2() {
    static const int v = [] { const char* e = std::getenv("STRATA_GR_R2"); return e != nullptr ? std::atoi(e) : 2; }();
    return v == 1 || v == 2 || v == 4 ? v : 0;
}

#if !defined(__HIPCC__)
// ---- STRATA_GR_V70=1 (opt-in, Volta sm_70 only): the token-split read.  On a V100 the default read keeps one warp
// per row for all of a window's tokens: 41 blocks of 8 rows for the down projection (half of the 80 SMs idle) and
// the activations staged by a plain copy (sm_70 has no cp.async), so each extra token adds ~4-5 us of latency-bound
// work.  Here a warp owns one (row, token) pair instead - the down read is 324 blocks of T warps (one row, warp k =
// token k), the up read N/2 blocks of 2 columns x HC streams x T tokens with 8 threads a (row, token).  Every value is
// computed with exactly the default kernels' operations in their order: the down lane L sums the chunks L + 32 q in
// ascending q (acc += the chunk's 8-FMA dot) and the xor butterfly, as gr_down_staged / gr_down_multi do; the up's
// group of 8 does gr_up_fast_kernel's old lanes j, j+8, j+16, j+24 and the tail chunk 32 + j with the same xor8 tree;
// the epilogues are theirs.  Only who computes what changes: more warps in flight, the T warps of a row reading its
// weights through L1.  The norm is the variant's own (plain / split / split-fast).  Not taken with Q8 weights
// (STRATA_HC_REQ8 / HC_Q8) or the q8_1 tail (STRATA_QFUSE).  fused_gr_check compares it bit for bit with the default
// read at 1-8 tokens on the card and turns it off there if any output differs.  Compiled for the shape it was
// written for (LR 320: the tail chunk 32 + j, HC 4) and for sm_70 device code only; any other build or card keeps the
// default read.
constexpr int V70_UC = 2;   // up: columns a block
constexpr bool kV70Shape = LR == 320 && HC == 4 && (D / 8) % 32 == 0 && N % V70_UC == 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 700
#define STRATA_GR_V70_DEVICE 0   // device code for another architecture: empty kernels the host never launches
#else
#define STRATA_GR_V70_DEVICE 1
#endif
__device__ __forceinline__ float v70_xor8(float v) {
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
template <int T>
__global__ void __launch_bounds__(32 * T) gr_down_ts_kernel(GrMulti m) {
    static_assert(T >= 1 && T <= kFusedGrMaxT, "one warp a token");
#if STRATA_GR_V70_DEVICE
    if constexpr (kV70Shape) {
        constexpr int NQ = D / 8 / 32;                               // chunks of 8 a lane: 40 in Flash-Next
        constexpr int BQ = NQ % 20 == 0 ? 20 : (NQ % 16 == 0 ? 16 : (NQ % 8 == 0 ? 8 : 1));
        const int lane = threadIdx.x & 31, k = threadIdx.x >> 5, row = blockIdx.x;
        const bool inj = row >= LR;                                  // launched only when w_inject is set
        const uint16_t* wrow = inj ? m.a[0].w_inject + (size_t) (row - LR) * D : m.a[0].w_down + (size_t) row * D;
        const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
        const float4* x4 = reinterpret_cast<const float4*>(m.xn + (size_t) k * D);
        float acc = 0.0f;
#pragma unroll
        for (int q0 = 0; q0 < NQ; q0 += BQ) {
            uint4 w[BQ];
#pragma unroll
            for (int b = 0; b < BQ; ++b) w[b] = __ldg(w4 + lane + 32 * (q0 + b));
#pragma unroll
            for (int b = 0; b < BQ; ++b) {
                const int j = lane + 32 * (q0 + b);
                acc += dot8v(w[b], __ldg(x4 + 2 * j), __ldg(x4 + 2 * j + 1));
            }
        }
        const float s = warp_sum(acc);
        if (lane != 0) return;
        if (inj) {
            m.a[k].inject_out[row - LR] = s;
        } else {
            const float x = s / (float) HC;
            m.a[k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
#endif
}
template <int T>
__global__ void __launch_bounds__(32 * V70_UC * T) gr_up_ts_kernel(GrMulti m) {
    static_assert(T >= 1 && T <= kFusedGrMaxT, "8 threads a (row, token)");
    static_assert(HC == 4, "32 UC T threads = HC x UC x T groups of 8");
#if STRATA_GR_V70_DEVICE
    if constexpr (kV70Shape) {   // LR 320: chunks 0..31 in 4 steps of 8, the tail chunk 32 + j (as gr_up_fast_kernel)
        constexpr int UC = V70_UC, NT = 32 * UC * T;
        __shared__ __align__(16) float lo[T][LR];
        __shared__ float g[T][HC][UC];
        const int t = threadIdx.x, j = t & 7, grp = t >> 3;
        const int k = grp % T, r = grp / T, c = r / UC, dd = r - c * UC, d0 = blockIdx.x * UC, i = c * N + d0 + dd;
        const FusedGrArgs& a = m.a[k];
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
        uint4 w[5];
#pragma unroll
        for (int q = 0; q < 4; ++q) w[q] = __ldg(w4 + j + 8 * q);
        w[4] = __ldg(w4 + 32 + j);
        const bool apply = a.apply;
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        if (j == 0) {
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        for (int x = t; x < T * LR; x += NT) lo[x / LR][x % LR] = m.a[x / LR].lo[x % LR];
        __syncthreads();
        const float* l = lo[k];
        const float p0 = dot8(w[0], l + j * 8) + dot8(w[4], l + (32 + j) * 8);   // old lane j and its tail chunk
        const float p1 = dot8(w[1], l + (j + 8) * 8);
        const float p2 = dot8(w[2], l + (j + 16) * 8);
        const float p3 = dot8(w[3], l + (j + 24) * 8);
        const float mine = v70_xor8((p0 + p2) + (p1 + p3));
        if (j == 0) {
            float x0 = rv;
            if (apply) {
                x0 = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), x0);
                a.R_out[i] = x0;
            }
            const float x = x0 * wn * rsc;
            g[k][c][dd] = x * sigmoidf_(mine);
        }
        __syncthreads();
        for (int x = t; x < T * UC; x += NT) {
            const int kk = x / UC, col = x - kk * UC;
            float s = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) s += g[kk][cc][col];
            m.a[kk].mixed[d0 + col] = s / (float) HC;
        }
    }
#endif
}
// per device: fused_gr_check's verdict on the token-split read (0 = not checked, 1 = differs: off, 2 = bitwise)
std::atomic<int> g_v70_ok[64];
// STRATA_GR_V70=1 asked for, the build has the kernels and the current card is Volta (fused_gr_check's question)
bool gr_v70_wanted() {
    if constexpr (!kV70Shape) {
        return false;
    } else {
        static const bool env = [] { const char* v = std::getenv("STRATA_GR_V70"); return v != nullptr && std::atoi(v) != 0; }();
        return env && cur_dev_volta();
    }
}
bool gr_v70_on() {
    if (!gr_v70_wanted()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    return g_v70_ok[dev].load(std::memory_order_relaxed) != 1;   // unchecked (a bench) or checked bitwise
}
template <int T>
void launch_v70_t(const GrMulti& m, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    const unsigned rows = (unsigned) (LR + (m.a[0].w_inject != nullptr ? HC : 0));
    gr_down_ts_kernel<T><<<rows, 32 * T, 0, st>>>(m);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    gr_up_ts_kernel<T><<<N / V70_UC, 32 * V70_UC * T, 0, st>>>(m);
}
// false (nothing launched) for a token count the kernels are not instantiated for
bool launch_v70(const GrMulti& m, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    static_assert(kFusedGrMaxT == 8, "launch_v70 instantiates T = 1..8");
    if constexpr (!kV70Shape) {
        (void) m; (void) st; (void) stamp_buf; (void) stamp_i0;
        return false;
    } else {
        switch (m.T) {
            case 1: launch_v70_t<1>(m, st, stamp_buf, stamp_i0); return true;
            case 2: launch_v70_t<2>(m, st, stamp_buf, stamp_i0); return true;
            case 3: launch_v70_t<3>(m, st, stamp_buf, stamp_i0); return true;
            case 4: launch_v70_t<4>(m, st, stamp_buf, stamp_i0); return true;
            case 5: launch_v70_t<5>(m, st, stamp_buf, stamp_i0); return true;
            case 6: launch_v70_t<6>(m, st, stamp_buf, stamp_i0); return true;
            case 7: launch_v70_t<7>(m, st, stamp_buf, stamp_i0); return true;
            case 8: launch_v70_t<8>(m, st, stamp_buf, stamp_i0); return true;
            default: return false;
        }
    }
}
#endif
#if defined(__HIPCC__)
// Opt-in STRATA_GR_HIOCC=1 (HIP, wave64 + wave32): bit-exact high-occupancy direct down + 4-lane up kernels.
// Down: 0-LDS, 0-barrier, ntload-pipelined, 64 threads = 2 rows/block (2 sub-groups of 32 lanes),
// exact ascending dot8u chunks + MSB-first tsum matching gr_down_staged_kernel bit-for-bit.
constexpr int HO_DOWN_BLOCKS = LR / 2;   // 128 blocks for LR=256 (+1 inject block = 129)

__device__ __forceinline__ uint4 ho_ntload(const uint4* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    typedef unsigned int ho_u32x4 __attribute__((ext_vector_type(4)));
    const ho_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const ho_u32x4*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ float dot8_nohoist(uint4 w, float4 x0, float4 x1) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(w.x), "+v"(w.y), "+v"(w.z), "+v"(w.w));
#endif
    return dot8u(unpack8(w), x0, x1);
}

template <int T>
__global__ void __launch_bounds__(64) gr_down_exact_direct_kernel(GrMulti m) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(T >= 1 && T <= kFusedGrMaxT, "hiocc down supports T = 1..8");
    static_assert(D % 256 == 0 && LR % 2 == 0, "hiocc down direct geometry");
    constexpr int NQ = D / 8 / 32;   // 32 chunks of 8 per lane for q4_lite, 40 for Flash-Next
    constexpr int P = s26ts::pow2_ceil(T);
    const int tid = threadIdx.x, lane = tid & 31, sg = tid >> 5;
    const bool inject_block = (int) blockIdx.x == HO_DOWN_BLOCKS;
    if (inject_block && m.a[0].w_inject == nullptr) return;
    const int n_pass = inject_block ? (HC + 1) / 2 : 1;
    const float4* src4 = reinterpret_cast<const float4*>(m.xn);
    const int tk = s26ts::tsum_token<P>(lane);
    const bool owner = lane == s26ts::tsum_lane<P>(tk) && tk < T;
    for (int ip = 0; ip < n_pass; ++ip) {
        const int row = inject_block ? (ip * 2 + sg) : ((int) blockIdx.x * 2 + sg);
        if (inject_block && row >= HC) continue;
        const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) row * D;
        const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
        uint4 wv_cur = ho_ntload(w4 + lane);
#pragma unroll 1
        for (int q = 0; q < NQ; ++q) {
            const Bf16x8 wvq = unpack8(wv_cur);
            uint4 wv_next = make_uint4(0u, 0u, 0u, 0u);
            if (q + 1 < NQ) wv_next = ho_ntload(w4 + lane + 32 * (q + 1));
            const int j = lane + 32 * q;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4* x4 = src4 + (size_t) k * (D / 4) + 2 * j;
                acc[k] += dot8u(wvq, x4[0], x4[1]);
            }
            if (q + 1 < NQ) wv_cur = wv_next;
        }
        const float sum = s26ts::tsum<P>(acc, lane);
        if (owner) {
            if (inject_block) {
                m.a[tk].inject_out[row] = sum;
            } else {
                const float x = sum / (float) HC;
                m.a[tk].lo[row] = x / (1.0f + __expf(-x));
            }
        }
    }
}

// Up: 8 columns x 4 streams = 32 rows per 128-thread block (4 lanes per row, 256 blocks for N=2048).
// Each lane sums its 8 chunks in exact MSB-first 16->8->4 order, followed by DPP XOR 2 then XOR 1.
constexpr int HO_UP_COLS = 8;
constexpr int HO_UP_THREADS = 128;
constexpr int HO_UP_BLOCKS = N / HO_UP_COLS;

__device__ __forceinline__ float ho_dpp_xor2(float v) {
#if defined(__gfx906__) || defined(__GFX9__)
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xf, 0xf, false));
#elif defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
#else
    return __shfl_xor_sync(0xffffffffu, v, 2);
#endif
}

__device__ __forceinline__ float ho_dpp_xor1(float v) {
#if defined(__gfx906__) || defined(__GFX9__)
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0xB1, 0xf, 0xf, false));
#elif defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
#else
    return __shfl_xor_sync(0xffffffffu, v, 1);
#endif
}

template <int T>
__global__ void
#if defined(__gfx906__) || defined(__GFX9__)
__launch_bounds__(HO_UP_THREADS, 2)
#else
__launch_bounds__(HO_UP_THREADS, 4)
#endif
gr_up_exact_4lane_kernel(GrMulti m) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(T >= 1 && T <= kFusedGrMaxT, "hiocc up supports T = 1..8");
    static_assert(HC * HO_UP_COLS == 32 && HO_UP_THREADS == 128, "4 lanes per row, 32 rows per block");
    static_assert(LR >= 256 && LR % 64 == 0 && LR <= 512, "hiocc up LR geometry");
    static_assert(kFusedGrMaxT * HO_UP_COLS <= HO_UP_THREADS, "mixed reduction fits one step");
    constexpr int TAIL_U = (LR / 8 - 32) / 4;   // 0 (LR=256), 2 (LR=320), 4 (LR=384), 8 (LR=512)
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float g[T][HC][HO_UP_COLS];
    const int tid = threadIdx.x, q = tid & 3, rr = tid >> 2;
    const int c = rr / HO_UP_COLS, dd = rr - c * HO_UP_COLS, d0 = blockIdx.x * HO_UP_COLS, i = c * N + d0 + dd;
    const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
    uint4 wu[8];
    uint4 wt[TAIL_U > 0 ? TAIL_U : 1];
#pragma unroll
    for (int u = 0; u < 8; ++u) wu[u] = ho_ntload(w4 + q + 4 * u);
    if constexpr (TAIL_U > 0) {
#pragma unroll
        for (int u = 0; u < TAIL_U; ++u) wt[u] = ho_ntload(w4 + 32 + q + 4 * u);
    }
    for (int idx = tid; idx < T * (LR / 4); idx += HO_UP_THREADS) {
        const int k = idx / (LR / 4), off4 = idx - k * (LR / 4);
        *reinterpret_cast<float4*>(&lo[k][off4 * 4]) = *reinterpret_cast<const float4*>(m.a[k].lo + off4 * 4);
    }
    __syncthreads();
    float mine0 = 0.0f, mine1 = 0.0f;
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        const float* lk = lo[k];
        auto eval_u = [&](int u) -> float {
            const int j = (q + 4 * u) * 8;
            float pu = dot8_nohoist(wu[u], *reinterpret_cast<const float4*>(lk + j),
                                    *reinterpret_cast<const float4*>(lk + j + 4));
            if constexpr (TAIL_U > 0) {
                if (u < TAIL_U) {
                    const int jt = (32 + q + 4 * u) * 8;
                    pu += dot8_nohoist(wt[u], *reinterpret_cast<const float4*>(lk + jt),
                                       *reinterpret_cast<const float4*>(lk + jt + 4));
                }
            }
            return pu;
        };
        float s8_0 = (eval_u(0) + eval_u(4)) + (eval_u(2) + eval_u(6));
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(s8_0) :: "memory");
#endif
        const float s8_1 = (eval_u(1) + eval_u(5)) + (eval_u(3) + eval_u(7));
        float a = s8_0 + s8_1;
        a += ho_dpp_xor2(a);
        a += ho_dpp_xor1(a);
        if ((k & 3) == q) {
            if (k < 4) mine0 = a;
            else mine1 = a;
        }
    }
    // gr_norm_split_fast_kernel<true> already wrote R_out (when apply) and m.xn = (R' * w_norm) * rs.
    const int k0 = q;
    if (k0 < T) g[k0][c][dd] = m.xn[(size_t) k0 * D + (size_t) i] * sigmoidf_(mine0);
    if constexpr (T > 4) {
        const int k1 = q + 4;
        if (k1 < T) g[k1][c][dd] = m.xn[(size_t) k1 * D + (size_t) i] * sigmoidf_(mine1);
    }
    __syncthreads();
    if (tid < T * HO_UP_COLS) {
        const int k = tid >> 3, col = tid & 7;
        float s = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) s += g[k][sc][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n<4, 4>(m, d0);
}

// Q32 4-lane up: 32 columns x 4 streams = 128 rows per 512-thread block (N/32 = 64 blocks for N=2048).
// Fence-free local LDS mixed_s[T][32] + warp_max/warp_sum q8_1 tail (0 atomics, 0 __threadfence, 0 volatile global read).
template <int T>
#if defined(__gfx906__) || defined(__GFX9__)
__global__ void __launch_bounds__(Q32_THREADS, 1) gr_up_exact_q32_4lane_kernel(GrMulti m) {
#else
__global__ void __launch_bounds__(Q32_THREADS, 2) gr_up_exact_q32_4lane_kernel(GrMulti m) {
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(T >= 1 && T <= kFusedGrMaxT, "hiocc q32 up supports T = 1..8");
    static_assert(HC * Q32_COLS * 4 == Q32_THREADS, "4 lanes per row, 128 rows per Q32 block");
    static_assert(N % Q32_COLS == 0 && Q32_COLS == 32, "Q32 block owns one 32-col q8_1 group");
    static_assert(LR >= 256 && LR % 64 == 0 && LR <= 512, "hiocc up LR geometry");
    static_assert(kFusedGrMaxT * Q32_COLS <= Q32_THREADS, "mixed reduction fits one step");
    constexpr int TAIL_U = (LR / 8 - 32) / 4;
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float g[T][HC][Q32_COLS];
    __shared__ float mixed_s[T][Q32_COLS];
    const int tid = threadIdx.x, q = tid & 3, rr = tid >> 2;
    const int c = rr / Q32_COLS, dd = rr - c * Q32_COLS, d0 = blockIdx.x * Q32_COLS, i = c * N + d0 + dd;
    const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
    uint4 wu[8];
    uint4 wt[TAIL_U > 0 ? TAIL_U : 1];
#pragma unroll
    for (int u = 0; u < 8; ++u) wu[u] = ho_ntload(w4 + q + 4 * u);
    if constexpr (TAIL_U > 0) {
#pragma unroll
        for (int u = 0; u < TAIL_U; ++u) wt[u] = ho_ntload(w4 + 32 + q + 4 * u);
    }
    for (int idx = tid; idx < T * (LR / 4); idx += Q32_THREADS) {
        const int k = idx / (LR / 4), off4 = idx - k * (LR / 4);
        *reinterpret_cast<float4*>(&lo[k][off4 * 4]) = *reinterpret_cast<const float4*>(m.a[k].lo + off4 * 4);
    }
    __syncthreads();
    float mine0 = 0.0f, mine1 = 0.0f;
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        const float* lk = lo[k];
        auto eval_u = [&](int u) -> float {
            const int j = (q + 4 * u) * 8;
            float pu = dot8_nohoist(wu[u], *reinterpret_cast<const float4*>(lk + j),
                                    *reinterpret_cast<const float4*>(lk + j + 4));
            if constexpr (TAIL_U > 0) {
                if (u < TAIL_U) {
                    const int jt = (32 + q + 4 * u) * 8;
                    pu += dot8_nohoist(wt[u], *reinterpret_cast<const float4*>(lk + jt),
                                       *reinterpret_cast<const float4*>(lk + jt + 4));
                }
            }
            return pu;
        };
        float s8_0 = (eval_u(0) + eval_u(4)) + (eval_u(2) + eval_u(6));
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(s8_0) :: "memory");
#endif
        const float s8_1 = (eval_u(1) + eval_u(5)) + (eval_u(3) + eval_u(7));
        float a = s8_0 + s8_1;
        a += ho_dpp_xor2(a);
        a += ho_dpp_xor1(a);
        if ((k & 3) == q) {
            if (k < 4) mine0 = a;
            else mine1 = a;
        }
    }
    // gr_norm_split_fast_kernel<true> already wrote R_out (when apply) and m.xn = (R' * w_norm) * rs.
    const int k0 = q;
    if (k0 < T) g[k0][c][dd] = m.xn[(size_t) k0 * D + (size_t) i] * sigmoidf_(mine0);
    if constexpr (T > 4) {
        const int k1 = q + 4;
        if (k1 < T) g[k1][c][dd] = m.xn[(size_t) k1 * D + (size_t) i] * sigmoidf_(mine1);
    }
    __syncthreads();
    if (tid < T * Q32_COLS) {
        const int k = tid >> 5, col = tid & 31;
        float s = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) s += g[k][sc][col];
        const float v = s / (float) HC;
        m.a[k].mixed[d0 + col] = v;
        mixed_s[k][col] = v;
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    if (warp < T) {
        const float xi = mixed_s[warp][lane];
        const float amax = warp_max(fabsf(xi));
        const float sum = warp_sum(xi);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t qv = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + d0 / 32;
        y->qs[lane] = qv;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}
#endif

#if defined(__HIPCC__)
void launch_exact_v2_impl(const GrContig& c, int n_tok, int dev, cudaStream_t st,
                          unsigned long long* stamp_buf, int stamp_i0);
void launch_exact_v2(const GrContig& c, int n_tok, int dev, cudaStream_t st,
                     unsigned long long* stamp_buf, int stamp_i0);
bool launch_v6(const GrContig& c, int n_tok, int dev, cudaStream_t st,
               unsigned long long* stamp_buf, int stamp_i0, bool fuse_norm);
bool launch_v7(const GrContig& c, int n_tok, int dev, cudaStream_t st,
               unsigned long long* stamp_buf, int stamp_i0, bool fuse_norm);
void launch_exact_persist(const GrContig& c, int n_tok, int dev, cudaStream_t st,
                          unsigned long long* stamp_buf, int stamp_i0);
bool exact_persist_prepare(int dev, std::string& why);
#endif

// v70 = false: never the STRATA_GR_V70 read (fused_gr_selftest's default-read sets)
// allow_exact = false: baseline plain/split/staged reference calls in selftest / parity checks
void launch_multi(const GrMulti& m, int variant, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0,
                  bool v70 = true, bool allow_exact = true) {
    const int n_tok = m.T;
    const bool q8w = m.a[0].s_down != nullptr;   // STRATA_HC_REQ8: w_down / w_up hold int8 codes
#if defined(__HIPCC__)
    (void) v70;
    if (allow_exact && !q8w) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
            (void) cudaGetLastError();
        } else {
            GrContig c{};
            if (try_make_contig(m, c)) {
                if (exact_persist_wanted_dev(dev) &&
                    exact_persist_mode_dev(dev) != kExactModeW64V4Three &&
                    g_exact_persist_ok[dev].load(std::memory_order_relaxed) == 0 &&
                    g_exact_persist_bar[dev].load(std::memory_order_acquire) == nullptr) {
                    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(st, &cap) == cudaSuccess) {
                        if (cap == cudaStreamCaptureStatusNone) {
                            std::string why;
                            if (!exact_persist_prepare(dev, why)) {
                                std::fprintf(stderr, "strata hc: CUDA%d: %s unavailable (%s); falling back\n",
                                             dev, exact_persist_flag_str(dev).c_str(), why.c_str());
                            }
                        }
                    } else {
                        (void) cudaGetLastError();
                    }
                }
                if (hc_v7_wanted_dev(dev) && g_hc_v7_ok[dev].load(std::memory_order_acquire) == 0) {
                    (void) fused_gr_v7_prepare_and_selftest(dev, c.w_down, c.w_inject, c.w_up, N, D, HC, LR,
                                                            (void*) st);
                }
                if (hc_v6_wanted_dev(dev) && !hc_v7_wanted_dev(dev) &&
                    g_hc_v6_ok[dev].load(std::memory_order_acquire) == 0) {
                    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(st, &cap) == cudaSuccess) {
                        if (cap == cudaStreamCaptureStatusNone) {
                            (void) fused_gr_v6_prepare_and_selftest(dev, c.w_down, c.w_inject, c.w_up, N, D, HC, LR,
                                                                    (void*) st);
                        }
                    } else {
                        (void) cudaGetLastError();
                    }
                }
                const bool want_p = exact_persist_on(dev);
                const bool want_v7 = hc_v7_on(dev);
                const bool want_v6 = hc_v6_on(dev);
                const bool want_v2 = exact_v2_on(dev);
                if (want_p) {
                    strata::dispatch::kernel(strata::dispatch::kHc, variant, 0, D, n_tok, n_tok);
                    launch_exact_persist(c, n_tok, dev, st, stamp_buf, stamp_i0);
                    return;
                }
                if (want_v7) {
                    strata::dispatch::kernel(strata::dispatch::kHc, variant, 0, D, n_tok, n_tok);
                    if (launch_v7(c, n_tok, dev, st, stamp_buf, stamp_i0, hc_v7_fuse_norm_env() != 0)) {
                        return;
                    }
                }
                if (want_v6) {
                    strata::dispatch::kernel(strata::dispatch::kHc, variant, 0, D, n_tok, n_tok);
                    if (launch_v6(c, n_tok, dev, st, stamp_buf, stamp_i0, hc_v6_fuse_norm_env() != 0)) {
                        return;
                    }
                }
                if (want_v2) {
                    strata::dispatch::kernel(strata::dispatch::kHc, variant, 0, D, n_tok, n_tok);
                    launch_exact_v2(c, n_tok, dev, st, stamp_buf, stamp_i0);
                    return;
                }
            }
        }
    }
    if (!q8w && gr_hiocc_on()) {
        static_assert(kFusedGrMaxT == 8, "hiocc path instantiates T = 1..8");
        strata::dispatch::kernel(strata::dispatch::kHc, variant, 0, D, n_tok, n_tok);
        gr_norm_split_fast_kernel<true><<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        const int down_blocks = HO_DOWN_BLOCKS + (m.a[0].w_inject != nullptr ? 1 : 0);
        switch (n_tok) {
            case 1: gr_down_exact_direct_kernel<1><<<down_blocks, 64, 0, st>>>(m); break;
            case 2: gr_down_exact_direct_kernel<2><<<down_blocks, 64, 0, st>>>(m); break;
            case 3: gr_down_exact_direct_kernel<3><<<down_blocks, 64, 0, st>>>(m); break;
            case 4: gr_down_exact_direct_kernel<4><<<down_blocks, 64, 0, st>>>(m); break;
            case 5: gr_down_exact_direct_kernel<5><<<down_blocks, 64, 0, st>>>(m); break;
            case 6: gr_down_exact_direct_kernel<6><<<down_blocks, 64, 0, st>>>(m); break;
            case 7: gr_down_exact_direct_kernel<7><<<down_blocks, 64, 0, st>>>(m); break;
            default: gr_down_exact_direct_kernel<8><<<down_blocks, 64, 0, st>>>(m); break;
        }
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        if (m.a[0].q8_mixed != nullptr && qfuse_hc_local()) {
            switch (n_tok) {
                case 1: gr_up_exact_q32_4lane_kernel<1><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
                case 2: gr_up_exact_q32_4lane_kernel<2><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
                case 3: gr_up_exact_q32_4lane_kernel<3><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
                case 4: gr_up_exact_q32_4lane_kernel<4><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
                case 5: gr_up_exact_q32_4lane_kernel<5><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
                case 6: gr_up_exact_q32_4lane_kernel<6><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
                case 7: gr_up_exact_q32_4lane_kernel<7><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
                default: gr_up_exact_q32_4lane_kernel<8><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            }
            return;
        }
        switch (n_tok) {
            case 1: gr_up_exact_4lane_kernel<1><<<HO_UP_BLOCKS, HO_UP_THREADS, 0, st>>>(m); break;
            case 2: gr_up_exact_4lane_kernel<2><<<HO_UP_BLOCKS, HO_UP_THREADS, 0, st>>>(m); break;
            case 3: gr_up_exact_4lane_kernel<3><<<HO_UP_BLOCKS, HO_UP_THREADS, 0, st>>>(m); break;
            case 4: gr_up_exact_4lane_kernel<4><<<HO_UP_BLOCKS, HO_UP_THREADS, 0, st>>>(m); break;
            case 5: gr_up_exact_4lane_kernel<5><<<HO_UP_BLOCKS, HO_UP_THREADS, 0, st>>>(m); break;
            case 6: gr_up_exact_4lane_kernel<6><<<HO_UP_BLOCKS, HO_UP_THREADS, 0, st>>>(m); break;
            case 7: gr_up_exact_4lane_kernel<7><<<HO_UP_BLOCKS, HO_UP_THREADS, 0, st>>>(m); break;
            default: gr_up_exact_4lane_kernel<8><<<HO_UP_BLOCKS, HO_UP_THREADS, 0, st>>>(m); break;
        }
        return;
    }
#endif
#if STRATA_GR_FAST_BUILD
    // wave64 (gfx906): the latency-hidden norm/up (STRATA_GR_FAST=0: off) - the same sums in the same order as the kernels
    // they replace (gr_parity checks the multi-token read against single-token calls bitwise)
    const bool fast = gr_fast();
    if (variant >= kHcSplit) {
        if (norm_fast_on()) gr_norm_split_fast_kernel<false><<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
        else gr_norm_split_kernel<<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
    } else if (fast) gr_norm_fast_kernel<<<n_tok, THREADS, 0, st>>>(m);
    else gr_norm_multi_kernel<<<n_tok, THREADS, 0, st>>>(m);
#else
    if (variant >= kHcSplit) {
        if (norm_fast_on()) gr_norm_split_fast_kernel<false><<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
        else gr_norm_split_kernel<<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
    } else gr_norm_multi_kernel<<<n_tok, THREADS, 0, st>>>(m);
#endif
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
#if !defined(__HIPCC__)
    (void) allow_exact;
    // STRATA_GR_V70=1 (Volta, opt-in): the token-split down and up reads above, bitwise the plain / split / staged kernels
    if (v70 && !q8w && m.a[0].q8_mixed == nullptr && gr_v70_on() && launch_v70(m, st, stamp_buf, stamp_i0)) {
        // BW-MEASURE: var 30 = the token-split read (as the stream-split read counts 20 + split), n_in = N, n_out = LR
        strata::dispatch::kernel(strata::dispatch::kHc, 30, 0, N, LR, n_tok);
        return;
    }
#endif
    // STRATA_HC_Q8: the staged down kernel reads bf16 only, so Q8 weights take split's down kernel (the plain one)
    const bool staged = variant >= kHcStaged && m.a[0].s_down == nullptr;
    int tv = N;
    const int chunk_tok = down_chunk(staged, &tv);
    // BW-MEASURE: the hyper-connection read's form: var = layout variant (0 plain, 1 split, 2 staged), type = 1 for Q8 weights, n_in = down tile,
    // n_out = tokens a down launch, ncols = tokens
    strata::dispatch::kernel(strata::dispatch::kHc, variant, m.a[0].s_down != nullptr ? 1 : 0, tv, chunk_tok, n_tok);
    const size_t per_tok = (staged ? (size_t) 2 * H_TILE : (size_t) tv) * sizeof(float);
    static const bool no_multi_gr = [] {
        const char* no = std::getenv("STRATA_NO_MULTI_GR");
        return no != nullptr && no[0] != '\0' && no[0] != '0';
    }();
    const bool exact_t = !no_multi_gr;
    for (int c0 = 0; c0 < n_tok; c0 += chunk_tok) {
        const int ct = n_tok - c0 < chunk_tok ? n_tok - c0 : chunk_tok;
        GrMulti c{};
        if (ct == n_tok) {
            c = m;
        } else {
            c.xn = m.xn + (size_t) c0 * D;
            c.T = ct;
            for (int k = 0; k < ct; ++k) c.a[k] = m.a[c0 + k];
        }
        const size_t smem = (size_t) ct * per_tok;
        // #443, STRATA_GR_DOWN_MAX4: launches of up to 4 tokens hold 4 tokens' sums per thread instead of
        // kFusedGrMaxT - the same tile, block size, accumulation order and plain/split/staged path, so the same bits
        // (decided once per device: this runs per layer when decode is not captured)
        const bool max4 = ct <= 4 && gr_down_max4();
        if (staged) {
            // #783 PR-g (stuchapin909): a launch of exactly ct <= 6 tokens is its own instantiation, the loop bounds
            // are compile-time (the same sums in the same order); STRATA_NO_MULTI_GR=1 keeps the generic kernels
            const int tg = down_tg(ct);
            if (exact_t && tg > 0 && tg < ct) {
                const dim3 grid(DOWN_BLOCKS + 1, (unsigned) (ct / tg));
                const size_t sm_g = (size_t) tg * per_tok;
                if (tg == 1) gr_down_staged_kernel<1, true><<<grid, THREADS, sm_g, st>>>(c);
                else if (tg == 2) gr_down_staged_kernel<2, true><<<grid, THREADS, sm_g, st>>>(c);
                else gr_down_staged_kernel<3, true><<<grid, THREADS, sm_g, st>>>(c);
            } else
            if (exact_t && ct == 1) gr_down_staged_kernel<1, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (exact_t && ct == 2) gr_down_staged_kernel<2, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (exact_t && ct == 3) gr_down_staged_kernel<3, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (exact_t && ct == 4) gr_down_staged_kernel<4, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (exact_t && ct == 5) gr_down_staged_kernel<5, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (exact_t && ct == 6) gr_down_staged_kernel<6, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (max4) gr_down_staged_kernel<4><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else gr_down_staged_kernel<><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
        } else if (tv == (N / 2)) {
            if (q8w) {   // STRATA_HC_REQ8
                if (max4) gr_down_multi_kernel<(N / 2), 4, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
                else gr_down_multi_kernel<(N / 2), kFusedGrMaxT, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            } else if (max4) gr_down_multi_kernel<(N / 2), 4><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else gr_down_multi_kernel<(N / 2)><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
        } else {
            if (q8w) {   // STRATA_HC_REQ8
                if (max4) gr_down_multi_kernel<N, 4, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
                else gr_down_multi_kernel<N, kFusedGrMaxT, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            } else if (max4) gr_down_multi_kernel<N, 4><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else gr_down_multi_kernel<N><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
        }
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    // 149-cuda: the wide up read (test arm; STRATA_GR_UP_WIDE=1).  The q8_1 tail of S26 needs the 16-column
    // blocks, so the wide kernel is only used when no q8_1 image is written.
    if (!q8w && m.a[0].q8_mixed == nullptr && gr_up_wide_on()) {
        switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
            case 1: gr_up_wide_kernel<1, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            case 2: gr_up_wide_kernel<2, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            case 3: gr_up_wide_kernel<3, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            case 4: gr_up_wide_kernel<4, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            case 5: gr_up_wide_kernel<5, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            case 6: gr_up_wide_kernel<6, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            default: gr_up_wide_kernel<kFusedGrMaxT, false><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
        }
    } else
#if defined(__HIPCC__)
    if (!q8w && m.a[0].q8_mixed != nullptr && qfuse_hc_local() && (!fast || m.a[0].q8_cnt == nullptr)) {
        switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
            case 1: gr_up_q32_kernel<1, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            case 2: gr_up_q32_kernel<2, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            case 3: gr_up_q32_kernel<3, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            case 4: gr_up_q32_kernel<4, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            case 5: gr_up_q32_kernel<5, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            case 6: gr_up_q32_kernel<6, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            default: gr_up_q32_kernel<kFusedGrMaxT, false><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
        }
        return;
    } else
#endif
#if STRATA_GR_FAST_BUILD
    if (fast && !q8w) gr_up_fast_kernel<<<UPM_BLOCKS, THREADS, 0, st>>>(m);
    else
#endif
    if (q8w) {   // STRATA_HC_REQ8: the up kernel on int8 rows
        switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
            case 1: gr_up_multi_kernel<1, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 2: gr_up_multi_kernel<2, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 3: gr_up_multi_kernel<3, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 4: gr_up_multi_kernel<4, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 5: gr_up_multi_kernel<5, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 6: gr_up_multi_kernel<6, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            default: gr_up_multi_kernel<kFusedGrMaxT, false, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        }
    } else if (n_tok >= 3 && up75_on()) {   // T 1-2: gr_up_multi_kernel is as fast or faster (fused_gr_bench, cold)
        switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
            case 1: gr_up75_kernel<1, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 2: gr_up75_kernel<2, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 3: gr_up75_kernel<3, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 4: gr_up75_kernel<4, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 5: gr_up75_kernel<5, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 6: gr_up75_kernel<6, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            default: gr_up75_kernel<kFusedGrMaxT, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        }
    } else
    switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
        case 1: gr_up_multi_kernel<1, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        case 2: gr_up_multi_kernel<2, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        case 3: gr_up_multi_kernel<3, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        case 4: gr_up_multi_kernel<4, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        case 5: gr_up_multi_kernel<5, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        case 6: gr_up_multi_kernel<6, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        default: gr_up_multi_kernel<kFusedGrMaxT, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
    }
}

/// STRATA_HC_SPLIT: unset or 2 = the newest the check accepts (staged), 1 = at most split, 0 = the plain read
int env_variant() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_HC_SPLIT");
        if (e == nullptr || e[0] == '\0') return kHcStaged;
        if (e[0] == '0') return kHcPlain;
        if (e[0] == '1') return kHcSplit;
        return kHcStaged;
    }();
    return v;
}

// per device: the variant `fused_gr_check` chose (0 = not checked yet)
std::atomic<int> g_variant[64];


#if STRATA_GR_FAST_BUILD
// ---- AMD fast path (STRATA_GR_FAST, default 1; 0 = the old kernels): the same arithmetic per value in the same order, latency
// hidden.  gr_norm: one block per token (as before) but a thread's 10 float4 of R / bo / w_norm are loaded
// before any is used, and xn stays in registers until rs is known (was: store, then re-read the 40 KB).
// gr_up: a warp's 8 rows of w_up and their epilogue inputs are loaded before the dots (was: one row's load chain
// after another).
constexpr int NQ = D / (THREADS * 4);   // 10 float4 per thread
static_assert(D % (THREADS * 4) == 0, "whole float4 per thread");
__global__ void __launch_bounds__(THREADS) gr_norm_fast_kernel(GrMulti m) {
    __shared__ float part[WARPS][HC];
    __shared__ float s_rs[HC];
    const FusedGrArgs& a = m.a[blockIdx.x];
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float4 r[NQ], g[NQ];
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const int i = t * 4 + k * THREADS * 4;
        r[k] = *reinterpret_cast<const float4*>(a.R + i);
        g[k] = *reinterpret_cast<const float4*>(a.w_norm + i);
    }
    if (a.apply) {
#pragma unroll
        for (int k = 0; k < NQ; ++k) {
            const int i = t * 4 + k * THREADS * 4, c = i / N, d = i - c * N;
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r[k].x = fmaf(b.x, gw[c], r[k].x); r[k].y = fmaf(b.y, gw[c], r[k].y);
            r[k].z = fmaf(b.z, gw[c], r[k].z); r[k].w = fmaf(b.w, gw[c], r[k].w);
        }
    }
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const int i = t * 4 + k * THREADS * 4, c = i / N;
        const float sq = r[k].x * r[k].x + r[k].y * r[k].y + r[k].z * r[k].z + r[k].w * r[k].w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        r[k] = make_float4(r[k].x * g[k].x, r[k].y * g[k].y, r[k].z * g[k].z, r[k].w * g[k].w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        a.rs[t] = s_rs[t];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const int i = t * 4 + k * THREADS * 4;
        const float sr = s_rs[i / N];
        *reinterpret_cast<float4*>(xn + i) = make_float4(r[k].x * sr, r[k].y * sr, r[k].z * sr, r[k].w * sr);
    }
}
// gr_up: 8 lanes per row instead of a 32-lane warp.  Lane j holds the old lanes j, j+8, j+16, j+24 (and chunk
// 32+j, the old lane j's second chunk): the xor tree's stages 16 and 8 are its own adds (a + b == b + a), stages
// 4, 2, 1 are shuffles inside the 8 - the same tree, bitwise the same sum, 3 shuffles a token instead of 5 and no
// idle lanes on the tail chunks.  A block's 64 rows are 2 passes of 32 groups, their weights loaded up front.
__device__ __forceinline__ float xor8(float v) {
#if defined(__gfx906__) || defined(__GFX9__)
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101f));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x4E, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0xB1, 0xf, 0xf, false));
#elif defined(__HIP_DEVICE_COMPILE__)
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
#else
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
#endif
    return v;
}
__global__ void __launch_bounds__(THREADS) gr_up_fast_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[kFusedGrMaxT][LR];
    __shared__ float g[kFusedGrMaxT][HC][UPM_COLS];
    const int t = threadIdx.x, j = t & 7, grp = t >> 3;
    const int T = m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    static_assert(LR % 64 == 0 && LR >= 256 && LR <= 512 && HC * UPM_COLS == 64 && THREADS == 256, "geometry");
    constexpr int TM = (LR / 8 - 32) / 8;   // 8-chunk tails past the first 32 chunks: 0 (LR 256), 1 (320, Flash-Next), 2 (384), 4 (512)
    uint4 w[2][4 + TM + (TM == 0)];
    float rv[2] = {0.0f, 0.0f}, wn[2] = {0.0f, 0.0f}, rsc[2] = {0.0f, 0.0f}, bo[2] = {0.0f, 0.0f}, ip[2] = {0.0f, 0.0f};
    const bool apply = j < T && m.a[j < T ? j : 0].apply;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = grp + 32 * p, c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
#pragma unroll
        for (int q = 0; q < 4; ++q) w[p][q] = __ldg(w4 + j + 8 * q);
#pragma unroll
        for (int mm = 0; mm < TM; ++mm) w[p][4 + mm] = __ldg(w4 + 32 + j + 8 * mm);
        if (j < T) {
            const FusedGrArgs& a = m.a[j];
            rv[p] = a.R[i];
            wn[p] = a.w_norm[i];
            rsc[p] = a.rs[c];
            if (apply) { bo[p] = a.bo_prev[d0 + dd]; ip[p] = a.inj_prev[c]; }
        }
    }
    for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = grp + 32 * p, c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            const float* l = lo[k];
            // old lane j + 8 m: its chunk, then (when the row has a tail chunk 32 + j + 8 m) the tail's dot added to it
            float p0, p1, p2, p3;
            if constexpr (TM == 1) {   // Flash-Next: the expressions this replaced (device code unchanged)
                p0 = dot8(w[p][0], l + j * 8) + dot8(w[p][4], l + (32 + j) * 8);   // old lane j
                p1 = dot8(w[p][1], l + (j + 8) * 8);                               // old lane j + 8
                p2 = dot8(w[p][2], l + (j + 16) * 8);                              // old lane j + 16
                p3 = dot8(w[p][3], l + (j + 24) * 8);                              // old lane j + 24
            } else {
                float pq[4];
#pragma unroll
                for (int mm = 0; mm < 4; ++mm) {
                    pq[mm] = dot8(w[p][mm], l + (j + 8 * mm) * 8);
                    if (mm < TM) pq[mm] += dot8(w[p][4 + mm], l + (32 + j + 8 * mm) * 8);
                }
                p0 = pq[0]; p1 = pq[1]; p2 = pq[2]; p3 = pq[3];
            }
            const float s = xor8((p0 + p2) + (p1 + p3));   // stage 16: (j, j+16), (j+8, j+24); stage 8; then 4, 2, 1
            if (j == k) mine = s;
        }
        if (j < T) {
            float x0 = rv[p];
            if (apply) {
                x0 = fmaf(bo[p], 2.0f * sigmoidf_(ip[p] / (float) HC), x0);
                m.a[j].R_out[i] = x0;
            }
            const float x = x0 * wn[p] * rsc[p];
            g[j][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE, as gr_up_multi_kernel
}
#endif

#if defined(__HIPCC__)
// ---- Bit-exact V2 (STRATA_GR_EXACT_V2=1) and 1-launch Persistent (STRATA_GR_EXACT_PERSIST=1|2) HC read ----
template <bool WRITE_ROUT>
__device__ __forceinline__ void gr_norm_split_fast_block(
    const GrContig& c, int tok, int stream_c, int tid,
    float (&part)[WARPS], float& s_rs) {
    const int lane = tid & 31, warp = tid >> 5;
    float* xn = c.xn + (size_t) tok * D;
    constexpr int KS = (N + THREADS * 4 - 1) / (THREADS * 4);
    float4 r[KS], g[KS];
    bool ok[KS];
    int k0 = 0;
    if (tid < THREADS) {
        const float gw = c.apply ? 2.0f * sigmoidf_(c.inj_prev[(size_t) tok * HC + stream_c] / (float) HC) : 0.0f;
        const float* R_tok = c.R + (size_t) tok * D;
        const float* bo_tok = c.apply ? (c.bo_prev + (size_t) tok * N) : nullptr;
        k0 = (stream_c * N - 4 * tid + THREADS * 4 - 1) / (THREADS * 4);
        if (k0 < 0) k0 = 0;
#pragma unroll
        for (int j = 0; j < KS; ++j) {
            const int i = tid * 4 + (k0 + j) * THREADS * 4;
            ok[j] = i < (stream_c + 1) * N;
            if (ok[j]) {
                r[j] = *reinterpret_cast<const float4*>(R_tok + i);
                g[j] = *reinterpret_cast<const float4*>(c.w_norm + i);
                if (c.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(bo_tok + (i - stream_c * N));
                    r[j].x = fmaf(b.x, gw, r[j].x);
                    r[j].y = fmaf(b.y, gw, r[j].y);
                    r[j].z = fmaf(b.z, gw, r[j].z);
                    r[j].w = fmaf(b.w, gw, r[j].w);
                }
            }
        }
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < KS; ++j) {
            if (ok[j]) {
                if constexpr (WRITE_ROUT) {
                    if (c.apply) {
                        float* R_out_tok = c.R_out + (size_t) tok * D;
                        *reinterpret_cast<float4*>(R_out_tok + tid * 4 + (k0 + j) * THREADS * 4) = r[j];
                    }
                }
                const float sq = r[j].x * r[j].x + r[j].y * r[j].y + r[j].z * r[j].z + r[j].w * r[j].w;
                ss += sq;
                r[j] = make_float4(r[j].x * g[j].x, r[j].y * g[j].y, r[j].z * g[j].z, r[j].w * g[j].w);
            }
        }
        const float v = warp_sum(ss);
        if (lane == 0) part[warp] = v;
    }
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w];
        s_rs = rsqrtf(s / (float) N + c.eps);
        c.rs[(size_t) tok * HC + stream_c] = s_rs;
    }
    __syncthreads();
    if (tid < THREADS) {
        const float rs = s_rs;
#pragma unroll
        for (int j = 0; j < KS; ++j) {
            if (ok[j]) {
                *reinterpret_cast<float4*>(xn + tid * 4 + (k0 + j) * THREADS * 4) =
                    make_float4(r[j].x * rs, r[j].y * rs, r[j].z * rs, r[j].w * rs);
            }
        }
    }
}

template <bool WRITE_ROUT = true>
__global__ void __launch_bounds__(THREADS) gr_norm_split_fast_contig(GrContig c) {
    __shared__ float part[WARPS];
    __shared__ float s_rs;
    gr_norm_split_fast_block<WRITE_ROUT>(c, (int) blockIdx.x, (int) blockIdx.y, (int) threadIdx.x, part, s_rs);
}

constexpr int EXACT_H_TILE = 1024;
constexpr int EXACT_H4 = EXACT_H_TILE / 4;
constexpr int EXACT_PERSIST_MAX_COLS = 48;

template <int T>
constexpr int exact_nw_per_slot() {
    return (T <= 1) ? 1 : (T == 2 ? 2 : (T == 3 ? 3 : (T == 4 ? 2 : 3)));
}

template <int T, int BTHREADS, int NSLOTS, int NBUFS>
__device__ __forceinline__ void gr_down_exact_body(
    const GrContig& c, float4 (&down_lds)[NBUFS][T][EXACT_H4], int b, int nb, int tid) {
    constexpr int H_TILES = D / EXACT_H_TILE;
    constexpr int BQ = 4;
    constexpr int NW = exact_nw_per_slot<T>();
    constexpr int MAX_KT = (T + NW - 1) / NW;
    static_assert(D % EXACT_H_TILE == 0 && EXACT_H_TILE == BQ * 8 * 32, "exact down tile geometry");
    static_assert(NSLOTS * NW <= BTHREADS / 32, "row slots fit block subwarps");
    static_assert(MAX_KT >= 1 && MAX_KT <= 3, "exact down supports T = 1..8");

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = warp / NW;
    const int tg = warp - slot * NW;
    const bool slot_warp = slot < NSLOTS;
    const int nrows_total = (c.w_inject != nullptr) ? (LR + HC) : LR;
    const float4* __restrict__ src4 = reinterpret_cast<const float4*>(c.xn);

    auto lds_idx = [](int s4) -> int {
        return ((s4 & 1) << 7) | ((s4 >> 1) ^ ((s4 & 1) << 3));
    };
    auto stage_tile = [&](int tile_h, int buf) {
        const int base4 = tile_h * EXACT_H4;
        for (int i = tid; i < T * EXACT_H4; i += BTHREADS) {
            const int k = i / EXACT_H4;
            const int s4 = i - k * EXACT_H4;
            down_lds[buf][k][lds_idx(s4)] = src4[(size_t) k * (D / 4) + base4 + s4];
        }
    };

    for (int slot_base = 0; slot_base * nb < nrows_total; slot_base += NSLOTS) {
        if (slot_base > 0) __syncthreads();
        const int row = (slot_base + slot) * nb + b;
        const bool active_row = slot_warp && (row < nrows_total);
        const uint16_t* wrow = active_row
            ? ((row < LR) ? (c.w_down + (size_t) row * D)
                          : (c.w_inject + (size_t) (row - LR) * D))
            : nullptr;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;

        auto eval_token = [&](int cur_buf, int k, float& a,
                              uint4 w0, uint4 w1, uint4 w2, uint4 w3) {
            const float4* lk = down_lds[cur_buf][k];
            const int j0 = lane;
            const int j1 = lane + 32;
            const int j2 = lane + 64;
            const int j3 = lane + 96;
            a += dot8u(unpack8(w0), lk[j0], lk[128 + (j0 ^ 8)]);
            a += dot8u(unpack8(w1), lk[j1], lk[128 + (j1 ^ 8)]);
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(a));
#endif
            a += dot8u(unpack8(w2), lk[j2], lk[128 + (j2 ^ 8)]);
            a += dot8u(unpack8(w3), lk[j3], lk[128 + (j3 ^ 8)]);
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(a));
#endif
        };

        if constexpr (NBUFS == 2) {
            stage_tile(0, 0);
            __syncthreads();
#pragma unroll 1
            for (int h = 0; h < H_TILES; ++h) {
                const int cur = h & 1;
                if (h + 1 < H_TILES) stage_tile(h + 1, cur ^ 1);
                if (active_row) {
                    const uint4* w4 = reinterpret_cast<const uint4*>(wrow + (size_t) h * EXACT_H_TILE);
                    const uint4 w0 = __ldg(w4 + lane);
                    const uint4 w1 = __ldg(w4 + lane + 32);
                    const uint4 w2 = __ldg(w4 + lane + 64);
                    const uint4 w3 = __ldg(w4 + lane + 96);
                    if (tg < T) eval_token(cur, tg, acc0, w0, w1, w2, w3);
                    if constexpr (MAX_KT >= 2) {
                        if (tg + NW < T) eval_token(cur, tg + NW, acc1, w0, w1, w2, w3);
                    }
                    if constexpr (MAX_KT >= 3) {
                        if (tg + 2 * NW < T) eval_token(cur, tg + 2 * NW, acc2, w0, w1, w2, w3);
                    }
                }
                if (h + 1 < H_TILES) __syncthreads();
            }
        } else {
#pragma unroll 1
            for (int h = 0; h < H_TILES; ++h) {
                stage_tile(h, 0);
                __syncthreads();
                if (active_row) {
                    const uint4* w4 = reinterpret_cast<const uint4*>(wrow + (size_t) h * EXACT_H_TILE);
                    const uint4 w0 = __ldg(w4 + lane);
                    const uint4 w1 = __ldg(w4 + lane + 32);
                    const uint4 w2 = __ldg(w4 + lane + 64);
                    const uint4 w3 = __ldg(w4 + lane + 96);
                    if (tg < T) eval_token(0, tg, acc0, w0, w1, w2, w3);
                    if constexpr (MAX_KT >= 2) {
                        if (tg + NW < T) eval_token(0, tg + NW, acc1, w0, w1, w2, w3);
                    }
                    if constexpr (MAX_KT >= 3) {
                        if (tg + 2 * NW < T) eval_token(0, tg + 2 * NW, acc2, w0, w1, w2, w3);
                    }
                }
                if (h + 1 < H_TILES) __syncthreads();
            }
        }

        if (active_row) {
            auto finish_token = [&](int k, float acc) {
                const float sum = warp_sum(acc);
                if (lane == 0) {
                    if (row < LR) {
                        const float x = sum / (float) HC;
                        c.lo[(size_t) k * LR + row] = x / (1.0f + __expf(-x));
                    } else {
                        c.inject_out[(size_t) k * HC + (row - LR)] = sum;
                    }
                }
            };
            if (tg < T) finish_token(tg, acc0);
            if constexpr (MAX_KT >= 2) {
                if (tg + NW < T) finish_token(tg + NW, acc1);
            }
            if constexpr (MAX_KT >= 3) {
                if (tg + 2 * NW < T) finish_token(tg + 2 * NW, acc2);
            }
        }
    }
}

#if defined(__gfx906__) || defined(__GFX9__)
__global__ void __launch_bounds__(192, 2)
gr_down_exact_60_t1_kernel(GrContig c) {
#else
__global__ void __launch_bounds__(192, 4)
gr_down_exact_60_t1_kernel(GrContig c) {
#endif
    __shared__ __align__(16) float4 down_lds[2][1][EXACT_H4];
    gr_down_exact_body<1, 192, 6, 2>(c, down_lds, (int) blockIdx.x, (int) gridDim.x, (int) threadIdx.x);
}

template <int T>
#if defined(__gfx906__) || defined(__GFX9__)
__global__ void __launch_bounds__(512, 1)
gr_down_exact_60_kernel(GrContig c) {
#else
__global__ void __launch_bounds__(512, 2)
gr_down_exact_60_kernel(GrContig c) {
#endif
    static_assert(T >= 2 && T <= kFusedGrMaxT, "exact 60-CU down multi-token supports T = 2..8");
    constexpr int NBUFS = (T <= 4) ? 2 : 1;
    __shared__ __align__(16) float4 down_lds[NBUFS][T][EXACT_H4];
    gr_down_exact_body<T, 512, 5, NBUFS>(c, down_lds, (int) blockIdx.x, (int) gridDim.x, (int) threadIdx.x);
}

template <int T, bool WRITE_Q8>
#if defined(__gfx906__) || defined(__GFX9__)
__global__ void __launch_bounds__(256, 2)
gr_up_exact_q32_8lane_kernel(GrContig c) {
#else
__global__ void __launch_bounds__(256, 4)
gr_up_exact_q32_8lane_kernel(GrContig c) {
#endif
    static_assert(T >= 1 && T <= kFusedGrMaxT, "exact 8-lane up supports T = 1..8");
    static_assert(LR >= 256 && LR <= 512 && (LR % 64) == 0, "exact 8-lane up LR geometry");
    static_assert(Q32_COLS == 32 && HC * Q32_COLS == 128, "exact 8-lane up owns 128 rows in 4 passes");
    constexpr int TM = (LR / 8 - 32) / 8;

    __shared__ __align__(16) float lo[T][LR];
    __shared__ float g[T][HC][Q32_COLS];

    const int tid = (int) threadIdx.x;
    for (int idx = tid; idx < T * (LR / 4); idx += 256) {
        const int k = idx / (LR / 4);
        const int off4 = idx - k * (LR / 4);
        *reinterpret_cast<float4*>(&lo[k][off4 * 4]) =
            *reinterpret_cast<const float4*>(c.lo + (size_t) k * LR + off4 * 4);
    }
    __syncthreads();

    const int grp = tid >> 3;
    const int j = tid & 7;
    const int d0 = (int) blockIdx.x * Q32_COLS;

#pragma unroll 1
    for (int p = 0; p < HC; ++p) {
        const int r = grp + 32 * p;
        const int sc = r / Q32_COLS;
        const int dd = r - sc * Q32_COLS;
        const int i = sc * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(c.w_up + (size_t) i * LR);
        const uint4 w0 = __ldg(w4 + j);
        const uint4 w1 = __ldg(w4 + j + 8);
        const uint4 w2 = __ldg(w4 + j + 16);
        const uint4 w3 = __ldg(w4 + j + 24);
        uint4 wt0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wt1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wt2 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wt3 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (TM >= 1) wt0 = __ldg(w4 + 32 + j);
        if constexpr (TM >= 2) wt1 = __ldg(w4 + 40 + j);
        if constexpr (TM >= 3) wt2 = __ldg(w4 + 48 + j);
        if constexpr (TM >= 4) wt3 = __ldg(w4 + 56 + j);

        float mine = 0.0f;
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const float* l = lo[k];
            float p0 = dot8(w0, l + j * 8);
            float p1 = dot8(w1, l + (j + 8) * 8);
            float p2 = dot8(w2, l + (j + 16) * 8);
            float p3 = dot8(w3, l + (j + 24) * 8);
            if constexpr (TM >= 1) p0 += dot8(wt0, l + (32 + j) * 8);
            if constexpr (TM >= 2) p1 += dot8(wt1, l + (40 + j) * 8);
            if constexpr (TM >= 3) p2 += dot8(wt2, l + (48 + j) * 8);
            if constexpr (TM >= 4) p3 += dot8(wt3, l + (56 + j) * 8);
            const float s = xor8((p0 + p2) + (p1 + p3));
            if (j == k) mine = s;
        }
        if (j < T) {
            const float x = c.xn[(size_t) j * D + (size_t) i];
            g[j][sc][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (warp < T) {
        float s = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) s += g[warp][sc][lane];
        const float v = s / (float) HC;
        c.mixed[(size_t) warp * N + d0 + lane] = v;
        if constexpr (WRITE_Q8) {
            const float amax = warp_max(fabsf(v));
            const float sum = warp_sum(v);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t qv = q8_1_quant(v, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(c.q8_mixed + (size_t) warp * GrContig::q8_stride) + blockIdx.x;
            y->qs[lane] = qv;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}

// ---- Hyper-Connections V6 (STRATA_HC_V6=1, STRATA_HC_V6_FUSE_NORM=1) ----
// Targets N=2048, D=8192, HC=4, LR=256 across T=1..8 with lazy load-time weight repack,
// vmcnt-decoupled streaming down GEMV, loop-interchanged up GEMV, and zero-barrier norm+down fusion.

__device__ __forceinline__ uint4 v6_slc_u4(const uint4* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    typedef unsigned int v6_u32x4 __attribute__((ext_vector_type(4)));
    const v6_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const v6_u32x4*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ void v6_wait_vmcnt0() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
}

__device__ __forceinline__ void v6_wait_vmcnt2() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt vmcnt(2)" ::: "memory");
#endif
}

__device__ __forceinline__ void v6_wait_vmcnt4() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt vmcnt(4)" ::: "memory");
#endif
}

__device__ __forceinline__ void v6_sched_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" ::: "memory");
#endif
}

__device__ __forceinline__ float v6_uniform_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(x)));
#else
    return x;
#endif
}

__device__ __forceinline__ float v6_pick4(int c, float a0, float a1, float a2, float a3) {
    return (c == 0) ? a0 : ((c == 1) ? a1 : ((c == 2) ? a2 : a3));
}

template <int T>
struct V6RsTable {
    float r[T][HC];

    template <int K, int C>
    __device__ __forceinline__ void set_const(float v) {
        static_assert(K >= 0 && K < T && C >= 0 && C < HC, "V6RsTable index out of range");
        r[K][C] = v;
    }

    __device__ __forceinline__ static void set4(float (&row)[HC], int c, float v) {
        if (c == 0) row[0] = v;
        else if (c == 1) row[1] = v;
        else if (c == 2) row[2] = v;
        else row[3] = v;
    }

    __device__ __forceinline__ void set(int k, int c, float v) {
        if constexpr (T == 1) {
            set4(r[0], c, v);
        } else if constexpr (T == 2) {
            if (k == 0) set4(r[0], c, v);
            else set4(r[1], c, v);
        } else if constexpr (T == 3) {
            if (k == 0) set4(r[0], c, v);
            else if (k == 1) set4(r[1], c, v);
            else set4(r[2], c, v);
        } else if constexpr (T == 4) {
            if (k == 0) set4(r[0], c, v);
            else if (k == 1) set4(r[1], c, v);
            else if (k == 2) set4(r[2], c, v);
            else set4(r[3], c, v);
        } else {
            if (k == 0) set4(r[0], c, v);
            else if (k == 1) { if constexpr (T > 1) set4(r[1], c, v); }
            else if (k == 2) { if constexpr (T > 2) set4(r[2], c, v); }
            else if (k == 3) { if constexpr (T > 3) set4(r[3], c, v); }
            else if (k == 4) { if constexpr (T > 4) set4(r[4], c, v); }
            else if (k == 5) { if constexpr (T > 5) set4(r[5], c, v); }
            else if (k == 6) { if constexpr (T > 6) set4(r[6], c, v); }
            else { if constexpr (T > 7) set4(r[7], c, v); }
        }
    }

    __device__ __forceinline__ float get(int k, int c) const {
        if constexpr (T == 1) {
            return v6_pick4(c, r[0][0], r[0][1], r[0][2], r[0][3]);
        } else if constexpr (T == 2) {
            return (k == 0) ? v6_pick4(c, r[0][0], r[0][1], r[0][2], r[0][3])
                            : v6_pick4(c, r[1][0], r[1][1], r[1][2], r[1][3]);
        } else if constexpr (T == 3) {
            switch (k) {
                case 0: return v6_pick4(c, r[0][0], r[0][1], r[0][2], r[0][3]);
                case 1: return v6_pick4(c, r[1][0], r[1][1], r[1][2], r[1][3]);
                default: return v6_pick4(c, r[2][0], r[2][1], r[2][2], r[2][3]);
            }
        } else if constexpr (T == 4) {
            switch (k & 3) {
                case 0: return v6_pick4(c, r[0][0], r[0][1], r[0][2], r[0][3]);
                case 1: return v6_pick4(c, r[1][0], r[1][1], r[1][2], r[1][3]);
                case 2: return v6_pick4(c, r[2][0], r[2][1], r[2][2], r[2][3]);
                default: return v6_pick4(c, r[3][0], r[3][1], r[3][2], r[3][3]);
            }
        } else {
            switch (k & 7) {
                case 0: return v6_pick4(c, r[0][0], r[0][1], r[0][2], r[0][3]);
                case 1: return (T > 1) ? v6_pick4(c, r[1][0], r[1][1], r[1][2], r[1][3]) : 0.0f;
                case 2: return (T > 2) ? v6_pick4(c, r[2][0], r[2][1], r[2][2], r[2][3]) : 0.0f;
                case 3: return (T > 3) ? v6_pick4(c, r[3][0], r[3][1], r[3][2], r[3][3]) : 0.0f;
                case 4: return (T > 4) ? v6_pick4(c, r[4][0], r[4][1], r[4][2], r[4][3]) : 0.0f;
                case 5: return (T > 5) ? v6_pick4(c, r[5][0], r[5][1], r[5][2], r[5][3]) : 0.0f;
                case 6: return (T > 6) ? v6_pick4(c, r[6][0], r[6][1], r[6][2], r[6][3]) : 0.0f;
                default: return (T > 7) ? v6_pick4(c, r[7][0], r[7][1], r[7][2], r[7][3]) : 0.0f;
            }
        }
    }
};

template <int H4>
__device__ __forceinline__ int v6_lds_idx(int s4) {
    if constexpr (H4 == 256) {
        return ((s4 & 1) << 7) | ((s4 >> 1) ^ ((s4 & 1) << 3));
    } else {
        return ((s4 & 1) << 6) | ((s4 >> 1) ^ ((s4 & 1) << 2));
    }
}

template <bool WAVE64>
__global__ void gr_repack_down_v6_kernel(
    const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inject,
    uint16_t* __restrict__ dst,
    int nrows) {
    if constexpr (kHcV6ShapeOk) {
        if constexpr (WAVE64) {
            const int p = (int) blockIdx.x;
            const int tid = (int) threadIdx.x;  // 0..63
            const int r = tid >> 5;
            const int lane = tid & 31;
            const int row = p * 2 + r;
            if (row >= nrows) return;
            const uint4* src = reinterpret_cast<const uint4*>(
                (row < LR) ? (w_down + (size_t) row * D) : (w_inject + (size_t) (row - LR) * D));
            uint4* out = reinterpret_cast<uint4*>(dst) + ((size_t) p * 32 * 64 + (size_t) tid);
            for (int q = 0; q < 32; ++q) {
                out[(size_t) q * 64] = src[q * 32 + lane];
            }
        } else {
            const int row = (int) blockIdx.x;
            const int lane = (int) threadIdx.x;  // 0..31
            if (row >= nrows) return;
            const uint4* src = reinterpret_cast<const uint4*>(
                (row < LR) ? (w_down + (size_t) row * D) : (w_inject + (size_t) (row - LR) * D));
            uint4* out = reinterpret_cast<uint4*>(dst) + ((size_t) row * 32 * 32 + (size_t) lane);
            for (int q = 0; q < 32; ++q) {
                out[(size_t) q * 32] = src[q * 32 + lane];
            }
        }
    } else {
        (void) w_down;
        (void) w_inject;
        (void) dst;
        (void) nrows;
    }
}

__global__ void gr_repack_up_v6_kernel(
    const uint16_t* __restrict__ w_up,
    uint16_t* __restrict__ dst) {
    if constexpr (kHcV6ShapeOk) {
        const int blk = (int) blockIdx.x;   // 0..255
        const int tid = (int) threadIdx.x;  // 0..127
        const int grp = tid >> 3;           // 0..15 (2 streams x 8 cols)
        const int j = tid & 7;              // 0..7
        const int d0 = blk * 8;
        uint4* out = reinterpret_cast<uint4*>(dst) + ((size_t) blk * 1024 + (size_t) tid);
        static constexpr int kQOrder[4] = {0, 2, 1, 3};
        for (int p = 0; p < 2; ++p) {
            const int sc = p * 2 + (grp >> 3);
            const int dd = grp & 7;
            const int row_orig = sc * N + (d0 + dd);
            const uint4* src = reinterpret_cast<const uint4*>(w_up + (size_t) row_orig * LR);
            for (int ci = 0; ci < 4; ++ci) {
                const int q = kQOrder[ci];
                out[(size_t) (p * 4 + ci) * 128] = src[q * 8 + j];
            }
        }
    } else {
        (void) w_up;
        (void) dst;
    }
}

struct V6DownRepackKey {
    int dev;
    const uint16_t* w_down;
    const uint16_t* w_inject;
    bool wave64;
    bool operator<(const V6DownRepackKey& o) const {
        if (dev != o.dev) return dev < o.dev;
        if (w_down != o.w_down) return w_down < o.w_down;
        if (w_inject != o.w_inject) return w_inject < o.w_inject;
        return wave64 < o.wave64;
    }
};

struct V6UpRepackKey {
    int dev;
    const uint16_t* w_up;
    bool operator<(const V6UpRepackKey& o) const {
        if (dev != o.dev) return dev < o.dev;
        return w_up < o.w_up;
    }
};

std::mutex g_v6_repack_mu;
std::map<V6DownRepackKey, uint16_t*> g_v6_down_repack;
std::map<V6UpRepackKey, uint16_t*> g_v6_up_repack;

struct V6DevRestore {
    int prev_dev = -1;
    explicit V6DevRestore(int target_dev) {
        int cur = -1;
        if (cudaGetDevice(&cur) == cudaSuccess) {
            if (cur != target_dev) {
                if (cudaSetDevice(target_dev) == cudaSuccess) {
                    prev_dev = cur;
                } else {
                    (void) cudaGetLastError();
                }
            }
        } else {
            (void) cudaGetLastError();
            if (cudaSetDevice(target_dev) == cudaSuccess) prev_dev = -1;
            else (void) cudaGetLastError();
        }
    }
    ~V6DevRestore() {
        if (prev_dev >= 0) {
            if (cudaSetDevice(prev_dev) != cudaSuccess) (void) cudaGetLastError();
        }
    }
};

template <typename Fn>
bool v6_alloc_repack_impl(int dev, cudaStream_t st, bool on_worker_thread, size_t bytes, uint16_t** out_ptr, Fn&& fn) {
    V6DevRestore guard(dev);
    uint16_t* dev_buf = nullptr;
    if (cudaMalloc((void**) &dev_buf, bytes) != cudaSuccess || dev_buf == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    cudaStream_t r_st = st;
    bool own_st = false;
    if (on_worker_thread || st == nullptr) {
        if (cudaStreamCreateWithFlags(&r_st, cudaStreamNonBlocking) != cudaSuccess || r_st == nullptr) {
            (void) cudaGetLastError();
            (void) cudaFree(dev_buf);
            (void) cudaGetLastError();
            return false;
        }
        own_st = true;
    }
    fn(dev_buf, r_st);
    const cudaError_t le = cudaGetLastError();
    if (le != cudaSuccess) {
        if (own_st) (void) cudaStreamDestroy(r_st);
        (void) cudaFree(dev_buf);
        (void) cudaGetLastError();
        return false;
    }
    if (cudaStreamSynchronize(r_st) != cudaSuccess) {
        (void) cudaGetLastError();
        if (own_st) (void) cudaStreamDestroy(r_st);
        (void) cudaFree(dev_buf);
        (void) cudaGetLastError();
        return false;
    }
    if (own_st) (void) cudaStreamDestroy(r_st);
    *out_ptr = dev_buf;
    return true;
}

template <typename Fn>
bool v6_run_capture_safe_repack(int dev, cudaStream_t st, size_t bytes, uint16_t** out_ptr, Fn&& fn) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    bool in_cap = false;
    if (cudaStreamIsCapturing(st, &cap) == cudaSuccess) {
        in_cap = (cap != cudaStreamCaptureStatusNone);
    } else {
        (void) cudaGetLastError();
    }
    if (!in_cap) {
        return v6_alloc_repack_impl(dev, st, false, bytes, out_ptr, fn);
    }
    bool ok = false;
    uint16_t* tmp_ptr = nullptr;
    std::thread th([&]() {
        ok = v6_alloc_repack_impl(dev, nullptr, true, bytes, &tmp_ptr, fn);
    });
    th.join();
    if (ok && tmp_ptr != nullptr) {
        *out_ptr = tmp_ptr;
        return true;
    }
    return false;
}

unsigned int* v6_ensure_q8_cnt(int dev, cudaStream_t st) {
    if (!kHcV6ShapeOk || dev < 0 || dev >= 64) return nullptr;
    unsigned int* cached = g_v6_q8_cnt[dev].load(std::memory_order_acquire);
    if (cached != nullptr) return cached;
    std::lock_guard<std::mutex> lk(g_v6_repack_mu);
    cached = g_v6_q8_cnt[dev].load(std::memory_order_acquire);
    if (cached != nullptr) return cached;
    const size_t cnt_bytes = (size_t) (N / 32) * sizeof(unsigned int);
    uint16_t* raw_buf = nullptr;
    const bool ok = v6_run_capture_safe_repack(dev, st, cnt_bytes, &raw_buf, [&](uint16_t* p, cudaStream_t rs) {
        (void) cudaMemsetAsync(p, 0, cnt_bytes, rs);
    });
    if (!ok || raw_buf == nullptr) return nullptr;
    unsigned int* ptr = reinterpret_cast<unsigned int*>(raw_buf);
    g_v6_q8_cnt[dev].store(ptr, std::memory_order_release);
    return ptr;
}

const uint16_t* v6_ensure_down_repack(
    int dev, const uint16_t* w_down, const uint16_t* w_inject, bool wave64, cudaStream_t st) {
    if (!kHcV6ShapeOk || dev < 0 || dev >= 64 || w_down == nullptr) return nullptr;
    const V6DownRepackKey key{dev, w_down, w_inject, wave64};
    std::lock_guard<std::mutex> lk(g_v6_repack_mu);
    auto it = g_v6_down_repack.find(key);
    if (it != g_v6_down_repack.end()) return it->second;
    const int nrows = (w_inject != nullptr) ? (LR + HC) : LR;
    const size_t bytes = (size_t) nrows * D * sizeof(uint16_t);
    uint16_t* dst = nullptr;
    const bool ok = v6_run_capture_safe_repack(dev, st, bytes, &dst, [&](uint16_t* p, cudaStream_t rs) {
        if (wave64) {
            gr_repack_down_v6_kernel<true><<<nrows / 2, 64, 0, rs>>>(w_down, w_inject, p, nrows);
        } else {
            gr_repack_down_v6_kernel<false><<<nrows, 32, 0, rs>>>(w_down, w_inject, p, nrows);
        }
    });
    if (!ok || dst == nullptr) return nullptr;
    g_v6_down_repack.emplace(key, dst);
    return dst;
}

const uint16_t* v6_ensure_up_repack(int dev, const uint16_t* w_up, cudaStream_t st) {
    if (!kHcV6ShapeOk || dev < 0 || dev >= 64 || w_up == nullptr) return nullptr;
    const V6UpRepackKey key{dev, w_up};
    std::lock_guard<std::mutex> lk(g_v6_repack_mu);
    auto it = g_v6_up_repack.find(key);
    if (it != g_v6_up_repack.end()) return it->second;
    const size_t bytes = (size_t) HC * N * LR * sizeof(uint16_t);
    uint16_t* dst = nullptr;
    const bool ok = v6_run_capture_safe_repack(dev, st, bytes, &dst, [&](uint16_t* p, cudaStream_t rs) {
        gr_repack_up_v6_kernel<<<256, 128, 0, rs>>>(w_up, p);
    });
    if (!ok || dst == nullptr) return nullptr;
    g_v6_up_repack.emplace(key, dst);
    return dst;
}

void v6_erase_repack(int dev, const uint16_t* w_down, const uint16_t* w_inject, const uint16_t* w_up) {
    V6DevRestore guard(dev);
    std::lock_guard<std::mutex> lk(g_v6_repack_mu);
    if (w_down != nullptr) {
        for (int wi = 0; wi < 2; ++wi) {
            const uint16_t* inj = (wi == 0) ? nullptr : w_inject;
            if (wi == 1 && w_inject == nullptr) continue;
            for (int w64 = 0; w64 < 2; ++w64) {
                const V6DownRepackKey key{dev, w_down, inj, w64 != 0};
                auto it = g_v6_down_repack.find(key);
                if (it != g_v6_down_repack.end()) {
                    if (it->second != nullptr) {
                        (void) cudaFree(it->second);
                        (void) cudaGetLastError();
                    }
                    g_v6_down_repack.erase(it);
                }
            }
        }
    }
    if (w_up != nullptr) {
        const V6UpRepackKey ukey{dev, w_up};
        auto it = g_v6_up_repack.find(ukey);
        if (it != g_v6_up_repack.end()) {
            if (it->second != nullptr) {
                (void) cudaFree(it->second);
                (void) cudaGetLastError();
            }
            g_v6_up_repack.erase(it);
        }
    }
}

template <int T, bool WAVE64>
#if defined(__gfx906__) || defined(__GFX9__)
__global__ void __launch_bounds__(192, 2)
gr_down_v6_kernel(GrContig c, const uint16_t* __restrict__ w_repack) {
#else
__global__ void __launch_bounds__(192, 4)
gr_down_v6_kernel(GrContig c, const uint16_t* __restrict__ w_repack) {
#endif
    static_assert(!kHcV6ShapeOk || (T >= 1 && T <= kFusedGrMaxT), "v6 down supports T = 1..8");
    if constexpr (kHcV6ShapeOk) {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx906__) || defined(__GFX9__)
        if constexpr (!WAVE64) {
            (void) c;
            (void) w_repack;
            return;
        }
#else
        if constexpr (WAVE64) {
            (void) c;
            (void) w_repack;
            return;
        }
#endif
#endif
        constexpr int K_TILE = (T <= 4) ? 1024 : 512;
        constexpr int H4 = K_TILE / 4;
        constexpr int HALF = H4 / 2;
        constexpr int H_TILES = D / K_TILE;
        constexpr int BQ = K_TILE / (32 * 8);
        constexpr int P = s26ts::pow2_ceil(T);
        constexpr int TOTAL = T * H4;
        constexpr int NX = (TOTAL + 191) / 192;
        constexpr int NX_TAIL = (NX > 4) ? (NX - 4) : 0;
        constexpr int NX_MAIN = NX - NX_TAIL;
        constexpr int W_STRIDE = WAVE64 ? 64 : 32;
        static_assert(!kHcV6ShapeOk || (BQ == 4 || BQ == 2), "BQ must be 4 or 2");
        static_assert(!kHcV6ShapeOk || (NX_MAIN >= 1 && NX_MAIN <= 4), "NX_MAIN bounded for vmcnt overlap");

        __shared__ __align__(16) float4 down_lds[2][T][H4];
        const int b = (int) blockIdx.x;
        const int tid = (int) threadIdx.x;

        if (b == 0 && tid < (N / 32) && c.q8_cnt != nullptr) {
            c.q8_cnt[tid] = 0u;
        }

        const int nrows_total = (c.w_inject != nullptr) ? (LR + HC) : LR;
        const int wave = WAVE64 ? (tid >> 6) : (tid >> 5);
        const int lane64 = WAVE64 ? (tid & 63) : (tid & 31);
        const int lane32 = tid & 31;
        const int hw = WAVE64 ? (lane64 >> 5) : 0;
        const int unit = wave * 60 + b;
        const int row = WAVE64 ? (unit * 2 + hw) : unit;
        const bool active_wave = WAVE64 ? (unit < (nrows_total / 2)) : (unit < nrows_total);

        const uint4* wbase = reinterpret_cast<const uint4*>(w_repack) +
            (active_wave ? ((size_t) unit * 32 * W_STRIDE + (size_t) lane64) : 0u);
        const float4* __restrict__ src4 = reinterpret_cast<const float4*>(c.xn);

        auto load_slot = [&](int m, int tile_h) -> float4 {
            const int i = tid + m * 192;
            const int iv = (i < TOTAL) ? i : 0;
            const int k = iv / H4;
            const int s4 = iv - k * H4;
            return __ldg(src4 + (size_t) k * (D / 4) + (size_t) tile_h * H4 + s4);
        };
        auto store_slot = [&](int dst_buf, int m, const float4& val) {
            const int i = tid + m * 192;
            if (i < TOTAL) {
                const int k = i / H4;
                const int s4 = i - k * H4;
                down_lds[dst_buf][k][v6_lds_idx<H4>(s4)] = val;
            }
        };

        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;

        auto eval_q = [&](int cur_buf, const Bf16x8& wq, int q_in_tile) {
            const int j = lane32 + 32 * q_in_tile;
            const int idx0 = j;
            const int idx1 = HALF + (j ^ ((HALF == 128) ? 8 : 4));
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4* lk = down_lds[cur_buf][k];
                acc[k] += dot8u(wq, lk[idx0], lk[idx1]);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(acc[k]));
#endif
            }
        };

        auto eval_q_range = [&](int cur_buf, const uint4& wc, int q_in_tile, int k_beg, int k_end) {
            const Bf16x8 wq = unpack8(wc);
            const int j = lane32 + 32 * q_in_tile;
            const int idx0 = j;
            const int idx1 = HALF + (j ^ ((HALF == 128) ? 8 : 4));
#pragma unroll
            for (int k = 0; k < T; ++k) {
                if (k >= k_beg && k < k_end) {
                    const float4* lk = down_lds[cur_buf][k];
                    acc[k] += dot8u(wq, lk[idx0], lk[idx1]);
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(acc[k]));
#endif
                }
            }
        };

        // Prologue: stage tile 0 into lds[0] and prefetch tile 0 weights into cur regs.
        uint4 w0{}, w1{}, wa2{}, wa3{}, wb2{}, wb3{};
        (void) w1;
        (void) wa3;
        (void) wb3;
        (void) eval_q_range;
        for (int i = tid; i < TOTAL; i += 192) {
            const int k = i / H4;
            const int s4 = i - k * H4;
            down_lds[0][k][v6_lds_idx<H4>(s4)] = __ldg(src4 + (size_t) k * (D / 4) + s4);
        }
        if (active_wave) {
            w0 = v6_slc_u4(wbase + 0 * W_STRIDE);
            if constexpr (BQ == 4) {
                w1 = v6_slc_u4(wbase + 1 * W_STRIDE);
                wa2 = v6_slc_u4(wbase + 2 * W_STRIDE);
                wa3 = v6_slc_u4(wbase + 3 * W_STRIDE);
            } else {
                wa2 = v6_slc_u4(wbase + 1 * W_STRIDE);
            }
        }
        __syncthreads();
        if (active_wave) v6_wait_vmcnt0();

        auto run_tile_bq4 = [&](int cur_buf, int h_nxt, uint4& cur2, uint4& cur3, uint4& nxt2, uint4& nxt3) {
            const int nxt_buf = cur_buf ^ 1;
            float4 xt0{}, xt1{};
            (void) xt0;
            (void) xt1;
            if constexpr (NX_TAIL >= 1) xt0 = load_slot(4, h_nxt);
            if constexpr (NX_TAIL >= 2) xt1 = load_slot(5, h_nxt);
            if (active_wave) {
                const Bf16x8 wu0 = unpack8(w0);
                eval_q(cur_buf, wu0, 0);
            }
            if constexpr (NX_TAIL > 0) {
                v6_wait_vmcnt0();
                store_slot(nxt_buf, 4, xt0);
                if constexpr (NX_TAIL >= 2) store_slot(nxt_buf, 5, xt1);
            }
            if (active_wave) {
                const Bf16x8 wu1 = unpack8(w1);
                eval_q(cur_buf, wu1, 1);
            }
            float4 xm0{}, xm1{}, xm2{}, xm3{};
            (void) xm0;
            (void) xm1;
            (void) xm2;
            (void) xm3;
            if constexpr (NX_MAIN >= 1) xm0 = load_slot(0, h_nxt);
            if constexpr (NX_MAIN >= 2) xm1 = load_slot(1, h_nxt);
            if constexpr (NX_MAIN >= 3) xm2 = load_slot(2, h_nxt);
            if constexpr (NX_MAIN >= 4) xm3 = load_slot(3, h_nxt);
            v6_sched_barrier();
            if (active_wave) {
                w0 = v6_slc_u4(wbase + (size_t) (h_nxt * 4 + 0) * W_STRIDE);
                w1 = v6_slc_u4(wbase + (size_t) (h_nxt * 4 + 1) * W_STRIDE);
                nxt2 = v6_slc_u4(wbase + (size_t) (h_nxt * 4 + 2) * W_STRIDE);
                nxt3 = v6_slc_u4(wbase + (size_t) (h_nxt * 4 + 3) * W_STRIDE);
                v6_sched_barrier();
                const Bf16x8 wu2 = unpack8(cur2);
                eval_q(cur_buf, wu2, 2);
                v6_wait_vmcnt4();
                if constexpr (NX_MAIN >= 1) store_slot(nxt_buf, 0, xm0);
                if constexpr (NX_MAIN >= 2) store_slot(nxt_buf, 1, xm1);
                if constexpr (NX_MAIN >= 3) store_slot(nxt_buf, 2, xm2);
                if constexpr (NX_MAIN >= 4) store_slot(nxt_buf, 3, xm3);
                const Bf16x8 wu3 = unpack8(cur3);
                eval_q(cur_buf, wu3, 3);
            } else {
                v6_wait_vmcnt0();
                if constexpr (NX_MAIN >= 1) store_slot(nxt_buf, 0, xm0);
                if constexpr (NX_MAIN >= 2) store_slot(nxt_buf, 1, xm1);
                if constexpr (NX_MAIN >= 3) store_slot(nxt_buf, 2, xm2);
                if constexpr (NX_MAIN >= 4) store_slot(nxt_buf, 3, xm3);
            }
            __syncthreads();
            if (active_wave) v6_wait_vmcnt0();
        };

        auto run_tile_bq2 = [&](int cur_buf, int h_nxt, uint4& cur1, uint4& nxt1) {
            const int nxt_buf = cur_buf ^ 1;
            float4 xt0{}, xt1{};
            (void) xt0;
            (void) xt1;
            if constexpr (NX_TAIL >= 1) xt0 = load_slot(4, h_nxt);
            if constexpr (NX_TAIL >= 2) xt1 = load_slot(5, h_nxt);
            if (active_wave) {
                const Bf16x8 wu0 = unpack8(w0);
                eval_q(cur_buf, wu0, 0);
            }
            if constexpr (NX_TAIL > 0) {
                v6_wait_vmcnt0();
                store_slot(nxt_buf, 4, xt0);
                if constexpr (NX_TAIL >= 2) store_slot(nxt_buf, 5, xt1);
            }
            float4 xm0{}, xm1{}, xm2{}, xm3{};
            (void) xm0;
            (void) xm1;
            (void) xm2;
            (void) xm3;
            if constexpr (NX_MAIN >= 1) xm0 = load_slot(0, h_nxt);
            if constexpr (NX_MAIN >= 2) xm1 = load_slot(1, h_nxt);
            if constexpr (NX_MAIN >= 3) xm2 = load_slot(2, h_nxt);
            if constexpr (NX_MAIN >= 4) xm3 = load_slot(3, h_nxt);
            v6_sched_barrier();
            if (active_wave) {
                w0 = v6_slc_u4(wbase + (size_t) (h_nxt * 2 + 0) * W_STRIDE);
                nxt1 = v6_slc_u4(wbase + (size_t) (h_nxt * 2 + 1) * W_STRIDE);
                v6_sched_barrier();
                eval_q_range(cur_buf, cur1, 1, 0, T / 2);
                v6_wait_vmcnt2();
                if constexpr (NX_MAIN >= 1) store_slot(nxt_buf, 0, xm0);
                if constexpr (NX_MAIN >= 2) store_slot(nxt_buf, 1, xm1);
                if constexpr (NX_MAIN >= 3) store_slot(nxt_buf, 2, xm2);
                if constexpr (NX_MAIN >= 4) store_slot(nxt_buf, 3, xm3);
                eval_q_range(cur_buf, cur1, 1, T / 2, T);
            } else {
                v6_wait_vmcnt0();
                if constexpr (NX_MAIN >= 1) store_slot(nxt_buf, 0, xm0);
                if constexpr (NX_MAIN >= 2) store_slot(nxt_buf, 1, xm1);
                if constexpr (NX_MAIN >= 3) store_slot(nxt_buf, 2, xm2);
                if constexpr (NX_MAIN >= 4) store_slot(nxt_buf, 3, xm3);
            }
            __syncthreads();
            if (active_wave) v6_wait_vmcnt0();
        };
        (void) run_tile_bq4;
        (void) run_tile_bq2;

#pragma unroll 1
        for (int h = 0; h < H_TILES - 2; h += 2) {
            if constexpr (BQ == 4) {
                run_tile_bq4(0, h + 1, wa2, wa3, wb2, wb3);
                run_tile_bq4(1, h + 2, wb2, wb3, wa2, wa3);
            } else {
                run_tile_bq2(0, h + 1, wa2, wb2);
                run_tile_bq2(1, h + 2, wb2, wa2);
            }
        }
        // Peeled H_TILES - 2 (cur_buf=0 -> nxt_buf=1) & final epilogue tile H_TILES - 1 (cur_buf=1).
        if constexpr (BQ == 4) {
            run_tile_bq4(0, H_TILES - 1, wa2, wa3, wb2, wb3);
            if (active_wave) {
                eval_q(1, unpack8(w0), 0);
                eval_q(1, unpack8(w1), 1);
                eval_q(1, unpack8(wb2), 2);
                eval_q(1, unpack8(wb3), 3);
            }
        } else {
            run_tile_bq2(0, H_TILES - 1, wa2, wb2);
            if (active_wave) {
                eval_q(1, unpack8(w0), 0);
                eval_q(1, unpack8(wb2), 1);
            }
        }

        if (active_wave) {
            const float sum_k = s26ts::tsum<P>(acc, lane32);
            const int my_k = s26ts::tsum_token<P>(lane32);
            if ((lane32 & ((32 / P) - 1)) == 0 && my_k < T) {
                if (row < LR) {
                    const float x = sum_k / (float) HC;
                    c.lo[(size_t) my_k * LR + row] = x / (1.0f + __expf(-x));
                } else {
                    c.inject_out[(size_t) my_k * HC + (row - LR)] = sum_k;
                }
            }
        }
    } else {
        (void) c;
        (void) w_repack;
    }
}

template <int T, bool WAVE64>
#if defined(__gfx906__) || defined(__GFX9__)
__global__ void __launch_bounds__(192, 1)
gr_norm_down_v6_kernel(GrContig c, const uint16_t* __restrict__ w_repack) {
#else
__global__ void __launch_bounds__(192, 4)
gr_norm_down_v6_kernel(GrContig c, const uint16_t* __restrict__ w_repack) {
#endif
    static_assert(!kHcV6ShapeOk || (T >= 1 && T <= kFusedGrMaxT), "v6 norm+down supports T = 1..8");
    if constexpr (kHcV6ShapeOk) {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx906__) || defined(__GFX9__)
        if constexpr (!WAVE64) {
            (void) c;
            (void) w_repack;
            return;
        }
#else
        if constexpr (WAVE64) {
            (void) c;
            (void) w_repack;
            return;
        }
#endif
#endif
        constexpr int K_TILE = (T <= 4) ? 1024 : 512;
        constexpr int H4 = K_TILE / 4;
        constexpr int HALF = H4 / 2;
        constexpr int H_TILES = D / K_TILE;
        constexpr int BQ = K_TILE / (32 * 8);
        constexpr int P = s26ts::pow2_ceil(T);
        constexpr int TOTAL = T * H4;
        constexpr int NX = (TOTAL + 191) / 192;
        constexpr int W_STRIDE = WAVE64 ? 64 : 32;
        // Pick an unconditional all-192 slot as m_main (last full slot < NX) to overlap w_nxt.
        constexpr int M_MAIN = (T == 1) ? 0 : (T == 2) ? 0 : (T == 3) ? 3 : (T == 4) ? 4
                             : (T == 5) ? 2 : (T == 6) ? 3 : (T == 7) ? 3 : 4;
        static_assert(!kHcV6ShapeOk || ((M_MAIN + 1) * 192 <= TOTAL), "M_MAIN must be valid for all 192 threads");

        __shared__ __align__(16) float4 down_lds[2][T][H4];
        const int b = (int) blockIdx.x;
        const int tid = (int) threadIdx.x;

        if (b == 0 && tid < (N / 32) && c.q8_cnt != nullptr) {
            c.q8_cnt[tid] = 0u;
        }

        // Phase 1: First 128 threads reproduce the exact 256-thread gr_norm_split_fast_contig tree.
        // Zero R_out writes here (R stays read-only across all 60 blocks); gr_up_v6_kernel updates R_out.
        float* s_part = reinterpret_cast<float*>(&down_lds[0][0][0]);
        float& s_rs_cur = s_part[8];
        V6RsTable<T> rs_tbl{};

#pragma unroll
        for (int tok = 0; tok < T; ++tok) {
            const float* R_tok = c.R + (size_t) tok * D;
            const float* bo_tok = c.apply ? (c.bo_prev + (size_t) tok * N) : nullptr;
            float* xn_tok = (b == tok) ? (c.xn + (size_t) tok * D) : nullptr;
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) {
                float4 r0_lo{}, r1_lo{}, r0_hi{}, r1_hi{};
                if (tid < 128) {
                    const float gw = c.apply
                        ? (2.0f * sigmoidf_(c.inj_prev[(size_t) tok * HC + sc] / (float) HC))
                        : 0.0f;
                    const int w_lo = tid >> 5;
                    const int lane = tid & 31;
                    const int i0_lo = sc * N + tid * 4;
                    const int i1_lo = i0_lo + 1024;
                    const int i0_hi = sc * N + (tid + 128) * 4;
                    const int i1_hi = i0_hi + 1024;

                    r0_lo = *reinterpret_cast<const float4*>(R_tok + i0_lo);
                    r1_lo = *reinterpret_cast<const float4*>(R_tok + i1_lo);
                    const float4 g0_lo = *reinterpret_cast<const float4*>(c.w_norm + i0_lo);
                    const float4 g1_lo = *reinterpret_cast<const float4*>(c.w_norm + i1_lo);

                    r0_hi = *reinterpret_cast<const float4*>(R_tok + i0_hi);
                    r1_hi = *reinterpret_cast<const float4*>(R_tok + i1_hi);
                    const float4 g0_hi = *reinterpret_cast<const float4*>(c.w_norm + i0_hi);
                    const float4 g1_hi = *reinterpret_cast<const float4*>(c.w_norm + i1_hi);

                    if (c.apply) {
                        const float4 b0_lo = *reinterpret_cast<const float4*>(bo_tok + tid * 4);
                        const float4 b1_lo = *reinterpret_cast<const float4*>(bo_tok + tid * 4 + 1024);
                        const float4 b0_hi = *reinterpret_cast<const float4*>(bo_tok + (tid + 128) * 4);
                        const float4 b1_hi = *reinterpret_cast<const float4*>(bo_tok + (tid + 128) * 4 + 1024);
                        r0_lo.x = fmaf(b0_lo.x, gw, r0_lo.x); r0_lo.y = fmaf(b0_lo.y, gw, r0_lo.y);
                        r0_lo.z = fmaf(b0_lo.z, gw, r0_lo.z); r0_lo.w = fmaf(b0_lo.w, gw, r0_lo.w);
                        r1_lo.x = fmaf(b1_lo.x, gw, r1_lo.x); r1_lo.y = fmaf(b1_lo.y, gw, r1_lo.y);
                        r1_lo.z = fmaf(b1_lo.z, gw, r1_lo.z); r1_lo.w = fmaf(b1_lo.w, gw, r1_lo.w);
                        r0_hi.x = fmaf(b0_hi.x, gw, r0_hi.x); r0_hi.y = fmaf(b0_hi.y, gw, r0_hi.y);
                        r0_hi.z = fmaf(b0_hi.z, gw, r0_hi.z); r0_hi.w = fmaf(b0_hi.w, gw, r0_hi.w);
                        r1_hi.x = fmaf(b1_hi.x, gw, r1_hi.x); r1_hi.y = fmaf(b1_hi.y, gw, r1_hi.y);
                        r1_hi.z = fmaf(b1_hi.z, gw, r1_hi.z); r1_hi.w = fmaf(b1_hi.w, gw, r1_hi.w);
                    }

                    const float sq0_lo = r0_lo.x * r0_lo.x + r0_lo.y * r0_lo.y + r0_lo.z * r0_lo.z + r0_lo.w * r0_lo.w;
                    const float sq1_lo = r1_lo.x * r1_lo.x + r1_lo.y * r1_lo.y + r1_lo.z * r1_lo.z + r1_lo.w * r1_lo.w;
                    float ss_lo = 0.0f;
                    ss_lo += sq0_lo;
                    ss_lo += sq1_lo;

                    const float sq0_hi = r0_hi.x * r0_hi.x + r0_hi.y * r0_hi.y + r0_hi.z * r0_hi.z + r0_hi.w * r0_hi.w;
                    const float sq1_hi = r1_hi.x * r1_hi.x + r1_hi.y * r1_hi.y + r1_hi.z * r1_hi.z + r1_hi.w * r1_hi.w;
                    float ss_hi = 0.0f;
                    ss_hi += sq0_hi;
                    ss_hi += sq1_hi;

                    r0_lo = make_float4(r0_lo.x * g0_lo.x, r0_lo.y * g0_lo.y, r0_lo.z * g0_lo.z, r0_lo.w * g0_lo.w);
                    r1_lo = make_float4(r1_lo.x * g1_lo.x, r1_lo.y * g1_lo.y, r1_lo.z * g1_lo.z, r1_lo.w * g1_lo.w);
                    r0_hi = make_float4(r0_hi.x * g0_hi.x, r0_hi.y * g0_hi.y, r0_hi.z * g0_hi.z, r0_hi.w * g0_hi.w);
                    r1_hi = make_float4(r1_hi.x * g1_hi.x, r1_hi.y * g1_hi.y, r1_hi.z * g1_hi.z, r1_hi.w * g1_hi.w);

                    const float v_lo = warp_sum(ss_lo);
                    const float v_hi = warp_sum(ss_hi);
                    if (lane == 0) {
                        s_part[w_lo] = v_lo;
                        s_part[w_lo + 4] = v_hi;
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    float s = 0.0f;
                    for (int w = 0; w < 8; ++w) s += s_part[w];
                    const float rs = rsqrtf(s / (float) N + c.eps);
                    s_rs_cur = rs;
                    if (b == tok) c.rs[(size_t) tok * HC + sc] = rs;
                }
                __syncthreads();
                const float rs = v6_uniform_f32(s_rs_cur);
                rs_tbl.set(tok, sc, rs);
                if (b == tok && tid < 128) {
                    const int i0_lo = sc * N + tid * 4;
                    const int i1_lo = i0_lo + 1024;
                    const int i0_hi = sc * N + (tid + 128) * 4;
                    const int i1_hi = i0_hi + 1024;
                    *reinterpret_cast<float4*>(xn_tok + i0_lo) =
                        make_float4(r0_lo.x * rs, r0_lo.y * rs, r0_lo.z * rs, r0_lo.w * rs);
                    *reinterpret_cast<float4*>(xn_tok + i1_lo) =
                        make_float4(r1_lo.x * rs, r1_lo.y * rs, r1_lo.z * rs, r1_lo.w * rs);
                    *reinterpret_cast<float4*>(xn_tok + i0_hi) =
                        make_float4(r0_hi.x * rs, r0_hi.y * rs, r0_hi.z * rs, r0_hi.w * rs);
                    *reinterpret_cast<float4*>(xn_tok + i1_hi) =
                        make_float4(r1_hi.x * rs, r1_hi.y * rs, r1_hi.z * rs, r1_hi.w * rs);
                }
                __syncthreads();
            }
        }

        // Phase 2: Streaming down GEMV using on-the-fly normalized tiles in down_lds.
        const int nrows_total = (c.w_inject != nullptr) ? (LR + HC) : LR;
        const int wave = WAVE64 ? (tid >> 6) : (tid >> 5);
        const int lane64 = WAVE64 ? (tid & 63) : (tid & 31);
        const int lane32 = tid & 31;
        const int hw = WAVE64 ? (lane64 >> 5) : 0;
        const int unit = wave * 60 + b;
        const int row = WAVE64 ? (unit * 2 + hw) : unit;
        const bool active_wave = WAVE64 ? (unit < (nrows_total / 2)) : (unit < nrows_total);

        const uint4* wbase = reinterpret_cast<const uint4*>(w_repack) +
            (active_wave ? ((size_t) unit * 32 * W_STRIDE + (size_t) lane64) : 0u);
        const float4* __restrict__ R4 = reinterpret_cast<const float4*>(c.R);
        const float4* __restrict__ W4 = reinterpret_cast<const float4*>(c.w_norm);
        const float4* __restrict__ B4 = c.apply ? reinterpret_cast<const float4*>(c.bo_prev) : nullptr;

        struct NormLoads {
            float4 r, g, b;
            float inj;
        };
        auto issue_norm_slot = [&](int m, int tile_h) -> NormLoads {
            NormLoads nl{};
            const int i = tid + m * 192;
            const int iv = (i < TOTAL) ? i : 0;
            const int k = iv / H4;
            const int s4 = iv - k * H4;
            const int sc = (K_TILE == 1024) ? (tile_h >> 1) : (tile_h >> 2);
            const int in_stream4 = (K_TILE == 1024) ? ((tile_h & 1) * 256 + s4) : ((tile_h & 3) * 128 + s4);
            nl.r = __ldg(R4 + (size_t) k * (D / 4) + (size_t) sc * (N / 4) + in_stream4);
            nl.g = __ldg(W4 + (size_t) sc * (N / 4) + in_stream4);
            if (c.apply) {
                nl.b = __ldg(B4 + (size_t) k * (N / 4) + in_stream4);
                nl.inj = __ldg(c.inj_prev + (size_t) k * HC + sc);
            }
            return nl;
        };
        auto commit_norm_slot = [&](int dst_buf, int m, int tile_h, const NormLoads& nl) {
            const int i = tid + m * 192;
            if (i < TOTAL) {
                const int k = i / H4;
                const int s4 = i - k * H4;
                const int sc = (K_TILE == 1024) ? (tile_h >> 1) : (tile_h >> 2);
                float4 r = nl.r;
                if (c.apply) {
                    const float gw = 2.0f * sigmoidf_(nl.inj / (float) HC);
                    r.x = fmaf(nl.b.x, gw, r.x);
                    r.y = fmaf(nl.b.y, gw, r.y);
                    r.z = fmaf(nl.b.z, gw, r.z);
                    r.w = fmaf(nl.b.w, gw, r.w);
                }
                const float rs = rs_tbl.get(k, sc);
                const float4 rg = make_float4(r.x * nl.g.x, r.y * nl.g.y, r.z * nl.g.z, r.w * nl.g.w);
                down_lds[dst_buf][k][v6_lds_idx<H4>(s4)] =
                    make_float4(rg.x * rs, rg.y * rs, rg.z * rs, rg.w * rs);
            }
        };

        // Prologue: stage tile 0 into down_lds[0] and prefetch tile 0 weights.
        uint4 w0{}, w1{}, wa2{}, wa3{}, wb2{}, wb3{};
        (void) w1;
        (void) wa3;
        (void) wb3;
        for (int i = tid; i < TOTAL; i += 192) {
            const int k = i / H4;
            const int s4 = i - k * H4;
            float4 r = __ldg(R4 + (size_t) k * (D / 4) + s4);
            const float4 g = __ldg(W4 + s4);
            if (c.apply) {
                const float4 bo = __ldg(B4 + (size_t) k * (N / 4) + s4);
                const float gw = 2.0f * sigmoidf_(__ldg(c.inj_prev + (size_t) k * HC) / (float) HC);
                r.x = fmaf(bo.x, gw, r.x);
                r.y = fmaf(bo.y, gw, r.y);
                r.z = fmaf(bo.z, gw, r.z);
                r.w = fmaf(bo.w, gw, r.w);
            }
            const float rs = rs_tbl.get(k, 0);
            const float4 rg = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
            down_lds[0][k][v6_lds_idx<H4>(s4)] =
                make_float4(rg.x * rs, rg.y * rs, rg.z * rs, rg.w * rs);
        }
        if (active_wave) {
            w0 = v6_slc_u4(wbase + 0 * W_STRIDE);
            if constexpr (BQ == 4) {
                w1 = v6_slc_u4(wbase + 1 * W_STRIDE);
                wa2 = v6_slc_u4(wbase + 2 * W_STRIDE);
                wa3 = v6_slc_u4(wbase + 3 * W_STRIDE);
            } else {
                wa2 = v6_slc_u4(wbase + 1 * W_STRIDE);
            }
        }
        __syncthreads();
        if (active_wave) v6_wait_vmcnt0();

        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;

        auto eval_q = [&](int cur_buf, const Bf16x8& wq, int q_in_tile) {
            const int j = lane32 + 32 * q_in_tile;
            const int idx0 = j;
            const int idx1 = HALF + (j ^ ((HALF == 128) ? 8 : 4));
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4* lk = down_lds[cur_buf][k];
                acc[k] += dot8u(wq, lk[idx0], lk[idx1]);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(acc[k]));
#endif
            }
        };

        auto eval_q_range = [&](int cur_buf, const uint4& wc, int q_in_tile, int k_beg, int k_end) {
            const Bf16x8 wq = unpack8(wc);
            const int j = lane32 + 32 * q_in_tile;
            const int idx0 = j;
            const int idx1 = HALF + (j ^ ((HALF == 128) ? 8 : 4));
#pragma unroll
            for (int k = 0; k < T; ++k) {
                if (k >= k_beg && k < k_end) {
                    const float4* lk = down_lds[cur_buf][k];
                    acc[k] += dot8u(wq, lk[idx0], lk[idx1]);
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(acc[k]));
#endif
                }
            }
        };

        auto stage_pair = [&](int dst_buf, int h_nxt, int m0, int m1) {
            NormLoads n0 = issue_norm_slot(m0, h_nxt);
            NormLoads n1{};
            if (m1 >= 0) n1 = issue_norm_slot(m1, h_nxt);
            v6_wait_vmcnt0();
            commit_norm_slot(dst_buf, m0, h_nxt, n0);
            if (m1 >= 0) commit_norm_slot(dst_buf, m1, h_nxt, n1);
        };
        (void) stage_pair;
        (void) eval_q_range;

        auto run_tile_bq4 = [&](int cur_buf, int h_nxt, uint4& cur2, uint4& cur3, uint4& nxt2, uint4& nxt3) {
            const int nxt_buf = cur_buf ^ 1;
            if constexpr (T == 1) {
                if (active_wave) eval_q(cur_buf, unpack8(w0), 0);
                stage_pair(nxt_buf, h_nxt, 1, -1);
                if (active_wave) eval_q(cur_buf, unpack8(w1), 1);
            } else if constexpr (T == 2) {
                if (active_wave) eval_q(cur_buf, unpack8(w0), 0);
                stage_pair(nxt_buf, h_nxt, 1, 2);
                if (active_wave) eval_q(cur_buf, unpack8(w1), 1);
            } else if constexpr (T == 3) {
                NormLoads na = issue_norm_slot(0, h_nxt);
                NormLoads nb = issue_norm_slot(1, h_nxt);
                if (active_wave) eval_q(cur_buf, unpack8(w0), 0);
                v6_wait_vmcnt0();
                commit_norm_slot(nxt_buf, 0, h_nxt, na);
                commit_norm_slot(nxt_buf, 1, h_nxt, nb);
                NormLoads nc = issue_norm_slot(2, h_nxt);
                if (active_wave) eval_q(cur_buf, unpack8(w1), 1);
                v6_wait_vmcnt0();
                commit_norm_slot(nxt_buf, 2, h_nxt, nc);
            } else {
                // T == 4: NX == 6, M_MAIN == 4; stage slots {5}, {0,1}, {2,3} before slot 4 + w_nxt.
                NormLoads n5 = issue_norm_slot(5, h_nxt);
                if (active_wave) eval_q_range(cur_buf, w0, 0, 0, 2);
                v6_wait_vmcnt0();
                commit_norm_slot(nxt_buf, 5, h_nxt, n5);

                NormLoads n0 = issue_norm_slot(0, h_nxt);
                NormLoads n1 = issue_norm_slot(1, h_nxt);
                if (active_wave) eval_q_range(cur_buf, w0, 0, 2, 4);
                v6_wait_vmcnt0();
                commit_norm_slot(nxt_buf, 0, h_nxt, n0);
                commit_norm_slot(nxt_buf, 1, h_nxt, n1);

                NormLoads n2 = issue_norm_slot(2, h_nxt);
                NormLoads n3 = issue_norm_slot(3, h_nxt);
                if (active_wave) eval_q(cur_buf, unpack8(w1), 1);
                v6_wait_vmcnt0();
                commit_norm_slot(nxt_buf, 2, h_nxt, n2);
                commit_norm_slot(nxt_buf, 3, h_nxt, n3);
            }

            const NormLoads nmain = issue_norm_slot(M_MAIN, h_nxt);
            v6_sched_barrier();
            if (active_wave) {
                w0 = v6_slc_u4(wbase + (size_t) (h_nxt * 4 + 0) * W_STRIDE);
                w1 = v6_slc_u4(wbase + (size_t) (h_nxt * 4 + 1) * W_STRIDE);
                nxt2 = v6_slc_u4(wbase + (size_t) (h_nxt * 4 + 2) * W_STRIDE);
                nxt3 = v6_slc_u4(wbase + (size_t) (h_nxt * 4 + 3) * W_STRIDE);
                v6_sched_barrier();
                eval_q(cur_buf, unpack8(cur2), 2);
                v6_wait_vmcnt4();
                commit_norm_slot(nxt_buf, M_MAIN, h_nxt, nmain);
                eval_q(cur_buf, unpack8(cur3), 3);
            } else {
                v6_wait_vmcnt0();
                commit_norm_slot(nxt_buf, M_MAIN, h_nxt, nmain);
            }
            __syncthreads();
            if (active_wave) v6_wait_vmcnt0();
        };

        auto run_tile_bq2 = [&](int cur_buf, int h_nxt, uint4& cur1, uint4& nxt1) {
            const int nxt_buf = cur_buf ^ 1;
            if constexpr (T == 5) {
                NormLoads n3 = issue_norm_slot(3, h_nxt);
                if (active_wave) eval_q_range(cur_buf, w0, 0, 0, 2);
                v6_wait_vmcnt0();
                commit_norm_slot(nxt_buf, 3, h_nxt, n3);

                NormLoads n0 = issue_norm_slot(0, h_nxt);
                NormLoads n1 = issue_norm_slot(1, h_nxt);
                if (active_wave) eval_q_range(cur_buf, w0, 0, 2, 5);
                v6_wait_vmcnt0();
                commit_norm_slot(nxt_buf, 0, h_nxt, n0);
                commit_norm_slot(nxt_buf, 1, h_nxt, n1);
            } else if constexpr (T == 6) {
                NormLoads n0 = issue_norm_slot(0, h_nxt);
                NormLoads n1 = issue_norm_slot(1, h_nxt);
                if (active_wave) eval_q_range(cur_buf, w0, 0, 0, 3);
                v6_wait_vmcnt0();
                commit_norm_slot(nxt_buf, 0, h_nxt, n0);
                commit_norm_slot(nxt_buf, 1, h_nxt, n1);

                NormLoads n2 = issue_norm_slot(2, h_nxt);
                if (active_wave) eval_q_range(cur_buf, w0, 0, 3, 6);
                v6_wait_vmcnt0();
                commit_norm_slot(nxt_buf, 2, h_nxt, n2);
            } else if constexpr (T == 7) {
                NormLoads n4 = issue_norm_slot(4, h_nxt);
                if (active_wave) eval_q_range(cur_buf, w0, 0, 0, 2);
                v6_wait_vmcnt0();
                commit_norm_slot(nxt_buf, 4, h_nxt, n4);

                NormLoads n0 = issue_norm_slot(0, h_nxt);
                NormLoads n1 = issue_norm_slot(1, h_nxt);
                if (active_wave) eval_q_range(cur_buf, w0, 0, 2, 5);
                v6_wait_vmcnt0();
                commit_norm_slot(nxt_buf, 0, h_nxt, n0);
                commit_norm_slot(nxt_buf, 1, h_nxt, n1);

                NormLoads n2 = issue_norm_slot(2, h_nxt);
                if (active_wave) eval_q_range(cur_buf, w0, 0, 5, 7);
                v6_wait_vmcnt0();
                commit_norm_slot(nxt_buf, 2, h_nxt, n2);
            } else {
                // T == 8: NX == 6, M_MAIN == 4; stage {5}, {0,1}, {2,3} during q=0.
                NormLoads n5 = issue_norm_slot(5, h_nxt);
                if (active_wave) eval_q_range(cur_buf, w0, 0, 0, 2);
                v6_wait_vmcnt0();
                commit_norm_slot(nxt_buf, 5, h_nxt, n5);

                NormLoads n0 = issue_norm_slot(0, h_nxt);
                NormLoads n1 = issue_norm_slot(1, h_nxt);
                if (active_wave) eval_q_range(cur_buf, w0, 0, 2, 5);
                v6_wait_vmcnt0();
                commit_norm_slot(nxt_buf, 0, h_nxt, n0);
                commit_norm_slot(nxt_buf, 1, h_nxt, n1);

                NormLoads n2 = issue_norm_slot(2, h_nxt);
                NormLoads n3 = issue_norm_slot(3, h_nxt);
                if (active_wave) eval_q_range(cur_buf, w0, 0, 5, 8);
                v6_wait_vmcnt0();
                commit_norm_slot(nxt_buf, 2, h_nxt, n2);
                commit_norm_slot(nxt_buf, 3, h_nxt, n3);
            }

            const NormLoads nmain = issue_norm_slot(M_MAIN, h_nxt);
            v6_sched_barrier();
            if (active_wave) {
                w0 = v6_slc_u4(wbase + (size_t) (h_nxt * 2 + 0) * W_STRIDE);
                nxt1 = v6_slc_u4(wbase + (size_t) (h_nxt * 2 + 1) * W_STRIDE);
                v6_sched_barrier();
                eval_q_range(cur_buf, cur1, 1, 0, T / 2);
                v6_wait_vmcnt2();
                commit_norm_slot(nxt_buf, M_MAIN, h_nxt, nmain);
                eval_q_range(cur_buf, cur1, 1, T / 2, T);
            } else {
                v6_wait_vmcnt0();
                commit_norm_slot(nxt_buf, M_MAIN, h_nxt, nmain);
            }
            __syncthreads();
            if (active_wave) v6_wait_vmcnt0();
        };
        (void) run_tile_bq4;
        (void) run_tile_bq2;

#pragma unroll 1
        for (int h = 0; h < H_TILES - 2; h += 2) {
            if constexpr (BQ == 4) {
                run_tile_bq4(0, h + 1, wa2, wa3, wb2, wb3);
                run_tile_bq4(1, h + 2, wb2, wb3, wa2, wa3);
            } else {
                run_tile_bq2(0, h + 1, wa2, wb2);
                run_tile_bq2(1, h + 2, wb2, wa2);
            }
        }
        if constexpr (BQ == 4) {
            run_tile_bq4(0, H_TILES - 1, wa2, wa3, wb2, wb3);
            if (active_wave) {
                eval_q(1, unpack8(w0), 0);
                eval_q(1, unpack8(w1), 1);
                eval_q(1, unpack8(wb2), 2);
                eval_q(1, unpack8(wb3), 3);
            }
        } else {
            run_tile_bq2(0, H_TILES - 1, wa2, wb2);
            if (active_wave) {
                eval_q(1, unpack8(w0), 0);
                eval_q(1, unpack8(wb2), 1);
            }
        }

        if (active_wave) {
            const float sum_k = s26ts::tsum<P>(acc, lane32);
            const int my_k = s26ts::tsum_token<P>(lane32);
            if ((lane32 & ((32 / P) - 1)) == 0 && my_k < T) {
                if (row < LR) {
                    const float x = sum_k / (float) HC;
                    c.lo[(size_t) my_k * LR + row] = x / (1.0f + __expf(-x));
                } else {
                    c.inject_out[(size_t) my_k * HC + (row - LR)] = sum_k;
                }
            }
        }
    } else {
        (void) c;
        (void) w_repack;
    }
}

template <int T, bool WRITE_Q8, bool WRITE_ROUT>
#if defined(__gfx906__) || defined(__GFX9__)
__global__ void __launch_bounds__(128, 4)
gr_up_v6_kernel(GrContig c, const uint16_t* __restrict__ w_up_repack) {
#else
__global__ void __launch_bounds__(128, 8)
gr_up_v6_kernel(GrContig c, const uint16_t* __restrict__ w_up_repack) {
#endif
    static_assert(!kHcV6ShapeOk || (T >= 1 && T <= kFusedGrMaxT), "v6 up supports T = 1..8");
    if constexpr (kHcV6ShapeOk) {
        constexpr int LO_F4 = T * (LR / 4);          // 64..512 float4s
        constexpr int N_LO = (LO_F4 + 127) / 128;    // 1..4 float4s per thread
        constexpr int XN_F = T * HC * 8;             // 32..256 floats
        constexpr int N_XN = (XN_F + 127) / 128;     // 1..2 floats per thread

        __shared__ __align__(16) float lo[T][LR];
        __shared__ float s_xn[T][HC][8];

        const int blk = (int) blockIdx.x;   // 0..255
        const int tid = (int) threadIdx.x;  // 0..127
        const int d0 = blk * 8;
        const int grp = tid >> 3;           // 0..15 (2 streams x 8 cols)
        const int j = tid & 7;              // 0..7

        // Prologue: issue lo (__ldg) + s_xn (__ldg) BEFORE Pass 0 w_up_repack loads (vmcnt(4)).
        const float4* __restrict__ lo_src4 = reinterpret_cast<const float4*>(c.lo);
        float4 lo_tmp[N_LO];
#pragma unroll
        for (int m = 0; m < N_LO; ++m) {
            const int idx = tid + m * 128;
            if (idx < LO_F4) {
                const int k = idx / (LR / 4);
                const int off4 = idx - k * (LR / 4);
                lo_tmp[m] = __ldg(lo_src4 + (size_t) k * (LR / 4) + off4);
            }
        }
        float xn_tmp[N_XN];
#pragma unroll
        for (int m = 0; m < N_XN; ++m) {
            const int idx = tid + m * 128;
            if (idx < XN_F) {
                const int dd = idx & 7;
                const int sc = (idx >> 3) & 3;
                const int k = idx >> 5;
                xn_tmp[m] = __ldg(c.xn + (size_t) k * D + (size_t) sc * N + (size_t) (d0 + dd));
            }
        }
        v6_sched_barrier();

        const uint4* wbase = reinterpret_cast<const uint4*>(w_up_repack) + ((size_t) blk * 1024 + (size_t) tid);
        uint4 w0 = v6_slc_u4(wbase + 0 * 128);
        uint4 w2 = v6_slc_u4(wbase + 1 * 128);
        uint4 w1 = v6_slc_u4(wbase + 2 * 128);
        uint4 w3 = v6_slc_u4(wbase + 3 * 128);
        v6_sched_barrier();

        v6_wait_vmcnt4();
#pragma unroll
        for (int m = 0; m < N_LO; ++m) {
            const int idx = tid + m * 128;
            if (idx < LO_F4) {
                const int k = idx / (LR / 4);
                const int off4 = idx - k * (LR / 4);
                *reinterpret_cast<float4*>(&lo[k][off4 * 4]) = lo_tmp[m];
            }
        }
#pragma unroll
        for (int m = 0; m < N_XN; ++m) {
            const int idx = tid + m * 128;
            if (idx < XN_F) {
                const int dd = idx & 7;
                const int sc = (idx >> 3) & 3;
                const int k = idx >> 5;
                s_xn[k][sc][dd] = xn_tmp[m];
            }
        }
        __syncthreads();
        v6_wait_vmcnt0();

        const int dd = grp & 7;
        float s02[T];
        float s13[T];

        // Pass 0 (streams 0, 1): overlap Pass 1 slc loads chunk by chunk (`q in {0, 2, 1, 3}`).
        {
            const Bf16x8 wu0 = unpack8(w0);
            w0 = v6_slc_u4(wbase + 4 * 128);
            v6_sched_barrier();
#pragma unroll
            for (int k = 0; k < T; ++k) s02[k] = dot8u_ptr(wu0, lo[k] + j * 8);
        }
        {
            const Bf16x8 wu2 = unpack8(w2);
            w2 = v6_slc_u4(wbase + 5 * 128);
            v6_sched_barrier();
#pragma unroll
            for (int k = 0; k < T; ++k) {
                s02[k] += dot8u_ptr(wu2, lo[k] + (j + 16) * 8);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(s02[k]));
#endif
            }
        }
        {
            const Bf16x8 wu1 = unpack8(w1);
            w1 = v6_slc_u4(wbase + 6 * 128);
            v6_sched_barrier();
#pragma unroll
            for (int k = 0; k < T; ++k) s13[k] = dot8u_ptr(wu1, lo[k] + (j + 8) * 8);
        }
        {
            const Bf16x8 wu3 = unpack8(w3);
            w3 = v6_slc_u4(wbase + 7 * 128);
            v6_sched_barrier();
#pragma unroll
            for (int k = 0; k < T; ++k) {
                s13[k] += dot8u_ptr(wu3, lo[k] + (j + 24) * 8);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(s13[k]));
#endif
            }
        }
        {
            float mine = 0.0f;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float s = xor8(s02[k] + s13[k]);
                if (j == k) mine = s;
            }
            if (j < T) {
                const int sc0 = grp >> 3;  // 0 or 1
                s_xn[j][sc0][dd] = s_xn[j][sc0][dd] * sigmoidf_(mine);
            }
        }

        // Pass 1 (streams 2, 3): wait for Pass 1 loads and compute exact `(p0 + p2) + (p1 + p3)`.
        v6_wait_vmcnt0();
        {
            const Bf16x8 wu0 = unpack8(w0);
#pragma unroll
            for (int k = 0; k < T; ++k) s02[k] = dot8u_ptr(wu0, lo[k] + j * 8);
        }
        {
            const Bf16x8 wu2 = unpack8(w2);
#pragma unroll
            for (int k = 0; k < T; ++k) {
                s02[k] += dot8u_ptr(wu2, lo[k] + (j + 16) * 8);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(s02[k]));
#endif
            }
        }
        {
            const Bf16x8 wu1 = unpack8(w1);
#pragma unroll
            for (int k = 0; k < T; ++k) s13[k] = dot8u_ptr(wu1, lo[k] + (j + 8) * 8);
        }
        {
            const Bf16x8 wu3 = unpack8(w3);
#pragma unroll
            for (int k = 0; k < T; ++k) {
                s13[k] += dot8u_ptr(wu3, lo[k] + (j + 24) * 8);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(s13[k]));
#endif
            }
        }
        {
            float mine = 0.0f;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float s = xor8(s02[k] + s13[k]);
                if (j == k) mine = s;
            }
            if (j < T) {
                const int sc1 = 2 + (grp >> 3);  // 2 or 3
                s_xn[j][sc1][dd] = s_xn[j][sc1][dd] * sigmoidf_(mine);
            }
        }
        __syncthreads();

        if (tid < T * 8) {
            const int k = tid >> 3;
            const int col_dd = tid & 7;
            float s = 0.0f;
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) s += s_xn[k][sc][col_dd];
            c.mixed[(size_t) k * N + (size_t) (d0 + col_dd)] = s / (float) HC;
        }

        if constexpr (WRITE_ROUT) {
            if (c.apply != 0) {
                for (int idx = tid; idx < T * HC * 8; idx += 128) {
                    const int col_dd = idx & 7;
                    const int sc = (idx >> 3) & 3;
                    const int k = idx >> 5;
                    const float gw = 2.0f * sigmoidf_(c.inj_prev[(size_t) k * HC + sc] / (float) HC);
                    const size_t off = (size_t) k * D + (size_t) sc * N + (size_t) (d0 + col_dd);
                    const float bo = c.bo_prev[(size_t) k * N + (size_t) (d0 + col_dd)];
                    const float r = c.R[off];
                    c.R_out[off] = fmaf(bo, gw, r);
                }
            }
        }

        if constexpr (WRITE_Q8) {
            if (c.q8_cnt != nullptr) {
                __shared__ int s_last;
                const int q8_grp = blk >> 2;
                const int c0 = q8_grp * 32;
                __threadfence();
                __syncthreads();
                if (tid == 0) {
#if defined(__HIP_DEVICE_COMPILE__)
                    const unsigned int old = __hip_atomic_fetch_add(
                        &c.q8_cnt[q8_grp], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                    const int last = (old == 3u) ? 1 : 0;
                    if (last != 0) {
                        __hip_atomic_store(&c.q8_cnt[q8_grp], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    }
#else
                    const unsigned int old = atomicAdd(&c.q8_cnt[q8_grp], 1u);
                    const int last = (old == 3u) ? 1 : 0;
                    if (last != 0) atomicExch(&c.q8_cnt[q8_grp], 0u);
#endif
                    s_last = last;
                }
                __syncthreads();
                if (s_last == 0) return;
                __threadfence();
                const int warp = tid >> 5;  // 0..3
                const int lane = tid & 31;
                for (int k = warp; k < T; k += 4) {
                    const float xi = *reinterpret_cast<const volatile float*>(
                        c.mixed + (size_t) k * N + (size_t) (c0 + lane));
                    const float amax = warp_max(fabsf(xi));
                    const float sum = warp_sum(xi);
                    const float d = q8_1_finite(q81_div(amax, 127.0f));
                    const int8_t qv = q8_1_quant(xi, d, amax);
                    GrQ81* y = reinterpret_cast<GrQ81*>(c.q8_mixed + (size_t) k * GrContig::q8_stride) + q8_grp;
                    y->qs[lane] = qv;
                    if (lane == 0) y->ds = q8_1_ds(d, sum);
                }
            }
        }
    } else {
        (void) c;
        (void) w_up_repack;
    }
}

// ---- Hyper-Connections V7 (STRATA_HC_V7=1, STRATA_HC_V7_FUSE_NORM=1) ----
// Wave 5.0: LDS-only barrier (no vmcnt drain), hybrid 5/4-row repack across 60 blocks,
// conflict-free plain down_lds, rolled in-place uint4 w[BQ] loop, single-pass 256-thread up,
// decoupled gr_q8_1_v7_kernel, and single-read sc=0..3 fused norm+down for T=1..4.

__device__ __forceinline__ void v7_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

template <int CNT>
__device__ __forceinline__ void v7_wait_vmcnt() {
    static_assert(CNT >= 0 && CNT <= 8, "v7_wait_vmcnt out of range");
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (CNT == 0) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    else if constexpr (CNT == 1) asm volatile("s_waitcnt vmcnt(1)" ::: "memory");
    else if constexpr (CNT == 2) asm volatile("s_waitcnt vmcnt(2)" ::: "memory");
    else if constexpr (CNT == 3) asm volatile("s_waitcnt vmcnt(3)" ::: "memory");
    else if constexpr (CNT == 4) asm volatile("s_waitcnt vmcnt(4)" ::: "memory");
    else if constexpr (CNT == 5) asm volatile("s_waitcnt vmcnt(5)" ::: "memory");
    else if constexpr (CNT == 6) asm volatile("s_waitcnt vmcnt(6)" ::: "memory");
    else if constexpr (CNT == 7) asm volatile("s_waitcnt vmcnt(7)" ::: "memory");
    else asm volatile("s_waitcnt vmcnt(8)" ::: "memory");
#endif
}

__host__ __device__ __forceinline__ int v7_block_rows(int b) {
    return ((b & 1) == 0 && b < 40) ? 5 : 4;
}

__host__ __device__ __forceinline__ int v7_block_row0(int b) {
    return (b < 40) ? (b * 4 + ((b + 1) >> 1)) : (180 + (b - 40) * 4);
}

template <bool WAVE64>
__global__ void __launch_bounds__(WAVE64 ? 64 : 32)
gr_repack_down_v7_kernel(
    const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inject,
    uint16_t* __restrict__ dst,
    int nrows) {
    if constexpr (kHcV7ShapeOk) {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx906__) || defined(__GFX9__)
        if constexpr (!WAVE64) {
            (void) w_down;
            (void) w_inject;
            (void) dst;
            (void) nrows;
            return;
        }
#else
        if constexpr (WAVE64) {
            (void) w_down;
            (void) w_inject;
            (void) dst;
            (void) nrows;
            return;
        }
#endif
#endif
        if constexpr (WAVE64) {
            const int unit = (int) blockIdx.x;  // 0..139 (120 2-row pairs + 20 5th rows)
            const int tid = (int) threadIdx.x;  // 0..63
            const int hw = tid >> 5;
            const int lane = tid & 31;
            int row = -1;
            if (unit < 120) {
                const int b = unit >> 1;
                row = v7_block_row0(b) + (unit & 1) * 2 + hw;
            } else {
                const int b = (unit - 120) * 2;
                if (hw == 0) row = v7_block_row0(b) + 4;
            }
            uint4* out = reinterpret_cast<uint4*>(dst) + ((size_t) unit * 32 * 64 + (size_t) tid);
            if (row < 0 || row >= nrows) {
                for (int q = 0; q < 32; ++q) {
                    out[(size_t) q * 64] = make_uint4(0u, 0u, 0u, 0u);
                }
                return;
            }
            const uint4* src = reinterpret_cast<const uint4*>(
                (row < LR) ? (w_down + (size_t) row * D) : (w_inject + (size_t) (row - LR) * D));
            for (int q = 0; q < 32; ++q) {
                out[(size_t) q * 64] = src[q * 32 + lane];
            }
        } else {
            const int row = (int) blockIdx.x;
            const int lane = (int) threadIdx.x;  // 0..31
            if (row >= nrows) return;
            const uint4* src = reinterpret_cast<const uint4*>(
                (row < LR) ? (w_down + (size_t) row * D) : (w_inject + (size_t) (row - LR) * D));
            uint4* out = reinterpret_cast<uint4*>(dst) + ((size_t) row * 32 * 32 + (size_t) lane);
            for (int q = 0; q < 32; ++q) {
                out[(size_t) q * 32] = src[q * 32 + lane];
            }
        }
    } else {
        (void) w_down;
        (void) w_inject;
        (void) dst;
        (void) nrows;
    }
}

__global__ void __launch_bounds__(256)
gr_repack_up_v7_kernel(
    const uint16_t* __restrict__ w_up,
    uint16_t* __restrict__ dst) {
    if constexpr (kHcV7ShapeOk) {
        const int blk = (int) blockIdx.x;   // 0..255
        const int tid = (int) threadIdx.x;  // 0..255
        const int sc = tid >> 6;            // 0..3
        const int dd = (tid >> 3) & 7;      // 0..7
        const int j = tid & 7;              // 0..7
        const int d0 = blk * 8;
        const int row_orig = sc * N + (d0 + dd);
        const uint4* src = reinterpret_cast<const uint4*>(w_up + (size_t) row_orig * LR);
        uint4* out = reinterpret_cast<uint4*>(dst) + ((size_t) blk * 1024 + (size_t) tid);
        static constexpr int kQOrder[4] = {0, 2, 1, 3};
#pragma unroll
        for (int ci = 0; ci < 4; ++ci) {
            const int q = kQOrder[ci];
            out[(size_t) ci * 256] = src[q * 8 + j];
        }
    } else {
        (void) w_up;
        (void) dst;
    }
}

std::mutex g_v7_repack_mu;
std::map<V6DownRepackKey, uint16_t*> g_v7_down_repack;
std::map<V6UpRepackKey, uint16_t*> g_v7_up_repack;

const uint16_t* v7_ensure_down_repack(
    int dev, const uint16_t* w_down, const uint16_t* w_inject, bool wave64, cudaStream_t st) {
    if (!kHcV7ShapeOk || dev < 0 || dev >= 64 || w_down == nullptr) return nullptr;
    const V6DownRepackKey key{dev, w_down, w_inject, wave64};
    std::lock_guard<std::mutex> lk(g_v7_repack_mu);
    auto it = g_v7_down_repack.find(key);
    if (it != g_v7_down_repack.end()) return it->second;
    const int nrows = (w_inject != nullptr) ? (LR + HC) : LR;
    const size_t bytes = wave64
        ? ((size_t) 140 * 32 * 64 * sizeof(uint4))
        : ((size_t) nrows * D * sizeof(uint16_t));
    uint16_t* dst = nullptr;
    const bool ok = v6_run_capture_safe_repack(dev, st, bytes, &dst, [&](uint16_t* p, cudaStream_t rs) {
        if (wave64) {
            gr_repack_down_v7_kernel<true><<<140, 64, 0, rs>>>(w_down, w_inject, p, nrows);
        } else {
            gr_repack_down_v7_kernel<false><<<nrows, 32, 0, rs>>>(w_down, w_inject, p, nrows);
        }
    });
    if (!ok || dst == nullptr) return nullptr;
    g_v7_down_repack.emplace(key, dst);
    return dst;
}

const uint16_t* v7_ensure_up_repack(int dev, const uint16_t* w_up, cudaStream_t st) {
    if (!kHcV7ShapeOk || dev < 0 || dev >= 64 || w_up == nullptr) return nullptr;
    const V6UpRepackKey key{dev, w_up};
    std::lock_guard<std::mutex> lk(g_v7_repack_mu);
    auto it = g_v7_up_repack.find(key);
    if (it != g_v7_up_repack.end()) return it->second;
    const size_t bytes = (size_t) HC * N * LR * sizeof(uint16_t);
    uint16_t* dst = nullptr;
    const bool ok = v6_run_capture_safe_repack(dev, st, bytes, &dst, [&](uint16_t* p, cudaStream_t rs) {
        gr_repack_up_v7_kernel<<<256, 256, 0, rs>>>(w_up, p);
    });
    if (!ok || dst == nullptr) return nullptr;
    g_v7_up_repack.emplace(key, dst);
    return dst;
}

void v7_erase_repack(int dev, const uint16_t* w_down, const uint16_t* w_inject, const uint16_t* w_up) {
    V6DevRestore guard(dev);
    std::lock_guard<std::mutex> lk(g_v7_repack_mu);
    if (w_down != nullptr) {
        for (int wi = 0; wi < 2; ++wi) {
            const uint16_t* inj = (wi == 0) ? nullptr : w_inject;
            if (wi == 1 && w_inject == nullptr) continue;
            for (int w64 = 0; w64 < 2; ++w64) {
                const V6DownRepackKey key{dev, w_down, inj, w64 != 0};
                auto it = g_v7_down_repack.find(key);
                if (it != g_v7_down_repack.end()) {
                    if (it->second != nullptr) {
                        (void) cudaFree(it->second);
                        (void) cudaGetLastError();
                    }
                    g_v7_down_repack.erase(it);
                }
            }
        }
    }
    if (w_up != nullptr) {
        const V6UpRepackKey ukey{dev, w_up};
        auto it = g_v7_up_repack.find(ukey);
        if (it != g_v7_up_repack.end()) {
            if (it->second != nullptr) {
                (void) cudaFree(it->second);
                (void) cudaGetLastError();
            }
            g_v7_up_repack.erase(it);
        }
    }
}

template <int T, bool WAVE64>
__global__ void __launch_bounds__(192, 2)
hc_down_v7_kernel(GrContig c, const uint16_t* __restrict__ w_repack) {
    static_assert(!kHcV7ShapeOk || (T >= 1 && T <= kFusedGrMaxT), "v7 down supports T = 1..8");
    if constexpr (kHcV7ShapeOk) {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx906__) || defined(__GFX9__)
        if constexpr (!WAVE64) {
            (void) c;
            (void) w_repack;
            return;
        }
#else
        if constexpr (WAVE64) {
            (void) c;
            (void) w_repack;
            return;
        }
#endif
#endif
        constexpr int K_TILE = (T <= 3) ? 1024 : 512;
        constexpr int H4 = K_TILE / 4;
        constexpr int H_TILES = D / K_TILE;
        constexpr int BQ = K_TILE / (32 * 8);
        constexpr int P = s26ts::pow2_ceil(T);
        constexpr int TOTAL = T * H4;
        constexpr int NX = (TOTAL + 191) / 192;
        constexpr int NX_MAIN = (NX <= 2) ? NX : 2;
        constexpr int NX_TAIL = NX - NX_MAIN;
        constexpr int NX_PRE = (NX_TAIL > 2) ? (NX_TAIL - 2) : 0;
        constexpr int NX_TAIL2 = NX_TAIL - NX_PRE;
        constexpr int W_STRIDE = WAVE64 ? 64 : 32;
        static_assert(!kHcV7ShapeOk || (BQ == 4 || BQ == 2), "BQ must be 4 or 2");
        static_assert(!kHcV7ShapeOk || (NX_PRE <= 2 && NX_TAIL2 <= 2 && NX_MAIN >= 1 && NX_MAIN <= 2),
                      "x staging bounded to <= 2 float4s per stage");

        __shared__ __align__(16) float4 down_lds[2][T][H4];
        const int b = (int) blockIdx.x;
        const int tid = (int) threadIdx.x;
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_assume(tid >= 0 && tid < 192);
#endif

        const int nrows_total = (c.w_inject != nullptr) ? (LR + HC) : LR;
        const int wave = WAVE64 ? (tid >> 6) : (tid >> 5);
        const int lane64 = WAVE64 ? (tid & 63) : (tid & 31);
        const int lane32 = tid & 31;
        const int hw = WAVE64 ? (lane64 >> 5) : 0;
        const int b_rows = v7_block_rows(b);
        const int b_row0 = v7_block_row0(b);
        const int unit = WAVE64 ? ((wave < 2) ? (b * 2 + wave) : (120 + (b >> 1))) : (b_row0 + wave);
        const int row = WAVE64 ? (b_row0 + wave * 2 + hw) : (b_row0 + wave);
        const bool active_wave = WAVE64
            ? ((wave < 2 || b_rows == 5) && (b_row0 < nrows_total))
            : ((wave < b_rows) && (row < nrows_total));
        const bool active_lane = WAVE64
            ? (active_wave && (wave < 2 || hw == 0) && (row < nrows_total))
            : active_wave;

        const uint4* wbase = reinterpret_cast<const uint4*>(w_repack) +
            (active_lane ? ((size_t) unit * 32 * W_STRIDE + (size_t) lane64) : 0u);
        const float4* __restrict__ src4 = reinterpret_cast<const float4*>(c.xn);

        auto load_slot = [&](int m, int tile_h) -> float4 {
            const int i = tid + m * 192;
            const int iv = (i < TOTAL) ? i : 0;
            const int k = iv / H4;
            const int s4 = iv - k * H4;
            return __ldg(src4 + (size_t) k * (D / 4) + (size_t) tile_h * H4 + s4);
        };
        auto store_slot = [&](int dst_buf, int m, const float4& val) {
            const int i = tid + m * 192;
            if (i < TOTAL) {
                const int k = i / H4;
                const int s4 = i - k * H4;
                down_lds[dst_buf][k][s4] = val;
            }
        };

        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;

        auto eval_q = [&](int cur_buf, const Bf16x8& wq, int q_in_tile) {
            const int j = lane32 + 32 * q_in_tile;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4* lk = down_lds[cur_buf][k];
                acc[k] += dot8u(wq, lk[2 * j], lk[2 * j + 1]);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(acc[k]));
                v6_sched_barrier();
#endif
            }
        };

        // Prologue: stage tile 0 into down_lds[0], then prefetch tile 0 weights into w[0..BQ-1].
        for (int i = tid; i < TOTAL; i += 192) {
            const int k = i / H4;
            const int s4 = i - k * H4;
            down_lds[0][k][s4] = __ldg(src4 + (size_t) k * (D / 4) + s4);
        }
        v6_sched_barrier();
        uint4 w[BQ]{};
        if (active_lane) {
#pragma unroll
            for (int q = 0; q < BQ; ++q) {
                w[q] = v6_slc_u4(wbase + (size_t) q * W_STRIDE);
            }
        }
        v7_lds_barrier();

        // Rolled tile loop with in-place uint4 w[BQ] slot reuse.
#pragma unroll 1
        for (int h = 0; h < H_TILES - 1; ++h) {
            const int cur_buf = h & 1;
            const int nxt_buf = cur_buf ^ 1;
            const int h_nxt = h + 1;
            const uint4* wnext = wbase + (size_t) h_nxt * BQ * W_STRIDE;

            if constexpr (BQ == 4) {
                if constexpr (NX_TAIL > 0) {
                    if constexpr (NX_PRE > 0) {
                        float4 xp[NX_PRE];
#pragma unroll
                        for (int m = 0; m < NX_PRE; ++m) xp[m] = load_slot(NX_MAIN + NX_TAIL2 + m, h_nxt);
                        v6_sched_barrier();
                        v7_wait_vmcnt<0>();
#pragma unroll
                        for (int m = 0; m < NX_PRE; ++m) store_slot(nxt_buf, NX_MAIN + NX_TAIL2 + m, xp[m]);
                    }

                    float4 xt[NX_TAIL2];
#pragma unroll
                    for (int m = 0; m < NX_TAIL2; ++m) xt[m] = load_slot(NX_MAIN + m, h_nxt);
                    v6_sched_barrier();
                    if (active_wave) {
                        v7_wait_vmcnt<(NX_PRE > 0 ? NX_TAIL2 : (3 + NX_TAIL2))>();
                        if (active_lane) eval_q(cur_buf, unpack8(w[0]), 0);
                    }
                    v7_wait_vmcnt<0>();
#pragma unroll
                    for (int m = 0; m < NX_TAIL2; ++m) store_slot(nxt_buf, NX_MAIN + m, xt[m]);

                    float4 xm[NX_MAIN];
#pragma unroll
                    for (int m = 0; m < NX_MAIN; ++m) xm[m] = load_slot(m, h_nxt);
                    v6_sched_barrier();
                    if (active_wave) {
                        if (active_lane) {
                            eval_q(cur_buf, unpack8(w[1]), 1);
                            w[0] = v6_slc_u4(wnext + 0 * W_STRIDE);
                            w[1] = v6_slc_u4(wnext + 1 * W_STRIDE);
                            eval_q(cur_buf, unpack8(w[2]), 2);
                            w[2] = v6_slc_u4(wnext + 2 * W_STRIDE);
                            eval_q(cur_buf, unpack8(w[3]), 3);
                            w[3] = v6_slc_u4(wnext + 3 * W_STRIDE);
                        }
                        v6_sched_barrier();
                        v7_wait_vmcnt<4>();
                    } else {
                        v7_wait_vmcnt<0>();
                    }
#pragma unroll
                    for (int m = 0; m < NX_MAIN; ++m) store_slot(nxt_buf, m, xm[m]);
                    v7_lds_barrier();
                } else {
                    if (active_wave) {
                        v7_wait_vmcnt<3>();
                        if (active_lane) eval_q(cur_buf, unpack8(w[0]), 0);
                    }
                    float4 xm[NX_MAIN];
#pragma unroll
                    for (int m = 0; m < NX_MAIN; ++m) xm[m] = load_slot(m, h_nxt);
                    v6_sched_barrier();
                    if (active_wave) {
                        if (active_lane) w[0] = v6_slc_u4(wnext + 0 * W_STRIDE);
                        v6_sched_barrier();
                        v7_wait_vmcnt<NX_MAIN + 3>();
                        if (active_lane) {
                            eval_q(cur_buf, unpack8(w[1]), 1);
                            w[1] = v6_slc_u4(wnext + 1 * W_STRIDE);
                        }
                        v6_sched_barrier();
                        v7_wait_vmcnt<NX_MAIN + 3>();
                        if (active_lane) {
                            eval_q(cur_buf, unpack8(w[2]), 2);
                            w[2] = v6_slc_u4(wnext + 2 * W_STRIDE);
                        }
                        v6_sched_barrier();
                        v7_wait_vmcnt<NX_MAIN + 3>();
                        if (active_lane) {
                            eval_q(cur_buf, unpack8(w[3]), 3);
                            w[3] = v6_slc_u4(wnext + 3 * W_STRIDE);
                        }
                        v6_sched_barrier();
                        v7_wait_vmcnt<4>();
                    } else {
                        v7_wait_vmcnt<0>();
                    }
#pragma unroll
                    for (int m = 0; m < NX_MAIN; ++m) store_slot(nxt_buf, m, xm[m]);
                    v7_lds_barrier();
                }
            } else {
                if constexpr (NX_TAIL > 0) {
                    if constexpr (NX_PRE > 0) {
                        float4 xp[NX_PRE];
#pragma unroll
                        for (int m = 0; m < NX_PRE; ++m) xp[m] = load_slot(NX_MAIN + NX_TAIL2 + m, h_nxt);
                        v6_sched_barrier();
                        v7_wait_vmcnt<0>();
#pragma unroll
                        for (int m = 0; m < NX_PRE; ++m) store_slot(nxt_buf, NX_MAIN + NX_TAIL2 + m, xp[m]);
                    }

                    float4 xt[NX_TAIL2];
#pragma unroll
                    for (int m = 0; m < NX_TAIL2; ++m) xt[m] = load_slot(NX_MAIN + m, h_nxt);
                    v6_sched_barrier();
                    if (active_wave) {
                        v7_wait_vmcnt<(NX_PRE > 0 ? NX_TAIL2 : (1 + NX_TAIL2))>();
                        if (active_lane) eval_q(cur_buf, unpack8(w[0]), 0);
                    }
                    v7_wait_vmcnt<0>();
#pragma unroll
                    for (int m = 0; m < NX_TAIL2; ++m) store_slot(nxt_buf, NX_MAIN + m, xt[m]);

                    float4 xm[NX_MAIN];
#pragma unroll
                    for (int m = 0; m < NX_MAIN; ++m) xm[m] = load_slot(m, h_nxt);
                    v6_sched_barrier();
                    if (active_wave) {
                        if (active_lane) {
                            eval_q(cur_buf, unpack8(w[1]), 1);
                            w[0] = v6_slc_u4(wnext + 0 * W_STRIDE);
                            w[1] = v6_slc_u4(wnext + 1 * W_STRIDE);
                        }
                        v6_sched_barrier();
                        v7_wait_vmcnt<2>();
                    } else {
                        v7_wait_vmcnt<0>();
                    }
#pragma unroll
                    for (int m = 0; m < NX_MAIN; ++m) store_slot(nxt_buf, m, xm[m]);
                    v7_lds_barrier();
                } else {
                    if (active_wave) {
                        v7_wait_vmcnt<1>();
                        if (active_lane) eval_q(cur_buf, unpack8(w[0]), 0);
                    }
                    float4 xm[NX_MAIN];
#pragma unroll
                    for (int m = 0; m < NX_MAIN; ++m) xm[m] = load_slot(m, h_nxt);
                    v6_sched_barrier();
                    if (active_wave) {
                        v7_wait_vmcnt<NX_MAIN>();
                        if (active_lane) {
                            eval_q(cur_buf, unpack8(w[1]), 1);
                            w[0] = v6_slc_u4(wnext + 0 * W_STRIDE);
                            w[1] = v6_slc_u4(wnext + 1 * W_STRIDE);
                        }
                        v6_sched_barrier();
                        v7_wait_vmcnt<2>();
                    } else {
                        v7_wait_vmcnt<0>();
                    }
#pragma unroll
                    for (int m = 0; m < NX_MAIN; ++m) store_slot(nxt_buf, m, xm[m]);
                    v7_lds_barrier();
                }
            }
        }

        // Epilogue: final tile (H_TILES is even, so final cur_buf == 1).
        if (active_wave) {
            constexpr int LAST_BUF = (H_TILES - 1) & 1;
            if constexpr (BQ == 4) {
                v7_wait_vmcnt<3>();
                if (active_lane) eval_q(LAST_BUF, unpack8(w[0]), 0);
                v7_wait_vmcnt<2>();
                if (active_lane) eval_q(LAST_BUF, unpack8(w[1]), 1);
                v7_wait_vmcnt<1>();
                if (active_lane) eval_q(LAST_BUF, unpack8(w[2]), 2);
                v7_wait_vmcnt<0>();
                if (active_lane) eval_q(LAST_BUF, unpack8(w[3]), 3);
            } else {
                v7_wait_vmcnt<1>();
                if (active_lane) eval_q(LAST_BUF, unpack8(w[0]), 0);
                v7_wait_vmcnt<0>();
                if (active_lane) eval_q(LAST_BUF, unpack8(w[1]), 1);
            }
        }

        if (active_lane) {
            float acc_p[P];
#pragma unroll
            for (int k = 0; k < P; ++k) acc_p[k] = (k < T) ? acc[k] : 0.0f;
            const float sum_k = s26ts::tsum<P>(acc_p, lane32);
            const int my_k = s26ts::tsum_token<P>(lane32);
            if ((lane32 & ((32 / P) - 1)) == 0 && my_k < T) {
                if (row < LR) {
                    const float x = sum_k / (float) HC;
                    c.lo[(size_t) my_k * LR + row] = x / (1.0f + __expf(-x));
                } else {
                    c.inject_out[(size_t) my_k * HC + (row - LR)] = sum_k;
                }
            }
        }
    } else {
        (void) c;
        (void) w_repack;
    }
}

template <int T, bool WAVE64, bool WRITE_ROUT>
__global__ void __launch_bounds__(192, 2)
hc_norm_down_v7_kernel(GrContig c, const uint16_t* __restrict__ w_repack) {
    static_assert(!kHcV7ShapeOk || (T >= 1 && T <= 3), "v7 fused norm+down supports T = 1..3");
    if constexpr (kHcV7ShapeOk) {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx906__) || defined(__GFX9__)
        if constexpr (!WAVE64) {
            (void) c;
            (void) w_repack;
            return;
        }
#else
        if constexpr (WAVE64) {
            (void) c;
            (void) w_repack;
            return;
        }
#endif
#endif
        constexpr int P = s26ts::pow2_ceil(T);
        constexpr int W_STRIDE = WAVE64 ? 64 : 32;

        __shared__ __align__(16) float4 xn_lds[T][N / 4];
        __shared__ float s_gw[T][HC];
        __shared__ float s_rs[T];
        __shared__ float s_part[T][8];

        const int b = (int) blockIdx.x;
        const int tid = (int) threadIdx.x;
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_assume(tid >= 0 && tid < 192);
#endif

        const int nrows_total = (c.w_inject != nullptr) ? (LR + HC) : LR;
        const int wave = WAVE64 ? (tid >> 6) : (tid >> 5);
        const int lane64 = WAVE64 ? (tid & 63) : (tid & 31);
        const int lane32 = tid & 31;
        const int hw = WAVE64 ? (lane64 >> 5) : 0;
        const int b_rows = v7_block_rows(b);
        const int b_row0 = v7_block_row0(b);
        const int unit = WAVE64 ? ((wave < 2) ? (b * 2 + wave) : (120 + (b >> 1))) : (b_row0 + wave);
        const int row = WAVE64 ? (b_row0 + wave * 2 + hw) : (b_row0 + wave);
        const bool active_wave = WAVE64
            ? ((wave < 2 || b_rows == 5) && (b_row0 < nrows_total))
            : ((wave < b_rows) && (row < nrows_total));
        const bool active_lane = WAVE64
            ? (active_wave && (wave < 2 || hw == 0) && (row < nrows_total))
            : active_wave;

        const uint4* wbase = reinterpret_cast<const uint4*>(w_repack) +
            (active_lane ? ((size_t) unit * 32 * W_STRIDE + (size_t) lane64) : 0u);

        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;

        if (c.apply) {
            if (tid < T * HC) {
                const int tk = tid / HC;
                const int sc0 = tid - tk * HC;
                s_gw[tk][sc0] = 2.0f * sigmoidf_(__ldg(c.inj_prev + (size_t) tk * HC + sc0) / (float) HC);
            }
            v7_lds_barrier();
        }

        auto eval_q = [&](int lds_base, const Bf16x8& wq, int q_in_tile) {
            const int j = lane32 + 32 * q_in_tile;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float rs = v6_uniform_f32(s_rs[k]);
                const float4* lk = xn_lds[k] + lds_base;
                float4 x0 = lk[2 * j];
                float4 x1 = lk[2 * j + 1];
                x0.x *= rs; x0.y *= rs; x0.z *= rs; x0.w *= rs;
                x1.x *= rs; x1.y *= rs; x1.z *= rs; x1.w *= rs;
                acc[k] += dot8u(wq, x0, x1);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(acc[k]));
                v6_sched_barrier();
#endif
            }
        };

#pragma unroll 1
        for (int sc = 0; sc < HC; ++sc) {
            if (sc > 0) v7_lds_barrier();

            if (tid < 128) {
                const int w_lo = tid >> 5;
                const int lane = tid & 31;
                const int i0_lo = sc * N + tid * 4;
                const int i1_lo = i0_lo + 1024;
                const int i0_hi = sc * N + (tid + 128) * 4;
                const int i1_hi = i0_hi + 1024;

                {
                    const float4 g0_lo = __ldg(reinterpret_cast<const float4*>(c.w_norm + i0_lo));
                    const float4 g1_lo = __ldg(reinterpret_cast<const float4*>(c.w_norm + i1_lo));
#pragma unroll 1
                    for (int tok = 0; tok < T; ++tok) {
                        const float* R_tok = c.R + (size_t) tok * D;
                        const float* bo_tok = c.apply ? (c.bo_prev + (size_t) tok * N) : nullptr;
                        const float gw = c.apply ? v6_uniform_f32(s_gw[tok][sc]) : 0.0f;

                        float4 r0 = __ldg(reinterpret_cast<const float4*>(R_tok + i0_lo));
                        float4 r1 = __ldg(reinterpret_cast<const float4*>(R_tok + i1_lo));
                        if (c.apply) {
                            const float4 b0 = __ldg(reinterpret_cast<const float4*>(bo_tok + tid * 4));
                            r0.x = fmaf(b0.x, gw, r0.x); r0.y = fmaf(b0.y, gw, r0.y);
                            r0.z = fmaf(b0.z, gw, r0.z); r0.w = fmaf(b0.w, gw, r0.w);
                            const float4 b1 = __ldg(reinterpret_cast<const float4*>(bo_tok + tid * 4 + 1024));
                            r1.x = fmaf(b1.x, gw, r1.x); r1.y = fmaf(b1.y, gw, r1.y);
                            r1.z = fmaf(b1.z, gw, r1.z); r1.w = fmaf(b1.w, gw, r1.w);
                            if constexpr (WRITE_ROUT) {
                                if (b == tok) {
                                    float* R_out_tok = c.R_out + (size_t) tok * D;
                                    *reinterpret_cast<float4*>(R_out_tok + i0_lo) = r0;
                                    *reinterpret_cast<float4*>(R_out_tok + i1_lo) = r1;
                                }
                            }
                        }
                        const float sq0 = r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w;
                        const float sq1 = r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w;
                        float ss = 0.0f;
                        ss += sq0;
                        ss += sq1;
                        xn_lds[tok][tid] =
                            make_float4(r0.x * g0_lo.x, r0.y * g0_lo.y, r0.z * g0_lo.z, r0.w * g0_lo.w);
                        xn_lds[tok][tid + 256] =
                            make_float4(r1.x * g1_lo.x, r1.y * g1_lo.y, r1.z * g1_lo.z, r1.w * g1_lo.w);
                        const float v_lo = warp_sum(ss);
                        if (lane == 0) s_part[tok][w_lo] = v_lo;
                    }
                }

                {
                    const float4 g0_hi = __ldg(reinterpret_cast<const float4*>(c.w_norm + i0_hi));
                    const float4 g1_hi = __ldg(reinterpret_cast<const float4*>(c.w_norm + i1_hi));
#pragma unroll 1
                    for (int tok = 0; tok < T; ++tok) {
                        const float* R_tok = c.R + (size_t) tok * D;
                        const float* bo_tok = c.apply ? (c.bo_prev + (size_t) tok * N) : nullptr;
                        const float gw = c.apply ? v6_uniform_f32(s_gw[tok][sc]) : 0.0f;

                        float4 r0 = __ldg(reinterpret_cast<const float4*>(R_tok + i0_hi));
                        float4 r1 = __ldg(reinterpret_cast<const float4*>(R_tok + i1_hi));
                        if (c.apply) {
                            const float4 b0 = __ldg(reinterpret_cast<const float4*>(bo_tok + (tid + 128) * 4));
                            r0.x = fmaf(b0.x, gw, r0.x); r0.y = fmaf(b0.y, gw, r0.y);
                            r0.z = fmaf(b0.z, gw, r0.z); r0.w = fmaf(b0.w, gw, r0.w);
                            const float4 b1 = __ldg(reinterpret_cast<const float4*>(bo_tok + (tid + 128) * 4 + 1024));
                            r1.x = fmaf(b1.x, gw, r1.x); r1.y = fmaf(b1.y, gw, r1.y);
                            r1.z = fmaf(b1.z, gw, r1.z); r1.w = fmaf(b1.w, gw, r1.w);
                            if constexpr (WRITE_ROUT) {
                                if (b == tok) {
                                    float* R_out_tok = c.R_out + (size_t) tok * D;
                                    *reinterpret_cast<float4*>(R_out_tok + i0_hi) = r0;
                                    *reinterpret_cast<float4*>(R_out_tok + i1_hi) = r1;
                                }
                            }
                        }
                        const float sq0 = r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w;
                        const float sq1 = r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w;
                        float ss = 0.0f;
                        ss += sq0;
                        ss += sq1;
                        xn_lds[tok][tid + 128] =
                            make_float4(r0.x * g0_hi.x, r0.y * g0_hi.y, r0.z * g0_hi.z, r0.w * g0_hi.w);
                        xn_lds[tok][tid + 384] =
                            make_float4(r1.x * g1_hi.x, r1.y * g1_hi.y, r1.z * g1_hi.z, r1.w * g1_hi.w);
                        const float v_hi = warp_sum(ss);
                        if (lane == 0) s_part[tok][w_lo + 4] = v_hi;
                    }
                }
            }
            v7_lds_barrier();

            if (tid < T) {
                float s = 0.0f;
#pragma unroll
                for (int w_idx = 0; w_idx < 8; ++w_idx) s += s_part[tid][w_idx];
                const float rs_t = rsqrtf(s / (float) N + c.eps);
                s_rs[tid] = rs_t;
                if (b == tid) c.rs[(size_t) tid * HC + sc] = rs_t;
            }
            v7_lds_barrier();

            uint4 w[4]{};
            if (active_lane) {
                const uint4* w_h0 = wbase + (size_t) (sc * 2) * 4 * W_STRIDE;
#pragma unroll
                for (int q = 0; q < 4; ++q) w[q] = v6_slc_u4(w_h0 + (size_t) q * W_STRIDE);
            }
            v6_sched_barrier();

            if (b < T && tid < 128) {
                const float rs_b = v6_uniform_f32(s_rs[b]);
                float* xn_tok = c.xn + (size_t) b * D + (size_t) sc * N;
                auto store_xn4 = [&](int lds_off, int dst_off) {
                    const float4 v = xn_lds[b][lds_off];
                    *reinterpret_cast<float4*>(xn_tok + dst_off) =
                        make_float4(v.x * rs_b, v.y * rs_b, v.z * rs_b, v.w * rs_b);
                };
                store_xn4(tid, tid * 4);
                store_xn4(tid + 128, (tid + 128) * 4);
                v6_sched_barrier();
                store_xn4(tid + 256, tid * 4 + 1024);
                store_xn4(tid + 384, (tid + 128) * 4 + 1024);
            }

            // Tile h0 = 2 * sc (xn_lds[0..255]) -> overlap prefetch of h1 = 2 * sc + 1 weights.
            {
                const uint4* w_h1 = wbase + (size_t) (sc * 2 + 1) * 4 * W_STRIDE;
                if (active_wave) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        v7_wait_vmcnt<3>();
                        if (active_lane) {
                            eval_q(0, unpack8(w[q]), q);
                            w[q] = v6_slc_u4(w_h1 + (size_t) q * W_STRIDE);
                        }
                        v6_sched_barrier();
                    }
                }
            }

            // Tile h1 = 2 * sc + 1 (xn_lds[256..511]): drain without cross-sc prefetch so w[4] dies before norm.
            if (active_wave) {
                v7_wait_vmcnt<3>();
                if (active_lane) eval_q(256, unpack8(w[0]), 0);
                v7_wait_vmcnt<2>();
                if (active_lane) eval_q(256, unpack8(w[1]), 1);
                v7_wait_vmcnt<1>();
                if (active_lane) eval_q(256, unpack8(w[2]), 2);
                v7_wait_vmcnt<0>();
                if (active_lane) eval_q(256, unpack8(w[3]), 3);
            }
        }

        if (active_lane) {
            float acc_p[P];
#pragma unroll
            for (int k = 0; k < P; ++k) acc_p[k] = (k < T) ? acc[k] : 0.0f;
            const float sum_k = s26ts::tsum<P>(acc_p, lane32);
            const int my_k = s26ts::tsum_token<P>(lane32);
            if ((lane32 & ((32 / P) - 1)) == 0 && my_k < T) {
                if (row < LR) {
                    const float x = sum_k / (float) HC;
                    c.lo[(size_t) my_k * LR + row] = x / (1.0f + __expf(-x));
                } else {
                    c.inject_out[(size_t) my_k * HC + (row - LR)] = sum_k;
                }
            }
        }
    } else {
        (void) c;
        (void) w_repack;
    }
}

template <int T, bool WRITE_ROUT>
__global__ void __launch_bounds__(256, 4)
hc_up_v7_kernel(GrContig c, const uint16_t* __restrict__ w_up_repack) {
    static_assert(!kHcV7ShapeOk || (T >= 1 && T <= kFusedGrMaxT), "v7 up supports T = 1..8");
    if constexpr (kHcV7ShapeOk) {
        constexpr int LO_F4 = T * (LR / 4);          // 64..512 float4s
        constexpr int N_LO = (LO_F4 + 255) / 256;    // 1..2 float4s per thread
        constexpr int XN_F = T * HC * 8;             // 32..256 floats
        constexpr int N_XN = (XN_F + 255) / 256;     // 1 float per thread

        __shared__ __align__(16) float lo[T][LR];
        __shared__ float s_xn[T][HC][8];

        const int blk = (int) blockIdx.x;   // 0..255
        const int tid = (int) threadIdx.x;  // 0..255
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_assume(tid >= 0 && tid < 256);
#endif
        const int d0 = blk * 8;
        const int sc = tid >> 6;            // 0..3
        const int dd = (tid >> 3) & 7;      // 0..7
        const int j = tid & 7;              // 0..7

        const float4* __restrict__ lo_src4 = reinterpret_cast<const float4*>(c.lo);
        float4 lo_tmp[N_LO];
#pragma unroll
        for (int m = 0; m < N_LO; ++m) {
            const int idx = tid + m * 256;
            if (idx < LO_F4) {
                const int k = idx / (LR / 4);
                const int off4 = idx - k * (LR / 4);
                lo_tmp[m] = __ldg(lo_src4 + (size_t) k * (LR / 4) + off4);
            }
        }
        float xn_tmp[N_XN];
#pragma unroll
        for (int m = 0; m < N_XN; ++m) {
            const int idx = tid + m * 256;
            if (idx < XN_F) {
                const int x_dd = idx & 7;
                const int x_sc = (idx >> 3) & 3;
                const int k = idx >> 5;
                xn_tmp[m] = __ldg(c.xn + (size_t) k * D + (size_t) x_sc * N + (size_t) (d0 + x_dd));
            }
        }
        v6_sched_barrier();

        const uint4* wbase = reinterpret_cast<const uint4*>(w_up_repack) + ((size_t) blk * 1024 + (size_t) tid);
        const uint4 w0 = v6_slc_u4(wbase + 0 * 256);
        const uint4 w2 = v6_slc_u4(wbase + 1 * 256);
        const uint4 w1 = v6_slc_u4(wbase + 2 * 256);
        const uint4 w3 = v6_slc_u4(wbase + 3 * 256);
        v6_sched_barrier();

        v7_wait_vmcnt<4>();
#pragma unroll
        for (int m = 0; m < N_LO; ++m) {
            const int idx = tid + m * 256;
            if (idx < LO_F4) {
                const int k = idx / (LR / 4);
                const int off4 = idx - k * (LR / 4);
                *reinterpret_cast<float4*>(&lo[k][off4 * 4]) = lo_tmp[m];
            }
        }
#pragma unroll
        for (int m = 0; m < N_XN; ++m) {
            const int idx = tid + m * 256;
            if (idx < XN_F) {
                const int x_dd = idx & 7;
                const int x_sc = (idx >> 3) & 3;
                const int k = idx >> 5;
                s_xn[k][x_sc][x_dd] = xn_tmp[m];
            }
        }
        v7_lds_barrier();

        v7_wait_vmcnt<0>();
        float mine = 0.0f;
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const float* lok = lo[k];
            float s02 = dot8(w0, lok + j * 8);
            v6_sched_barrier();
            s02 += dot8(w2, lok + (j + 16) * 8);
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(s02));
#endif
            v6_sched_barrier();
            float s13 = dot8(w1, lok + (j + 8) * 8);
            v6_sched_barrier();
            s13 += dot8(w3, lok + (j + 24) * 8);
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(s13));
#endif
            const float s = xor8(s02 + s13);
            if (j == k) mine = s;
        }
        if (j < T) {
            s_xn[j][sc][dd] = s_xn[j][sc][dd] * sigmoidf_(mine);
        }
        v7_lds_barrier();

        if (tid < T * 8) {
            const int k = tid >> 3;
            const int col_dd = tid & 7;
            float s = 0.0f;
#pragma unroll
            for (int scc = 0; scc < HC; ++scc) s += s_xn[k][scc][col_dd];
            c.mixed[(size_t) k * N + (size_t) (d0 + col_dd)] = s / (float) HC;
        }

        if constexpr (WRITE_ROUT) {
            if (c.apply != 0 && j < T) {
                const float gw = 2.0f * sigmoidf_(c.inj_prev[(size_t) j * HC + sc] / (float) HC);
                const size_t off = (size_t) j * D + (size_t) sc * N + (size_t) (d0 + dd);
                const float bo = c.bo_prev[(size_t) j * N + (size_t) (d0 + dd)];
                c.R_out[off] = fmaf(bo, gw, c.R[off]);
            }
        }
    } else {
        (void) c;
        (void) w_up_repack;
    }
}

__global__ void __launch_bounds__(32)
gr_q8_1_v7_kernel(GrContig c) {
    if constexpr (kHcV7ShapeOk) {
        constexpr int GROUPS = N / 32;
        const int blk = (int) blockIdx.x;
        const int k = blk / GROUPS;
        const int grp = blk - k * GROUPS;
        const int lane = (int) threadIdx.x;
        const float xi = c.mixed[(size_t) k * N + (size_t) grp * 32 + lane];
        const float amax = warp_max(fabsf(xi));
        const float sum = warp_sum(xi);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t qv = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(c.q8_mixed + (size_t) k * GrContig::q8_stride) + grp;
        y->qs[lane] = qv;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    } else {
        (void) c;
    }
}

__device__ __forceinline__ unsigned long long exact_clock_ns() {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx906__) || defined(__GFX9__)
    return (unsigned long long) wall_clock64() * 40ull;
#else
    return (unsigned long long) wall_clock64() * 10ull;
#endif
#else
    return 0ull;
#endif
}

__device__ __forceinline__ bool grid_sync_exact(
    unsigned int* __restrict__ bar, int slot, unsigned int nb, volatile int* smem_abort,
    unsigned int* __restrict__ d_abort = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        int ab = 0;
        if (__hip_atomic_load(&bar[48], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != 0u) {
            ab = 1;
        } else {
            const unsigned int prev = __hip_atomic_load(&bar[slot + 1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            const unsigned int next = prev ^ 1u;
            const unsigned int old = __hip_atomic_fetch_add(&bar[slot], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (old + 1u == nb) {
                __hip_atomic_store(&bar[slot], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&bar[slot + 1], next, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                const unsigned long long t0 = exact_clock_ns();
                while (__hip_atomic_load(&bar[slot + 1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == prev) {
                    if (__hip_atomic_load(&bar[48], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != 0u) {
                        ab = 1;
                        break;
                    }
                    if (exact_clock_ns() - t0 > 150000000ull) {
                        __hip_atomic_store(&bar[48], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                        if (d_abort != nullptr) {
                            __hip_atomic_store(d_abort, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                        }
                        ab = 1;
                        break;
                    }
                    __builtin_amdgcn_s_sleep(1);
                }
            }
        }
        *smem_abort = ab;
    }
    __syncthreads();
    const bool ok = (*smem_abort == 0);
    __threadfence();
    __syncthreads();
    return ok;
#else
    (void) bar; (void) slot; (void) nb; (void) smem_abort; (void) d_abort;
    return true;
#endif
}

// Fast grid barrier for STRATA_GR_EXACT_PERSIST=3: drains stores without L1 flush before __syncthreads(),
// uses relaxed atomic polling (zero buffer_wbinvl1_vol in spin loop), and executes one agent acquire fence
// after waking (zero second __syncthreads()).
__device__ __forceinline__ bool grid_sync_fast(
    unsigned int* __restrict__ bar, int slot, unsigned int nb, volatile int* smem_abort,
    unsigned int* __restrict__ d_abort = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx906__) || defined(__GFX9__)
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#elif defined(__GFX10__) || defined(__GFX11__)
    asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt_vscnt null, 0" ::: "memory");
#else
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#endif
    __syncthreads();
    if (threadIdx.x == 0) {
        int ab = 0;
        if (__hip_atomic_load(&bar[48], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) {
            ab = 1;
        } else {
            const unsigned int prev = __hip_atomic_load(&bar[slot + 1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const unsigned int next = prev ^ 1u;
            const unsigned int old = __hip_atomic_fetch_add(&bar[slot], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (old + 1u == nb) {
                __hip_atomic_store(&bar[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&bar[slot + 1], next, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                const unsigned long long t0 = exact_clock_ns();
                unsigned int iter = 0;
                while (__hip_atomic_load(&bar[slot + 1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == prev) {
                    if ((iter & 15u) == 15u) {
                        if (__hip_atomic_load(&bar[48], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) {
                            ab = 1;
                            break;
                        }
                        if (exact_clock_ns() - t0 > 150000000ull) {
                            __hip_atomic_store(&bar[48], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                            if (d_abort != nullptr) {
                                __hip_atomic_store(d_abort, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                            }
                            ab = 1;
                            break;
                        }
                    }
                    ++iter;
                    __builtin_amdgcn_s_sleep(1);
                }
            }
        }
        *smem_abort = ab;
    }
    __syncthreads();
    const bool ok = (*smem_abort == 0);
    if (ok) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    return ok;
#else
    (void) bar; (void) slot; (void) nb; (void) smem_abort; (void) d_abort;
    return true;
#endif
}

__device__ __forceinline__ uint4 ntload_slc(const uint4* __restrict__ p) {
#if defined(__HIP_DEVICE_COMPILE__)
    typedef unsigned int v3_u32x4 __attribute__((ext_vector_type(4)));
    const v3_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const v3_u32x4*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
#else
    return __ldg(p);
#endif
}

// Fast grid barrier for STRATA_GR_EXACT_PERSIST=4: direct __shared__ int s_abort (no generic flat pointer),
// agent release fence + __syncthreads(), relaxed atomic polling (zero buffer_wbinvl1_vol in spin loop),
// and a single agent acquire fence + __syncthreads() after wake.
__device__ __forceinline__ bool grid_sync_fast_v3(
    unsigned int* __restrict__ bar, int slot, unsigned int nb,
    unsigned int* __restrict__ d_abort = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ int s_abort;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0) {
        int ab = 0;
        if (__hip_atomic_load(&bar[48], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) {
            ab = 1;
        } else {
            const unsigned int prev = __hip_atomic_load(&bar[slot + 1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const unsigned int next = prev ^ 1u;
            const unsigned int old = __hip_atomic_fetch_add(&bar[slot], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (old + 1u == nb) {
                __hip_atomic_store(&bar[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&bar[slot + 1], next, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                const unsigned long long t0 = exact_clock_ns();
                unsigned int iter = 0;
                while (__hip_atomic_load(&bar[slot + 1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == prev) {
                    if ((iter & 15u) == 15u) {
                        if (__hip_atomic_load(&bar[48], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) {
                            ab = 1;
                            break;
                        }
                        if (exact_clock_ns() - t0 > 150000000ull) {
                            __hip_atomic_store(&bar[48], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                            if (d_abort != nullptr) {
                                __hip_atomic_store(d_abort, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                            }
                            ab = 1;
                            break;
                        }
                    }
                    ++iter;
                    __builtin_amdgcn_s_sleep(1);
                }
            }
        }
        s_abort = ab;
    }
    __syncthreads();
    const bool ok = (s_abort == 0);
    if (ok) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        __syncthreads();
    }
    return ok;
#else
    (void) bar; (void) slot; (void) nb; (void) d_abort;
    return true;
#endif
}

// RDNA2 / v4 fast grid barrier: uses __shared__ int s_abort (no flat pointer), agent release fence + __syncthreads(),
// relaxed atomic polling, and __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent") on wake without a 3rd __syncthreads().
__device__ __forceinline__ bool grid_sync_fast_rdna2(
    unsigned int* __restrict__ bar, int slot, unsigned int nb,
    unsigned int* __restrict__ d_abort = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ int s_abort;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0) {
        int ab = 0;
        if (__hip_atomic_load(&bar[48], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) {
            ab = 1;
        } else {
            const unsigned int prev = __hip_atomic_load(&bar[slot + 1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const unsigned int next = prev ^ 1u;
            const unsigned int old = __hip_atomic_fetch_add(&bar[slot], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (old + 1u == nb) {
                __hip_atomic_store(&bar[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&bar[slot + 1], next, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                const unsigned long long t0 = exact_clock_ns();
                unsigned int iter = 0;
                while (__hip_atomic_load(&bar[slot + 1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == prev) {
                    if ((iter & 15u) == 15u) {
                        if (__hip_atomic_load(&bar[48], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) {
                            ab = 1;
                            break;
                        }
                        if (exact_clock_ns() - t0 > 150000000ull) {
                            __hip_atomic_store(&bar[48], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                            if (d_abort != nullptr) {
                                __hip_atomic_store(d_abort, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                            }
                            ab = 1;
                            break;
                        }
                    }
                    ++iter;
                    __builtin_amdgcn_s_sleep(1);
                }
            }
        }
        s_abort = ab;
    }
    __syncthreads();
    const bool ok = (s_abort == 0);
    if (ok) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    return ok;
#else
    (void) bar; (void) slot; (void) nb; (void) d_abort;
    return true;
#endif
}

__device__ __forceinline__ void store_q8_1_warp(
    uint8_t* __restrict__ q8_mixed, int tok, int grp_idx, int lane, float v) {
    const float amax = warp_max(fabsf(v));
    const float sum = warp_sum(v);
    const float d = q8_1_finite(q81_div(amax, 127.0f));
    const int8_t qv = q8_1_quant(v, d, amax);
    const uint32_t b0 = (uint32_t) (uint8_t) qv;
    const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
    const uint32_t p16 = b0 | (b1 << 8);
    const uint32_t p16_hi = __shfl_xor_sync(0xffffffffu, p16, 2);
    const uint32_t p32 = p16 | (p16_hi << 16);
    GrQ81* y = reinterpret_cast<GrQ81*>(q8_mixed + (size_t) tok * GrContig::q8_stride) + grp_idx;
    if ((lane & 3) == 0) {
        reinterpret_cast<uint32_t*>(y->qs)[lane >> 2] = p32;
    }
    if (lane == 0) {
        y->ds = q8_1_ds(d, sum);
    }
}

template <bool WRITE_ROUT>
__device__ __forceinline__ void gr_norm_split_v3_block(
    const GrContig& c, int tok, int stream_c, int tid,
    float (&part)[WARPS], float& s_rs) {
    const int lane = tid & 31, warp = tid >> 5;
    float* __restrict__ xn = c.xn + (size_t) tok * D;
    constexpr int KS = (N + THREADS * 4 - 1) / (THREADS * 4);
    float4 r[KS], g[KS], b[KS];
    bool ok[KS];
    int k0 = 0;
    if (tid < THREADS) {
        const float gw = c.apply ? 2.0f * sigmoidf_(c.inj_prev[(size_t) tok * HC + stream_c] / (float) HC) : 0.0f;
        const float* __restrict__ R_tok = c.R + (size_t) tok * D;
        const float* __restrict__ bo_tok = c.apply ? (c.bo_prev + (size_t) tok * N) : nullptr;
        k0 = (stream_c * N - 4 * tid + THREADS * 4 - 1) / (THREADS * 4);
        if (k0 < 0) k0 = 0;
#pragma unroll
        for (int j = 0; j < KS; ++j) {
            const int i = tid * 4 + (k0 + j) * THREADS * 4;
            ok[j] = i < (stream_c + 1) * N;
            if (ok[j]) {
                r[j] = *reinterpret_cast<const float4*>(R_tok + i);
                g[j] = *reinterpret_cast<const float4*>(c.w_norm + i);
                if (c.apply) {
                    b[j] = *reinterpret_cast<const float4*>(bo_tok + (i - stream_c * N));
                }
            }
        }
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < KS; ++j) {
            if (ok[j]) {
                if (c.apply) {
                    r[j].x = fmaf(b[j].x, gw, r[j].x);
                    r[j].y = fmaf(b[j].y, gw, r[j].y);
                    r[j].z = fmaf(b[j].z, gw, r[j].z);
                    r[j].w = fmaf(b[j].w, gw, r[j].w);
                    if constexpr (WRITE_ROUT) {
                        float* __restrict__ R_out_tok = c.R_out + (size_t) tok * D;
                        *reinterpret_cast<float4*>(R_out_tok + tid * 4 + (k0 + j) * THREADS * 4) = r[j];
                    }
                }
                const float sq = r[j].x * r[j].x + r[j].y * r[j].y + r[j].z * r[j].z + r[j].w * r[j].w;
                ss += sq;
                r[j] = make_float4(r[j].x * g[j].x, r[j].y * g[j].y, r[j].z * g[j].z, r[j].w * g[j].w);
            }
        }
        const float v = warp_sum(ss);
        if (lane == 0) part[warp] = v;
    }
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w];
        s_rs = rsqrtf(s / (float) N + c.eps);
        c.rs[(size_t) tok * HC + stream_c] = s_rs;
    }
    __syncthreads();
    if (tid < THREADS) {
        const float rs = s_rs;
#pragma unroll
        for (int j = 0; j < KS; ++j) {
            if (ok[j]) {
                *reinterpret_cast<float4*>(xn + tid * 4 + (k0 + j) * THREADS * 4) =
                    make_float4(r[j].x * rs, r[j].y * rs, r[j].z * rs, r[j].w * rs);
            }
        }
    }
}

template <bool WRITE_ROUT = true>
__global__ void __launch_bounds__(THREADS, 4) gr_norm_split_v3_kernel(GrContig c) {
    __shared__ float part[WARPS];
    __shared__ float s_rs;
    gr_norm_split_v3_block<WRITE_ROUT>(c, (int) blockIdx.x, (int) blockIdx.y, (int) threadIdx.x, part, s_rs);
}

constexpr int EXACT_H_TILE_V3 = 512;
constexpr int EXACT_H4_V3 = EXACT_H_TILE_V3 / 4;  // 128

template <int T>
constexpr int exact_nslots_v3() {
    return ((T <= 2) && (LR + HC > 300)) ? 6 : 5;
}

template <int T, int BTHREADS, int NSLOTS>
__device__ __forceinline__ void gr_down_v3_body(
    const GrContig& c, float4 (&down_lds)[2][T][EXACT_H4_V3], int b, int nb, int tid) {
    constexpr int H_TILES = D / EXACT_H_TILE_V3;
    constexpr int NW = exact_nw_per_slot<T>();
    constexpr int MAX_KT = (T + NW - 1) / NW;
    static_assert(D % EXACT_H_TILE_V3 == 0 && EXACT_H_TILE_V3 == 2 * 32 * 8, "v3 down tile geometry");
    static_assert(NSLOTS * NW <= BTHREADS / 32, "v3 down row slots fit block subwarps");
    static_assert(MAX_KT >= 1 && MAX_KT <= 3, "v3 down supports T = 1..8");
    static_assert(T * EXACT_H4_V3 <= 2 * BTHREADS, "v3 down staging uses <= 2 loads per thread");

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = warp / NW;
    const int tg = warp - slot * NW;
    const bool slot_warp = slot < NSLOTS;
    const int nrows_total = (c.w_inject != nullptr) ? (LR + HC) : LR;
    const float4* __restrict__ src4 = reinterpret_cast<const float4*>(c.xn);

    auto lds_idx = [](int s4) -> int {
        return ((s4 & 1) << 6) | ((s4 >> 1) ^ ((s4 & 1) << 2));
    };

    for (int slot_base = 0; slot_base * nb < nrows_total; slot_base += NSLOTS) {
        if (slot_base > 0) __syncthreads();
        const int row = (slot_base + slot) * nb + b;
        const bool active_row = slot_warp && (row < nrows_total);
        const uint16_t* __restrict__ wrow = active_row
            ? ((row < LR) ? (c.w_down + (size_t) row * D)
                          : (c.w_inject + (size_t) (row - LR) * D))
            : nullptr;
        const uint4* __restrict__ w4_row = active_row ? reinterpret_cast<const uint4*>(wrow) : nullptr;

        float acc0 = 0.0f;
        [[maybe_unused]] float acc1 = 0.0f;
        [[maybe_unused]] float acc2 = 0.0f;

        uint4 w_cur0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 w_cur1 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (T <= 4) {
            if (tid < T * EXACT_H4_V3) {
                const int k = tid >> 7;
                const int s4 = tid & 127;
                down_lds[0][k][lds_idx(s4)] = __ldg(&src4[(unsigned) k * (unsigned) (D / 4) + (unsigned) s4]);
            }
            if (active_row) {
                w_cur0 = ntload_slc(w4_row + lane);
                w_cur1 = ntload_slc(w4_row + lane + 32);
            }
        } else {
            const int k0 = tid >> 7;
            const int s4_0 = tid & 127;
            const float4 v0 = __ldg(&src4[(unsigned) k0 * (unsigned) (D / 4) + (unsigned) s4_0]);
            const int i1 = tid + BTHREADS;
            float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i1 < T * EXACT_H4_V3) {
                const int k1 = i1 >> 7;
                const int s4_1 = i1 & 127;
                v1 = __ldg(&src4[(unsigned) k1 * (unsigned) (D / 4) + (unsigned) s4_1]);
            }
            if (active_row) {
                w_cur0 = ntload_slc(w4_row + lane);
                w_cur1 = ntload_slc(w4_row + lane + 32);
            }
            down_lds[0][k0][lds_idx(s4_0)] = v0;
            if (i1 < T * EXACT_H4_V3) {
                const int k1 = i1 >> 7;
                const int s4_1 = i1 & 127;
                down_lds[0][k1][lds_idx(s4_1)] = v1;
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int h = 0; h < H_TILES; ++h) {
            const int cur = h & 1;
            const bool has_next = (h + 1 < H_TILES);
            float4 xn_nxt0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            [[maybe_unused]] float4 xn_nxt1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint4 w_nxt0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 w_nxt1 = make_uint4(0u, 0u, 0u, 0u);

            if (has_next) {
                const unsigned nxt_base4 = (unsigned) (h + 1) * (unsigned) EXACT_H4_V3;
                if constexpr (T <= 4) {
                    if (tid < T * EXACT_H4_V3) {
                        const unsigned k = (unsigned) (tid >> 7);
                        const unsigned s4 = (unsigned) (tid & 127);
                        xn_nxt0 = __ldg(&src4[k * (unsigned) (D / 4) + nxt_base4 + s4]);
                    }
                } else {
                    const unsigned k0 = (unsigned) (tid >> 7);
                    const unsigned s4_0 = (unsigned) (tid & 127);
                    xn_nxt0 = __ldg(&src4[k0 * (unsigned) (D / 4) + nxt_base4 + s4_0]);
                    const int i1 = tid + BTHREADS;
                    if (i1 < T * EXACT_H4_V3) {
                        const unsigned k1 = (unsigned) (i1 >> 7);
                        const unsigned s4_1 = (unsigned) (i1 & 127);
                        xn_nxt1 = __ldg(&src4[k1 * (unsigned) (D / 4) + nxt_base4 + s4_1]);
                    }
                }
                if (active_row) {
                    const uint4* __restrict__ w4_nxt = w4_row + (size_t) (h + 1) * (EXACT_H_TILE_V3 / 8);
                    w_nxt0 = ntload_slc(w4_nxt + lane);
                    w_nxt1 = ntload_slc(w4_nxt + lane + 32);
                }
            }

            if (active_row) {
                const int j0 = lane;
                const int j1 = lane + 32;
                {
                    const Bf16x8 wu = unpack8(w_cur0);
                    if (tg < T) {
                        const float4* lk = down_lds[cur][tg];
                        acc0 += dot8u(wu, lk[j0], lk[64 + (j0 ^ 4)]);
                    }
                    if constexpr (MAX_KT >= 2) {
                        if (tg + NW < T) {
                            const float4* lk = down_lds[cur][tg + NW];
                            acc1 += dot8u(wu, lk[j0], lk[64 + (j0 ^ 4)]);
                        }
                    }
                    if constexpr (MAX_KT >= 3) {
                        if (tg + 2 * NW < T) {
                            const float4* lk = down_lds[cur][tg + 2 * NW];
                            acc2 += dot8u(wu, lk[j0], lk[64 + (j0 ^ 4)]);
                        }
                    }
                }
                {
                    const Bf16x8 wu = unpack8(w_cur1);
                    if (tg < T) {
                        const float4* lk = down_lds[cur][tg];
                        acc0 += dot8u(wu, lk[j1], lk[64 + (j1 ^ 4)]);
                    }
                    if constexpr (MAX_KT >= 2) {
                        if (tg + NW < T) {
                            const float4* lk = down_lds[cur][tg + NW];
                            acc1 += dot8u(wu, lk[j1], lk[64 + (j1 ^ 4)]);
                        }
                    }
                    if constexpr (MAX_KT >= 3) {
                        if (tg + 2 * NW < T) {
                            const float4* lk = down_lds[cur][tg + 2 * NW];
                            acc2 += dot8u(wu, lk[j1], lk[64 + (j1 ^ 4)]);
                        }
                    }
                }
            }

            if (has_next) {
                if constexpr (T <= 4) {
                    if (tid < T * EXACT_H4_V3) {
                        const int k = tid >> 7;
                        const int s4 = tid & 127;
                        down_lds[cur ^ 1][k][lds_idx(s4)] = xn_nxt0;
                    }
                } else {
                    const int k0 = tid >> 7;
                    const int s4_0 = tid & 127;
                    down_lds[cur ^ 1][k0][lds_idx(s4_0)] = xn_nxt0;
                    const int i1 = tid + BTHREADS;
                    if (i1 < T * EXACT_H4_V3) {
                        const int k1 = i1 >> 7;
                        const int s4_1 = i1 & 127;
                        down_lds[cur ^ 1][k1][lds_idx(s4_1)] = xn_nxt1;
                    }
                }
                w_cur0 = w_nxt0;
                w_cur1 = w_nxt1;
                __syncthreads();
            }
        }

        if (active_row) {
            auto finish_token = [&](int k, float acc) {
                const float sum = warp_sum(acc);
                if (lane == 0) {
                    if (row < LR) {
                        const float x = sum / (float) HC;
                        c.lo[(size_t) k * LR + row] = x / (1.0f + __expf(-x));
                    } else {
                        c.inject_out[(size_t) k * HC + (row - LR)] = sum;
                    }
                }
            };
            if (tg < T) finish_token(tg, acc0);
            if constexpr (MAX_KT >= 2) {
                if (tg + NW < T) finish_token(tg + NW, acc1);
            }
            if constexpr (MAX_KT >= 3) {
                if (tg + 2 * NW < T) finish_token(tg + 2 * NW, acc2);
            }
        }
    }
}

template <int TM>
__device__ __forceinline__ float gr_up_v3_eval_k(
    const Bf16x8& wu0, const Bf16x8& wu1, const Bf16x8& wu2, const Bf16x8& wu3,
    const uint4 (&wt)[TM > 0 ? TM : 1], const float4* __restrict__ l4, int j) {
    float p0 = dot8u(wu0, l4[2 * j], l4[2 * j + 1]);
    if constexpr (TM >= 1) p0 += dot8u(unpack8(wt[0]), l4[2 * (32 + j)], l4[2 * (32 + j) + 1]);
    float p2 = dot8u(wu2, l4[2 * (j + 16)], l4[2 * (j + 16) + 1]);
    if constexpr (TM >= 3) p2 += dot8u(unpack8(wt[2]), l4[2 * (48 + j)], l4[2 * (48 + j) + 1]);
    const float s02 = p0 + p2;
    float p1 = dot8u(wu1, l4[2 * (j + 8)], l4[2 * (j + 8) + 1]);
    if constexpr (TM >= 2) p1 += dot8u(unpack8(wt[1]), l4[2 * (40 + j)], l4[2 * (40 + j) + 1]);
    float p3 = dot8u(wu3, l4[2 * (j + 24)], l4[2 * (j + 24) + 1]);
    if constexpr (TM >= 4) p3 += dot8u(unpack8(wt[3]), l4[2 * (56 + j)], l4[2 * (56 + j) + 1]);
    return xor8(s02 + (p1 + p3));
}

template <int TM>
__device__ __forceinline__ float gr_up_v3_eval_t1(
    const uint4 (&w)[4], const uint4 (&wt)[TM > 0 ? TM : 1],
    const float4* __restrict__ l4, int j) {
    float p0 = dot8u(unpack8(w[0]), l4[2 * j], l4[2 * j + 1]);
    if constexpr (TM >= 1) p0 += dot8u(unpack8(wt[0]), l4[2 * (32 + j)], l4[2 * (32 + j) + 1]);
    float p2 = dot8u(unpack8(w[2]), l4[2 * (j + 16)], l4[2 * (j + 16) + 1]);
    if constexpr (TM >= 3) p2 += dot8u(unpack8(wt[2]), l4[2 * (48 + j)], l4[2 * (48 + j) + 1]);
    const float s02 = p0 + p2;
    float p1 = dot8u(unpack8(w[1]), l4[2 * (j + 8)], l4[2 * (j + 8) + 1]);
    if constexpr (TM >= 2) p1 += dot8u(unpack8(wt[1]), l4[2 * (40 + j)], l4[2 * (40 + j) + 1]);
    float p3 = dot8u(unpack8(w[3]), l4[2 * (j + 24)], l4[2 * (j + 24) + 1]);
    if constexpr (TM >= 4) p3 += dot8u(unpack8(wt[3]), l4[2 * (56 + j)], l4[2 * (56 + j) + 1]);
    return xor8(s02 + (p1 + p3));
}

template <int TM>
__device__ __forceinline__ float gr_up_v3_eval_t1_lowvgpr(
    const uint4 (&w)[4], const uint4 (&wt)[TM > 0 ? TM : 1],
    const float4* __restrict__ l4, int j) {
    float p0 = dot8u(unpack8(w[0]), l4[2 * j], l4[2 * j + 1]);
    if constexpr (TM >= 1) p0 += dot8u(unpack8(wt[0]), l4[2 * (32 + j)], l4[2 * (32 + j) + 1]);
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(p0));
#endif
    float p2 = dot8u(unpack8(w[2]), l4[2 * (j + 16)], l4[2 * (j + 16) + 1]);
    if constexpr (TM >= 3) p2 += dot8u(unpack8(wt[2]), l4[2 * (48 + j)], l4[2 * (48 + j) + 1]);
    float s02 = p0 + p2;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(s02));
#endif
    float p1 = dot8u(unpack8(w[1]), l4[2 * (j + 8)], l4[2 * (j + 8) + 1]);
    if constexpr (TM >= 2) p1 += dot8u(unpack8(wt[1]), l4[2 * (40 + j)], l4[2 * (40 + j) + 1]);
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(p1));
#endif
    float p3 = dot8u(unpack8(w[3]), l4[2 * (j + 24)], l4[2 * (j + 24) + 1]);
    if constexpr (TM >= 4) p3 += dot8u(unpack8(wt[3]), l4[2 * (56 + j)], l4[2 * (56 + j) + 1]);
    return xor8(s02 + (p1 + p3));
}

template <int T, int TM>
__device__ __forceinline__ float gr_up_v3_eval_all(
    const uint4 (&w)[4], const uint4 (&wt)[TM > 0 ? TM : 1],
    const float (&lo)[T][LR], int j) {
    if constexpr (T == 1) {
        const float4* __restrict__ l4 = reinterpret_cast<const float4*>(lo[0]);
        const float s = gr_up_v3_eval_t1<TM>(w, wt, l4, j);
        return (j == 0) ? s : 0.0f;
    } else {
        const Bf16x8 wu0 = unpack8(w[0]);
        const Bf16x8 wu1 = unpack8(w[1]);
        const Bf16x8 wu2 = unpack8(w[2]);
        const Bf16x8 wu3 = unpack8(w[3]);
        float mine = 0.0f;
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const float4* __restrict__ l4 = reinterpret_cast<const float4*>(lo[k]);
            const float s = gr_up_v3_eval_k<TM>(wu0, wu1, wu2, wu3, wt, l4, j);
            if (j == k) mine = s;
        }
        return mine;
    }
}

template <int T>
union ExactPersistV3Smem {
    struct {
        float part[WARPS];
        float s_rs;
    } norm;
    __align__(16) float4 down_lds[2][T][EXACT_H4_V3];
    struct {
        __align__(16) float lo[T][LR];
        float g[T][HC][32];
    } up;
};

#if defined(__gfx906__)
#define STRATA_GR_V3_WPE(n) __attribute__((amdgpu_waves_per_eu(n)))
#else
#define STRATA_GR_V3_WPE(n)
#endif

template <int T>
__global__ void
STRATA_GR_V3_WPE(2)
__launch_bounds__(512, 1)
gr_exact_persist_v3_kernel(GrContig c, unsigned int* __restrict__ bar,
                           unsigned int* __restrict__ d_abort = nullptr) {
    static_assert(T >= 1 && T <= kFusedGrMaxT, "exact persist v3 supports T = 1..8");
    static_assert(sizeof(ExactPersistV3Smem<T>) <= 32768, "ExactPersistV3Smem must fit <= 32 KB LDS");
    if constexpr (kExactPersistV3ShapeOk) {
        constexpr int NB_V3 = 60;
        constexpr int TM = (LR / 8 - 32) / 8;
        constexpr int REM_Q8 = (N / 32) - NB_V3;
        constexpr int kTailBarBase = (REM_Q8 <= 16) ? 32 : 24;
        static_assert(REM_Q8 >= 0 && kTailBarBase + REM_Q8 <= 48,
                      "tail barrier counters must not collide with bar[0..1], bar[16..17], or bar[48]");

        __shared__ ExactPersistV3Smem<T> smem;
        const int tid = (int) threadIdx.x;
        const int b = (int) blockIdx.x;
        const int nb = (int) gridDim.x;

        // Phase A: exact 256-thread split norm with all float4 loads batched before FMAs.
        if (b < HC * T) {
            gr_norm_split_v3_block<true>(c, b / HC, b % HC, tid, smem.norm.part, smem.norm.s_rs);
        }
        if (!grid_sync_fast_v3(bar, 0, (unsigned) nb, d_abort)) return;

        // Phase B: 512-float double-buffered LDS down + inject with software-pipelined xn & glc/slc weights.
        gr_down_v3_body<T, 512, exact_nslots_v3<T>()>(c, smem.down_lds, b, nb, tid);
        if (!grid_sync_fast_v3(bar, 16, (unsigned) nb, d_abort)) return;

        // Phase C: 60 blocks own 32-col groups 0..59 (2 full 64-group passes);
        // leftover groups 60..N/32-1 split into 8-col quarters without a global barrier.
        {
            const int grp = tid >> 3;
            const int j = tid & 7;
            const int d0 = b * 32;

            if constexpr (LR == 256) {
                if (tid < T * (LR / 4)) {
                    const int k = tid >> 6;
                    const int off4 = tid & 63;
                    *reinterpret_cast<float4*>(&smem.up.lo[k][off4 * 4]) =
                        *reinterpret_cast<const float4*>(c.lo + (unsigned) k * (unsigned) LR + (unsigned) (off4 * 4));
                }
            } else {
                for (int idx = tid; idx < T * (LR / 4); idx += 512) {
                    const int k = idx / (LR / 4);
                    const int off4 = idx - k * (LR / 4);
                    *reinterpret_cast<float4*>(&smem.up.lo[k][off4 * 4]) =
                        *reinterpret_cast<const float4*>(c.lo + (unsigned) k * (unsigned) LR + (unsigned) (off4 * 4));
                }
            }

            const int sc0 = grp >> 5;
            const int dd = grp & 31;
            const int i0 = sc0 * N + d0 + dd;
            const int sc1 = 2 + sc0;
            const int i1 = sc1 * N + d0 + dd;

            uint4 w_cur[4];
            [[maybe_unused]] uint4 wt_cur[TM > 0 ? TM : 1];
            {
                const uint4* __restrict__ w4_0 = reinterpret_cast<const uint4*>(c.w_up + (size_t) i0 * LR);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    w_cur[q] = ntload_slc(w4_0 + j + 8 * q);
                }
                if constexpr (TM > 0) {
#pragma unroll
                    for (int m = 0; m < TM; ++m) {
                        wt_cur[m] = ntload_slc(w4_0 + 32 + 8 * m + j);
                    }
                }
            }
            const float x_cur = (j < T) ? __ldg(&c.xn[(unsigned) (j * D + i0)]) : 0.0f;
            __syncthreads();

            uint4 w_nxt[4];
            [[maybe_unused]] uint4 wt_nxt[TM > 0 ? TM : 1];
            float x_nxt = 0.0f;

            // Pass 0 (streams 0..1) overlapped with Pass 1 weight + xn prefetch.
            {
                float mine0 = 0.0f;
                if constexpr (T == 1) {
                    x_nxt = (j < T) ? __ldg(&c.xn[(unsigned) (j * D + i1)]) : 0.0f;
                    const uint4* __restrict__ w4_1 = reinterpret_cast<const uint4*>(c.w_up + (size_t) i1 * LR);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        w_nxt[q] = ntload_slc(w4_1 + j + 8 * q);
                    }
                    if constexpr (TM > 0) {
#pragma unroll
                        for (int m = 0; m < TM; ++m) {
                            wt_nxt[m] = ntload_slc(w4_1 + 32 + 8 * m + j);
                        }
                    }
                    const float4* __restrict__ l4 = reinterpret_cast<const float4*>(smem.up.lo[0]);
                    const float s = gr_up_v3_eval_t1<TM>(w_cur, wt_cur, l4, j);
                    if (j == 0) mine0 = s;
                } else {
                    const Bf16x8 wu0 = unpack8(w_cur[0]);
                    const Bf16x8 wu1 = unpack8(w_cur[1]);
                    const Bf16x8 wu2 = unpack8(w_cur[2]);
                    const Bf16x8 wu3 = unpack8(w_cur[3]);
                    x_nxt = (j < T) ? __ldg(&c.xn[(unsigned) (j * D + i1)]) : 0.0f;
                    const uint4* __restrict__ w4_1 = reinterpret_cast<const uint4*>(c.w_up + (size_t) i1 * LR);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        w_nxt[q] = ntload_slc(w4_1 + j + 8 * q);
                    }
                    if constexpr (TM > 0) {
#pragma unroll
                        for (int m = 0; m < TM; ++m) {
                            wt_nxt[m] = ntload_slc(w4_1 + 32 + 8 * m + j);
                        }
                    }
#pragma unroll 1
                    for (int k = 0; k < T; ++k) {
                        const float4* __restrict__ l4 = reinterpret_cast<const float4*>(smem.up.lo[k]);
                        const float s = gr_up_v3_eval_k<TM>(wu0, wu1, wu2, wu3, wt_cur, l4, j);
                        if (j == k) mine0 = s;
                    }
                }
                if (j < T) {
                    smem.up.g[j][sc0][dd] = x_cur * sigmoidf_(mine0);
                }
            }

            // Pass 1 (streams 2..3).
            {
                const float mine1 = gr_up_v3_eval_all<T, TM>(w_nxt, wt_nxt, smem.up.lo, j);
                if (j < T) {
                    smem.up.g[j][sc1][dd] = x_nxt * sigmoidf_(mine1);
                }
            }
            __syncthreads();

            {
                const int warp = tid >> 5;
                const int lane = tid & 31;
                if (warp < T) {
                    float s = 0.0f;
#pragma unroll
                    for (int sc = 0; sc < HC; ++sc) s += smem.up.g[warp][sc][lane];
                    const float v = s / (float) HC;
                    c.mixed[(size_t) warp * N + (unsigned) (d0 + lane)] = v;
                    if (c.q8_mixed != nullptr) {
                        store_q8_1_warp(c.q8_mixed, warp, b, lane, v);
                    }
                }
            }

            // Leftover q8_1 groups (60..N/32-1) split into 8-col quarters across blocks without a global barrier.
            if constexpr (REM_Q8 > 0) {
                for (int qidx = b; qidx < REM_Q8 * 4; qidx += NB_V3) {
                    const int g_tail = qidx >> 2;
                    const int qtr = qidx & 3;
                    const int grp_idx = NB_V3 + g_tail;
                    const int col0 = grp_idx * 32 + qtr * 8;
                    const int t_sc = grp >> 3;
                    const int t_dd = grp & 7;

                    uint4 w_t[4];
                    [[maybe_unused]] uint4 wt_t[TM > 0 ? TM : 1];
                    float x_t = 0.0f;
                    if (grp < 32) {
                        const int t_i = t_sc * N + col0 + t_dd;
                        const uint4* __restrict__ w4_t = reinterpret_cast<const uint4*>(c.w_up + (size_t) t_i * LR);
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            w_t[q] = ntload_slc(w4_t + j + 8 * q);
                        }
                        if constexpr (TM > 0) {
#pragma unroll
                            for (int m = 0; m < TM; ++m) {
                                wt_t[m] = ntload_slc(w4_t + 32 + 8 * m + j);
                            }
                        }
                        x_t = (j < T) ? __ldg(&c.xn[(unsigned) (j * D + t_i)]) : 0.0f;
                    }
                    __syncthreads();

                    if (grp < 32) {
                        const float mine_t = gr_up_v3_eval_all<T, TM>(w_t, wt_t, smem.up.lo, j);
                        if (j < T) {
                            smem.up.g[j][t_sc][t_dd] = x_t * sigmoidf_(mine_t);
                        }
                    }
                    __syncthreads();

                    if (tid < T * 8) {
                        const int k = tid >> 3;
                        const int col_dd = tid & 7;
                        float s = 0.0f;
#pragma unroll
                        for (int sc = 0; sc < HC; ++sc) s += smem.up.g[k][sc][col_dd];
                        c.mixed[(size_t) k * N + (unsigned) (col0 + col_dd)] = s / (float) HC;
                    }

                    if (c.q8_mixed != nullptr) {
                        __shared__ int s_last;
                        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                        __syncthreads();
                        if (tid == 0) {
                            const unsigned int old = __hip_atomic_fetch_add(
                                &bar[kTailBarBase + g_tail], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                            const int last = (old == 3u) ? 1 : 0;
                            if (last != 0) {
                                __hip_atomic_store(&bar[kTailBarBase + g_tail], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                            }
                            s_last = last;
                        }
                        __syncthreads();
                        if (s_last != 0) {
                            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                            __syncthreads();
                            const int warp = tid >> 5;
                            const int lane = tid & 31;
                            if (warp < T) {
                                const float xi = *reinterpret_cast<const volatile float*>(
                                    c.mixed + (size_t) warp * N + (unsigned) (grp_idx * 32 + lane));
                                store_q8_1_warp(c.q8_mixed, warp, grp_idx, lane, xi);
                            }
                        }
                    }
                }
            }
        }
    } else {
        (void) c;
        (void) bar;
        (void) d_abort;
    }
}

// ---- Wave64 v4 (STRATA_GR_EXACT_PERSIST_W64=1: 3-kernel zero-barrier; =2: NB=64 WG=256 persistent) ----
template <int T>
__device__ __forceinline__ void gr_down_exact_w64_v4_row(
    const GrContig& c, int row, int hw, int lane) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(T >= 1 && T <= kFusedGrMaxT, "w64 v4 down supports T = 1..8");
    constexpr int NQ = (D / 8 / 32 > 0) ? (D / 8 / 32) : 1;
    static_assert(!kExactW64V4ShapeOk || (NQ == 32 && (NQ % 4) == 0 && HC == 4 && LR == 256 && N == 2048),
                  "w64 v4 down geometry");
    if constexpr (kExactW64V4ShapeOk) {
        const bool is_inj = (row >= LR);
        const uint16_t* __restrict__ wrow = is_inj
            ? (c.w_inject + (size_t) (row - LR) * D)
            : (c.w_down + (size_t) row * D);
        const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(wrow);
        const float4* __restrict__ src4 = reinterpret_cast<const float4*>(c.xn);

        if constexpr (T == 1) {
            if (hw == 0) {
                float acc = 0.0f;
                uint4 w_ring[4];
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    w_ring[s] = __ldg(w4 + lane + 32 * s);
                }
#pragma unroll 1
                for (int q0 = 0; q0 < NQ; q0 += 4) {
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const Bf16x8 wu = unpack8(w_ring[s]);
                        if (q0 + 4 < NQ) {
                            w_ring[s] = __ldg(w4 + lane + 32 * (q0 + 4 + s));
                        }
                        const int j = lane + 32 * (q0 + s);
                        const float4* __restrict__ x4 = src4 + 2 * j;
                        const float4 x0 = __ldg(x4);
                        const float4 x1 = __ldg(x4 + 1);
                        acc += dot8u(wu, x0, x1);
                    }
                }
                const float sum = warp_sum(acc);
                if (lane == 0) {
                    if (is_inj) {
                        c.inject_out[row - LR] = sum;
                    } else {
                        const float x = sum / (float) HC;
                        c.lo[row] = x / (1.0f + __expf(-x));
                    }
                }
            }
        } else {
            constexpr int MAX_KT = (T + 1) / 2;
            constexpr int P_HW = s26ts::pow2_ceil(MAX_KT);
            float acc[P_HW];
#pragma unroll
            for (int kk = 0; kk < P_HW; ++kk) acc[kk] = 0.0f;
            uint4 w_ring[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                w_ring[s] = __ldg(w4 + lane + 32 * s);
            }
#pragma unroll 1
            for (int q0 = 0; q0 < NQ; q0 += 4) {
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const Bf16x8 wu = unpack8(w_ring[s]);
                    if (q0 + 4 < NQ) {
                        w_ring[s] = __ldg(w4 + lane + 32 * (q0 + 4 + s));
                    }
                    const int j = lane + 32 * (q0 + s);
#pragma unroll
                    for (int kk = 0; kk < MAX_KT; ++kk) {
                        const int tok = 2 * kk + hw;
                        if (tok < T) {
                            const float4* __restrict__ x4 = src4 + (unsigned) (tok * (D / 4) + 2 * j);
                            const float4 x0 = __ldg(x4);
                            const float4 x1 = __ldg(x4 + 1);
                            acc[kk] += dot8u(wu, x0, x1);
#if defined(__HIP_DEVICE_COMPILE__)
                            asm volatile("" : "+v"(acc[kk]));
#endif
                        }
                    }
                }
            }
            const float sum = s26ts::tsum<P_HW>(acc, lane);
            const int tk = s26ts::tsum_token<P_HW>(lane);
            const int tok_out = 2 * tk + hw;
            const bool owner = (lane == s26ts::tsum_lane<P_HW>(tk)) && (tk < MAX_KT) && (tok_out < T);
            if (owner) {
                if (is_inj) {
                    c.inject_out[(size_t) tok_out * HC + (row - LR)] = sum;
                } else {
                    const float x = sum / (float) HC;
                    c.lo[(size_t) tok_out * LR + row] = x / (1.0f + __expf(-x));
                }
            }
        }
    } else {
        (void) c; (void) row; (void) hw; (void) lane;
    }
}

template <int T>
__global__ void
STRATA_GR_V3_WPE(3)
__launch_bounds__(64, 3)
gr_down_exact_w64_v4_kernel(GrContig c) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx906__) && !defined(__GFX9__)
    (void) c;
    return;
#else
    if constexpr (kExactW64V4ShapeOk) {
        const int row = (int) blockIdx.x;
        if (row >= LR && c.w_inject == nullptr) return;
        const int tid = (int) threadIdx.x;
        gr_down_exact_w64_v4_row<T>(c, row, tid >> 5, tid & 31);
    } else {
        (void) c;
    }
#endif
}

template <int T>
__device__ __forceinline__ void gr_up_q8_w64_v4_body(
    const GrContig& c, float (&lo)[T][LR], float (&mixed_s)[T][33], int tid, int b) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(T >= 1 && T <= kFusedGrMaxT, "w64 v4 up supports T = 1..8");
    if constexpr (kExactW64V4ShapeOk) {
        if constexpr (T <= 4) {
            if (tid < T * (LR / 4)) {
                const int k = tid >> 6;
                const int off4 = tid & 63;
                *reinterpret_cast<float4*>(&lo[k][off4 * 4]) =
                    *reinterpret_cast<const float4*>(c.lo + (unsigned) k * (unsigned) LR + (unsigned) (off4 * 4));
            }
        } else {
            for (int idx = tid; idx < T * (LR / 4); idx += 256) {
                const int k = idx >> 6;
                const int off4 = idx & 63;
                *reinterpret_cast<float4*>(&lo[k][off4 * 4]) =
                    *reinterpret_cast<const float4*>(c.lo + (unsigned) k * (unsigned) LR + (unsigned) (off4 * 4));
            }
        }

        const int grp = tid >> 3;
        const int j = tid & 7;
        const int d0 = b * 32;

        uint4 w_cur[4];
        {
            const int i0 = d0 + grp;
            const uint4* __restrict__ w4_0 = reinterpret_cast<const uint4*>(c.w_up + (size_t) i0 * LR);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                w_cur[q] = __ldg(w4_0 + j + 8 * q);
            }
        }
        float x_cur = (j < T) ? __ldg(&c.xn[(unsigned) (j * D + d0 + grp)]) : 0.0f;
        __syncthreads();

        float g_sum = 0.0f;
        const uint4 wt_dummy[1] = {make_uint4(0u, 0u, 0u, 0u)};
#pragma unroll 1
        for (int p = 0; p < HC; ++p) {
            uint4 w_nxt[4];
            float x_nxt = 0.0f;
            if (p + 1 < HC) {
                const int i_nxt = (p + 1) * N + d0 + grp;
                const uint4* __restrict__ w4_n = reinterpret_cast<const uint4*>(c.w_up + (size_t) i_nxt * LR);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    w_nxt[q] = __ldg(w4_n + j + 8 * q);
                }
                x_nxt = (j < T) ? __ldg(&c.xn[(unsigned) (j * D + i_nxt)]) : 0.0f;
            }

            float mine = 0.0f;
            if constexpr (T == 1) {
                const float4* __restrict__ l4 = reinterpret_cast<const float4*>(lo[0]);
                const float s = gr_up_v3_eval_t1_lowvgpr<0>(w_cur, wt_dummy, l4, j);
                if (j == 0) mine = s;
            } else if constexpr (T <= 4) {
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4* __restrict__ l4 = reinterpret_cast<const float4*>(lo[k]);
                    const float s = gr_up_v3_eval_t1_lowvgpr<0>(w_cur, wt_dummy, l4, j);
                    if (j == k) mine = s;
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(mine));
#endif
                }
            } else {
#pragma unroll 1
                for (int k = 0; k < T; ++k) {
                    const float4* __restrict__ l4 = reinterpret_cast<const float4*>(lo[k]);
                    const float s = gr_up_v3_eval_t1_lowvgpr<0>(w_cur, wt_dummy, l4, j);
                    if (j == k) mine = s;
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(mine));
#endif
                }
            }

            if (j < T) {
                g_sum += x_cur * sigmoidf_(mine);
            }

            if (p + 1 < HC) {
#pragma unroll
                for (int q = 0; q < 4; ++q) w_cur[q] = w_nxt[q];
                x_cur = x_nxt;
            }
        }

        if (j < T) {
            mixed_s[j][grp] = g_sum;
        }
        __syncthreads();

        const int warp = tid >> 5;
        const int lane = tid & 31;
        if (warp < T) {
            const float v = mixed_s[warp][lane] / (float) HC;
            c.mixed[(size_t) warp * N + (unsigned) (d0 + lane)] = v;
            if (c.q8_mixed != nullptr) {
                store_q8_1_warp(c.q8_mixed, warp, b, lane, v);
            }
        }
    } else {
        (void) c; (void) lo; (void) mixed_s; (void) tid; (void) b;
    }
}

template <int T>
struct ExactUpW64V4Smem {
    __align__(16) float lo[T][LR];
    float mixed_s[T][33];
};

template <int T>
__global__ void __launch_bounds__(256, 2)
gr_up_q8_w64_v4_kernel(GrContig c) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx906__) && !defined(__GFX9__)
    (void) c;
    return;
#else
    static_assert(!kExactW64V4ShapeOk || sizeof(ExactUpW64V4Smem<T>) <= 12288,
                  "ExactUpW64V4Smem must fit <= 12288 B LDS");
    if constexpr (kExactW64V4ShapeOk) {
        __shared__ ExactUpW64V4Smem<T> smem;
        gr_up_q8_w64_v4_body<T>(c, smem.lo, smem.mixed_s, (int) threadIdx.x, (int) blockIdx.x);
    } else {
        (void) c;
    }
#endif
}

template <int T>
union ExactPersistW64V4Smem {
    struct {
        float part[WARPS];
        float s_rs;
    } norm;
    struct {
        __align__(16) float lo[T][LR];
        float mixed_s[T][33];
    } up;
};

template <int T>
__global__ void __launch_bounds__(256, 2)
gr_exact_persist_w64_v4_kernel(GrContig c, unsigned int* __restrict__ bar,
                               unsigned int* __restrict__ d_abort = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx906__) && !defined(__GFX9__)
    (void) c; (void) bar; (void) d_abort;
    return;
#else
    static_assert(T >= 1 && T <= kFusedGrMaxT, "exact persist w64 v4 supports T = 1..8");
    static_assert(!kExactW64V4ShapeOk || sizeof(ExactPersistW64V4Smem<T>) <= 12288,
                  "ExactPersistW64V4Smem must fit <= 12288 B LDS");
    if constexpr (kExactW64V4ShapeOk) {
        __shared__ ExactPersistW64V4Smem<T> smem;
        const int tid = (int) threadIdx.x;
        const int b = (int) blockIdx.x;
        const int nb = (int) gridDim.x;

        // Phase A: exact 256-thread split norm.
        if (b < HC * T) {
            gr_norm_split_v3_block<true>(c, b / HC, b % HC, tid, smem.norm.part, smem.norm.s_rs);
        }
        if (!grid_sync_fast_rdna2(bar, 0, (unsigned) nb, d_abort)) return;

        // Phase B: 0-LDS L1-cached 4-deep prefetch down + inject (256 Wave64s map 1:1 to LR=256 rows).
        {
            int g_wave = b * 4 + (tid >> 6);
#if defined(__HIP_DEVICE_COMPILE__)
            g_wave = (int) __builtin_amdgcn_readfirstlane(g_wave);
#endif
            const int hw = (tid >> 5) & 1;
            const int lane = tid & 31;
            gr_down_exact_w64_v4_row<T>(c, g_wave, hw, lane);
            if (c.w_inject != nullptr && g_wave < HC) {
                gr_down_exact_w64_v4_row<T>(c, LR + g_wave, hw, lane);
            }
        }
        if (!grid_sync_fast_rdna2(bar, 16, (unsigned) nb, d_abort)) return;

        // Phase C: 64 blocks map 1:1 to all 64 q8_1 groups (0 REM_Q8 tail, 0 atomic handoff).
        gr_up_q8_w64_v4_body<T>(c, smem.up.lo, smem.up.mixed_s, tid, b);
    } else {
        (void) c; (void) bar; (void) d_abort;
    }
#endif
}

// ---- RDNA2 Wave32 Persistent v5 (STRATA_GR_EXACT_PERSIST_W32=1: NB=60, WG=256, occ>=2, target occ=4) ----
template <int T>
__device__ __forceinline__ void gr_down_exact_w32_v5_row(
    const GrContig& c, int row, int lane) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(T >= 1 && T <= kFusedGrMaxT, "w32 v5 down supports T = 1..8");
    constexpr int NQ = D / 8 / 32;
    constexpr int P = s26ts::pow2_ceil(T);
    const bool is_inj = (row >= LR);
    const uint16_t* __restrict__ wrow = is_inj
        ? (c.w_inject + (size_t) (row - LR) * D)
        : (c.w_down + (size_t) row * D);
    const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(wrow);
    const float4* __restrict__ src4 = reinterpret_cast<const float4*>(c.xn);

    float acc[P];
#pragma unroll
    for (int k = 0; k < P; ++k) acc[k] = 0.0f;

    uint4 w_cur = ntload_slc(w4 + lane);
#pragma unroll 1
    for (int q = 0; q < NQ; ++q) {
        const Bf16x8 wu = unpack8(w_cur);
        const uint4 w_nxt = (q + 1 < NQ)
            ? ntload_slc(w4 + lane + 32 * (q + 1))
            : make_uint4(0u, 0u, 0u, 0u);
        const int j = lane + 32 * q;
        if constexpr (T <= 4) {
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4* __restrict__ x4 = src4 + (unsigned) (k * (D / 4) + 2 * j);
                const float4 x0 = __ldg(x4);
                const float4 x1 = __ldg(x4 + 1);
                acc[k] += dot8u(wu, x0, x1);
            }
        } else {
#pragma unroll 2
            for (int k = 0; k < T; ++k) {
                const float4* __restrict__ x4 = src4 + (unsigned) (k * (D / 4) + 2 * j);
                const float4 x0 = __ldg(x4);
                const float4 x1 = __ldg(x4 + 1);
                acc[k] += dot8u(wu, x0, x1);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(acc[k]));
#endif
            }
        }
        w_cur = w_nxt;
    }

    const float sum = s26ts::tsum<P>(acc, lane);
    const int tk = s26ts::tsum_token<P>(lane);
    const bool owner = (lane == s26ts::tsum_lane<P>(tk)) && (tk < T);
    if (owner) {
        if (is_inj) {
            c.inject_out[(size_t) tk * HC + (row - LR)] = sum;
        } else {
            const float x = sum / (float) HC;
            c.lo[(size_t) tk * LR + row] = x / (1.0f + __expf(-x));
        }
    }
}

template <int T>
union ExactPersistW32V5Smem {
    struct {
        float part[WARPS];
        float s_rs;
    } norm;
    struct {
        __align__(16) float lo[T][LR];
        union {
            float mixed_s[T][33];
            float tail_g[T][HC][8];
        };
    } up;
};

template <int T>
__global__ void
#if defined(__gfx906__) || defined(__GFX9__)
__launch_bounds__(256, 1)
#else
__launch_bounds__(256, 4)
#endif
gr_exact_persist_w32_v5_kernel(GrContig c, unsigned int* __restrict__ bar,
                               unsigned int* __restrict__ d_abort = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) c; (void) bar; (void) d_abort;
    return;
#else
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    static_assert(T >= 1 && T <= kFusedGrMaxT, "exact persist w32 v5 supports T = 1..8");
    static_assert(LR > 256 || sizeof(ExactPersistW32V5Smem<T>) <= 12288,
                  "ExactPersistW32V5Smem must fit <= 12288 B LDS when LR <= 256");
    static_assert(!kExactPersistV3ShapeOk || sizeof(ExactPersistW32V5Smem<T>) <= 16384,
                  "ExactPersistW32V5Smem must fit <= 16 KiB LDS");
    if constexpr (kExactPersistV3ShapeOk) {
        constexpr int NB_V5 = 60;
        constexpr int TM = (LR / 8 - 32) / 8;
        constexpr int REM_Q8 = (N / 32) - NB_V5;
        constexpr int kTailBarBase = (REM_Q8 <= 16) ? 32 : 24;
        static_assert(!kExactPersistV3ShapeOk || (TM >= 0 && TM <= 4), "w32 v5 up TM");
        static_assert(!kExactPersistV3ShapeOk || (REM_Q8 >= 0 && kTailBarBase + REM_Q8 <= 48),
                      "tail barrier counters must not collide with bar[0..1], bar[16..17], or bar[48]");

        __shared__ ExactPersistW32V5Smem<T> smem;
        const int tid = (int) threadIdx.x;
        const int b = (int) blockIdx.x;
        const int nb = (int) gridDim.x;

        // Phase A: exact 256-thread split norm.
        if (b < HC * T) {
            gr_norm_split_v3_block<true>(c, b / HC, b % HC, tid, smem.norm.part, smem.norm.s_rs);
        }
        if (!grid_sync_fast_rdna2(bar, 0, (unsigned) nb, d_abort)) return;

        // Phase B: 0-LDS, 0-k-barrier strided down + inject with ntload_slc double-buffered pipelining for T=1..8.
        {
            const int sw = tid >> 5;
            const int lane = tid & 31;
            const int total_rows = (c.w_inject != nullptr) ? (LR + HC) : LR;
            for (int base_row = sw * nb + b; base_row < total_rows; base_row += nb * 8) {
                int row = base_row;
#if defined(__HIP_DEVICE_COMPILE__)
                row = (int) __builtin_amdgcn_readfirstlane(row);
#endif
                gr_down_exact_w32_v5_row<T>(c, row, lane);
            }
        }
        if (!grid_sync_fast_rdna2(bar, 16, (unsigned) nb, d_abort)) return;

        // Phase C: 60 main blocks (32 cols each) + quarter-split tail using grp < 16 (128 thr) + fused store_q8_1_warp.
        {
            const int grp = tid >> 3;
            const int j = tid & 7;
            const int d0 = b * 32;

            if constexpr (LR == 256) {
                if constexpr (T <= 4) {
                    if (tid < T * (LR / 4)) {
                        const int k = tid >> 6;
                        const int off4 = tid & 63;
                        *reinterpret_cast<float4*>(&smem.up.lo[k][off4 * 4]) =
                            *reinterpret_cast<const float4*>(c.lo + (unsigned) k * (unsigned) LR + (unsigned) (off4 * 4));
                    }
                } else {
                    for (int idx = tid; idx < T * (LR / 4); idx += 256) {
                        const int k = idx >> 6;
                        const int off4 = idx & 63;
                        *reinterpret_cast<float4*>(&smem.up.lo[k][off4 * 4]) =
                            *reinterpret_cast<const float4*>(c.lo + (unsigned) k * (unsigned) LR + (unsigned) (off4 * 4));
                    }
                }
            } else {
                for (int idx = tid; idx < T * (LR / 4); idx += 256) {
                    const int k = idx / (LR / 4);
                    const int off4 = idx - k * (LR / 4);
                    *reinterpret_cast<float4*>(&smem.up.lo[k][off4 * 4]) =
                        *reinterpret_cast<const float4*>(c.lo + (unsigned) k * (unsigned) LR + (unsigned) (off4 * 4));
                }
            }

            {
                uint4 w_cur[4];
                [[maybe_unused]] uint4 wt_cur[TM > 0 ? TM : 1];
                {
                    const int i0 = d0 + grp;
                    const uint4* __restrict__ w4_0 = reinterpret_cast<const uint4*>(c.w_up + (size_t) i0 * LR);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        w_cur[q] = ntload_slc(w4_0 + j + 8 * q);
                    }
                    if constexpr (TM > 0) {
#pragma unroll
                        for (int m = 0; m < TM; ++m) {
                            wt_cur[m] = ntload_slc(w4_0 + 32 + 8 * m + j);
                        }
                    }
                }
                float x_cur = (j < T) ? __ldg(&c.xn[(unsigned) (j * D + d0 + grp)]) : 0.0f;
                __syncthreads();

                float g_sum = 0.0f;
#pragma unroll 1
                for (int p = 0; p < HC; ++p) {
                    uint4 w_nxt[4];
                    [[maybe_unused]] uint4 wt_nxt[TM > 0 ? TM : 1];
                    float x_nxt = 0.0f;
                    if (p + 1 < HC) {
                        const int i_nxt = (p + 1) * N + d0 + grp;
                        const uint4* __restrict__ w4_n = reinterpret_cast<const uint4*>(c.w_up + (size_t) i_nxt * LR);
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            w_nxt[q] = ntload_slc(w4_n + j + 8 * q);
                        }
                        if constexpr (TM > 0) {
#pragma unroll
                            for (int m = 0; m < TM; ++m) {
                                wt_nxt[m] = ntload_slc(w4_n + 32 + 8 * m + j);
                            }
                        }
                        x_nxt = (j < T) ? __ldg(&c.xn[(unsigned) (j * D + i_nxt)]) : 0.0f;
                    }

                    float mine = 0.0f;
                    if constexpr (T == 1) {
                        const float4* __restrict__ l4 = reinterpret_cast<const float4*>(smem.up.lo[0]);
                        const float s = gr_up_v3_eval_t1_lowvgpr<TM>(w_cur, wt_cur, l4, j);
                        if (j == 0) mine = s;
                    } else if constexpr (T <= 4) {
#pragma unroll
                        for (int k = 0; k < T; ++k) {
                            const float4* __restrict__ l4 = reinterpret_cast<const float4*>(smem.up.lo[k]);
                            const float s = gr_up_v3_eval_t1_lowvgpr<TM>(w_cur, wt_cur, l4, j);
                            if (j == k) mine = s;
#if defined(__HIP_DEVICE_COMPILE__)
                            asm volatile("" : "+v"(mine));
#endif
                        }
                    } else {
#pragma unroll 1
                        for (int k = 0; k < T; ++k) {
                            const float4* __restrict__ l4 = reinterpret_cast<const float4*>(smem.up.lo[k]);
                            const float s = gr_up_v3_eval_t1_lowvgpr<TM>(w_cur, wt_cur, l4, j);
                            if (j == k) mine = s;
#if defined(__HIP_DEVICE_COMPILE__)
                            asm volatile("" : "+v"(mine));
#endif
                        }
                    }

                    if (j < T) {
                        g_sum += x_cur * sigmoidf_(mine);
                    }

                    if (p + 1 < HC) {
#pragma unroll
                        for (int q = 0; q < 4; ++q) w_cur[q] = w_nxt[q];
                        if constexpr (TM > 0) {
#pragma unroll
                            for (int m = 0; m < TM; ++m) wt_cur[m] = wt_nxt[m];
                        }
                        x_cur = x_nxt;
                    }
                }

                if (j < T) {
                    smem.up.mixed_s[j][grp] = g_sum;
                }
                __syncthreads();

                const int warp = tid >> 5;
                const int lane = tid & 31;
                if (warp < T) {
                    const float v = smem.up.mixed_s[warp][lane] / (float) HC;
                    c.mixed[(size_t) warp * N + (unsigned) (d0 + lane)] = v;
                    if (c.q8_mixed != nullptr) {
                        store_q8_1_warp(c.q8_mixed, warp, b, lane, v);
                    }
                }
            }

            if constexpr (REM_Q8 > 0) {
                for (int qidx = b; qidx < REM_Q8 * 4; qidx += NB_V5) {
                    const int g_tail = qidx >> 2;
                    const int qtr = qidx & 3;
                    const int grp_idx = NB_V5 + g_tail;
                    const int col0 = grp_idx * 32 + qtr * 8;
                    const int t_sc0 = grp >> 3;
                    const int t_dd = grp & 7;
                    const int t_sc1 = 2 + t_sc0;

                    uint4 w_t0[4];
                    [[maybe_unused]] uint4 wt_t0[TM > 0 ? TM : 1];
                    float x_t0 = 0.0f;
                    if (grp < 16) {
                        const int t_i0 = t_sc0 * N + col0 + t_dd;
                        const uint4* __restrict__ w4_t0 = reinterpret_cast<const uint4*>(c.w_up + (size_t) t_i0 * LR);
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            w_t0[q] = ntload_slc(w4_t0 + j + 8 * q);
                        }
                        if constexpr (TM > 0) {
#pragma unroll
                            for (int m = 0; m < TM; ++m) {
                                wt_t0[m] = ntload_slc(w4_t0 + 32 + 8 * m + j);
                            }
                        }
                        x_t0 = (j < T) ? __ldg(&c.xn[(unsigned) (j * D + t_i0)]) : 0.0f;
                    }
                    __syncthreads();

                    if (grp < 16) {
                        uint4 w_t1[4];
                        [[maybe_unused]] uint4 wt_t1[TM > 0 ? TM : 1];
                        const int t_i1 = t_sc1 * N + col0 + t_dd;
                        const uint4* __restrict__ w4_t1 = reinterpret_cast<const uint4*>(c.w_up + (size_t) t_i1 * LR);
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            w_t1[q] = ntload_slc(w4_t1 + j + 8 * q);
                        }
                        if constexpr (TM > 0) {
#pragma unroll
                            for (int m = 0; m < TM; ++m) {
                                wt_t1[m] = ntload_slc(w4_t1 + 32 + 8 * m + j);
                            }
                        }
                        const float x_t1 = (j < T) ? __ldg(&c.xn[(unsigned) (j * D + t_i1)]) : 0.0f;

                        float mine_t0 = 0.0f;
                        if constexpr (T == 1) {
                            const float4* __restrict__ l4 = reinterpret_cast<const float4*>(smem.up.lo[0]);
                            const float s = gr_up_v3_eval_t1_lowvgpr<TM>(w_t0, wt_t0, l4, j);
                            if (j == 0) mine_t0 = s;
                        } else if constexpr (T <= 4) {
#pragma unroll
                            for (int k = 0; k < T; ++k) {
                                const float4* __restrict__ l4 = reinterpret_cast<const float4*>(smem.up.lo[k]);
                                const float s = gr_up_v3_eval_t1_lowvgpr<TM>(w_t0, wt_t0, l4, j);
                                if (j == k) mine_t0 = s;
#if defined(__HIP_DEVICE_COMPILE__)
                                asm volatile("" : "+v"(mine_t0));
#endif
                            }
                        } else {
#pragma unroll 1
                            for (int k = 0; k < T; ++k) {
                                const float4* __restrict__ l4 = reinterpret_cast<const float4*>(smem.up.lo[k]);
                                const float s = gr_up_v3_eval_t1_lowvgpr<TM>(w_t0, wt_t0, l4, j);
                                if (j == k) mine_t0 = s;
#if defined(__HIP_DEVICE_COMPILE__)
                                asm volatile("" : "+v"(mine_t0));
#endif
                            }
                        }
                        if (j < T) {
                            smem.up.tail_g[j][t_sc0][t_dd] = x_t0 * sigmoidf_(mine_t0);
                        }

                        float mine_t1 = 0.0f;
                        if constexpr (T == 1) {
                            const float4* __restrict__ l4 = reinterpret_cast<const float4*>(smem.up.lo[0]);
                            const float s = gr_up_v3_eval_t1_lowvgpr<TM>(w_t1, wt_t1, l4, j);
                            if (j == 0) mine_t1 = s;
                        } else if constexpr (T <= 4) {
#pragma unroll
                            for (int k = 0; k < T; ++k) {
                                const float4* __restrict__ l4 = reinterpret_cast<const float4*>(smem.up.lo[k]);
                                const float s = gr_up_v3_eval_t1_lowvgpr<TM>(w_t1, wt_t1, l4, j);
                                if (j == k) mine_t1 = s;
#if defined(__HIP_DEVICE_COMPILE__)
                                asm volatile("" : "+v"(mine_t1));
#endif
                            }
                        } else {
#pragma unroll 1
                            for (int k = 0; k < T; ++k) {
                                const float4* __restrict__ l4 = reinterpret_cast<const float4*>(smem.up.lo[k]);
                                const float s = gr_up_v3_eval_t1_lowvgpr<TM>(w_t1, wt_t1, l4, j);
                                if (j == k) mine_t1 = s;
#if defined(__HIP_DEVICE_COMPILE__)
                                asm volatile("" : "+v"(mine_t1));
#endif
                            }
                        }
                        if (j < T) {
                            smem.up.tail_g[j][t_sc1][t_dd] = x_t1 * sigmoidf_(mine_t1);
                        }
                    }
                    __syncthreads();

                    if (tid < T * 8) {
                        const int k = tid >> 3;
                        const int col_dd = tid & 7;
                        float s = 0.0f;
#pragma unroll
                        for (int sc = 0; sc < HC; ++sc) s += smem.up.tail_g[k][sc][col_dd];
                        c.mixed[(size_t) k * N + (unsigned) (col0 + col_dd)] = s / (float) HC;
                    }

                    if (c.q8_mixed != nullptr) {
                        __shared__ int s_last;
                        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                        __syncthreads();
                        if (tid == 0) {
                            const unsigned int old = __hip_atomic_fetch_add(
                                &bar[kTailBarBase + g_tail], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                            const int last = (old == 3u) ? 1 : 0;
                            if (last != 0) {
                                __hip_atomic_store(&bar[kTailBarBase + g_tail], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                            }
                            s_last = last;
                        }
                        __syncthreads();
                        if (s_last != 0) {
                            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                            const int warp = tid >> 5;
                            const int lane = tid & 31;
                            if (warp < T) {
                                const float xi = *reinterpret_cast<const volatile float*>(
                                    c.mixed + (size_t) warp * N + (unsigned) (grp_idx * 32 + lane));
                                store_q8_1_warp(c.q8_mixed, warp, grp_idx, lane, xi);
                            }
                        }
                    }
                }
            }
        }
    } else {
        (void) c; (void) bar; (void) d_abort;
    }
#endif
}
#undef STRATA_GR_V3_WPE

template <int T>
union ExactPersistV2Smem {
    struct {
        float part[WARPS];
        float s_rs;
    } norm;
    struct {
        __align__(16) float lo[T][LR];
        float g[T][HC][32];
    } up;
    int bar_abort;
};

template <int T>
__global__ void __launch_bounds__(256, 4)
gr_exact_persist_v2_kernel(GrContig c, unsigned int* __restrict__ bar,
                           unsigned int* __restrict__ d_abort = nullptr) {
    static_assert(T >= 1 && T <= kFusedGrMaxT, "exact persist v2 supports T = 1..8");
    static_assert(LR > 256 || sizeof(ExactPersistV2Smem<T>) <= 12288,
                  "ExactPersistV2Smem must fit <= 12288 B LDS when LR <= 256");
    static_assert(!kExactPersistShapeOk || sizeof(ExactPersistV2Smem<T>) <= 16384,
                  "ExactPersistV2Smem must fit <= 16 KiB LDS");
    if constexpr (kExactPersistShapeOk) {
        static_assert(D % 256 == 0 && (N % 32) == 0 && (N / 32) >= HC * kFusedGrMaxT,
                      "exact persist v2 geometry");
        __shared__ ExactPersistV2Smem<T> smem;
        const int tid = (int) threadIdx.x;
        const int b = (int) blockIdx.x;
        const int nb = (int) gridDim.x;

        // Phase A: exact 256-thread split norm matching gr_norm_split_fast_kernel<true>.
        if (b < HC * T) {
            gr_norm_split_fast_block<true>(c, b / HC, b % HC, tid, smem.norm.part, smem.norm.s_rs);
        }
        if (!grid_sync_fast(bar, 0, (unsigned) nb, &smem.bar_abort, d_abort)) return;

        // Phase B: 0-LDS, 0-K-loop-barrier exact down + inject.
        {
            constexpr int NQ = D / 8 / 32;
            constexpr int P = s26ts::pow2_ceil(T);
            const int sw = tid >> 5;
            const int lane = tid & 31;
            const int total_rows = LR + ((c.w_inject != nullptr) ? HC : 0);
            const float4* __restrict__ src4 = reinterpret_cast<const float4*>(c.xn);

            auto run_down_row = [&](int row) {
                const bool is_inj = (row >= LR);
                const uint16_t* wrow = is_inj
                    ? (c.w_inject + (size_t) (row - LR) * D)
                    : (c.w_down + (size_t) row * D);
                const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
                float acc[P];
#pragma unroll
                for (int k = 0; k < P; ++k) acc[k] = 0.0f;

                if constexpr (T <= 2) {
                    uint4 w_cur = ho_ntload(w4 + lane);
#pragma unroll 1
                    for (int q = 0; q < NQ; ++q) {
                        const uint4 w_nxt = (q + 1 < NQ)
                            ? ho_ntload(w4 + lane + 32 * (q + 1))
                            : make_uint4(0u, 0u, 0u, 0u);
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" ::: "memory");
#endif
                        const int j = lane + 32 * q;
#pragma unroll
                        for (int k = 0; k < T; ++k) {
                            const float4* x4 = src4 + (unsigned) (k * (D / 4) + 2 * j);
                            const float4 x0 = __ldg(x4);
                            const float4 x1 = __ldg(x4 + 1);
                            acc[k] += dot8_nohoist(w_cur, x0, x1);
#if defined(__HIP_DEVICE_COMPILE__)
                            asm volatile("" : "+v"(acc[k]) :: "memory");
#endif
                        }
                        w_cur = w_nxt;
                    }
                } else {
#pragma unroll 1
                    for (int q = 0; q < NQ; ++q) {
                        const uint4 w_cur = ho_ntload(w4 + lane + 32 * q);
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" ::: "memory");
#endif
                        const int j = lane + 32 * q;
#pragma unroll
                        for (int k = 0; k < T; ++k) {
                            const float4* x4 = src4 + (unsigned) (k * (D / 4) + 2 * j);
                            const float4 x0 = __ldg(x4);
                            const float4 x1 = __ldg(x4 + 1);
                            acc[k] += dot8_nohoist(w_cur, x0, x1);
#if defined(__HIP_DEVICE_COMPILE__)
                            asm volatile("" : "+v"(acc[k]) :: "memory");
#endif
                        }
                    }
                }

                const float sum = s26ts::tsum<P>(acc, lane);
                const int tk = s26ts::tsum_token<P>(lane);
                const bool owner = (lane == s26ts::tsum_lane<P>(tk)) && (tk < T);
                if (owner) {
                    if (is_inj) {
                        c.inject_out[(size_t) tk * HC + (row - LR)] = sum;
                    } else {
                        const float x = sum / (float) HC;
                        c.lo[(size_t) tk * LR + row] = x / (1.0f + __expf(-x));
                    }
                }
            };

            if constexpr (LR <= (N / 32) * 4 && HC <= (N / 32)) {
                if (nb >= (LR + 3) / 4 && nb >= HC) {
                    const int row = (sw < 4) ? (b * 4 + sw)
                                  : ((sw == 4 && b < HC && c.w_inject != nullptr) ? (LR + b) : -1);
                    if (row >= 0 && row < total_rows) {
                        run_down_row(row);
                    }
                } else {
                    for (int row = b * 8 + sw; row < total_rows; row += nb * 8) {
                        run_down_row(row);
                    }
                }
            } else {
                for (int row = b * 8 + sw; row < total_rows; row += nb * 8) {
                    run_down_row(row);
                }
            }
        }
        if (!grid_sync_fast(bar, 16, (unsigned) nb, &smem.bar_abort, d_abort)) return;

        // Phase C: 32-col up + fused local q8_1 (ZERO Barrier 32, ZERO Phase D).
        {
            constexpr int TM = (LR / 8 - 32) / 8;
            const int grp = tid >> 3;
            const int j = tid & 7;
            const int d0 = b * 32;

            for (int idx = tid; idx < T * (LR / 4); idx += 256) {
                const int k = idx / (LR / 4);
                const int off4 = idx - k * (LR / 4);
                *reinterpret_cast<float4*>(&smem.up.lo[k][off4 * 4]) =
                    *reinterpret_cast<const float4*>(c.lo + (size_t) k * LR + off4 * 4);
            }
            __syncthreads();

#pragma unroll 1
            for (int p = 0; p < HC; ++p) {
                const int col_abs = p * N + d0 + grp;
                const float x_val = (j < T) ? __ldg(&c.xn[(unsigned) (j * D + col_abs)]) : 0.0f;

                uint4 w_cur[4];
                [[maybe_unused]] uint4 wt_cur[TM > 0 ? TM : 1];
                {
                    const int i0 = p * N + d0 + grp;
                    const uint4* w4_0 = reinterpret_cast<const uint4*>(c.w_up + (size_t) i0 * LR);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        w_cur[q] = ho_ntload(w4_0 + j + 8 * q);
                    }
                    if constexpr (TM > 0) {
#pragma unroll
                        for (int m = 0; m < TM; ++m) {
                            wt_cur[m] = ho_ntload(w4_0 + 32 + 8 * m + j);
                        }
                    }
                }
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" ::: "memory");
#endif

                float mine = 0.0f;
#pragma unroll 1
                for (int k = 0; k < T; ++k) {
                    const float4* l4 = reinterpret_cast<const float4*>(smem.up.lo[k]);
                    float p0 = dot8_nohoist(w_cur[0], l4[2 * j], l4[2 * j + 1]);
                    if constexpr (TM >= 1) {
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" ::: "memory");
#endif
                        p0 += dot8_nohoist(wt_cur[0], l4[2 * (32 + j)], l4[2 * (32 + j) + 1]);
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(p0) :: "memory");
#endif
                    float p2 = dot8_nohoist(w_cur[2], l4[2 * (j + 16)], l4[2 * (j + 16) + 1]);
                    if constexpr (TM >= 3) {
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" ::: "memory");
#endif
                        p2 += dot8_nohoist(wt_cur[2], l4[2 * (48 + j)], l4[2 * (48 + j) + 1]);
                    }
                    float s02 = p0 + p2;
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(s02) :: "memory");
#endif
                    float p1 = dot8_nohoist(w_cur[1], l4[2 * (j + 8)], l4[2 * (j + 8) + 1]);
                    if constexpr (TM >= 2) {
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" ::: "memory");
#endif
                        p1 += dot8_nohoist(wt_cur[1], l4[2 * (40 + j)], l4[2 * (40 + j) + 1]);
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(p1) :: "memory");
#endif
                    float p3 = dot8_nohoist(w_cur[3], l4[2 * (j + 24)], l4[2 * (j + 24) + 1]);
                    if constexpr (TM >= 4) {
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" ::: "memory");
#endif
                        p3 += dot8_nohoist(wt_cur[3], l4[2 * (56 + j)], l4[2 * (56 + j) + 1]);
                    }
                    const float s = xor8(s02 + (p1 + p3));
                    if (j == k) mine = s;
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(mine) :: "memory");
#endif
                }
                if (j < T) {
                    smem.up.g[j][p][grp] = x_val * sigmoidf_(mine);
                }
            }
            __syncthreads();

            const int warp = tid >> 5;
            const int lane = tid & 31;
            if (warp < T) {
                float s = 0.0f;
#pragma unroll
                for (int sc = 0; sc < HC; ++sc) s += smem.up.g[warp][sc][lane];
                const float v = s / (float) HC;
                c.mixed[(size_t) warp * N + (unsigned) (d0 + lane)] = v;
                if (c.q8_mixed != nullptr) {
                    const float amax = warp_max(fabsf(v));
                    const float sum = warp_sum(v);
                    const float d = q8_1_finite(q81_div(amax, 127.0f));
                    const int8_t qv = q8_1_quant(v, d, amax);
                    GrQ81* y = reinterpret_cast<GrQ81*>(c.q8_mixed + (size_t) warp * GrContig::q8_stride) + b;
                    y->qs[lane] = qv;
                    if (lane == 0) y->ds = q8_1_ds(d, sum);
                }
            }
        }
    } else {
        (void) c;
        (void) bar;
        (void) d_abort;
    }
}

template <int T>
union ExactPersistSmem {
    struct {
        float part[WARPS];
        float s_rs;
    } norm;
    float4 down_lds[(T <= 4) ? 2 : 1][T][EXACT_H4];
    struct {
        __align__(16) float lo[T][LR];
        float g[T][HC][EXACT_PERSIST_MAX_COLS];
    } up;
    int bar_abort;
};

template <int T>
#if defined(__gfx906__) || defined(__GFX9__)
__global__ void __launch_bounds__(512, 1)
gr_exact_persist_kernel(GrContig c, unsigned int* __restrict__ bar,
                        unsigned int* __restrict__ d_abort = nullptr) {
#else
__global__ void __launch_bounds__(512, 2)
gr_exact_persist_kernel(GrContig c, unsigned int* __restrict__ bar,
                        unsigned int* __restrict__ d_abort = nullptr) {
#endif
    static_assert(T >= 1 && T <= kFusedGrMaxT, "exact persist supports T = 1..8");
    static_assert(sizeof(ExactPersistSmem<T>) <= 32768, "ExactPersistSmem must fit <= 32 KB LDS");
    if constexpr (kExactPersistShapeOk) {
        __shared__ ExactPersistSmem<T> smem;
        const int tid = (int) threadIdx.x;
        const int b = (int) blockIdx.x;
        const int nb = (int) gridDim.x;

        // Phase A: exact 256-thread split norm matching gr_norm_split_fast_kernel<true>.
        if (b < HC * T) {
            gr_norm_split_fast_block<true>(c, b / HC, b % HC, tid, smem.norm.part, smem.norm.s_rs);
        }
        if (!grid_sync_exact(bar, 0, (unsigned) nb, &smem.bar_abort, d_abort)) return;

        // Phase B: exact 60-CU / 56-WGP down + inject.
        gr_down_exact_body<T, 512, 5, (T <= 4) ? 2 : 1>(c, smem.down_lds, b, nb, tid);
        if (!grid_sync_exact(bar, 16, (unsigned) nb, &smem.bar_abort, d_abort)) return;

        // Phase C: load-balanced column split across NB blocks (64 8-lane groups per block).
        {
            const int col_beg = (b * N) / nb;
            const int col_end = ((b + 1) * N) / nb;
            const int ncols = col_end - col_beg;
            if (ncols > EXACT_PERSIST_MAX_COLS) return;

            for (int idx = tid; idx < T * (LR / 4); idx += 512) {
                const int k = idx / (LR / 4);
                const int off4 = idx - k * (LR / 4);
                *reinterpret_cast<float4*>(&smem.up.lo[k][off4 * 4]) =
                    *reinterpret_cast<const float4*>(c.lo + (size_t) k * LR + off4 * 4);
            }
            __syncthreads();

            constexpr int TM = (LR / 8 - 32) / 8;
            const int grp = tid >> 3;
            const int j = tid & 7;
            const int total_rows = HC * ncols;

#pragma unroll 1
            for (int r = grp; r < total_rows; r += 64) {
                const int sc = r / ncols;
                const int dd = r - sc * ncols;
                const int i = sc * N + col_beg + dd;
                const uint4* w4 = reinterpret_cast<const uint4*>(c.w_up + (size_t) i * LR);
                const uint4 w0 = __ldg(w4 + j);
                const uint4 w1 = __ldg(w4 + j + 8);
                const uint4 w2 = __ldg(w4 + j + 16);
                const uint4 w3 = __ldg(w4 + j + 24);
                uint4 wt0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 wt1 = make_uint4(0u, 0u, 0u, 0u);
                uint4 wt2 = make_uint4(0u, 0u, 0u, 0u);
                uint4 wt3 = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (TM >= 1) wt0 = __ldg(w4 + 32 + j);
                if constexpr (TM >= 2) wt1 = __ldg(w4 + 40 + j);
                if constexpr (TM >= 3) wt2 = __ldg(w4 + 48 + j);
                if constexpr (TM >= 4) wt3 = __ldg(w4 + 56 + j);

                float mine = 0.0f;
#pragma unroll 1
                for (int k = 0; k < T; ++k) {
                    const float* l = smem.up.lo[k];
                    float p0 = dot8(w0, l + j * 8);
                    float p1 = dot8(w1, l + (j + 8) * 8);
                    float p2 = dot8(w2, l + (j + 16) * 8);
                    float p3 = dot8(w3, l + (j + 24) * 8);
                    if constexpr (TM >= 1) p0 += dot8(wt0, l + (32 + j) * 8);
                    if constexpr (TM >= 2) p1 += dot8(wt1, l + (40 + j) * 8);
                    if constexpr (TM >= 3) p2 += dot8(wt2, l + (48 + j) * 8);
                    if constexpr (TM >= 4) p3 += dot8(wt3, l + (56 + j) * 8);
                    const float s = xor8((p0 + p2) + (p1 + p3));
                    if (j == k) mine = s;
                }
                if (j < T) {
                    const float x = c.xn[(size_t) j * D + (size_t) i];
                    smem.up.g[j][sc][dd] = x * sigmoidf_(mine);
                }
            }
            __syncthreads();

            for (int idx = tid; idx < T * ncols; idx += 512) {
                const int k = idx / ncols;
                const int dd = idx - k * ncols;
                float s = 0.0f;
#pragma unroll
                for (int sc = 0; sc < HC; ++sc) s += smem.up.g[k][sc][dd];
                c.mixed[(size_t) k * N + (size_t) (col_beg + dd)] = s / (float) HC;
            }
        }

        if (c.q8_mixed == nullptr) return;
        if (!grid_sync_exact(bar, 32, (unsigned) nb, &smem.bar_abort, d_abort)) return;

        // Phase D: exact q8_1 quantization matching native_quantize_q8_1 bytes.
        {
            const int warp = tid >> 5;
            const int lane = tid & 31;
            for (int g_idx = b; g_idx < N / 32; g_idx += nb) {
                for (int k = warp; k < T; k += 16) {
                    const float xi = c.mixed[(size_t) k * N + (size_t) g_idx * 32 + lane];
                    const float amax = warp_max(fabsf(xi));
                    const float sum = warp_sum(xi);
                    const float d = q8_1_finite(q81_div(amax, 127.0f));
                    const int8_t qv = q8_1_quant(xi, d, amax);
                    GrQ81* y = reinterpret_cast<GrQ81*>(c.q8_mixed + (size_t) k * GrContig::q8_stride) + g_idx;
                    y->qs[lane] = qv;
                    if (lane == 0) y->ds = q8_1_ds(d, sum);
                }
            }
        }
    } else {
        (void) c;
        (void) bar;
        (void) d_abort;
    }
}

bool exact_w64_3k_check_occ(int dev, int& min_occ, std::string& why) {
    min_occ = 0x7fffffff;
    if (!kExactW64V4ShapeOk || !is_wave64_dev_id(dev)) {
        why = !is_wave64_dev_id(dev) ? "w64 v4 3-kernel requires Wave64"
                                     : "w64 v4 3-kernel requires N=2048, HC=4, LR=256";
        return false;
    }
    auto check_fn = [&](const void* fn, int threads, const char* tag, int t_tok) -> bool {
        int occ = 0;
        const cudaError_t he = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, threads, 0);
        if (he != cudaSuccess) {
            (void) cudaGetLastError();
            why = std::string(tag) + " occupancy query failed at T=" + std::to_string(t_tok);
            return false;
        }
        if (occ < 2) {
            why = std::string(tag) + " insufficient residency at T=" + std::to_string(t_tok) +
                  " (occ=" + std::to_string(occ) + " < 2)";
            return false;
        }
        if (occ < min_occ) min_occ = occ;
        return true;
    };
    return check_fn((const void*) gr_norm_split_v3_kernel<true>, THREADS, "norm_v3", 0) &&
           check_fn((const void*) gr_down_exact_w64_v4_kernel<1>, 64, "down_w64_v4", 1) &&
           check_fn((const void*) gr_down_exact_w64_v4_kernel<2>, 64, "down_w64_v4", 2) &&
           check_fn((const void*) gr_down_exact_w64_v4_kernel<3>, 64, "down_w64_v4", 3) &&
           check_fn((const void*) gr_down_exact_w64_v4_kernel<4>, 64, "down_w64_v4", 4) &&
           check_fn((const void*) gr_down_exact_w64_v4_kernel<5>, 64, "down_w64_v4", 5) &&
           check_fn((const void*) gr_down_exact_w64_v4_kernel<6>, 64, "down_w64_v4", 6) &&
           check_fn((const void*) gr_down_exact_w64_v4_kernel<7>, 64, "down_w64_v4", 7) &&
           check_fn((const void*) gr_down_exact_w64_v4_kernel<8>, 64, "down_w64_v4", 8) &&
           check_fn((const void*) gr_up_q8_w64_v4_kernel<1>, 256, "up_w64_v4", 1) &&
           check_fn((const void*) gr_up_q8_w64_v4_kernel<2>, 256, "up_w64_v4", 2) &&
           check_fn((const void*) gr_up_q8_w64_v4_kernel<3>, 256, "up_w64_v4", 3) &&
           check_fn((const void*) gr_up_q8_w64_v4_kernel<4>, 256, "up_w64_v4", 4) &&
           check_fn((const void*) gr_up_q8_w64_v4_kernel<5>, 256, "up_w64_v4", 5) &&
           check_fn((const void*) gr_up_q8_w64_v4_kernel<6>, 256, "up_w64_v4", 6) &&
           check_fn((const void*) gr_up_q8_w64_v4_kernel<7>, 256, "up_w64_v4", 7) &&
           check_fn((const void*) gr_up_q8_w64_v4_kernel<8>, 256, "up_w64_v4", 8);
}

bool exact_w64_3k_occ_ok(int dev) {
    if (dev < 0 || dev >= 64) return false;
    int ok = g_exact_w64_3k_occ[dev].load(std::memory_order_relaxed);
    if (ok == 0) {
        int min_occ = 0;
        std::string dummy;
        ok = exact_w64_3k_check_occ(dev, min_occ, dummy) ? 1 : -1;
        g_exact_w64_3k_occ[dev].store(ok, std::memory_order_relaxed);
        if (ok > 0) g_exact_persist_occ[dev].store(min_occ, std::memory_order_relaxed);
    }
    return ok > 0;
}

bool exact_persist_prepare(int dev, std::string& why) {
    why.clear();
    if (!kExactPersistShapeOk || dev < 0 || dev >= 64) {
        why = "shape or device unsupported";
        return false;
    }
    const int mode = exact_persist_mode_dev(dev);
    if (mode == kExactModeOff) {
        why = "mode inactive or shape unsupported for this device";
        return false;
    }
    std::lock_guard<std::mutex> lock(g_exact_init_mu);
    if (g_exact_persist_ok[dev].load(std::memory_order_relaxed) < 0) {
        why = "previously marked unavailable";
        return false;
    }
    if (mode == kExactModeW64V4Three) {
        int min_occ = 0;
        if (!exact_w64_3k_check_occ(dev, min_occ, why)) {
            g_exact_w64_3k_occ[dev].store(-1, std::memory_order_relaxed);
            g_exact_persist_ok[dev].store(-1, std::memory_order_relaxed);
            return false;
        }
        g_exact_w64_3k_occ[dev].store(1, std::memory_order_relaxed);
        g_exact_persist_occ[dev].store(min_occ, std::memory_order_relaxed);
        g_exact_persist_nb[dev].store(0, std::memory_order_relaxed);
        g_exact_persist_cores[dev].store(0, std::memory_order_relaxed);
        return true;
    }
    if (g_exact_persist_bar[dev].load(std::memory_order_acquire) != nullptr &&
        g_exact_persist_nb[dev].load(std::memory_order_relaxed) > 0) {
        unsigned int* bar_existing = g_exact_persist_bar[dev].load(std::memory_order_acquire);
        unsigned int ab_prev = 0;
        if (cudaMemcpy(&ab_prev, bar_existing + 48, sizeof(unsigned int), cudaMemcpyDeviceToHost) != cudaSuccess ||
            ab_prev != 0u) {
            (void) cudaGetLastError();
            (void) cudaMemset(bar_existing, 0, 64 * sizeof(unsigned int));
            (void) cudaDeviceSynchronize();
            unsigned int* h_ab = g_exact_persist_habort[dev].load(std::memory_order_acquire);
            if (h_ab != nullptr) *static_cast<volatile unsigned int*>(h_ab) = 0u;
        }
        return true;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        why = "device property query failed";
        g_exact_persist_ok[dev].store(-1, std::memory_order_relaxed);
        return false;
    }
    if (prop.warpSize != 32 && prop.warpSize != 64) {
        why = "unsupported warp size";
        g_exact_persist_ok[dev].store(-1, std::memory_order_relaxed);
        return false;
    }
    const bool w64 = is_wave64_dev_id(dev);
    const int cu = exact_cu_count(dev);
    const int mp = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : cu;
    const int threads = (mode == kExactModeV2 || mode == kExactModeW64V4Persist || mode == kExactModeW32V5Persist) ? 256 : 512;
    const int desired_nb = (mode == kExactModeW64V4Persist)
        ? 64
        : ((mode == kExactModeW32V5Persist)
            ? 60
            : ((mode == kExactModeV2)
                ? (int) (N / 32)
                : ((mode == kExactModeV3)
                    ? 60
                    : (w64 ? ((cu >= 60) ? 60 : cu)
                           : ((cu >= 60) ? 56 : (cu > 4 ? cu - 4 : cu))))));
    if (mode == kExactModeW64V4Persist) {
        if (!kExactW64V4ShapeOk || !w64) {
            why = !w64 ? "w64 v4 persistent requires Wave64" : "shape unsupported for w64 v4 persistent";
            g_exact_persist_ok[dev].store(-1, std::memory_order_relaxed);
            return false;
        }
    } else if (mode == kExactModeW32V5Persist) {
        if (!kExactPersistV3ShapeOk || w64 || cu < 60) {
            why = w64 ? "w32 v5 persistent requires Wave32"
                      : (cu < 60 ? "w32 v5 persistent requires >= 60 CUs" : "shape unsupported for w32 v5 persistent");
            g_exact_persist_ok[dev].store(-1, std::memory_order_relaxed);
            return false;
        }
    } else if (mode == kExactModeV2) {
        if ((N % 32) != 0 || desired_nb < 1) {
            why = "N is not divisible by 32 for v2 persistent";
            g_exact_persist_ok[dev].store(-1, std::memory_order_relaxed);
            return false;
        }
    } else if (mode == kExactModeV3) {
        if (!kExactPersistV3ShapeOk || !w64 || cu < 60) {
            why = !w64 ? "v3 persistent requires Wave64"
                       : (cu < 60 ? "v3 persistent requires >= 60 CUs" : "shape unsupported for v3 persistent");
            g_exact_persist_ok[dev].store(-1, std::memory_order_relaxed);
            return false;
        }
    } else {
        const int min_nb_cols = (N + EXACT_PERSIST_MAX_COLS - 1) / EXACT_PERSIST_MAX_COLS;
        if (desired_nb < min_nb_cols || desired_nb < 1) {
            why = "CU count too small for Phase C LDS columns";
            g_exact_persist_ok[dev].store(-1, std::memory_order_relaxed);
            return false;
        }
    }
    int min_occ = 0x7fffffff;
    int min_cores = 0x7fffffff;
    auto check_occ = [&](const void* fn, int t_tok) -> bool {
        int occ = 0;
        const cudaError_t he = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, threads, 0);
        if (he != cudaSuccess) {
            (void) cudaGetLastError();
            why = "occupancy query failed at T=" + std::to_string(t_tok);
            return false;
        }
        const int co_res = occ * mp;
        bool ok_res = false;
        if (mode == kExactModeW64V4Persist) {
            ok_res = (occ >= 2 && co_res >= 120 && co_res >= desired_nb);
        } else if (mode == kExactModeW32V5Persist) {
            ok_res = (occ >= 2 && co_res >= desired_nb);
        } else if (mode == kExactModeV2) {
            ok_res = (occ >= 1 && co_res >= desired_nb);
        } else {
            ok_res = (occ >= 1 && co_res >= cu && co_res >= desired_nb);
        }
        if (!ok_res) {
            why = "insufficient residency at T=" + std::to_string(t_tok) +
                  " (occ=" + std::to_string(occ) + " mp=" + std::to_string(mp) +
                  " cu=" + std::to_string(cu) + " co_res=" + std::to_string(co_res) +
                  " need=" + std::to_string(mode == kExactModeW64V4Persist ? 120 : desired_nb) + ")";
            return false;
        }
        if (occ < min_occ) min_occ = occ;
        if (co_res < min_cores) min_cores = co_res;
        return true;
    };
    bool occ_ok = false;
    if (mode == kExactModeW64V4Persist) {
        occ_ok = check_occ((const void*) gr_exact_persist_w64_v4_kernel<1>, 1) &&
                 check_occ((const void*) gr_exact_persist_w64_v4_kernel<2>, 2) &&
                 check_occ((const void*) gr_exact_persist_w64_v4_kernel<3>, 3) &&
                 check_occ((const void*) gr_exact_persist_w64_v4_kernel<4>, 4) &&
                 check_occ((const void*) gr_exact_persist_w64_v4_kernel<5>, 5) &&
                 check_occ((const void*) gr_exact_persist_w64_v4_kernel<6>, 6) &&
                 check_occ((const void*) gr_exact_persist_w64_v4_kernel<7>, 7) &&
                 check_occ((const void*) gr_exact_persist_w64_v4_kernel<8>, 8);
    } else if (mode == kExactModeW32V5Persist) {
        occ_ok = check_occ((const void*) gr_exact_persist_w32_v5_kernel<1>, 1) &&
                 check_occ((const void*) gr_exact_persist_w32_v5_kernel<2>, 2) &&
                 check_occ((const void*) gr_exact_persist_w32_v5_kernel<3>, 3) &&
                 check_occ((const void*) gr_exact_persist_w32_v5_kernel<4>, 4) &&
                 check_occ((const void*) gr_exact_persist_w32_v5_kernel<5>, 5) &&
                 check_occ((const void*) gr_exact_persist_w32_v5_kernel<6>, 6) &&
                 check_occ((const void*) gr_exact_persist_w32_v5_kernel<7>, 7) &&
                 check_occ((const void*) gr_exact_persist_w32_v5_kernel<8>, 8);
    } else if (mode == kExactModeV3) {
        occ_ok = check_occ((const void*) gr_exact_persist_v3_kernel<1>, 1) &&
                 check_occ((const void*) gr_exact_persist_v3_kernel<2>, 2) &&
                 check_occ((const void*) gr_exact_persist_v3_kernel<3>, 3) &&
                 check_occ((const void*) gr_exact_persist_v3_kernel<4>, 4) &&
                 check_occ((const void*) gr_exact_persist_v3_kernel<5>, 5) &&
                 check_occ((const void*) gr_exact_persist_v3_kernel<6>, 6) &&
                 check_occ((const void*) gr_exact_persist_v3_kernel<7>, 7) &&
                 check_occ((const void*) gr_exact_persist_v3_kernel<8>, 8);
    } else if (mode == kExactModeV2) {
        occ_ok = check_occ((const void*) gr_exact_persist_v2_kernel<1>, 1) &&
                 check_occ((const void*) gr_exact_persist_v2_kernel<2>, 2) &&
                 check_occ((const void*) gr_exact_persist_v2_kernel<3>, 3) &&
                 check_occ((const void*) gr_exact_persist_v2_kernel<4>, 4) &&
                 check_occ((const void*) gr_exact_persist_v2_kernel<5>, 5) &&
                 check_occ((const void*) gr_exact_persist_v2_kernel<6>, 6) &&
                 check_occ((const void*) gr_exact_persist_v2_kernel<7>, 7) &&
                 check_occ((const void*) gr_exact_persist_v2_kernel<8>, 8);
    } else {
        occ_ok = check_occ((const void*) gr_exact_persist_kernel<1>, 1) &&
                 check_occ((const void*) gr_exact_persist_kernel<2>, 2) &&
                 check_occ((const void*) gr_exact_persist_kernel<3>, 3) &&
                 check_occ((const void*) gr_exact_persist_kernel<4>, 4) &&
                 check_occ((const void*) gr_exact_persist_kernel<5>, 5) &&
                 check_occ((const void*) gr_exact_persist_kernel<6>, 6) &&
                 check_occ((const void*) gr_exact_persist_kernel<7>, 7) &&
                 check_occ((const void*) gr_exact_persist_kernel<8>, 8);
    }
    if (!occ_ok) {
        g_exact_persist_ok[dev].store(-1, std::memory_order_relaxed);
        return false;
    }
    unsigned int* bar = nullptr;
    if (cudaMalloc((void**) &bar, 64 * sizeof(unsigned int)) != cudaSuccess ||
        cudaMemset(bar, 0, 64 * sizeof(unsigned int)) != cudaSuccess ||
        cudaStreamSynchronize(nullptr) != cudaSuccess) {
        (void) cudaGetLastError();
        if (bar != nullptr) cudaFree(bar);
        why = "barrier buffer allocation failed";
        g_exact_persist_ok[dev].store(-1, std::memory_order_relaxed);
        return false;
    }
    unsigned int* h_ab = nullptr;
    unsigned int* d_ab = nullptr;
    if (cudaHostAlloc((void**) &h_ab, sizeof(unsigned int), cudaHostAllocMapped) == cudaSuccess &&
        cudaHostGetDevicePointer((void**) &d_ab, h_ab, 0) == cudaSuccess) {
        *static_cast<volatile unsigned int*>(h_ab) = 0u;
    } else {
        (void) cudaGetLastError();
        if (h_ab != nullptr) cudaFreeHost(h_ab);
        h_ab = nullptr;
        d_ab = nullptr;
    }
    g_exact_persist_habort[dev].store(h_ab, std::memory_order_release);
    g_exact_persist_dabort[dev].store(d_ab, std::memory_order_release);
    g_exact_persist_occ[dev].store(min_occ, std::memory_order_relaxed);
    g_exact_persist_cores[dev].store(min_cores, std::memory_order_relaxed);
    g_exact_persist_nb[dev].store(desired_nb, std::memory_order_relaxed);
    g_exact_persist_bar[dev].store(bar, std::memory_order_release);
    return true;
}

void launch_exact_v2_impl(const GrContig& c, int n_tok, int dev, cudaStream_t st,
                          unsigned long long* stamp_buf, int stamp_i0) {
    gr_norm_split_fast_contig<true><<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(c);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    const int dg = exact_v2_down_grid(dev);
    switch (n_tok) {
        case 1: gr_down_exact_60_t1_kernel<<<dg, 192, 0, st>>>(c); break;
        case 2: gr_down_exact_60_kernel<2><<<dg, 512, 0, st>>>(c); break;
        case 3: gr_down_exact_60_kernel<3><<<dg, 512, 0, st>>>(c); break;
        case 4: gr_down_exact_60_kernel<4><<<dg, 512, 0, st>>>(c); break;
        case 5: gr_down_exact_60_kernel<5><<<dg, 512, 0, st>>>(c); break;
        case 6: gr_down_exact_60_kernel<6><<<dg, 512, 0, st>>>(c); break;
        case 7: gr_down_exact_60_kernel<7><<<dg, 512, 0, st>>>(c); break;
        default: gr_down_exact_60_kernel<8><<<dg, 512, 0, st>>>(c); break;
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    if (c.q8_mixed != nullptr) {
        switch (n_tok) {
            case 1: gr_up_exact_q32_8lane_kernel<1, true><<<Q32_BLOCKS, 256, 0, st>>>(c); break;
            case 2: gr_up_exact_q32_8lane_kernel<2, true><<<Q32_BLOCKS, 256, 0, st>>>(c); break;
            case 3: gr_up_exact_q32_8lane_kernel<3, true><<<Q32_BLOCKS, 256, 0, st>>>(c); break;
            case 4: gr_up_exact_q32_8lane_kernel<4, true><<<Q32_BLOCKS, 256, 0, st>>>(c); break;
            case 5: gr_up_exact_q32_8lane_kernel<5, true><<<Q32_BLOCKS, 256, 0, st>>>(c); break;
            case 6: gr_up_exact_q32_8lane_kernel<6, true><<<Q32_BLOCKS, 256, 0, st>>>(c); break;
            case 7: gr_up_exact_q32_8lane_kernel<7, true><<<Q32_BLOCKS, 256, 0, st>>>(c); break;
            default: gr_up_exact_q32_8lane_kernel<8, true><<<Q32_BLOCKS, 256, 0, st>>>(c); break;
        }
    } else {
        switch (n_tok) {
            case 1: gr_up_exact_q32_8lane_kernel<1, false><<<Q32_BLOCKS, 256, 0, st>>>(c); break;
            case 2: gr_up_exact_q32_8lane_kernel<2, false><<<Q32_BLOCKS, 256, 0, st>>>(c); break;
            case 3: gr_up_exact_q32_8lane_kernel<3, false><<<Q32_BLOCKS, 256, 0, st>>>(c); break;
            case 4: gr_up_exact_q32_8lane_kernel<4, false><<<Q32_BLOCKS, 256, 0, st>>>(c); break;
            case 5: gr_up_exact_q32_8lane_kernel<5, false><<<Q32_BLOCKS, 256, 0, st>>>(c); break;
            case 6: gr_up_exact_q32_8lane_kernel<6, false><<<Q32_BLOCKS, 256, 0, st>>>(c); break;
            case 7: gr_up_exact_q32_8lane_kernel<7, false><<<Q32_BLOCKS, 256, 0, st>>>(c); break;
            default: gr_up_exact_q32_8lane_kernel<8, false><<<Q32_BLOCKS, 256, 0, st>>>(c); break;
        }
    }
}

bool launch_v6(const GrContig& c, int n_tok, int dev, cudaStream_t st,
               unsigned long long* stamp_buf, int stamp_i0, bool fuse_norm) {
    if (!kHcV6ShapeOk || n_tok < 1 || n_tok > kFusedGrMaxT || dev < 0 || dev >= 64) {
        return false;
    }
    const bool w64 = is_wave64_dev_id(dev);
    const uint16_t* w_down_repack = v6_ensure_down_repack(dev, c.w_down, c.w_inject, w64, st);
    const uint16_t* w_up_repack = v6_ensure_up_repack(dev, c.w_up, st);
    if (w_down_repack == nullptr || w_up_repack == nullptr) {
        return false;
    }
    GrContig c2 = c;
    const bool write_q8 = (c2.q8_mixed != nullptr);
    if (write_q8 && c2.q8_cnt == nullptr) {
        c2.q8_cnt = v6_ensure_q8_cnt(dev, st);
        if (c2.q8_cnt == nullptr) return false;
    } else if (!write_q8) {
        c2.q8_cnt = nullptr;
    }

    auto dispatch_t = [&](auto tag) {
        constexpr int TT = decltype(tag)::value;
        if (fuse_norm) {
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            if (w64) {
                gr_norm_down_v6_kernel<TT, true><<<60, 192, 0, st>>>(c2, w_down_repack);
            } else {
                gr_norm_down_v6_kernel<TT, false><<<60, 192, 0, st>>>(c2, w_down_repack);
            }
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            if (write_q8) {
                gr_up_v6_kernel<TT, true, true><<<256, 128, 0, st>>>(c2, w_up_repack);
            } else {
                gr_up_v6_kernel<TT, false, true><<<256, 128, 0, st>>>(c2, w_up_repack);
            }
        } else {
            gr_norm_split_fast_contig<true><<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(c2);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            if (w64) {
                gr_down_v6_kernel<TT, true><<<60, 192, 0, st>>>(c2, w_down_repack);
            } else {
                gr_down_v6_kernel<TT, false><<<60, 192, 0, st>>>(c2, w_down_repack);
            }
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            if (write_q8) {
                gr_up_v6_kernel<TT, true, false><<<256, 128, 0, st>>>(c2, w_up_repack);
            } else {
                gr_up_v6_kernel<TT, false, false><<<256, 128, 0, st>>>(c2, w_up_repack);
            }
        }
    };

    switch (n_tok) {
        case 1: dispatch_t(std::integral_constant<int, 1>{}); break;
        case 2: dispatch_t(std::integral_constant<int, 2>{}); break;
        case 3: dispatch_t(std::integral_constant<int, 3>{}); break;
        case 4: dispatch_t(std::integral_constant<int, 4>{}); break;
        case 5: dispatch_t(std::integral_constant<int, 5>{}); break;
        case 6: dispatch_t(std::integral_constant<int, 6>{}); break;
        case 7: dispatch_t(std::integral_constant<int, 7>{}); break;
        default: dispatch_t(std::integral_constant<int, 8>{}); break;
    }
    return true;
}

bool launch_v7(const GrContig& c, int n_tok, int dev, cudaStream_t st,
               unsigned long long* stamp_buf, int stamp_i0, bool fuse_norm) {
    if (!kHcV7ShapeOk || n_tok < 1 || n_tok > kFusedGrMaxT || dev < 0 || dev >= 64) {
        return false;
    }
    const bool w64 = is_wave64_dev_id(dev);
    const uint16_t* w_down_repack = v7_ensure_down_repack(dev, c.w_down, c.w_inject, w64, st);
    const uint16_t* w_up_repack = v7_ensure_up_repack(dev, c.w_up, st);
    if (w_down_repack == nullptr || w_up_repack == nullptr) {
        return false;
    }
    const bool write_q8 = (c.q8_mixed != nullptr);

    auto dispatch_t = [&](auto tag) {
        constexpr int TT = decltype(tag)::value;
        if constexpr (TT <= 3) {
            if (fuse_norm) {
                const bool write_rout_norm = (c.apply != 0) && (c.R_out != c.R);
                const bool write_rout_up = (c.apply != 0) && (c.R_out == c.R);
                if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
                if (w64) {
                    if (write_rout_norm) {
                        hc_norm_down_v7_kernel<TT, true, true><<<60, 192, 0, st>>>(c, w_down_repack);
                    } else {
                        hc_norm_down_v7_kernel<TT, true, false><<<60, 192, 0, st>>>(c, w_down_repack);
                    }
                } else {
                    if (write_rout_norm) {
                        hc_norm_down_v7_kernel<TT, false, true><<<60, 192, 0, st>>>(c, w_down_repack);
                    } else {
                        hc_norm_down_v7_kernel<TT, false, false><<<60, 192, 0, st>>>(c, w_down_repack);
                    }
                }
                if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
                if (write_rout_up) {
                    hc_up_v7_kernel<TT, true><<<256, 256, 0, st>>>(c, w_up_repack);
                } else {
                    hc_up_v7_kernel<TT, false><<<256, 256, 0, st>>>(c, w_up_repack);
                }
                if (write_q8) {
                    gr_q8_1_v7_kernel<<<TT * (N / 32), 32, 0, st>>>(c);
                }
                return;
            }
        }
        gr_norm_split_fast_contig<true><<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(c);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        if (w64) {
            hc_down_v7_kernel<TT, true><<<60, 192, 0, st>>>(c, w_down_repack);
        } else {
            hc_down_v7_kernel<TT, false><<<60, 192, 0, st>>>(c, w_down_repack);
        }
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        hc_up_v7_kernel<TT, false><<<256, 256, 0, st>>>(c, w_up_repack);
        if (write_q8) {
            gr_q8_1_v7_kernel<<<TT * (N / 32), 32, 0, st>>>(c);
        }
    };

    switch (n_tok) {
        case 1: dispatch_t(std::integral_constant<int, 1>{}); break;
        case 2: dispatch_t(std::integral_constant<int, 2>{}); break;
        case 3: dispatch_t(std::integral_constant<int, 3>{}); break;
        case 4: dispatch_t(std::integral_constant<int, 4>{}); break;
        case 5: dispatch_t(std::integral_constant<int, 5>{}); break;
        case 6: dispatch_t(std::integral_constant<int, 6>{}); break;
        case 7: dispatch_t(std::integral_constant<int, 7>{}); break;
        default: dispatch_t(std::integral_constant<int, 8>{}); break;
    }
    return true;
}

void launch_exact_v2(const GrContig& c, int n_tok, int dev, cudaStream_t st,
                     unsigned long long* stamp_buf, int stamp_i0) {
    if (hc_v7_on(dev) && launch_v7(c, n_tok, dev, st, stamp_buf, stamp_i0, hc_v7_fuse_norm_env() != 0)) {
        return;
    }
    if (hc_v6_on(dev) && launch_v6(c, n_tok, dev, st, stamp_buf, stamp_i0, hc_v6_fuse_norm_env() != 0)) {
        return;
    }
    launch_exact_v2_impl(c, n_tok, dev, st, stamp_buf, stamp_i0);
}

void launch_exact_persist(const GrContig& c, int n_tok, int dev, cudaStream_t st,
                          unsigned long long* stamp_buf, int stamp_i0) {
    const int mode = exact_persist_mode_dev(dev);
    if (mode == kExactModeW64V4Three) {
        gr_norm_split_v3_kernel<true><<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(c);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        const int down_blocks = LR + (c.w_inject != nullptr ? HC : 0);
        switch (n_tok) {
            case 1: gr_down_exact_w64_v4_kernel<1><<<down_blocks, 64, 0, st>>>(c); break;
            case 2: gr_down_exact_w64_v4_kernel<2><<<down_blocks, 64, 0, st>>>(c); break;
            case 3: gr_down_exact_w64_v4_kernel<3><<<down_blocks, 64, 0, st>>>(c); break;
            case 4: gr_down_exact_w64_v4_kernel<4><<<down_blocks, 64, 0, st>>>(c); break;
            case 5: gr_down_exact_w64_v4_kernel<5><<<down_blocks, 64, 0, st>>>(c); break;
            case 6: gr_down_exact_w64_v4_kernel<6><<<down_blocks, 64, 0, st>>>(c); break;
            case 7: gr_down_exact_w64_v4_kernel<7><<<down_blocks, 64, 0, st>>>(c); break;
            default: gr_down_exact_w64_v4_kernel<8><<<down_blocks, 64, 0, st>>>(c); break;
        }
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        switch (n_tok) {
            case 1: gr_up_q8_w64_v4_kernel<1><<<N / 32, 256, 0, st>>>(c); break;
            case 2: gr_up_q8_w64_v4_kernel<2><<<N / 32, 256, 0, st>>>(c); break;
            case 3: gr_up_q8_w64_v4_kernel<3><<<N / 32, 256, 0, st>>>(c); break;
            case 4: gr_up_q8_w64_v4_kernel<4><<<N / 32, 256, 0, st>>>(c); break;
            case 5: gr_up_q8_w64_v4_kernel<5><<<N / 32, 256, 0, st>>>(c); break;
            case 6: gr_up_q8_w64_v4_kernel<6><<<N / 32, 256, 0, st>>>(c); break;
            case 7: gr_up_q8_w64_v4_kernel<7><<<N / 32, 256, 0, st>>>(c); break;
            default: gr_up_q8_w64_v4_kernel<8><<<N / 32, 256, 0, st>>>(c); break;
        }
        return;
    }
    unsigned int* bar = g_exact_persist_bar[dev].load(std::memory_order_acquire);
    unsigned int* d_ab = g_exact_persist_dabort[dev].load(std::memory_order_acquire);
    const int nb = g_exact_persist_nb[dev].load(std::memory_order_relaxed);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    if (mode == kExactModeW64V4Persist) {
        switch (n_tok) {
            case 1: gr_exact_persist_w64_v4_kernel<1><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            case 2: gr_exact_persist_w64_v4_kernel<2><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            case 3: gr_exact_persist_w64_v4_kernel<3><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            case 4: gr_exact_persist_w64_v4_kernel<4><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            case 5: gr_exact_persist_w64_v4_kernel<5><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            case 6: gr_exact_persist_w64_v4_kernel<6><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            case 7: gr_exact_persist_w64_v4_kernel<7><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            default: gr_exact_persist_w64_v4_kernel<8><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
        }
    } else if (mode == kExactModeW32V5Persist) {
        switch (n_tok) {
            case 1: gr_exact_persist_w32_v5_kernel<1><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            case 2: gr_exact_persist_w32_v5_kernel<2><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            case 3: gr_exact_persist_w32_v5_kernel<3><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            case 4: gr_exact_persist_w32_v5_kernel<4><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            case 5: gr_exact_persist_w32_v5_kernel<5><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            case 6: gr_exact_persist_w32_v5_kernel<6><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            case 7: gr_exact_persist_w32_v5_kernel<7><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            default: gr_exact_persist_w32_v5_kernel<8><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
        }
    } else if (mode == kExactModeV3) {
        switch (n_tok) {
            case 1: gr_exact_persist_v3_kernel<1><<<nb, 512, 0, st>>>(c, bar, d_ab); break;
            case 2: gr_exact_persist_v3_kernel<2><<<nb, 512, 0, st>>>(c, bar, d_ab); break;
            case 3: gr_exact_persist_v3_kernel<3><<<nb, 512, 0, st>>>(c, bar, d_ab); break;
            case 4: gr_exact_persist_v3_kernel<4><<<nb, 512, 0, st>>>(c, bar, d_ab); break;
            case 5: gr_exact_persist_v3_kernel<5><<<nb, 512, 0, st>>>(c, bar, d_ab); break;
            case 6: gr_exact_persist_v3_kernel<6><<<nb, 512, 0, st>>>(c, bar, d_ab); break;
            case 7: gr_exact_persist_v3_kernel<7><<<nb, 512, 0, st>>>(c, bar, d_ab); break;
            default: gr_exact_persist_v3_kernel<8><<<nb, 512, 0, st>>>(c, bar, d_ab); break;
        }
    } else if (mode == kExactModeV2) {
        switch (n_tok) {
            case 1: gr_exact_persist_v2_kernel<1><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            case 2: gr_exact_persist_v2_kernel<2><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            case 3: gr_exact_persist_v2_kernel<3><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            case 4: gr_exact_persist_v2_kernel<4><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            case 5: gr_exact_persist_v2_kernel<5><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            case 6: gr_exact_persist_v2_kernel<6><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            case 7: gr_exact_persist_v2_kernel<7><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
            default: gr_exact_persist_v2_kernel<8><<<nb, 256, 0, st>>>(c, bar, d_ab); break;
        }
    } else {
        switch (n_tok) {
            case 1: gr_exact_persist_kernel<1><<<nb, 512, 0, st>>>(c, bar, d_ab); break;
            case 2: gr_exact_persist_kernel<2><<<nb, 512, 0, st>>>(c, bar, d_ab); break;
            case 3: gr_exact_persist_kernel<3><<<nb, 512, 0, st>>>(c, bar, d_ab); break;
            case 4: gr_exact_persist_kernel<4><<<nb, 512, 0, st>>>(c, bar, d_ab); break;
            case 5: gr_exact_persist_kernel<5><<<nb, 512, 0, st>>>(c, bar, d_ab); break;
            case 6: gr_exact_persist_kernel<6><<<nb, 512, 0, st>>>(c, bar, d_ab); break;
            case 7: gr_exact_persist_kernel<7><<<nb, 512, 0, st>>>(c, bar, d_ab); break;
            default: gr_exact_persist_kernel<8><<<nb, 512, 0, st>>>(c, bar, d_ab); break;
        }
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
}
#endif

#if defined(__HIPCC__)
// ---- AMD: `gr_down_multi` split along K.  The CUDA kernel is one warp per row of w_down (320 + 4 rows), 41
// blocks: on a 60-CU gfx906 that left most of the card idle and read the 6.5 MB matrix at ~100 GB/s.  Here a block
// is 8 wavefronts = 8 rows of one K-slice of 2048 (the slice of every token's xn staged in LDS once), 41 x 5
// blocks, and a second kernel adds the 5 slice sums in a fixed order and runs the epilogue.  A token's result does
// not depend on how many tokens share the window (each column is reduced on its own).
constexpr int GS_SL = 2048;                   // K per slice
constexpr int GS_S = D / GS_SL;               // 5 slices
constexpr int GS_ROWS = LR + HC;              // 324: the down rows, then the inject rows
constexpr int GS_WAVES = 8;
static_assert(D % GS_SL == 0 && GS_SL == 64 * 8 * 4, "a lane takes 4 chunks of 8 per slice");
// the slice sums: a module-scope device array is per device by construction, and needs no allocation during a
// graph capture
__device__ float g_gr_part[GS_S * kFusedGrMaxT * GS_ROWS];
__global__ void __launch_bounds__(GS_WAVES * 64) gr_down_split_kernel(GrMulti m) {
#if defined(__gfx906__)
    float* part = g_gr_part;
    extern __shared__ __align__(16) float tile[];   // [T][GS_SL]
    const int t = threadIdx.x, lane = t & 63, wave = t >> 6;
    const int T = m.T, sl = blockIdx.y;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? wave : blockIdx.x * GS_WAVES + wave;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || wave >= HC));
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * D;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow) + sl * (GS_SL / 8);
    uint4 wv[4];
    if (active) {
#pragma unroll
        for (int q = 0; q < 4; ++q) wv[q] = __ldg(w4 + lane + 64 * q);
    }
    const float4* src4 = reinterpret_cast<const float4*>(m.xn);
    float4* tile4 = reinterpret_cast<float4*>(tile);
    for (int i = t; i < T * (GS_SL / 4); i += GS_WAVES * 64) {
        const int k = i / (GS_SL / 4), off = i - k * (GS_SL / 4);
        tile4[i] = src4[((size_t) k * D + (size_t) sl * GS_SL) / 4 + off];
    }
    __syncthreads();
    if (!active) return;
    float acc[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int j = lane + 64 * q;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k)
            if (k < T) acc[k] += dot8(wv[q], tile + k * GS_SL + j * 8);
    }
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) {
        if (k >= T) break;
        float v = acc[k];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
        if (lane == 0) part[((size_t) sl * kFusedGrMaxT + k) * GS_ROWS + (inject_block ? LR + row : row)] = v;
    }
#else
    (void) m;
#endif
}
__global__ void gr_down_finish_kernel(GrMulti m) {
    const float* part = g_gr_part;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = i / GS_ROWS, r = i - k * GS_ROWS;
    if (k >= m.T) return;
    const bool inject = r >= LR;
    if (inject && m.a[0].w_inject == nullptr) return;
    float s = 0.0f;
#pragma unroll
    for (int sl = 0; sl < GS_S; ++sl) s += part[((size_t) sl * kFusedGrMaxT + k) * GS_ROWS + r];
    if (inject) {
        m.a[k].inject_out[r - LR] = s;
    } else {
        const float x = s / (float) HC;
        m.a[k].lo[r] = x / (1.0f + __expf(-x));
    }
}

#endif

// ================================ S23 experiment (STRATA_HC_Q8=1): the read with the GGUF's Q8_0 projections ======
// The pack holds the hyper-connection projections as BF16 (iq_pack.py --compat-bf16 rounds the GGUF's Q8_0 values to
// BF16: 1.20 GiB per verify step); this read takes the Q8_0 bytes as stored (0.65 GiB - and the GGUF's own values,
// not a rounding of them).  The layout is the stream split of the v3 read above, at 4 chunks per stream: `down` runs
// on (10 groups of 32 rows + the inject rows) x 16 chunks of 640 columns = 176 blocks, each staging its chunk of
// R' * w_norm (unscaled) for the T tokens and writing the chunk's partial dots and sums of squares; `up` sums them
// per stream in a fixed order, applies rs, SwiGLU-free silu, and runs the default epilogue.  Another summation order
// and other weights than the default read: an output-changing step (measured, quality-checked).
constexpr int Q8B = 34;                             // Q8_0 block: fp16 d + 32 int8
constexpr int Q8_RPW = 4;                           // down rows per warp
constexpr int Q8_RG = LR / (WARPS * Q8_RPW);        // 10 row groups (+1: the inject rows)
// the chunk width: the largest multiple of 128 up to 1024 that divides n_embd (Flash-Next's 2560: 640, as before; q4_lite's 2048: 1024; 3072: 1024;
// 4096: 1024: at most 16 chunks of the scratch's room), so a stream is a whole number of chunks and no column of D is left out (a fixed 640 left D % 640 columns unread at 2048/3072/4096)
constexpr int q8_chunk_cols(int n) {
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    const int cap = 512;
#else
    const int cap = 1024;
#endif
    int best = 128;
    for (int k = 128; k <= cap; k += 128) if (n % k == 0) best = k;
    return best;
}
constexpr int Q8_KC = q8_chunk_cols(N), Q8_NKC = D / Q8_KC;      // 16 chunks, 4 per stream in Flash-Next
static_assert(N % Q8_KC == 0 && D % Q8_KC == 0, "fused_gr Q8_0 read: n_embd must be a multiple of 128 (chunks of the largest such width <= 1024)");
static_assert(LR % (WARPS * 4) == 0, "fused_gr Q8_0 read: hc_lr must be a multiple of 32");
constexpr int Q8_CPS = N / Q8_KC;                   // chunks per stream
constexpr int Q8_UPS = (LR + 127) / 128;            // steps of 128 values along an up row: 3 up to hc_lr 384 (Flash-Next 320), 4 for 512 (a fixed 3 dropped columns 384-511)
constexpr int Q8_SPB = Q8_KC / 128;                 // 5 steps of 4 Q8_0 blocks (8 lanes x 4 values each)
#if defined(__HIPCC__)
__device__ __forceinline__ uint32_t q8_ld16(const uint8_t* p) { return *(const uint16_t*) p; }
#else
__device__ __forceinline__ uint32_t q8_ld16(const uint8_t* p) { return __ldg(reinterpret_cast<const uint16_t*>(p)); }
#endif
__device__ __forceinline__ uint32_t q8_smem_ld16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ uint32_t q8_ld32(const uint8_t* p) {
#if defined(__HIPCC__) && defined(__GFX10__)
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    int o0 = 0;
    int o1 = 1;
    asm("" : "+v"(o0));
    asm("" : "+v"(o1));
    return static_cast<uint32_t>(p16[o0]) | (static_cast<uint32_t>(p16[o1]) << 16);
#elif defined(__HIPCC__)
    return q8_ld16(p) | (q8_ld16(p + 2) << 16);
#else
    return (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p)) |
           ((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p + 2)) << 16);
#endif
}
__device__ __forceinline__ float q8_half(uint32_t h) { return __half2float(__ushort_as_half((unsigned short) h)); }
__device__ __forceinline__ float4 q8_four(uint32_t q, float d) {
    return make_float4(d * (float) (int8_t) (q & 255u), d * (float) (int8_t) ((q >> 8) & 255u),
                       d * (float) (int8_t) ((q >> 16) & 255u), d * (float) (int8_t) (q >> 24));
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_down_q8_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == Q8_RG;
    // S25: the inject rows are F32 in the GGUF with BF16-exact values, so by default they are read as the pack's BF16
    // (exact); a Q8_0 copy (STRATA_HC_Q8_INJECT=1) is the other option
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : Q8_RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * Q8_RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;       // lanes 8b..8b+7: one Q8_0 block, 4 values each
    uint32_t q[Q8_RPW][Q8_SPB];
    float dq[Q8_RPW][Q8_SPB];
#pragma unroll
    for (int r = 0; r < Q8_RPW; ++r) {
        if (r >= nrows || inj_bf16) break;
        const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const uint8_t* blk = row + (4 * s + bl) * Q8B;
            dq[r][s] = q8_half(q8_ld16(blk));
            q[r][s] = q8_ld32(blk + 2 + 4 * sub);
        }
    }
    float ssp[T];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        ssp[k] = 0.0f;
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
        for (int i = t; i < Q8_KC / 4; i += THREADS) {
            const int col = kc * Q8_KC + 4 * i;
            float4 r = *reinterpret_cast<const float4*>(a.R + col);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = *reinterpret_cast<const float4*>(a.w_norm + col);
            ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            *reinterpret_cast<float4*>(&xs[k][4 * i]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float v = warp_sum(ssp[k]);
        if (lane == 0) red[warp][k] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;
#pragma unroll
    for (int r = 0; r < Q8_RPW; ++r) {
        if (r >= nrows) break;
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                w = q8_four(q[r][s], dq[r][s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float v = warp_sum(acc[k]);
            if (lane == 0) part[((size_t) k * Q8_NKC + kc) * PR + prow] = v;
        }
    }
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_up_q8_kernel(GrMulti m, const float* __restrict__ part,
                                                           const float* __restrict__ ssg) {
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || (m.a[k].w_inject == nullptr && m.a[k].q8_inject == nullptr))) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            lo[k][r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    __syncthreads();
    constexpr int RPW8 = HC * UPM_COLS / WARPS;     // 8 rows per warp
#pragma unroll 1
    for (int qq = 0; qq < RPW8; ++qq) {
        const int r = warp + qq * WARPS;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
        float4 w[Q8_UPS];
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {   // lane: values 4 lane + 128 s (the third step: lanes 0-15)
            const int v = 4 * lane + 128 * s;
            if (v < LR) {
                const uint8_t* blk = row + (v >> 5) * Q8B;
                w[s] = q8_four(q8_ld32(blk + 2 + (v & 31)), q8_half(q8_ld16(blk)));
            } else {
                w[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float acc = 0.0f;
#pragma unroll
            for (int s = 0; s < Q8_UPS; ++s) {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                    acc = fmaf(w[s].x, x.x, acc); acc = fmaf(w[s].y, x.y, acc);
                    acc = fmaf(w[s].z, x.z, acc); acc = fmaf(w[s].w, x.w, acc);
                }
            }
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsS[lane][c];
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE
}


// STRATA_HC_Q8 on HIP gfx12: gr_up_q8_kernel with 32 columns / 512 threads a block, so a block owns a whole q8_1 group
// (STRATA_QFUSE_HC: no counter, no fence; the same arithmetic per value as gr_up_q8_kernel)
template <int T, int G = 1>
__global__ void __launch_bounds__(Q32_THREADS) gr_up_q8_q32_kernel(GrMulti m, const float* __restrict__ part,
                                                           const float* __restrict__ ssg, bool lds_dpp = true) {
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][Q32_COLS];
    __shared__ float mixed_s[T][Q32_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * Q32_COLS;
    constexpr int RPW8 = HC * Q32_COLS / Q32_WARPS;     // 8 rows per warp
    constexpr int NG = RPW8 / G;
    constexpr int NB = 1;
    float4 w[NB][G][Q8_UPS];
    float rvA[NB][G], wnA[NB][G], boA[NB][G], ipA[NB][G];
    bool applyA[NB][G];
    // G rows a warp are loaded together (weights, R, w_norm, bo, inj) before the first of them is computed and stored: the in-place
    // R_out store of one row otherwise ends the loads the compiler could issue for the next (G = 1 is the plain one-row loop).  (A
    // pipelined variant, STRATA_GR_Q32_PL, was removed in 0.2.13: no gain over G = 2.)
    // Every row's arithmetic is unchanged, so the outputs are bitwise the same.
    auto load_grp = [&](int qq0, int bf) {
#pragma unroll
        for (int gg = 0; gg < G; ++gg) {
            const int r = warp + (qq0 + gg) * Q32_WARPS;
            const int c = r / Q32_COLS, dd = r - c * Q32_COLS, i = c * N + d0 + dd;
            const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
#pragma unroll
            for (int s = 0; s < Q8_UPS; ++s) {   // lane: values 4 lane + 128 s (the third step: lanes 0-15)
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const uint8_t* blk = row + (v >> 5) * Q8B;
                    w[bf][gg][s] = q8_four(q8_ld32(blk + 2 + (v & 31)), q8_half(q8_ld16(blk)));
                } else {
                    w[bf][gg][s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            rvA[bf][gg] = 0.0f; wnA[bf][gg] = 0.0f; boA[bf][gg] = 0.0f; ipA[bf][gg] = 0.0f;
            applyA[bf][gg] = false;
            if (lane < T) {
                const FusedGrArgs& a = m.a[lane];
                rvA[bf][gg] = a.R[i];
                wnA[bf][gg] = a.w_norm[i];
                applyA[bf][gg] = a.apply;
                if (applyA[bf][gg]) { boA[bf][gg] = a.bo_prev[d0 + dd]; ipA[bf][gg] = a.inj_prev[c]; }
            }
        }
    };
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += Q32_THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || (m.a[k].w_inject == nullptr && m.a[k].q8_inject == nullptr))) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            lo[k][r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    __syncthreads();
#pragma unroll
    for (int sg = 0; sg < NG; ++sg) {
        const int bf = 0;
        load_grp(sg * G, 0);
#pragma unroll
        for (int gg = 0; gg < G; ++gg) {
            const int r = warp + (sg * G + gg) * Q32_WARPS;
            const int c = r / Q32_COLS, dd = r - c * Q32_COLS, i = c * N + d0 + dd;
            float rv = rvA[bf][gg];
            float mine = 0.0f;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                float acc = 0.0f;
#pragma unroll
                for (int s = 0; s < Q8_UPS; ++s) {
                    const int v = 4 * lane + 128 * s;
                    if (v < LR) {
                        const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                        acc = fmaf(w[bf][gg][s].x, x.x, acc); acc = fmaf(w[bf][gg][s].y, x.y, acc);
                        acc = fmaf(w[bf][gg][s].z, x.z, acc); acc = fmaf(w[bf][gg][s].w, x.w, acc);
                    }
                }
                acc = warp_sum(acc);
                if (lane == k) mine = acc;
            }
            if (lane < T) {
                if (applyA[bf][gg]) {
                    rv = fmaf(boA[bf][gg], 2.0f * sigmoidf_(ipA[bf][gg] / (float) HC), rv);
                    m.a[lane].R_out[i] = rv;
                }
                const float x = rv * wnA[bf][gg] * rsS[lane][c];
                g[lane][c][dd] = x * sigmoidf_(mine);
            }
        }
    }
    __syncthreads();
    for (int i = t; i < T * Q32_COLS; i += Q32_THREADS) {
        const int k = i / Q32_COLS, col = i - k * Q32_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        const float v = sum / (float) HC;
        m.a[k].mixed[d0 + col] = v;
        mixed_s[k][col] = v;
    }
    __syncthreads();
    // the block owns the whole q8_1 group (32 columns): quantize it here (gr_up_q32_kernel's tail), no counter, no fence
    if (m.a[0].q8_mixed != nullptr && warp < T) {
        const float xi = lds_dpp ? mixed_s[warp][lane] : m.a[warp].mixed[d0 + lane];
        float amax, sum;
        if (lds_dpp) {
            amax = warp_max(fabsf(xi));
            sum = warp_sum(xi);
        } else {
            amax = fabsf(xi);
            sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + d0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}



// S26 STRATA_TSUM=1: gr_down_q8_kernel / gr_up_q8_kernel with each row's T per-token warp sums (and the sums of
// squares) as one transposed butterfly (s26_tsum.cuh): bitwise the same values (S26 ws4 harness, every output equal,
// T 1-4: 1.00 / 1.03 / 1.03 / 1.15x per read). PF (all rows' weights in registers before the part / lo phase) was
// slower (0.92-1.03x) and is off.
using s26ts::tsum;
using s26ts::tsum_token;
using s26ts::tsum_lane;
using s26ts::pow2_ceil;
// gr_down_q8_kernel / gr_up_q8_kernel with every per-token warp sum done as one transposed butterfly per row (tsum)
template <int T, int RPW = Q8_RPW, bool PFS = false>
__global__ void __launch_bounds__(THREADS) gr_down_q8_fast_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    uint32_t q[RPW][Q8_SPB];
    float dq[RPW][Q8_SPB];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows || inj_bf16) break;
        const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const uint8_t* blk = row + (4 * s + bl) * Q8B;
            dq[r][s] = q8_half(q8_ld16(blk));
            q[r][s] = q8_ld32(blk + 2 + 4 * sub);
        }
    }
    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    if constexpr (PFS) {
        // the staging loads of all T tokens issued together (Q8_KC / 4 = 160 <= THREADS, so each thread has at most one chunk a token):
        // the plain loop below ends every token's loads with a store to shared memory and waits a memory latency a token.  The same
        // values in the same operation order.
        static_assert(Q8_KC / 4 <= THREADS, "one staging chunk a thread");
        if (t < Q8_KC / 4) {
            const int col = kc * Q8_KC + 4 * t;
            float4 rr[T], bb[T], gn[T];
            float gwk[T];
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const FusedGrArgs& a = m.a[k];
                rr[k] = *reinterpret_cast<const float4*>(a.R + col);
                gn[k] = *reinterpret_cast<const float4*>(a.w_norm + col);
                gwk[k] = 0.0f;
                if (a.apply) {
                    bb[k] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                    gwk[k] = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
                }
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                float4 r = rr[k];
                if (m.a[k].apply) {
                    const float4 b = bb[k];
                    r.x = fmaf(b.x, gwk[k], r.x); r.y = fmaf(b.y, gwk[k], r.y);
                    r.z = fmaf(b.z, gwk[k], r.z); r.w = fmaf(b.w, gwk[k], r.w);
                }
                const float4 g = gn[k];
                ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;   // the released order (0.1.75.1): the fmaf chain moved RMS by an ulp
                *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
            }
        }
    } else {
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
        for (int i = t; i < Q8_KC / 4; i += THREADS) {
            const int col = kc * Q8_KC + 4 * i;
            float4 r = *reinterpret_cast<const float4*>(a.R + col);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = *reinterpret_cast<const float4*>(a.w_norm + col);
            ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;   // the released order (0.1.75.1): the fmaf chain moved RMS by an ulp
            *reinterpret_cast<float4*>(&xs[k][4 * i]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
    }
    {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows) break;
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                w = q8_four(q[r][s], dq[r][s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    }
}

template <int T, int RPW = Q8_RPW, bool STREAM_LOAD = true>
__global__ void __launch_bounds__(THREADS, 2) gr_down_q8_sm70_kernel(GrMulti m, float* __restrict__ part,
                                                                      float* __restrict__ ssg) {
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    uint32_t q_pre[STREAM_LOAD ? 1 : RPW][STREAM_LOAD ? 1 : Q8_SPB];
    float dq_pre[STREAM_LOAD ? 1 : RPW][STREAM_LOAD ? 1 : Q8_SPB];
    if constexpr (!STREAM_LOAD) {
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (r >= nrows || inj_bf16) break;
            const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
            for (int s = 0; s < Q8_SPB; ++s) {
                const uint8_t* blk = row + (4 * s + bl) * Q8B;
                dq_pre[r][s] = q8_half(q8_ld16(blk));
                q_pre[r][s] = q8_ld32(blk + 2 + 4 * sub);
            }
        }
    }
    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
        for (int i = t; i < Q8_KC / 4; i += THREADS) {
            const int col = kc * Q8_KC + 4 * i;
            float4 r = *reinterpret_cast<const float4*>(a.R + col);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = *reinterpret_cast<const float4*>(a.w_norm + col);
            ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            *reinterpret_cast<float4*>(&xs[k][4 * i]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
    {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;
#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows) break;
        uint32_t qs[STREAM_LOAD ? Q8_SPB : 1];
        float dqs[STREAM_LOAD ? Q8_SPB : 1];
        if constexpr (STREAM_LOAD) {
            if (!inj_bf16) {
                const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
                for (int s = 0; s < Q8_SPB; ++s) {
                    const uint8_t* blk = row + (4 * s + bl) * Q8B;
                    dqs[s] = q8_half(q8_ld16(blk));
                    qs[s] = q8_ld32(blk + 2 + 4 * sub);
                }
            }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else if constexpr (STREAM_LOAD) {
                w = q8_four(qs[s], dqs[s]);
            } else {
                w = q8_four(q_pre[r][s], dq_pre[r][s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    }
}

template <int T, bool PF = false>
__global__ void __launch_bounds__(THREADS) gr_up_q8_fast_kernel(GrMulti m, const float* __restrict__ part,
                                                                const float* __restrict__ ssg) {
    constexpr int P = pow2_ceil(T);
    constexpr int RPW8 = HC * UPM_COLS / WARPS;
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    // PF: every row's weights in registers before the part / lo phase (its latency hides the weight read)
    uint32_t pq[PF ? RPW8 : 1][Q8_UPS];
    float pd[PF ? RPW8 : 1][Q8_UPS];
    if constexpr (PF) {
#pragma unroll
        for (int qq = 0; qq < RPW8; ++qq) {
            const int r = warp + qq * WARPS;
            const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
            const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
#pragma unroll
            for (int s = 0; s < Q8_UPS; ++s) {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const uint8_t* blk = row + (v >> 5) * Q8B;
                    pq[qq][s] = q8_ld32(blk + 2 + (v & 31));
                    pd[qq][s] = q8_half(q8_ld16(blk));
                } else {
                    pq[qq][s] = 0u; pd[qq][s] = 0.0f;
                }
            }
        }
    }
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || (m.a[k].w_inject == nullptr && m.a[k].q8_inject == nullptr))) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            lo[k][r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    __syncthreads();
#pragma unroll(PF ? RPW8 : 2)
    for (int qq = 0; qq < RPW8; ++qq) {
        const int r = warp + qq * WARPS;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
        float4 w[Q8_UPS];
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {
            const int v = 4 * lane + 128 * s;
            if (PF) {
                w[s] = v < LR ? q8_four(pq[PF ? qq : 0][s], pd[PF ? qq : 0][s]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            } else if (v < LR) {
                const uint8_t* blk = row + (v >> 5) * Q8B;
                w[s] = q8_four(q8_ld32(blk + 2 + (v & 31)), q8_half(q8_ld16(blk)));
            } else {
                w[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (owner) {
            const FusedGrArgs& a = m.a[tk];
            rv = a.R[i];
            wn = a.w_norm[i];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
#pragma unroll
            for (int s = 0; s < Q8_UPS; ++s) {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                    acc[k] = fmaf(w[s].x, x.x, acc[k]); acc[k] = fmaf(w[s].y, x.y, acc[k]);
                    acc[k] = fmaf(w[s].z, x.z, acc[k]); acc[k] = fmaf(w[s].w, x.w, acc[k]);
                }
            }
        }
        const float mine = tsum<P>(acc, lane);
        if (owner) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[tk].R_out[i] = rv;
            }
            const float x = rv * wn * rsS[tk][c];
            g[tk][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_mid_q8_kernel(GrMulti m, const float* __restrict__ part,
                                                            const float* __restrict__ ssg) {
    const int t = threadIdx.x, k = blockIdx.x;
    __shared__ float rsS[HC];
    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + t * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[t] = r;
        m.a[k].rs[t] = r;
    }
    __syncthreads();
    for (int r = t; r < PR; r += THREADS) {
        if (r >= LR && m.a[k].w_inject == nullptr && m.a[k].q8_inject == nullptr) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
}

template <int T, int UCOLS>
__global__ void __launch_bounds__(THREADS, (T <= 4) ? 4 : ((UCOLS >= 16 && T >= 8) ? 2 : 3)) gr_up_q8_split_kernel(GrMulti m) {
    constexpr int P = pow2_ceil(T);
    constexpr int RPW_U = HC * UCOLS / WARPS;
    static_assert((HC * UCOLS) % WARPS == 0 && RPW_U >= 1, "up_split geometry");
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UCOLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UCOLS;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        rsS[k][c] = m.a[k].rs[c];
    }
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        lo[k][r] = m.a[k].lo[r];
    }
    __syncthreads();
#pragma unroll 1
    for (int qq = 0; qq < RPW_U; ++qq) {
        const int r = warp + qq * WARPS;
        const int c = r / UCOLS, dd = r - c * UCOLS, i = c * N + d0 + dd;
        const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
        float4 w[Q8_UPS];
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {
            const int v = 4 * lane + 128 * s;
            if (v < LR) {
                const uint8_t* blk = row + (v >> 5) * Q8B;
                w[s] = q8_four(q8_ld32(blk + 2 + (v & 31)), q8_half(q8_ld16(blk)));
            } else {
                w[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (owner) {
            const FusedGrArgs& a = m.a[tk];
            rv = a.R[i];
            wn = a.w_norm[i];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
#pragma unroll
            for (int s = 0; s < Q8_UPS; ++s) {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                    acc[k] = fmaf(w[s].x, x.x, acc[k]); acc[k] = fmaf(w[s].y, x.y, acc[k]);
                    acc[k] = fmaf(w[s].z, x.z, acc[k]); acc[k] = fmaf(w[s].w, x.w, acc[k]);
                }
            }
        }
        const float mine = tsum<P>(acc, lane);
        if (owner) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[tk].R_out[i] = rv;
            }
            const float x = rv * wn * rsS[tk][c];
            g[tk][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UCOLS; i += THREADS) {
        const int k = i / UCOLS, col = i - k * UCOLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if constexpr (UCOLS == UPM_COLS) {
        if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);
    }
}

#if !defined(__HIPCC__)
static_assert(((D / 32) * Q8B) % 4 == 0 && ((Q8_KC / 32) * Q8B) % 4 == 0 && ((LR / 32) * Q8B) % 4 == 0,
              "q8 row/chunk 4B alignment");

// Coalesced warp-wide load of nblocks (2 or 4) Q8_0 blocks via 32-bit __ldg + __shfl_sync (nblocks*34B).
__device__ __forceinline__ void q8_load4blocks_warp(const uint8_t* base, int lane, int nblocks,
                                                    uint32_t& q_out, float& d_out) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(base);
    const int nwords = (nblocks * Q8B) >> 2;  // nblocks=4 -> 34 words, nblocks=2 -> 17 words
    const uint32_t w_lo = (lane < nwords) ? __ldg(p32 + lane) : 0u;
    const uint32_t w_hi = (lane + 32 < nwords) ? __ldg(p32 + 32 + lane) : 0u;
    const int bl = lane >> 3, sub = lane & 7;
    const int dw_idx = (bl * 17) >> 1;
    const uint32_t dw = __shfl_sync(0xffffffffu, w_lo, dw_idx);
    const int w0_idx = ((bl * 17 + 1) >> 1) + sub;
    const uint32_t a = __shfl_sync(0xffffffffu, w_lo, w0_idx & 31);
    const uint32_t ah = __shfl_sync(0xffffffffu, w_hi, w0_idx & 31);
    const uint32_t b = __shfl_sync(0xffffffffu, w_lo, (w0_idx + 1) & 31);
    if (bl < nblocks) {
        d_out = q8_half((dw >> ((bl & 1) << 4)) & 0xffffu);
        if ((bl & 1) == 0) {
            q_out = __funnelshift_r(a, b, 16);
        } else {
            q_out = (w0_idx < 32) ? a : ah;
        }
    } else {
        d_out = 0.0f;
        q_out = 0u;
    }
}

template <int T, int RPW = Q8_RPW>
__global__ void __launch_bounds__(THREADS, (T <= 4) ? 4 : 3) gr_down_q8_sm70_v2_kernel(GrMulti m, float* __restrict__ part,
                                                                                          float* __restrict__ ssg) {
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    static_assert(Q8_KC / 4 <= THREADS, "single-pass staging");
    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    if (t < Q8_KC / 4) {
        const int col = kc * Q8_KC + 4 * t;
        const float4 g = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
            float4 r = *reinterpret_cast<const float4*>(a.R + col);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
    {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;
#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows) break;
        uint32_t qs[Q8_SPB];
        float dqs[Q8_SPB];
        if (!inj_bf16) {
            const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
            for (int s = 0; s < Q8_SPB; ++s) {
                q8_load4blocks_warp(row + (size_t) (4 * s) * Q8B, lane, 4, qs[s], dqs[s]);
            }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                w = q8_four(qs[s], dqs[s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    }
}

template <int T, int UCOLS>
__global__ void __launch_bounds__(THREADS, (T <= 4) ? 4 : 3) gr_up_q8_split_v2_kernel(GrMulti m) {
    constexpr int P = pow2_ceil(T);
    constexpr int RPW_U = HC * UCOLS / WARPS;
    static_assert((HC * UCOLS) % WARPS == 0 && RPW_U >= 1 && (LR % 4) == 0 && (LR / 4) <= THREADS && (T * UCOLS) <= THREADS,
                  "up_split_v2 geometry");
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UCOLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UCOLS;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        rsS[k][c] = m.a[k].rs[c];
    }
    if (t < LR / 4) {
#pragma unroll
        for (int k = 0; k < T; ++k) {
            *reinterpret_cast<float4*>(&lo[k][4 * t]) = *reinterpret_cast<const float4*>(m.a[k].lo + 4 * t);
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int qq = 0; qq < RPW_U; ++qq) {
        const int r = warp + qq * WARPS;
        const int c = r / UCOLS, dd = r - c * UCOLS, i = c * N + d0 + dd;
        const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
        uint32_t qs[Q8_UPS];
        float dqs[Q8_UPS];
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {
            const int rem = (LR / 32) - 4 * s;
            const int nb = rem >= 4 ? 4 : rem;
            if (nb >= 2 && (nb & 1) == 0) {
                q8_load4blocks_warp(row + (size_t) (4 * s) * Q8B, lane, nb, qs[s], dqs[s]);
            } else {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const uint8_t* blk = row + (v >> 5) * Q8B;
                    dqs[s] = q8_half(q8_ld16(blk));
                    qs[s] = q8_ld32(blk + 2 + (v & 31));
                } else {
                    dqs[s] = 0.0f;
                    qs[s] = 0u;
                }
            }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {
            const int v = 4 * lane + 128 * s;
            if (v < LR) {
                const float4 w = q8_four(qs[s], dqs[s]);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                    acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                    acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
                }
            }
        }
        const float mine = tsum<P>(acc, lane);
        if (owner) g[tk][c][dd] = sigmoidf_(mine);
    }
    __syncthreads();
    if (t < T * UCOLS) {
        const int k = t / UCOLS, col = t - k * UCOLS;
        const FusedGrArgs& a = m.a[k];
        const bool apply = a.apply;
        const float bo = apply ? a.bo_prev[d0 + col] : 0.0f;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const int i = c * N + d0 + col;
            float rv = a.R[i];
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), rv);
                a.R_out[i] = rv;
            }
            const float x = __fmul_rn(__fmul_rn(rv, a.w_norm[i]), rsS[k][c]);
            sum = __fadd_rn(sum, __fmul_rn(x, g[k][c][col]));
        }
        a.mixed[d0 + col] = sum / (float) HC;
    }
    if constexpr (UCOLS == UPM_COLS) {
        if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);
    }
}

template <int T> void configure_q8_sm70_carveout_t() {
    (void) cudaFuncSetAttribute(gr_down_q8_sm70_kernel<T, 4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(gr_down_q8_sm70_v2_kernel<T, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(gr_up_q8_split_kernel<T, 16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(gr_up_q8_split_v2_kernel<T, 16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(gr_up_q8_split_kernel<T, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(gr_up_q8_split_kernel<T, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(gr_up_q8_split_kernel<T, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}
void configure_q8_sm70_carveout() {
    configure_q8_sm70_carveout_t<1>();
    configure_q8_sm70_carveout_t<2>();
    configure_q8_sm70_carveout_t<3>();
    configure_q8_sm70_carveout_t<4>();
    configure_q8_sm70_carveout_t<5>();
    configure_q8_sm70_carveout_t<6>();
    configure_q8_sm70_carveout_t<7>();
    configure_q8_sm70_carveout_t<8>();
    (void) cudaGetLastError();
}
#endif

// Clean-room MIT sm_80+ INT8 Tensor Core Q8_0 hyper-connection read (STRATA_HC_Q8_TC, default ON on sm_80+ CUDA when
// STRATA_HC_Q8=1; =0 disables). Quantizes the block's smem activations to int8 + per-32 FP32 scale on the fly and runs
// mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 across all T<=8 tokens simultaneously (zero spills, 6-15 KB smem).
#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define STRATA_GR_Q8_TC_SM80 1
#else
#define STRATA_GR_Q8_TC_SM80 0
#endif

#if STRATA_GR_Q8_TC_SM80
__device__ __forceinline__ void gr_mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                   uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gr_mma_bf16_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t gr_f32x2_to_bf16x2(float f0, float f1) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(f0), "f"(f1));
    return out;
}

__device__ __forceinline__ uint32_t gr_i8x2_to_bf16x2(int8_t v0, int8_t v1) {
    return gr_f32x2_to_bf16x2((float) v0, (float) v1);
}
#endif

// Clean-room MIT sm_80+ BF16 Tensor Core Q8_0 hyper-connection read (STRATA_HC_Q8_BF16TC, default ON on sm_80+ CUDA
// when STRATA_HC_Q8=1; =0 disables). Every int8 weight in [-128..127] is bit-exact in BF16 (8-bit significand), and
// BF16 activations preserve full FP32 exponent range (zero outlier clipping on R*w_norm and 320-dim SiLU(lo)).
// Coalesced warp-wide weight loads into smem + mma.m16n8k16.f32.bf16.bf16.f32 across all T<=8 tokens simultaneously.
template <int T>
__global__ void __launch_bounds__(THREADS) gr_down_q8_bf16tc_kernel(GrMulti m, float* __restrict__ part,
                                                                    float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB = Q8_KC / 32;            // 20 Q8_0 blocks for Flash-Next (640 cols)
    constexpr int ROW_BYTES = NB * Q8B;       // 680 bytes per row chunk (multiple of 4)
    constexpr int ROW_U32 = ROW_BYTES / 4;    // 170 uint32s per row chunk
    constexpr int TC_RG = LR / 32;            // 10 row groups of 32 rows (+1 inject group)
    __shared__ alignas(16) uint16_t xs_bf[8][Q8_KC];     // 10,240 B (BF16 activations, full FP32 exponent range)
    __shared__ float red_b[8][NB];                       //    640 B (deterministic ssp per block)
    __shared__ alignas(16) uint32_t s_w[16][ROW_U32];    // 10,880 B (16 rows x 680 B, 100% coalesced load)
    __shared__ float p_acc[WARPS][8][16];                //  4,096 B (total ~26 KB -> 3-4 CTAs/SM!)

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = (rg == TC_RG);

    for (int kb = warp; kb < T * NB; kb += WARPS) {
        const int k = kb / NB;
        const int b = kb - k * NB;
        const FusedGrArgs& a = m.a[k];
        const int col = kc * Q8_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (rg == 0 && lane == 0) red_b[k][b] = ss_blk;
        const float xv = r * a.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < NB; ++b) s += red_b[t][b];
        ssg[t * Q8_NKC + kc] = s;
    }

    if (inj) {
        const bool have_inj = (m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr);
        if (!have_inj || warp >= HC) return;
        const bool inj_bf16 = (m.a[0].q8_inject == nullptr);
        const int r = warp;
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;
        if (inj_bf16) {
            const uint16_t* wr = m.a[0].w_inject + (size_t) r * D + (size_t) kc * Q8_KC;
            for (int b = 0; b < NB; ++b) {
                const float wv = __uint_as_float((uint32_t) wr[b * 32 + lane] << 16);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                    acc[k] = fmaf(wv, xv, acc[k]);
                }
            }
        } else {
            const uint8_t* wr = m.a[0].q8_inject + (size_t) r * (D / 32) * Q8B + (size_t) kc * ROW_BYTES;
            for (int b = 0; b < NB; ++b) {
                const uint8_t* blk = wr + b * Q8B;
                const float dw = q8_half(q8_ld16(blk));
                const float wv = dw * (float) (int8_t) blk[2 + lane];
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                    acc[k] = fmaf(wv, xv, acc[k]);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float v = warp_sum(acc[k]);
            if (lane == 0) part[((size_t) k * Q8_NKC + kc) * PR + LR + r] = v;
        }
        return;
    }

    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const size_t row_stride = (size_t) (D / 32) * Q8B;
    const uint8_t* base_w = m.a[0].q8_down + (size_t) kc * ROW_BYTES;
    const int b_start = (warp * NB) / WARPS;
    const int b_end = ((warp + 1) * NB) / WARPS;

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r_base = rg * 32 + half * 16;
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int lr = warp * 2 + rr;
            const uint8_t* src = base_w + (size_t) (r_base + lr) * row_stride;
            for (int u = lane; u < ROW_U32; u += 32) {
                const uint8_t* p = src + u * 4;
                s_w[lr][u] = q8_ld32(p);
            }
        }
        __syncthreads();

        const uint8_t* w0 = reinterpret_cast<const uint8_t*>(s_w[g]);
        const uint8_t* w1 = reinterpret_cast<const uint8_t*>(s_w[8 + g]);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = b_start; b < b_end; ++b) {
            const uint8_t* blk0 = w0 + b * Q8B;
            const uint8_t* blk1 = w1 + b * Q8B;
            const float dw0 = q8_half(q8_smem_ld16(blk0));
            const float dw1 = q8_half(q8_smem_ld16(blk1));
            const int8_t* q0 = reinterpret_cast<const int8_t*>(blk0 + 2);
            const int8_t* q1 = reinterpret_cast<const int8_t*>(blk1 + 2);
            float db[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int k0 = kh * 16 + 2 * tig;
                const uint32_t a0 = gr_i8x2_to_bf16x2(q0[k0], q0[k0 + 1]);
                const uint32_t a1 = gr_i8x2_to_bf16x2(q1[k0], q1[k0 + 1]);
                const uint32_t a2 = gr_i8x2_to_bf16x2(q0[k0 + 8], q0[k0 + 9]);
                const uint32_t a3 = gr_i8x2_to_bf16x2(q1[k0 + 8], q1[k0 + 9]);
                const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][b * 32 + k0]) : 0u;
                const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][b * 32 + k0 + 8]) : 0u;
                gr_mma_bf16_m16n8k16(db, a0, a1, a2, a3, b0, b1);
            }
            acc[0] = fmaf(dw0, db[0], acc[0]);
            acc[1] = fmaf(dw0, db[1], acc[1]);
            acc[2] = fmaf(dw1, db[2], acc[2]);
            acc[3] = fmaf(dw1, db[3], acc[3]);
        }
        if (t0 < T) { p_acc[warp][t0][g] = acc[0]; p_acc[warp][t0][8 + g] = acc[2]; }
        if (t1 < T) { p_acc[warp][t1][g] = acc[1]; p_acc[warp][t1][8 + g] = acc[3]; }
        __syncthreads();

        for (int idx = t; idx < T * 16; idx += THREADS) {
            const int tk = idx >> 4;
            const int lr = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) sum += p_acc[w][tk][lr];
            part[((size_t) tk * Q8_NKC + kc) * PR + r_base + lr] = sum;
        }
        __syncthreads();
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_up_q8_bf16tc_kernel(GrMulti m, const float* __restrict__ part,
                                                                  const float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;            // 10 Q8_0 blocks for LR=320
    constexpr int NB_HALF = NB_UP / 2;        // 5 Q8_0 blocks per warp
    constexpr int STREAM_BYTES = UPM_COLS * NB_UP * Q8B; // 16 * 340 = 5,440 contiguous bytes per stream
    constexpr int STREAM_U32 = STREAM_BYTES / 4;         // 1,360 uint32s per stream
    __shared__ alignas(16) uint16_t lo_bf[8][LR];        //  5,120 B (BF16 SiLU(lo), exact FP32 exponent range!)
    __shared__ uint16_t s_i8_bf16[256];                  //    512 B (bit-exact int8 -> bf16 LUT, zero I2F/CVT in loop!)
    __shared__ float rsS[T][HC];
    __shared__ float g_out[T][HC][UPM_COLS];
    __shared__ float p1[HC][8][UPM_COLS];
    __shared__ alignas(16) uint32_t s_w[HC][STREAM_U32]; // 21,760 B (4 streams x 5,440 B coalesced)

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;

    // Every thread initializes 1 entry of the exact int8 -> bf16 lookup table (256 threads = 256 entries, 1 cycle!).
    s_i8_bf16[t] = __bfloat16_as_ushort(__float2bfloat16_rn((float) (int8_t) t));

    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || (m.a[k].w_inject == nullptr && m.a[k].q8_inject == nullptr))) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            const float s = x / (1.0f + __expf(-x));
            lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(s));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }

    const int c = warp & 3;
    const int kh = warp >> 2;
    {
        const uint8_t* src = m.a[0].q8_up + (size_t) (c * N + d0) * NB_UP * Q8B;
        for (int u = kh * 32 + lane; u < STREAM_U32; u += 64) {
            const uint8_t* p = src + u * 4;
            s_w[c][u] = q8_ld32(p);
        }
    }
    __syncthreads();

    const int g = lane >> 2;
    const int tig = lane & 3;
    const int r0 = c * N + d0 + g;
    const int r1 = r0 + 8;
    const uint8_t* sw_base = reinterpret_cast<const uint8_t*>(s_w[c]);
    const uint8_t* w0 = sw_base + (size_t) g * NB_UP * Q8B;
    const uint8_t* w1 = sw_base + (size_t) (8 + g) * NB_UP * Q8B;

    const int b_start = kh * NB_HALF;
    const int b_end = (kh == 0) ? NB_HALF : NB_UP;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

#pragma unroll
    for (int b = b_start; b < b_end; ++b) {
        const uint8_t* blk0 = w0 + b * Q8B;
        const uint8_t* blk1 = w1 + b * Q8B;
        const float dw0 = q8_half(q8_smem_ld16(blk0));
        const float dw1 = q8_half(q8_smem_ld16(blk1));
        const int8_t* q0 = reinterpret_cast<const int8_t*>(blk0 + 2);
        const int8_t* q1 = reinterpret_cast<const int8_t*>(blk1 + 2);
        float db[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
            const int k0 = k2 * 16 + 2 * tig;
            const uint32_t a0 = (uint32_t) s_i8_bf16[(uint8_t) q0[k0]] |
                                ((uint32_t) s_i8_bf16[(uint8_t) q0[k0 + 1]] << 16);
            const uint32_t a1 = (uint32_t) s_i8_bf16[(uint8_t) q1[k0]] |
                                ((uint32_t) s_i8_bf16[(uint8_t) q1[k0 + 1]] << 16);
            const uint32_t a2 = (uint32_t) s_i8_bf16[(uint8_t) q0[k0 + 8]] |
                                ((uint32_t) s_i8_bf16[(uint8_t) q0[k0 + 9]] << 16);
            const uint32_t a3 = (uint32_t) s_i8_bf16[(uint8_t) q1[k0 + 8]] |
                                ((uint32_t) s_i8_bf16[(uint8_t) q1[k0 + 9]] << 16);
            const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][b * 32 + k0]) : 0u;
            const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][b * 32 + k0 + 8]) : 0u;
            gr_mma_bf16_m16n8k16(db, a0, a1, a2, a3, b0, b1);
        }
        acc[0] = fmaf(dw0, db[0], acc[0]);
        acc[1] = fmaf(dw0, db[1], acc[1]);
        acc[2] = fmaf(dw1, db[2], acc[2]);
        acc[3] = fmaf(dw1, db[3], acc[3]);
    }

    if (kh == 1) {
        if (t0 < T) { p1[c][t0][g] = acc[0]; p1[c][t0][8 + g] = acc[2]; }
        if (t1 < T) { p1[c][t1][g] = acc[1]; p1[c][t1][8 + g] = acc[3]; }
    }
    __syncthreads();

    if (kh == 0) {
        const int ts[2] = {t0, t1};
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int tk = ts[s];
            if (tk >= T) continue;
            const FusedGrArgs& a = m.a[tk];
            const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
            const float rs = rsS[tk][c];
            float rv0 = a.R[r0];
            if (a.apply) {
                rv0 = fmaf(a.bo_prev[d0 + g], gw, rv0);
                a.R_out[r0] = rv0;
            }
            g_out[tk][c][g] = (rv0 * a.w_norm[r0] * rs) * sigmoidf_(acc[s] + p1[c][tk][g]);

            float rv1 = a.R[r1];
            if (a.apply) {
                rv1 = fmaf(a.bo_prev[d0 + 8 + g], gw, rv1);
                a.R_out[r1] = rv1;
            }
            g_out[tk][c][8 + g] = (rv1 * a.w_norm[r1] * rs) * sigmoidf_(acc[2 + s] + p1[c][tk][8 + g]);
        }
    }
    __syncthreads();

    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += g_out[k][sc][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE
#else
    (void) m; (void) part; (void) ssg;
#endif
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_down_q8_tc_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB = Q8_KC / 32;            // 20 Q8_0 blocks for Flash-Next (640 cols)
    constexpr int ROW_BYTES = NB * Q8B;       // 680 bytes per row chunk (multiple of 8!)
    constexpr int ROW_U2 = ROW_BYTES / 8;     // 85 uint2s per row chunk
    constexpr int TC_RG = LR / 16;            // 20 row groups of 16 rows (+1 inject group -> 336 CTAs!)
    __shared__ alignas(16) int8_t xs_q[8][Q8_KC];        //  5,120 B
    __shared__ float xs_d[8][NB];                        //    640 B
    __shared__ float red_b[8][NB];                       //    640 B (deterministic, zero-spill ssp per block)
    __shared__ alignas(16) uint2 s_w[16][ROW_U2];        // 10,880 B (16 rows x 680 B, 100% aligned uint2 load!)
    __shared__ float p_acc[WARPS][8][16];                //  4,096 B (total ~21.4 KB -> 4+ CTAs/SM!)

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = (rg == TC_RG);

    // All 8 warps (256 threads) cooperatively load R (+ pending write) * w_norm, accumulate ssp, and quantize into xs_q/xs_d.
    for (int kb = warp; kb < T * NB; kb += WARPS) {
        const int k = kb / NB;
        const int b = kb - k * NB;
        const FusedGrArgs& a = m.a[k];
        const int col = kc * Q8_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (rg == 0 && lane == 0) red_b[k][b] = ss_blk;
        const float xv = r * a.w_norm[col];
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        xs_q[k][b * 32 + lane] = (int8_t) qv;
        if (lane == 0) xs_d[k][b] = dx;
    }

    const size_t row_stride = (size_t) (D / 32) * Q8B;
    const uint8_t* base_w = m.a[0].q8_down + (size_t) kc * ROW_BYTES;
    const int r_base = rg * 16;

    // Overlap 16-row coalesced uint2 weight loads with activation staging before the single sync!
    if (!inj) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int lr = warp * 2 + rr;
            const uint2* src2 = reinterpret_cast<const uint2*>(base_w + (size_t) (r_base + lr) * row_stride);
            for (int u = lane; u < ROW_U2; u += 32) s_w[lr][u] = __ldg(src2 + u);
        }
    }
    __syncthreads();

    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < NB; ++b) s += red_b[t][b];
        ssg[t * Q8_NKC + kc] = s;
    }

    if (inj) {
        const bool have_inj = (m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr);
        if (!have_inj || warp >= HC) return;
        const bool inj_bf16 = (m.a[0].q8_inject == nullptr);
        const int r = warp;
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;
        if (inj_bf16) {
            const uint16_t* wr = m.a[0].w_inject + (size_t) r * D + (size_t) kc * Q8_KC;
            for (int b = 0; b < NB; ++b) {
                const float wv = __uint_as_float((uint32_t) wr[b * 32 + lane] << 16);
#pragma unroll
                for (int k = 0; k < T; ++k) acc[k] = fmaf(wv * xs_d[k][b], (float) xs_q[k][b * 32 + lane], acc[k]);
            }
        } else {
            const uint8_t* wr = m.a[0].q8_inject + (size_t) r * (D / 32) * Q8B + (size_t) kc * ROW_BYTES;
            for (int b = 0; b < NB; ++b) {
                const uint8_t* blk = wr + b * Q8B;
                const float dw = q8_half(q8_ld16(blk));
                const int wq = (int) (int8_t) blk[2 + lane];
#pragma unroll
                for (int k = 0; k < T; ++k) acc[k] = fmaf(dw * xs_d[k][b], (float) (wq * (int) xs_q[k][b * 32 + lane]), acc[k]);
            }
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float v = warp_sum(acc[k]);
            if (lane == 0) part[((size_t) k * Q8_NKC + kc) * PR + LR + r] = v;
        }
        return;
    }

    // All 8 warps split the NB=20 Q8_0 blocks across 8 warps (2-3 MMAs per warp, single 16-row pass!).
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int b_start = (warp * NB) / WARPS;
    const int b_end = ((warp + 1) * NB) / WARPS;

    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(s_w[g]);
    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(s_w[8 + g]);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = b_start; b < b_end; ++b) {
        const uint8_t* blk0 = w0 + b * Q8B;
        const uint8_t* blk1 = w1 + b * Q8B;
        const float dw0 = q8_half(q8_smem_ld16(blk0));
        const float dw1 = q8_half(q8_smem_ld16(blk1));
        const uint32_t a0 = q8_smem_ld16(blk0 + 2 + tig * 4) | (q8_smem_ld16(blk0 + 4 + tig * 4) << 16);
        const uint32_t a2 = q8_smem_ld16(blk0 + 18 + tig * 4) | (q8_smem_ld16(blk0 + 20 + tig * 4) << 16);
        const uint32_t a1 = q8_smem_ld16(blk1 + 2 + tig * 4) | (q8_smem_ld16(blk1 + 4 + tig * 4) << 16);
        const uint32_t a3 = q8_smem_ld16(blk1 + 18 + tig * 4) | (q8_smem_ld16(blk1 + 20 + tig * 4) << 16);
        const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_q[g][b * 32 + tig * 4]) : 0u;
        const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_q[g][b * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
        if (t0 < T) {
            const float dx0 = xs_d[t0][b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = xs_d[t1][b];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }
    if (t0 < T) { p_acc[warp][t0][g] = acc[0]; p_acc[warp][t0][8 + g] = acc[2]; }
    if (t1 < T) { p_acc[warp][t1][g] = acc[1]; p_acc[warp][t1][8 + g] = acc[3]; }
    __syncthreads();

    if (t < T * 16) {
        const int tk = t >> 4;
        const int lr = t & 15;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += p_acc[w][tk][lr];
        part[((size_t) tk * Q8_NKC + kc) * PR + r_base + lr] = sum;
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

constexpr int UP8_COLS = 8;
constexpr int UP8_BLOCKS = N / UP8_COLS;   // 320 CTAs (full wave saturation on 110-SM Blackwell & 82-SM 3090!)

template <int T>
__global__ void __launch_bounds__(THREADS) gr_up_q8_tc_kernel(GrMulti m, const float* __restrict__ part,
                                                              const float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;                          // 10 Q8_0 blocks for LR=320
    constexpr int STREAM_BYTES = UP8_COLS * NB_UP * Q8B;    // 8 * 340 = 2,720 contiguous bytes per stream (% 16 == 0!)
    constexpr int STREAM_U4 = STREAM_BYTES / 16;            // 170 uint4s per stream (3 loads/thread!)
    __shared__ alignas(16) int8_t lo_q[8][LR];              //  2,560 B (direct warp-quantized SiLU(lo), zero float lo!)
    __shared__ float lo_d[8][NB_UP];                        //    320 B
    __shared__ float rsS[T][HC];                            //    128 B
    __shared__ float g_out[T][HC][UP8_COLS];                //  1,024 B
    __shared__ float p_acc[4][HC][8][UP8_COLS];             //  4,096 B
    __shared__ alignas(16) uint4 s_w[HC][STREAM_U4];        // 10,880 B (total ~19 KB -> 5+ CTAs/SM!)

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP8_COLS;

    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.a[k].eps));
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }

    // Overlap 100% 16-byte aligned uint4 weight loads (all 4 streams) with rsS computation before first sync!
    {
        const int lc = warp & 3;
        const int lhalf = warp >> 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(m.a[0].q8_up + (size_t) (lc * N + d0) * NB_UP * Q8B);
        for (int u = lhalf * 32 + lane; u < STREAM_U4; u += 64) s_w[lc][u] = __ldg(src4 + u);
    }
    __syncthreads();

    // Direct register reduction of part -> SiLU(sum / HC) -> warp-level per-32 Q8 quantization into lo_q/lo_d!
    for (int kb = warp; kb < T * NB_UP; kb += WARPS) {
        const int k = kb / NB_UP;
        const int b = kb - k * NB_UP;
        const int r = b * 32 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        const float x = sum / (float) HC;
        const float xv = x / (1.0f + __expf(-x));
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        lo_q[k][r] = (int8_t) qv;
        if (lane == 0) lo_d[k][b] = dx;
    }
    if (blockIdx.x == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < T * HC) {
        const int k = t / HC, ir = t - k * HC;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + ir];
            sum = fmaf(rsS[k][c], p, sum);
        }
        m.a[k].inject_out[ir] = sum;
    }
    __syncthreads();

    // 8 warps = 2 stream-pairs (c0=2*pair, c1=2*pair+1 -> 16 rows per mma!) x 4 K-splits (2-3 MMAs per warp!).
    const int pair = warp & 1;
    const int kh = warp >> 1;
    const int c0 = pair * 2;
    const int c1 = c0 + 1;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(s_w[c0]) + (size_t) g * NB_UP * Q8B;
    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(s_w[c1]) + (size_t) g * NB_UP * Q8B;
    const int b_start = (kh * NB_UP) / 4;
    const int b_end = ((kh + 1) * NB_UP) / 4;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = b_start; b < b_end; ++b) {
        const uint8_t* blk0 = w0 + b * Q8B;
        const uint8_t* blk1 = w1 + b * Q8B;
        const float dw0 = q8_half(q8_smem_ld16(blk0));
        const float dw1 = q8_half(q8_smem_ld16(blk1));
        const uint32_t a0 = q8_smem_ld16(blk0 + 2 + tig * 4) | (q8_smem_ld16(blk0 + 4 + tig * 4) << 16);
        const uint32_t a2 = q8_smem_ld16(blk0 + 18 + tig * 4) | (q8_smem_ld16(blk0 + 20 + tig * 4) << 16);
        const uint32_t a1 = q8_smem_ld16(blk1 + 2 + tig * 4) | (q8_smem_ld16(blk1 + 4 + tig * 4) << 16);
        const uint32_t a3 = q8_smem_ld16(blk1 + 18 + tig * 4) | (q8_smem_ld16(blk1 + 20 + tig * 4) << 16);
        const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + tig * 4]) : 0u;
        const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }

    if (t0 < T) { p_acc[kh][c0][t0][g] = acc[0]; p_acc[kh][c1][t0][g] = acc[2]; }
    if (t1 < T) { p_acc[kh][c0][t1][g] = acc[1]; p_acc[kh][c1][t1][g] = acc[3]; }
    __syncthreads();

    // T * HC * UP8_COLS <= 8 * 4 * 8 = 256 -> every thread owns at most 1 (token, stream, col) element!
    if (t < T * HC * UP8_COLS) {
        const int tk = t >> 5;
        const int sc = (t >> 3) & 3;
        const int dd = t & 7;
        const int r_idx = sc * N + d0 + dd;
        const float dot = (p_acc[0][sc][tk][dd] + p_acc[1][sc][tk][dd]) +
                          (p_acc[2][sc][tk][dd] + p_acc[3][sc][tk][dd]);
        const FusedGrArgs& a = m.a[tk];
        float rv = a.R[r_idx];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
            rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
            a.R_out[r_idx] = rv;
        }
        g_out[tk][sc][dd] = (rv * a.w_norm[r_idx] * rsS[tk][sc]) * sigmoidf_(dot);
    }
    __syncthreads();

    if (t < T * UP8_COLS) {
        const int k = t >> 3;
        const int col = t & 7;
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += g_out[k][sc][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n<4>(m, d0);   // S26 STRATA_QFUSE (4 blocks per 32-col group)
#else
    (void) m; (void) part; (void) ssg;
#endif
}

#if defined(STRATA_Q4_OPT)
static bool hc_q8_sm120_q4_opt() {
#if defined(__HIPCC__)
    return false;
#else
    if constexpr (N != 2048 || HC != 4 || LR != 256) return false;
    if (!strata::core::q4_opt_enabled()) return false;
    static const int env = [] {
        const char* v = std::getenv("STRATA_HC_Q8_Q4");
        return (v && v[0] != '\0') ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env == 0) return false;
    // REVIEW-NV B2b: the q4 down kernel (gr_down_q8_q4_kernel) and its 4-CTA cluster up read round differently from the released
    // gr_down_q8_fast_kernel + gr_up_q8_tc_kernel, so they are opt-in on every card (STRATA_HC_Q8_Q4=1, or STRATA_HC_Q8_FAST=1|2 for the
    // cluster variant) until a KL run against the current default and the owner's yes.  Unset: the released HC-Q8 read, also on sm_120.
    return env > 0;
#endif
}

// Bit-exact Q8_0 down kernel for q4_lite sm_120 (Q8_KC=1024, Q8_NKC=8, Q8_SPB=8):
// - loads w_norm once (m.a[k].w_norm == m.a[0].w_norm) instead of T times
// - stages PFS in <=4-token chunks to eliminate register spills across T=1..8
// - computes ssp/tsum/red only on rg == 0
// - T<=2 uses RPW=1 (264 CTAs) to saturate 170 SMs; T>=3 uses RPW=2 + STREAM_W (136 CTAs, zero spills)
template <int T, int RPW, bool STREAM_W>
__global__ void __launch_bounds__(THREADS, 2)
gr_down_q8_q4_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;

    uint32_t q[STREAM_W ? 1 : RPW][STREAM_W ? 1 : Q8_SPB];
    float dq[STREAM_W ? 1 : RPW][STREAM_W ? 1 : Q8_SPB];
    if constexpr (!STREAM_W) {
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (r >= nrows || inj_bf16) break;
            const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
            for (int s = 0; s < Q8_SPB; ++s) {
                const uint8_t* blk = row + (4 * s + bl) * Q8B;
                dq[r][s] = q8_half(q8_ld16(blk));
                q[r][s] = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
            }
        }
    }

    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    static_assert(Q8_KC / 4 <= THREADS, "one staging chunk a thread");
    if (t < Q8_KC / 4) {
        const int col = kc * Q8_KC + 4 * t;
        const float4 gn = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
        for (int k0 = 0; k0 < T; k0 += 4) {
            constexpr int C_MAX = 4;
            float4 rr[C_MAX], bb[C_MAX];
            float gwk[C_MAX];
#pragma unroll
            for (int j = 0; j < C_MAX; ++j) {
                const int k = k0 + j;
                if (k < T) {
                    const FusedGrArgs& a = m.a[k];
                    rr[j] = *reinterpret_cast<const float4*>(a.R + col);
                    gwk[j] = 0.0f;
                    if (a.apply) {
                        bb[j] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                        gwk[j] = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < C_MAX; ++j) {
                const int k = k0 + j;
                if (k < T) {
                    float4 r = rr[j];
                    if (m.a[k].apply) {
                        const float4 b = bb[j];
                        r.x = fmaf(b.x, gwk[j], r.x); r.y = fmaf(b.y, gwk[j], r.y);
                        r.z = fmaf(b.z, gwk[j], r.z); r.w = fmaf(b.w, gwk[j], r.w);
                    }
                    if (rg == 0) ssp[k] = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, ssp[k]))));
                    *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
                }
            }
        }
    }
    if (rg == 0) {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;

#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows) break;
        uint32_t qs[STREAM_W ? Q8_SPB : 1];
        float dqs[STREAM_W ? Q8_SPB : 1];
        if constexpr (STREAM_W) {
            if (!inj_bf16) {
                const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
                for (int s = 0; s < Q8_SPB; ++s) {
                    const uint8_t* blk = row + (4 * s + bl) * Q8B;
                    dqs[s] = q8_half(q8_ld16(blk));
                    qs[s] = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
                }
            }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else if constexpr (STREAM_W) {
                w = q8_four(qs[s], dqs[s]);
            } else {
                w = q8_four(q[r][s], dq[r][s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

// Mid kernel for T>=3: 1 CTA per token reduces part + ssg once globally -> rsS, lo_q, lo_d, inject_out
template <int T>
__global__ void __launch_bounds__(THREADS) gr_mid_q8_tc_q4_kernel(GrMulti m, const float* __restrict__ part,
                                                                    float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;
    __shared__ float rsS[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int k = blockIdx.x;
    float* mid_rs = ssg + (size_t) T * Q8_NKC;
    float* mid_lod = mid_rs + (size_t) T * HC;
    int8_t* mid_loq = reinterpret_cast<int8_t*>(mid_lod + (size_t) T * NB_UP);

    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + t * Q8_CPS + j];
        const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.a[k].eps));
        rsS[t] = r;
        m.a[k].rs[t] = r;
        mid_rs[k * HC + t] = r;
    }
    __syncthreads();

    if (warp < NB_UP) {
        const int b = warp;
        const int r = b * 32 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[c], p, sum);
        }
        const float x = sum / (float) HC;
        const float xv = x / (1.0f + __expf(-x));
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        mid_loq[(size_t) k * LR + r] = (int8_t) qv;
        if (lane == 0) mid_lod[k * NB_UP + b] = dx;
    }
    if ((m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < HC) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + t];
            sum = fmaf(rsS[c], p, sum);
        }
        m.a[k].inject_out[t] = sum;
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

// Up 8-col INT8 TC kernel for q4_lite: T-sized smem + warp-shuffle 4-stream reduction (no g_out smem, 1 fewer barrier)
template <int T, bool FROM_MID>
__global__ void __launch_bounds__(THREADS) gr_up_q8_tc_q4_8_kernel(GrMulti m, const float* __restrict__ part,
                                                                   const float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;
    constexpr int STREAM_BYTES = UP8_COLS * NB_UP * Q8B;
    constexpr int STREAM_U4 = STREAM_BYTES / 16;
    __shared__ alignas(16) int8_t lo_q[T][LR];
    __shared__ float lo_d[T][NB_UP];
    __shared__ float rsS[T][HC];
    __shared__ float p_acc[4][HC][T][UP8_COLS];
    __shared__ alignas(16) uint4 s_w[HC][STREAM_U4];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP8_COLS;

    {
        const int lc = warp & 3;
        const int lhalf = warp >> 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(m.a[0].q8_up + (size_t) (lc * N + d0) * NB_UP * Q8B);
        for (int u = lhalf * 32 + lane; u < STREAM_U4; u += 64) s_w[lc][u] = __ldg(src4 + u);
    }

    if constexpr (FROM_MID) {
        const float* mid_rs = ssg + (size_t) T * Q8_NKC;
        const float* mid_lod = mid_rs + (size_t) T * HC;
        const int8_t* mid_loq = reinterpret_cast<const int8_t*>(mid_lod + (size_t) T * NB_UP);
        if (t < T * HC) rsS[t / HC][t % HC] = mid_rs[t];
        if (t < T * NB_UP) lo_d[t / NB_UP][t % NB_UP] = mid_lod[t];
        for (int i = t; i < (T * LR) / 4; i += THREADS) {
            const int k = i / (LR / 4), r4 = i - k * (LR / 4);
            *reinterpret_cast<uint32_t*>(&lo_q[k][r4 * 4]) =
                *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) k * LR + r4 * 4);
        }
    } else {
        if (t < T * HC) {
            const int k = t / HC, c = t - k * HC;
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
            const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.a[k].eps));
            rsS[k][c] = r;
            if (blockIdx.x == 0) m.a[k].rs[c] = r;
        }
        __syncthreads();
        for (int kb = warp; kb < T * NB_UP; kb += WARPS) {
            const int k = kb / NB_UP;
            const int b = kb - k * NB_UP;
            const int r = b * 32 + lane;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
                sum = fmaf(rsS[k][c], p, sum);
            }
            const float x = sum / (float) HC;
            const float xv = x / (1.0f + __expf(-x));
            float amax = fabsf(xv);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float dx = amax * (1.0f / 127.0f);
            const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
            int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
            qv = max(-127, min(127, qv));
            lo_q[k][r] = (int8_t) qv;
            if (lane == 0) lo_d[k][b] = dx;
        }
        if (blockIdx.x == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < T * HC) {
            const int k = t / HC, ir = t - k * HC;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + ir];
                sum = fmaf(rsS[k][c], p, sum);
            }
            m.a[k].inject_out[ir] = sum;
        }
    }
    __syncthreads();

    const int pair = warp & 1;
    const int kh = warp >> 1;
    const int c0 = pair * 2;
    const int c1 = c0 + 1;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(s_w[c0]) + (size_t) g * NB_UP * Q8B;
    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(s_w[c1]) + (size_t) g * NB_UP * Q8B;
    const int b_start = (kh * NB_UP) / 4;
    const int b_end = ((kh + 1) * NB_UP) / 4;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = b_start; b < b_end; ++b) {
        const uint8_t* blk0 = w0 + b * Q8B;
        const uint8_t* blk1 = w1 + b * Q8B;
        const float dw0 = q8_half(q8_smem_ld16(blk0));
        const float dw1 = q8_half(q8_smem_ld16(blk1));
        const uint32_t a0 = q8_smem_ld16(blk0 + 2 + tig * 4) | (q8_smem_ld16(blk0 + 4 + tig * 4) << 16);
        const uint32_t a2 = q8_smem_ld16(blk0 + 18 + tig * 4) | (q8_smem_ld16(blk0 + 20 + tig * 4) << 16);
        const uint32_t a1 = q8_smem_ld16(blk1 + 2 + tig * 4) | (q8_smem_ld16(blk1 + 4 + tig * 4) << 16);
        const uint32_t a3 = q8_smem_ld16(blk1 + 18 + tig * 4) | (q8_smem_ld16(blk1 + 20 + tig * 4) << 16);
        const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + tig * 4]) : 0u;
        const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }

    if (t0 < T) { p_acc[kh][c0][t0][g] = acc[0]; p_acc[kh][c1][t0][g] = acc[2]; }
    if (t1 < T) { p_acc[kh][c0][t1][g] = acc[1]; p_acc[kh][c1][t1][g] = acc[3]; }
    __syncthreads();

    if (warp < T) {
        const int tk = warp;
        const int sc = lane >> 3;
        const int dd = lane & 7;
        const int r_idx = sc * N + d0 + dd;
        const float dot = (p_acc[0][sc][tk][dd] + p_acc[1][sc][tk][dd]) +
                          (p_acc[2][sc][tk][dd] + p_acc[3][sc][tk][dd]);
        const FusedGrArgs& a = m.a[tk];
        float rv = a.R[r_idx];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
            rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
            a.R_out[r_idx] = rv;
        }
        const float g0 = (rv * a.w_norm[r_idx] * rsS[tk][sc]) * sigmoidf_(dot);
        const float g1 = __shfl_down_sync(0xffffffffu, g0, 8);
        const float g2 = __shfl_down_sync(0xffffffffu, g0, 16);
        const float g3 = __shfl_down_sync(0xffffffffu, g0, 24);
        if (sc == 0) {
            float sum = 0.0f;
            sum += g0; sum += g1; sum += g2; sum += g3;
            a.mixed[d0 + dd] = sum / (float) HC;
        }
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n<4>(m, d0);
#else
    (void) m; (void) part; (void) ssg;
#endif
}

// =================================================================================================
// w4-hc-t8-fast: 0-ULP bit-exact q4_lite sm_120 fast Q8_0 HC up/mid path (STRATA_HC_Q8_FAST=1
// default on sm_120, =0 base, =2 fast without DSM cluster). Zero changes on flash_next or HIP.
//   - Keeps base gr_down_q8_q4_kernel untouched (fastest at T=8 and 0-ULP bit-exact ssg/part).
//   - gr_mid_q8_tc_q4_fast_kernel<T>: pdl_trigger() at entry so gr_up's 256 CTAs launch early and
//     hide all 80 gr_mid launches behind GDDR7 cp.async.cg weight DMA.
//   - gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, CLUSTER_Q8>: cp.async.cg weight prefetch BEFORE
//     pdl_wait(), unrolled (b_even, b_odd) 32-bit aligned SMEM + __funnelshift_r INT8 TC MMA,
//     and 4-CTA DSM cluster Q8_1 epilogue unioned into sw (0 extra SMEM <= 16 KiB, 0 atomics,
//     0 __threadfence(), 0 volatile DRAM readback, 0-ULP bitwise identical to gr_up_q8_tc_q4_8_kernel).
//   - Does NOT call pdl_trigger() at gr_up entry (avoids premature GDN/QSA stall on T=8).
// =================================================================================================
#if !defined(__HIPCC__)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void gr_cl_arrive() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void gr_cl_wait() {
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ unsigned gr_cl_rank() {
    unsigned r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}
template <typename U>
__device__ __forceinline__ U* gr_cl_map(U* p, unsigned rank) {
    uint64_t o;
    asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(o) : "l"((uint64_t) p), "r"(rank));
    return reinterpret_cast<U*>(o);
}
#endif

static int hc_q8_fast_mode() {
    const char* v = std::getenv("STRATA_HC_Q8_FAST");
    if (v != nullptr && v[0] != '\0') return std::atoi(v);
    return hc_q8_sm120_q4_opt() ? 1 : 0;
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_mid_q8_tc_q4_fast_kernel(GrMulti m, const float* part, float* ssg) {
#if STRATA_GR_Q8_TC_SM80
    pdl_trigger();
    pdl_wait();
    constexpr int NB_UP = LR / 32;
    __shared__ float rsS[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int k = blockIdx.x;
    float* mid_rs = ssg + (size_t) T * Q8_NKC;
    float* mid_lod = mid_rs + (size_t) T * HC;
    int8_t* mid_loq = reinterpret_cast<int8_t*>(mid_lod + (size_t) T * NB_UP);

    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + t * Q8_CPS + j];
        const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.a[k].eps));
        rsS[t] = r;
        m.a[k].rs[t] = r;
        mid_rs[k * HC + t] = r;
    }
    __syncthreads();

    if (warp < NB_UP) {
        const int b = warp;
        const int r = b * 32 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[c], p, sum);
        }
        const float x = sum / (float) HC;
        const float xv = x / (1.0f + __expf(-x));
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        mid_loq[(size_t) k * LR + r] = (int8_t) qv;
        if (lane == 0) mid_lod[k * NB_UP + b] = dx;
    }
    if ((m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < HC) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + t];
            sum = fmaf(rsS[c], p, sum);
        }
        m.a[k].inject_out[t] = sum;
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

template <int T, bool FROM_MID, bool CLUSTER_Q8>
__global__ void __launch_bounds__(THREADS) gr_up_q8_tc_q4_fast_kernel(GrMulti m, const float* part, const float* ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;                       // 8
    constexpr int STREAM_BYTES = UP8_COLS * NB_UP * Q8B; // 2176
    constexpr int STREAM_U4 = STREAM_BYTES / 16;         // 136
    union SwMix {
        uint4 w[HC][STREAM_U4];
        float mix[T][UP8_COLS];
    };
    __shared__ alignas(16) int8_t lo_q[T][LR];
    __shared__ float lo_d[T][NB_UP];
    __shared__ float rsS[T][HC];
    __shared__ float p_acc[4][HC][T][UP8_COLS];
    __shared__ alignas(16) SwMix sw;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP8_COLS;

    // 1. Issue async 16-byte GDDR7 weight DMA BEFORE pdl_wait() (hides gr_mid behind weight DMA!).
    {
        const int lc = warp & 3;
        const int lhalf = warp >> 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(m.a[0].q8_up + (size_t) (lc * N + d0) * NB_UP * Q8B);
        const int u0 = lhalf * 32 + lane;
        cp_async16(&sw.w[lc][u0], src4 + u0);
        cp_async16(&sw.w[lc][u0 + 64], src4 + u0 + 64);
        if (u0 + 128 < STREAM_U4) cp_async16(&sw.w[lc][u0 + 128], src4 + u0 + 128);
        cp_async_commit();
    }

    if constexpr (FROM_MID) pdl_wait();

    // 2. Load mid_* (or compute for T<=2) in parallel with in-flight cp.async weight DMA.
    if constexpr (FROM_MID) {
        const float* mid_rs = ssg + (size_t) T * Q8_NKC;
        const float* mid_lod = mid_rs + (size_t) T * HC;
        const int8_t* mid_loq = reinterpret_cast<const int8_t*>(mid_lod + (size_t) T * NB_UP);
        if (t < T * HC) rsS[t / HC][t % HC] = mid_rs[t];
        if (t < T * NB_UP) lo_d[t / NB_UP][t % NB_UP] = mid_lod[t];
        for (int i = t; i < (T * LR) / 4; i += THREADS) {
            const int k = i / (LR / 4), r4 = i - k * (LR / 4);
            *reinterpret_cast<uint32_t*>(&lo_q[k][r4 * 4]) =
                *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) k * LR + r4 * 4);
        }
    } else {
        if (t < T * HC) {
            const int k = t / HC, c = t - k * HC;
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
            const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.a[k].eps));
            rsS[k][c] = r;
            if (blockIdx.x == 0) m.a[k].rs[c] = r;
        }
        __syncthreads();
        for (int kb = warp; kb < T * NB_UP; kb += WARPS) {
            const int k = kb / NB_UP;
            const int b = kb - k * NB_UP;
            const int r = b * 32 + lane;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
                sum = fmaf(rsS[k][c], p, sum);
            }
            const float x = sum / (float) HC;
            const float xv = x / (1.0f + __expf(-x));
            float amax = fabsf(xv);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float dx = amax * (1.0f / 127.0f);
            const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
            int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
            qv = max(-127, min(127, qv));
            lo_q[k][r] = (int8_t) qv;
            if (lane == 0) lo_d[k][b] = dx;
        }
        if (blockIdx.x == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < T * HC) {
            const int k = t / HC, ir = t - k * HC;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + ir];
                sum = fmaf(rsS[k][c], p, sum);
            }
            m.a[k].inject_out[ir] = sum;
        }
    }
    cp_async_wait0();
    __syncthreads();

    // 3. Unrolled (b_even, b_odd) 32-bit aligned SMEM loads + __funnelshift_r INT8 TC MMA.
    const int pair = warp & 1;
    const int kh = warp >> 1;
    const int c0 = pair * 2;
    const int c1 = c0 + 1;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(sw.w[c0]) + (size_t) g * NB_UP * Q8B;
    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(sw.w[c1]) + (size_t) g * NB_UP * Q8B;
    const int b0 = kh * 2;
    const int b1 = b0 + 1;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // b0 (even): (b0 * 34) % 4 == 0
    {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b0 * Q8B);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b0 * Q8B);
        const float dw0 = q8_half(p0[0] & 0xffffu);
        const float dw1 = q8_half(p1[0] & 0xffffu);
        const uint32_t a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
        const uint32_t a2 = __funnelshift_r(p0[4 + tig], p0[5 + tig], 16);
        const uint32_t a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
        const uint32_t a3 = __funnelshift_r(p1[4 + tig], p1[5 + tig], 16);
        const uint32_t bv0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b0 * 32 + tig * 4]) : 0u;
        const uint32_t bv1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b0 * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, bv0, bv1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b0];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b0];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }
    // b1 (odd): (b1 * 34 - 2) % 4 == 0 -> qs are naturally 32-bit aligned (zero funnelshift!)
    {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b1 * Q8B - 2);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b1 * Q8B - 2);
        const float dw0 = q8_half(p0[0] >> 16);
        const float dw1 = q8_half(p1[0] >> 16);
        const uint32_t a0 = p0[1 + tig];
        const uint32_t a2 = p0[5 + tig];
        const uint32_t a1 = p1[1 + tig];
        const uint32_t a3 = p1[5 + tig];
        const uint32_t bv0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b1 * 32 + tig * 4]) : 0u;
        const uint32_t bv1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b1 * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, bv0, bv1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b1];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b1];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }

    if (t0 < T) { p_acc[kh][c0][t0][g] = acc[0]; p_acc[kh][c1][t0][g] = acc[2]; }
    if (t1 < T) { p_acc[kh][c0][t1][g] = acc[1]; p_acc[kh][c1][t1][g] = acc[3]; }
    __syncthreads();

    // 4. Epilogue (sw.w is now dead -> sw.mix reuses bytes 0..255 with 0 extra SMEM!)
    if (warp < T) {
        const int tk = warp;
        const int sc = lane >> 3;
        const int dd = lane & 7;
        const int r_idx = sc * N + d0 + dd;
        const float dot = (p_acc[0][sc][tk][dd] + p_acc[1][sc][tk][dd]) +
                          (p_acc[2][sc][tk][dd] + p_acc[3][sc][tk][dd]);
        const FusedGrArgs& a = m.a[tk];
        float rv = a.R[r_idx];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
            rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
            a.R_out[r_idx] = rv;
        }
        const float wn = a.w_norm[r_idx];
        const float g0 = (rv * wn * rsS[tk][sc]) * sigmoidf_(dot);
        const float g1 = __shfl_down_sync(0xffffffffu, g0, 8);
        const float g2 = __shfl_down_sync(0xffffffffu, g0, 16);
        const float g3 = __shfl_down_sync(0xffffffffu, g0, 24);
        if (sc == 0) {
            float sum = 0.0f;
            sum += g0; sum += g1; sum += g2; sum += g3;
            const float mv = sum / (float) HC;
            a.mixed[d0 + dd] = mv;
            if constexpr (CLUSTER_Q8) sw.mix[tk][dd] = mv;
        }
    }

    // 5. Q8_1 epilogue: 4-CTA DSM cluster (zero __threadfence, zero atomics, zero DRAM readback).
    if constexpr (CLUSTER_Q8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        gr_cl_arrive();
        gr_cl_wait();
        const unsigned rank = gr_cl_rank();
        float xi = 0.0f;
        if (rank == 0u && warp < T) {
            const unsigned sr = (unsigned) (lane >> 3);
            const int dd = lane & 7;
            const float* pm = (sr == 0u) ? &sw.mix[warp][0] : gr_cl_map(&sw.mix[warp][0], sr);
            xi = pm[dd];
        }
        gr_cl_arrive();
        gr_cl_wait();
        if (rank == 0u && warp < T) {
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + (d0 / 32);
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
#else
        __trap();   // guarded on host by binaryVersion >= 90 && ptxVersion >= 90
#endif
    } else {
        if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n<4>(m, d0);
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

template <int T, bool FROM_MID>
static bool gr_up_q4_cluster_ok() {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int cur = ok[dev].load(std::memory_order_relaxed);
    if (cur == 0) {
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        cudaLaunchConfig_t probe{};
        cudaLaunchAttribute pat[1];
        pat[0].id = cudaLaunchAttributeClusterDimension;
        pat[0].val.clusterDim.x = 4;
        pat[0].val.clusterDim.y = 1;
        pat[0].val.clusterDim.z = 1;
        probe.gridDim = dim3(UP8_BLOCKS, 1, 1);
        probe.blockDim = dim3(THREADS, 1, 1);
        probe.dynamicSmemBytes = 0;
        probe.attrs = pat;
        probe.numAttrs = 1;
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, true>) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, true>,
                                                         &probe) == cudaSuccess &&
                          clusters >= 1;
        (void) cudaGetLastError();
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_relaxed);
    }
    return cur > 0;
}

template <int T, bool FROM_MID>
static void launch_gr_up_q4_fast(const GrMulti& m, const float* part, const float* ssg, cudaStream_t st,
                                 bool use_cluster) {
    if (use_cluster && m.a[0].q8_mixed != nullptr && (UP8_BLOCKS % 4 == 0) && gr_up_q4_cluster_ok<T, FROM_MID>()) {
        cudaLaunchConfig_t cfg{};
        cudaLaunchAttribute at[2];
        int n_attr = 0;
        at[n_attr].id = cudaLaunchAttributeClusterDimension;
        at[n_attr].val.clusterDim.x = 4;
        at[n_attr].val.clusterDim.y = 1;
        at[n_attr].val.clusterDim.z = 1;
        ++n_attr;
        if constexpr (FROM_MID) {
            if (pdl_scope() && pdl_launch_ok((const void*) gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, true>, st)) {
                at[n_attr].id = cudaLaunchAttributeProgrammaticStreamSerialization;
                at[n_attr].val.programmaticStreamSerializationAllowed = 1;
                ++n_attr;
            }
        }
        cfg.gridDim = dim3(UP8_BLOCKS, 1, 1);
        cfg.blockDim = dim3(THREADS, 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = st;
        cfg.attrs = at;
        cfg.numAttrs = n_attr;
        (void) cudaLaunchKernelEx(&cfg, gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, true>, m, part, ssg);
        return;
    }
    if constexpr (FROM_MID) {
        launch_pdl(gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, false>, dim3(UP8_BLOCKS), dim3(THREADS), 0, st, m, part, ssg);
    } else {
        gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, false><<<UP8_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
    }
}
#endif
#endif

static int hc_q8_tc_mode() {
#if defined(__HIPCC__)
    return 0;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_HC_Q8_TC");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v);
    }();
    if (env == 0) return 0;
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    if (ok[dev] == 0) {
        int ma = 0;
        const bool good = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(ma) >= 8;
        if (!good) (void) cudaGetLastError();
        ok[dev] = good ? 1 : -1;
    }
    if (ok[dev] <= 0) return 0;
    return env > 0 ? env : 1;   // default 1 (exact gr_down_q8_fast + 320-CTA uint4 INT8 TC gr_up_q8_tc) on sm_80+ CUDA (STRATA_HC_Q8_TC=0 disables)
#endif
}

static bool hc_q8_sm80_fast() {
#if defined(__HIPCC__)
    return false;
#else
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int ma = 0;
        const bool good = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(ma) >= 8;
        if (!good) (void) cudaGetLastError();
        ok[dev] = good ? 1 : -1;
    }
    return ok[dev] > 0;
#endif
}

static int hc_q8_bf16tc_mode() {
#if defined(__HIPCC__)
    return 0;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_HC_Q8_BF16TC");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v);
    }();
    if (env == 0) return 0;
    if (!hc_q8_sm80_fast()) return 0;
    return env > 0 ? env : 1;   // fallback when STRATA_HC_Q8_TC=0
#endif
}

// STRATA_GR_Q8_DOWN_RPW / STRATA_GR_DOWN_RPW=1|2|4 (default 1 for T = 1, 4 for windows; the variable sets every T): rows per warp of the down kernel; fewer rows per warp = more blocks (the T = 1 decode read runs 72 blocks on a 170-SM card).  The per-row arithmetic does not depend on it.
static int gr_q8_down_rpw_env() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_GR_Q8_DOWN_RPW");
        if (v == nullptr || v[0] == '\0') v = std::getenv("STRATA_GR_DOWN_RPW");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : -1;
    }();
    return env;
}
template <int T>
static int gr_q8_down_rpw() {
    const int env = gr_q8_down_rpw_env();
    const int x = env >= 0 ? env : (T == 1 ? 1 : 4);
    return (x == 1 || x == 2) ? x : 4;
}
template <int T>
static void launch_down_fast_pfs(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    const int rpw = gr_q8_down_rpw<T>();
    if (rpw == 2) gr_down_q8_fast_kernel<T, 2, true><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
    else if (rpw == 1) gr_down_q8_fast_kernel<T, 1, true><<<dim3(LR / (WARPS * 1) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
    else gr_down_q8_fast_kernel<T, 4, true><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
}

template <int T> void launch_q8_t(const GrMulti& m, float* part, float* ssg, cudaStream_t st, unsigned long long* stamp_buf,
                                  int stamp_i0) {
    // High-wave coalesced INT8 TC path (default on sm_80+ CUDA; STRATA_HC_Q8_TC=0 disables, =1 uses fast down + TC up,
    // =2 uses TC down (336 CTAs, uint2 coalesced) + TC up (320 CTAs, uint4 coalesced)).
    const int tc_mode = hc_q8_tc_mode();
#if defined(STRATA_Q4_OPT)
    if constexpr (N == 2048 && HC == 4 && LR == 256) {
        static_assert(!(N == 2048 && HC == 4 && LR == 256) ||
                      ((LR / 32) <= WARPS && PR % 4 == 0 && (Q8_NKC * PR + Q8_NKC + HC + (LR / 32) + LR / 4) <= D),
                      "q4_lite HC Q8 scratch layout exceeds allocation");
        static const bool q4_sm80_bin = [] {
#if defined(__HIPCC__)
            return false;
#else
            cudaFuncAttributes fa{};
            const bool ok = cudaFuncGetAttributes(&fa, gr_up_q8_tc_q4_8_kernel<1, false>) == cudaSuccess && fa.binaryVersion >= 80;
            if (!ok) (void) cudaGetLastError();
            return ok;
#endif
        }();
#if !defined(__HIPCC__)
        const int fast_mode = hc_q8_fast_mode();
        if (tc_mode == 1 && fast_mode > 0 && q4_sm80_bin &&
            (reinterpret_cast<uintptr_t>(ssg) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(m.a[0].q8_up) & 15u) == 0) {
            const bool use_cl = (fast_mode == 1);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            if constexpr (T <= 2) {
                gr_down_q8_q4_kernel<T, 1, false><<<dim3(LR / WARPS + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            } else {
                gr_down_q8_q4_kernel<T, 2, true><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            }
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            if constexpr (T <= 2) {
                launch_gr_up_q4_fast<T, false>(m, part, ssg, st, use_cl);
            } else {
                launch_pdl(gr_mid_q8_tc_q4_fast_kernel<T>, dim3(T), dim3(THREADS), 0, st, m, part, ssg);
                launch_gr_up_q4_fast<T, true>(m, part, ssg, st, use_cl);
            }
            return;
        }
#endif
        if (tc_mode == 1 && q4_sm80_bin && (reinterpret_cast<uintptr_t>(ssg) & 15u) == 0 && hc_q8_sm120_q4_opt()) {
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            if constexpr (T <= 2) {
                gr_down_q8_q4_kernel<T, 1, false><<<dim3(LR / WARPS + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            } else {
                gr_down_q8_q4_kernel<T, 2, true><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            }
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            if constexpr (T <= 2) {
                gr_up_q8_tc_q4_8_kernel<T, false><<<UP8_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
            } else {
                gr_mid_q8_tc_q4_kernel<T><<<T, THREADS, 0, st>>>(m, part, ssg);
                gr_up_q8_tc_q4_8_kernel<T, true><<<UP8_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
            }
            return;
        }
    }
#endif
    if (tc_mode >= 1 && (LR % 32 == 0) && ((Q8_KC / 32) % 2 == 0) && ((LR / 32) % 2 == 0)) {
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        if (tc_mode >= 2) {
            gr_down_q8_tc_kernel<T><<<dim3(LR / 16 + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        } else {
            launch_down_fast_pfs<T>(m, part, ssg, st);
        }
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        gr_up_q8_tc_kernel<T><<<UP8_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        return;
    }
    // Default on sm_80+ CUDA: exact-FP32 gr_down_q8_fast<T, 4, true> (fastest at T=1..8) + BF16 Tensor Core
    // gr_up_q8_bf16tc_kernel (full FP32 exponent range on SiLU(lo), bit-exact int8->bf16 LUT, coalesced weights;
    // STRATA_HC_Q8_BF16TC=0 falls back to scalar gr_up_q8_fast, =2 also uses BF16 TC for down).
    const int bf_mode = hc_q8_bf16tc_mode();
    if (bf_mode >= 1 && (LR % 32 == 0) && ((Q8_KC / 32) % 2 == 0) && ((LR / 32) % 2 == 0)) {
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        if (bf_mode >= 2) {
            gr_down_q8_bf16tc_kernel<T><<<dim3(LR / 32 + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        } else {
            launch_down_fast_pfs<T>(m, part, ssg, st);
        }
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        gr_up_q8_bf16tc_kernel<T><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        return;
    }
    // On CUDA sm_80+, default to the exact-FP32-activation gr_down_q8_fast_kernel<T, 4, true> + gr_up_q8_fast_kernel
    // (transposed butterfly + prefetched Q8_0 weights; beats BF16 HC across T=1..8 with 0 KLD loss on force_check.py).
    static const int ts_env = [] { const char* v = std::getenv("STRATA_TSUM"); return v ? std::atoi(v) : -1; }();
    static const int pfs_env = [] { const char* v = std::getenv("STRATA_GR_Q8_PFS"); return v ? std::atoi(v) : -1; }();
    static const int down_mode = [] {
        const char* v = std::getenv("STRATA_GR_Q8_DOWN_MODE");
        const int x = v ? std::atoi(v) : 0;
        return (x == 1 || x == 2) ? x : 0;
    }();
    static const int up_cols = [] {
        const char* v = std::getenv("STRATA_GR_Q8_UP_COLS");
        const int x = v ? std::atoi(v) : 0;
        return (x == 16 || x == 8 || x == 4 || x == 2) ? x : 0;
    }();
    static const int up_mode = [] {
        const char* v = std::getenv("STRATA_GR_Q8_UP_MODE");
        return (v && std::atoi(v) == 2) ? 2 : 1;
    }();
    const bool ts = (ts_env >= 0) ? (ts_env != 0) : hc_q8_sm80_fast();
    const bool pfs = (pfs_env >= 0) ? (pfs_env != 0) : hc_q8_sm80_fast();
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    if (ts && pfs) launch_down_fast_pfs<T>(m, part, ssg, st);
    else if (ts) {
        const int rpw = gr_q8_down_rpw<T>();
#if !defined(__HIPCC__)
        if (down_mode == 2) gr_down_q8_sm70_v2_kernel<T, 4><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        else if (down_mode == 1) gr_down_q8_sm70_kernel<T, 4, true><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        else if (rpw == 2) gr_down_q8_fast_kernel<T, 2><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        else if (rpw == 1) gr_down_q8_fast_kernel<T, 1><<<dim3(LR / (WARPS * 1) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        else gr_down_q8_fast_kernel<T, 4><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
#else
        if (down_mode == 1) gr_down_q8_sm70_kernel<T, 4, true><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        else if (rpw == 2) gr_down_q8_fast_kernel<T, 2><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        else if (rpw == 1) gr_down_q8_fast_kernel<T, 1><<<dim3(LR / (WARPS * 1) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        else gr_down_q8_fast_kernel<T, 4><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
#endif
    } else gr_down_q8_kernel<T><<<dim3(Q8_RG + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
#if defined(__HIPCC__)
    if (m.a[0].q8_mixed != nullptr && qfuse_hc_local()) {   // HIP: the block owns a q8_1 group
        static const int upg = [] { const char* v = std::getenv("STRATA_GR_Q32_G"); const int g = v ? std::atoi(v) : 1; return g == 2 || g == 4 || g == 8 ? g : 1; }();
        static const bool lds_dpp = [] { const char* v = std::getenv("STRATA_GR_Q8_Q32_LDS"); return v == nullptr || v[0] == '\0' || std::atoi(v) != 0; }();
        if (upg == 2) gr_up_q8_q32_kernel<T, 2><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg, lds_dpp);
        else if (upg == 4) gr_up_q8_q32_kernel<T, 4><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg, lds_dpp);
        else if (upg == 8) gr_up_q8_q32_kernel<T, 8><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg, lds_dpp);
        else gr_up_q8_q32_kernel<T, 1><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg, lds_dpp);
        return;
    }
#endif
    if (ts) {
        if (up_cols != 0 && (up_cols == UPM_COLS || m.a[0].q8_mixed == nullptr)) {
            gr_mid_q8_kernel<T><<<T, THREADS, 0, st>>>(m, part, ssg);
            switch (up_cols) {
                case 16:
#if !defined(__HIPCC__)
                    if (up_mode == 2) gr_up_q8_split_v2_kernel<T, 16><<<N / 16, THREADS, 0, st>>>(m);
                    else gr_up_q8_split_kernel<T, 16><<<N / 16, THREADS, 0, st>>>(m);
#else
                    gr_up_q8_split_kernel<T, 16><<<N / 16, THREADS, 0, st>>>(m);
#endif
                    break;
                case 8:  gr_up_q8_split_kernel<T, 8><<<N / 8, THREADS, 0, st>>>(m); break;
                case 4:  gr_up_q8_split_kernel<T, 4><<<N / 4, THREADS, 0, st>>>(m); break;
                case 2:  gr_up_q8_split_kernel<T, 2><<<N / 2, THREADS, 0, st>>>(m); break;
                default: gr_up_q8_fast_kernel<T, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg); break;
            }
        } else {
            gr_up_q8_fast_kernel<T, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        }
    } else gr_up_q8_kernel<T><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
}
void launch_q8(const GrMulti& m, float* scratch, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    float* part = scratch;
    float* ssg = scratch + (size_t) m.T * Q8_NKC * PR;
    switch (m.T) {
        case 1: launch_q8_t<1>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 2: launch_q8_t<2>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 3: launch_q8_t<3>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 4: launch_q8_t<4>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 5: launch_q8_t<5>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 6: launch_q8_t<6>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 7: launch_q8_t<7>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        default: launch_q8_t<8>(m, part, ssg, st, stamp_buf, stamp_i0); break;
    }
}

}  // namespace

#if STRATA_GR_FAST_BUILD
int g_gr_fast = -1;   // fused_gr_set_fast (the bench); -1 = STRATA_GR_FAST, else the card's default
static bool gr_fast() {
    static const int env = [] { const char* v = std::getenv("STRATA_GR_FAST"); return v ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (g_gr_fast >= 0) return g_gr_fast != 0;
    if (env >= 0) return env != 0;
#if defined(__HIPCC__)
    return is_wave64_dev();
#else
    static const bool sm70_on = [] { const char* v = std::getenv("STRATA_SM70_TABLE"); return v != nullptr && std::atoi(v) != 0; }();
    return cur_dev_volta() && sm70_on;   // PR 1401: opt-in   // CUDA: on Volta (V100-SXM2: 50.9 -> 46.7 us a read at T 1, bitwise); elsewhere opt-in
#endif
}
#else
int g_gr_fast = -1;
#endif
void fused_gr_set_fast(int on) { g_gr_fast = on; }

// STRATA_GR_V3: the stream-split hyper-connection read (gr_down_v3_kernel / gr_up_v3_kernel).  Another summation order than the default
// read (~1e-7; a greedy tie can flip, so the answers are not byte-identical to 0.2.6's).  0.2.7: ON by default on a compute capability 12.0
// card (RTX 50 / RTX PRO Blackwell: sm120_series.hpp, STRATA_SM120_PERF=0 turns the set off) with more than 13 GiB of memory, discrete;
// measured on the RTX PRO 5000 72 GB with every expert resident: code decode 245.1 -> 248.1 tok/s (+1.2%, identical tokens), a story prompt
// +6.4% (tokens changed, not a claim), held-out document prompt +4.3%, with STRATA_PROMPT_ATTN_IMMA=1 +1.5% decode / +1.6-1.8% prompt together,
// 5 pairs.  NOT a default elsewhere: it measured -3.0% / -5.9% on 2x RTX A4000 (sm_86) and +1.0% / -3.4% on an RTX 3060 (sm_86), and a 12 GB
// sm_120 card (RTX 5070: streams most experts, the read is a small share of its window) is unmeasured.  STRATA_GR_V3=0 / 1 forces it off / on
// on any card; never in a HIP build (gfx12 reports compute capability 12.0 too).  Decided per card, first asked in fused_gr_check (before any
// graph capture).
static bool gr_v3_default_on(int dev) {
#if defined(__HIPCC__)
    (void) dev;
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    if (dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && strata::gr_v3_default(false, p.major, p.minor, p.integrated != 0, (double) p.totalGlobalMem, strata::qwen_defaults_026()) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}


// BW-DENSE STRATA_GR_V3_PF: the v3 read's load-ordering variants, bitwise the kernels without them (gr_v3_screen: 0 differing, T 1-8).
// Bits 0-1 gr_down (1 = the staging's loads of every token in flight together, 2 = weight prefetch), bits 2-3 gr_up (1 = partial sums and
// per-row inputs loaded before use, 2 = weight prefetch), bits 4-5 gr_down rows a warp 2 / 4 (T <= 4).  Measured on the RTX PRO 5000 (cold
// weights, 16 sets, read = down + up): 5 (= down 1, up 1) is 4-8% faster at T 1-8 (T4 26.45 -> 24.90 us); weight prefetch and 2 / 4 rows a
// warp are slower (2 = +17% at T4) and stay off.  Default: 5 on a compute capability 12.0 card, 0 elsewhere (unmeasured there);
// STRATA_GR_V3_PF=0 restores the plain kernels, any value forces that mask.
static int v3_pf_mask() {
    static const int env = [] { const char* e = std::getenv("STRATA_GR_V3_PF"); return e != nullptr ? std::atoi(e) : -1; }();
    if (env >= 0) return env;
#if defined(__HIPCC__)
    return 0;
#else
    static int per_dev[64];   // 0 unknown, else mask + 1
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (!per_dev[dev]) {
        int ma = 0, mi = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = 1 + (ok ? strata::gr_v3_pf_default(ma, mi) : 0);
    }
    return per_dev[dev] - 1;
#endif
}
static int g_v3_pf_force = -1;   // fused_gr_v3_pf (tests, benchmarks): the mask for every read; -1 = STRATA_GR_V3_PF
// A kernel's dynamic shared memory opt-in (and its carveout) belongs to the DEVICE it is set on, not to the process: a layer split or a tensor-parallel run launches the
// same kernel on several cards, and a process-wide `static const bool once` set it on the first card that got there only.  The second card then launched past the
// 48 KB default and failed ("invalid argument", reported inside a graph capture as "operation failed due to a previous error during capture", 0 tokens).
// `done` is one flag per device; the first launch on each device sets the attributes (under a mutex: two cards' threads may arrive together).
template <class F>
static void set_attr_once_per_device(bool (&done)[64], F&& set) {
    static std::mutex mu;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); set(); return; }
    std::lock_guard<std::mutex> lk(mu);
    if (!done[dev]) {
        set();
        done[dev] = true;
    }
}
template <int K, int PF>
static void gr_down_pf_launch(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    constexpr size_t sm = (size_t) K * N * sizeof(float);
    static bool done[64] = {};
    set_attr_once_per_device(done, [] {
        cudaFuncSetAttribute(gr_down_v3_kernel<1, K, true, 1, PF>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm);
        cudaFuncSetAttribute(gr_down_v3_kernel<1, K, true, 1, PF>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    });
    gr_down_v3_kernel<1, K, true, 1, PF><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
}
template <int PF>
static bool gr_down_pf_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (n_tok) {
    case 1: gr_down_pf_launch<1, PF>(m, part, ssg, st); return true;
    case 2: gr_down_pf_launch<2, PF>(m, part, ssg, st); return true;
    case 3: gr_down_pf_launch<3, PF>(m, part, ssg, st); return true;
    case 4: gr_down_pf_launch<4, PF>(m, part, ssg, st); return true;
    case 5: gr_down_pf_launch<5, PF>(m, part, ssg, st); return true;
    case 6: gr_down_pf_launch<6, PF>(m, part, ssg, st); return true;
    case 7: if (kFusedGrMaxT >= 7) { gr_down_pf_launch<7, PF>(m, part, ssg, st); return true; } return false;
    case 8: if (kFusedGrMaxT >= 8) { gr_down_pf_launch<8, PF>(m, part, ssg, st); return true; } return false;
    default: return false;
    }
}
// the exact-T down kernels of 1..4 tokens with R2V rows a warp (2 or 4: half / a quarter of the blocks, each staging the stream's
// activations once for R2V times the rows; the same dots)
template <int K, int R2V>
static void gr_down_r2_launch(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    constexpr size_t sm = (size_t) K * N * sizeof(float);
    gr_down_v3_kernel<1, K, true, R2V><<<dim3(LR / (WARPS * R2V) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
}
// the same with the register-blocked dot phase (RB, STRATA_GR_V3_PF bit 7): its shared memory opt-in is set on first use
template <int K, int R2V>
static void gr_down_rb_launch(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    constexpr size_t sm = (size_t) K * N * sizeof(float);
    static bool done[64] = {};
    set_attr_once_per_device(done, [] {
        cudaFuncSetAttribute(gr_down_v3_kernel<1, K, true, R2V, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm);
        cudaFuncSetAttribute(gr_down_v3_kernel<1, K, true, R2V, 0, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    });
    gr_down_v3_kernel<1, K, true, R2V, 0, true><<<dim3(LR / (WARPS * R2V) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
}
template <int R2V>
static bool gr_down_rb_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (n_tok) {
    case 1: gr_down_rb_launch<1, R2V>(m, part, ssg, st); return true;
    case 2: gr_down_rb_launch<2, R2V>(m, part, ssg, st); return true;
    case 3: gr_down_rb_launch<3, R2V>(m, part, ssg, st); return true;
    case 4: gr_down_rb_launch<4, R2V>(m, part, ssg, st); return true;
    case 5: gr_down_rb_launch<5, R2V>(m, part, ssg, st); return true;
    case 6: gr_down_rb_launch<6, R2V>(m, part, ssg, st); return true;
    case 7: if (kFusedGrMaxT >= 7) { gr_down_rb_launch<7, R2V>(m, part, ssg, st); return true; } return false;
    case 8: if (kFusedGrMaxT >= 8) { gr_down_rb_launch<8, R2V>(m, part, ssg, st); return true; } return false;
    default: return false;
    }
}
template <int R2V>
static bool gr_down_r2_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (n_tok) {
    case 1: gr_down_r2_launch<1, R2V>(m, part, ssg, st); return true;
    case 2: gr_down_r2_launch<2, R2V>(m, part, ssg, st); return true;
    case 3: gr_down_r2_launch<3, R2V>(m, part, ssg, st); return true;
    case 4: gr_down_r2_launch<4, R2V>(m, part, ssg, st); return true;
    default: return false;
    }
}
static bool gr_down_pf_dispatch(int pf, int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (pf & 3) {
    case 1: return gr_down_pf_dispatch_k<1>(n_tok, m, part, ssg, st);
    case 2: return gr_down_pf_dispatch_k<2>(n_tok, m, part, ssg, st);
    case 3: return gr_down_pf_dispatch_k<3>(n_tok, m, part, ssg, st);
    default: return false;
    }
}
template <int PF>
static bool gr_up_pf_dispatch_k(int n_tok, const GrMulti& m, const float* part, const float* ssg, cudaStream_t st) {
#define GR_UP_PF(K) case K: gr_up_v3_kernel<1, K, true, PF><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg); return true;
    switch (n_tok) {
    GR_UP_PF(1) GR_UP_PF(2) GR_UP_PF(3) GR_UP_PF(4) GR_UP_PF(5) GR_UP_PF(6)
    case 7: if (kFusedGrMaxT >= 7) { gr_up_v3_kernel<1, 7, true, PF><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg); return true; } return false;
    case 8: if (kFusedGrMaxT >= 8) { gr_up_v3_kernel<1, 8, true, PF><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg); return true; } return false;
    default: return false;
    }
#undef GR_UP_PF
}
static bool gr_up_pf_dispatch(int pf, int n_tok, const GrMulti& m, const float* part, const float* ssg, cudaStream_t st) {
    switch (pf & 3) {
    case 1: return gr_up_pf_dispatch_k<1>(n_tok, m, part, ssg, st);
    case 2: return gr_up_pf_dispatch_k<2>(n_tok, m, part, ssg, st);
    case 3: return gr_up_pf_dispatch_k<3>(n_tok, m, part, ssg, st);
    default: return false;
    }
}

// One read of at most kFusedGrMaxT tokens: the kernels below are built for that many (the instantiations, the shared
// memory, the by-value launch argument), whatever the window is.
static bool fused_gr_read_multi_slice(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                                      unsigned long long* stamp_buf, int stamp_i0) {
    if (n_tok < 1 || n_tok > kFusedGrMaxT || xn_scratch == nullptr) {
        std::fprintf(stderr, "fused_gr_read_multi: invalid arguments\n");
        std::exit(1);
    }
    GrMulti m;
    for (int t = 0; t < n_tok; ++t) {
        m.a[t] = a[t];
        const FusedGrArgs& x = a[t];
        if (!x.R || !x.w_norm || !((x.w_down && x.w_up) || (x.q8_down && x.q8_up)) || !x.lo || !x.rs || !x.mixed || ((x.w_inject || x.q8_inject) && !x.inject_out) ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm || x.q8_down != a[0].q8_down ||
            x.q8_up != a[0].q8_up || x.q8_inject != a[0].q8_inject) {
            std::fprintf(stderr, "fused_gr_read_multi: invalid arguments for token %d\n", t);
            std::exit(1);
        }
    }
    const bool use_rdna_gr = rdna_gr_enabled();
    // S26 STRATA_QFUSE: every token needs its q8_1 destination; gr_up_q32_kernel / gr_up_q8_q32_kernel / rdna_gr_up_q32
    // own whole 32-col groups and need no atomic counter buffer (q8_cnt is only used when STRATA_QFUSE_HC_LOCAL=0 or STRATA_HC_REQ8)
#if defined(__HIPCC__)
    const bool bypass_for_hc_v6 = (kHcV6ShapeOk && (hc_v6_env() != 0 || hc_v7_env() != 0) && a[0].s_down == nullptr);
    const bool q32_no_cnt = ((qfuse_hc_local() && (!use_rdna_gr || bypass_for_hc_v6)) ||
                             (kHcV7ShapeOk && hc_v7_env() != 0)) && a[0].s_down == nullptr;
#elif !STRATA_GR_FAST_BUILD
    const bool bypass_for_hc_v6 = false;
    const bool q32_no_cnt = qfuse_hc_local() && a[0].s_down == nullptr && !use_rdna_gr;
#else
    const bool bypass_for_hc_v6 = false;
    const bool q32_no_cnt = false;
#endif
    bool q8 = a[0].q8_cnt != nullptr || q32_no_cnt;
    for (int t = 0; t < n_tok; ++t) q8 = q8 && a[t].q8_mixed != nullptr;
    if (!q8)
        for (int t = 0; t < n_tok; ++t) m.a[t].q8_mixed = nullptr;
    m.xn = xn_scratch;
    m.T = n_tok;
    cudaStream_t st = (cudaStream_t) stream;
    if (a[0].q8_down != nullptr && a[0].q8_up != nullptr) {   // inject: Q8_0 copy, or the BF16 rows
        launch_q8(m, xn_scratch, st, stamp_buf, stamp_i0);   // S23 experiment: STRATA_HC_Q8=1
        const cudaError_t eq = cudaGetLastError();
        if (eq != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi q8: %s\n", cudaGetErrorString(eq));
            std::exit(1);
        }
        return q8;
    }
    if (use_rdna_gr && !bypass_for_hc_v6 && !(q8 && a[0].q8_cnt == nullptr)) {
        rdna_gr_read_multi(m.a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
        const cudaError_t er = cudaGetLastError();
        if (er != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi rdna: %s\n", cudaGetErrorString(er));
            std::exit(1);
        }
        return q8;
    }
    // the two-kernel read above (another summation order): STRATA_GR_V3=0 / 1, unset = gr_v3_default_on (a 12.0 card with > 13 GiB)
    static const int v3_env = [] { const char* v = std::getenv("STRATA_GR_V3"); return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    static int split3[64] = {};   // per device: 0 = not decided yet, 1 / 2 = column halves S, -1 = does not fit
    int dev3 = 0;
    cudaGetDevice(&dev3);
    const bool v3 = !bypass_for_hc_v6 &&
                    (v3_env >= 0 ? v3_env == 1 : gr_v3_default_on(dev3));
    if (v3) {
        if (dev3 >= 0 && dev3 < 64 && split3[dev3] == 0) {
            int optin = 0;
            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev3);
            const int limit = optin > 0 ? optin : 48 * 1024;
            const int need1 = (int) (kFusedGrMaxT * N * sizeof(float)), need6 = (int) (6 * N * sizeof(float)),
                      need5 = (int) (5 * N * sizeof(float)), need2 = need1 / 2;
            int split = -1;
            if (need1 <= limit &&
                cudaFuncSetAttribute(gr_down_v3_kernel<1, kFusedGrMaxT, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, need1) == cudaSuccess &&
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 6, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, need6) == cudaSuccess &&
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 5, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, need5) == cudaSuccess) {
                if (kFusedGrMaxT >= 8) {   // the exact 7- and 8-token instantiations (STRATA_GR_R2: rows per warp 1 / 2 / 4)
                    const int need7 = (int) (7 * N * sizeof(float)), need8 = (int) (8 * N * sizeof(float));
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 5, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need5);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 6, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need6);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 7, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, need7);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 7, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need7);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 7, true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, need7);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 8, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, need8);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 8, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need8);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 8, true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, need8);
                }
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 1, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 3, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 5, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 6, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 4, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, kFusedGrMaxT, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                split = 1;
            } else if (need2 <= limit)
                // #375 (kenh0u): the S = 2 split (a 64 KB opt-in card: Turing) disagrees with itself in gr_parity
                // (graph replay vs direct call) - such a card keeps the default read until that split is fixed
                std::fprintf(stderr, "strata: STRATA_GR_V3=1 needs the two-half split on this card, which fails its "
                                     "checks (#375): the default read is used\n");
            cudaGetLastError();   // drop any error the attempts left behind
            split3[dev3] = split;
        }
    }
    const int split = v3 && dev3 >= 0 && dev3 < 64 && a[0].s_down == nullptr && a[0].s_up == nullptr ? split3[dev3] : -1;
    if (split > 0) {   // 2 kernels; scratch = partials + sums of squares
        float* part = xn_scratch;
        float* ssg = xn_scratch + (size_t) n_tok * HC * 2 * PR;   // room for S = 2
        strata::dispatch::kernel(strata::dispatch::kHc, 20 + split, 0, N, LR, n_tok);   // BW-MEASURE: the stream-split (v3) bf16 read; it declines Q8 weights (s_down set)
        const size_t sm = (size_t) n_tok * (N / split) * sizeof(float);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
        const int pfm = g_v3_pf_force >= 0 ? g_v3_pf_force : v3_pf_mask();
        if (split == 2) gr_down_v3_kernel<2><<<dim3(LR / WARPS + 1, HC * 2), THREADS, sm, st>>>(m, part, ssg);
        else if ((pfm & 128) != 0 && n_tok >= 5 && gr_down_rb_dispatch_k<2>(n_tok, m, part, ssg, st)) {}
        else if ((pfm & 256) != 0 && gr_down_rb_dispatch_k<4>(n_tok, m, part, ssg, st)) {}
        else if (((pfm >> 4) & 3) == 1 && gr_down_r2_dispatch_k<2>(n_tok, m, part, ssg, st)) {}
        else if (((pfm >> 4) & 3) == 2 && gr_down_r2_dispatch_k<4>(n_tok, m, part, ssg, st)) {}
        else if ((pfm & 3) != 0 && gr_down_pf_dispatch(pfm & 3, n_tok, m, part, ssg, st)) {}
        else if (n_tok == 1) gr_down_v3_kernel<1, 1, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 2) gr_down_v3_kernel<1, 2, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 3) gr_down_v3_kernel<1, 3, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 4) gr_down_v3_kernel<1, 4, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 5 && gr_r2() == 2) gr_down_v3_kernel<1, 5, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 5) gr_down_v3_kernel<1, 5, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 6 && gr_r2() == 2) gr_down_v3_kernel<1, 6, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 6) gr_down_v3_kernel<1, 6, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() == 2) gr_down_v3_kernel<1, 7, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() == 4) gr_down_v3_kernel<1, 7, true, 4><<<dim3(LR / (WARPS * 4) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() == 1) gr_down_v3_kernel<1, 7, true, 1><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() == 2) gr_down_v3_kernel<1, 8, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() == 4) gr_down_v3_kernel<1, 8, true, 4><<<dim3(LR / (WARPS * 4) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() == 1) gr_down_v3_kernel<1, 8, true, 1><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else gr_down_v3_kernel<1, kFusedGrMaxT, false><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
        if (split == 2) gr_up_v3_kernel<2><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (((pfm >> 2) & 3) != 0 && gr_up_pf_dispatch((pfm >> 2) & 3, n_tok, m, part, ssg, st)) {}
        else if (n_tok == 1) gr_up_v3_kernel<1, 1, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 2) gr_up_v3_kernel<1, 2, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 3) gr_up_v3_kernel<1, 3, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 4) gr_up_v3_kernel<1, 4, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 5) gr_up_v3_kernel<1, 5, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 6) gr_up_v3_kernel<1, 6, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() > 0) gr_up_v3_kernel<1, 7, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() > 0) gr_up_v3_kernel<1, 8, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else gr_up_v3_kernel<1, kFusedGrMaxT, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        const cudaError_t e3 = cudaGetLastError();
        if (e3 != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi v3: %s\n", cudaGetErrorString(e3));
            std::exit(1);
        }
        return false;   // the v3 read: no q8_1 (the caller quantizes)
    }
#if defined(__HIPCC__)
    // gfx906 (wave64), opt-in STRATA_GR_SPLIT=1: the latency-hidden norm/up (STRATA_GR_FAST) with the K-split down (~3% faster
    // per verify window).  Its fixed-order finish sums the K slices in another order than the single-token
    // fused_gr_read, so the multi-token read is then no longer bitwise equal to T single-token calls (gr_parity's
    // contract); off by default for that reason.
    static const bool split_on = std::getenv("STRATA_GR_SPLIT") && std::string(std::getenv("STRATA_GR_SPLIT")) == "1";
    if (split_on && is_wave64_dev() && a[0].s_down == nullptr) {   // its K-split down reads bf16 rows (not STRATA_HC_REQ8)
        const bool fast = gr_fast();
        if (fast) gr_norm_fast_kernel<<<n_tok, THREADS, 0, st>>>(m);
        else gr_norm_multi_kernel<<<n_tok, THREADS, 0, st>>>(m);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
        gr_down_split_kernel<<<dim3(DOWN_BLOCKS + 1, GS_S), GS_WAVES * 64, (size_t) n_tok * GS_SL * sizeof(float), st>>>(
            m);
        gr_down_finish_kernel<<<(unsigned) ((n_tok * GS_ROWS + 255) / 256), 256, 0, st>>>(m);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
        if (fast) gr_up_fast_kernel<<<UPM_BLOCKS, THREADS, 0, st>>>(m);
        else gr_up_multi_kernel<<<UPM_BLOCKS, THREADS, 0, st>>>(m);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        return false;   // the gfx906 STRATA_GR_SPLIT read: no q8_1 (the caller quantizes), like the v3 path above
    }
#endif
    // the default read (STRATA_GR_V3 unset): v1, or the bitwise-equal v2 / v3 this card's check accepted
    launch_multi(m, fused_gr_variant(), st, stamp_buf, stamp_i0);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_read_multi: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return q8;
}

// The multi read for a window of up to kFusedGrWideT tokens.  Up to kFusedGrMaxT tokens it is the read above untouched
// (the same kernels, the same bits).  A wider window (9..16 rows: the batch groups of a four-card split) is read in
// slices of at most kFusedGrMaxT tokens, in order on the stream.  Every token's outputs are strictly its own (no value
// crosses tokens), so the slices are bitwise the one wide read; the cost is the hyper-connection weights read once per
// slice.  The STRATA_QFUSE counters belong to token 0: each slice's first token carries them (the kernels zero them
// again for the next launch); the profile stamps are the first slice's.
void fused_gr_v3_pf(int mask) { g_v3_pf_force = mask; }
// The bench only: registers, spills, shared memory and resident blocks a multiprocessor of the v3 kernels (T = 4) on the current card, one line each.
void fused_gr_v3_print_resources() {
#if defined(__HIPCC__)
    std::printf("gr_v3 resources: not printed on HIP\n");
    return;
#else
    auto one = [](const char* name, const void* f, size_t dyn) {
        cudaFuncAttributes a;
        int blocks = 0;
        if (cudaFuncGetAttributes(&a, f) == cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, f, THREADS, dyn) == cudaSuccess)
            std::printf("gr_v3 %-22s regs %3d  local %4zu B  static smem %5zu B  dyn smem %6zu B  blocks/SM %d\n", name, a.numRegs, a.localSizeBytes,
                        a.sharedSizeBytes, dyn, blocks);
        else {
            cudaGetLastError();
            std::printf("gr_v3 %-22s (no attributes)\n", name);
        }
    };
    const size_t sm4 = (size_t) 4 * N * sizeof(float);
    one("down T4 plain", (const void*) gr_down_v3_kernel<1, 4, true, 1, 0>, sm4);
    one("down T4 pf1 (batched)", (const void*) gr_down_v3_kernel<1, 4, true, 1, 1>, sm4);
    one("down T4 pf2 (weights)", (const void*) gr_down_v3_kernel<1, 4, true, 1, 2>, sm4);
    one("down T4 pf3", (const void*) gr_down_v3_kernel<1, 4, true, 1, 3>, sm4);
    one("up T4 plain", (const void*) gr_up_v3_kernel<1, 4, true, 0>, 0);
    one("up T4 pf1 (batched)", (const void*) gr_up_v3_kernel<1, 4, true, 1>, 0);
    one("up T4 pf2 (weights)", (const void*) gr_up_v3_kernel<1, 4, true, 2>, 0);
    one("up T4 pf3", (const void*) gr_up_v3_kernel<1, 4, true, 3>, 0);
#endif
}

// ================================ Single-Pass Wide Q8 Hyper-Connection (T = 9..32) ================================
// Avoids 2x-4x repeated reads of w_down & w_up at T=16..32 by running 1 norm+quant pass, 1 dense_i8_tc_mmvq(Q8_0)
// pass for w_down, 1 dense_i8_tc_mmvq(Q8_0) pass for w_up, and 1 fused mix+Q8_1 pass! (STRATA_HC_WIDE=0 disables.)
namespace {
#if !defined(__HIPCC__)
struct WideGrQ81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(WideGrQ81Block) == 36, "Q8_1 block size");

constexpr int kWideDownKS = 8;

struct WideGrScratch {
    uint8_t* xn_q8 = nullptr;   // kFusedGrWideT * (D / 32) * 36
    uint8_t* lo_q8 = nullptr;   // kFusedGrWideT * (LR / 32) * 36
    float* u_buf = nullptr;     // kFusedGrWideT * D
    float* down_part = nullptr; // kWideDownKS * kFusedGrWideT * LR
    bool attempted = false;
};
WideGrScratch g_wide_gr_scr[64];

static void wide_gr_ensure_scratch(int dev) {
    if (dev < 0 || dev >= 64) return;
    WideGrScratch& s = g_wide_gr_scr[dev];
    if (s.xn_q8 != nullptr || s.attempted) return;
    s.attempted = true;
    const size_t b_xn = (size_t) kFusedGrWideT * (size_t) (D / 32) * 36u;
    const size_t b_lo = (size_t) kFusedGrWideT * (size_t) (LR / 32) * 36u;
    const size_t b_u  = (size_t) kFusedGrWideT * (size_t) D * sizeof(float);
    const size_t b_dp = (size_t) kWideDownKS * (size_t) kFusedGrWideT * (size_t) (LR + HC) * sizeof(float);
    if (cudaMalloc(&s.xn_q8, b_xn) != cudaSuccess ||
        cudaMalloc(&s.lo_q8, b_lo) != cudaSuccess ||
        cudaMalloc(&s.u_buf, b_u) != cudaSuccess ||
        cudaMalloc(&s.down_part, b_dp) != cudaSuccess) {
        if (s.xn_q8) cudaFree(s.xn_q8);
        if (s.lo_q8) cudaFree(s.lo_q8);
        if (s.u_buf) cudaFree(s.u_buf);
        if (s.down_part) cudaFree(s.down_part);
        s.xn_q8 = nullptr; s.lo_q8 = nullptr; s.u_buf = nullptr; s.down_part = nullptr;
        (void) cudaGetLastError();
    }
}

// K-split Coalesced uint4 SMEM INT8 Tensor Core GEMM for HC w_down [LR=256, D=8192] (Q8_0) x xn_q8 [T, D] (Q8_1):
// Launches (LR/16) * 8 = 128 CTAs (256 threads) — reads q8_down ONCE coalesced via uint4 for ALL T <= 64 tokens!
template <int KW, int TW, int NTILES>
__global__ void __launch_bounds__(256) gr_wide_down_q8_ksplit_kernel(
    const uint8_t* __restrict__ q8_down, const WideGrQ81Block* __restrict__ xn_q8,
    float* __restrict__ down_part, int n_tok) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(KW * TW == 8, "8 warps per CTA");
    constexpr int B_PER_W = 8 / KW;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;
    constexpr int NB_D = D / 32;  // 256
    constexpr size_t RBYTES = (size_t) NB_D * 34u;  // 8704 (% 256 == 0!)

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int kw = (TW == 2) ? (warp >> 1) : warp;
    const int tw = (TW == 2) ? (warp & 1) : 0;

    const int r_base = (int) blockIdx.x * 16;
    const int ks = (int) blockIdx.y;
    constexpr int B_PER_KS = NB_D / kWideDownKS;  // 32 (4 chunks of 8 blocks!)
    const int b0 = ks * B_PER_KS;
    const int b1 = b0 + B_PER_KS;

    __shared__ alignas(16) uint8_t s_w[16 * 272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * 256];
            float dx[BN * 8];
        } x;
        float red[KW * BN * 16];
    } u;

    const int tok_base = tw * BN_W;
    const int8_t* my_xq = u.x.xq + tok_base * 256;
    const float* my_dx = u.x.dx + tok_base * 8;
    const int b_start = kw * B_PER_W;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row = tid >> 4;
    const int w_vec = tid & 15;
    const bool w_ok = (r_base + w_row) < LR;
    const bool w16_ok = (tid < 16) && ((r_base + tid) < LR);

    for (int bk = b0; bk < b1; bk += 8) {
        if (w_ok) {
            const uint8_t* src = q8_down + (size_t) (r_base + w_row) * RBYTES + (size_t) bk * 34u;
            reinterpret_cast<uint4*>(s_w + w_row * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src) + w_vec);
        }
        if (w16_ok) {
            const uint8_t* src = q8_down + (size_t) (r_base + tid) * RBYTES + (size_t) bk * 34u;
            reinterpret_cast<uint4*>(s_w + tid * 272)[16] = __ldg(reinterpret_cast<const uint4*>(src) + 16);
        }
        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            if (tk < n_tok) {
                const WideGrQ81Block& xb = xn_q8[(size_t) tk * NB_D + (size_t) (bk + b)];
                u.x.dx[idx] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x.dx[idx] = 0.0f;
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tok_base < n_tok) {
#pragma unroll
            for (int bi = 0; bi < B_PER_W; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = s_w + g * 272 + b * 34;
                const uint8_t* blk1 = s_w + (g + 8) * 272 + b * 34;
                const float dw0 = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk0)));
                const float dw1 = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk1)));
                const uint16_t* p0a = reinterpret_cast<const uint16_t*>(blk0 + 2 + tig * 4);
                const uint16_t* p0b = reinterpret_cast<const uint16_t*>(blk0 + 18 + tig * 4);
                const uint16_t* p1a = reinterpret_cast<const uint16_t*>(blk1 + 2 + tig * 4);
                const uint16_t* p1b = reinterpret_cast<const uint16_t*>(blk1 + 18 + tig * 4);
                const uint32_t a0 = (uint32_t) p0a[0] | ((uint32_t) p0a[1] << 16);
                const uint32_t a2 = (uint32_t) p0b[0] | ((uint32_t) p0b[1] << 16);
                const uint32_t a1 = (uint32_t) p1a[0] | ((uint32_t) p1a[1] << 16);
                const uint32_t a3 = (uint32_t) p1b[0] | ((uint32_t) p1b[1] << 16);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * my_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * my_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * my_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * my_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[(kw * BN + t0) * 16 + g] = acc[nt][0];
        u.red[(kw * BN + t1) * 16 + g] = acc[nt][1];
        u.red[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
        u.red[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < n_tok * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int r_glob = r_base + lr;
        if (r_glob < LR) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + tk) * 16 + lr];
            down_part[((size_t) ks * (size_t) n_tok + (size_t) tk) * LR + r_glob] = sum;
        }
    }
#else
    (void) q8_down; (void) xn_q8; (void) down_part; (void) n_tok;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

__global__ void __launch_bounds__(256) gr_wide_norm_q8_kernel(
    const float* R_base, float* R_out_base,
    const float* __restrict__ bo_base, const float* __restrict__ inj_base, bool apply,
    const float* __restrict__ w_norm, float eps,
    float* __restrict__ rs_base, float* __restrict__ xn_base,
    WideGrQ81Block* __restrict__ xn_q8) {
    // grid = dim3(HC, n_tok), block = 256 threads (8 warps)
    const int c = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_wsum[8];
    __shared__ float s_r;

    const float gw = apply ? (2.0f * sigmoidf_(inj_base[t * HC + c] / (float) HC)) : 0.0f;
    const float* Rp = R_base + (size_t) t * D + (size_t) c * N;
    float* Rop = apply ? (R_out_base + (size_t) t * D + (size_t) c * N) : nullptr;
    const float* bop = apply ? (bo_base + (size_t) t * N) : nullptr;
    const float* wnp = w_norm + (size_t) c * N;
    float* xnp = xn_base + (size_t) t * D + (size_t) c * N;

    // Pass 1: apply pending write (if any), compute sum of squares, write R' * w_norm into xnp
    float ss = 0.0f;
    for (int i = tid * 4; i < N; i += 256 * 4) {
        float4 r = *reinterpret_cast<const float4*>(Rp + i);
        if (apply) {
            const float4 b = *reinterpret_cast<const float4*>(bop + i);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            *reinterpret_cast<float4*>(Rop + i) = r;
        }
        ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        const float4 g = *reinterpret_cast<const float4*>(wnp + i);
        *reinterpret_cast<float4*>(xnp + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
    ss = warp_sum(ss);
    if (lane == 0) s_wsum[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wsum[w];
        const float r = rsqrtf(tot / (float) N + eps);
        s_r = r;
        rs_base[t * HC + c] = r;
    }
    __syncthreads();
    const float r = s_r;

    // Pass 2: scale xnp by r and quantize each 32-elem group into xn_q8 (1 warp per 32 elems!)
    constexpr int NB_N = N / 32;
    constexpr int NB_D = D / 32;
    for (int b = warp; b < NB_N; b += 8) {
        const int idx = b * 32 + lane;
        const float v = xnp[idx] * r;
        xnp[idx] = v;
        float amax = fabsf(v), sum = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(v, d, amax);
        WideGrQ81Block& dst = xn_q8[(size_t) t * NB_D + (size_t) c * NB_N + b];
        dst.qs[lane] = q;
        if (lane == 0) dst.ds = q8_1_ds(d, sum);
    }
}

__global__ void __launch_bounds__(256) gr_wide_inject_kernel(
    const float* __restrict__ xn_base, const uint8_t* __restrict__ q8_inj, const uint16_t* __restrict__ bf_inj,
    float* __restrict__ out_base, int n_tok) {
    (void) n_tok;
    // grid = dim3(HC, n_tok), block = 256 (8 warps)
    const int row = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_wsum[8];

    const float* xnp = xn_base + (size_t) t * D;
    float acc = 0.0f;
    if (q8_inj != nullptr) {
        constexpr int NB_D = D / 32;
        const uint8_t* wp = q8_inj + (size_t) row * NB_D * 34u;
        for (int b = warp; b < NB_D; b += 8) {
            const uint8_t* blk = wp + (size_t) b * 34u;
            const unsigned short dh = (unsigned short) blk[0] | ((unsigned short) blk[1] << 8);
            const float dw = __half2float(__ushort_as_half(dh));
            const int8_t wv = (int8_t) blk[2 + lane];
            acc = fmaf(dw * (float) wv, xnp[b * 32 + lane], acc);
        }
    } else {
        const uint16_t* wp = bf_inj + (size_t) row * D;
        for (int i = tid; i < D; i += 256) {
            const float wv = __uint_as_float((uint32_t) wp[i] << 16);
            acc = fmaf(wv, xnp[i], acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) s_wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wsum[w];
        out_base[t * HC + row] = tot;
    }
}

__global__ void __launch_bounds__(256) gr_wide_silu_q8_kernel(
    float* __restrict__ lo_base, const float* __restrict__ down_part, int n_tok, WideGrQ81Block* __restrict__ lo_q8) {
    // grid = n_tok, block = 256 (8 warps); LR = 256 or 320
    const int t = (int) blockIdx.x;
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    constexpr int NB_LR = LR / 32;
    float* lop = lo_base + (size_t) t * LR;
    for (int b = warp; b < NB_LR; b += 8) {
        const int idx = b * 32 + lane;
        float raw = 0.0f;
        if (down_part != nullptr) {
#pragma unroll
            for (int ks = 0; ks < kWideDownKS; ++ks)
                raw += down_part[((size_t) ks * (size_t) n_tok + (size_t) t) * LR + idx];
        } else {
            raw = lop[idx];
        }
        const float x = raw / (float) HC;
        const float v = x / (1.0f + __expf(-x));
        lop[idx] = v;
        float amax = fabsf(v), sum = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(v, d, amax);
        WideGrQ81Block& dst = lo_q8[(size_t) t * NB_LR + b];
        dst.qs[lane] = q;
        if (lane == 0) dst.ds = q8_1_ds(d, sum);
    }
}

__global__ void __launch_bounds__(256) gr_wide_mix_q8_kernel(
    const float* __restrict__ xn_base, const float* __restrict__ u_base,
    float* __restrict__ mixed_base, WideGrQ81Block* __restrict__ q8_mixed_base) {
    // grid = dim3(N / 256, n_tok), block = 256 (8 warps -> 8 Q8_1 blocks of 32 cols!)
    const int blk = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    const int b = blk * 8 + warp;
    const int col = b * 32 + lane;
    constexpr int NB_N = N / 32;

    const float* xnp = xn_base + (size_t) t * D + col;
    const float* up = u_base + (size_t) t * D + col;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        s = fmaf(xnp[c * N], sigmoidf_(up[c * N]), s);
    }
    const float m = s / (float) HC;
    mixed_base[(size_t) t * N + col] = m;
    if (q8_mixed_base != nullptr) {
        float amax = fabsf(m), sum = m;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(m, d, amax);
        WideGrQ81Block& dst = q8_mixed_base[(size_t) t * NB_N + b];
        dst.qs[lane] = q;
        if (lane == 0) dst.ds = q8_1_ds(d, sum);
    }
}

#if STRATA_VERIFY_MAX_T >= 16
// ================================ Spec K11-A: Fused Wide-64 HC Pipeline (T = 9..64) ================================
// 1. gr_wide_norm_q8_smem_kernel: stages R_post*w_norm in SMEM (8 KiB for N=2048), eliminating 336 MB xnp DRAM bounce,
//    and emits pdl_trigger() after rsqrtf so gr_wide_down_inj prefetches static weights during Pass 2. (0-ULP exact)
// 2. gr_wide_down_inj_q8_pdl_kernel: double-buffered cp.async.cg + pre-pdl_wait() weight prefetch + folded HC=4 inject
//    (both BF16 w_inject and Q8_0 q8_inject evaluated directly against FP32 xn_scratch once across all 4 rows!).
// 3. gr_wide_silu_inj_q8_pdl_kernel: entry pdl_trigger() + pdl_wait() (hides all 80 silu launches behind up_mix DMA!)
//    reducing both LR lo_q8 (0-ULP exact) and HC inject_out.
// 4. gr_wide_up_mix_q8_pdl_{16,32}_kernel: pre-pdl_wait() cp.async.cg of static q8_up (<= 27.6 KiB <= 32 KiB SMEM,
//    0 carveout cliffs!), unrolled (b_even, b_odd) aligned LDS.32 + __funnelshift_r in exact sequential b=0..7 order
//    (0-ULP bit-exact with dense_i8_tc_mmvq + gr_wide_mix_q8_kernel!), fused HC mix + direct warp Q8_1!

__global__ void __launch_bounds__(256) gr_wide_norm_q8_smem_kernel(
    const float* R_base, float* R_out_base,
    const float* __restrict__ bo_base, const float* __restrict__ inj_base, bool apply,
    const float* __restrict__ w_norm, float eps,
    float* __restrict__ rs_base, float* __restrict__ xn_base,
    WideGrQ81Block* __restrict__ xn_q8) {
    const int c = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ alignas(16) float s_x[N];
    __shared__ float s_wsum[8];
    __shared__ float s_r;

    const float gw = apply ? (2.0f * sigmoidf_(inj_base[t * HC + c] / (float) HC)) : 0.0f;
    const float* Rp = R_base + (size_t) t * D + (size_t) c * N;
    float* Rop = apply ? (R_out_base + (size_t) t * D + (size_t) c * N) : nullptr;
    const float* bop = apply ? (bo_base + (size_t) t * N) : nullptr;
    const float* wnp = w_norm + (size_t) c * N;
    float* xnp = xn_base + (size_t) t * D + (size_t) c * N;

    float ss = 0.0f;
    for (int i = tid * 4; i < N; i += 256 * 4) {
        float4 r = *reinterpret_cast<const float4*>(Rp + i);
        if (apply) {
            const float4 b = *reinterpret_cast<const float4*>(bop + i);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            *reinterpret_cast<float4*>(Rop + i) = r;
        }
        ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        const float4 g = *reinterpret_cast<const float4*>(wnp + i);
        *reinterpret_cast<float4*>(s_x + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
    ss = warp_sum(ss);
    if (lane == 0) s_wsum[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wsum[w];
        const float r = rsqrtf(tot / (float) N + eps);
        s_r = r;
        rs_base[t * HC + c] = r;
    }
    __syncthreads();
    const float r = s_r;
    pdl_trigger();

    constexpr int NB_N = N / 32;
    constexpr int NB_D = D / 32;
    for (int b = warp; b < NB_N; b += 8) {
        const int idx = b * 32 + lane;
        const float v = s_x[idx] * r;
        xnp[idx] = v;
        float amax = fabsf(v), sum = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(v, d, amax);
        WideGrQ81Block& dst = xn_q8[(size_t) t * NB_D + (size_t) c * NB_N + b];
        dst.qs[lane] = q;
        if (lane == 0) dst.ds = q8_1_ds(d, sum);
    }
}

template <int KW, int TW, int NTILES, int KS>
__global__ void __launch_bounds__(256) gr_wide_down_inj_q8_pdl_kernel(
    const uint8_t* q8_down_, const uint8_t* q8_inj_, const uint16_t* bf_inj_,
    const float* xn_base_, const WideGrQ81Block* xn_q8_,
    float* down_part_, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (LR == 256 && HC == 4 && (N % 32) == 0 && ((D / 32) % (KS * 8)) == 0) {
        static_assert(KW * TW == 8, "8 warps per CTA");
        static_assert(KS == 4 || KS == 8, "KS must be 4 or 8");
        constexpr int B_PER_W = 8 / KW;
        constexpr int BN_W = NTILES * 8;
        constexpr int BN = TW * BN_W;
        constexpr int NB_D = D / 32;
        constexpr size_t RBYTES = (size_t) NB_D * 34u;
        constexpr int B_PER_KS = NB_D / KS;            // 32 (KS=8) or 64 (KS=4)
        constexpr int CHUNK_B = 32;                    // 1024 cols per BF16/Q8_0 inject chunk (fits 8 KiB ws.bf!)
        constexpr int CHUNK_COLS = CHUNK_B * 32;       // 1024
        constexpr int CHUNK_Q8_BYTES = CHUNK_B * 34;   // 1088 B = 68 x 16 B
        constexpr int DP_STRIDE = LR + HC;

        const int tid = (int) threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int r_base = (int) blockIdx.x * 16;
        const int ks = (int) blockIdx.y;
        const int t_slice = (int) blockIdx.z * BN;     // 0 for single-slice, 0 or 32 for 2-slice KS=4!
        const int n_tok_here = (n_tok > t_slice) ? ((n_tok - t_slice < BN) ? (n_tok - t_slice) : BN) : 0;
        const int b0 = ks * B_PER_KS;
        const int b1 = b0 + B_PER_KS;

        __shared__ union {
            alignas(16) uint8_t sw[2][16 * 272];       // 8,704 B (also holds HC * CHUNK_Q8_BYTES = 4,352 B in sw[0])
            alignas(16) uint16_t bf[HC][CHUNK_COLS];   // 8,192 B (for HC=4, CHUNK_COLS=1024)
        } ws;
        __shared__ union {
            struct {
                alignas(16) int8_t xq[BN * 256];
                float dx[BN * 8];
            } x;
            float red[KW * BN * 16];
        } u;

        // Folded HC=4 inject CTAs (blockIdx.x >= LR/16):
        // Split across ceil(n_tok_here / 16) CTAs per (ks, slice) so each warp handles at most 2 tokens even at T=64
        // (eliminating the 8-CTA straggler tail!). Handles both BF16 w_inject and Q8_0 q8_inject FP32-exact!
        if (r_base >= LR) {
            const int inj_tile = (int) blockIdx.x - (LR / 16);
            const int tk0 = t_slice + inj_tile * 16;
            const int tk1 = (tk0 + 16 < n_tok) ? (tk0 + 16) : n_tok;
            const bool is_q8 = (q8_inj_ != nullptr);
            auto stage_inj_chunk = [&](int cb) {
                if (is_q8) {
                    constexpr int Q8_VECS = (HC * CHUNK_Q8_BYTES) / 16;   // 272 uint4s
                    for (int idx = tid; idx < Q8_VECS; idx += 256) {
                        const int row = idx / (CHUNK_Q8_BYTES / 16);
                        const int v = idx - row * (CHUNK_Q8_BYTES / 16);
                        cp_async16(ws.sw[0] + row * CHUNK_Q8_BYTES + v * 16,
                                   q8_inj_ + (size_t) row * RBYTES + (size_t) cb * 34u + (size_t) v * 16u);
                    }
                } else {
                    constexpr int BF_VECS = (HC * CHUNK_COLS) / 8;        // 512 uint4s
                    for (int idx = tid; idx < BF_VECS; idx += 256) {
                        const int row = idx / (CHUNK_COLS / 8);
                        const int v = idx - row * (CHUNK_COLS / 8);
                        cp_async16(&ws.bf[row][v * 8],
                                   bf_inj_ + (size_t) row * D + (size_t) cb * 32u + (size_t) v * 8u);
                    }
                }
                cp_async_commit();
            };

            stage_inj_chunk(b0);
            pdl_wait();
            const float* STRATA_PDL_RESTRICT xn_base = xn_base_;
            float* STRATA_PDL_RESTRICT down_part = down_part_;
            constexpr int N_CHUNKS = B_PER_KS / CHUNK_B;   // 1 (KS=8) or 2 (KS=4)
            float acc_t[2][HC];
#pragma unroll
            for (int ti = 0; ti < 2; ++ti)
#pragma unroll
                for (int r = 0; r < HC; ++r) acc_t[ti][r] = 0.0f;

#pragma unroll
            for (int ch = 0; ch < N_CHUNKS; ++ch) {
                const int cb = b0 + ch * CHUNK_B;
                if (ch > 0) stage_inj_chunk(cb);
                cp_async_wait0();
                __syncthreads();
#pragma unroll
                for (int ti = 0; ti < 2; ++ti) {
                    const int tk = tk0 + warp + ti * 8;
                    if (tk < tk1) {
                        const float* xnp = xn_base + (size_t) tk * D + (size_t) cb * 32u;
                        if (is_q8) {
                            for (int bi = 0; bi < CHUNK_B; ++bi) {
                                const float xv = xnp[bi * 32 + lane];
#pragma unroll
                                for (int r = 0; r < HC; ++r) {
                                    const uint8_t* blk = ws.sw[0] + r * CHUNK_Q8_BYTES + bi * 34;
                                    const float dw = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
                                    const int8_t wv = (int8_t) blk[2 + lane];
                                    acc_t[ti][r] = fmaf(dw * (float) wv, xv, acc_t[ti][r]);
                                }
                            }
                        } else {
                            for (int j = lane * 4; j < CHUNK_COLS; j += 128) {
                                const float4 xv = *reinterpret_cast<const float4*>(xnp + j);
#pragma unroll
                                for (int r = 0; r < HC; ++r) {
                                    const uint2 w2 = *reinterpret_cast<const uint2*>(&ws.bf[r][j]);
                                    acc_t[ti][r] = fmaf(__uint_as_float(w2.x << 16), xv.x, acc_t[ti][r]);
                                    acc_t[ti][r] = fmaf(__uint_as_float(w2.x & 0xffff0000u), xv.y, acc_t[ti][r]);
                                    acc_t[ti][r] = fmaf(__uint_as_float(w2.y << 16), xv.z, acc_t[ti][r]);
                                    acc_t[ti][r] = fmaf(__uint_as_float(w2.y & 0xffff0000u), xv.w, acc_t[ti][r]);
                                }
                            }
                        }
                    }
                }
                if constexpr (N_CHUNKS > 1) {
                    if (ch + 1 < N_CHUNKS) __syncthreads();
                }
            }
            pdl_trigger();
#pragma unroll
            for (int ti = 0; ti < 2; ++ti) {
                const int tk = tk0 + warp + ti * 8;
                if (tk < tk1) {
#pragma unroll
                    for (int r = 0; r < HC; ++r) {
                        const float tot = warp_sum(acc_t[ti][r]);
                        if (lane == 0)
                            down_part[((size_t) ks * (size_t) n_tok + (size_t) tk) * DP_STRIDE + LR + r] = tot;
                    }
                }
            }
            return;
        }

        const int g = lane >> 2;
        const int tig = lane & 3;
        const int kw = (TW == 2) ? (warp >> 1) : warp;
        const int tw = (TW == 2) ? (warp & 1) : 0;
        const uint8_t* w_base = q8_down_ + (size_t) r_base * RBYTES;

        const int w_row = tid >> 4;
        const int w_vec = tid & 15;
        auto stage_w = [&](int slot, int bk) {
            const uint8_t* src0 = w_base + (size_t) w_row * RBYTES + (size_t) bk * 34u;
            cp_async16(ws.sw[slot] + w_row * 272 + w_vec * 16, src0 + w_vec * 16);
            if (tid < 16) {
                const uint8_t* src1 = w_base + (size_t) tid * RBYTES + (size_t) bk * 34u;
                cp_async16(ws.sw[slot] + tid * 272 + 256, src1 + 256);
            }
            cp_async_commit();
        };

        // Issue chunk 0 static weight DMA BEFORE pdl_wait()!
        stage_w(0, b0);
        pdl_wait();
        const WideGrQ81Block* STRATA_PDL_RESTRICT xn_q8 = xn_q8_;
        float* STRATA_PDL_RESTRICT down_part = down_part_;

        const int tok_base = tw * BN_W;
        const int8_t* my_xq = u.x.xq + tok_base * 256;
        const float* my_dx = u.x.dx + tok_base * 8;
        const int b_start = kw * B_PER_W;

        float acc[NTILES][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }

        int slot = 0;
        for (int bk = b0; bk < b1; bk += 8) {
            const bool has_next = (bk + 8) < b1;
            if (has_next) stage_w(slot ^ 1, bk + 8);
            for (int idx = tid; idx < BN * 8; idx += 256) {
                const int ti = idx >> 3;
                const int b = idx & 7;
                const int tk = t_slice + ti;
                if (tk < n_tok) {
                    const WideGrQ81Block& xb = xn_q8[(size_t) tk * NB_D + (size_t) (bk + b)];
                    u.x.dx[idx] = __low2float(xb.ds);
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                    uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                    d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                    d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
                } else {
                    u.x.dx[idx] = 0.0f;
                    uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                    d4[0] = make_uint4(0u, 0u, 0u, 0u);
                    d4[1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (has_next) cp_async_wait1();
            else cp_async_wait0();
            __syncthreads();

            const uint8_t* sw_cur = ws.sw[slot];
            if (tok_base < n_tok_here) {
                const uint8_t* w0 = sw_cur + g * 272;
                const uint8_t* w1 = sw_cur + (g + 8) * 272;
#pragma unroll
                for (int bi = 0; bi < B_PER_W; ++bi) {
                    const int b = b_start + bi;
                    float dw0, dw1;
                    uint32_t a0, a1, a2, a3;
                    if ((b & 1) == 0) {
                        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * 34);
                        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * 34);
                        dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] & 0xffffu)));
                        dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] & 0xffffu)));
                        a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
                        a2 = __funnelshift_r(p0[4 + tig], p0[5 + tig], 16);
                        a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
                        a3 = __funnelshift_r(p1[4 + tig], p1[5 + tig], 16);
                    } else {
                        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * 34 - 2);
                        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * 34 - 2);
                        dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16)));
                        dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16)));
                        a0 = p0[1 + tig];
                        a2 = p0[5 + tig];
                        a1 = p1[1 + tig];
                        a3 = p1[5 + tig];
                    }
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0v = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + tig * 4);
                        const uint32_t b1v = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0v), "r"(b1v));
                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0 * my_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * my_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * my_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * my_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                    }
                }
            }
            __syncthreads();
            slot ^= 1;
        }

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = tok_base + nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            u.red[(kw * BN + t0) * 16 + g] = acc[nt][0];
            u.red[(kw * BN + t1) * 16 + g] = acc[nt][1];
            u.red[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
            u.red[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
        }
        __syncthreads();

        pdl_trigger();
        for (int idx = tid; idx < n_tok_here * 16; idx += 256) {
            const int ti = idx >> 4;
            const int lr = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + ti) * 16 + lr];
            down_part[((size_t) ks * (size_t) n_tok + (size_t) (t_slice + ti)) * DP_STRIDE + r_base + lr] = sum;
        }
    }
#else
    (void) q8_down_; (void) q8_inj_; (void) bf_inj_; (void) xn_base_; (void) xn_q8_; (void) down_part_; (void) n_tok;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

template <int KS>
__global__ void __launch_bounds__(256) gr_wide_silu_inj_q8_pdl_kernel(
    float* lo_base_, const float* down_part_, int n_tok, WideGrQ81Block* lo_q8_, float* inj_out_) {
    // Emit pdl_trigger() at entry (12..64 CTAs on 170 SMs): gr_wide_up_mix launches onto idle SMs
    // and prefetches static q8_up via cp.async.cg while silu_inj runs, then waits at pdl_wait()!
    pdl_trigger();
    pdl_wait();
    float* STRATA_PDL_RESTRICT lo_base = lo_base_;
    const float* STRATA_PDL_RESTRICT down_part = down_part_;
    WideGrQ81Block* STRATA_PDL_RESTRICT lo_q8 = lo_q8_;
    float* STRATA_PDL_RESTRICT inj_out = inj_out_;

    const int t = (int) blockIdx.x;
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    constexpr int NB_LR = LR / 32;
    constexpr int DP_STRIDE = LR + HC;
    float* lop = lo_base + (size_t) t * LR;
    for (int b = warp; b < NB_LR; b += 8) {
        const int idx = b * 32 + lane;
        float raw = 0.0f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
            raw += down_part[((size_t) ks * (size_t) n_tok + (size_t) t) * DP_STRIDE + idx];
        const float x = raw / (float) HC;
        const float v = x / (1.0f + __expf(-x));
        lop[idx] = v;
        float amax = fabsf(v), sum = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(v, d, amax);
        WideGrQ81Block& dst = lo_q8[(size_t) t * NB_LR + b];
        dst.qs[lane] = q;
        if (lane == 0) dst.ds = q8_1_ds(d, sum);
    }
    if (inj_out != nullptr && warp == 0 && lane < HC) {
        float tot = 0.0f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
            tot += down_part[((size_t) ks * (size_t) n_tok + (size_t) t) * DP_STRIDE + LR + lane];
        inj_out[(size_t) t * HC + lane] = tot;
    }
}

// Helper: evaluate 16 rows (w0, w1) x 8 tokens (t_off..t_off+7) across K=LR=256 (b=0..7) in exact sequential
// order (0-ULP bit-exact with dense_i8_tc_mmvq!) using aligned 32-bit SMEM loads + __funnelshift_r.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void gr_wide_up_tile_k256(
    const uint8_t* w0, const uint8_t* w1, const int8_t* sx_q, const float* sx_d,
    int t_off, int g, int tig, float (&acc)[4]) {
    acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
    const int tg = t_off + g;
    const int t0 = t_off + 2 * tig;
    const int t1 = t0 + 1;
#pragma unroll
    for (int bp = 0; bp < 4; ++bp) {
        // b_even = 2*bp: (b_even * 34) % 4 == 0
        {
            const int b = bp * 2;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * 34);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * 34);
            const float dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] & 0xffffu)));
            const float dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] & 0xffffu)));
            const uint32_t a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
            const uint32_t a2 = __funnelshift_r(p0[4 + tig], p0[5 + tig], 16);
            const uint32_t a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
            const uint32_t a3 = __funnelshift_r(p1[4 + tig], p1[5 + tig], 16);
            const uint32_t b0v = *reinterpret_cast<const uint32_t*>(sx_q + (tg * 8 + b) * 32 + tig * 4);
            const uint32_t b1v = *reinterpret_cast<const uint32_t*>(sx_q + (tg * 8 + b) * 32 + 16 + tig * 4);
            int32_t d[4] = {0, 0, 0, 0};
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0v), "r"(b1v));
            const float dx0 = sx_d[t0 * 8 + b];
            const float dx1 = sx_d[t1 * 8 + b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
        // b_odd = 2*bp + 1: (b_odd * 34 - 2) % 4 == 0, qs natively 4-byte aligned at p[1..8]
        {
            const int b = bp * 2 + 1;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * 34 - 2);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * 34 - 2);
            const float dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16)));
            const float dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16)));
            const uint32_t a0 = p0[1 + tig];
            const uint32_t a2 = p0[5 + tig];
            const uint32_t a1 = p1[1 + tig];
            const uint32_t a3 = p1[5 + tig];
            const uint32_t b0v = *reinterpret_cast<const uint32_t*>(sx_q + (tg * 8 + b) * 32 + tig * 4);
            const uint32_t b1v = *reinterpret_cast<const uint32_t*>(sx_q + (tg * 8 + b) * 32 + 16 + tig * 4);
            int32_t d[4] = {0, 0, 0, 0};
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0v), "r"(b1v));
            const float dx0 = sx_d[t0 * 8 + b];
            const float dx1 = sx_d[t1 * 8 + b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }
}
#endif

// Fused Q8_0 up + HC mix + direct warp Q8_1 (BN_T = 16, T = 9..32):
// - 8 warps = 2 streams (w_c=0..1) x 2 M-halves (w_h=0..1) x 2 T-tiles (w_t=0..1) -> 0-ULP bit-exact b=0..7 order!
// - SMEM = 22,016 B user (+1 KiB sys = 23,040 B <= 32 KiB carveout, 0 SMEM bucket cliffs, 4 CTAs/SM!).
__global__ void __launch_bounds__(256) gr_wide_up_mix_q8_pdl_16_kernel(
    const uint8_t* q8_up_, const WideGrQ81Block* lo_q8_, const float* xn_base_,
    float* mixed_base_, WideGrQ81Block* q8_mixed_base_, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (LR == 256 && HC == 4 && (N % 32) == 0) {
        constexpr int BN_T = 16;
        constexpr int NB_LR = 8;
        constexpr size_t RBYTES_UP = 8u * 34u;   // 272 B = 17 x 16 B

        const int tid = (int) threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int g = lane >> 2;
        const int tig = lane & 3;
        const int d0 = (int) blockIdx.x * 32;
        const int t_base = (int) blockIdx.y * BN_T;

        __shared__ union {
            alignas(16) uint8_t sw[64 * 272];    // 17,408 B: 2 streams x 32 cols x 272 B
            float s_u[4][BN_T][33];              // 8,448 B <= 17,408 B, bank-conflict-free!
        } u;
        __shared__ alignas(16) int8_t sx_q[BN_T * 256];
        __shared__ float sx_d[BN_T * 8];

        auto stage_pair = [&](int c_base) {
            constexpr int VECS = 64 * 17;        // 1,088 uint4s
            for (int idx = tid; idx < VECS; idx += 256) {
                const int row64 = idx / 17;
                const int seg = idx - row64 * 17;
                const int c = c_base + (row64 >> 5);
                const int col = row64 & 31;
                const uint8_t* src = q8_up_ + ((size_t) c * N + (size_t) (d0 + col)) * RBYTES_UP + (size_t) seg * 16u;
                cp_async16(u.sw + row64 * 272 + seg * 16, src);
            }
            cp_async_commit();
        };

        stage_pair(0);
        pdl_wait();
        const WideGrQ81Block* STRATA_PDL_RESTRICT lo_q8 = lo_q8_;
        const float* STRATA_PDL_RESTRICT xn_base = xn_base_;
        float* STRATA_PDL_RESTRICT mixed_base = mixed_base_;
        WideGrQ81Block* STRATA_PDL_RESTRICT q8_mixed_base = q8_mixed_base_;

        if (tid < BN_T * NB_LR) {
            const int ti = tid >> 3;
            const int b = tid & 7;
            const int tk = t_base + ti;
            if (tk < n_tok) {
                const WideGrQ81Block& xb = lo_q8[(size_t) tk * NB_LR + b];
                sx_d[tid] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint4* d4 = reinterpret_cast<uint4*>(sx_q + tid * 32);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                sx_d[tid] = 0.0f;
                uint4* d4 = reinterpret_cast<uint4*>(sx_q + tid * 32);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_wait0();
        __syncthreads();

        const int w_c = warp >> 2;
        const int w_h = (warp >> 1) & 1;
        const int w_t = warp & 1;
        const int t_off = w_t * 8;
        const uint8_t* w0 = u.sw + (w_c * 32 + w_h * 16 + g) * 272;
        const uint8_t* w1 = u.sw + (w_c * 32 + w_h * 16 + g + 8) * 272;

        float acc0[4], acc1[4];
        gr_wide_up_tile_k256(w0, w1, sx_q, sx_d, t_off, g, tig, acc0);
        __syncthreads();

        stage_pair(2);
        cp_async_wait0();
        __syncthreads();
        gr_wide_up_tile_k256(w0, w1, sx_q, sx_d, t_off, g, tig, acc1);
        __syncthreads();

        const int col0 = w_h * 16 + g;
        const int col1 = col0 + 8;
        const int t0 = t_off + 2 * tig;
        const int t1 = t0 + 1;
        u.s_u[w_c][t0][col0] = acc0[0];
        u.s_u[w_c][t1][col0] = acc0[1];
        u.s_u[w_c][t0][col1] = acc0[2];
        u.s_u[w_c][t1][col1] = acc0[3];
        u.s_u[2 + w_c][t0][col0] = acc1[0];
        u.s_u[2 + w_c][t1][col0] = acc1[1];
        u.s_u[2 + w_c][t0][col1] = acc1[2];
        u.s_u[2 + w_c][t1][col1] = acc1[3];
        __syncthreads();

        constexpr int NB_N = N / 32;
        for (int ti = warp; ti < BN_T; ti += 8) {
            const int tk = t_base + ti;
            if (tk >= n_tok) continue;
            const float* xnp = xn_base + (size_t) tk * D + d0 + lane;
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                s = fmaf(xnp[(size_t) c * N], sigmoidf_(u.s_u[c][ti][lane]), s);
            }
            const float m = s / 4.0f;
            mixed_base[(size_t) tk * N + d0 + lane] = m;
            if (q8_mixed_base != nullptr) {
                float amax = fabsf(m), sum = m;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t q = q8_1_quant(m, d, amax);
                WideGrQ81Block& dst = q8_mixed_base[(size_t) tk * NB_N + (int) blockIdx.x];
                dst.qs[lane] = q;
                if (lane == 0) dst.ds = q8_1_ds(d, sum);
            }
        }
        pdl_trigger();
    }
#else
    (void) q8_up_; (void) lo_q8_; (void) xn_base_; (void) mixed_base_; (void) q8_mixed_base_; (void) n_tok;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

// Double-buffered fused Q8_0 up + HC mix + direct warp Q8_1 (BN_T = 32, T = 33..64 -> 128 CTAs = 1 FULL WAVE!):
// - 8 warps = 2 M-halves (w_h=0..1) x 4 T-tiles (w_t=0..3, 8 tokens/warp) -> 0-ULP bit-exact b=0..7 order!
// - 2-slot double-buffered u.sw[2][32*272] = 17,408 B: prefetches stream 0 BEFORE pdl_wait(), overlaps stream c+1
//   cp.async.cg DMA behind stream c MMA compute -> ZERO mid-kernel DRAM stalls!
// - SMEM = 26,624 B user (+1 KiB sys = 27,648 B <= 32 KiB carveout, 0 SMEM bucket cliffs, 3 CTAs/SM!).
__global__ void __launch_bounds__(256) gr_wide_up_mix_q8_pdl_32_kernel(
    const uint8_t* q8_up_, const WideGrQ81Block* lo_q8_, const float* xn_base_,
    float* mixed_base_, WideGrQ81Block* q8_mixed_base_, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (LR == 256 && HC == 4 && (N % 32) == 0) {
        constexpr int BN_T = 32;
        constexpr int NB_LR = 8;
        constexpr size_t RBYTES_UP = 8u * 34u;   // 272 B = 17 x 16 B

        const int tid = (int) threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int g = lane >> 2;
        const int tig = lane & 3;
        const int d0 = (int) blockIdx.x * 32;
        const int t_base = (int) blockIdx.y * BN_T;

        __shared__ union {
            alignas(16) uint8_t sw[2][32 * 272]; // 17,408 B: 2 slots x 32 cols x 272 B (1 stream per slot)
            float s_u[4][BN_T][33];              // 16,896 B <= 17,408 B, bank-conflict-free!
        } u;
        __shared__ alignas(16) int8_t sx_q[BN_T * 256];
        __shared__ float sx_d[BN_T * 8];

        auto stage_stream = [&](int slot, int c) {
            constexpr int VECS = 32 * 17;        // 544 uint4s (2.125 per thread)
            for (int idx = tid; idx < VECS; idx += 256) {
                const int col = idx / 17;
                const int seg = idx - col * 17;
                const uint8_t* src = q8_up_ + ((size_t) c * N + (size_t) (d0 + col)) * RBYTES_UP + (size_t) seg * 16u;
                cp_async16(u.sw[slot] + col * 272 + seg * 16, src);
            }
            cp_async_commit();
        };

        // Pre-pdl_wait(): prefetch stream 0 static q8_up into slot 0!
        stage_stream(0, 0);
        pdl_wait();
        const WideGrQ81Block* STRATA_PDL_RESTRICT lo_q8 = lo_q8_;
        const float* STRATA_PDL_RESTRICT xn_base = xn_base_;
        float* STRATA_PDL_RESTRICT mixed_base = mixed_base_;
        WideGrQ81Block* STRATA_PDL_RESTRICT q8_mixed_base = q8_mixed_base_;

        // BN_T * NB_LR = 32 * 8 = 256 -> exactly 1 Q8_1 block per thread!
        {
            const int ti = tid >> 3;
            const int b = tid & 7;
            const int tk = t_base + ti;
            if (tk < n_tok) {
                const WideGrQ81Block& xb = lo_q8[(size_t) tk * NB_LR + b];
                sx_d[tid] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint4* d4 = reinterpret_cast<uint4*>(sx_q + tid * 32);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                sx_d[tid] = 0.0f;
                uint4* d4 = reinterpret_cast<uint4*>(sx_q + tid * 32);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // Kick off stream 1 into slot 1, then wait ONLY for stream 0 (slot 0)!
        stage_stream(1, 1);
        cp_async_wait1();
        __syncthreads();

        const int w_h = warp >> 2;
        const int w_t = warp & 3;
        const int t_off = w_t * 8;
        const int r0_off = (w_h * 16 + g) * 272;
        const int r1_off = (w_h * 16 + g + 8) * 272;

        float acc[4][4];
        // Stream 0 (slot 0), then kick off stream 2 into slot 0 while waiting for stream 1 (slot 1)
        gr_wide_up_tile_k256(u.sw[0] + r0_off, u.sw[0] + r1_off, sx_q, sx_d, t_off, g, tig, acc[0]);
        __syncthreads();
        stage_stream(0, 2);
        cp_async_wait1();
        __syncthreads();

        // Stream 1 (slot 1), then kick off stream 3 into slot 1 while waiting for stream 2 (slot 0)
        gr_wide_up_tile_k256(u.sw[1] + r0_off, u.sw[1] + r1_off, sx_q, sx_d, t_off, g, tig, acc[1]);
        __syncthreads();
        stage_stream(1, 3);
        cp_async_wait1();
        __syncthreads();

        // Stream 2 (slot 0), wait for stream 3 (slot 1)
        gr_wide_up_tile_k256(u.sw[0] + r0_off, u.sw[0] + r1_off, sx_q, sx_d, t_off, g, tig, acc[2]);
        cp_async_wait0();
        __syncthreads();

        // Stream 3 (slot 1), then switch union u.sw -> u.s_u
        gr_wide_up_tile_k256(u.sw[1] + r0_off, u.sw[1] + r1_off, sx_q, sx_d, t_off, g, tig, acc[3]);
        __syncthreads();

        const int col0 = w_h * 16 + g;
        const int col1 = col0 + 8;
        const int t0 = t_off + 2 * tig;
        const int t1 = t0 + 1;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            u.s_u[c][t0][col0] = acc[c][0];
            u.s_u[c][t1][col0] = acc[c][1];
            u.s_u[c][t0][col1] = acc[c][2];
            u.s_u[c][t1][col1] = acc[c][3];
        }
        __syncthreads();

        constexpr int NB_N = N / 32;
        for (int ti = warp; ti < BN_T; ti += 8) {
            const int tk = t_base + ti;
            if (tk >= n_tok) continue;
            const float* xnp = xn_base + (size_t) tk * D + d0 + lane;
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                s = fmaf(xnp[(size_t) c * N], sigmoidf_(u.s_u[c][ti][lane]), s);
            }
            const float m = s / 4.0f;
            mixed_base[(size_t) tk * N + d0 + lane] = m;
            if (q8_mixed_base != nullptr) {
                float amax = fabsf(m), sum = m;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t q = q8_1_quant(m, d, amax);
                WideGrQ81Block& dst = q8_mixed_base[(size_t) tk * NB_N + (int) blockIdx.x];
                dst.qs[lane] = q;
                if (lane == 0) dst.ds = q8_1_ds(d, sum);
            }
        }
        pdl_trigger();
    }
#else
    (void) q8_up_; (void) lo_q8_; (void) xn_base_; (void) mixed_base_; (void) q8_mixed_base_; (void) n_tok;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

static int hc_wide_fused_mode() {
    const char* v = std::getenv("STRATA_HC_WIDE_FUSED");
    const int env = (v == nullptr || v[0] == '\0') ? -1 : std::atoi(v);
    if (env == 0) return 0;
    static const bool bin_ok = [] {
        cudaFuncAttributes fa{};
        const bool ok = cudaFuncGetAttributes(&fa, gr_wide_up_mix_q8_pdl_16_kernel) == cudaSuccess &&
                        fa.binaryVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        return ok;
    }();
    if (!bin_ok) return 0;
    if (env > 0) return env;
    static int dev_ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    if (dev_ok[dev] == 0) {
        int ma = 0, mi = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                        strata::is_sm120(ma, mi) && !strata::qwen_defaults_026() && strata::nv8211_device(dev);
        if (!ok) (void) cudaGetLastError();
        dev_ok[dev] = ok ? 1 : -1;
    }
    return dev_ok[dev] > 0 ? 1 : 0;
}
#endif  // STRATA_VERIFY_MAX_T >= 16

#endif  // !defined(__HIPCC__)

static bool fused_gr_q8_wide(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                             unsigned long long* stamp_buf, int stamp_i0, bool* out_q8) {
#if defined(__HIPCC__)
    (void) a; (void) n_tok; (void) xn_scratch; (void) stream; (void) stamp_buf; (void) stamp_i0; (void) out_q8;
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_HC_WIDE");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 1;
    }();
    if (env == 0 || n_tok <= kFusedGrMaxT || n_tok > 64) return false;
    if (a[0].q8_down == nullptr || a[0].q8_up == nullptr || a[0].lo == nullptr ||
        (D % 32) != 0 || (LR % 32) != 0 || (N % 256) != 0 || !dense_i8_tc_supported() || !dense_i8_tc_type_ok(8)) return false;
    const bool apply = a[0].apply;
    const bool has_inj = (a[0].q8_inject != nullptr || a[0].w_inject != nullptr) && a[0].inject_out != nullptr;
    const bool want_q8 = a[0].q8_mixed != nullptr;
    constexpr size_t kQ8RowBytes = (size_t) (N / 32) * 36u;
    for (int t = 0; t < n_tok; ++t) {
        if (a[t].apply != apply || a[t].q8_down != a[0].q8_down || a[t].q8_up != a[0].q8_up ||
            a[t].w_norm != a[0].w_norm || a[t].eps != a[0].eps) return false;
        if (a[t].R != a[0].R + (size_t) t * D || a[t].mixed != a[0].mixed + (size_t) t * N ||
            a[t].lo != a[0].lo + (size_t) t * LR || a[t].rs != a[0].rs + (size_t) t * HC) return false;
        if (apply && (a[t].R_out != a[0].R_out + (size_t) t * D ||
                      a[t].bo_prev != a[0].bo_prev + (size_t) t * N ||
                      a[t].inj_prev != a[0].inj_prev + (size_t) t * HC)) return false;
        if (has_inj && a[t].inject_out != a[0].inject_out + (size_t) t * HC) return false;
        if (want_q8 && a[t].q8_mixed != a[0].q8_mixed + (size_t) t * kQ8RowBytes) return false;
        if (!want_q8 && a[t].q8_mixed != nullptr) return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (g_wide_gr_scr[dev].xn_q8 == nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone)
            wide_gr_ensure_scratch(dev);
    }
    WideGrScratch& scr = g_wide_gr_scr[dev];
    if (scr.xn_q8 == nullptr || scr.lo_q8 == nullptr || scr.u_buf == nullptr) return false;
    if (cudaPeekAtLastError() != cudaSuccess) return false;

    static const int down_ks_env = [] {
        const char* v = std::getenv("STRATA_HC_WIDE_DOWN_KS");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 1;
    }();
    static const bool down_ks_sm80_bin = [] {
        cudaFuncAttributes fa{};
        const bool ok = cudaFuncGetAttributes(&fa, gr_wide_down_q8_ksplit_kernel<8, 1, 2>) == cudaSuccess && fa.binaryVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        return ok;
    }();
    int dev_cc_maj = 0;
    const bool use_down_ks = down_ks_env != 0 && down_ks_sm80_bin && scr.down_part != nullptr &&
                             (((uintptr_t) a[0].q8_down & 15u) == 0) &&
                             ((D / 32) % (kWideDownKS * 8) == 0) &&
                             cudaDeviceGetAttribute(&dev_cc_maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                             strata::cc_major_of(dev_cc_maj) >= 8;

    auto* xn_q8 = reinterpret_cast<WideGrQ81Block*>(scr.xn_q8);
    auto* lo_q8 = reinterpret_cast<WideGrQ81Block*>(scr.lo_q8);
#if STRATA_VERIFY_MAX_T >= 16
    if constexpr (LR == 256 && HC == 4 && (N % 32) == 0) {
        const bool inj_align_ok = !has_inj ||
            (a[0].q8_inject != nullptr ? (((uintptr_t) a[0].q8_inject & 15u) == 0)
                                       : (((uintptr_t) a[0].w_inject & 15u) == 0));
        const bool up_align_ok = (((uintptr_t) a[0].q8_up & 15u) == 0);
        const int fused_mode = (use_down_ks && inj_align_ok && up_align_ok) ? hc_wide_fused_mode() : 0;
        if (fused_mode > 0) {
            gr_wide_norm_q8_smem_kernel<<<dim3(HC, (unsigned) n_tok), 256, 0, st>>>(
                a[0].R, a[0].R_out, a[0].bo_prev, a[0].inj_prev, apply, a[0].w_norm, a[0].eps,
                a[0].rs, xn_scratch, xn_q8);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
            const uint8_t* q8_inj_p = has_inj ? a[0].q8_inject : nullptr;
            const uint16_t* bf_inj_p = has_inj ? a[0].w_inject : nullptr;
            // KS=8 across all T=9..64 (0-ULP bit-exact lo vs gr_wide_down_q8_ksplit_kernel!) with multi-CTA
            // folded inject split (ceil(n_tok/16) CTAs/ks -> 160 CTAs = 1 wave at T=64, max 2 tokens/warp!).
            const int inj_ctas = has_inj ? ((n_tok + 15) / 16) : 0;
            const dim3 gd((unsigned) (LR / 16 + inj_ctas), (unsigned) kWideDownKS, 1u);
            if (n_tok <= 16)
                launch_pdl(gr_wide_down_inj_q8_pdl_kernel<8, 1, 2, 8>, gd, dim3(256), 0, st,
                           a[0].q8_down, q8_inj_p, bf_inj_p, xn_scratch, xn_q8, scr.down_part, n_tok);
            else if (n_tok <= 24)
                launch_pdl(gr_wide_down_inj_q8_pdl_kernel<8, 1, 3, 8>, gd, dim3(256), 0, st,
                           a[0].q8_down, q8_inj_p, bf_inj_p, xn_scratch, xn_q8, scr.down_part, n_tok);
            else if (n_tok <= 32)
                launch_pdl(gr_wide_down_inj_q8_pdl_kernel<8, 1, 4, 8>, gd, dim3(256), 0, st,
                           a[0].q8_down, q8_inj_p, bf_inj_p, xn_scratch, xn_q8, scr.down_part, n_tok);
            else
                launch_pdl(gr_wide_down_inj_q8_pdl_kernel<4, 2, 4, 8>, gd, dim3(256), 0, st,
                           a[0].q8_down, q8_inj_p, bf_inj_p, xn_scratch, xn_q8, scr.down_part, n_tok);
            launch_pdl(gr_wide_silu_inj_q8_pdl_kernel<8>, dim3((unsigned) n_tok), dim3(256), 0, st,
                       a[0].lo, scr.down_part, n_tok, lo_q8, has_inj ? a[0].inject_out : nullptr);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
            auto* q8_dst = want_q8 ? reinterpret_cast<WideGrQ81Block*>(a[0].q8_mixed) : nullptr;
            // T<=16 & T>32: double-buffered up_mix_32 (beat up_mix_16 at T=12/16 by -0.09/-0.02 ms in #376);
            // T=17..32: up_mix_16 (128 CTAs = 1 wave) unless fused_mode==2 forces up_mix_32.
            if (n_tok > 16 && n_tok <= 32 && fused_mode != 2) {
                const dim3 gu((unsigned) (N / 32), (unsigned) ((n_tok + 15) / 16));
                launch_pdl(gr_wide_up_mix_q8_pdl_16_kernel, gu, dim3(256), 0, st,
                           a[0].q8_up, lo_q8, xn_scratch, a[0].mixed, q8_dst, n_tok);
            } else {
                const dim3 gu((unsigned) (N / 32), (unsigned) ((n_tok + 31) / 32));
                launch_pdl(gr_wide_up_mix_q8_pdl_32_kernel, gu, dim3(256), 0, st,
                           a[0].q8_up, lo_q8, xn_scratch, a[0].mixed, q8_dst, n_tok);
            }
            if (out_q8) *out_q8 = want_q8;
            return true;
        }
    }
#endif
    gr_wide_norm_q8_kernel<<<dim3(HC, (unsigned) n_tok), 256, 0, st>>>(
        a[0].R, a[0].R_out, a[0].bo_prev, a[0].inj_prev, apply, a[0].w_norm, a[0].eps,
        a[0].rs, xn_scratch, xn_q8);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
    if (use_down_ks) {
        const dim3 gd((unsigned) ((LR + 15) / 16), (unsigned) kWideDownKS);
        if (n_tok <= 16) gr_wide_down_q8_ksplit_kernel<8, 1, 2><<<gd, 256, 0, st>>>(a[0].q8_down, xn_q8, scr.down_part, n_tok);
        else if (n_tok <= 24) gr_wide_down_q8_ksplit_kernel<8, 1, 3><<<gd, 256, 0, st>>>(a[0].q8_down, xn_q8, scr.down_part, n_tok);
        else if (n_tok <= 32) gr_wide_down_q8_ksplit_kernel<8, 1, 4><<<gd, 256, 0, st>>>(a[0].q8_down, xn_q8, scr.down_part, n_tok);
        else gr_wide_down_q8_ksplit_kernel<4, 2, 4><<<gd, 256, 0, st>>>(a[0].q8_down, xn_q8, scr.down_part, n_tok);
    } else {
        if (!dense_i8_tc_mmvq(8, a[0].q8_down, scr.xn_q8, a[0].lo, D, LR, n_tok, stream))
            throw std::runtime_error("fused_gr_q8_wide: dense_i8_tc_mmvq(q8_down) failed after residual update");
    }
    if (has_inj) {
        gr_wide_inject_kernel<<<dim3(HC, (unsigned) n_tok), 256, 0, st>>>(
            xn_scratch, a[0].q8_inject, a[0].w_inject, a[0].inject_out, n_tok);
    }
    gr_wide_silu_q8_kernel<<<(unsigned) n_tok, 256, 0, st>>>(a[0].lo, use_down_ks ? scr.down_part : nullptr, n_tok, lo_q8);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
    if (!dense_i8_tc_mmvq(8, a[0].q8_up, scr.lo_q8, scr.u_buf, LR, D, n_tok, stream))
        throw std::runtime_error("fused_gr_q8_wide: dense_i8_tc_mmvq(q8_up) failed after residual update");
    gr_wide_mix_q8_kernel<<<dim3(N / 256, (unsigned) n_tok), 256, 0, st>>>(
        xn_scratch, scr.u_buf, a[0].mixed, want_q8 ? reinterpret_cast<WideGrQ81Block*>(a[0].q8_mixed) : nullptr);
    if (out_q8) *out_q8 = want_q8;
    return true;
#endif
}
}  // namespace

bool fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf,
                         int stamp_i0) {
    if (n_tok <= kFusedGrMaxT) return fused_gr_read_multi_slice(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    if (n_tok > kFusedGrWideT || a == nullptr || xn_scratch == nullptr) {
        std::fprintf(stderr, "fused_gr_read_multi: invalid arguments (%d tokens)\n", n_tok);
        std::exit(1);
    }
    bool q8 = false;
    if (fused_gr_q8_wide(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, &q8)) return q8;
    for (int c0 = 0; c0 < n_tok; c0 += kFusedGrMaxT) {
        const int ct = n_tok - c0 < kFusedGrMaxT ? n_tok - c0 : kFusedGrMaxT;
        FusedGrArgs s[kFusedGrMaxT];
        for (int k = 0; k < ct; ++k) s[k] = a[c0 + k];
        s[0].q8_cnt = a[0].q8_cnt;
        q8 = fused_gr_read_multi_slice(s, ct, xn_scratch + (size_t) c0 * D, stream, c0 == 0 ? stamp_buf : nullptr, stamp_i0);
    }
    return q8;
}

// STRATA_HC_Q8 on a bf16 pack: one warp a Q8_0 block, ggml's reference rounding (d = amax / 127 as fp16, q = round(x * (1 / d)))
__global__ void __launch_bounds__(256) gr_quantize_q8_0_kernel(const uint16_t* __restrict__ w, uint8_t* __restrict__ out, int64_t nb) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const float v = __uint_as_float((uint32_t) w[b * 32 + lane] << 16);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    uint8_t* o = out + b * 34;
    if (lane == 0) {
        // Avoid nvcc/ptxas lowering __half_as_ushort(__float2half_rn(d)) + u8 byte store to F2I.U8.F16.TRUNC (see f16_bits.hpp).
        const uint16_t h = strata::kernels::f16_from_f32(d);
        o[0] = (uint8_t) (h & 255u);
        o[1] = (uint8_t) (h >> 8);
    }
    o[2 + lane] = (uint8_t) (int8_t) lrintf(roundf(v * id));
}

__global__ void __launch_bounds__(256) gr_dequant_q8_0_kernel(const uint8_t* __restrict__ q8, uint16_t* __restrict__ out, int64_t nb) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* p = q8 + b * 34;
    const float d = __half2float(__ushort_as_half((unsigned short) (p[0] | (p[1] << 8))));
    out[b * 32 + lane] = bf16_from_f32(d * (float) (int8_t) p[2 + lane]);
}

void fused_gr_dequant_q8_0(const uint8_t* q8, uint16_t* bf16, int64_t n_blocks, void* stream) {
    gr_dequant_q8_0_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(q8, bf16, n_blocks);
}

void fused_gr_quantize_q8_0(const uint16_t* bf16, uint8_t* out, int64_t n_blocks, void* stream) {
    gr_quantize_q8_0_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(bf16, out, n_blocks);
}

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return n_embd == N && hc == HC && hc_lr == LR;
}

void fused_gr_read(const FusedGrArgs& a, void* stream) {
    if (!a.R || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs || !a.mixed ||
        (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev || !a.R_out)) ||
        (a.apply && a.inj_prev == a.inject_out)) {
        std::fprintf(stderr, "fused_gr_read: invalid arguments\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    constexpr size_t down_smem = kDownDynXn ? (size_t) D * 4 : 0;
    if (kDownDynXn) {
        static bool done[64] = {};   // the attribute belongs to each device, not the process (a layer split runs this on several cards)
        set_attr_once_per_device(done, [] {
            cudaFuncSetAttribute(gr_down_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) down_smem);
            cudaFuncSetAttribute(gr_down_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) down_smem);
        });
    }
    if (a.s_down != nullptr) {   // STRATA_HC_REQ8
        gr_down_kernel<true><<<DOWN_BLOCKS + 1, THREADS, down_smem, st>>>(a);
        gr_up_kernel<true><<<UP_BLOCKS, THREADS, 0, st>>>(a);
    } else {
        gr_down_kernel<<<DOWN_BLOCKS + 1, THREADS, down_smem, st>>>(a);
        gr_up_kernel<<<UP_BLOCKS, THREADS, 0, st>>>(a);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_read: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}


namespace {

#if defined(__HIPCC__)
void fused_gr_exact_selftest_impl(
    int dev, cudaStream_t st,
    const uint16_t* d_down, const uint16_t* d_up, const uint16_t* d_inj,
    const float* d_norm, const float* d_R, const float* d_bo, const float* d_ip,
    float* ref_R_out, float* ref_xn, float* ref_lo, float* ref_rs, float* ref_inj, float* ref_mixed,
    float* tst_R_out, float* tst_xn, float* tst_lo, float* tst_rs, float* tst_inj, float* tst_mixed,
    bool ok_io) {
    if (dev < 0 || dev >= 64) return;
    const bool chk_ev2 = exact_v2_wanted_dev(dev);
    const int ep_mode = exact_persist_mode_dev(dev);
    const bool chk_ep = exact_persist_wanted_dev(dev);
    const std::string ep_flag = exact_persist_flag_str(dev);
    if (!chk_ev2 && !chk_ep) return;

    constexpr int TM = kFusedGrMaxT;
    const size_t q8_tok_bytes = (size_t) GrContig::q8_stride;
    const size_t q8_all_bytes = (size_t) TM * q8_tok_bytes;
    const size_t q8_cnt_bytes = (size_t) (N / 32) * sizeof(unsigned int);
    uint8_t* q8_buf = nullptr;
    if (!ok_io || cudaMalloc((void**) &q8_buf, 2 * q8_all_bytes + q8_cnt_bytes + 256) != cudaSuccess) {
        (void) cudaGetLastError();
        if (chk_ev2) {
            g_exact_v2_ok[dev].store(-1, std::memory_order_relaxed);
            std::fprintf(stderr, "strata hc: CUDA%d: STRATA_GR_EXACT_V2=1 is off here: selftest workspace alloc failed\n", dev);
        }
        if (chk_ep) {
            g_exact_persist_ok[dev].store(-1, std::memory_order_relaxed);
            std::fprintf(stderr, "strata hc: CUDA%d: %s is off here (fallback): selftest workspace alloc failed\n",
                         dev, ep_flag.c_str());
        }
        return;
    }
    uint8_t* ref_q8 = q8_buf;
    uint8_t* tst_q8 = q8_buf + q8_all_bytes;
    unsigned int* d_q8_cnt = reinterpret_cast<unsigned int*>(q8_buf + 2 * q8_all_bytes);

    bool ev2_pass = chk_ev2;
    bool ep_pass = chk_ep;
    std::string ev2_why;
    std::string ep_why;
    if (ep_pass && !exact_persist_prepare(dev, ep_why)) {
        ep_pass = false;
    }
    if (ep_pass && ep_mode != kExactModeW64V4Three) {
        unsigned int* bar = g_exact_persist_bar[dev].load(std::memory_order_acquire);
        unsigned int* h_ab = g_exact_persist_habort[dev].load(std::memory_order_acquire);
        if (bar == nullptr || cudaMemsetAsync(bar, 0, 64 * sizeof(unsigned int), st) != cudaSuccess) {
            (void) cudaGetLastError();
            ep_why = "barrier buffer reset failed";
            ep_pass = false;
        }
        if (h_ab != nullptr) {
            *static_cast<volatile unsigned int*>(h_ab) = 0u;
        }
    }

    const size_t set_span = (size_t) ((uint8_t*) (ref_mixed + (size_t) TM * N) - (uint8_t*) ref_R_out);
    std::vector<float> h1, h2;
    std::vector<uint8_t> b1, b2;

    auto same_f32 = [&](const float* d1, const float* d2, size_t n, const char* what,
                        int T, int apply, int use_inj, int use_q8, const char* tag, std::string& w) -> bool {
        h1.resize(n);
        h2.resize(n);
        if (cudaStreamSynchronize(st) != cudaSuccess ||
            cudaMemcpy(h1.data(), d1, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h2.data(), d2, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            w = std::string(what) + " D2H failed";
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            uint32_t u1, u2;
            std::memcpy(&u1, &h1[i], 4);
            std::memcpy(&u2, &h2[i], 4);
            if (u1 != u2) {
                char buf[224];
                std::snprintf(buf, sizeof buf,
                              "%s differs at T=%d apply=%d inject=%d q8=%d%s idx=%zu (%08x vs ref %08x)",
                              what, T, apply, use_inj, use_q8, tag, i, u2, u1);
                w = buf;
                return false;
            }
        }
        return true;
    };

    auto same_q8 = [&](const uint8_t* d1, const uint8_t* d2, size_t nbytes,
                       int T, int apply, int use_inj, const char* tag, std::string& w) -> bool {
        b1.resize(nbytes);
        b2.resize(nbytes);
        if (cudaStreamSynchronize(st) != cudaSuccess ||
            cudaMemcpy(b1.data(), d1, nbytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(b2.data(), d2, nbytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            w = "q8_mixed D2H failed";
            return false;
        }
        for (size_t i = 0; i < nbytes; ++i) {
            if (b1[i] != b2[i]) {
                char buf[224];
                std::snprintf(buf, sizeof buf,
                              "q8_mixed differs at T=%d apply=%d inject=%d%s byte=%zu (%02x vs ref %02x)",
                              T, apply, use_inj, tag, i, (unsigned) b2[i], (unsigned) b1[i]);
                w = buf;
                return false;
            }
        }
        return true;
    };

    auto check_outputs = [&](int T, int apply, int use_inj, int use_q8, const char* tag, std::string& w) -> bool {
        if (!same_f32(ref_lo, tst_lo, (size_t) T * LR, "lo", T, apply, use_inj, use_q8, tag, w) ||
            !same_f32(ref_rs, tst_rs, (size_t) T * HC, "rs", T, apply, use_inj, use_q8, tag, w) ||
            (use_inj && !same_f32(ref_inj, tst_inj, (size_t) T * HC, "inject_out", T, apply, use_inj, use_q8, tag, w)) ||
            !same_f32(ref_mixed, tst_mixed, (size_t) T * N, "mixed", T, apply, use_inj, use_q8, tag, w) ||
            !same_f32(ref_R_out, tst_R_out, (size_t) T * D, "R_out", T, apply, use_inj, use_q8, tag, w)) {
            return false;
        }
        if (use_q8 && !same_q8(ref_q8, tst_q8, (size_t) T * q8_tok_bytes, T, apply, use_inj, tag, w)) {
            return false;
        }
        return true;
    };

    auto build_multi = [&](GrMulti& m, int T, int apply, int use_inj, int use_q8, bool for_ref) {
        float* p_R_out = for_ref ? ref_R_out : tst_R_out;
        float* p_lo = for_ref ? ref_lo : tst_lo;
        float* p_rs = for_ref ? ref_rs : tst_rs;
        float* p_inj = for_ref ? ref_inj : tst_inj;
        float* p_mixed = for_ref ? ref_mixed : tst_mixed;
        uint8_t* p_q8 = for_ref ? ref_q8 : tst_q8;
        m.xn = for_ref ? ref_xn : tst_xn;
        m.T = T;
        const bool need_cnt = for_ref && (use_q8 != 0) && !qfuse_hc_local();
        for (int k = 0; k < T; ++k) {
            FusedGrArgs& x = m.a[k];
            x = FusedGrArgs{};
            x.R = d_R + (size_t) k * D;
            x.R_out = p_R_out + (size_t) k * D;
            x.apply = (apply != 0);
            x.bo_prev = (apply != 0) ? (d_bo + (size_t) k * N) : nullptr;
            x.inj_prev = (apply != 0) ? (d_ip + (size_t) k * HC) : nullptr;
            x.w_norm = d_norm;
            x.w_down = d_down;
            x.w_up = d_up;
            x.w_inject = (use_inj != 0) ? d_inj : nullptr;
            x.eps = 1e-6f;
            x.lo = p_lo + (size_t) k * LR;
            x.rs = p_rs + (size_t) k * HC;
            x.inject_out = (use_inj != 0) ? (p_inj + (size_t) k * HC) : nullptr;
            x.mixed = p_mixed + (size_t) k * N;
            x.q8_mixed = (use_q8 != 0) ? (p_q8 + (size_t) k * q8_tok_bytes) : nullptr;
            x.q8_cnt = need_cnt ? d_q8_cnt : nullptr;
        }
    };

    const bool use_cnt_ref = !qfuse_hc_local();
    for (int apply = 0; apply < 2 && (ev2_pass || ep_pass); ++apply) {
        for (int use_inj = 0; use_inj < 2 && (ev2_pass || ep_pass); ++use_inj) {
            for (int use_q8 = 0; use_q8 < 2 && (ev2_pass || ep_pass); ++use_q8) {
                for (int T = 1; T <= TM && (ev2_pass || ep_pass); ++T) {
                    if (cudaMemsetAsync(ref_R_out, 0xFF, set_span, st) != cudaSuccess ||
                        (use_q8 && cudaMemsetAsync(ref_q8, 0xFF, q8_all_bytes, st) != cudaSuccess) ||
                        (use_q8 && use_cnt_ref && cudaMemsetAsync(d_q8_cnt, 0, q8_cnt_bytes, st) != cudaSuccess)) {
                        (void) cudaGetLastError();
                        ev2_why = ep_why = "ref memset failed";
                        ev2_pass = ep_pass = false;
                        break;
                    }
                    GrMulti m_ref{};
                    build_multi(m_ref, T, apply, use_inj, use_q8, true);
                    launch_multi(m_ref, kHcPlain, st, nullptr, 0, false, false);
                    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
                        (void) cudaGetLastError();
                        ev2_why = ep_why = "kHcPlain reference launch failed";
                        ev2_pass = ep_pass = false;
                        break;
                    }

                    if (ev2_pass) {
                        GrMulti m_tst{};
                        build_multi(m_tst, T, apply, use_inj, use_q8, false);
                        GrContig c{};
                        if (!try_make_contig(m_tst, c)) {
                            ev2_why = "try_make_contig returned false";
                            ev2_pass = false;
                        } else if (cudaMemsetAsync(tst_R_out, 0xFF, set_span, st) != cudaSuccess ||
                                   (use_q8 && cudaMemsetAsync(tst_q8, 0xFF, q8_all_bytes, st) != cudaSuccess)) {
                            (void) cudaGetLastError();
                            ev2_why = "v2 memset failed";
                            ev2_pass = false;
                        } else {
                            launch_exact_v2_impl(c, T, dev, st, nullptr, 0);
                            if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
                                (void) cudaGetLastError();
                                ev2_why = "v2 kernel launch/sync failed at T=" + std::to_string(T);
                                ev2_pass = false;
                            } else if (!check_outputs(T, apply, use_inj, use_q8, "", ev2_why)) {
                                ev2_pass = false;
                            }
                        }
                    }

                    if (ep_pass) {
                        GrMulti m_tst{};
                        build_multi(m_tst, T, apply, use_inj, use_q8, false);
                        GrContig c{};
                        if (!try_make_contig(m_tst, c)) {
                            ep_why = "try_make_contig returned false";
                            ep_pass = false;
                        } else if (cudaMemsetAsync(tst_R_out, 0xFF, set_span, st) != cudaSuccess ||
                                   (use_q8 && cudaMemsetAsync(tst_q8, 0xFF, q8_all_bytes, st) != cudaSuccess)) {
                            (void) cudaGetLastError();
                            ep_why = "persist memset failed";
                            ep_pass = false;
                        } else {
                            launch_exact_persist(c, T, dev, st, nullptr, 0);
                            const bool has_bar = (ep_mode != kExactModeW64V4Three);
                            unsigned int ab = 0;
                            unsigned int* bar = has_bar ? g_exact_persist_bar[dev].load(std::memory_order_acquire) : nullptr;
                            if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess ||
                                (has_bar && (bar == nullptr ||
                                 cudaMemcpy(&ab, bar + 48, sizeof(unsigned int), cudaMemcpyDeviceToHost) != cudaSuccess))) {
                                (void) cudaGetLastError();
                                ep_why = "persist kernel launch/sync failed at T=" + std::to_string(T);
                                ep_pass = false;
                            } else if (has_bar && ab != 0u) {
                                ep_why = "grid barrier timeout abort at T=" + std::to_string(T);
                                ep_pass = false;
                            } else if (!check_outputs(T, apply, use_inj, use_q8, "", ep_why)) {
                                ep_pass = false;
                            } else if (((T == 1 || T == 4 || T == 8) && (apply == 1 || use_q8 == 0)) ||
                                       (apply == 1 && use_inj == 1 && use_q8 == 1)) {
                                // Verify captured graph + 2 consecutive replays (checks self-resetting grid barriers and all T=1..8).
                                cudaGraph_t g = nullptr;
                                cudaGraphExec_t ge = nullptr;
                                bool gok = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
                                if (gok) {
                                    launch_exact_persist(c, T, dev, st, nullptr, 0);
                                    gok = cudaStreamEndCapture(st, &g) == cudaSuccess;
                                }
                                if (gok) gok = cudaGraphInstantiate(&ge, g, 0) == cudaSuccess;
                                for (int rep = 0; rep < 2 && gok; ++rep) {
                                    gok = cudaMemsetAsync(tst_R_out, 0xFF, set_span, st) == cudaSuccess &&
                                          (!use_q8 || cudaMemsetAsync(tst_q8, 0xFF, q8_all_bytes, st) == cudaSuccess) &&
                                          cudaGraphLaunch(ge, st) == cudaSuccess &&
                                          cudaStreamSynchronize(st) == cudaSuccess;
                                }
                                if (ge != nullptr) cudaGraphExecDestroy(ge);
                                if (g != nullptr) cudaGraphDestroy(g);
                                unsigned int ab_g = 0;
                                if (gok && has_bar &&
                                    (bar == nullptr ||
                                     cudaMemcpy(&ab_g, bar + 48, sizeof(unsigned int), cudaMemcpyDeviceToHost) != cudaSuccess)) {
                                    gok = false;
                                }
                                if (!gok) {
                                    (void) cudaGetLastError();
                                    ep_why = "graph replay failed at T=" + std::to_string(T);
                                    ep_pass = false;
                                } else if (has_bar && ab_g != 0u) {
                                    ep_why = "grid barrier timeout abort in graph replay at T=" + std::to_string(T);
                                    ep_pass = false;
                                } else if (!check_outputs(T, apply, use_inj, use_q8, " [graph replay x2]", ep_why)) {
                                    ep_pass = false;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    cudaFree(q8_buf);
    (void) cudaGetLastError();

    if (chk_ev2) {
        g_exact_v2_ok[dev].store(ev2_pass ? 1 : -1, std::memory_order_relaxed);
        if (ev2_pass) {
            std::fprintf(stderr, "strata hc: CUDA%d: STRATA_GR_EXACT_V2=1: bit-exact 0-diff vs plain "
                                 "(T=1..%d, apply/inject/q8_1 64/64 PASS, down_grid=%d)\n",
                         dev, TM, exact_v2_down_grid(dev));
        } else {
            std::fprintf(stderr, "strata hc: CUDA%d: STRATA_GR_EXACT_V2=1 is off here (fallback): %s\n",
                         dev, ev2_why.c_str());
        }
    }
    if (chk_ep) {
        if (!ep_pass && ep_mode != kExactModeW64V4Three) {
            unsigned int* bar = g_exact_persist_bar[dev].load(std::memory_order_acquire);
            unsigned int* h_ab = g_exact_persist_habort[dev].load(std::memory_order_acquire);
            if (bar != nullptr) {
                (void) cudaMemset(bar, 0, 64 * sizeof(unsigned int));
                (void) cudaDeviceSynchronize();
            }
            if (h_ab != nullptr) *static_cast<volatile unsigned int*>(h_ab) = 0u;
            (void) cudaGetLastError();
        }
        g_exact_persist_ok[dev].store(ep_pass ? 1 : -1, std::memory_order_relaxed);
        if (ep_pass) {
            if (ep_mode == kExactModeW64V4Three) {
                std::fprintf(stderr, "strata hc: CUDA%d: %s: bit-exact 0-diff vs plain "
                                     "(3-kernel v4, occ=%d, T=1..%d, 64/64 + graph replay PASS)\n",
                             dev, ep_flag.c_str(),
                             g_exact_persist_occ[dev].load(std::memory_order_relaxed), TM);
            } else if (ep_mode == kExactModeW64V4Persist || ep_mode == kExactModeW32V5Persist ||
                       ep_mode == kExactModeV2 || ep_mode == kExactModeV3) {
                std::fprintf(stderr, "strata hc: CUDA%d: %s: bit-exact 0-diff vs plain "
                                     "(NB=%d blocks, occ=%d, co_res=%d, T=1..%d, 64/64 + graph replay PASS)\n",
                             dev, ep_flag.c_str(),
                             g_exact_persist_nb[dev].load(std::memory_order_relaxed),
                             g_exact_persist_occ[dev].load(std::memory_order_relaxed),
                             g_exact_persist_cores[dev].load(std::memory_order_relaxed), TM);
            } else {
                std::fprintf(stderr, "strata hc: CUDA%d: %s: bit-exact 0-diff vs plain "
                                     "(NB=%d blocks, T=1..%d, apply/inject/q8_1 64/64 + graph replay PASS)\n",
                             dev, ep_flag.c_str(),
                             g_exact_persist_nb[dev].load(std::memory_order_relaxed), TM);
            }
        } else {
            std::fprintf(stderr, "strata hc: CUDA%d: %s is off here (fallback): %s\n",
                         dev, ep_flag.c_str(), ep_why.c_str());
        }
    }
}
#endif

/// The plain read, split, staged and (for one token) the single-token read on random bf16 weights and random inputs,
/// 1..8 tokens, with and without the pending write; every output of split and staged compared with the plain read's
/// bit for bit (and the plain read's with the single-token read's).  `why[v]` gets the first difference of variant
/// v; false if the check itself could not run.  With `v70` (CUDA, STRATA_GR_V70=1 on a Volta card) the token-split
/// read also runs under each of the three variants and is compared bit for bit with that variant's default read at
/// every token count: *v70 = 2 when all agree, 1 when one differs or the check failed (`v70_why`), 0 when not run.
bool fused_gr_selftest(bool ok_variant[4], std::string why[4], int* v70 = nullptr, std::string* v70_why = nullptr) {
    constexpr int TM = kFusedGrMaxT;
    constexpr int NV = 7;   // sets: 0 = plain, 1 = split, 2 = staged, 3 = single-token, 4..6 = STRATA_GR_V70 under 0..2
#if !defined(__HIPCC__)
    const bool chk70 = v70 != nullptr && gr_v70_wanted();
#else
    const bool chk70 = false;
#endif
    const int nv = chk70 ? NV : 4;                    // the V70 sets only when that read is checked
    if (v70 != nullptr) *v70 = 0;
    std::mt19937 rng(20260930u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h_down((size_t) LR * D), h_up((size_t) D * LR), h_inj((size_t) HC * D);
    std::vector<float> h_norm(D), h_R((size_t) TM * D), h_bo((size_t) TM * N), h_ip((size_t) TM * HC);
    for (auto& w : h_down) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_up) w = bf16_from_f32(0.05f * nd(rng));
    for (auto& w : h_inj) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_norm) w = 1.0f + 0.1f * nd(rng);
    for (auto& x : h_R) x = nd(rng);
    for (auto& x : h_bo) x = 0.5f * nd(rng);
    for (auto& x : h_ip) x = 2.0f * nd(rng);
    for (int v = 0; v < 4; ++v) { ok_variant[v] = v == 1; why[v].clear(); }

    const size_t n_set = (size_t) TM * (D + D + LR + HC + HC + N);   // R_out, xn, lo, rs, inject, mixed (floats)
    const size_t bytes = h_down.size() * 2 + h_up.size() * 2 + h_inj.size() * 2 +
                         (h_norm.size() + h_R.size() + h_bo.size() + h_ip.size() + nv * n_set) * 4 + 32 * 256;
    uint8_t* base = nullptr;
    if (cudaMalloc((void**) &base, bytes) != cudaSuccess) {
        cudaGetLastError();
        why[0] = "no room for the check (" + std::to_string(bytes >> 20) + " MiB)";
        if (chk70) {
            *v70 = 1;
            if (v70_why != nullptr) *v70_why = "the check could not run (" + why[0] + ")";
        }
        return false;
    }
    size_t off = 0;
    auto take = [&](size_t b) { void* p = base + off; off += (b + 255) / 256 * 256; return p; };
    uint16_t* d_down = (uint16_t*) take(h_down.size() * 2);
    uint16_t* d_up = (uint16_t*) take(h_up.size() * 2);
    uint16_t* d_inj = (uint16_t*) take(h_inj.size() * 2);
    float* d_norm = (float*) take(h_norm.size() * 4);
    float* d_R = (float*) take(h_R.size() * 4);
    float* d_bo = (float*) take(h_bo.size() * 4);
    float* d_ip = (float*) take(h_ip.size() * 4);
    struct Set { float *R_out, *xn, *lo, *rs, *inj, *mixed; } set[NV] = {};
    for (int v = 0; v < nv; ++v) {
        Set& x = set[v];
        x.R_out = (float*) take((size_t) TM * D * 4); x.xn = (float*) take((size_t) TM * D * 4);
        x.lo = (float*) take((size_t) TM * LR * 4); x.rs = (float*) take((size_t) TM * HC * 4);
        x.inj = (float*) take((size_t) TM * HC * 4); x.mixed = (float*) take((size_t) TM * N * 4);
    }
    cudaStream_t st = nullptr;
    bool ok = off <= bytes && cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
              cudaMemcpy(d_down, h_down.data(), h_down.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_up, h_up.data(), h_up.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_R, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_ip, h_ip.data(), h_ip.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    if (!ok) why[0] = "setting up the check failed";
    std::vector<float> h1, h2;
    // true when equal; false with the first difference in `w` (or a read-back failure in `ok`)
    auto same = [&](const float* d1, const float* d2, size_t n, const char* what, int T, int apply, std::string& w) {
        h1.resize(n);
        h2.resize(n);
        if (cudaStreamSynchronize(st) != cudaSuccess ||
            cudaMemcpy(h1.data(), d1, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h2.data(), d2, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            why[0] = "reading back the check failed";
            ok = false;
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            uint32_t u1, u2;
            std::memcpy(&u1, &h1[i], 4);
            std::memcpy(&u2, &h2[i], 4);
            if (u1 != u2) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "%s differs for %d token(s)%s at %zu (%08x, not %08x)", what, T,
                              apply ? " with the pending write" : "", i, u2, u1);
                w = buf;
                return false;
            }
        }
        return true;
    };
    auto all_same = [&](const Set& s1, const Set& s2, int T, int apply, std::string& w) {
        return same(s1.lo, s2.lo, (size_t) T * LR, "lo", T, apply, w) &&
               same(s1.rs, s2.rs, (size_t) T * HC, "rs", T, apply, w) &&
               same(s1.inj, s2.inj, (size_t) T * HC, "inject", T, apply, w) &&
               same(s1.mixed, s2.mixed, (size_t) T * N, "mixed", T, apply, w) &&
               same(s1.R_out, s2.R_out, (size_t) T * D, "R", T, apply, w);
    };
    ok_variant[2] = ok_variant[3] = ok;
    bool single_ok = ok;
    bool ok70 = ok;
    std::string w70;
    for (int apply = 0; apply < 2 && ok; ++apply) {
        for (int T = 1; T <= TM && ok; ++T) {
            FusedGrArgs a[NV][TM];
            for (int v = 0; v < nv; ++v) {
                const size_t span = (size_t) ((uint8_t*) (set[v].mixed + (size_t) TM * N) - (uint8_t*) set[v].R_out);
                ok = ok && cudaMemsetAsync(set[v].R_out, 0xFF, span, st) == cudaSuccess;   // the whole set
                for (int k = 0; k < T; ++k) {
                    FusedGrArgs& x = a[v][k];
                    x.R = d_R + (size_t) k * D; x.R_out = set[v].R_out + (size_t) k * D; x.apply = apply != 0;
                    x.bo_prev = d_bo + (size_t) k * N; x.inj_prev = d_ip + (size_t) k * HC;
                    x.w_norm = d_norm; x.w_down = d_down; x.w_up = d_up; x.w_inject = d_inj; x.eps = 1e-6f;
                    x.lo = set[v].lo + (size_t) k * LR; x.rs = set[v].rs + (size_t) k * HC;
                    x.inject_out = set[v].inj + (size_t) k * HC; x.mixed = set[v].mixed + (size_t) k * N;
                }
            }
            for (int v = 0; v < 3; ++v) {
                GrMulti m;
                for (int k = 0; k < T; ++k) m.a[k] = a[v][k];
                m.xn = set[v].xn;
                m.T = T;
                launch_multi(m, v + 1, st, nullptr, 0, false, false);   // the default read, never STRATA_GR_V70 / EXACT
            }
            for (int v = 4; v < nv; ++v) {                      // STRATA_GR_V70 under plain / split / staged
                GrMulti m;
                for (int k = 0; k < T; ++k) m.a[k] = a[v][k];
                m.xn = set[v].xn;
                m.T = T;
                launch_multi(m, v - 3, st, nullptr, 0, true, false);
            }
            if (T == 1) fused_gr_read(a[3][0], st);
            if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
                why[0] = "a kernel of the check failed";
                ok = false;
                break;
            }
            if (ok_variant[2] && !all_same(set[0], set[1], T, apply, why[2])) ok_variant[2] = false;
            if (ok && ok_variant[3] && !all_same(set[0], set[2], T, apply, why[3])) ok_variant[3] = false;
            if (ok && T == 1 && single_ok && !all_same(set[3], set[0], T, apply, why[1])) single_ok = false;
            for (int v = 4; v < nv && ok && ok70; ++v)
                if (!all_same(set[v - 4], set[v], T, apply, w70)) {
                    static const char* const vname[3] = {"plain", "split", "staged"};
                    w70 = std::string("under the ") + vname[v - 4] + " read: " + w70;
                    ok70 = false;
                }
        }
    }
    if (chk70) {
        *v70 = ok && ok70 ? 2 : 1;
        if (v70_why != nullptr) *v70_why = ok ? w70 : "the check could not run (" + why[0] + ")";
    }
    if (!single_ok && ok) {                            // the plain read itself disagrees with the single-token read
        why[2] = why[3] = "the plain read differs from the single-token read: " + why[1];
        ok_variant[2] = ok_variant[3] = false;
    }
#if defined(__HIPCC__)
    {
        int dev_exact = 0;
        if (cudaGetDevice(&dev_exact) == cudaSuccess) {
            fused_gr_exact_selftest_impl(
                dev_exact, st, d_down, d_up, d_inj, d_norm, d_R, d_bo, d_ip,
                set[0].R_out, set[0].xn, set[0].lo, set[0].rs, set[0].inj, set[0].mixed,
                set[1].R_out, set[1].xn, set[1].lo, set[1].rs, set[1].inj, set[1].mixed,
                ok);
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
    if (st != nullptr) {
        cudaStreamSynchronize(st);
        cudaStreamDestroy(st);
    }
    cudaFree(base);
    cudaGetLastError();
    if (!ok) ok_variant[2] = ok_variant[3] = false;
    return ok;
}

}  // namespace

namespace {

// HIP, the rdna read enabled (STRATA_GR_RDNA=1 / STRATA_HIP_FAST_DEC=1 on gfx11/gfx12): its down is split-K and folded in
// another order than the plain read, so it cannot be checked bit for bit like the split/staged variants. Checked here with a
// tolerance on 1..4 tokens, the pending write off and on: a direct call, and the same call replayed from a captured graph
// (the way the decode loop runs it), each against the plain read on the same inputs. Returns 2 = passed, 1 = could not run
// (the read stays on, as before), 0 = disagrees (the caller marks the card: the default read runs).
int rdna_gr_check(int dev, std::string* why) {
    constexpr int TM = 4;
    std::mt19937 rng(20261204u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h_down((size_t) LR * D), h_up((size_t) D * LR), h_inj((size_t) HC * D);
    std::vector<float> h_norm(D), h_R((size_t) TM * D), h_bo((size_t) TM * N), h_ip((size_t) TM * HC);
    for (auto& w : h_down) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_up) w = bf16_from_f32(0.05f * nd(rng));
    for (auto& w : h_inj) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_norm) w = 1.0f + 0.1f * nd(rng);
    for (auto& x : h_R) x = nd(rng);
    for (auto& x : h_bo) x = 0.5f * nd(rng);
    for (auto& x : h_ip) x = 2.0f * nd(rng);

    const size_t n_set = (size_t) TM * (D + D + LR + HC + HC + N);   // R_out, xn, lo, rs, inject, mixed (floats)
    const size_t bytes = h_down.size() * 2 + h_up.size() * 2 + h_inj.size() * 2 +
                         (h_norm.size() + h_R.size() + h_bo.size() + h_ip.size() + 2 * n_set) * 4 + 32 * 256;
    uint8_t* base = nullptr;
    if (cudaMalloc((void**) &base, bytes) != cudaSuccess) {
        cudaGetLastError();
        return 1;
    }
    size_t off = 0;
    auto take = [&](size_t b) { void* p = base + off; off += (b + 255) / 256 * 256; return p; };
    uint16_t* d_down = (uint16_t*) take(h_down.size() * 2);
    uint16_t* d_up = (uint16_t*) take(h_up.size() * 2);
    uint16_t* d_inj = (uint16_t*) take(h_inj.size() * 2);
    float* d_norm = (float*) take(h_norm.size() * 4);
    float* d_R = (float*) take(h_R.size() * 4);
    float* d_bo = (float*) take(h_bo.size() * 4);
    float* d_ip = (float*) take(h_ip.size() * 4);
    struct Set { float *R_out, *xn, *lo, *rs, *inj, *mixed; } set[2] = {};
    for (int v = 0; v < 2; ++v) {
        Set& x = set[v];
        x.R_out = (float*) take((size_t) TM * D * 4); x.xn = (float*) take((size_t) TM * D * 4);
        x.lo = (float*) take((size_t) TM * LR * 4); x.rs = (float*) take((size_t) TM * HC * 4);
        x.inj = (float*) take((size_t) TM * HC * 4); x.mixed = (float*) take((size_t) TM * N * 4);
    }
    cudaStream_t st = nullptr;
    const bool setup = off <= bytes && cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
                       cudaMemcpy(d_down, h_down.data(), h_down.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(d_up, h_up.data(), h_up.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(d_R, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(d_ip, h_ip.data(), h_ip.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    int verdict = setup ? 2 : 1;
    if (!setup) *why = "setting up the check failed";
    std::vector<float> h1, h2;
    float worst = 0.0f;
    // 1e-4 relative (1e-4 absolute near zero) on every output; NaN/inf on either side fails
    auto close = [&](const float* d1, const float* d2, size_t n, const char* what, int T, int apply, const char* how) {
        if (!setup) return false;
        h1.resize(n);
        h2.resize(n);
        if (cudaStreamSynchronize(st) != cudaSuccess ||
            cudaMemcpy(h1.data(), d1, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h2.data(), d2, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            *why = "reading back the check failed";
            return false;
        }
        float m = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float r = h1[i], p = h2[i];
            if (!std::isfinite(r) || !std::isfinite(p)) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "%s is not finite for %d token(s)%s at %zu (%.9g, not %.9g)%s", what, T,
                              apply ? " with the pending write" : "", i, r, p, how);
                *why = buf;
                return false;
            }
            const float diff = std::fabs(r - p);
            if (diff > m) m = diff;
            if (diff > 1e-4f * std::fmax(1.0f, std::fabs(p))) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "%s differs for %d token(s)%s at %zu (%.9g, not %.9g)%s", what, T,
                              apply ? " with the pending write" : "", i, r, p, how);
                *why = buf;
                return false;
            }
        }
        if (m > worst) worst = m;
        return true;
    };
    for (int apply = 0; apply < 2 && verdict == 2; ++apply) {
        for (int T = 1; T <= TM && verdict == 2; ++T) {
            FusedGrArgs a[2][TM];
            size_t span = 0;
            for (int v = 0; v < 2; ++v) {
                span = (size_t) ((uint8_t*) (set[v].mixed + (size_t) TM * N) - (uint8_t*) set[v].R_out);
                if (cudaMemsetAsync(set[v].R_out, 0xFF, span, st) != cudaSuccess) verdict = 0;   // the whole set
                for (int k = 0; k < T; ++k) {
                    FusedGrArgs& x = a[v][k];
                    x.R = d_R + (size_t) k * D; x.R_out = set[v].R_out + (size_t) k * D; x.apply = apply != 0;
                    x.bo_prev = d_bo + (size_t) k * N; x.inj_prev = d_ip + (size_t) k * HC;
                    x.w_norm = d_norm; x.w_down = d_down; x.w_up = d_up; x.w_inject = d_inj; x.eps = 1e-6f;
                    x.lo = set[v].lo + (size_t) k * LR; x.rs = set[v].rs + (size_t) k * HC;
                    x.inject_out = set[v].inj + (size_t) k * HC; x.mixed = set[v].mixed + (size_t) k * N;
                }
            }
            GrMulti m;
            for (int k = 0; k < T; ++k) m.a[k] = a[0][k];
            m.xn = set[0].xn;
            m.T = T;
            launch_multi(m, kHcPlain, st, nullptr, 0, false, false);
            rdna_gr_read_multi(a[1], T, set[1].xn, st, nullptr, 0);
            if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
                if (verdict == 2) *why = "a kernel of the check failed";
                verdict = 0;
                break;
            }
            if (!close(set[1].lo, set[0].lo, (size_t) T * LR, "lo", T, apply, "") ||
                !close(set[1].rs, set[0].rs, (size_t) T * HC, "rs", T, apply, "") ||
                !close(set[1].inj, set[0].inj, (size_t) T * HC, "inject", T, apply, "") ||
                !close(set[1].mixed, set[0].mixed, (size_t) T * N, "mixed", T, apply, "") ||
                (apply != 0 && !close(set[1].R_out, set[0].R_out, (size_t) T * D, "R", T, apply, ""))) {
                verdict = 0;
                break;
            }
            // the same call from a captured graph, the way the decode loop replays it
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            bool gok = cudaMemsetAsync(set[1].R_out, 0xFF, span, st) == cudaSuccess &&
                       cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
            if (gok) {
                rdna_gr_read_multi(a[1], T, set[1].xn, st, nullptr, 0);
                gok = cudaStreamEndCapture(st, &g) == cudaSuccess;
            }
            if (gok) gok = cudaGraphInstantiate(&ge, g, 0) == cudaSuccess;
            if (gok) gok = cudaGraphLaunch(ge, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess;
            if (verdict == 2 && !gok) {
                *why = "capturing the read into a graph failed";
                verdict = 0;
            }
            if (verdict == 2 &&
                (!close(set[1].lo, set[0].lo, (size_t) T * LR, "lo", T, apply, " under the captured graph") ||
                 !close(set[1].rs, set[0].rs, (size_t) T * HC, "rs", T, apply, " under the captured graph") ||
                 !close(set[1].inj, set[0].inj, (size_t) T * HC, "inject", T, apply, " under the captured graph") ||
                 !close(set[1].mixed, set[0].mixed, (size_t) T * N, "mixed", T, apply, " under the captured graph") ||
                 (apply != 0 &&
                  !close(set[1].R_out, set[0].R_out, (size_t) T * D, "R", T, apply, " under the captured graph"))))
                verdict = 0;
            if (ge != nullptr) cudaGraphExecDestroy(ge);
            if (g != nullptr) cudaGraphDestroy(g);
            cudaGetLastError();
        }
    }
    if (st != nullptr) {
        cudaStreamSynchronize(st);
        cudaStreamDestroy(st);
    }
    cudaFree(base);
    cudaGetLastError();
    if (verdict == 2)
        std::fprintf(stderr, "strata hc: CUDA%d: the rdna read matches the plain read (1-%d tokens, the pending write off "
                             "and on, a direct call and a captured graph; max diff %.2e)\n", dev, TM, (double) worst);
    return verdict;
}

}  // namespace

int fused_gr_variant() {
    int dev = 0;
    cudaGetDevice(&dev);
    const int v = dev >= 0 && dev < 64 ? g_variant[dev].load() : 0;
    if (v > 0) return v;
    // not checked on this card: the plain read, unless STRATA_HC_SPLIT names a variant (a test such as gr_parity)
    static const int unchk = [] {
        const char* e = std::getenv("STRATA_HC_SPLIT");
        return (e != nullptr && (e[0] == '1' || e[0] == '2')) ? env_variant() : kHcPlain;
    }();
    return unchk;
}

void fused_gr_check() {
#if !defined(__HIPCC__)
    if (kFusedGrWideT > kFusedGrMaxT && dense_i8_tc_supported() && dense_i8_tc_type_ok(8)) {
        int _d = 0;
        if (cudaGetDevice(&_d) == cudaSuccess) wide_gr_ensure_scratch(_d);
    }
#endif
    int dev = 0;
    cudaGetDevice(&dev);
    (void) gr_v3_default_on(dev);   // decided here, before any graph capture asks
    rdna_gr_init();                 // HIP, STRATA_GR_FUSED=1: the fused read's barrier word, allocated outside any capture (#6730 / #6760)
    if (dev >= 0 && dev < 64 && rdna_gr_enabled()) {   // the rdna read (STRATA_GR_RDNA / STRATA_HIP_FAST_DEC on gfx11+)
        std::string why;
        const int r = rdna_gr_check(dev, &why);
        if (r == 0) {
            rdna_gr_mark_bad(dev);
            std::fprintf(stderr, "strata hc: CUDA%d: the rdna read differs from the plain read on this card - not used: %s\n",
                         dev, why.c_str());
        } else if (r == 1) {
            std::fprintf(stderr, "strata hc: CUDA%d: the check of the rdna read could not run\n", dev);
        }
    }
#if !defined(__HIPCC__)
    {
        static bool q8_carve_done[64] = {};
        if (dev >= 0 && dev < 64 && !q8_carve_done[dev]) {
            configure_q8_sm70_carveout();
            q8_carve_done[dev] = true;
        }
    }
#endif
#if defined(__HIPCC__)
    if (hc_v7_wanted_dev(dev) && g_hc_v7_ok[dev].load(std::memory_order_relaxed) == 0) {
        (void) fused_gr_v7_prepare_and_selftest(dev, nullptr, nullptr, nullptr, N, D, HC, LR, nullptr);
    }
    if (hc_v6_wanted_dev(dev) && !hc_v7_wanted_dev(dev) && g_hc_v6_ok[dev].load(std::memory_order_relaxed) == 0) {
        (void) fused_gr_v6_prepare_and_selftest(dev, nullptr, nullptr, nullptr, N, D, HC, LR, nullptr);
    }
#endif
    if (dev < 0 || dev >= 64 || g_variant[dev].load() > 0) return;
    const int want = env_variant();
    int v70 = 0;
    std::string why70;
#if !defined(__HIPCC__)
    // STRATA_GR_V70=1: used on this card only once it matched the default read bit for bit at 1-8 tokens
    auto v70_verdict = [&] {
        if (v70 == 0) return;
        g_v70_ok[dev].store(v70);
        if (v70 == 2)
            std::fprintf(stderr, "strata hc: CUDA%d: STRATA_GR_V70=1: the token-split down and up reads (a warp per row "
                                 "and token); checked bit for bit against the default read at 1-%d tokens\n",
                         dev, kFusedGrMaxT);
        else
            std::fprintf(stderr, "strata hc: CUDA%d: STRATA_GR_V70=1 is off here: the token-split read differs from the "
                                 "default read: %s\n", dev, why70.c_str());
    };
#else
    auto v70_verdict = [] {};
#endif
    if (want == kHcPlain) {
        g_variant[dev].store(kHcPlain);
        std::fprintf(stderr, "strata hc: CUDA%d: the hyper-connection read runs as the plain one (STRATA_HC_SPLIT=0)\n",
                     dev);
#if defined(__HIPCC__)
        if ((exact_v2_wanted_dev(dev) && g_exact_v2_ok[dev].load(std::memory_order_relaxed) == 0) ||
            (exact_persist_wanted_dev(dev) && g_exact_persist_ok[dev].load(std::memory_order_relaxed) == 0)) {
            bool okv[4];
            std::string why[4];
            (void) fused_gr_selftest(okv, why);
        }
#endif
#if !defined(__HIPCC__)
        if (gr_v70_wanted()) {   // the variants are not checked here, the token-split read still is
            bool okv[4];
            std::string why[4];
            (void) fused_gr_selftest(okv, why, &v70, &why70);
            v70_verdict();
        }
#endif
        return;
    }
    bool okv[4];
    std::string why[4];
    const bool ran = fused_gr_selftest(okv, why, &v70, &why70);
    int use = kHcPlain;
    if (want >= kHcStaged && okv[kHcStaged]) use = kHcStaged;
    else if (okv[kHcSplit]) use = kHcSplit;
    g_variant[dev].store(use);
    if (!ran)
        std::fprintf(stderr, "strata hc: CUDA%d: the check of split/staged could not run (%s)\n", dev, why[0].c_str());
    static const char* const name[4] = {"", "plain", "split", "staged"};
    for (int v = kHcStaged; v >= kHcSplit; --v)
        if (v <= want && !okv[v] && ran)
            std::fprintf(stderr, "strata hc: CUDA%d: the %s read differs from the plain read on this card - not used: "
                                 "%s\n", dev, name[v], why[v].c_str());
    static const char* const what[4] = {
        "", "the plain read (the norm per token, the down projection on 41 blocks)",
        "split (the norm per token and stream, then the plain read's down projection)",
        "staged (the norm per token and stream, the down projection's activations staged ahead by cp.async)"};
    std::fprintf(stderr, "strata hc: CUDA%d: the hyper-connection read runs as %s%s\n", dev, what[use],
                 use >= kHcSplit ? "; checked bit for bit against the plain read on this card (STRATA_HC_SPLIT=1 or 0 "
                                   "for the earlier ones)" : "");
    v70_verdict();
}


namespace {
__global__ void hc_q8_bf16_kernel(const int8_t* __restrict__ q, const float* __restrict__ sc, uint16_t* __restrict__ out,
                                  long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = sc[i / 32] * (float) q[i];
    uint32_t b = __float_as_uint(v);
    b += 0x7fffu + ((b >> 16) & 1u);                  // round to nearest even (the values are finite)
    out[i] = (uint16_t) (b >> 16);
}
}  // namespace

void hc_q8_to_bf16(const void* codes, const float* scales, uint16_t* out, long long n, void* stream) {
    hc_q8_bf16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>((const int8_t*) codes, scales, out, n);
}

// ================================== the read as ONE persistent kernel (opt-in STRATA_HC_PERSIST=1, CUDA + HIP) ==============
// 80 blocks that must all be resident (a start-up run per T decides; larger T keep the default read) and two grid
// barriers on an atomic counter.  Block b: (A) stages R' * w_norm for columns [128 b, 128 b + 128) (one stream) and writes
// that slice's sum of squares and the UNSCALED partial dots of the 320 down + 4 inject rows (the v3 identity
// w . xn = sum_c rs[c] (w[:, c] . x'[c])); barrier; (B) rs per stream, then rows (k, r) = b + 80 j reduced to lo / inject;
// barrier; (C) the up projection read straight from VRAM, a thread pair per row, the epilogue as gr_up_kernel.
// ANOTHER SUMMATION ORDER than the default read (not bitwise; the init check bounds the difference).  Only the verifier's hyper-connection reads use it: they run on one stream per card (both pipeline
// verifiers share it), so two of these kernels never wait on each other; the drafter's reads keep the default kernels.
#if defined(__HIPCC__) || defined(__CUDACC__)
namespace {
namespace hcp {
// CUDA spells the shuffle with an explicit mask; HIP without.  One helper so the kernel body below stays portable.
template <typename T>
__device__ __forceinline__ T shfl_xor_persist(T v, int mask) {
#if defined(__HIPCC__)
    return __shfl_xor(v, mask);
#else
    return __shfl_xor_sync(0xffffffffu, v, mask);
#endif
}
// Measured on gfx1030 (bench/results/2026-10-12-hc-persist-gfx1030): the gain over the three-kernel read is (1) the down
// projection split by column slices over all 80 blocks (the default read runs 41 blocks staging the activations through
// LDS) and (2) one launch with two grid barriers instead of three launches and the gaps between them.  Prefetching the
// up weights (into registers or by touching them into L2 / Infinity Cache) and the epilogue inputs measured no gain on
// gfx1030 and is gone: the 13 MB are read once from VRAM whichever way.
constexpr int NB = N / 32, SL = D / NB, SPS = N / SL, UPC = N / NB, NR = LR + HC;   // 80 blocks for Flash-Next: 32 up columns a block
static_assert(UPC * HC * 2 == THREADS, "a thread pair per up row");
struct PArgs {
    FusedGrArgs a[kFusedGrMaxT];
    float* part;        // [T][NR][NB]
    float* ssp;         // [T][NB]
    unsigned* bar;      // [0] count, [32] generation, [48] abort (a barrier that timed out)
    unsigned long long timeout_ticks;   // s_memrealtime ticks (100 MHz) a barrier waits before it aborts the read
    double* partd;      // STRATA_HC_PERSIST=3 (a reference only): the partial dots and sums of squares in double
    double* sspd;
};
// Returns false when the read was aborted: a block waited longer than `ticks` (the 80 blocks were not all resident - the
// start-up check finds that out by running every T with a short timeout) or another block aborted.  Then every block
// leaves the kernel; the outputs are not written completely and bar[48] stays set until the host clears the words.
__device__ __forceinline__ bool grid_sync(unsigned* bar, unsigned long long ticks) {
#if defined(__GFX11__) || defined(__GFX12__)
    // gfx11 and gfx12 have no s_memrealtime (clang: "needs target feature s-memrealtime"), so no barrier clock: this read is not
    // offered there (fused_gr_persist_init refuses it; an R9700 measured it neutral to 1% slower in #2226), and a launch that gets
    // here anyway aborts at once instead of waiting for a barrier it cannot time.
    (void) ticks;
    if (threadIdx.x == 0) __hip_atomic_store(&bar[48], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return false;
#elif defined(__CUDACC__)
    // CUDA: the same generation barrier.  clock64() counts SM clocks (~2 GHz), so the tick constants below are scaled;
    // the timeout turns a card that cannot hold all NB blocks resident into a wrong-but-slow read rather than a hang.
    __shared__ int s_abort;
    volatile unsigned* vb = bar;
    __syncthreads();
    if (threadIdx.x == 0) {
        int ab = 0;
        const unsigned gen = vb[32];
        __threadfence();
        const unsigned arrived = atomicAdd(&bar[0], 1u);
        if (arrived == NB - 1) {
            atomicExch(&bar[0], 0u);
            __threadfence();
            atomicAdd(&bar[32], 1u);
        } else {
            const long long t0 = clock64();
            while (vb[32] == gen) {
                if (vb[48] != 0u) { ab = 1; break; }
                if (clock64() - t0 > (long long) ticks) { atomicExch(&bar[48], 1u); ab = 1; break; }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                __nanosleep(64);   // (sm_60 has no nanosleep: the barrier spins)
#endif
            }
        }
        if (vb[48] != 0u) ab = 1;
        s_abort = ab;
    }
    __syncthreads();
    __threadfence();
    return s_abort == 0;
#else
    __shared__ int s_abort;
    __syncthreads();
    if (threadIdx.x == 0) {
        int ab = 0;
        const unsigned gen = __hip_atomic_load(&bar[32], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __threadfence();
        const unsigned arrived = __hip_atomic_fetch_add(&bar[0], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (arrived == NB - 1) {
            __hip_atomic_store(&bar[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_fetch_add(&bar[32], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            const unsigned long long t0 = __builtin_amdgcn_s_memrealtime();
            while (__hip_atomic_load(&bar[32], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == gen) {
                if (__hip_atomic_load(&bar[48], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) { ab = 1; break; }
                if (__builtin_amdgcn_s_memrealtime() - t0 > ticks) {
                    __hip_atomic_store(&bar[48], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    ab = 1;
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
        }
        if (__hip_atomic_load(&bar[48], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) ab = 1;
        s_abort = ab;
    }
    __syncthreads();
    __threadfence();
    return s_abort == 0;
#endif
}
// STRATA_HC_PERSIST=3 (a reference only, slow): every dot and sum accumulated in double
__device__ __forceinline__ double dot8d(const uint4 w, const float* x) {
    double acc = 0.0;
    const unsigned u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        acc += (double) __uint_as_float(u[q] << 16) * (double) x[2 * q];
        acc += (double) __uint_as_float(u[q] & 0xffff0000u) * (double) x[2 * q + 1];
    }
    return acc;
}
template <int T, bool DP = false>
__global__ void __launch_bounds__(THREADS) persist_kernel(PArgs f) {
    using A = typename std::conditional<DP, double, float>::type;
    __shared__ __align__(16) float xs[T][SL];
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float s_rs[T][HC];
    __shared__ float g[T][HC][UPC];
    const int tid = threadIdx.x, lane = tid & 31, b = blockIdx.x;
    const FusedGrArgs& a0 = f.a[0];
    // (A) block b: columns [128 b, 128 b + 128) of D (one stream): R' * w_norm into LDS, the slice's sum of squares, and
    // the UNSCALED partial dots of the 320 down + 4 inject rows (w . xn = sum_c rs[c] (w[:, c] . x'[c]))
    const int c_b = b / SPS, col0 = b * SL;
    if (tid < T * (SL / 4)) {
        const int k = tid / (SL / 4), o4 = tid - k * (SL / 4);
        const FusedGrArgs& a = f.a[k];
        const int i = col0 + o4 * 4, d = i - c_b * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c_b] / (float) HC);
            const float4 bo = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(bo.x, gw, r.x); r.y = fmaf(bo.y, gw, r.y); r.z = fmaf(bo.z, gw, r.z); r.w = fmaf(bo.w, gw, r.w);
        }
        const float4 gn = *reinterpret_cast<const float4*>(a.w_norm + i);
        if constexpr (DP) {
            double ss = (double) r.x * r.x + (double) r.y * r.y + (double) r.z * r.z + (double) r.w * r.w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += shfl_xor_persist(ss, o);
            if (lane == 0) f.sspd[k * NB + b] = ss;
        } else {
            const float ss = warp_sum(r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w);   // warp k = token k
            if (lane == 0) f.ssp[k * NB + b] = ss;
        }
        *reinterpret_cast<float4*>(&xs[k][o4 * 4]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
    }
    __syncthreads();
    const int hw = tid >> 4, hl = tid & 15;
    const bool inj = a0.w_inject != nullptr;
    const int nrows = inj ? NR : LR;
#pragma unroll 3
    for (int r = hw; r < nrows; r += 16) {
        const uint16_t* wrow = r < LR ? a0.w_down + (size_t) r * D : a0.w_inject + (size_t) (r - LR) * D;
        const uint4 w = __ldg(reinterpret_cast<const uint4*>(wrow + col0) + hl);
        A acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            A v;
            if constexpr (DP) v = dot8d(w, &xs[k][hl * 8]); else v = dot8(w, &xs[k][hl * 8]);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) v += shfl_xor_persist(v, o);
            acc[k] = v;
        }
#pragma unroll
        for (int k = 0; k < T; ++k)
            if (hl == k) {
                if constexpr (DP) f.partd[((size_t) k * NR + r) * NB + b] = acc[k];
                else f.part[((size_t) k * NR + r) * NB + b] = (float) acc[k];
            }
    }
    if (!grid_sync(f.bar, f.timeout_ticks)) return;
    // (B) rs per stream (every block), then rows (k, r) = b + 80 j reduced to lo / inject by the blocks in turn
    if (tid < T * HC) {
        const int k = tid / HC, c = tid - k * HC;
        float rr;
        if constexpr (DP) {
            double sd = 0.0;
            for (int j = 0; j < SPS; ++j) sd += f.sspd[k * NB + c * SPS + j];
            rr = (float) (1.0 / sqrt(sd / (double) N + (double) f.a[k].eps));
        } else {
            float s = 0.0f;
            for (int j = 0; j < SPS; ++j) s += f.ssp[k * NB + c * SPS + j];
            rr = rsqrtf(s / (float) N + f.a[k].eps);
        }
        s_rs[k][c] = rr;
        if (b == 0) f.a[k].rs[c] = rr;
    }
    __syncthreads();
    for (int idx = b + NB * tid; idx < T * nrows; idx += NB * THREADS) {
        const int k = idx / nrows, r = idx - k * nrows;
        A sum = 0;
        if constexpr (DP) {
            const double* p1 = f.partd + ((size_t) k * NR + r) * NB;
            for (int c = 0; c < HC; ++c) {
                double p = 0.0;
                for (int j = 0; j < SPS; ++j) p += p1[c * SPS + j];
                sum += (double) s_rs[k][c] * p;
            }
        } else {
            const float4* p4 = reinterpret_cast<const float4*>(f.part + ((size_t) k * NR + r) * NB);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < SPS / 4; ++j) {
                    const float4 v = p4[c * (SPS / 4) + j];
                    p += (v.x + v.y) + (v.z + v.w);
                }
                sum = fmaf(s_rs[k][c], p, sum);
            }
        }
        if (r < LR) {
            const A x = sum / (A) HC;
            f.a[k].lo[r] = (float) (x / ((A) 1 + (DP ? (A) exp((double) -x) : (A) __expf((float) -x))));
        } else {
            f.a[k].inject_out[r - LR] = (float) sum;
        }
    }
    if (!grid_sync(f.bar, f.timeout_ticks)) return;
    for (int idx = tid; idx < T * LR; idx += THREADS) {
        const int k = idx / LR, r = idx - k * LR;
        lo[k][r] = f.a[k].lo[r];
    }
    __syncthreads();
    // (C) the up projection, a thread pair per row (block b: columns 32 b .. 32 b + 31 of all four streams), then the
    // epilogue as gr_up_kernel
    {
        static_assert(LR % 16 == 0, "persist_kernel requires hc_lr divisible by 16");
        constexpr int HALF_LR = LR / 2;
        constexpr int HALF_U4 = HALF_LR / 8;
        constexpr int BATCH_U4 = (HALF_U4 % 4 == 0) ? 4 : ((HALF_U4 % 5 == 0) ? 5 : 1);
        const int d0 = b * UPC;
        const int ur = tid >> 1, uh = tid & 1, uc = ur / UPC, udd = ur - uc * UPC, ui = uc * N + d0 + udd;
        // A thread pair splits the hc_lr row in halves of UPH chunks of 8: Flash-Next (hc_lr 320) 20 chunks read five a
        // batch, as before; q4_lite (hc_lr 256) 16 chunks, four a batch (it read 20 chunks a half before: past the row).
        constexpr int UPH = LR / 16, UPB = UPH % 5 == 0 ? 5 : 4;
        static_assert(LR % 16 == 0 && UPH % UPB == 0, "persistent hc read: hc_lr must split into halves of whole batches");
        const uint4* w4u = reinterpret_cast<const uint4*>(a0.w_up + (size_t) ui * LR) + uh * UPH;
        A v[T];
#pragma unroll
        for (int k = 0; k < T; ++k) v[k] = 0;
#pragma unroll 1
        for (int j0 = 0; j0 < UPH; j0 += UPB) {   // UPB chunks a batch (all of them at once costs registers)
            uint4 w[UPB];
#pragma unroll
            for (int q = 0; q < UPB; ++q) w[q] = __ldg(w4u + j0 + q);
#pragma unroll
            for (int q = 0; q < UPB; ++q)
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    if constexpr (DP) v[k] += dot8d(w[q], &lo[k][uh * (LR / 2)] + (j0 + q) * 8);
                    else v[k] += dot8(w[q], &lo[k][uh * (LR / 2)] + (j0 + q) * 8);
                }
        }
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = (float) (v[k] + shfl_xor_persist(v[k], 1));
        if (uh == 0) {
            const float wn = a0.w_norm[ui];
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const FusedGrArgs& a = f.a[k];
                float rv = a.R[ui];
                if (a.apply) {
                    rv = fmaf(a.bo_prev[d0 + udd], 2.0f * sigmoidf_(a.inj_prev[uc] / (float) HC), rv);
                    a.R_out[ui] = rv;
                }
                g[k][uc][udd] = rv * wn * s_rs[k][uc] * sigmoidf_(acc[k]);
            }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < T * UPC; idx += THREADS) {
        const int k = idx / UPC, col = idx - k * UPC;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        f.a[k].mixed[b * UPC + col] = s / (float) HC;
    }
}
struct DevState {
    float* part = nullptr;
    float* ssp = nullptr;
    double* partd = nullptr;
    double* sspd = nullptr;
    unsigned* bar = nullptr;
    int max_t = 0;      // 0: off on this card
    bool tried = false;
};
DevState g_dev[64];
using KFn = void (*)(PArgs);
template <bool DP>
KFn kernel_t(int T) {
    switch (T) {
        case 1: return persist_kernel<1, DP>;
        case 2: return persist_kernel<2, DP>;
        case 3: return persist_kernel<3, DP>;
        case 4: return persist_kernel<4, DP>;
        case 5: return persist_kernel<5, DP>;
        case 6: return persist_kernel<6, DP>;
        case 7: return persist_kernel<7, DP>;
        case 8: return persist_kernel<8, DP>;
    }
    return nullptr;
}
bool dp_on() {
    static const bool dp = [] { const char* v = std::getenv("STRATA_HC_PERSIST"); return v != nullptr && std::atoi(v) == 3; }();
    return dp;
}
KFn kernel_for(int T) { return dp_on() ? kernel_t<true>(T) : kernel_t<false>(T); }
// s_memrealtime runs at 100 MHz on RDNA: a barrier gives up after 2 s in a read (never in a working run; it only turns a
// hang into a wrong read) and after 50 ms in the start-up check (where a timeout means "not resident here")
#if defined(__CUDACC__)
// clock64() counts SM clocks (~2 GHz on these cards): 2 s a read, 50 ms the start-up check, the same wall times the
// HIP constants give at s_memrealtime's 100 MHz
constexpr unsigned long long kTicksRun = 4000000000ULL, kTicksCheck = 100000000ULL;
#else
#ifdef _WIN32
// 150 ms at 100 MHz: stays well under Windows's 2.0 s WDDM TdrDelay if STRATA_HC_PERSIST=1 is ever tested.
constexpr unsigned long long kTicksRun = 15000000ULL, kTicksCheck = 5000000ULL;
#else
constexpr unsigned long long kTicksRun = 200000000ULL, kTicksCheck = 5000000ULL;
#endif
#endif
unsigned long long ticks_run() {
    static const unsigned long long t = [] {
        if (const char* v = std::getenv("STRATA_HC_PERSIST_TICKS"); v != nullptr && *v != '\0') {
            const unsigned long long parsed = std::strtoull(v, nullptr, 10);
            if (parsed > 0ULL) return parsed;
        }
        return kTicksRun;
    }();
    return t;
}
void launch(const FusedGrArgs* a, int n_tok, const DevState& st, cudaStream_t s, unsigned long long ticks) {
    PArgs f;
    for (int t = 0; t < n_tok; ++t) f.a[t] = a[t];
    f.part = st.part; f.ssp = st.ssp; f.bar = st.bar; f.partd = st.partd; f.sspd = st.sspd; f.timeout_ticks = ticks;
    kernel_for(n_tok)<<<NB, THREADS, 0, s>>>(f);
}
bool env_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_PERSIST"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}
}  // namespace hcp
}  // namespace

void fused_gr_persist_init() {
#if defined(__HIPCC__)
    {
        int dev_ex = 0;
        if (cudaGetDevice(&dev_ex) == cudaSuccess && dev_ex >= 0 && dev_ex < 64) {
            if ((exact_persist_wanted_dev(dev_ex) && g_exact_persist_ok[dev_ex].load(std::memory_order_relaxed) == 0) ||
                (exact_v2_wanted_dev(dev_ex) && g_exact_v2_ok[dev_ex].load(std::memory_order_relaxed) == 0)) {
                bool okv[4];
                std::string why[4];
                (void) fused_gr_selftest(okv, why);
            }
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
    if (!hcp::env_on()) return;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64 || hcp::g_dev[dev].tried) return;
    hcp::DevState& st = hcp::g_dev[dev];
    st.tried = true;
#if !defined(__HIPCC__)
    // CUDA: its self-check fails on an RTX 5090 (finite = false at one token) and the failed launch leaves the context in a state where the engine's first pinned
    // allocation then reports pinned-memory-exhausted and the server never starts.  The read was written and measured for HIP (gfx1030); on CUDA the staged read
    // is the default and already beats it, so the switch is a no-op here.
    std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: the persistent read is HIP-only\n", dev);
    return;
#endif
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    if (prop.warpSize != 32 && prop.warpSize != 64) {
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: unsupported wave size (%d)\n",
                     dev, prop.warpSize);
        return;
    }
#if defined(__HIPCC__)
    if (strata::kernels::gfx_arch_is_gfx12(prop.gcnArchName) || strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName)) {
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: gfx11 / gfx12 have no s_memrealtime for the barrier "
                             "timeout (written and measured for gfx1030; an R9700 saw no gain from it, #2226)\n", dev);
        return;
    }
#endif
    const int mp = prop.multiProcessorCount;   // only for the confirmation line (WGPs on RDNA)
    bool ok = cudaMalloc((void**) &st.part, (size_t) kFusedGrMaxT * hcp::NR * hcp::NB * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &st.ssp, (size_t) kFusedGrMaxT * hcp::NB * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &st.bar, 64 * sizeof(unsigned)) == cudaSuccess &&
              cudaMalloc((void**) &st.partd, (size_t) kFusedGrMaxT * hcp::NR * hcp::NB * sizeof(double)) == cudaSuccess &&
              cudaMalloc((void**) &st.sspd, (size_t) kFusedGrMaxT * hcp::NB * sizeof(double)) == cudaSuccess &&
              cudaMemset(st.bar, 0, 64 * sizeof(unsigned)) == cudaSuccess;
    if (!ok) {
        cudaGetLastError();
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: workspace allocation failed\n", dev);
        return;
    }
    // the check: random weights and inputs with the pending write and the inject rows, against the default read; the
    // persistent read sums in another order, so it is bounded, not bitwise.  Every T is RUN with a 50 ms barrier timeout; a
    // timeout means "not resident here" and larger T keep the default read.  No occupancy API in front of it: it promised
    // more than the card holds on 30 WGPs under HSA_CU_MASK (a hang without the timeout) and less than it holds with
    // the HIP 7.1 runtime (1 block per WGP on 40 WGPs, which turned the read off although it runs resident).
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto bf = [](float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16); };
    const int TM = kFusedGrMaxT;
    std::vector<float> R((size_t) TM * D), bo((size_t) TM * N), inj((size_t) TM * HC), wn(D);
    for (auto& x : R) x = nd(rng);
    for (auto& x : bo) x = 0.5f * nd(rng);
    for (auto& x : inj) x = nd(rng);
    for (auto& x : wn) x = 1.0f + 0.3f * nd(rng);
    std::vector<uint16_t> wd((size_t) LR * D), wu((size_t) D * LR), wi((size_t) HC * D);
    for (auto& x : wd) x = bf(0.02f * nd(rng));
    for (auto& x : wu) x = bf(0.05f * nd(rng));
    for (auto& x : wi) x = bf(0.02f * nd(rng));
    float *dR, *dbo, *dinj, *dwn, *dxn, *dlo, *drs, *dio, *dmix;
    uint16_t *dwd, *dwu, *dwi;
    cudaMalloc((void**) &dR, R.size() * 4); cudaMalloc((void**) &dbo, bo.size() * 4);
    cudaMalloc((void**) &dinj, inj.size() * 4); cudaMalloc((void**) &dwn, wn.size() * 4);
    cudaMalloc((void**) &dxn, (size_t) TM * D * 4); cudaMalloc((void**) &dlo, (size_t) TM * LR * 4);
    cudaMalloc((void**) &drs, (size_t) TM * HC * 4); cudaMalloc((void**) &dio, (size_t) TM * HC * 4);
    cudaMalloc((void**) &dmix, (size_t) TM * N * 4);
    cudaMalloc((void**) &dwd, wd.size() * 2); cudaMalloc((void**) &dwu, wu.size() * 2); cudaMalloc((void**) &dwi, wi.size() * 2);
    cudaMemcpy(dbo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dinj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwd, wd.data(), wd.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwu, wu.data(), wu.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwi, wi.data(), wi.size() * 2, cudaMemcpyHostToDevice);
    double worst = 0.0;
    int bad_t = 0, timeouts = 0;
    // 0: the read agrees with the default read; 1: a barrier timed out (not resident); 2: wrong or a device error
    auto check = [&](int T) -> int {
        FusedGrArgs a[kFusedGrMaxT];
        for (int t = 0; t < T; ++t) {
            a[t] = FusedGrArgs{};
            a[t].R = dR + (size_t) t * D; a[t].R_out = dR + (size_t) t * D; a[t].apply = true;
            a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + (size_t) t * HC;
            a[t].w_norm = dwn; a[t].w_down = dwd; a[t].w_up = dwu; a[t].w_inject = dwi; a[t].eps = 1e-6f;
            a[t].lo = dlo + (size_t) t * LR; a[t].rs = drs + (size_t) t * HC;
            a[t].inject_out = dio + (size_t) t * HC; a[t].mixed = dmix + (size_t) t * N;
        }
        std::vector<float> out[2];
        for (int which = 0; which < 2; ++which) {
            cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
            cudaMemset(dmix, 0xff, (size_t) TM * N * 4);
            cudaMemset(dio, 0xff, (size_t) TM * HC * 4);
            cudaDeviceSynchronize();
            if (which == 0) fused_gr_read_multi(a, T, dxn, nullptr);
            else hcp::launch(a, T, st, nullptr, hcp::kTicksCheck);
            if (cudaDeviceSynchronize() != cudaSuccess) { cudaGetLastError(); return 2; }
            if (which == 1) {
                unsigned abort_word = 0;
                cudaMemcpy(&abort_word, st.bar + 48, sizeof abort_word, cudaMemcpyDeviceToHost);
                if (abort_word != 0u) {
                    cudaMemset(st.bar, 0, 64 * sizeof(unsigned));
                    cudaDeviceSynchronize();
                    return 1;
                }
            }
            out[which].resize((size_t) T * (N + HC + D));
            cudaMemcpy(out[which].data(), dmix, (size_t) T * N * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(out[which].data() + (size_t) T * N, dio, (size_t) T * HC * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(out[which].data() + (size_t) T * (N + HC), dR, (size_t) T * D * 4, cudaMemcpyDeviceToHost);
        }
        double mref = 0.0, md = 0.0;
        bool finite = true;
        for (size_t i = 0; i < out[0].size(); ++i) {
            finite = finite && std::isfinite(out[1][i]);
            mref = std::fmax(mref, std::fabs((double) out[0][i]));
            md = std::fmax(md, std::fabs((double) out[1][i] - out[0][i]));
        }
        const double rel = md / (mref > 0 ? mref : 1.0);
        worst = std::fmax(worst, rel);
        return finite && rel < 1e-4 ? 0 : 2;
    };
    int max_t = 0;
    for (int T = 1; T <= kFusedGrMaxT && ok; ++T) {
        const int r = check(T);
        if (r == 1) ++timeouts; else if (r == 2) { bad_t = T; ok = false; }
        if (r != 0) break;
        max_t = T;
    }
    cudaFree(dR); cudaFree(dbo); cudaFree(dinj); cudaFree(dwn); cudaFree(dxn); cudaFree(dlo); cudaFree(drs);
    cudaFree(dio); cudaFree(dmix); cudaFree(dwd); cudaFree(dwu); cudaFree(dwi);
    cudaMemset(st.bar, 0, 64 * sizeof(unsigned));
    cudaDeviceSynchronize();
    cudaGetLastError();
    if (!ok) {
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: the check failed at %d tokens "
                             "(max relative difference %.3g)\n", dev, bad_t, worst);
        return;
    }
    if (max_t == 0) {
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: %d blocks are not resident at once on %d "
                             "multiprocessors (the check timed out)\n", dev, hcp::NB, mp);
        return;
    }
    st.max_t = max_t;
    std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1: the verifier's hyper-connection read runs as one "
                         "persistent kernel (%d blocks on %d multiprocessors, up to %d tokens; %d token counts timed out in "
                         "the check; checked against the default read, max relative difference %.2g)\n", dev, hcp::NB, mp, max_t,
                 timeouts, worst);
}

bool fused_gr_read_persist(const FusedGrArgs* a, int n_tok, void* stream) {
    if (!hcp::env_on() || n_tok < 1) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    const hcp::DevState& st = hcp::g_dev[dev];
    if (n_tok > st.max_t) return false;
    if (a[0].q8_down != nullptr || a[0].q8_up != nullptr) return false;    // STRATA_HC_Q8: the default read
    if (a[0].s_down != nullptr || a[0].s_up != nullptr) return false;      // #5560 STRATA_HC_REQ8: int8 rows + scales, the default read (it knows them)
    for (int t = 0; t < n_tok; ++t)
        if (a[t].q8_mixed != nullptr) return false;                         // STRATA_QFUSE: the default read
    hcp::launch(a, n_tok, st, (cudaStream_t) stream, hcp::ticks_run());
    return true;
}

#if defined(__HIPCC__)
template <typename LaunchFn, typename EraseFn>
bool v67_run_selftest_dev(int dev, std::atomic<int>& ok_flag, const char* log_tag, bool is_v7,
                          LaunchFn&& launch_fn, EraseFn&& erase_fn) {
    V6DevRestore dev_guard(dev);
    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess || st == nullptr) {
        (void) cudaGetLastError();
        ok_flag.store(-1, std::memory_order_release);
        return false;
    }

    constexpr int TM = kFusedGrMaxT;
    const size_t n_down = (size_t) LR * D;
    const size_t n_up = (size_t) HC * N * LR;
    const size_t n_inj = (size_t) HC * D;
    const size_t n_R = (size_t) TM * D;
    const size_t n_bo = (size_t) TM * N;
    const size_t n_ip = (size_t) TM * HC;
    const size_t n_lo = (size_t) TM * LR;
    const size_t n_rs = (size_t) TM * HC;
    const size_t n_mx = (size_t) TM * N;
    const size_t q8_all_bytes = (size_t) TM * GrContig::q8_stride;
    const size_t q8_cnt_bytes = (size_t) (N / 32) * sizeof(unsigned int);

    auto round256 = [](size_t b) { return (b + 255) & ~(size_t) 255; };
    const size_t off_wd = 0;
    const size_t off_wu = off_wd + round256(n_down * sizeof(uint16_t));
    const size_t off_wi = off_wu + round256(n_up * sizeof(uint16_t));
    const size_t off_wn = off_wi + round256(n_inj * sizeof(uint16_t));
    const size_t off_R_init = off_wn + round256(D * sizeof(float));
    const size_t off_bo = off_R_init + round256(n_R * sizeof(float));
    const size_t off_ip = off_bo + round256(n_bo * sizeof(float));
    const size_t off_R_ref = off_ip + round256(n_ip * sizeof(float));
    const size_t off_xn_ref = off_R_ref + round256(n_R * sizeof(float));
    const size_t off_lo_ref = off_xn_ref + round256(n_R * sizeof(float));
    const size_t off_rs_ref = off_lo_ref + round256(n_lo * sizeof(float));
    const size_t off_io_ref = off_rs_ref + round256(n_rs * sizeof(float));
    const size_t off_mx_ref = off_io_ref + round256(n_rs * sizeof(float));
    const size_t off_q8_ref = off_mx_ref + round256(n_mx * sizeof(float));
    const size_t off_R_tst = off_q8_ref + round256(q8_all_bytes);
    const size_t off_xn_tst = off_R_tst + round256(n_R * sizeof(float));
    const size_t off_lo_tst = off_xn_tst + round256(n_R * sizeof(float));
    const size_t off_rs_tst = off_lo_tst + round256(n_lo * sizeof(float));
    const size_t off_io_tst = off_rs_tst + round256(n_rs * sizeof(float));
    const size_t off_mx_tst = off_io_tst + round256(n_rs * sizeof(float));
    const size_t off_q8_tst = off_mx_tst + round256(n_mx * sizeof(float));
    const size_t off_cnt = off_q8_tst + round256(q8_all_bytes);
    const size_t total_bytes = off_cnt + round256(q8_cnt_bytes);

    uint8_t* d_ws = nullptr;
    if (cudaMalloc((void**) &d_ws, total_bytes) != cudaSuccess || d_ws == nullptr) {
        (void) cudaGetLastError();
        (void) cudaStreamDestroy(st);
        ok_flag.store(-1, std::memory_order_release);
        return false;
    }

    auto ptr_u16 = [&](size_t o) { return reinterpret_cast<uint16_t*>(d_ws + o); };
    auto ptr_f32 = [&](size_t o) { return reinterpret_cast<float*>(d_ws + o); };
    auto ptr_u8 = [&](size_t o) { return d_ws + o; };
    auto ptr_u32 = [&](size_t o) { return reinterpret_cast<unsigned int*>(d_ws + o); };

    uint16_t* d_wd = ptr_u16(off_wd);
    uint16_t* d_wu = ptr_u16(off_wu);
    uint16_t* d_wi = ptr_u16(off_wi);
    float* d_wn = ptr_f32(off_wn);
    float* d_R_init = ptr_f32(off_R_init);
    float* d_bo = ptr_f32(off_bo);
    float* d_ip = ptr_f32(off_ip);
    float* ref_R = ptr_f32(off_R_ref);
    float* ref_xn = ptr_f32(off_xn_ref);
    float* ref_lo = ptr_f32(off_lo_ref);
    float* ref_rs = ptr_f32(off_rs_ref);
    float* ref_io = ptr_f32(off_io_ref);
    float* ref_mx = ptr_f32(off_mx_ref);
    uint8_t* ref_q8 = ptr_u8(off_q8_ref);
    float* tst_R = ptr_f32(off_R_tst);
    float* tst_xn = ptr_f32(off_xn_tst);
    float* tst_lo = ptr_f32(off_lo_tst);
    float* tst_rs = ptr_f32(off_rs_tst);
    float* tst_io = ptr_f32(off_io_tst);
    float* tst_mx = ptr_f32(off_mx_tst);
    uint8_t* tst_q8 = ptr_u8(off_q8_tst);
    unsigned int* d_cnt = ptr_u32(off_cnt);

    std::mt19937 rng(0x5636411u);
    auto fill_bf16 = [&](std::vector<uint16_t>& v, float scale) {
        std::uniform_real_distribution<float> dist(-scale, scale);
        for (uint16_t& x : v) x = bf16_from_f32(dist(rng));
    };
    auto fill_f32 = [&](std::vector<float>& v, float lo_v, float hi_v) {
        std::uniform_real_distribution<float> dist(lo_v, hi_v);
        for (float& x : v) x = dist(rng);
    };
    std::vector<uint16_t> h_wd(n_down), h_wu(n_up), h_wi(n_inj);
    std::vector<float> h_wn(D), h_R(n_R), h_bo(n_bo), h_ip(n_ip);
    fill_bf16(h_wd, 0.35f);
    fill_bf16(h_wu, 0.35f);
    fill_bf16(h_wi, 0.35f);
    fill_f32(h_wn, 0.5f, 1.5f);
    fill_f32(h_R, -1.5f, 1.5f);
    fill_f32(h_bo, -0.75f, 0.75f);
    fill_f32(h_ip, -4.0f, 4.0f);

    bool ok = cudaMemcpy(d_wd, h_wd.data(), n_down * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_wu, h_wu.data(), n_up * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_wi, h_wi.data(), n_inj * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_wn, h_wn.data(), D * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_R_init, h_R.data(), n_R * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_bo, h_bo.data(), n_bo * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_ip, h_ip.data(), n_ip * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;

    std::string fail_why;
    if (!ok) {
        fail_why = "host-to-device setup failed";
    }

    std::vector<uint8_t> h_ref_buf, h_tst_buf;
    auto check_eq = [&](const void* d_a, const void* d_b, size_t bytes, const char* tag, int T, bool fn, bool grp) -> bool {
        if (bytes == 0) return true;
        h_ref_buf.resize(bytes);
        h_tst_buf.resize(bytes);
        if (cudaStreamSynchronize(st) != cudaSuccess ||
            cudaMemcpy(h_ref_buf.data(), d_a, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_tst_buf.data(), d_b, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            fail_why = std::string(tag) + " memcpy failed";
            return false;
        }
        if (std::memcmp(h_ref_buf.data(), h_tst_buf.data(), bytes) != 0) {
            fail_why = std::string(tag) + " mismatch at T=" + std::to_string(T) +
                       " fuse_norm=" + std::to_string(fn ? 1 : 0) +
                       (grp ? " graph_replay" : "");
            return false;
        }
        return true;
    };

    auto build_contig = [&](int T, bool apply, bool use_inj, bool use_q8,
                            const float* R_in, float* R_out, float* xn, float* lo, float* rs,
                            float* io, float* mx, uint8_t* q8, unsigned int* q8cnt) -> GrContig {
        GrContig c{};
        c.R = R_in;
        c.R_out = R_out;
        c.bo_prev = d_bo;
        c.inj_prev = d_ip;
        c.w_norm = d_wn;
        c.w_down = d_wd;
        c.w_up = d_wu;
        c.w_inject = use_inj ? d_wi : nullptr;
        c.lo = lo;
        c.rs = rs;
        c.inject_out = use_inj ? io : nullptr;
        c.mixed = mx;
        c.q8_mixed = use_q8 ? q8 : nullptr;
        c.xn = xn;
        c.q8_cnt = use_q8 ? q8cnt : nullptr;
        c.eps = 1e-6f;
        c.apply = apply ? 1 : 0;
        return c;
    };

    for (int T = 1; ok && T <= TM; ++T) {
        const bool apply = (T != 2);
        const bool use_inj = (T != 3);
        const bool ref_use_q8 = is_v7 ? true : (T != 1);
        const size_t r_bytes = (size_t) T * D * sizeof(float);
        const size_t l_bytes = (size_t) T * LR * sizeof(float);
        const size_t rs_bytes = (size_t) T * HC * sizeof(float);
        const size_t mx_bytes = (size_t) T * N * sizeof(float);
        const size_t q8_bytes = (size_t) T * GrContig::q8_stride;

        ok = cudaMemcpyAsync(ref_R, d_R_init, r_bytes, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
             cudaMemsetAsync(ref_lo, 0xFF, l_bytes, st) == cudaSuccess &&
             cudaMemsetAsync(ref_rs, 0xFF, rs_bytes, st) == cudaSuccess &&
             cudaMemsetAsync(ref_io, 0xFF, rs_bytes, st) == cudaSuccess &&
             cudaMemsetAsync(ref_mx, 0xFF, mx_bytes, st) == cudaSuccess &&
             cudaMemsetAsync(ref_q8, 0xFF, q8_bytes, st) == cudaSuccess;
        if (!ok) {
            fail_why = "ref setup failed";
            break;
        }
        const GrContig c_ref = build_contig(T, apply, use_inj, ref_use_q8, ref_R, ref_R, ref_xn,
                                            ref_lo, ref_rs, ref_io, ref_mx, ref_q8, d_cnt);
        launch_exact_v2_impl(c_ref, T, dev, st, nullptr, 0);
        if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
            fail_why = "ref launch failed at T=" + std::to_string(T);
            ok = false;
            break;
        }

        for (int fn = 0; ok && fn < 2; ++fn) {
            const bool fuse_norm = (fn != 0);
            for (int rep = 0; ok && rep < 2; ++rep) {
                const bool use_q8 = is_v7 ? (rep != 0) : (T != 1);
                const bool sep_rout = is_v7 && fuse_norm && (rep == 1) && (T <= 3) && apply;
                ok = cudaMemcpyAsync(tst_R, d_R_init, r_bytes, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
                     cudaMemsetAsync(tst_xn, 0xAA, r_bytes, st) == cudaSuccess &&
                     cudaMemsetAsync(tst_lo, 0xAA, l_bytes, st) == cudaSuccess &&
                     cudaMemsetAsync(tst_rs, 0xAA, rs_bytes, st) == cudaSuccess &&
                     cudaMemsetAsync(tst_io, 0xAA, rs_bytes, st) == cudaSuccess &&
                     cudaMemsetAsync(tst_mx, 0xAA, mx_bytes, st) == cudaSuccess &&
                     cudaMemsetAsync(tst_q8, 0xAA, q8_bytes, st) == cudaSuccess &&
                     cudaMemsetAsync(d_cnt, 0, q8_cnt_bytes, st) == cudaSuccess;
                if (!ok) {
                    fail_why = "tst setup failed";
                    break;
                }
                const GrContig c_tst = build_contig(T, apply, use_inj, use_q8,
                                                    sep_rout ? d_R_init : tst_R, tst_R, tst_xn,
                                                    tst_lo, tst_rs, tst_io, tst_mx, tst_q8, d_cnt);
                if (!launch_fn(c_tst, T, dev, st, nullptr, 0, fuse_norm) ||
                    cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
                    fail_why = std::string(log_tag) + " launch failed at T=" + std::to_string(T);
                    ok = false;
                    break;
                }
                ok = check_eq(ref_xn, tst_xn, r_bytes, "xn", T, fuse_norm, false) &&
                     check_eq(ref_lo, tst_lo, l_bytes, "lo", T, fuse_norm, false) &&
                     check_eq(ref_rs, tst_rs, rs_bytes, "rs", T, fuse_norm, false) &&
                     (!use_inj || check_eq(ref_io, tst_io, rs_bytes, "inject_out", T, fuse_norm, false)) &&
                     check_eq(ref_mx, tst_mx, mx_bytes, "mixed", T, fuse_norm, false) &&
                     (!apply || check_eq(ref_R, tst_R, r_bytes, "R_out", T, fuse_norm, false)) &&
                     (!use_q8 || check_eq(ref_q8, tst_q8, q8_bytes, "q8_mixed", T, fuse_norm, false));
            }
        }

        if (ok && (T == 1 || T == 4 || T == 8)) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            const GrContig c_g = build_contig(T, apply, use_inj, true, tst_R, tst_R, tst_xn,
                                              tst_lo, tst_rs, tst_io, tst_mx, tst_q8, d_cnt);
            ok = cudaMemcpyAsync(ref_R, d_R_init, r_bytes, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
                 cudaMemsetAsync(ref_q8, 0xFF, q8_bytes, st) == cudaSuccess;
            if (ok) {
                const GrContig c_rg = build_contig(T, apply, use_inj, true, ref_R, ref_R, ref_xn,
                                                   ref_lo, ref_rs, ref_io, ref_mx, ref_q8, d_cnt);
                launch_exact_v2_impl(c_rg, T, dev, st, nullptr, 0);
                ok = (cudaGetLastError() == cudaSuccess) && (cudaStreamSynchronize(st) == cudaSuccess);
            }
            if (ok && cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                const bool cap_ok = launch_fn(c_g, T, dev, st, nullptr, 0, true);
                if (cudaStreamEndCapture(st, &g) != cudaSuccess || !cap_ok || g == nullptr) {
                    ok = false;
                    fail_why = "graph capture failed";
                }
            } else if (ok) {
                ok = false;
                fail_why = "cudaStreamBeginCapture failed";
            }
            if (ok && cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) {
                ok = false;
                fail_why = "cudaGraphInstantiate failed";
            }
            for (int r = 0; ok && r < 2; ++r) {
                ok = cudaMemcpyAsync(tst_R, d_R_init, r_bytes, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
                     cudaMemsetAsync(tst_q8, 0x55, q8_bytes, st) == cudaSuccess &&
                     cudaGraphLaunch(ge, st) == cudaSuccess &&
                     cudaStreamSynchronize(st) == cudaSuccess;
                if (!ok) {
                    fail_why = "graph replay failed";
                    break;
                }
                ok = check_eq(ref_mx, tst_mx, mx_bytes, "mixed", T, true, true) &&
                     (!apply || check_eq(ref_R, tst_R, r_bytes, "R_out", T, true, true)) &&
                     check_eq(ref_q8, tst_q8, q8_bytes, "q8_mixed", T, true, true);
            }
            if (ge != nullptr) (void) cudaGraphExecDestroy(ge);
            if (g != nullptr) (void) cudaGraphDestroy(g);
            (void) cudaGetLastError();
        }
    }

    (void) cudaStreamSynchronize(st);
    erase_fn(dev, d_wd, d_wi, d_wu);
    (void) cudaStreamDestroy(st);
    (void) cudaFree(d_ws);
    (void) cudaDeviceSynchronize();
    (void) cudaGetLastError();

    if (ok) {
        ok_flag.store(1, std::memory_order_release);
        std::fprintf(stderr, "%s dev=%d 0-diff PASS\n", log_tag, dev);
        return true;
    }
    ok_flag.store(-1, std::memory_order_release);
    std::fprintf(stderr, "%s dev=%d FAIL (%s); falling back\n", log_tag, dev, fail_why.c_str());
    return false;
}

bool fused_gr_v7_prepare_and_selftest(int dev, const void* w_down, const void* w_inject, const void* w_up,
                                      int n_in, int d_in, int hc, int lr, void* stream) {
    if (!kHcV7ShapeOk || n_in != N || d_in != D || hc != HC || lr != LR || dev < 0 || dev >= 64) {
        return false;
    }
    V6DevRestore dev_guard(dev);
    cudaStream_t st_in = static_cast<cudaStream_t>(stream);
    const bool w64 = is_wave64_dev_id(dev);

    if (w_down != nullptr) {
        if (v7_ensure_down_repack(dev, static_cast<const uint16_t*>(w_down),
                                  static_cast<const uint16_t*>(w_inject), w64, st_in) == nullptr) {
            return false;
        }
    }
    if (w_up != nullptr) {
        if (v7_ensure_up_repack(dev, static_cast<const uint16_t*>(w_up), st_in) == nullptr) {
            return false;
        }
    }

    int verdict = g_hc_v7_ok[dev].load(std::memory_order_acquire);
    if (verdict != 0) {
        return verdict == 1;
    }

    std::lock_guard<std::mutex> init_lk(g_exact_init_mu);
    verdict = g_hc_v7_ok[dev].load(std::memory_order_acquire);
    if (verdict != 0) {
        return verdict == 1;
    }

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    bool in_cap = false;
    if (st_in != nullptr && cudaStreamIsCapturing(st_in, &cap) == cudaSuccess) {
        in_cap = (cap != cudaStreamCaptureStatusNone);
    } else {
        (void) cudaGetLastError();
    }

    if (!in_cap) {
        return v67_run_selftest_dev(dev, g_hc_v7_ok[dev], "[fused-gr-v7]", true, launch_v7, v7_erase_repack);
    }
    bool ok_res = false;
    std::thread th([&]() {
        ok_res = v67_run_selftest_dev(dev, g_hc_v7_ok[dev], "[fused-gr-v7]", true, launch_v7, v7_erase_repack);
    });
    th.join();
    return ok_res;
}

bool fused_gr_v6_prepare_and_selftest(int dev, const void* w_down, const void* w_inject, const void* w_up,
                                      int n_in, int d_in, int hc, int lr, void* stream) {
    if (!kHcV6ShapeOk || n_in != N || d_in != D || hc != HC || lr != LR || dev < 0 || dev >= 64) {
        return false;
    }
    if (hc_v7_wanted_dev(dev)) {
        if (fused_gr_v7_prepare_and_selftest(dev, w_down, w_inject, w_up, n_in, d_in, hc, lr, stream)) {
            return true;
        }
    }
    V6DevRestore dev_guard(dev);
    cudaStream_t st_in = static_cast<cudaStream_t>(stream);
    const bool w64 = is_wave64_dev_id(dev);

    if (w_down != nullptr) {
        if (v6_ensure_down_repack(dev, static_cast<const uint16_t*>(w_down),
                                  static_cast<const uint16_t*>(w_inject), w64, st_in) == nullptr) {
            return false;
        }
    }
    if (w_up != nullptr) {
        if (v6_ensure_up_repack(dev, static_cast<const uint16_t*>(w_up), st_in) == nullptr) {
            return false;
        }
    }
    if (v6_ensure_q8_cnt(dev, st_in) == nullptr) {
        return false;
    }

    int verdict = g_hc_v6_ok[dev].load(std::memory_order_acquire);
    if (verdict != 0) {
        return verdict == 1;
    }

    std::lock_guard<std::mutex> init_lk(g_exact_init_mu);
    verdict = g_hc_v6_ok[dev].load(std::memory_order_acquire);
    if (verdict != 0) {
        return verdict == 1;
    }

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st_in != nullptr && cudaStreamIsCapturing(st_in, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    (void) cudaGetLastError();

    return v67_run_selftest_dev(dev, g_hc_v6_ok[dev], "[fused-gr-v6]", false, launch_v6, v6_erase_repack);
}
#else
bool fused_gr_v7_prepare_and_selftest(int, const void*, const void*, const void*, int, int, int, int, void*) {
    return false;
}
bool fused_gr_v6_prepare_and_selftest(int, const void*, const void*, const void*, int, int, int, int, void*) {
    return false;
}
#endif
#else
void fused_gr_persist_init() {}
bool fused_gr_read_persist(const FusedGrArgs*, int, void*) { return false; }
bool fused_gr_v7_prepare_and_selftest(int, const void*, const void*, const void*, int, int, int, int, void*) {
    return false;
}
bool fused_gr_v6_prepare_and_selftest(int, const void*, const void*, const void*, int, int, int, int, void*) {
    return false;
}
#endif

}  // namespace strata::kernels



