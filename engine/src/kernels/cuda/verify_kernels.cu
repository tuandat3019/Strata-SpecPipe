// src/kernels/cuda/verify_kernels.cu - see include/strata/kernels/verify_kernels.hpp.
//
// The per-token arithmetic of every kernel here is transcribed from its single-token original (fused_gdn.cu,
// elementwise.cu) with the same operation order, so a verify window reproduces plain decode bit for bit.
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "s26_tsum.cuh"
#include "strata/core/bw_dense_defaults.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#define STRATA_Q81_FASTMATH_DIV 1   // #3948: the q8_1 stores divide as native_mmvq.cu (--use_fast_math) does, see q8_1_finite.hpp
#include "strata/kernels/q8_1_finite.hpp"   // #606: q8_1_ds
#include "strata/kernels/window_start.hpp"  // KVA: the draft layer's window floor
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/gfx_arch.hpp"   // #3264: the gfx12 test of the multi-block head ops
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <type_traits>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int S = 128;          // GDN state size
static_assert(S == strata::core::kCompiledGeometry.ssm_state_size, "verify_kernels is compiled for core/geometry.hpp");
constexpr int RG = 4;
constexpr int RPG = S / RG;

template <int O>
__device__ __forceinline__ int vk_dpp_xor(int x) {
#if defined(__gfx906__)
    if constexpr (O == 1) return __builtin_amdgcn_update_dpp(0, x, 0xB1, 0xf, 0xf, false);
    else if constexpr (O == 2) return __builtin_amdgcn_update_dpp(0, x, 0x4E, 0xf, 0xf, false);
    else if constexpr (O == 4) return __builtin_amdgcn_ds_swizzle(x, 0x101f);
    else if constexpr (O == 8) return __builtin_amdgcn_update_dpp(0, x, 0x128, 0xf, 0xf, false);
    else if constexpr (O == 16) return __builtin_amdgcn_ds_swizzle(x, 0x401f);
    else return __shfl_xor_sync(0xffffffffu, x, O, 32);
#elif defined(__HIPCC__)
    if constexpr (O == 16) return __builtin_amdgcn_permlanex16(0, x, 0x76543210, 0xfedcba98, false, false);
    else return __builtin_amdgcn_update_dpp(0, x, 0x160 | O, 0xf, 0xf, false);
#else
    return __shfl_xor_sync(0xffffffffu, x, O, 32);
#endif
}

template <int O>
__device__ __forceinline__ float vk_dpp_xor_f(float v) {
    return __int_as_float(vk_dpp_xor<O>(__float_as_int(v)));
}

__device__ __forceinline__ float gdn_wsum32(float v) {
#if defined(__gfx906__)
    v += vk_dpp_xor_f<16>(v);
    v += vk_dpp_xor_f<8>(v);
    v += vk_dpp_xor_f<4>(v);
    v += vk_dpp_xor_f<2>(v);
    v += vk_dpp_xor_f<1>(v);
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

__device__ __forceinline__ float gdn_wsum32_exact(float v) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    v += vk_dpp_xor_f<16>(v);
    v += vk_dpp_xor_f<8>(v);
    v += vk_dpp_xor_f<4>(v);
    v += vk_dpp_xor_f<2>(v);
    v += vk_dpp_xor_f<1>(v);
    return v;
}

__device__ __forceinline__ float gdn_wmax32(float v) {
    v = fmaxf(v, vk_dpp_xor_f<16>(v));
    v = fmaxf(v, vk_dpp_xor_f<8>(v));
    v = fmaxf(v, vk_dpp_xor_f<4>(v));
    v = fmaxf(v, vk_dpp_xor_f<2>(v));
    v = fmaxf(v, vk_dpp_xor_f<1>(v));
    return v;
}

[[maybe_unused]] __device__ __forceinline__ float gdn_wsum64(float v) {
#if defined(__gfx906__)
    v = gdn_wsum32(v);
    v += __shfl_xor(v, 32, 64);
#else
    v = gdn_wsum32(v);
#endif
    return v;
}

bool is_wave64_dev() {
#if !defined(__HIPCC__)
    return false;
#else
    static std::atomic<int> per_dev[64]{};   // 0 unknown, 1 wave32, 2 wave64
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int s = per_dev[dev].load(std::memory_order_relaxed);
    if (s == 0) {
        int ws = 0;
        const bool ok = hipDeviceGetAttribute(&ws, hipDeviceAttributeWarpSize, dev) == hipSuccess;
        if (!ok) (void) cudaGetLastError();
        s = (ok && ws == 64) ? 2 : 1;
        per_dev[dev].store(s, std::memory_order_relaxed);
    }
    return s == 2;
#endif
}

bool ab_w64_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GDN_AB_W64");
        return v == nullptr || *v == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

bool gdn_w1_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GDN_W1");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

bool gdn_fuse_norm_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GDN_FUSE_NORM");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

[[maybe_unused]] bool router_topk_fast_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ROUTER_TOPK_FAST");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

[[maybe_unused]] bool vk_dpp_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_VK_DPP");
        return v == nullptr || *v == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

[[maybe_unused]] bool router_fused_v2_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ROUTER_FUSED_V2");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

[[maybe_unused]] bool gdn_step_v2_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GDN_STEP_V2");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

[[maybe_unused]] int gdn_step_v3_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_GDN_STEP_V3");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
    }();
    return mode;
}

[[maybe_unused]] int gdn_step_v3_w64_mode() {
    static const int mode = [] {
        if (const char* v = std::getenv("STRATA_GDN_STEP_V3_W64"); v != nullptr && v[0] != '\0') return std::atoi(v);
        if (const char* v = std::getenv("STRATA_GDN_STEP_V3"); v != nullptr && v[0] != '\0') return std::atoi(v);
        return 0;
    }();
    return mode;
}

[[maybe_unused]] int gdn_step_v3_w32_mode() {
    static const int mode = [] {
        if (const char* v = std::getenv("STRATA_GDN_STEP_V3_W32"); v != nullptr && v[0] != '\0') return std::atoi(v);
        if (const char* v = std::getenv("STRATA_GDN_STEP_V3"); v != nullptr && v[0] != '\0') return std::atoi(v);
        return 0;
    }();
    return mode;
}

[[maybe_unused]] bool gdn_ab_64blk_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GDN_AB_64BLK");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

[[maybe_unused]] bool gdn_convab_1d_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GDN_CONVAB_1D");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

[[maybe_unused]] bool router_fused_v3_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ROUTER_FUSED_V3");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

[[maybe_unused]] bool router_w64_v4_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ROUTER_W64_V4");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

[[maybe_unused]] bool router_w32_64cta_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ROUTER_W32_64CTA");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

[[maybe_unused]] bool router_w32_v4_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ROUTER_W32_V4");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

[[maybe_unused]] bool coherent_spin_backoff_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_COHERENT_SPIN_BACKOFF");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

[[maybe_unused]] bool vk_selftest_auto_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_VK_SELFTEST");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

[[maybe_unused]] void maybe_run_vk_selftest_once(void* stream) {
    if (!vk_selftest_auto_on()) return;
    static thread_local bool in_selftest = false;
    if (in_selftest) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return; }
    static std::mutex mu;
    static bool tested[64]{};
    static bool failed[64]{};
    std::lock_guard<std::mutex> lock(mu);
    if (tested[dev]) {
        if (failed[dev]) std::exit(1);
        return;
    }
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (stream != nullptr &&
        cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &cap_st) == cudaSuccess &&
        cap_st != cudaStreamCaptureStatusNone) {
        return;
    }
    in_selftest = true;
    const bool ok = verify_kernels_selftest(false);
    in_selftest = false;
    tested[dev] = true;
    failed[dev] = !ok;
    if (!ok) {
        std::fprintf(stderr, "verify_kernels_selftest failed on device %d\n", dev);
        std::exit(1);
    }
}

#if defined(__HIP_DEVICE_COMPILE__)
#define STRATA_VK_GLOBAL_AS __attribute__((address_space(1)))
#else
#define STRATA_VK_GLOBAL_AS
#endif

template <typename T>
__device__ __forceinline__ const STRATA_VK_GLOBAL_AS T* vk_readfirstlane_cptr(const T* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uintptr_t u = reinterpret_cast<uintptr_t>(p);
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u))));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u >> 32))));
    return (const STRATA_VK_GLOBAL_AS T*) (uintptr_t) ((static_cast<uint64_t>(hi) << 32) | lo);
#else
    return p;
#endif
}

template <typename T>
__device__ __forceinline__ STRATA_VK_GLOBAL_AS T* vk_readfirstlane_ptr(T* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uintptr_t u = reinterpret_cast<uintptr_t>(p);
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u))));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u >> 32))));
    return (STRATA_VK_GLOBAL_AS T*) (uintptr_t) ((static_cast<uint64_t>(hi) << 32) | lo);
#else
    return p;
#endif
}

#if defined(__HIP_DEVICE_COMPILE__)
template <typename T>
__device__ __forceinline__ const STRATA_VK_GLOBAL_AS T* vk_readfirstlane_cptr(const STRATA_VK_GLOBAL_AS T* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uintptr_t u = (uintptr_t) p;
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u))));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u >> 32))));
    return (const STRATA_VK_GLOBAL_AS T*) (uintptr_t) ((static_cast<uint64_t>(hi) << 32) | lo);
#else
    return p;
#endif
}

template <typename T>
__device__ __forceinline__ STRATA_VK_GLOBAL_AS T* vk_readfirstlane_ptr(STRATA_VK_GLOBAL_AS T* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uintptr_t u = (uintptr_t) p;
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u))));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u >> 32))));
    return (STRATA_VK_GLOBAL_AS T*) (uintptr_t) ((static_cast<uint64_t>(hi) << 32) | lo);
#else
    return p;
#endif
}
#endif

__device__ __forceinline__ uint4 vk_nt_load_u4(const STRATA_VK_GLOBAL_AS uint4* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    typedef uint32_t vk_u32x4_t __attribute__((ext_vector_type(4), aligned(16)));
    const vk_u32x4_t v = __builtin_nontemporal_load(reinterpret_cast<const STRATA_VK_GLOBAL_AS vk_u32x4_t*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
#elif defined(__HIPCC__)
    typedef uint32_t vk_u32x4_t __attribute__((ext_vector_type(4), aligned(16)));
    const vk_u32x4_t v = *reinterpret_cast<const STRATA_VK_GLOBAL_AS vk_u32x4_t*>(p);
    return make_uint4(v.x, v.y, v.z, v.w);
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint4 vk_ca_load_u4(const STRATA_VK_GLOBAL_AS uint4* p) {
#if defined(__HIPCC__)
    typedef uint32_t vk_u32x4_t __attribute__((ext_vector_type(4), aligned(16)));
    const vk_u32x4_t v = *reinterpret_cast<const STRATA_VK_GLOBAL_AS vk_u32x4_t*>(p);
    return make_uint4(v.x, v.y, v.z, v.w);
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ float4 vk_ca_load_f4(const STRATA_VK_GLOBAL_AS float4* p) {
#if defined(__HIPCC__)
    typedef float vk_f32x4_t __attribute__((ext_vector_type(4), aligned(16)));
    const vk_f32x4_t v = *reinterpret_cast<const STRATA_VK_GLOBAL_AS vk_f32x4_t*>(p);
    return make_float4(v.x, v.y, v.z, v.w);
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ float* vk_select_bank_mut(
        float* b0, void* b1, const int32_t* bank_sel_d, int idx) {
    if (b1 != nullptr && bank_sel_d != nullptr &&
        static_cast<const volatile int32_t*>(bank_sel_d)[idx] == 1) {
        return static_cast<float*>(b1);
    }
    return b0;
}

__device__ __forceinline__ const float* vk_select_bank_const(
        const float* b0, const void* b1, const int32_t* bank_sel_d, int idx) {
    if (b1 != nullptr && bank_sel_d != nullptr &&
        static_cast<const volatile int32_t*>(bank_sel_d)[idx] == 1) {
        return static_cast<const float*>(b1);
    }
    return b0;
}

__device__ __forceinline__ float vk_broadcast0_f(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(v)));
#else
    return __shfl_sync(0xffffffffu, v, 0, 32);
#endif
}

__device__ __forceinline__ float vk_w64_xor16_f(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401f));
#else
    return vk_dpp_xor_f<16>(v);
#endif
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

// `commit` (one token): the history then keeps it - [hist1, hist2, x_0], each thread its channel's, after reading them
__device__ __forceinline__ void gdn_conv_l2_body(const int bx, const int by, float* hist, const float* __restrict__ qkv,
                                                              const float* __restrict__ w, float* __restrict__ h,
                                                              int C, int qk_heads, float eps, int t_begin, bool commit,
                                                              const int32_t* __restrict__ t_main_d = nullptr) {
    __shared__ float part[S / 32];
    const int t = t_begin + by;
    const int c = bx * S + threadIdx.x;
    const int tm = (t_main_d != nullptr) ? *t_main_d : (t + 1);
    const int t_eff = (t >= tm) ? 0 : t;
    // the window of token t: [hist0, hist1, hist2, x_0, ..., x_t], its last four entries (t >= tm reads pre-window hist)
    float win[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = t_eff + j;          // index into [hist(3) | x...]
        win[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    const float v0 = win[0], v1 = win[1], v2 = win[2], x = qkv[(size_t) t * C + c];
    if (commit && t < tm) {
        hist[c * 3] = v1;
        hist[c * 3 + 1] = v2;
        hist[c * 3 + 2] = x;
    }
    float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    float y = sum / (1.0f + __expf(-sum));
    if ((int) bx < qk_heads) {
        const float sq = gdn_wsum32(y * y);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) t * C + c] = y;
}

__global__ void __launch_bounds__(S) gdn_conv_l2_multi_kernel(float* hist, const float* __restrict__ qkv,
                                                              const float* __restrict__ w, float* __restrict__ h,
                                                              int C, int qk_heads, float eps, int t_begin, bool commit,
                                                              void* conv_b1 = nullptr, const int32_t* bank_sel_d = nullptr,
                                                              const int32_t* t_main_d = nullptr) {
    hist = vk_select_bank_mut(hist, conv_b1, bank_sel_d, 0);
    gdn_conv_l2_body(blockIdx.x, blockIdx.y, hist, qkv, w, h, C, qk_heads, eps, t_begin, commit, t_main_d);
}

__global__ void __launch_bounds__(S) gdn_conv_l2_groups_kernel(GdnConvGroups groups, const float* qkv,
                                                               const float* w, float* h, int C, int qk_heads,
                                                               float eps, bool commit) {
    const int g = (int) blockIdx.y, t = (int) blockIdx.z;
    if (t >= groups.ntok[g]) return;
    const size_t off = (size_t) groups.first[g] * C;
    gdn_conv_l2_body(blockIdx.x, t, groups.conv[g], qkv + off, w, h + off, C, qk_heads, eps, 0, commit);
}

__global__ void gdn_conv_commit_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int C,
                                       const int32_t* __restrict__ n_keep, void* conv_b1 = nullptr,
                                       const int32_t* bank_sel_d = nullptr) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float* hist_src = vk_select_bank_const(hist, conv_b1, bank_sel_d, 0);
    float* hist_dst = vk_select_bank_mut(hist, conv_b1, bank_sel_d, 1);
    const int n = *n_keep;
    if (n <= 0) {
        if (hist_dst != hist_src) {
            hist_dst[c * 3] = hist_src[c * 3];
            hist_dst[c * 3 + 1] = hist_src[c * 3 + 1];
            hist_dst[c * 3 + 2] = hist_src[c * 3 + 2];
        }
        return;
    }
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;          // the last three of [hist(3) | x_0..x_{n-1}]
        seq[j] = src < 3 ? hist_src[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    hist_dst[c * 3] = seq[0];
    hist_dst[c * 3 + 1] = seq[1];
    hist_dst[c * 3 + 2] = seq[2];
}

__device__ __forceinline__ void gdn_ab_pass_tok(float w0, float w1, float w2, float w3, float w4f, float w5, float w6,
                                                float w7, const float* __restrict__ x, int j, int n, int t, float& acc_k) {
    const float* xt = x + (size_t) t * n;
    const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
    const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
    float a = acc_k;
    a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
    a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
    a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
    a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
    acc_k = a;
}

template <int MAX_T, bool EXACT_T, bool W64_ROW, int ACC_N, int TOK_STRIDE = (W64_ROW ? 2 : 1), bool LOW_VGPR = false>
__device__ __forceinline__ void gdn_ab_pass(const uint4* __restrict__ w4, const float* __restrict__ x,
                                            int j, int n, int T, int half, float (&acc)[ACC_N]) {
    const uint4 wv = __ldg(w4 + j);
    const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
    const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
    const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
    const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
    if constexpr (LOW_VGPR) {
#pragma unroll 2
        for (int k = 0; k < ACC_N; ++k) {
            const int t = W64_ROW ? (TOK_STRIDE * k + half) : k;
            if constexpr (W64_ROW) {
                if constexpr (EXACT_T) {
                    if constexpr (MAX_T > TOK_STRIDE && (MAX_T % TOK_STRIDE) != 0) {
                        if (t >= MAX_T) break;
                    }
                } else {
                    if (t >= T) break;
                }
            } else {
                if constexpr (!EXACT_T) {
                    if (t >= T) break;
                }
            }
            gdn_ab_pass_tok(w0, w1, w2, w3, w4f, w5, w6, w7, x, j, n, t, acc[k]);
        }
    } else {
#pragma unroll
        for (int k = 0; k < ACC_N; ++k) {
            const int t = W64_ROW ? (TOK_STRIDE * k + half) : k;
            if constexpr (W64_ROW) {
                if constexpr (EXACT_T) {
                    if constexpr (MAX_T > TOK_STRIDE && (MAX_T % TOK_STRIDE) != 0) {
                        if (t >= MAX_T) break;
                    }
                } else {
                    if (t >= T) break;
                }
            } else {
                if constexpr (!EXACT_T) {
                    if (t >= T) break;
                }
            }
            gdn_ab_pass_tok(w0, w1, w2, w3, w4f, w5, w6, w7, x, j, n, t, acc[k]);
        }
    }
}

// `fast` of gdn_ab_body: bit 0 = STRATA_SMALL_UNR bit 1 (gdn_ab_fast).  The q4_lite 2048-wide read (STRATA_Q4_OPT) takes it on CUDA, as before.  A
// HIP q4_lite build compiles it only for the STRATA_RDNA23 cards: there it also needs bit 1 (2), which gdn_ab_fast sets when q4_opt_enabled(), so
// every other AMD card reads a 2048-wide row as a build without the macro did.
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
#define STRATA_GDN_AB_Q4W(fast) (((fast) & 2) != 0)
#else
#define STRATA_GDN_AB_Q4W(fast) ((fast) != 0)
#endif

template <int MAX_T = kVerifyNarrowT, bool EXACT_T = false, bool W64_ROW = false,
          bool LOW_VGPR = false, int TOK_STRIDE = (W64_ROW ? 2 : 1)>
__device__ __forceinline__ void gdn_ab_body(const int bx, const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                          const uint16_t* __restrict__ wb,
                                                          const float* __restrict__ dt,
                                                          const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                          float* __restrict__ beta, int n, int h_v, int T, int fast = 0) {
    constexpr int STEP = 32;
    const int row = W64_ROW ? bx : (bx * 2 + (threadIdx.x >> 5));
    const int half = W64_ROW ? (threadIdx.x >> 5) : 0;
    const int lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    if constexpr (W64_ROW) {
        if (half >= T) return;
    }
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    constexpr int ACC_N = W64_ROW ? ((MAX_T + TOK_STRIDE - 1) / TOK_STRIDE) : MAX_T;
    float acc[ACC_N];
#pragma unroll
    for (int k = 0; k < ACC_N; ++k) acc[k] = 0.0f;
#ifdef STRATA_Q4_OPT   // qwen4-opt: the q4_lite width (2048, eight passes on wave32; Wave64 splits tokens across halves), the same FMAs in the same order as the loop below
    if (STRATA_GDN_AB_Q4W(fast) && n == 2048) {
        if constexpr (LOW_VGPR) {
#pragma unroll 2
            for (int jj = 0; jj < 256 / STEP; ++jj)
                gdn_ab_pass<MAX_T, EXACT_T, W64_ROW, ACC_N, TOK_STRIDE, true>(w4, x, lane + STEP * jj, n, T, half, acc);
        } else {
#pragma unroll
            for (int jj = 0; jj < 256 / STEP; ++jj)
                gdn_ab_pass<MAX_T, EXACT_T, W64_ROW, ACC_N, TOK_STRIDE, false>(w4, x, lane + STEP * jj, n, T, half, acc);
        }
    } else
#endif
    if (fast != 0 && n == 2560) {
        // BW-DENSE (STRATA_SMALL_UNR bit 1): the same ten passes (j = lane + 32 jj, all < n / 8 = 320) with a constant trip count, so the
        // compiler can issue the weight and activation loads of several passes before the first FMA chain; the same FMAs in the same
        // order (pass ascending, token inside): bitwise the loop below.
        if constexpr (LOW_VGPR) {
#pragma unroll 2
            for (int jj = 0; jj < 320 / STEP; ++jj)
                gdn_ab_pass<MAX_T, EXACT_T, W64_ROW, ACC_N, TOK_STRIDE, true>(w4, x, lane + STEP * jj, n, T, half, acc);
        } else {
#pragma unroll
            for (int jj = 0; jj < 320 / STEP; ++jj)
                gdn_ab_pass<MAX_T, EXACT_T, W64_ROW, ACC_N, TOK_STRIDE, false>(w4, x, lane + STEP * jj, n, T, half, acc);
        }
    } else {
        for (int j = lane; j < n / 8; j += STEP)
            gdn_ab_pass<MAX_T, EXACT_T, W64_ROW, ACC_N, TOK_STRIDE, LOW_VGPR>(w4, x, j, n, T, half, acc);
    }
#pragma unroll
    for (int k = 0; k < ACC_N; ++k) {
        const int t = W64_ROW ? (TOK_STRIDE * k + half) : k;
        if constexpr (W64_ROW) {
            if constexpr (EXACT_T) {
                if constexpr (MAX_T > TOK_STRIDE && (MAX_T % TOK_STRIDE) != 0) {
                    if (t >= MAX_T) break;
                }
            } else {
                if (t >= T) break;
            }
        } else {
            if constexpr (!EXACT_T) {
                if (t >= T) break;
            }
        }
        const float a = gdn_wsum32(acc[k]);
        if (lane != 0) continue;
        if (is_beta) {
            beta[(size_t) t * h_v + r] = 1.0f / (1.0f + __expf(-a));
        } else {
            const float v = a + dt[r];
            const float sp = v > 20.0f ? v : log1pf(__expf(v));
            gate[(size_t) t * h_v + r] = sp * ssm_a[r];
        }
    }
}

template <int MAX_T = kVerifyNarrowT, bool EXACT_T = false, bool W64_ROW = false,
          bool LOW_VGPR = false, int TOK_STRIDE = (W64_ROW ? 2 : 1)>
__global__ void __launch_bounds__(W64_ROW ? (32 * TOK_STRIDE) : 64) gdn_ab_multi_kernel(
        const float* __restrict__ x, const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
        const float* __restrict__ dt, const float* __restrict__ ssm_a, float* __restrict__ gate,
        float* __restrict__ beta, int n, int h_v, int T, int fast) {
    gdn_ab_body<MAX_T, EXACT_T, W64_ROW, LOW_VGPR, TOK_STRIDE>(
        blockIdx.x, x, wa, wb, dt, ssm_a, gate, beta, n, h_v, T, fast);
}

// Wide tiled-8 GDN alpha/beta kernel: blockIdx.y covers 8-token tiles -> ZERO register spill, 48*ceil(T/8) CTAs on all SMs!
__global__ void __launch_bounds__(64) gdn_ab_tiled8_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                           const uint16_t* __restrict__ wb,
                                                           const float* __restrict__ dt,
                                                           const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                           float* __restrict__ beta, int n, int h_v, int T, int fast) {
    const int t0 = (int) blockIdx.y * 8;
    const int nt = min(8, T - t0);
    if (nt <= 0) return;
    gdn_ab_body<8, false>((int) blockIdx.x, x + (size_t) t0 * n, wa, wb, dt, ssm_a,
                          gate + (size_t) t0 * h_v, beta + (size_t) t0 * h_v, n, h_v, nt, fast);
}

// 143-amdk (STRATA_FUSE_CONVAB): the conv + L2 norm and the a/b projections in ONE launch.  They read different inputs (the qkv
// projection and the layer input) and write different outputs, so they only share a node: blocks [0, conv) run the conv body,
// the following blocks (token row 0 only) the a/b body, each exactly as its own kernel.
template <int MAX_T, bool EXACT_T, bool W64_ROW = false, bool LOW_VGPR = false>
__global__ void __launch_bounds__(S) gdn_conv_ab_kernel(int conv_blocks, float* hist, const float* __restrict__ qkv,
                                                        const float* __restrict__ w, float* __restrict__ h, int C, int qk_heads,
                                                        float eps, int t_begin, bool commit, const float* __restrict__ x,
                                                        const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
                                                        const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                                        float* __restrict__ gate, float* __restrict__ beta, int n, int h_v, int T,
                                                        int fast, void* conv_b1 = nullptr, const int32_t* bank_sel_d = nullptr,
                                                        const int32_t* t_main_d = nullptr) {
    const int ab_blocks = W64_ROW ? (2 * h_v) : ((2 * h_v + 1) / 2);   // the a/b blocks first: their dot chain is the longer one, so it starts with the first wave
    if ((int) blockIdx.x >= ab_blocks) {
        hist = vk_select_bank_mut(hist, conv_b1, bank_sel_d, 0);
        gdn_conv_l2_body((int) blockIdx.x - ab_blocks, (int) blockIdx.y, hist, qkv, w, h, C, qk_heads, eps, t_begin, commit, t_main_d);
    } else if (blockIdx.y == 0 && threadIdx.x < 64) {
        gdn_ab_body<MAX_T, EXACT_T, W64_ROW, LOW_VGPR>((int) blockIdx.x, x, wa, wb, dt, ssm_a, gate, beta, n, h_v, T, fast);
    }
}

// STRATA_GDN_AB_64BLK (gfx906 / wave64): 64 blocks (2 * h_v, 1 row/block, 64 threads = 1 Wave64) splitting K=2048 across
// the two 32-lane halves (half 0 = passes 0..3, half 1 = passes 4..7), pipelined across T tokens with w4 kept in registers
// so every token preserves the exact sequential 8-pass FMA and 32-lane reduction order (strict 0-ULP parity).
__device__ __forceinline__ void gdn_ab_64blk_w64_body(
    const int bx, const float* __restrict__ x, const uint16_t* __restrict__ wa,
    const uint16_t* __restrict__ wb, const float* __restrict__ dt,
    const float* __restrict__ ssm_a, float* __restrict__ gate,
    float* __restrict__ beta, int n, int h_v, int T) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    const int row = bx;
    if (row >= 2 * h_v) return;
    const int lane64 = (int) threadIdx.x;
    const int half = lane64 >> 5;
    const int l32 = lane64 & 31;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? (row - h_v) : row;
    const uint16_t* const w_row = (is_beta ? wb : wa) + (size_t) r * n;
    const STRATA_VK_GLOBAL_AS uint4* const w4 = vk_readfirstlane_cptr(reinterpret_cast<const uint4*>(w_row));
    uint4 wv[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        wv[p] = vk_nt_load_u4(w4 + (half * 4 + p) * 32 + l32);
    }
    const float dt_r = is_beta ? 0.0f : *vk_readfirstlane_cptr(dt + r);
    const float sa_r = is_beta ? 0.0f : *vk_readfirstlane_cptr(ssm_a + r);
    const STRATA_VK_GLOBAL_AS float* const x_base = vk_readfirstlane_cptr(x);
    float prev_h0_acc = 0.0f;
    for (int step = 0; step <= T; ++step) {
        const int t_tok = (half == 0) ? step : (step - 1);
        const bool active = (half == 0) ? (step < T) : (step > 0);
        float acc = (half == 0) ? 0.0f : prev_h0_acc;
        if (active) {
            const uint32_t x_off = (uint32_t) t_tok * (uint32_t) n;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t j = (uint32_t) ((half * 4 + p) * 32 + l32);
                const uint4 wq = wv[p];
                const float w0 = __uint_as_float(wq.x << 16), w1 = __uint_as_float(wq.x & 0xffff0000u);
                const float w2 = __uint_as_float(wq.y << 16), w3 = __uint_as_float(wq.y & 0xffff0000u);
                const float w4f = __uint_as_float(wq.z << 16), w5 = __uint_as_float(wq.z & 0xffff0000u);
                const float w6 = __uint_as_float(wq.w << 16), w7 = __uint_as_float(wq.w & 0xffff0000u);
                const uint32_t elem = x_off + j * 8u;
                const float4 xa = *reinterpret_cast<const STRATA_VK_GLOBAL_AS float4*>(x_base + elem);
                const float4 xb = *reinterpret_cast<const STRATA_VK_GLOBAL_AS float4*>(x_base + elem + 4u);
                float a = acc;
                a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
                a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                acc = a;
            }
        }
        const float from_h0 = __shfl_xor(acc, 32, 64);
        const float sum32 = gdn_wsum32(acc);
        if (half == 1 && l32 == 0 && step > 0) {
            if (is_beta) {
                beta[(size_t) (step - 1) * h_v + r] = 1.0f / (1.0f + __expf(-sum32));
            } else {
                const float v = sum32 + dt_r;
                const float sp = v > 20.0f ? v : log1pf(__expf(v));
                gate[(size_t) (step - 1) * h_v + r] = sp * sa_r;
            }
        }
        prev_h0_acc = from_h0;
    }
#else
    (void) bx; (void) x; (void) wa; (void) wb; (void) dt; (void) ssm_a;
    (void) gate; (void) beta; (void) n; (void) h_v; (void) T;
#endif
}

#if defined(__gfx906__) || defined(__GFX9__)
__global__ void __launch_bounds__(64, 12) gdn_ab_64blk_w64_kernel(
#else
__global__ void __launch_bounds__(64) gdn_ab_64blk_w64_kernel(
#endif
        const float* __restrict__ x, const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
        const float* __restrict__ dt, const float* __restrict__ ssm_a, float* __restrict__ gate,
        float* __restrict__ beta, int n, int h_v, int T) {
    gdn_ab_64blk_w64_body((int) blockIdx.x, x, wa, wb, dt, ssm_a, gate, beta, n, h_v, T);
}

__global__ void __launch_bounds__(S) gdn_conv_ab_64blk_w64_kernel(
        int conv_blocks, float* hist, const float* __restrict__ qkv,
        const float* __restrict__ w, float* __restrict__ h, int C, int qk_heads,
        float eps, int t_begin, bool commit, const float* __restrict__ x,
        const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
        const float* __restrict__ dt, const float* __restrict__ ssm_a,
        float* __restrict__ gate, float* __restrict__ beta, int n, int h_v, int T,
        void* conv_b1 = nullptr, const int32_t* bank_sel_d = nullptr,
        const int32_t* t_main_d = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    const int ab_blocks = 2 * h_v;
    const int bx = (int) blockIdx.x;
    if (bx < ab_blocks) {
        if ((int) threadIdx.x < 64) {
            gdn_ab_64blk_w64_body(bx, x, wa, wb, dt, ssm_a, gate, beta, n, h_v, T);
        }
    } else {
        const int idx = bx - ab_blocks;
        const int by = idx / conv_blocks;
        const int cbx = idx - by * conv_blocks;
        hist = vk_select_bank_mut(hist, conv_b1, bank_sel_d, 0);
        gdn_conv_l2_body(cbx, by, hist, qkv, w, h, C, qk_heads, eps, t_begin, commit, t_main_d);
    }
#else
    (void) conv_blocks; (void) hist; (void) qkv; (void) w; (void) h; (void) C; (void) qk_heads;
    (void) eps; (void) t_begin; (void) commit; (void) x; (void) wa; (void) wb; (void) dt;
    (void) ssm_a; (void) gate; (void) beta; (void) n; (void) h_v; (void) T;
    (void) conv_b1; (void) bank_sel_d; (void) t_main_d;
#endif
}

// STRATA_GDN_CONVAB_1D (gfx1030 / wave32): 1D grid (ab_blocks + conv_blocks * T) eliminating T-stride waste,
// <= 64 VGPR (0 private scratch), software-pipelined jj, and slc=0 cached loads on wa/wb.
template <int MAX_T, bool EXACT_T, bool NT_W>
__device__ __forceinline__ void gdn_ab_1d_pass(const STRATA_VK_GLOBAL_AS uint4* __restrict__ w4,
                                               const float* __restrict__ x, int j, int n, int T,
                                               float (&acc)[MAX_T]) {
    const uint4 wv = NT_W ? vk_nt_load_u4(w4 + j) : vk_ca_load_u4(w4 + j);
    const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
    const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
    const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
    const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if constexpr (!EXACT_T) {
            if (k >= T) break;
        }
        gdn_ab_pass_tok(w0, w1, w2, w3, w4f, w5, w6, w7, x, j, n, k, acc[k]);
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(acc[k]));
#endif
    }
}

template <int MAX_T, bool EXACT_T, bool NT_W, int N_CHUNKS>
__device__ __forceinline__ void gdn_ab_1d_run_chunks(const STRATA_VK_GLOBAL_AS uint4* __restrict__ w4,
                                                     const STRATA_VK_GLOBAL_AS float* __restrict__ x_base,
                                                     int lane, int n, int T, float (&acc)[MAX_T]) {
    constexpr int STEP = 32;
    auto load_w = [&](int j) -> uint4 {
        return NT_W ? vk_nt_load_u4(w4 + j) : vk_ca_load_u4(w4 + j);
    };
    auto load_x_pair = [&](int j, int k, float4& xa, float4& xb) {
        const STRATA_VK_GLOBAL_AS float* xt = x_base + (size_t) k * n + j * 8;
        xa = vk_ca_load_f4(reinterpret_cast<const STRATA_VK_GLOBAL_AS float4*>(xt));
        xb = vk_ca_load_f4(reinterpret_cast<const STRATA_VK_GLOBAL_AS float4*>(xt + 4));
    };
    uint4 wv = load_w(lane);
    float4 xa, xb;
    load_x_pair(lane, 0, xa, xb);
#pragma unroll 2
    for (int jj = 0; jj < N_CHUNKS; ++jj) {
        const int j = lane + STEP * jj;
        uint4 next_wv{};
        if (jj + 1 < N_CHUNKS) next_wv = load_w(j + STEP);
        float4 next_xa0{}, next_xb0{};
        if constexpr (MAX_T == 1) {
            if (jj + 1 < N_CHUNKS) load_x_pair(j + STEP, 0, next_xa0, next_xb0);
        }
        const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
        const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
        const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if constexpr (!EXACT_T) {
                if (k >= T) break;
            }
            float4 nxa{}, nxb{};
            if constexpr (MAX_T > 1) {
                const bool has_next_k = (k + 1 < MAX_T) && (EXACT_T || (k + 1 < T));
                if (has_next_k) {
                    load_x_pair(j, k + 1, nxa, nxb);
                } else if (jj + 1 < N_CHUNKS) {
                    load_x_pair(j + STEP, 0, nxa, nxb);
                }
            }
            float a = acc[k];
            a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
            a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
            a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
            a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
            acc[k] = a;
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(acc[k]));
#endif
            if constexpr (MAX_T > 1) {
                xa = nxa;
                xb = nxb;
            }
        }
        if (jj + 1 < N_CHUNKS) {
            wv = next_wv;
            if constexpr (MAX_T == 1) {
                xa = next_xa0;
                xb = next_xb0;
            }
        }
    }
}

template <int MAX_T, bool EXACT_T, bool NT_W>
__device__ __forceinline__ void gdn_ab_1d_body(const int bx, const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                               const uint16_t* __restrict__ wb, const float* __restrict__ dt,
                                               const float* __restrict__ ssm_a, float* __restrict__ gate,
                                               float* __restrict__ beta, int n, int h_v, int T, int fast) {
    constexpr int STEP = 32;
    const int row = bx * 2 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const STRATA_VK_GLOBAL_AS uint4* w4 = vk_readfirstlane_cptr(
        reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n));
    const STRATA_VK_GLOBAL_AS float* x_base = vk_readfirstlane_cptr(x);
    float acc[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
#ifdef STRATA_Q4_OPT
    if (fast != 0 && n == 2048) {
        gdn_ab_1d_run_chunks<MAX_T, EXACT_T, NT_W, 256 / STEP>(w4, x_base, lane, n, T, acc);
    } else
#endif
    if (fast != 0 && n == 2560) {
        gdn_ab_1d_run_chunks<MAX_T, EXACT_T, NT_W, 320 / STEP>(w4, x_base, lane, n, T, acc);
    } else {
        for (int j = lane; j < n / 8; j += STEP) {
            gdn_ab_1d_pass<MAX_T, EXACT_T, NT_W>(w4, x, j, n, T, acc);
        }
    }
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if constexpr (!EXACT_T) {
            if (k >= T) break;
        }
        const float a = gdn_wsum32(acc[k]);
        if (lane != 0) continue;
        if (is_beta) {
            beta[(size_t) k * h_v + r] = 1.0f / (1.0f + __expf(-a));
        } else {
            const float v = a + dt[r];
            const float sp = v > 20.0f ? v : log1pf(__expf(v));
            gate[(size_t) k * h_v + r] = sp * ssm_a[r];
        }
    }
}

template <int MAX_T, bool EXACT_T, bool NT_W>
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
__global__ void __launch_bounds__(S) gdn_conv_ab_1d_kernel(
#else
__global__ void __launch_bounds__(S, 8) gdn_conv_ab_1d_kernel(
#endif
        int conv_blocks, float* hist, const float* __restrict__ qkv,
        const float* __restrict__ w, float* __restrict__ h, int C, int qk_heads,
        float eps, int t_begin, bool commit, const float* __restrict__ x,
        const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
        const float* __restrict__ dt, const float* __restrict__ ssm_a,
        float* __restrict__ gate, float* __restrict__ beta, int n, int h_v, int T,
        int fast, void* conv_b1 = nullptr, const int32_t* bank_sel_d = nullptr,
        const int32_t* t_main_d = nullptr, uint32_t conv_mul = 0u, uint32_t conv_shift = 0u) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) conv_blocks; (void) hist; (void) qkv; (void) w; (void) h; (void) C; (void) qk_heads;
    (void) eps; (void) t_begin; (void) commit; (void) x; (void) wa; (void) wb; (void) dt;
    (void) ssm_a; (void) gate; (void) beta; (void) n; (void) h_v; (void) T; (void) fast;
    (void) conv_b1; (void) bank_sel_d; (void) t_main_d; (void) conv_mul; (void) conv_shift;
    return;
#else
    const int ab_blocks = (2 * h_v + 1) / 2;
    const int bx = (int) blockIdx.x;
    if (bx < ab_blocks) {
        if ((int) threadIdx.x < 64) {
            gdn_ab_1d_body<MAX_T, EXACT_T, NT_W>(bx, x, wa, wb, dt, ssm_a, gate, beta, n, h_v, T, fast);
        }
    } else {
        const int idx = bx - ab_blocks;
        int by = 0;
        int cbx = idx;
        if constexpr (EXACT_T && MAX_T == 1) {
            by = 0;
            cbx = idx;
        } else if (conv_mul != 0u) {
            by = (int) (((uint64_t) (uint32_t) idx * (uint64_t) conv_mul) >> (32u + conv_shift));
            cbx = idx - by * conv_blocks;
        } else if ((conv_blocks & (conv_blocks - 1)) == 0) {
            const int sh = __ffs(conv_blocks) - 1;
            by = idx >> sh;
            cbx = idx & (conv_blocks - 1);
        } else {
            while (cbx >= conv_blocks) {
                cbx -= conv_blocks;
                ++by;
            }
        }
        hist = vk_select_bank_mut(hist, conv_b1, bank_sel_d, 0);
        gdn_conv_l2_body(cbx, by, hist, qkv, w, h, C, qk_heads, eps, t_begin, commit, t_main_d);
    }
#endif
}

// State-only commit kernel: each head's 128 independent state columns are split across 4 blocks of 32 columns
// (48 * 4 = 192 blocks of 128 threads across all SMs, vs 48 blocks of 512 threads), with no sq/o/norm/z/y work.
// DBG (STRATA_DBG_GDN=1, #937): a window count the launch never allowed (n_keep is read from device memory; n_max is the
// rows the window holds) is reported and the commit skipped, where the fault would be a memory-aperture violation
__device__ __forceinline__ void gdn_step_commit_body(const float* state_src, float* state_dst,
                                                     const float* __restrict__ hbuf, int C,
                                                     const float* __restrict__ gate, const float* __restrict__ beta,
                                                     int h_k, int h_v, int n);

template <bool DBG>
__global__ void __launch_bounds__(32 * RG) gdn_step_commit_kernel(float* __restrict__ state,
                                                                  const float* __restrict__ hbuf, int C,
                                                                  const float* __restrict__ gate,
                                                                  const float* __restrict__ beta,
                                                                  int h_k, int h_v,
                                                                  const int32_t* __restrict__ n_keep, int n_max) {
    const int n = *n_keep;
    if (n <= 0) return;
    if (DBG && n > n_max) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0)
            printf("strata DBG: gdn_step_commit: n_keep %d is past the window's %d rows: commit skipped (#937)\n", n, n_max);
        return;
    }
    gdn_step_commit_body(state, state, hbuf, C, gate, beta, h_k, h_v, n);
}

// engine-latency: gdn_step_commit_kernel for every GDN layer of the commit in one launch (blockIdx.z = the layer); each
// layer's blocks run gdn_step_commit_body on that layer's state and rows, exactly as its own launch did
__global__ void __launch_bounds__(32 * RG) gdn_step_commit_layers_kernel(float* state, long long state_stride,
                                                                         const float* __restrict__ hbuf, long long h_stride,
                                                                         int C, const float* __restrict__ gate,
                                                                         const float* __restrict__ beta, long long gb_stride,
                                                                         int h_k, int h_v, const int32_t* __restrict__ n_keep,
                                                                         void* state_b1 = nullptr,
                                                                         const int32_t* bank_sel_d = nullptr,
                                                                         int row0 = 0, const int32_t* row0_d = nullptr) {
    const int n = *n_keep;
    const int r0 = (row0_d != nullptr) ? *row0_d : row0;
    const long long z = blockIdx.z;
    const float* st_src = vk_select_bank_const(state, state_b1, bank_sel_d, 0) + z * state_stride;
    float* st_dst = vk_select_bank_mut(state, state_b1, bank_sel_d, 1) + z * state_stride;
    if (n <= 0) {
        if (st_dst != st_src) {
            const int head = blockIdx.x;
            const int col = blockIdx.y * 32 + threadIdx.x;
            const int rg = threadIdx.y;
            const size_t row_stride = (size_t) h_v * S;
            const float* base_src = st_src + ((size_t) (rg * RPG) * h_v + head) * S + col;
            float* base_dst = st_dst + ((size_t) (rg * RPG) * h_v + head) * S + col;
#pragma unroll
            for (int r = 0; r < RPG; ++r) base_dst[r * row_stride] = base_src[r * row_stride];
        }
        return;
    }
    gdn_step_commit_body(st_src, st_dst, hbuf + z * h_stride + (size_t) r0 * C, C,
                         gate + z * gb_stride + (size_t) r0 * h_v,
                         beta + z * gb_stride + (size_t) r0 * h_v, h_k, h_v, n);
}

// engine-latency: gdn_conv_commit_kernel for every GDN layer in one launch (blockIdx.y = the layer)
__global__ void gdn_conv_commit_layers_kernel(float* hist0, long long hist_stride, const float* __restrict__ qkv0,
                                              long long qkv_stride, int C, const int32_t* __restrict__ n_keep,
                                              void* hist1 = nullptr, const int32_t* bank_sel_d = nullptr,
                                              int row0 = 0, const int32_t* row0_d = nullptr) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int n = *n_keep;
    const int r0 = (row0_d != nullptr) ? *row0_d : row0;
    const float* hist_src = vk_select_bank_const(hist0, hist1, bank_sel_d, 0) + (long long) blockIdx.y * hist_stride;
    float* hist_dst = vk_select_bank_mut(hist0, hist1, bank_sel_d, 1) + (long long) blockIdx.y * hist_stride;
    if (n <= 0) {
        if (hist_dst != hist_src) {
            hist_dst[c * 3] = hist_src[c * 3];
            hist_dst[c * 3 + 1] = hist_src[c * 3 + 1];
            hist_dst[c * 3 + 2] = hist_src[c * 3 + 2];
        }
        return;
    }
    const float* qkv = qkv0 + (long long) blockIdx.y * qkv_stride + (size_t) r0 * C;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;          // the last three of [hist(3) | x_0..x_{n-1}]
        seq[j] = src < 3 ? hist_src[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    hist_dst[c * 3] = seq[0];
    hist_dst[c * 3 + 1] = seq[1];
    hist_dst[c * 3 + 2] = seq[2];
}

__device__ __forceinline__ void gdn_step_commit_body(const float* state_src, float* state_dst,
                                                     const float* __restrict__ hbuf, int C,
                                                     const float* __restrict__ gate, const float* __restrict__ beta,
                                                     int h_k, int h_v, int n) {
    __shared__ float sk[S];
    __shared__ float red[RG][32];
    const int head = blockIdx.x;
    const int col_local = threadIdx.x;
    const int col = blockIdx.y * 32 + col_local;
    const int rg = threadIdx.y;
    const int tid = rg * 32 + col_local;    // 0 .. 127
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    float s[RPG];
    const size_t state_off = ((size_t) (rg * RPG) * h_v + head) * S + col;
    const float* base_src = state_src + state_off;
    float* base_dst = state_dst + state_off;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base_src[r * row_stride];
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();
        sk[tid] = ht[qk + qh * S + tid];
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][col_local] = kv;
        __syncthreads();
        const float kv_col = ((red[0][col_local] + red[1][col_local]) + red[2][col_local]) + red[3][col_local];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base_dst[r * row_stride] = s[r];
}

// S26 (STRATA_QFUSE=1): the q8_1 image of a 32-column block, written by the warp that holds those columns with
// native_quantize_q8_1_kernel's quantizer (the same XOR-tree max and sum, d = amax / 127, roundf(x / d), ds = (d, sum)).
struct GdnQ81 { half2 ds; int8_t qs[32]; };
__device__ __forceinline__ void gdn_q8_1_store(GdnQ81* __restrict__ xq, size_t idx, float xi) {
    // no contraction: xi is a product here, and fma(a, b, shfl) would round the first sum unlike the separate
    // quantizer, which reads xi from memory (S26 harness: ds.sum differed by 1 ulp without this)
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    const float amax = gdn_wmax32(fabsf(xi));
    const float sum = gdn_wsum32_exact(xi);
    const float d = q8_1_finite(q81_div(amax, 127.0f));   // #606: as native_quantize_q8_1_kernel - finite blocks bit for bit (#3948: and its division)
    const int8_t q = q8_1_quant(xi, d, amax);
    xq[idx / 32].qs[idx % 32] = q;
    if (idx % 32 == 0) xq[idx / 32].ds = q8_1_ds(d, sum);   // #606: clamped (the QFUSE path bypassed the finite helper)
}

template <bool ALL_OUT, bool Q>
__global__ void __launch_bounds__(S * RG) gdn_step_norm_multi_kernel(float* state,
                                                                     const float* __restrict__ hbuf, int C,
                                                                     const float* __restrict__ gate,
                                                                     const float* __restrict__ beta,
                                                                     const float* __restrict__ z,
                                                                     const float* __restrict__ gamma, float eps,
                                                                     float* __restrict__ y, int h_k, int h_v, int T,
                                                                     const int32_t* __restrict__ n_keep, int t_out_begin,
                                                                     GdnQ81* __restrict__ xq, GdnGroups grp = {},
                                                                     void* state_b1 = nullptr,
                                                                     const int32_t* bank_sel_d = nullptr,
                                                                     const int32_t* t_main_d = nullptr) {
    if (grp.n > 0) {   // group blockIdx.y - its slot's state and its rows of the window's buffers
        const int gi = blockIdx.y, f = grp.first[gi];
        state = grp.state[gi];
        hbuf += (size_t) f * C;
        gate += (size_t) f * h_v;
        beta += (size_t) f * h_v;
        z += (size_t) f * S * h_v;
        y += (size_t) f * S * h_v;
        if constexpr (ALL_OUT && Q) xq += (size_t) f * (size_t) (S * h_v / 32);
        T = grp.ntok[gi];
        n_keep = grp.keep[gi];
    } else {
        state = vk_select_bank_mut(state, state_b1, bank_sel_d, 0);
    }
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S / 32];
    const int head = blockIdx.x;
    const int col = threadIdx.x;
    const int rg = threadIdx.y;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;             // q at [0, qk), k at [qk, 2qk), v at [2qk, ...)
    const int value_dim = S * h_v;
    const int n = ALL_OUT ? T : (n_keep ? *n_keep : T);
    const int tm = (t_main_d != nullptr && (ALL_OUT || n_keep == nullptr)) ? (*t_main_d < n ? (*t_main_d > 0 ? *t_main_d : 0) : n) : n;
    const int n_alt = n - tm;
    if (n > 0) {
        const int t0 = n_alt > 0 ? tm : 0;
        const float* ht0 = hbuf + (size_t) t0 * C;
        if (rg == 0) sk[0][col] = ht0[qk + qh * S + col];
        else if (rg == 1 && (ALL_OUT || t0 >= t_out_begin)) sq[0][col] = ht0[qh * S + col];
    }
    const float gam = (rg == 0) ? gamma[col] : 0.0f;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = ALL_OUT ? __ldg(&base[r * row_stride]) : base[r * row_stride];
    for (int step = 0; step < n; ++step) {
        const bool is_alt = (step < n_alt);
        const int t = is_alt ? (tm + step) : (step - n_alt);
        const int cur = step & 1, nxt = (step + 1) & 1;
        const float* ht = hbuf + (size_t) t * C;
        const bool need_out = ALL_OUT || (t >= t_out_begin);
        __syncthreads();
        if (step + 1 < n) {
            const int tn = (step + 1 < n_alt) ? (tm + step + 1) : (step + 1 - n_alt);
            const float* ht_next = hbuf + (size_t) tn * C;
            const bool need_next = ALL_OUT || (tn >= t_out_begin);
            if (rg == 0) sk[nxt][col] = ht_next[qk + qh * S + col];
            else if (rg == 1 && need_next) sq[nxt][col] = ht_next[qh * S + col];
        }
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[cur][rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        if (!need_out) {
            if (!is_alt) {
#pragma unroll
                for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[cur][rg * RPG + r] * delta);
            }
            continue;
        }
        float o = 0.0f;
        if (is_alt) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                const float sr = fmaf(g, s[r], sk[cur][rg * RPG + r] * delta);
                o = fmaf(sr, sq[cur][rg * RPG + r], o);
            }
        } else {
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                s[r] = fmaf(g, s[r], sk[cur][rg * RPG + r] * delta);
                o = fmaf(s[r], sq[cur][rg * RPG + r], o);
            }
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        // every thread takes the shuffles, as the single-token kernel does: inside the `rg == 0` branch hipcc on
        // gfx1151 gave another rounding for 3% of the outputs (gdn_parity section 5 on Aurora)
        sq_part = gdn_wsum32(sq_part);
        if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * value_dim + head * S + col];
            const float yv = oc * scale * gam * (1.0f / (1.0f + __expf(-zz)));
            y[(size_t) t * value_dim + head * S + col] = yv;
            if constexpr (Q) gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
        }
    }
    if (!ALL_OUT && n_keep != nullptr && n > 0) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
}

#if !defined(__HIPCC__)
// Deferred recurrence is an experimental rank-one expansion: it preserves FP32 storage but changes rounding.
// Each CTA owns one (slot, head), including its counter. No host-side phase decision enters graph capture.
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 13 && !defined(STRATA_EXPERIMENTAL_SM60)
__global__ __maxnreg__(96)
#else
__global__ __launch_bounds__(S * RG)
#endif
void gdn_deferred_kernel(GdnDeferredGroups grp, const float* h, int C,
        const float* gate, const float* beta, const float* z, const float* gamma, float eps, float* y, int hk, int hv) {
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 13 && !defined(STRATA_EXPERIMENTAL_SM60)
    asm volatile (".pragma \"enable_smem_spilling\";");
#endif
    __shared__ float pk[kGdnDeferredR - 1][S], pd[kGdnDeferredR - 1][S], pg[kGdnDeferredR - 1];
    __shared__ float curk[S], curq[S], dotk[kGdnDeferredR - 1], dotq[kGdnDeferredR - 1];
    __shared__ float suffix[kGdnDeferredR - 1], product_shared;
    __shared__ float rk[RG][S], ro[RG][S], wk[4], wq[4], wsum[4];
    const int col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int gi = blockIdx.y, head = blockIdx.x, row = grp.first[gi], qk = S * hk;
    GdnDeferredHead* d = grp.deferred[gi] + head;
    const int cnt = d->count;
    if (cnt < 0 || cnt >= kGdnDeferredR) return;
    const float* ht = h + (size_t) row * C;
    const int qh = STRATA_GDN_QH(head, hk, hv);
    if (rg == 0) { curq[col] = ht[qh * S + col]; curk[col] = ht[qk + qh * S + col]; }
    for (int idx = tid; idx < cnt * S; idx += S * RG) {
        const int j = idx / S, c = idx % S;
        pk[j][c] = d->k[j][c]; pd[j][c] = d->delta[j][c];
    }
    if (tid < cnt) pg[tid] = d->g[tid];
    __syncthreads();
    for (int j = 0; j < cnt; ++j) {
        if (rg == 0) {
            float a = pk[j][col] * curk[col], b = pk[j][col] * curq[col];
            for (int o = 16; o; o >>= 1) { a += __shfl_xor_sync(0xffffffffu, a, o); b += __shfl_xor_sync(0xffffffffu, b, o); }
            if ((col & 31) == 0) { wk[col >> 5] = a; wq[col >> 5] = b; }
        }
        __syncthreads();
        if (tid == 0) { dotk[j] = ((wk[0] + wk[1]) + wk[2]) + wk[3]; dotq[j] = ((wq[0] + wq[1]) + wq[2]) + wq[3]; }
        __syncthreads();
    }
    float s[RPG], kv0 = 0.0f, o0 = 0.0f;
    float* base = grp.state[gi] + ((size_t)(rg * RPG) * hv + head) * S + col;
    const size_t stride = (size_t)hv * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        s[r] = __ldg(&base[r * stride]);
        kv0 = fmaf(s[r], curk[rg * RPG + r], kv0);
        o0 = fmaf(s[r], curq[rg * RPG + r], o0);
    }
    rk[rg][col] = kv0; ro[rg][col] = o0;
    __syncthreads();
    if (tid == 0) {
        float p = 1.0f;
        for (int j = cnt - 1; j >= 0; --j) { suffix[j] = p; p *= pg[j]; }
        product_shared = p;
    }
    __syncthreads();
    const float product = product_shared;
    float kv = product * (((rk[0][col] + rk[1][col]) + rk[2][col]) + rk[3][col]);
    float out = product * (((ro[0][col] + ro[1][col]) + ro[2][col]) + ro[3][col]);
    for (int j = 0; j < cnt; ++j) { kv = fmaf(suffix[j] * dotk[j], pd[j][col], kv); out = fmaf(suffix[j] * dotq[j], pd[j][col], out); }
    const float g = __expf(gate[(size_t)row * hv + head]);
    const float delta = (ht[2 * qk + head * S + col] - g * kv) * beta[(size_t)row * hv + head];
    if (rg == 0) {
        float kq = curk[col] * curq[col];
        for (int o = 16; o; o >>= 1) kq += __shfl_xor_sync(0xffffffffu, kq, o);
        if ((col & 31) == 0) wk[col >> 5] = kq;
    }
    __syncthreads();
    const float kq = ((wk[0] + wk[1]) + wk[2]) + wk[3];
    float oc = fmaf(kq, delta, g * out) * rsqrtf((float)S);
    float ss = rg == 0 ? oc * oc : 0.0f;
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = ss;
    __syncthreads();
    if (rg == 0) {
        const float scale = rsqrtf((wsum[0] + wsum[1] + wsum[2] + wsum[3]) / (float)S + eps);
        const float zz = z[(size_t)row * S * hv + head * S + col];
        y[(size_t)row * S * hv + head * S + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
    }
    if (cnt + 1 < kGdnDeferredR) {
        if (rg == 0) { d->k[cnt][col] = curk[col]; d->delta[cnt][col] = delta; if (col == 0) d->g[cnt] = g; }
        __syncthreads();
        if (tid == 0) d->count = cnt + 1;
    } else {
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            float v = g * product * s[r];
            for (int j = 0; j < cnt; ++j) v = fmaf((g * suffix[j]) * pk[j][rg * RPG + r], pd[j][col], v);
            base[r * stride] = fmaf(curk[rg * RPG + r], delta, v);
        }
        __syncthreads();
        if (tid == 0) d->count = 0;
    }
}

__global__ void __launch_bounds__(S * RG) gdn_deferred_flush_kernel(float* state, GdnDeferredHead* records, int hv) {
    __shared__ float pk[kGdnDeferredR - 1][S], pd[kGdnDeferredR - 1][S], pg[kGdnDeferredR - 1];
    const int col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col, head = blockIdx.x;
    GdnDeferredHead* d = records + head;
    const int cnt = d->count;
    if (cnt <= 0 || cnt >= kGdnDeferredR) return;
    for (int i = tid; i < cnt * S; i += S * RG) { pk[i / S][i % S] = d->k[i / S][i % S]; pd[i / S][i % S] = d->delta[i / S][i % S]; }
    if (tid < cnt) pg[tid] = d->g[tid];
    __syncthreads();
    float* base = state + ((size_t)(rg * RPG) * hv + head) * S + col;
    const size_t stride = (size_t)hv * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        float v = base[r * stride];
        for (int j = 0; j < cnt; ++j) v = fmaf(pg[j], v, pk[j][rg * RPG + r] * pd[j][col]);
        base[r * stride] = v;
    }
    __syncthreads();
    if (tid == 0) d->count = 0;
}
#endif  // !__HIPCC__

// S25 (STRATA_GDN_SPLIT=1): the same recurrence with each head's 128 state columns over 4 blocks of 32 columns
// (128 threads: the same (column, row group) threads, each with the same 32 state rows), so 4x the blocks of
// gdn_step_norm_multi_kernel - which ran one 512-thread block per head (32 blocks) and read the 2 MB state of a layer
// at ~60 GB/s. Every column's arithmetic is the original's; the output norm, which needs all 128 columns of a head,
// moves to gdn_out_norm_kernel: this kernel leaves the unnormalized output `oc` in y and the second kernel sums the
// squares by the same warps (columns 32w..32w+31, the same butterfly) in the same order.
// S26: OUT = false (the commit, whose outputs nobody reads) drops the output reduction and its two barriers; the
// norm kernel below has the old kernel's code shape (S x RG threads, rg 0 holding oc), which makes it bitwise equal -
// the 128-thread version differed from the old kernel by 1 ulp in ~7% of the outputs.
constexpr int GS_COLS = 32;
template<bool OUT>
__global__ void __launch_bounds__(GS_COLS * RG) gdn_step_split_kernel(float* state,
                                                                      const float* __restrict__ hbuf, int C,
                                                                      const float* __restrict__ gate,
                                                                      const float* __restrict__ beta,
                                                                      float* __restrict__ y, int h_k, int h_v, int T,
                                                                      const int32_t* __restrict__ n_keep,
                                                                      int t_out_begin,
                                                                      void* state_b1 = nullptr,
                                                                      const int32_t* bank_sel_d = nullptr,
                                                                      const int32_t* t_main_d = nullptr) {
    state = vk_select_bank_mut(state, state_b1, bank_sel_d, 0);
    __shared__ float sk[S], sq[S];
    __shared__ float red[RG][GS_COLS];
    const int head = blockIdx.x;
    const int c0 = blockIdx.y * GS_COLS;
    const int lc = threadIdx.x;                 // local column
    const int col = c0 + lc;
    const int rg = threadIdx.y;
    const int tid = rg * GS_COLS + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const int n = n_keep ? *n_keep : T;
    const int tm = (t_main_d != nullptr && n_keep == nullptr) ? (*t_main_d < n ? (*t_main_d > 0 ? *t_main_d : 0) : n) : n;
    const int n_alt = n - tm;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int step = 0; step < n; ++step) {
        const bool is_alt = (step < n_alt);
        const int t = is_alt ? (tm + step) : (step - n_alt);
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();
        if (tid < S) { sk[tid] = ht[qk + qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][lc] = kv;
        __syncthreads();
        const float kv_col = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
        if (is_alt) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                const float sr = fmaf(g, s[r], sk[rg * RPG + r] * delta);
                o = fmaf(sr, sq[rg * RPG + r], o);
            }
        } else {
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
                o = fmaf(s[r], sq[rg * RPG + r], o);
            }
        }
        if (!OUT) continue;
        __syncthreads();
        red[rg][lc] = o;
        __syncthreads();
        if (rg == 0 && t >= t_out_begin)
            y[(size_t) t * value_dim + head * S + col] =
                (red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc]) * rsqrtf((float) S);
    }
    if (n_keep != nullptr && n > 0) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
}

// PR #8312 (STRATA_GDN_W1=1): 0-barrier 1-wave bit-exact GDN recurrence kernels.
// Wave32 (gfx1030): 8 columns x 4 row-groups = 32 threads (1 Wave32/CTA), float4 LDS loads, __shfl_sync reduction.
// Wave64 (gfx906): 16 columns x 4 row-groups = 64 threads (1 Wave64/CTA), float2 LDS loads, zero-barrier red[4][16] LDS reduction,
// __launch_bounds__(64, 2) keeping VGPRs <= 128 for 8 Wave64s/CU and zero HBM2 spills.
constexpr int GS_COLS8 = 8;
constexpr int GS_COLS16 = 16;
static_assert(S == 128 && RG == 4, "1-wave GDN split kernels require S == 128 and RG == 4");

template <bool Q>
__device__ __forceinline__ void gdn_fused_norm_w32(
    const float* __restrict__ z, const float* __restrict__ gamma, float eps,
    float* __restrict__ y, int head, int value_dim, int T, int t_out_begin,
    GdnQ81* __restrict__ xq, int lane) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    float gam[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) gam[w] = gamma[w * 32 + lane];
    for (int t = t_out_begin; t < T; ++t) {
        const size_t row_off = (size_t) t * value_dim + (size_t) head * S;
        float oc[4];
        float wsum[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            oc[w] = ((const volatile float*) y)[row_off + w * 32 + lane];
            wsum[w] = gdn_wsum32(oc[w] * oc[w]);
        }
        const float ss = ((wsum[0] + wsum[1]) + wsum[2]) + wsum[3];
        const float scale = rsqrtf(ss / (float) S + eps);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int c = w * 32 + lane;
            const float zz = z[row_off + c];
            const float yv = oc[w] * scale * gam[w] * (1.0f / (1.0f + __expf(-zz)));
            y[row_off + c] = yv;
            if constexpr (Q) {
                gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + (size_t) head * S + c, yv);
            }
        }
    }
}

template <bool Q>
__device__ __forceinline__ void gdn_fused_norm_w64(
    const float* __restrict__ z, const float* __restrict__ gamma, float eps,
    float* __restrict__ y, int head, int value_dim, int T, int t_out_begin,
    GdnQ81* __restrict__ xq, int lane, float (&red)[RG][GS_COLS16]) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
#pragma clang fp contract(off)
    const int half = lane >> 5;
    const int sub = lane & 31;
    const int c0 = half * 32 + sub;
    const int c1 = (2 + half) * 32 + sub;
    const float gam0 = gamma[c0];
    const float gam1 = gamma[c1];
    for (int t = t_out_begin; t < T; ++t) {
        const size_t row_off = (size_t) t * value_dim + (size_t) head * S;
        const float oc0 = ((const volatile float*) y)[row_off + c0];
        const float oc1 = ((const volatile float*) y)[row_off + c1];
        const float s0 = gdn_wsum32(oc0 * oc0);
        const float s1 = gdn_wsum32(oc1 * oc1);
        asm volatile("" ::: "memory");
        __builtin_amdgcn_wave_barrier();
        asm volatile("" ::: "memory");
        if (sub == 0) {
            red[0][half] = s0;
            red[0][2 + half] = s1;
        }
        asm volatile("" ::: "memory");
        __builtin_amdgcn_wave_barrier();
        asm volatile("" ::: "memory");
        const float ss = ((red[0][0] + red[0][1]) + red[0][2]) + red[0][3];
        const float scale = rsqrtf(ss / (float) S + eps);
        const float zz0 = z[row_off + c0];
        const float zz1 = z[row_off + c1];
        const float yv0 = oc0 * scale * gam0 * (1.0f / (1.0f + __expf(-zz0)));
        const float yv1 = oc1 * scale * gam1 * (1.0f / (1.0f + __expf(-zz1)));
        y[row_off + c0] = yv0;
        y[row_off + c1] = yv1;
        if constexpr (Q) {
            const size_t q_off = (size_t) (t - t_out_begin) * value_dim + (size_t) head * S;
            gdn_q8_1_store(xq, q_off + c0, yv0);
            gdn_q8_1_store(xq, q_off + c1, yv1);
        }
    }
#else
    (void) z; (void) gamma; (void) eps; (void) y; (void) head; (void) value_dim;
    (void) T; (void) t_out_begin; (void) xq; (void) lane; (void) red;
#endif
}

template<bool OUT, bool FUSE_NORM = false, bool Q = false, bool V2 = false>
__global__ void __launch_bounds__(GS_COLS8 * RG) gdn_step_split8_w32_kernel(
    float* state, const float* __restrict__ hbuf, int C, const float* __restrict__ gate,
    const float* __restrict__ beta, float* __restrict__ y, int h_k, int h_v, int T,
    const int32_t* __restrict__ n_keep, int t_out_begin,
    const float* __restrict__ z = nullptr, const float* __restrict__ gamma = nullptr,
    float eps = 0.0f, GdnQ81* __restrict__ xq = nullptr, int* __restrict__ gdn_done = nullptr,
    void* state_b1 = nullptr, const int32_t* bank_sel_d = nullptr,
    const int32_t* t_main_d = nullptr) {
    state = vk_select_bank_mut(state, state_b1, bank_sel_d, 0);
    __shared__ __align__(16) float sk[S], sq[S];
    const int head = blockIdx.x;
    const int c0 = blockIdx.y * GS_COLS8;
    const int tid = threadIdx.x;                // 0..31
    const int lc = tid & 7;                     // 0..7
    const int rg = tid >> 3;                    // 0..3
    const int col = c0 + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const int n = FUSE_NORM ? T : (n_keep ? *n_keep : T);
    const int tm = (t_main_d != nullptr && n_keep == nullptr) ? (*t_main_d < n ? (*t_main_d > 0 ? *t_main_d : 0) : n) : n;
    const int n_alt = n - tm;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int step = 0; step < n; ++step) {
        const bool is_alt = (step < n_alt);
        const int t = is_alt ? (tm + step) : (step - n_alt);
        const float* ht = hbuf + (size_t) t * C;
        if (step > 0) __syncwarp();
        *reinterpret_cast<float4*>(&sk[tid * 4]) = *reinterpret_cast<const float4*>(ht + qk + qh * S + tid * 4);
        if constexpr (OUT) {
            if (t >= t_out_begin) {
                *reinterpret_cast<float4*>(&sq[tid * 4]) = *reinterpret_cast<const float4*>(ht + qh * S + tid * 4);
            }
        }
        __syncwarp();
        float g = 0.0f;
        float b = 0.0f;
        if constexpr (V2) {
            if (tid == 0) {
                g = __expf(gate[(size_t) t * h_v + head]);
                b = beta[(size_t) t * h_v + head];
            }
            g = vk_broadcast0_f(g);
            b = vk_broadcast0_f(b);
        } else {
            g = __expf(gate[(size_t) t * h_v + head]);
            b = beta[(size_t) t * h_v + head];
        }
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        float kv_col;
        if constexpr (V2) {
            const float k_x8 = vk_dpp_xor_f<8>(kv);
            const float k_x16 = vk_dpp_xor_f<16>(kv);
            const float k_x24 = vk_dpp_xor_f<8>(k_x16);
            const float s0 = ((kv + k_x8) + k_x16) + k_x24;
            const float s1 = vk_dpp_xor_f<8>(s0);
            const float s01 = (rg == 0) ? s0 : s1;
            const float s23 = vk_dpp_xor_f<16>(s01);
            kv_col = (rg >= 2) ? s23 : s01;
        } else {
            const float k0 = __shfl_sync(0xffffffffu, kv, lc + 0, 32);
            const float k1 = __shfl_sync(0xffffffffu, kv, lc + 8, 32);
            const float k2 = __shfl_sync(0xffffffffu, kv, lc + 16, 32);
            const float k3 = __shfl_sync(0xffffffffu, kv, lc + 24, 32);
            kv_col = ((k0 + k1) + k2) + k3;
        }
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * b;
        if constexpr (!OUT) {
            if (!is_alt) {
#pragma unroll
                for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            }
        } else if (t < t_out_begin) {
            if (!is_alt) {
#pragma unroll
                for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            }
        } else {
            float o = 0.0f;
            if (is_alt) {
#pragma unroll
                for (int r = 0; r < RPG; ++r) {
                    const float sr = fmaf(g, s[r], sk[rg * RPG + r] * delta);
                    o = fmaf(sr, sq[rg * RPG + r], o);
                }
            } else {
#pragma unroll
                for (int r = 0; r < RPG; ++r) {
                    s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
                    o = fmaf(s[r], sq[rg * RPG + r], o);
                }
            }
            if constexpr (V2) {
                const float o_x8 = vk_dpp_xor_f<8>(o);
                const float o_x16 = vk_dpp_xor_f<16>(o);
                const float o_x24 = vk_dpp_xor_f<8>(o_x16);
                if (rg == 0) {
                    y[(size_t) t * value_dim + head * S + col] = (((o + o_x8) + o_x16) + o_x24) * rsqrtf((float) S);
                }
            } else {
                const float o0 = __shfl_sync(0xffffffffu, o, lc + 0, 32);
                const float o1 = __shfl_sync(0xffffffffu, o, lc + 8, 32);
                const float o2 = __shfl_sync(0xffffffffu, o, lc + 16, 32);
                const float o3 = __shfl_sync(0xffffffffu, o, lc + 24, 32);
                if (rg == 0) {
                    y[(size_t) t * value_dim + head * S + col] = (((o0 + o1) + o2) + o3) * rsqrtf((float) S);
                }
            }
        }
    }
    if constexpr (FUSE_NORM) {
        constexpr int kTiles = S / GS_COLS8;
        __syncwarp();
        __threadfence();
        int prev = 0;
        if (tid == 0) {
            prev = atomicAdd(&gdn_done[head], 1);
            if (prev == kTiles - 1) gdn_done[head] = 0;
        }
        if (__shfl_sync(0xffffffffu, prev, 0, 32) != kTiles - 1) return;
        __threadfence();
        gdn_fused_norm_w32<Q>(z, gamma, eps, y, head, value_dim, T, t_out_begin, xq, tid);
        return;
    } else {
        (void) z; (void) gamma; (void) eps; (void) xq; (void) gdn_done;
        if (n_keep != nullptr && n > 0) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
        }
    }
}

template<bool OUT, bool FUSE_NORM = false, bool Q = false, bool V2 = false>
__global__ void __launch_bounds__(GS_COLS16 * RG) gdn_step_split16_w64_kernel(
    float* state, const float* __restrict__ hbuf, int C, const float* __restrict__ gate,
    const float* __restrict__ beta, float* __restrict__ y, int h_k, int h_v, int T,
    const int32_t* __restrict__ n_keep, int t_out_begin,
    const float* __restrict__ z = nullptr, const float* __restrict__ gamma = nullptr,
    float eps = 0.0f, GdnQ81* __restrict__ xq = nullptr, int* __restrict__ gdn_done = nullptr,
    void* state_b1 = nullptr, const int32_t* bank_sel_d = nullptr,
    const int32_t* t_main_d = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    state = vk_select_bank_mut(state, state_b1, bank_sel_d, 0);
    __shared__ __align__(16) float sk[V2 ? 2 : 1][S], sq[V2 ? 2 : 1][S];
    __shared__ __align__(16) float red[RG][GS_COLS16];
    const int head = blockIdx.x;
    const int c0 = blockIdx.y * GS_COLS16;
    const int lane = threadIdx.x;               // 0..63
    const int lc = lane & 15;                   // 0..15
    const int rg = lane >> 4;                   // 0..3
    const int col = c0 + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const int n = FUSE_NORM ? T : (n_keep ? *n_keep : T);
    const int tm = (t_main_d != nullptr && n_keep == nullptr) ? (*t_main_d < n ? (*t_main_d > 0 ? *t_main_d : 0) : n) : n;
    const int n_alt = n - tm;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int step = 0; step < n; ++step) {
        const bool is_alt = (step < n_alt);
        const int t = is_alt ? (tm + step) : (step - n_alt);
        const float* ht = hbuf + (size_t) t * C;
        const int buf = V2 ? (step & 1) : 0;
        if constexpr (!V2) {
            if (step > 0) {
                asm volatile("" ::: "memory");
                __builtin_amdgcn_wave_barrier();
                asm volatile("" ::: "memory");
            }
        }
        *reinterpret_cast<float2*>(&sk[buf][lane * 2]) = *reinterpret_cast<const float2*>(ht + qk + qh * S + lane * 2);
        if constexpr (OUT) {
            if (t >= t_out_begin) {
                *reinterpret_cast<float2*>(&sq[buf][lane * 2]) = *reinterpret_cast<const float2*>(ht + qh * S + lane * 2);
            }
        }
        asm volatile("" ::: "memory");
        __builtin_amdgcn_wave_barrier();
        asm volatile("" ::: "memory");
        float g = 0.0f;
        float b = 0.0f;
        if constexpr (V2) {
            if (lane == 0) {
                g = __expf(gate[(size_t) t * h_v + head]);
                b = beta[(size_t) t * h_v + head];
            }
            g = vk_broadcast0_f(g);
            b = vk_broadcast0_f(b);
        } else {
            g = __expf(gate[(size_t) t * h_v + head]);
            b = beta[(size_t) t * h_v + head];
        }
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[buf][rg * RPG + r], kv);
        float kv_col;
        if constexpr (V2) {
            const float k_x16 = vk_w64_xor16_f(kv);
            const float k_x32 = __shfl_xor(kv, 32, 64);
            const float k_x48 = vk_w64_xor16_f(k_x32);
            const float s0 = ((kv + k_x16) + k_x32) + k_x48;
            const float s1 = vk_w64_xor16_f(s0);
            const float s01 = (rg == 0) ? s0 : s1;
            const float s23 = __shfl_xor(s01, 32, 64);
            kv_col = (rg >= 2) ? s23 : s01;
        } else {
            red[rg][lc] = kv;
            asm volatile("" ::: "memory");
            __builtin_amdgcn_wave_barrier();
            asm volatile("" ::: "memory");
            const float k0 = red[0][lc];
            const float k1 = red[1][lc];
            const float k2 = red[2][lc];
            const float k3 = red[3][lc];
            kv_col = ((k0 + k1) + k2) + k3;
        }
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * b;
        if constexpr (!OUT) {
            if (!is_alt) {
#pragma unroll
                for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[buf][rg * RPG + r] * delta);
            }
        } else if (t < t_out_begin) {
            if (!is_alt) {
#pragma unroll
                for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[buf][rg * RPG + r] * delta);
            }
        } else {
            float o = 0.0f;
            if (is_alt) {
#pragma unroll
                for (int r = 0; r < RPG; ++r) {
                    const float sr = fmaf(g, s[r], sk[buf][rg * RPG + r] * delta);
                    o = fmaf(sr, sq[buf][rg * RPG + r], o);
                }
            } else {
#pragma unroll
                for (int r = 0; r < RPG; ++r) {
                    s[r] = fmaf(g, s[r], sk[buf][rg * RPG + r] * delta);
                    o = fmaf(s[r], sq[buf][rg * RPG + r], o);
                }
            }
            if constexpr (V2) {
                const float o_x16 = vk_w64_xor16_f(o);
                const float o_x32 = __shfl_xor(o, 32, 64);
                const float o_x48 = vk_w64_xor16_f(o_x32);
                if (rg == 0) {
                    y[(size_t) t * value_dim + head * S + col] = (((o + o_x16) + o_x32) + o_x48) * rsqrtf((float) S);
                }
            } else {
                asm volatile("" ::: "memory");
                __builtin_amdgcn_wave_barrier();
                asm volatile("" ::: "memory");
                red[rg][lc] = o;
                asm volatile("" ::: "memory");
                __builtin_amdgcn_wave_barrier();
                asm volatile("" ::: "memory");
                if (rg == 0) {
                    const float o0 = red[0][lc];
                    const float o1 = red[1][lc];
                    const float o2 = red[2][lc];
                    const float o3 = red[3][lc];
                    y[(size_t) t * value_dim + head * S + col] = (((o0 + o1) + o2) + o3) * rsqrtf((float) S);
                }
            }
        }
    }
    if constexpr (FUSE_NORM) {
        constexpr int kTiles = S / GS_COLS16;
        asm volatile("" ::: "memory");
        __builtin_amdgcn_wave_barrier();
        asm volatile("" ::: "memory");
        __threadfence();
        int prev = 0;
        if (lane == 0) {
            prev = atomicAdd(&gdn_done[head], 1);
            if (prev == kTiles - 1) gdn_done[head] = 0;
        }
        if (__builtin_amdgcn_readlane(prev, 0) != kTiles - 1) return;
        __threadfence();
        gdn_fused_norm_w64<Q>(z, gamma, eps, y, head, value_dim, T, t_out_begin, xq, lane, red);
        return;
    } else {
        (void) z; (void) gamma; (void) eps; (void) xq; (void) gdn_done;
        if (n_keep != nullptr && n > 0) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
        }
    }
#else
    (void) state; (void) hbuf; (void) C; (void) gate; (void) beta; (void) y;
    (void) h_k; (void) h_v; (void) T; (void) n_keep; (void) t_out_begin;
    (void) z; (void) gamma; (void) eps; (void) xq; (void) gdn_done;
    (void) state_b1; (void) bank_sel_d; (void) t_main_d;
#endif
}

__device__ __forceinline__ STRATA_VK_GLOBAL_AS uint8_t* vk_make_state_base(float* state, int head, int c0) {
    const uintptr_t u = reinterpret_cast<uintptr_t>(state + (size_t) head * S + c0);
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u))));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u >> 32))));
    return (STRATA_VK_GLOBAL_AS uint8_t*) (uintptr_t) ((static_cast<uint64_t>(hi) << 32) | lo);
#else
    return (STRATA_VK_GLOBAL_AS uint8_t*) (uintptr_t) u;
#endif
}

__device__ __forceinline__ void vk_load_state_col(const STRATA_VK_GLOBAL_AS uint8_t* sbase, uint32_t off, uint32_t rs_b,
                                                  float (&s)[RPG]) {
#pragma unroll
    for (int rb = 0; rb < RPG / 4; ++rb) {
        const uint32_t o0 = off;
        const uint32_t o1 = o0 + rs_b;
        const uint32_t o2 = o1 + rs_b;
        const uint32_t o3 = o2 + rs_b;
        s[4 * rb + 0] = *(const STRATA_VK_GLOBAL_AS float*) (sbase + o0);
        s[4 * rb + 1] = *(const STRATA_VK_GLOBAL_AS float*) (sbase + o1);
        s[4 * rb + 2] = *(const STRATA_VK_GLOBAL_AS float*) (sbase + o2);
        s[4 * rb + 3] = *(const STRATA_VK_GLOBAL_AS float*) (sbase + o3);
        off = o3 + rs_b;
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(off));
#endif
    }
}

__device__ __forceinline__ void vk_store_state_col(STRATA_VK_GLOBAL_AS uint8_t* sbase, uint32_t off, uint32_t rs_b,
                                                   const float (&s)[RPG]) {
#pragma unroll
    for (int rb = 0; rb < RPG / 4; ++rb) {
        const uint32_t o0 = off;
        const uint32_t o1 = o0 + rs_b;
        const uint32_t o2 = o1 + rs_b;
        const uint32_t o3 = o2 + rs_b;
        *(STRATA_VK_GLOBAL_AS float*) (sbase + o0) = s[4 * rb + 0];
        *(STRATA_VK_GLOBAL_AS float*) (sbase + o1) = s[4 * rb + 1];
        *(STRATA_VK_GLOBAL_AS float*) (sbase + o2) = s[4 * rb + 2];
        *(STRATA_VK_GLOBAL_AS float*) (sbase + o3) = s[4 * rb + 3];
        off = o3 + rs_b;
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(off));
#endif
    }
}

__device__ __forceinline__ float vk_lds_dot32_f4(const float (&s)[RPG], const float* sk_row) {
    float acc = 0.0f;
#pragma unroll
    for (int jj = 0; jj < RPG / 4; ++jj) {
        const int r = jj * 4;
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(acc) : : "memory");
#endif
        const float4 k4 = *reinterpret_cast<const float4*>(sk_row + r);
        acc = fmaf(s[r + 0], k4.x, acc);
        acc = fmaf(s[r + 1], k4.y, acc);
        acc = fmaf(s[r + 2], k4.z, acc);
        acc = fmaf(s[r + 3], k4.w, acc);
    }
    return acc;
}

__device__ __forceinline__ void vk_lds_upd32_f4(float (&s)[RPG], const float* sk_row, float g, float delta) {
#pragma unroll
    for (int jj = 0; jj < RPG / 4; ++jj) {
        const int r = jj * 4;
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : : : "memory");
#endif
        const float4 k4 = *reinterpret_cast<const float4*>(sk_row + r);
        s[r + 0] = fmaf(g, s[r + 0], k4.x * delta);
        s[r + 1] = fmaf(g, s[r + 1], k4.y * delta);
        s[r + 2] = fmaf(g, s[r + 2], k4.z * delta);
        s[r + 3] = fmaf(g, s[r + 3], k4.w * delta);
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(s[r + 0]), "+v"(s[r + 1]), "+v"(s[r + 2]), "+v"(s[r + 3]) : : "memory");
#endif
    }
}

__device__ __forceinline__ float vk_lds_upd_dot32_f4(float (&s)[RPG], const float* sk_row, const float* sq_row,
                                                     float g, float delta) {
    float o = 0.0f;
#pragma unroll
    for (int jj = 0; jj < RPG / 4; ++jj) {
        const int r = jj * 4;
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(o) : : "memory");
#endif
        const float4 k4 = *reinterpret_cast<const float4*>(sk_row + r);
        const float4 q4 = *reinterpret_cast<const float4*>(sq_row + r);
        s[r + 0] = fmaf(g, s[r + 0], k4.x * delta);
        o = fmaf(s[r + 0], q4.x, o);
        s[r + 1] = fmaf(g, s[r + 1], k4.y * delta);
        o = fmaf(s[r + 1], q4.y, o);
        s[r + 2] = fmaf(g, s[r + 2], k4.z * delta);
        o = fmaf(s[r + 2], q4.z, o);
        s[r + 3] = fmaf(g, s[r + 3], k4.w * delta);
        o = fmaf(s[r + 3], q4.w, o);
    }
    return o;
}

__device__ __forceinline__ float vk_lds_peek_dot32_f4(const float (&s)[RPG], const float* sk_row, const float* sq_row,
                                                      float g, float delta) {
    float o = 0.0f;
#pragma unroll
    for (int jj = 0; jj < RPG / 4; ++jj) {
        const int r = jj * 4;
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(o) : : "memory");
#endif
        const float4 k4 = *reinterpret_cast<const float4*>(sk_row + r);
        const float4 q4 = *reinterpret_cast<const float4*>(sq_row + r);
        const float s0 = fmaf(g, s[r + 0], k4.x * delta);
        o = fmaf(s0, q4.x, o);
        const float s1 = fmaf(g, s[r + 1], k4.y * delta);
        o = fmaf(s1, q4.y, o);
        const float s2 = fmaf(g, s[r + 2], k4.z * delta);
        o = fmaf(s2, q4.z, o);
        const float s3 = fmaf(g, s[r + 3], k4.w * delta);
        o = fmaf(s3, q4.w, o);
    }
    return o;
}

// STRATA_GDN_STEP_V3_W32 (wave32): 16 columns x 4 row-groups (64 threads/CTA, 256 blocks for q4_lite = 100% 64B line
// utilization) with scalar AS1 base + 32-bit VGPR byte offset and 4-float LDS chunk streaming so VGPRs <= 64 (16 w/SIMD).
template <bool OUT, bool FUSE_NORM = false, bool Q = false>
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
__global__ void __launch_bounds__(GS_COLS16 * RG) gdn_step_split16_w32_v3_kernel(
#elif defined(__GFX10__) || defined(__gfx1030__) || (defined(__HIPCC__) && !defined(__gfx906__) && !defined(__GFX9__))
__global__ void __launch_bounds__(GS_COLS16 * RG, 8) gdn_step_split16_w32_v3_kernel(
#else
__global__ void __launch_bounds__(GS_COLS16 * RG, 8) gdn_step_split16_w32_v3_kernel(
#endif
    float* state, const float* __restrict__ hbuf, int C, const float* __restrict__ gate,
    const float* __restrict__ beta, float* __restrict__ y, int h_k, int h_v, int T,
    const int32_t* __restrict__ n_keep, int t_out_begin,
    const float* __restrict__ z = nullptr, const float* __restrict__ gamma = nullptr,
    float eps = 0.0f, GdnQ81* __restrict__ xq = nullptr, int* __restrict__ gdn_done = nullptr,
    void* state_b1 = nullptr, const int32_t* bank_sel_d = nullptr,
    const int32_t* t_main_d = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) state; (void) hbuf; (void) C; (void) gate; (void) beta; (void) y;
    (void) h_k; (void) h_v; (void) T; (void) n_keep; (void) t_out_begin;
    (void) z; (void) gamma; (void) eps; (void) xq; (void) gdn_done;
    (void) state_b1; (void) bank_sel_d; (void) t_main_d;
    return;
#else
    state = vk_select_bank_mut(state, state_b1, bank_sel_d, 0);
    __shared__ __align__(16) float sk[2][S];
    __shared__ __align__(16) float sq[OUT ? 2 : 1][S];
    __shared__ __align__(16) float red_kv[RG][GS_COLS16];
    __shared__ __align__(16) float red_o[OUT ? RG : 1][OUT ? GS_COLS16 : 1];
    const int head = (int) blockIdx.x;
    const int c0 = (int) blockIdx.y * GS_COLS16;
    const int tid = (int) threadIdx.x;           // 0..63
    const int lc = tid & 15;                     // 0..15
    const int rg = tid >> 4;                     // 0..3
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const int n = FUSE_NORM ? T : (n_keep ? *n_keep : T);
    const int tm = (t_main_d != nullptr && n_keep == nullptr) ? (*t_main_d < n ? (*t_main_d > 0 ? *t_main_d : 0) : n) : n;
    const int n_alt = n - tm;
    STRATA_VK_GLOBAL_AS uint8_t* const sbase = vk_make_state_base(state, head, c0);
    const uint32_t rs_b = static_cast<uint32_t>(h_v) * static_cast<uint32_t>(S) * 4u;
    float s[RPG];
    {
        const uint32_t off0 = (static_cast<uint32_t>(rg * RPG) * static_cast<uint32_t>(h_v) * static_cast<uint32_t>(S) +
                               static_cast<uint32_t>(lc)) * 4u;
        vk_load_state_col(sbase, off0, rs_b, s);
    }
    for (int step = 0; step < n; ++step) {
        const bool is_alt = (step < n_alt);
        const int t = is_alt ? (tm + step) : (step - n_alt);
        const STRATA_VK_GLOBAL_AS float* const ht = vk_readfirstlane_cptr(hbuf + (size_t) t * C);
        const STRATA_VK_GLOBAL_AS float* const gp = vk_readfirstlane_cptr(gate + (size_t) t * h_v + head);
        const STRATA_VK_GLOBAL_AS float* const bp = vk_readfirstlane_cptr(beta + (size_t) t * h_v + head);
        const float g_raw = *gp;
        const float b = *bp;
        const int buf = step & 1;
        if (tid < 32) {
            const STRATA_VK_GLOBAL_AS float4* const htk4 =
                reinterpret_cast<const STRATA_VK_GLOBAL_AS float4*>(vk_readfirstlane_cptr(ht + qk + qh * S));
            *reinterpret_cast<float4*>(&sk[buf][tid * 4]) = vk_ca_load_f4(htk4 + tid);
        } else if constexpr (OUT) {
            if (t >= t_out_begin) {
                const STRATA_VK_GLOBAL_AS float4* const htq4 =
                    reinterpret_cast<const STRATA_VK_GLOBAL_AS float4*>(vk_readfirstlane_cptr(ht + qh * S));
                *reinterpret_cast<float4*>(&sq[buf][(tid - 32) * 4]) = vk_ca_load_f4(htq4 + (tid - 32));
            }
        }
        __syncthreads();
        const float kv = vk_lds_dot32_f4(s, &sk[buf][rg * RPG]);
        const STRATA_VK_GLOBAL_AS float* const htvp = vk_readfirstlane_cptr(ht + 2 * qk + head * S + c0);
        const float v_lc = htvp[lc];
        red_kv[rg][lc] = kv;
        __syncthreads();
        const float kv_col = ((red_kv[0][lc] + red_kv[1][lc]) + red_kv[2][lc]) + red_kv[3][lc];
        const float g = __expf(g_raw);
        const float delta = (v_lc - g * kv_col) * b;
        if constexpr (!OUT) {
            if (!is_alt) vk_lds_upd32_f4(s, &sk[buf][rg * RPG], g, delta);
        } else if (t < t_out_begin) {
            if (!is_alt) vk_lds_upd32_f4(s, &sk[buf][rg * RPG], g, delta);
        } else {
            const float o = is_alt
                ? vk_lds_peek_dot32_f4(s, &sk[buf][rg * RPG], &sq[buf][rg * RPG], g, delta)
                : vk_lds_upd_dot32_f4(s, &sk[buf][rg * RPG], &sq[buf][rg * RPG], g, delta);
            red_o[rg][lc] = o;
            __syncthreads();
            STRATA_VK_GLOBAL_AS float* const yp =
                vk_readfirstlane_ptr(y + (size_t) t * value_dim + head * S + c0);
            if (rg == 0) {
                const float o_sum = ((red_o[0][lc] + red_o[1][lc]) + red_o[2][lc]) + red_o[3][lc];
                yp[lc] = o_sum * rsqrtf((float) S);
            }
        }
    }
    if constexpr (FUSE_NORM) {
        constexpr int kTiles = S / GS_COLS16;
        __shared__ int s_last_tile;
        __syncthreads();
        __threadfence();
        if (tid == 0) {
            const int prev = atomicAdd(&gdn_done[head], 1);
            if (prev == kTiles - 1) gdn_done[head] = 0;
            s_last_tile = (prev == kTiles - 1) ? 1 : 0;
        }
        __syncthreads();
        if (s_last_tile == 0) return;
        __threadfence();
        if (tid < 32) {
            gdn_fused_norm_w32<Q>(z, gamma, eps, y, head, value_dim, T, t_out_begin, xq, tid);
        }
        return;
    } else {
        (void) z; (void) gamma; (void) eps; (void) xq; (void) gdn_done;
        if (n_keep != nullptr && n > 0) {
            const uint32_t off0 = (static_cast<uint32_t>(rg * RPG) * static_cast<uint32_t>(h_v) * static_cast<uint32_t>(S) +
                                   static_cast<uint32_t>(lc)) * 4u;
            vk_store_state_col(sbase, off0, rs_b, s);
        }
    }
#endif
}

// STRATA_GDN_STEP_V3_W64 (gfx906 / wave64): streams sk/sq from LDS in 4-float chunks, uses V1 red[rg][lc] reduction
// (0 ds_bpermute), hoists scalar AS1 gate/beta loads before sk/sq, and uses AS1 base + 32-bit VGPR offsets (<= 68 VGPRs).
template <bool OUT, bool FUSE_NORM = false, bool Q = false>
#if defined(__gfx906__) || defined(__GFX9__)
__global__ void __launch_bounds__(GS_COLS16 * RG, 12) gdn_step_split16_w64_v3_kernel(
#else
__global__ void __launch_bounds__(GS_COLS16 * RG) gdn_step_split16_w64_v3_kernel(
#endif
    float* state, const float* __restrict__ hbuf, int C, const float* __restrict__ gate,
    const float* __restrict__ beta, float* __restrict__ y, int h_k, int h_v, int T,
    const int32_t* __restrict__ n_keep, int t_out_begin,
    const float* __restrict__ z = nullptr, const float* __restrict__ gamma = nullptr,
    float eps = 0.0f, GdnQ81* __restrict__ xq = nullptr, int* __restrict__ gdn_done = nullptr,
    void* state_b1 = nullptr, const int32_t* bank_sel_d = nullptr,
    const int32_t* t_main_d = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    state = vk_select_bank_mut(state, state_b1, bank_sel_d, 0);
    __shared__ __align__(16) float sk[2][S], sq[OUT ? 2 : 1][S];
    __shared__ __align__(16) float red[RG][GS_COLS16];
    const int head = (int) blockIdx.x;
    const int c0 = (int) blockIdx.y * GS_COLS16;
    const int lane = (int) threadIdx.x;          // 0..63
    const int lc = lane & 15;                    // 0..15
    const int rg = lane >> 4;                    // 0..3
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const int n = FUSE_NORM ? T : (n_keep ? *n_keep : T);
    const int tm = (t_main_d != nullptr && n_keep == nullptr) ? (*t_main_d < n ? (*t_main_d > 0 ? *t_main_d : 0) : n) : n;
    const int n_alt = n - tm;
    STRATA_VK_GLOBAL_AS uint8_t* const sbase = vk_make_state_base(state, head, c0);
    const uint32_t rs_b = static_cast<uint32_t>(h_v) * static_cast<uint32_t>(S) * 4u;
    float s[RPG];
    {
        const uint32_t off0 = (static_cast<uint32_t>(rg * RPG) * static_cast<uint32_t>(h_v) * static_cast<uint32_t>(S) +
                               static_cast<uint32_t>(lc)) * 4u;
        vk_load_state_col(sbase, off0, rs_b, s);
    }
    for (int step = 0; step < n; ++step) {
        const bool is_alt = (step < n_alt);
        const int t = is_alt ? (tm + step) : (step - n_alt);
        const STRATA_VK_GLOBAL_AS float* const ht = vk_readfirstlane_cptr(hbuf + (size_t) t * C);
        const STRATA_VK_GLOBAL_AS float* const gp = vk_readfirstlane_cptr(gate + (size_t) t * h_v + head);
        const STRATA_VK_GLOBAL_AS float* const bp = vk_readfirstlane_cptr(beta + (size_t) t * h_v + head);
        const float g_raw = *gp;
        const float b = *bp;
        const int buf = step & 1;
        const STRATA_VK_GLOBAL_AS float2* const htk2 =
            reinterpret_cast<const STRATA_VK_GLOBAL_AS float2*>(vk_readfirstlane_cptr(ht + qk + qh * S));
        *reinterpret_cast<float2*>(&sk[buf][lane * 2]) = htk2[lane];
        if constexpr (OUT) {
            if (t >= t_out_begin) {
                const STRATA_VK_GLOBAL_AS float2* const htq2 =
                    reinterpret_cast<const STRATA_VK_GLOBAL_AS float2*>(vk_readfirstlane_cptr(ht + qh * S));
                *reinterpret_cast<float2*>(&sq[buf][lane * 2]) = htq2[lane];
            }
        }
        asm volatile("" ::: "memory");
        __builtin_amdgcn_wave_barrier();
        asm volatile("" ::: "memory");
        const float kv = vk_lds_dot32_f4(s, &sk[buf][rg * RPG]);
        const STRATA_VK_GLOBAL_AS float* const htvp = vk_readfirstlane_cptr(ht + 2 * qk + head * S + c0);
        const float v_lc = htvp[lc];
        red[rg][lc] = kv;
        asm volatile("" ::: "memory");
        __builtin_amdgcn_wave_barrier();
        asm volatile("" ::: "memory");
        const float kv_col = ((red[0][lc] + red[1][lc]) + red[2][lc]) + red[3][lc];
        const float g = __expf(g_raw);
        const float delta = (v_lc - g * kv_col) * b;
        if constexpr (!OUT) {
            if (!is_alt) vk_lds_upd32_f4(s, &sk[buf][rg * RPG], g, delta);
        } else if (t < t_out_begin) {
            if (!is_alt) vk_lds_upd32_f4(s, &sk[buf][rg * RPG], g, delta);
        } else {
            const float o = is_alt
                ? vk_lds_peek_dot32_f4(s, &sk[buf][rg * RPG], &sq[buf][rg * RPG], g, delta)
                : vk_lds_upd_dot32_f4(s, &sk[buf][rg * RPG], &sq[buf][rg * RPG], g, delta);
            asm volatile("" ::: "memory");
            __builtin_amdgcn_wave_barrier();
            asm volatile("" ::: "memory");
            red[rg][lc] = o;
            asm volatile("" ::: "memory");
            __builtin_amdgcn_wave_barrier();
            asm volatile("" ::: "memory");
            STRATA_VK_GLOBAL_AS float* const yp =
                vk_readfirstlane_ptr(y + (size_t) t * value_dim + head * S + c0);
            if (rg == 0) {
                const float o_sum = ((red[0][lc] + red[1][lc]) + red[2][lc]) + red[3][lc];
                yp[lc] = o_sum * rsqrtf((float) S);
            }
        }
    }
    if constexpr (FUSE_NORM) {
        constexpr int kTiles = S / GS_COLS16;
        asm volatile("" ::: "memory");
        __builtin_amdgcn_wave_barrier();
        asm volatile("" ::: "memory");
        __threadfence();
        int prev = 0;
        if (lane == 0) {
            prev = atomicAdd(&gdn_done[head], 1);
            if (prev == kTiles - 1) gdn_done[head] = 0;
        }
        if (__builtin_amdgcn_readlane(prev, 0) != kTiles - 1) return;
        __threadfence();
        gdn_fused_norm_w64<Q>(z, gamma, eps, y, head, value_dim, T, t_out_begin, xq, lane, red);
        return;
    } else {
        (void) z; (void) gamma; (void) eps; (void) xq; (void) gdn_done;
        if (n_keep != nullptr && n > 0) {
            const uint32_t off0 = (static_cast<uint32_t>(rg * RPG) * static_cast<uint32_t>(h_v) * static_cast<uint32_t>(S) +
                                   static_cast<uint32_t>(lc)) * 4u;
            vk_store_state_col(sbase, off0, rs_b, s);
        }
    }
#else
    (void) state; (void) hbuf; (void) C; (void) gate; (void) beta; (void) y;
    (void) h_k; (void) h_v; (void) T; (void) n_keep; (void) t_out_begin;
    (void) z; (void) gamma; (void) eps; (void) xq; (void) gdn_done;
    (void) state_b1; (void) bank_sel_d; (void) t_main_d;
#endif
}


// S26: the state-only replay (the commit) with its per-token inputs prefetched - gate, beta and the v column of every
// row up front, the next row's k / q while the current one computes. The arithmetic and its order are
// gdn_step_split_kernel<false>'s (gfx1151 harness: state bitwise equal; 44.5 -> 39.1 us at 1 row, 47.4 -> 40.5 at 2,
// 53.8 -> 42.9 at 4, h_v 48). With outputs the prefetch lost (register pressure), so the window keeps the plain split.
template<int MAXT>
__global__ void __launch_bounds__(GS_COLS * RG) gdn_state_replay_kernel(float* state,
                                                                        const float* __restrict__ hbuf, int C,
                                                                        const float* __restrict__ gate,
                                                                        const float* __restrict__ beta, int h_k,
                                                                        int h_v, int T, const int32_t* __restrict__ n_keep,
                                                                        void* state_b1 = nullptr,
                                                                        const int32_t* bank_sel_d = nullptr) {
    state = vk_select_bank_mut(state, state_b1, bank_sel_d, 0);
    __shared__ float sk[S], sq[S];
    __shared__ float red[RG][GS_COLS];
    const int head = blockIdx.x;
    const int c0 = blockIdx.y * GS_COLS;
    const int lc = threadIdx.x;
    const int col = c0 + lc;
    const int rg = threadIdx.y;
    const int tid = rg * GS_COLS + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int n = n_keep ? *n_keep : T;
    float gv[MAXT], bv[MAXT], vv[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t < n) {
            gv[t] = gate[(size_t) t * h_v + head];
            bv[t] = beta[(size_t) t * h_v + head];
            vv[t] = hbuf[(size_t) t * C + 2 * qk + head * S + col];
        }
    }
    float kn = 0.0f, qn = 0.0f;
    if (n > 0) { kn = hbuf[qk + qh * S + tid]; qn = hbuf[qh * S + tid]; }
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= n) break;
        __syncthreads();
        sk[tid] = kn; sq[tid] = qn;
        __syncthreads();
        if (t + 1 < n) {
            const float* hn = hbuf + (size_t) (t + 1) * C;
            kn = hn[qk + qh * S + tid]; qn = hn[qh * S + tid];
        }
        const float g = __expf(gv[t]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][lc] = kv;
        __syncthreads();
        const float kv_col = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
        const float delta = (vv[t] - g * kv_col) * bv[t];
        float o = 0.0f;   // unused: kept because the measured code had it (without it: 51 us instead of 39 at 1 row)
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        (void) o;
    }
    if (n_keep != nullptr && n > 0) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
}
// y = oc * rsqrt(mean(oc^2) + eps) * gamma * sigmoid(z) per head and token: gdn_step_norm_multi_kernel's tail with its
// code shape (S x RG threads; rg 0 holds oc, the other row groups contribute 0 to wsum), reading oc from y
template<bool Q, int OUT_RG = RG>
__global__ void __launch_bounds__(S * OUT_RG) gdn_out_norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                                 float eps, float* __restrict__ y, int h_v, int T,
                                                                 const int32_t* __restrict__ n_keep, int t_out_begin,
                                                                 GdnQ81* __restrict__ xq) {
    __shared__ float wsum[S * OUT_RG / 32];
    const int head = blockIdx.x, t = blockIdx.y + t_out_begin, col = threadIdx.x;
    const int rg = OUT_RG == 1 ? 0 : (int) threadIdx.y;
    const int tid = rg * S + col;
    const int n = n_keep ? *n_keep : T;
    if (t >= n) return;
    const int value_dim = S * h_v;
    float oc = 0.0f, sq_part = 0.0f;
    if (rg == 0) {
        oc = y[(size_t) t * value_dim + head * S + col];
#if defined(__HIPCC__)
        {
#pragma clang fp contract(off)
            sq_part = __fmul_rn(oc, oc);
        }
#else
        sq_part = __fmul_rn(oc, oc);
#endif
    }
    sq_part = gdn_wsum32_exact(sq_part);
    if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
    __syncthreads();
    if (rg == 0) {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float scale = rsqrtf(ss / (float) S + eps);
        const float zz = z[(size_t) t * value_dim + head * S + col];
        if constexpr (Q) {
            const float yv = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
            y[(size_t) t * value_dim + head * S + col] = yv;
            gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
        } else {
            y[(size_t) t * value_dim + head * S + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
        }
    }
}

#if !defined(__HIPCC__) && STRATA_VERIFY_MAX_T >= 16
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define STRATA_GDN_PDL_RESTRICT
#else
#define STRATA_GDN_PDL_RESTRICT __restrict__
#endif

// Blackwell sm_120 1-warp BV=8 GDN recurrence (sglang#55370): GS_COLS = 8, RG = 4 -> 32 threads (1 warp/CTA),
// grid (h_v, S/8) = 512 CTAs across 170 SMs (vs 32 or 128), 0 __syncthreads() in the token loop, 1024 B SMEM,
// exact sequential (r0 + r1 + r2 + r3) shuffle reduction -> 0-ULP bitwise equal to gdn_step_split_kernel.
constexpr int GS_COLS8 = 8;
template<bool OUT, bool RO_STATE>
__global__ void __launch_bounds__(32) gdn_step_split8_kernel(float* state_, const float* hbuf_, int C,
                                                             const float* gate_, const float* beta_, float* y_,
                                                             int h_k, int h_v, int T, const int32_t* n_keep_,
                                                             int t_out_begin) {
    __shared__ __align__(16) float sk[S], sq[S];
    const int head = blockIdx.x;
    const int c0 = blockIdx.y * GS_COLS8;
    const int lane = threadIdx.x;        // 0..31 (single warp)
    const int lc = lane & 7;             // 0..7: local column
    const int rg = lane >> 3;            // 0..3: row group
    const int col = c0 + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const size_t row_stride = (size_t) h_v * S;

    float s[RPG];
    if constexpr (RO_STATE) {
        // Verify windows never mutate `state`: prefetch the 2 MB state tensor before pdl_wait() to hide DRAM latency behind conv/SiLU.
        const float* base_ro = state_ + ((size_t) (rg * RPG) * h_v + head) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = base_ro[r * row_stride];
    }

    pdl_wait();
    float* STRATA_GDN_PDL_RESTRICT state = state_;
    const float* STRATA_GDN_PDL_RESTRICT hbuf = hbuf_;
    const float* STRATA_GDN_PDL_RESTRICT gate = gate_;
    const float* STRATA_GDN_PDL_RESTRICT beta = beta_;
    float* STRATA_GDN_PDL_RESTRICT y = y_;
    const int32_t* STRATA_GDN_PDL_RESTRICT n_keep = n_keep_;

    const int n = RO_STATE ? T : (n_keep ? *n_keep : T);
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    if constexpr (!RO_STATE) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    }

    const float inv_sqrt_s = rsqrtf((float) S);
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        *reinterpret_cast<float4*>(&sk[lane * 4]) = *reinterpret_cast<const float4*>(ht + qk + qh * S + lane * 4);
        *reinterpret_cast<float4*>(&sq[lane * 4]) = *reinterpret_cast<const float4*>(ht + qh * S + lane * 4);
        __syncwarp();

        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        const float k0 = __shfl_sync(0xffffffffu, kv, lc + 0);
        const float k1 = __shfl_sync(0xffffffffu, kv, lc + 8);
        const float k2 = __shfl_sync(0xffffffffu, kv, lc + 16);
        const float k3 = __shfl_sync(0xffffffffu, kv, lc + 24);
        const float kv_col = k0 + k1 + k2 + k3;

        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        if constexpr (OUT) {
            const float o0 = __shfl_sync(0xffffffffu, o, lc + 0);
            const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
            const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
            const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
            if (rg == 0 && t >= t_out_begin)
                y[(size_t) t * value_dim + head * S + col] = (o0 + o1 + o2 + o3) * inv_sqrt_s;
        }
    }
    if constexpr (!RO_STATE) {
        if (n_keep != nullptr && n > 0) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
        }
    }
    pdl_trigger();
}

// PDL-aware output norm matching gdn_out_norm_kernel bit-for-bit (plain pointer signature for check_pdl_restrict).
template<bool Q>
__global__ void __launch_bounds__(S * RG) gdn_out_norm_pdl_kernel(const float* z_, const float* gamma_, float eps,
                                                                  float* y_, int h_v, int T, const int32_t* n_keep_,
                                                                  int t_out_begin, GdnQ81* xq_) {
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x, t = blockIdx.y + t_out_begin, col = threadIdx.x, rg = threadIdx.y;
    const int tid = rg * S + col;
    const float gval = gamma_[col];
    pdl_wait();
    const float* STRATA_GDN_PDL_RESTRICT z = z_;
    float* STRATA_GDN_PDL_RESTRICT y = y_;
    const int32_t* STRATA_GDN_PDL_RESTRICT n_keep = n_keep_;
    GdnQ81* STRATA_GDN_PDL_RESTRICT xq = xq_;
    const int n = n_keep ? *n_keep : T;
    if (t >= n) { pdl_trigger(); return; }
    const int value_dim = S * h_v;
    float oc = 0.0f, sq_part = 0.0f;
    if (rg == 0) {
        oc = y[(size_t) t * value_dim + head * S + col];
        sq_part = oc * oc;
    }
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
    __syncthreads();
    pdl_trigger();
    if (rg == 0) {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float scale = rsqrtf(ss / (float) S + eps);
        const float zz = z[(size_t) t * value_dim + head * S + col];
        if constexpr (Q) {
            const float yv = oc * scale * gval * (1.0f / (1.0f + __expf(-zz)));
            y[(size_t) t * value_dim + head * S + col] = yv;
            gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
        } else {
            y[(size_t) t * value_dim + head * S + col] = oc * scale * gval * (1.0f / (1.0f + __expf(-zz)));
        }
    }
}

__device__ __forceinline__ void gdn_cp_async_16b(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<float4*>(smem_dst) = *reinterpret_cast<const float4*>(gmem_src);
#endif
}
__device__ __forceinline__ void gdn_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template<int N>
__device__ __forceinline__ void gdn_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// Wide-64 0-ULP bit-exact pipelined GDN recurrence (WARPS in {1, 2, 4}, CH=4 tokens/stage).
// Each warp independently handles 8 columns x 4 row-groups (exact r0+r1+r2+r3 intra-warp shuffle -> 0-ULP memcmp==0
// vs fused_gdn_step_norm and gdn_step_split_kernel, zero SMEM red[][] barriers). Double-buffered 16B cp.async.cg
// stages CH=4 tokens of sk/sq into 8 KiB SMEM (WARPS=1: 512 CTAs, 0 __syncthreads() ever; WARPS=2: 256 CTAs,
// 2x fewer L2 k/q loads; WARPS=4: 128 CTAs, 4x fewer L2 k/q loads), with pre-pdl_wait() state prefetch on verify
// windows (RO_STATE=true) and pdl_trigger() waking 128-thread gdn_out_norm_pdl_128_kernel.
template<int WARPS, int CH, bool OUT, bool RO_STATE>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 1 ? 8 : (WARPS == 2 ? 4 : 4)) gdn_step_w64_pipe_kernel(
    float* state_, const float* hbuf_, int C, const float* gate_, const float* beta_, float* y_,
    int h_k, int h_v, int T, const int32_t* n_keep_, int t_out_begin) {
    static_assert(WARPS == 1 || WARPS == 2 || WARPS == 4, "WARPS must divide S/8=16");
    static_assert(CH == 4, "CH=4 matches 8 KiB SMEM double-buffered tile");
    __shared__ __align__(16) float sk[2][CH][S];
    __shared__ __align__(16) float sq[2][CH][S];

    const int head = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lc = lane & 7;
    const int rg = lane >> 3;
    const int col = ((int) blockIdx.y * WARPS + warp) * GS_COLS8 + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const size_t row_stride = (size_t) h_v * S;

    float s[RPG];
    if constexpr (RO_STATE) {
        const float* base_ro = state_ + ((size_t) (rg * RPG) * h_v + head) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = base_ro[r * row_stride];
    }

    pdl_wait();
    float* STRATA_GDN_PDL_RESTRICT state = state_;
    const float* STRATA_GDN_PDL_RESTRICT hbuf = hbuf_;
    const float* STRATA_GDN_PDL_RESTRICT gate = gate_;
    const float* STRATA_GDN_PDL_RESTRICT beta = beta_;
    float* STRATA_GDN_PDL_RESTRICT y = y_;
    const int32_t* STRATA_GDN_PDL_RESTRICT n_keep = n_keep_;

    const int n = RO_STATE ? T : (n_keep ? *n_keep : T);
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    if constexpr (!RO_STATE) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    }

    auto stage_chunk = [&](int buf, int t0) {
        constexpr int STEP = WARPS * 32;
#pragma unroll
        for (int idx = tid; idx < CH * 32; idx += STEP) {
            const int dt = idx >> 5;
            const int v4 = idx & 31;
            const int tt = t0 + dt;
            if (tt < n) {
                const float* ht = hbuf + (size_t) tt * C;
                gdn_cp_async_16b(&sk[buf][dt][v4 * 4], ht + qk + qh * S + v4 * 4);
                if constexpr (OUT) gdn_cp_async_16b(&sq[buf][dt][v4 * 4], ht + qh * S + v4 * 4);
            }
        }
        gdn_cp_async_commit();
    };

    const float inv_sqrt_s = rsqrtf((float) S);
    if (n > 0) {
        stage_chunk(0, 0);
        int cur = 0;
        for (int t0 = 0; t0 < n; t0 += CH) {
            const int nxt = cur ^ 1;
            const bool has_next = (t0 + CH) < n;
            if (has_next) {
                stage_chunk(nxt, t0 + CH);
                gdn_cp_async_wait<1>();
            } else {
                gdn_cp_async_wait<0>();
            }
            if constexpr (WARPS == 1) __syncwarp();
            else __syncthreads();

            const int c_len = (n - t0 < CH) ? (n - t0) : CH;
            float gv[CH], bv[CH], vv[CH];
#pragma unroll
            for (int dt = 0; dt < CH; ++dt) {
                if (dt < c_len) {
                    const int tt = t0 + dt;
                    gv[dt] = gate[(size_t) tt * h_v + head];
                    bv[dt] = beta[(size_t) tt * h_v + head];
                    vv[dt] = hbuf[(size_t) tt * C + 2 * qk + head * S + col];
                }
            }

            for (int dt = 0; dt < c_len; ++dt) {
                const int tt = t0 + dt;
                const float g = __expf(gv[dt]);
                const float* k_ptr = &sk[cur][dt][rg * RPG];
                float kv = 0.0f;
#pragma unroll
                for (int r4 = 0; r4 < RPG / 4; ++r4) {
                    const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
                    kv = fmaf(s[r4 * 4 + 0], kv4.x, kv);
                    kv = fmaf(s[r4 * 4 + 1], kv4.y, kv);
                    kv = fmaf(s[r4 * 4 + 2], kv4.z, kv);
                    kv = fmaf(s[r4 * 4 + 3], kv4.w, kv);
                }
                const float k0 = __shfl_sync(0xffffffffu, kv, lc + 0);
                const float k1 = __shfl_sync(0xffffffffu, kv, lc + 8);
                const float k2 = __shfl_sync(0xffffffffu, kv, lc + 16);
                const float k3 = __shfl_sync(0xffffffffu, kv, lc + 24);
                const float kv_col = k0 + k1 + k2 + k3;

                const float delta = (vv[dt] - g * kv_col) * bv[dt];
                const float* q_ptr = &sq[cur][dt][rg * RPG];
                float o = 0.0f;
#pragma unroll
                for (int r4 = 0; r4 < RPG / 4; ++r4) {
                    const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
                    const float4 qv4 = *reinterpret_cast<const float4*>(q_ptr + r4 * 4);
                    s[r4 * 4 + 0] = fmaf(g, s[r4 * 4 + 0], kv4.x * delta);
                    o = fmaf(s[r4 * 4 + 0], qv4.x, o);
                    s[r4 * 4 + 1] = fmaf(g, s[r4 * 4 + 1], kv4.y * delta);
                    o = fmaf(s[r4 * 4 + 1], qv4.y, o);
                    s[r4 * 4 + 2] = fmaf(g, s[r4 * 4 + 2], kv4.z * delta);
                    o = fmaf(s[r4 * 4 + 2], qv4.z, o);
                    s[r4 * 4 + 3] = fmaf(g, s[r4 * 4 + 3], kv4.w * delta);
                    o = fmaf(s[r4 * 4 + 3], qv4.w, o);
                }
                if constexpr (OUT) {
                    const float o0 = __shfl_sync(0xffffffffu, o, lc + 0);
                    const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
                    const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
                    const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
                    if (rg == 0 && tt >= t_out_begin)
                        y[(size_t) tt * value_dim + head * S + col] = (o0 + o1 + o2 + o3) * inv_sqrt_s;
                }
            }
            if constexpr (WARPS > 1) __syncthreads();
            else __syncwarp();
            cur = nxt;
        }
    }
    if constexpr (!RO_STATE) {
        if (n_keep != nullptr && n > 0) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
        }
    }
    pdl_trigger();
}

// 128-thread (4-warp, 0 dead warps) PDL-aware output norm: 0-ULP bit-exact match to gdn_out_norm_pdl_kernel
// (eliminates 384/512 idle threads per CTA -> 4x CTA throughput across 2,048 CTAs at T=64).
template<bool Q>
__global__ void __launch_bounds__(S) gdn_out_norm_pdl_128_kernel(
    const float* z_, const float* gamma_, float eps, float* y_, int h_v, int T,
    const int32_t* n_keep_, int t_out_begin, GdnQ81* xq_) {
    __shared__ float wsum[4];
    const int head = (int) blockIdx.x;
    const int t = (int) blockIdx.y + t_out_begin;
    const int col = (int) threadIdx.x;
    const float gval = gamma_[col];
    pdl_wait();
    const float* STRATA_GDN_PDL_RESTRICT z = z_;
    float* STRATA_GDN_PDL_RESTRICT y = y_;
    const int32_t* STRATA_GDN_PDL_RESTRICT n_keep = n_keep_;
    GdnQ81* STRATA_GDN_PDL_RESTRICT xq = xq_;
    const int n = n_keep ? *n_keep : T;
    if (t >= n) { pdl_trigger(); return; }
    const int value_dim = S * h_v;
    const float oc = y[(size_t) t * value_dim + head * S + col];
    float sq_part = oc * oc;
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if ((col & 31) == 0) wsum[col >> 5] = sq_part;
    __syncthreads();
    pdl_trigger();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float scale = rsqrtf(ss / (float) S + eps);
    const float zz = z[(size_t) t * value_dim + head * S + col];
    const float yv = oc * scale * gval * (1.0f / (1.0f + __expf(-zz)));
    y[(size_t) t * value_dim + head * S + col] = yv;
    if constexpr (Q) {
        gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
    }
}
#endif

__global__ void embedding_gather_dev_kernel(const uint8_t* __restrict__ codes, const float* __restrict__ scales,
                                            const float* __restrict__ offsets, const int32_t* __restrict__ tokens,
                                            int64_t n, int code_bits, int code_bias, int group_elems,
                                            unsigned long long row_codes, unsigned long long row_groups,
                                            float* __restrict__ out) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned long long token = (unsigned long long) tokens[t];
    const uint8_t* c = codes + token * row_codes;
    const float* sc = scales + token * row_groups;
    const float* of = offsets ? offsets + token * row_groups : nullptr;
    const int per_byte = 8 / code_bits;
    const unsigned mask = (1u << code_bits) - 1u;
    const int code = (c[i / per_byte] >> ((i % per_byte) * code_bits)) & mask;
    const int64_t group = i / group_elems;
    const float product = __fmul_rn((float) (code + code_bias), sc[group]);
    out[(size_t) t * n + i] = __fadd_rn(product, of ? of[group] : 0.0f);
}

__global__ void broadcast_streams_kernel(const float* __restrict__ x, float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = x[(size_t) t * n + i % n];
}

__global__ void hc_mean_streams_kernel(const float* __restrict__ R, float* __restrict__ out, int64_t n, int hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += R[(size_t) c * n + i];
    out[i] = s / (float) hc;
}

__global__ void route_marginal_stats_kernel(const int32_t* __restrict__ ids, int n, int k, unsigned long long* acc) {
    const int r = threadIdx.x;
    if (r >= n) return;
    int fresh = 0;
    for (int j = 0; j < k; ++j) {
        const int32_t e = ids[r * k + j];
        bool seen = false;
        for (int j2 = 0; j2 < j && !seen; ++j2) seen = ids[r * k + j2] == e;
        for (int r2 = 0; r2 < r && !seen; ++r2)
            for (int j2 = 0; j2 < k && !seen; ++j2) seen = ids[r2 * k + j2] == e;
        if (!seen) ++fresh;
    }
    atomicAdd(acc + r, (unsigned long long) fresh);
}

__global__ void copy_indexed_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t stride,
                                    const int32_t* __restrict__ index, int64_t n) {
    const int idx = *index;
    if (idx < 0) return;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[(size_t) idx * stride + i];
}

__global__ void fetch_blobs_kernel(const unsigned long long* __restrict__ src, const int32_t* __restrict__ n,
                                   uint4* __restrict__ dst, long long per, const unsigned long long* __restrict__ dst2) {
    const long long total = (long long) *n * per;
    long long kd = -1;
    uint4* d = nullptr;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long k = i / per, off = i - k * per;
        if (k != kd) {   // the blob's target, read once per blob a thread visits
            kd = k;
            d = dst2 != nullptr && dst2[k] != 0 ? (uint4*) dst2[k] : dst + k * per;
        }
        d[off] = ((const uint4*) src[k])[off];
    }
}

__global__ void res_patch_kernel(int32_t* __restrict__ table, const volatile int32_t* pairs, int n) {
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < n; k += gridDim.x * blockDim.x) table[pairs[2 * k]] = pairs[2 * k + 1];
}

__global__ void rebase_ptrs_kernel(unsigned long long* ptr, const int32_t* n, unsigned long long base, long long bytes,
                                   const unsigned long long* dst2) {
    const int k = threadIdx.x;
    if (k < *n) ptr[k] = dst2 != nullptr && dst2[k] != 0 ? dst2[k] : base + (unsigned long long) k * (unsigned long long) bytes;
}

__global__ void add_streams_broadcast_kernel(const float* __restrict__ h, const float* __restrict__ e,
                                             float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = h[(size_t) t * n * hc + i] + e[(size_t) t * n + i % n];
}

__global__ void ident_hits_kernel(const int32_t* __restrict__ ids, int n, int32_t* __restrict__ slot,
                                  int32_t* __restrict__ dst, int32_t* __restrict__ count) {
    const int i = threadIdx.x;
    if (i < n) { slot[i] = ids[i]; dst[i] = i; }
    if (i == 0) *count = n;
}

// E = the widest element the row size divides into (16, 4 or 1 bytes): a Q6_K head row of 2560 values is 2100 bytes
template<typename E>
__global__ void gather_rows_kernel(const E* __restrict__ src, long long row_e, const int32_t* __restrict__ ids,
                                   long long n, E* __restrict__ dst) {
    const long long total = n * row_e;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long) gridDim.x * blockDim.x) {
        const long long r = i / row_e, o = i - r * row_e;
        dst[i] = src[(long long) ids[r] * row_e + o];
    }
}

__global__ void map_ids_kernel(int32_t* ids, const int32_t* __restrict__ table, int n) {
    const int i = threadIdx.x;
    if (i < n) ids[i] = table[ids[i]];
}

__global__ void row_top_prob_kernel(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ ids,
                                    float* __restrict__ probs) {
    __shared__ float part[32];
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_vocab;
    const float m = l[ids[t]];
    float s = 0.0f;
    // eight loads in flight a thread (one per round was latency-bound), added in the same order: the same sum
    const int bd = (int) blockDim.x;
    int i = threadIdx.x;
    for (; i + 7 * bd < n_vocab; i += 8 * bd) {
        float x[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) x[u] = l[i + u * bd];
#pragma unroll
        for (int u = 0; u < 8; ++u) s += __expf(x[u] - m);
    }
    for (; i < n_vocab; i += bd) s += __expf(l[i] - m);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) tot += part[w];
        probs[t] = 1.0f / tot;
    }
}

__global__ void mtp_select_kernel(const float* __restrict__ R_src, int64_t stride, const int32_t* __restrict__ ids,
                                  const int32_t* __restrict__ row_dev, float* __restrict__ R_dst,
                                  int32_t* __restrict__ tok_dst, int32_t* out, int j, const float* probs, float* out_p) {
    const int row = *row_dev;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < stride; i += (int64_t) gridDim.x * blockDim.x)
        R_dst[i] = R_src[(size_t) row * stride + i];
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int32_t tok = ids[row];
        *tok_dst = tok;
        if (probs != nullptr && out_p != nullptr) ((volatile float*) out_p)[j] = probs[row];
        __threadfence_system();
        if (out != nullptr) ((volatile int32_t*) out)[j] = tok;
    }
}

__global__ void dense_steps_kernel(const int32_t* __restrict__ cells, int n, int32_t* __restrict__ steps) {
    const int i = threadIdx.x;
    if (i >= n) return;
    const int c = cells[i];
    steps[i * 4 + 0] = c;
    steps[i * 4 + 1] = c + 1;
    steps[i * 4 + 2] = (c + 1) / 4;
    steps[i * 4 + 3] = c + 1;
}

// --pipeline-windows: the drafter's chain, teacher forced (see force_token)
__global__ void force_token_kernel(int32_t* tok, const int32_t* force, int j) {
    const int32_t f = ((const volatile int32_t*) force)[j];
    if (f >= 0) *tok = f;
}

}  // namespace

void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream,
                 const unsigned long long* dst2) {
    if (cap <= 0) return;
    if (blob_bytes % 16 != 0) { std::fprintf(stderr, "fetch_blobs: blob size must be a multiple of 16\n"); std::exit(1); }
    fetch_blobs_kernel<<<48 * 8, 256, 0, (cudaStream_t) stream>>>(src, n, (uint4*) dst, (long long) (blob_bytes / 16), dst2);
    check("fetch_blobs");
}
void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream) {
    fetch_blobs(src, n, dst, blob_bytes, cap, stream, nullptr);
}

void res_patch(int32_t* table, const int32_t* pairs, int n, void* stream) {
    if (n <= 0) return;
    res_patch_kernel<<<(n + 255) / 256 < 64 ? (n + 255) / 256 : 64, 256, 0, (cudaStream_t) stream>>>(table, pairs, n);
    check("res_patch");
}

void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream,
                 const unsigned long long* dst2) {
    rebase_ptrs_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(ptr, n, (unsigned long long) base, (long long) blob_bytes,
                                                             dst2);
    check("rebase_ptrs");
}
void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream) {
    rebase_ptrs(ptr, n, base, blob_bytes, stream, nullptr);
}

void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    add_streams_broadcast_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                                   (cudaStream_t) stream>>>(h, e, R, n_embd, hc);
    check("add_streams_broadcast");
}

void ident_hits(const int32_t* ids, int n, int32_t* slot, int32_t* dst, int32_t* count, void* stream) {
    if (n < 1 || n > 1024) { std::fprintf(stderr, "ident_hits: n out of range\n"); std::exit(1); }
    ident_hits_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(ids, n, slot, dst, count);
    check("ident_hits");
}

namespace {
__global__ void copy_row_to_first_kernel(const int32_t* __restrict__ row_dev, float* a, int64_t a_n, float* b,
                                         int64_t b_n, float* c, int64_t c_n) {
    const int64_t row = *row_dev;
    if (row == 0) return;
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, st = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = i0; i < a_n; i += st) a[i] = a[row * a_n + i];
    for (int64_t i = i0; i < b_n; i += st) b[i] = b[row * b_n + i];
    for (int64_t i = i0; i < c_n; i += st) c[i] = c[row * c_n + i];
}
}  // namespace

void copy_row_to_first(const int32_t* row_dev, float* a, int64_t a_n, float* b, int64_t b_n, float* c, int64_t c_n,
                       void* stream) {
    copy_row_to_first_kernel<<<16, 256, 0, (cudaStream_t) stream>>>(row_dev, a, a_n, b, b_n, c, c_n);
    check("copy_row_to_first");
}

void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst,
                int32_t* tok_dst, int32_t* out, int j, void* stream, const float* probs, float* out_p) {
    mtp_select_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(R_src, R_stride, ids, row_dev, R_dst, tok_dst, out, j,
                                                            probs, out_p);
    check("mtp_select");
}

void force_token(int32_t* tok, const int32_t* force, int j, void* stream) {
    force_token_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(tok, force, j);
    check("force_token");
}

void gather_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n, uint8_t* dst, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    if (row_bytes % 16 == 0)
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>((const uint4*) src, row_bytes / 16, ids, n, (uint4*) dst);
    else if (row_bytes % 4 == 0)
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>((const uint32_t*) src, row_bytes / 4, ids, n, (uint32_t*) dst);
    else
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>(src, row_bytes, ids, n, dst);
    check("gather_rows");
}

void map_ids(int32_t* ids, const int32_t* table, int n, void* stream) {
    map_ids_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(ids, table, n);
    check("map_ids");
}

void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream) {
    row_top_prob_kernel<<<n_rows, 1024, 0, (cudaStream_t) stream>>>(logits, n_vocab, ids, probs);
    check("row_top_prob");
}

#if !defined(STRATA_HIP_GFX906)   // wave32 kernels (CUDA and RDNA HIP; wave64 gfx906 keeps the one-block kernels)
namespace {

#if defined(__HIPCC__)
constexpr int kArgMaxBlocks = 128, kArgThreads = 256, kTopBlocks = 32;   // RDNA HIP (#3264): single-warp blocks, no block barrier
#else
constexpr int kArgMaxBlocks = 128, kArgThreads = 256, kTopBlocks = 8;
#endif

// the larger value, on equality the lower index: sampler_greedy_kernel's order
__device__ __forceinline__ void arg_take(float ov, int oi, float& bv, int& bi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

template <int O>
__device__ __forceinline__ void arg_step(float& bv, int& bi) {
    const float ov = vk_dpp_xor_f<O>(bv);
    const int oi = vk_dpp_xor<O>(bi);
    arg_take(ov, oi, bv, bi);
}

template <bool DPP>
__device__ __forceinline__ void arg_warp(float& bv, int& bi) {
    if constexpr (DPP) {
        arg_step<16>(bv, bi);
        arg_step<8>(bv, bi);
        arg_step<4>(bv, bi);
        arg_step<2>(bv, bi);
        arg_step<1>(bv, bi);
    } else {
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            arg_take(ov, oi, bv, bi);
        }
    }
}

// a block's (value, index) pick, in thread 0; `none` is the index of no candidate
template <bool DPP = true>
__device__ __forceinline__ void arg_block(float& bv, int& bi, int none) {
    __shared__ float sv[32];
    __shared__ int si[32];
    arg_warp<DPP>(bv, bi);
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        const int nw = (int) (blockDim.x >> 5);
        bv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
        bi = lane < nw ? si[lane] : none;
        arg_warp<DPP>(bv, bi);
    }
}

// A row's scratch, whatever the launch's row count (one scratch serves windows of every size): its counter, then
// the blocks' values and indices.
struct ArgRow {
    unsigned counter;
    unsigned pad[3];
    float v[kArgMaxBlocks];
    int i[kArgMaxBlocks];
};

// grid (blocks, rows): block b scans [b * per_block, +per_block) of its row
template <bool DPP = true>
__global__ void argmax_rows_kernel(const float* __restrict__ logits, int n, int per_block, int idx_offset,
                                   ArgRow* __restrict__ rows, float* __restrict__ out_val, int32_t* out) {
    const int row = (int) blockIdx.y, b = (int) blockIdx.x, nb = (int) gridDim.x;
    unsigned* counter = &rows[row].counter;
    float* pv = rows[row].v;
    int* pi = rows[row].i;
    const float* l = logits + (size_t) row * n;
    const int lo = b * per_block, hi = min(n, lo + per_block);
    float bv = __int_as_float(0xff800000);   // -inf
    int bi = n;
    for (int v = lo + (int) threadIdx.x; v < hi; v += (int) blockDim.x) {
        const float s = l[v];
        if (s > bv) { bv = s; bi = v; }
    }
    arg_block<DPP>(bv, bi, n);
    __shared__ bool last;
    if (threadIdx.x == 0) {
        pv[b] = bv;
        pi[b] = bi;
        __threadfence();
        last = atomicAdd(counter, 1u) == (unsigned) (nb - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    bv = __int_as_float(0xff800000);
    bi = n;
    if ((int) threadIdx.x < nb) {
        bv = ((volatile const float*) pv)[threadIdx.x];
        bi = ((volatile const int*) pi)[threadIdx.x];
    }
    arg_block<DPP>(bv, bi, n);
    if (threadIdx.x == 0) {
        if (out_val != nullptr) out_val[row] = bv;
        out[row] = bi < n ? (bi + idx_offset) : idx_offset;   // no value above -inf: first index in slice
        *counter = 0;
        __threadfence_system();
    }
}

__global__ void argmax_merge_halves_kernel(const float* __restrict__ v0, const int32_t* __restrict__ i0,
                                           const float* __restrict__ v1, const int32_t* __restrict__ i1,
                                           int n_rows, int32_t* __restrict__ out) {
    const int r = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= n_rows) return;
    const float a = v0[r], b = v1[r];
    const float ninf = __int_as_float(0xff800000);
    if (!(a > ninf) && !(b > ninf)) {
        out[r] = 0;
    } else {
        out[r] = (b > a) ? i1[r] : i0[r];
    }
    __threadfence_system();
}

// a row's top-probability scratch: its counter, then its 32 warps' sums
struct TopRow {
    unsigned counter;
    unsigned pad[3];
    float parts[32];
};

// grid (kTopBlocks, rows), 1024 / kTopBlocks threads: thread j of block b is row_top_prob's thread b * blockDim + j
__global__ void row_top_prob_split_kernel(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ ids,
                                          float* __restrict__ probs, TopRow* __restrict__ rows) {
    const int row = (int) blockIdx.y;
    float* parts = rows[row].parts;
    const float* l = logits + (size_t) row * n_vocab;
    const float m = l[ids[row]];
    const int vt = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    float s = 0.0f;
#if defined(__HIPCC__)
#pragma unroll 8
#endif
    for (int i = vt; i < n_vocab; i += 1024) s += __expf(l[i] - m);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) parts[vt >> 5] = s;
    __threadfence();
    if (blockDim.x > 32) __syncthreads();
    if (threadIdx.x != 0) return;
    if (atomicAdd(&rows[row].counter, 1u) != (unsigned) (gridDim.x - 1)) return;
    __threadfence();
    float tot = 0.0f;
    for (int w = 0; w < 32; ++w) tot += ((volatile const float*) parts)[w];
    probs[row] = 1.0f / tot;
    rows[row].counter = 0;
}

#if defined(__HIPCC__)
// 0 unknown, 1 default-on wave32 (gfx103x / gfx11 WMMA / gfx12),
// 2 other wave32 (opt-in via STRATA_MULTI_BLOCK_ARGMAX=1), 3 other wave64 / unavailable,
// 4 wave64 gfx906 (16 blocks x 64 threads for row_top_prob_split).
int hip_fast_head_ops_arch() {
    static std::atomic<int> arch[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 3; }
    int a = arch[dev].load(std::memory_order_relaxed);
    if (a == 0) {
        cudaDeviceProp p{};
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        if (!ok) {
            a = 3;
        } else if (p.warpSize == 64 && strata::kernels::gfx_arch_is(p.gcnArchName, "gfx906")) {
            a = 4;
        } else if (p.warpSize != 32 || strata::kernels::gfx_arch_is(p.gcnArchName, "gfx906")) {
            a = 3;
        } else if ((std::strncmp(p.gcnArchName, "gfx103", 6) == 0) ||
                   strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName) ||
                   strata::kernels::gfx_arch_is_gfx12(p.gcnArchName)) {
            a = 1;
        } else {
            a = 2;
        }
        arch[dev].store(a, std::memory_order_relaxed);
    }
    return a;
}
#endif

}  // namespace

uint64_t argmax_rows_scratch_bytes(int n_rows) { return (uint64_t) n_rows * sizeof(ArgRow); }

namespace {
void launch_argmax_rows(dim3 grid, cudaStream_t st, const float* logits, int n, int per_block, int idx_offset,
                        ArgRow* scratch, float* out_val, int32_t* out_idx) {
#if defined(__HIPCC__)
    if (vk_dpp_on())
        argmax_rows_kernel<true><<<grid, kArgThreads, 0, st>>>(logits, n, per_block, idx_offset, scratch, out_val, out_idx);
    else
        argmax_rows_kernel<false><<<grid, kArgThreads, 0, st>>>(logits, n, per_block, idx_offset, scratch, out_val, out_idx);
#else
    argmax_rows_kernel<false><<<grid, kArgThreads, 0, st>>>(logits, n, per_block, idx_offset, scratch, out_val, out_idx);
#endif
}
}  // namespace

void argmax_rows(const float* logits, int n_rows, int n, void* scratch, int32_t* out, void* stream) {
    if (n_rows <= 0) return;
    const int nb = std::min(kArgMaxBlocks, std::max(1, (n + 4095) / 4096));
    const int per_block = (n + nb - 1) / nb;
    launch_argmax_rows(dim3((unsigned) nb, (unsigned) n_rows), (cudaStream_t) stream, logits, n, per_block, 0,
                       (ArgRow*) scratch, nullptr, out);
    check("argmax_rows");
}

void argmax_rows_val_idx(const float* logits, int n_rows, int n, int idx_offset, void* scratch, float* out_val,
                         int32_t* out_idx, void* stream) {
    if (n_rows <= 0 || n <= 0) return;
    const int nb = std::min(kArgMaxBlocks, std::max(1, (n + 4095) / 4096));
    const int per_block = (n + nb - 1) / nb;
    launch_argmax_rows(dim3((unsigned) nb, (unsigned) n_rows), (cudaStream_t) stream, logits, n, per_block, idx_offset,
                       (ArgRow*) scratch, out_val, out_idx);
    check("argmax_rows_val_idx");
}

void argmax_merge_halves(const float* v0, const int32_t* i0, const float* v1, const int32_t* i1, int n_rows,
                         int32_t* out, void* stream) {
    if (n_rows <= 0) return;
    const int blocks = (n_rows + 255) / 256;
    argmax_merge_halves_kernel<<<dim3((unsigned) blocks), 256, 0, (cudaStream_t) stream>>>(
        v0, i0, v1, i1, n_rows, out);
    check("argmax_merge_halves");
}

uint64_t row_top_prob_scratch_bytes(int n_rows) { return (uint64_t) n_rows * sizeof(TopRow); }

void row_top_prob_split(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* scratch,
                        void* stream) {
    if (n_rows <= 0) return;
#if defined(__HIPCC__)
    const int top_blocks = (hip_fast_head_ops_arch() == 4) ? 16 : kTopBlocks;
    row_top_prob_split_kernel<<<dim3((unsigned) top_blocks, (unsigned) n_rows), (unsigned) (1024 / top_blocks), 0,
                                (cudaStream_t) stream>>>(logits, n_vocab, ids, probs, (TopRow*) scratch);
#else
    row_top_prob_split_kernel<<<dim3(kTopBlocks, (unsigned) n_rows), 1024 / kTopBlocks, 0, (cudaStream_t) stream>>>(
        logits, n_vocab, ids, probs, (TopRow*) scratch);
#endif
    check("row_top_prob_split");
}
#else
uint64_t argmax_rows_scratch_bytes(int) { return 0; }
void argmax_rows(const float*, int, int, void*, int32_t*, void*) {
    std::fprintf(stderr, "argmax_rows: not built for this backend\n");
    std::exit(1);
}
void argmax_rows_val_idx(const float*, int, int, int, void*, float*, int32_t*, void*) {
    std::fprintf(stderr, "argmax_rows_val_idx: not built for this backend\n");
    std::exit(1);
}
void argmax_merge_halves(const float*, const int32_t*, const float*, const int32_t*, int, int32_t*, void*) {
    std::fprintf(stderr, "argmax_merge_halves: not built for this backend\n");
    std::exit(1);
}
uint64_t row_top_prob_scratch_bytes(int) { return 0; }
void row_top_prob_split(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void*,
                        void* stream) {
    row_top_prob(logits, n_rows, n_vocab, ids, probs, stream);
}
#endif

namespace {
// grid (kNonfiniteBlocks, rows): block b of row t scans [b * per_block, +per_block) and writes its own word.  The
// test is on the bits (exponent all ones), so --use_fast_math cannot fold it away.
__global__ void logits_nonfinite_kernel(const float* __restrict__ logits, int n, int per_block, uint32_t* flags) {
    const int row = (int) blockIdx.y, b = (int) blockIdx.x;
    const float* l = logits + (size_t) row * n;
    const int lo = b * per_block, hi = min(n, lo + per_block);
    int bad = 0;
    for (int v = lo + (int) threadIdx.x; v < hi; v += (int) blockDim.x)
        bad |= (__float_as_uint(l[v]) & 0x7f800000u) == 0x7f800000u;
    bad = __syncthreads_or(bad);
    if (threadIdx.x == 0) flags[row * kNonfiniteBlocks + b] = bad ? 1u : 0u;
}
}  // namespace

void logits_nonfinite_rows(const float* logits, int n_rows, int n, uint32_t* flags, void* stream) {
    if (n_rows <= 0 || n <= 0) return;
    const int per_block = (n + kNonfiniteBlocks - 1) / kNonfiniteBlocks;
    logits_nonfinite_kernel<<<dim3((unsigned) kNonfiniteBlocks, (unsigned) n_rows), 256, 0, (cudaStream_t) stream>>>(
        logits, n, per_block, flags);
    check("logits_nonfinite_rows");
}

namespace {
__global__ void or_u32_rows_kernel(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, int n) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] |= src[i];
}
}  // namespace

void or_u32_rows(uint32_t* dst, const uint32_t* src, int n, void* stream) {
    if (n <= 0) return;
    const int blocks = (n + 255) / 256;
    or_u32_rows_kernel<<<dim3((unsigned) blocks), 256, 0, (cudaStream_t) stream>>>(dst, src, n);
    check("or_u32_rows");
}

bool multi_block_head_ops() {
#if defined(STRATA_HIP_GFX906)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_MULTI_BLOCK_ARGMAX");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env == 0) return false;
#if defined(__HIPCC__)
    const int a = hip_fast_head_ops_arch();
    if (env > 0) return a == 1 || a == 2 || a == 4;   // opt-in on wave32 HIP or wave64 gfx906
    return a == 1 || a == 4;
#else
    return true;
#endif
#endif
}

bool argmax_rows_wanted() {
#if defined(STRATA_HIP_GFX906)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_ARGMAX_ROWS");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0 && multi_block_head_ops();
#if defined(__HIPCC__)
    return multi_block_head_ops();
#else
    // sm_80 to sm_89, and sm_7x with STRATA_ARGMAX_ROWS_SM70=1: sample_tokens' greedy pick there is the one-block kernel (sm_90+ has the cluster kernel)
    static const bool want = [] {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
            return false;
        if (major == 7) {   // STRATA_ARGMAX_ROWS_SM70=1: opt-in on Volta (measured on sm_70 only)
            const char* e = std::getenv("STRATA_ARGMAX_ROWS_SM70");
            return e != nullptr && std::atoi(e) != 0;
        }
        return major == 8;
    }();
    return want && multi_block_head_ops();
#endif
#endif
}

namespace {
__global__ void window_ids_kernel(int32_t* steps, int window, int32_t* ids, long long stride) {
    const int q = blockIdx.y;
    int32_t* st = steps + q * 4;
    const int n_kv = st[1];
    const int start = n_kv > window ? n_kv - window : 0;
    const int width = n_kv - start;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x)
        ids[q * stride + j] = start + j;
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) st[3] = width;
}
}  // namespace

void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream) {
    window_ids_kernel<<<dim3(8, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(steps, window, ids, (long long) ids_stride);
    check("window_ids");
}

namespace {
// window_ids with a floor read from (mapped) memory when the kernel RUNS: the captured graph keeps the pointer, the
// value changes between sessions.  A floor of 0 gives window_ids' selection exactly (strata::kernels::window_start).
__global__ void window_ids_floor_kernel(int32_t* steps, int window, int32_t* ids, long long stride,
                                        const volatile int32_t* floor_cell) {
    const int q = blockIdx.y;
    int32_t* st = steps + q * 4;
    const int n_kv = st[1];
    const int start = strata::kernels::window_start(n_kv, window, *floor_cell);
    const int width = n_kv - start;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x)
        ids[q * stride + j] = start + j;
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) st[3] = width;
}
}  // namespace

void window_ids_floor(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, const int32_t* floor_cell,
                      void* stream) {
    window_ids_floor_kernel<<<dim3(8, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(steps, window, ids, (long long) ids_stride,
                                                                                    floor_cell);
    check("window_ids_floor");
}

void dense_steps(const int32_t* cells, int n, int32_t* steps, void* stream) {
    dense_steps_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(cells, n, steps);
    check("dense_steps");
}

void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin, bool commit,
                       void* conv_b1, const int32_t* bank_sel_d, const int32_t* t_main_d) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT ||
        (commit && (n_tok != 1 || t_begin != 0))) {
        std::fprintf(stderr, "gdn_conv_l2_multi: invalid arguments\n");
        std::exit(1);
    }
    gdn_conv_l2_multi_kernel<<<dim3((unsigned) (channels / S), (unsigned) n_tok), S, 0, (cudaStream_t) stream>>>(
        const_cast<float*>(history), qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, conv_b1, bank_sel_d,
        t_main_d);
    check("gdn_conv_l2_multi");
}

void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin, bool commit) {
    gdn_conv_l2_multi(history, qkv, conv_w, h, channels, qk_heads, eps, n_tok, stream, t_begin, commit, nullptr,
                      nullptr, nullptr);
}

void gdn_conv_l2_groups(const GdnConvGroups& groups, const float* qkv, const float* conv_w, float* h,
                        int channels, int qk_heads, float eps, bool commit, void* stream) {
    if (groups.n < 1 || groups.n > kVerifyMaxT || !qkv || !conv_w || !h || channels <= 0 || channels % S != 0) {
        std::fprintf(stderr, "gdn_conv_l2_groups: invalid arguments\n");
        std::exit(1);
    }
    int max_tok = 0;
    for (int i = 0; i < groups.n; ++i) {
        if (!groups.conv[i] || groups.first[i] < 0 || groups.ntok[i] < 1 ||
            groups.first[i] + groups.ntok[i] > kVerifyMaxT || (commit && groups.ntok[i] != 1)) {
            std::fprintf(stderr, "gdn_conv_l2_groups: invalid group %d\n", i);
            std::exit(1);
        }
        if (groups.ntok[i] > max_tok) max_tok = groups.ntok[i];
    }
    gdn_conv_l2_groups_kernel<<<dim3((unsigned) (channels / S), (unsigned) groups.n, (unsigned) max_tok), S, 0,
                                (cudaStream_t) stream>>>(groups, qkv, conv_w, h, channels, qk_heads, eps, commit);
    check("gdn_conv_l2_groups");
}

// BW-DENSE STRATA_SMALL_UNR bit 1: see gdn_ab_body (bw_dense_defaults.hpp: on for a 12.0 card, else off; the variable wins)
static int gdn_ab_fast(int n = 0) {
    static int per_dev[64];   // 0 unknown, else bit + 1
    const char* e = std::getenv("STRATA_SMALL_UNR");
#if defined(__HIPCC__)
    // HIP: bit 1 (STRATA_GDN_AB_Q4W) with bit 0 and q4_opt_enabled() on STRATA_RDNA23 cards / q4_lite n==2048 default
    if (e != nullptr) {
        const int b = (std::atoi(e) >> 1) & 1;
        return b != 0 && strata::core::q4_opt_enabled() ? 3 : b;
    }
#ifdef STRATA_Q4_OPT
    if (n == 2048 && strata::core::q4_opt_enabled()) return 3;
#endif
    (void) n;
    return 0;
#else
    if (e != nullptr) return (std::atoi(e) >> 1) & 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (!per_dev[dev]) {
        int ma = 0, mi = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = 1 + (ok ? ((strata::small_unr_default(ma, mi) >> 1) & 1) : 0);
    }
    return per_dev[dev] - 1;
#endif
}

namespace {
template <bool W64_ROW, bool LOW_VGPR = false>
void launch_gdn_conv_ab(dim3 grid, cudaStream_t st, int conv_blocks, float* hist, const float* qkv, const float* conv_w,
                        float* h, int channels, int qk_heads, float eps, int t_begin, bool commit, const float* x,
                        const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                        float* gate, float* beta, int n_embd, int h_v, int n_tok, int fast,
                        void* conv_b1, const int32_t* bank_sel_d, const int32_t* t_main_d) {
    switch (n_tok) {
        case 1: gdn_conv_ab_kernel<1, true, W64_ROW, LOW_VGPR><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast, conv_b1, bank_sel_d, t_main_d); break;
        case 2: gdn_conv_ab_kernel<2, true, W64_ROW, LOW_VGPR><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast, conv_b1, bank_sel_d, t_main_d); break;
        case 3: gdn_conv_ab_kernel<3, true, W64_ROW, LOW_VGPR><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast, conv_b1, bank_sel_d, t_main_d); break;
        case 4: gdn_conv_ab_kernel<4, true, W64_ROW, LOW_VGPR><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast, conv_b1, bank_sel_d, t_main_d); break;
        case 5: gdn_conv_ab_kernel<5, true, W64_ROW, LOW_VGPR><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast, conv_b1, bank_sel_d, t_main_d); break;
        case 6: gdn_conv_ab_kernel<6, true, W64_ROW, LOW_VGPR><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast, conv_b1, bank_sel_d, t_main_d); break;
        case 7: case 8: gdn_conv_ab_kernel<kVerifyNarrowT, false, W64_ROW, LOW_VGPR><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast, conv_b1, bank_sel_d, t_main_d); break;
        default: gdn_conv_ab_kernel<kVerifyMaxT, false, W64_ROW, LOW_VGPR><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast, conv_b1, bank_sel_d, t_main_d); break;
    }
}

template <bool NT_W>
void launch_gdn_conv_ab_1d(unsigned grid_x, cudaStream_t st, int conv_blocks, float* hist, const float* qkv,
                           const float* conv_w, float* h, int channels, int qk_heads, float eps, int t_begin,
                           bool commit, const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
                           const float* dt, const float* ssm_a, float* gate, float* beta, int n_embd, int h_v,
                           int n_tok, int fast, void* conv_b1, const int32_t* bank_sel_d,
                           const int32_t* t_main_d) {
    uint32_t conv_mul = 0u, conv_shift = 0u;
    if (conv_blocks > 1 && (conv_blocks & (conv_blocks - 1)) != 0) {
        uint32_t s = 0u;
        for (uint32_t d = (uint32_t) conv_blocks; d > 1u; d >>= 1) ++s;
        conv_mul = (uint32_t) (((1ULL << (32u + s)) + (uint64_t) (uint32_t) conv_blocks - 1ULL) /
                               (uint64_t) (uint32_t) conv_blocks);
        conv_shift = s;
    }
    switch (n_tok) {
        case 1: gdn_conv_ab_1d_kernel<1, true, NT_W><<<grid_x, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast, conv_b1, bank_sel_d, t_main_d, conv_mul, conv_shift); break;
        case 2: gdn_conv_ab_1d_kernel<2, true, NT_W><<<grid_x, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast, conv_b1, bank_sel_d, t_main_d, conv_mul, conv_shift); break;
        case 3: gdn_conv_ab_1d_kernel<3, true, NT_W><<<grid_x, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast, conv_b1, bank_sel_d, t_main_d, conv_mul, conv_shift); break;
        case 4: gdn_conv_ab_1d_kernel<4, true, NT_W><<<grid_x, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast, conv_b1, bank_sel_d, t_main_d, conv_mul, conv_shift); break;
        case 5: gdn_conv_ab_1d_kernel<5, true, NT_W><<<grid_x, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast, conv_b1, bank_sel_d, t_main_d, conv_mul, conv_shift); break;
        case 6: gdn_conv_ab_1d_kernel<6, true, NT_W><<<grid_x, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast, conv_b1, bank_sel_d, t_main_d, conv_mul, conv_shift); break;
        case 7: case 8: gdn_conv_ab_1d_kernel<kVerifyNarrowT, false, NT_W><<<grid_x, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast, conv_b1, bank_sel_d, t_main_d, conv_mul, conv_shift); break;
        default: gdn_conv_ab_1d_kernel<kVerifyMaxT, false, NT_W><<<grid_x, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast, conv_b1, bank_sel_d, t_main_d, conv_mul, conv_shift); break;
    }
}

template <bool W64_ROW, bool LOW_VGPR = false, int TOK_STRIDE = (W64_ROW ? 2 : 1)>
void launch_gdn_ab_multi(unsigned blocks, cudaStream_t st, const float* x, const uint16_t* w_alpha,
                         const uint16_t* w_beta, const float* dt, const float* ssm_a, float* gate, float* beta,
                         int n_embd, int h_v, int n_tok, int fast) {
    constexpr unsigned kThreads = W64_ROW ? (unsigned) (32 * TOK_STRIDE) : 64u;
    switch (n_tok) {
        case 1: gdn_ab_multi_kernel<1, true, W64_ROW, LOW_VGPR, TOK_STRIDE><<<blocks, kThreads, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 2: gdn_ab_multi_kernel<2, true, W64_ROW, LOW_VGPR, TOK_STRIDE><<<blocks, kThreads, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 3: gdn_ab_multi_kernel<3, true, W64_ROW, LOW_VGPR, TOK_STRIDE><<<blocks, kThreads, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 4: gdn_ab_multi_kernel<4, true, W64_ROW, LOW_VGPR, TOK_STRIDE><<<blocks, kThreads, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 5: gdn_ab_multi_kernel<5, true, W64_ROW, LOW_VGPR, TOK_STRIDE><<<blocks, kThreads, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 6: gdn_ab_multi_kernel<6, true, W64_ROW, LOW_VGPR, TOK_STRIDE><<<blocks, kThreads, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 7: case 8: gdn_ab_multi_kernel<kVerifyNarrowT, false, W64_ROW, LOW_VGPR, TOK_STRIDE><<<blocks, kThreads, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        default: gdn_ab_multi_kernel<kVerifyMaxT, false, W64_ROW, LOW_VGPR, TOK_STRIDE><<<blocks, kThreads, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
    }
}
}  // namespace

void gdn_conv_ab_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, int n_tok, int t_begin, bool commit, const float* x, const uint16_t* w_alpha,
                       const uint16_t* w_beta, const float* dt, const float* ssm_a, float* gate, float* beta, int n_embd,
                       int h_v, void* stream, void* conv_b1, const int32_t* bank_sel_d,
                       const int32_t* t_main_d) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT || n_embd % 8 != 0 ||
        (commit && (n_tok != 1 || t_begin != 0))) {
        std::fprintf(stderr, "gdn_conv_ab_multi: invalid arguments\n");
        std::exit(1);
    }
    const bool dev_w64 = is_wave64_dev();
    const bool ab_w64 = dev_w64 && ab_w64_on();
    const int conv_blocks = channels / S;
    cudaStream_t st = (cudaStream_t) stream;
    float* hist = const_cast<float*>(history);
    const int fast = gdn_ab_fast(n_embd);
#if defined(__HIPCC__)
    if (dev_w64) {
        if (gdn_ab_64blk_on() && n_embd == 2048) {
            const int ab_blocks = 2 * h_v;
            const unsigned grid_x = (unsigned) (ab_blocks + conv_blocks * n_tok);
            gdn_conv_ab_64blk_w64_kernel<<<grid_x, S, 0, st>>>(
                conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x,
                w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, conv_b1, bank_sel_d, t_main_d);
        } else if (ab_w64) {
            const dim3 grid((unsigned) (conv_blocks + 2 * h_v), (unsigned) n_tok);
            launch_gdn_conv_ab<true, false>(grid, st, conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin,
                                            commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast,
                                            conv_b1, bank_sel_d, t_main_d);
        } else {
            const dim3 grid((unsigned) (conv_blocks + (2 * h_v + 1) / 2), (unsigned) n_tok);
            launch_gdn_conv_ab<false, false>(grid, st, conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin,
                                             commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast,
                                             conv_b1, bank_sel_d, t_main_d);
        }
    } else if (gdn_convab_1d_on()) {
        const int ab_blocks = (2 * h_v + 1) / 2;
        const unsigned grid_x = (unsigned) (ab_blocks + conv_blocks * n_tok);
        launch_gdn_conv_ab_1d<false>(grid_x, st, conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin,
                                     commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast,
                                     conv_b1, bank_sel_d, t_main_d);
    } else {
        const dim3 grid((unsigned) (conv_blocks + (2 * h_v + 1) / 2), (unsigned) n_tok);
        launch_gdn_conv_ab<false, false>(grid, st, conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin,
                                         commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast,
                                         conv_b1, bank_sel_d, t_main_d);
    }
#else
    (void) dev_w64;
    (void) ab_w64;
    const dim3 grid((unsigned) (conv_blocks + (2 * h_v + 1) / 2), (unsigned) n_tok);
    launch_gdn_conv_ab<false, false>(grid, st, conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x,
                                     w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast, conv_b1, bank_sel_d,
                                     t_main_d);
#endif
    check("gdn_conv_ab_multi");
}

void gdn_conv_ab_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, int n_tok, int t_begin, bool commit, const float* x, const uint16_t* w_alpha,
                       const uint16_t* w_beta, const float* dt, const float* ssm_a, float* gate, float* beta, int n_embd,
                       int h_v, void* stream) {
    gdn_conv_ab_multi(history, qkv, conv_w, h, channels, qk_heads, eps, n_tok, t_begin, commit, x, w_alpha, w_beta,
                      dt, ssm_a, gate, beta, n_embd, h_v, stream, nullptr, nullptr, nullptr);
}

void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream,
                     void* conv_b1, const int32_t* bank_sel_d) {
    gdn_conv_commit_kernel<<<(unsigned) ((channels + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        history, qkv, channels, n_keep, conv_b1, bank_sel_d);
    check("gdn_conv_commit");
}

void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream) {
    gdn_conv_commit(history, qkv, channels, n_keep, stream, nullptr, nullptr);
}

bool gdn_commit_layers(float* state, int64_t state_stride, int64_t conv_off, const float* qkv, int64_t qkv_stride,
                       const float* h, int64_t h_stride, const float* gate, const float* beta, int64_t gb_stride,
                       int conv_channels, int h_k, int h_v, int n_max, int n_layers, const int32_t* n_keep, void* stream,
                       void* state_b1, const int32_t* bank_sel_d, int row0, const int32_t* row0_d) {
    // the per-layer commit's kernel choice (gdn_step_norm_multi below): only its state-only kernel is batched here
    static const bool per_layer = [] {
        const char* sp = std::getenv("STRATA_GDN_SPLIT");
        const char* cs = std::getenv("STRATA_GDN_COMMIT_SPLIT");
        const char* cb = std::getenv("STRATA_GDN_COMMIT_BATCH");
        const char* dbg = std::getenv("STRATA_DBG_GDN");
        const bool force_batch = cb != nullptr && cb[0] != '\0' && std::atoi(cb) != 0;
        return (!force_batch && sp && sp[0] == '1') || (cs && cs[0] == '0') || (dbg && dbg[0] == '1');
    }();
    // n_max: the window's rows (kVerifyLongT with --lookup-max-t; both kernels loop over the kept rows, no per-row arrays)
    if (per_layer || n_layers <= 0 || n_layers > 65535 || n_max < 1 || n_max > kVerifyLongT || n_keep == nullptr ||
        h_v <= 0 || h_k <= 0 || h_v % h_k != 0 || row0 < 0)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    void* const conv_b1 = state_b1 != nullptr ? static_cast<void*>(static_cast<float*>(state_b1) + conv_off) : nullptr;
    gdn_conv_commit_layers_kernel<<<dim3((unsigned) ((conv_channels + 255) / 256), (unsigned) n_layers), 256, 0, st>>>(
        state + conv_off, (long long) state_stride, qkv, (long long) qkv_stride, conv_channels, n_keep, conv_b1,
        bank_sel_d, row0, row0_d);
    gdn_step_commit_layers_kernel<<<dim3((unsigned) h_v, 4u, (unsigned) n_layers), dim3(32, RG), 0, st>>>(
        state, (long long) state_stride, h, (long long) h_stride, conv_channels, gate, beta, (long long) gb_stride, h_k, h_v,
        n_keep, state_b1, bank_sel_d, row0, row0_d);
    check("gdn_commit_layers");
    return true;
}

bool gdn_commit_layers(float* state, int64_t state_stride, int64_t conv_off, const float* qkv, int64_t qkv_stride,
                       const float* h, int64_t h_stride, const float* gate, const float* beta, int64_t gb_stride,
                       int conv_channels, int h_k, int h_v, int n_max, int n_layers, const int32_t* n_keep, void* stream) {
    return gdn_commit_layers(state, state_stride, conv_off, qkv, qkv_stride, h, h_stride, gate, beta, gb_stride,
                             conv_channels, h_k, h_v, n_max, n_layers, n_keep, stream, nullptr, nullptr, 0, nullptr);
}

void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    if (n_embd % 8 != 0 || n_tok < 1 || n_tok > kVerifyMaxT) {
        std::fprintf(stderr, "gdn_ab_multi: invalid arguments\n");
        std::exit(1);
    }
    const bool dev_w64 = is_wave64_dev();
    const bool ab_w64 = dev_w64 && ab_w64_on();
    cudaStream_t st = (cudaStream_t) stream;
    const int fast = gdn_ab_fast(n_embd);
#if defined(__HIPCC__)
    if (dev_w64 && gdn_ab_64blk_on() && n_embd == 2048) {
        gdn_ab_64blk_w64_kernel<<<(unsigned) (2 * h_v), 64u, 0, st>>>(
            x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
    } else if (ab_w64) {
        launch_gdn_ab_multi<true, false, 2>((unsigned) (2 * h_v), st, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd,
                                            h_v, n_tok, fast);
    } else if (n_tok > 8) {
        const dim3 grid((unsigned) ((2 * h_v + 1) / 2), (unsigned) ((n_tok + 7) / 8));
        gdn_ab_tiled8_kernel<<<grid, 64, 0, st>>>(
            x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast);
    } else {
        launch_gdn_ab_multi<false, false, 1>((unsigned) ((2 * h_v + 1) / 2), st, x, w_alpha, w_beta, dt, ssm_a, gate,
                                             beta, n_embd, h_v, n_tok, fast);
    }
#else
    (void) dev_w64;
    (void) ab_w64;
    if (n_tok > 8) {
        const dim3 grid((unsigned) ((2 * h_v + 1) / 2), (unsigned) ((n_tok + 7) / 8));
        gdn_ab_tiled8_kernel<<<grid, 64, 0, st>>>(
            x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast);
        check("gdn_ab_tiled8");
        return;
    }
    launch_gdn_ab_multi<false, false, 1>((unsigned) ((2 * h_v + 1) / 2), st, x, w_alpha, w_beta, dt, ssm_a, gate, beta,
                                         n_embd, h_v, n_tok, fast);
#endif
    check("gdn_ab_multi");
}

#if !defined(__HIPCC__)
void gdn_step_norm_groups_deferred(const GdnDeferredGroups& groups, const float* h, int C, const float* gate,
        const float* beta, const float* z, const float* gamma, float eps, float* y, int hk, int hv, void* stream) {
    if (groups.n < 1 || groups.n > kVerifyMaxT || !h || !gate || !beta || !z || !gamma || !y || hk <= 0 || hv <= 0 || hv % hk || C < S * (2 * hk + hv)) {
        std::fprintf(stderr, "gdn_step_norm_groups_deferred: invalid arguments\n"); std::abort();
    }
    for (int i = 0; i < groups.n; ++i) {
        if (!groups.state[i] || !groups.deferred[i] || groups.ntok[i] != 1 || groups.first[i] < 0 || groups.first[i] >= kVerifyMaxT) {
            std::fprintf(stderr, "gdn_step_norm_groups_deferred: invalid group %d\n", i); std::abort();
        }
    }
    gdn_deferred_kernel<<<dim3((unsigned)hv, (unsigned)groups.n), dim3(S, RG), 0, (cudaStream_t)stream>>>(groups, h, C, gate, beta, z, gamma, eps, y, hk, hv);
    check("gdn_step_norm_groups_deferred");
}

void gdn_deferred_flush(float* state, GdnDeferredHead* deferred, int hv, void* stream) {
    if (!state || !deferred || hv <= 0) { std::fprintf(stderr, "gdn_deferred_flush: invalid arguments\n"); std::abort(); }
    gdn_deferred_flush_kernel<<<(unsigned)hv, dim3(S, RG), 0, (cudaStream_t)stream>>>(state, deferred, hv);
    check("gdn_deferred_flush");
}
#endif  // !__HIPCC__


void gdn_step_norm_groups(const GdnGroups& groups, const float* h, int conv_channels, const float* gate, const float* beta,
                          const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, bool commit,
                          void* stream, bool state_only) {
    if (groups.n < 1 || groups.n > kVerifyMaxT || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k) {
        std::fprintf(stderr, "gdn_step_norm_groups: invalid arguments\n");
        std::exit(1);
    }
    for (int i = 0; i < groups.n; ++i)
        if (!groups.state[i] || groups.ntok[i] < 1 || groups.ntok[i] > kVerifyMaxT || (commit && !groups.keep[i])) {
            std::fprintf(stderr, "gdn_step_norm_groups: invalid group %d\n", i);
            std::exit(1);
        }
    const dim3 g1((unsigned) h_v, (unsigned) groups.n), b1(S, RG);
    // the kernel gdn_step_norm_multi picks for these calls: a window's rows (all outputs, no keep) or a commit of
    // one-row groups (keep, t_out_begin 0)
    if (commit)
        gdn_step_norm_multi_kernel<false, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, state_only ? kVerifyMaxT : 0, nullptr, groups);
    else
        gdn_step_norm_multi_kernel<true, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, nullptr, groups);
    check("gdn_step_norm_groups");
}

namespace {
template <bool V2>
void launch_gdn_step_split_v(
        bool w64, bool out, bool fuse_norm, cudaStream_t st,
        float* state, const float* h, int conv_channels, const float* gate, const float* beta,
        float* y, int h_k, int h_v, int n_tok, const int32_t* n_keep, int t_out_begin,
        const float* z, const float* gamma, float eps, GdnQ81* xq, int* gdn_done,
        void* state_b1, const int32_t* bank_sel_d, const int32_t* t_main_d) {
    if (w64) {
        const dim3 grid((unsigned) h_v, S / GS_COLS16);
        if (!out) {
            gdn_step_split16_w64_kernel<false, false, false, V2><<<grid, GS_COLS16 * RG, 0, st>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin,
                nullptr, nullptr, 0.0f, nullptr, nullptr, state_b1, bank_sel_d, t_main_d);
        } else if (fuse_norm) {
            if (xq) {
                gdn_step_split16_w64_kernel<true, true, true, V2><<<grid, GS_COLS16 * RG, 0, st>>>(
                    state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin,
                    z, gamma, eps, xq, gdn_done, state_b1, bank_sel_d, t_main_d);
            } else {
                gdn_step_split16_w64_kernel<true, true, false, V2><<<grid, GS_COLS16 * RG, 0, st>>>(
                    state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin,
                    z, gamma, eps, nullptr, gdn_done, state_b1, bank_sel_d, t_main_d);
            }
        } else {
            gdn_step_split16_w64_kernel<true, false, false, V2><<<grid, GS_COLS16 * RG, 0, st>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin,
                nullptr, nullptr, 0.0f, nullptr, nullptr, state_b1, bank_sel_d, t_main_d);
        }
    } else {
        const dim3 grid((unsigned) h_v, S / GS_COLS8);
        if (!out) {
            gdn_step_split8_w32_kernel<false, false, false, V2><<<grid, GS_COLS8 * RG, 0, st>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin,
                nullptr, nullptr, 0.0f, nullptr, nullptr, state_b1, bank_sel_d, t_main_d);
        } else if (fuse_norm) {
            if (xq) {
                gdn_step_split8_w32_kernel<true, true, true, V2><<<grid, GS_COLS8 * RG, 0, st>>>(
                    state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin,
                    z, gamma, eps, xq, gdn_done, state_b1, bank_sel_d, t_main_d);
            } else {
                gdn_step_split8_w32_kernel<true, true, false, V2><<<grid, GS_COLS8 * RG, 0, st>>>(
                    state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin,
                    z, gamma, eps, nullptr, gdn_done, state_b1, bank_sel_d, t_main_d);
            }
        } else {
            gdn_step_split8_w32_kernel<true, false, false, V2><<<grid, GS_COLS8 * RG, 0, st>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin,
                nullptr, nullptr, 0.0f, nullptr, nullptr, state_b1, bank_sel_d, t_main_d);
        }
    }
}

void launch_gdn_step_split_v3(
        bool w64, bool out, bool fuse_norm, cudaStream_t st,
        float* state, const float* h, int conv_channels, const float* gate, const float* beta,
        float* y, int h_k, int h_v, int n_tok, const int32_t* n_keep, int t_out_begin,
        const float* z, const float* gamma, float eps, GdnQ81* xq, int* gdn_done,
        void* state_b1, const int32_t* bank_sel_d, const int32_t* t_main_d) {
    const dim3 grid((unsigned) h_v, S / GS_COLS16);
    if (w64) {
        if (!out) {
            gdn_step_split16_w64_v3_kernel<false, false, false><<<grid, GS_COLS16 * RG, 0, st>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin,
                nullptr, nullptr, 0.0f, nullptr, nullptr, state_b1, bank_sel_d, t_main_d);
        } else if (fuse_norm) {
            if (xq) {
                gdn_step_split16_w64_v3_kernel<true, true, true><<<grid, GS_COLS16 * RG, 0, st>>>(
                    state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin,
                    z, gamma, eps, xq, gdn_done, state_b1, bank_sel_d, t_main_d);
            } else {
                gdn_step_split16_w64_v3_kernel<true, true, false><<<grid, GS_COLS16 * RG, 0, st>>>(
                    state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin,
                    z, gamma, eps, nullptr, gdn_done, state_b1, bank_sel_d, t_main_d);
            }
        } else {
            gdn_step_split16_w64_v3_kernel<true, false, false><<<grid, GS_COLS16 * RG, 0, st>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin,
                nullptr, nullptr, 0.0f, nullptr, nullptr, state_b1, bank_sel_d, t_main_d);
        }
    } else {
        if (!out) {
            gdn_step_split16_w32_v3_kernel<false, false, false><<<grid, GS_COLS16 * RG, 0, st>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin,
                nullptr, nullptr, 0.0f, nullptr, nullptr, state_b1, bank_sel_d, t_main_d);
        } else if (fuse_norm) {
            if (xq) {
                gdn_step_split16_w32_v3_kernel<true, true, true><<<grid, GS_COLS16 * RG, 0, st>>>(
                    state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin,
                    z, gamma, eps, xq, gdn_done, state_b1, bank_sel_d, t_main_d);
            } else {
                gdn_step_split16_w32_v3_kernel<true, true, false><<<grid, GS_COLS16 * RG, 0, st>>>(
                    state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin,
                    z, gamma, eps, nullptr, gdn_done, state_b1, bank_sel_d, t_main_d);
            }
        } else {
            gdn_step_split16_w32_v3_kernel<true, false, false><<<grid, GS_COLS16 * RG, 0, st>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin,
                nullptr, nullptr, 0.0f, nullptr, nullptr, state_b1, bank_sel_d, t_main_d);
        }
    }
}
}  // namespace

void gdn_step_norm_groups_q8(const GdnGroups& groups, const float* h, int conv_channels, const float* gate, const float* beta,
                             const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, bool commit,
                             void* stream, bool state_only, void* xq_out) {
    if (commit || xq_out == nullptr) {
        gdn_step_norm_groups(groups, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, commit, stream, state_only);
        return;
    }
    if (groups.n < 1 || groups.n > kVerifyMaxT || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k) {
        std::fprintf(stderr, "gdn_step_norm_groups_q8: invalid arguments\n");
        std::exit(1);
    }
    for (int i = 0; i < groups.n; ++i)
        if (!groups.state[i] || groups.ntok[i] < 1 || groups.ntok[i] > kVerifyMaxT) {
            std::fprintf(stderr, "gdn_step_norm_groups_q8: invalid group %d\n", i);
            std::exit(1);
        }
    const dim3 g1((unsigned) h_v, (unsigned) groups.n), b1(S, RG);
    gdn_step_norm_multi_kernel<true, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
        nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, (GdnQ81*) xq_out, groups);
    check("gdn_step_norm_groups_q8");
}
void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin, void* xq_out, int* gdn_done,
                         void* state_b1, const int32_t* bank_sel_d, const int32_t* t_main_d) {
    if (vk_selftest_auto_on()) maybe_run_vk_selftest_once(stream);
    GdnQ81* const xq = static_cast<GdnQ81*>(xq_out);   // S26: non-null = also the outputs' q8_1 (STRATA_QFUSE)
    // n_tok: up to kVerifyLongT (a long window's second token group replays the state from its first token); the
    // default kernels loop over the tokens, the STRATA_GDN_SPLIT ones hold kVerifyMaxT per thread
    static const int split_min_t = [] {
        if (const char* v = std::getenv("STRATA_GDN_SPLIT")) {
            if (v[0] == '\0' || v[0] == '0') return 0;
            const int n = std::atoi(v);
            return n > 1 ? n : 2;
        }
#if !defined(__HIPCC__)
        if constexpr (kVerifyMaxT >= 16) {
            if (!strata::qwen_defaults_026()) {
                int dev = 0, maj = 0, mnr = 0;
                if (cudaGetDevice(&dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                    (strata::sm120_default(maj, mnr) || (strata::cc_of(maj, mnr) == 86 && strata::sm86_series())) && strata::nv8211_device(dev)) {
                    return 16;
                }
                (void) cudaGetLastError();
            }
        }
#endif
        return 0;
    }();
    const bool split = split_min_t > 0;
    if (!state || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k || n_tok < 1 ||
        n_tok > (split ? kVerifyMaxT : kVerifyLongT)) {
        std::fprintf(stderr, "gdn_step_norm_multi: invalid arguments\n");
        std::exit(1);
    }
    static const bool dbg = [] { const char* e = std::getenv("STRATA_DBG_GDN"); return e && e[0] == '1'; }();
    auto launch_out_norm = [&]() {
        const dim3 ng((unsigned) h_v, (unsigned) (n_tok - t_out_begin));
        static const bool out_norm_128 = [] {
            const char* v = std::getenv("STRATA_GDN_OUT_NORM_128");
            return v == nullptr || *v == '\0' || std::atoi(v) != 0;
        }();
        if (xq) {
            if (out_norm_128)
                gdn_out_norm_kernel<true, 1><<<ng, dim3(S, 1), 0, (cudaStream_t) stream>>>(z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
            else
                gdn_out_norm_kernel<true, RG><<<ng, dim3(S, RG), 0, (cudaStream_t) stream>>>(z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
        } else {
            gdn_out_norm_kernel<false, RG><<<ng, dim3(S, RG), 0, (cudaStream_t) stream>>>(z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
        }
    };
    const bool w1 = gdn_w1_on();
    const bool w64 = is_wave64_dev();
    const int v3 = w64 ? gdn_step_v3_w64_mode() : gdn_step_v3_w32_mode();
    const bool h_aligned = (((uintptr_t) h & (w64 ? 7u : 15u)) == 0u) && ((conv_channels & 3) == 0);
    if ((w1 || v3 > 0) && !dbg && h_aligned && t_out_begin >= 0) {
        const bool out = t_out_begin < n_tok;
        const bool fuse_norm = out && gdn_fuse_norm_on() && gdn_done != nullptr && n_keep == nullptr;
        const cudaStream_t st = (cudaStream_t) stream;
        if (v3 > 0) {
            launch_gdn_step_split_v3(w64, out, fuse_norm, st, state, h, conv_channels, gate, beta, y,
                                     h_k, h_v, n_tok, n_keep, t_out_begin, z, gamma, eps, xq, gdn_done,
                                     state_b1, bank_sel_d, t_main_d);
        } else if (gdn_step_v2_on()) {
            launch_gdn_step_split_v<true>(w64, out, fuse_norm, st, state, h, conv_channels, gate, beta, y,
                                          h_k, h_v, n_tok, n_keep, t_out_begin, z, gamma, eps, xq, gdn_done,
                                          state_b1, bank_sel_d, t_main_d);
        } else {
            launch_gdn_step_split_v<false>(w64, out, fuse_norm, st, state, h, conv_channels, gate, beta, y,
                                           h_k, h_v, n_tok, n_keep, t_out_begin, z, gamma, eps, xq, gdn_done,
                                           state_b1, bank_sel_d, t_main_d);
        }
        if (out && !fuse_norm) launch_out_norm();
        check(v3 > 0 ? "gdn_step_norm_multi (v3)" : "gdn_step_norm_multi (w1)");
        return;
    }
#if !defined(__HIPCC__) && STRATA_VERIFY_MAX_T >= 16
    {
        // STRATA_GDN_W64_PIPE: 0-ULP bit-exact double-buffered cp.async.cg GDN recurrence + 128-thread norm.
        // Default 1 on desktop sm_120 (sm_121 Spark excluded) for T>=16 (WARPS=1, 512 CTAs, 0 __syncthreads());
        // =0 disables; =2 (256 CTAs) / =4 (128 CTAs) warp ablations for T>=16; =8 applies WARPS=1 to T>=2.
        static const int w64_pipe_mode = [] {
            cudaFuncAttributes fa{};
            const bool bin_ok = cudaFuncGetAttributes(&fa, gdn_step_w64_pipe_kernel<1, 4, true, true>) == cudaSuccess &&
                                fa.binaryVersion >= 80;
            if (!bin_ok) {
                (void) cudaGetLastError();
                return 0;
            }
            if (const char* v = std::getenv("STRATA_GDN_W64_PIPE")) {
                if (v[0] == '\0' || v[0] == '0') return 0;
                const int m = std::atoi(v);
                return (m == 1 || m == 2 || m == 4 || m == 8) ? m : 1;
            }
            if (!strata::qwen_defaults_026() && strata::sm120_series() && fa.binaryVersion >= 90) {
                int dev = 0, maj = 0, mnr = 0;
                if (cudaGetDevice(&dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                    strata::is_sm120(maj, mnr) && strata::nv8211_device(dev)) {
                    return 1;
                }
                (void) cudaGetLastError();
            }
            return 0;
        }();
        const int pipe_min_t = (w64_pipe_mode == 8) ? 2 : 16;
        const bool pipe_align = (((uintptr_t) h & 15u) == 0) && ((conv_channels & 3) == 0);
        if (w64_pipe_mode > 0 && pipe_align && n_tok >= pipe_min_t && n_tok <= kVerifyMaxT) {
            cudaStream_t st = (cudaStream_t) stream;
            const bool want_out = (t_out_begin < n_tok);
            const bool ro_state = (n_keep == nullptr);
            auto launch_pipe = [&](auto warps_tag) {
                constexpr int W = decltype(warps_tag)::value;
                const dim3 gridw((unsigned) h_v, S / (GS_COLS8 * W));
                const dim3 blockw(W * 32);
                if (want_out && ro_state)
                    launch_pdl(gdn_step_w64_pipe_kernel<W, 4, true, true>, gridw, blockw, 0, st,
                               state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, nullptr, t_out_begin);
                else if (want_out && !ro_state)
                    launch_pdl(gdn_step_w64_pipe_kernel<W, 4, true, false>, gridw, blockw, 0, st,
                               state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
                else if (!want_out && ro_state)
                    return;   // no outputs and read-only state: no-op
                else
                    launch_pdl(gdn_step_w64_pipe_kernel<W, 4, false, false>, gridw, blockw, 0, st,
                               state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
            };
            if (w64_pipe_mode == 2) launch_pipe(std::integral_constant<int, 2>{});
            else if (w64_pipe_mode == 4) launch_pipe(std::integral_constant<int, 4>{});
            else launch_pipe(std::integral_constant<int, 1>{});
            if (want_out) {
                const dim3 ng((unsigned) h_v, (unsigned) (n_tok - t_out_begin));
                if (xq) launch_pdl(gdn_out_norm_pdl_128_kernel<true>, ng, dim3(S), 0, st,
                                   z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
                else launch_pdl(gdn_out_norm_pdl_128_kernel<false>, ng, dim3(S), 0, st,
                                z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
            }
            check("gdn_step_norm_multi (w64_pipe)");
            return;
        }
        static const int bv8_min_t = [] {
            cudaFuncAttributes fa{};
            const bool bin_ok = cudaFuncGetAttributes(&fa, gdn_step_split8_kernel<true, true>) == cudaSuccess &&
                                fa.binaryVersion >= 75;
            if (!bin_ok) {
                (void) cudaGetLastError();
                return 0;
            }
            if (const char* v = std::getenv("STRATA_GDN_BV8")) {
                if (v[0] == '\0' || v[0] == '0') return 0;
                const int n = std::atoi(v);
                return n > 1 ? n : 2;
            }
            if (!strata::qwen_defaults_026() && strata::sm120_series() && fa.binaryVersion >= 90) {
                int dev = 0, maj = 0, mnr = 0;
                if (cudaGetDevice(&dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                    strata::is_sm120(maj, mnr) && strata::nv8211_device(dev)) {
                    return 2;
                }
                (void) cudaGetLastError();
            }
            return 0;
        }();
        // Clamp default BV8 (bv8_min_t < 16) to T <= 15: T=4 (-15.2%) & T=8 (-32.6%) saturate all 170 SMs
        // with 512 1-warp CTAs, while T=16..64 stay on the 128-CTA split kernel (4x fewer redundant k/q loads).
        const int bv8_max_t = (bv8_min_t < 16) ? 15 : kVerifyMaxT;
        if (bv8_min_t > 0 && t_out_begin < n_tok && n_tok <= bv8_max_t && (n_tok - t_out_begin >= bv8_min_t)) {
            const dim3 grid8((unsigned) h_v, S / GS_COLS8);
            cudaStream_t st = (cudaStream_t) stream;
            if (n_keep == nullptr) {
                launch_pdl(gdn_step_split8_kernel<true, true>, grid8, dim3(32), 0, st,
                           state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, nullptr, t_out_begin);
            } else {
                launch_pdl(gdn_step_split8_kernel<true, false>, grid8, dim3(32), 0, st,
                           state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
            }
            const dim3 ng((unsigned) h_v, (unsigned) (n_tok - t_out_begin));
            if (xq) launch_pdl(gdn_out_norm_pdl_kernel<true>, ng, dim3(S, RG), 0, st, z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
            else launch_pdl(gdn_out_norm_pdl_kernel<false>, ng, dim3(S, RG), 0, st, z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
            check("gdn_step_norm_multi (bv8)");
            return;
        }
    }
#endif
    // S26: the split runs where it is faster (n_tok >= split_min_t; STRATA_GDN_SPLIT=16 keeps T<=15 on single-kernel
    // fused path for fresh decode while saturating all 82 SMs with 128 blocks at T=16..64!)
    if (split && (t_out_begin >= n_tok ? (n_tok >= split_min_t) : (n_tok - t_out_begin >= split_min_t))) {
        const dim3 grid((unsigned) h_v, S / GS_COLS), block(GS_COLS, RG);
        constexpr int kReplayWideT = kVerifyMaxT > 16 ? 16 : kVerifyMaxT;
        if (t_out_begin >= n_tok && n_tok <= kReplayWideT) {   // no outputs (the commit): the state only
            if (n_tok > kVerifyNarrowT)
                gdn_state_replay_kernel<kReplayWideT><<<grid, block, 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, h_k, h_v, n_tok, n_keep, state_b1, bank_sel_d);
            else
                gdn_state_replay_kernel<kVerifyNarrowT><<<grid, block, 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, h_k, h_v, n_tok, n_keep, state_b1, bank_sel_d);
        } else if (t_out_begin >= n_tok && state_b1 == nullptr) {
            if (n_keep != nullptr) {
                gdn_step_commit_kernel<false><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
            } else {
                gdn_step_split_kernel<false><<<grid, block, 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, nullptr, t_out_begin);
            }
        } else if (t_out_begin >= n_tok) {
            gdn_step_split_kernel<false><<<grid, block, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin, state_b1, bank_sel_d,
                t_main_d);
        } else {
            gdn_step_split_kernel<true><<<grid, block, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin, state_b1, bank_sel_d,
                t_main_d);
            launch_out_norm();
        }
        check("gdn_step_norm_multi (split)");
        return;
    }
    static const bool commit_split = [] {
        const char* e = std::getenv("STRATA_GDN_COMMIT_SPLIT");
        return !e || e[0] != '0';
    }();
    if (commit_split && state_b1 == nullptr && n_keep != nullptr && t_out_begin >= n_tok) {
        if (dbg) gdn_step_commit_kernel<true><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
        else gdn_step_commit_kernel<false><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
        check("gdn_step_commit");
        return;
    }
    const dim3 g1((unsigned) h_v), b1(S, RG);
    const bool all_out = n_keep == nullptr && t_out_begin <= 0;
    if (xq && t_out_begin < n_tok) {
        if (all_out) gdn_step_norm_multi_kernel<true, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, xq, GdnGroups{},
            state_b1, bank_sel_d, t_main_d);
        else gdn_step_norm_multi_kernel<false, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, xq, GdnGroups{},
            state_b1, bank_sel_d, t_main_d);
    } else if (all_out) {
        gdn_step_norm_multi_kernel<true, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, nullptr, GdnGroups{},
            state_b1, bank_sel_d, t_main_d);
    } else {
        gdn_step_norm_multi_kernel<false, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, nullptr,
            GdnGroups{}, state_b1, bank_sel_d, t_main_d);
    }
    check("gdn_step_norm_multi");
}

void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin, void* xq_out, int* gdn_done) {
    gdn_step_norm_multi(state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, stream,
                        t_out_begin, xq_out, gdn_done, nullptr, nullptr, nullptr);
}

namespace {
// the GPU's clock in ns (the same sources as gpu_stamp_kernel)
__device__ __forceinline__ unsigned long long strata_now_ns() {
    unsigned long long t;
#if defined(__gfx906__)
    t = wall_clock64() * 40ull;
#elif defined(__HIPCC__)
    t = wall_clock64() * 10ull;
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
#endif
    return t;
}

__global__ void wait_flag_ge_kernel(const volatile uint32_t* flag, uint32_t value) {
#if defined(__HIPCC__) && defined(_WIN32)
    // Windows WDDM enforces a strict 2,000 ms TdrDelay; cap a single spin to 1,200 ms so an extreme
    // host/NVMe stall never resets the display driver.
    constexpr unsigned long long kWddmTdrEscapeNs = 1'200'000'000ull;
    const unsigned long long t0 = strata_now_ns();
    uint32_t iter = 0;
    while (*flag < value) {
        strata_spin_pause();
        if ((++iter & 255u) == 0u && strata_now_ns() - t0 > kWddmTdrEscapeNs) break;
    }
#else
    while (*flag < value) strata_spin_pause();
#endif
    __threadfence_system();
}

// the overlapped split's hand-off wait, bounded: spin until *flag >= value, or give up after timeout_ns (0: never),
// marking *err = 1 (mapped) so the host fails the window instead of using a stale hand-off.  The window's later
// kernels still run (on whatever the hand-off buffer holds) so the graph completes and no stream is left hanging.
__global__ void wait_handoff_kernel(const volatile uint32_t* flag, uint32_t value, uint32_t* err,
                                    unsigned long long timeout_ns) {
#if defined(__HIPCC__) && defined(_WIN32)
    constexpr unsigned long long kWddmCapNs = 1'200'000'000ull;
    if (timeout_ns == 0ull || timeout_ns > kWddmCapNs) timeout_ns = kWddmCapNs;
#endif
    const unsigned long long t0 = timeout_ns ? strata_now_ns() : 0ull;
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    unsigned sleep_ns = 100u;
#endif
    uint32_t iter = 0;
    while (*flag < value) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __nanosleep(sleep_ns);
        if (sleep_ns < 1000u) sleep_ns = sleep_ns < 500u ? (sleep_ns << 1) : 1000u;
#elif defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_s_sleep(2);
#else
        strata_spin_pause();
#endif
        if (timeout_ns && (++iter & 255u) == 0u && strata_now_ns() - t0 > timeout_ns) {
            *(volatile uint32_t*) err = 1u;
            __threadfence_system();
            return;
        }
    }
    __threadfence_system();
}

template <bool COHERENT_SPIN = false>
__global__ void wait_handoff_gen_kernel(const uint32_t* flag, const uint32_t* expected_val, uint32_t* err,
                                        unsigned long long timeout_ns) {
#if defined(__HIPCC__) && defined(_WIN32)
    constexpr unsigned long long kWddmCapNs = 1'200'000'000ull;
    if (timeout_ns == 0ull || timeout_ns > kWddmCapNs) timeout_ns = kWddmCapNs;
#endif
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t target = __hip_atomic_load(expected_val, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    const uint32_t target = *(const volatile uint32_t*) expected_val;
#endif
    const unsigned long long t0 = timeout_ns ? strata_now_ns() : 0ull;
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    unsigned sleep_ns = 100u;
#endif
    uint32_t iter = 0;
    for (;;) {
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t cur = __hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        const uint32_t cur = *(const volatile uint32_t*) flag;
#endif
        if (cur >= target) break;
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __nanosleep(sleep_ns);
        if (sleep_ns < 1000u) sleep_ns = sleep_ns < 500u ? (sleep_ns << 1) : 1000u;
#elif defined(__HIP_DEVICE_COMPILE__)
        if constexpr (COHERENT_SPIN) {
            __builtin_amdgcn_s_sleep(8);
        } else {
            __builtin_amdgcn_s_sleep(4);
        }
#else
        strata_spin_pause();
#endif
        if (timeout_ns && (++iter & 255u) == 0u && strata_now_ns() - t0 > timeout_ns) {
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_nontemporal_store(1u, err);
#else
            *(volatile uint32_t*) err = 1u;
#endif
            __threadfence_system();
            return;
        }
    }
    __threadfence_system();
}

template <bool HAS_GEN>
__device__ __forceinline__ void handoff_publish_finish(uint32_t* counter, uint32_t* flag,
                                                       const uint32_t* expected_val,
                                                       const volatile uint32_t* drop) {
    __threadfence_system();   // this thread's stores reach host memory before the block counts itself done
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t prev = atomicAdd(counter, 1u);
        if (prev == gridDim.x - 1) {   // every block's payload is out: raise the next stage's flag
#if defined(__HIP_DEVICE_COMPILE__)
            (void) atomicExch(counter, 0u);
#else
            *(volatile uint32_t*) counter = 0u;
#endif
            __threadfence_system();
            if (drop == nullptr || *drop == 0u) {   // test hook (STRATA_TEST_HANDOFF_DROP): a lost publish
                if constexpr (HAS_GEN) {
#if defined(__HIP_DEVICE_COMPILE__)
                    const uint32_t gen = __hip_atomic_load(expected_val, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                    __threadfence_system();
                    __builtin_nontemporal_store(gen, flag);
                    __threadfence_system();
#else
                    const uint32_t gen = *(const volatile uint32_t*) expected_val;
                    __threadfence_system();
                    *(volatile uint32_t*) flag = gen;
                    __threadfence_system();
#endif
                } else {
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_nontemporal_store(1u, flag);
#else
                    *(volatile uint32_t*) flag = 1u;
#endif
                    __threadfence_system();
                }
            }
        }
    }
}

template <bool HAS_GEN = false>
__global__ void handoff_publish_kernel(float* dst, const float* __restrict__ a, int64_t na, const float* __restrict__ b,
                                       int64_t nb, const float* __restrict__ c, int64_t nc, uint32_t* counter,
                                       uint32_t* flag, const uint32_t* expected_val, const volatile uint32_t* drop) {
    const int64_t n = na + nb + nc;
    volatile float* const out = dst;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[i] = i < na ? a[i] : i < na + nb ? b[i - na] : c[i - na - nb];
    handoff_publish_finish<HAS_GEN>(counter, flag, expected_val, drop);
}

template <bool HAS_GEN = false>
__global__ void handoff_publish_f4_kernel(float* dst, const float4* __restrict__ a4, int64_t na4,
                                          const float4* __restrict__ b4, int64_t nb4, const float4* __restrict__ c4,
                                          int64_t nc4, uint32_t* counter, uint32_t* flag, const uint32_t* expected_val,
                                          const volatile uint32_t* drop) {
    const int64_t n4 = na4 + nb4 + nc4;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        const float4 v = i < na4 ? a4[i] : i < na4 + nb4 ? b4[i - na4] : c4[i - na4 - nb4];
        volatile float* const out = dst + i * 4;
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
        out[3] = v.w;
    }
    handoff_publish_finish<HAS_GEN>(counter, flag, expected_val, drop);
}

template <bool HAS_GEN = false>
__global__ void handoff_publish_f4_vec4_kernel(float* dst, const float4* __restrict__ a4, int64_t na4,
                                               const float4* __restrict__ b4, int64_t nb4, const float4* __restrict__ c4,
                                               int64_t nc4, uint32_t* counter, uint32_t* flag,
                                               const uint32_t* expected_val, const volatile uint32_t* drop) {
#if defined(__HIPCC__)
    typedef float f4_t __attribute__((ext_vector_type(4)));
    f4_t* __restrict__ dst4 = reinterpret_cast<f4_t*>(dst);
    const int64_t n4 = na4 + nb4 + nc4;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        const float4 v = i < na4 ? a4[i] : i < na4 + nb4 ? b4[i - na4] : c4[i - na4 - nb4];
        const f4_t vec = {v.x, v.y, v.z, v.w};
        __builtin_nontemporal_store(vec, dst4 + i);
    }
    handoff_publish_finish<HAS_GEN>(counter, flag, expected_val, drop);
#else
    (void) dst; (void) a4; (void) na4; (void) b4; (void) nb4; (void) c4; (void) nc4;
    (void) counter; (void) flag; (void) expected_val; (void) drop;
#endif
}

__global__ void handoff_unpack_f4_kernel(float4* __restrict__ R4, float4* __restrict__ bo4, float4* __restrict__ inj4,
                                         const float4* __restrict__ hin4, int64_t nr4, int64_t nb4, int64_t ni4,
                                         int64_t rr4 = 0, int64_t br4 = 0, int64_t ir4 = 0,
                                         const int32_t* __restrict__ hoff_sel_d = nullptr) {
#if defined(__HIPCC__)
    const int64_t nr = nr4 * 4, nb = nb4 * 4, n = (nr4 + nb4 + ni4) * 4;
    const int64_t rr = rr4 * 4, br = br4 * 4, ir = ir4 * 4;
#if defined(__HIP_DEVICE_COMPILE__)
    const int64_t src_T = hoff_sel_d != nullptr
        ? (int64_t) __hip_atomic_load(hoff_sel_d, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) : 0;
    const bool use_sel = (src_T > 0);
    const int64_t row_off = use_sel
        ? (int64_t) __hip_atomic_load(hoff_sel_d + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) : 0;
#else
    const int64_t src_T = hoff_sel_d != nullptr ? (int64_t) hoff_sel_d[0] : 0;
    const bool use_sel = (src_T > 0);
    const int64_t row_off = use_sel ? (int64_t) hoff_sel_d[1] : 0;
#endif
    const int64_t r_base = use_sel ? (row_off * rr) : 0;
    const int64_t b_base = use_sel ? (src_T * rr + row_off * br) : nr;
    const int64_t i_base = use_sel ? (src_T * (rr + br) + row_off * ir) : (nr + nb);
    const volatile float* __restrict__ hin = reinterpret_cast<const volatile float*>(hin4);
    float* __restrict__ R = reinterpret_cast<float*>(R4);
    float* __restrict__ bo = reinterpret_cast<float*>(bo4);
    float* __restrict__ inj = reinterpret_cast<float*>(inj4);
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t src_i = (i < nr) ? (r_base + i)
                            : (i < nr + nb) ? (b_base + (i - nr))
                                            : (i_base + (i - nr - nb));
        const float v = hin[src_i];
        if (i < nr) R[i] = v;
        else if (i < nr + nb) bo[i - nr] = v;
        else inj[i - nr - nb] = v;
    }
#else
    const int64_t n4 = nr4 + nb4 + ni4;
    const int64_t src_T = hoff_sel_d != nullptr ? (int64_t) hoff_sel_d[0] : 0;
    const bool use_sel = (src_T > 0);
    const int64_t row_off = use_sel ? (int64_t) hoff_sel_d[1] : 0;
    const int64_t r_base4 = use_sel ? (row_off * rr4) : 0;
    const int64_t b_base4 = use_sel ? (src_T * rr4 + row_off * br4) : nr4;
    const int64_t i_base4 = use_sel ? (src_T * (rr4 + br4) + row_off * ir4) : (nr4 + nb4);
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t src_i = (i < nr4) ? (r_base4 + i)
                            : (i < nr4 + nb4) ? (b_base4 + (i - nr4))
                                              : (i_base4 + (i - nr4 - nb4));
        const float4 v = hin4[src_i];
        if (i < nr4) R4[i] = v;
        else if (i < nr4 + nb4) bo4[i - nr4] = v;
        else inj4[i - nr4 - nb4] = v;
    }
#endif
}

__global__ void handoff_unpack_f4_vec4_kernel(float4* __restrict__ R4, float4* __restrict__ bo4, float4* __restrict__ inj4,
                                              const float4* __restrict__ hin4, int64_t nr4, int64_t nb4, int64_t ni4,
                                              int64_t rr4 = 0, int64_t br4 = 0, int64_t ir4 = 0,
                                              const int32_t* __restrict__ hoff_sel_d = nullptr) {
#if defined(__HIPCC__)
    typedef float f4_t __attribute__((ext_vector_type(4)));
    const f4_t* __restrict__ h4 = reinterpret_cast<const f4_t*>(hin4);
    const int64_t n4 = nr4 + nb4 + ni4;
#if defined(__HIP_DEVICE_COMPILE__)
    const int64_t src_T = hoff_sel_d != nullptr
        ? (int64_t) __hip_atomic_load(hoff_sel_d, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) : 0;
    const bool use_sel = (src_T > 0);
    const int64_t row_off = use_sel
        ? (int64_t) __hip_atomic_load(hoff_sel_d + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) : 0;
#else
    const int64_t src_T = hoff_sel_d != nullptr ? (int64_t) hoff_sel_d[0] : 0;
    const bool use_sel = (src_T > 0);
    const int64_t row_off = use_sel ? (int64_t) hoff_sel_d[1] : 0;
#endif
    const int64_t r_base4 = use_sel ? (row_off * rr4) : 0;
    const int64_t b_base4 = use_sel ? (src_T * rr4 + row_off * br4) : nr4;
    const int64_t i_base4 = use_sel ? (src_T * (rr4 + br4) + row_off * ir4) : (nr4 + nb4);
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t src_i = (i < nr4) ? (r_base4 + i)
                            : (i < nr4 + nb4) ? (b_base4 + (i - nr4))
                                              : (i_base4 + (i - nr4 - nb4));
        const f4_t lv = __builtin_nontemporal_load(h4 + src_i);
        const float4 v = make_float4(lv[0], lv[1], lv[2], lv[3]);
        if (i < nr4) R4[i] = v;
        else if (i < nr4 + nb4) bo4[i - nr4] = v;
        else inj4[i - nr4 - nb4] = v;
    }
#else
    (void) R4; (void) bo4; (void) inj4; (void) hin4; (void) nr4; (void) nb4; (void) ni4;
    (void) rr4; (void) br4; (void) ir4; (void) hoff_sel_d;
#endif
}

__global__ void handoff_unpack_scalar_kernel(float* __restrict__ R, float* __restrict__ bo, float* __restrict__ inj2,
                                             const volatile float* hin, int64_t nr, int64_t nb, int64_t ni,
                                             int64_t rr = 0, int64_t br = 0, int64_t ir = 0,
                                             const int32_t* __restrict__ hoff_sel_d = nullptr) {
    const int64_t n = nr + nb + ni;
    const int64_t src_T = hoff_sel_d != nullptr ? (int64_t) hoff_sel_d[0] : 0;
    const bool use_sel = (src_T > 0);
    const int64_t row_off = use_sel ? (int64_t) hoff_sel_d[1] : 0;
    const int64_t r_base = use_sel ? (row_off * rr) : 0;
    const int64_t b_base = use_sel ? (src_T * rr + row_off * br) : nr;
    const int64_t i_base = use_sel ? (src_T * (rr + br) + row_off * ir) : (nr + nb);
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t src_i = (i < nr) ? (r_base + i)
                            : (i < nr + nb) ? (b_base + (i - nr))
                                            : (i_base + (i - nr - nb));
        const float v = hin[src_i];
        if (i < nr) R[i] = v;
        else if (i < nr + nb) bo[i - nr] = v;
        else inj2[i - nr - nb] = v;
    }
}

__global__ void copy_f32_f4_kernel(float4* __restrict__ dst4, const float4* __restrict__ src4, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x)
        dst4[i] = src4[i];
}

__global__ void copy_f32_scalar_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}

__global__ void copy_f32_indirect_f4_kernel(float4* __restrict__ dst4, const float* const* src_ptr_cell,
                                            const float* fallback, int64_t n4) {
    const uintptr_t raw = src_ptr_cell != nullptr ? *(const volatile uintptr_t*) src_ptr_cell : 0u;
    const float* const src = raw != 0u ? reinterpret_cast<const float*>(raw) : fallback;
    if (src == nullptr || src == reinterpret_cast<const float*>(dst4)) return;
#if defined(__HIPCC__)
    float* __restrict__ d = reinterpret_cast<float*>(dst4);
    const volatile float* __restrict__ sv = reinterpret_cast<const volatile float*>(src);
    const int64_t n = n4 * 4;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        d[i] = sv[i];
#else
    if (((uintptr_t) src & 15u) == 0u) {
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src);
        for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x)
            dst4[i] = s4[i];
    } else {
        float* __restrict__ d = reinterpret_cast<float*>(dst4);
        const int64_t n = n4 * 4;
        for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
            d[i] = src[i];
    }
#endif
}

__global__ void copy_f32_indirect_scalar_kernel(float* __restrict__ dst, const float* const* src_ptr_cell,
                                                const float* fallback, int64_t n) {
    const uintptr_t raw = src_ptr_cell != nullptr ? *(const volatile uintptr_t*) src_ptr_cell : 0u;
    const float* const src = raw != 0u ? reinterpret_cast<const float*>(raw) : fallback;
    if (src == nullptr || src == dst) return;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}

// wait_flag_ge, with the GPU's clock as it arrives (t_in) and as it leaves (t_out), either may be null
__global__ void wait_flag_ge_stamped_kernel(const volatile uint32_t* flag, uint32_t value, volatile unsigned long long* t_in,
                                            volatile unsigned long long* t_out) {
    if (t_in != nullptr) *t_in = strata_now_ns();
    while (*flag < value) strata_spin_pause();
    __threadfence_system();
    if (t_out != nullptr) *t_out = strata_now_ns();
}
}  // namespace

bool handoff_vec4_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HANDOFF_VEC4");
#if defined(__HIPCC__)
        return v == nullptr || v[0] != '0';
#else
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
#endif
    }();
    return on;
}

void wait_handoff(const uint32_t* flag, uint32_t value, uint32_t* err, unsigned long long timeout_ns, void* stream) {
    wait_handoff_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, err, timeout_ns);
    check("wait_handoff");
}

void wait_handoff_gen(const uint32_t* flag, const uint32_t* expected_val, uint32_t* err,
                      unsigned long long timeout_ns, void* stream) {
    if (flag == nullptr || expected_val == nullptr || err == nullptr) {
        std::fprintf(stderr, "wait_handoff_gen: invalid arguments\n");
        std::exit(1);
    }
    if (coherent_spin_backoff_on()) {
        wait_handoff_gen_kernel<true><<<1, 1, 0, (cudaStream_t) stream>>>(flag, expected_val, err, timeout_ns);
    } else {
        wait_handoff_gen_kernel<false><<<1, 1, 0, (cudaStream_t) stream>>>(flag, expected_val, err, timeout_ns);
    }
    check("wait_handoff_gen");
}

namespace {
template <bool HAS_GEN>
void handoff_publish_impl(float* dst, const float* a, int64_t na, const float* b, int64_t nb, const float* c,
                          int64_t nc, uint32_t* counter, uint32_t* flag, const uint32_t* expected_val,
                          void* stream, const uint32_t* drop, const char* tag) {
    const int64_t n = na + nb + nc;
    if (n <= 0 || dst == nullptr || counter == nullptr || flag == nullptr || (HAS_GEN && expected_val == nullptr)) {
        std::fprintf(stderr, "%s: invalid arguments\n", tag);
        std::exit(1);
    }
    const bool f4_ok = ((na & 3) == 0 && (nb & 3) == 0 && (nc & 3) == 0) &&
                       ((((uintptr_t) dst | (uintptr_t) a | (uintptr_t) b | (uintptr_t) c) & 15u) == 0u);
    if (f4_ok) {
        const int64_t n4 = n / 4;
        const int64_t nb256 = (n4 + 255) / 256;
        const int blocks = (int) (nb256 < 64 ? nb256 : 64);
#if defined(__HIPCC__)
        if (handoff_vec4_on()) {
            handoff_publish_f4_vec4_kernel<HAS_GEN><<<blocks, 256, 0, (cudaStream_t) stream>>>(
                dst, reinterpret_cast<const float4*>(a), na / 4, reinterpret_cast<const float4*>(b), nb / 4,
                reinterpret_cast<const float4*>(c), nc / 4, counter, flag, expected_val, drop);
        } else
#endif
        {
            handoff_publish_f4_kernel<HAS_GEN><<<blocks, 256, 0, (cudaStream_t) stream>>>(
                dst, reinterpret_cast<const float4*>(a), na / 4, reinterpret_cast<const float4*>(b), nb / 4,
                reinterpret_cast<const float4*>(c), nc / 4, counter, flag, expected_val, drop);
        }
    } else {
        const int64_t nb256 = (n + 255) / 256;
        const int blocks = (int) (nb256 < 64 ? nb256 : 64);
        handoff_publish_kernel<HAS_GEN><<<blocks, 256, 0, (cudaStream_t) stream>>>(
            dst, a, na, b, nb, c, nc, counter, flag, expected_val, drop);
    }
    check(tag);
}
}  // namespace

void handoff_publish(float* dst, const float* a, int64_t na, const float* b, int64_t nb, const float* c, int64_t nc,
                     uint32_t* counter, uint32_t* flag, void* stream, const uint32_t* drop) {
    handoff_publish_impl<false>(dst, a, na, b, nb, c, nc, counter, flag, nullptr, stream, drop, "handoff_publish");
}

void handoff_publish_gen(float* dst, const float* a, int64_t na, const float* b, int64_t nb, const float* c, int64_t nc,
                         uint32_t* counter, uint32_t* flag, const uint32_t* expected_val, void* stream,
                         const uint32_t* drop) {
    handoff_publish_impl<true>(dst, a, na, b, nb, c, nc, counter, flag, expected_val, stream, drop, "handoff_publish_gen");
}

void handoff_unpack(float* R, float* bo, float* inj2, const float* hin, int64_t nr, int64_t nb, int64_t ni,
                    void* stream, int64_t r_row, int64_t b_row, int64_t i_row, const int32_t* hoff_sel_d) {
    const int64_t n = nr + nb + ni;
    if (n <= 0 || hin == nullptr) return;
    const bool stride_f4_ok = (hoff_sel_d == nullptr) || ((r_row & 3) == 0 && (b_row & 3) == 0 && (i_row & 3) == 0);
    const bool f4_ok = ((nr & 3) == 0 && (nb & 3) == 0 && (ni & 3) == 0) && stride_f4_ok &&
                       ((((uintptr_t) R | (uintptr_t) bo | (uintptr_t) inj2 | (uintptr_t) hin) & 15u) == 0u);
    if (f4_ok) {
        const int64_t n4 = n / 4;
        const int64_t nb256 = (n4 + 255) / 256;
        const int blocks = (int) (nb256 < 64 ? (nb256 < 1 ? 1 : nb256) : 64);
#if defined(__HIPCC__)
        if (handoff_vec4_on()) {
            handoff_unpack_f4_vec4_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
                reinterpret_cast<float4*>(R), reinterpret_cast<float4*>(bo), reinterpret_cast<float4*>(inj2),
                reinterpret_cast<const float4*>(hin), nr / 4, nb / 4, ni / 4,
                r_row / 4, b_row / 4, i_row / 4, hoff_sel_d);
        } else
#endif
        {
            handoff_unpack_f4_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
                reinterpret_cast<float4*>(R), reinterpret_cast<float4*>(bo), reinterpret_cast<float4*>(inj2),
                reinterpret_cast<const float4*>(hin), nr / 4, nb / 4, ni / 4,
                r_row / 4, b_row / 4, i_row / 4, hoff_sel_d);
        }
    } else {
        const int64_t nb256 = (n + 255) / 256;
        const int blocks = (int) (nb256 < 64 ? (nb256 < 1 ? 1 : nb256) : 64);
        handoff_unpack_scalar_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
            R, bo, inj2, (const volatile float*) hin, nr, nb, ni, r_row, b_row, i_row, hoff_sel_d);
    }
    check("handoff_unpack");
}

void copy_f32_f4(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0 || dst == src) return;
    if ((n & 3) == 0 && ((((uintptr_t) dst | (uintptr_t) src) & 15u) == 0u)) {
        const int64_t n4 = n / 4;
        const int64_t nb256 = (n4 + 255) / 256;
        const int blocks = (int) (nb256 < 64 ? (nb256 < 1 ? 1 : nb256) : 64);
        copy_f32_f4_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<float4*>(dst), reinterpret_cast<const float4*>(src), n4);
    } else {
        const int64_t nb256 = (n + 255) / 256;
        const int blocks = (int) (nb256 < 64 ? (nb256 < 1 ? 1 : nb256) : 64);
        copy_f32_scalar_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(dst, src, n);
    }
    check("copy_f32_f4");
}

void copy_f32_indirect_f4(float* dst, const float* const* src_ptr_cell, const float* fallback, int64_t n, void* stream) {
    if (n <= 0 || dst == nullptr) return;
    if ((n & 3) == 0 && (((uintptr_t) dst & 15u) == 0u) && (((uintptr_t) fallback & 15u) == 0u)) {
        const int64_t n4 = n / 4;
        const int64_t nb256 = (n4 + 255) / 256;
        const int blocks = (int) (nb256 < 64 ? (nb256 < 1 ? 1 : nb256) : 64);
        copy_f32_indirect_f4_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<float4*>(dst), src_ptr_cell, fallback, n4);
    } else {
        const int64_t nb256 = (n + 255) / 256;
        const int blocks = (int) (nb256 < 64 ? (nb256 < 1 ? 1 : nb256) : 64);
        copy_f32_indirect_scalar_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(dst, src_ptr_cell, fallback, n);
    }
    check("copy_f32_indirect_f4");
}

namespace {
// one thread per window entry: up to kVerifyNarrowT tokens x 10 routed experts (80), so 128 (#646 had 64: a window of
// 7+ tokens lost its last entries).  A window of 9..16 rows (up to 160 entries) runs the same kernel on 256 threads;
// one block size per window class, so a narrow window launches exactly the 128-thread kernel it always did.
constexpr int kResidentPlanNarrow = 128;
constexpr int kResidentPlanMax =
    (kVerifyMaxT * (int) strata::core::kCompiledGeometry.n_expert_used > 512) ? 1024
    : (kVerifyMaxT > 16 ? 512 : (kVerifyMaxT > kVerifyNarrowT ? 256 : kResidentPlanNarrow));
static_assert(kVerifyNarrowT * 10 <= kResidentPlanNarrow, "resident_plan: one thread per entry");
static_assert(kVerifyMaxT * (int) strata::core::kCompiledGeometry.n_expert_used <= kResidentPlanMax, "resident_plan: one thread per entry");
// the parallel scan keeps one partial sum per warp in s_wsum[NT / 32] and packs (entries << 16 | groups) in an int
static_assert(kResidentPlanMax <= 1024 && kResidentPlanMax % 32 == 0, "resident_plan: at most 32 warps");
static_assert(kResidentPlanMax < 32768, "resident_plan: the packed entry count must stay below 2^15");
#if !defined(__HIPCC__)
// Expert-indexed plan, preserving row order within each expert. The 40-word mask
// covers 1280 entries and keeps total static shared memory below 48 KiB (44,036 B).
template <bool Partial>
__global__ void __launch_bounds__(256) resident_plan_indexed_kernel(
        const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
        int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
        long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
        uint32_t ring, volatile uint32_t* plan_err, int mode) {
    __shared__ uint32_t mask[256][40];
    __shared__ int first[256], count[256], offset[256], bad;
    const int tid = threadIdx.x;
    for (int i = tid; i < 256 * 40; i += 256) mask[i / 40][i % 40] = 0;
    first[tid] = 0x7fffffff;
    if (tid == 0) bad = 0;
    __syncthreads();
    for (int i = tid; i < n; i += 256) {
        const int e = ids[i];
        const int slot = e >= 0 && e < n_expert ? res[e] : -1;
        if (slot >= 0) {
            atomicMin(&first[e], i);
            atomicOr(&mask[e][i >> 5], 1u << (i & 31));
        } else if constexpr (!Partial) atomicOr(&bad, 1);
    }
    __syncthreads();
    if constexpr (!Partial) {
        if (bad) {
            if (tid == 0 && skip) *skip = 0;
            if (tid == 0 && !skip) {
                pl[0] = pl[1] = pl[2] = 0;
                if (plan_err) { *plan_err = 1; __threadfence_system(); }
            }
            return;
        }
    }
    int c = 0;
    const int nw = (n + 31) >> 5;
    for (int w = 0; w < nw; ++w) c += __popc(mask[tid][w]);
    count[tid] = c;
    __syncthreads();
    int g = 0, off = 0;
    if (c) for (int e = 0; e < n_expert; ++e) {
        const int other = count[e];
        const bool before = other && (mode == 2 ?
            (other > c || (other == c && first[e] < first[tid])) : first[e] < first[tid]);
        if (before) { ++g; off += other; }
    }
    offset[tid] = off;
    __syncthreads();
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    auto* ptr = reinterpret_cast<unsigned long long*>(pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (c) {
        const int slot = res[tid];
        ptr[g] = (unsigned long long)(cache_base + (slot_off ? (size_t)slot_off[slot] : (size_t)slot * (size_t)blob));
        start[g] = off;
    }
    if (tid == 0) {
        int groups = 0, entries = 0;
        for (int e = 0; e < n_expert; ++e) { groups += count[e] != 0; entries += count[e]; }
        start[groups] = entries; start2[0] = entries;
        pl[0] = groups; pl[1] = entries; pl[2] = 0;
    }
    for (int i = tid; i < n; i += 256) {
        const int e = ids[i];
        if (e < 0 || e >= n_expert || res[e] < 0) continue;
        const int word = i >> 5, bit = i & 31;
        int rank = __popc(mask[e][word] & ((1u << bit) - 1u));
        for (int w = 0; w < word; ++w) rank += __popc(mask[e][w]);
        const int pos = offset[e] + rank;
        dst[pos] = i; tok[pos] = i / k;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0 && skip) *skip = ring;
}

inline int resident_plan_fast_mode() {
    const char* value = std::getenv("STRATA_RESIDENT_PLAN_FAST");
    return value && value[0] == '1' && !value[1] ? 1 : value && value[0] == '2' && !value[1] ? 2 : 0;
}
#endif
template <int NT, bool AllowPartial = false>
__global__ void __launch_bounds__(NT) resident_plan_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                     int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                     long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                     uint32_t ring, volatile uint32_t* plan_err) {
    constexpr int NW = NT / 32;
    __shared__ int32_t s_ids[NT];
    __shared__ int32_t s_excl[NT];
    __shared__ int32_t s_wsum[NW];
    __shared__ int s_bad;
    const int tid = threadIdx.x;
    if (tid == 0) s_bad = 0;
    __syncthreads();

    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = ids[tid];
        s_ids[tid] = eid;
        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if constexpr (!AllowPartial) {
            if (slot < 0) atomicOr(&s_bad, 1);
        }
    }
    __syncthreads();
    if constexpr (!AllowPartial) {
        if (s_bad) {
            if (tid == 0 && skip != nullptr) *skip = 0;
            if (tid == 0 && skip == nullptr) {   // #871: the all-resident graph has no host plan to fall back on
                pl[0] = 0; pl[1] = 0; pl[2] = 0;   // an empty plan: no expert runs on a stale pointer
                if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
            }
            return;
        }
    }

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    if (tid < n) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (tid < n && first_j == tid && slot >= 0);
    const int my_cnt = is_first ? count_same : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    s_excl[tid] = pref - my_pack;
    if (lane == 31) {
        s_wsum[warp] = pref;
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < warp) tot += s_wsum[w];
        }
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (tid < n && (!AllowPartial || slot >= 0)) {
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < fj_warp) fj_tot += s_wsum[w];
        }
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int groups = 0, entries = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            groups += (s_wsum[w] & 0xffff);
            entries += (s_wsum[w] >> 16);
        }
        const int final_entries = AllowPartial ? entries : n;
        start[groups] = final_entries;
        start2[0] = final_entries;
        counts[0] = groups;
        counts[1] = final_entries;
        counts[2] = 0;
        if (skip != nullptr) {
            __threadfence();
            *skip = ring;
        }
    }
}

#if defined(STRATA_Q4_OPT)
// ---- qwen4-opt (alesha-pro/Strata 0d42d69f1a): the 256 x 8 router fused with the all-resident expert plan (q4_lite; CUDA + HIP).
#if defined(__HIP_DEVICE_COMPILE__)
template <typename MaskT>
__device__ __forceinline__ MaskT match_any_9ballot(int32_t eid, int n) {
    const MaskT active = (n <= 0) ? (MaskT) 0 : ((n >= 32) ? (MaskT) 0xffffffffu : (((MaskT) 1 << n) - (MaskT) 1));
    MaskT m = (MaskT) __ballot(1) & active;
    const uint32_t u = (uint32_t) eid;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        const int pred = (int) ((u >> b) & 1u);
        const MaskT ball = (MaskT) __ballot(pred);
        m &= pred ? ball : ~ball;
    }
    {
        const int pred = (u & 0x80000000u) != 0u;
        const MaskT ball = (MaskT) __ballot(pred);
        m &= pred ? ball : ~ball;
    }
    return m;
}
#endif

template <bool DPP = true, bool FAST = false>
__device__ __forceinline__ unsigned match_any_warp32(int32_t eid, int n) {
#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    (void) sizeof(DPP);
    (void) sizeof(FAST);
    const unsigned active = (n <= 0) ? 0u : ((n >= 32) ? 0xffffffffu : ((1u << n) - 1u));
    return __match_any_sync(0xffffffffu, eid) & active;
#elif defined(__HIP_DEVICE_COMPILE__)
#if (defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64) || defined(__GFX9__) || defined(__gfx906__)
    if constexpr (DPP) {
        if constexpr (FAST) {
            if (__all(eid >= -256 && eid <= 255)) return (unsigned) match_any_9ballot<unsigned long long>(eid, n);
        }
        unsigned long long m = 0ull;
#pragma unroll 8
        for (int j = 0; j < n && j < 32; ++j) {
            const int32_t other = (int32_t) __builtin_amdgcn_readlane((int) eid, j);
            if (other == eid) m |= (1ULL << j);
        }
        const unsigned long long active = (n <= 0) ? 0ULL : ((n >= 32) ? 0xffffffffULL : ((1ULL << n) - 1ULL));
        return (unsigned) (m & active);
    } else {
        if (__all(eid >= -256 && eid <= 255)) return (unsigned) match_any_9ballot<unsigned long long>(eid, n);
        unsigned m = 0u;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int32_t other = __shfl_sync(0xffffffffu, eid, j, 32);
            if (j < n && other == eid) m |= (1u << j);
        }
        return m;
    }
#else
    (void) sizeof(FAST);
    if (__all(eid >= -256 && eid <= 255)) return match_any_9ballot<unsigned>(eid, n);
    unsigned m = 0u;
    if constexpr (DPP) {
#pragma unroll 8
        for (int j = 0; j < n && j < 32; ++j) {
            const int32_t other = (int32_t) __builtin_amdgcn_readlane((int) eid, j);
            if (other == eid) m |= (1u << j);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int32_t other = __shfl_sync(0xffffffffu, eid, j, 32);
            if (j < n && other == eid) m |= (1u << j);
        }
    }
    return m;
#endif
#else
    (void) sizeof(DPP);
    (void) sizeof(FAST);
    unsigned m = 0u;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int32_t other = __shfl_sync(0xffffffffu, eid, j, 32);
        if (j < n && other == eid) m |= (1u << j);
    }
    return m;
#endif
}

template <int MASK>
__device__ __forceinline__ void vk_topk_step(float& best, int& expert) {
    const float other = vk_dpp_xor_f<MASK>(best);
    const int other_id = vk_dpp_xor<MASK>(expert);
    const bool take = (other > best) | ((other == best) & (other_id < expert));
    best = take ? other : best;
    expert = take ? other_id : expert;
}

template <bool DPP = true>
__device__ __forceinline__ int32_t topk_256x8_warp(const float* STRATA_PDL_RESTRICT logits,
                                                    int32_t* STRATA_PDL_RESTRICT ids,
                                                    float* STRATA_PDL_RESTRICT weights,
                                                    int lane = (int) (threadIdx.x & 31u)) {
    float values[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = logits[lane + i * 32];
        values[i] = __isnanf(v) ? -3.402823466e+38f : v;
    }
    float sel_logit = -3.402823466e+38f;
    float top0_logit = -3.402823466e+38f;
    int32_t sel_eid = -1;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            const bool take = values[i] > best;
            best = take ? values[i] : best;
            expert = take ? (lane + i * 32) : expert;
        }
        if constexpr (DPP) {
            vk_topk_step<16>(best, expert);
            vk_topk_step<8>(best, expert);
            vk_topk_step<4>(best, expert);
            vk_topk_step<2>(best, expert);
            vk_topk_step<1>(best, expert);
        } else {
#pragma unroll
            for (int mask = 16; mask; mask >>= 1) {
                const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
                const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
                const bool take = (other > best) | ((other == best) & (other_id < expert));
                best = take ? other : best;
                expert = take ? other_id : expert;
            }
        }
        if (rank == 0) top0_logit = best;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            values[i] = (lane + i * 32 == expert) ? -INFINITY : values[i];
        }
        sel_logit = (rank == lane) ? best : sel_logit;
        sel_eid = (rank == lane) ? expert : sel_eid;
    }
    const float w_raw = (lane < 8) ? expf(sel_logit - top0_logit) : 0.0f;
    float selected_sum = w_raw;
    if constexpr (DPP) {
        selected_sum = gdn_wsum32(selected_sum);
    } else {
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    }
    selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
    if (lane < 8) {
        ids[lane] = sel_eid;
        weights[lane] = w_raw / selected_sum;
    }
    return sel_eid;
}

template <bool DPP = true>
__device__ __forceinline__ void route_and_plan_256x8_t1_body(
    const float* STRATA_PDL_RESTRICT logits, int32_t* STRATA_PDL_RESTRICT ids, float* STRATA_PDL_RESTRICT weights,
    const int32_t* STRATA_PDL_RESTRICT res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* STRATA_PDL_RESTRICT pl, long long capx, volatile uint32_t* plan_err, int lane) {
    const int32_t eid = topk_256x8_warp<DPP>(logits, ids, weights, lane);
    const int32_t slot = (lane < 8 && eid >= 0 && eid < 256) ? res[eid] : -1;
    if (__any_sync(0xffffffffu, lane < 8 && slot < 0)) {
        if (lane == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (lane < 8) {
        ptr[lane] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[lane] = lane;
        dst[lane] = lane;
        tok[lane] = 0;
    }
    if (lane == 0) {
        start[8] = 8;
        start2[0] = 8;
        counts[0] = 8;
        counts[1] = 8;
        counts[2] = 0;
    }
}

template <bool DPP = true>
__global__ void __launch_bounds__(32) route_and_plan_256x8_t1_kernel(
    const float* logits_, int32_t* ids_, float* weights_,
    const int32_t* res_, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err) {
    pdl_wait();
    pdl_trigger();   // after the wait (REVIEW-NV S4): a successor's pre-wait part never overlaps the GEMV two launches back
    const float* STRATA_PDL_RESTRICT logits = logits_;
    int32_t* STRATA_PDL_RESTRICT ids = ids_;
    float* STRATA_PDL_RESTRICT weights = weights_;
    const int32_t* STRATA_PDL_RESTRICT res = res_;
    int32_t* STRATA_PDL_RESTRICT pl = pl_;
    route_and_plan_256x8_t1_body<DPP>(logits, ids, weights, res, cache_base, slot_off, blob, pl, capx, plan_err, (int) threadIdx.x);
}

#if defined(__HIPCC__) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700   // __match_any_sync or warp32 shfl
template <bool FAST>
__device__ __forceinline__ uint32_t vk_warp32_incl_scan_u32(uint32_t v, int lane) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__) || defined(__GFX10__) || defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    if constexpr (FAST) {
        v += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x111, 0xf, 0xf, true));
        v += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x112, 0xf, 0xf, true));
        v += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x114, 0xf, 0xf, true));
        v += static_cast<uint32_t>(__builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x118, 0xf, 0xf, true));
        const uint32_t row0_tot = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(v), 15));
        if (lane >= 16) v += row0_tot;
        return v;
    }
#endif
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, v, d);
        if (lane >= d) v += up;
    }
    return v;
}

template <bool DPP = true, bool FAST = false, bool SORT_GRP = false>
__device__ __forceinline__ void route_and_plan_256x8_m4_body(
    const float* STRATA_PDL_RESTRICT logits, int32_t* STRATA_PDL_RESTRICT ids, float* STRATA_PDL_RESTRICT weights, int n_tok,
    const int32_t* STRATA_PDL_RESTRICT res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* STRATA_PDL_RESTRICT pl, long long capx, volatile uint32_t* plan_err, int lane, int tk) {
    __shared__ int32_t s_ids[32];
    if (tk < n_tok) {
        const int32_t sel_eid = topk_256x8_warp<DPP>(logits + (size_t) tk * 256, ids + (size_t) tk * 8, weights + (size_t) tk * 8, lane);
        if (lane < 8) s_ids[tk * 8 + lane] = sel_eid;
    }
    __syncthreads();
    if (tk != 0) return;

    const int n = n_tok * 8;
    const int32_t eid = (lane < n) ? s_ids[lane] : (-2 - lane);
    const int32_t slot = (lane < n && eid >= 0 && eid < 256) ? res[eid] : -1;
    if (__any_sync(0xffffffffu, lane < n && slot < 0)) {
        if (lane == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    const unsigned match = match_any_warp32<DPP, FAST>(eid, n);
    const int first_j = (lane < n) ? (__ffs(match) - 1) : lane;
    const bool is_first = (lane < n) && (first_j == lane);
    const int rank_in_group = (lane < n) ? __popc(match & ((1u << lane) - 1u)) : 0;
    const int my_cnt = is_first ? __popc(match) : 0;

    if constexpr (SORT_GRP) {
        const int bucket = is_first ? (my_cnt >= 4 ? 0 : (4 - my_cnt)) : 0;
        const uint32_t g_pack = is_first ? (1u << (8 * bucket)) : 0u;
        const uint32_t e_pack = is_first ? (static_cast<uint32_t>(my_cnt) << (8 * bucket)) : 0u;
        const uint32_t g_pref = vk_warp32_incl_scan_u32<FAST>(g_pack, lane);
        const uint32_t e_pref = vk_warp32_incl_scan_u32<FAST>(e_pack, lane);
        const uint32_t g_tot = __shfl_sync(0xffffffffu, g_pref, 31);
        const uint32_t e_tot = __shfl_sync(0xffffffffu, e_pref, 31);
        const uint32_t g_excl = g_pref - g_pack;
        const uint32_t e_excl = e_pref - e_pack;
        const uint32_t bmask = (1u << (8 * bucket)) - 1u;
        const int grp_idx = static_cast<int>((((g_tot & bmask) * 0x01010101u) >> 24) + ((g_excl >> (8 * bucket)) & 0xffu));
        const int ent_start = static_cast<int>((((e_tot & bmask) * 0x01010101u) >> 24) + ((e_excl >> (8 * bucket)) & 0xffu));
        const int fj_start = __shfl_sync(0xffffffffu, ent_start, first_j);
        if (is_first) {
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (lane < n) {
            const int out_idx = fj_start + rank_in_group;
            dst[out_idx] = lane;
            tok[out_idx] = lane >> 3;
        }
        if (lane == 31) {
            const int n_grp = static_cast<int>((g_tot * 0x01010101u) >> 24);
            start[n_grp] = n;
            start2[0] = n;
            counts[0] = n_grp;
            counts[1] = n;
            counts[2] = 0;
        }
    } else {
        const uint32_t my_pack = static_cast<uint32_t>((my_cnt << 16) | (is_first ? 1 : 0));
        const int pref = static_cast<int>(vk_warp32_incl_scan_u32<FAST>(my_pack, lane));
        const int excl = pref - static_cast<int>(my_pack);
        const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);
        if (is_first) {
            const int grp_idx = excl & 0xffff;
            const int ent_start = excl >> 16;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (lane < n) {
            const int out_idx = (fj_tot >> 16) + rank_in_group;
            dst[out_idx] = lane;
            tok[out_idx] = lane >> 3;
        }
        if (lane == 31) {
            const int n_grp = pref & 0xffff;
            start[n_grp] = n;
            start2[0] = n;
            counts[0] = n_grp;
            counts[1] = n;
            counts[2] = 0;
        }
    }
}

template <bool DPP = true, bool FAST = false>
__global__ void __launch_bounds__(128) route_and_plan_256x8_m4_kernel(
    const float* logits_, int32_t* ids_, float* weights_, int n_tok,
    const int32_t* res_, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err) {
    pdl_wait();
    pdl_trigger();   // after the wait (REVIEW-NV S4): a successor's pre-wait part never overlaps the GEMV two launches back
    const float* STRATA_PDL_RESTRICT logits = logits_;
    int32_t* STRATA_PDL_RESTRICT ids = ids_;
    float* STRATA_PDL_RESTRICT weights = weights_;
    const int32_t* STRATA_PDL_RESTRICT res = res_;
    int32_t* STRATA_PDL_RESTRICT pl = pl_;
    route_and_plan_256x8_m4_body<DPP, FAST>(logits, ids, weights, n_tok, res, cache_base, slot_off, blob, pl, capx, plan_err, (int) threadIdx.x, (int) threadIdx.y);
}

#else   // sm_60 / sm_61: no __match_any_sync; never launched there (route_and_plan_256x8_supported() is false), but every pass must see the kernel
template <bool DPP = true, bool FAST = false>
__global__ void __launch_bounds__(128) route_and_plan_256x8_m4_kernel(
    const float*, int32_t*, float*, int,
    const int32_t*, const uint8_t*,
    const unsigned long long*, long long,
    int32_t*, long long, volatile uint32_t*) {}
#endif
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
template <bool DPP>
__device__ __forceinline__ void route_and_plan_256x8_m8_w64_body(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok,
    const int32_t* __restrict__ res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx, volatile uint32_t* plan_err, int lane, int tk, int tid) {
    __shared__ int32_t s_ids[64];
    if (tk < n_tok) {
        const int32_t sel_eid = topk_256x8_warp<DPP>(logits + (size_t) tk * 256, ids + (size_t) tk * 8, weights + (size_t) tk * 8, lane);
        if (lane < 8) s_ids[tk * 8 + lane] = sel_eid;
    }
    __syncthreads();
    if (tid >= 64) return;

    const int n = n_tok * 8;
    const int32_t eid = (tid < n) ? s_ids[tid] : (-2 - tid);
    const int32_t slot = (tid < n && eid >= 0 && eid < 256) ? res[eid] : -1;
    if (__ballot(tid < n && slot < 0) != 0ull) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    // Lockstep Wave64 match across all n <= 64 entries in s_ids[0..n-1], preserving exact
    // first-occurrence group order (lowest tid) and ascending tid (row_order) within each group.
    uint32_t m_lo = 0u;
    uint32_t m_hi = 0u;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int32_t other = (int32_t) __builtin_amdgcn_readlane((int) eid, j);
        if (j < n && other == eid) m_lo |= (1u << j);
    }
#pragma unroll 8
    for (int j = 32; j < n; ++j) {
        const int32_t other = (int32_t) __builtin_amdgcn_readlane((int) eid, j);
        if (other == eid) m_hi |= (1u << (j - 32));
    }
    const int first_j = (m_lo != 0u) ? (__ffs(m_lo) - 1) : (m_hi != 0u ? (32 + __ffs(m_hi) - 1) : tid);
    const bool is_first = (tid < n) && (first_j == tid);
    int rank_in_group = 0;
    if (tid < n) {
        if (tid < 32) {
            rank_in_group = __popc(m_lo & ((1u << tid) - 1u));
        } else {
            rank_in_group = __popc(m_lo) + __popc(m_hi & ((1u << (tid - 32)) - 1u));
        }
    }
    const int my_cnt = is_first ? (__popc(m_lo) + __popc(m_hi)) : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    const int w0_tot = (int) __builtin_amdgcn_readlane((int) pref, 31);
    if (tid >= 32) pref += w0_tot;
    const int excl = pref - my_pack;
    const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j, 64);

    if (is_first) {
        const int grp_idx = excl & 0xffff;
        const int ent_start = excl >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (tid < n) {
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid >> 3;
    }
    if (tid == 63) {
        const int n_grp = pref & 0xffff;
        start[n_grp] = n;
        start2[0] = n;
        counts[0] = n_grp;
        counts[1] = n;
        counts[2] = 0;
    }
}
#endif

template <bool DPP>
__device__ __forceinline__ void route_and_plan_256x8_m8_generic_body(
    const float* STRATA_PDL_RESTRICT logits, int32_t* STRATA_PDL_RESTRICT ids, float* STRATA_PDL_RESTRICT weights, int n_tok,
    const int32_t* STRATA_PDL_RESTRICT res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* STRATA_PDL_RESTRICT pl, long long capx, volatile uint32_t* plan_err,
    int lane, int tk, int tid, int nthreads) {
    __shared__ int32_t s_ids[64];
    __shared__ int32_t s_first[256];
    __shared__ int32_t s_grp_start[64];
    __shared__ int32_t s_w0_tot;
    __shared__ int32_t s_err;

    for (int i = tid; i < 256; i += nthreads) s_first[i] = 64;
    if (tid == 0) s_err = 0;

    const int n_warps = nthreads >> 5;
    for (int t = tk; t < n_tok; t += n_warps) {
        const int32_t sel_eid = topk_256x8_warp<DPP>(logits + (size_t) t * 256, ids + (size_t) t * 8, weights + (size_t) t * 8, lane);
        if (lane < 8) s_ids[t * 8 + lane] = sel_eid;
    }
    __syncthreads();

    const int n = n_tok * 8;
    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = s_ids[tid];
        slot = (eid >= 0 && eid < 256) ? res[eid] : -1;
        if (slot < 0) s_err = 1;
        else atomicMin(&s_first[eid], tid);
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }

    int32_t f = -1;
    int32_t rank_in_grp = 0;
    int32_t grp_cnt = 0;
    if (tid < n) {
        f = s_first[eid];
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < tid) ++rank_in_grp;
                ++grp_cnt;
            }
        }
    }

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    int my_pack = 0;
    int pref = 0;
    if (tid < 64) {
        const bool is_first = (tid < n) && (f == tid);
        my_pack = is_first ? ((grp_cnt << 16) | 1) : 0;
        pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (lane >= d) pref += up;
        }
        if (tid == 31) s_w0_tot = pref;
    }
    __syncthreads();

    if (tid < 64) {
        if (tk == 1) pref += s_w0_tot;
        const int excl = pref - my_pack;
        if (tid < n && f == tid) {
            const int grp_idx = excl & 0xffff;
            const int ent_start = excl >> 16;
            s_grp_start[tid] = ent_start;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (tid == 63) {
            const int n_grp = pref & 0xffff;
            start[n_grp] = n;
            start2[0] = n;
            counts[0] = n_grp;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __syncthreads();

    if (tid < n) {
        const int out_idx = s_grp_start[f] + rank_in_grp;
        dst[out_idx] = tid;
        tok[out_idx] = tid >> 3;
    }
}

template <bool DPP = true, bool W64_LOCKSTEP = false>
__global__ void __launch_bounds__(256) route_and_plan_256x8_m8_kernel(
    const float* logits_, int32_t* ids_, float* weights_, int n_tok,
    const int32_t* res_, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err) {
    pdl_wait();
    pdl_trigger();   // after the wait (REVIEW-NV S4): a successor's pre-wait part never overlaps the GEMV two launches back
    const float* STRATA_PDL_RESTRICT logits = logits_;
    int32_t* STRATA_PDL_RESTRICT ids = ids_;
    float* STRATA_PDL_RESTRICT weights = weights_;
    const int32_t* STRATA_PDL_RESTRICT res = res_;
    int32_t* STRATA_PDL_RESTRICT pl = pl_;
    const int lane = (int) threadIdx.x;
    const int tk = (int) threadIdx.y;
    const int tid = tk * 32 + lane;
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    if constexpr (DPP && W64_LOCKSTEP) {
        route_and_plan_256x8_m8_w64_body<DPP>(logits, ids, weights, n_tok, res, cache_base, slot_off, blob, pl, capx, plan_err, lane, tk, tid);
        return;
    }
#endif
    route_and_plan_256x8_m8_generic_body<DPP>(logits, ids, weights, n_tok, res, cache_base, slot_off, blob, pl, capx, plan_err, lane, tk, tid, n_tok * 32);
}

#if !defined(__HIPCC__) && STRATA_VERIFY_MAX_T >= 16
// Wide-64 fused router top-8 (256 experts) + exact 64-bin O(n) descending-count LPT all-resident plan
// (n_tok in 9..64). Launched with dim3(32, 16) so threadIdx.x is always lane (0..31) matching topk_256x8_warp.
// Ordering active expert groups by descending token count schedules heavy experts in wave 0 of MoE instead of
// straggling in the tail. Clean PDL ordering: pdl_wait() before reading logits, pdl_trigger() after all writes.
__global__ void __launch_bounds__(512) route_and_plan_256x8_w64_kernel(
    const float* logits_, int32_t* ids_, float* weights_, int n_tok,
    const int32_t* res_, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    pdl_wait();
    const float* STRATA_PDL_RESTRICT logits = logits_;
    int32_t* STRATA_PDL_RESTRICT ids = ids_;
    float* STRATA_PDL_RESTRICT weights = weights_;
    const int32_t* STRATA_PDL_RESTRICT res = res_;
    int32_t* STRATA_PDL_RESTRICT pl = pl_;
    __shared__ int32_t s_ids[512];
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_grp_start[256];
    __shared__ int32_t s_bin_cnt[64];
    __shared__ int32_t s_bin_grp_base[64];
    __shared__ int32_t s_bin_ent_base[64];
    __shared__ int32_t s_w0_tot;
    __shared__ int32_t s_err;

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int tid = warp * 32 + lane;
    if (tid < 256) s_cnt[tid] = 0;
    if (tid < 64) s_bin_cnt[tid] = 0;
    if (tid == 0) s_err = 0;

    for (int tk = warp; tk < n_tok; tk += 16) {
        const int32_t sel_eid = topk_256x8_warp(logits + (size_t) tk * 256u, ids + (size_t) tk * 8u, weights + (size_t) tk * 8u);
        if (lane < 8) s_ids[tk * 8 + lane] = sel_eid;
    }
    __syncthreads();

    const int n = n_tok * 8;
    int32_t eid = -1;
    int32_t rank_in_grp = 0;
    if (tid < n) {
        eid = s_ids[tid];
        const int32_t slot = (eid >= 0 && eid < 256) ? res[eid] : -1;
        if (slot < 0) s_err = 1;
        else rank_in_grp = atomicAdd(&s_cnt[eid], 1);
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        __syncthreads();
        pdl_trigger();
        return;
    }

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    // Exact 64-bin descending count sort: bin b = 64 - cnt puts cnt=64 first (b=0) and cnt=1 last (b=63).
    int my_cnt = 0;
    int my_bin = 0;
    int rank_in_bin = 0;
    if (tid < 256) {
        my_cnt = s_cnt[tid];
        if (my_cnt > 0) {
            my_bin = 64 - my_cnt;
            rank_in_bin = atomicAdd(&s_bin_cnt[my_bin], 1);
        }
    }
    __syncthreads();

    int b_pack = 0;
    int b_pref = 0;
    if (tid < 64) {
        const int bg = s_bin_cnt[tid];
        const int be = bg * (64 - tid);
        b_pack = (be << 16) | bg;
        b_pref = b_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, b_pref, d);
            if (lane >= d) b_pref += up;
        }
        if (tid == 31) s_w0_tot = b_pref;
    }
    __syncthreads();

    if (tid < 64) {
        if (warp == 1) b_pref += s_w0_tot;
        const int excl = b_pref - b_pack;
        s_bin_grp_base[tid] = excl & 0xffff;
        s_bin_ent_base[tid] = excl >> 16;
        if (tid == 63) {
            const int n_grp = b_pref & 0xffff;
            start[n_grp] = n;
            start2[0] = n;
            counts[0] = n_grp;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __syncthreads();

    if (tid < 256 && my_cnt > 0) {
        const int grp_idx = s_bin_grp_base[my_bin] + rank_in_bin;
        const int ent_start = s_bin_ent_base[my_bin] + rank_in_bin * my_cnt;
        const int32_t slot = res[tid];
        s_grp_start[tid] = ent_start;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    __syncthreads();

    if (tid < n) {
        const int out_idx = s_grp_start[eid] + rank_in_grp;
        dst[out_idx] = tid;
        tok[out_idx] = tid >> 3;
    }
    __syncthreads();
    pdl_trigger();
#else
    (void) logits_; (void) ids_; (void) weights_; (void) n_tok; (void) res_; (void) cache_base;
    (void) slot_off; (void) blob; (void) pl_; (void) capx; (void) plan_err;
#endif
}
#endif  // !__HIPCC__ && STRATA_VERIFY_MAX_T >= 16

#if defined(__HIPCC__)
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
__device__ __forceinline__ float vk_wave64_tsum4_stage2(float (&v)[4], int lane) {
#pragma clang fp contract(off)
    const float sum = s26ts::tsum<4>(v, lane);
    float w = (__float_as_uint(sum) == 0x80000000u) ? 0.0f : sum;
    w = w + s26ts::xmov<16>(w);
    w = w + s26ts::xmov<8>(w);
    const float other_half = __shfl_xor_sync(0xffffffffu, w, 32, 64);
    return w + other_half;
}
#endif

template <int MODE, bool HAS_AUX, bool W64_LOCKSTEP, bool FAST, bool V2 = false>
#if defined(__gfx906__) || defined(__GFX9__)
__global__ void __launch_bounds__(256, 3) bf16_router_fused_plan_256x8_w64_kernel(
#else
__global__ void __launch_bounds__(256, 4) bf16_router_fused_plan_256x8_w64_kernel(
#endif
    const float* __restrict__ x, const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ w_aux_bf16, float* __restrict__ y_aux,
    float* __restrict__ logits_scratch, int32_t* __restrict__ ids, float* __restrict__ weights,
    int n_tok, const int32_t* __restrict__ res_layer, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob, int32_t* __restrict__ plan,
    long long capx, uint32_t* __restrict__ done_counter, volatile uint32_t* plan_err) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx906__) && !defined(__GFX9__)
    (void) x; (void) w_bf16; (void) w_aux_bf16; (void) y_aux;
    (void) logits_scratch; (void) ids; (void) weights; (void) n_tok;
    (void) res_layer; (void) cache_base; (void) slot_off; (void) blob;
    (void) plan; (void) capx; (void) done_counter; (void) plan_err;
    return;
#else
#pragma clang fp contract(off)
    if constexpr (!HAS_AUX) { (void) w_aux_bf16; (void) y_aux; }
    if constexpr (MODE == 0) (void) n_tok;
    const int tid = (int) threadIdx.x;
    const int lane64 = tid & 63;
    int wave64 = tid >> 6;
#if defined(__HIP_DEVICE_COMPILE__)
    wave64 = (int) __builtin_amdgcn_readfirstlane(wave64);
#endif
    auto eval_row_w64 = [&](const uint16_t* row_bf16, bool write_aux, int out_row) {
        const uint32_t* w2 = reinterpret_cast<const uint32_t*>(row_bf16);
        uint32_t wv[4][4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                wv[g][q] = __builtin_nontemporal_load(w2 + 64 * g + lane64 + q * 256);
            }
        }
        const int nt_run = (MODE == 0) ? 1 : n_tok;
        for (int k = 0; k < nt_run; ++k) {
            const float2* xk = reinterpret_cast<const float2*>(x + (size_t) k * 2048);
            float s[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                float2 xv[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    xv[q] = __ldg(xk + 64 * g + lane64 + q * 256);
                }
                float a = 0.0f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t weight = wv[g][q];
                    a = __fmaf_rn(f32_from_bf16((uint16_t) weight), xv[q].x, a);
                    a = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), xv[q].y, a);
                }
                s[g] = a;
            }
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
            const float total = vk_wave64_tsum4_stage2(s, lane64);
#else
            const float total = s[0] + s[1] + s[2] + s[3];
#endif
            if (lane64 == 0) {
                if (write_aux) y_aux[k] = total;
                else logits_scratch[(size_t) k * 256 + out_row] = total;
            }
        }
    };

    if constexpr (V2) {
        const int w_id = (int) blockIdx.x * 4 + wave64;
        eval_row_w64(w_bf16 + (size_t) w_id * 2048, false, w_id);
        if constexpr (HAS_AUX) {
            if (w_id == 0) {
                eval_row_w64(w_aux_bf16, true, 0);
            } else if (w_id <= 16) {
                const int r2 = 239 + w_id;
                eval_row_w64(w_bf16 + (size_t) r2 * 2048, false, r2);
            }
        } else {
            if (w_id < 16) {
                const int r2 = 240 + w_id;
                eval_row_w64(w_bf16 + (size_t) r2 * 2048, false, r2);
            }
        }
    } else {
        const bool is_aux = HAS_AUX && ((int) blockIdx.x == 64);
        if (is_aux && wave64 != 0) return;
        const int row = (int) blockIdx.x * 4 + wave64;
        eval_row_w64(is_aux ? w_aux_bf16 : (w_bf16 + (size_t) (row & 255) * 2048), is_aux, row);
        if (is_aux) return;
    }

    __syncthreads();
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__GFX12__)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
#endif
    __syncthreads();

    __shared__ int s_last;
    if (tid == 0) {
#if defined(__HIP_DEVICE_COMPILE__)
        const unsigned prev = __hip_atomic_fetch_add(done_counter, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        const bool is_last = (prev == (V2 ? 59u : 63u));
        if (is_last) __hip_atomic_store(done_counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        s_last = is_last ? 1 : 0;
#else
        (void) done_counter;
        s_last = 0;
#endif
    }
    __syncthreads();
    if (!s_last) return;

#if defined(__HIP_DEVICE_COMPILE__)
#if __has_builtin(__hip_atomic_thread_fence)
    __hip_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#endif
#endif

    const int lane = tid & 31;
    const int tk = tid >> 5;
    if constexpr (MODE == 0) {
        if (tk == 0) {
            route_and_plan_256x8_t1_body<true>(
                logits_scratch, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane);
        }
    } else if constexpr (MODE == 1) {
        route_and_plan_256x8_m4_body<true, FAST, V2>(
            logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane, tk);
    } else {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
        if constexpr (W64_LOCKSTEP) {
            route_and_plan_256x8_m8_w64_body<true>(
                logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane, tk, tid);
            return;
        }
#endif
        route_and_plan_256x8_m8_generic_body<true>(
            logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane, tk, tid, 256);
    }
#endif
}

__device__ __forceinline__ float vk_wsum32_exact_no1(float v) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    v += vk_dpp_xor_f<16>(v);
    v += vk_dpp_xor_f<8>(v);
    v += vk_dpp_xor_f<4>(v);
    v += vk_dpp_xor_f<2>(v);
    return v;
}

template <int MODE, bool HAS_AUX, bool FAST, bool V2 = false>
__global__ void __launch_bounds__(256, 4) bf16_router_fused_plan_256x8_w32_kernel(
    const float* __restrict__ x, const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ w_aux_bf16, float* __restrict__ y_aux,
    float* __restrict__ logits_scratch, int32_t* __restrict__ ids, float* __restrict__ weights,
    int n_tok, const int32_t* __restrict__ res_layer, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob, int32_t* __restrict__ plan,
    long long capx, uint32_t* __restrict__ done_counter, volatile uint32_t* plan_err) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) x; (void) w_bf16; (void) w_aux_bf16; (void) y_aux;
    (void) logits_scratch; (void) ids; (void) weights; (void) n_tok;
    (void) res_layer; (void) cache_base; (void) slot_off; (void) blob;
    (void) plan; (void) capx; (void) done_counter; (void) plan_err;
    return;
#else
#pragma clang fp contract(off)
    if constexpr (!HAS_AUX) { (void) w_aux_bf16; (void) y_aux; }
    if constexpr (MODE == 0) (void) n_tok;
    const int tid = (int) threadIdx.x;
    const int lane32 = tid & 31;
    int wave32 = tid >> 5;
#if defined(__HIP_DEVICE_COMPILE__)
    wave32 = (int) __builtin_amdgcn_readfirstlane(wave32);
#endif
    constexpr int NT = (MODE == 0) ? 1 : ((MODE == 1) ? 4 : 8);

    if constexpr (V2) {
        __shared__ float s_half[4][2][NT];
        __shared__ float s_aux[HAS_AUX ? 2 : 1][NT];
        const int pair_id = wave32 >> 1;
        const int half_w = wave32 & 1;
        const int row = (int) blockIdx.x * 4 + pair_id;
        auto eval_half_row = [&](const uint16_t* row_bf16, float (&out_v)[NT]) {
            const uint32_t* w2 = reinterpret_cast<const uint32_t*>(row_bf16);
#pragma unroll
            for (int k = 0; k < NT; ++k) out_v[k] = 0.0f;
            for (int c = 0; c < 2; ++c) {
                uint32_t wv[2][4];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int vw = 2 * (2 * c + j) + half_w;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        wv[j][q] = __builtin_nontemporal_load(w2 + 32 * vw + lane32 + q * 256);
                    }
                }
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    if (MODE == 0 || k < n_tok) {
                        const float2* xk = reinterpret_cast<const float2*>(x + (size_t) k * 2048);
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const int vw = 2 * (2 * c + j) + half_w;
                            float2 xv[4];
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                xv[q] = __ldg(xk + 32 * vw + lane32 + q * 256);
                            }
                            float a = 0.0f;
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const uint32_t weight = wv[j][q];
                                a = __fmaf_rn(f32_from_bf16((uint16_t) weight), xv[q].x, a);
                                a = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), xv[q].y, a);
                            }
                            a = gdn_wsum32_exact(a);
                            out_v[k] = (lane32 == vw) ? a : out_v[k];
                        }
                    }
                }
            }
        };

        float v[NT];
        eval_half_row(w_bf16 + (size_t) row * 2048, v);
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (MODE == 0 || k < n_tok) {
                const float part = vk_wsum32_exact_no1(v[k]);
                if (lane32 == half_w) s_half[pair_id][half_w][k] = part;
            }
        }
        if constexpr (HAS_AUX) {
            if ((int) blockIdx.x == 0 && pair_id == 0) {
                float va[NT];
                eval_half_row(w_aux_bf16, va);
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    if (MODE == 0 || k < n_tok) {
                        const float part = vk_wsum32_exact_no1(va[k]);
                        if (lane32 == half_w) s_aux[half_w][k] = part;
                    }
                }
            }
        }
        __syncthreads();
        if (half_w == 0 && lane32 == 0) {
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (MODE == 0 || k < n_tok) {
                    logits_scratch[(size_t) k * 256 + row] = s_half[pair_id][0][k] + s_half[pair_id][1][k];
                }
            }
            if constexpr (HAS_AUX) {
                if ((int) blockIdx.x == 0 && pair_id == 0) {
#pragma unroll
                    for (int k = 0; k < NT; ++k) {
                        if (MODE == 0 || k < n_tok) {
                            y_aux[k] = s_aux[0][k] + s_aux[1][k];
                        }
                    }
                }
            }
        }
    } else {
        const bool is_aux = HAS_AUX && ((int) blockIdx.x == 32);
        if (is_aux && wave32 != 0) return;
        const int row = (int) blockIdx.x * 8 + wave32;
        const uint32_t* w2 = reinterpret_cast<const uint32_t*>(
            is_aux ? w_aux_bf16 : (w_bf16 + (size_t) (row & 255) * 2048));
        float v[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k) v[k] = 0.0f;
        for (int c = 0; c < 4; ++c) {
            uint32_t wv[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    wv[j][q] = __builtin_nontemporal_load(w2 + 32 * (2 * c + j) + lane32 + q * 256);
                }
            }
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (MODE == 0 || k < n_tok) {
                    const float2* xk = reinterpret_cast<const float2*>(x + (size_t) k * 2048);
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int vw = 2 * c + j;
                        float2 xv[4];
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            xv[q] = __ldg(xk + 32 * vw + lane32 + q * 256);
                        }
                        float a = 0.0f;
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const uint32_t weight = wv[j][q];
                            a = __fmaf_rn(f32_from_bf16((uint16_t) weight), xv[q].x, a);
                            a = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), xv[q].y, a);
                        }
                        a = gdn_wsum32_exact(a);
                        v[k] = (lane32 == vw) ? a : v[k];
                    }
                }
            }
        }
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (MODE == 0 || k < n_tok) {
                const float total = gdn_wsum32_exact(v[k]);
                if (lane32 == 0) {
                    if (is_aux) y_aux[k] = total;
                    else logits_scratch[(size_t) k * 256 + row] = total;
                }
            }
        }
        if (is_aux) return;
    }

    __syncthreads();
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__GFX12__)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
#endif
    __syncthreads();

    __shared__ int s_last;
    if (tid == 0) {
#if defined(__HIP_DEVICE_COMPILE__)
        const unsigned prev = __hip_atomic_fetch_add(done_counter, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        const bool is_last = (prev == (V2 ? 63u : 31u));
        if (is_last) __hip_atomic_store(done_counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        s_last = is_last ? 1 : 0;
#else
        (void) done_counter;
        s_last = 0;
#endif
    }
    __syncthreads();
    if (!s_last) return;

#if defined(__HIP_DEVICE_COMPILE__)
#if __has_builtin(__hip_atomic_thread_fence)
    __hip_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#endif
#endif

    const int lane = tid & 31;
    const int tk = tid >> 5;
    if constexpr (MODE == 0) {
        if (tk == 0) {
            route_and_plan_256x8_t1_body<true>(
                logits_scratch, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane);
        }
    } else if constexpr (MODE == 1) {
        route_and_plan_256x8_m4_body<true, FAST, V2>(
            logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane, tk);
    } else {
        route_and_plan_256x8_m8_generic_body<true>(
            logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane, tk, tid, 256);
    }
#endif
}

__device__ __forceinline__ void vk_bf16_u4_dot_step(uint4 wv, float4 xa, float4 xb, float (&acc)[4]) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    acc[0] = __fmaf_rn(f32_from_bf16((uint16_t) wv.x), xa.x, acc[0]);
    acc[0] = __fmaf_rn(f32_from_bf16((uint16_t) (wv.x >> 16)), xa.y, acc[0]);
    acc[1] = __fmaf_rn(f32_from_bf16((uint16_t) wv.y), xa.z, acc[1]);
    acc[1] = __fmaf_rn(f32_from_bf16((uint16_t) (wv.y >> 16)), xa.w, acc[1]);
    acc[2] = __fmaf_rn(f32_from_bf16((uint16_t) wv.z), xb.x, acc[2]);
    acc[2] = __fmaf_rn(f32_from_bf16((uint16_t) (wv.z >> 16)), xb.y, acc[2]);
    acc[3] = __fmaf_rn(f32_from_bf16((uint16_t) wv.w), xb.z, acc[3]);
    acc[3] = __fmaf_rn(f32_from_bf16((uint16_t) (wv.w >> 16)), xb.w, acc[3]);
}

__device__ __forceinline__ float vk_r32_fold_u4_exact(const float (&acc)[4], int grp) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    const bool hi4 = (grp & 4) != 0;
    const bool hi2 = (grp & 2) != 0;
    const float p0 = (hi4 ? acc[2] : acc[0]) + vk_dpp_xor_f<4>(hi4 ? acc[0] : acc[2]);
    const float p1 = (hi4 ? acc[3] : acc[1]) + vk_dpp_xor_f<4>(hi4 ? acc[1] : acc[3]);
    const float q0 = (hi2 ? p1 : p0) + vk_dpp_xor_f<2>(hi2 ? p0 : p1);
    const float r0 = q0 + vk_dpp_xor_f<1>(q0);
    const float t0 = r0 + vk_dpp_xor_f<4>(r0);
    return t0 + vk_dpp_xor_f<2>(t0);
}

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
__device__ __forceinline__ float vk_w64_g_tsum4(float v0, float v1, float v2, float v3, int g) {
#pragma clang fp contract(off)
    v0 += vk_w64_xor16_f(v0); v0 += vk_dpp_xor_f<8>(v0);
    v1 += vk_w64_xor16_f(v1); v1 += vk_dpp_xor_f<8>(v1);
    v2 += vk_w64_xor16_f(v2); v2 += vk_dpp_xor_f<8>(v2);
    v3 += vk_w64_xor16_f(v3); v3 += vk_dpp_xor_f<8>(v3);
    const float packed = (g == 0) ? v0 : ((g == 1) ? v1 : ((g == 2) ? v2 : v3));
    return packed + __shfl_xor(packed, 32, 64);
}
#endif

template <int MODE, bool HAS_AUX, bool W64_LOCKSTEP, bool FAST>
#if defined(__gfx906__) || defined(__GFX9__)
__global__ void __launch_bounds__(320, 1) bf16_router_fused_plan_256x8_w64_v3_kernel(
#else
__global__ void __launch_bounds__(320) bf16_router_fused_plan_256x8_w64_v3_kernel(
#endif
    const float* __restrict__ x, const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ w_aux_bf16, float* __restrict__ y_aux,
    float* __restrict__ logits_scratch, int32_t* __restrict__ ids, float* __restrict__ weights,
    int n_tok, const int32_t* __restrict__ res_layer, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob, int32_t* __restrict__ plan,
    long long capx, uint32_t* __restrict__ done_counter, volatile uint32_t* plan_err) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
#pragma clang fp contract(off)
    if constexpr (!HAS_AUX) { (void) w_aux_bf16; (void) y_aux; }
    if constexpr (MODE == 0) (void) n_tok;
    constexpr int PASS_NT = (MODE == 0) ? 1 : ((MODE == 2) ? 6 : 4);
    constexpr int N_PASS = (MODE == 3) ? 2 : 1;
    __shared__ __align__(16) float s_x[PASS_NT][2048];
    const int tid = (int) threadIdx.x;
    const int lane64 = tid & 63;
    int wave64 = tid >> 6;
    wave64 = (int) __builtin_amdgcn_readfirstlane(wave64);
    const int w_id = (int) blockIdx.x * 5 + wave64;
    if ((int) blockIdx.x < 52) {
        const bool has_row = (w_id < 256) || (HAS_AUX && w_id == 256);
        const bool is_aux_w = HAS_AUX && (w_id == 256);
        const int half = lane64 >> 5;
        const int l32 = lane64 & 31;
        const int g = l32 >> 3;
        const int grp = l32 & 7;
        uint4 wv[4];
        if (has_row) {
            const uint16_t* row_bf16 = is_aux_w ? w_aux_bf16 : (w_bf16 + (size_t) (w_id & 255) * 2048);
            const STRATA_VK_GLOBAL_AS uint4* w4 = vk_readfirstlane_cptr(reinterpret_cast<const uint4*>(row_bf16));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t u4_idx = (uint32_t) (64 * q + 16 * g + 8 * half + grp);
                wv[q] = vk_ca_load_u4(w4 + u4_idx);
            }
        }
        const int nt_total = (MODE == 0) ? 1 : n_tok;
#pragma unroll
        for (int pass = 0; pass < N_PASS; ++pass) {
            const int k0 = pass * PASS_NT;
            const int nt_p = (MODE == 0) ? 1 : ((nt_total - k0) < PASS_NT ? (nt_total - k0) : PASS_NT);
            for (int kp = 0; kp < PASS_NT; ++kp) {
                if (MODE == 0 || kp < nt_p) {
                    const float4* xk4 = reinterpret_cast<const float4*>(x + (size_t) (k0 + kp) * 2048);
                    float4* sk4 = reinterpret_cast<float4*>(&s_x[kp][0]);
                    sk4[tid] = __ldg(xk4 + tid);
                    if (tid < 192) sk4[tid + 320] = __ldg(xk4 + tid + 320);
                }
            }
            __syncthreads();
            if (has_row) {
                const int f4_base = 32 * g + 16 * half + 2 * grp;
#pragma unroll
                for (int kp = 0; kp < PASS_NT; ++kp) {
                    if (MODE == 0 || kp < nt_p) {
                        const float4* sk4 = reinterpret_cast<const float4*>(&s_x[kp][0]);
                        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const int f4_i = 128 * q + f4_base;
                            vk_bf16_u4_dot_step(wv[q], sk4[f4_i], sk4[f4_i + 1], acc);
                        }
                        float w = vk_r32_fold_u4_exact(acc, grp);
                        w = (__float_as_uint(w) == 0x80000000u) ? 0.0f : w;
                        w += vk_w64_xor16_f(w);
                        w += vk_dpp_xor_f<8>(w);
                        w += __shfl_xor(w, 32, 64);
                        if (lane64 == 0) {
                            const int kg = k0 + kp;
                            if (is_aux_w) y_aux[kg] = w;
                            else logits_scratch[(size_t) kg * 256 + w_id] = w;
                        }
                    }
                }
            }
            if constexpr (N_PASS > 1) {
                if (pass + 1 < N_PASS) __syncthreads();
            }
        }
    }

    __syncthreads();
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();

    __shared__ int s_last;
    if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(done_counter, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        const bool is_last = (prev == 59u);
        if (is_last) __hip_atomic_store(done_counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        s_last = is_last ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;

    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    const int lane = tid & 31;
    const int tk = tid >> 5;
    if constexpr (MODE == 0) {
        if (tk == 0) {
            route_and_plan_256x8_t1_body<true>(
                logits_scratch, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane);
        }
    } else if constexpr (MODE == 1) {
        route_and_plan_256x8_m4_body<true, FAST, false>(
            logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane, tk);
    } else {
        if constexpr (W64_LOCKSTEP) {
            route_and_plan_256x8_m8_w64_body<true>(
                logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane, tk, tid);
            return;
        }
        route_and_plan_256x8_m8_generic_body<true>(
            logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane, tk, tid, 320);
    }
#else
    (void) x; (void) w_bf16; (void) w_aux_bf16; (void) y_aux;
    (void) logits_scratch; (void) ids; (void) weights; (void) n_tok;
    (void) res_layer; (void) cache_base; (void) slot_off; (void) blob;
    (void) plan; (void) capx; (void) done_counter; (void) plan_err;
    return;
#endif
}

template <int MODE, bool HAS_AUX, bool FAST>
__global__ void __launch_bounds__(256, 4) bf16_router_fused_plan_256x8_w32_v3_kernel(
    const float* __restrict__ x, const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ w_aux_bf16, float* __restrict__ y_aux,
    float* __restrict__ logits_scratch, int32_t* __restrict__ ids, float* __restrict__ weights,
    int n_tok, const int32_t* __restrict__ res_layer, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob, int32_t* __restrict__ plan,
    long long capx, uint32_t* __restrict__ done_counter, volatile uint32_t* plan_err) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) x; (void) w_bf16; (void) w_aux_bf16; (void) y_aux;
    (void) logits_scratch; (void) ids; (void) weights; (void) n_tok;
    (void) res_layer; (void) cache_base; (void) slot_off; (void) blob;
    (void) plan; (void) capx; (void) done_counter; (void) plan_err;
    return;
#else
#pragma clang fp contract(off)
    if constexpr (!HAS_AUX) { (void) w_aux_bf16; (void) y_aux; }
    if constexpr (MODE == 0) (void) n_tok;
    constexpr int PASS_NT = (MODE == 0) ? 1 : ((MODE == 2) ? 6 : 4);
    constexpr int N_PASS = (MODE == 3) ? 2 : 1;
    __shared__ __align__(16) float s_x[PASS_NT][2048];
    const int tid = (int) threadIdx.x;
    const int lane32 = tid & 31;
    int wave32 = tid >> 5;
#if defined(__HIP_DEVICE_COMPILE__)
    wave32 = (int) __builtin_amdgcn_readfirstlane(wave32);
#endif
    const bool is_aux = HAS_AUX && ((int) blockIdx.x == 32);
    const bool active_wave = !is_aux || (wave32 == 0);
    const int row = (int) blockIdx.x * 8 + wave32;
    const STRATA_VK_GLOBAL_AS uint4* w4 = nullptr;
    if (active_wave) {
        const uint16_t* row_bf16 = is_aux ? w_aux_bf16 : (w_bf16 + (size_t) (row & 255) * 2048);
        w4 = vk_readfirstlane_cptr(reinterpret_cast<const uint4*>(row_bf16));
    }
    const int grp = lane32 & 7;
    const int nt_total = (MODE == 0) ? 1 : n_tok;

    if constexpr (N_PASS == 1) {
#pragma unroll
        for (int kp = 0; kp < PASS_NT; ++kp) {
            if (MODE == 0 || kp < nt_total) {
                const float4* xk4 = reinterpret_cast<const float4*>(x + (size_t) kp * 2048);
                float4* sk4 = reinterpret_cast<float4*>(&s_x[kp][0]);
                sk4[tid] = __ldg(xk4 + tid);
                sk4[tid + 256] = __ldg(xk4 + tid + 256);
            }
        }
        __syncthreads();
        if (active_wave) {
            uint4 wv[4];
            float wA[PASS_NT];
#pragma unroll
            for (int q = 0; q < 4; ++q) wv[q] = vk_nt_load_u4(w4 + 64 * q + lane32);
#pragma unroll
            for (int kp = 0; kp < PASS_NT; ++kp) {
                if (MODE == 0 || kp < nt_total) {
                    const float4* sk4 = reinterpret_cast<const float4*>(&s_x[kp][0]);
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int f4_i = 128 * q + 2 * lane32;
                        vk_bf16_u4_dot_step(wv[q], sk4[f4_i], sk4[f4_i + 1], acc);
                    }
                    const float w = vk_r32_fold_u4_exact(acc, grp);
                    wA[kp] = (__float_as_uint(w) == 0x80000000u) ? 0.0f : w;
                }
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) wv[q] = vk_nt_load_u4(w4 + 64 * q + 32 + lane32);
#pragma unroll
            for (int kp = 0; kp < PASS_NT; ++kp) {
                if (MODE == 0 || kp < nt_total) {
                    const float4* sk4 = reinterpret_cast<const float4*>(&s_x[kp][0]);
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int f4_i = 128 * q + 64 + 2 * lane32;
                        vk_bf16_u4_dot_step(wv[q], sk4[f4_i], sk4[f4_i + 1], acc);
                    }
                    const float w_raw = vk_r32_fold_u4_exact(acc, grp);
                    const float wB = (__float_as_uint(w_raw) == 0x80000000u) ? 0.0f : w_raw;
                    float sum04 = wA[kp] + wB;
                    sum04 += vk_dpp_xor_f<16>(sum04);
                    const float total = sum04 + vk_dpp_xor_f<8>(sum04);
                    if (lane32 == 0) {
                        if (is_aux) y_aux[kp] = total;
                        else logits_scratch[(size_t) kp * 256 + row] = total;
                    }
                }
            }
        }
    } else {
        uint4 wvA[4];
        uint4 wvB[4];
        if (active_wave) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                wvA[q] = vk_nt_load_u4(w4 + 64 * q + lane32);
                wvB[q] = vk_nt_load_u4(w4 + 64 * q + 32 + lane32);
            }
        }
#pragma unroll
        for (int pass = 0; pass < N_PASS; ++pass) {
            const int k0 = pass * PASS_NT;
            const int nt_p = (nt_total - k0) < PASS_NT ? (nt_total - k0) : PASS_NT;
#pragma unroll
            for (int kp = 0; kp < PASS_NT; ++kp) {
                if (kp < nt_p) {
                    const float4* xk4 = reinterpret_cast<const float4*>(x + (size_t) (k0 + kp) * 2048);
                    float4* sk4 = reinterpret_cast<float4*>(&s_x[kp][0]);
                    sk4[tid] = __ldg(xk4 + tid);
                    sk4[tid + 256] = __ldg(xk4 + tid + 256);
                }
            }
            __syncthreads();
            if (active_wave) {
                float wA[PASS_NT];
#pragma unroll
                for (int kp = 0; kp < PASS_NT; ++kp) {
                    if (kp < nt_p) {
                        const float4* sk4 = reinterpret_cast<const float4*>(&s_x[kp][0]);
                        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const int f4_i = 128 * q + 2 * lane32;
                            vk_bf16_u4_dot_step(wvA[q], sk4[f4_i], sk4[f4_i + 1], acc);
                        }
                        const float w = vk_r32_fold_u4_exact(acc, grp);
                        wA[kp] = (__float_as_uint(w) == 0x80000000u) ? 0.0f : w;
                    }
                }
#pragma unroll
                for (int kp = 0; kp < PASS_NT; ++kp) {
                    if (kp < nt_p) {
                        const float4* sk4 = reinterpret_cast<const float4*>(&s_x[kp][0]);
                        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const int f4_i = 128 * q + 64 + 2 * lane32;
                            vk_bf16_u4_dot_step(wvB[q], sk4[f4_i], sk4[f4_i + 1], acc);
                        }
                        const float w_raw = vk_r32_fold_u4_exact(acc, grp);
                        const float wB = (__float_as_uint(w_raw) == 0x80000000u) ? 0.0f : w_raw;
                        float sum04 = wA[kp] + wB;
                        sum04 += vk_dpp_xor_f<16>(sum04);
                        const float total = sum04 + vk_dpp_xor_f<8>(sum04);
                        if (lane32 == 0) {
                            const int kg = k0 + kp;
                            if (is_aux) y_aux[kg] = total;
                            else logits_scratch[(size_t) kg * 256 + row] = total;
                        }
                    }
                }
            }
            if (pass + 1 < N_PASS) __syncthreads();
        }
    }
    if (is_aux) return;

    __syncthreads();
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__GFX12__)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#elif defined(__GFX10__) || defined(__GFX11__) || defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt_vscnt null, 0" ::: "memory");
#else
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
#endif
    __syncthreads();

    __shared__ int s_last;
    if (tid == 0) {
#if defined(__HIP_DEVICE_COMPILE__)
        const unsigned prev = __hip_atomic_fetch_add(done_counter, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        const bool is_last = (prev == 31u);
        if (is_last) __hip_atomic_store(done_counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        s_last = is_last ? 1 : 0;
#else
        (void) done_counter;
        s_last = 0;
#endif
    }
    __syncthreads();
    if (!s_last) return;

#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#endif

    const int lane = tid & 31;
    const int tk = tid >> 5;
    if constexpr (MODE == 0) {
        if (tk == 0) {
            route_and_plan_256x8_t1_body<true>(
                logits_scratch, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane);
        }
    } else if constexpr (MODE == 1) {
        route_and_plan_256x8_m4_body<true, true, false>(
            logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane, tk);
    } else {
        route_and_plan_256x8_m8_generic_body<true>(
            logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane, tk, tid, 256);
    }
#endif
}

// STRATA_ROUTER_W64_V4 (gfx906 / wave64): grid=52 (260 waves, drop <52 branch), loads s_x into register temporaries
// tx0/tx1 before NT (glc slc) weight loads, folds tokens with transposed vk_w64_g_tsum4 (1 ds_bpermute per 4 tok),
// and drains with a single __syncthreads() before done_counter (prev == 51u).
template <int MODE, bool HAS_AUX, bool W64_LOCKSTEP, bool FAST>
#if defined(__gfx906__) || defined(__GFX9__)
__global__ void __launch_bounds__(320, 1) bf16_router_fused_plan_256x8_w64_v4_kernel(
#else
__global__ void __launch_bounds__(320) bf16_router_fused_plan_256x8_w64_v4_kernel(
#endif
    const float* __restrict__ x, const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ w_aux_bf16, float* __restrict__ y_aux,
    float* __restrict__ logits_scratch, int32_t* __restrict__ ids, float* __restrict__ weights,
    int n_tok, const int32_t* __restrict__ res_layer, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob, int32_t* __restrict__ plan,
    long long capx, uint32_t* __restrict__ done_counter, volatile uint32_t* plan_err) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
#pragma clang fp contract(off)
    if constexpr (!HAS_AUX) { (void) w_aux_bf16; (void) y_aux; }
    if constexpr (MODE == 0) (void) n_tok;
    constexpr int PASS_NT = (MODE == 0) ? 1 : ((MODE == 2) ? 6 : 4);
    constexpr int N_PASS = (MODE == 3) ? 2 : 1;
    __shared__ __align__(16) float s_x[PASS_NT][2048];
    const int tid = (int) threadIdx.x;
    const int lane64 = tid & 63;
    int wave64 = tid >> 6;
    wave64 = (int) __builtin_amdgcn_readfirstlane(wave64);
    const int w_id = (int) blockIdx.x * 5 + wave64;
    const bool has_row = (w_id < 256) || (HAS_AUX && w_id == 256);
    const bool is_aux_w = HAS_AUX && (w_id == 256);
    const int half = lane64 >> 5;
    const int l32 = lane64 & 31;
    const int g = l32 >> 3;
    const int grp = l32 & 7;
    const int f4_base = 32 * g + 16 * half + 2 * grp;
    const STRATA_VK_GLOBAL_AS uint4* w4 = nullptr;
    if (has_row) {
        const uint16_t* row_bf16 = is_aux_w ? w_aux_bf16 : (w_bf16 + (size_t) (w_id & 255) * 2048);
        w4 = vk_readfirstlane_cptr(reinterpret_cast<const uint4*>(row_bf16));
    }
    uint4 wv[4];
    const int nt_total = (MODE == 0) ? 1 : n_tok;
#pragma unroll
    for (int pass = 0; pass < N_PASS; ++pass) {
        const int k0 = pass * PASS_NT;
        const int nt_p = (MODE == 0) ? 1 : ((nt_total - k0) < PASS_NT ? (nt_total - k0) : PASS_NT);
        float4 tx0[PASS_NT];
        float4 tx1[PASS_NT];
#pragma unroll
        for (int kp = 0; kp < PASS_NT; ++kp) {
            if (MODE == 0 || kp < nt_p) {
                const STRATA_VK_GLOBAL_AS float4* const xk4 =
                    reinterpret_cast<const STRATA_VK_GLOBAL_AS float4*>(
                        vk_readfirstlane_cptr(x + (size_t) (k0 + kp) * 2048));
                tx0[kp] = vk_ca_load_f4(xk4 + tid);
                if (tid < 192) tx1[kp] = vk_ca_load_f4(xk4 + tid + 320);
            }
        }
        if (pass == 0 && has_row) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t u4_idx = (uint32_t) (64 * q + 16 * g + 8 * half + grp);
                wv[q] = vk_nt_load_u4(w4 + u4_idx);
            }
        }
#pragma unroll
        for (int kp = 0; kp < PASS_NT; ++kp) {
            if (MODE == 0 || kp < nt_p) {
                float4* sk4 = reinterpret_cast<float4*>(&s_x[kp][0]);
                sk4[tid] = tx0[kp];
                if (tid < 192) sk4[tid + 320] = tx1[kp];
            }
        }
        __syncthreads();
        if (has_row) {
            float w_tok[PASS_NT];
#pragma unroll
            for (int kp = 0; kp < PASS_NT; ++kp) {
                if (MODE == 0 || kp < nt_p) {
                    const float4* sk4 = reinterpret_cast<const float4*>(&s_x[kp][0]);
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int f4_i = 128 * q + f4_base;
                        vk_bf16_u4_dot_step(wv[q], sk4[f4_i], sk4[f4_i + 1], acc);
                    }
                    const float w_raw = vk_r32_fold_u4_exact(acc, grp);
                    w_tok[kp] = (__float_as_uint(w_raw) == 0x80000000u) ? 0.0f : w_raw;
                } else {
                    w_tok[kp] = 0.0f;
                }
            }
            const float t0 = vk_w64_g_tsum4(
                w_tok[0],
                (PASS_NT > 1) ? w_tok[1] : 0.0f,
                (PASS_NT > 2) ? w_tok[2] : 0.0f,
                (PASS_NT > 3) ? w_tok[3] : 0.0f,
                g);
            if (half == 0 && grp == 0 && g < nt_p) {
                const int kg = k0 + g;
                if (is_aux_w) y_aux[kg] = t0;
                else logits_scratch[(size_t) kg * 256 + w_id] = t0;
            }
            if constexpr (PASS_NT > 4) {
                const float t1 = vk_w64_g_tsum4(
                    w_tok[4],
                    (PASS_NT > 5) ? w_tok[5] : 0.0f,
                    0.0f,
                    0.0f,
                    g);
                if (half == 0 && grp == 0 && (4 + g) < nt_p) {
                    const int kg = k0 + 4 + g;
                    if (is_aux_w) y_aux[kg] = t1;
                    else logits_scratch[(size_t) kg * 256 + w_id] = t1;
                }
            }
        }
        if constexpr (N_PASS > 1) {
            if (pass + 1 < N_PASS) __syncthreads();
        }
    }

    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();

    __shared__ int s_last;
    if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(done_counter, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        const bool is_last = (prev == 51u);
        if (is_last) __hip_atomic_store(done_counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        s_last = is_last ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;

    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    const int lane = tid & 31;
    const int tk = tid >> 5;
    if constexpr (MODE == 0) {
        if (tk == 0) {
            route_and_plan_256x8_t1_body<true>(
                logits_scratch, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane);
        }
    } else if constexpr (MODE == 1) {
        route_and_plan_256x8_m4_body<true, FAST, false>(
            logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane, tk);
    } else {
        if constexpr (W64_LOCKSTEP) {
            route_and_plan_256x8_m8_w64_body<true>(
                logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane, tk, tid);
            return;
        }
        route_and_plan_256x8_m8_generic_body<true>(
            logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane, tk, tid, 320);
    }
#else
    (void) x; (void) w_bf16; (void) w_aux_bf16; (void) y_aux;
    (void) logits_scratch; (void) ids; (void) weights; (void) n_tok;
    (void) res_layer; (void) cache_base; (void) slot_off; (void) blob;
    (void) plan; (void) capx; (void) done_counter; (void) plan_err;
    return;
#endif
}

// STRATA_ROUTER_W32_64CTA (gfx1030 / wave32): 64 CTAs x 128 threads (4 rows/CTA), zero s_x LDS, reads x via L1/L2
// cached loads and w_bf16 via slc uint4 loads, folds w_aux into CTA 0, and runs DPP top-k + plan on prev == 63u.
template <int MODE, bool HAS_AUX, bool FAST>
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
__global__ void __launch_bounds__(128) bf16_router_fused_plan_256x8_w32_64cta_kernel(
#elif defined(__GFX10__) || defined(__gfx1030__) || (defined(__HIPCC__) && !defined(__gfx906__) && !defined(__GFX9__))
__global__ void __launch_bounds__(128, 8) bf16_router_fused_plan_256x8_w32_64cta_kernel(
#else
__global__ void __launch_bounds__(128, 4) bf16_router_fused_plan_256x8_w32_64cta_kernel(
#endif
    const float* __restrict__ x, const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ w_aux_bf16, float* __restrict__ y_aux,
    float* __restrict__ logits_scratch, int32_t* __restrict__ ids, float* __restrict__ weights,
    int n_tok, const int32_t* __restrict__ res_layer, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob, int32_t* __restrict__ plan,
    long long capx, uint32_t* __restrict__ done_counter, volatile uint32_t* plan_err) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) x; (void) w_bf16; (void) w_aux_bf16; (void) y_aux;
    (void) logits_scratch; (void) ids; (void) weights; (void) n_tok;
    (void) res_layer; (void) cache_base; (void) slot_off; (void) blob;
    (void) plan; (void) capx; (void) done_counter; (void) plan_err;
    return;
#else
#pragma clang fp contract(off)
    if constexpr (!HAS_AUX) { (void) w_aux_bf16; (void) y_aux; }
    if constexpr (MODE == 0) (void) n_tok;
    constexpr int MAX_NT = (MODE == 0) ? 1 : ((MODE == 1) ? 4 : ((MODE == 2) ? 6 : 8));
    const int tid = (int) threadIdx.x;
    const int lane32 = tid & 31;
    int wave32 = tid >> 5;
#if defined(__HIP_DEVICE_COMPILE__)
    wave32 = (int) __builtin_amdgcn_readfirstlane(wave32);
#endif
    const int grp = lane32 & 7;
    const int row = (int) blockIdx.x * 4 + wave32;
    const int nt_total = (MODE == 0) ? 1 : n_tok;

    auto eval_row_w32 = [&](const uint16_t* row_bf16, bool write_aux, int out_row) {
        const STRATA_VK_GLOBAL_AS uint4* const w4 = vk_readfirstlane_cptr(reinterpret_cast<const uint4*>(row_bf16));
        uint4 wv[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) wv[q] = vk_nt_load_u4(w4 + 64 * q + lane32);
        float wA[MAX_NT];
#pragma unroll
        for (int kp = 0; kp < MAX_NT; ++kp) {
            if (MODE == 0 || kp < nt_total) {
                const STRATA_VK_GLOBAL_AS float4* const xk4 =
                    reinterpret_cast<const STRATA_VK_GLOBAL_AS float4*>(vk_readfirstlane_cptr(x + (size_t) kp * 2048));
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int f4_i = 128 * q + 2 * lane32;
                    vk_bf16_u4_dot_step(wv[q], vk_ca_load_f4(xk4 + f4_i), vk_ca_load_f4(xk4 + f4_i + 1), acc);
                }
                const float w = vk_r32_fold_u4_exact(acc, grp);
                wA[kp] = (__float_as_uint(w) == 0x80000000u) ? 0.0f : w;
            }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) wv[q] = vk_nt_load_u4(w4 + 64 * q + 32 + lane32);
#pragma unroll
        for (int kp = 0; kp < MAX_NT; ++kp) {
            if (MODE == 0 || kp < nt_total) {
                const STRATA_VK_GLOBAL_AS float4* const xk4 =
                    reinterpret_cast<const STRATA_VK_GLOBAL_AS float4*>(vk_readfirstlane_cptr(x + (size_t) kp * 2048));
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int f4_i = 128 * q + 64 + 2 * lane32;
                    vk_bf16_u4_dot_step(wv[q], vk_ca_load_f4(xk4 + f4_i), vk_ca_load_f4(xk4 + f4_i + 1), acc);
                }
                const float w_raw = vk_r32_fold_u4_exact(acc, grp);
                const float wB = (__float_as_uint(w_raw) == 0x80000000u) ? 0.0f : w_raw;
                float sum04 = wA[kp] + wB;
                sum04 += vk_dpp_xor_f<16>(sum04);
                const float total = sum04 + vk_dpp_xor_f<8>(sum04);
                if (lane32 == 0) {
                    if (write_aux) y_aux[kp] = total;
                    else logits_scratch[(size_t) kp * 256 + out_row] = total;
                }
            }
        }
    };

    eval_row_w32(w_bf16 + (size_t) row * 2048, false, row);
    if constexpr (HAS_AUX) {
        if (blockIdx.x == 0 && wave32 == 0) {
            eval_row_w32(w_aux_bf16, true, 0);
        }
    }

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__GFX12__)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#elif defined(__GFX10__) || defined(__GFX11__) || defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt_vscnt null, 0" ::: "memory");
#else
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
#endif
    __syncthreads();

    __shared__ int s_last;
    if (tid == 0) {
#if defined(__HIP_DEVICE_COMPILE__)
        const unsigned prev = __hip_atomic_fetch_add(done_counter, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        const bool is_last = (prev == 63u);
        if (is_last) __hip_atomic_store(done_counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        s_last = is_last ? 1 : 0;
#else
        (void) done_counter;
        s_last = 0;
#endif
    }
    __syncthreads();
    if (!s_last) return;

#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#endif

    const int lane = tid & 31;
    const int tk = tid >> 5;
    if constexpr (MODE == 0) {
        if (tk == 0) {
            route_and_plan_256x8_t1_body<true>(
                logits_scratch, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane);
        }
    } else if constexpr (MODE == 1) {
        route_and_plan_256x8_m4_body<true, FAST, false>(
            logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane, tk);
    } else {
        route_and_plan_256x8_m8_generic_body<true>(
            logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane, tk, tid, 128);
    }
#endif
}

// STRATA_ROUTER_W32_V4 (gfx1030 / wave32): 64 expert CTAs (4 experts/CTA @ 2 waves/expert) + 1 parallel w_aux CTA
// (grid=65, block=256), K_TILE=1024 2-pass s_x LDS staging (<= 26 KB static LDS -> >= 2 WGs/CU on RDNA2), single
// running acc across both passes for exact 0-ULP FMA order, slc=0 cached weight loads, <= 64 VGPR, 0 priv/spill.
template <int MODE, bool HAS_AUX, bool FAST>
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
__global__ void __launch_bounds__(256) bf16_router_fused_plan_256x8_w32_v4_kernel(
#else
__global__ void __launch_bounds__(256, 4) bf16_router_fused_plan_256x8_w32_v4_kernel(
#endif
    const float* __restrict__ x, const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ w_aux_bf16, float* __restrict__ y_aux,
    float* __restrict__ logits_scratch, int32_t* __restrict__ ids, float* __restrict__ weights,
    int n_tok, const int32_t* __restrict__ res_layer, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob, int32_t* __restrict__ plan,
    long long capx, uint32_t* __restrict__ done_counter, volatile uint32_t* plan_err) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) x; (void) w_bf16; (void) w_aux_bf16; (void) y_aux;
    (void) logits_scratch; (void) ids; (void) weights; (void) n_tok;
    (void) res_layer; (void) cache_base; (void) slot_off; (void) blob;
    (void) plan; (void) capx; (void) done_counter; (void) plan_err;
    return;
#else
#pragma clang fp contract(off)
    if constexpr (!HAS_AUX) { (void) w_aux_bf16; (void) y_aux; }
    if constexpr (MODE == 0) (void) n_tok;
    constexpr int K_TILE = 1024;
    constexpr int PASS_NT = (MODE == 0) ? 1 : ((MODE == 2) ? 6 : 4);
    constexpr int N_PASS = (MODE == 3) ? 2 : 1;
    __shared__ __align__(16) float s_x[PASS_NT][K_TILE];
    __shared__ float s_wB[4][4][PASS_NT];
    const int tid = (int) threadIdx.x;
    const int lane32 = tid & 31;
    int wave32 = tid >> 5;
#if defined(__HIP_DEVICE_COMPILE__)
    wave32 = (int) __builtin_amdgcn_readfirstlane(wave32);
#endif
    const int expert_local = wave32 >> 1;
    const int ab = wave32 & 1;
    const bool is_aux = HAS_AUX && ((int) blockIdx.x == 64);
    const bool active_wave = !is_aux || (expert_local == 0);
    const int row = (int) blockIdx.x * 4 + expert_local;
    const STRATA_VK_GLOBAL_AS uint4* w4 = nullptr;
    if (active_wave) {
        const uint16_t* row_bf16 = is_aux ? w_aux_bf16 : (w_bf16 + (size_t) (row & 255) * 2048);
        w4 = vk_readfirstlane_cptr(reinterpret_cast<const uint4*>(row_bf16));
    }
    const int grp = lane32 & 7;
    const int g = lane32 >> 3;
    const int nt_total = (MODE == 0) ? 1 : n_tok;

#pragma unroll
    for (int pass = 0; pass < N_PASS; ++pass) {
        const int k0 = pass * PASS_NT;
        const int nt_p = (MODE == 0) ? 1 : ((nt_total - k0) < PASS_NT ? (nt_total - k0) : PASS_NT);
        float acc[PASS_NT][4];
#pragma unroll
        for (int kp = 0; kp < PASS_NT; ++kp) {
            acc[kp][0] = 0.0f;
            acc[kp][1] = 0.0f;
            acc[kp][2] = 0.0f;
            acc[kp][3] = 0.0f;
        }
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            if (pass > 0 || kt > 0) __syncthreads();
#pragma unroll
            for (int kp = 0; kp < PASS_NT; ++kp) {
                if (MODE == 0 || kp < nt_p) {
                    const STRATA_VK_GLOBAL_AS float4* const xk4 = reinterpret_cast<const STRATA_VK_GLOBAL_AS float4*>(
                        vk_readfirstlane_cptr(x + (size_t) (k0 + kp) * 2048 + kt * K_TILE));
                    float4* sk4 = reinterpret_cast<float4*>(&s_x[kp][0]);
                    sk4[tid] = vk_ca_load_f4(xk4 + tid);
                }
            }
            __syncthreads();
            if (active_wave) {
                uint4 wv[2];
#pragma unroll
                for (int ql = 0; ql < 2; ++ql) {
                    const int q = kt * 2 + ql;
                    wv[ql] = vk_ca_load_u4(w4 + 64 * q + 32 * ab + lane32);
                }
#pragma unroll
                for (int kp = 0; kp < PASS_NT; ++kp) {
                    if (MODE == 0 || kp < nt_p) {
                        const float4* sk4 = reinterpret_cast<const float4*>(&s_x[kp][0]);
#pragma unroll
                        for (int ql = 0; ql < 2; ++ql) {
                            const int f4_i = 128 * ql + 64 * ab + 2 * lane32;
                            vk_bf16_u4_dot_step(wv[ql], sk4[f4_i], sk4[f4_i + 1], acc[kp]);
                        }
                    }
                }
            }
        }
        if (active_wave) {
#pragma unroll
            for (int kp = 0; kp < PASS_NT; ++kp) {
                if (MODE == 0 || kp < nt_p) {
                    const float w_raw = vk_r32_fold_u4_exact(acc[kp], grp);
                    const float w = (__float_as_uint(w_raw) == 0x80000000u) ? 0.0f : w_raw;
                    if (ab == 0) {
                        acc[kp][0] = w;
                    } else if (grp == 0) {
                        s_wB[expert_local][g][kp] = w;
                    }
                }
            }
        }
        __syncthreads();
        if (active_wave && ab == 0) {
#pragma unroll
            for (int kp = 0; kp < PASS_NT; ++kp) {
                if (MODE == 0 || kp < nt_p) {
                    float sum04 = acc[kp][0] + s_wB[expert_local][g][kp];
                    sum04 += vk_dpp_xor_f<16>(sum04);
                    const float total = sum04 + vk_dpp_xor_f<8>(sum04);
                    if (lane32 == 0) {
                        const int kg = k0 + kp;
                        if (is_aux) y_aux[kg] = total;
                        else logits_scratch[(size_t) kg * 256 + row] = total;
                    }
                }
            }
        }
    }
    if (is_aux) return;

    __syncthreads();
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__GFX12__)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#elif defined(__GFX10__) || defined(__GFX11__) || defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt_vscnt null, 0" ::: "memory");
#else
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
#endif
    __syncthreads();

    __shared__ int s_last;
    if (tid == 0) {
#if defined(__HIP_DEVICE_COMPILE__)
        const unsigned prev = __hip_atomic_fetch_add(done_counter, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        const bool is_last = (prev == 63u);
        if (is_last) __hip_atomic_store(done_counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        s_last = is_last ? 1 : 0;
#else
        (void) done_counter;
        s_last = 0;
#endif
    }
    __syncthreads();
    if (!s_last) return;

#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#endif

    const int lane = tid & 31;
    const int tk = tid >> 5;
    if constexpr (MODE == 0) {
        if (tk == 0) {
            route_and_plan_256x8_t1_body<true>(
                logits_scratch, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane);
        }
    } else if constexpr (MODE == 1) {
        route_and_plan_256x8_m4_body<true, FAST, false>(
            logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane, tk);
    } else {
        route_and_plan_256x8_m8_generic_body<true>(
            logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err, lane, tk, tid, 256);
    }
#endif
}
#endif   // __HIPCC__

#if defined(__HIPCC__) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700   // __match_any_sync or warp32 shfl
template <bool DPP = true, bool FAST = false>
__global__ void __launch_bounds__(32) resident_plan_warp_kernel(const int32_t* __restrict__ ids, int n, int k,
                                                                const int32_t* __restrict__ res, int n_expert,
                                                                const uint8_t* cache_base,
                                                                const unsigned long long* slot_off, long long blob,
                                                                int32_t* __restrict__ pl, long long capx,
                                                                uint32_t* skip, uint32_t ring,
                                                                volatile uint32_t* plan_err) {
    const int lane = threadIdx.x;
    const int32_t eid = (lane < n) ? ids[lane] : (-2 - lane);
    const int32_t slot = (lane < n && eid >= 0 && eid < n_expert) ? res[eid] : -1;
    if (__any_sync(0xffffffffu, lane < n && slot < 0)) {
        if (lane == 0) {
            if (skip != nullptr) *skip = 0;
            else {
                pl[0] = 0; pl[1] = 0; pl[2] = 0;
                if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
            }
        }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    // Fast path for T == 1 (n == k): all k top experts of one token are strictly distinct!
    if (n == k) {
        if (lane < n) {
            ptr[lane] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[lane] = lane;
            dst[lane] = lane;
            tok[lane] = 0;
        }
        if (lane == 0) {
            start[n] = n;
            start2[0] = n;
            counts[0] = n;
            counts[1] = n;
            counts[2] = 0;
            if (skip != nullptr) { __threadfence(); *skip = ring; }
        }
        return;
    }

    // T == 2..4 (n <= 32): single-cycle Ampere __match_any_sync grouping, zero shared memory, zero barriers!
    const unsigned match = match_any_warp32<DPP, FAST>(eid, n);
    const int first_j = (lane < n) ? (__ffs(match) - 1) : lane;
    const bool is_first = (lane < n) && (first_j == lane);
    const int rank_in_group = (lane < n) ? __popc(match & ((1u << lane) - 1u)) : 0;
    const int my_cnt = is_first ? __popc(match) : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    const int excl = pref - my_pack;
    const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);
    if (is_first) {
        const int grp_idx = excl & 0xffff;
        const int ent_start = excl >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (lane < n) {
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = lane;
        tok[out_idx] = lane / k;
    }
    const int groups = __shfl_sync(0xffffffffu, pref, 31) & 0xffff;
    if (lane == 0) {
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
        if (skip != nullptr) { __threadfence(); *skip = ring; }
    }
}
#else   // sm_60 / sm_61: see route_and_plan_256x8_m4_kernel
template <bool DPP = true, bool FAST = false>
__global__ void __launch_bounds__(32) resident_plan_warp_kernel(const int32_t* __restrict__, int, int,
                                                                const int32_t* __restrict__, int,
                                                                const uint8_t*,
                                                                const unsigned long long*, long long,
                                                                int32_t* __restrict__, long long,
                                                                uint32_t*, uint32_t,
                                                                volatile uint32_t*) {}
#endif
#endif   // STRATA_Q4_OPT && !__HIPCC__

template <int NT>
__global__ void __launch_bounds__(NT) resident_hits_plan_kernel(const int32_t* __restrict__ ids, int n, int k,
                                                                const int32_t* __restrict__ res, int n_expert,
                                                                const uint8_t* cache_base,
                                                                const unsigned long long* slot_off, long long blob,
                                                                int32_t* __restrict__ pl, long long capx) {
    constexpr int NW = NT / 32;
    __shared__ int32_t s_ids[NT];
    __shared__ int32_t s_excl[NT];
    __shared__ int32_t s_wsum[NW];
    const int tid = threadIdx.x;

    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = ids[tid];
        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        s_ids[tid] = slot >= 0 ? eid : -1;
    } else {
        s_ids[tid] = -1;
    }
    __syncthreads();

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    const bool hit = (tid < n && slot >= 0);
    if (hit) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (hit && first_j == tid);
    const int my_cnt = is_first ? count_same : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    s_excl[tid] = pref - my_pack;
    if (lane == 31) s_wsum[warp] = pref;
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < warp) tot += s_wsum[w];
        }
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (hit) {
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < fj_warp) fj_tot += s_wsum[w];
        }
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int tot = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) tot += s_wsum[w];
        const int groups = tot & 0xffff;
        const int entries = tot >> 16;
        start[groups] = entries;
        start2[0] = entries;
        counts[0] = groups;
        counts[1] = entries;
        counts[2] = 0;
    }
}

template <int NT>
__global__ void __launch_bounds__(NT) route_tail_renorm_kernel(const int32_t* __restrict__ ids, float* __restrict__ w,
                                                               const int32_t* __restrict__ res, int n_tok, int k,
                                                               int n_expert, int tail_rank) {
    __shared__ int32_t s_ids[NT];
    __shared__ uint8_t s_skip[NT];
    const int tid = threadIdx.x;
    const int n = n_tok * k;

    int32_t eid = -1;
    if (tid < n) {
        eid = ids[tid];
        s_ids[tid] = eid;
    } else {
        s_ids[tid] = -1;
    }
    __syncthreads();

    uint8_t sk = 0;
    if (tid < n && eid >= 0 && eid < n_expert && res[eid] < 0) {
        int min_r = k;
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                const int rj = j % k;
                if (rj < min_r) min_r = rj;
            }
        }
        if (min_r >= tail_rank) sk = 1;
    }
    s_skip[tid] = sk;
    __syncthreads();

    if (tid < n_tok) {
        float orig_sum = 0.0f;
        float kept_sum = 0.0f;
        for (int r = 0; r < k; ++r) {
            const float wr = w[tid * k + r];
            orig_sum += wr;
            if (!s_skip[tid * k + r]) kept_sum += wr;
        }
        if (kept_sum > 0.0f && kept_sum < orig_sum) {
            const float scale = orig_sum / kept_sum;
            for (int r = 0; r < k; ++r) {
                w[tid * k + r] = s_skip[tid * k + r] ? 0.0f : (w[tid * k + r] * scale);
            }
        }
    }
}
// The same plan in one block of 128 threads (n <= 128): thread i owns entry i. Groups are the distinct experts in
// order of first occurrence; group g's entries are its occurrences in increasing i - exactly the loop above
// (S26: the one-thread loop took ~44 us per call on gfx1151, 48 per window).
__global__ void resident_plan_par_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                         int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                         long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                         uint32_t ring) {
    __shared__ int32_t s_id[128];
    __shared__ int s_first[128], s_size[128];
    __shared__ int s_bad;
    const int i = threadIdx.x;
    if (i == 0) s_bad = 0;
    __syncthreads();
    int32_t e = -1;
    if (i < n) {
        e = ids[i];
        s_id[i] = e;
        if (e < 0 || e >= n_expert || res[e] < 0) s_bad = 1;
    }
    __syncthreads();
    if (s_bad) { if (i == 0) *skip = 0; return; }
    int first = i, rank = 0, size = 0;
    if (i < n) {
        for (int j = 0; j < n; ++j) {
            const bool same = s_id[j] == e;
            if (same && j < first) first = j;
            if (same && j < i) ++rank;
            size += same;
        }
    }
    if (i < n) { s_first[i] = first; s_size[i] = size; }
    __syncthreads();
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (i < n) {
        // group of entry i = the number of first occurrences before `first`; its start = their sizes' sum
        int group = 0, gstart = 0;
        for (int j = 0; j < first; ++j)
            if (s_first[j] == j) { ++group; gstart += s_size[j]; }
        if (i == first) {
            const int32_t slot = res[e];
            ptr[group] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[group] = gstart;
        }
        dst[gstart + rank] = i;
        tok[gstart + rank] = i / k;
        if (i == 0) {
            int groups = 0;
            for (int j = 0; j < n; ++j) groups += s_first[j] == j;
            start[groups] = n;
            start2[0] = n;
            counts[0] = groups;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __threadfence();
    __syncthreads();
    if (i == 0) *skip = ring;
}
__global__ void wait_flag_ge_or_kernel(const volatile uint32_t* flag, uint32_t value, const volatile uint32_t* skip) {
    if (*skip == value) return;
    while (*flag < value) strata_spin_pause();
    __threadfence_system();
}
__global__ void copy_i32_unless_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int n,
                                       const uint32_t* skip, uint32_t value) {
    if (*skip == value) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
__global__ void copy_or_zero_kernel(float4* __restrict__ dst, const volatile float4* src, long long n4,
                                    const uint32_t* skip, uint32_t value) {
    const bool zero = *skip == value;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long long) gridDim.x * blockDim.x)
        dst[i] = zero ? make_float4(0.f, 0.f, 0.f, 0.f) : const_cast<const float4*>(src)[i];
}
}  // namespace

void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                   const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                   long long capx, uint32_t* skip, uint32_t ring, void* stream, uint32_t* plan_err,
                   bool allow_partial) {
#if !defined(__HIPCC__)
    const int fast_mode = resident_plan_fast_mode();
    // Preserve Q4 T=1 warp path contract on duplicate synthetic inputs in mode 1.
#if defined(STRATA_Q4_OPT)
    const bool legacy_t1 = fast_mode == 1 && !allow_partial && n_entries == k &&
                           n_entries <= 32 && route_and_plan_256x8_supported();
#else
    const bool legacy_t1 = false;
#endif
    if (fast_mode && !legacy_t1 && n_expert > 0 && n_expert <= 256 && n_entries >= 0 && n_entries <= 1280) {
        if (allow_partial)
            resident_plan_indexed_kernel<true><<<1, 256, 0, (cudaStream_t)stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, skip, ring, plan_err, fast_mode);
        else
            resident_plan_indexed_kernel<false><<<1, 256, 0, (cudaStream_t)stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, skip, ring, plan_err, fast_mode);
        check("resident_plan_indexed"); return;
    }
#endif
    if (allow_partial) {
        if (n_entries > kResidentPlanNarrow) {
            if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
                resident_plan_kernel<kResidentPlanMax, true><<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err);
            else {
                std::fprintf(stderr, "resident_plan: %d entries, at most %d\n", n_entries, kResidentPlanMax);
                std::exit(1);
            }
        } else {
            resident_plan_kernel<kResidentPlanNarrow, true><<<1, kResidentPlanNarrow, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err);
        }
    } else {
#if defined(STRATA_Q4_OPT)
        if (n_entries <= 32 && route_and_plan_256x8_supported()) {   // qwen4-opt: one warp, no shared memory, no barriers (sm_70+/HIP, q4_lite)
#if defined(__HIPCC__)
            if (vk_dpp_on()) {
                if (router_topk_fast_on())
                    resident_plan_warp_kernel<true, true><<<1, 32, 0, (cudaStream_t) stream>>>(
                        ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, skip, ring, plan_err);
                else
                    resident_plan_warp_kernel<true, false><<<1, 32, 0, (cudaStream_t) stream>>>(
                        ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, skip, ring, plan_err);
            } else {
                resident_plan_warp_kernel<false, false><<<1, 32, 0, (cudaStream_t) stream>>>(
                    ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, skip, ring, plan_err);
            }
#else
            resident_plan_warp_kernel<false, false><<<1, 32, 0, (cudaStream_t) stream>>>(
                ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, skip, ring, plan_err);
#endif
        } else
#endif
        if (n_entries > kResidentPlanNarrow) {
            if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
                resident_plan_kernel<kResidentPlanMax, false><<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err);
            else {
                std::fprintf(stderr, "resident_plan: %d entries, at most %d\n", n_entries, kResidentPlanMax);
                std::exit(1);
            }
        } else {
            resident_plan_kernel<kResidentPlanNarrow, false><<<1, kResidentPlanNarrow, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err);
        }
    }
    check("resident_plan");
}
#if defined(STRATA_Q4_OPT)
#if !defined(__HIPCC__)
namespace {
constexpr int kMtpPickBlocks = 32;
constexpr int kMtpPickThreads = 256;
constexpr int kMtpPickCtas = 8;
constexpr int kMtpPickClusterThreads = 1024;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define STRATA_MTP_PICK_CLUSTER 1
#else
#define STRATA_MTP_PICK_CLUSTER 0
#endif

struct MtpPickScratch {
    unsigned counter;
    unsigned pad[3];
    float v[kMtpPickBlocks];
    int idx[kMtpPickBlocks];
    float sum[kMtpPickBlocks];
};
static_assert(sizeof(MtpPickScratch) <= sizeof(ArgRow), "MtpPickScratch must fit in argmax_rows_scratch_bytes(1)");

__device__ __forceinline__ void merge_pick(float& av, int& ai, float& as,
                                           float ov, int oi, float os, int none) {
    if (oi >= none) return;
    if (ai >= none) { av = ov; ai = oi; as = os; return; }
    if (ov > av) {
        as = as * __expf(av - ov) + os;
        av = ov;
        ai = oi;
    } else if (ov == av) {
        if (oi < ai) ai = oi;
        as += os;
    } else {
        as += os * __expf(ov - av);
    }
}

__device__ __forceinline__ void scan_elem(float x, int i, int n_vocab, float& bv, int& bi, float& bs) {
    if (x > bv) {
        bs = (bi < n_vocab ? bs * __expf(bv - x) : 0.0f) + 1.0f;
        bv = x;
        bi = i;
    } else if (bi < n_vocab) {
        if (x == bv) {
            if (i < bi) bi = i;
            bs += 1.0f;
        } else {
            bs += __expf(x - bv);
        }
    }
}

__device__ __forceinline__ void copy_r_and_publish(const float* __restrict__ R_src, int64_t R_stride,
                                                   const int32_t* __restrict__ row_dev, float* __restrict__ R_dst,
                                                   int n_vocab, const int32_t* __restrict__ dvocab,
                                                   int32_t* __restrict__ out_ids, float* __restrict__ out_probs,
                                                   int32_t* __restrict__ tok_dst, int32_t* __restrict__ m_out,
                                                   int j, float* __restrict__ m_prob,
                                                   int32_t raw_tok, float prob, int t, int nt) {
    if (R_src != nullptr && R_dst != nullptr && row_dev != nullptr && R_stride > 0) {
        const int row = *row_dev;
        const float* src_row = R_src + (size_t) row * (size_t) R_stride;
        if ((R_stride & 3) == 0 && (((uintptr_t) src_row | (uintptr_t) R_dst) & 15u) == 0) {
            const int64_t n4 = R_stride >> 2;
            const float4* s4 = reinterpret_cast<const float4*>(src_row);
            float4* d4 = reinterpret_cast<float4*>(R_dst);
            for (int64_t i = t; i < n4; i += nt) d4[i] = s4[i];
        } else {
            for (int64_t i = t; i < R_stride; i += nt) R_dst[i] = src_row[i];
        }
    }
    __syncthreads();
    if (t == 0) {
        const int32_t tok = (dvocab != nullptr && raw_tok >= 0) ? dvocab[raw_tok] : raw_tok;
        if (out_ids != nullptr) out_ids[0] = tok;
        if (out_probs != nullptr) out_probs[0] = prob;
        if (tok_dst != nullptr) *tok_dst = tok;
        if (m_prob != nullptr) ((volatile float*) m_prob)[j] = prob;
        __threadfence_system();
        if (m_out != nullptr) ((volatile int32_t*) m_out)[j] = tok;
    }
}

__global__ void __launch_bounds__(kMtpPickClusterThreads)
mtp_greedy_select_prob_cluster_kernel(const float* __restrict__ logits, int n_vocab,
                                      const int32_t* __restrict__ dvocab,
                                      const float* __restrict__ R_src, int64_t R_stride,
                                      const int32_t* __restrict__ row_dev, float* __restrict__ R_dst,
                                      int32_t* __restrict__ out_ids, float* __restrict__ out_probs,
                                      int32_t* __restrict__ tok_dst, int32_t* __restrict__ m_out,
                                      int j, float* __restrict__ m_prob) {
#if STRATA_MTP_PICK_CLUSTER
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float ss[32];
    __shared__ float cv[kMtpPickCtas];
    __shared__ int ci[kMtpPickCtas];
    __shared__ float cs_s[kMtpPickCtas];
    unsigned rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    float bv = __int_as_float(0xff800000);
    int bi = n_vocab;
    float bs = 0.0f;
    constexpr int S = kMtpPickCtas * kMtpPickClusterThreads;
    int v = (int) rank * kMtpPickClusterThreads + (int) threadIdx.x;
    const float ninf = __int_as_float(0xff800000);
    for (; v + 3 * S < n_vocab; v += 4 * S) {
        const float x0 = logits[v], x1 = logits[v + S], x2 = logits[v + 2 * S], x3 = logits[v + 3 * S];
        float m4 = x0;
        int i4 = v;
        if (x1 > m4) { m4 = x1; i4 = v + S; }
        if (x2 > m4) { m4 = x2; i4 = v + 2 * S; }
        if (x3 > m4) { m4 = x3; i4 = v + 3 * S; }
        if (m4 > ninf) {
            const float s4 = __expf(x0 - m4) + __expf(x1 - m4) + __expf(x2 - m4) + __expf(x3 - m4);
            merge_pick(bv, bi, bs, m4, i4, s4, n_vocab);
        } else {
            scan_elem(x0, v, n_vocab, bv, bi, bs);
            scan_elem(x1, v + S, n_vocab, bv, bi, bs);
            scan_elem(x2, v + 2 * S, n_vocab, bv, bi, bs);
            scan_elem(x3, v + 3 * S, n_vocab, bv, bi, bs);
        }
    }
    for (; v < n_vocab; v += S) scan_elem(logits[v], v, n_vocab, bv, bi, bs);
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        const float os = __shfl_down_sync(0xffffffffu, bs, off);
        merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
    }
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; ss[warp] = bs; }
    __syncthreads();
    if (warp == 0) {
        bv = sv[lane]; bi = si[lane]; bs = ss[lane];
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            const float os = __shfl_down_sync(0xffffffffu, bs, off);
            merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
        }
    }
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    if (threadIdx.x == 0) {
        uint64_t a;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &cv[rank]), "r"(0u));
        *reinterpret_cast<float*>(a) = bv;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &ci[rank]), "r"(0u));
        *reinterpret_cast<int*>(a) = bi;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &cs_s[rank]), "r"(0u));
        *reinterpret_cast<float*>(a) = bs;
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    if (rank != 0) return;
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    if (warp == 0) {
        bv = lane < kMtpPickCtas ? cv[lane] : ninf;
        bi = lane < kMtpPickCtas ? ci[lane] : n_vocab;
        bs = lane < kMtpPickCtas ? cs_s[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            const float os = __shfl_down_sync(0xffffffffu, bs, off);
            merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
        }
        if (lane == 0) {
            si[0] = bi < n_vocab ? bi : 0;
            ss[0] = (bi < n_vocab && bs > 0.0f) ? (1.0f / bs) : 0.0f;
        }
    }
    __syncthreads();
    copy_r_and_publish(R_src, R_stride, row_dev, R_dst, n_vocab, dvocab, out_ids, out_probs, tok_dst,
                       m_out, j, m_prob, si[0], ss[0], (int) threadIdx.x, kMtpPickClusterThreads);
#else
    (void) logits; (void) n_vocab; (void) dvocab; (void) R_src; (void) R_stride; (void) row_dev;
    (void) R_dst; (void) out_ids; (void) out_probs; (void) tok_dst; (void) m_out; (void) j; (void) m_prob;
    __trap();
#endif
}

__global__ void mtp_greedy_select_prob_kernel(const float* __restrict__ logits, int n_vocab,
                                              const int32_t* __restrict__ dvocab,
                                              const float* __restrict__ R_src, int64_t R_stride,
                                              const int32_t* __restrict__ row_dev,
                                              float* __restrict__ R_dst,
                                              int32_t* __restrict__ out_ids, float* __restrict__ out_probs,
                                              int32_t* __restrict__ tok_dst, int32_t* __restrict__ m_out,
                                              int j, float* __restrict__ m_prob,
                                              MtpPickScratch* __restrict__ sc) {
    const int b = (int) blockIdx.x;
    const int t = (int) threadIdx.x;
    const int tid = b * kMtpPickThreads + t;
    constexpr int kStride = kMtpPickBlocks * kMtpPickThreads;
    float bv = __int_as_float(0xff800000);
    int bi = n_vocab;
    float bs = 0.0f;
    for (int i = tid; i < n_vocab; i += kStride) scan_elem(logits[i], i, n_vocab, bv, bi, bs);
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        const float os = __shfl_down_sync(0xffffffffu, bs, off);
        merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ float ss[8];
    const int warp = t >> 5, lane = t & 31;
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; ss[warp] = bs; }
    __syncthreads();
    if (warp == 0) {
        bv = lane < 8 ? sv[lane] : __int_as_float(0xff800000);
        bi = lane < 8 ? si[lane] : n_vocab;
        bs = lane < 8 ? ss[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            const float os = __shfl_down_sync(0xffffffffu, bs, off);
            merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
        }
    }
    __shared__ bool last;
    if (t == 0) {
        sc->v[b] = bv; sc->idx[b] = bi; sc->sum[b] = bs;
        __threadfence();
        last = atomicAdd(&sc->counter, 1u) == (unsigned) (kMtpPickBlocks - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (warp == 0) {
        bv = ((volatile const float*) sc->v)[lane];
        bi = ((volatile const int*) sc->idx)[lane];
        bs = ((volatile const float*) sc->sum)[lane];
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            const float os = __shfl_down_sync(0xffffffffu, bs, off);
            merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
        }
        if (lane == 0) {
            sc->counter = 0;
            si[0] = bi < n_vocab ? bi : 0;
            ss[0] = (bi < n_vocab && bs > 0.0f) ? (1.0f / bs) : 0.0f;
        }
    }
    __syncthreads();
    copy_r_and_publish(R_src, R_stride, row_dev, R_dst, n_vocab, dvocab, out_ids, out_probs, tok_dst,
                       m_out, j, m_prob, si[0], ss[0], t, kMtpPickThreads);
}

bool mtp_pick_cluster_ok(cudaStream_t stream, cudaLaunchConfig_t& cfg, cudaLaunchAttribute (&at)[1]) {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = kMtpPickCtas;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(kMtpPickCtas, 1, 1);
    cfg.blockDim = dim3(kMtpPickClusterThreads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    int cur = ok[dev].load(std::memory_order_relaxed);
    if (cur == 0) {
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        const bool runs = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, mtp_greedy_select_prob_cluster_kernel) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, mtp_greedy_select_prob_cluster_kernel, &cfg) ==
                              cudaSuccess &&
                          clusters >= 1;
        cudaGetLastError();
        cur = runs ? 1 : 2;
        ok[dev].store(cur, std::memory_order_relaxed);
    }
    return cur == 1;
}
}  // namespace

void mtp_greedy_select_prob(const float* logits, int n_vocab, const int32_t* dvocab,
                            const float* R_src, int64_t R_stride, const int32_t* row_dev,
                            float* R_dst, int32_t* out_ids, float* out_probs,
                            int32_t* tok_dst, int32_t* m_out, int j, float* m_prob,
                            void* scratch, void* stream) {
    if (n_vocab <= 0 || logits == nullptr || scratch == nullptr) return;
    cudaStream_t s = (cudaStream_t) stream;
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[1];
    if (mtp_pick_cluster_ok(s, cfg, at)) {
        const cudaError_t e = cudaLaunchKernelEx(
            &cfg, mtp_greedy_select_prob_cluster_kernel, logits, n_vocab, dvocab, R_src, R_stride, row_dev,
            R_dst, out_ids, out_probs, tok_dst, m_out, j, m_prob);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "mtp_greedy_select_prob cluster launch: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        return;
    }
    mtp_greedy_select_prob_kernel<<<kMtpPickBlocks, kMtpPickThreads, 0, s>>>(
        logits, n_vocab, dvocab, R_src, R_stride, row_dev, R_dst, out_ids, out_probs,
        tok_dst, m_out, j, m_prob, (MtpPickScratch*) scratch);
    check("mtp_greedy_select_prob");
}
#else
void mtp_greedy_select_prob(const float*, int, const int32_t*, const float*, int64_t, const int32_t*,
                            float*, int32_t*, float*, int32_t*, int32_t*, int, float*, void*, void*) {}
#endif  // !__HIPCC__
bool route_and_plan_256x8_supported() {
    if (!strata::core::q4_opt_enabled()) return false;
#if defined(__HIPCC__)
    return true;
#else
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    return major >= 7;   // __match_any_sync: Volta and newer
#endif
}
namespace {
template <bool DPP, bool W64_LOCKSTEP = false, bool FAST = false>
void launch_route_and_plan_256x8(const float* logits, int32_t* ids, float* weights, int n_tok,
                                 const int32_t* res_layer, const uint8_t* cache_base,
                                 const unsigned long long* slot_off, long long blob, int32_t* plan,
                                 long long capx, cudaStream_t st, uint32_t* plan_err) {
    if (n_tok == 1) {
        route_and_plan_256x8_t1_kernel<DPP><<<1, 32, 0, st>>>(
            logits, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, plan_err);
    } else if (n_tok <= 4) {
        route_and_plan_256x8_m4_kernel<DPP, FAST><<<1, dim3(32, n_tok), 0, st>>>(
            logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err);
    } else {
        route_and_plan_256x8_m8_kernel<DPP, W64_LOCKSTEP><<<1, dim3(32, n_tok), 0, st>>>(
            logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err);
    }
}
#if !defined(__HIPCC__)
// #8211 launches the fused router/plan kernels with the PDL attribute; a card outside the #8211 table (strata/core/nv8211.hpp: STRATA_NV8211=0, the
// architecture's off switch, an unmeasured sm_120 SKU) keeps the released plain launch (REVIEW-NV M4)
template <class Kern, class... Args>
static void launch_router_plan(Kern kernel, dim3 grid, dim3 block, cudaStream_t st, Args... args) {
    if (strata::nv8211_current()) launch_pdl(kernel, grid, block, 0, st, args...);
    else kernel<<<grid, block, 0, st>>>(args...);
}
#endif
}  // namespace
void route_and_plan_256x8(const float* logits, int32_t* ids, float* weights, int n_tok,
                          const int32_t* res_layer, const uint8_t* cache_base,
                          const unsigned long long* slot_off, long long blob, int32_t* plan,
                          long long capx, void* stream, uint32_t* plan_err) {
    cudaStream_t st = (cudaStream_t) stream;
#if defined(__HIPCC__)
    static const bool rap_w64_on = [] {
        const char* v = std::getenv("STRATA_VK_RAP_M8_W64");
        return v == nullptr || *v == '\0' || std::atoi(v) != 0;
    }();
    if (vk_dpp_on()) {
        const bool fast = router_topk_fast_on();
        if (rap_w64_on && is_wave64_dev()) {
            if (fast)
                launch_route_and_plan_256x8<true, true, true>(logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, st, plan_err);
            else
                launch_route_and_plan_256x8<true, true, false>(logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, st, plan_err);
        } else {
            if (fast)
                launch_route_and_plan_256x8<true, false, true>(logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, st, plan_err);
            else
                launch_route_and_plan_256x8<true, false, false>(logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, st, plan_err);
        }
    } else {
        launch_route_and_plan_256x8<false, false, false>(logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, st, plan_err);
    }
#else
    if (n_tok == 1) {
        launch_router_plan(route_and_plan_256x8_t1_kernel<false>, dim3(1), dim3(32), st,
                   logits, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
    } else if (n_tok <= 4) {
        launch_router_plan(route_and_plan_256x8_m4_kernel<false, false>, dim3(1), dim3(32, n_tok), st,
                   logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
    } else if (n_tok <= 8) {
        launch_router_plan(route_and_plan_256x8_m8_kernel<false, false>, dim3(1), dim3(32, n_tok), st,
                   logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
#if STRATA_VERIFY_MAX_T >= 16
    } else {
        launch_router_plan(route_and_plan_256x8_w64_kernel, dim3(1), dim3(32, 16), st,
                   logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
#endif
    }
#endif
    check("route_and_plan_256x8");
}
#endif

bool router_fused_plan_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ROUTER_FUSED_PLAN");
        if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
        return router_fused_v3_on() || router_w64_v4_on() || router_w32_64cta_on() || router_w32_v4_on();
    }();
    return on;
}

#if defined(STRATA_Q4_OPT) && defined(__HIPCC__)
namespace {
template <int MODE, bool HAS_AUX, bool W64_LOCKSTEP, bool FAST>
void launch_bf16_router_fused_plan_256x8_mode(
    const float* x, const uint16_t* w_bf16, const uint16_t* w_aux_bf16, float* y_aux,
    float* logits_scratch, int32_t* ids, float* weights, int n_tok,
    const int32_t* res_layer, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob, int32_t* plan,
    long long capx, uint32_t* done_counter, cudaStream_t st, uint32_t* plan_err,
    bool wave64, bool v2, bool v3, bool w64_v4, bool w32_64cta, bool w32_v4) {
    if (w64_v4) {
        bf16_router_fused_plan_256x8_w64_v4_kernel<MODE, HAS_AUX, W64_LOCKSTEP, FAST><<<52u, 320u, 0, st>>>(
            x, w_bf16, w_aux_bf16, y_aux, logits_scratch, ids, weights, n_tok,
            res_layer, cache_base, slot_off, blob, plan, capx, done_counter, plan_err);
        return;
    }
    if (w32_v4) {
        const unsigned grid = HAS_AUX ? 65u : 64u;
        bf16_router_fused_plan_256x8_w32_v4_kernel<MODE, HAS_AUX, FAST><<<grid, 256u, 0, st>>>(
            x, w_bf16, w_aux_bf16, y_aux, logits_scratch, ids, weights, n_tok,
            res_layer, cache_base, slot_off, blob, plan, capx, done_counter, plan_err);
        return;
    }
    if (w32_64cta) {
        bf16_router_fused_plan_256x8_w32_64cta_kernel<MODE, HAS_AUX, FAST><<<64u, 128u, 0, st>>>(
            x, w_bf16, w_aux_bf16, y_aux, logits_scratch, ids, weights, n_tok,
            res_layer, cache_base, slot_off, blob, plan, capx, done_counter, plan_err);
        return;
    }
    if (v3) {
        if (wave64) {
            bf16_router_fused_plan_256x8_w64_v3_kernel<MODE, HAS_AUX, W64_LOCKSTEP, FAST><<<60u, 320u, 0, st>>>(
                x, w_bf16, w_aux_bf16, y_aux, logits_scratch, ids, weights, n_tok,
                res_layer, cache_base, slot_off, blob, plan, capx, done_counter, plan_err);
        } else {
            const unsigned grid = HAS_AUX ? 33u : 32u;
            bf16_router_fused_plan_256x8_w32_v3_kernel<MODE, HAS_AUX, FAST><<<grid, 256u, 0, st>>>(
                x, w_bf16, w_aux_bf16, y_aux, logits_scratch, ids, weights, n_tok,
                res_layer, cache_base, slot_off, blob, plan, capx, done_counter, plan_err);
        }
        return;
    }
    if constexpr (MODE < 3) {
        if (wave64) {
            const unsigned grid = v2 ? 60u : (HAS_AUX ? 65u : 64u);
            if (v2) {
                bf16_router_fused_plan_256x8_w64_kernel<MODE, HAS_AUX, W64_LOCKSTEP, FAST, true><<<grid, 256u, 0, st>>>(
                    x, w_bf16, w_aux_bf16, y_aux, logits_scratch, ids, weights, n_tok,
                    res_layer, cache_base, slot_off, blob, plan, capx, done_counter, plan_err);
            } else {
                bf16_router_fused_plan_256x8_w64_kernel<MODE, HAS_AUX, W64_LOCKSTEP, FAST, false><<<grid, 256u, 0, st>>>(
                    x, w_bf16, w_aux_bf16, y_aux, logits_scratch, ids, weights, n_tok,
                    res_layer, cache_base, slot_off, blob, plan, capx, done_counter, plan_err);
            }
        } else {
            const unsigned grid = v2 ? 64u : (HAS_AUX ? 33u : 32u);
            if (v2) {
                bf16_router_fused_plan_256x8_w32_kernel<MODE, HAS_AUX, FAST, true><<<grid, 256u, 0, st>>>(
                    x, w_bf16, w_aux_bf16, y_aux, logits_scratch, ids, weights, n_tok,
                    res_layer, cache_base, slot_off, blob, plan, capx, done_counter, plan_err);
            } else {
                bf16_router_fused_plan_256x8_w32_kernel<MODE, HAS_AUX, FAST, false><<<grid, 256u, 0, st>>>(
                    x, w_bf16, w_aux_bf16, y_aux, logits_scratch, ids, weights, n_tok,
                    res_layer, cache_base, slot_off, blob, plan, capx, done_counter, plan_err);
            }
        }
    }
}

template <bool HAS_AUX, bool W64_LOCKSTEP, bool FAST>
void launch_bf16_router_fused_plan_256x8_tok(
    const float* x, const uint16_t* w_bf16, const uint16_t* w_aux_bf16, float* y_aux,
    float* logits_scratch, int32_t* ids, float* weights, int n_tok,
    const int32_t* res_layer, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob, int32_t* plan,
    long long capx, uint32_t* done_counter, cudaStream_t st, uint32_t* plan_err,
    bool wave64, bool v2, bool v3, bool w64_v4, bool w32_64cta, bool w32_v4) {
    const bool use_mode3 = (v3 || w64_v4 || w32_64cta || w32_v4);
    if (n_tok == 1) {
        launch_bf16_router_fused_plan_256x8_mode<0, HAS_AUX, W64_LOCKSTEP, FAST>(
            x, w_bf16, w_aux_bf16, y_aux, logits_scratch, ids, weights, n_tok,
            res_layer, cache_base, slot_off, blob, plan, capx, done_counter, st, plan_err,
            wave64, v2, v3, w64_v4, w32_64cta, w32_v4);
    } else if (n_tok <= 4) {
        launch_bf16_router_fused_plan_256x8_mode<1, HAS_AUX, W64_LOCKSTEP, FAST>(
            x, w_bf16, w_aux_bf16, y_aux, logits_scratch, ids, weights, n_tok,
            res_layer, cache_base, slot_off, blob, plan, capx, done_counter, st, plan_err,
            wave64, v2, v3, w64_v4, w32_64cta, w32_v4);
    } else if (!use_mode3 || n_tok <= 6) {
        launch_bf16_router_fused_plan_256x8_mode<2, HAS_AUX, W64_LOCKSTEP, FAST>(
            x, w_bf16, w_aux_bf16, y_aux, logits_scratch, ids, weights, n_tok,
            res_layer, cache_base, slot_off, blob, plan, capx, done_counter, st, plan_err,
            wave64, v2, v3, w64_v4, w32_64cta, w32_v4);
    } else {
        launch_bf16_router_fused_plan_256x8_mode<3, HAS_AUX, W64_LOCKSTEP, FAST>(
            x, w_bf16, w_aux_bf16, y_aux, logits_scratch, ids, weights, n_tok,
            res_layer, cache_base, slot_off, blob, plan, capx, done_counter, st, plan_err,
            wave64, v2, v3, w64_v4, w32_64cta, w32_v4);
    }
}
}  // namespace
#endif

bool bf16_router_fused_plan_256x8(
    const float* x, const void* w_bf16, const void* w_aux_bf16, float* y_aux,
    float* logits_scratch, int32_t* ids, float* weights, int n_tok,
    const int32_t* res_layer, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob, int32_t* plan,
    long long capx, uint32_t* done_counter, void* stream, uint32_t* plan_err) {
#if !defined(STRATA_Q4_OPT) || !defined(__HIPCC__)
    (void) x; (void) w_bf16; (void) w_aux_bf16; (void) y_aux;
    (void) logits_scratch; (void) ids; (void) weights; (void) n_tok;
    (void) res_layer; (void) cache_base; (void) slot_off; (void) blob;
    (void) plan; (void) capx; (void) done_counter; (void) stream; (void) plan_err;
    return false;
#else
    if (!strata::core::q4_opt_enabled() || !vk_dpp_on()) return false;
    if (n_tok < 1 || n_tok > 8) return false;
    if (x == nullptr || w_bf16 == nullptr || logits_scratch == nullptr || ids == nullptr ||
        weights == nullptr || res_layer == nullptr || cache_base == nullptr || plan == nullptr ||
        done_counter == nullptr || capx < (long long) n_tok * 8)
        return false;
    if ((reinterpret_cast<uintptr_t>(x) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(w_bf16) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(logits_scratch) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(done_counter) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(plan) & 3u) != 0)
        return false;
    const bool has_aux = (w_aux_bf16 != nullptr);
    if (has_aux) {
        if (y_aux == nullptr ||
            (reinterpret_cast<uintptr_t>(w_aux_bf16) & 3u) != 0 ||
            (reinterpret_cast<uintptr_t>(y_aux) & 3u) != 0)
            return false;
    }
    static const bool rap_w64_on = [] {
        const char* v = std::getenv("STRATA_VK_RAP_M8_W64");
        return v == nullptr || *v == '\0' || std::atoi(v) != 0;
    }();
    const bool wave64 = is_wave64_dev();
    const bool fast = router_topk_fast_on();
    const bool v2 = router_fused_v2_on();
    const bool v3_align = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(w_bf16) & 15u) == 0u) &&
                          (!has_aux || (reinterpret_cast<uintptr_t>(w_aux_bf16) & 15u) == 0u);
    const bool v3 = router_fused_v3_on() && v3_align;
    const bool w64_v4 = wave64 && router_w64_v4_on() && v3_align;
    const bool w32_64cta = !wave64 && router_w32_64cta_on() && v3_align;
    const bool w32_v4 = !wave64 && router_w32_v4_on() && v3_align;
    const bool w64_lockstep = wave64 && rap_w64_on;
    const cudaStream_t st = (cudaStream_t) stream;
    const uint16_t* bw = static_cast<const uint16_t*>(w_bf16);
    const uint16_t* baw = static_cast<const uint16_t*>(w_aux_bf16);
    if (vk_selftest_auto_on()) maybe_run_vk_selftest_once(stream);
    if (has_aux) {
        if (w64_lockstep) {
            if (fast) launch_bf16_router_fused_plan_256x8_tok<true, true, true>(x, bw, baw, y_aux, logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, done_counter, st, plan_err, true, v2, v3, w64_v4, false, false);
            else      launch_bf16_router_fused_plan_256x8_tok<true, true, false>(x, bw, baw, y_aux, logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, done_counter, st, plan_err, true, v2, v3, w64_v4, false, false);
        } else {
            if (fast) launch_bf16_router_fused_plan_256x8_tok<true, false, true>(x, bw, baw, y_aux, logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, done_counter, st, plan_err, wave64, v2, v3, w64_v4, w32_64cta, w32_v4);
            else      launch_bf16_router_fused_plan_256x8_tok<true, false, false>(x, bw, baw, y_aux, logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, done_counter, st, plan_err, wave64, v2, v3, w64_v4, w32_64cta, w32_v4);
        }
    } else {
        if (w64_lockstep) {
            if (fast) launch_bf16_router_fused_plan_256x8_tok<false, true, true>(x, bw, nullptr, nullptr, logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, done_counter, st, plan_err, true, v2, v3, w64_v4, false, false);
            else      launch_bf16_router_fused_plan_256x8_tok<false, true, false>(x, bw, nullptr, nullptr, logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, done_counter, st, plan_err, true, v2, v3, w64_v4, false, false);
        } else {
            if (fast) launch_bf16_router_fused_plan_256x8_tok<false, false, true>(x, bw, nullptr, nullptr, logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, done_counter, st, plan_err, wave64, v2, v3, w64_v4, w32_64cta, w32_v4);
            else      launch_bf16_router_fused_plan_256x8_tok<false, false, false>(x, bw, nullptr, nullptr, logits_scratch, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, done_counter, st, plan_err, wave64, v2, v3, w64_v4, w32_64cta, w32_v4);
        }
    }
    check("bf16_router_fused_plan_256x8");
    return true;
#endif
}
void resident_hits_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                        const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                        long long capx, void* stream) {
#if !defined(__HIPCC__)
    const int fast_mode = resident_plan_fast_mode();
    if (fast_mode && n_expert > 0 && n_expert <= 256 && n_entries >= 0 && n_entries <= 1280) {
        resident_plan_indexed_kernel<true><<<1, 256, 0, (cudaStream_t)stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, nullptr, 0, nullptr, fast_mode);
        check("resident_hits_plan_indexed"); return;
    }
#endif
    if (n_entries > kResidentPlanNarrow) {
        if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
            resident_hits_plan_kernel<kResidentPlanMax><<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(
                ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx);
        else {
            std::fprintf(stderr, "resident_hits_plan: %d entries, at most %d\n", n_entries, kResidentPlanMax);
            std::exit(1);
        }
    } else {
        resident_hits_plan_kernel<kResidentPlanNarrow><<<1, kResidentPlanNarrow, 0, (cudaStream_t) stream>>>(
            ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx);
    }
    check("resident_hits_plan");
}
void route_tail_renorm(const int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, int k, int n_expert,
                       int tail_rank, void* stream) {
    const int n_entries = n_tok * k;
    if (tail_rank <= 0 || n_entries <= 0) return;
    if (n_entries > kResidentPlanNarrow) {
        if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
            route_tail_renorm_kernel<kResidentPlanMax><<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(
                ids, weights, res_layer, n_tok, k, n_expert, tail_rank);
        else {
            std::fprintf(stderr, "route_tail_renorm: %d entries, at most %d\n", n_entries, kResidentPlanMax);
            std::exit(1);
        }
    } else {
        route_tail_renorm_kernel<kResidentPlanNarrow><<<1, kResidentPlanNarrow, 0, (cudaStream_t) stream>>>(
            ids, weights, res_layer, n_tok, k, n_expert, tail_rank);
    }
    check("route_tail_renorm");
}
void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream) {
    wait_flag_ge_or_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, skip);
    check("wait_flag_ge_or");
}
void copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value,
                                 void* stream) {
    if (n <= 0) return;
    copy_i32_unless_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(dst, (const volatile int32_t*) src, (int) n, skip, value);
    check("copy_i32_from_mapped_unless");
}
void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value,
                              void* stream) {
    if (n <= 0) return;
    const long long n4 = n / 4;
    const int blocks = (int) ((n4 + 255) / 256 < 64 ? (n4 + 255) / 256 : 64);
    copy_or_zero_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src, n4, skip,
                                                                    value);
    check("copy_or_zero_from_mapped");
}

namespace {
__global__ void wait_copy_i32_kernel(const volatile uint32_t* flag, uint32_t value, int32_t* __restrict__ dst,
                                     const volatile int32_t* src, int n) {
    if (threadIdx.x == 0) {
        while (*flag < value) strata_spin_pause();
        __threadfence_system();
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
}  // namespace
void wait_copy_i32_from_mapped(const uint32_t* flag, uint32_t value, int32_t* dst, const int32_t* src, int64_t n,
                               void* stream) {
    wait_copy_i32_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(flag, value, dst, src, (int) n);
    check("wait_copy_i32_from_mapped");
}

void wait_flag_ge(const uint32_t* flag, uint32_t value, void* stream) {
    wait_flag_ge_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value);
    check("wait_flag_ge");
}

namespace {
__global__ void tap_ready_signal_kernel(volatile uint32_t* flag_dev) {
    __threadfence_system();
    *flag_dev = 1u;
    __threadfence_system();
}
}  // namespace

void tap_ready_signal(uint32_t* flag_dev, void* stream) {
    if (flag_dev == nullptr) return;
    tap_ready_signal_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag_dev);
    check("tap_ready_signal");
}

namespace {
__global__ void df2_tap_publish_wt_f4_kernel(float* __restrict__ dst_mapped_d, const float* __restrict__ src_dev,
                                             int64_t n) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    const int64_t n4 = n / 4;
#if defined(__HIPCC__)
    typedef float f4_t __attribute__((ext_vector_type(4), aligned(16)));
    f4_t* __restrict__ dst4 = reinterpret_cast<f4_t*>(dst_mapped_d);
#endif
    const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src_dev);
    for (int64_t i = tid; i < n4; i += stride) {
        const float4 v = src4[i];
#if defined(__HIPCC__)
        const f4_t vec = {v.x, v.y, v.z, v.w};
        __builtin_nontemporal_store(vec, dst4 + i);
#else
        volatile float* const vp = dst_mapped_d + i * 4;
        vp[0] = v.x;
        vp[1] = v.y;
        vp[2] = v.z;
        vp[3] = v.w;
#endif
    }
    const int64_t rem = n4 * 4;
    for (int64_t i = rem + tid; i < n; i += stride) {
        *reinterpret_cast<volatile float*>(dst_mapped_d + i) = src_dev[i];
    }
    __threadfence_system();
}

__global__ void df2_tap_publish_wt_scalar_kernel(float* __restrict__ dst_mapped_d, const float* __restrict__ src_dev,
                                                 int64_t n) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = tid; i < n; i += stride) {
        *reinterpret_cast<volatile float*>(dst_mapped_d + i) = src_dev[i];
    }
    __threadfence_system();
}
}  // namespace

void df2_tap_publish_wt(float* dst_mapped_d, const float* src_dev, int rows, int hidden_dim, void* stream) {
    if (rows <= 0 || hidden_dim <= 0) return;
    if (dst_mapped_d == nullptr || src_dev == nullptr) {
        std::fprintf(stderr, "df2_tap_publish_wt: invalid arguments\n");
        std::exit(1);
    }
    const int64_t n = (int64_t) rows * (int64_t) hidden_dim;
    cudaStream_t st = (cudaStream_t) stream;
    const bool vec4_ok = (((reinterpret_cast<uintptr_t>(dst_mapped_d) | reinterpret_cast<uintptr_t>(src_dev)) & 15u) == 0u) &&
                         (n >= 4);
    if (vec4_ok) {
        const int64_t n4 = n / 4;
        const int blocks = (int) std::min<int64_t>(256, std::max<int64_t>(1, (n4 + 255) / 256));
        df2_tap_publish_wt_f4_kernel<<<blocks, 256, 0, st>>>(dst_mapped_d, src_dev, n);
    } else {
        const int blocks = (int) std::min<int64_t>(256, std::max<int64_t>(1, (n + 255) / 256));
        df2_tap_publish_wt_scalar_kernel<<<blocks, 256, 0, st>>>(dst_mapped_d, src_dev, n);
    }
    check("df2_tap_publish_wt");
}

namespace {
constexpr unsigned kL2PfChunk = 16384;   // bytes one bulk prefetch covers
// BW-5: one thread per 16 KiB chunk (strided); the hint is asynchronous, so the kernel itself ends in a few microseconds
// while the L2 fills.  Nothing is read into registers and nothing is written.
__global__ void l2_prefetch_kernel(const L2PrefetchSet s, unsigned total_chunks) {
#if !defined(__HIPCC__)
    for (unsigned c = blockIdx.x * blockDim.x + threadIdx.x; c < total_chunks; c += gridDim.x * blockDim.x) {
        int r = 0;
        while (r + 1 < s.n && s.first_chunk[r + 1] <= c) ++r;
        const unsigned long long off = (unsigned long long) (c - s.first_chunk[r]) * kL2PfChunk;
        const unsigned long long len = (s.bytes[r] - off) < kL2PfChunk ? (s.bytes[r] - off) : kL2PfChunk;
        const unsigned long long a = s.ptr[r] + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a), "r"((unsigned) len) : "memory");
#else
        for (unsigned long long o = 0; o < len; o += 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(a + o));
#endif
    }
#else
    (void) s; (void) total_chunks;
#endif
}
}  // namespace

void l2_prefetch_ranges(const L2PrefetchSet& set, void* stream) {
    if (set.n <= 0) return;
    L2PrefetchSet s = set;
    unsigned total = 0;
    for (int i = 0; i < s.n; ++i) {
        s.first_chunk[i] = total;
        total += (unsigned) ((s.bytes[i] + kL2PfChunk - 1) / kL2PfChunk);
    }
    s.first_chunk[s.n] = total;
    if (total == 0) return;
    static const int blocks_env = [] { const char* e = std::getenv("STRATA_L2_PF_BLOCKS"); return e != nullptr ? std::atoi(e) : 8; }();
    const unsigned blocks = (unsigned) std::max(1, std::min(blocks_env, 64));
    l2_prefetch_kernel<<<blocks, 128, 0, (cudaStream_t) stream>>>(s, total);
    check("l2_prefetch_ranges");
}

void wait_flag_ge_stamped(const uint32_t* flag, uint32_t value, unsigned long long* t_in, unsigned long long* t_out,
                          void* stream) {
    wait_flag_ge_stamped_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, t_in, t_out);
    check("wait_flag_ge_stamped");
}

void embedding_gather_dev(const uint8_t* codes, const float* scales, const float* offsets, const int32_t* tokens,
                          int n_tok, int64_t n, int code_bits, int code_bias, int group_elems, uint64_t row_codes,
                          uint64_t row_groups, float* out, void* stream) {
    embedding_gather_dev_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) n_tok), 256, 0,
                                  (cudaStream_t) stream>>>(codes, scales, offsets, tokens, n, code_bits, code_bias,
                                                           group_elems, row_codes, row_groups, out);
    check("embedding_gather_dev");
}

void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    broadcast_streams_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                               (cudaStream_t) stream>>>(x, R, n_embd, hc);
    check("broadcast_streams");
}

void hc_mean_streams(const float* R, float* out, int64_t n_embd, int hc, void* stream) {
    hc_mean_streams_kernel<<<(unsigned) ((n_embd + 255) / 256), 256, 0, (cudaStream_t) stream>>>(R, out, n_embd, hc);
    check("hc_mean_streams");
}

void route_marginal_stats(const int32_t* ids, int n, int k, unsigned long long* acc, void* stream) {
    route_marginal_stats_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(ids, n, k, acc);
    check("route_marginal_stats");
}

void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream) {
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    copy_indexed_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(dst, src, stride, index, n);
    check("copy_indexed");
}

// a GPU timestamp (ns, %globaltimer) into buf[i] - the verify window's stage profiler.  Pdl: launched inside a PDL
// stretch, the stamp lets the next kernel launch at once and takes its time when the one before it has finished.
namespace {
template <bool Pdl>
__global__ void gpu_stamp_kernel(unsigned long long* buf, int i) {
    if constexpr (Pdl) {
        pdl_trigger();
        pdl_wait();
    }
    unsigned long long t;
#if defined(__gfx906__)
    t = wall_clock64() * 40ull;   // gfx906: the wall clock runs at 25 MHz (hipDeviceAttributeWallClockRate) -> ns
#elif defined(__HIPCC__)
    t = wall_clock64() * 10ull;   // gfx10.3 / gfx11 / gfx12: a constant 100 MHz counter, in ns
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
#endif
    buf[i] = t;
}
}  // namespace
namespace {
__global__ void noop_kernel() {}
}  // namespace
void gpu_noop(void* stream) { noop_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(); }
void gpu_stamp(unsigned long long* buf, int i, void* stream) {
    if (pdl_scope()) launch_pdl(gpu_stamp_kernel<true>, dim3(1), dim3(1), 0, (cudaStream_t) stream, buf, i);
    else gpu_stamp_kernel<false><<<1, 1, 0, (cudaStream_t) stream>>>(buf, i);
}

namespace {
__global__ void copy_rows_strided_kernel(float4* __restrict__ dst, const float4* __restrict__ src, long long rows,
                                         int w4, int src_w4) {
    const long long total = rows * w4;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long r = i / w4, c = i - r * w4;
        dst[i] = src[r * src_w4 + c];
    }
}
}  // namespace
void copy_rows_strided(float* dst, const float* src, int64_t rows, int64_t w, int64_t src_w, void* stream) {
    if (rows <= 0 || w <= 0) return;
    if ((w & 3) || (src_w & 3) || src_w < w || ((uintptr_t) dst & 15) || ((uintptr_t) src & 15)) {
        std::fprintf(stderr, "copy_rows_strided: widths must be multiples of 4 floats (src_w >= w), pointers 16-byte "
                             "aligned\n");
        std::exit(1);
    }
    const long long total = (long long) rows * (w / 4);
    const unsigned blocks = (unsigned) ((total + 255) / 256 < 256 ? (total + 255) / 256 : 256);
    copy_rows_strided_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const float4*) src, rows,
                                                                         (int) (w / 4), (int) (src_w / 4));
    check("copy_rows_strided");
}

// ---- programmatic dependent launch (pdl.hpp)
bool& pdl_scope() {
    static thread_local bool on = false;
    return on;
}

bool pdl_supported() {
#if defined(__HIPCC__) || !defined(CUDART_VERSION) || CUDART_VERSION < 12030
    return false;   // HIP; or a CUDA runtime without the capture-dependency query pdl_launch_ok needs
#else
    // per device (a layer split runs on several): 1 = runs, 2 = does not.  sm_90+ (the card's, or STRATA_EMULATE_CC's),
    // and code built for it: on a build with only older code the driver JIT-compiles PTX without griddepcontrol.
    static std::atomic<int> state[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int s = state[dev].load(std::memory_order_relaxed);
    if (s == 0) {
        // STRATA_DF_PDL: 1 / 2 = on for every window graph, 0 = off; unset = on for a compute capability 12.0 card (STRATA_SM120_PERF=0 turns
        // that off), where the verifier asks for it for the all-resident graph only (BW-MEASURE, E21: +0.3..+0.5% decode there, bit-identical;
        // -1.6% .. -4.5% in the doorbell graph of a partly resident cache)
        static const int env_mode = [] { const char* v = std::getenv("STRATA_DF_PDL"); return v == nullptr ? -1 : (std::atoi(v) != 0 ? 1 : 0); }();
        int major = 0, minor = 0;
        cudaFuncAttributes fa{};
        const bool on_attr = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                             cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        const bool env_on = env_mode == 1 || (env_mode < 0 && on_attr && strata::sm12x_default(major, minor, strata::kGb10DfPdl));
        const bool on = env_on && on_attr &&
                        strata::cc_major_of(major) >= 9 &&
                        cudaFuncGetAttributes(&fa, gpu_stamp_kernel<true>) == cudaSuccess && fa.ptxVersion >= 90 &&
                        fa.binaryVersion >= 90;
        cudaGetLastError();
        s = on ? 1 : 2;
        state[dev].store(s, std::memory_order_relaxed);
    }
    return s == 1;
#endif
}

#if !defined(__HIPCC__)
bool pdl_launch_ok(const void* kernel, cudaStream_t stream) {
#if !defined(CUDART_VERSION) || CUDART_VERSION < 12030
    (void) kernel; (void) stream;
    return false;
#else
    // the kernel's own code is sm_90+ (each kernel checked once per device: its PTX, or a JIT from older PTX, decides)
    {
        static std::mutex mu;
        static std::vector<std::pair<std::pair<const void*, int>, bool>> seen;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
        std::lock_guard<std::mutex> lock(mu);
        bool found = false, ok = false;
        for (const auto& e : seen)
            if (e.first.first == kernel && e.first.second == dev) { found = true; ok = e.second; break; }
        if (!found) {
            cudaFuncAttributes fa{};
            ok = cudaFuncGetAttributes(&fa, kernel) == cudaSuccess && fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
            cudaGetLastError();
            seen.push_back({{kernel, dev}, ok});
        }
        if (!ok) return false;
    }
    // every node the next captured node will depend on is a kernel (CUDA allows a programmatic edge only between two
    // kernel nodes): never after a memcpy, memset, host or event node.  A join of branches gives several kernels, a
    // programmatic edge from each; STRATA_DF_PDL=2 allows a single predecessor only.
    static const int mode = [] { const char* v = std::getenv("STRATA_DF_PDL"); return v ? std::atoi(v) : 1; }();
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    const cudaGraphEdgeData* edges = nullptr;
    size_t n = 0;
#if CUDART_VERSION >= 13000
    const cudaError_t e = cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &deps, &edges, &n);
#else
    const cudaError_t e = cudaStreamGetCaptureInfo_v3(stream, &status, nullptr, nullptr, &deps, &edges, &n);
#endif
    if (e != cudaSuccess) { cudaGetLastError(); return false; }
    if (status != cudaStreamCaptureStatusActive || n == 0 || deps == nullptr) return false;
    if (mode == 2 && n != 1) return false;
    for (size_t i = 0; i < n; ++i) {
        if (edges != nullptr && (edges[i].type != cudaGraphDependencyTypeDefault || edges[i].from_port != 0 ||
                                 edges[i].to_port != 0))
            return false;
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(deps[i], &type) != cudaSuccess) { cudaGetLastError(); return false; }
        if (type != cudaGraphNodeTypeKernel) return false;
    }
    return true;
#endif
}
#endif

namespace {
struct VkSelftestDevBuf {
    void* ptr = nullptr;
    VkSelftestDevBuf() = default;
    VkSelftestDevBuf(const VkSelftestDevBuf&) = delete;
    VkSelftestDevBuf& operator=(const VkSelftestDevBuf&) = delete;
    ~VkSelftestDevBuf() {
        if (ptr != nullptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
    }
    bool alloc(size_t n) {
        if (ptr != nullptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
        return cudaMalloc(&ptr, n) == cudaSuccess;
    }
    template <typename T> T* as() { return static_cast<T*>(ptr); }
    template <typename T> const T* cas() const { return static_cast<const T*>(ptr); }
};

struct VkSelftestMappedBuf {
    void* h = nullptr;
    void* d = nullptr;
    VkSelftestMappedBuf() = default;
    VkSelftestMappedBuf(const VkSelftestMappedBuf&) = delete;
    VkSelftestMappedBuf& operator=(const VkSelftestMappedBuf&) = delete;
    ~VkSelftestMappedBuf() {
        if (h != nullptr) {
            cudaFreeHost(h);
            h = nullptr;
            d = nullptr;
        }
    }
    bool alloc(size_t n) {
        if (cudaHostAlloc(&h, n, cudaHostAllocMapped) != cudaSuccess) return false;
        if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) return false;
        return true;
    }
};
}  // namespace

bool verify_kernels_selftest(bool quiet) {
    using DevBuf = VkSelftestDevBuf;
    using MappedBuf = VkSelftestMappedBuf;

    auto next_f32 = [](uint32_t& st, float scale) -> float {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        const float u = static_cast<float>(st & 0xffffu) * (1.0f / 32768.0f) - 1.0f;
        return u * scale;
    };
    auto next_bf16 = [&](uint32_t& st, float scale) -> uint16_t {
        const float f = next_f32(st, scale);
        uint32_t bits = 0u;
        std::memcpy(&bits, &f, 4);
        uint16_t b = static_cast<uint16_t>(bits >> 16);
        if ((b & 0x7fffu) == 0u) b = 0x3c00u;
        return b;
    };
    auto log_fail = [&](const char* tag) -> bool {
        if (!quiet) std::fprintf(stderr, "verify_kernels_selftest FAIL: %s\n", tag);
        return false;
    };

    cudaStream_t st = nullptr;
    if (cudaStreamCreate(&st) != cudaSuccess) return log_fail("cudaStreamCreate");
    struct StreamGuard {
        cudaStream_t s = nullptr;
        ~StreamGuard() { if (s != nullptr) cudaStreamDestroy(s); }
    } sguard{st};

    const bool w64 = is_wave64_dev();
    uint32_t rng = 0x2468ace1u;

    // 1. GDN Step V3 + banked state + gdn_commit_layers out-of-place parity (0-ULP).
    {
        constexpr int h_k = 4;
        constexpr int h_v = 16;
        constexpr int C = S * (2 * h_k + h_v);
        constexpr int T = 4;
        constexpr int t_out = 1;
        constexpr int n_layers = 2;
        constexpr size_t state_elems = (size_t) S * h_v * S;
        constexpr size_t conv_elems = (size_t) C * 3;
        constexpr size_t layer_elems = state_elems + conv_elems;

        std::vector<float> h_st_init(n_layers * layer_elems);
        for (float& v : h_st_init) v = next_f32(rng, 0.5f);
        std::vector<float> h_qkv(n_layers * (size_t) T * C);
        for (float& v : h_qkv) v = next_f32(rng, 0.75f);
        std::vector<float> h_h(n_layers * (size_t) T * C);
        for (float& v : h_h) v = next_f32(rng, 0.75f);
        std::vector<float> h_gate(n_layers * (size_t) T * h_v);
        for (float& v : h_gate) v = -0.05f - fabsf(next_f32(rng, 0.9f));
        std::vector<float> h_beta(n_layers * (size_t) T * h_v);
        for (float& v : h_beta) v = 0.05f + 0.9f * fabsf(next_f32(rng, 1.0f));
        std::vector<float> h_z((size_t) T * h_v * S);
        for (float& v : h_z) v = next_f32(rng, 1.0f);
        std::vector<float> h_gamma(S);
        for (float& v : h_gamma) v = 0.5f + 0.5f * next_f32(rng, 1.0f);

        DevBuf d_st_ref, d_st_b0, d_st_b1, d_h, d_qkv, d_gate, d_beta, d_z, d_gamma;
        DevBuf d_y_ref, d_y_new, d_done, d_nkeep, d_nkeep0, d_bank_01, d_bank_10;
        if (!d_st_ref.alloc(h_st_init.size() * sizeof(float)) ||
            !d_st_b0.alloc(h_st_init.size() * sizeof(float)) ||
            !d_st_b1.alloc(h_st_init.size() * sizeof(float)) ||
            !d_h.alloc(h_h.size() * sizeof(float)) ||
            !d_qkv.alloc(h_qkv.size() * sizeof(float)) ||
            !d_gate.alloc(h_gate.size() * sizeof(float)) ||
            !d_beta.alloc(h_beta.size() * sizeof(float)) ||
            !d_z.alloc(h_z.size() * sizeof(float)) ||
            !d_gamma.alloc(h_gamma.size() * sizeof(float)) ||
            !d_y_ref.alloc(h_z.size() * sizeof(float)) ||
            !d_y_new.alloc(h_z.size() * sizeof(float)) ||
            !d_done.alloc(h_v * sizeof(int)) ||
            !d_nkeep.alloc(sizeof(int32_t)) ||
            !d_nkeep0.alloc(sizeof(int32_t)) ||
            !d_bank_01.alloc(2 * sizeof(int32_t)) ||
            !d_bank_10.alloc(2 * sizeof(int32_t))) {
            return log_fail("gdn alloc");
        }
        const int32_t nk_val = 2;
        const int32_t nk0_val = 0;
        const int32_t nk_full = T;
        const int32_t b01[2] = {0, 1};
        const int32_t b10[2] = {1, 0};
        if (cudaMemcpy(d_h.as<float>(), h_h.data(), h_h.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_qkv.as<float>(), h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_gate.as<float>(), h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_beta.as<float>(), h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_z.as<float>(), h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_gamma.as<float>(), h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_nkeep.as<int32_t>(), &nk_val, sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_nkeep0.as<int32_t>(), &nk0_val, sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_bank_01.as<int32_t>(), b01, sizeof(b01), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_bank_10.as<int32_t>(), b10, sizeof(b10), cudaMemcpyHostToDevice) != cudaSuccess) {
            return log_fail("gdn H2D");
        }

        auto reset_states = [&]() -> bool {
            return cudaStreamSynchronize(st) == cudaSuccess &&
                   cudaMemcpy(d_st_ref.as<float>(), h_st_init.data(), h_st_init.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_st_b0.as<float>(), h_st_init.data(), h_st_init.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_st_b1.as<float>(), h_st_init.data(), h_st_init.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        };

        std::vector<float> out_ref(h_z.size()), out_new(h_z.size()), st_ref_h(h_st_init.size()), st_b0_h(h_st_init.size()), st_b1_h(h_st_init.size());
        const dim3 grid16((unsigned) h_v, S / GS_COLS16);
        const dim3 grid8((unsigned) h_v, S / GS_COLS8);

        // Case A: OUT=true, FUSE_NORM=false, state updated in bank1 via bank_sel={1,0}
        if (!reset_states()) return log_fail("gdn reset A");
        DevBuf d_nkeep_full;
        if (!d_nkeep_full.alloc(sizeof(int32_t))) return log_fail("gdn nkeep_full alloc");
        if (cudaMemcpy(d_nkeep_full.as<int32_t>(), &nk_full, sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemsetAsync(d_y_ref.as<float>(), 0, h_z.size() * sizeof(float), st) != cudaSuccess ||
            cudaMemsetAsync(d_y_new.as<float>(), 0, h_z.size() * sizeof(float), st) != cudaSuccess) {
            return log_fail("gdn memset A");
        }
        if (w64) {
            gdn_step_split16_w64_kernel<true, false, false, false><<<grid16, GS_COLS16 * RG, 0, st>>>(
                d_st_ref.as<float>(), d_h.cas<float>(), C, d_gate.cas<float>(), d_beta.cas<float>(), d_y_ref.as<float>(),
                h_k, h_v, T, d_nkeep_full.cas<int32_t>(), t_out);
            gdn_step_split16_w64_v3_kernel<true, false, false><<<grid16, GS_COLS16 * RG, 0, st>>>(
                d_st_b0.as<float>(), d_h.cas<float>(), C, d_gate.cas<float>(), d_beta.cas<float>(), d_y_new.as<float>(),
                h_k, h_v, T, d_nkeep_full.cas<int32_t>(), t_out, nullptr, nullptr, 0.0f, nullptr, nullptr,
                d_st_b1.as<void>(), d_bank_10.cas<int32_t>());
        } else {
            gdn_step_split8_w32_kernel<true, false, false, false><<<grid8, GS_COLS8 * RG, 0, st>>>(
                d_st_ref.as<float>(), d_h.cas<float>(), C, d_gate.cas<float>(), d_beta.cas<float>(), d_y_ref.as<float>(),
                h_k, h_v, T, d_nkeep_full.cas<int32_t>(), t_out);
            gdn_step_split16_w32_v3_kernel<true, false, false><<<grid16, GS_COLS16 * RG, 0, st>>>(
                d_st_b0.as<float>(), d_h.cas<float>(), C, d_gate.cas<float>(), d_beta.cas<float>(), d_y_new.as<float>(),
                h_k, h_v, T, d_nkeep_full.cas<int32_t>(), t_out, nullptr, nullptr, 0.0f, nullptr, nullptr,
                d_st_b1.as<void>(), d_bank_10.cas<int32_t>());
        }
        if (cudaGetLastError() != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess ||
            cudaMemcpy(out_ref.data(), d_y_ref.cas<float>(), out_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(out_new.data(), d_y_new.cas<float>(), out_new.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(st_ref_h.data(), d_st_ref.cas<float>(), state_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(st_b0_h.data(), d_st_b0.cas<float>(), state_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(st_b1_h.data(), d_st_b1.cas<float>(), state_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return log_fail("gdn sync A");
        }
        if (std::memcmp(out_ref.data(), out_new.data(), out_ref.size() * sizeof(float)) != 0) return log_fail("gdn v3 y A");
        if (std::memcmp(st_ref_h.data(), st_b1_h.data(), state_elems * sizeof(float)) != 0) return log_fail("gdn v3 state_b1 A");
        if (std::memcmp(h_st_init.data(), st_b0_h.data(), state_elems * sizeof(float)) != 0) return log_fail("gdn v3 b0 untouched A");

        // Case B: OUT=true, FUSE_NORM=true, Q=false
        if (!reset_states()) return log_fail("gdn reset B");
        if (cudaMemsetAsync(d_y_ref.as<float>(), 0, h_z.size() * sizeof(float), st) != cudaSuccess ||
            cudaMemsetAsync(d_y_new.as<float>(), 0, h_z.size() * sizeof(float), st) != cudaSuccess ||
            cudaMemsetAsync(d_done.as<int>(), 0, h_v * sizeof(int), st) != cudaSuccess) {
            return log_fail("gdn memset B");
        }
        if (w64) {
            gdn_step_split16_w64_kernel<true, true, false, false><<<grid16, GS_COLS16 * RG, 0, st>>>(
                d_st_ref.as<float>(), d_h.cas<float>(), C, d_gate.cas<float>(), d_beta.cas<float>(), d_y_ref.as<float>(),
                h_k, h_v, T, nullptr, t_out, d_z.cas<float>(), d_gamma.cas<float>(), 1e-6f, nullptr, d_done.as<int>());
            gdn_step_split16_w64_v3_kernel<true, true, false><<<grid16, GS_COLS16 * RG, 0, st>>>(
                d_st_b0.as<float>(), d_h.cas<float>(), C, d_gate.cas<float>(), d_beta.cas<float>(), d_y_new.as<float>(),
                h_k, h_v, T, nullptr, t_out, d_z.cas<float>(), d_gamma.cas<float>(), 1e-6f, nullptr, d_done.as<int>());
        } else {
            gdn_step_split8_w32_kernel<true, true, false, false><<<grid8, GS_COLS8 * RG, 0, st>>>(
                d_st_ref.as<float>(), d_h.cas<float>(), C, d_gate.cas<float>(), d_beta.cas<float>(), d_y_ref.as<float>(),
                h_k, h_v, T, nullptr, t_out, d_z.cas<float>(), d_gamma.cas<float>(), 1e-6f, nullptr, d_done.as<int>());
            gdn_step_split16_w32_v3_kernel<true, true, false><<<grid16, GS_COLS16 * RG, 0, st>>>(
                d_st_b0.as<float>(), d_h.cas<float>(), C, d_gate.cas<float>(), d_beta.cas<float>(), d_y_new.as<float>(),
                h_k, h_v, T, nullptr, t_out, d_z.cas<float>(), d_gamma.cas<float>(), 1e-6f, nullptr, d_done.as<int>());
        }
        if (cudaGetLastError() != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess ||
            cudaMemcpy(out_ref.data(), d_y_ref.cas<float>(), out_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(out_new.data(), d_y_new.cas<float>(), out_new.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return log_fail("gdn sync B");
        }
        if (std::memcmp(out_ref.data(), out_new.data(), out_ref.size() * sizeof(float)) != 0) return log_fail("gdn v3 fuse_norm B");

        // Case C: gdn_commit_layers out-of-place bank {0 -> 1} with row0=1, and n_keep=0 bank copy {1 -> 0}.
        if (!reset_states()) return log_fail("gdn reset C");
        const int64_t row0 = 1;
        const int64_t st_stride = (int64_t) layer_elems;
        const int64_t conv_off = (int64_t) state_elems;
        const int64_t h_stride = (int64_t) T * C;
        const int64_t gb_stride = (int64_t) T * h_v;
        gdn_commit_layers(d_st_ref.as<float>(), st_stride, conv_off, d_qkv.cas<float>() + row0 * C, h_stride,
                          d_h.cas<float>() + row0 * C, h_stride, d_gate.cas<float>() + row0 * h_v,
                          d_beta.cas<float>() + row0 * h_v, gb_stride, C, h_k, h_v, T, n_layers, d_nkeep.cas<int32_t>(), st);
        gdn_commit_layers(d_st_b0.as<float>(), st_stride, conv_off, d_qkv.cas<float>(), h_stride,
                          d_h.cas<float>(), h_stride, d_gate.cas<float>(), d_beta.cas<float>(), gb_stride,
                          C, h_k, h_v, T, n_layers, d_nkeep.cas<int32_t>(), st, d_st_b1.as<void>(),
                          d_bank_01.cas<int32_t>(), (int) row0);
        if (cudaGetLastError() != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess ||
            cudaMemcpy(st_ref_h.data(), d_st_ref.cas<float>(), h_st_init.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(st_b0_h.data(), d_st_b0.cas<float>(), h_st_init.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(st_b1_h.data(), d_st_b1.cas<float>(), h_st_init.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return log_fail("gdn sync C");
        }
        if (std::memcmp(st_ref_h.data(), st_b1_h.data(), h_st_init.size() * sizeof(float)) != 0) return log_fail("gdn commit_layers out-of-place");
        if (std::memcmp(h_st_init.data(), st_b0_h.data(), h_st_init.size() * sizeof(float)) != 0) return log_fail("gdn commit_layers src preserved");

        gdn_commit_layers(d_st_b0.as<float>(), st_stride, conv_off, d_qkv.cas<float>(), h_stride,
                          d_h.cas<float>(), h_stride, d_gate.cas<float>(), d_beta.cas<float>(), gb_stride,
                          C, h_k, h_v, T, n_layers, d_nkeep0.cas<int32_t>(), st, d_st_b1.as<void>(),
                          d_bank_10.cas<int32_t>(), 0);
        if (cudaGetLastError() != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess ||
            cudaMemcpy(st_b0_h.data(), d_st_b0.cas<float>(), h_st_init.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return log_fail("gdn sync C0");
        }
        if (std::memcmp(st_b1_h.data(), st_b0_h.data(), h_st_init.size() * sizeof(float)) != 0) return log_fail("gdn commit_layers nkeep=0 copy");

        // Case D: gdn_conv_l2_multi + gdn_conv_commit bank overloads ({1,0} and {0,1}).
        if (!reset_states()) return log_fail("gdn reset D");
        std::vector<float> h_cw1(C * 4);
        for (float& v : h_cw1) v = next_f32(rng, 0.5f);
        DevBuf d_cw1;
        if (!d_cw1.alloc(h_cw1.size() * sizeof(float)) ||
            cudaMemcpy(d_cw1.as<float>(), h_cw1.data(), h_cw1.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemsetAsync(d_y_ref.as<float>(), 0, C * sizeof(float), st) != cudaSuccess ||
            cudaMemsetAsync(d_y_new.as<float>(), 0, C * sizeof(float), st) != cudaSuccess) {
            return log_fail("gdn conv D init");
        }
        gdn_conv_l2_multi(d_st_ref.cas<float>() + conv_off, d_qkv.cas<float>(), d_cw1.cas<float>(), d_y_ref.as<float>(),
                          C, 2 * h_k, 1e-6f, 1, st, 0, true);
        gdn_conv_l2_multi(d_st_b0.cas<float>() + conv_off, d_qkv.cas<float>(), d_cw1.cas<float>(), d_y_new.as<float>(),
                          C, 2 * h_k, 1e-6f, 1, st, 0, true, d_st_b1.as<float>() + conv_off, d_bank_10.cas<int32_t>());
        if (cudaGetLastError() != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess ||
            cudaMemcpy(out_ref.data(), d_y_ref.cas<float>(), C * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(out_new.data(), d_y_new.cas<float>(), C * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(st_ref_h.data(), d_st_ref.cas<float>(), layer_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(st_b0_h.data(), d_st_b0.cas<float>(), layer_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(st_b1_h.data(), d_st_b1.cas<float>(), layer_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return log_fail("gdn sync D");
        }
        if (std::memcmp(out_ref.data(), out_new.data(), C * sizeof(float)) != 0 ||
            std::memcmp(st_ref_h.data() + conv_off, st_b1_h.data() + conv_off, conv_elems * sizeof(float)) != 0 ||
            std::memcmp(h_st_init.data() + conv_off, st_b0_h.data() + conv_off, conv_elems * sizeof(float)) != 0) {
            return log_fail("gdn_conv_l2_multi banked");
        }
        if (!reset_states()) return log_fail("gdn reset D2");
        gdn_conv_commit(d_st_ref.as<float>() + conv_off, d_qkv.cas<float>(), C, d_nkeep.cas<int32_t>(), st);
        gdn_conv_commit(d_st_b0.as<float>() + conv_off, d_qkv.cas<float>(), C, d_nkeep.cas<int32_t>(), st,
                        d_st_b1.as<float>() + conv_off, d_bank_01.cas<int32_t>());
        if (cudaGetLastError() != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess ||
            cudaMemcpy(st_ref_h.data(), d_st_ref.cas<float>(), layer_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(st_b0_h.data(), d_st_b0.cas<float>(), layer_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(st_b1_h.data(), d_st_b1.cas<float>(), layer_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return log_fail("gdn sync D2");
        }
        if (std::memcmp(st_ref_h.data() + conv_off, st_b1_h.data() + conv_off, conv_elems * sizeof(float)) != 0 ||
            std::memcmp(h_st_init.data() + conv_off, st_b0_h.data() + conv_off, conv_elems * sizeof(float)) != 0) {
            return log_fail("gdn_conv_commit banked");
        }

        // Case E: gdn_out_norm_kernel<true, 1> vs <true, RG> 0-ULP parity (y + GdnQ81 xq).
        {
            constexpr size_t n_q81 = (size_t) (T - t_out) * h_v * (S / 32);
            std::vector<float> h_oc(h_z.size());
            for (float& v : h_oc) v = next_f32(rng, 1.5f);
            DevBuf d_xq_ref, d_xq_new;
            if (!d_xq_ref.alloc(n_q81 * sizeof(GdnQ81)) || !d_xq_new.alloc(n_q81 * sizeof(GdnQ81))) {
                return log_fail("gdn out_norm alloc");
            }
            if (cudaMemcpy(d_y_ref.as<float>(), h_oc.data(), h_oc.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_y_new.as<float>(), h_oc.data(), h_oc.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemsetAsync(d_xq_ref.as<GdnQ81>(), 0, n_q81 * sizeof(GdnQ81), st) != cudaSuccess ||
                cudaMemsetAsync(d_xq_new.as<GdnQ81>(), 0, n_q81 * sizeof(GdnQ81), st) != cudaSuccess) {
                return log_fail("gdn out_norm H2D");
            }
            const dim3 ng_norm((unsigned) h_v, (unsigned) (T - t_out));
            gdn_out_norm_kernel<true, RG><<<ng_norm, dim3(S, RG), 0, st>>>(
                d_z.cas<float>(), d_gamma.cas<float>(), 1e-6f, d_y_ref.as<float>(), h_v, T, nullptr, t_out, d_xq_ref.as<GdnQ81>());
            gdn_out_norm_kernel<true, 1><<<ng_norm, dim3(S, 1), 0, st>>>(
                d_z.cas<float>(), d_gamma.cas<float>(), 1e-6f, d_y_new.as<float>(), h_v, T, nullptr, t_out, d_xq_new.as<GdnQ81>());
            std::vector<uint8_t> xq_ref_h(n_q81 * sizeof(GdnQ81)), xq_new_h(n_q81 * sizeof(GdnQ81));
            if (cudaGetLastError() != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess ||
                cudaMemcpy(out_ref.data(), d_y_ref.cas<float>(), out_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(out_new.data(), d_y_new.cas<float>(), out_new.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(xq_ref_h.data(), d_xq_ref.cas<uint8_t>(), xq_ref_h.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(xq_new_h.data(), d_xq_new.cas<uint8_t>(), xq_new_h.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
                return log_fail("gdn out_norm sync");
            }
            if (std::memcmp(out_ref.data(), out_new.data(), out_ref.size() * sizeof(float)) != 0) return log_fail("gdn_out_norm_128 y");
            if (std::memcmp(xq_ref_h.data(), xq_new_h.data(), xq_ref_h.size()) != 0) return log_fail("gdn_out_norm_128 xq");
        }
    }

#if defined(__HIPCC__)
    // 2. GDN conv_ab / ab parity: 64-blk (gfx906) and 1D slc (gfx1030).
    {
        constexpr int n_embd = 2048;
        constexpr int h_k = 16;
        constexpr int h_v = 32;
        constexpr int C = S * (2 * h_k + h_v);
        constexpr int T = 4;
        std::vector<float> h_hist(C * 3), h_qkv(T * C), h_cw(C * 4), h_x(T * n_embd), h_dt(h_v), h_sa(h_v);
        std::vector<uint16_t> h_wa((size_t) h_v * n_embd), h_wb((size_t) h_v * n_embd);
        for (float& v : h_hist) v = next_f32(rng, 0.5f);
        for (float& v : h_qkv) v = next_f32(rng, 0.5f);
        for (float& v : h_cw) v = next_f32(rng, 0.5f);
        for (float& v : h_x) v = next_f32(rng, 0.5f);
        for (float& v : h_dt) v = next_f32(rng, 0.5f);
        for (float& v : h_sa) v = -0.1f - fabsf(next_f32(rng, 0.5f));
        for (uint16_t& w : h_wa) w = next_bf16(rng, 0.25f);
        for (uint16_t& w : h_wb) w = next_bf16(rng, 0.25f);

        DevBuf d_hist_ref, d_hist_new, d_qkv, d_cw, d_h_ref, d_h_new, d_x, d_wa, d_wb, d_dt, d_sa;
        DevBuf d_g_ref, d_g_new, d_b_ref, d_b_new;
        if (!d_hist_ref.alloc(h_hist.size() * sizeof(float)) || !d_hist_new.alloc(h_hist.size() * sizeof(float)) ||
            !d_qkv.alloc(h_qkv.size() * sizeof(float)) || !d_cw.alloc(h_cw.size() * sizeof(float)) ||
            !d_h_ref.alloc(h_qkv.size() * sizeof(float)) || !d_h_new.alloc(h_qkv.size() * sizeof(float)) ||
            !d_x.alloc(h_x.size() * sizeof(float)) || !d_wa.alloc(h_wa.size() * sizeof(uint16_t)) ||
            !d_wb.alloc(h_wb.size() * sizeof(uint16_t)) || !d_dt.alloc(h_dt.size() * sizeof(float)) ||
            !d_sa.alloc(h_sa.size() * sizeof(float)) ||
            !d_g_ref.alloc((size_t) T * h_v * sizeof(float)) || !d_g_new.alloc((size_t) T * h_v * sizeof(float)) ||
            !d_b_ref.alloc((size_t) T * h_v * sizeof(float)) || !d_b_new.alloc((size_t) T * h_v * sizeof(float))) {
            return log_fail("conv_ab alloc");
        }
        if (cudaMemcpy(d_hist_ref.as<float>(), h_hist.data(), h_hist.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_hist_new.as<float>(), h_hist.data(), h_hist.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_qkv.as<float>(), h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_cw.as<float>(), h_cw.data(), h_cw.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_x.as<float>(), h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_wa.as<uint16_t>(), h_wa.data(), h_wa.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_wb.as<uint16_t>(), h_wb.data(), h_wb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_dt.as<float>(), h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_sa.as<float>(), h_sa.data(), h_sa.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemsetAsync(d_h_ref.as<float>(), 0, h_qkv.size() * sizeof(float), st) != cudaSuccess ||
            cudaMemsetAsync(d_h_new.as<float>(), 0, h_qkv.size() * sizeof(float), st) != cudaSuccess) {
            return log_fail("conv_ab H2D");
        }
        const int conv_blocks = C / S;
        const dim3 grid_ref((unsigned) (conv_blocks + (2 * h_v + 1) / 2), (unsigned) T);
        gdn_conv_ab_kernel<T, true, false, false><<<grid_ref, S, 0, st>>>(
            conv_blocks, d_hist_ref.as<float>(), d_qkv.cas<float>(), d_cw.cas<float>(), d_h_ref.as<float>(),
            C, 2 * h_k, 1e-6f, 0, false, d_x.cas<float>(), d_wa.cas<uint16_t>(), d_wb.cas<uint16_t>(),
            d_dt.cas<float>(), d_sa.cas<float>(), d_g_ref.as<float>(), d_b_ref.as<float>(), n_embd, h_v, T, 1);
        if (w64) {
            const unsigned grid_64 = (unsigned) (2 * h_v + conv_blocks * T);
            gdn_conv_ab_64blk_w64_kernel<<<grid_64, S, 0, st>>>(
                conv_blocks, d_hist_new.as<float>(), d_qkv.cas<float>(), d_cw.cas<float>(), d_h_new.as<float>(),
                C, 2 * h_k, 1e-6f, 0, false, d_x.cas<float>(), d_wa.cas<uint16_t>(), d_wb.cas<uint16_t>(),
                d_dt.cas<float>(), d_sa.cas<float>(), d_g_new.as<float>(), d_b_new.as<float>(), n_embd, h_v, T);
        } else {
            const unsigned grid_1d = (unsigned) ((2 * h_v + 1) / 2 + conv_blocks * T);
            gdn_conv_ab_1d_kernel<T, true, false><<<grid_1d, S, 0, st>>>(
                conv_blocks, d_hist_new.as<float>(), d_qkv.cas<float>(), d_cw.cas<float>(), d_h_new.as<float>(),
                C, 2 * h_k, 1e-6f, 0, false, d_x.cas<float>(), d_wa.cas<uint16_t>(), d_wb.cas<uint16_t>(),
                d_dt.cas<float>(), d_sa.cas<float>(), d_g_new.as<float>(), d_b_new.as<float>(), n_embd, h_v, T, 1);
        }
        std::vector<float> h_ref_out(h_qkv.size()), h_new_out(h_qkv.size()), g_ref_out(T * h_v), g_new_out(T * h_v), b_ref_out(T * h_v), b_new_out(T * h_v);
        if (cudaGetLastError() != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess ||
            cudaMemcpy(h_ref_out.data(), d_h_ref.cas<float>(), h_ref_out.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_new_out.data(), d_h_new.cas<float>(), h_new_out.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(g_ref_out.data(), d_g_ref.cas<float>(), g_ref_out.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(g_new_out.data(), d_g_new.cas<float>(), g_new_out.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(b_ref_out.data(), d_b_ref.cas<float>(), b_ref_out.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(b_new_out.data(), d_b_new.cas<float>(), b_new_out.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return log_fail("conv_ab sync");
        }
        if (std::memcmp(h_ref_out.data(), h_new_out.data(), h_ref_out.size() * sizeof(float)) != 0 ||
            std::memcmp(g_ref_out.data(), g_new_out.data(), g_ref_out.size() * sizeof(float)) != 0 ||
            std::memcmp(b_ref_out.data(), b_new_out.data(), b_ref_out.size() * sizeof(float)) != 0) {
            return log_fail(w64 ? "gdn_conv_ab_64blk" : "gdn_conv_ab_1d");
        }
        if (w64) {
            if (cudaMemsetAsync(d_g_new.as<float>(), 0, g_new_out.size() * sizeof(float), st) != cudaSuccess ||
                cudaMemsetAsync(d_b_new.as<float>(), 0, b_new_out.size() * sizeof(float), st) != cudaSuccess) {
                return log_fail("ab_64blk memset");
            }
            gdn_ab_64blk_w64_kernel<<<(unsigned) (2 * h_v), 64u, 0, st>>>(
                d_x.cas<float>(), d_wa.cas<uint16_t>(), d_wb.cas<uint16_t>(), d_dt.cas<float>(), d_sa.cas<float>(),
                d_g_new.as<float>(), d_b_new.as<float>(), n_embd, h_v, T);
            if (cudaGetLastError() != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess ||
                cudaMemcpy(g_new_out.data(), d_g_new.cas<float>(), g_new_out.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(b_new_out.data(), d_b_new.cas<float>(), b_new_out.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                return log_fail("ab_64blk sync");
            }
            if (std::memcmp(g_ref_out.data(), g_new_out.data(), g_ref_out.size() * sizeof(float)) != 0 ||
                std::memcmp(b_ref_out.data(), b_new_out.data(), b_ref_out.size() * sizeof(float)) != 0) {
                return log_fail("gdn_ab_64blk");
            }
        }
    }
#endif

#if defined(STRATA_Q4_OPT) && defined(__HIPCC__)
    // 3. Router parity: W64_V4 (grid=52) vs W64_V3 on gfx906; W32_64CTA vs W32_V3 on gfx1030.
    {
        constexpr int K = 2048;
        constexpr int max_tok = 8;
        constexpr long long capx = 64;
        constexpr int plan_words = 1024;
        std::vector<float> h_x(max_tok * K);
        for (float& v : h_x) v = next_f32(rng, 0.5f);
        std::vector<uint16_t> h_w(256 * (size_t) K), h_wa(K);
        for (uint16_t& w : h_w) w = next_bf16(rng, 0.25f);
        for (uint16_t& w : h_wa) w = next_bf16(rng, 0.25f);
        std::vector<int32_t> h_res(256);
        for (int i = 0; i < 256; ++i) h_res[i] = i;

        DevBuf d_x, d_w, d_wa, d_res, d_cache, d_done;
        DevBuf d_y_ref, d_y_new, d_l_ref, d_l_new, d_i_ref, d_i_new, d_wt_ref, d_wt_new, d_p_ref, d_p_new;
        if (!d_x.alloc(h_x.size() * sizeof(float)) || !d_w.alloc(h_w.size() * sizeof(uint16_t)) ||
            !d_wa.alloc(h_wa.size() * sizeof(uint16_t)) || !d_res.alloc(256 * sizeof(int32_t)) ||
            !d_cache.alloc(64) || !d_done.alloc(sizeof(uint32_t)) ||
            !d_y_ref.alloc(max_tok * sizeof(float)) || !d_y_new.alloc(max_tok * sizeof(float)) ||
            !d_l_ref.alloc(max_tok * 256 * sizeof(float)) || !d_l_new.alloc(max_tok * 256 * sizeof(float)) ||
            !d_i_ref.alloc(max_tok * 8 * sizeof(int32_t)) || !d_i_new.alloc(max_tok * 8 * sizeof(int32_t)) ||
            !d_wt_ref.alloc(max_tok * 8 * sizeof(float)) || !d_wt_new.alloc(max_tok * 8 * sizeof(float)) ||
            !d_p_ref.alloc(plan_words * sizeof(int32_t)) || !d_p_new.alloc(plan_words * sizeof(int32_t))) {
            return log_fail("router alloc");
        }
        if (cudaMemcpy(d_x.as<float>(), h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_w.as<uint16_t>(), h_w.data(), h_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_wa.as<uint16_t>(), h_wa.data(), h_wa.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_res.as<int32_t>(), h_res.data(), h_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            return log_fail("router H2D");
        }

        const int test_toks[4] = {1, 4, 6, 8};
        for (int mi = 0; mi < 4; ++mi) {
            const int nt = test_toks[mi];
            if (cudaMemsetAsync(d_done.as<uint32_t>(), 0, sizeof(uint32_t), st) != cudaSuccess ||
                cudaMemsetAsync(d_y_ref.as<float>(), 0, max_tok * sizeof(float), st) != cudaSuccess ||
                cudaMemsetAsync(d_y_new.as<float>(), 0, max_tok * sizeof(float), st) != cudaSuccess ||
                cudaMemsetAsync(d_l_ref.as<float>(), 0, max_tok * 256 * sizeof(float), st) != cudaSuccess ||
                cudaMemsetAsync(d_l_new.as<float>(), 0, max_tok * 256 * sizeof(float), st) != cudaSuccess ||
                cudaMemsetAsync(d_i_ref.as<int32_t>(), 0, max_tok * 8 * sizeof(int32_t), st) != cudaSuccess ||
                cudaMemsetAsync(d_i_new.as<int32_t>(), 0, max_tok * 8 * sizeof(int32_t), st) != cudaSuccess ||
                cudaMemsetAsync(d_wt_ref.as<float>(), 0, max_tok * 8 * sizeof(float), st) != cudaSuccess ||
                cudaMemsetAsync(d_wt_new.as<float>(), 0, max_tok * 8 * sizeof(float), st) != cudaSuccess ||
                cudaMemsetAsync(d_p_ref.as<int32_t>(), 0, plan_words * sizeof(int32_t), st) != cudaSuccess ||
                cudaMemsetAsync(d_p_new.as<int32_t>(), 0, plan_words * sizeof(int32_t), st) != cudaSuccess) {
                return log_fail("router memset");
            }
            if (w64) {
                if (mi == 0) {
                    bf16_router_fused_plan_256x8_w64_v3_kernel<0, true, true, false><<<60u, 320u, 0, st>>>(
                        d_x.cas<float>(), d_w.cas<uint16_t>(), d_wa.cas<uint16_t>(), d_y_ref.as<float>(),
                        d_l_ref.as<float>(), d_i_ref.as<int32_t>(), d_wt_ref.as<float>(), nt, d_res.cas<int32_t>(),
                        d_cache.cas<uint8_t>(), nullptr, 4096, d_p_ref.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                    bf16_router_fused_plan_256x8_w64_v4_kernel<0, true, true, false><<<52u, 320u, 0, st>>>(
                        d_x.cas<float>(), d_w.cas<uint16_t>(), d_wa.cas<uint16_t>(), d_y_new.as<float>(),
                        d_l_new.as<float>(), d_i_new.as<int32_t>(), d_wt_new.as<float>(), nt, d_res.cas<int32_t>(),
                        d_cache.cas<uint8_t>(), nullptr, 4096, d_p_new.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                } else if (mi == 1) {
                    bf16_router_fused_plan_256x8_w64_v3_kernel<1, true, true, false><<<60u, 320u, 0, st>>>(
                        d_x.cas<float>(), d_w.cas<uint16_t>(), d_wa.cas<uint16_t>(), d_y_ref.as<float>(),
                        d_l_ref.as<float>(), d_i_ref.as<int32_t>(), d_wt_ref.as<float>(), nt, d_res.cas<int32_t>(),
                        d_cache.cas<uint8_t>(), nullptr, 4096, d_p_ref.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                    bf16_router_fused_plan_256x8_w64_v4_kernel<1, true, true, false><<<52u, 320u, 0, st>>>(
                        d_x.cas<float>(), d_w.cas<uint16_t>(), d_wa.cas<uint16_t>(), d_y_new.as<float>(),
                        d_l_new.as<float>(), d_i_new.as<int32_t>(), d_wt_new.as<float>(), nt, d_res.cas<int32_t>(),
                        d_cache.cas<uint8_t>(), nullptr, 4096, d_p_new.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                } else if (mi == 2) {
                    bf16_router_fused_plan_256x8_w64_v3_kernel<2, true, true, false><<<60u, 320u, 0, st>>>(
                        d_x.cas<float>(), d_w.cas<uint16_t>(), d_wa.cas<uint16_t>(), d_y_ref.as<float>(),
                        d_l_ref.as<float>(), d_i_ref.as<int32_t>(), d_wt_ref.as<float>(), nt, d_res.cas<int32_t>(),
                        d_cache.cas<uint8_t>(), nullptr, 4096, d_p_ref.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                    bf16_router_fused_plan_256x8_w64_v4_kernel<2, true, true, false><<<52u, 320u, 0, st>>>(
                        d_x.cas<float>(), d_w.cas<uint16_t>(), d_wa.cas<uint16_t>(), d_y_new.as<float>(),
                        d_l_new.as<float>(), d_i_new.as<int32_t>(), d_wt_new.as<float>(), nt, d_res.cas<int32_t>(),
                        d_cache.cas<uint8_t>(), nullptr, 4096, d_p_new.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                } else {
                    bf16_router_fused_plan_256x8_w64_v3_kernel<3, true, true, false><<<60u, 320u, 0, st>>>(
                        d_x.cas<float>(), d_w.cas<uint16_t>(), d_wa.cas<uint16_t>(), d_y_ref.as<float>(),
                        d_l_ref.as<float>(), d_i_ref.as<int32_t>(), d_wt_ref.as<float>(), nt, d_res.cas<int32_t>(),
                        d_cache.cas<uint8_t>(), nullptr, 4096, d_p_ref.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                    bf16_router_fused_plan_256x8_w64_v4_kernel<3, true, true, false><<<52u, 320u, 0, st>>>(
                        d_x.cas<float>(), d_w.cas<uint16_t>(), d_wa.cas<uint16_t>(), d_y_new.as<float>(),
                        d_l_new.as<float>(), d_i_new.as<int32_t>(), d_wt_new.as<float>(), nt, d_res.cas<int32_t>(),
                        d_cache.cas<uint8_t>(), nullptr, 4096, d_p_new.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                }
            } else {
                if (mi == 0) {
                    bf16_router_fused_plan_256x8_w32_v3_kernel<0, true, true><<<33u, 256u, 0, st>>>(
                        d_x.cas<float>(), d_w.cas<uint16_t>(), d_wa.cas<uint16_t>(), d_y_ref.as<float>(),
                        d_l_ref.as<float>(), d_i_ref.as<int32_t>(), d_wt_ref.as<float>(), nt, d_res.cas<int32_t>(),
                        d_cache.cas<uint8_t>(), nullptr, 4096, d_p_ref.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                    bf16_router_fused_plan_256x8_w32_64cta_kernel<0, true, true><<<64u, 128u, 0, st>>>(
                        d_x.cas<float>(), d_w.cas<uint16_t>(), d_wa.cas<uint16_t>(), d_y_new.as<float>(),
                        d_l_new.as<float>(), d_i_new.as<int32_t>(), d_wt_new.as<float>(), nt, d_res.cas<int32_t>(),
                        d_cache.cas<uint8_t>(), nullptr, 4096, d_p_new.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                } else if (mi == 1) {
                    bf16_router_fused_plan_256x8_w32_v3_kernel<1, true, true><<<33u, 256u, 0, st>>>(
                        d_x.cas<float>(), d_w.cas<uint16_t>(), d_wa.cas<uint16_t>(), d_y_ref.as<float>(),
                        d_l_ref.as<float>(), d_i_ref.as<int32_t>(), d_wt_ref.as<float>(), nt, d_res.cas<int32_t>(),
                        d_cache.cas<uint8_t>(), nullptr, 4096, d_p_ref.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                    bf16_router_fused_plan_256x8_w32_64cta_kernel<1, true, true><<<64u, 128u, 0, st>>>(
                        d_x.cas<float>(), d_w.cas<uint16_t>(), d_wa.cas<uint16_t>(), d_y_new.as<float>(),
                        d_l_new.as<float>(), d_i_new.as<int32_t>(), d_wt_new.as<float>(), nt, d_res.cas<int32_t>(),
                        d_cache.cas<uint8_t>(), nullptr, 4096, d_p_new.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                } else if (mi == 2) {
                    bf16_router_fused_plan_256x8_w32_v3_kernel<2, true, true><<<33u, 256u, 0, st>>>(
                        d_x.cas<float>(), d_w.cas<uint16_t>(), d_wa.cas<uint16_t>(), d_y_ref.as<float>(),
                        d_l_ref.as<float>(), d_i_ref.as<int32_t>(), d_wt_ref.as<float>(), nt, d_res.cas<int32_t>(),
                        d_cache.cas<uint8_t>(), nullptr, 4096, d_p_ref.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                    bf16_router_fused_plan_256x8_w32_64cta_kernel<2, true, true><<<64u, 128u, 0, st>>>(
                        d_x.cas<float>(), d_w.cas<uint16_t>(), d_wa.cas<uint16_t>(), d_y_new.as<float>(),
                        d_l_new.as<float>(), d_i_new.as<int32_t>(), d_wt_new.as<float>(), nt, d_res.cas<int32_t>(),
                        d_cache.cas<uint8_t>(), nullptr, 4096, d_p_new.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                } else {
                    bf16_router_fused_plan_256x8_w32_v3_kernel<3, true, true><<<33u, 256u, 0, st>>>(
                        d_x.cas<float>(), d_w.cas<uint16_t>(), d_wa.cas<uint16_t>(), d_y_ref.as<float>(),
                        d_l_ref.as<float>(), d_i_ref.as<int32_t>(), d_wt_ref.as<float>(), nt, d_res.cas<int32_t>(),
                        d_cache.cas<uint8_t>(), nullptr, 4096, d_p_ref.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                    bf16_router_fused_plan_256x8_w32_64cta_kernel<3, true, true><<<64u, 128u, 0, st>>>(
                        d_x.cas<float>(), d_w.cas<uint16_t>(), d_wa.cas<uint16_t>(), d_y_new.as<float>(),
                        d_l_new.as<float>(), d_i_new.as<int32_t>(), d_wt_new.as<float>(), nt, d_res.cas<int32_t>(),
                        d_cache.cas<uint8_t>(), nullptr, 4096, d_p_new.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                }
            }
            std::vector<float> y_ref(nt), y_new(nt), l_ref(nt * 256), l_new(nt * 256), wt_ref(nt * 8), wt_new(nt * 8);
            std::vector<int32_t> i_ref(nt * 8), i_new(nt * 8), p_ref(plan_words), p_new(plan_words);
            if (cudaGetLastError() != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess ||
                cudaMemcpy(y_ref.data(), d_y_ref.cas<float>(), nt * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(y_new.data(), d_y_new.cas<float>(), nt * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(l_ref.data(), d_l_ref.cas<float>(), nt * 256 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(l_new.data(), d_l_new.cas<float>(), nt * 256 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(i_ref.data(), d_i_ref.cas<int32_t>(), nt * 8 * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(i_new.data(), d_i_new.cas<int32_t>(), nt * 8 * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(wt_ref.data(), d_wt_ref.cas<float>(), nt * 8 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(wt_new.data(), d_wt_new.cas<float>(), nt * 8 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(p_ref.data(), d_p_ref.cas<int32_t>(), plan_words * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(p_new.data(), d_p_new.cas<int32_t>(), plan_words * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                return log_fail("router sync");
            }
            if (std::memcmp(y_ref.data(), y_new.data(), y_ref.size() * sizeof(float)) != 0 ||
                std::memcmp(l_ref.data(), l_new.data(), l_ref.size() * sizeof(float)) != 0 ||
                std::memcmp(i_ref.data(), i_new.data(), i_ref.size() * sizeof(int32_t)) != 0 ||
                std::memcmp(wt_ref.data(), wt_new.data(), wt_ref.size() * sizeof(float)) != 0 ||
                std::memcmp(p_ref.data(), p_new.data(), p_ref.size() * sizeof(int32_t)) != 0) {
                return log_fail(w64 ? "router_w64_v4" : "router_w32_64cta");
            }
            if (!w64) {
                auto verify_w32_v4 = [&](bool check_aux) -> bool {
                    if (cudaMemsetAsync(d_done.as<uint32_t>(), 0, sizeof(uint32_t), st) != cudaSuccess ||
                        cudaMemsetAsync(d_y_new.as<float>(), 0, max_tok * sizeof(float), st) != cudaSuccess ||
                        cudaMemsetAsync(d_l_new.as<float>(), 0, max_tok * 256 * sizeof(float), st) != cudaSuccess ||
                        cudaMemsetAsync(d_i_new.as<int32_t>(), 0, max_tok * 8 * sizeof(int32_t), st) != cudaSuccess ||
                        cudaMemsetAsync(d_wt_new.as<float>(), 0, max_tok * 8 * sizeof(float), st) != cudaSuccess ||
                        cudaMemsetAsync(d_p_new.as<int32_t>(), 0, plan_words * sizeof(int32_t), st) != cudaSuccess) {
                        return log_fail("router_w32_v4 memset");
                    }
                    const unsigned grid_v4 = check_aux ? 65u : 64u;
                    if (check_aux) {
                        if (mi == 0) bf16_router_fused_plan_256x8_w32_v4_kernel<0, true, true><<<grid_v4, 256u, 0, st>>>(d_x.cas<float>(), d_w.cas<uint16_t>(), d_wa.cas<uint16_t>(), d_y_new.as<float>(), d_l_new.as<float>(), d_i_new.as<int32_t>(), d_wt_new.as<float>(), nt, d_res.cas<int32_t>(), d_cache.cas<uint8_t>(), nullptr, 4096, d_p_new.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                        else if (mi == 1) bf16_router_fused_plan_256x8_w32_v4_kernel<1, true, true><<<grid_v4, 256u, 0, st>>>(d_x.cas<float>(), d_w.cas<uint16_t>(), d_wa.cas<uint16_t>(), d_y_new.as<float>(), d_l_new.as<float>(), d_i_new.as<int32_t>(), d_wt_new.as<float>(), nt, d_res.cas<int32_t>(), d_cache.cas<uint8_t>(), nullptr, 4096, d_p_new.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                        else if (mi == 2) bf16_router_fused_plan_256x8_w32_v4_kernel<2, true, true><<<grid_v4, 256u, 0, st>>>(d_x.cas<float>(), d_w.cas<uint16_t>(), d_wa.cas<uint16_t>(), d_y_new.as<float>(), d_l_new.as<float>(), d_i_new.as<int32_t>(), d_wt_new.as<float>(), nt, d_res.cas<int32_t>(), d_cache.cas<uint8_t>(), nullptr, 4096, d_p_new.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                        else bf16_router_fused_plan_256x8_w32_v4_kernel<3, true, true><<<grid_v4, 256u, 0, st>>>(d_x.cas<float>(), d_w.cas<uint16_t>(), d_wa.cas<uint16_t>(), d_y_new.as<float>(), d_l_new.as<float>(), d_i_new.as<int32_t>(), d_wt_new.as<float>(), nt, d_res.cas<int32_t>(), d_cache.cas<uint8_t>(), nullptr, 4096, d_p_new.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                    } else {
                        bf16_router_fused_plan_256x8_w32_v4_kernel<0, false, true><<<grid_v4, 256u, 0, st>>>(
                            d_x.cas<float>(), d_w.cas<uint16_t>(), nullptr, nullptr,
                            d_l_new.as<float>(), d_i_new.as<int32_t>(), d_wt_new.as<float>(), nt, d_res.cas<int32_t>(),
                            d_cache.cas<uint8_t>(), nullptr, 4096, d_p_new.as<int32_t>(), capx, d_done.as<uint32_t>(), nullptr);
                    }
                    if (cudaGetLastError() != cudaSuccess ||
                        cudaStreamSynchronize(st) != cudaSuccess ||
                        (check_aux && cudaMemcpy(y_new.data(), d_y_new.cas<float>(), nt * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) ||
                        cudaMemcpy(l_new.data(), d_l_new.cas<float>(), nt * 256 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                        cudaMemcpy(i_new.data(), d_i_new.cas<int32_t>(), nt * 8 * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
                        cudaMemcpy(wt_new.data(), d_wt_new.cas<float>(), nt * 8 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                        cudaMemcpy(p_new.data(), d_p_new.cas<int32_t>(), plan_words * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        return log_fail("router_w32_v4 sync");
                    }
                    if ((check_aux && std::memcmp(y_ref.data(), y_new.data(), y_ref.size() * sizeof(float)) != 0) ||
                        std::memcmp(l_ref.data(), l_new.data(), l_ref.size() * sizeof(float)) != 0 ||
                        std::memcmp(i_ref.data(), i_new.data(), i_ref.size() * sizeof(int32_t)) != 0 ||
                        std::memcmp(wt_ref.data(), wt_new.data(), wt_ref.size() * sizeof(float)) != 0 ||
                        std::memcmp(p_ref.data(), p_new.data(), p_ref.size() * sizeof(int32_t)) != 0) {
                        return log_fail(check_aux ? "router_w32_v4" : "router_w32_v4_noaux");
                    }
                    return true;
                };
                if (!verify_w32_v4(true)) return false;
                if (mi == 0 && !verify_w32_v4(false)) return false;
            }
        }
    }
#endif

    // 4. df2_tap_publish_wt aligned + unaligned/tail parity.
    {
        constexpr int n_elem = 4 * 2048 + 3;
        std::vector<float> src_h(n_elem);
        for (float& v : src_h) v = next_f32(rng, 2.0f);
        DevBuf d_src;
        MappedBuf m_dst;
        if (!d_src.alloc((size_t) n_elem * sizeof(float)) || !m_dst.alloc((size_t) n_elem * sizeof(float))) {
            return log_fail("tap alloc");
        }
        std::memset(m_dst.h, 0, (size_t) n_elem * sizeof(float));
        if (cudaMemcpy(d_src.as<float>(), src_h.data(), (size_t) n_elem * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            return log_fail("tap H2D");
        }
        df2_tap_publish_wt(static_cast<float*>(m_dst.d), d_src.cas<float>(), 4, 2048, st);
        df2_tap_publish_wt(static_cast<float*>(m_dst.d) + 4 * 2048, d_src.cas<float>() + 4 * 2048, 1, 3, st);
        if (cudaStreamSynchronize(st) != cudaSuccess) return log_fail("tap sync");
        if (std::memcmp(src_h.data(), m_dst.h, (size_t) n_elem * sizeof(float)) != 0) return log_fail("df2_tap_publish_wt");
    }

    if (!quiet) {
        std::fprintf(stderr, "verify_kernels_selftest PASS (%s, 0-ULP bit-exact)\n", w64 ? "wave64" : "wave32");
    }
    return true;
}

}  // namespace strata::kernels
