// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/cuda/rdna_gr.cu - RDNA3/RDNA3.5 (gfx1100..gfx1151) Wave32 DPP hyper-connection read:
// split-K down + partial-folding up (opt-in via STRATA_GR_RDNA=1 or STRATA_HIP_FAST_DEC=1 on gfx11).
// Ported from MIT Strata-rdna3 with CU-count-safe persistent fusion gating and WDDM-safe wall_clock64() spin guards
// (rdna3_wddm_guard.hpp), operating directly on 0.2.18 FusedGrArgs (BF16 and s_down/s_up per-32 FP32-scale int8).
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/rdna3_wddm_guard.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "s26_tsum.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {

bool rdna_gr_enabled();
void rdna_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                        unsigned long long* sb = nullptr, int si = 0);
void rdna_gr_init();
void rdna_gr_mark_bad(int dev);

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {

constexpr int N = (int) (strata::core::kCompiledGeometry.n_embd >= 512 ? strata::core::kCompiledGeometry.n_embd : 2560);
constexpr int HC = (int) (strata::core::kCompiledGeometry.hc > 0 ? strata::core::kCompiledGeometry.hc : 4);
constexpr int D = N * HC;
constexpr int LR = (int) (strata::core::kCompiledGeometry.hc_lr >= 32 ? strata::core::kCompiledGeometry.hc_lr : 320);
constexpr int PR = LR + HC;
constexpr int LU = LR / 32;
constexpr int H = N / 2;
constexpr int TH = 256, WV = TH / 32;
constexpr int HQ = H / 8 / 32;
constexpr int UC = 16;
constexpr int UB = N / UC;
constexpr int UC_Q32 = 32;
constexpr int UB_Q32 = N / UC_Q32;
constexpr int TH_Q32 = HC * UC_Q32 * 4;
constexpr bool kRdnaGrShapeOk = strata::core::kCompiledGeometry.hc == 4 &&
                                (strata::core::kCompiledGeometry.n_embd % 512) == 0 &&
                                strata::core::kCompiledGeometry.hc_lr >= 32 &&
                                (strata::core::kCompiledGeometry.hc_lr % 32) == 0 &&
                                (LR / (2 * WV) + 1) * 2 * HC >= UB;
static_assert(HQ >= 1 && 32 * HQ * 8 == H, "the down read needs whole 32x8 blocks per half stream");
static_assert(H % 4 == 0, "the down read loads float4");
static_assert(LR % 32 == 0, "up reads LR / 8 uint4 per lane pair");
static_assert(LR % (2 * WV) == 0, "the a8 inject row is rg = LR / (RW * WV)");
static_assert(N % UC == 0, "up covers N in UC columns");
static_assert(8 * UC <= TH, "T * UC lanes fit a block, the threads read one token each up to 8");
static_assert(N % UC_Q32 == 0, "up_q32 covers N in UC_Q32 columns");
static_assert(HC * UC_Q32 * 4 == TH_Q32, "up_q32 uses 4 lanes per row");
static_assert(8 * UC_Q32 <= TH_Q32, "T * UC_Q32 lanes fit a Q32 block");

unsigned* g_gr_bar[64] = {};
int g_gr_can_fuse[64] = {};   // 0 unknown, 1 no, 2 yes
int g_gr_off[64] = {};        // set by the verifier's check (fused_gr_check): the read disagreed, the default one runs

struct RdnaGrTok {
    const float* R = nullptr;
    float* R_out = nullptr;
    const float* bo_prev = nullptr;
    const float* inj_prev = nullptr;
    float* lo = nullptr;
    float* rs = nullptr;
    float* inject_out = nullptr;
    float* mixed = nullptr;
    uint8_t* q8_mixed = nullptr;
    float eps = 1e-6f;
    bool apply = false;
};

template <int T>
struct RdnaGr {
    RdnaGrTok tok[T];
    const float* w_norm = nullptr;
    const uint16_t* w_down = nullptr;
    const uint16_t* w_up = nullptr;
    const uint16_t* w_inject = nullptr;
    const float* s_down = nullptr;
    const float* s_up = nullptr;
    unsigned* q8_cnt = nullptr;
    float* part = nullptr;
    float* ss = nullptr;
    unsigned* bar = nullptr;
};

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint4 ntload(const uint4* p) {
    const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
}
__device__ __forceinline__ uint2 ntload2(const uint2* p) {
    const u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(p));
    return make_uint2(v.x, v.y);
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }

#define STRATA_GR_DPP(v, ctrl) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), ctrl, 0xf, 0xf, false))

template <int O>
__device__ __forceinline__ float gr_dpp_xor(float v) {
#if defined(__gfx906__)
    if constexpr (O == 1) return STRATA_GR_DPP(v, 0xB1);
    else if constexpr (O == 2) return STRATA_GR_DPP(v, 0x4E);
    else if constexpr (O == 4) return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101f));
    else if constexpr (O == 8) return STRATA_GR_DPP(v, 0x128);
    else if constexpr (O == 16) return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401f));
    else if constexpr (O == 32) return __shfl_xor(v, 32, 64);
    else return __shfl_xor_sync(0xffffffffu, v, O);
#elif defined(__GFX10__) || (defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx906__) && !defined(__GFX9__))
    if constexpr (O == 16)
        return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    else
        return STRATA_GR_DPP(v, 0x160 | O);
#else
    return __shfl_xor_sync(0xffffffffu, v, O);
#endif
}

// 16 -> 8 -> 4 -> 2 -> 1 XOR-tree warp reductions (bit-exact with native_quantize_q8_1_kernel / q8_tail).
__device__ __forceinline__ float wsum_xor(float v) {
#if defined(__gfx906__)
    v += gr_dpp_xor<16>(v);
    v += gr_dpp_xor<8>(v);
    v += gr_dpp_xor<4>(v);
    v += gr_dpp_xor<2>(v);
    v += gr_dpp_xor<1>(v);
#elif defined(__GFX10__) || (defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx906__) && !defined(__GFX9__))
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    v += STRATA_GR_DPP(v, 0x168);
    v += STRATA_GR_DPP(v, 0x164);
    v += STRATA_GR_DPP(v, 0x162);
    v += STRATA_GR_DPP(v, 0x161);
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
#endif
    return v;
}

__device__ __forceinline__ float wsum(float v) { return wsum_xor(v); }

__device__ __forceinline__ float wmax_xor(float v) {
#if defined(__gfx906__)
    v = fmaxf(v, gr_dpp_xor<16>(v));
    v = fmaxf(v, gr_dpp_xor<8>(v));
    v = fmaxf(v, gr_dpp_xor<4>(v));
    v = fmaxf(v, gr_dpp_xor<2>(v));
    v = fmaxf(v, gr_dpp_xor<1>(v));
#elif defined(__GFX10__) || (defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx906__) && !defined(__GFX9__))
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false)));
    v = fmaxf(v, STRATA_GR_DPP(v, 0x168));
    v = fmaxf(v, STRATA_GR_DPP(v, 0x164));
    v = fmaxf(v, STRATA_GR_DPP(v, 0x162));
    v = fmaxf(v, STRATA_GR_DPP(v, 0x161));
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
#endif
    return v;
}

__device__ __forceinline__ float max8(float v) {
#if defined(__gfx906__)
    v = fmaxf(v, STRATA_GR_DPP(v, 0xB1));
    v = fmaxf(v, STRATA_GR_DPP(v, 0x4E));
    v = fmaxf(v, STRATA_GR_DPP(v, 0x141));
#elif defined(__GFX10__) || (defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx906__) && !defined(__GFX9__))
    v = fmaxf(v, STRATA_GR_DPP(v, 0x161));
    v = fmaxf(v, STRATA_GR_DPP(v, 0x162));
    v = fmaxf(v, STRATA_GR_DPP(v, 0x164));
#else
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
#endif
    return v;
}

__device__ __forceinline__ void quant4(float4 x, uint32_t* q, float* d, bool first) {
    const float amax = max8(fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
    const float dd = amax / 127.0f;
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int a = __float2int_rn(x.x * id), b = __float2int_rn(x.y * id);
    const int c = __float2int_rn(x.z * id), e = __float2int_rn(x.w * id);
    *q = (uint32_t) (a & 0xff) | ((uint32_t) (b & 0xff) << 8) | ((uint32_t) (c & 0xff) << 16) | ((uint32_t) (e & 0xff) << 24);
    if (first) *d = dd;
}

__device__ __forceinline__ int dot8i(uint2 w, uint2 a) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, (int) w.y, true, (int) a.y,
                                   __builtin_amdgcn_sudot4(true, (int) w.x, true, (int) a.x, 0, false), false);
#else
    return __builtin_amdgcn_sdot4((int) w.y, (int) a.y, __builtin_amdgcn_sdot4((int) w.x, (int) a.x, 0, false), false);
#endif
}

__device__ __forceinline__ float dot8(const uint4 w, const float4 x0, const float4 x1, float acc) {
    acc = fmaf(__uint_as_float(w.x << 16), x0.x, acc); acc = fmaf(__uint_as_float(w.x & 0xffff0000u), x0.y, acc);
    acc = fmaf(__uint_as_float(w.y << 16), x0.z, acc); acc = fmaf(__uint_as_float(w.y & 0xffff0000u), x0.w, acc);
    acc = fmaf(__uint_as_float(w.z << 16), x1.x, acc); acc = fmaf(__uint_as_float(w.z & 0xffff0000u), x1.y, acc);
    acc = fmaf(__uint_as_float(w.w << 16), x1.z, acc); acc = fmaf(__uint_as_float(w.w & 0xffff0000u), x1.w, acc);
    return acc;
}

__device__ __forceinline__ float dot8_nohoist(uint4 w, const float4 x0, const float4 x1, float acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(w.x), "+v"(w.y), "+v"(w.z), "+v"(w.w));
#endif
    return dot8(w, x0, x1, acc);
}

__device__ __forceinline__ float dot8q(const uint2 w, float d, const float4 x0, const float4 x1, float acc) {
    float s = 0.0f;
    s = fmaf((float) (int8_t) (w.x), x0.x, s);       s = fmaf((float) (int8_t) (w.x >> 8), x0.y, s);
    s = fmaf((float) (int8_t) (w.x >> 16), x0.z, s); s = fmaf((float) (int8_t) (w.x >> 24), x0.w, s);
    s = fmaf((float) (int8_t) (w.y), x1.x, s);       s = fmaf((float) (int8_t) (w.y >> 8), x1.y, s);
    s = fmaf((float) (int8_t) (w.y >> 16), x1.z, s); s = fmaf((float) (int8_t) (w.y >> 24), x1.w, s);
    return fmaf(d, s, acc);
}

// Legacy preloaded-weight down kernel (reverted from streaming STRATA_RDNA_GR_DOWN_OPT).
template <int T, int RW>
__global__ void __launch_bounds__(TH) rdna_gr_down(RdnaGr<T> m) {
    __shared__ __align__(16) float xs[T][H];
    __shared__ float sq[WV][T];
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = blockIdx.x, slice = blockIdx.y, c = slice >> 1, h = slice & 1;
    uint4 wv4[RW][HQ];
    bool act[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = (rg * WV + wv) * RW + r;
        act[r] = row < LR || (row < PR && m.w_inject != nullptr);
        const uint16_t* wbase = row < LR ? m.w_down + (size_t) row * D
                                         : (act[r] ? m.w_inject + (size_t) (row - LR) * D : nullptr);
        if (act[r]) {
            const uint4* w4 = reinterpret_cast<const uint4*>(wbase + c * N + h * H);
#pragma unroll
            for (int q = 0; q < HQ; ++q) wv4[r][q] = ntload(w4 + lane + 32 * q);
        }
    }
    const int e0 = c * N + h * H;
#pragma unroll 4
    for (int it = t; it < T * (H / 4); it += TH) {
        const int k = it / (H / 4), i = (it - k * (H / 4)) * 4;
        const RdnaGrTok& a = m.tok[k];
        float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
        if (a.apply) {
            const float gw = 2.0f * sigm(a.inj_prev[c] / (float) HC);
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(m.w_norm + e0 + i);
        *reinterpret_cast<float4*>(&xs[k][i]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
    if (rg == 0) {
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const RdnaGrTok& a = m.tok[k];
            const float gw = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
            float s = 0.0f;
            for (int i = t * 4; i < H; i += TH * 4) {
                float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
                if (a.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, s))));
            }
            const float v = wsum(s);
            if (lane == 0) sq[wv][k] = v;
        }
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WV; ++w) s += sq[w][t];
        m.ss[t * 2 * HC + slice] = s;
    }
#pragma unroll 1
    for (int k0 = 0; k0 < T; k0 += 2) {
        const bool two = k0 + 1 < T;
        float acc0[RW], acc1[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            const int j = (lane + 32 * q) * 8;
            const float4 a0 = *reinterpret_cast<const float4*>(&xs[k0][j]);
            const float4 a1 = *reinterpret_cast<const float4*>(&xs[k0][j + 4]);
            float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f), b1 = b0;
            if (two) {
                b0 = *reinterpret_cast<const float4*>(&xs[k0 + 1][j]);
                b1 = *reinterpret_cast<const float4*>(&xs[k0 + 1][j + 4]);
            }
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                acc0[r] = dot8(wv4[r][q], a0, a1, acc0[r]);
                acc1[r] = dot8(wv4[r][q], b0, b1, acc1[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = (rg * WV + wv) * RW + r;
            const float v0 = wsum(acc0[r]), v1 = wsum(acc1[r]);
            if (act[r] && lane == 0) m.part[((size_t) k0 * 2 * HC + slice) * PR + row] = v0;
            if (act[r] && lane == 1 && two) m.part[((size_t) (k0 + 1) * 2 * HC + slice) * PR + row] = v1;
        }
    }
}

// One <=4-token tile of rdna_gr_down_opt: stages xs[NT][H] (NT <= 4) in LDS and reads weights once across NT tokens,
// preserving the exact floating-point operation order of rdna_gr_down.
template <int T, int TS, int RW, int K0>
__device__ __forceinline__ void down_opt_tile(const RdnaGr<T>& m, float (&xs)[TS][H], float (&sq)[WV][TS],
                                              int t, int lane, int wv, int rg, int slice, int c, int h, int e0,
                                              const uint4* (&w4)[RW], const int (&rows)[RW], const bool (&act)[RW],
                                              bool any_act) {
    constexpr int NT = (K0 + 4 <= T) ? 4 : (T - K0);
    constexpr int NI = (H + TH * 4 - 1) / (TH * 4);
    uint4 w_cur[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        w_cur[r] = act[r] ? ntload(w4[r]) : make_uint4(0u, 0u, 0u, 0u);
    }
    float4 gn[NI];
#pragma unroll
    for (int ii = 0; ii < NI; ++ii) {
        const int i = (t + ii * TH) * 4;
        gn[ii] = (i < H) ? *reinterpret_cast<const float4*>(m.w_norm + e0 + i) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int tk = 0; tk < NT; ++tk) {
        const RdnaGrTok& a = m.tok[K0 + tk];
        const float gw = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
        float s = 0.0f;
#pragma unroll
        for (int ii = 0; ii < NI; ++ii) {
            const int i = (t + ii * TH) * 4;
            if (i < H) {
                float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
                if (a.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                    r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                if (rg == 0) s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, s))));
                *reinterpret_cast<float4*>(&xs[tk][i]) =
                    make_float4(r.x * gn[ii].x, r.y * gn[ii].y, r.z * gn[ii].z, r.w * gn[ii].w);
            }
        }
        if (rg == 0) {
            const float v = wsum(s);
            if (lane == 0) sq[wv][tk] = v;
        }
    }
    __syncthreads();
    if (rg == 0 && t < NT) {
        float s = 0.0f;
        for (int w = 0; w < WV; ++w) s += sq[w][t];
        m.ss[(K0 + t) * 2 * HC + slice] = s;
    }
    if (!any_act) return;

    float acc[NT][RW];
#pragma unroll
    for (int tk = 0; tk < NT; ++tk)
#pragma unroll
        for (int r = 0; r < RW; ++r) acc[tk][r] = 0.0f;

#pragma unroll 1
    for (int q = 0; q < HQ; ++q) {
        uint4 w_next[RW];
        if (q + 1 < HQ) {
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                w_next[r] = act[r] ? ntload(w4[r] + 32 * (q + 1)) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const int j = (lane + 32 * q) * 8;
#pragma unroll
        for (int tk = 0; tk < NT; ++tk) {
            const float4 a0 = *reinterpret_cast<const float4*>(&xs[tk][j]);
            const float4 a1 = *reinterpret_cast<const float4*>(&xs[tk][j + 4]);
#pragma unroll
            for (int r = 0; r < RW; ++r) acc[tk][r] = dot8(w_cur[r], a0, a1, acc[tk][r]);
        }
        if (q + 1 < HQ) {
#pragma unroll
            for (int r = 0; r < RW; ++r) w_cur[r] = w_next[r];
        }
    }
    constexpr int P = s26ts::pow2_ceil(NT);
    const int tk_out = s26ts::tsum_token<P>(lane);
    const bool owner = lane == s26ts::tsum_lane<P>(tk_out) && tk_out < NT;
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        if (!act[r]) continue;
        const int row = rows[r];
        float acc_p[P];
#pragma unroll
        for (int tk = 0; tk < P; ++tk) acc_p[tk] = (tk < NT) ? acc[tk][r] : 0.0f;
        const float v = s26ts::tsum<P>(acc_p, lane);
        if (owner) m.part[((size_t) (K0 + tk_out) * 2 * HC + slice) * PR + row] = v;
    }
}

// 4-token tiled down kernel: caps xs[TS][H] at TS <= 4 (~16 KB LDS for H <= 1024; <= 32 KB up to H=2048) and
// streams weights once per 4-token tile with q+1 prefetch, hitting 3 waves/EU on gfx906.
template <int T, int RW>
__global__ void
#if defined(__gfx906__)
__attribute__((amdgpu_waves_per_eu(3)))
#endif
__launch_bounds__(TH) rdna_gr_down_opt(RdnaGr<T> m) {
    static_assert(T >= 1 && T <= 16, "rdna_gr_down_opt supports T=1..16 in 4-token tiles");
    constexpr int TS = T < 4 ? T : 4;
    __shared__ __align__(16) float xs[TS][H];
    __shared__ float sq[WV][TS];
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = blockIdx.x, slice = blockIdx.y, c = slice >> 1, h = slice & 1;
    const int e0 = c * N + h * H;

    const uint4* w4[RW];
    int rows[RW];
    bool act[RW];
    bool any_act = false;
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = (rg * WV + wv) * RW + r;
        rows[r] = row;
        act[r] = row < LR || (row < PR && m.w_inject != nullptr);
        any_act = any_act || act[r];
        const uint16_t* wbase = row < LR ? m.w_down + (size_t) row * D
                                         : (act[r] ? m.w_inject + (size_t) (row - LR) * D : nullptr);
        w4[r] = act[r] ? reinterpret_cast<const uint4*>(wbase + e0) + lane : nullptr;
    }

    down_opt_tile<T, TS, RW, 0>(m, xs, sq, t, lane, wv, rg, slice, c, h, e0, w4, rows, act, any_act);
    if constexpr (T > 4) {
        __syncthreads();
        down_opt_tile<T, TS, RW, 4>(m, xs, sq, t, lane, wv, rg, slice, c, h, e0, w4, rows, act, any_act);
    }
    if constexpr (T > 8) {
        __syncthreads();
        down_opt_tile<T, TS, RW, 8>(m, xs, sq, t, lane, wv, rg, slice, c, h, e0, w4, rows, act, any_act);
    }
    if constexpr (T > 12) {
        __syncthreads();
        down_opt_tile<T, TS, RW, 12>(m, xs, sq, t, lane, wv, rg, slice, c, h, e0, w4, rows, act, any_act);
    }
}

template <int T>
__device__ __forceinline__ void inject_slice(const RdnaGr<T>& m, int slice) {
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5, c = slice >> 1, h = slice & 1, e0 = c * N + h * H;
    for (int it = wv; it < (PR - LR) * T; it += WV) {
        const int row = it / T, k = it - row * T;
        const RdnaGrTok& a = m.tok[k];
        const uint4* w4 = reinterpret_cast<const uint4*>(m.w_inject + (size_t) row * D + e0) + lane;
        const float gw = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
        uint4 wcur = ntload(w4), wnext;
        float acc = 0.0f;
#pragma unroll 1
        for (int q = 0; q < HQ; ++q) {
            if (q + 1 < HQ) wnext = ntload(w4 + 32 * (q + 1));
            const int i = (lane + 32 * q) * 8;
            float4 v[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i + 4 * u);
                if (a.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i + 4 * u);
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                const float4 g = *reinterpret_cast<const float4*>(m.w_norm + e0 + i + 4 * u);
                v[u] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
            }
            acc = dot8(wcur, v[0], v[1], acc);
            if (q + 1 < HQ) wcur = wnext;
        }
        const float s = wsum(acc);
        if (lane == 0) m.part[((size_t) k * 2 * HC + slice) * PR + LR + row] = s;
    }
}

// Per-32 FP32-scale int8 weights (0.2.18 FusedGrArgs: w_down holds int8 codes, s_down holds float scales).
template <int T, int RW>
__device__ __forceinline__ void down_a8_body(const RdnaGr<T>& m, const int bx, const int by) {
    __shared__ __align__(16) uint32_t xq[T][H / 4];
    __shared__ float xd[T][H / 32];
    __shared__ float sq[WV][T];
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = bx, slice = by, c = slice >> 1, h = slice & 1;
    if (rg == LR / (RW * WV)) {
        if (m.w_inject != nullptr) inject_slice<T>(m, slice);
        return;
    }
    const int e0 = c * N + h * H;
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        const RdnaGrTok& a = m.tok[k];
        const float gw = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
        float s = 0.0f;
        for (int i = t * 4; i < H; i += TH * 4) {
            float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            if (rg == 0) s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, s))));
            const float4 g = *reinterpret_cast<const float4*>(m.w_norm + e0 + i);
            const float4 v = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
            quant4(v, &xq[k][i >> 2], &xd[k][i >> 5], (i & 31) == 0);
        }
        if (rg == 0) {
            const float v = wsum(s);
            if (lane == 0) sq[wv][k] = v;
        }
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WV; ++w) s += sq[w][t];
        m.ss[t * 2 * HC + slice] = s;
    }
    const int8_t* qd = reinterpret_cast<const int8_t*>(m.w_down);
    const float* sd = m.s_down;
    const uint2* w2[RW];
    const float* s2[RW];
    bool act[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = (rg * WV + wv) * RW + r;
        act[r] = row < LR;
        w2[r] = act[r] ? reinterpret_cast<const uint2*>(qd + (size_t) row * D + e0) + lane : nullptr;
        s2[r] = act[r] ? sd + (size_t) row * (D / 32) + e0 / 32 + (lane >> 2) : nullptr;
    }
    if (!act[0] && !act[1]) return;
    float acc[RW][T];
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int k = 0; k < T; ++k) acc[r][k] = 0.0f;
    uint2 wq_cur[RW], wq_next[RW];
    float wd_cur[RW], wd_next[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        wq_cur[r] = act[r] ? ntload2(w2[r]) : make_uint2(0u, 0u);
        wd_cur[r] = act[r] ? s2[r][0] : 0.0f;
    }
#pragma unroll 1
    for (int q = 0; q < HQ; ++q) {
        if (q + 1 < HQ) {
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                wq_next[r] = act[r] ? ntload2(w2[r] + 32 * (q + 1)) : make_uint2(0u, 0u);
                wd_next[r] = act[r] ? s2[r][8 * (q + 1)] : 0.0f;
            }
        }
        const int ch = lane + 32 * q;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const uint2 av = *reinterpret_cast<const uint2*>(&xq[k][ch * 2]);
            const float ad = xd[k][ch >> 2];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                acc[r][k] = fmaf(wd_cur[r] * ad, (float) dot8i(wq_cur[r], av), acc[r][k]);
            }
        }
        if (q + 1 < HQ) {
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                wq_cur[r] = wq_next[r];
                wd_cur[r] = wd_next[r];
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        if (!act[r]) continue;
        const int row = (rg * WV + wv) * RW + r;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float v = wsum(acc[r][k]);
            if (lane == 0) m.part[((size_t) k * 2 * HC + slice) * PR + row] = v;
        }
    }
}

template <int T, int RW>
__global__ void
#if defined(__gfx906__)
__launch_bounds__(TH, 2)
#else
__launch_bounds__(TH)
#endif
rdna_gr_down_a8(RdnaGr<T> m) {
    down_a8_body<T, RW>(m, blockIdx.x, blockIdx.y);
}

struct RdnaQ81 {
    half2 ds;
    int8_t qs[32];
};

template <int T>
__device__ __forceinline__ void q8_tail(const RdnaGr<T>& m, int d0) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = m.q8_cnt + d0 / 32;
        last = atomicAdd(c, 1u) == 1u;
        if (last) atomicExch(c, 0u);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (wave >= T) return;
    const int c0 = (d0 / 32) * 32;
    const float xi = *reinterpret_cast<const volatile float*>(m.tok[wave].mixed + c0 + lane);
    const float amax = wmax_xor(fabsf(xi));
    const float sum = wsum_xor(xi);
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.tok[wave].q8_mixed) + c0 / 32;
    y->qs[lane] = q;
    if (lane == 0) y->ds = q8_1_ds(d, sum);
}

template <int T, bool Q8 = false, bool A8 = false>
__device__ __forceinline__ void up_body(const RdnaGr<T>& m, const int bx) {
    static_assert(HC * UC * 4 == TH, "up requires 4 threads per row");
    static_assert(T * UC <= TH, "T * UC threads fit a block");
    __shared__ __align__(16) uint32_t loq[A8 ? T : 1][LR / 4];
    __shared__ float lod[A8 ? T : 1][LR / 32];
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rs[T][HC];
    __shared__ float g[T][HC][UC];
    const int t = threadIdx.x;
    const int rr = t >> 2, q = t & 3;
    const int c = rr / UC, dd = rr - c * UC, d = bx * UC + dd, i = c * N + d;
    uint4 w[LU];
    uint2 w8[LU];
    float d8[LU];
    if constexpr (Q8) {
        const int8_t* qu = reinterpret_cast<const int8_t*>(m.w_up);
        const float* su = m.s_up;
        const uint2* w2 = reinterpret_cast<const uint2*>(qu + (size_t) i * LR);
#pragma unroll
        for (int u = 0; u < LU; ++u) {
            w8[u] = ntload2(w2 + q + 4 * u);
            d8[u] = su[(size_t) i * (LR / 32) + ((q + 4 * u) >> 2)];
        }
    } else {
        const uint4* w4 = reinterpret_cast<const uint4*>(m.w_up + (size_t) i * LR);
#pragma unroll
        for (int u = 0; u < LU; ++u) w[u] = ntload(w4 + q + 4 * u);
    }
    if (t < T * HC) {
        const int k = t / HC, cs = t - k * HC;
        const float s = m.ss[k * 2 * HC + 2 * cs] + m.ss[k * 2 * HC + 2 * cs + 1];
        rs[k][cs] = rsqrtf(s / (float) N + m.tok[k].eps);
        if (bx == 0) m.tok[k].rs[cs] = rs[k][cs];
    }
    __syncthreads();
    for (int idx = t; idx < T * PR; idx += TH) {
        const int k = idx / PR, j = idx - k * PR;
        const float* p = m.part + (size_t) k * 2 * HC * PR + j;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s = fmaf(rs[k][cc], p[(2 * cc) * PR] + p[(2 * cc + 1) * PR], s);
        if (j < LR) {
            const float x = s / (float) HC;
            lo[k][j] = x / (1.0f + __expf(-x));
            if (bx == 0) m.tok[k].lo[j] = lo[k][j];
        } else if (bx == 0 && m.w_inject != nullptr) {
            m.tok[k].inject_out[j - LR] = s;
        }
    }
    __syncthreads();
    if constexpr (A8) {
        for (int idx = t; idx < T * (LR / 4); idx += TH) {
            const int k = idx / (LR / 4), f = idx - k * (LR / 4);
            const float4 v = *reinterpret_cast<const float4*>(&lo[k][4 * f]);
            quant4(v, &loq[k][f], &lod[k][f >> 3], (f & 7) == 0);
        }
        __syncthreads();
    }
    float acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        float a = 0.0f;
#pragma unroll
        for (int u = 0; u < LU; ++u) {
            const int j = (q + 4 * u) * 8;
            if constexpr (A8) a = fmaf(d8[u] * lod[k][j >> 5], (float) dot8i(w8[u], *reinterpret_cast<const uint2*>(&loq[k][j >> 2])), a);
            else if constexpr (Q8) a = dot8q(w8[u], d8[u], *reinterpret_cast<const float4*>(&lo[k][j]), *reinterpret_cast<const float4*>(&lo[k][j + 4]), a);
            else a = dot8(w[u], *reinterpret_cast<const float4*>(&lo[k][j]), *reinterpret_cast<const float4*>(&lo[k][j + 4]), a);
        }
#if defined(__HIP_DEVICE_COMPILE__)
        a += STRATA_GR_DPP(a, 0xB1);
        a += STRATA_GR_DPP(a, 0x4E);
#else
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
#endif
        acc[k] = a;
    }
    if (q == 0) {
        const float wn = m.w_norm[i];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const RdnaGrTok& a = m.tok[k];
            float r = a.R[i];
            if (a.apply) {
                r = fmaf(a.bo_prev[d], 2.0f * sigm(a.inj_prev[c] / (float) HC), r);
                a.R_out[i] = r;
            }
            g[k][c][dd] = r * wn * rs[k][c] * sigm(acc[k]);
        }
    }
    __syncthreads();
    for (int idx = t; idx < T * UC; idx += TH) {
        const int k = idx / UC, col = idx - k * UC;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
        m.tok[k].mixed[bx * UC + col] = s / (float) HC;
    }
    if (m.tok[0].q8_mixed != nullptr && m.q8_cnt != nullptr) q8_tail<T>(m, bx * UC);
}

template <int T, bool Q8 = false, bool A8 = false>
__global__ void __launch_bounds__(TH) rdna_gr_up(RdnaGr<T> m) {
    up_body<T, Q8, A8>(m, blockIdx.x);
}

// Q32 BF16 up kernel (<<<N/32, 512>>>): hoisted ntload w_up, dot8_nohoist, 4-lane distributed epilogue,
// and fence-free local LDS mixed_s[T][32] + wmax_xor/wsum_xor q8_1 tail (0 atomics, 0 __threadfence, 0 volatile readback).
template <int T>
__global__ void __launch_bounds__(TH_Q32, 2) rdna_gr_up_q32(RdnaGr<T> m) {
    static_assert(T >= 1 && T <= 8, "rdna_gr_up_q32 supports T = 1..8");
    static_assert(HC * UC_Q32 * 4 == TH_Q32, "up_q32 requires 4 threads per row");
    static_assert(T * UC_Q32 <= TH_Q32, "T * UC_Q32 threads fit a block");
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rs[T][HC];
    __shared__ float g[T][HC][UC_Q32];
    __shared__ float mixed_s[T][UC_Q32];
    const int t = threadIdx.x;
    const int bx = blockIdx.x;
    const int rr = t >> 2, q = t & 3;
    const int c = rr / UC_Q32, dd = rr - c * UC_Q32, d = bx * UC_Q32 + dd, i = c * N + d;
    const uint4* w4 = reinterpret_cast<const uint4*>(m.w_up + (size_t) i * LR);
    uint4 w[LU];
#pragma unroll
    for (int u = 0; u < LU; ++u) w[u] = ntload(w4 + q + 4 * u);
    if (t < T * HC) {
        const int k = t / HC, cs = t - k * HC;
        const float s = m.ss[k * 2 * HC + 2 * cs] + m.ss[k * 2 * HC + 2 * cs + 1];
        rs[k][cs] = rsqrtf(s / (float) N + m.tok[k].eps);
        if (bx == 0) m.tok[k].rs[cs] = rs[k][cs];
    }
    __syncthreads();
    for (int idx = t; idx < T * PR; idx += TH_Q32) {
        const int k = idx / PR, j = idx - k * PR;
        const float* p = m.part + (size_t) k * 2 * HC * PR + j;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s = fmaf(rs[k][cc], p[(2 * cc) * PR] + p[(2 * cc + 1) * PR], s);
        if (j < LR) {
            const float x = s / (float) HC;
            lo[k][j] = x / (1.0f + __expf(-x));
            if (bx == 0) m.tok[k].lo[j] = lo[k][j];
        } else if (bx == 0 && m.w_inject != nullptr) {
            m.tok[k].inject_out[j - LR] = s;
        }
    }
    __syncthreads();
    float mine0 = 0.0f, mine1 = 0.0f;
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        float a = 0.0f;
#pragma unroll
        for (int u = 0; u < LU; ++u) {
            const int j = (q + 4 * u) * 8;
            a = dot8_nohoist(w[u], *reinterpret_cast<const float4*>(&lo[k][j]),
                             *reinterpret_cast<const float4*>(&lo[k][j + 4]), a);
        }
        a += gr_dpp_xor<1>(a);
        a += gr_dpp_xor<2>(a);
        if (k == q) mine0 = a;
        if constexpr (T > 4) {
            if (k == q + 4) mine1 = a;
        }
    }
    const float wn = m.w_norm[i];
    const int k0 = q;
    float rv0 = 0.0f, bo0 = 0.0f, ip0 = 0.0f;
    bool ap0 = false;
    if (k0 < T) {
        const RdnaGrTok& a0 = m.tok[k0];
        rv0 = a0.R[i];
        ap0 = a0.apply;
        if (ap0) { bo0 = a0.bo_prev[d]; ip0 = a0.inj_prev[c]; }
    }
    float rv1 = 0.0f, bo1 = 0.0f, ip1 = 0.0f;
    bool ap1 = false;
    if constexpr (T > 4) {
        const int k1 = q + 4;
        if (k1 < T) {
            const RdnaGrTok& a1 = m.tok[k1];
            rv1 = a1.R[i];
            ap1 = a1.apply;
            if (ap1) { bo1 = a1.bo_prev[d]; ip1 = a1.inj_prev[c]; }
        }
    }
    if (k0 < T) {
        if (ap0) {
            rv0 = fmaf(bo0, 2.0f * sigm(ip0 / (float) HC), rv0);
            m.tok[k0].R_out[i] = rv0;
        }
        g[k0][c][dd] = rv0 * wn * rs[k0][c] * sigm(mine0);
    }
    if constexpr (T > 4) {
        const int k1 = q + 4;
        if (k1 < T) {
            if (ap1) {
                rv1 = fmaf(bo1, 2.0f * sigm(ip1 / (float) HC), rv1);
                m.tok[k1].R_out[i] = rv1;
            }
            g[k1][c][dd] = rv1 * wn * rs[k1][c] * sigm(mine1);
        }
    }
    __syncthreads();
    if (t < T * UC_Q32) {
        const int k = t / UC_Q32, col = t - k * UC_Q32;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
        const float v = s / (float) HC;
        m.tok[k].mixed[bx * UC_Q32 + col] = v;
        mixed_s[k][col] = v;
    }
    __syncthreads();
    const int wave = t >> 5, lane = t & 31;
    if (wave < T) {
        const float xi = mixed_s[wave][lane];
        const float amax = wmax_xor(fabsf(xi));
        const float sum = wsum_xor(xi);
        const float dq = q8_1_finite(amax / 127.0f);
        const int8_t qv = q8_1_quant(xi, dq, amax);
        RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.tok[wave].q8_mixed) + bx;
        y->qs[lane] = qv;
        if (lane == 0) y->ds = q8_1_ds(dq, sum);
    }
}

__device__ __forceinline__ bool grid_barrier_bounded(unsigned* bar, unsigned nblocks, uint64_t t0) {
    __shared__ int ok;
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned* gen = bar + 1;
        const unsigned g = *gen;
        __threadfence();
        int done = 1;
        if (atomicAdd(bar, 1u) == nblocks - 1) {
            atomicExch(bar, 0u);
            __threadfence();
            atomicAdd(bar + 1, 1u);
        } else {
            uint32_t iter = 0;
            while (*gen == g) {
                __builtin_amdgcn_s_sleep(1);
                if (rdna3_spin_expired(t0, iter, nullptr, 1u)) {
                    done = 0;
                    break;
                }
            }
        }
        ok = done;
    }
    __syncthreads();
    __threadfence();
    return ok != 0;
}

template <int T>
__global__ void
#if defined(__gfx906__)
__launch_bounds__(TH, 2)
#else
__launch_bounds__(TH)
#endif
rdna_gr_fused(RdnaGr<T> m) {
    constexpr int NBX = LR / (2 * WV) + 1;
    const uint64_t t0 = (uint64_t) wall_clock64();
    const int b = (int) blockIdx.x;
    down_a8_body<T, 2>(m, b % NBX, b / NBX);
    if (!grid_barrier_bounded(m.bar, gridDim.x, t0)) return;
    if (b < UB) up_body<T, true, true>(m, b);
}

// The fused read is asked for with STRATA_GR_FUSED=1 only (any other value, 0 included, leaves it off and allocates nothing).
bool gr_fused_requested() {
    static const bool req = [] {
        const char* v = std::getenv("STRATA_GR_FUSED");
        return v != nullptr && v[0] == '1';
    }();
    return req;
}

bool is_wave64_dev(int dev) {
    if (dev < 0 || dev >= 64) return false;
    static std::atomic<int> w64[64]{};   // 0 unknown, 1 wave32, 2 wave64
    int s = w64[dev].load(std::memory_order_relaxed);
    if (s == 0) {
        int ws = 0;
        const bool ok = hipDeviceGetAttribute(&ws, hipDeviceAttributeWarpSize, dev) == hipSuccess;
        if (!ok) (void) cudaGetLastError();
        s = (ok && ws == 64) ? 2 : 1;
        w64[dev].store(s, std::memory_order_relaxed);
    }
    return s == 2;
}

bool qfuse_hc_local_rdna() {
    const char* e = std::getenv("STRATA_QFUSE_HC_LOCAL");
    return e == nullptr || std::atoi(e) != 0;
}

// STRATA_RDNA_GR_DOWN_OPT: 4-token tiled xs[4][H] streaming down kernel (default 1 = all cards; 0 = legacy preloaded; 2 = wave64 only).
bool use_gr_down_opt(int dev) {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_RDNA_GR_DOWN_OPT");
        if (v == nullptr || v[0] == '\0') return 1;
        if (v[0] == '0') return 0;
        if (v[0] == '2') return 2;
        return 1;
    }();
    if (mode == 0) return false;
    if (mode == 2) return is_wave64_dev(dev);
    return true;
}

template <int T>
void launch_gr(const RdnaGr<T>& m, cudaStream_t st, unsigned long long* sb, int si, int dev) {
    if (sb) gpu_stamp(sb, si, st);
    if (m.s_down != nullptr && m.s_up != nullptr) {
        const bool fused_req = gr_fused_requested();
        constexpr int kFusedBlocks = (LR / (2 * WV) + 1) * 2 * HC;  // 136 on q4_lite, 168 on Flash-Next
        if (fused_req && m.bar != nullptr && sb == nullptr && dev >= 0 && dev < 64) {
            if (g_gr_can_fuse[dev] == 0) {
                int cus = 0, per = 0;
                cudaDeviceGetAttribute(&cus, cudaDevAttrMultiProcessorCount, dev);
                (void) hipOccupancyMaxActiveBlocksPerMultiprocessor(&per, rdna_gr_fused<8>, TH, 0);
#if defined(_WIN32)
                constexpr bool kWin = true;
#else
                constexpr bool kWin = false;
#endif
                const PersistentGridPlan plan = compute_safe_persistent_grid(cus, per > 0 ? per : 1, kFusedBlocks, kWin);
                g_gr_can_fuse[dev] = plan.can_fuse_fixed ? 2 : 1;
            }
            if (g_gr_can_fuse[dev] == 2) {
                rdna_gr_fused<T><<<kFusedBlocks, TH, 0, st>>>(m);
                return;
            }
        }
        const int down_bx = LR / (2 * WV) + (m.w_inject != nullptr ? 1 : 0);
        rdna_gr_down_a8<T, 2><<<dim3(down_bx, 2 * HC), TH, 0, st>>>(m);
        if (sb) gpu_stamp(sb, si + 1, st);
        rdna_gr_up<T, true, true><<<UB, TH, 0, st>>>(m);
        return;
    }
    const int down_bx = m.w_inject != nullptr ? (PR + 2 * WV - 1) / (2 * WV) : LR / (2 * WV);
    constexpr bool kLegacyDownFits = ((size_t) T * H * sizeof(float) + (size_t) WV * T * sizeof(float)) <= 65536;
    if (!kLegacyDownFits || use_gr_down_opt(dev)) {
        rdna_gr_down_opt<T, 2><<<dim3(down_bx, 2 * HC), TH, 0, st>>>(m);
    } else {
        if constexpr (kLegacyDownFits) {
            rdna_gr_down<T, 2><<<dim3(down_bx, 2 * HC), TH, 0, st>>>(m);
        }
    }
    if (sb) gpu_stamp(sb, si + 1, st);
    if (m.tok[0].q8_mixed != nullptr && qfuse_hc_local_rdna()) {
        rdna_gr_up_q32<T><<<UB_Q32, TH_Q32, 0, st>>>(m);
    } else {
        rdna_gr_up<T, false, false><<<UB, TH, 0, st>>>(m);
    }
}

template <int T>
void launch_gr_t(const FusedGrArgs* a, int n_tok, float* scratch, cudaStream_t st, unsigned long long* sb, int si,
                 int dev, unsigned* bar) {
    RdnaGr<T> m;
    const int nt = n_tok < T ? n_tok : T;
    bool all_q8 = true;
    for (int t = 0; t < nt; ++t) {
        all_q8 = all_q8 && (a[t].q8_mixed != nullptr);
        m.tok[t].R = a[t].R;
        m.tok[t].R_out = a[t].R_out;
        m.tok[t].bo_prev = a[t].bo_prev;
        m.tok[t].inj_prev = a[t].inj_prev;
        m.tok[t].lo = a[t].lo;
        m.tok[t].rs = a[t].rs;
        m.tok[t].inject_out = a[t].inject_out;
        m.tok[t].mixed = a[t].mixed;
        m.tok[t].q8_mixed = a[t].q8_mixed;
        m.tok[t].eps = a[t].eps;
        m.tok[t].apply = a[t].apply;
    }
    if (!all_q8) {
        for (int t = 0; t < nt; ++t) m.tok[t].q8_mixed = nullptr;
    }
    m.w_norm = a[0].w_norm;
    m.w_down = a[0].w_down;
    m.w_up = a[0].w_up;
    m.w_inject = a[0].w_inject;
    m.s_down = a[0].s_down;
    m.s_up = a[0].s_up;
    m.q8_cnt = a[0].q8_cnt;
    m.part = scratch;
    m.ss = scratch + (size_t) T * 2 * HC * PR;
    m.bar = bar;
    launch_gr<T>(m, st, sb, si, dev);
}

}  // namespace

bool rdna_gr_enabled() {
    if constexpr (!kRdnaGrShapeOk) return false;
    static const int env = [] {
        if (const char* v = std::getenv("STRATA_GR_RDNA")) return v[0] == '1' ? 1 : 0;
        if (const char* f = std::getenv("STRATA_HIP_FAST_DEC")) return f[0] == '1' ? 2 : 0;
        return 0;
    }();
    if (env == 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (g_gr_off[dev]) return false;
    static int w32[64] = {};
    if (w32[dev] == 0) {
        cudaDeviceProp p{};
        w32[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && (p.warpSize == 32 || p.warpSize == 64)) ? 2 : 1;
    }
    if (w32[dev] != 2) return false;
    if (env == 1) return true;
    static int arch_ok[64] = {};
    if (arch_ok[dev] == 0) {
        cudaDeviceProp p{};
        arch_ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                        (gfx_arch_is_gfx11_wmma(p.gcnArchName) || gfx_arch_is_gfx12(p.gcnArchName))) ? 2 : 1;
    }
    return arch_ok[dev] == 2;
}

// Once per card, from the verifier's init (fused_gr_check), outside any stream capture: the fused read's grid barrier word.
void rdna_gr_init() {
    if (!gr_fused_requested()) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || g_gr_bar[dev] != nullptr) return;
    unsigned* bar = nullptr;
    if (cudaMalloc((void**) &bar, 64) == cudaSuccess) {
        if (cudaMemset(bar, 0, 64) == cudaSuccess) g_gr_bar[dev] = bar;
        else cudaFree(bar);
    }
}

// fused_gr_check found the rdna read disagreeing with the plain read on this card: the default read runs instead.
void rdna_gr_mark_bad(int dev) {
    if (dev >= 0 && dev < 64) g_gr_off[dev] = 1;
}

void rdna_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                        unsigned long long* sb, int si) {
    if (n_tok < 1) return;
    int dev = 0;
    unsigned* bar = nullptr;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        // #6730 / #6760: the barrier word is made by rdna_gr_init() before any graph capture; a cudaMalloc here (the first call
        // is the verifier's capture of its 1-token window) invalidated the capture and the engine exited. No word: the two-kernel read runs.
        bar = g_gr_bar[dev];
    }
    cudaStream_t st = (cudaStream_t) stream;
    for (int c0 = 0; c0 < n_tok; c0 += 8) {
        const int ct = n_tok - c0 < 8 ? n_tok - c0 : 8;
        FusedGrArgs s[8];
        const FusedGrArgs* arg = a + c0;
        if (c0 > 0) {
            for (int k = 0; k < ct; ++k) s[k] = a[c0 + k];
            s[0].q8_cnt = a[0].q8_cnt;
            arg = s;
        }
        unsigned long long* sb_c = (c0 == 0) ? sb : nullptr;
        switch (ct) {
            case 1: launch_gr_t<1>(arg, ct, scratch, st, sb_c, si, dev, bar); break;
            case 2: launch_gr_t<2>(arg, ct, scratch, st, sb_c, si, dev, bar); break;
            case 3: launch_gr_t<3>(arg, ct, scratch, st, sb_c, si, dev, bar); break;
            case 4: launch_gr_t<4>(arg, ct, scratch, st, sb_c, si, dev, bar); break;
            case 5: launch_gr_t<5>(arg, ct, scratch, st, sb_c, si, dev, bar); break;
            case 6: launch_gr_t<6>(arg, ct, scratch, st, sb_c, si, dev, bar); break;
            case 7: launch_gr_t<7>(arg, ct, scratch, st, sb_c, si, dev, bar); break;
            default: launch_gr_t<8>(arg, ct, scratch, st, sb_c, si, dev, bar); break;
        }
    }
}

#else

bool rdna_gr_enabled() { return false; }
void rdna_gr_read_multi(const FusedGrArgs*, int, float*, void*, unsigned long long*, int) {}
void rdna_gr_init() {}
void rdna_gr_mark_bad(int) {}

#endif

}  // namespace strata::kernels
