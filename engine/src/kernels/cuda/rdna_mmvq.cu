// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/cuda/rdna_mmvq.cu - RDNA3/RDNA3.5 (gfx1100..gfx1151) Wave32 multi-column decode GEMV & T=8..16 WMMA verify:
//   - rdna_q6k_kernel<NC>: Q6_K x q8_1 decode GEMV (one Wave32 per row, DPP reduction, NC=1..8, sliced for 9..16)
//   - rdna_kq_kernel<FMT, NC>: Q4_K (12), Q5_K (13), IQ4_XS (23), IQ3_S (21) using strata-quant-common.h iq3s_grid
//   - rdna_q80_wmma_t8_kernel: T=8..16 Q8_0 x q8_1 direct Wave32 INT8 WMMA (__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32)
// Enabled via STRATA_RDNA_Q6K=1 or STRATA_HIP_FAST_DEC=1 on gfx1100..gfx1151 (zero rocWMMA dependency).
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "s26_tsum.cuh"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/halo_q4.hpp"
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#include "strata/kernels/hip_unsloth_wmma.hpp"
#include "strata/kernels/hip_unsloth_dp4a.hpp"
#endif

namespace strata::kernels {

bool rdna_q6k_enabled();
bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2, float* y2, int n_out2);
bool rdna_q6k_exact_enabled();
bool rdna_q6k_exact_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q6k_exact_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                          const void* w2, float* y2, int n_out2);
bool rdna_q4k_exact_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q4k_exact_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                          const void* w2, float* y2, int n_out2);
bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2, float* y2, int n_out2);
bool rdna_q80_wmma_supported(int n_in, int n_out1, int n_out2, int ncols);
bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q6k_head_argmax(const void* w, const void* xq, uint32_t* out_nonfinite,
                          unsigned long long* scratch_u64, int n_in, int n_out, int ncols, void* stream);
bool rdna_q80_dpp_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {

struct Q81 {
    half2 ds;
    int8_t qs[32];
};
struct Q80 {
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36 && sizeof(Q80) == 34);

constexpr int QK = 256;
constexpr int BB_Q6K = 210;

__device__ __forceinline__ float wsum32(float v) {
#if defined(__gfx906__) || defined(__GFX9__)
#define STRATA_DPP9(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += STRATA_DPP9(v, 0xB1);
    v += STRATA_DPP9(v, 0x4E);
    v += STRATA_DPP9(v, 0x141);
    v += STRATA_DPP9(v, 0x140);
#undef STRATA_DPP9
    v += __shfl_xor_sync(0xffffffffu, v, 16);
#elif defined(__HIPCC__)
#define STRATA_DPP6(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += STRATA_DPP6(v, 0x161);
    v += STRATA_DPP6(v, 0x162);
    v += STRATA_DPP6(v, 0x164);
    v += STRATA_DPP6(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef STRATA_DPP6
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
#endif
    return v;
}

__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

template <bool NT = false>
__device__ __forceinline__ uint32_t nt_ld32(const uint32_t* p) {
#if defined(__HIPCC__)
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
#else
    return *p;
#endif
}

template <bool NT = false>
__device__ __forceinline__ uint16_t nt_ld16(const uint16_t* p) {
#if defined(__HIPCC__)
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
#else
    return *p;
#endif
}

template <bool NT = false>
__device__ __forceinline__ int nt_ld_s8(const int8_t* p) {
#if defined(__HIPCC__)
    if constexpr (NT) return static_cast<int>(__builtin_nontemporal_load(p));
    else return static_cast<int>(*p);
#else
    return static_cast<int>(*p);
#endif
}

template <bool NT = false>
__device__ __forceinline__ uint2 ld64_b2(const uint8_t* p) {
#if defined(__HIPCC__) && (defined(__GFX10__) || defined(__gfx906__) || defined(__GFX9__))
    if ((reinterpret_cast<std::uintptr_t>(p) & 2u) == 0u) {
        const auto* p4 = reinterpret_cast<const uint32_t*>(p);
        return make_uint2(nt_ld32<NT>(p4), nt_ld32<NT>(p4 + 1));
    }
    const auto* p4 = reinterpret_cast<const uint32_t*>(p - 2);
    const uint32_t d0 = nt_ld32<NT>(p4), d1 = nt_ld32<NT>(p4 + 1), d2 = nt_ld32<NT>(p4 + 2);
    return make_uint2(__builtin_amdgcn_alignbyte(d1, d0, 2),
                      __builtin_amdgcn_alignbyte(d2, d1, 2));
#elif defined(__HIPCC__)
    if constexpr (NT) {
        if ((reinterpret_cast<std::uintptr_t>(p) & 2u) == 0u) {
            const auto* p4 = reinterpret_cast<const uint32_t*>(p);
            return make_uint2(nt_ld32<true>(p4), nt_ld32<true>(p4 + 1));
        }
        const auto* p2 = reinterpret_cast<const uint16_t*>(p);
        const uint32_t l0 = static_cast<uint32_t>(nt_ld16<true>(p2 + 0)) |
                            (static_cast<uint32_t>(nt_ld16<true>(p2 + 1)) << 16);
        const uint32_t l1 = static_cast<uint32_t>(nt_ld16<true>(p2 + 2)) |
                            (static_cast<uint32_t>(nt_ld16<true>(p2 + 3)) << 16);
        return make_uint2(l0, l1);
    }
    return make_uint2(ld32u(p), ld32u(p + 4));
#else
    return make_uint2(ld32u(p), ld32u(p + 4));
#endif
}

template <bool NT = false>
__device__ __forceinline__ uint32_t ld32_b2(const uint8_t* p) {
#if defined(__HIPCC__) && (defined(__GFX10__) || defined(__gfx906__) || defined(__GFX9__))
    if ((reinterpret_cast<std::uintptr_t>(p) & 2u) == 0u) {
        return nt_ld32<NT>(reinterpret_cast<const uint32_t*>(p));
    }
    const auto* p4 = reinterpret_cast<const uint32_t*>(p - 2);
    const uint32_t d0 = nt_ld32<NT>(p4), d1 = nt_ld32<NT>(p4 + 1);
    return __builtin_amdgcn_alignbyte(d1, d0, 2);
#elif defined(__HIPCC__)
    if constexpr (NT) {
        if ((reinterpret_cast<std::uintptr_t>(p) & 2u) == 0u) {
            return nt_ld32<true>(reinterpret_cast<const uint32_t*>(p));
        }
        const auto* p2 = reinterpret_cast<const uint16_t*>(p);
        return static_cast<uint32_t>(nt_ld16<true>(p2 + 0)) |
               (static_cast<uint32_t>(nt_ld16<true>(p2 + 1)) << 16);
    }
    return ld32u(p);
#else
    return ld32u(p);
#endif
}

__device__ __forceinline__ int sub32_bytes_fast(uint32_t q) {
    return static_cast<int>((q + 0x60606060u) ^ 0x80808080u);
}

struct Q6ExactDec {
    int vi0, vi1, sc0, sc1;
    float d;
};

template <bool NT>
__device__ __forceinline__ Q6ExactDec load_q6_exact_dec(
        const uint8_t* b, int ql_off, int qh_off, int sc_base, int sc_byte, int vh_shift) {
    const uint32_t vl = ld32_b2<NT>(b + ql_off);
    const uint32_t vh = ld32_b2<NT>(b + qh_off) >> vh_shift;
    const uint32_t sc0_w = ld32_b2<NT>(b + sc_base);
    const uint32_t sc1_w = ld32_b2<NT>(b + sc_base + 4);
    uint16_t d_bits;
#if defined(__HIPCC__) && (defined(__GFX10__) || defined(__gfx906__) || defined(__GFX9__))
    if ((reinterpret_cast<std::uintptr_t>(b) & 2u) != 0u) {
        d_bits = static_cast<uint16_t>(nt_ld32<NT>(reinterpret_cast<const uint32_t*>(b + 206)) >> 16);
    } else {
        d_bits = nt_ld16<NT>(reinterpret_cast<const uint16_t*>(b + 208));
    }
#else
    d_bits = nt_ld16<NT>(reinterpret_cast<const uint16_t*>(b + 208));
#endif
    Q6ExactDec r;
    r.vi0 = sub32_bytes_fast((vl & 0x0f0f0f0fu) | ((vh << 4) & 0x30303030u));
    r.vi1 = sub32_bytes_fast(((vl >> 4) & 0x0f0f0f0fu) | (vh & 0x30303030u));
    r.sc0 = static_cast<int>(static_cast<int8_t>((sc0_w >> (8 * sc_byte)) & 0xffu));
    r.sc1 = static_cast<int>(static_cast<int8_t>((sc1_w >> (8 * sc_byte)) & 0xffu));
    r.d = __half2float(__ushort_as_half(d_bits));
    return r;
}

__device__ __forceinline__ int dot4_s8(int w, int a, int acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, w, true, a, acc, false);
#else
    return __builtin_amdgcn_sdot4(w, a, acc, false);
#endif
}

__device__ __forceinline__ int dot2(int w0, int w1, const int* q, int acc) {
    acc = dot4_s8(w0, q[0], acc);
    return dot4_s8(w1, q[1], acc);
}

template <int NC, int UNR = (NC <= 2 ? 5 : NC <= 4 ? 3 : 2), bool NT = false>
__global__ void __launch_bounds__(256) rdna_q6k_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                       float* __restrict__ y, int n_in, int n_out,
                                                       const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    const int lane = threadIdx.x & 31;
    const unsigned blocks_w1 = static_cast<unsigned>((n_out + 7) / 8);
    int row;
    if (w2 != nullptr && blockIdx.x >= blocks_w1) {
        row = static_cast<int>(blockIdx.x - blocks_w1) * 8 + (threadIdx.x >> 5);
        w = w2;
        y = y2;
        n_out = n_out2;
    } else {
        row = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_Q6K;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_Q6K;
        const uint2 lv = ld64_b2<NT>(b + ql_off);
        const uint2 hv = ld64_b2<NT>(b + qh_off);
        const uint32_t l0 = lv.x, l1 = lv.y;
        const uint32_t h0 = hv.x, h1 = hv.y;
        const int sc = nt_ld_s8<NT>(reinterpret_cast<const int8_t*>(b + sc_off));
        const float d = __half2float(__ushort_as_half(nt_ld16<NT>(reinterpret_cast<const uint16_t*>(b + 208))));
        const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
        const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
        const int w0 = (int) (((lo0 | hi0) + 0x60606060u) ^ 0x80808080u);
        const int w1 = (int) (((lo1 | hi1) + 0x60606060u) ^ 0x80808080u);
        const float ds = d * (float) sc;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + xb;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + xi;
            int s = dot4_s8(w0, q[0], 0);
            s = dot4_s8(w1, q[1], s);
            acc[c] = fmaf(ds * __low2float(xb8->ds), (float) s, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

// K-tiled LDS Q6_K Wave32 kernel supporting R rows per wave and single-pass NC=1..16 (eliminating 2-pass head
// weight re-read on T=9..16) with optional non-temporal weight loads (NT).
template <int NC, int R, bool NT>
__global__ void __launch_bounds__(256) rdna_q6k_lds_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                           float* __restrict__ y, int n_in, int n_out,
                                                           const uint8_t* __restrict__ w2, float* __restrict__ y2,
                                                           int n_out2, int tile_sb) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) w2; (void) y2; (void) n_out2; (void) tile_sb;
    return;
#else
    extern __shared__ int4 s_buf[];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const unsigned blocks_w1 = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R));
    const bool in_w2 = (w2 != nullptr) && (blockIdx.x >= blocks_w1);
    const uint8_t* wp = in_w2 ? w2 : w;
    float* yp = in_w2 ? y2 : y;
    const int n_out_cur = in_w2 ? n_out2 : n_out;
    const int blk_idx = in_w2 ? static_cast<int>(blockIdx.x - blocks_w1) : static_cast<int>(blockIdx.x);
    const int row_base = (blk_idx * 8 + wave) * R;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;

    bool valid[R];
    const uint8_t* wr[R];
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row_base + r;
        valid[r] = row < n_out_cur;
        wr[r] = wp + static_cast<std::size_t>(valid[r] ? row : 0) * nsb * BB_Q6K;
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    }

    int* s_qs = reinterpret_cast<int*>(s_buf);
    float* s_d8 = reinterpret_cast<float*>(s_qs + tile_sb * NC * 64);
    const int q_t = tid & 3;
    for (int sb0 = 0; sb0 < nsb; sb0 += tile_sb) {
        if (sb0 > 0) __syncthreads();
        const int tile_len = (nsb - sb0) < tile_sb ? (nsb - sb0) : tile_sb;
        const int total_q8 = tile_len * NC * 8;
        for (int idx = tid >> 2; idx < total_q8; idx += 64) {
            const int sb_off = idx / (NC * 8);
            const int rem = idx - sb_off * (NC * 8);
            const int c = rem >> 3;
            const int xb_i = rem & 7;
            const Q81* src = x + static_cast<std::size_t>(c) * xs + static_cast<std::size_t>(sb0 + sb_off) * 8 + xb_i;
            const int* qp = reinterpret_cast<const int*>(src->qs);
            int* dst_q = s_qs + idx * 8;
            dst_q[q_t]     = qp[q_t];
            dst_q[q_t + 4] = qp[q_t + 4];
            if (q_t == 0) s_d8[idx] = __low2float(src->ds);
        }
        __syncthreads();

#pragma unroll 2
        for (int sb_off = 0; sb_off < tile_len; ++sb_off) {
            const int sb = sb0 + sb_off;
            uint32_t l0[R], l1[R], h0[R], h1[R];
            int w0[R], w1[R];
            float ds[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (valid[r]) {
                    const uint8_t* b = wr[r] + static_cast<std::size_t>(sb) * BB_Q6K;
                    const uint2 lv = ld64_b2<NT>(b + ql_off);
                    const uint2 hv = ld64_b2<NT>(b + qh_off);
                    l0[r] = lv.x; l1[r] = lv.y;
                    h0[r] = hv.x; h1[r] = hv.y;
                    const int sc = nt_ld_s8<NT>(reinterpret_cast<const int8_t*>(b + sc_off));
                    const float d = __half2float(__ushort_as_half(nt_ld16<NT>(reinterpret_cast<const uint16_t*>(b + 208))));
                    ds[r] = d * static_cast<float>(sc);
                } else {
                    l0[r] = 0u; l1[r] = 0u; h0[r] = 0u; h1[r] = 0u; ds[r] = 0.0f;
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t lo0 = (l0[r] >> ns) & 0x0f0f0f0fu, lo1 = (l1[r] >> ns) & 0x0f0f0f0fu;
                const uint32_t hi0 = ((h0[r] >> hs) & 0x03030303u) << 4, hi1 = ((h1[r] >> hs) & 0x03030303u) << 4;
                w0[r] = static_cast<int>(((lo0 | hi0) + 0x60606060u) ^ 0x80808080u);
                w1[r] = static_cast<int>(((lo1 | hi1) + 0x60606060u) ^ 0x80808080u);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int idx_base = (sb_off * NC + c) * 8 + xb;
                const int2 q2 = *reinterpret_cast<const int2*>(s_qs + idx_base * 8 + xi);
                const float d8 = s_d8[idx_base];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int s = dot4_s8(w0[r], q2.x, 0);
                    s = dot4_s8(w1[r], q2.y, s);
                    acc[r][c] = fmaf(ds[r] * d8, static_cast<float>(s), acc[r][c]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wsum32(acc[r][c]);
            if (valid[r] && lane == 0) yp[static_cast<std::size_t>(c) * n_out_cur + (row_base + r)] = v;
        }
    }
#endif
}

// Bit-exact single-pass multi-column LDS Q6_K Wave32 kernel (NC=1..8, R=1 or 2, optional NT for n_out >= 32768).
// Stages all NC * (n_in / 32) Q8_1 blocks into LDS once per block, replays the 4 virtual warps in ascending order,
// and reduces NC columns with s26ts::tsum (MSB-first 16->8->4->2->1, zero epilogue barrier or LDS partials).
template <int NC, int R, bool NT, bool BPR8 = false>
__global__ void __launch_bounds__(256) rdna_q6k_exact_lds_kernel(
        const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y,
        int n_in, int n_out, const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) w2; (void) y2; (void) n_out2;
    return;
#else
    static_assert(NC >= 1 && NC <= 8, "rdna_q6k_exact_lds_kernel supports NC=1..8");
    static_assert(R == 1 || R == 2, "rdna_q6k_exact_lds_kernel supports R=1 or 2");
    extern __shared__ int4 s_buf[];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const unsigned blocks_w1 = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R));
    const bool in_w2 = (w2 != nullptr) && (blockIdx.x >= blocks_w1);
    const uint8_t* wp = in_w2 ? w2 : w;
    float* yp = in_w2 ? y2 : y;
    const int n_out_cur = in_w2 ? n_out2 : n_out;
    const int blk_idx = in_w2 ? static_cast<int>(blockIdx.x - blocks_w1) : static_cast<int>(blockIdx.x);
    const int row_base = (blk_idx * 8 + wave) * R;
    const int nsb = BPR8 ? 8 : (n_in / QK);
    const int xs = nsb * 8;

    int* s_qs = reinterpret_cast<int*>(s_buf);
    float* s_d8 = reinterpret_cast<float*>(s_qs + NC * xs * 8);
    const int q_t = tid & 7;
    const int total_q8 = NC * xs;
    for (int idx = tid >> 3; idx < total_q8; idx += 32) {
        const Q81* src = x + idx;
        s_qs[idx * 8 + q_t] = reinterpret_cast<const int*>(src->qs)[q_t];
        if (q_t == 0) s_d8[idx] = __low2float(src->ds);
    }
    __syncthreads();

    if (row_base >= n_out_cur) return;

    const int bq8_offset = 4 * (lane >> 4) + ((lane >> 3) & 1);
    const int qi = lane & 7;
    const int ql_off = 4 * lane;
    const int qh_off = 128 + 4 * (8 * (lane >> 4) + qi);
    const int sc_base = 192 + 8 * (lane >> 4);
    const int sc_byte = (lane >> 2) & 3;
    const int vh_shift = 2 * ((lane >> 3) & 1);

    bool valid[R];
    const uint8_t* wr[R];
    float total[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row_base + r;
        valid[r] = row < n_out_cur;
        wr[r] = wp + static_cast<std::size_t>(valid[r] ? row : 0) * nsb * BB_Q6K;
#pragma unroll
        for (int c = 0; c < NC; ++c) total[r][c] = 0.0f;
    }

    if constexpr (BPR8) {
#pragma unroll 1
        for (int vw = 0; vw < 4; ++vw) {
            Q6ExactDec w0[R], w1[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (valid[r]) {
                    w0[r] = load_q6_exact_dec<NT>(wr[r] + static_cast<std::size_t>(vw) * BB_Q6K,
                                                  ql_off, qh_off, sc_base, sc_byte, vh_shift);
                    w1[r] = load_q6_exact_dec<NT>(wr[r] + static_cast<std::size_t>(vw + 4) * BB_Q6K,
                                                  ql_off, qh_off, sc_base, sc_byte, vh_shift);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int col_base = c * 64 + vw * 8 + bq8_offset;
                const int u0a = s_qs[col_base * 8 + qi];
                const int u1a = s_qs[(col_base + 2) * 8 + qi];
                const float d8a_0 = s_d8[col_base];
                const float d8a_1 = s_d8[col_base + 2];
                float s[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (valid[r]) {
                        const int dp0 = __mul24(STRATA_DP4A(w0[r].vi0, u0a, 0), w0[r].sc0);
                        const int dp1 = __mul24(STRATA_DP4A(w0[r].vi1, u1a, 0), w0[r].sc1);
                        float sumf = fmaf(d8a_0, static_cast<float>(dp0), 0.0f);
                        sumf = fmaf(d8a_1, static_cast<float>(dp1), sumf);
                        s[r] = fmaf(w0[r].d, sumf, 0.0f);
                    }
                }
                const int u0b = s_qs[(col_base + 32) * 8 + qi];
                const int u1b = s_qs[(col_base + 34) * 8 + qi];
                const float d8b_0 = s_d8[col_base + 32];
                const float d8b_1 = s_d8[col_base + 34];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (valid[r]) {
                        const int dp0 = __mul24(STRATA_DP4A(w1[r].vi0, u0b, 0), w1[r].sc0);
                        const int dp1 = __mul24(STRATA_DP4A(w1[r].vi1, u1b, 0), w1[r].sc1);
                        float sumf = fmaf(d8b_0, static_cast<float>(dp0), 0.0f);
                        sumf = fmaf(d8b_1, static_cast<float>(dp1), sumf);
                        s[r] = fmaf(w1[r].d, sumf, s[r]);
                        total[r][c] = (vw == 0) ? s[r] : (total[r][c] + s[r]);
                    }
                }
            }
        }
    } else {
#pragma unroll 1
        for (int vw = 0; vw < 4; ++vw) {
            float s[R][NC];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NC; ++c) s[r][c] = 0.0f;
            for (int kbx = vw; kbx < nsb; kbx += 4) {
                Q6ExactDec wd[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (valid[r]) {
                        wd[r] = load_q6_exact_dec<NT>(wr[r] + static_cast<std::size_t>(kbx) * BB_Q6K,
                                                      ql_off, qh_off, sc_base, sc_byte, vh_shift);
                    }
                }
                const int q8_base = kbx * 8 + bq8_offset;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const int idx0 = c * xs + q8_base;
                    const int u0 = s_qs[idx0 * 8 + qi];
                    const int u1 = s_qs[(idx0 + 2) * 8 + qi];
                    const float d8_0 = s_d8[idx0];
                    const float d8_1 = s_d8[idx0 + 2];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if (valid[r]) {
                            const int dp0 = __mul24(STRATA_DP4A(wd[r].vi0, u0, 0), wd[r].sc0);
                            const int dp1 = __mul24(STRATA_DP4A(wd[r].vi1, u1, 0), wd[r].sc1);
                            float sumf = fmaf(d8_0, static_cast<float>(dp0), 0.0f);
                            sumf = fmaf(d8_1, static_cast<float>(dp1), sumf);
                            s[r][c] = fmaf(wd[r].d, sumf, s[r][c]);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    total[r][c] = (vw == 0) ? s[r][c] : (total[r][c] + s[r][c]);
                }
        }
    }

    constexpr int P = s26ts::pow2_ceil(NC);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (!valid[r]) continue;
        float v[P];
#pragma unroll
        for (int c = 0; c < NC; ++c) v[c] = total[r][c];
#pragma unroll
        for (int c = NC; c < P; ++c) v[c] = 0.0f;
        const float sum = s26ts::tsum<P>(v, lane);
        const int c = s26ts::tsum_token<P>(lane);
        if (lane == s26ts::tsum_lane<P>(c) && c < NC) {
            yp[static_cast<std::size_t>(c) * n_out_cur + (row_base + r)] = sum;
        }
    }
#endif
}

#define STRATA_RDNA_AS1 __attribute__((address_space(1)))
typedef uint32_t rdna_u32x4_a16 __attribute__((ext_vector_type(4), aligned(16)));
typedef uint32_t rdna_u32x2_a8 __attribute__((ext_vector_type(2), aligned(8)));
typedef int rdna_i32x4_a4 __attribute__((ext_vector_type(4), aligned(4)));

__device__ __forceinline__ int rdna_rfl_i32(int v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

__device__ __forceinline__ const uint8_t* rdna_rfl_ptr(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(p);
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(addr)));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(addr >> 32)));
    return reinterpret_cast<const uint8_t*>((static_cast<std::uintptr_t>(hi) << 32) | lo);
#else
    return p;
#endif
}

__device__ __forceinline__ const STRATA_RDNA_AS1 uint8_t* rdna_to_as1(const uint8_t* p) {
    return (const STRATA_RDNA_AS1 uint8_t*) (std::uintptr_t) p;
}

template <bool NT>
__device__ __forceinline__ uint32_t rdna_as1_ld_u32(const STRATA_RDNA_AS1 uint32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
#else
    return *p;
#endif
}

template <bool NT>
__device__ __forceinline__ int rdna_as1_ld_i32(const STRATA_RDNA_AS1 int* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (NT) {
        return static_cast<int>(__builtin_nontemporal_load(reinterpret_cast<const STRATA_RDNA_AS1 uint32_t*>(p)));
    } else {
        return *p;
    }
#else
    return *p;
#endif
}

template <bool NT>
__device__ __forceinline__ uint16_t rdna_as1_ld_u16(const STRATA_RDNA_AS1 uint16_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
#else
    return *p;
#endif
}

template <bool NT>
__device__ __forceinline__ rdna_u32x4_a16 rdna_as1_ld_u32x4(const STRATA_RDNA_AS1 rdna_u32x4_a16* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
#else
    return *p;
#endif
}

template <bool NT>
__device__ __forceinline__ rdna_u32x2_a8 rdna_as1_ld_u32x2(const STRATA_RDNA_AS1 rdna_u32x2_a8* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint32_t rdna_alignbyte2(uint32_t hi, uint32_t lo) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_alignbyte(hi, lo, 2);
#else
    return (lo >> 16) | (hi << 16);
#endif
}

__device__ __forceinline__ float rdna_ds_low2float(uint32_t ds_raw) {
    half2 h;
    __builtin_memcpy(&h, &ds_raw, sizeof(h));
    return __low2float(h);
}

__device__ __forceinline__ void rdna_stage_q8_flat(
        const Q81* __restrict__ x, int total_q8, int* __restrict__ s_qs, float* __restrict__ s_d8) {
    const int tid = static_cast<int>(threadIdx.x);
    const STRATA_RDNA_AS1 uint32_t* xp = reinterpret_cast<const STRATA_RDNA_AS1 uint32_t*>(
        rdna_to_as1(rdna_rfl_ptr(reinterpret_cast<const uint8_t*>(x))));
    const int total_dw = total_q8 * 9;
    const int n_full = total_dw >> 8;
    const int rem_dw = total_dw & 255;

    int idx = tid / 9;
    int f = tid - idx * 9;

    int it = 0;
#pragma unroll 1
    for (; it + 8 <= n_full; it += 8) {
        uint32_t raw[8];
        const int base_dw = it * 256 + tid;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            raw[b] = xp[base_dw + b * 256];
        }
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (f == 0) {
                s_d8[idx] = rdna_ds_low2float(raw[b]);
            } else {
                s_qs[idx * 8 + (f - 1)] = static_cast<int>(raw[b]);
            }
            idx += 28;
            f += 4;
            if (f >= 9) { f -= 9; ++idx; }
        }
    }

    const int rem_full = n_full - it;
    if (rem_full > 0 || rem_dw > 0) {
        uint32_t tail_raw[8] = {};
        const int tail_base = it * 256 + tid;
        const bool has_tail = (tid < rem_dw);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < rem_full || (b == rem_full && has_tail)) {
                tail_raw[b] = xp[tail_base + b * 256];
            }
        }
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < rem_full || (b == rem_full && has_tail)) {
                if (f == 0) {
                    s_d8[idx] = rdna_ds_low2float(tail_raw[b]);
                } else {
                    s_qs[idx * 8 + (f - 1)] = static_cast<int>(tail_raw[b]);
                }
                idx += 28;
                f += 4;
                if (f >= 9) { f -= 9; ++idx; }
            }
        }
    }
}

struct Q4ExactDec {
    int v0, v1;
    uint32_t scm01;
    float d, m;
};

template <bool NT = false>
__device__ __forceinline__ Q4ExactDec load_q4_exact_dec(
        const STRATA_RDNA_AS1 uint8_t* b, int bq8_offset, int qi, int jm, uint32_t hi) {
    const rdna_u32x4_a16 hdr = rdna_as1_ld_u32x4<NT>(reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x4_a16*>(b));
    const STRATA_RDNA_AS1 int* ql = reinterpret_cast<const STRATA_RDNA_AS1 int*>(b + 16 + 16 * bq8_offset + 4 * qi);
    Q4ExactDec r;
    r.v0 = rdna_as1_ld_i32<NT>(ql);
    r.v1 = rdna_as1_ld_i32<NT>(ql + 4);
    const uint32_t s0 = (hdr.y >> (16 * jm)) & 0xffffu;
    const uint32_t s2 = (hdr.z >> (16 * jm)) & 0xffffu;
    const uint32_t s4 = (hdr.w >> (16 * jm)) & 0xffffu;
    const uint16_t aux0 = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    const uint16_t aux1 = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
    r.scm01 = static_cast<uint32_t>(aux0) | (static_cast<uint32_t>(aux1) << 16);
    half2 dm_h;
    const uint32_t hdr_x = hdr.x;
    __builtin_memcpy(&dm_h, &hdr_x, 4);
    const float2 dmf = __half22float2(dm_h);
    r.d = dmf.x;
    r.m = dmf.y;
    return r;
}

// Bit-exact single-pass multi-column LDS Q4_K Wave32 kernel (NC=1..8, R=2 default).
// Stages raw x_q8_1 (int4 + half2) and precomputes s_dot2 (dp4a(0x01010101, u, 0)) once in LDS across 8 warps x R
// rows, reads Q4KBlock headers via 16B global_load_dwordx4, and reduces NC columns with MSB-first s26ts::tsum.
template <int NC, int R = 2, int BPR_KIND = 0, bool NT = false>
__global__ void __launch_bounds__(256) rdna_q4k_exact_lds_kernel(
        const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y,
        int n_in, int n_out, const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) w2; (void) y2; (void) n_out2;
    return;
#else
    static_assert(NC >= 1 && NC <= 8, "rdna_q4k_exact_lds_kernel supports NC=1..8");
    static_assert(R == 1 || R == 2, "rdna_q4k_exact_lds_kernel supports R=1 or 2");
    constexpr int kBB_Q4K = 144;
    extern __shared__ int4 s_buf[];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const unsigned blocks_w1 = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R));
    const bool in_w2 = (w2 != nullptr) && (blockIdx.x >= blocks_w1);
    const uint8_t* wp = rdna_rfl_ptr(in_w2 ? w2 : w);
    float* yp = reinterpret_cast<float*>(const_cast<uint8_t*>(
        rdna_rfl_ptr(reinterpret_cast<const uint8_t*>(in_w2 ? y2 : y))));
    const int n_out_cur = rdna_rfl_i32(in_w2 ? n_out2 : n_out);
    const int blk_idx = in_w2 ? static_cast<int>(blockIdx.x - blocks_w1) : static_cast<int>(blockIdx.x);
    const int row_base = rdna_rfl_i32((blk_idx * 8 + wave) * R);
    constexpr int kNsbCt = (BPR_KIND == 2) ? 2 : (BPR_KIND == 8 ? 8 : (BPR_KIND == 16 ? 16 : 0));
    const int nsb = (BPR_KIND != 0) ? kNsbCt : (n_in / QK);
    const int xs = nsb * 8;

    int* s_qs = reinterpret_cast<int*>(s_buf);
    float* s_d8 = reinterpret_cast<float*>(s_qs + NC * xs * 8);
    int16_t* s_dot2 = reinterpret_cast<int16_t*>(s_d8 + NC * xs);
    const int q_t = tid & 7;
    const int total_q8 = NC * xs;
    for (int base = 0; base < total_q8; base += 32) {
        const int idx = base + (tid >> 3);
        int qv = 0;
        if (idx < total_q8) {
            const Q81* src = x + idx;
            qv = reinterpret_cast<const int*>(src->qs)[q_t];
            s_qs[idx * 8 + q_t] = qv;
            if (q_t == 0) s_d8[idx] = __low2float(src->ds);
        }
        const int d2_part = STRATA_DP4A(0x01010101, qv, 0);
        const int d2_other = __shfl_xor_sync(0xffffffffu, d2_part, 4, 32);
        if (idx < total_q8 && q_t < 4) {
            s_dot2[idx * 4 + q_t] = static_cast<int16_t>(d2_part + d2_other);
        }
    }
    __syncthreads();

    if (row_base >= n_out_cur) return;

    const int l_half = lane >> 4;
    const int bq8_offset = 2 * ((lane & 15) >> 2);
    const int qi = lane & 3;
    const int sj = bq8_offset >> 1;
    const int jm = sj & 1;
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(sj >= 2));

    bool valid[R];
    const STRATA_RDNA_AS1 uint8_t* wr[R];
    float total[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row_base + r;
        valid[r] = row < n_out_cur;
        wr[r] = rdna_to_as1(rdna_rfl_ptr(wp + static_cast<std::size_t>(valid[r] ? row : 0) * nsb * kBB_Q4K));
#pragma unroll
        for (int c = 0; c < NC; ++c) total[r][c] = 0.0f;
    }

    auto eval_kbx = [&](int kbx, float (&dst)[R][NC], bool assign_init) {
        Q4ExactDec wd[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (valid[r]) {
                wd[r] = load_q4_exact_dec<NT>(wr[r] + static_cast<std::size_t>(kbx) * kBB_Q4K, bq8_offset, qi, jm, hi);
            }
        }
        const int q8_base = kbx * 8 + bq8_offset;
#pragma unroll 2
        for (int c = 0; c < NC; ++c) {
            const int idx0 = c * xs + q8_base;
            const int q0l = s_qs[idx0 * 8 + qi];
            const int q0h = s_qs[idx0 * 8 + qi + 4];
            const int q1l = s_qs[(idx0 + 1) * 8 + qi];
            const int q1h = s_qs[(idx0 + 1) * 8 + qi + 4];
            const float d8_0 = s_d8[idx0];
            const float d8_1 = s_d8[idx0 + 1];
            const int dot2_0 = static_cast<int>(s_dot2[idx0 * 4 + qi]);
            const int dot2_1 = static_cast<int>(s_dot2[(idx0 + 1) * 4 + qi]);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (valid[r]) {
                    const int v0_lo = wd[r].v0 & 0x0f0f0f0f;
                    const int v1_lo = wd[r].v1 & 0x0f0f0f0f;
                    const int v0_hi = (wd[r].v0 >> 4) & 0x0f0f0f0f;
                    const int v1_hi = (wd[r].v1 >> 4) & 0x0f0f0f0f;
                    const int sc0 = static_cast<int>(wd[r].scm01 & 0xffu);
                    const int sc1 = static_cast<int>((wd[r].scm01 >> 8) & 0xffu);
                    const int m0  = static_cast<int>((wd[r].scm01 >> 16) & 0xffu);
                    const int m1  = static_cast<int>(wd[r].scm01 >> 24);
                    const int dot1_0 = STRATA_DP4A(v1_lo, q0h, STRATA_DP4A(v0_lo, q0l, 0));
                    const int dot1_1 = STRATA_DP4A(v1_hi, q1h, STRATA_DP4A(v0_hi, q1l, 0));
                    float sumf_d = fmaf(d8_0, static_cast<float>(__mul24(dot1_0, sc0)), 0.0f);
                    float sumf_m = fmaf(d8_0, static_cast<float>(__mul24(dot2_0, m0)),  0.0f);
                    sumf_d       = fmaf(d8_1, static_cast<float>(__mul24(dot1_1, sc1)), sumf_d);
                    sumf_m       = fmaf(d8_1, static_cast<float>(__mul24(dot2_1, m1)),  sumf_m);
                    const float term = wd[r].d * sumf_d - wd[r].m * sumf_m;
                    dst[r][c] = assign_init ? term : (dst[r][c] + term);
                }
            }
        }
    };

    if constexpr (BPR_KIND == 2) {
        eval_kbx(l_half, total, true);
    } else if constexpr (BPR_KIND == 8) {
#pragma unroll 1
        for (int vw = 0; vw < 4; ++vw) {
            eval_kbx(2 * vw + l_half, total, vw == 0);
        }
    } else if constexpr (BPR_KIND == 16) {
#pragma unroll 1
        for (int vw = 0; vw < 4; ++vw) {
            float s[R][NC];
            eval_kbx(2 * vw + l_half, s, true);
            eval_kbx(2 * vw + l_half + 8, s, false);
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    total[r][c] = (vw == 0) ? s[r][c] : (total[r][c] + s[r][c]);
                }
        }
    } else {
#pragma unroll 1
        for (int vw = 0; vw < 4; ++vw) {
            float s[R][NC];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NC; ++c) s[r][c] = 0.0f;
#pragma unroll 1
            for (int kbx = 2 * vw + l_half; kbx < nsb; kbx += 8) {
                eval_kbx(kbx, s, false);
            }
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NC; ++c) total[r][c] = (vw == 0) ? s[r][c] : (total[r][c] + s[r][c]);
        }
    }

    constexpr int P = s26ts::pow2_ceil(NC);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (!valid[r]) continue;
        float v[P];
#pragma unroll
        for (int c = 0; c < NC; ++c) v[c] = total[r][c];
#pragma unroll
        for (int c = NC; c < P; ++c) v[c] = 0.0f;
        const float sum = s26ts::tsum<P>(v, lane);
        const int c = s26ts::tsum_token<P>(lane);
        if (lane == s26ts::tsum_lane<P>(c) && c < NC) {
            yp[static_cast<std::size_t>(c) * n_out_cur + (row_base + r)] = sum;
        }
    }
#endif
}

// Stride matching verify_kernels.hpp kNonfiniteBlocks = 16 so out_nonfinite matches Verifier::note_nonfinite.
constexpr int kHeadNfStride = 16;

__device__ __forceinline__ unsigned long long head_argmax_pack_key(uint32_t bits, int row) {
    // Reject NaN ((bits & 0x7fffffffu) > 0x7f800000u) and -inf (bits == 0xff800000u),
    // matching argmax_rows_kernel (`s > -inf`, NaN never picked).
    if ((bits & 0x7fffffffu) > 0x7f800000u || bits == 0xff800000u) return 0ULL;
    // Canonicalize -0.0f to +0.0f so ties pick strictly the lowest row index.
    if ((bits & 0x7fffffffu) == 0u) bits = 0u;
    const uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<unsigned long long>(ord) << 32) |
           static_cast<unsigned long long>(~static_cast<uint32_t>(row));
}

__device__ __forceinline__ unsigned long long head_shfl_xor_u64(unsigned long long v, int off) {
    const uint32_t lo = static_cast<uint32_t>(v & 0xffffffffULL);
    const uint32_t hi = static_cast<uint32_t>(v >> 32);
    const uint32_t rlo = __shfl_xor_sync(0xffffffffu, lo, off);
    const uint32_t rhi = __shfl_xor_sync(0xffffffffu, hi, off);
    return (static_cast<unsigned long long>(rhi) << 32) | static_cast<unsigned long long>(rlo);
}

// Fused Stage-1 Q6_K LM head GEMV + CTA argmax + nonfinite (n_in == 2048, NT = true, static LDS -> dyn_lds = 0).
template <int NC, int R>
__global__ void __launch_bounds__(256) rdna_q6k_lds_head_argmax_kernel(
        const uint8_t* __restrict__ w, const Q81* __restrict__ x, uint32_t* __restrict__ out_nonfinite,
        unsigned long long* __restrict__ scratch_u64, int n_out) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) w; (void) x; (void) out_nonfinite; (void) scratch_u64; (void) n_out;
    return;
#else
    static_assert(NC >= 1 && NC <= 8, "rdna_q6k_lds_head_argmax_kernel supports NC=1..8");
    static_assert(R == 1 || R == 2, "rdna_q6k_lds_head_argmax_kernel supports R=1 or 2");
    constexpr int kNsb = 8;
    constexpr int kXs = 64;
    __shared__ alignas(16) int s_qs[NC * kNsb * 64];
    __shared__ float s_d8[NC * kNsb * 8];
    __shared__ unsigned long long s_cand[NC][8];
    __shared__ uint32_t s_nf_mask;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int row_base = (static_cast<int>(blockIdx.x) * 8 + wave) * R;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;

    if (tid == 0) s_nf_mask = 0u;
    const int q_t = tid & 3;
    constexpr int total_q8 = kNsb * NC * 8;
    for (int idx = tid >> 2; idx < total_q8; idx += 64) {
        const int sb_off = idx / (NC * 8);
        const int rem = idx - sb_off * (NC * 8);
        const int c = rem >> 3;
        const int xb_i = rem & 7;
        const Q81* src = x + static_cast<std::size_t>(c) * kXs + static_cast<std::size_t>(sb_off) * 8 + xb_i;
        const int* qp = reinterpret_cast<const int*>(src->qs);
        int* dst_q = s_qs + idx * 8;
        dst_q[q_t]     = qp[q_t];
        dst_q[q_t + 4] = qp[q_t + 4];
        if (q_t == 0) s_d8[idx] = __low2float(src->ds);
    }
    __syncthreads();

    bool valid[R];
    const uint8_t* wr[R];
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row_base + r;
        valid[r] = row < n_out;
        wr[r] = w + static_cast<std::size_t>(valid[r] ? row : 0) * kNsb * BB_Q6K;
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    }

#pragma unroll 2
    for (int sb = 0; sb < kNsb; ++sb) {
        uint32_t l0[R], l1[R], h0[R], h1[R];
        int w0[R], w1[R];
        float ds[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (valid[r]) {
                const uint8_t* b = wr[r] + static_cast<std::size_t>(sb) * BB_Q6K;
                const uint2 lv = ld64_b2<true>(b + ql_off);
                const uint2 hv = ld64_b2<true>(b + qh_off);
                l0[r] = lv.x; l1[r] = lv.y;
                h0[r] = hv.x; h1[r] = hv.y;
                const int sc = nt_ld_s8<true>(reinterpret_cast<const int8_t*>(b + sc_off));
                const float d = __half2float(__ushort_as_half(nt_ld16<true>(reinterpret_cast<const uint16_t*>(b + 208))));
                ds[r] = d * static_cast<float>(sc);
            } else {
                l0[r] = 0u; l1[r] = 0u; h0[r] = 0u; h1[r] = 0u; ds[r] = 0.0f;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t lo0 = (l0[r] >> ns) & 0x0f0f0f0fu, lo1 = (l1[r] >> ns) & 0x0f0f0f0fu;
            const uint32_t hi0 = ((h0[r] >> hs) & 0x03030303u) << 4, hi1 = ((h1[r] >> hs) & 0x03030303u) << 4;
            w0[r] = static_cast<int>(((lo0 | hi0) + 0x60606060u) ^ 0x80808080u);
            w1[r] = static_cast<int>(((lo1 | hi1) + 0x60606060u) ^ 0x80808080u);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int idx_base = (sb * NC + c) * 8 + xb;
            const int2 q2 = *reinterpret_cast<const int2*>(s_qs + idx_base * 8 + xi);
            const float d8 = s_d8[idx_base];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int s = dot4_s8(w0[r], q2.x, 0);
                s = dot4_s8(w1[r], q2.y, s);
                acc[r][c] = fmaf(ds[r] * d8, static_cast<float>(s), acc[r][c]);
            }
        }
    }

    uint32_t local_nf = 0u;
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wsum32(acc[r][c]);
            if (lane == 0) {
                unsigned long long cand = 0ULL;
                if (valid[r]) {
                    const uint32_t bits = __float_as_uint(v);
                    if ((bits & 0x7f800000u) == 0x7f800000u) local_nf |= (1u << c);
                    cand = head_argmax_pack_key(bits, row_base + r);
                }
                if (r == 0) s_cand[c][wave] = cand;
                else if (cand > s_cand[c][wave]) s_cand[c][wave] = cand;
            }
        }
    }
    if (lane == 0 && local_nf != 0u) atomicOr(&s_nf_mask, local_nf);
    __syncthreads();

    if (tid < 64) {
        const int c = tid >> 3;
        const int wv = tid & 7;
        unsigned long long bk = (c < NC) ? s_cand[c][wv] : 0ULL;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const unsigned long long o = head_shfl_xor_u64(bk, off);
            if (o > bk) bk = o;
        }
        if (wv == 0 && c < NC) {
            if (bk != 0ULL) atomicMax(&scratch_u64[c], bk);
            if (out_nonfinite != nullptr && ((s_nf_mask >> c) & 1u) != 0u) {
                atomicOr(&out_nonfinite[c * kHeadNfStride], 1u);
            }
        }
    }
#endif
}

// Bit-exact fused Stage-1 Q6_K LM head GEMV + CTA argmax + nonfinite (n_in == 2048, NT = true, static LDS -> dyn_lds = 0).
template <int NC, int R>
__global__ void __launch_bounds__(256) rdna_q6k_exact_lds_head_argmax_kernel(
        const uint8_t* __restrict__ w, const Q81* __restrict__ x, uint32_t* __restrict__ out_nonfinite,
        unsigned long long* __restrict__ scratch_u64, int n_out) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) w; (void) x; (void) out_nonfinite; (void) scratch_u64; (void) n_out;
    return;
#else
    static_assert(NC >= 1 && NC <= 8, "rdna_q6k_exact_lds_head_argmax_kernel supports NC=1..8");
    static_assert(R == 1 || R == 2, "rdna_q6k_exact_lds_head_argmax_kernel supports R=1 or 2");
    constexpr int kNsb = 8;
    constexpr int kXs = 64;
    __shared__ alignas(16) int s_qs[NC * kXs * 8];
    __shared__ float s_d8[NC * kXs];
    __shared__ unsigned long long s_cand[NC][8];
    __shared__ uint32_t s_nf_mask;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;

    if (tid == 0) s_nf_mask = 0u;
    const int q_t = tid & 7;
    constexpr int total_q8 = NC * kXs;
    for (int idx = tid >> 3; idx < total_q8; idx += 32) {
        const Q81* src = x + idx;
        s_qs[idx * 8 + q_t] = reinterpret_cast<const int*>(src->qs)[q_t];
        if (q_t == 0) s_d8[idx] = __low2float(src->ds);
    }
    if (tid < NC * 8) s_cand[tid >> 3][tid & 7] = 0ULL;
    __syncthreads();

    const int bq8_offset = 4 * (lane >> 4) + ((lane >> 3) & 1);
    const int qi = lane & 7;
    const int ql_off = 4 * lane;
    const int qh_off = 128 + 4 * (8 * (lane >> 4) + qi);
    const int sc_base = 192 + 8 * (lane >> 4);
    const int sc_byte = (lane >> 2) & 3;
    const int vh_shift = 2 * ((lane >> 3) & 1);

    constexpr int P = s26ts::pow2_ceil(NC);
    uint32_t local_nf = 0u;
    for (int blk = static_cast<int>(blockIdx.x); blk * 8 * R < n_out; blk += static_cast<int>(gridDim.x)) {
        const int row_base = (blk * 8 + wave) * R;
        bool valid[R];
        const uint8_t* wr[R];
        float total[R][NC];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row_base + r;
            valid[r] = row < n_out;
            wr[r] = w + static_cast<std::size_t>(valid[r] ? row : 0) * kNsb * BB_Q6K;
#pragma unroll
            for (int c = 0; c < NC; ++c) total[r][c] = 0.0f;
        }

        for (int vw = 0; vw < 4; ++vw) {
            Q6ExactDec w0[R], w1[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (valid[r]) {
                    w0[r] = load_q6_exact_dec<true>(wr[r] + static_cast<std::size_t>(vw) * BB_Q6K,
                                                    ql_off, qh_off, sc_base, sc_byte, vh_shift);
                    w1[r] = load_q6_exact_dec<true>(wr[r] + static_cast<std::size_t>(vw + 4) * BB_Q6K,
                                                    ql_off, qh_off, sc_base, sc_byte, vh_shift);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int col_base = c * 64 + vw * 8 + bq8_offset;
                const int u0a = s_qs[col_base * 8 + qi];
                const int u1a = s_qs[(col_base + 2) * 8 + qi];
                const float d8a_0 = s_d8[col_base];
                const float d8a_1 = s_d8[col_base + 2];
                float s[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (valid[r]) {
                        const int dp0 = __mul24(STRATA_DP4A(w0[r].vi0, u0a, 0), w0[r].sc0);
                        const int dp1 = __mul24(STRATA_DP4A(w0[r].vi1, u1a, 0), w0[r].sc1);
                        float sumf = fmaf(d8a_0, static_cast<float>(dp0), 0.0f);
                        sumf = fmaf(d8a_1, static_cast<float>(dp1), sumf);
                        s[r] = fmaf(w0[r].d, sumf, 0.0f);
                    }
                }
                const int u0b = s_qs[(col_base + 32) * 8 + qi];
                const int u1b = s_qs[(col_base + 34) * 8 + qi];
                const float d8b_0 = s_d8[col_base + 32];
                const float d8b_1 = s_d8[col_base + 34];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (valid[r]) {
                        const int dp0 = __mul24(STRATA_DP4A(w1[r].vi0, u0b, 0), w1[r].sc0);
                        const int dp1 = __mul24(STRATA_DP4A(w1[r].vi1, u1b, 0), w1[r].sc1);
                        float sumf = fmaf(d8b_0, static_cast<float>(dp0), 0.0f);
                        sumf = fmaf(d8b_1, static_cast<float>(dp1), sumf);
                        s[r] = fmaf(w1[r].d, sumf, s[r]);
                        total[r][c] = (vw == 0) ? s[r] : (total[r][c] + s[r]);
                    }
                }
            }
        }

#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v[P];
#pragma unroll
            for (int c = 0; c < NC; ++c) v[c] = total[r][c];
#pragma unroll
            for (int c = NC; c < P; ++c) v[c] = 0.0f;
            const float sum = s26ts::tsum<P>(v, lane);
            const int c = s26ts::tsum_token<P>(lane);
            if (lane == s26ts::tsum_lane<P>(c) && c < NC) {
                unsigned long long cand = 0ULL;
                if (valid[r]) {
                    const uint32_t bits = __float_as_uint(sum);
                    if ((bits & 0x7f800000u) == 0x7f800000u) local_nf |= (1u << c);
                    cand = head_argmax_pack_key(bits, row_base + r);
                }
                if (cand > s_cand[c][wave]) s_cand[c][wave] = cand;
            }
        }
    }
    if (local_nf != 0u) atomicOr(&s_nf_mask, local_nf);
    __syncthreads();

    if (tid < 64) {
        const int c = tid >> 3;
        const int wv = tid & 7;
        unsigned long long bk = (c < NC) ? s_cand[c][wv] : 0ULL;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const unsigned long long o = head_shfl_xor_u64(bk, off);
            if (o > bk) bk = o;
        }
        if (wv == 0 && c < NC) {
            if (bk != 0ULL && bk > *reinterpret_cast<const volatile unsigned long long*>(&scratch_u64[c])) {
                atomicMax(&scratch_u64[c], bk);
            }
            if (out_nonfinite != nullptr && ((s_nf_mask >> c) & 1u) != 0u) {
                atomicOr(&out_nonfinite[c * kHeadNfStride], 1u);
            }
        }
    }
#endif
}

// ---- STRATA_RDNA_MMVQ_V2=1: gfx1030 Wave32 20x-MLP Q6_K + Coalesced Flat Q8_1 Prologue + Q4_K Double-Buffered V2 ----
template <bool ODD2>
struct Q6RawW;

template <>
struct Q6RawW<false> {
    uint32_t vl, vh, sc0_w, sc1_w;
    uint16_t d16;
};

template <>
struct Q6RawW<true> {
    uint32_t l0, l1, h0, h1, s0, s1, s2, d32;
};

template <bool NT, bool ODD2>
__device__ __forceinline__ Q6RawW<ODD2> load_q6_raw_t(
        const STRATA_RDNA_AS1 uint8_t* b, int ql_off, int qh_off, int sc_base) {
    Q6RawW<ODD2> r;
    if constexpr (!ODD2) {
        r.vl    = rdna_as1_ld_u32<NT>(reinterpret_cast<const STRATA_RDNA_AS1 uint32_t*>(b + ql_off));
        r.vh    = rdna_as1_ld_u32<NT>(reinterpret_cast<const STRATA_RDNA_AS1 uint32_t*>(b + qh_off));
        r.sc0_w = rdna_as1_ld_u32<NT>(reinterpret_cast<const STRATA_RDNA_AS1 uint32_t*>(b + sc_base));
        r.sc1_w = rdna_as1_ld_u32<NT>(reinterpret_cast<const STRATA_RDNA_AS1 uint32_t*>(b + sc_base + 4));
        r.d16   = rdna_as1_ld_u16<NT>(reinterpret_cast<const STRATA_RDNA_AS1 uint16_t*>(b + 208));
    } else {
        r.l0  = rdna_as1_ld_u32<NT>(reinterpret_cast<const STRATA_RDNA_AS1 uint32_t*>(b + ql_off - 2));
        r.l1  = rdna_as1_ld_u32<NT>(reinterpret_cast<const STRATA_RDNA_AS1 uint32_t*>(b + ql_off + 2));
        r.h0  = rdna_as1_ld_u32<NT>(reinterpret_cast<const STRATA_RDNA_AS1 uint32_t*>(b + qh_off - 2));
        r.h1  = rdna_as1_ld_u32<NT>(reinterpret_cast<const STRATA_RDNA_AS1 uint32_t*>(b + qh_off + 2));
        r.s0  = rdna_as1_ld_u32<NT>(reinterpret_cast<const STRATA_RDNA_AS1 uint32_t*>(b + sc_base - 2));
        r.s1  = rdna_as1_ld_u32<NT>(reinterpret_cast<const STRATA_RDNA_AS1 uint32_t*>(b + sc_base + 2));
        r.s2  = rdna_as1_ld_u32<NT>(reinterpret_cast<const STRATA_RDNA_AS1 uint32_t*>(b + sc_base + 6));
        r.d32 = rdna_as1_ld_u32<NT>(reinterpret_cast<const STRATA_RDNA_AS1 uint32_t*>(b + 206));
    }
    return r;
}

template <bool ODD2>
__device__ __forceinline__ Q6ExactDec decode_q6_raw_t(const Q6RawW<ODD2>& w, int sc_byte, int vh_shift) {
    uint32_t vl, vh_raw, sc0_w, sc1_w;
    uint16_t d_bits;
    if constexpr (!ODD2) {
        vl     = w.vl;
        vh_raw = w.vh;
        sc0_w  = w.sc0_w;
        sc1_w  = w.sc1_w;
        d_bits = w.d16;
    } else {
        vl     = rdna_alignbyte2(w.l1, w.l0);
        vh_raw = rdna_alignbyte2(w.h1, w.h0);
        sc0_w  = rdna_alignbyte2(w.s1, w.s0);
        sc1_w  = rdna_alignbyte2(w.s2, w.s1);
        d_bits = static_cast<uint16_t>(w.d32 >> 16);
    }
    const uint32_t vh = vh_raw >> vh_shift;
    Q6ExactDec r;
    r.vi0 = sub32_bytes_fast((vl & 0x0f0f0f0fu) | ((vh << 4) & 0x30303030u));
    r.vi1 = sub32_bytes_fast(((vl >> 4) & 0x0f0f0f0fu) | (vh & 0x30303030u));
    r.sc0 = static_cast<int>(static_cast<int8_t>((sc0_w >> (8 * sc_byte)) & 0xffu));
    r.sc1 = static_cast<int>(static_cast<int8_t>((sc1_w >> (8 * sc_byte)) & 0xffu));
    r.d   = __half2float(__ushort_as_half(d_bits));
    return r;
}

// V2 Q6_K exact LDS kernel: requires (n_in % 512 == 0) and 4B-aligned w/w2 so block parity ODD2 == (kbx & 1).
template <int NC, int R, bool NT, bool BPR8 = false>
__global__ void __launch_bounds__(256, (NC <= 4 || R == 1) ? 4 : 3) rdna_q6k_exact_lds_v2_kernel(
        const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y,
        int n_in, int n_out, const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) w2; (void) y2; (void) n_out2;
    return;
#else
    static_assert(NC >= 1 && NC <= 8, "rdna_q6k_exact_lds_v2_kernel supports NC=1..8");
    static_assert(R == 1 || R == 2, "rdna_q6k_exact_lds_v2_kernel supports R=1 or 2");
    extern __shared__ int4 s_buf[];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const unsigned blocks_w1 = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R));
    const bool in_w2 = (w2 != nullptr) && (blockIdx.x >= blocks_w1);
    const uint8_t* wp = rdna_rfl_ptr(in_w2 ? w2 : w);
    float* yp = reinterpret_cast<float*>(const_cast<uint8_t*>(
        rdna_rfl_ptr(reinterpret_cast<const uint8_t*>(in_w2 ? y2 : y))));
    const int n_out_cur = rdna_rfl_i32(in_w2 ? n_out2 : n_out);
    const int blk_idx = rdna_rfl_i32(in_w2 ? static_cast<int>(blockIdx.x - blocks_w1) : static_cast<int>(blockIdx.x));
    const int row_base = rdna_rfl_i32((blk_idx * 8 + wave) * R);
    const int nsb = BPR8 ? 8 : (n_in / QK);
    const int xs = nsb * 8;

    int* s_qs = reinterpret_cast<int*>(s_buf);
    float* s_d8 = reinterpret_cast<float*>(s_qs + NC * xs * 8);
    rdna_stage_q8_flat(x, NC * xs, s_qs, s_d8);
    __syncthreads();

    if (row_base >= n_out_cur) return;

    const int bq8_offset = 4 * (lane >> 4) + ((lane >> 3) & 1);
    const int qi = lane & 7;
    const int ql_off = 4 * lane;
    const int qh_off = 128 + 4 * (8 * (lane >> 4) + qi);
    const int sc_base = 192 + 8 * (lane >> 4);
    const int sc_byte = (lane >> 2) & 3;
    const int vh_shift = 2 * ((lane >> 3) & 1);

    auto run_rows = [&](auto all_valid_tag) {
        constexpr bool ALL_VALID = decltype(all_valid_tag)::value;
        bool valid[R];
        const STRATA_RDNA_AS1 uint8_t* wr[R];
        float total[R][NC];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row_base + r;
            valid[r] = ALL_VALID ? true : (row < n_out_cur);
            const int safe_row = ALL_VALID ? row : (valid[r] ? row : 0);
            wr[r] = rdna_to_as1(rdna_rfl_ptr(wp + static_cast<std::size_t>(safe_row) * nsb * BB_Q6K));
#pragma unroll
            for (int c = 0; c < NC; ++c) total[r][c] = 0.0f;
        }

        if constexpr (BPR8) {
            auto eval_bpr8_step = [&](auto odd_tag, int vw, bool is_first_vw) {
                constexpr bool ODD2 = decltype(odd_tag)::value;
                if constexpr (NC <= 4 || R == 1) {
                    Q6RawW<ODD2> r0[R], r1[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if (ALL_VALID || valid[r]) {
                            r0[r] = load_q6_raw_t<NT, ODD2>(
                                wr[r] + static_cast<std::size_t>(vw) * BB_Q6K, ql_off, qh_off, sc_base);
                            r1[r] = load_q6_raw_t<NT, ODD2>(
                                wr[r] + static_cast<std::size_t>(vw + 4) * BB_Q6K, ql_off, qh_off, sc_base);
                        }
                    }
                    Q6ExactDec w0[R], w1[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if (ALL_VALID || valid[r]) {
                            w0[r] = decode_q6_raw_t<ODD2>(r0[r], sc_byte, vh_shift);
                            w1[r] = decode_q6_raw_t<ODD2>(r1[r], sc_byte, vh_shift);
                        }
                    }
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const int col_base = c * 64 + vw * 8 + bq8_offset;
                        const int u0a = s_qs[col_base * 8 + qi];
                        const int u1a = s_qs[(col_base + 2) * 8 + qi];
                        const float d8a_0 = s_d8[col_base];
                        const float d8a_1 = s_d8[col_base + 2];
                        float s[R];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            if (ALL_VALID || valid[r]) {
                                const int dp0 = __mul24(STRATA_DP4A(w0[r].vi0, u0a, 0), w0[r].sc0);
                                const int dp1 = __mul24(STRATA_DP4A(w0[r].vi1, u1a, 0), w0[r].sc1);
                                float sumf = fmaf(d8a_0, static_cast<float>(dp0), 0.0f);
                                sumf = fmaf(d8a_1, static_cast<float>(dp1), sumf);
                                s[r] = fmaf(w0[r].d, sumf, 0.0f);
                            }
                        }
                        const int u0b = s_qs[(col_base + 32) * 8 + qi];
                        const int u1b = s_qs[(col_base + 34) * 8 + qi];
                        const float d8b_0 = s_d8[col_base + 32];
                        const float d8b_1 = s_d8[col_base + 34];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            if (ALL_VALID || valid[r]) {
                                const int dp0 = __mul24(STRATA_DP4A(w1[r].vi0, u0b, 0), w1[r].sc0);
                                const int dp1 = __mul24(STRATA_DP4A(w1[r].vi1, u1b, 0), w1[r].sc1);
                                float sumf = fmaf(d8b_0, static_cast<float>(dp0), 0.0f);
                                sumf = fmaf(d8b_1, static_cast<float>(dp1), sumf);
                                s[r] = fmaf(w1[r].d, sumf, s[r]);
                                total[r][c] = is_first_vw ? s[r] : (total[r][c] + s[r]);
                            }
                        }
                    }
                } else {
                    Q6ExactDec w0[R], w1[R];
                    {
                        Q6RawW<ODD2> r0[R];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            if (ALL_VALID || valid[r]) {
                                r0[r] = load_q6_raw_t<NT, ODD2>(
                                    wr[r] + static_cast<std::size_t>(vw) * BB_Q6K, ql_off, qh_off, sc_base);
                            }
                        }
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            if (ALL_VALID || valid[r]) w0[r] = decode_q6_raw_t<ODD2>(r0[r], sc_byte, vh_shift);
                        }
                    }
                    {
                        Q6RawW<ODD2> r1[R];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            if (ALL_VALID || valid[r]) {
                                r1[r] = load_q6_raw_t<NT, ODD2>(
                                    wr[r] + static_cast<std::size_t>(vw + 4) * BB_Q6K, ql_off, qh_off, sc_base);
                            }
                        }
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            if (ALL_VALID || valid[r]) w1[r] = decode_q6_raw_t<ODD2>(r1[r], sc_byte, vh_shift);
                        }
                    }
#pragma unroll 2
                    for (int c = 0; c < NC; ++c) {
                        const int col_base = c * 64 + vw * 8 + bq8_offset;
                        const int u0a = s_qs[col_base * 8 + qi];
                        const int u1a = s_qs[(col_base + 2) * 8 + qi];
                        const float d8a_0 = s_d8[col_base];
                        const float d8a_1 = s_d8[col_base + 2];
                        float s[R];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            if (ALL_VALID || valid[r]) {
                                const int dp0 = __mul24(STRATA_DP4A(w0[r].vi0, u0a, 0), w0[r].sc0);
                                const int dp1 = __mul24(STRATA_DP4A(w0[r].vi1, u1a, 0), w0[r].sc1);
                                float sumf = fmaf(d8a_0, static_cast<float>(dp0), 0.0f);
                                sumf = fmaf(d8a_1, static_cast<float>(dp1), sumf);
                                s[r] = fmaf(w0[r].d, sumf, 0.0f);
                            }
                        }
                        const int u0b = s_qs[(col_base + 32) * 8 + qi];
                        const int u1b = s_qs[(col_base + 34) * 8 + qi];
                        const float d8b_0 = s_d8[col_base + 32];
                        const float d8b_1 = s_d8[col_base + 34];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            if (ALL_VALID || valid[r]) {
                                const int dp0 = __mul24(STRATA_DP4A(w1[r].vi0, u0b, 0), w1[r].sc0);
                                const int dp1 = __mul24(STRATA_DP4A(w1[r].vi1, u1b, 0), w1[r].sc1);
                                float sumf = fmaf(d8b_0, static_cast<float>(dp0), 0.0f);
                                sumf = fmaf(d8b_1, static_cast<float>(dp1), sumf);
                                s[r] = fmaf(w1[r].d, sumf, s[r]);
                                total[r][c] = is_first_vw ? s[r] : (total[r][c] + s[r]);
                            }
                        }
                    }
                }
            };
#pragma unroll 1
            for (int vw2 = 0; vw2 < 4; vw2 += 2) {
                eval_bpr8_step(std::integral_constant<bool, false>{}, vw2, vw2 == 0);
                eval_bpr8_step(std::integral_constant<bool, true>{}, vw2 + 1, false);
            }
        } else {
            auto eval_generic_vw = [&](auto odd_tag, int vw, bool is_first_vw) {
                constexpr bool ODD2 = decltype(odd_tag)::value;
                float s[R][NC];
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int c = 0; c < NC; ++c) s[r][c] = 0.0f;

                auto eval_decoded_kbx = [&](const Q6ExactDec (&wd)[R], int kbx) {
                    const int q8_base = kbx * 8 + bq8_offset;
#pragma unroll 2
                    for (int c = 0; c < NC; ++c) {
                        const int idx0 = c * xs + q8_base;
                        const int u0 = s_qs[idx0 * 8 + qi];
                        const int u1 = s_qs[(idx0 + 2) * 8 + qi];
                        const float d8_0 = s_d8[idx0];
                        const float d8_1 = s_d8[idx0 + 2];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            if (ALL_VALID || valid[r]) {
                                const int dp0 = __mul24(STRATA_DP4A(wd[r].vi0, u0, 0), wd[r].sc0);
                                const int dp1 = __mul24(STRATA_DP4A(wd[r].vi1, u1, 0), wd[r].sc1);
                                float sumf = fmaf(d8_0, static_cast<float>(dp0), 0.0f);
                                sumf = fmaf(d8_1, static_cast<float>(dp1), sumf);
                                s[r][c] = fmaf(wd[r].d, sumf, s[r][c]);
                            }
                        }
                    }
                };

                constexpr bool kQ6Dbuf = (!ODD2 || R == 1 || NC <= 2) && (NC <= 4 || R == 1);
                if constexpr (kQ6Dbuf) {
                    if (vw < nsb) {
                        Q6RawW<ODD2> ra[R], rb[R];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            if (ALL_VALID || valid[r]) {
                                ra[r] = load_q6_raw_t<NT, ODD2>(
                                    wr[r] + static_cast<std::size_t>(vw) * BB_Q6K, ql_off, qh_off, sc_base);
                            }
                        }
#pragma unroll 1
                        for (int kbx = vw; kbx < nsb; kbx += 8) {
                            const bool has_b = (kbx + 4) < nsb;
                            const bool has_n = (kbx + 8) < nsb;
                            if (has_b) {
#pragma unroll
                                for (int r = 0; r < R; ++r) {
                                    if (ALL_VALID || valid[r]) {
                                        rb[r] = load_q6_raw_t<NT, ODD2>(
                                            wr[r] + static_cast<std::size_t>(kbx + 4) * BB_Q6K, ql_off, qh_off, sc_base);
                                    }
                                }
                            }
                            Q6ExactDec wda[R];
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                if (ALL_VALID || valid[r]) wda[r] = decode_q6_raw_t<ODD2>(ra[r], sc_byte, vh_shift);
                            }
                            eval_decoded_kbx(wda, kbx);
                            if (has_n) {
#pragma unroll
                                for (int r = 0; r < R; ++r) {
                                    if (ALL_VALID || valid[r]) {
                                        ra[r] = load_q6_raw_t<NT, ODD2>(
                                            wr[r] + static_cast<std::size_t>(kbx + 8) * BB_Q6K, ql_off, qh_off, sc_base);
                                    }
                                }
                            }
                            if (has_b) {
                                Q6ExactDec wdb[R];
#pragma unroll
                                for (int r = 0; r < R; ++r) {
                                    if (ALL_VALID || valid[r]) wdb[r] = decode_q6_raw_t<ODD2>(rb[r], sc_byte, vh_shift);
                                }
                                eval_decoded_kbx(wdb, kbx + 4);
                            }
                        }
                    }
                } else {
#pragma unroll 1
                    for (int kbx = vw; kbx < nsb; kbx += 4) {
                        Q6RawW<ODD2> raw[R];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            if (ALL_VALID || valid[r]) {
                                raw[r] = load_q6_raw_t<NT, ODD2>(
                                    wr[r] + static_cast<std::size_t>(kbx) * BB_Q6K, ql_off, qh_off, sc_base);
                            }
                        }
                        Q6ExactDec wd[R];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            if (ALL_VALID || valid[r]) wd[r] = decode_q6_raw_t<ODD2>(raw[r], sc_byte, vh_shift);
                        }
                        eval_decoded_kbx(wd, kbx);
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        total[r][c] = is_first_vw ? s[r][c] : (total[r][c] + s[r][c]);
                    }
            };
#pragma unroll 1
            for (int vw2 = 0; vw2 < 4; vw2 += 2) {
                eval_generic_vw(std::integral_constant<bool, false>{}, vw2, vw2 == 0);
                eval_generic_vw(std::integral_constant<bool, true>{}, vw2 + 1, false);
            }
        }

        constexpr int P = s26ts::pow2_ceil(NC);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (!ALL_VALID && !valid[r]) continue;
            float v[P];
#pragma unroll
            for (int c = 0; c < NC; ++c) v[c] = total[r][c];
#pragma unroll
            for (int c = NC; c < P; ++c) v[c] = 0.0f;
            const float sum = s26ts::tsum<P>(v, lane);
            const int c = s26ts::tsum_token<P>(lane);
            if (lane == s26ts::tsum_lane<P>(c) && c < NC) {
                yp[static_cast<std::size_t>(c) * n_out_cur + (row_base + r)] = sum;
            }
        }
    };

    if (row_base + R <= n_out_cur) run_rows(std::integral_constant<bool, true>{});
    else                           run_rows(std::integral_constant<bool, false>{});
#endif
}

template <int NC, int R>
__global__ void __launch_bounds__(256, (NC <= 4 || R == 1) ? 4 : 3) rdna_q6k_exact_lds_head_argmax_v2_kernel(
        const uint8_t* __restrict__ w, const Q81* __restrict__ x, uint32_t* __restrict__ out_nonfinite,
        unsigned long long* __restrict__ scratch_u64, int n_out) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) w; (void) x; (void) out_nonfinite; (void) scratch_u64; (void) n_out;
    return;
#else
    static_assert(NC >= 1 && NC <= 8, "rdna_q6k_exact_lds_head_argmax_v2_kernel supports NC=1..8");
    static_assert(R == 1 || R == 2, "rdna_q6k_exact_lds_head_argmax_v2_kernel supports R=1 or 2");
    constexpr int kNsb = 8;
    constexpr int kXs = 64;
    __shared__ alignas(16) int s_qs[NC * kXs * 8];
    __shared__ float s_d8[NC * kXs];
    __shared__ unsigned long long s_cand[NC][8];
    __shared__ uint32_t s_nf_mask;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    if (tid == 0) s_nf_mask = 0u;
    if (tid < NC * 8) s_cand[tid >> 3][tid & 7] = 0ULL;
    rdna_stage_q8_flat(x, NC * kXs, s_qs, s_d8);
    __syncthreads();

    const int bq8_offset = 4 * (lane >> 4) + ((lane >> 3) & 1);
    const int qi = lane & 7;
    const int ql_off = 4 * lane;
    const int qh_off = 128 + 4 * (8 * (lane >> 4) + qi);
    const int sc_base = 192 + 8 * (lane >> 4);
    const int sc_byte = (lane >> 2) & 3;
    const int vh_shift = 2 * ((lane >> 3) & 1);

    constexpr int P = s26ts::pow2_ceil(NC);
    uint32_t local_nf = 0u;
    const uint8_t* w_base = rdna_rfl_ptr(w);

    for (int blk = static_cast<int>(blockIdx.x); blk * 8 * R < n_out; blk += static_cast<int>(gridDim.x)) {
        const int row_base = rdna_rfl_i32((blk * 8 + wave) * R);
        if (row_base >= n_out) break;

        auto eval_blk = [&](auto all_valid_tag) {
            constexpr bool ALL_VALID = decltype(all_valid_tag)::value;
            bool valid[R];
            const STRATA_RDNA_AS1 uint8_t* wr[R];
            float total[R][NC];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = row_base + r;
                valid[r] = ALL_VALID ? true : (row < n_out);
                const int safe_row = ALL_VALID ? row : (valid[r] ? row : 0);
                wr[r] = rdna_to_as1(rdna_rfl_ptr(w_base + static_cast<std::size_t>(safe_row) * kNsb * BB_Q6K));
#pragma unroll
                for (int c = 0; c < NC; ++c) total[r][c] = 0.0f;
            }

            auto eval_step = [&](auto odd_tag, int vw, bool is_first_vw) {
                constexpr bool ODD2 = decltype(odd_tag)::value;
                Q6ExactDec w0[R], w1[R];
                if constexpr (NC <= 4 || R == 1) {
                    Q6RawW<ODD2> r0[R], r1[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if (ALL_VALID || valid[r]) {
                            r0[r] = load_q6_raw_t<true, ODD2>(
                                wr[r] + static_cast<std::size_t>(vw) * BB_Q6K, ql_off, qh_off, sc_base);
                            r1[r] = load_q6_raw_t<true, ODD2>(
                                wr[r] + static_cast<std::size_t>(vw + 4) * BB_Q6K, ql_off, qh_off, sc_base);
                        }
                    }
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if (ALL_VALID || valid[r]) {
                            w0[r] = decode_q6_raw_t<ODD2>(r0[r], sc_byte, vh_shift);
                            w1[r] = decode_q6_raw_t<ODD2>(r1[r], sc_byte, vh_shift);
                        }
                    }
                } else {
                    {
                        Q6RawW<ODD2> r0[R];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            if (ALL_VALID || valid[r]) {
                                r0[r] = load_q6_raw_t<true, ODD2>(
                                    wr[r] + static_cast<std::size_t>(vw) * BB_Q6K, ql_off, qh_off, sc_base);
                            }
                        }
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            if (ALL_VALID || valid[r]) w0[r] = decode_q6_raw_t<ODD2>(r0[r], sc_byte, vh_shift);
                        }
                    }
                    {
                        Q6RawW<ODD2> r1[R];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            if (ALL_VALID || valid[r]) {
                                r1[r] = load_q6_raw_t<true, ODD2>(
                                    wr[r] + static_cast<std::size_t>(vw + 4) * BB_Q6K, ql_off, qh_off, sc_base);
                            }
                        }
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            if (ALL_VALID || valid[r]) w1[r] = decode_q6_raw_t<ODD2>(r1[r], sc_byte, vh_shift);
                        }
                    }
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const int col_base = c * 64 + vw * 8 + bq8_offset;
                    const int u0a = s_qs[col_base * 8 + qi];
                    const int u1a = s_qs[(col_base + 2) * 8 + qi];
                    const float d8a_0 = s_d8[col_base];
                    const float d8a_1 = s_d8[col_base + 2];
                    float s[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if (ALL_VALID || valid[r]) {
                            const int dp0 = __mul24(STRATA_DP4A(w0[r].vi0, u0a, 0), w0[r].sc0);
                            const int dp1 = __mul24(STRATA_DP4A(w0[r].vi1, u1a, 0), w0[r].sc1);
                            float sumf = fmaf(d8a_0, static_cast<float>(dp0), 0.0f);
                            sumf = fmaf(d8a_1, static_cast<float>(dp1), sumf);
                            s[r] = fmaf(w0[r].d, sumf, 0.0f);
                        }
                    }
                    const int u0b = s_qs[(col_base + 32) * 8 + qi];
                    const int u1b = s_qs[(col_base + 34) * 8 + qi];
                    const float d8b_0 = s_d8[col_base + 32];
                    const float d8b_1 = s_d8[col_base + 34];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if (ALL_VALID || valid[r]) {
                            const int dp0 = __mul24(STRATA_DP4A(w1[r].vi0, u0b, 0), w1[r].sc0);
                            const int dp1 = __mul24(STRATA_DP4A(w1[r].vi1, u1b, 0), w1[r].sc1);
                            float sumf = fmaf(d8b_0, static_cast<float>(dp0), 0.0f);
                            sumf = fmaf(d8b_1, static_cast<float>(dp1), sumf);
                            s[r] = fmaf(w1[r].d, sumf, s[r]);
                            total[r][c] = is_first_vw ? s[r] : (total[r][c] + s[r]);
                        }
                    }
                }
            };
#pragma unroll 1
            for (int vw2 = 0; vw2 < 4; vw2 += 2) {
                eval_step(std::integral_constant<bool, false>{}, vw2, vw2 == 0);
                eval_step(std::integral_constant<bool, true>{}, vw2 + 1, false);
            }

#pragma unroll
            for (int r = 0; r < R; ++r) {
                float v[P];
#pragma unroll
                for (int c = 0; c < NC; ++c) v[c] = total[r][c];
#pragma unroll
                for (int c = NC; c < P; ++c) v[c] = 0.0f;
                const float sum = s26ts::tsum<P>(v, lane);
                const int c = s26ts::tsum_token<P>(lane);
                if (lane == s26ts::tsum_lane<P>(c) && c < NC) {
                    unsigned long long cand = 0ULL;
                    if (ALL_VALID || valid[r]) {
                        const uint32_t bits = __float_as_uint(sum);
                        if ((bits & 0x7f800000u) == 0x7f800000u) local_nf |= (1u << c);
                        cand = head_argmax_pack_key(bits, row_base + r);
                    }
                    if (cand > s_cand[c][wave]) s_cand[c][wave] = cand;
                }
            }
        };

        if (row_base + R <= n_out) eval_blk(std::integral_constant<bool, true>{});
        else                       eval_blk(std::integral_constant<bool, false>{});
    }
    if (local_nf != 0u) atomicOr(&s_nf_mask, local_nf);
    __syncthreads();

    if (tid < 64) {
        const int c = tid >> 3;
        const int wv = tid & 7;
        unsigned long long bk = (c < NC) ? s_cand[c][wv] : 0ULL;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const unsigned long long o = head_shfl_xor_u64(bk, off);
            if (o > bk) bk = o;
        }
        if (wv == 0 && c < NC) {
            if (bk != 0ULL && bk > *reinterpret_cast<const volatile unsigned long long*>(&scratch_u64[c])) {
                atomicMax(&scratch_u64[c], bk);
            }
            if (out_nonfinite != nullptr && ((s_nf_mask >> c) & 1u) != 0u) {
                atomicOr(&out_nonfinite[c * kHeadNfStride], 1u);
            }
        }
    }
#endif
}

struct Q4RawW {
    rdna_u32x4_a16 hdr;
    int v0, v1;
};

template <bool NT>
__device__ __forceinline__ Q4RawW load_q4_raw_v2(
        const STRATA_RDNA_AS1 uint8_t* b, int bq8_offset, int qi) {
    Q4RawW r;
    r.hdr = rdna_as1_ld_u32x4<NT>(reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x4_a16*>(b));
    const STRATA_RDNA_AS1 int* ql = reinterpret_cast<const STRATA_RDNA_AS1 int*>(b + 16 + 16 * bq8_offset + 4 * qi);
    r.v0 = rdna_as1_ld_i32<NT>(ql);
    r.v1 = rdna_as1_ld_i32<NT>(ql + 4);
    return r;
}

__device__ __forceinline__ Q4ExactDec decode_q4_raw_v2(const Q4RawW& raw, int jm, uint32_t hi) {
    Q4ExactDec r;
    r.v0 = raw.v0;
    r.v1 = raw.v1;
    const uint32_t s0 = (raw.hdr.y >> (16 * jm)) & 0xffffu;
    const uint32_t s2 = (raw.hdr.z >> (16 * jm)) & 0xffffu;
    const uint32_t s4 = (raw.hdr.w >> (16 * jm)) & 0xffffu;
    const uint16_t aux0 = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    const uint16_t aux1 = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
    r.scm01 = static_cast<uint32_t>(aux0) | (static_cast<uint32_t>(aux1) << 16);
    half2 dm_h;
    const uint32_t hdr_x = raw.hdr.x;
    __builtin_memcpy(&dm_h, &hdr_x, 4);
    const float2 dmf = __half22float2(dm_h);
    r.d = dmf.x;
    r.m = dmf.y;
    return r;
}

template <int NC, int R = 2, int BPR_KIND = 0, bool NT = false>
__global__ void __launch_bounds__(256, (NC <= 4 || R == 1) ? 4 : 3) rdna_q4k_exact_lds_v2_kernel(
        const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y,
        int n_in, int n_out, const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) w2; (void) y2; (void) n_out2;
    return;
#else
    static_assert(NC >= 1 && NC <= 8, "rdna_q4k_exact_lds_v2_kernel supports NC=1..8");
    static_assert(R == 1 || R == 2, "rdna_q4k_exact_lds_v2_kernel supports R=1 or 2");
    constexpr int kBB_Q4K = 144;
    extern __shared__ int4 s_buf[];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const unsigned blocks_w1 = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R));
    const bool in_w2 = (w2 != nullptr) && (blockIdx.x >= blocks_w1);
    const uint8_t* wp = rdna_rfl_ptr(in_w2 ? w2 : w);
    float* yp = reinterpret_cast<float*>(const_cast<uint8_t*>(
        rdna_rfl_ptr(reinterpret_cast<const uint8_t*>(in_w2 ? y2 : y))));
    const int n_out_cur = rdna_rfl_i32(in_w2 ? n_out2 : n_out);
    const int blk_idx = rdna_rfl_i32(in_w2 ? static_cast<int>(blockIdx.x - blocks_w1) : static_cast<int>(blockIdx.x));
    const int row_base = rdna_rfl_i32((blk_idx * 8 + wave) * R);
    constexpr int kNsbCt = (BPR_KIND == 2) ? 2 : (BPR_KIND == 8 ? 8 : (BPR_KIND == 16 ? 16 : 0));
    const int nsb = (BPR_KIND != 0) ? kNsbCt : (n_in / QK);
    const int xs = nsb * 8;
    const int total_q8 = NC * xs;

    int* s_qs = reinterpret_cast<int*>(s_buf);
    float* s_d8 = reinterpret_cast<float*>(s_qs + total_q8 * 8);
    uint32_t* s_dot2_pk = reinterpret_cast<uint32_t*>(s_d8 + total_q8);

    rdna_stage_q8_flat(x, total_q8, s_qs, s_d8);
    __syncthreads();

    const int total_pairs_x4 = (total_q8 >> 1) * 4;
    for (int elem = tid; elem < total_pairs_x4; elem += 256) {
        const int p = elem >> 2;
        const int qi_loc = elem & 3;
        const int b0 = p * 16 + qi_loc;
        const int d0 = STRATA_DP4A(0x01010101, s_qs[b0 + 4], STRATA_DP4A(0x01010101, s_qs[b0], 0));
        const int d1 = STRATA_DP4A(0x01010101, s_qs[b0 + 12], STRATA_DP4A(0x01010101, s_qs[b0 + 8], 0));
        s_dot2_pk[elem] = static_cast<uint32_t>(static_cast<uint16_t>(d0)) |
                          (static_cast<uint32_t>(static_cast<uint16_t>(d1)) << 16);
    }
    __syncthreads();

    if (row_base >= n_out_cur) return;

    const int l_half = lane >> 4;
    const int j = lane & 15;
    const int bq8_offset = 2 * (j >> 2);
    const int qi = j & 3;
    const int sj = bq8_offset >> 1;
    const int jm = sj & 1;
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(sj >= 2));

    auto run_rows = [&](auto all_valid_tag) {
        constexpr bool ALL_VALID = decltype(all_valid_tag)::value;
        bool valid[R];
        const STRATA_RDNA_AS1 uint8_t* wr[R];
        float total[R][NC];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row_base + r;
            valid[r] = ALL_VALID ? true : (row < n_out_cur);
            const int safe_row = ALL_VALID ? row : (valid[r] ? row : 0);
            wr[r] = rdna_to_as1(rdna_rfl_ptr(wp + static_cast<std::size_t>(safe_row) * nsb * kBB_Q4K));
#pragma unroll
            for (int c = 0; c < NC; ++c) total[r][c] = 0.0f;
        }

        auto eval_raw = [&](const Q4RawW (&raw)[R], int kbx, float (&dst)[R][NC], bool assign_init) {
            Q4ExactDec wd[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (ALL_VALID || valid[r]) wd[r] = decode_q4_raw_v2(raw[r], jm, hi);
            }
            const int q8_base = kbx * 8 + bq8_offset;
#pragma unroll 2
            for (int c = 0; c < NC; ++c) {
                const int idx0 = c * xs + q8_base;
                const int q0l = s_qs[idx0 * 8 + qi];
                const int q0h = s_qs[idx0 * 8 + qi + 4];
                const int q1l = s_qs[(idx0 + 1) * 8 + qi];
                const int q1h = s_qs[(idx0 + 1) * 8 + qi + 4];
                const float2 d8_f2 = *reinterpret_cast<const float2*>(&s_d8[idx0]);
                const uint32_t d2_pk = s_dot2_pk[(idx0 << 1) + qi];
                const int dot2_0 = static_cast<int>(static_cast<int16_t>(d2_pk & 0xffffu));
                const int dot2_1 = static_cast<int>(static_cast<int32_t>(d2_pk) >> 16);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (ALL_VALID || valid[r]) {
                        const int v0_lo = wd[r].v0 & 0x0f0f0f0f;
                        const int v1_lo = wd[r].v1 & 0x0f0f0f0f;
                        const int v0_hi = (wd[r].v0 >> 4) & 0x0f0f0f0f;
                        const int v1_hi = (wd[r].v1 >> 4) & 0x0f0f0f0f;
                        const int sc0 = static_cast<int>(wd[r].scm01 & 0xffu);
                        const int sc1 = static_cast<int>((wd[r].scm01 >> 8) & 0xffu);
                        const int m0  = static_cast<int>((wd[r].scm01 >> 16) & 0xffu);
                        const int m1  = static_cast<int>(wd[r].scm01 >> 24);
                        const int dot1_0 = STRATA_DP4A(v1_lo, q0h, STRATA_DP4A(v0_lo, q0l, 0));
                        const int dot1_1 = STRATA_DP4A(v1_hi, q1h, STRATA_DP4A(v0_hi, q1l, 0));
                        float sumf_d = fmaf(d8_f2.x, static_cast<float>(__mul24(dot1_0, sc0)), 0.0f);
                        float sumf_m = fmaf(d8_f2.x, static_cast<float>(__mul24(dot2_0, m0)),  0.0f);
                        sumf_d       = fmaf(d8_f2.y, static_cast<float>(__mul24(dot1_1, sc1)), sumf_d);
                        sumf_m       = fmaf(d8_f2.y, static_cast<float>(__mul24(dot2_1, m1)),  sumf_m);
                        const float term = wd[r].d * sumf_d - wd[r].m * sumf_m;
                        dst[r][c] = assign_init ? term : (dst[r][c] + term);
                    }
                }
            }
        };

        auto eval_kbx = [&](int kbx, float (&dst)[R][NC], bool assign_init) {
            Q4RawW raw[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (ALL_VALID || valid[r]) {
                    raw[r] = load_q4_raw_v2<NT>(wr[r] + static_cast<std::size_t>(kbx) * kBB_Q4K, bq8_offset, qi);
                }
            }
            eval_raw(raw, kbx, dst, assign_init);
        };

        constexpr bool kQ4Dbuf = (NC <= 4 || R == 1 || BPR_KIND == 8);
        if constexpr (BPR_KIND == 2) {
            eval_kbx(l_half, total, true);
        } else if constexpr (BPR_KIND == 8) {
            Q4RawW wa[R], wb[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (ALL_VALID || valid[r]) {
                    wa[r] = load_q4_raw_v2<NT>(wr[r] + static_cast<std::size_t>(l_half) * kBB_Q4K, bq8_offset, qi);
                }
            }
#pragma unroll 1
            for (int vw2 = 0; vw2 < 4; vw2 += 2) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (ALL_VALID || valid[r]) {
                        wb[r] = load_q4_raw_v2<NT>(
                            wr[r] + static_cast<std::size_t>(2 * (vw2 + 1) + l_half) * kBB_Q4K, bq8_offset, qi);
                    }
                }
                eval_raw(wa, 2 * vw2 + l_half, total, vw2 == 0);
                if (vw2 + 2 < 4) {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if (ALL_VALID || valid[r]) {
                            wa[r] = load_q4_raw_v2<NT>(
                                wr[r] + static_cast<std::size_t>(2 * (vw2 + 2) + l_half) * kBB_Q4K, bq8_offset, qi);
                        }
                    }
                }
                eval_raw(wb, 2 * (vw2 + 1) + l_half, total, false);
            }
        } else if constexpr (BPR_KIND == 16) {
            if constexpr (kQ4Dbuf) {
                Q4RawW wa[R], wb[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (ALL_VALID || valid[r]) {
                        wa[r] = load_q4_raw_v2<NT>(wr[r] + static_cast<std::size_t>(l_half) * kBB_Q4K, bq8_offset, qi);
                    }
                }
#pragma unroll 1
                for (int vw = 0; vw < 4; ++vw) {
                    float s[R][NC];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if (ALL_VALID || valid[r]) {
                            wb[r] = load_q4_raw_v2<NT>(
                                wr[r] + static_cast<std::size_t>(2 * vw + l_half + 8) * kBB_Q4K, bq8_offset, qi);
                        }
                    }
                    eval_raw(wa, 2 * vw + l_half, s, true);
                    if (vw + 1 < 4) {
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            if (ALL_VALID || valid[r]) {
                                wa[r] = load_q4_raw_v2<NT>(
                                    wr[r] + static_cast<std::size_t>(2 * (vw + 1) + l_half) * kBB_Q4K, bq8_offset, qi);
                            }
                        }
                    }
                    eval_raw(wb, 2 * vw + l_half + 8, s, false);
#pragma unroll
                    for (int r = 0; r < R; ++r)
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            total[r][c] = (vw == 0) ? s[r][c] : (total[r][c] + s[r][c]);
                        }
                }
            } else {
#pragma unroll 1
                for (int vw = 0; vw < 4; ++vw) {
                    float s[R][NC];
                    eval_kbx(2 * vw + l_half, s, true);
                    eval_kbx(2 * vw + l_half + 8, s, false);
#pragma unroll
                    for (int r = 0; r < R; ++r)
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            total[r][c] = (vw == 0) ? s[r][c] : (total[r][c] + s[r][c]);
                        }
                }
            }
        } else {
#pragma unroll 1
            for (int vw = 0; vw < 4; ++vw) {
                float s[R][NC];
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int c = 0; c < NC; ++c) s[r][c] = 0.0f;
#pragma unroll 1
                for (int kbx = 2 * vw + l_half; kbx < nsb; kbx += 8) {
                    eval_kbx(kbx, s, false);
                }
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int c = 0; c < NC; ++c) total[r][c] = (vw == 0) ? s[r][c] : (total[r][c] + s[r][c]);
            }
        }

        constexpr int P = s26ts::pow2_ceil(NC);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (!ALL_VALID && !valid[r]) continue;
            float v[P];
#pragma unroll
            for (int c = 0; c < NC; ++c) v[c] = total[r][c];
#pragma unroll
            for (int c = NC; c < P; ++c) v[c] = 0.0f;
            const float sum = s26ts::tsum<P>(v, lane);
            const int c = s26ts::tsum_token<P>(lane);
            if (lane == s26ts::tsum_lane<P>(c) && c < NC) {
                yp[static_cast<std::size_t>(c) * n_out_cur + (row_base + r)] = sum;
            }
        }
    };

    if (row_base + R <= n_out_cur) run_rows(std::integral_constant<bool, true>{});
    else                           run_rows(std::integral_constant<bool, false>{});
#endif
}

__device__ __forceinline__ uint32_t iq4_lut4(uint32_t idx) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t msk = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~msk) | (hi & msk);
}

__device__ __forceinline__ int neg_by_signbits4(uint32_t g, uint32_t mask4) {
    // mask4 bits 0..3 negate bytes 0..3 of g (each byte in g is small positive magnitude 1..15)
    const uint32_t b = __umul24(mask4 & 0xFu, 0x204081u) & 0x01010101u;
    const uint32_t sg = (b << 8) - b;
    return (int) ((g ^ sg) + b);
}

template <int FMT> struct KFmt;
template <> struct KFmt<12> { static constexpr int B = 144; };
template <> struct KFmt<13> { static constexpr int B = 176; };
template <> struct KFmt<23> { static constexpr int B = 136; };
template <> struct KFmt<21> { static constexpr int B = 110; };

template <int FMT, int NC, int UNR = (FMT == 21 ? 2 : (NC <= 2 ? 5 : NC <= 4 ? 3 : 2))>
__global__ void __launch_bounds__(256) rdna_kq_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                      float* __restrict__ y, int n_in, int n_out,
                                                      const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    constexpr int BB_ = KFmt<FMT>::B;
    const int lane = threadIdx.x & 31;
    __shared__ uint32_t s_grid[FMT == 21 ? 512 : 1];
    if constexpr (FMT == 21) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) s_grid[i] = iq3s_grid[i];
        __syncthreads();
    }
    const unsigned blocks_w1 = static_cast<unsigned>((n_out + 7) / 8);
    int row;
    if (w2 != nullptr && blockIdx.x >= blocks_w1) {
        row = static_cast<int>(blockIdx.x - blocks_w1) * 8 + (threadIdx.x >> 5);
        w = w2;
        y = y2;
        n_out = n_out2;
    } else {
        row = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_;
        int w0, w1;
        float f1, f2 = 0.0f;
        if constexpr (FMT == 21) {
            const int l = lane & 3;
            const uint8_t* qs = b + 2 + 8 * j + 2 * l;
            const int qh = b[66 + j];
            const uint32_t sg = b[74 + 4 * j + l];
            const uint32_t g1 = s_grid[qs[0] | ((qh << (8 - 2 * l)) & 0x100)];
            const uint32_t g2 = s_grid[qs[1] | ((qh << (7 - 2 * l)) & 0x100)];
            w0 = neg_by_signbits4(g1, sg & 0x0Fu);
            w1 = neg_by_signbits4(g2, (sg >> 4) & 0x0Fu);
            const int sc = (b[106 + j / 2] >> (4 * (j & 1))) & 0x0f;
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (1 + 2 * sc);
        } else if constexpr (FMT == 23) {
            const int hl = l0 >= 16 ? 4 : 0;
            const uint32_t q0 = ld32u(b + 8 + 16 * j + (l0 & 15)), q1 = ld32u(b + 8 + 16 * j + (l0 & 15) + 4);
            w0 = (int) iq4_lut4((q0 >> hl) & 0x0f0f0f0fu);
            w1 = (int) iq4_lut4((q1 >> hl) & 0x0f0f0f0fu);
            const uint16_t sh = *reinterpret_cast<const uint16_t*>(b + 2);
            const int ls = ((b[4 + j / 2] >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (ls - 32);
        } else {
            const int qo = (FMT == 12 ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
            uint32_t v0 = (ld32u(b + qo) >> ns) & 0x0f0f0f0fu, v1 = (ld32u(b + qo + 4) >> ns) & 0x0f0f0f0fu;
            if constexpr (FMT == 13) {
                v0 |= ((ld32u(b + 16 + l0) >> j) & 0x01010101u) << 4;
                v1 |= ((ld32u(b + 16 + l0 + 4) >> j) & 0x01010101u) << 4;
            }
            w0 = (int) v0;
            w1 = (int) v1;
            const uint32_t s0 = ld32u(b + 4), s1 = ld32u(b + 8), s2 = ld32u(b + 12);
            auto sb8 = [&](int k) -> int {
                const uint32_t wd = k < 4 ? s0 : (k < 8 ? s1 : s2);
                return (int) ((wd >> (8 * (k & 3))) & 0xffu);
            };
            int sc, m;
            if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
            else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
            const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
            f1 = dm.x * (float) sc;
            f2 = dm.y * (float) m;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + j;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + (l0 >> 2);
            const float d8 = __low2float(xb8->ds);
            const int s1 = dot2(w0, w1, q, 0);
            if constexpr (FMT == 23 || FMT == 21) {
                acc[c] = fmaf(d8 * f1, (float) s1, acc[c]);
            } else {
                const int s2 = dot2(0x01010101, 0x01010101, q, 0);
                acc[c] = fmaf(d8, f1 * (float) s1 - f2 * (float) s2, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

template <int FMT>
void kq_launch_slice(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s,
                     const uint8_t* w2, float* y2, int n_out2) {
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    switch (ncols) {
        case 1: rdna_kq_kernel<FMT, 1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2: rdna_kq_kernel<FMT, 2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3: rdna_kq_kernel<FMT, 3><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4: rdna_kq_kernel<FMT, 4><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5: rdna_kq_kernel<FMT, 5><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6: rdna_kq_kernel<FMT, 6><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7: rdna_kq_kernel<FMT, 7><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_kq_kernel<FMT, 8><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}

// ---- T=8..16 Wave32 INT8 WMMA target-verify GEMM for Q8_0 x Q8_1 (direct __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32) ----
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_RDNA_WMMA_I8 1
#else
#define STRATA_RDNA_WMMA_I8 0
#endif

using v4i = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using v8i = __attribute__((__vector_size__(8 * sizeof(int)))) int;

// 1 block = 4 waves (128 threads), 64 output rows (16 per wave) x up to 16 token columns.
// Each K step processes one 32-element Q8_0/Q8_1 block via two 16x16x16 INT8 WMMA ops, scaling per-block in FP32.
__global__ void __launch_bounds__(128) rdna_q80_wmma_t8_kernel(const Q80* __restrict__ w, const Q81* __restrict__ x,
                                                               float* __restrict__ y, int n_in, int n_out, int ncols) {
#if STRATA_RDNA_WMMA_I8
    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int row0 = (blockIdx.x * 4 + wv) * 16;
    const int nb = n_in / 32;

    __shared__ int s_x[16][8];      // [col 0..15][8 int32 = 32 int8]
    __shared__ float s_xd[16];      // [col 0..15] q8_1 scale

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int blk = 0; blk < nb; ++blk) {
        // Cooperatively stage ncols x 32 int8 activations + scales into LDS (128 threads = 16 cols x 8 int32)
        const int sc = tid >> 3;
        const int si = tid & 7;
        if (sc < ncols) {
            const Q81* xb = x + (size_t) sc * nb + blk;
            s_x[sc][si] = reinterpret_cast<const int*>(xb->qs)[si];
            if (si == 0) s_xd[sc] = __low2float(xb->ds);
        } else {
            s_x[sc][si] = 0;
            if (si == 0) s_xd[sc] = 0.0f;
        }
        __syncthreads();

        // Load 16 rows x 32 int8 weights for this wave: lane (half, r16) loads row (row0 + r16)
        const int row = row0 + r16;
        v4i a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0};
        float wd = 0.0f;
        if (row < n_out) {
            const Q80* wb = w + (size_t) row * nb + blk;
            wd = __half2float(wb->d);
            const auto* q16 = reinterpret_cast<const uint16_t*>(wb->qs);
            auto ld32 = [&](int idx) -> int {
                return (int) q16[2 * idx] | ((int) q16[2 * idx + 1] << 16);
            };
            a0[0] = ld32(0); a0[1] = ld32(1); a0[2] = ld32(2); a0[3] = ld32(3);
            a1[0] = ld32(4); a1[1] = ld32(5); a1[2] = ld32(6); a1[3] = ld32(7);
        }
        v4i b0 = {s_x[r16][0], s_x[r16][1], s_x[r16][2], s_x[r16][3]};
        v4i b1 = {s_x[r16][4], s_x[r16][5], s_x[r16][6], s_x[r16][7]};
        v8i ci = {0, 0, 0, 0, 0, 0, 0, 0};
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, ci, false);
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, ci, false);
        // Output layout on Wave32 WMMA: lane (half, col=r16) holds rows (2*k + half) for k=0..7 at column r16!
        // Fetch wd for row (row0 + 2*k + half) via lane shuffle from lane (2*k + half)
        const float xd = s_xd[r16];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float wdk = __shfl_sync(0xffffffffu, wd, 2 * k + half);
            acc[k] = fmaf(wdk * xd, (float) ci[k], acc[k]);
        }
        __syncthreads();
    }

    if (r16 < ncols) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int out_row = row0 + 2 * k + half;
            if (out_row < n_out) y[(size_t) r16 * n_out + out_row] = acc[k];
        }
    }
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols;
#endif
}

// Wave32 RDNA guard ONLY (p.warpSize == 32). Must never accept warpSize == 64 (gfx906),
// which has its own Wave64 paths in native_mmvq.cu.
bool dev_is_wave32_or_64() {
    static int w[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (w[dev] == 0) {
        cudaDeviceProp p{};
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        w[dev] = (ok && p.warpSize == 32) ? 2 : 1;
    }
    return w[dev] == 2;
}

bool dev_is_rdna_wave32() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        const bool prop_ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!prop_ok) (void) cudaGetLastError();
        const bool is_rdna = prop_ok && p.warpSize == 32 &&
            (std::strncmp(p.gcnArchName, "gfx103", 6) == 0 ||
             std::strncmp(p.gcnArchName, "gfx11", 5) == 0 ||
             std::strncmp(p.gcnArchName, "gfx12", 5) == 0);
        ok[dev] = is_rdna ? 2 : 1;
    }
    return ok[dev] == 2;
}

bool dev_is_gfx1030_wave32() {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cached = ok[dev].load(std::memory_order_acquire);
    if (cached == 0) {
        cudaDeviceProp p{};
        const bool prop_ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!prop_ok) (void) cudaGetLastError();
        cached = (prop_ok && p.warpSize == 32 && gfx_arch_is(p.gcnArchName, "gfx1030")) ? 2 : 1;
        ok[dev].store(cached, std::memory_order_release);
    }
    return cached == 2;
}

typedef uint32_t u32_a2_t __attribute__((aligned(2), may_alias));

__device__ __forceinline__ uint32_t ld32_a2(const void* p) {
    return *reinterpret_cast<const u32_a2_t*>(p);
}

// Strix Halo (gfx1151, STRATA_HALO_Q4=1 fast mode): Wave32 DPP Q8_0 x Q8_1 decode GEMV (8 rows/CTA, 0 LDS, 0 extra VRAM).
// Replaces 248,320 separate 4-warp LDS CTAs on UD-Q8_K_XL lm_head with 31,040 single-wave-per-row CTAs.
template <int NC>
__global__ void __launch_bounds__(256) rdna_q80_dpp_kernel(const Q80* __restrict__ w, const Q81* __restrict__ x,
                                                           float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int nb = n_in / 32;
    const int b_lane = lane >> 2;      // 0..7 blocks processed in parallel per wave step
    const int q_off = (lane & 3) * 8;  // 8 int8s (2 int32 words) per lane within a 32-element block
    const Q80* wr = w + (size_t) row * nb;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int blk = b0 + b_lane;
        if (blk < nb) {
            const Q80* wb = wr + blk;
            const float wd = __half2float(wb->d);
            const int w0 = (int) ld32_a2(wb->qs + q_off);
            const int w1 = (int) ld32_a2(wb->qs + q_off + 4);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81* xb = x + (size_t) c * nb + blk;
                const int* qp = reinterpret_cast<const int*>(xb->qs + q_off);
                int s = dot4_s8(w0, qp[0], 0);
                s = dot4_s8(w1, qp[1], s);
                acc[c] = fmaf(wd * __low2float(xb->ds), (float) s, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

bool arch_is_rdna3_or_4() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                   (gfx_arch_is_gfx11_wmma(p.gcnArchName) || gfx_arch_is_gfx12(p.gcnArchName))) ? 2 : 1;
    }
    return ok[dev] == 2;
}

bool arch_is_gfx11_wmma() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && gfx_arch_is_gfx11_wmma(p.gcnArchName)) ? 2 : 1;
    }
    return ok[dev] == 2;
}

bool rdna_kq_all_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_RDNA_KQ_ALL");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

bool rdna_q6k_nt_enabled() {
    if (!dev_is_wave32_or_64()) return false;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_RDNA_Q6K_NT");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

bool rdna_dense_slc_on() {
    if (!dev_is_gfx1030_wave32()) return false;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_RDNA_DENSE_SLC");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

std::atomic<bool> g_rdna_mmvq_v2_disabled[64]{};
std::atomic<int> g_rdna_mmvq_v2_st_state[64]{};
std::mutex g_rdna_mmvq_v2_st_mu;

bool rdna_mmvq_v2_on() {
    if (!dev_is_rdna_wave32()) return false;
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_RDNA_MMVQ_V2");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    if (!env_on) return false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    return !g_rdna_mmvq_v2_disabled[dev].load(std::memory_order_acquire);
}

inline bool rdna_dense_use_nt(int n_out, const void* w2, int n_out2, int default_min_out) {
    const int min_out = w2 ? (n_out < n_out2 ? n_out : n_out2) : n_out;
    if (rdna_dense_slc_on() && min_out >= 2048) return true;
    return default_min_out > 0 && min_out >= default_min_out;
}

int rdna_q6k_lds_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_RDNA_Q6K_LDS");
        if (v == nullptr || v[0] == '\0') return -1;  // auto: single-pass LDS for NC=9..16
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    return mode;
}

int rdna_q6k_rows_pref() {
    static const int r = [] {
        const char* v = std::getenv("STRATA_RDNA_Q6K_R");
        if (v != nullptr && v[0] != '\0' && std::atoi(v) == 1) return 1;
        return 2;
    }();
    return r;
}

template <bool NT>
void q6k_launch_slice_nt(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, unsigned blocks,
                         cudaStream_t s, const uint8_t* w2, float* y2, int n_out2) {
    switch (nc) {
        case 1: rdna_q6k_kernel<1, 5, NT><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2: rdna_q6k_kernel<2, 5, NT><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3: rdna_q6k_kernel<3, 3, NT><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4: rdna_q6k_kernel<4, 3, NT><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5: rdna_q6k_kernel<5, 2, NT><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6: rdna_q6k_kernel<6, 2, NT><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7: rdna_q6k_kernel<7, 2, NT><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_q6k_kernel<8, 2, NT><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}

template <int R, bool NT>
void q6k_launch_lds_nr(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, cudaStream_t s,
                       const uint8_t* w2, float* y2, int n_out2) {
    constexpr int kMaxSmem = 49152;
    const int nsb = n_in / QK;
    const int sb_bytes = nc * 8 * static_cast<int>(sizeof(Q81));
    const int max_tile_sb = kMaxSmem / sb_bytes;
    const int tile_sb = nsb < max_tile_sb ? nsb : max_tile_sb;
    const std::size_t smem = static_cast<std::size_t>(tile_sb) * static_cast<std::size_t>(sb_bytes);
    const unsigned blocks = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R) +
                                                  (w2 ? (n_out2 + 8 * R - 1) / (8 * R) : 0));
    switch (nc) {
        case 1:  rdna_q6k_lds_kernel<1,  R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 2:  rdna_q6k_lds_kernel<2,  R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 3:  rdna_q6k_lds_kernel<3,  R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 4:  rdna_q6k_lds_kernel<4,  R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 5:  rdna_q6k_lds_kernel<5,  R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 6:  rdna_q6k_lds_kernel<6,  R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 7:  rdna_q6k_lds_kernel<7,  R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 8:  rdna_q6k_lds_kernel<8,  R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 9:  rdna_q6k_lds_kernel<9,  R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 10: rdna_q6k_lds_kernel<10, R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 11: rdna_q6k_lds_kernel<11, R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 12: rdna_q6k_lds_kernel<12, R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 13: rdna_q6k_lds_kernel<13, R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 14: rdna_q6k_lds_kernel<14, R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 15: rdna_q6k_lds_kernel<15, R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        default: rdna_q6k_lds_kernel<16, R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
    }
}

void q6k_launch_lds(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, int r, bool nt,
                    cudaStream_t s, const uint8_t* w2, float* y2, int n_out2) {
    if (r == 2) {
        if (nt) q6k_launch_lds_nr<2, true>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2);
        else    q6k_launch_lds_nr<2, false>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2);
    } else {
        if (nt) q6k_launch_lds_nr<1, true>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2);
        else    q6k_launch_lds_nr<1, false>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2);
    }
}

template <int R, bool NT, bool BPR8>
void q6k_launch_exact_lds_nr(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, cudaStream_t s,
                             const uint8_t* w2, float* y2, int n_out2, std::size_t smem) {
    const unsigned blocks = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R) +
                                                  (w2 ? (n_out2 + 8 * R - 1) / (8 * R) : 0));
    switch (nc) {
        case 1:  rdna_q6k_exact_lds_kernel<1, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2:  rdna_q6k_exact_lds_kernel<2, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3:  rdna_q6k_exact_lds_kernel<3, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4:  rdna_q6k_exact_lds_kernel<4, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5:  rdna_q6k_exact_lds_kernel<5, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6:  rdna_q6k_exact_lds_kernel<6, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7:  rdna_q6k_exact_lds_kernel<7, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_q6k_exact_lds_kernel<8, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}

void q6k_launch_exact_lds(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, int r, bool nt,
                          cudaStream_t s, const uint8_t* w2, float* y2, int n_out2, std::size_t smem) {
    const bool bpr8 = (n_in == 2048);
    if (r == 2) {
        if (nt) {
            if (bpr8) q6k_launch_exact_lds_nr<2, true,  true >(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
            else      q6k_launch_exact_lds_nr<2, true,  false>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        } else {
            if (bpr8) q6k_launch_exact_lds_nr<2, false, true >(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
            else      q6k_launch_exact_lds_nr<2, false, false>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        }
    } else {
        if (nt) {
            if (bpr8) q6k_launch_exact_lds_nr<1, true,  true >(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
            else      q6k_launch_exact_lds_nr<1, true,  false>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        } else {
            if (bpr8) q6k_launch_exact_lds_nr<1, false, true >(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
            else      q6k_launch_exact_lds_nr<1, false, false>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        }
    }
}

template <int R, int BPR_KIND, bool NT = false>
void q4k_launch_exact_lds_nr(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, cudaStream_t s,
                             const uint8_t* w2, float* y2, int n_out2, std::size_t smem) {
    const unsigned blocks = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R) +
                                                  (w2 ? (n_out2 + 8 * R - 1) / (8 * R) : 0));
    switch (nc) {
        case 1:  rdna_q4k_exact_lds_kernel<1, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2:  rdna_q4k_exact_lds_kernel<2, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3:  rdna_q4k_exact_lds_kernel<3, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4:  rdna_q4k_exact_lds_kernel<4, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5:  rdna_q4k_exact_lds_kernel<5, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6:  rdna_q4k_exact_lds_kernel<6, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7:  rdna_q4k_exact_lds_kernel<7, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_q4k_exact_lds_kernel<8, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}

template <bool NT>
void q4k_launch_exact_lds_nt(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, int r,
                             cudaStream_t s, const uint8_t* w2, float* y2, int n_out2, std::size_t smem) {
    if (r == 2) {
        if (n_in == 512)       q4k_launch_exact_lds_nr<2, 2,  NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        else if (n_in == 2048) q4k_launch_exact_lds_nr<2, 8,  NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        else if (n_in == 4096) q4k_launch_exact_lds_nr<2, 16, NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        else                   q4k_launch_exact_lds_nr<2, 0,  NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
    } else {
        if (n_in == 512)       q4k_launch_exact_lds_nr<1, 2,  NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        else if (n_in == 2048) q4k_launch_exact_lds_nr<1, 8,  NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        else if (n_in == 4096) q4k_launch_exact_lds_nr<1, 16, NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        else                   q4k_launch_exact_lds_nr<1, 0,  NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
    }
}

void q4k_launch_exact_lds(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, int r,
                          cudaStream_t s, const uint8_t* w2, float* y2, int n_out2, std::size_t smem,
                          bool nt = false) {
    if (nt) q4k_launch_exact_lds_nt<true >(wb, x, y, n_in, n_out, nc, r, s, w2, y2, n_out2, smem);
    else    q4k_launch_exact_lds_nt<false>(wb, x, y, n_in, n_out, nc, r, s, w2, y2, n_out2, smem);
}

template <int R, bool NT, bool BPR8>
void q6k_launch_exact_lds_v2_nr(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, cudaStream_t s,
                                const uint8_t* w2, float* y2, int n_out2, std::size_t smem) {
    const unsigned blocks = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R) +
                                                  (w2 ? (n_out2 + 8 * R - 1) / (8 * R) : 0));
    switch (nc) {
        case 1:  rdna_q6k_exact_lds_v2_kernel<1, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2:  rdna_q6k_exact_lds_v2_kernel<2, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3:  rdna_q6k_exact_lds_v2_kernel<3, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4:  rdna_q6k_exact_lds_v2_kernel<4, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5:  rdna_q6k_exact_lds_v2_kernel<5, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6:  rdna_q6k_exact_lds_v2_kernel<6, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7:  rdna_q6k_exact_lds_v2_kernel<7, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_q6k_exact_lds_v2_kernel<8, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}

void q6k_launch_exact_lds_v2(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, int r, bool nt,
                             cudaStream_t s, const uint8_t* w2, float* y2, int n_out2, std::size_t smem) {
    const bool bpr8 = (n_in == 2048);
    if (r == 2) {
        if (nt) {
            if (bpr8) q6k_launch_exact_lds_v2_nr<2, true,  true >(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
            else      q6k_launch_exact_lds_v2_nr<2, true,  false>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        } else {
            if (bpr8) q6k_launch_exact_lds_v2_nr<2, false, true >(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
            else      q6k_launch_exact_lds_v2_nr<2, false, false>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        }
    } else {
        if (nt) {
            if (bpr8) q6k_launch_exact_lds_v2_nr<1, true,  true >(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
            else      q6k_launch_exact_lds_v2_nr<1, true,  false>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        } else {
            if (bpr8) q6k_launch_exact_lds_v2_nr<1, false, true >(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
            else      q6k_launch_exact_lds_v2_nr<1, false, false>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        }
    }
}

template <int R, int BPR_KIND, bool NT>
void q4k_launch_exact_lds_v2_nr(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, cudaStream_t s,
                                const uint8_t* w2, float* y2, int n_out2, std::size_t smem) {
    const unsigned blocks = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R) +
                                                  (w2 ? (n_out2 + 8 * R - 1) / (8 * R) : 0));
    switch (nc) {
        case 1:  rdna_q4k_exact_lds_v2_kernel<1, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2:  rdna_q4k_exact_lds_v2_kernel<2, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3:  rdna_q4k_exact_lds_v2_kernel<3, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4:  rdna_q4k_exact_lds_v2_kernel<4, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5:  rdna_q4k_exact_lds_v2_kernel<5, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6:  rdna_q4k_exact_lds_v2_kernel<6, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7:  rdna_q4k_exact_lds_v2_kernel<7, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_q4k_exact_lds_v2_kernel<8, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}

template <bool NT>
void q4k_launch_exact_lds_v2_nt(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, int r,
                                cudaStream_t s, const uint8_t* w2, float* y2, int n_out2, std::size_t smem) {
    if (r == 2) {
        if (n_in == 512)       q4k_launch_exact_lds_v2_nr<2, 2,  NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        else if (n_in == 2048) q4k_launch_exact_lds_v2_nr<2, 8,  NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        else if (n_in == 4096) q4k_launch_exact_lds_v2_nr<2, 16, NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        else                   q4k_launch_exact_lds_v2_nr<2, 0,  NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
    } else {
        if (n_in == 512)       q4k_launch_exact_lds_v2_nr<1, 2,  NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        else if (n_in == 2048) q4k_launch_exact_lds_v2_nr<1, 8,  NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        else if (n_in == 4096) q4k_launch_exact_lds_v2_nr<1, 16, NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        else                   q4k_launch_exact_lds_v2_nr<1, 0,  NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
    }
}

void q4k_launch_exact_lds_v2(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, int r, bool nt,
                             cudaStream_t s, const uint8_t* w2, float* y2, int n_out2, std::size_t smem) {
    if (nt) q4k_launch_exact_lds_v2_nt<true >(wb, x, y, n_in, n_out, nc, r, s, w2, y2, n_out2, smem);
    else    q4k_launch_exact_lds_v2_nt<false>(wb, x, y, n_in, n_out, nc, r, s, w2, y2, n_out2, smem);
}

int rdna_q4k_rows_pref() {
    static const int r = [] {
        const char* v = std::getenv("STRATA_RDNA_Q4K_R");
        if (v != nullptr && v[0] != '\0' && std::atoi(v) == 1) return 1;
        return 2;
    }();
    return r;
}

bool rdna_q4k_adapt_r_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_RDNA_Q4K_ADAPT_R");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

template <int R>
void q6k_launch_lds_head_argmax_nr(const uint8_t* wb, const Q81* x, uint32_t* out_nonfinite,
                                   unsigned long long* scratch_u64, int n_out, int nc, cudaStream_t s) {
    const unsigned blocks = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R));
    switch (nc) {
        case 1: rdna_q6k_lds_head_argmax_kernel<1, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 2: rdna_q6k_lds_head_argmax_kernel<2, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 3: rdna_q6k_lds_head_argmax_kernel<3, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 4: rdna_q6k_lds_head_argmax_kernel<4, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 5: rdna_q6k_lds_head_argmax_kernel<5, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 6: rdna_q6k_lds_head_argmax_kernel<6, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 7: rdna_q6k_lds_head_argmax_kernel<7, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        default: rdna_q6k_lds_head_argmax_kernel<8, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
    }
}

void q6k_launch_lds_head_argmax(const uint8_t* wb, const Q81* x, uint32_t* out_nonfinite,
                                unsigned long long* scratch_u64, int n_out, int nc, int r, cudaStream_t s) {
    if (r == 2) q6k_launch_lds_head_argmax_nr<2>(wb, x, out_nonfinite, scratch_u64, n_out, nc, s);
    else        q6k_launch_lds_head_argmax_nr<1>(wb, x, out_nonfinite, scratch_u64, n_out, nc, s);
}

unsigned rdna_head_argmax_grid_cap() {
    static const unsigned cap = [] {
        const char* v = std::getenv("STRATA_HEAD_ARGMAX_GRID");
        const int iv = (v != nullptr && v[0] != '\0') ? std::atoi(v) : 480;
        return iv > 0 ? static_cast<unsigned>(iv) : 0u;
    }();
    return cap;
}

template <int R>
void q6k_launch_exact_lds_head_argmax_nr(const uint8_t* wb, const Q81* x, uint32_t* out_nonfinite,
                                         unsigned long long* scratch_u64, int n_out, int nc, cudaStream_t s) {
    const unsigned full_blocks = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R));
    const unsigned cap = rdna_head_argmax_grid_cap();
    const unsigned blocks = (cap > 0u && full_blocks > cap) ? cap : full_blocks;
    switch (nc) {
        case 1: rdna_q6k_exact_lds_head_argmax_kernel<1, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 2: rdna_q6k_exact_lds_head_argmax_kernel<2, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 3: rdna_q6k_exact_lds_head_argmax_kernel<3, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 4: rdna_q6k_exact_lds_head_argmax_kernel<4, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 5: rdna_q6k_exact_lds_head_argmax_kernel<5, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 6: rdna_q6k_exact_lds_head_argmax_kernel<6, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 7: rdna_q6k_exact_lds_head_argmax_kernel<7, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        default: rdna_q6k_exact_lds_head_argmax_kernel<8, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
    }
}

void q6k_launch_exact_lds_head_argmax(const uint8_t* wb, const Q81* x, uint32_t* out_nonfinite,
                                      unsigned long long* scratch_u64, int n_out, int nc, int r, cudaStream_t s) {
    if (r == 2) q6k_launch_exact_lds_head_argmax_nr<2>(wb, x, out_nonfinite, scratch_u64, n_out, nc, s);
    else        q6k_launch_exact_lds_head_argmax_nr<1>(wb, x, out_nonfinite, scratch_u64, n_out, nc, s);
}

template <int R>
void q6k_launch_exact_lds_head_argmax_v2_nr(const uint8_t* wb, const Q81* x, uint32_t* out_nonfinite,
                                            unsigned long long* scratch_u64, int n_out, int nc, cudaStream_t s) {
    const unsigned full_blocks = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R));
    const unsigned cap = rdna_head_argmax_grid_cap();
    const unsigned blocks = (cap > 0u && full_blocks > cap) ? cap : full_blocks;
    switch (nc) {
        case 1: rdna_q6k_exact_lds_head_argmax_v2_kernel<1, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 2: rdna_q6k_exact_lds_head_argmax_v2_kernel<2, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 3: rdna_q6k_exact_lds_head_argmax_v2_kernel<3, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 4: rdna_q6k_exact_lds_head_argmax_v2_kernel<4, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 5: rdna_q6k_exact_lds_head_argmax_v2_kernel<5, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 6: rdna_q6k_exact_lds_head_argmax_v2_kernel<6, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 7: rdna_q6k_exact_lds_head_argmax_v2_kernel<7, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        default: rdna_q6k_exact_lds_head_argmax_v2_kernel<8, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
    }
}

void q6k_launch_exact_lds_head_argmax_v2(const uint8_t* wb, const Q81* x, uint32_t* out_nonfinite,
                                         unsigned long long* scratch_u64, int n_out, int nc, int r, cudaStream_t s) {
    if (r == 2) q6k_launch_exact_lds_head_argmax_v2_nr<2>(wb, x, out_nonfinite, scratch_u64, n_out, nc, s);
    else        q6k_launch_exact_lds_head_argmax_v2_nr<1>(wb, x, out_nonfinite, scratch_u64, n_out, nc, s);
}

__device__ __forceinline__ float2 rdna_u32_to_half2_f2(uint32_t bits) {
    half2 h;
    __builtin_memcpy(&h, &bits, 4);
    return __half22float2(h);
}

struct Q6KRepackW32 {
    void* buf = nullptr;
    uint8_t* ql = nullptr;
    uint8_t* qh = nullptr;
    uint8_t* sc = nullptr;
    uint8_t* d = nullptr;
    int n_in = 0;
    int n_out = 0;
    int dev = -1;
};

std::mutex g_q6k_repack_w32_mu;
std::unordered_map<const void*, Q6KRepackW32>& q6k_repack_w32_map() {
    static auto* m = new std::unordered_map<const void*, Q6KRepackW32>();
    return *m;
}
std::atomic<bool> g_q6k_repack_w32_any{false};
std::atomic<bool> g_q6k_repack_w32_disabled{false};
thread_local bool g_q6k_repack_w32_bypass = false;

std::mutex g_q6k_repack_w32_st_mu;
std::atomic<int> g_q6k_repack_w32_st_state[64]{};

constexpr std::size_t q6k_w32_align256(std::size_t n) {
    return (n + 255u) & ~std::size_t(255);
}

bool rdna_q6k_repack_env_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_RDNA_Q6K_REPACK");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

bool rdna_q6k_exact_env_on() {
    if (!dev_is_rdna_wave32()) return false;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_RDNA_Q6K_EXACT");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

__global__ void __launch_bounds__(256) repack_q6k_w32_kernel(
        const uint8_t* __restrict__ w,
        uint8_t* __restrict__ ql_out, uint8_t* __restrict__ qh_out,
        uint8_t* __restrict__ sc_out, uint8_t* __restrict__ d_out,
        int n_in, int n_out) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) w; (void) ql_out; (void) qh_out; (void) sc_out; (void) d_out; (void) n_in; (void) n_out;
    return;
#else
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_out) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int nsb = n_in / QK;
    const int sb_per_pass = (n_in == 512) ? 2 : 4;
    const int p_row = nsb / sb_per_pass;

    auto* ql_u32 = reinterpret_cast<uint32_t*>(ql_out);
    auto* qh_u32 = reinterpret_cast<uint32_t*>(qh_out);
    auto* sc_u32 = reinterpret_cast<uint32_t*>(sc_out);
    auto* d_u16 = reinterpret_cast<uint16_t*>(d_out);

    for (int sb = wave; sb < nsb; sb += 8) {
        int p = 0;
        int k = 0;
        if (n_in == 512) {
            p = 0;
            k = sb;
        } else if (n_in == 2048) {
            p = (sb & 2) >> 1;
            k = ((sb & 1) << 1) | (sb >> 2);
        } else {
            p = sb & 3;
            k = sb >> 2;
        }
        const uint8_t* src = w + (static_cast<std::size_t>(row) * nsb + sb) * BB_Q6K;
        const std::size_t rp = static_cast<std::size_t>(row) * p_row + p;

        ql_u32[(rp * 32u + static_cast<std::size_t>(lane)) * sb_per_pass + k] = ld32_b2<false>(src + 4 * lane);

        if (lane < 16) {
            qh_u32[(rp * 16u + static_cast<std::size_t>(lane)) * sb_per_pass + k] =
                ld32_b2<false>(src + 128 + 4 * lane);
        }

        if (lane < 4) {
            const int half = lane >> 1;
            const int pair = lane & 1;
            sc_u32[((rp * 2u + static_cast<std::size_t>(half)) * 2u + static_cast<std::size_t>(pair)) *
                   sb_per_pass + k] = ld32_b2<false>(src + 192 + 4 * lane);
        }

        if (lane == 0) {
            const uint16_t d_bits = ((reinterpret_cast<std::uintptr_t>(src) & 1u) == 0u)
                ? *reinterpret_cast<const uint16_t*>(src + 208)
                : static_cast<uint16_t>(static_cast<uint16_t>(src[208]) |
                                        (static_cast<uint16_t>(src[209]) << 8));
            d_u16[rp * sb_per_pass + k] = d_bits;
        }
    }
#endif
}

template <int NC, int K_VAL, int R, bool NT = false>
__global__ void __launch_bounds__(256) rdna_q6k_repack_kernel(
        const uint8_t* __restrict__ ql1, const uint8_t* __restrict__ qh1,
        const uint8_t* __restrict__ sc1, const uint8_t* __restrict__ d1,
        const Q81* __restrict__ x, float* __restrict__ y1, int n_out1,
        const uint8_t* __restrict__ ql2, const uint8_t* __restrict__ qh2,
        const uint8_t* __restrict__ sc2, const uint8_t* __restrict__ d2,
        float* __restrict__ y2, int n_out2) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) ql1; (void) qh1; (void) sc1; (void) d1; (void) x; (void) y1; (void) n_out1;
    (void) ql2; (void) qh2; (void) sc2; (void) d2; (void) y2; (void) n_out2;
    return;
#else
    static_assert(NC >= 1 && NC <= 8, "rdna_q6k_repack_kernel supports NC=1..8");
    static_assert(K_VAL == 512 || K_VAL == 2048 || K_VAL == 4096, "K_VAL must be 512, 2048, or 4096");
    static_assert(R == 1 || R == 2, "rdna_q6k_repack_kernel supports R=1 or 2");

    constexpr int kNsb = K_VAL / QK;
    constexpr int kXs = K_VAL / 32;
    constexpr int kSbPerPass = (K_VAL == 512) ? 2 : 4;
    constexpr int kPassCnt = kNsb / kSbPerPass;

    __shared__ alignas(16) int s_qs[NC * kXs * 8];
    __shared__ float s_d8[NC * kXs];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int q_t = tid & 7;
    const int total_q8 = NC * kXs;
    for (int idx = tid >> 3; idx < total_q8; idx += 32) {
        const Q81* src = x + idx;
        s_qs[idx * 8 + q_t] = reinterpret_cast<const int*>(src->qs)[q_t];
        if (q_t == 0) s_d8[idx] = __low2float(src->ds);
    }
    __syncthreads();

    const unsigned blocks1 = static_cast<unsigned>((n_out1 + 8 * R - 1) / (8 * R));
    const bool in_w2 = (ql2 != nullptr) && (blockIdx.x >= blocks1);
    const uint8_t* qlp = rdna_rfl_ptr(in_w2 ? ql2 : ql1);
    const uint8_t* qhp = rdna_rfl_ptr(in_w2 ? qh2 : qh1);
    const uint8_t* scp_base = rdna_rfl_ptr(in_w2 ? sc2 : sc1);
    const uint8_t* dp_base = rdna_rfl_ptr(in_w2 ? d2 : d1);
    float* yp = reinterpret_cast<float*>(const_cast<uint8_t*>(
        rdna_rfl_ptr(reinterpret_cast<const uint8_t*>(in_w2 ? y2 : y1))));
    const int n_out_cur = rdna_rfl_i32(in_w2 ? n_out2 : n_out1);
    const int blk_idx = rdna_rfl_i32(in_w2 ? static_cast<int>(blockIdx.x - blocks1) : static_cast<int>(blockIdx.x));
    const int row_base = rdna_rfl_i32((blk_idx * 8 + wave) * R);
    if (row_base >= n_out_cur) return;

    const int bq8_offset = 4 * (lane >> 4) + ((lane >> 3) & 1);
    const int qi = lane & 7;
    const int iqh = 8 * (lane >> 4) + qi;
    const int half = lane >> 4;
    const int sc_shift = 8 * ((lane >> 2) & 3);
    const int vh_shift = 2 * ((lane >> 3) & 1);

    bool valid[R];
    int safe_row[R];
    float total[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row_base + r;
        valid[r] = row < n_out_cur;
        safe_row[r] = rdna_rfl_i32(valid[r] ? row : 0);
#pragma unroll
        for (int c = 0; c < NC; ++c) total[r][c] = 0.0f;
    }

    auto eval_sb = [&](uint32_t vl, uint32_t vh_raw, int sc0, int sc1, int q8_idx) -> float {
        const uint32_t vh = vh_raw >> vh_shift;
        const int vi0 = sub32_bytes_fast((vl & 0x0f0f0f0fu) | ((vh << 4) & 0x30303030u));
        const int vi1 = sub32_bytes_fast(((vl >> 4) & 0x0f0f0f0fu) | (vh & 0x30303030u));
        const int u0 = s_qs[q8_idx * 8 + qi];
        const int u1 = s_qs[(q8_idx + 2) * 8 + qi];
        const float d8_0 = s_d8[q8_idx];
        const float d8_1 = s_d8[q8_idx + 2];
        const int dp0 = __mul24(STRATA_DP4A(vi0, u0, 0), sc0);
        const int dp1 = __mul24(STRATA_DP4A(vi1, u1, 0), sc1);
        float sumf = fmaf(d8_0, static_cast<float>(dp0), 0.0f);
        return fmaf(d8_1, static_cast<float>(dp1), sumf);
    };

    if constexpr (K_VAL == 512) {
        rdna_u32x2_a8 qlv[R], qhv[R];
        uint32_t sc0_p[R], sc1_p[R];
        float dk[R][2];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (valid[r]) {
                const std::size_t rp = static_cast<std::size_t>(safe_row[r]);
                const auto* ql_ptr = rdna_to_as1(rdna_rfl_ptr(qlp + rp * 256u));
                const auto* qh_ptr = rdna_to_as1(rdna_rfl_ptr(qhp + rp * 128u));
                const auto* sc_ptr = rdna_to_as1(rdna_rfl_ptr(scp_base + rp * 32u));
                const auto* d_ptr = rdna_to_as1(rdna_rfl_ptr(dp_base + rp * 4u));
                qlv[r] = rdna_as1_ld_u32x2<NT>(reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x2_a8*>(ql_ptr + lane * 8));
                qhv[r] = rdna_as1_ld_u32x2<NT>(reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x2_a8*>(qh_ptr + iqh * 8));
                const auto* scp2 = reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x2_a8*>(sc_ptr + half * 16);
                const rdna_u32x2_a8 sc0v = rdna_as1_ld_u32x2<NT>(scp2);
                const rdna_u32x2_a8 sc1v = rdna_as1_ld_u32x2<NT>(scp2 + 1);
                sc0_p[r] = ((sc0v.x >> sc_shift) & 0xffu) | (((sc0v.y >> sc_shift) & 0xffu) << 8);
                sc1_p[r] = ((sc1v.x >> sc_shift) & 0xffu) | (((sc1v.y >> sc_shift) & 0xffu) << 8);
                const uint32_t dv = rdna_as1_ld_u32<NT>(reinterpret_cast<const STRATA_RDNA_AS1 uint32_t*>(d_ptr));
                const float2 df = rdna_u32_to_half2_f2(dv);
                dk[r][0] = df.x;
                dk[r][1] = df.y;
            }
        }
        auto eval_col_512 = [&](int c) {
            const int q8_0 = c * kXs + bq8_offset;
            const int q8_1 = q8_0 + 8;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (valid[r]) {
                    const int s0a = static_cast<int>(static_cast<int8_t>(sc0_p[r] & 0xffu));
                    const int s1a = static_cast<int>(static_cast<int8_t>(sc1_p[r] & 0xffu));
                    const int s0b = static_cast<int>(static_cast<int8_t>((sc0_p[r] >> 8) & 0xffu));
                    const int s1b = static_cast<int>(static_cast<int8_t>((sc1_p[r] >> 8) & 0xffu));
                    const float sum0 = fmaf(dk[r][0], eval_sb(qlv[r].x, qhv[r].x, s0a, s1a, q8_0), 0.0f);
                    const float sum1 = fmaf(dk[r][1], eval_sb(qlv[r].y, qhv[r].y, s0b, s1b, q8_1), 0.0f);
                    total[r][c] = sum0 + sum1;
                }
            }
        };
        if constexpr (NC <= 4) {
#pragma unroll
            for (int c = 0; c < NC; ++c) eval_col_512(c);
        } else {
#pragma unroll 2
            for (int c = 0; c < NC; ++c) eval_col_512(c);
        }
    } else {
#pragma unroll 1
        for (int p = 0; p < kPassCnt; ++p) {
            rdna_u32x4_a16 qlv[R], qhv[R];
            uint32_t sc0_p[R], sc1_p[R];
            float dk[R][4];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (valid[r]) {
                    const std::size_t rp = static_cast<std::size_t>(safe_row[r]) * kPassCnt + p;
                    const auto* ql_ptr = rdna_to_as1(rdna_rfl_ptr(qlp + rp * 512u));
                    const auto* qh_ptr = rdna_to_as1(rdna_rfl_ptr(qhp + rp * 256u));
                    const auto* sc_ptr = rdna_to_as1(rdna_rfl_ptr(scp_base + rp * 64u));
                    const auto* d_ptr = rdna_to_as1(rdna_rfl_ptr(dp_base + rp * 8u));
                    qlv[r] = rdna_as1_ld_u32x4<NT>(reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x4_a16*>(ql_ptr + lane * 16));
                    qhv[r] = rdna_as1_ld_u32x4<NT>(reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x4_a16*>(qh_ptr + iqh * 16));
                    const auto* scp4 = reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x4_a16*>(sc_ptr + half * 32);
                    const rdna_u32x4_a16 sc0v = rdna_as1_ld_u32x4<NT>(scp4);
                    const rdna_u32x4_a16 sc1v = rdna_as1_ld_u32x4<NT>(scp4 + 1);
                    sc0_p[r] = ((sc0v.x >> sc_shift) & 0xffu) |
                               (((sc0v.y >> sc_shift) & 0xffu) << 8) |
                               (((sc0v.z >> sc_shift) & 0xffu) << 16) |
                               (((sc0v.w >> sc_shift) & 0xffu) << 24);
                    sc1_p[r] = ((sc1v.x >> sc_shift) & 0xffu) |
                               (((sc1v.y >> sc_shift) & 0xffu) << 8) |
                               (((sc1v.z >> sc_shift) & 0xffu) << 16) |
                               (((sc1v.w >> sc_shift) & 0xffu) << 24);
                    const rdna_u32x2_a8 dv = rdna_as1_ld_u32x2<NT>(reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x2_a8*>(d_ptr));
                    const float2 df0 = rdna_u32_to_half2_f2(dv.x);
                    const float2 df1 = rdna_u32_to_half2_f2(dv.y);
                    dk[r][0] = df0.x;
                    dk[r][1] = df0.y;
                    dk[r][2] = df1.x;
                    dk[r][3] = df1.y;
                }
            }
            auto eval_col_4sb = [&](int c) {
                if constexpr (K_VAL == 2048) {
                    const int idx_base = c * kXs + (2 * p) * 8 + bq8_offset;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if (valid[r]) {
                            const int s00 = static_cast<int>(static_cast<int8_t>(sc0_p[r] & 0xffu));
                            const int s10 = static_cast<int>(static_cast<int8_t>(sc1_p[r] & 0xffu));
                            const int s01 = static_cast<int>(static_cast<int8_t>((sc0_p[r] >> 8) & 0xffu));
                            const int s11 = static_cast<int>(static_cast<int8_t>((sc1_p[r] >> 8) & 0xffu));
                            const int s02 = static_cast<int>(static_cast<int8_t>((sc0_p[r] >> 16) & 0xffu));
                            const int s12 = static_cast<int>(static_cast<int8_t>((sc1_p[r] >> 16) & 0xffu));
                            const int s03 = static_cast<int>(static_cast<int8_t>((sc0_p[r] >> 24) & 0xffu));
                            const int s13 = static_cast<int>(static_cast<int8_t>((sc1_p[r] >> 24) & 0xffu));
                            float sa = fmaf(dk[r][0], eval_sb(qlv[r].x, qhv[r].x, s00, s10, idx_base), 0.0f);
                            sa       = fmaf(dk[r][1], eval_sb(qlv[r].y, qhv[r].y, s01, s11, idx_base + 32), sa);
                            float sb_acc = fmaf(dk[r][2], eval_sb(qlv[r].z, qhv[r].z, s02, s12, idx_base + 8), 0.0f);
                            sb_acc       = fmaf(dk[r][3], eval_sb(qlv[r].w, qhv[r].w, s03, s13, idx_base + 40), sb_acc);
                            total[r][c] = (p == 0) ? (sa + sb_acc) : ((total[r][c] + sa) + sb_acc);
                        }
                    }
                } else {
                    const int idx_base = c * kXs + p * 8 + bq8_offset;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if (valid[r]) {
                            const int s00 = static_cast<int>(static_cast<int8_t>(sc0_p[r] & 0xffu));
                            const int s10 = static_cast<int>(static_cast<int8_t>(sc1_p[r] & 0xffu));
                            const int s01 = static_cast<int>(static_cast<int8_t>((sc0_p[r] >> 8) & 0xffu));
                            const int s11 = static_cast<int>(static_cast<int8_t>((sc1_p[r] >> 8) & 0xffu));
                            const int s02 = static_cast<int>(static_cast<int8_t>((sc0_p[r] >> 16) & 0xffu));
                            const int s12 = static_cast<int>(static_cast<int8_t>((sc1_p[r] >> 16) & 0xffu));
                            const int s03 = static_cast<int>(static_cast<int8_t>((sc0_p[r] >> 24) & 0xffu));
                            const int s13 = static_cast<int>(static_cast<int8_t>((sc1_p[r] >> 24) & 0xffu));
                            float s = fmaf(dk[r][0], eval_sb(qlv[r].x, qhv[r].x, s00, s10, idx_base), 0.0f);
                            s       = fmaf(dk[r][1], eval_sb(qlv[r].y, qhv[r].y, s01, s11, idx_base + 32), s);
                            s       = fmaf(dk[r][2], eval_sb(qlv[r].z, qhv[r].z, s02, s12, idx_base + 64), s);
                            s       = fmaf(dk[r][3], eval_sb(qlv[r].w, qhv[r].w, s03, s13, idx_base + 96), s);
                            total[r][c] = (p == 0) ? s : (total[r][c] + s);
                        }
                    }
                }
            };
            if constexpr (NC <= 4) {
#pragma unroll
                for (int c = 0; c < NC; ++c) eval_col_4sb(c);
            } else {
#pragma unroll 2
                for (int c = 0; c < NC; ++c) eval_col_4sb(c);
            }
        }
    }

    constexpr int P = s26ts::pow2_ceil(NC);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (!valid[r]) continue;
        float v[P];
#pragma unroll
        for (int c = 0; c < NC; ++c) v[c] = total[r][c];
#pragma unroll
        for (int c = NC; c < P; ++c) v[c] = 0.0f;
        const float sum = s26ts::tsum<P>(v, lane);
        const int c = s26ts::tsum_token<P>(lane);
        if (lane == s26ts::tsum_lane<P>(c) && c < NC) {
            yp[static_cast<std::size_t>(c) * n_out_cur + (row_base + r)] = sum;
        }
    }
#endif
}

template <int K_VAL, int R, bool NT = false>
void q6k_repack_w32_launch_kr(const Q6KRepackW32& a, const Q6KRepackW32* bp, const Q81* x,
                              float* y1, float* y2, int nc, unsigned blocks, cudaStream_t s) {
    const uint8_t* ql2 = bp ? bp->ql : nullptr;
    const uint8_t* qh2 = bp ? bp->qh : nullptr;
    const uint8_t* sc2 = bp ? bp->sc : nullptr;
    const uint8_t* d2  = bp ? bp->d  : nullptr;
    const int n_out2   = bp ? bp->n_out : 0;
    switch (nc) {
        case 1: rdna_q6k_repack_kernel<1, K_VAL, R, NT><<<blocks, 256, 0, s>>>(a.ql, a.qh, a.sc, a.d, x, y1, a.n_out, ql2, qh2, sc2, d2, y2, n_out2); break;
        case 2: rdna_q6k_repack_kernel<2, K_VAL, R, NT><<<blocks, 256, 0, s>>>(a.ql, a.qh, a.sc, a.d, x, y1, a.n_out, ql2, qh2, sc2, d2, y2, n_out2); break;
        case 3: rdna_q6k_repack_kernel<3, K_VAL, R, NT><<<blocks, 256, 0, s>>>(a.ql, a.qh, a.sc, a.d, x, y1, a.n_out, ql2, qh2, sc2, d2, y2, n_out2); break;
        case 4: rdna_q6k_repack_kernel<4, K_VAL, R, NT><<<blocks, 256, 0, s>>>(a.ql, a.qh, a.sc, a.d, x, y1, a.n_out, ql2, qh2, sc2, d2, y2, n_out2); break;
        case 5: rdna_q6k_repack_kernel<5, K_VAL, R, NT><<<blocks, 256, 0, s>>>(a.ql, a.qh, a.sc, a.d, x, y1, a.n_out, ql2, qh2, sc2, d2, y2, n_out2); break;
        case 6: rdna_q6k_repack_kernel<6, K_VAL, R, NT><<<blocks, 256, 0, s>>>(a.ql, a.qh, a.sc, a.d, x, y1, a.n_out, ql2, qh2, sc2, d2, y2, n_out2); break;
        case 7: rdna_q6k_repack_kernel<7, K_VAL, R, NT><<<blocks, 256, 0, s>>>(a.ql, a.qh, a.sc, a.d, x, y1, a.n_out, ql2, qh2, sc2, d2, y2, n_out2); break;
        default: rdna_q6k_repack_kernel<8, K_VAL, R, NT><<<blocks, 256, 0, s>>>(a.ql, a.qh, a.sc, a.d, x, y1, a.n_out, ql2, qh2, sc2, d2, y2, n_out2); break;
    }
}

template <int R, bool NT = false>
void q6k_repack_w32_launch_r(const Q6KRepackW32& a, const Q6KRepackW32* bp, const Q81* x,
                             float* y1, float* y2, int nc, cudaStream_t s) {
    const unsigned blocks = static_cast<unsigned>(
        (a.n_out + 8 * R - 1) / (8 * R) + (bp ? (bp->n_out + 8 * R - 1) / (8 * R) : 0));
    if (a.n_in == 512)       q6k_repack_w32_launch_kr<512,  R, NT>(a, bp, x, y1, y2, nc, blocks, s);
    else if (a.n_in == 2048) q6k_repack_w32_launch_kr<2048, R, NT>(a, bp, x, y1, y2, nc, blocks, s);
    else                     q6k_repack_w32_launch_kr<4096, R, NT>(a, bp, x, y1, y2, nc, blocks, s);
}

bool alloc_q6k_repack_w32(const void* w, int n_in, int n_out, int dev, cudaStream_t s, Q6KRepackW32& out) {
    if (!w || n_out <= 0) return false;
    if (n_in != 512 && n_in != 2048 && n_in != 4096) return false;
    const std::size_t nsb = static_cast<std::size_t>(n_in / QK);
    const std::size_t ql_bytes = q6k_w32_align256(static_cast<std::size_t>(n_out) * nsb * 128u);
    const std::size_t qh_bytes = q6k_w32_align256(static_cast<std::size_t>(n_out) * nsb * 64u);
    const std::size_t sc_bytes = q6k_w32_align256(static_cast<std::size_t>(n_out) * nsb * 16u);
    const std::size_t d_bytes  = q6k_w32_align256(static_cast<std::size_t>(n_out) * nsb * 2u);
    void* buf = nullptr;
    if (cudaMalloc(&buf, ql_bytes + qh_bytes + sc_bytes + d_bytes) != cudaSuccess || !buf) {
        (void) cudaGetLastError();
        return false;
    }
    auto* base = static_cast<uint8_t*>(buf);
    out.buf = buf;
    out.ql = base;
    out.qh = base + ql_bytes;
    out.sc = base + ql_bytes + qh_bytes;
    out.d  = base + ql_bytes + qh_bytes + sc_bytes;
    out.n_in = n_in;
    out.n_out = n_out;
    out.dev = dev;
    repack_q6k_w32_kernel<<<static_cast<unsigned>(n_out), 256, 0, s>>>(
        static_cast<const uint8_t*>(w), out.ql, out.qh, out.sc, out.d, n_in, n_out);
    if (cudaGetLastError() != cudaSuccess) {
        (void) cudaFree(buf);
        out = Q6KRepackW32{};
        return false;
    }
    return true;
}

bool run_q6k_repack_selftest_once(int dev) {
    if (dev < 0 || dev >= 64) return false;
    const int cached = g_q6k_repack_w32_st_state[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached == 2;

    std::lock_guard<std::mutex> lk(g_q6k_repack_w32_st_mu);
    const int again = g_q6k_repack_w32_st_state[dev].load(std::memory_order_acquire);
    if (again != 0) return again == 2;

    struct BypassGuard {
        bool prev;
        explicit BypassGuard() : prev(g_q6k_repack_w32_bypass) { g_q6k_repack_w32_bypass = true; }
        ~BypassGuard() { g_q6k_repack_w32_bypass = prev; }
    };

    auto next_u32 = [](uint32_t& rng) -> uint32_t {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };
    auto make_fp16_u16 = [](uint32_t r) -> uint16_t {
        const uint16_t sign = static_cast<uint16_t>((r >> 31) & 1u);
        const uint16_t exp = static_cast<uint16_t>(10u + ((r >> 16) % 6u));
        const uint16_t mant = static_cast<uint16_t>(r & 0x3ffu);
        return static_cast<uint16_t>((sign << 15) | (exp << 10) | mant);
    };

    bool ok = true;
    int fail_k = 0, fail_nc = 0, fail_r = 0;
    const int k_list[3] = {512, 2048, 4096};
    const int nc_list[2] = {1, 4};
    constexpr int kTestRows = 21;
    uint32_t rng = 0x51a7a632u;

    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess || !st) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "[strata][rdna_q6k_repack] selftest dev=%d FAIL (stream create) - disabling\n", dev);
        g_q6k_repack_w32_disabled.store(true, std::memory_order_release);
        g_q6k_repack_w32_st_state[dev].store(1, std::memory_order_release);
        return false;
    }

    for (int ki = 0; ki < 3 && ok; ++ki) {
        const int n_in = k_list[ki];
        const int nsb = n_in / QK;
        const int xs = n_in / 32;
        const std::size_t w_bytes = static_cast<std::size_t>(kTestRows) * nsb * BB_Q6K;
        const std::size_t x_cnt = static_cast<std::size_t>(4) * xs;
        const std::size_t x_bytes = x_cnt * sizeof(Q81);
        const std::size_t y_cnt = static_cast<std::size_t>(4) * kTestRows;
        const std::size_t y_bytes = y_cnt * sizeof(float);

        std::vector<uint8_t> h_w(w_bytes);
        std::vector<Q81> h_x(x_cnt);
        for (std::size_t b = 0; b < static_cast<std::size_t>(kTestRows) * nsb; ++b) {
            uint8_t* blk = h_w.data() + b * BB_Q6K;
            for (int i = 0; i < 208; ++i) {
                blk[i] = static_cast<uint8_t>(next_u32(rng) & 0xffu);
            }
            const uint16_t d16 = make_fp16_u16(next_u32(rng));
            std::memcpy(blk + 208, &d16, sizeof(d16));
        }
        for (std::size_t i = 0; i < x_cnt; ++i) {
            const uint16_t lo = make_fp16_u16(next_u32(rng));
            const uint32_t ds32 = static_cast<uint32_t>(lo) | (0x3c00u << 16);
            std::memcpy(&h_x[i].ds, &ds32, sizeof(ds32));
            for (int q = 0; q < 32; ++q) {
                h_x[i].qs[q] = static_cast<int8_t>(static_cast<int>(next_u32(rng) % 255u) - 127);
            }
        }

        void* d_w = nullptr;
        void* d_x = nullptr;
        float* d_y_ref = nullptr;
        float* d_y_got = nullptr;
        if (cudaMalloc(&d_w, w_bytes) != cudaSuccess ||
            cudaMalloc(&d_x, x_bytes) != cudaSuccess ||
            cudaMalloc(&d_y_ref, y_bytes) != cudaSuccess ||
            cudaMalloc(&d_y_got, y_bytes) != cudaSuccess ||
            cudaMemcpyAsync(d_w, h_w.data(), w_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(d_x, h_x.data(), x_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess) {
            (void) cudaGetLastError();
            if (d_w) (void) cudaFree(d_w);
            if (d_x) (void) cudaFree(d_x);
            if (d_y_ref) (void) cudaFree(d_y_ref);
            if (d_y_got) (void) cudaFree(d_y_got);
            ok = false;
            fail_k = n_in;
            break;
        }

        Q6KRepackW32 rep{};
        if (!alloc_q6k_repack_w32(d_w, n_in, kTestRows, dev, st, rep)) {
            ok = false;
            fail_k = n_in;
        }
        if (ok && cudaStreamSynchronize(st) != cudaSuccess) {
            (void) cudaGetLastError();
            ok = false;
            fail_k = n_in;
        }

        std::vector<float> h_ref(y_cnt);
        std::vector<float> h_got(y_cnt);
        for (int nci = 0; nci < 2 && ok; ++nci) {
            const int nc = nc_list[nci];
            const std::size_t n_elem = static_cast<std::size_t>(nc) * kTestRows;
            if (cudaMemsetAsync(d_y_ref, 0, n_elem * sizeof(float), st) != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
                fail_k = n_in; fail_nc = nc;
                break;
            }
            try {
                BypassGuard bg;
                native_q6_k_mmvq(d_w, d_x, d_y_ref, n_in, kTestRows, nc, st);
            } catch (...) {
                (void) cudaGetLastError();
                ok = false;
                fail_k = n_in; fail_nc = nc;
                break;
            }
            if (cudaGetLastError() != cudaSuccess ||
                cudaMemcpyAsync(h_ref.data(), d_y_ref, n_elem * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
                fail_k = n_in; fail_nc = nc;
                break;
            }
            for (int r = 1; r <= 2 && ok; ++r) {
                if (cudaMemsetAsync(d_y_got, 0, n_elem * sizeof(float), st) != cudaSuccess) {
                    (void) cudaGetLastError();
                    ok = false;
                    fail_k = n_in; fail_nc = nc; fail_r = r;
                    break;
                }
                if (r == 2) q6k_repack_w32_launch_r<2>(rep, nullptr, static_cast<const Q81*>(d_x), d_y_got, nullptr, nc, st);
                else        q6k_repack_w32_launch_r<1>(rep, nullptr, static_cast<const Q81*>(d_x), d_y_got, nullptr, nc, st);
                if (cudaGetLastError() != cudaSuccess ||
                    cudaMemcpyAsync(h_got.data(), d_y_got, n_elem * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                    cudaStreamSynchronize(st) != cudaSuccess) {
                    (void) cudaGetLastError();
                    ok = false;
                    fail_k = n_in; fail_nc = nc; fail_r = r;
                    break;
                }
                for (std::size_t i = 0; i < n_elem; ++i) {
                    uint32_t rb = 0, gb = 0;
                    std::memcpy(&rb, &h_ref[i], 4);
                    std::memcpy(&gb, &h_got[i], 4);
                    if (rb != gb) {
                        ok = false;
                        fail_k = n_in; fail_nc = nc; fail_r = r;
                        break;
                    }
                }
            }
        }
        (void) cudaStreamSynchronize(st);
        if (rep.buf) (void) cudaFree(rep.buf);
        (void) cudaFree(d_w);
        (void) cudaFree(d_x);
        (void) cudaFree(d_y_ref);
        (void) cudaFree(d_y_got);
    }
    (void) cudaStreamDestroy(st);

    if (!ok) {
        std::fprintf(stderr, "[strata][rdna_q6k_repack] selftest dev=%d FAIL (K=%d NC=%d R=%d) - disabling\n",
                     dev, fail_k, fail_nc, fail_r);
        g_q6k_repack_w32_disabled.store(true, std::memory_order_release);
        g_q6k_repack_w32_st_state[dev].store(1, std::memory_order_release);
        return false;
    }
    std::fprintf(stderr, "[strata][rdna_q6k_repack] selftest dev=%d 0-diff PASS\n", dev);
    g_q6k_repack_w32_st_state[dev].store(2, std::memory_order_release);
    return true;
}

bool rdna_q6k_repack_pair2(const void* w1, const void* w2, const void* xq, float* y1, float* y2,
                           int n_in, int n_out1, int n_out2, int ncols, void* stream) {
    if (g_q6k_repack_w32_bypass || !rdna_q6k_repack_on()) return false;
    if (!g_q6k_repack_w32_any.load(std::memory_order_acquire)) return false;
    if (!w1 || !xq || !y1 || ncols < 1 || ncols > 16) return false;
    if (n_in != 512 && n_in != 2048 && n_in != 4096) return false;
    if (n_out1 <= 0 || (w2 != nullptr && (!y2 || n_out2 <= 0))) return false;
    if ((reinterpret_cast<std::uintptr_t>(xq) & 3u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(y1) & 3u) != 0u ||
        (w2 != nullptr && (reinterpret_cast<std::uintptr_t>(y2) & 3u) != 0u)) return false;

    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev < 0 || cur_dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }

    Q6KRepackW32 a{};
    Q6KRepackW32 b{};
    {
        std::lock_guard<std::mutex> lk(g_q6k_repack_w32_mu);
        const auto& m = q6k_repack_w32_map();
        const auto it1 = m.find(w1);
        if (it1 == m.end() || it1->second.dev != cur_dev ||
            it1->second.n_in != n_in || it1->second.n_out != n_out1) {
            return false;
        }
        a = it1->second;
        if (w2 != nullptr) {
            const auto it2 = m.find(w2);
            if (it2 == m.end() || it2->second.dev != cur_dev ||
                it2->second.n_in != n_in || it2->second.n_out != n_out2) {
                return false;
            }
            b = it2->second;
        }
    }

    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int xs = n_in / 32;
    const int r_pref = rdna_q6k_rows_pref();
    const int max_out = w2 ? (n_out1 > n_out2 ? n_out1 : n_out2) : n_out1;
    const bool use_nt = rdna_dense_use_nt(n_out1, w2, n_out2, 0);
    const Q6KRepackW32* bp = w2 ? &b : nullptr;
    int c0 = 0;
    while (c0 < ncols) {
        const int rem = ncols - c0;
        const int nc = rem > 8 ? (rem == 9 ? 5 : 8) : rem;
        int r = r_pref;
        if (nc > 4 || max_out <= 2048) r = 1;
        const Q81* xc = x + static_cast<std::size_t>(c0) * xs;
        float* y1c = y1 + static_cast<std::size_t>(c0) * n_out1;
        float* y2c = y2 ? (y2 + static_cast<std::size_t>(c0) * n_out2) : nullptr;
        if (use_nt) {
            if (r == 2) q6k_repack_w32_launch_r<2, true >(a, bp, xc, y1c, y2c, nc, s);
            else        q6k_repack_w32_launch_r<1, true >(a, bp, xc, y1c, y2c, nc, s);
        } else {
            if (r == 2) q6k_repack_w32_launch_r<2, false>(a, bp, xc, y1c, y2c, nc, s);
            else        q6k_repack_w32_launch_r<1, false>(a, bp, xc, y1c, y2c, nc, s);
        }
        c0 += nc;
    }
    return true;
}

bool run_rdna_mmvq_v2_selftest_body(int dev) {
    std::lock_guard<std::mutex> lk(g_rdna_mmvq_v2_st_mu);
    const int again = g_rdna_mmvq_v2_st_state[dev].load(std::memory_order_acquire);
    if (again != 0) return again == 2;

    auto next_u32 = [](uint32_t& rng) -> uint32_t {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };
    auto make_fp16_u16 = [](uint32_t r) -> uint16_t {
        const uint16_t sign = static_cast<uint16_t>((r >> 31) & 1u);
        const uint16_t exp = static_cast<uint16_t>(10u + ((r >> 16) % 6u));
        const uint16_t mant = static_cast<uint16_t>(r & 0x3ffu);
        return static_cast<uint16_t>((sign << 15) | (exp << 10) | mant);
    };

    bool ok = true;
    int fail_kind = 0, fail_k = 0, fail_nc = 0, fail_r = 0, fail_nt = 0, fail_rows = 0;
    const int k_list[3] = {512, 2048, 4096};
    const int nc_list[6] = {1, 2, 3, 4, 5, 8};
    const int row_list[2] = {21, 32};
    constexpr int kMaxRows = 64;
    constexpr int kMaxNc = 8;
    constexpr int kBB_Q4K = 144;
    uint32_t rng = 0x72d4a201u;

    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess || !st) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "[strata][rdna_mmvq_v2] selftest dev=%d FAIL (stream create) - disabling\n", dev);
        g_rdna_mmvq_v2_disabled[dev].store(true, std::memory_order_release);
        g_rdna_mmvq_v2_st_state[dev].store(1, std::memory_order_release);
        return false;
    }

    // 1. Q6_K and Q4_K exact MMVQ 0-diff selftest (K = 512, 2048, 4096; NC = 1..4; R = 1,2; NT = 0,1; rows = 21,32)
    for (int ki = 0; ki < 3 && ok; ++ki) {
        const int n_in = k_list[ki];
        const int nsb = n_in / QK;
        const int xs = n_in / 32;
        const std::size_t w6_bytes = static_cast<std::size_t>(kMaxRows) * nsb * BB_Q6K;
        const std::size_t w4_bytes = static_cast<std::size_t>(kMaxRows) * nsb * kBB_Q4K;
        const std::size_t x_cnt = static_cast<std::size_t>(kMaxNc) * xs;
        const std::size_t x_bytes = x_cnt * sizeof(Q81);
        const std::size_t y_cnt = static_cast<std::size_t>(kMaxNc) * kMaxRows;
        const std::size_t y_bytes = y_cnt * sizeof(float);

        std::vector<uint8_t> h_w6(w6_bytes);
        std::vector<uint8_t> h_w4(w4_bytes);
        std::vector<Q81> h_x(x_cnt);
        for (std::size_t b = 0; b < static_cast<std::size_t>(kMaxRows) * nsb; ++b) {
            uint8_t* blk6 = h_w6.data() + b * BB_Q6K;
            for (int i = 0; i < 208; ++i) blk6[i] = static_cast<uint8_t>(next_u32(rng) & 0xffu);
            const uint16_t d6 = make_fp16_u16(next_u32(rng));
            std::memcpy(blk6 + 208, &d6, sizeof(d6));

            uint8_t* blk4 = h_w4.data() + b * kBB_Q4K;
            const uint16_t d4 = make_fp16_u16(next_u32(rng));
            const uint16_t m4 = make_fp16_u16(next_u32(rng));
            std::memcpy(blk4 + 0, &d4, sizeof(d4));
            std::memcpy(blk4 + 2, &m4, sizeof(m4));
            for (int i = 4; i < kBB_Q4K; ++i) blk4[i] = static_cast<uint8_t>(next_u32(rng) & 0xffu);
        }
        for (std::size_t i = 0; i < x_cnt; ++i) {
            const uint16_t lo = make_fp16_u16(next_u32(rng));
            const uint32_t ds32 = static_cast<uint32_t>(lo) | (0x3c00u << 16);
            std::memcpy(&h_x[i].ds, &ds32, sizeof(ds32));
            for (int q = 0; q < 32; ++q) {
                h_x[i].qs[q] = static_cast<int8_t>(static_cast<int>(next_u32(rng) % 255u) - 127);
            }
        }

        void* d_w6 = nullptr;
        void* d_w4 = nullptr;
        void* d_x = nullptr;
        float* d_y_ref = nullptr;
        float* d_y_got = nullptr;
        if (cudaMalloc(&d_w6, w6_bytes) != cudaSuccess ||
            cudaMalloc(&d_w4, w4_bytes) != cudaSuccess ||
            cudaMalloc(&d_x, x_bytes) != cudaSuccess ||
            cudaMalloc(&d_y_ref, y_bytes) != cudaSuccess ||
            cudaMalloc(&d_y_got, y_bytes) != cudaSuccess ||
            cudaMemcpyAsync(d_w6, h_w6.data(), w6_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(d_w4, h_w4.data(), w4_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(d_x, h_x.data(), x_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess) {
            (void) cudaGetLastError();
            ok = false;
            fail_kind = 1; fail_k = n_in;
        } else {
            const auto* w6_u8 = static_cast<const uint8_t*>(d_w6);
            const auto* w4_u8 = static_cast<const uint8_t*>(d_w4);
            const auto* x_q = static_cast<const Q81*>(d_x);
            std::vector<float> h_ref(y_cnt);
            std::vector<float> h_got(y_cnt);

            for (int ri = 0; ri < 2 && ok; ++ri) {
                const int n_out = row_list[ri];
                for (int nti = 0; nti < 2 && ok; ++nti) {
                    const bool nt = (nti != 0);
                    for (int nci = 0; nci < 6 && ok; ++nci) {
                        const int nc = nc_list[nci];
                        const std::size_t n_elem = static_cast<std::size_t>(nc) * n_out;
                        const std::size_t smem6 = static_cast<std::size_t>(nc) * xs * 36u;
                        const std::size_t smem4 = static_cast<std::size_t>(nc) * xs * 44u;
                        for (int r = 1; r <= 2 && ok; ++r) {
                            // Test Q6_K V2 vs V1
                            if (cudaMemsetAsync(d_y_ref, 0, n_elem * sizeof(float), st) != cudaSuccess ||
                                cudaMemsetAsync(d_y_got, 0, n_elem * sizeof(float), st) != cudaSuccess) {
                                (void) cudaGetLastError();
                                ok = false; fail_kind = 6; fail_k = n_in; fail_nc = nc; fail_r = r; fail_nt = nti; fail_rows = n_out;
                                break;
                            }
                            q6k_launch_exact_lds(w6_u8, x_q, d_y_ref, n_in, n_out, nc, r, nt, st, nullptr, nullptr, 0, smem6);
                            q6k_launch_exact_lds_v2(w6_u8, x_q, d_y_got, n_in, n_out, nc, r, nt, st, nullptr, nullptr, 0, smem6);
                            if (cudaGetLastError() != cudaSuccess ||
                                cudaMemcpyAsync(h_ref.data(), d_y_ref, n_elem * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                                cudaMemcpyAsync(h_got.data(), d_y_got, n_elem * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                                cudaStreamSynchronize(st) != cudaSuccess ||
                                std::memcmp(h_ref.data(), h_got.data(), n_elem * sizeof(float)) != 0) {
                                (void) cudaGetLastError();
                                ok = false; fail_kind = 6; fail_k = n_in; fail_nc = nc; fail_r = r; fail_nt = nti; fail_rows = n_out;
                                break;
                            }

                            // Test Q4_K V2 vs V1
                            if (cudaMemsetAsync(d_y_ref, 0, n_elem * sizeof(float), st) != cudaSuccess ||
                                cudaMemsetAsync(d_y_got, 0, n_elem * sizeof(float), st) != cudaSuccess) {
                                (void) cudaGetLastError();
                                ok = false; fail_kind = 4; fail_k = n_in; fail_nc = nc; fail_r = r; fail_nt = nti; fail_rows = n_out;
                                break;
                            }
                            q4k_launch_exact_lds(w4_u8, x_q, d_y_ref, n_in, n_out, nc, r, st, nullptr, nullptr, 0, smem4, nt);
                            q4k_launch_exact_lds_v2(w4_u8, x_q, d_y_got, n_in, n_out, nc, r, nt, st, nullptr, nullptr, 0, smem4);
                            if (cudaGetLastError() != cudaSuccess ||
                                cudaMemcpyAsync(h_ref.data(), d_y_ref, n_elem * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                                cudaMemcpyAsync(h_got.data(), d_y_got, n_elem * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                                cudaStreamSynchronize(st) != cudaSuccess ||
                                std::memcmp(h_ref.data(), h_got.data(), n_elem * sizeof(float)) != 0) {
                                (void) cudaGetLastError();
                                ok = false; fail_kind = 4; fail_k = n_in; fail_nc = nc; fail_r = r; fail_nt = nti; fail_rows = n_out;
                                break;
                            }
                        }
                    }
                }
            }

            // Paired (w2 != nullptr) Q6_K & Q4_K check on K == 2048
            if (ok && n_in == 2048) {
                const int n1 = 21, n2 = 27, pnc = 2, pr = 2;
                const std::size_t p_elem = static_cast<std::size_t>(pnc) * (n1 + n2);
                const std::size_t smem6p = static_cast<std::size_t>(pnc) * xs * 36u;
                const std::size_t smem4p = static_cast<std::size_t>(pnc) * xs * 44u;
                const uint8_t* w6_2 = w6_u8 + static_cast<std::size_t>(n1) * nsb * BB_Q6K;
                const uint8_t* w4_2 = w4_u8 + static_cast<std::size_t>(n1) * nsb * kBB_Q4K;
                float* d_y2_ref = d_y_ref + static_cast<std::size_t>(pnc) * n1;
                float* d_y2_got = d_y_got + static_cast<std::size_t>(pnc) * n1;
                if (cudaMemsetAsync(d_y_ref, 0, p_elem * sizeof(float), st) == cudaSuccess &&
                    cudaMemsetAsync(d_y_got, 0, p_elem * sizeof(float), st) == cudaSuccess) {
                    q6k_launch_exact_lds(w6_u8, x_q, d_y_ref, n_in, n1, pnc, pr, true, st, w6_2, d_y2_ref, n2, smem6p);
                    q6k_launch_exact_lds_v2(w6_u8, x_q, d_y_got, n_in, n1, pnc, pr, true, st, w6_2, d_y2_got, n2, smem6p);
                    if (cudaGetLastError() != cudaSuccess ||
                        cudaMemcpyAsync(h_ref.data(), d_y_ref, p_elem * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                        cudaMemcpyAsync(h_got.data(), d_y_got, p_elem * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                        cudaStreamSynchronize(st) != cudaSuccess ||
                        std::memcmp(h_ref.data(), h_got.data(), p_elem * sizeof(float)) != 0) {
                        ok = false; fail_kind = 16; fail_k = n_in; fail_nc = pnc; fail_r = pr; fail_nt = 1; fail_rows = n1 + n2;
                    }
                } else {
                    ok = false; fail_kind = 16; fail_k = n_in;
                }
                if (ok &&
                    cudaMemsetAsync(d_y_ref, 0, p_elem * sizeof(float), st) == cudaSuccess &&
                    cudaMemsetAsync(d_y_got, 0, p_elem * sizeof(float), st) == cudaSuccess) {
                    q4k_launch_exact_lds(w4_u8, x_q, d_y_ref, n_in, n1, pnc, pr, st, w4_2, d_y2_ref, n2, smem4p, true);
                    q4k_launch_exact_lds_v2(w4_u8, x_q, d_y_got, n_in, n1, pnc, pr, true, st, w4_2, d_y2_got, n2, smem4p);
                    if (cudaGetLastError() != cudaSuccess ||
                        cudaMemcpyAsync(h_ref.data(), d_y_ref, p_elem * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                        cudaMemcpyAsync(h_got.data(), d_y_got, p_elem * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                        cudaStreamSynchronize(st) != cudaSuccess ||
                        std::memcmp(h_ref.data(), h_got.data(), p_elem * sizeof(float)) != 0) {
                        ok = false; fail_kind = 14; fail_k = n_in; fail_nc = pnc; fail_r = pr; fail_nt = 1; fail_rows = n1 + n2;
                    }
                } else if (ok) {
                    ok = false; fail_kind = 14; fail_k = n_in;
                }
            }

            // Test head_argmax V2 vs V1 on K == 2048
            if (ok && n_in == 2048) {
                unsigned long long* d_sc_ref = nullptr;
                unsigned long long* d_sc_got = nullptr;
                uint32_t* d_nf_ref = nullptr;
                uint32_t* d_nf_got = nullptr;
                const std::size_t sc_bytes = static_cast<std::size_t>(kMaxNc) * sizeof(unsigned long long);
                const std::size_t nf_bytes = static_cast<std::size_t>(kMaxNc) * kHeadNfStride * sizeof(uint32_t);
                if (cudaMalloc(&d_sc_ref, sc_bytes) != cudaSuccess ||
                    cudaMalloc(&d_sc_got, sc_bytes) != cudaSuccess ||
                    cudaMalloc(&d_nf_ref, nf_bytes) != cudaSuccess ||
                    cudaMalloc(&d_nf_got, nf_bytes) != cudaSuccess) {
                    (void) cudaGetLastError();
                    ok = false; fail_kind = 8; fail_k = 2048;
                } else {
                    const int head_rows[2] = {53, 64};
                    std::vector<unsigned long long> h_sc_ref(kMaxNc), h_sc_got(kMaxNc);
                    std::vector<uint32_t> h_nf_ref(kMaxNc * kHeadNfStride), h_nf_got(kMaxNc * kHeadNfStride);
                    for (int hri = 0; hri < 2 && ok; ++hri) {
                        const int n_out_h = head_rows[hri];
                        for (int nci = 0; nci < 6 && ok; ++nci) {
                            const int nc = nc_list[nci];
                            for (int r = 1; r <= 2 && ok; ++r) {
                                if (cudaMemsetAsync(d_sc_ref, 0, sc_bytes, st) != cudaSuccess ||
                                    cudaMemsetAsync(d_sc_got, 0, sc_bytes, st) != cudaSuccess ||
                                    cudaMemsetAsync(d_nf_ref, 0, nf_bytes, st) != cudaSuccess ||
                                    cudaMemsetAsync(d_nf_got, 0, nf_bytes, st) != cudaSuccess) {
                                    (void) cudaGetLastError();
                                    ok = false; fail_kind = 8; fail_k = 2048; fail_nc = nc; fail_r = r; fail_rows = n_out_h;
                                    break;
                                }
                                q6k_launch_exact_lds_head_argmax(w6_u8, x_q, d_nf_ref, d_sc_ref, n_out_h, nc, r, st);
                                q6k_launch_exact_lds_head_argmax_v2(w6_u8, x_q, d_nf_got, d_sc_got, n_out_h, nc, r, st);
                                if (cudaGetLastError() != cudaSuccess ||
                                    cudaMemcpyAsync(h_sc_ref.data(), d_sc_ref, static_cast<std::size_t>(nc) * sizeof(unsigned long long), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                                    cudaMemcpyAsync(h_sc_got.data(), d_sc_got, static_cast<std::size_t>(nc) * sizeof(unsigned long long), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                                    cudaMemcpyAsync(h_nf_ref.data(), d_nf_ref, static_cast<std::size_t>(nc) * kHeadNfStride * sizeof(uint32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                                    cudaMemcpyAsync(h_nf_got.data(), d_nf_got, static_cast<std::size_t>(nc) * kHeadNfStride * sizeof(uint32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                                    cudaStreamSynchronize(st) != cudaSuccess ||
                                    std::memcmp(h_sc_ref.data(), h_sc_got.data(), static_cast<std::size_t>(nc) * sizeof(unsigned long long)) != 0 ||
                                    std::memcmp(h_nf_ref.data(), h_nf_got.data(), static_cast<std::size_t>(nc) * kHeadNfStride * sizeof(uint32_t)) != 0) {
                                    (void) cudaGetLastError();
                                    ok = false; fail_kind = 8; fail_k = 2048; fail_nc = nc; fail_r = r; fail_rows = n_out_h;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (d_sc_ref) (void) cudaFree(d_sc_ref);
                if (d_sc_got) (void) cudaFree(d_sc_got);
                if (d_nf_ref) (void) cudaFree(d_nf_ref);
                if (d_nf_got) (void) cudaFree(d_nf_got);
            }
        }

        (void) cudaStreamSynchronize(st);
        if (d_w6) (void) cudaFree(d_w6);
        if (d_w4) (void) cudaFree(d_w4);
        if (d_x) (void) cudaFree(d_x);
        if (d_y_ref) (void) cudaFree(d_y_ref);
        if (d_y_got) (void) cudaFree(d_y_got);
    }
    (void) cudaStreamDestroy(st);

    if (!ok) {
        std::fprintf(stderr, "[strata][rdna_mmvq_v2] selftest dev=%d FAIL (kind=%d K=%d NC=%d R=%d NT=%d rows=%d) - disabling\n",
                     dev, fail_kind, fail_k, fail_nc, fail_r, fail_nt, fail_rows);
        g_rdna_mmvq_v2_disabled[dev].store(true, std::memory_order_release);
        g_rdna_mmvq_v2_st_state[dev].store(1, std::memory_order_release);
        return false;
    }
    std::fprintf(stderr, "[strata][rdna_mmvq_v2] selftest dev=%d 0-diff PASS\n", dev);
    g_rdna_mmvq_v2_st_state[dev].store(2, std::memory_order_release);
    return true;
}

bool run_rdna_mmvq_v2_selftest_once(cudaStream_t call_stream) {
    if (!rdna_mmvq_v2_on()) return false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    const int cached = g_rdna_mmvq_v2_st_state[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached == 2;

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(call_stream, &cap);
    if (cap_err != cudaSuccess) (void) cudaGetLastError();
    const bool capturing = (cap_err == cudaSuccess && cap != cudaStreamCaptureStatusNone);
    if (!capturing) {
        return run_rdna_mmvq_v2_selftest_body(dev);
    }

    // Isolate one-time selftest allocations/launches from thread-local graph capture.
    bool ok = false;
    std::thread th([dev, &ok]() {
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        ok = run_rdna_mmvq_v2_selftest_body(dev);
    });
    th.join();
    return ok;
}

// -----------------------------------------------------------------------------
// STRATA_RDNA_DENSE_REPACK_W32=1 (opt-in, default 0, gfx1030 Wave32 only):
// Non-overlapping 512B/Wave32 SoA side-buffers keyed by (dev, w_raw) for Q4_K (12)
// and Q6_K (14), K in {2048, 4096}, T=1..8, single and pair2. Leaves raw weights untouched.
// -----------------------------------------------------------------------------

constexpr int kDenseTypeQ4K = 12;
constexpr int kDenseTypeQ6K = 14;
constexpr int kBB_Q4K = 144;

bool dev_is_gfx1030_w32_dev(int dev) {
    if (dev < 0 || dev >= 64) return false;
    static std::atomic<int> ok[64]{};
    int cached = ok[dev].load(std::memory_order_acquire);
    if (cached == 0) {
        int ws = 0;
        const bool ws_ok = cudaDeviceGetAttribute(&ws, hipDeviceAttributeWarpSize, dev) == cudaSuccess;
        if (!ws_ok) (void) cudaGetLastError();
        cudaDeviceProp p{};
        const bool prop_ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!prop_ok) (void) cudaGetLastError();
        cached = (ws_ok && ws == 32 && prop_ok && p.warpSize == 32 && gfx_arch_is(p.gcnArchName, "gfx1030")) ? 2 : 1;
        ok[dev].store(cached, std::memory_order_release);
    }
    return cached == 2;
}

int rdna_dense_repack_w32_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_RDNA_DENSE_REPACK_W32");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
    }();
    return mode;
}

bool rdna_dense_repack_w32_env_on() {
    return rdna_dense_repack_w32_mode() != 0;
}

bool rdna_dense_repack_w32_nt_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_RDNA_DENSE_REPACK_W32_NT");
        if (v == nullptr || v[0] == '\0') return false;
        return std::atoi(v) != 0;
    }();
    return on;
}

struct DenseRepackKey {
    int dev = -1;
    const void* ptr = nullptr;
    bool operator==(const DenseRepackKey& o) const noexcept {
        return dev == o.dev && ptr == o.ptr;
    }
};

struct DenseRepackKeyHash {
    std::size_t operator()(const DenseRepackKey& k) const noexcept {
        const std::size_t h1 = std::hash<const void*>{}(k.ptr);
        const std::size_t h2 = static_cast<std::size_t>(k.dev) * 0x9e3779b97f4a7c15ull;
        return h1 ^ (h2 + (h1 << 6) + (h1 >> 2));
    }
};

struct DenseRepackEntry {
    void* buf = nullptr;
    uint8_t* p0 = nullptr;  // Q4_K: qs, Q6_K: ql
    uint8_t* p1 = nullptr;  // Q4_K: sm, Q6_K: qh
    uint8_t* p2 = nullptr;  // Q4_K: dm, Q6_K: sc
    uint8_t* p3 = nullptr;  // Q4_K: nullptr, Q6_K: d
    int qtype = 0;
    int n_out = 0;
    int k_in = 0;
    int dev = -1;
};

std::mutex g_dense_repack_w32_mu;
std::unordered_map<DenseRepackKey, DenseRepackEntry, DenseRepackKeyHash>& dense_repack_w32_map() {
    static auto* m = new std::unordered_map<DenseRepackKey, DenseRepackEntry, DenseRepackKeyHash>();
    return *m;
}
std::atomic<bool> g_dense_repack_w32_any[64]{};
std::atomic<bool> g_dense_repack_w32_any_global{false};
std::atomic<bool> g_dense_repack_w32_disabled[64]{};
std::atomic<int> g_dense_repack_w32_st_state[64]{};
std::mutex g_dense_repack_w32_st_mu;
thread_local bool g_dense_repack_w32_bypass = false;

constexpr std::size_t dense_w32_align512(std::size_t n) {
    return (n + 511u) & ~std::size_t(511);
}

__device__ __forceinline__ uint32_t dense_ld32_any(const uint8_t* p) {
    if ((reinterpret_cast<std::uintptr_t>(p) & 1u) == 0u) {
        return ld32_b2<false>(p);
    }
    return ld32u(p);
}

__device__ __forceinline__ uint16_t dense_ld16_any(const uint8_t* p) {
    if ((reinterpret_cast<std::uintptr_t>(p) & 1u) == 0u) {
        return *reinterpret_cast<const uint16_t*>(p);
    }
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

__device__ __forceinline__ uint32_t rdna_dpp_xor8_u32(uint32_t v) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx906__) && !defined(__GFX9__)
    return static_cast<uint32_t>(__builtin_amdgcn_update_dpp(
        0, static_cast<int>(v), 0x168, 0xf, 0xf, false));
#elif defined(__gfx906__) || defined(__GFX9__)
    return static_cast<uint32_t>(__builtin_amdgcn_update_dpp(
        0, static_cast<int>(v), 0x128, 0xf, 0xf, false));
#else
    return __shfl_xor_sync(0xffffffffu, v, 8);
#endif
}

__device__ __forceinline__ void rdna_emit_q8_u16(
        uint32_t val, int& idx, int& f, int* __restrict__ s_qs, uint16_t* __restrict__ s_d8_u16) {
    if (f == 0) {
        s_d8_u16[idx] = static_cast<uint16_t>(val & 0xffffu);
    } else {
        s_qs[idx * 8 + (f - 1)] = static_cast<int>(val);
    }
    idx += 28;
    f += 4;
    if (f >= 9) {
        f -= 9;
        ++idx;
    }
}

template <int TOTAL_Q8>
__device__ __forceinline__ void rdna_stage_q8_flat_u16(
        const Q81* __restrict__ x, int* __restrict__ s_qs, uint16_t* __restrict__ s_d8_u16) {
    const int tid = static_cast<int>(threadIdx.x);
    const STRATA_RDNA_AS1 uint32_t* xp = reinterpret_cast<const STRATA_RDNA_AS1 uint32_t*>(
        rdna_to_as1(rdna_rfl_ptr(reinterpret_cast<const uint8_t*>(x))));
    constexpr int kTotalDw = TOTAL_Q8 * 9;
    constexpr int kFull = kTotalDw >> 8;
    constexpr int kRem = kTotalDw & 255;
    constexpr int kChunks4 = kFull >> 2;
    constexpr int kLeft = kFull & 3;

    int idx = tid / 9;
    int f = tid - idx * 9;

    if constexpr (kChunks4 > 0) {
#pragma unroll 1
        for (int ch = 0; ch < kChunks4; ++ch) {
            const uint32_t base_dw = static_cast<uint32_t>(ch * 1024 + tid);
            const uint32_t v0 = xp[base_dw + 0u];
            const uint32_t v1 = xp[base_dw + 256u];
            const uint32_t v2 = xp[base_dw + 512u];
            const uint32_t v3 = xp[base_dw + 768u];
            rdna_emit_q8_u16(v0, idx, f, s_qs, s_d8_u16);
            rdna_emit_q8_u16(v1, idx, f, s_qs, s_d8_u16);
            rdna_emit_q8_u16(v2, idx, f, s_qs, s_d8_u16);
            rdna_emit_q8_u16(v3, idx, f, s_qs, s_d8_u16);
        }
    }
    if constexpr (kLeft > 0 || kRem > 0) {
        constexpr uint32_t kTailStart = static_cast<uint32_t>(kChunks4 * 1024);
        const uint32_t tail_dw = kTailStart + static_cast<uint32_t>(tid);
        const uint32_t t0 = (kLeft > 0 || (kLeft == 0 && tid < kRem)) ? xp[tail_dw] : 0u;
        const uint32_t t1 = (kLeft > 1 || (kLeft == 1 && tid < kRem)) ? xp[tail_dw + 256u] : 0u;
        const uint32_t t2 = (kLeft > 2 || (kLeft == 2 && tid < kRem)) ? xp[tail_dw + 512u] : 0u;
        const uint32_t t3 = (kLeft == 3 && tid < kRem)                ? xp[tail_dw + 768u] : 0u;
        if constexpr (kLeft > 0) {
            rdna_emit_q8_u16(t0, idx, f, s_qs, s_d8_u16);
        } else if constexpr (kRem > 0) {
            if (tid < kRem) rdna_emit_q8_u16(t0, idx, f, s_qs, s_d8_u16);
        }
        if constexpr (kLeft > 1) {
            rdna_emit_q8_u16(t1, idx, f, s_qs, s_d8_u16);
        } else if constexpr (kLeft == 1 && kRem > 0) {
            if (tid < kRem) rdna_emit_q8_u16(t1, idx, f, s_qs, s_d8_u16);
        }
        if constexpr (kLeft > 2) {
            rdna_emit_q8_u16(t2, idx, f, s_qs, s_d8_u16);
        } else if constexpr (kLeft == 2 && kRem > 0) {
            if (tid < kRem) rdna_emit_q8_u16(t2, idx, f, s_qs, s_d8_u16);
        }
        if constexpr (kLeft == 3 && kRem > 0) {
            if (tid < kRem) rdna_emit_q8_u16(t3, idx, f, s_qs, s_d8_u16);
        }
    }
}

__device__ __forceinline__ void rdna_emit_q8_f32(
        uint32_t val, int& idx, int& f, int* __restrict__ s_qs, float* __restrict__ s_d8) {
    if (f == 0) {
        s_d8[idx] = __half2float(__ushort_as_half(static_cast<uint16_t>(val & 0xffffu)));
    } else {
        s_qs[idx * 8 + (f - 1)] = static_cast<int>(val);
    }
    idx += 28;
    f += 4;
    if (f >= 9) {
        f -= 9;
        ++idx;
    }
}

template <int TOTAL_Q8>
__device__ __forceinline__ void rdna_stage_q8_flat_f32(
        const Q81* __restrict__ x, int* __restrict__ s_qs, float* __restrict__ s_d8) {
    const int tid = static_cast<int>(threadIdx.x);
    const STRATA_RDNA_AS1 uint32_t* xp = reinterpret_cast<const STRATA_RDNA_AS1 uint32_t*>(
        rdna_to_as1(rdna_rfl_ptr(reinterpret_cast<const uint8_t*>(x))));
    constexpr int kTotalDw = TOTAL_Q8 * 9;
    constexpr int kFull = kTotalDw >> 8;
    constexpr int kRem = kTotalDw & 255;
    constexpr int kChunks4 = kFull >> 2;
    constexpr int kLeft = kFull & 3;

    int idx = tid / 9;
    int f = tid - idx * 9;

    if constexpr (kChunks4 > 0) {
#pragma unroll 1
        for (int ch = 0; ch < kChunks4; ++ch) {
            const uint32_t base_dw = static_cast<uint32_t>(ch * 1024 + tid);
            const uint32_t v0 = xp[base_dw + 0u];
            const uint32_t v1 = xp[base_dw + 256u];
            const uint32_t v2 = xp[base_dw + 512u];
            const uint32_t v3 = xp[base_dw + 768u];
            rdna_emit_q8_f32(v0, idx, f, s_qs, s_d8);
            rdna_emit_q8_f32(v1, idx, f, s_qs, s_d8);
            rdna_emit_q8_f32(v2, idx, f, s_qs, s_d8);
            rdna_emit_q8_f32(v3, idx, f, s_qs, s_d8);
        }
    }
    if constexpr (kLeft > 0 || kRem > 0) {
        constexpr uint32_t kTailStart = static_cast<uint32_t>(kChunks4 * 1024);
        const uint32_t tail_dw = kTailStart + static_cast<uint32_t>(tid);
        const uint32_t t0 = (kLeft > 0 || (kLeft == 0 && tid < kRem)) ? xp[tail_dw] : 0u;
        const uint32_t t1 = (kLeft > 1 || (kLeft == 1 && tid < kRem)) ? xp[tail_dw + 256u] : 0u;
        const uint32_t t2 = (kLeft > 2 || (kLeft == 2 && tid < kRem)) ? xp[tail_dw + 512u] : 0u;
        const uint32_t t3 = (kLeft == 3 && tid < kRem)                ? xp[tail_dw + 768u] : 0u;
        if constexpr (kLeft > 0) {
            rdna_emit_q8_f32(t0, idx, f, s_qs, s_d8);
        } else if constexpr (kRem > 0) {
            if (tid < kRem) rdna_emit_q8_f32(t0, idx, f, s_qs, s_d8);
        }
        if constexpr (kLeft > 1) {
            rdna_emit_q8_f32(t1, idx, f, s_qs, s_d8);
        } else if constexpr (kLeft == 1 && kRem > 0) {
            if (tid < kRem) rdna_emit_q8_f32(t1, idx, f, s_qs, s_d8);
        }
        if constexpr (kLeft > 2) {
            rdna_emit_q8_f32(t2, idx, f, s_qs, s_d8);
        } else if constexpr (kLeft == 2 && kRem > 0) {
            if (tid < kRem) rdna_emit_q8_f32(t2, idx, f, s_qs, s_d8);
        }
        if constexpr (kLeft == 3 && kRem > 0) {
            if (tid < kRem) rdna_emit_q8_f32(t3, idx, f, s_qs, s_d8);
        }
    }
}

template <int K_VAL>
__global__ void __launch_bounds__(256) repack_q4k_dense_w32_kernel(
        const uint8_t* __restrict__ w,
        uint8_t* __restrict__ qs_out, uint8_t* __restrict__ sm_out, uint8_t* __restrict__ dm_out,
        int n_out) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) w; (void) qs_out; (void) sm_out; (void) dm_out; (void) n_out;
    return;
#else
    static_assert(K_VAL == 2048 || K_VAL == 4096, "repack_q4k_dense_w32_kernel supports K=2048,4096");
    constexpr int kNsb = K_VAL / QK;
    constexpr int kPassCnt = K_VAL / 1024;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int row = static_cast<int>(blockIdx.x) * 8 + wave;

    auto* qs_u4 = reinterpret_cast<uint4*>(qs_out);
    auto* sm_u2 = reinterpret_cast<uint2*>(sm_out);
    auto* dm_u4 = reinterpret_cast<uint4*>(dm_out);

    if (row >= n_out) {
#pragma unroll 1
        for (int p = 0; p < kPassCnt; ++p) {
            const std::size_t rp = static_cast<std::size_t>(row) * kPassCnt + p;
            qs_u4[rp * 32u + static_cast<std::size_t>(lane)] = make_uint4(0u, 0u, 0u, 0u);
            if ((lane & 3) == 0) {
                sm_u2[rp * 8u + static_cast<std::size_t>(lane >> 2)] = make_uint2(0u, 0u);
            }
            if (lane == 0) {
                dm_u4[rp] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        return;
    }

    const int l_half = lane >> 4;
    const int sj = (lane & 15) >> 2;
    const int qi = lane & 3;
    const int jm = sj & 1;
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(sj >= 2));
    const int qs_off = 32 * sj + 4 * qi;
    const uint8_t* w_row = w + static_cast<std::size_t>(row) * kNsb * kBB_Q4K;

    auto unpack_scm = [jm, hi](const uint8_t* blk) -> uint32_t {
        const uint32_t hy = dense_ld32_any(blk + 4);
        const uint32_t hz = dense_ld32_any(blk + 8);
        const uint32_t hw = dense_ld32_any(blk + 12);
        const uint32_t s0 = (hy >> (16 * jm)) & 0xffffu;
        const uint32_t s2 = (hz >> (16 * jm)) & 0xffffu;
        const uint32_t s4 = (hw >> (16 * jm)) & 0xffffu;
        const uint16_t aux0 = static_cast<uint16_t>(
            ((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
        const uint16_t aux1 = static_cast<uint16_t>(
            ((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
        return static_cast<uint32_t>(aux0) | (static_cast<uint32_t>(aux1) << 16);
    };

#pragma unroll 1
    for (int p = 0; p < kPassCnt; ++p) {
        const int kbxA_0 = (K_VAL == 2048) ? (4 * p) : (2 * p);
        const int kbxB_0 = (K_VAL == 2048) ? (4 * p + 2) : (2 * p + 8);
        const uint8_t* blkA = w_row + static_cast<std::size_t>(kbxA_0 + l_half) * kBB_Q4K;
        const uint8_t* blkB = w_row + static_cast<std::size_t>(kbxB_0 + l_half) * kBB_Q4K;
        const uint32_t v0A = dense_ld32_any(blkA + 16 + qs_off);
        const uint32_t v1A = dense_ld32_any(blkA + 32 + qs_off);
        const uint32_t v0B = dense_ld32_any(blkB + 16 + qs_off);
        const uint32_t v1B = dense_ld32_any(blkB + 32 + qs_off);
        const std::size_t rp = static_cast<std::size_t>(row) * kPassCnt + p;
        qs_u4[rp * 32u + static_cast<std::size_t>(lane)] = make_uint4(v0A, v1A, v0B, v1B);
        if ((lane & 3) == 0) {
            sm_u2[rp * 8u + static_cast<std::size_t>(lane >> 2)] = make_uint2(unpack_scm(blkA), unpack_scm(blkB));
        }
        if (lane == 0) {
            const uint8_t* blkA0 = w_row + static_cast<std::size_t>(kbxA_0) * kBB_Q4K;
            const uint8_t* blkB0 = w_row + static_cast<std::size_t>(kbxB_0) * kBB_Q4K;
            dm_u4[rp] = make_uint4(
                dense_ld32_any(blkA0),
                dense_ld32_any(blkB0),
                dense_ld32_any(blkA0 + kBB_Q4K),
                dense_ld32_any(blkB0 + kBB_Q4K));
        }
    }
#endif
}

template <int K_VAL>
__global__ void __launch_bounds__(256) repack_q6k_dense_w32_kernel(
        const uint8_t* __restrict__ w,
        uint8_t* __restrict__ ql_out, uint8_t* __restrict__ qh_out,
        uint8_t* __restrict__ sc_out, uint8_t* __restrict__ d_out,
        int n_out) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) w; (void) ql_out; (void) qh_out; (void) sc_out; (void) d_out; (void) n_out;
    return;
#else
    static_assert(K_VAL == 2048 || K_VAL == 4096, "repack_q6k_dense_w32_kernel supports K=2048,4096");
    constexpr int kNsb = K_VAL / QK;
    constexpr int kPassCnt = K_VAL / 1024;
    constexpr int kQhChunks = kPassCnt >> 1;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int row = static_cast<int>(blockIdx.x) * 8 + wave;

    auto* ql_u4 = reinterpret_cast<uint4*>(ql_out);
    auto* qh_u4 = reinterpret_cast<uint4*>(qh_out);
    auto* sc_u2 = reinterpret_cast<uint2*>(sc_out);
    auto* d_u2 = reinterpret_cast<uint2*>(d_out);

    if (row >= n_out) {
#pragma unroll 1
        for (int p = 0; p < kPassCnt; ++p) {
            const std::size_t rp = static_cast<std::size_t>(row) * kPassCnt + p;
            ql_u4[rp * 32u + static_cast<std::size_t>(lane)] = make_uint4(0u, 0u, 0u, 0u);
            if ((lane & 3) == 0) {
                sc_u2[rp * 8u + static_cast<std::size_t>(lane >> 2)] = make_uint2(0u, 0u);
            }
            if (lane == 0) {
                d_u2[rp] = make_uint2(0u, 0u);
            }
        }
#pragma unroll 1
        for (int qhc = 0; qhc < kQhChunks; ++qhc) {
            const std::size_t rqh = static_cast<std::size_t>(row) * kQhChunks + qhc;
            qh_u4[rqh * 32u + static_cast<std::size_t>(lane)] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    auto sb_of = [](int p, int k) -> int {
        if constexpr (K_VAL == 2048) {
            return (p * 2) + ((k & 1) * 4) + (k >> 1);
        } else {
            return p + 4 * k;
        }
    };

    const uint8_t* w_row = w + static_cast<std::size_t>(row) * kNsb * BB_Q6K;
    const int half = lane >> 4;
    const int b8 = (lane >> 3) & 1;
    const int qi = lane & 7;
    const int iqh = 8 * half + qi;
    const int sc_g = lane >> 2;
    const int sc_half = sc_g >> 2;
    const int sc_b = sc_g & 3;

#pragma unroll 1
    for (int p = 0; p < kPassCnt; ++p) {
        const uint8_t* s0 = w_row + static_cast<std::size_t>(sb_of(p, 0)) * BB_Q6K;
        const uint8_t* s1 = w_row + static_cast<std::size_t>(sb_of(p, 1)) * BB_Q6K;
        const uint8_t* s2 = w_row + static_cast<std::size_t>(sb_of(p, 2)) * BB_Q6K;
        const uint8_t* s3 = w_row + static_cast<std::size_t>(sb_of(p, 3)) * BB_Q6K;
        const std::size_t rp = static_cast<std::size_t>(row) * kPassCnt + p;
        ql_u4[rp * 32u + static_cast<std::size_t>(lane)] = make_uint4(
            dense_ld32_any(s0 + 4 * lane),
            dense_ld32_any(s1 + 4 * lane),
            dense_ld32_any(s2 + 4 * lane),
            dense_ld32_any(s3 + 4 * lane));
        if ((lane & 3) == 0) {
            const int o0 = 192 + 8 * sc_half + sc_b;
            const int o1 = o0 + 4;
            const uint32_t sc0_p = static_cast<uint32_t>(s0[o0]) |
                                   (static_cast<uint32_t>(s1[o0]) << 8) |
                                   (static_cast<uint32_t>(s2[o0]) << 16) |
                                   (static_cast<uint32_t>(s3[o0]) << 24);
            const uint32_t sc1_p = static_cast<uint32_t>(s0[o1]) |
                                   (static_cast<uint32_t>(s1[o1]) << 8) |
                                   (static_cast<uint32_t>(s2[o1]) << 16) |
                                   (static_cast<uint32_t>(s3[o1]) << 24);
            sc_u2[rp * 8u + static_cast<std::size_t>(sc_g)] = make_uint2(sc0_p, sc1_p);
        }
        if (lane == 0) {
            const uint32_t d01 = static_cast<uint32_t>(dense_ld16_any(s0 + 208)) |
                                 (static_cast<uint32_t>(dense_ld16_any(s1 + 208)) << 16);
            const uint32_t d23 = static_cast<uint32_t>(dense_ld16_any(s2 + 208)) |
                                 (static_cast<uint32_t>(dense_ld16_any(s3 + 208)) << 16);
            d_u2[rp] = make_uint2(d01, d23);
        }
    }

#pragma unroll 1
    for (int qhc = 0; qhc < kQhChunks; ++qhc) {
        const int p_qh = 2 * qhc + b8;
        const uint8_t* s0 = w_row + static_cast<std::size_t>(sb_of(p_qh, 0)) * BB_Q6K;
        const uint8_t* s1 = w_row + static_cast<std::size_t>(sb_of(p_qh, 1)) * BB_Q6K;
        const uint8_t* s2 = w_row + static_cast<std::size_t>(sb_of(p_qh, 2)) * BB_Q6K;
        const uint8_t* s3 = w_row + static_cast<std::size_t>(sb_of(p_qh, 3)) * BB_Q6K;
        const std::size_t rqh = static_cast<std::size_t>(row) * kQhChunks + qhc;
        qh_u4[rqh * 32u + static_cast<std::size_t>(lane)] = make_uint4(
            dense_ld32_any(s0 + 128 + 4 * iqh),
            dense_ld32_any(s1 + 128 + 4 * iqh),
            dense_ld32_any(s2 + 128 + 4 * iqh),
            dense_ld32_any(s3 + 128 + 4 * iqh));
    }
#endif
}

template <int NC, int K_VAL, bool SET_ONLY>
__device__ __forceinline__ void q4k_dense_eval_half(
        uint32_t v0, uint32_t v1, uint32_t scm, uint32_t dm_u32, int q8_off, int qi,
        const int* __restrict__ s_qs, const uint32_t* __restrict__ s_d8_u32,
        const uint32_t* __restrict__ s_dot2_pk, const float* __restrict__ lhs,
        float* __restrict__ dst, bool add_to_acc) {
    constexpr int kXs = K_VAL / 32;
    const int v0_lo = static_cast<int>(v0 & 0x0f0f0f0fu);
    const int v1_lo = static_cast<int>(v1 & 0x0f0f0f0fu);
    const int v0_hi = static_cast<int>((v0 >> 4) & 0x0f0f0f0fu);
    const int v1_hi = static_cast<int>((v1 >> 4) & 0x0f0f0f0fu);
    const int sc0 = static_cast<int>(scm & 0xffu);
    const int sc1 = static_cast<int>((scm >> 8) & 0xffu);
    const int m0  = static_cast<int>((scm >> 16) & 0xffu);
    const int m1  = static_cast<int>(scm >> 24);
    const float2 dmf = rdna_u32_to_half2_f2(dm_u32);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int idx0 = c * kXs + q8_off;
        const int q0l = s_qs[idx0 * 8 + qi];
        const int q0h = s_qs[idx0 * 8 + qi + 4];
        const int q1l = s_qs[(idx0 + 1) * 8 + qi];
        const int q1h = s_qs[(idx0 + 1) * 8 + qi + 4];
        const float2 d8f = rdna_u32_to_half2_f2(s_d8_u32[idx0 >> 1]);
        const uint32_t dpk = s_dot2_pk[(idx0 >> 1) * 4 + qi];
        const int dot2_0 = static_cast<int>(static_cast<int16_t>(dpk & 0xffffu));
        const int dot2_1 = static_cast<int>(static_cast<int32_t>(dpk) >> 16);
        const int dot1_0 = STRATA_DP4A(v1_lo, q0h, STRATA_DP4A(v0_lo, q0l, 0));
        const int dot1_1 = STRATA_DP4A(v1_hi, q1h, STRATA_DP4A(v0_hi, q1l, 0));
        float sumf_d = fmaf(d8f.x, static_cast<float>(__mul24(dot1_0, sc0)), 0.0f);
        float sumf_m = fmaf(d8f.x, static_cast<float>(__mul24(dot2_0, m0)),  0.0f);
        sumf_d       = fmaf(d8f.y, static_cast<float>(__mul24(dot1_1, sc1)), sumf_d);
        sumf_m       = fmaf(d8f.y, static_cast<float>(__mul24(dot2_1, m1)),  sumf_m);
        const float term = dmf.x * sumf_d - dmf.y * sumf_m;
        if constexpr (SET_ONLY) {
            dst[c] = term;
        } else if constexpr (K_VAL == 2048) {
            dst[c] = add_to_acc ? ((dst[c] + lhs[c]) + term) : (lhs[c] + term);
        } else {
            const float sp = lhs[c] + term;
            dst[c] = add_to_acc ? (dst[c] + sp) : sp;
        }
    }
}

template <int NC, int K_VAL, bool NT>
__global__ void __launch_bounds__(256, (NC <= 4) ? 4 : 3) rdna_q4k_dense_repack_w32_kernel(
        const uint8_t* __restrict__ qs1, const uint8_t* __restrict__ sm1, const uint8_t* __restrict__ dm1,
        const Q81* __restrict__ x, float* __restrict__ y1, int n_out1,
        const uint8_t* __restrict__ qs2, const uint8_t* __restrict__ sm2, const uint8_t* __restrict__ dm2,
        float* __restrict__ y2, int n_out2) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) qs1; (void) sm1; (void) dm1; (void) x; (void) y1; (void) n_out1;
    (void) qs2; (void) sm2; (void) dm2; (void) y2; (void) n_out2;
    return;
#else
    static_assert(NC >= 1 && NC <= 8, "rdna_q4k_dense_repack_w32_kernel supports NC=1..8");
    static_assert(K_VAL == 2048 || K_VAL == 4096, "rdna_q4k_dense_repack_w32_kernel supports K=2048,4096");
    constexpr int kXs = K_VAL / 32;
    constexpr int kPassCnt = K_VAL / 1024;
    constexpr int kSmVecs = (K_VAL == 2048) ? 64 : 128;

    __shared__ alignas(16) int s_qs[NC * kXs * 8];
    __shared__ alignas(16) uint16_t s_d8_u16[NC * kXs];
    __shared__ alignas(16) uint32_t s_dot2_pk[NC * (kXs >> 1) * 4];
    __shared__ alignas(16) uint4 s_sm_u4[kSmVecs];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const unsigned blocks_w1 = static_cast<unsigned>((n_out1 + 7) >> 3);
    const bool in_w2 = (qs2 != nullptr) && (blockIdx.x >= blocks_w1);
    const uint8_t* qs_p = rdna_rfl_ptr(in_w2 ? qs2 : qs1);
    const uint8_t* sm_p = rdna_rfl_ptr(in_w2 ? sm2 : sm1);
    const uint8_t* dm_p = rdna_rfl_ptr(in_w2 ? dm2 : dm1);
    float* yp = reinterpret_cast<float*>(const_cast<uint8_t*>(
        rdna_rfl_ptr(reinterpret_cast<const uint8_t*>(in_w2 ? y2 : y1))));
    const int n_out_cur = rdna_rfl_i32(in_w2 ? n_out2 : n_out1);
    const int blk_idx = rdna_rfl_i32(in_w2 ? static_cast<int>(blockIdx.x - blocks_w1) : static_cast<int>(blockIdx.x));
    const int row = rdna_rfl_i32(blk_idx * 8 + wave);

    rdna_u32x4_a16 sm_pre{};
    if (tid < kSmVecs) {
        const STRATA_RDNA_AS1 uint8_t* sm_blk = rdna_to_as1(
            rdna_rfl_ptr(sm_p + static_cast<std::size_t>(blk_idx) * (static_cast<std::size_t>(kSmVecs) * 16u)));
        const uint32_t sm_voff = static_cast<uint32_t>(tid) * 16u;
        sm_pre = rdna_as1_ld_u32x4<NT>(reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x4_a16*>(sm_blk + sm_voff));
    }
    rdna_stage_q8_flat_u16<NC * kXs>(x, s_qs, s_d8_u16);
    __syncthreads();

    if (tid < kSmVecs) {
        s_sm_u4[tid] = make_uint4(sm_pre.x, sm_pre.y, sm_pre.z, sm_pre.w);
    }
    constexpr int kTotalPairsX4 = (NC * kXs >> 1) * 4;
#pragma unroll 1
    for (int elem = tid; elem < kTotalPairsX4; elem += 256) {
        const int p_pair = elem >> 2;
        const int qi_loc = elem & 3;
        const int b0 = p_pair * 16 + qi_loc;
        const int d0 = STRATA_DP4A(0x01010101, s_qs[b0 + 4], STRATA_DP4A(0x01010101, s_qs[b0], 0));
        const int d1 = STRATA_DP4A(0x01010101, s_qs[b0 + 12], STRATA_DP4A(0x01010101, s_qs[b0 + 8], 0));
        s_dot2_pk[elem] = static_cast<uint32_t>(static_cast<uint16_t>(d0)) |
                          (static_cast<uint32_t>(static_cast<uint16_t>(d1)) << 16);
    }
    __syncthreads();
    if (row >= n_out_cur) return;

    const auto* s_d8_u32 = reinterpret_cast<const uint32_t*>(s_d8_u16);
    const auto* s_sm_u2 = reinterpret_cast<const uint2*>(s_sm_u4);

    const int l_half = lane >> 4;
    const int bq8_offset = 2 * ((lane & 15) >> 2);
    const int qi = lane & 3;
    const int sm_base_lds = (wave * kPassCnt) * 8 + (lane >> 2);

    const STRATA_RDNA_AS1 uint8_t* qs_row = rdna_to_as1(
        rdna_rfl_ptr(qs_p + static_cast<std::size_t>(row) * (static_cast<std::size_t>(kPassCnt) * 512u)));
    const STRATA_RDNA_AS1 rdna_u32x4_a16* dm_row = reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x4_a16*>(
        rdna_to_as1(rdna_rfl_ptr(dm_p + static_cast<std::size_t>(row) * (static_cast<std::size_t>(kPassCnt) * 16u))));
    const uint32_t lane_voff = static_cast<uint32_t>(lane) * 16u;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    if constexpr (K_VAL == 2048) {
        const rdna_u32x4_a16 qs0 = rdna_as1_ld_u32x4<NT>(
            reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x4_a16*>(qs_row + lane_voff));
        const rdna_u32x4_a16 qs1 = rdna_as1_ld_u32x4<NT>(
            reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x4_a16*>(qs_row + lane_voff) + 32);
        const rdna_u32x4_a16 dm0 = rdna_as1_ld_u32x4<false>(dm_row + 0);
        const rdna_u32x4_a16 dm1 = rdna_as1_ld_u32x4<false>(dm_row + 1);

        {
            const uint2 sm0 = s_sm_u2[sm_base_lds];
            const uint32_t dmA0 = l_half ? dm0.z : dm0.x;
            const uint32_t dmB0 = l_half ? dm0.w : dm0.y;
            float s0[NC];
            q4k_dense_eval_half<NC, K_VAL, true>(
                qs0.x, qs0.y, sm0.x, dmA0, l_half * 8 + bq8_offset, qi, s_qs, s_d8_u32, s_dot2_pk, nullptr, s0, false);
            q4k_dense_eval_half<NC, K_VAL, false>(
                qs0.z, qs0.w, sm0.y, dmB0, (2 + l_half) * 8 + bq8_offset, qi, s_qs, s_d8_u32, s_dot2_pk, s0, acc, false);
        }
        {
            const uint2 sm1 = s_sm_u2[sm_base_lds + 8];
            const uint32_t dmA1 = l_half ? dm1.z : dm1.x;
            const uint32_t dmB1 = l_half ? dm1.w : dm1.y;
            float s1[NC];
            q4k_dense_eval_half<NC, K_VAL, true>(
                qs1.x, qs1.y, sm1.x, dmA1, (4 + l_half) * 8 + bq8_offset, qi, s_qs, s_d8_u32, s_dot2_pk, nullptr, s1, false);
            q4k_dense_eval_half<NC, K_VAL, false>(
                qs1.z, qs1.w, sm1.y, dmB1, (6 + l_half) * 8 + bq8_offset, qi, s_qs, s_d8_u32, s_dot2_pk, s1, acc, true);
        }
    } else {
        uint32_t qs_voff = lane_voff;
        rdna_u32x4_a16 qs_cur = rdna_as1_ld_u32x4<NT>(
            reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x4_a16*>(qs_row + qs_voff));
        rdna_u32x4_a16 dm_cur = rdna_as1_ld_u32x4<false>(dm_row + 0);
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            rdna_u32x4_a16 qs_nxt{};
            rdna_u32x4_a16 dm_nxt{};
            if (p < 3) {
                qs_nxt = rdna_as1_ld_u32x4<NT>(
                    reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x4_a16*>(qs_row + qs_voff) + 32);
                dm_nxt = rdna_as1_ld_u32x4<false>(dm_row + (p + 1));
            }
            const uint2 sm_p_u2 = s_sm_u2[sm_base_lds + p * 8];
            const uint32_t dmA = l_half ? dm_cur.z : dm_cur.x;
            const uint32_t dmB = l_half ? dm_cur.w : dm_cur.y;
            const int q8A = (2 * p + l_half) * 8 + bq8_offset;
            const int q8B = (2 * p + 8 + l_half) * 8 + bq8_offset;
            float s_p[NC];
            q4k_dense_eval_half<NC, K_VAL, true>(
                qs_cur.x, qs_cur.y, sm_p_u2.x, dmA, q8A, qi, s_qs, s_d8_u32, s_dot2_pk, nullptr, s_p, false);
            q4k_dense_eval_half<NC, K_VAL, false>(
                qs_cur.z, qs_cur.w, sm_p_u2.y, dmB, q8B, qi, s_qs, s_d8_u32, s_dot2_pk, s_p, acc, p > 0);
            if (p < 3) {
                qs_cur = qs_nxt;
                dm_cur = dm_nxt;
                qs_voff += 512u;
            }
        }
    }

    constexpr int P = s26ts::pow2_ceil(NC);
    float v[P];
#pragma unroll
    for (int c = 0; c < NC; ++c) v[c] = acc[c];
#pragma unroll
    for (int c = NC; c < P; ++c) v[c] = 0.0f;
    const float sum = s26ts::tsum<P>(v, lane);
    const int c = s26ts::tsum_token<P>(lane);
    if (lane == s26ts::tsum_lane<P>(c) && c < NC) {
        yp[static_cast<std::size_t>(c) * n_out_cur + row] = sum;
    }
#endif
}

__device__ __forceinline__ float q6k_dense_eval_sb(
        uint32_t vl, uint32_t vh_raw, int sc0, int sc1, int q8_idx, int qi, int vh_shift,
        const int* __restrict__ s_qs, const float* __restrict__ s_d8) {
    const uint32_t vh = vh_raw >> vh_shift;
    const int vi0 = sub32_bytes_fast((vl & 0x0f0f0f0fu) | ((vh << 4) & 0x30303030u));
    const int vi1 = sub32_bytes_fast(((vl >> 4) & 0x0f0f0f0fu) | (vh & 0x30303030u));
    const int u0 = s_qs[q8_idx * 8 + qi];
    const int u1 = s_qs[(q8_idx + 2) * 8 + qi];
    const float d8_0 = s_d8[q8_idx];
    const float d8_1 = s_d8[q8_idx + 2];
    const int dp0 = __mul24(STRATA_DP4A(vi0, u0, 0), sc0);
    const int dp1 = __mul24(STRATA_DP4A(vi1, u1, 0), sc1);
    const float sumf = fmaf(d8_0, static_cast<float>(dp0), 0.0f);
    return fmaf(d8_1, static_cast<float>(dp1), sumf);
}

__device__ __forceinline__ float q6k_dense_eval_sb_unpacked(
        int vi0, int vi1, int sc0, int sc1, int q8_idx, int qi,
        const int* __restrict__ s_qs, const float* __restrict__ s_d8) {
    const int u0 = s_qs[q8_idx * 8 + qi];
    const int u1 = s_qs[(q8_idx + 2) * 8 + qi];
    const float d8_0 = s_d8[q8_idx];
    const float d8_1 = s_d8[q8_idx + 2];
    const int dp0 = __mul24(STRATA_DP4A(vi0, u0, 0), sc0);
    const int dp1 = __mul24(STRATA_DP4A(vi1, u1, 0), sc1);
    const float sumf = fmaf(d8_0, static_cast<float>(dp0), 0.0f);
    return fmaf(d8_1, static_cast<float>(dp1), sumf);
}

__device__ __forceinline__ rdna_u32x4_a16 q6k_dense_resolve_qh(rdna_u32x4_a16 qhc_v, int b8, bool odd_pass) {
    const bool swap = odd_pass ? (b8 == 0) : (b8 != 0);
    rdna_u32x4_a16 r;
    const uint32_t px = rdna_dpp_xor8_u32(qhc_v.x);
    const uint32_t py = rdna_dpp_xor8_u32(qhc_v.y);
    const uint32_t pz = rdna_dpp_xor8_u32(qhc_v.z);
    const uint32_t pw = rdna_dpp_xor8_u32(qhc_v.w);
    r.x = swap ? px : qhc_v.x;
    r.y = swap ? py : qhc_v.y;
    r.z = swap ? pz : qhc_v.z;
    r.w = swap ? pw : qhc_v.w;
    return r;
}

template <int NC, int K_VAL>
__device__ __forceinline__ void q6k_dense_eval_pass(
        int p, rdna_u32x4_a16 qlv, rdna_u32x4_a16 qhv, rdna_u32x2_a8 dv, uint2 scv,
        int bq8_offset, int qi, int vh_shift,
        const int* __restrict__ s_qs, const float* __restrict__ s_d8,
        float* __restrict__ acc) {
    constexpr int kXs = K_VAL / 32;
    const float2 df0 = rdna_u32_to_half2_f2(dv.x);
    const float2 df1 = rdna_u32_to_half2_f2(dv.y);
    const int s00 = static_cast<int>(static_cast<int8_t>(scv.x & 0xffu));
    const int s10 = static_cast<int>(static_cast<int8_t>(scv.y & 0xffu));
    const int s01 = static_cast<int>(static_cast<int8_t>((scv.x >> 8) & 0xffu));
    const int s11 = static_cast<int>(static_cast<int8_t>((scv.y >> 8) & 0xffu));
    const int s02 = static_cast<int>(static_cast<int8_t>((scv.x >> 16) & 0xffu));
    const int s12 = static_cast<int>(static_cast<int8_t>((scv.y >> 16) & 0xffu));
    const int s03 = static_cast<int>(static_cast<int8_t>(scv.x >> 24));
    const int s13 = static_cast<int>(static_cast<int8_t>(scv.y >> 24));
    if constexpr (K_VAL == 2048) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int idx_base = c * kXs + (2 * p) * 8 + bq8_offset;
            float sa = fmaf(df0.x, q6k_dense_eval_sb(qlv.x, qhv.x, s00, s10, idx_base, qi, vh_shift, s_qs, s_d8), 0.0f);
            sa       = fmaf(df0.y, q6k_dense_eval_sb(qlv.y, qhv.y, s01, s11, idx_base + 32, qi, vh_shift, s_qs, s_d8), sa);
            float sb_acc = fmaf(df1.x, q6k_dense_eval_sb(qlv.z, qhv.z, s02, s12, idx_base + 8, qi, vh_shift, s_qs, s_d8), 0.0f);
            sb_acc       = fmaf(df1.y, q6k_dense_eval_sb(qlv.w, qhv.w, s03, s13, idx_base + 40, qi, vh_shift, s_qs, s_d8), sb_acc);
            acc[c] = (p == 0) ? (sa + sb_acc) : ((acc[c] + sa) + sb_acc);
        }
    } else {
        auto unpack_q6k_vi = [&](uint32_t vl, uint32_t vh_raw, int& vi0, int& vi1) {
            const uint32_t vh = vh_raw >> vh_shift;
            vi0 = sub32_bytes_fast((vl & 0x0f0f0f0fu) | ((vh << 4) & 0x30303030u));
            vi1 = sub32_bytes_fast(((vl >> 4) & 0x0f0f0f0fu) | (vh & 0x30303030u));
        };
        float sb_acc[NC];
        const int base0 = p * 8 + bq8_offset;
        {
            int vi0, vi1;
            unpack_q6k_vi(qlv.x, qhv.x, vi0, vi1);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                sb_acc[c] = fmaf(df0.x, q6k_dense_eval_sb_unpacked(
                    vi0, vi1, s00, s10, c * kXs + base0, qi, s_qs, s_d8), 0.0f);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(sb_acc[c]));
#endif
            }
        }
        {
            int vi0, vi1;
            unpack_q6k_vi(qlv.y, qhv.y, vi0, vi1);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                sb_acc[c] = fmaf(df0.y, q6k_dense_eval_sb_unpacked(
                    vi0, vi1, s01, s11, c * kXs + base0 + 32, qi, s_qs, s_d8), sb_acc[c]);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(sb_acc[c]));
#endif
            }
        }
        {
            int vi0, vi1;
            unpack_q6k_vi(qlv.z, qhv.z, vi0, vi1);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                sb_acc[c] = fmaf(df1.x, q6k_dense_eval_sb_unpacked(
                    vi0, vi1, s02, s12, c * kXs + base0 + 64, qi, s_qs, s_d8), sb_acc[c]);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(sb_acc[c]));
#endif
            }
        }
        {
            int vi0, vi1;
            unpack_q6k_vi(qlv.w, qhv.w, vi0, vi1);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                sb_acc[c] = fmaf(df1.y, q6k_dense_eval_sb_unpacked(
                    vi0, vi1, s03, s13, c * kXs + base0 + 96, qi, s_qs, s_d8), sb_acc[c]);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(sb_acc[c]));
#endif
                acc[c] = (p == 0) ? sb_acc[c] : (acc[c] + sb_acc[c]);
            }
        }
    }
}

template <int NC, int K_VAL, bool NT>
__global__ void __launch_bounds__(256, (NC <= 4) ? 4 : 3) rdna_q6k_dense_repack_w32_kernel(
        const uint8_t* __restrict__ ql1, const uint8_t* __restrict__ qh1,
        const uint8_t* __restrict__ sc1, const uint8_t* __restrict__ d1,
        const Q81* __restrict__ x, float* __restrict__ y1, int n_out1,
        const uint8_t* __restrict__ ql2, const uint8_t* __restrict__ qh2,
        const uint8_t* __restrict__ sc2, const uint8_t* __restrict__ d2,
        float* __restrict__ y2, int n_out2) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) ql1; (void) qh1; (void) sc1; (void) d1; (void) x; (void) y1; (void) n_out1;
    (void) ql2; (void) qh2; (void) sc2; (void) d2; (void) y2; (void) n_out2;
    return;
#else
    static_assert(NC >= 1 && NC <= 8, "rdna_q6k_dense_repack_w32_kernel supports NC=1..8");
    static_assert(K_VAL == 2048 || K_VAL == 4096, "rdna_q6k_dense_repack_w32_kernel supports K=2048,4096");
    constexpr int kXs = K_VAL / 32;
    constexpr int kPassCnt = K_VAL / 1024;
    constexpr int kQhChunks = kPassCnt >> 1;
    constexpr int kScVecs = (K_VAL == 2048) ? 64 : 128;

    __shared__ alignas(16) int s_qs[NC * kXs * 8];
    __shared__ alignas(16) float s_d8[NC * kXs];
    __shared__ alignas(16) uint4 s_sc_u4[kScVecs];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const unsigned blocks_w1 = static_cast<unsigned>((n_out1 + 7) >> 3);
    const bool in_w2 = (ql2 != nullptr) && (blockIdx.x >= blocks_w1);
    const uint8_t* ql_p = rdna_rfl_ptr(in_w2 ? ql2 : ql1);
    const uint8_t* qh_p = rdna_rfl_ptr(in_w2 ? qh2 : qh1);
    const uint8_t* sc_p = rdna_rfl_ptr(in_w2 ? sc2 : sc1);
    const uint8_t* d_p = rdna_rfl_ptr(in_w2 ? d2 : d1);
    float* yp = reinterpret_cast<float*>(const_cast<uint8_t*>(
        rdna_rfl_ptr(reinterpret_cast<const uint8_t*>(in_w2 ? y2 : y1))));
    const int n_out_cur = rdna_rfl_i32(in_w2 ? n_out2 : n_out1);
    const int blk_idx = rdna_rfl_i32(in_w2 ? static_cast<int>(blockIdx.x - blocks_w1) : static_cast<int>(blockIdx.x));
    const int row = rdna_rfl_i32(blk_idx * 8 + wave);

    if (tid < kScVecs) {
        const STRATA_RDNA_AS1 uint8_t* sc_blk = rdna_to_as1(
            rdna_rfl_ptr(sc_p + static_cast<std::size_t>(blk_idx) * (static_cast<std::size_t>(kScVecs) * 16u)));
        const uint32_t sc_voff = static_cast<uint32_t>(tid) * 16u;
        const rdna_u32x4_a16 sc_v = rdna_as1_ld_u32x4<false>(
            reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x4_a16*>(sc_blk + sc_voff));
        s_sc_u4[tid] = make_uint4(sc_v.x, sc_v.y, sc_v.z, sc_v.w);
    }
    rdna_stage_q8_flat_f32<NC * kXs>(x, s_qs, s_d8);
    __syncthreads();
    if (row >= n_out_cur) return;

    const auto* s_sc_u2 = reinterpret_cast<const uint2*>(s_sc_u4);
    const int b8 = (lane >> 3) & 1;
    const int bq8_offset = 4 * (lane >> 4) + b8;
    const int qi = lane & 7;
    const int vh_shift = 2 * b8;
    const int sc_base_lds = (wave * kPassCnt) * 8 + (lane >> 2);

    const STRATA_RDNA_AS1 uint8_t* ql_row = rdna_to_as1(
        rdna_rfl_ptr(ql_p + static_cast<std::size_t>(row) * (static_cast<std::size_t>(kPassCnt) * 512u)));
    const STRATA_RDNA_AS1 uint8_t* qh_row = rdna_to_as1(
        rdna_rfl_ptr(qh_p + static_cast<std::size_t>(row) * (static_cast<std::size_t>(kQhChunks) * 512u)));
    const STRATA_RDNA_AS1 rdna_u32x2_a8* d_row = reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x2_a8*>(
        rdna_to_as1(rdna_rfl_ptr(d_p + static_cast<std::size_t>(row) * (static_cast<std::size_t>(kPassCnt) * 8u))));
    const uint32_t lane_voff = static_cast<uint32_t>(lane) * 16u;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    if constexpr (K_VAL == 2048) {
        const rdna_u32x4_a16 qh01 = rdna_as1_ld_u32x4<NT>(
            reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x4_a16*>(qh_row + lane_voff));
        {
            const rdna_u32x4_a16 ql0 = rdna_as1_ld_u32x4<NT>(
                reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x4_a16*>(ql_row + lane_voff));
            const rdna_u32x2_a8 dv0 = rdna_as1_ld_u32x2<false>(d_row + 0);
            const rdna_u32x4_a16 qh_p0 = q6k_dense_resolve_qh(qh01, b8, false);
            q6k_dense_eval_pass<NC, K_VAL>(
                0, ql0, qh_p0, dv0, s_sc_u2[sc_base_lds], bq8_offset, qi, vh_shift, s_qs, s_d8, acc);
        }
        {
            const rdna_u32x4_a16 ql1 = rdna_as1_ld_u32x4<NT>(
                reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x4_a16*>(ql_row + lane_voff) + 32);
            const rdna_u32x2_a8 dv1 = rdna_as1_ld_u32x2<false>(d_row + 1);
            const rdna_u32x4_a16 qh_p1 = q6k_dense_resolve_qh(qh01, b8, true);
            q6k_dense_eval_pass<NC, K_VAL>(
                1, ql1, qh_p1, dv1, s_sc_u2[sc_base_lds + 8], bq8_offset, qi, vh_shift, s_qs, s_d8, acc);
        }
    } else {
        uint32_t ql_voff = lane_voff;
        uint32_t qh_voff = lane_voff;
        uint32_t d_off = 0u;
        int sc_lds = sc_base_lds;
#pragma unroll 1
        for (int qhc = 0; qhc < 2; ++qhc) {
            const rdna_u32x4_a16 qh0 = rdna_as1_ld_u32x4<NT>(
                reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x4_a16*>(qh_row + qh_voff));
            const rdna_u32x2_a8 dv0 = rdna_as1_ld_u32x2<false>(d_row + d_off);
            {
                const rdna_u32x4_a16 ql0 = rdna_as1_ld_u32x4<NT>(
                    reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x4_a16*>(ql_row + ql_voff));
                const rdna_u32x4_a16 qh_even = q6k_dense_resolve_qh(qh0, b8, false);
                q6k_dense_eval_pass<NC, K_VAL>(
                    2 * qhc, ql0, qh_even, dv0, s_sc_u2[sc_lds], bq8_offset, qi, vh_shift, s_qs, s_d8, acc);
            }
            {
                const rdna_u32x4_a16 ql1 = rdna_as1_ld_u32x4<NT>(
                    reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x4_a16*>(ql_row + ql_voff) + 32);
                const rdna_u32x2_a8 dv1 = rdna_as1_ld_u32x2<false>(d_row + d_off + 1u);
                const rdna_u32x4_a16 qh_odd = q6k_dense_resolve_qh(qh0, b8, true);
                q6k_dense_eval_pass<NC, K_VAL>(
                    2 * qhc + 1, ql1, qh_odd, dv1, s_sc_u2[sc_lds + 8], bq8_offset, qi, vh_shift, s_qs, s_d8, acc);
            }
            ql_voff += 1024u;
            qh_voff += 512u;
            d_off += 2u;
            sc_lds += 16;
        }
    }

    constexpr int P = s26ts::pow2_ceil(NC);
    float v[P];
#pragma unroll
    for (int c = 0; c < NC; ++c) v[c] = acc[c];
#pragma unroll
    for (int c = NC; c < P; ++c) v[c] = 0.0f;
    const float sum = s26ts::tsum<P>(v, lane);
    const int c = s26ts::tsum_token<P>(lane);
    if (lane == s26ts::tsum_lane<P>(c) && c < NC) {
        yp[static_cast<std::size_t>(c) * n_out_cur + row] = sum;
    }
#endif
}

template <int K_VAL, bool NT>
void dense_repack_q4k_launch_k(const DenseRepackEntry& a, const DenseRepackEntry* bp,
                               const Q81* x, float* y1, float* y2, int nc, unsigned blocks, cudaStream_t s) {
    const uint8_t* qs2 = bp ? bp->p0 : nullptr;
    const uint8_t* sm2 = bp ? bp->p1 : nullptr;
    const uint8_t* dm2 = bp ? bp->p2 : nullptr;
    const int n2 = bp ? bp->n_out : 0;
    switch (nc) {
        case 1: rdna_q4k_dense_repack_w32_kernel<1, K_VAL, NT><<<blocks, 256, 0, s>>>(a.p0, a.p1, a.p2, x, y1, a.n_out, qs2, sm2, dm2, y2, n2); break;
        case 2: rdna_q4k_dense_repack_w32_kernel<2, K_VAL, NT><<<blocks, 256, 0, s>>>(a.p0, a.p1, a.p2, x, y1, a.n_out, qs2, sm2, dm2, y2, n2); break;
        case 3: rdna_q4k_dense_repack_w32_kernel<3, K_VAL, NT><<<blocks, 256, 0, s>>>(a.p0, a.p1, a.p2, x, y1, a.n_out, qs2, sm2, dm2, y2, n2); break;
        case 4: rdna_q4k_dense_repack_w32_kernel<4, K_VAL, NT><<<blocks, 256, 0, s>>>(a.p0, a.p1, a.p2, x, y1, a.n_out, qs2, sm2, dm2, y2, n2); break;
        case 5: rdna_q4k_dense_repack_w32_kernel<5, K_VAL, NT><<<blocks, 256, 0, s>>>(a.p0, a.p1, a.p2, x, y1, a.n_out, qs2, sm2, dm2, y2, n2); break;
        case 6: rdna_q4k_dense_repack_w32_kernel<6, K_VAL, NT><<<blocks, 256, 0, s>>>(a.p0, a.p1, a.p2, x, y1, a.n_out, qs2, sm2, dm2, y2, n2); break;
        case 7: rdna_q4k_dense_repack_w32_kernel<7, K_VAL, NT><<<blocks, 256, 0, s>>>(a.p0, a.p1, a.p2, x, y1, a.n_out, qs2, sm2, dm2, y2, n2); break;
        default: rdna_q4k_dense_repack_w32_kernel<8, K_VAL, NT><<<blocks, 256, 0, s>>>(a.p0, a.p1, a.p2, x, y1, a.n_out, qs2, sm2, dm2, y2, n2); break;
    }
}

template <int K_VAL, bool NT>
void dense_repack_q6k_launch_k(const DenseRepackEntry& a, const DenseRepackEntry* bp,
                               const Q81* x, float* y1, float* y2, int nc, unsigned blocks, cudaStream_t s) {
    const uint8_t* ql2 = bp ? bp->p0 : nullptr;
    const uint8_t* qh2 = bp ? bp->p1 : nullptr;
    const uint8_t* sc2 = bp ? bp->p2 : nullptr;
    const uint8_t* d2  = bp ? bp->p3 : nullptr;
    const int n2 = bp ? bp->n_out : 0;
    switch (nc) {
        case 1: rdna_q6k_dense_repack_w32_kernel<1, K_VAL, NT><<<blocks, 256, 0, s>>>(a.p0, a.p1, a.p2, a.p3, x, y1, a.n_out, ql2, qh2, sc2, d2, y2, n2); break;
        case 2: rdna_q6k_dense_repack_w32_kernel<2, K_VAL, NT><<<blocks, 256, 0, s>>>(a.p0, a.p1, a.p2, a.p3, x, y1, a.n_out, ql2, qh2, sc2, d2, y2, n2); break;
        case 3: rdna_q6k_dense_repack_w32_kernel<3, K_VAL, NT><<<blocks, 256, 0, s>>>(a.p0, a.p1, a.p2, a.p3, x, y1, a.n_out, ql2, qh2, sc2, d2, y2, n2); break;
        case 4: rdna_q6k_dense_repack_w32_kernel<4, K_VAL, NT><<<blocks, 256, 0, s>>>(a.p0, a.p1, a.p2, a.p3, x, y1, a.n_out, ql2, qh2, sc2, d2, y2, n2); break;
        case 5: rdna_q6k_dense_repack_w32_kernel<5, K_VAL, NT><<<blocks, 256, 0, s>>>(a.p0, a.p1, a.p2, a.p3, x, y1, a.n_out, ql2, qh2, sc2, d2, y2, n2); break;
        case 6: rdna_q6k_dense_repack_w32_kernel<6, K_VAL, NT><<<blocks, 256, 0, s>>>(a.p0, a.p1, a.p2, a.p3, x, y1, a.n_out, ql2, qh2, sc2, d2, y2, n2); break;
        case 7: rdna_q6k_dense_repack_w32_kernel<7, K_VAL, NT><<<blocks, 256, 0, s>>>(a.p0, a.p1, a.p2, a.p3, x, y1, a.n_out, ql2, qh2, sc2, d2, y2, n2); break;
        default: rdna_q6k_dense_repack_w32_kernel<8, K_VAL, NT><<<blocks, 256, 0, s>>>(a.p0, a.p1, a.p2, a.p3, x, y1, a.n_out, ql2, qh2, sc2, d2, y2, n2); break;
    }
}

template <bool NT>
void dense_repack_launch_nt(const DenseRepackEntry& a, const DenseRepackEntry* bp,
                            const Q81* x, float* y1, float* y2, int nc, cudaStream_t s) {
    const unsigned blocks = static_cast<unsigned>((a.n_out + 7) / 8 + (bp ? (bp->n_out + 7) / 8 : 0));
    if (a.qtype == kDenseTypeQ4K) {
        if (a.k_in == 2048) dense_repack_q4k_launch_k<2048, NT>(a, bp, x, y1, y2, nc, blocks, s);
        else                dense_repack_q4k_launch_k<4096, NT>(a, bp, x, y1, y2, nc, blocks, s);
    } else {
        if (a.k_in == 2048) dense_repack_q6k_launch_k<2048, NT>(a, bp, x, y1, y2, nc, blocks, s);
        else                dense_repack_q6k_launch_k<4096, NT>(a, bp, x, y1, y2, nc, blocks, s);
    }
}

void dense_repack_launch(const DenseRepackEntry& a, const DenseRepackEntry* bp,
                         const Q81* x, float* y1, float* y2, int nc, bool nt, cudaStream_t s) {
    if (nt) dense_repack_launch_nt<true >(a, bp, x, y1, y2, nc, s);
    else    dense_repack_launch_nt<false>(a, bp, x, y1, y2, nc, s);
}

bool alloc_dense_repack_w32(int dev, const void* w_raw, int qtype, int n_out, int k_in, cudaStream_t s,
                            DenseRepackEntry& out) {
    if (!w_raw || n_out <= 0 || (qtype != kDenseTypeQ4K && qtype != kDenseTypeQ6K) ||
        (k_in != 2048 && k_in != 4096)) {
        return false;
    }
    const std::size_t n_rows_pad = (static_cast<std::size_t>(n_out) + 7u) & ~std::size_t(7);
    const std::size_t pass_cnt = static_cast<std::size_t>(k_in / 1024);
    if (n_rows_pad * pass_cnt * 512u > 0xffff0000ull) return false;

    std::size_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    if (qtype == kDenseTypeQ4K) {
        b0 = dense_w32_align512(n_rows_pad * pass_cnt * 512u);
        b1 = dense_w32_align512(n_rows_pad * pass_cnt * 64u);
        b2 = dense_w32_align512(n_rows_pad * pass_cnt * 16u);
    } else {
        const std::size_t qh_chunks = pass_cnt >> 1;
        b0 = dense_w32_align512(n_rows_pad * pass_cnt * 512u);
        b1 = dense_w32_align512(n_rows_pad * qh_chunks * 512u);
        b2 = dense_w32_align512(n_rows_pad * pass_cnt * 64u);
        b3 = dense_w32_align512(n_rows_pad * pass_cnt * 8u);
    }

    int prev_dev = -1;
    const bool dev_ok = cudaGetDevice(&prev_dev) == cudaSuccess;
    if (dev_ok && prev_dev != dev) {
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }

    void* buf = nullptr;
    if (cudaMalloc(&buf, b0 + b1 + b2 + b3 + 512u) != cudaSuccess || !buf) {
        (void) cudaGetLastError();
        if (dev_ok && prev_dev != dev) (void) cudaSetDevice(prev_dev);
        return false;
    }
    const std::uintptr_t aligned_addr = (reinterpret_cast<std::uintptr_t>(buf) + 511u) & ~std::uintptr_t(511);
    auto* base = reinterpret_cast<uint8_t*>(aligned_addr);
    out.buf = buf;
    out.p0 = base;
    out.p1 = base + b0;
    out.p2 = base + b0 + b1;
    out.p3 = (qtype == kDenseTypeQ6K) ? (base + b0 + b1 + b2) : nullptr;
    out.qtype = qtype;
    out.n_out = n_out;
    out.k_in = k_in;
    out.dev = dev;

    const unsigned blocks = static_cast<unsigned>(n_rows_pad >> 3);
    if (qtype == kDenseTypeQ4K) {
        if (k_in == 2048) {
            repack_q4k_dense_w32_kernel<2048><<<blocks, 256, 0, s>>>(
                static_cast<const uint8_t*>(w_raw), out.p0, out.p1, out.p2, n_out);
        } else {
            repack_q4k_dense_w32_kernel<4096><<<blocks, 256, 0, s>>>(
                static_cast<const uint8_t*>(w_raw), out.p0, out.p1, out.p2, n_out);
        }
    } else {
        if (k_in == 2048) {
            repack_q6k_dense_w32_kernel<2048><<<blocks, 256, 0, s>>>(
                static_cast<const uint8_t*>(w_raw), out.p0, out.p1, out.p2, out.p3, n_out);
        } else {
            repack_q6k_dense_w32_kernel<4096><<<blocks, 256, 0, s>>>(
                static_cast<const uint8_t*>(w_raw), out.p0, out.p1, out.p2, out.p3, n_out);
        }
    }

    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) {
        (void) cudaFree(buf);
        out = DenseRepackEntry{};
        if (dev_ok && prev_dev != dev) (void) cudaSetDevice(prev_dev);
        return false;
    }
    if (dev_ok && prev_dev != dev) (void) cudaSetDevice(prev_dev);
    return true;
}

void dense_repack_w32_unregister_ptr(const void* w) {
    if (!w || !g_dense_repack_w32_any_global.load(std::memory_order_acquire)) return;
    std::vector<DenseRepackEntry> victims;
    {
        std::lock_guard<std::mutex> lk(g_dense_repack_w32_mu);
        auto& m = dense_repack_w32_map();
        bool any_dev[64]{};
        for (auto it = m.begin(); it != m.end();) {
            if (it->first.ptr == w) {
                victims.push_back(it->second);
                it = m.erase(it);
            } else {
                if (it->first.dev >= 0 && it->first.dev < 64) any_dev[it->first.dev] = true;
                ++it;
            }
        }
        if (victims.empty()) return;
        for (int d = 0; d < 64; ++d) {
            g_dense_repack_w32_any[d].store(any_dev[d], std::memory_order_release);
        }
        g_dense_repack_w32_any_global.store(!m.empty(), std::memory_order_release);
    }
    int cur_dev = -1;
    const bool dev_ok = cudaGetDevice(&cur_dev) == cudaSuccess;
    for (const auto& v : victims) {
        if (!v.buf) continue;
        if (dev_ok && v.dev >= 0 && cur_dev != v.dev) {
            (void) cudaSetDevice(v.dev);
            (void) cudaFree(v.buf);
            (void) cudaSetDevice(cur_dev);
        } else {
            (void) cudaFree(v.buf);
        }
    }
}

bool run_dense_repack_w32_selftest_body(int dev) {
    if (dev < 0 || dev >= 64) return false;
    std::lock_guard<std::mutex> lk(g_dense_repack_w32_st_mu);
    const int again = g_dense_repack_w32_st_state[dev].load(std::memory_order_acquire);
    if (again != 0) return again == 2;

    int prev_dev = -1;
    const bool dev_ok = cudaGetDevice(&prev_dev) == cudaSuccess;
    if (dev_ok && prev_dev != dev) {
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }

    auto next_u32 = [](uint32_t& rng) -> uint32_t {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };
    auto make_fp16_u16 = [](uint32_t r) -> uint16_t {
        const uint16_t sign = static_cast<uint16_t>((r >> 31) & 1u);
        const uint16_t exp = static_cast<uint16_t>(10u + ((r >> 16) % 6u));
        const uint16_t mant = static_cast<uint16_t>(r & 0x3ffu);
        return static_cast<uint16_t>((sign << 15) | (exp << 10) | mant);
    };

    bool ok = true;
    int fail_kind = 0, fail_k = 0, fail_nc = 0, fail_rows = 0, fail_pair = 0;
    const int k_list[2] = {2048, 4096};
    const int nc_list[5] = {1, 2, 3, 4, 8};
    const int row_list[2] = {21, 32};
    constexpr int kMaxRows = 64;
    constexpr int kMaxNc = 8;
    uint32_t rng = 0x61c88647u;

    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess || !st) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "[rdna-dense-repack-w32] dev=%d FAIL (stream create)\n", dev);
        g_dense_repack_w32_disabled[dev].store(true, std::memory_order_release);
        g_dense_repack_w32_st_state[dev].store(1, std::memory_order_release);
        if (dev_ok && prev_dev != dev) (void) cudaSetDevice(prev_dev);
        return false;
    }

    for (int ki = 0; ki < 2 && ok; ++ki) {
        const int n_in = k_list[ki];
        const int nsb = n_in / QK;
        const int xs = n_in / 32;
        const std::size_t w4_bytes = static_cast<std::size_t>(kMaxRows) * nsb * kBB_Q4K;
        const std::size_t w6_bytes = static_cast<std::size_t>(kMaxRows) * nsb * BB_Q6K;
        const std::size_t x_cnt = static_cast<std::size_t>(kMaxNc) * xs;
        const std::size_t x_bytes = x_cnt * sizeof(Q81);
        const std::size_t y_cnt = static_cast<std::size_t>(kMaxNc) * kMaxRows;
        const std::size_t y_bytes = y_cnt * sizeof(float);

        std::vector<uint8_t> h_w4(w4_bytes);
        std::vector<uint8_t> h_w6(w6_bytes);
        std::vector<Q81> h_x(x_cnt);
        for (std::size_t b = 0; b < static_cast<std::size_t>(kMaxRows) * nsb; ++b) {
            uint8_t* blk4 = h_w4.data() + b * kBB_Q4K;
            const uint16_t d4 = make_fp16_u16(next_u32(rng));
            const uint16_t m4 = make_fp16_u16(next_u32(rng));
            std::memcpy(blk4 + 0, &d4, sizeof(d4));
            std::memcpy(blk4 + 2, &m4, sizeof(m4));
            for (int i = 4; i < kBB_Q4K; ++i) blk4[i] = static_cast<uint8_t>(next_u32(rng) & 0xffu);

            uint8_t* blk6 = h_w6.data() + b * BB_Q6K;
            for (int i = 0; i < 208; ++i) blk6[i] = static_cast<uint8_t>(next_u32(rng) & 0xffu);
            const uint16_t d6 = make_fp16_u16(next_u32(rng));
            std::memcpy(blk6 + 208, &d6, sizeof(d6));
        }
        for (std::size_t i = 0; i < x_cnt; ++i) {
            const uint16_t lo = make_fp16_u16(next_u32(rng));
            const uint32_t ds32 = static_cast<uint32_t>(lo) | (0x3c00u << 16);
            std::memcpy(&h_x[i].ds, &ds32, sizeof(ds32));
            for (int q = 0; q < 32; ++q) {
                h_x[i].qs[q] = static_cast<int8_t>(static_cast<int>(next_u32(rng) % 255u) - 127);
            }
        }

        void* d_w4 = nullptr;
        void* d_w6 = nullptr;
        void* d_x = nullptr;
        float* d_y_ref = nullptr;
        float* d_y_got = nullptr;
        if (cudaMalloc(&d_w4, w4_bytes) != cudaSuccess ||
            cudaMalloc(&d_w6, w6_bytes) != cudaSuccess ||
            cudaMalloc(&d_x, x_bytes) != cudaSuccess ||
            cudaMalloc(&d_y_ref, y_bytes) != cudaSuccess ||
            cudaMalloc(&d_y_got, y_bytes) != cudaSuccess ||
            cudaMemcpyAsync(d_w4, h_w4.data(), w4_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(d_w6, h_w6.data(), w6_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(d_x, h_x.data(), x_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess) {
            (void) cudaGetLastError();
            ok = false;
            fail_kind = 1; fail_k = n_in;
        } else {
            const auto* w4_u8 = static_cast<const uint8_t*>(d_w4);
            const auto* w6_u8 = static_cast<const uint8_t*>(d_w6);
            const auto* x_q = static_cast<const Q81*>(d_x);
            std::vector<float> h_ref(y_cnt);
            std::vector<float> h_got(y_cnt);

            for (int ri = 0; ri < 2 && ok; ++ri) {
                const int n_out = row_list[ri];
                DenseRepackEntry e4{};
                DenseRepackEntry e6{};
                if (!alloc_dense_repack_w32(dev, w4_u8, kDenseTypeQ4K, n_out, n_in, st, e4) ||
                    !alloc_dense_repack_w32(dev, w6_u8, kDenseTypeQ6K, n_out, n_in, st, e6) ||
                    cudaStreamSynchronize(st) != cudaSuccess) {
                    (void) cudaGetLastError();
                    ok = false; fail_kind = 2; fail_k = n_in; fail_rows = n_out;
                } else {
                    for (int nci = 0; nci < 5 && ok; ++nci) {
                        const int nc = nc_list[nci];
                        const std::size_t n_elem = static_cast<std::size_t>(nc) * n_out;
                        const std::size_t smem4 = static_cast<std::size_t>(nc) * xs * 44u;
                        const std::size_t smem6 = static_cast<std::size_t>(nc) * xs * 36u;
                        for (int nti = 0; nti < 2 && ok; ++nti) {
                            const bool nt = (nti != 0);
                            if (cudaMemsetAsync(d_y_ref, 0, n_elem * sizeof(float), st) != cudaSuccess ||
                                cudaMemsetAsync(d_y_got, 0, n_elem * sizeof(float), st) != cudaSuccess) {
                                (void) cudaGetLastError();
                                ok = false; fail_kind = kDenseTypeQ4K; fail_k = n_in; fail_nc = nc; fail_rows = n_out;
                                break;
                            }
                            q4k_launch_exact_lds(w4_u8, x_q, d_y_ref, n_in, n_out, nc, 1, st, nullptr, nullptr, 0, smem4, false);
                            dense_repack_launch(e4, nullptr, x_q, d_y_got, nullptr, nc, nt, st);
                            if (cudaGetLastError() != cudaSuccess ||
                                cudaMemcpyAsync(h_ref.data(), d_y_ref, n_elem * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                                cudaMemcpyAsync(h_got.data(), d_y_got, n_elem * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                                cudaStreamSynchronize(st) != cudaSuccess ||
                                std::memcmp(h_ref.data(), h_got.data(), n_elem * sizeof(float)) != 0) {
                                (void) cudaGetLastError();
                                ok = false; fail_kind = kDenseTypeQ4K; fail_k = n_in; fail_nc = nc; fail_rows = n_out;
                                break;
                            }

                            if (cudaMemsetAsync(d_y_ref, 0, n_elem * sizeof(float), st) != cudaSuccess ||
                                cudaMemsetAsync(d_y_got, 0, n_elem * sizeof(float), st) != cudaSuccess) {
                                (void) cudaGetLastError();
                                ok = false; fail_kind = kDenseTypeQ6K; fail_k = n_in; fail_nc = nc; fail_rows = n_out;
                                break;
                            }
                            q6k_launch_exact_lds(w6_u8, x_q, d_y_ref, n_in, n_out, nc, 1, false, st, nullptr, nullptr, 0, smem6);
                            dense_repack_launch(e6, nullptr, x_q, d_y_got, nullptr, nc, nt, st);
                            if (cudaGetLastError() != cudaSuccess ||
                                cudaMemcpyAsync(h_ref.data(), d_y_ref, n_elem * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                                cudaMemcpyAsync(h_got.data(), d_y_got, n_elem * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                                cudaStreamSynchronize(st) != cudaSuccess ||
                                std::memcmp(h_ref.data(), h_got.data(), n_elem * sizeof(float)) != 0) {
                                (void) cudaGetLastError();
                                ok = false; fail_kind = kDenseTypeQ6K; fail_k = n_in; fail_nc = nc; fail_rows = n_out;
                                break;
                            }
                        }
                    }
                }
                if (e4.buf) (void) cudaFree(e4.buf);
                if (e6.buf) (void) cudaFree(e6.buf);
            }

            if (ok) {
                const int n0 = 21, n1 = 27;
                const uint8_t* w4_2 = w4_u8 + static_cast<std::size_t>(n0) * nsb * kBB_Q4K;
                const uint8_t* w6_2 = w6_u8 + static_cast<std::size_t>(n0) * nsb * BB_Q6K;
                DenseRepackEntry e4a{}, e4b{}, e6a{}, e6b{};
                if (!alloc_dense_repack_w32(dev, w4_u8, kDenseTypeQ4K, n0, n_in, st, e4a) ||
                    !alloc_dense_repack_w32(dev, w4_2,  kDenseTypeQ4K, n1, n_in, st, e4b) ||
                    !alloc_dense_repack_w32(dev, w6_u8, kDenseTypeQ6K, n0, n_in, st, e6a) ||
                    !alloc_dense_repack_w32(dev, w6_2,  kDenseTypeQ6K, n1, n_in, st, e6b) ||
                    cudaStreamSynchronize(st) != cudaSuccess) {
                    (void) cudaGetLastError();
                    ok = false; fail_kind = 3; fail_k = n_in; fail_rows = n0 + n1; fail_pair = 1;
                } else {
                    for (int nc = 1; nc <= 4 && ok; ++nc) {
                        const std::size_t p_elem = static_cast<std::size_t>(nc) * (n0 + n1);
                        const std::size_t smem4p = static_cast<std::size_t>(nc) * xs * 44u;
                        const std::size_t smem6p = static_cast<std::size_t>(nc) * xs * 36u;
                        float* d_y2_ref = d_y_ref + static_cast<std::size_t>(nc) * n0;
                        float* d_y2_got = d_y_got + static_cast<std::size_t>(nc) * n0;
                        for (int nti = 0; nti < 2 && ok; ++nti) {
                            const bool nt = (nti != 0);
                            if (cudaMemsetAsync(d_y_ref, 0, p_elem * sizeof(float), st) != cudaSuccess ||
                                cudaMemsetAsync(d_y_got, 0, p_elem * sizeof(float), st) != cudaSuccess) {
                                (void) cudaGetLastError();
                                ok = false; fail_kind = kDenseTypeQ4K; fail_k = n_in; fail_nc = nc; fail_rows = n0 + n1; fail_pair = 1;
                                break;
                            }
                            q4k_launch_exact_lds(w4_u8, x_q, d_y_ref, n_in, n0, nc, 1, st, w4_2, d_y2_ref, n1, smem4p, false);
                            dense_repack_launch(e4a, &e4b, x_q, d_y_got, d_y2_got, nc, nt, st);
                            if (cudaGetLastError() != cudaSuccess ||
                                cudaMemcpyAsync(h_ref.data(), d_y_ref, p_elem * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                                cudaMemcpyAsync(h_got.data(), d_y_got, p_elem * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                                cudaStreamSynchronize(st) != cudaSuccess ||
                                std::memcmp(h_ref.data(), h_got.data(), p_elem * sizeof(float)) != 0) {
                                (void) cudaGetLastError();
                                ok = false; fail_kind = kDenseTypeQ4K; fail_k = n_in; fail_nc = nc; fail_rows = n0 + n1; fail_pair = 1;
                                break;
                            }

                            if (cudaMemsetAsync(d_y_ref, 0, p_elem * sizeof(float), st) != cudaSuccess ||
                                cudaMemsetAsync(d_y_got, 0, p_elem * sizeof(float), st) != cudaSuccess) {
                                (void) cudaGetLastError();
                                ok = false; fail_kind = kDenseTypeQ6K; fail_k = n_in; fail_nc = nc; fail_rows = n0 + n1; fail_pair = 1;
                                break;
                            }
                            q6k_launch_exact_lds(w6_u8, x_q, d_y_ref, n_in, n0, nc, 1, false, st, w6_2, d_y2_ref, n1, smem6p);
                            dense_repack_launch(e6a, &e6b, x_q, d_y_got, d_y2_got, nc, nt, st);
                            if (cudaGetLastError() != cudaSuccess ||
                                cudaMemcpyAsync(h_ref.data(), d_y_ref, p_elem * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                                cudaMemcpyAsync(h_got.data(), d_y_got, p_elem * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                                cudaStreamSynchronize(st) != cudaSuccess ||
                                std::memcmp(h_ref.data(), h_got.data(), p_elem * sizeof(float)) != 0) {
                                (void) cudaGetLastError();
                                ok = false; fail_kind = kDenseTypeQ6K; fail_k = n_in; fail_nc = nc; fail_rows = n0 + n1; fail_pair = 1;
                                break;
                            }
                        }
                    }
                }
                if (e4a.buf) (void) cudaFree(e4a.buf);
                if (e4b.buf) (void) cudaFree(e4b.buf);
                if (e6a.buf) (void) cudaFree(e6a.buf);
                if (e6b.buf) (void) cudaFree(e6b.buf);
            }
        }

        (void) cudaStreamSynchronize(st);
        if (d_w4) (void) cudaFree(d_w4);
        if (d_w6) (void) cudaFree(d_w6);
        if (d_x) (void) cudaFree(d_x);
        if (d_y_ref) (void) cudaFree(d_y_ref);
        if (d_y_got) (void) cudaFree(d_y_got);
    }
    (void) cudaStreamDestroy(st);
    if (dev_ok && prev_dev != dev) (void) cudaSetDevice(prev_dev);

    if (!ok) {
        std::fprintf(stderr, "[rdna-dense-repack-w32] dev=%d FAIL (kind=%d K=%d NC=%d rows=%d pair=%d) - disabling\n",
                     dev, fail_kind, fail_k, fail_nc, fail_rows, fail_pair);
        g_dense_repack_w32_disabled[dev].store(true, std::memory_order_release);
        g_dense_repack_w32_st_state[dev].store(1, std::memory_order_release);
        return false;
    }
    std::fprintf(stderr, "[rdna-dense-repack-w32] dev=%d 0-diff PASS\n", dev);
    g_dense_repack_w32_st_state[dev].store(2, std::memory_order_release);
    return true;
}

}  // namespace

bool rdna_q6k_exact_enabled() {
    if (g_q6k_repack_w32_bypass) return false;
    if (rdna_q6k_exact_env_on()) return true;
    return rdna_q6k_repack_on() && g_q6k_repack_w32_any.load(std::memory_order_acquire);
}

bool rdna_q6k_exact_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                          const void* w2v, float* y2, int n_out2) {
    if (g_q6k_repack_w32_bypass) return false;
    if (rdna_q6k_repack_pair2(w, w2v, xq, y, y2, n_in, n_out, n_out2, ncols, stream)) return true;
    if (!rdna_q6k_exact_env_on()) return false;
    if (!w || !xq || !y) return false;
    if ((reinterpret_cast<std::uintptr_t>(w) & 3u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(xq) & 3u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(y) & 3u) != 0u) return false;
    if (n_in <= 0 || (n_in & 255) != 0 || n_out <= 0 || ncols < 1 || ncols > 16) return false;
    if (w2v != nullptr && (!y2 || n_out2 <= 0 ||
        (reinterpret_cast<std::uintptr_t>(w2v) & 3u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(y2) & 3u) != 0u)) return false;
    const int max_nc = ncols > 8 ? (ncols == 9 ? 5 : 8) : ncols;
    const std::size_t max_smem = static_cast<std::size_t>(max_nc) * static_cast<std::size_t>(n_in / 32) * 36u;
    if (max_smem > 49152u) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const bool use_nt = rdna_dense_use_nt(n_out, w2v, n_out2, 32768);
    const bool use_v2 = rdna_mmvq_v2_on() && ((n_in & 511) == 0) && run_rdna_mmvq_v2_selftest_once(s);
    const int r = rdna_q6k_rows_pref();
    const int xs = n_in / 32;
    int c0 = 0;
    while (c0 < ncols) {
        const int rem = ncols - c0;
        const int nc = rem > 8 ? (rem == 9 ? 5 : 8) : rem;
        const std::size_t smem = static_cast<std::size_t>(nc) * static_cast<std::size_t>(xs) * 36u;
        const Q81* xc = x + static_cast<std::size_t>(c0) * xs;
        float* yc = y + static_cast<std::size_t>(c0) * n_out;
        float* y2c = y2 ? (y2 + static_cast<std::size_t>(c0) * n_out2) : nullptr;
        if (use_v2) q6k_launch_exact_lds_v2(wb, xc, yc, n_in, n_out, nc, r, use_nt, s, w2, y2c, n_out2, smem);
        else        q6k_launch_exact_lds(wb, xc, yc, n_in, n_out, nc, r, use_nt, s, w2, y2c, n_out2, smem);
        c0 += nc;
    }
    return true;
}

bool rdna_q6k_exact_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_q6k_exact_mmvq2(w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

bool rdna_q4k_exact_lds_on() {
    if (!dev_is_rdna_wave32()) return false;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_RDNA_Q4K_EXACT_LDS");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

bool rdna_q4k_exact_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                          const void* w2v, float* y2, int n_out2) {
    if (!rdna_q4k_exact_lds_on()) return false;
    if (!w || !xq || !y || !stream) return false;
    if ((reinterpret_cast<std::uintptr_t>(w) & 15u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(xq) & 3u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(y) & 3u) != 0u) return false;
    if (n_in <= 0 || (n_in & 255) != 0 || n_out <= 0 || ncols < 1 || ncols > 16) return false;
    if (w2v != nullptr && (!y2 || n_out2 <= 0 ||
        (reinterpret_cast<std::uintptr_t>(w2v) & 15u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(y2) & 3u) != 0u)) return false;
    const int xs = n_in / 32;
    const std::size_t bytes_per_col = static_cast<std::size_t>(xs) * 44u;
    const int max_nc = static_cast<int>(49152u / bytes_per_col);
    if (max_nc < 1) return false;
    const int cap_nc = max_nc > 8 ? 8 : max_nc;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    int r = rdna_q4k_rows_pref();
    if (r == 2 && rdna_q4k_adapt_r_on()) {
        const int max_out = w2 ? (n_out > n_out2 ? n_out : n_out2) : n_out;
        if (max_out <= 1024) r = 1;
    }
    const bool use_nt = rdna_dense_use_nt(n_out, w2v, n_out2, 0);
    const bool use_v2 = rdna_mmvq_v2_on() && run_rdna_mmvq_v2_selftest_once(s);
    int c0 = 0;
    while (c0 < ncols) {
        const int rem = ncols - c0;
        const int nc = (cap_nc == 8 && rem > 8) ? (rem == 9 ? 5 : 8) : (rem < cap_nc ? rem : cap_nc);
        const std::size_t smem = static_cast<std::size_t>(nc) * bytes_per_col;
        const Q81* xc = x + static_cast<std::size_t>(c0) * xs;
        float* yc = y + static_cast<std::size_t>(c0) * n_out;
        float* y2c = y2 ? (y2 + static_cast<std::size_t>(c0) * n_out2) : nullptr;
        if (use_v2) q4k_launch_exact_lds_v2(wb, xc, yc, n_in, n_out, nc, r, use_nt, s, w2, y2c, n_out2, smem);
        else        q4k_launch_exact_lds(wb, xc, yc, n_in, n_out, nc, r, s, w2, y2c, n_out2, smem, use_nt);
        c0 += nc;
    }
    return true;
}

bool rdna_q4k_exact_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_q4k_exact_mmvq2(w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

bool rdna_q6k_draft_head(const void* weights, const void* x_q8_1, float* y,
                         int n_in, int n_out, int ncols, void* stream) {
    if (!dev_is_rdna_wave32()) return false;
    static const bool draft_off = [] {
        const char* v = std::getenv("STRATA_RDNA_Q6K_DRAFT");
        return v != nullptr && v[0] == '0';
    }();
    if (draft_off) return false;
    if (!weights || !x_q8_1 || !y) return false;
    if ((reinterpret_cast<std::uintptr_t>(weights) & 3u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(x_q8_1) & 3u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(y) & 3u) != 0u) return false;
    if (n_in <= 0 || (n_in & 255) != 0 || n_out <= 0 || ncols < 1 || ncols > 8) return false;
    const std::size_t smem = static_cast<std::size_t>(ncols) * static_cast<std::size_t>(n_in / 32) * 36u;
    const auto* wb = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81*>(x_q8_1);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const bool use_nt = rdna_dense_use_nt(n_out, nullptr, 0, 32768);
    const int r = rdna_q6k_rows_pref();
    if (smem <= 49152u) {
        const bool use_v2 = rdna_mmvq_v2_on() && ((n_in & 511) == 0) && run_rdna_mmvq_v2_selftest_once(s);
        if (use_v2) q6k_launch_exact_lds_v2(wb, x, y, n_in, n_out, ncols, r, use_nt, s, nullptr, nullptr, 0, smem);
        else        q6k_launch_exact_lds(wb, x, y, n_in, n_out, ncols, r, use_nt, s, nullptr, nullptr, 0, smem);
    } else {
        q6k_launch_lds(wb, x, y, n_in, n_out, ncols, r, use_nt, s, nullptr, nullptr, 0);
    }
    return true;
}

bool rdna_q6k_head_argmax(const void* w, const void* xq, uint32_t* out_nonfinite,
                          unsigned long long* scratch_u64, int n_in, int n_out, int ncols, void* stream) {
    if (!dev_is_gfx1030_wave32()) return false;
    if (!w || !xq || !scratch_u64 || !stream) return false;
    if (n_in != 2048 || n_out < 32768 || ncols < 1 || ncols > 8) return false;
    if ((reinterpret_cast<std::uintptr_t>(w) & 3u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(xq) & 3u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(scratch_u64) & 7u) != 0u) return false;
    if (out_nonfinite != nullptr && (reinterpret_cast<std::uintptr_t>(out_nonfinite) & 3u) != 0u) return false;

    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int r = rdna_q6k_rows_pref();
    if (!rdna_q6k_enabled() || rdna_q6k_exact_env_on()) {
        const bool use_v2 = rdna_mmvq_v2_on() && run_rdna_mmvq_v2_selftest_once(s);
        if (use_v2) q6k_launch_exact_lds_head_argmax_v2(wb, x, out_nonfinite, scratch_u64, n_out, ncols, r, s);
        else        q6k_launch_exact_lds_head_argmax(wb, x, out_nonfinite, scratch_u64, n_out, ncols, r, s);
    } else {
        q6k_launch_lds_head_argmax(wb, x, out_nonfinite, scratch_u64, n_out, ncols, r, s);
    }
    return true;
}

bool rdna_q6k_enabled() {
    if (!dev_is_wave32_or_64()) return false;
    static const int env = [] {
        if (const char* v = std::getenv("STRATA_RDNA_Q6K"); v != nullptr && v[0] != '\0') return v[0] == '1' ? 1 : 0;
        if (const char* f = std::getenv("STRATA_HIP_FAST_DEC"); f != nullptr && f[0] != '\0') return f[0] == '1' ? 2 : 0;
        return -1;
    }();
    if (env == 0) return false;
    if (env == 1) return true;
    if (env == 2) return arch_is_rdna3_or_4();
    return strata::core::rdna23_active() && !strata::core::rdna23_exact();
}

bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_kq_mmvq2(type, w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2v, float* y2, int n_out2) {
    if (g_dense_repack_w32_bypass) return false;
    if (!rdna_q6k_enabled() || !w || !xq || !y || n_in <= 0 || n_in % QK != 0 || n_out <= 0 || ncols < 1 || ncols > 16) {
        return false;
    }
    if (w2v != nullptr && (!y2 || n_out2 <= 0)) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        float* y2c = y2 ? (y2 + (size_t) c0 * n_out2) : nullptr;
        switch (type) {
            case 12:
                if (ncols < 4 && !rdna_kq_all_enabled() &&
                    !(strata::core::rdna23_active() && !strata::core::rdna23_exact()) && !strata::core::halo_q4_fast()) return false;
                kq_launch_slice<12>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 13:
                if (ncols < 4 && !rdna_kq_all_enabled() &&
                    !(strata::core::rdna23_active() && !strata::core::rdna23_exact()) && !strata::core::halo_q4_fast()) return false;
                kq_launch_slice<13>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 23:
                kq_launch_slice<23>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 21:
                kq_launch_slice<21>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 8:
            case 18:
                if (w2 != nullptr) return false;
                if (!strata::kernels::hip_unsloth::hip_unsloth_dp4a_mmvq(type, wb, xc, yc, n_in, n_out, nc, 1.0f, s)) {
                    return false;
                }
                break;
            default:
                return false;
        }
    }
    return true;
}

bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_q6k_mmvq2(w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

void q6k_launch_slice(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, unsigned blocks,
                      cudaStream_t s, const uint8_t* w2, float* y2, int n_out2) {
    q6k_launch_slice_nt<false>(wb, x, y, n_in, n_out, nc, blocks, s, w2, y2, n_out2);
}

bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2v, float* y2, int n_out2) {
    if (g_q6k_repack_w32_bypass || g_dense_repack_w32_bypass) return false;
    if (rdna_q6k_repack_pair2(w, w2v, xq, y, y2, n_in, n_out, n_out2, ncols, stream)) return true;
    if (!rdna_q6k_enabled() || !w || !xq || !y || n_in <= 0 || n_in % QK != 0 || n_out <= 0 || ncols < 1 || ncols > 16) {
        return false;
    }
    if (w2v != nullptr && (!y2 || n_out2 <= 0)) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = (cudaStream_t) stream;
    const bool use_nt = (rdna_q6k_nt_enabled() && n_out >= 65536 && (!w2v || n_out2 >= 65536)) ||
                        rdna_dense_use_nt(n_out, w2v, n_out2, 0);
    const int lds_mode = rdna_q6k_lds_mode();
    const bool use_lds = (lds_mode > 0) || (lds_mode < 0 && ncols >= 9);
    if (use_lds) {
        const int r = rdna_q6k_rows_pref();
        q6k_launch_lds(wb, x, y, n_in, n_out, ncols, r, use_nt, s, w2, y2, n_out2);
        return true;
    }
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    const int xs = n_in / 32;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        float* y2c = y2 ? (y2 + (size_t) c0 * n_out2) : nullptr;
        if (use_nt) q6k_launch_slice_nt<true>(wb, xc, yc, n_in, n_out, nc, blocks, s, w2, y2c, n_out2);
        else        q6k_launch_slice(wb, xc, yc, n_in, n_out, nc, blocks, s, w2, y2c, n_out2);
    }
    return true;
}

bool rdna_q80_wmma_supported(int n_in, int n_out1, int n_out2, int ncols) {
    if (!rdna_q6k_enabled()) return false;
    static const bool wmma_dec_off = [] {
        const char* v = std::getenv("STRATA_RDNA_Q80_WMMA");
        return v != nullptr && v[0] == '0';
    }();
    if (wmma_dec_off) return false;
    if (ncols < 8 || ncols > 16 || (n_in % 32) != 0 || (n_out1 < 64 && n_out2 < 64)) return false;
    return arch_is_rdna3_or_4();
}

bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!rdna_q6k_enabled()) return false;
    static const bool wmma_dec_off = [] {
        const char* v = std::getenv("STRATA_RDNA_Q80_WMMA");
        return v != nullptr && v[0] == '0';
    }();
    if (wmma_dec_off) return false;
    if (ncols < 8 || ncols > 16 || (n_in % 32) != 0 || n_out < 64) return false;
    if (!arch_is_gfx11_wmma()) {
        return strata::kernels::hip_unsloth::hip_unsloth_wmma_q80_mmvq(w, xq, y, n_in, n_out, ncols, stream);
    }
    const unsigned blocks = (unsigned) ((n_out + 63) / 64);
    rdna_q80_wmma_t8_kernel<<<blocks, 128, 0, (cudaStream_t) stream>>>(
        static_cast<const Q80*>(w), static_cast<const Q81*>(xq), y, n_in, n_out, ncols);
    return true;
}

bool rdna_q6k_repack_on() {
    if (!dev_is_rdna_wave32()) return false;
    if (g_q6k_repack_w32_disabled.load(std::memory_order_acquire)) return false;
    return rdna_q6k_repack_env_on();
}

void register_q6k_repack_w32(const void* w, int n_in, int n_out) {
    if (!rdna_q6k_repack_on() || !w || n_out <= 0) return;
    if (n_in != 512 && n_in != 2048 && n_in != 4096) return;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return;
    }
    if (!run_q6k_repack_selftest_once(dev)) return;
    Q6KRepackW32 entry{};
    if (!alloc_q6k_repack_w32(w, n_in, n_out, dev, nullptr, entry)) return;
    if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaFree(entry.buf);
        return;
    }
    std::lock_guard<std::mutex> lk(g_q6k_repack_w32_mu);
    auto& m = q6k_repack_w32_map();
    auto it = m.find(w);
    if (it != m.end() && it->second.buf) {
        int cur_dev = -1;
        if (cudaGetDevice(&cur_dev) == cudaSuccess && it->second.dev >= 0 && cur_dev != it->second.dev) {
            (void) cudaSetDevice(it->second.dev);
            (void) cudaFree(it->second.buf);
            (void) cudaSetDevice(cur_dev);
        } else {
            (void) cudaFree(it->second.buf);
        }
    }
    m[w] = entry;
    g_q6k_repack_w32_any.store(!m.empty(), std::memory_order_release);
}

void unregister_q6k_repack_w32(const void* w) {
    dense_repack_w32_unregister_ptr(w);
    if (!w || !g_q6k_repack_w32_any.load(std::memory_order_acquire)) return;
    Q6KRepackW32 victim{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(g_q6k_repack_w32_mu);
        auto& m = q6k_repack_w32_map();
        const auto it = m.find(w);
        if (it != m.end()) {
            victim = it->second;
            m.erase(it);
            found = true;
            g_q6k_repack_w32_any.store(!m.empty(), std::memory_order_release);
        }
    }
    if (found && victim.buf) {
        int cur_dev = -1;
        if (cudaGetDevice(&cur_dev) == cudaSuccess && victim.dev >= 0 && cur_dev != victim.dev) {
            (void) cudaSetDevice(victim.dev);
            (void) cudaFree(victim.buf);
            (void) cudaSetDevice(cur_dev);
        } else {
            (void) cudaFree(victim.buf);
        }
    }
}

bool rdna_dense_repack_w32_enabled() {
    if (!rdna_dense_repack_w32_env_on()) return false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (!dev_is_gfx1030_w32_dev(dev)) return false;
    return !g_dense_repack_w32_disabled[dev].load(std::memory_order_acquire);
}

bool rdna_dense_repack_w32_selftest(int dev, void* stream) {
    if (!rdna_dense_repack_w32_env_on()) return false;
    if (dev < 0 || dev >= 64 || !dev_is_gfx1030_w32_dev(dev)) return false;
    const int cached = g_dense_repack_w32_st_state[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached == 2;

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const cudaError_t cap_err = cudaStreamIsCapturing(s, &cap);
    if (cap_err != cudaSuccess) (void) cudaGetLastError();
    const bool capturing = (cap_err == cudaSuccess && cap != cudaStreamCaptureStatusNone);
    if (!capturing) {
        return run_dense_repack_w32_selftest_body(dev);
    }

    bool ok = false;
    std::thread th([dev, &ok]() {
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        ok = run_dense_repack_w32_selftest_body(dev);
    });
    th.join();
    return ok;
}

void rdna_dense_repack_w32_register(int dev, const void* w_raw, int qtype, int n_out, int k_in, void* stream) {
    if (!rdna_dense_repack_w32_env_on() || !w_raw || n_out <= 0) return;
    if (rdna_dense_repack_w32_mode() == 2 && qtype != kDenseTypeQ6K) return;
    if (dev < 0 || dev >= 64 || !dev_is_gfx1030_w32_dev(dev)) return;
    if (g_dense_repack_w32_disabled[dev].load(std::memory_order_acquire)) return;
    if (qtype != kDenseTypeQ4K && qtype != kDenseTypeQ6K) return;
    if (k_in != 2048 && k_in != 4096) return;

    const DenseRepackKey key{dev, w_raw};
    {
        std::lock_guard<std::mutex> lk(g_dense_repack_w32_mu);
        const auto& m = dense_repack_w32_map();
        const auto it = m.find(key);
        if (it != m.end() && it->second.qtype == qtype &&
            it->second.n_out == n_out && it->second.k_in == k_in) {
            return;
        }
    }

    DenseRepackEntry entry{};
    if (!alloc_dense_repack_w32(dev, w_raw, qtype, n_out, k_in, static_cast<cudaStream_t>(stream), entry)) {
        return;
    }

    DenseRepackEntry old{};
    bool had_old = false;
    {
        std::lock_guard<std::mutex> lk(g_dense_repack_w32_mu);
        auto& m = dense_repack_w32_map();
        const auto it = m.find(key);
        if (it != m.end()) {
            if (it->second.qtype == qtype && it->second.n_out == n_out && it->second.k_in == k_in) {
                old = entry;
                had_old = true;
            } else {
                old = it->second;
                had_old = true;
                it->second = entry;
            }
        } else {
            m.emplace(key, entry);
        }
        g_dense_repack_w32_any[dev].store(true, std::memory_order_release);
        g_dense_repack_w32_any_global.store(true, std::memory_order_release);
    }
    if (had_old && old.buf) {
        int cur_dev = -1;
        if (cudaGetDevice(&cur_dev) == cudaSuccess && old.dev >= 0 && cur_dev != old.dev) {
            (void) cudaSetDevice(old.dev);
            (void) cudaFree(old.buf);
            (void) cudaSetDevice(cur_dev);
        } else {
            (void) cudaFree(old.buf);
        }
    }
}

bool rdna_dense_repack_w32_try_pair2(const void* w0, const void* w1, int qtype, const void* x_q8_1,
                                     float* y0, float* y1, int n0, int n1, int k_in, int ncols, void* stream) {
    if (g_dense_repack_w32_bypass || !rdna_dense_repack_w32_env_on()) return false;
    if (qtype != kDenseTypeQ4K && qtype != kDenseTypeQ6K) return false;
    if (k_in != 2048 && k_in != 4096) return false;
    if (!w0 || !x_q8_1 || !y0 || n0 <= 0 || ncols < 1 || ncols > 16) return false;
    if (w1 != nullptr && (!y1 || n1 <= 0)) return false;
    if ((reinterpret_cast<std::uintptr_t>(x_q8_1) & 3u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(y0) & 3u) != 0u ||
        (w1 != nullptr && (reinterpret_cast<std::uintptr_t>(y1) & 3u) != 0u)) {
        return false;
    }

    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (!dev_is_gfx1030_w32_dev(dev) || g_dense_repack_w32_disabled[dev].load(std::memory_order_acquire)) {
        return false;
    }
    if (!g_dense_repack_w32_any[dev].load(std::memory_order_acquire)) return false;

    if (g_dense_repack_w32_st_state[dev].load(std::memory_order_acquire) == 0) {
        if (!rdna_dense_repack_w32_selftest(dev, stream)) return false;
    } else if (g_dense_repack_w32_st_state[dev].load(std::memory_order_acquire) != 2) {
        return false;
    }

    DenseRepackEntry a{};
    DenseRepackEntry b{};
    {
        std::lock_guard<std::mutex> lk(g_dense_repack_w32_mu);
        const auto& m = dense_repack_w32_map();
        const auto it0 = m.find(DenseRepackKey{dev, w0});
        if (it0 == m.end() || it0->second.qtype != qtype ||
            it0->second.n_out != n0 || it0->second.k_in != k_in) {
            return false;
        }
        a = it0->second;
        if (w1 != nullptr) {
            const auto it1 = m.find(DenseRepackKey{dev, w1});
            if (it1 == m.end() || it1->second.qtype != qtype ||
                it1->second.n_out != n1 || it1->second.k_in != k_in) {
                return false;
            }
            b = it1->second;
        }
    }

    const auto* x = static_cast<const Q81*>(x_q8_1);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const bool use_nt = rdna_dense_repack_w32_nt_on() && (n0 >= 4096 || n1 >= 4096);
    const DenseRepackEntry* bp = w1 ? &b : nullptr;
    const int xs = k_in / 32;
    int c0 = 0;
    while (c0 < ncols) {
        const int rem = ncols - c0;
        const int nc = rem > 8 ? (rem == 9 ? 5 : 8) : rem;
        const Q81* xc = x + static_cast<std::size_t>(c0) * xs;
        float* y0c = y0 + static_cast<std::size_t>(c0) * n0;
        float* y1c = y1 ? (y1 + static_cast<std::size_t>(c0) * n1) : nullptr;
        dense_repack_launch(a, bp, xc, y0c, y1c, nc, use_nt, s);
        c0 += nc;
    }
    return true;
}

bool rdna_dense_repack_w32_try_single(const void* w, int qtype, const void* x_q8_1, float* y,
                                      int n_out, int k_in, int ncols, void* stream) {
    return rdna_dense_repack_w32_try_pair2(w, nullptr, qtype, x_q8_1, y, nullptr, n_out, 0, k_in, ncols, stream);
}

bool rdna_q80_dpp_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!rdna_q6k_enabled() || ncols < 1 || ncols > 7 || (n_in % 32) != 0 || n_out <= 0) return false;
    const auto* wb = static_cast<const Q80*>(w);
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) ((n_out + 7) / 8);
    cudaStream_t s = (cudaStream_t) stream;
    switch (ncols) {
        case 1: rdna_q80_dpp_kernel<1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 2: rdna_q80_dpp_kernel<2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 3: rdna_q80_dpp_kernel<3><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 4: rdna_q80_dpp_kernel<4><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 5: rdna_q80_dpp_kernel<5><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 6: rdna_q80_dpp_kernel<6><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        default: rdna_q80_dpp_kernel<7><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
    }
    return true;
}
#else

bool rdna_q6k_enabled() { return false; }
bool rdna_q6k_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q6k_mmvq2(const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_q6k_exact_enabled() { return false; }
bool rdna_q6k_exact_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q6k_exact_mmvq2(const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_q4k_exact_lds_on() { return false; }
bool rdna_q4k_exact_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q4k_exact_mmvq2(const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_q6k_draft_head(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q6k_head_argmax(const void*, const void*, uint32_t*, unsigned long long*, int, int, int, void*) { return false; }
bool rdna_kq_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_kq_mmvq2(int, const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_q80_wmma_supported(int, int, int, int) { return false; }
bool rdna_q80_wmma_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q6k_repack_on() { return false; }
void register_q6k_repack_w32(const void*, int, int) {}
void unregister_q6k_repack_w32(const void*) {}
bool rdna_dense_repack_w32_enabled() { return false; }
void rdna_dense_repack_w32_register(int, const void*, int, int, int, void*) {}
bool rdna_dense_repack_w32_selftest(int, void*) { return false; }
bool rdna_dense_repack_w32_try_single(const void*, int, const void*, float*, int, int, int, void*) { return false; }
bool rdna_dense_repack_w32_try_pair2(const void*, const void*, int, const void*, float*, float*, int, int, int, int, void*) { return false; }
bool rdna_q80_dpp_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }

#endif

bool rdna_kq_all_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_RDNA_KQ_ALL");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

}  // namespace strata::kernels
