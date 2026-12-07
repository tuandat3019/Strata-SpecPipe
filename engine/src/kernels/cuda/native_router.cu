// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "strata/kernels/native_router.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
#if defined(__HIPCC__)
bool router_dpp_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ROUTER_DPP");
        return !(v != nullptr && *v != '\0' && std::atoi(v) == 0);
    }();
    return on;
}
#endif
template <bool USE_DPP, int MASK>
__device__ __forceinline__ int router_xor_i32(int v) {
    static_assert(MASK == 1 || MASK == 2 || MASK == 4 || MASK == 8 || MASK == 16);
    if constexpr (USE_DPP) {
#if defined(__gfx906__)
        if constexpr (MASK == 1)  return __builtin_amdgcn_update_dpp(0, v, 0xB1, 0xf, 0xf, false);
        if constexpr (MASK == 2)  return __builtin_amdgcn_update_dpp(0, v, 0x4E, 0xf, 0xf, false);
        if constexpr (MASK == 4)  return __builtin_amdgcn_ds_swizzle(v, 0x101f);
        if constexpr (MASK == 8)  return __builtin_amdgcn_update_dpp(0, v, 0x128, 0xf, 0xf, false);
        return __builtin_amdgcn_ds_swizzle(v, 0x401f);
#elif defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
        if constexpr (MASK == 1)  return __builtin_amdgcn_update_dpp(0, v, 0x161, 0xf, 0xf, false);
        if constexpr (MASK == 2)  return __builtin_amdgcn_update_dpp(0, v, 0x162, 0xf, 0xf, false);
        if constexpr (MASK == 4)  return __builtin_amdgcn_update_dpp(0, v, 0x164, 0xf, 0xf, false);
        if constexpr (MASK == 8)  return __builtin_amdgcn_update_dpp(0, v, 0x168, 0xf, 0xf, false);
        return __builtin_amdgcn_permlanex16(0, v, 0x76543210, 0xfedcba98, false, false);
#endif
    }
#if defined(__gfx906__) || (defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)))
    else
#endif
    {
#if defined(__HIPCC__)
        return __shfl_xor(v, MASK, 32);
#else
        return __shfl_xor_sync(0xffffffffu, v, MASK, 32);
#endif
    }
}
template <bool USE_DPP, int MASK>
__device__ __forceinline__ float router_xor_f32(float v) {
    static_assert(MASK == 1 || MASK == 2 || MASK == 4 || MASK == 8 || MASK == 16);
#if defined(__gfx906__) || (defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)))
    if constexpr (USE_DPP) {
        return __int_as_float(router_xor_i32<true, MASK>(__float_as_int(v)));
    } else
#endif
    {
#if defined(__HIPCC__)
        return __shfl_xor(v, MASK, 32);
#else
        return __shfl_xor_sync(0xffffffffu, v, MASK, 32);
#endif
    }
}
template <bool USE_DPP>
__device__ __forceinline__ float warp_sum(float value) {
    value += router_xor_f32<USE_DPP, 16>(value);
    value += router_xor_f32<USE_DPP, 8>(value);
    value += router_xor_f32<USE_DPP, 4>(value);
    value += router_xor_f32<USE_DPP, 2>(value);
    value += router_xor_f32<USE_DPP, 1>(value);
    return value;
}
template <bool USE_DPP>
__device__ __forceinline__ float warp_max(float value) {
    value = fmaxf(value, router_xor_f32<USE_DPP, 16>(value));
    value = fmaxf(value, router_xor_f32<USE_DPP, 8>(value));
    value = fmaxf(value, router_xor_f32<USE_DPP, 4>(value));
    value = fmaxf(value, router_xor_f32<USE_DPP, 2>(value));
    value = fmaxf(value, router_xor_f32<USE_DPP, 1>(value));
    return value;
}
template <bool USE_DPP, int MASK>
__device__ __forceinline__ void warp_argmax_step(float& best, int& expert) {
    const float other = router_xor_f32<USE_DPP, MASK>(best);
    const int other_id = router_xor_i32<USE_DPP, MASK>(expert);
    if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
}
template <bool USE_DPP>
__device__ __forceinline__ void warp_argmax(float& best, int& expert) {
    warp_argmax_step<USE_DPP, 16>(best, expert);
    warp_argmax_step<USE_DPP, 8>(best, expert);
    warp_argmax_step<USE_DPP, 4>(best, expert);
    warp_argmax_step<USE_DPP, 2>(best, expert);
    warp_argmax_step<USE_DPP, 1>(best, expert);
}
template <int MASK>
__device__ __forceinline__ void warp_argmax_resident_step(float& bv, int& bi) {
    const float ov = router_xor_f32<true, MASK>(bv);
    const int oi = router_xor_i32<true, MASK>(bi);
    if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
}
template <bool USE_DPP = true>
__launch_bounds__(256, 1)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights) {
    // Preserve the pinned 32x8 block geometry; only row zero is active here.
    // blockIdx.x = the token (a multi-token launch; 0 for the single one)
    logits += (size_t) blockIdx.x * 512; ids += (size_t) blockIdx.x * 10; weights += (size_t) blockIdx.x * 10;
    if (threadIdx.y != 0) return;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    __syncthreads();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max<USE_DPP>(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum<USE_DPP>(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
        warp_argmax<USE_DPP>(best, expert);
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum<USE_DPP>(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
template <bool USE_DPP = true>
__launch_bounds__(256, 1)
__global__ void route_multi(const float* __restrict__ logits, int32_t* __restrict__ ids,
                            float* __restrict__ weights, int n_tok) {
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * 512; ids += (size_t) tk * 10; weights += (size_t) tk * 10;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max<USE_DPP>(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum<USE_DPP>(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
        warp_argmax<USE_DPP>(best, expert);
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum<USE_DPP>(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
// The same contract for other (experts, top-k) shapes - Qwen3.6-35B-A3B's 256 / 8 - one warp per token, n_tok tokens
// (8 per block).  The 512 / 10 path keeps its own kernels above (the Flash-Next bits), this template is only used
// for the other shapes.
template <int NE, int K, bool USE_DPP = true>
__launch_bounds__(256, 1)
__global__ void route_topk(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                           int n_tok) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * NE; ids += (size_t) tk * K; weights += (size_t) tk * K;
    const int lane = threadIdx.x;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < V; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max<USE_DPP>(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum<USE_DPP>(sum);
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
        warp_argmax<USE_DPP>(best, expert);
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum<USE_DPP>(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < K) weights[lane] = selected * inverse_selected_sum;
}
#ifdef STRATA_Q4_OPT
// qwen4-opt (alesha-pro/Strata 0d42d69f1a): the 256 / 8 router of the q4_lite shape without the full softmax.  Top-K on the logits (exp is monotonic, the 1 / sum
// over all experts cancels in the renormalisation), then the softmax of the K selected logits only: 8 expf instead of 256.  The same experts as route_topk, the
// weights within fp32 rounding of it.  A separate kernel: route_topk (Qwen3.6, the Coder) keeps its bits.
template <int NE, int K, bool USE_DPP = true>
__launch_bounds__(256, 1)
__global__ void route_topk_logits(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                                  int n_tok) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * NE; ids += (size_t) tk * K; weights += (size_t) tk * K;
    const int lane = threadIdx.x;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = logits[lane + i * 32];
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float sel_logit = -FLT_MAX;
    float top0_logit = -FLT_MAX;
#pragma unroll
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
        warp_argmax<USE_DPP>(best, expert);
        if (rank == 0) top0_logit = best;
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < V; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;   // unrolled register mask: no dynamic values[expert / 32] local-memory spill
            }
            ids[rank] = expert;
        }
        if (rank == lane) sel_logit = best;
    }
    const float w_raw = (lane < K) ? expf(sel_logit - top0_logit) : 0.0f;
    float selected_sum = warp_sum<USE_DPP>(w_raw);
    selected_sum = max(selected_sum, 6.103515625e-5f);
    if (lane < K) weights[lane] = w_raw / selected_sum;
}
#endif
bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}
void native_router_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_router_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream) {
    if (!stream || !valid(logits, 512 * 4) || !valid(ids, 10 * 4) || !valid(weights, 10 * 4)
        || overlap(logits, 512 * 4, ids, 10 * 4) || overlap(logits, 512 * 4, weights, 10 * 4)
        || overlap(ids, 10 * 4, weights, 10 * 4))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
#if defined(__HIPCC__)
    if (router_dpp_enabled()) route<true><<<1, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    else
#endif
        route<false><<<1, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 512 * 4) || !valid(ids, (size_t) n_tok * 10 * 4) ||
        !valid(weights, (size_t) n_tok * 10 * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,512]/[n,10] buffers");
#if defined(__HIPCC__)
    if (router_dpp_enabled()) route_multi<true><<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights, n_tok);
    else
#endif
        route_multi<false><<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
bool native_router_topk_supported(int n_expert, int k) { return (n_expert == 512 && k == 10) || (n_expert == 256 && k == 8); }
void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream) {
    if (n_expert == 512 && k == 10) {   // Flash-Next: the pinned kernels above, unchanged
        if (n_tok == 1) native_router_top10(logits, ids, weights, stream);
        else native_router_top10_multi(logits, ids, weights, n_tok, stream);
        return;
    }
    if (!stream || n_tok < 1 || !native_router_topk_supported(n_expert, k) ||
        !valid(logits, (size_t) n_tok * n_expert * 4) || !valid(ids, (size_t) n_tok * k * 4) ||
        !valid(weights, (size_t) n_tok * k * 4))
        throw std::invalid_argument("native_router_topk: a stream, a supported (experts, k) and aligned buffers");
#if defined(__HIPCC__)
    if (router_dpp_enabled())
        route_topk<256, 8, true><<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(
            logits, ids, weights, n_tok);
    else
#endif
        route_topk<256, 8, false><<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(
            logits, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
#ifdef STRATA_Q4_OPT
void native_router_topk_logits(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 256 * 4) || !valid(ids, (size_t) n_tok * 8 * 4) ||
        !valid(weights, (size_t) n_tok * 8 * 4))
        throw std::invalid_argument("native_router_topk_logits: a stream and aligned [n,256] / [n,8] buffers");
#if defined(__HIPCC__)
    if (router_dpp_enabled())
        route_topk_logits<256, 8, true><<<(unsigned) ((n_tok + 7) / 8), dim3(32, n_tok < 8 ? n_tok : 8), 0, static_cast<cudaStream_t>(stream)>>>(
            logits, ids, weights, n_tok);
    else
#endif
        route_topk_logits<256, 8, false><<<(unsigned) ((n_tok + 7) / 8), dim3(32, n_tok < 8 ? n_tok : 8), 0, static_cast<cudaStream_t>(stream)>>>(
            logits, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
#endif

// STRATA_ROUTE_RESIDENT (EXPERIMENTAL, opt-in, changes the output): residency-biased routing for 512 x 10.
// After the top-10: for the ranks lo..hi a non-resident expert is replaced by the best resident expert not already
// picked when its logit is within `margin` of the replaced one; the weights are then the softmax of the selected
// logits (the router's renormalisation).  Tokens without a swap keep the router's exact bits.
// stats (device, 4 x uint64): [0] tail entries seen, [1] swaps, [2] non-resident entries before, [3] after.
//
// One warp per token.  This used to be one THREAD per token scanning all 512 experts (4 ranks x 512 x 12 scalar
// ops on up to 6 threads): 45 us per layer, 2.2 ms of a 19.4 ms window, which is exactly what the option saved in
// PCIe experts (~2.4 ms) - the swap cost as much as the misses it removed.  The ranks are still visited in order
// (a swap changes the set already picked), but the scan is coalesced (lane j reads f = j, j + 32, ...) and reduced
// within the warp.  The bits are unchanged: a strictly greater logit wins, the smallest expert index breaks ties,
// and the softmax is the same expression.
template <bool USE_DPP = true>
__global__ void route_resident_k(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                                 const int32_t* __restrict__ res, int n_tok, float margin, int lo, int hi,
                                 unsigned long long* __restrict__ stats) {
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    const int lane = (int) threadIdx.x;
    const float* l = logits + (size_t) t * 512;
    int32_t* id = ids + (size_t) t * 10;
    int32_t my[10];
    for (int r = 0; r < 10; ++r) my[r] = id[r];
    int swaps = 0, tail = 0, before = 0;
    if (lane == 0)
        for (int r = 0; r < 10; ++r) before += res[my[r]] < 0;
    for (int r = lo; r <= hi && r < 10; ++r) {
        const int e = my[r];
        if (res[e] >= 0) continue;                      // already resident: uniform across the warp
        if (lane == 0) ++tail;
        float bv = -INFINITY;
        int bi = -1;
        for (int f = lane; f < 512; f += 32) {
            if (res[f] < 0) continue;
            bool used = false;
            for (int q = 0; q < 10; ++q) used |= my[q] == f;
            if (used) continue;
            if (l[f] > bv) { bv = l[f]; bi = f; }
        }
        if constexpr (USE_DPP) {
            warp_argmax_resident_step<16>(bv, bi);
            warp_argmax_resident_step<8>(bv, bi);
            warp_argmax_resident_step<4>(bv, bi);
            warp_argmax_resident_step<2>(bv, bi);
            warp_argmax_resident_step<1>(bv, bi);
        } else {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
            }
        }
        if (lane == 0 && bi >= 0 && l[e] - bv <= margin) { my[r] = bi; ++swaps; }
        my[r] = __shfl_sync(0xffffffffu, my[r], 0);     // all lanes keep the same picked set
    }
    int after = 0;
    if (lane == 0)
        for (int r = 0; r < 10; ++r) after += res[my[r]] < 0;
    const int sw = __shfl_sync(0xffffffffu, swaps, 0);
    if (sw) {
        float m = -INFINITY;
        for (int r = 0; r < 10; ++r) m = fmaxf(m, l[my[r]]);
        float ex[10], sum = 0.0f;
        for (int r = 0; r < 10; ++r) { ex[r] = expf(l[my[r]] - m); sum += ex[r]; }
        for (int r = 0; r < 10; ++r) weights[(size_t) t * 10 + r] = ex[r] / sum;
    }
    if (lane == 0) {
        for (int r = 0; r < 10; ++r) id[r] = my[r];
        if (stats) {
            atomicAdd(stats + 0, (unsigned long long) tail);
            atomicAdd(stats + 1, (unsigned long long) sw);
            atomicAdd(stats + 2, (unsigned long long) before);
            atomicAdd(stats + 3, (unsigned long long) after);
        }
    }
}
void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream) {
    if (!stream || n_tok < 1 || !res_layer) throw std::invalid_argument("native_route_resident: bad arguments");
#if defined(__HIPCC__)
    if (router_dpp_enabled())
        route_resident_k<true><<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(
            logits, ids, weights, res_layer, n_tok, margin, rank_lo, rank_hi, stats);
    else
#endif
        route_resident_k<false><<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(
            logits, ids, weights, res_layer, n_tok, margin, rank_lo, rank_hi, stats);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}
