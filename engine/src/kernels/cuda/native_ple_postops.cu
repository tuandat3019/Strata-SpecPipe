// Arithmetic adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// src/models/qwen4exp.cpp and ggml-cuda/{reduce_rows.cuh,sumrows.cu,unary.cu}.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/tree_verify_kernels.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/native_gr_norm.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/window_limits.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::kernels {
namespace {
constexpr int N = strata::core::kCompiledGeometry.n_embd, H = strata::core::kCompiledGeometry.hc, D = N * H, HISTORY = 9;
static_assert(N == strata::core::kCompiledGeometry.n_embd && H == strata::core::kCompiledGeometry.hc, "native_ple_postops is compiled for core/geometry.hpp");
__device__ float warp_sum(float x) {
    for (int offset = 16; offset; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}
__global__ void gate_kernel(const float* key, const float* query, float* gate, float scale) {
    // SUM_ROWS selects 512 threads for four rows on the target GPU. Preserve
    // its eight partial lanes and materialized MUL rounding (never a dot FMA).
    float sums[8] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = threadIdx.x + j * 512;
        const float p = d < N ? __fmul_rn(key[blockIdx.x * N + d], query[blockIdx.x * N + d]) : 0.0f;
        sums[j] += p;
    }
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum += sums[j];
    __shared__ float partials[32];
    sum = warp_sum(sum);
    const int lane = threadIdx.x % 32;
    if (!lane) partials[threadIdx.x / 32] = sum;
    __syncthreads();
    sum = lane < 16 ? partials[lane] : 0.0f;
    sum = warp_sum(sum);
    if (threadIdx.x == 0) {
        const float s = __fmaf_rn(scale, sum, 0.0f); // ggml SCALE's zero bias
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sign = float((s > 0.0f) - (s < 0.0f));
        gate[blockIdx.x] = 1.0f / (1.0f + expf(-__fmul_rn(sign, mag)));
    }
}
__global__ void broadcast_kernel(const float* value, const float* gate, float* gated) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) gated[i] = __fmul_rn(value[i % N], gate[i / N]);
}
__global__ void conv_residual_kernel(const float* history, const float* normalized,
                                    const uint16_t* weights, const float* hidden,
                                    const float* gated, float* conv, float* result) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float x = k == 3 ? normalized[c] : history[c * HISTORY + 3 * k];
        const float w = __half2float(__ushort_as_half(weights[c * 4 + k]));
        const float term = __fmul_rn(x, w);
        sum = k == 0 ? term : __fadd_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    conv[c] = activation;
    // Exact hidden/result alias is safe: each thread owns one element.
    result[c] = __fadd_rn(hidden[c], __fadd_rn(gated[c], activation));
}
// ---- the batch: T tokens, the same arithmetic per element as the kernels above
// weighted_rms_norm (native_gr_norm.cu) with the gamma row repeating every H rows (one token's H groups)
__device__ float norm_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}
__global__ void rms_rep_kernel(const float* __restrict__ input, const float* __restrict__ gamma,
                               float* __restrict__ output) {
    constexpr int BlockSize = 1024;             // native_gr_rms_norm_weighted's choice for 2560 columns
    const int tid = threadIdx.x;
    const size_t row_offset = size_t(blockIdx.x) * N;
    input += row_offset;
    output += row_offset;
    gamma += size_t(blockIdx.x % H) * N;
    float partial = 0.0f;
    for (int col = tid; col < N; col += BlockSize) {
        const float value = input[col];
        partial += value * value;
    }
    __shared__ float sums[32];
    partial = norm_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < BlockSize / 32) partial = sums[lane];
    partial = norm_warp_sum(partial);
    const float mean = partial / N;
    const float scale = rsqrtf(mean + NG_RMS_EPS);
    for (int col = tid; col < N; col += BlockSize) output[col] = scale * input[col] * gamma[col];
}
// rms_rep_kernel with the column count as a RUN-TIME divisor, as weighted_rms_norm<1024> (native_gr_rms_norm_weighted,
// the per-token path) divides: under --use_fast_math a division by the constant N may become a multiplication by its
// rounded reciprocal, which is not bitwise the run-time division.
__global__ void rms_rep_rt_kernel(const float* __restrict__ input, const float* __restrict__ gamma,
                                  float* __restrict__ output, int n_cols, float epsilon) {
    constexpr int BlockSize = 1024;
    const int tid = threadIdx.x;
    const size_t row_offset = size_t(blockIdx.x) * n_cols;
    input += row_offset;
    output += row_offset;
    gamma += size_t(blockIdx.x % H) * n_cols;
    float partial = 0.0f;
    for (int col = tid; col < n_cols; col += BlockSize) {
        const float value = input[col];
        partial += value * value;
    }
    __shared__ float sums[32];
    partial = norm_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < BlockSize / 32) partial = sums[lane];
    partial = norm_warp_sum(partial);
    const float mean = partial / n_cols;
    const float scale = rsqrtf(mean + epsilon);
    for (int col = tid; col < n_cols; col += BlockSize) output[col] = scale * input[col] * gamma[col];
}
__global__ void broadcast_batch_kernel(const float* value, const float* gate, float* gated, int T) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * D) return;
    const size_t t = i / D, d = i % D;
    gated[i] = __fmul_rn(value[t * N + d % N], gate[t * H + d / N]);
}
// the dilated conv (taps 9, 6, 3 tokens back and this one) and the residual; a tap before the chunk reads the history
__global__ void conv_residual_batch_kernel(const float* history, const float* normalized, const uint16_t* weights,
                                           float* hidden, const float* gated, int T,
                                           const int32_t* __restrict__ t_main_d = nullptr) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * D) return;
    const int t = int(i / D), c = int(i % D);
    const int tm = (t_main_d != nullptr) ? (*t_main_d < T ? (*t_main_d > 0 ? *t_main_d : 0) : T) : T;
    const int t_eff = (t >= tm) ? 0 : t;
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = t_eff - 9 + 3 * k;             // the token this tap reads (k == 3: this one)
        const float x = (k == 3) ? normalized[size_t(t) * D + c]
                                 : (p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HISTORY + (9 + p)]);
        const float wk = __half2float(__ushort_as_half(weights[c * 4 + k]));
        const float term = __fmul_rn(x, wk);
        sum = k == 0 ? term : __fadd_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    hidden[i] = __fadd_rn(hidden[i], __fadd_rn(gated[i], activation));
}
// the history after the chunk: the last nine normalized rows (older ones from the history when T < 9)
__global__ void history_batch_kernel(float* history, const float* normalized, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float h[HISTORY];
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) {
        const int p = T - HISTORY + r;
        h[r] = p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HISTORY + (T + r)];
    }
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) history[size_t(c) * HISTORY + r] = h[r];
}

struct PleEmptyLds {};
struct PleSnapLds { float buf[8][32][HISTORY]; };

__device__ __forceinline__ void ple_store_hist9_coalesced(
    float (&s_snap)[8][32][HISTORY], int warp, int lane, int warp_c0, int c,
    const float (&hist)[HISTORY], float* __restrict__ dst_base, bool do_war_sync) {
    if (warp_c0 + 32 <= D) {
#pragma unroll
        for (int r = 0; r < HISTORY; ++r) s_snap[warp][lane][r] = hist[r];
        __syncwarp(0xffffffffu);
        const float* s_lin = &s_snap[warp][0][0];
        float* warp_out = dst_base + size_t(warp_c0) * HISTORY;
#pragma unroll
        for (int p = 0; p < HISTORY; ++p) {
            const int idx = lane + p * 32;
            warp_out[idx] = s_lin[idx];
        }
        if (do_war_sync) __syncwarp(0xffffffffu);
    } else if (c < D) {
        float* out = dst_base + size_t(c) * HISTORY;
#pragma unroll
        for (int r = 0; r < HISTORY; ++r) out[r] = hist[r];
    }
}

// history_batch_kernel that also writes the history after each of the T tokens (`snap`, T x 9 x 10240): pure copies,
// the values T history advances (ple_history_advance) leave
template <bool COALESCE_SNAP>
__global__ void __launch_bounds__(256) history_batch_snap_kernel(float* history, const float* normalized, int T, float* snap,
                                                                   const int32_t* __restrict__ t_main_d = nullptr) {
    __shared__ std::conditional_t<COALESCE_SNAP, PleSnapLds, PleEmptyLds> s_lds;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (!COALESCE_SNAP) {
        (void) s_lds;
        if (c >= D) return;
    }
    const int tm = (t_main_d != nullptr) ? (*t_main_d < T ? (*t_main_d > 0 ? *t_main_d : 0) : T) : T;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int warp_c0 = int(blockIdx.x) * 256 + warp * 32;
    float h0[HISTORY];
    if (c < D) {
#pragma unroll
        for (int r = 0; r < HISTORY; ++r) h0[r] = history[size_t(c) * HISTORY + r];
    }
    for (int t = 0; t < T; ++t) {
        const bool is_alt = (t >= tm);
        if constexpr (COALESCE_SNAP) {
            float h_snap[HISTORY];
            if (c < D) {
                if (is_alt) {
#pragma unroll
                    for (int r = 0; r < HISTORY - 1; ++r) h_snap[r] = h0[r + 1];
                    h_snap[HISTORY - 1] = normalized[size_t(t) * D + c];
                } else {
#pragma unroll
                    for (int r = 0; r < HISTORY; ++r) {
                        const int p = r + t + 1 - HISTORY;      // after t + 1 advances row r holds token p, or an older row
                        h_snap[r] = p >= 0 ? normalized[size_t(p) * D + c] : h0[r + t + 1];
                    }
                }
            }
            ple_store_hist9_coalesced(s_lds.buf, warp, lane, warp_c0, c, h_snap, snap + size_t(t) * HISTORY * D, true);
        } else {
            float* out = snap + size_t(t) * HISTORY * D + size_t(c) * HISTORY;
            if (is_alt) {
#pragma unroll
                for (int r = 0; r < HISTORY - 1; ++r) out[r] = h0[r + 1];
                out[HISTORY - 1] = normalized[size_t(t) * D + c];
            } else {
#pragma unroll
                for (int r = 0; r < HISTORY; ++r) {
                    const int p = r + t + 1 - HISTORY;      // after t + 1 advances row r holds token p, or an older row
                    out[r] = p >= 0 ? normalized[size_t(p) * D + c] : h0[r + t + 1];
                }
            }
        }
    }
    if constexpr (COALESCE_SNAP) {
        float h_fin[HISTORY];
        if (c < D) {
#pragma unroll
            for (int r = 0; r < HISTORY; ++r) {
                const int p = r + tm - HISTORY;
                h_fin[r] = p >= 0 ? normalized[size_t(p) * D + c] : h0[r + tm];
            }
        }
        ple_store_hist9_coalesced(s_lds.buf, warp, lane, warp_c0, c, h_fin, history, false);
    } else {
#pragma unroll
        for (int r = 0; r < HISTORY; ++r) {
            const int p = r + tm - HISTORY;
            history[size_t(c) * HISTORY + r] = p >= 0 ? normalized[size_t(p) * D + c] : h0[r + tm];
        }
    }
}

bool ple_fuse4_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PLE_FUSE4");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

__global__ void rms_rep_rt_pair_kernel(float* key, const float* __restrict__ norm_key,
                                       const float* __restrict__ hidden, const float* __restrict__ norm_query,
                                       float* __restrict__ query_norm, int n_cols, float epsilon) {
    constexpr int BlockSize = 1024;
    const int tid = threadIdx.x;
    const int row = (int) blockIdx.x;
    const bool second = (blockIdx.y != 0u);
    const size_t row_offset = size_t(row) * n_cols;
    const float* in = (second ? hidden : key) + row_offset;
    float* out = (second ? query_norm : key) + row_offset;
    const float* gamma = (second ? norm_query : norm_key) + size_t(row % H) * n_cols;
    float partial = 0.0f;
    for (int col = tid; col < n_cols; col += BlockSize) {
        const float value = in[col];
        partial += value * value;
    }
    __shared__ float sums[32];
    partial = norm_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < BlockSize / 32) partial = sums[lane];
    partial = norm_warp_sum(partial);
    const float mean = partial / n_cols;
    const float scale = rsqrtf(mean + epsilon);
    for (int col = tid; col < n_cols; col += BlockSize) out[col] = scale * in[col] * gamma[col];
}

__global__ void broadcast_rms_rep_rt_kernel(const float* __restrict__ value, const float* __restrict__ gate,
                                            float* __restrict__ gated, const float* __restrict__ gamma,
                                            float* __restrict__ output, int n_cols, float epsilon) {
    constexpr int BlockSize = 1024;
    constexpr int kMaxIters = (N + BlockSize - 1) / BlockSize;
    const int tid = threadIdx.x;
    const int row = (int) blockIdx.x;
    const int t = row / H;
    const int h = row % H;
    const size_t row_offset = size_t(row) * n_cols;
    const float* val_t = value + size_t(t) * n_cols;
    float* gated_row = gated + row_offset;
    float* out_row = output + row_offset;
    const float* gam_row = gamma + size_t(h) * n_cols;
    const float g_scalar = gate[row];
    float gv[kMaxIters];
    float partial = 0.0f;
    int iter = 0;
    for (int col = tid; col < n_cols; col += BlockSize, ++iter) {
        const float v = __fmul_rn(val_t[col], g_scalar);
        gated_row[col] = v;
        gv[iter] = v;
        partial += v * v;
    }
    __shared__ float sums[32];
    partial = norm_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < BlockSize / 32) partial = sums[lane];
    partial = norm_warp_sum(partial);
    const float mean = partial / n_cols;
    const float scale = rsqrtf(mean + epsilon);
    iter = 0;
    for (int col = tid; col < n_cols; col += BlockSize, ++iter) {
        out_row[col] = scale * gv[iter] * gam_row[col];
    }
}

template <bool COALESCE_SNAP>
__global__ void __launch_bounds__(256) conv_residual_history_snap_batch_kernel(float* __restrict__ history,
                                                                               const float* __restrict__ normalized,
                                                                               const uint16_t* __restrict__ weights,
                                                                               float* __restrict__ hidden,
                                                                               const float* __restrict__ gated,
                                                                               int T, float* __restrict__ snap,
                                                                               const int32_t* __restrict__ t_main_d = nullptr) {
    __shared__ std::conditional_t<COALESCE_SNAP, PleSnapLds, PleEmptyLds> s_lds;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (!COALESCE_SNAP) {
        (void) s_lds;
        if (c >= D) return;
    }
    const int tm = (t_main_d != nullptr) ? (*t_main_d < T ? (*t_main_d > 0 ? *t_main_d : 0) : T) : T;
    const int n_alt = T - tm;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int warp_c0 = int(blockIdx.x) * 256 + warp * 32;
    float hist[HISTORY];
    float wk[4];
    if (c < D) {
#pragma unroll
        for (int r = 0; r < HISTORY; ++r) hist[r] = history[size_t(c) * HISTORY + r];
#pragma unroll
        for (int k = 0; k < 4; ++k) wk[k] = __half2float(__ushort_as_half(weights[c * 4 + k]));
    }
    for (int step = 0; step < T; ++step) {
        const bool is_alt = (step < n_alt);
        const int t = is_alt ? (tm + step) : (step - n_alt);
        float snap_h[HISTORY];
        if (c < D) {
            const size_t idx = size_t(t) * D + c;
            const float norm_t = normalized[idx];
            float sum = __fmul_rn(hist[0], wk[0]);
            sum = __fadd_rn(sum, __fmul_rn(hist[3], wk[1]));
            sum = __fadd_rn(sum, __fmul_rn(hist[6], wk[2]));
            sum = __fadd_rn(sum, __fmul_rn(norm_t, wk[3]));
            const float activation = sum / (1.0f + expf(-sum));
            hidden[idx] = __fadd_rn(hidden[idx], __fadd_rn(gated[idx], activation));
            if (is_alt) {
#pragma unroll
                for (int r = 0; r < HISTORY - 1; ++r) snap_h[r] = hist[r + 1];
                snap_h[HISTORY - 1] = norm_t;
            } else {
#pragma unroll
                for (int r = 0; r < HISTORY - 1; ++r) hist[r] = hist[r + 1];
                hist[HISTORY - 1] = norm_t;
#pragma unroll
                for (int r = 0; r < HISTORY; ++r) snap_h[r] = hist[r];
            }
        }
        if constexpr (COALESCE_SNAP) {
            ple_store_hist9_coalesced(s_lds.buf, warp, lane, warp_c0, c, snap_h, snap + size_t(t) * HISTORY * D, true);
        } else {
            float* out = snap + size_t(t) * HISTORY * D + size_t(c) * HISTORY;
#pragma unroll
            for (int r = 0; r < HISTORY; ++r) out[r] = snap_h[r];
        }
    }
    if constexpr (COALESCE_SNAP) {
        ple_store_hist9_coalesced(s_lds.buf, warp, lane, warp_c0, c, hist, history, false);
    } else {
#pragma unroll
        for (int r = 0; r < HISTORY; ++r) history[size_t(c) * HISTORY + r] = hist[r];
    }
}

bool ple_fuse_v3_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PLE_FUSE_V3");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

__global__ void __launch_bounds__(1024) ple_row_fused_v3_kernel(
    float* __restrict__ key, const float* __restrict__ norm_key,
    const float* __restrict__ hidden, const float* __restrict__ norm_query,
    const float* __restrict__ value, float* __restrict__ gate, float* __restrict__ gated,
    const float* __restrict__ norm_conv, float* __restrict__ query_norm,
    int n_cols, float epsilon, float gate_scale) {
    constexpr int BlockSize = 1024;
    constexpr int kMaxIters = (N + BlockSize - 1) / BlockSize;
    __shared__ float s_key[N];
    __shared__ float s_qry[N];
    __shared__ float sums_k[32];
    __shared__ float sums_q[32];
    __shared__ float s_gate;

    const int tid = (int) threadIdx.x;
    const int lane = tid % 32;
    const int row = (int) blockIdx.x;
    const int t = row / H;
    const int h = row % H;
    const size_t row_offset = size_t(row) * n_cols;
    const size_t gam_offset = size_t(h) * n_cols;

    float* key_row = key + row_offset;
    const float* hid_row = hidden + row_offset;
    const float* nk_row = norm_key + gam_offset;
    const float* nq_row = norm_query + gam_offset;

    float kv[kMaxIters];
    float qv[kMaxIters];
    float pk = 0.0f;
    float pq = 0.0f;
    int iter = 0;
    for (int col = tid; col < n_cols; col += BlockSize, ++iter) {
        const float vk = key_row[col];
        const float vq = hid_row[col];
        kv[iter] = vk;
        qv[iter] = vq;
        pk += vk * vk;
        pq += vq * vq;
    }
    pk = norm_warp_sum(pk);
    pq = norm_warp_sum(pq);
    if (lane == 0) {
        sums_k[tid / 32] = pk;
        sums_q[tid / 32] = pq;
    }
    __syncthreads();
    pk = 0.0f;
    pq = 0.0f;
    if (lane < BlockSize / 32) {
        pk = sums_k[lane];
        pq = sums_q[lane];
    }
    pk = norm_warp_sum(pk);
    pq = norm_warp_sum(pq);
    const float scale_k = rsqrtf(pk / n_cols + epsilon);
    const float scale_q = rsqrtf(pq / n_cols + epsilon);
    iter = 0;
    for (int col = tid; col < n_cols; col += BlockSize, ++iter) {
        const float kn = scale_k * kv[iter] * nk_row[col];
        const float qn = scale_q * qv[iter] * nq_row[col];
        s_key[col] = kn;
        s_qry[col] = qn;
        key_row[col] = kn;
    }
    __syncthreads();

    if (tid < 512) {
        float g_sums[8] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = tid + j * 512;
            const float p = d < N ? __fmul_rn(s_key[d], s_qry[d]) : 0.0f;
            g_sums[j] += p;
        }
        float gsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) gsum += g_sums[j];
        gsum = warp_sum(gsum);
        if (lane == 0) sums_k[tid / 32] = gsum;
    }
    __syncthreads();
    if (tid < 32) {
        float gsum = lane < 16 ? sums_k[lane] : 0.0f;
        gsum = warp_sum(gsum);
        if (tid == 0) {
            const float s = __fmaf_rn(gate_scale, gsum, 0.0f);
            const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            const float sign = float((s > 0.0f) - (s < 0.0f));
            const float gval = 1.0f / (1.0f + expf(-__fmul_rn(sign, mag)));
            s_gate = gval;
            gate[row] = gval;
        }
    }
    __syncthreads();

    const float* val_t = value + size_t(t) * n_cols;
    float* gated_row = gated + row_offset;
    float* out_row = query_norm + row_offset;
    const float* gam_c_row = norm_conv + gam_offset;
    const float g_scalar = s_gate;
    float partial_c = 0.0f;
    iter = 0;
    for (int col = tid; col < n_cols; col += BlockSize, ++iter) {
        const float v = __fmul_rn(val_t[col], g_scalar);
        gated_row[col] = v;
        kv[iter] = v;
        partial_c += v * v;
    }
    partial_c = norm_warp_sum(partial_c);
    if (lane == 0) sums_q[tid / 32] = partial_c;
    __syncthreads();
    partial_c = 0.0f;
    if (lane < BlockSize / 32) partial_c = sums_q[lane];
    partial_c = norm_warp_sum(partial_c);
    const float scale_c = rsqrtf(partial_c / n_cols + epsilon);
    iter = 0;
    for (int col = tid; col < n_cols; col += BlockSize, ++iter) {
        out_row[col] = scale_c * kv[iter] * gam_c_row[col];
    }
}

__device__ __forceinline__ void ple_tree_anc_table(const int32_t* __restrict__ d_parent, int T,
                                                   int s_anc[kTreeMaxT][kTreeMaxT],
                                                   int s_depth[kTreeMaxT]) {
    __shared__ int s_par[kTreeMaxT];
    __shared__ int s_rev[kTreeMaxT];
    if (threadIdx.x == 0) {
        for (int u = 0; u < T; ++u) s_par[u] = d_parent[u];
        for (int u = 0; u < T; ++u) {
            int len = 0;
            int cur = u;
            while (cur >= 0 && len < kTreeMaxT) {
                s_rev[len++] = cur;
                cur = s_par[cur];
            }
            s_depth[u] = len - 1;
            for (int k = 0; k < len; ++k) s_anc[u][k] = s_rev[len - 1 - k];
        }
    }
    __syncthreads();
}

__global__ void conv_residual_tree_kernel(const float* __restrict__ history,
                                          const float* __restrict__ normalized,
                                          const uint16_t* __restrict__ weights,
                                          float* __restrict__ hidden,
                                          const float* __restrict__ gated, int T,
                                          const int32_t* __restrict__ d_parent) {
    __shared__ int s_anc[kTreeMaxT][kTreeMaxT];
    __shared__ int s_depth[kTreeMaxT];
    ple_tree_anc_table(d_parent, T, s_anc, s_depth);

    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * D) return;
    const int u = int(i / D), c = int(i % D);
    const int depth = s_depth[u];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = depth - HISTORY + 3 * k;
        const float x = (p >= 0) ? normalized[size_t(s_anc[u][p]) * D + c]
                                 : history[size_t(c) * HISTORY + (HISTORY + p)];
        const float wk = __half2float(__ushort_as_half(weights[c * 4 + k]));
        const float term = __fmul_rn(x, wk);
        sum = (k == 0) ? term : __fadd_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    hidden[i] = __fadd_rn(hidden[i], __fadd_rn(gated[i], activation));
}

__global__ void history_tree_snap_kernel(const float* __restrict__ history,
                                         const float* __restrict__ normalized, int T,
                                         const int32_t* __restrict__ d_parent,
                                         float* __restrict__ snap) {
    __shared__ int s_anc[kTreeMaxT][kTreeMaxT];
    __shared__ int s_depth[kTreeMaxT];
    ple_tree_anc_table(d_parent, T, s_anc, s_depth);

    const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (c >= D) return;
    const float* h_c = history + size_t(c) * HISTORY;
    for (int u = 0; u < T; ++u) {
        const int depth = s_depth[u];
        float* out = snap + size_t(u) * HISTORY * D + size_t(c) * HISTORY;
#pragma unroll
        for (int r = 0; r < HISTORY; ++r) {
            const int p = r + depth + 1 - HISTORY;
            out[r] = (p >= 0) ? normalized[size_t(s_anc[u][p]) * D + c] : h_c[r + depth + 1];
        }
    }
}

struct PleSlotHistories { float* p[kWindowMaxT]; int group[kWindowMaxT]; };

#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define STRATA_PLE_GRID_CONSTANT const __grid_constant__
#else
#define STRATA_PLE_GRID_CONSTANT const
#endif

// One thread owns one channel of a slot. Proposals of the same slot advance its history in row order;
// different slots and channels are independent. This also avoids a device-side pointer-array upload.
__global__ void postops_slots_kernel(STRATA_PLE_GRID_CONSTANT PleSlotHistories histories, const float* normalized, const uint16_t* weights,
                                     float* hidden, const float* gated, int T, int groups, float* snap) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(groups) * D) return;
    const int group = int(i / D), c = int(i % D);
    float* h = histories.p[group] + size_t(c) * HISTORY;
    const int first = groups == T ? group : 0;
    const int end = groups == T ? group + 1 : T;
    for (int t = first; t < end; ++t) {
        if (histories.group[t] != group) continue;
        const size_t row = size_t(t) * D + c;
        float sum = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float x = k == 3 ? normalized[row] : h[3 * k];
            const float w = __half2float(__ushort_as_half(weights[c * 4 + k]));
            const float term = __fmul_rn(x, w);
            sum = k == 0 ? term : __fadd_rn(sum, term);
        }
        const float activation = sum / (1.0f + expf(-sum));
        hidden[row] = __fadd_rn(hidden[row], __fadd_rn(gated[row], activation));
#pragma unroll
        for (int r = 0; r < HISTORY - 1; ++r) h[r] = h[r + 1];
        h[HISTORY - 1] = normalized[row];
        if (snap) {
            float* out = snap + size_t(t) * HISTORY * D + size_t(c) * HISTORY;
#pragma unroll
            for (int r = 0; r < HISTORY; ++r) out[r] = h[r];
        }
    }
}

struct Span { const void* p; size_t bytes; size_t alignment; };
bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<uintptr_t>(a.p), y = reinterpret_cast<uintptr_t>(b.p);
    return x < y + b.bytes && y < x + a.bytes;
}
void validate(Span span) {
    const auto p = reinterpret_cast<uintptr_t>(span.p);
    if (!p || p % span.alignment || p > std::numeric_limits<uintptr_t>::max() - span.bytes)
        throw std::invalid_argument("native PLE postops require nonnull aligned bounded spans");
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(std::string("native PLE postops launch: ") + cudaGetErrorString(error));
}
} // namespace

void native_ple_postops(const float* projected_key, const float* hidden,
                        const float* value, const float* history,
                        const PleWeights& w, const NativePlePostopsBuffers& b, void* stream) {
    if (!stream) throw std::invalid_argument("native PLE postops require an explicit stream");
    const Span inputs[] = {{projected_key,D*4,4}, {hidden,D*4,4}, {value,N*4,4},
        {history,HISTORY*D*4,4}, {w.norm_key,D*4,4}, {w.norm_query,D*4,4},
        {w.norm_conv,D*4,4}, {w.conv1d_f16,4*D*2,2}};
    const Span outputs[] = {{b.key,D*4,4}, {b.query,D*4,4}, {b.gate,H*4,4},
        {b.gated,D*4,4}, {b.normalized,D*4,4}, {b.conv,D*4,4}, {b.result,D*4,4}};
    for (const auto& span : inputs) validate(span);
    for (const auto& span : outputs) validate(span);
    for (size_t i = 0; i < 7; ++i) {
        for (size_t j = 0; j < 8; ++j)
            if (!(i == 6 && j == 1 && b.result == hidden) && overlaps(outputs[i], inputs[j]))
                throw std::invalid_argument("native PLE postops output overlaps an input or weight");
        for (size_t j = i + 1; j < 7; ++j)
            if (!(i == 1 && j == 4 && b.query == b.normalized) && overlaps(outputs[i], outputs[j]))
                throw std::invalid_argument("native PLE postops writable spans overlap");
    }
    native_gr_rms_norm_weighted(projected_key,w.norm_key,b.key,N,H,NG_RMS_EPS,stream);
    native_gr_rms_norm_weighted(hidden,w.norm_query,b.query,N,H,NG_RMS_EPS,stream);
    auto st = static_cast<cudaStream_t>(stream);
    gate_kernel<<<H,512,0,st>>>(b.key,b.query,b.gate,1.0f / std::sqrt(float(N)));
    broadcast_kernel<<<D/256,256,0,st>>>(value,b.gate,b.gated);
    launch_check();
    native_gr_rms_norm_weighted(b.gated,w.norm_conv,b.normalized,N,H,NG_RMS_EPS,stream);
    conv_residual_kernel<<<D/256,256,0,st>>>(history,b.normalized,w.conv1d_f16,hidden,b.gated,b.conv,b.result);
    launch_check();
}

void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream) {
    if (!stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gated || !gate)
        throw std::invalid_argument("native PLE postops batch: null input or empty batch");
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(T) * H;
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    rms_rep_kernel<<<rows, 1024, 0, st>>>(key, w.norm_key, key);
    rms_rep_kernel<<<rows, 1024, 0, st>>>(hidden, w.norm_query, query_norm);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
    broadcast_batch_kernel<<<blocks, 256, 0, st>>>(value, gate, gated, T);
    rms_rep_kernel<<<rows, 1024, 0, st>>>(gated, w.norm_conv, query_norm);
    conv_residual_batch_kernel<<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T);
    history_batch_kernel<<<D / 256, 256, 0, st>>>(history, query_norm, T);
    launch_check();
}

bool ple_fuse_v2_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PLE_FUSE_V2");
        if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
        const char* v3 = std::getenv("STRATA_PLE_FUSE_V3");
        return v3 != nullptr && v3[0] != '\0' && std::atoi(v3) != 0;
    }();
    return on;
}

void native_ple_postops_batch_snap(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                   float* query_norm, float* gated, float* gate, int T, float* snap, void* stream,
                                   const int32_t* t_main_d) {
    if (!stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gated || !gate || !snap)
        throw std::invalid_argument("native PLE postops batch (snapshots): null input or empty batch");
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(T) * H;
    if (ple_fuse_v3_on()) {
        ple_row_fused_v3_kernel<<<rows, 1024, 0, st>>>(
            key, w.norm_key, hidden, w.norm_query, value, gate, gated, w.norm_conv, query_norm,
            N, NG_RMS_EPS, 1.0f / std::sqrt(float(N)));
        conv_residual_history_snap_batch_kernel<true><<<unsigned((D + 255) / 256), 256, 0, st>>>(
            history, query_norm, w.conv1d_f16, hidden, gated, T, snap, t_main_d);
        launch_check();
        return;
    }
    static const bool fuse4_explicit_off = [] {
        const char* v = std::getenv("STRATA_PLE_FUSE4");
        return v != nullptr && v[0] != '\0' && std::atoi(v) == 0;
    }();
    const bool use_v2 = ple_fuse_v2_on();
    const bool use_fuse4 = ple_fuse4_on() || (use_v2 && !fuse4_explicit_off);
    if (use_fuse4) {
        rms_rep_rt_pair_kernel<<<dim3(rows, 2u), 1024, 0, st>>>(key, w.norm_key, hidden, w.norm_query, query_norm, N,
                                                                 NG_RMS_EPS);
        gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
        broadcast_rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(value, gate, gated, w.norm_conv, query_norm, N, NG_RMS_EPS);
        if (use_v2) {
            conv_residual_history_snap_batch_kernel<true><<<unsigned((D + 255) / 256), 256, 0, st>>>(
                history, query_norm, w.conv1d_f16, hidden, gated, T, snap, t_main_d);
        } else {
            conv_residual_history_snap_batch_kernel<false><<<unsigned((D + 255) / 256), 256, 0, st>>>(
                history, query_norm, w.conv1d_f16, hidden, gated, T, snap, t_main_d);
        }
        launch_check();
        return;
    }
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(key, w.norm_key, key, N, NG_RMS_EPS);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(hidden, w.norm_query, query_norm, N, NG_RMS_EPS);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
    broadcast_batch_kernel<<<blocks, 256, 0, st>>>(value, gate, gated, T);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(gated, w.norm_conv, query_norm, N, NG_RMS_EPS);
    conv_residual_batch_kernel<<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T, t_main_d);
    if (use_v2) {
        history_batch_snap_kernel<true><<<D / 256, 256, 0, st>>>(history, query_norm, T, snap, t_main_d);
    } else {
        history_batch_snap_kernel<false><<<D / 256, 256, 0, st>>>(history, query_norm, T, snap, t_main_d);
    }
    launch_check();
}

void native_ple_postops_tree_snap(float* key, float* hidden, const float* value,
                                  const float* history, const PleWeights& w,
                                  float* query_norm, float* gated, float* gate,
                                  int T, const int32_t* d_parent, float* snap, void* stream) {
    if (!stream || T <= 0 || T > kTreeMaxT || !key || !hidden || !value || !history ||
        !query_norm || !gated || !gate || !d_parent || !snap) {
        throw std::invalid_argument("native PLE postops tree (snapshots): invalid arguments");
    }
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(T) * H;
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(key, w.norm_key, key, N, NG_RMS_EPS);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(hidden, w.norm_query, query_norm, N, NG_RMS_EPS);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
    broadcast_batch_kernel<<<blocks, 256, 0, st>>>(value, gate, gated, T);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(gated, w.norm_conv, query_norm, N, NG_RMS_EPS);
    conv_residual_tree_kernel<<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T, d_parent);
    history_tree_snap_kernel<<<unsigned((D + 255) / 256), 256, 0, st>>>(history, query_norm, T, d_parent, snap);
    launch_check();
}

void native_ple_postops_slot_batch(float* key, float* hidden, const float* value, float* const* histories,
                                   const PleWeights& w, float* query_norm, float* gated, float* gate, int T,
                                   float* snap, void* stream) {
    if (!stream || T <= 0 || T > kWindowMaxT || !key || !hidden || !value || !histories || !query_norm || !gated || !gate)
        throw std::invalid_argument("native PLE slot batch: null input or invalid batch");
    PleSlotHistories hs{};
    int groups = 0;
    for (int t = 0; t < T; ++t) {
        if (!histories[t]) throw std::invalid_argument("native PLE slot batch: null history");
        int group = 0;
        while (group < groups && hs.p[group] != histories[t]) ++group;
        if (group == groups) hs.p[groups++] = histories[t];
        hs.group[t] = group;
    }
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(T) * H;
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(key, w.norm_key, key, N, NG_RMS_EPS);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(hidden, w.norm_query, query_norm, N, NG_RMS_EPS);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
    broadcast_batch_kernel<<<blocks, 256, 0, st>>>(value, gate, gated, T);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(gated, w.norm_conv, query_norm, N, NG_RMS_EPS);
    const unsigned slot_blocks = unsigned((size_t(groups) * D + 255) / 256);
    postops_slots_kernel<<<slot_blocks, 256, 0, st>>>(hs, query_norm, w.conv1d_f16, hidden, gated, T, groups, snap);
    launch_check();
}
} // namespace strata::kernels
