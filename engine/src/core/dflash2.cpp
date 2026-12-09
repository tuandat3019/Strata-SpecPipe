// src/core/dflash2.cpp - see include/strata/core/dflash2.hpp.
#include "strata/core/dflash2.hpp"
#include "strata/core/dflash2_attention_mode.hpp"
#include "strata/core/geometry.hpp"

#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/wddm_flush.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/tree_verify_kernels.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/window_limits.hpp"

#if !defined(STRATA_DF2_NO_BIND)
#if defined(STRATA_OWN_CPU_QUANT)
#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/fp16.hpp"
#define STRATA_DF2_HEAD_Q4_CAPABLE 1
#elif defined(STRATA_NATIVE_EXPERTS)
#include "ggml.h"
#define STRATA_DF2_HEAD_Q4_CAPABLE 1
#endif
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <numeric>
#include <stdexcept>

namespace strata::kernels {
void df2_rms_quant_log(const float* h, const float* gamma, float* xn, int rows, int N, float eps,
                       void* xq, float* xd, int8_t* log_q, float* log_d, void* stream);
void df2_rms_quant_log_ex(const float* h, const float* gamma, float* xn, int rows, int N, float eps,
                          void* xq, float* xd, bool xd_pair, int8_t* log_q, float* log_d, void* stream);
void df2_rms_quant_ex(const float* h, const float* gamma, float* xn, int rows, int N, float eps,
                      void* xq, float* xd, bool xd_pair, void* stream);
void df2_quant_rows_ex(const float* x, int K, int ncols, void* xq, float* xd, bool xd_pair, void* stream);
void df2_conv_quant_ex(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group,
                       void* xq, float* xd, bool xd_pair, void* stream);
void df2_swiglu_quant_ex(const float* gate, const float* up, int rows, int I, void* xq, float* xd, bool xd_pair, void* stream);
void df2_conv_rms_quant_ex(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma,
                           float* xn, int rows, int H, int group, float eps, void* xq, float* xd, bool xd_pair, void* stream);
void df2_conv_rms_quant_head_q81_ex(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma,
                                    float* xn, int rows, int H, int group, float eps, void* xq, float* xd, bool xd_pair,
                                    void* head_q81, int head_ndraft, void* stream);
void df2_conv_rms_quant_baseline_ex(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma,
                                    float* xn, int rows, int H, int group, float eps, void* xq, float* xd, bool xd_pair, void* stream);
void df2_attention_ex(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk,
                      const int32_t* anchor_pos, int ring_slots, int window, int q_heads, int kv_heads, float* part,
                      void* xq, float* xd, bool xd_pair, void* stream, const int64_t* tag, const int32_t* epoch, bool causal);
void df2_attention_f16kv_ex(const float* q, const void* kring_h, const void* vring_h, const float* kblk, const float* vblk,
                            const int32_t* anchor_pos, int ring_slots, int window, int q_heads, int kv_heads, float* part,
                            void* xq, float* xd, bool xd_pair, void* stream, const int64_t* tag, const int32_t* epoch, bool causal);
void df2_attention_f16kv_v2_ref_ex(const float* q, const void* kring_h, const void* vring_h, const float* kblk, const float* vblk,
                                    const int32_t* anchor_pos, int ring_slots, int window, int q_heads, int kv_heads, float* part,
                                    void* xq, float* xd, bool xd_pair, void* stream, const int64_t* tag, const int32_t* epoch, bool causal);
void df2_gemm_ex(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols,
                 bool xd_pair, float* splitk_part, void* stream, bool prefer_tc = false);
void df2_gemm_repack_v1_ref_ex(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream);
void df2_gemm_conv_quant_ex(const void* w_q4, const float* x, const void* in_xq, const float* in_xd, float* dyn, int dyn_stride,
                             const float* base, void* out_xq, float* out_xd, int ncols, int H, int group, bool xd_pair, void* stream);
void df2_gemm_swiglu_quant_ex(const void* w_gate_q4, const void* w_up_q4, const void* in_xq, const float* in_xd,
                               void* out_xq, float* out_xd, int I, int ncols, bool xd_pair, void* stream);
void df2_gemm_conv_quant_v2_ex(const void* w_conv_q4, const float* x, const void* in_xq, const float* in_xd, float* dyn, int dyn_stride,
                                const float* base, void* out_xq, float* out_xd, int ncols, int H, int group, bool xd_pair, void* stream);
void df2_gemm_swiglu_quant_v2_ex(const void* w_gate_q4, const void* w_up_q4, const void* in_xq, const float* in_xd,
                                  void* out_xq, float* out_xd, int I, int ncols, bool q4_repack, bool xd_pair, void* stream);
void df2_gemm_swiglu_quant_v5_ex(const void* w_gate_q4, const void* w_up_q4, const void* in_xq, const float* in_xd,
                                  void* out_xq, float* out_xd, int I, int ncols, bool q4_repack, bool xd_pair, void* stream);
void df2_gemm_conv_rms_quant_v4(const void* w_repack, const void* in_xq, const float* in_xd, int n_in, int ncols,
                                const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn,
                                float eps, void* out_xq, float* out_xd, bool xd_pair, float* part_ss, void* stream);
void df2_down_splitk3_conv_rms_quant_v4(const void* w_down_repack, const void* in_xq, const float* in_xd, int ncols,
                                        const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn,
                                        float eps, void* out_xq, float* out_xd, bool xd_pair, float* splitk_part, float* part_ss, void* stream);
void df2_head_repack_q4k_v3(const void* w_q4k, void* head_qdm, int n_in, int n_out, void* stream);
bool df2_head_repack_v3_fused_topk(const void* head_qdm, const void* x_q8_1, const int32_t* idx_map,
                                   int n_in, int n_out, int ncols, uint32_t* scratch, float* val, int32_t* tok, void* stream,
                                   float* full_lse = nullptr);
bool df2_head_repack_fused_topk_ex(const void* head_q, const void* head_dm, const void* x_q8_1, const int32_t* idx_map,
                                   int n_in, int n_out, int ncols, uint32_t* scratch, float* val, int32_t* tok, void* stream,
                                   float* full_lse = nullptr);
bool df2_head_fused_topk_ex(int ggml_type, const void* weights, const void* x_q8_1, const int32_t* idx_map, int n_in, int n_out,
                            int ncols, uint32_t* scratch, float* val, int32_t* tok, void* stream, float* full_lse = nullptr);
void df2_topk_ex(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream,
                 bool scratch_zeroed, float* full_lse = nullptr);
void df2_select_ex(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                   const int32_t* anchor_tok, int32_t* out_tok, float* out_prob,
                   int32_t* m_sent, float* m_rw_hsel, float* m_rw_topval, int32_t* m_rw_toptok,
                   void* stream, bool cb_q4, int32_t* out_alt_tok = nullptr, float* out_alt_prob = nullptr,
                   const float* full_lse = nullptr);
void df2_write_sentinel(int32_t* m_sent, int32_t val, void* stream);
}  // namespace strata::kernels

namespace strata::core {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

bool mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

constexpr int GGML_Q4_0 = 2;
constexpr int GGML_Q8_0 = 8;
constexpr int GGML_Q4_K = 12;
constexpr int GGML_Q5_K = 13;
constexpr int GGML_Q6_K = 14;

#if defined(STRATA_DF2_HEAD_Q4_CAPABLE)
bool df2_head_to_float(int type, const void* src, float* dst, int64_t n) {
#if defined(STRATA_OWN_CPU_QUANT)
    return strata::quant::dequant_row((strata::quant::Type) type, src, dst, n);
#else
    const auto* t = ggml_get_type_traits((ggml_type) type);
    if (t == nullptr || t->to_float == nullptr) return false;
    t->to_float(src, dst, n);
    return true;
#endif
}

void df2_head_quant_q4_0(const float* x, void* dst, int64_t n) {
#if defined(STRATA_OWN_CPU_QUANT)
    strata::quant::quantize_q4_0_ref(x, dst, n);
#else
    ggml_quantize_chunk(GGML_TYPE_Q4_0, x, dst, 0, 1, n, nullptr);
#endif
}

#if defined(STRATA_OWN_CPU_QUANT)
inline int df2_nearest_int(float v) {
    const float val = v + 12582912.f;
    int i;
    std::memcpy(&i, &val, sizeof i);
    return (i & 0x007fffff) - 0x00400000;
}

inline void df2_get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t) ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t) ((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

float df2_make_qkx2_quants(int n, int nmax, const float* x, const float* weights, uint8_t* L,
                           float* the_min, uint8_t* Laux, float rmin, float rdelta, int nstep) {
    float min = x[0];
    float max = x[0];
    float sum_w = weights[0];
    float sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        const float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (min > 0.f) min = 0.f;
    if (max == min) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -min;
        return 0.f;
    }
    float iscale = nmax / (max - min);
    float scale = 1.f / iscale;
    float best_error = 0.f;
    for (int i = 0; i < n; ++i) {
        const int l = std::max(0, std::min(nmax, df2_nearest_int(iscale * (x[i] - min))));
        L[i] = (uint8_t) l;
        const float diff = scale * L[i] + min - x[i];
        best_error += weights[i] * diff * diff;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * is + nmax) / (max - min);
        float sum_l = 0.f, sum_l2 = 0.f, sum_xl = 0.f;
        for (int i = 0; i < n; ++i) {
            const int l = std::max(0, std::min(nmax, df2_nearest_int(iscale * (x[i] - min))));
            Laux[i] = (uint8_t) l;
            const float w = weights[i];
            sum_l += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x[i];
        }
        const float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0.f) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0.f) {
                this_min = 0.f;
                this_scale = sum_xl / sum_l2;
            }
            float cur_error = 0.f;
            for (int i = 0; i < n; ++i) {
                const float diff = this_scale * Laux[i] + this_min - x[i];
                cur_error += weights[i] * diff * diff;
            }
            if (cur_error < best_error) {
                for (int i = 0; i < n; ++i) L[i] = Laux[i];
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    return scale;
}

struct Df2BlockQ4K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(Df2BlockQ4K) == 144, "Df2BlockQ4K must match block_q4_K");

void df2_q4_K_ref(const float* x, void* dst, int64_t k) {
    auto* y = static_cast<Df2BlockQ4K*>(dst);
    const int64_t nb = k / 256;
    uint8_t L[256];
    uint8_t Laux[32];
    float weights[32];
    float mins[8];
    float scales[8];
    for (int64_t i = 0; i < nb; ++i) {
        std::memset(&y[i], 0, sizeof(Df2BlockQ4K));
        float max_scale = 0.f;
        float max_min = 0.f;
        for (int j = 0; j < 8; ++j) {
            float sum_x2 = 0.f;
            for (int l = 0; l < 32; ++l) sum_x2 += x[32 * j + l] * x[32 * j + l];
            const float av_x = std::sqrt(sum_x2 / 32.f);
            for (int l = 0; l < 32; ++l) weights[l] = av_x + std::fabs(x[32 * j + l]);
            scales[j] = df2_make_qkx2_quants(32, 15, x + 32 * j, weights, L + 32 * j, &mins[j], Laux, -1.f, 0.1f, 20);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        const float inv_scale = max_scale > 0.f ? 63.f / max_scale : 0.f;
        const float inv_min = max_min > 0.f ? 63.f / max_min : 0.f;
        for (int j = 0; j < 8; ++j) {
            const uint8_t ls = (uint8_t) std::max(0, std::min(63, df2_nearest_int(inv_scale * scales[j])));
            const uint8_t lm = (uint8_t) std::max(0, std::min(63, df2_nearest_int(inv_min * mins[j])));
            if (j < 4) {
                y[i].scales[j] = ls;
                y[i].scales[j + 4] = lm;
            } else {
                y[i].scales[j + 4] = (uint8_t) ((ls & 0xF) | ((lm & 0xF) << 4));
                y[i].scales[j - 4] |= (uint8_t) ((ls >> 4) << 6);
                y[i].scales[j - 0] |= (uint8_t) ((lm >> 4) << 6);
            }
        }
        y[i].d = strata::quant::fp32_to_fp16(max_scale / 63.f);
        y[i].dmin = strata::quant::fp32_to_fp16(max_min / 63.f);
        uint8_t sc = 0, m = 0;
        for (int j = 0; j < 8; ++j) {
            df2_get_scale_min_k4(j, y[i].scales, &sc, &m);
            const float d = strata::quant::fp16_to_fp32(y[i].d) * sc;
            if (!d) continue;
            const float dm = strata::quant::fp16_to_fp32(y[i].dmin) * m;
            for (int ii = 0; ii < 32; ++ii) {
                const int l = std::max(0, std::min(15, df2_nearest_int((x[32 * j + ii] + dm) / d)));
                L[32 * j + ii] = (uint8_t) l;
            }
        }
        uint8_t* q = y[i].qs;
        for (int j = 0; j < 256; j += 64) {
            for (int l = 0; l < 32; ++l) q[l] = (uint8_t) (L[j + l] | (L[j + l + 32] << 4));
            q += 32;
        }
        x += 256;
    }
}
#endif

void df2_head_quant_q4_K(const float* x, void* dst, int64_t n) {
#if defined(STRATA_OWN_CPU_QUANT)
    df2_q4_K_ref(x, dst, n);
#else
    ggml_quantize_chunk(GGML_TYPE_Q4_K, x, dst, 0, 1, n, nullptr);
#endif
}
#endif

// Copies `bytes` between GPUs, trying native P2P when supported unless STRATA_DF2_NO_P2P=1,
// and otherwise falling back to a chunked pinned-host (or pageable) bounce buffer.
bool df2_copy_peer_or_bounce(int dst_dev, void* dst, int src_dev, const void* src, size_t bytes, std::string& err) {
    if (bytes == 0) return true;
    if (src_dev < 0) {
        const OnDevice on_dst(dst_dev);
        if (cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = std::string("dflash2: host upload failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        return true;
    }
    if (src_dev == dst_dev) {
        const OnDevice on_dst(dst_dev);
        if (cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
            err = std::string("dflash2: device copy failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        return true;
    }
    static const bool no_p2p = [] {
        const char* e = std::getenv("STRATA_DF2_NO_P2P");
        return e != nullptr && e[0] == '1';
    }();
    if (!no_p2p) {
        int can_peer = 0;
        if (cudaDeviceCanAccessPeer(&can_peer, dst_dev, src_dev) == cudaSuccess && can_peer) {
            if (cudaMemcpyPeer(dst, dst_dev, src, src_dev, bytes) == cudaSuccess) return true;
        }
        (void) cudaGetLastError();
    }
    const size_t chunk = std::min<size_t>(bytes, 16u << 20);
    uint8_t* h_pinned = nullptr;
    std::vector<uint8_t> h_pageable;
    uint8_t* bounce = nullptr;
    if (cudaHostAlloc((void**) &h_pinned, chunk, cudaHostAllocPortable) == cudaSuccess) {
        bounce = h_pinned;
    } else {
        (void) cudaGetLastError();
        h_pinned = nullptr;
        h_pageable.resize(chunk);
        bounce = h_pageable.data();
    }
    struct PinnedGuard { uint8_t* p; ~PinnedGuard() { if (p) cudaFreeHost(p); } } guard{h_pinned};

    const uint8_t* s_ptr = static_cast<const uint8_t*>(src);
    uint8_t* d_ptr = static_cast<uint8_t*>(dst);
    for (size_t off = 0; off < bytes; off += chunk) {
        const size_t n = std::min(chunk, bytes - off);
        {
            const OnDevice on_src(src_dev);
            if (cudaMemcpy(bounce, s_ptr + off, n, cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = std::string("dflash2: cross-GPU host bounce D2H failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        {
            const OnDevice on_dst(dst_dev);
            if (cudaMemcpy(d_ptr + off, bounce, n, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = std::string("dflash2: cross-GPU host bounce H2D failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
    }
    return true;
}

bool df2_attn_v2_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_ATTN_V2");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_attn_v4_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_ATTN_V4");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_fuse_ops_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_FUSE_OPS");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_head_fused_topk_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_HEAD_FUSED_TOPK");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_q4_repack_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_Q4_REPACK");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_q4_repack_v2_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_Q4_REPACK_V2");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_head_repack_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_HEAD_REPACK");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_head_repack_v2_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_HEAD_REPACK_V2");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_fuse_ops_v2_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_FUSE_OPS_V2");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_fuse_ops_v3_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_FUSE_OPS_V3");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_q4_repack_v3_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_Q4_REPACK_V3");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_head_repack_v3_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_HEAD_REPACK_V3");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_fuse_ops_v4_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_FUSE_OPS_V4");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_attn_v4_f16kv_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_ATTN_V4_F16KV");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_attn_v5_f16kv_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_ATTN_V5_F16KV");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_conv_1launch_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_CONV_1LAUNCH");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_tail_fuse_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_TAIL_FUSE");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_q4_repack_v4_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_Q4_REPACK_V4");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_swiglu_fuse_v5_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_SWIGLU_FUSE_V5");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_ctx_fuse_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_CTX_FUSE");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_ctx_graph_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_CTX_GRAPH");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

bool df2_head_fused_active(int head_type, int n_dim, int ndraft, const void* head_w, const uint8_t* xq) {
    return head_w != nullptr && xq != nullptr &&
           kernels::df2_head_fused_topk_supported(head_type, n_dim, ndraft) &&
           ((reinterpret_cast<std::uintptr_t>(head_w) & 3u) == 0u) &&
           ((reinterpret_cast<std::uintptr_t>(xq) & 3u) == 0u);
}

float df2_fp16_to_fp32_cpu(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03ffu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

float df2_bf16_to_fp32_cpu(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

float df2_q4_0_row_at_cpu(const uint8_t* row, int i) {
    const uint8_t* blk = row + static_cast<size_t>(i >> 5) * 18;
    const uint16_t hbits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
    const float d = df2_fp16_to_fp32_cpu(hbits);
    const int j = i & 31, byte = blk[2 + (j & 15)];
    return static_cast<float>((j < 16 ? (byte & 15) : (byte >> 4)) - 8) * d;
}

}  // namespace

Dflash2Drafter::~Dflash2Drafter() {
    if (device_ < 0) return;
    prof_report();
    prof_free();
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    if (cs_rw_) cudaStreamSynchronize(cs_rw_);
    for (int s = 0; s < 2; ++s) {
        for (cudaGraphExec_t& e : exec_slot_[s])
            if (e) cudaGraphExecDestroy(e);
    }
    for (cudaGraphExec_t& e : ctx_exec_)
        if (e) cudaGraphExecDestroy(e);
    for (cudaGraphExec_t& e : exec_)
        if (e) cudaGraphExecDestroy(e);
    for (cudaGraphExec_t& e : exec_tree_)
        if (e) cudaGraphExecDestroy(e);
    auto fr = [](void* p) { if (p) cudaFree(p); };
    if (h_logq_) cudaFreeHost(h_logq_);
    if (h_logd_) cudaFreeHost(h_logd_);
    fr(rb_q_); fr(rb_d_); fr(rb_pos_);
    if (!blob_shared_) {
        fr(blob_);
        fr(ctx_kv_all_);
        for (int l = 0; l < kMaxLayers; ++l) { fr(akp_conv_[l]); fr(mkp_conv_[l]); }
    }
    fr(landing_); if (tap_bounce_) cudaFreeHost(tap_bounce_); fr(const_cast<float**>(d_tap_ptrs_));
    if (dpend_) cudaFreeHost(dpend_); fr(tag_); fr(d_meta_); fr(xq_); fr(xil_); fr(xqp_); fr(xdp_); fr(xqp2_); fr(xdp2_); fr(xqc_); fr(xdc_); fr(rt_ctx_); fr(rope_inv_);
    fr(part_ss_); fr(splitk_part_); fr(logd_dev_);
    for (int l = 0; l < kMaxLayers; ++l) { fr(kring_[l]); fr(vring_[l]); }
    fr(fcy_); fr(hctx_); fr(kc_); fr(vc_); fr(ctx_kv_out_); fr(h_); fr(xn_); fr(xc_); fr(dyn_); fr(q_); fr(qn_); fr(k_); fr(v_); fr(kblk_); fr(ao_); fr(o_);
    fr(gate_); fr(up_); fr(mlp_); fr(part_); fr(fn_); fr(logits_);
    for (int s = 0; s < 2; ++s) { fr(topval_buf_[s]); fr(hsel_buf_[s]); fr(toptok_buf_[s]); }
    fr(topscratch_);
    fr(full_lse_);
    if (!head_repack_shared_ && !blob_shared_) { fr(head_q_); fr(head_dm_); fr(head_qdm_); }
    if (!dhead_shared_ && !blob_shared_) { fr(dvocab_); fr(dhead_); }
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_out_) cudaFreeHost(h_out_);
    if (h_rw_out_) cudaFreeHost(h_rw_out_);
    for (int s = 0; s < 2; ++s) {
        if (h_rw_buf_[s]) cudaFreeHost(h_rw_buf_[s]);
    }
    if (h_sent_) cudaFreeHost(h_sent_);
    if (cs_) cudaStreamDestroy(cs_);
    if (cs2_) cudaStreamDestroy(cs2_);
    if (cs_rw_) cudaStreamDestroy(cs_rw_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    for (cudaEvent_t e : ev_ctx_) if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : ev_hs_) if (e) cudaEventDestroy(e);
    if (ev_a_) cudaEventDestroy(ev_a_);
    if (ev_b_) cudaEventDestroy(ev_b_);
    free_ctx_batch();
}

struct Dflash2Drafter::CtxBatch {
    static constexpr int kB = 64;
    int32_t* pos = nullptr;
    float* rt = nullptr;
    uint8_t* xqc = nullptr;
    float* xdc = nullptr;
    float* logd = nullptr;
    float* fcy = nullptr;
    float* kc = nullptr;
    float* vc = nullptr;
    float* ctx_kv_out = nullptr;
    int8_t* h_logq[2] = {};
    float* h_logd[2] = {};
    cudaEvent_t ev[2] = {};
};

void Dflash2Drafter::free_ctx_batch() {
    if (!ctx_batch_) return;
    auto* cb = ctx_batch_;
    ctx_batch_ = nullptr;
    auto fr = [](void* p) { if (p) cudaFree(p); };
    fr(cb->pos); fr(cb->rt); fr(cb->xqc); fr(cb->xdc); fr(cb->logd); fr(cb->fcy); fr(cb->kc); fr(cb->vc); fr(cb->ctx_kv_out);
    for (int i = 0; i < 2; ++i) {
        if (cb->h_logq[i]) cudaFreeHost(cb->h_logq[i]);
        if (cb->h_logd[i]) cudaFreeHost(cb->h_logd[i]);
        if (cb->ev[i]) cudaEventDestroy(cb->ev[i]);
    }
    delete cb;
}

bool Dflash2Drafter::ensure_ctx_batch(std::string& err) {
    if (ctx_batch_) return true;
    auto* cb = new CtxBatch();
    constexpr int B = CtxBatch::kB;
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        return cudaMalloc((void**) p, n * sizeof(T)) == cudaSuccess;
    };
    const size_t tap_n = taps_.size() * (size_t) N_;
    const size_t xdc_mul = (q4_repack_v3_fc_ || q4_repack_v3_kv_) ? 2 : 1;
    bool ok = dev(&cb->pos, B) && dev(&cb->rt, (size_t) B * 128) &&
              dev(&cb->xqc, (size_t) B * tap_n + 4096) && dev(&cb->xdc, ((size_t) B * (tap_n / 32) + 64) * xdc_mul) &&
              dev(&cb->fcy, (size_t) B * N_) && dev(&cb->kc, (size_t) B * NKV_ * HD_) &&
              dev(&cb->vc, (size_t) B * NKV_ * HD_);
    if (ok && q4_repack_v3_kv_ && log_on_) {
        ok = dev(&cb->logd, (size_t) B * (size_t) (N_ / 32));
    }
    if (ok && ctx_kv_all_ != nullptr) {
        ok = dev(&cb->ctx_kv_out, (size_t) B * 2 * (size_t) L_ * (size_t) NKV_ * (size_t) HD_);
    }
    for (int i = 0; ok && i < 2; ++i) {
        ok = cudaEventCreateWithFlags(&cb->ev[i], cudaEventDisableTiming) == cudaSuccess;
        if (ok && log_on_) {
            ok = cudaHostAlloc((void**) &cb->h_logq[i], (size_t) B * N_, cudaHostAllocDefault) == cudaSuccess &&
                 cudaHostAlloc((void**) &cb->h_logd[i], (size_t) B * (N_ / 32) * sizeof(float), cudaHostAllocDefault) == cudaSuccess;
        }
    }
    if (!ok) {
        (void) cudaGetLastError();
        ctx_batch_ = cb;
        free_ctx_batch();
        (void) err;
        return false;
    }
    ctx_batch_ = cb;
    return true;
}

// STRATA_DF2_PROFILE=1 (measurement only): the round runs without its graph and an event follows every stage; the per-stage averages print at exit
struct Dflash2Drafter::Prof {
    std::vector<cudaEvent_t> ev;
    std::vector<std::string> name;
    std::vector<std::pair<std::string, double>> total;
    int64_t rounds = 0;
};

void Dflash2Drafter::prof_free() {
    delete prof_;
    prof_ = nullptr;
}

// STRATA_DF2_SKIP=attn,head,ctx,mlp,qkvo (measurement only): leaves those parts out of the round, so the graph's GPU time without them can be read
static bool skip_part(const char* what) {
    static const std::string list = [] { const char* e = std::getenv("STRATA_DF2_SKIP"); return std::string(e ? e : ""); }();
    return !list.empty() && list.find(what) != std::string::npos;
}

void Dflash2Drafter::stamp(const char* name) {
    if (!prof_) return;
    cudaEvent_t e;
    cudaEventCreate(&e);
    cudaEventRecord(e, cs_);
    prof_->ev.push_back(e);
    prof_->name.push_back(name);
}

void Dflash2Drafter::prof_collect() {
    if (!prof_ || prof_->ev.size() < 2) return;
    cudaStreamSynchronize(cs_);
    for (size_t i = 1; i < prof_->ev.size(); ++i) {
        float ms = 0;
        cudaEventElapsedTime(&ms, prof_->ev[i - 1], prof_->ev[i]);
        auto it = std::find_if(prof_->total.begin(), prof_->total.end(), [&](const auto& t) { return t.first == prof_->name[i]; });
        if (it == prof_->total.end()) prof_->total.emplace_back(prof_->name[i], ms); else it->second += ms;
    }
    for (cudaEvent_t e : prof_->ev) cudaEventDestroy(e);
    prof_->ev.clear();
    prof_->name.clear();
    ++prof_->rounds;
}

void Dflash2Drafter::prof_report() const {
    if (!prof_ || prof_->rounds == 0) return;
    double sum = 0;
    for (const auto& t : prof_->total) sum += t.second;
    std::fprintf(stderr, "strata dflash2 profile (%lld rounds, ms per round, total %.3f):", (long long) prof_->rounds, sum / (double) prof_->rounds);
    for (const auto& t : prof_->total) std::fprintf(stderr, " %s %.3f", t.first.c_str(), t.second / (double) prof_->rounds);
    std::fputc(10, stderr);
}

const Dflash2Drafter::Tensor& Dflash2Drafter::find(const std::string& name) const {
    for (const Tensor& t : tensors_)
        if (t.name == name) return t;
    throw std::runtime_error("dflash2: tensor " + name + " is missing from the pack");
}

bool Dflash2Drafter::load(const std::string& path, int device, std::string& err) {
    device_ = device;
    const OnDevice on_device(device_);
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { err = "dflash2: cannot open " + path; return false; }
    struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};
    uint32_t hdr[3];
    if (std::fread(hdr, 4, 3, f) != 3 || std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) { err = "dflash2: " + path + " is not a DF2P v1 pack"; return false; }
    std::string index(hdr[2], ' ');
    if (std::fread(index.data(), 1, hdr[2], f) != hdr[2]) { err = "dflash2: the pack's index is cut short"; return false; }
    const long data_off = 12 + (long) hdr[2];
    int block = kRows, conv_kernel = 2, top_k = kernels::kDf2TopK;
    uint64_t total = 0;
    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = index.substr(i, j - i);
        i = j + 1;
        char a[256], b[64], c[256];
        long long v1, v2, v3, v4;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
            const std::string key = b;
            if (key == "hidden") N_ = std::atoi(c);
            else if (key == "layers") L_ = std::atoi(c);
            else if (key == "heads") NH_ = std::atoi(c);
            else if (key == "kv_heads") NKV_ = std::atoi(c);
            else if (key == "head_dim") HD_ = std::atoi(c);
            else if (key == "inter") I_ = std::atoi(c);
            else if (key == "window") window_ = std::atoi(c);
            else if (key == "rope_theta") theta_ = (float) std::atof(c);
            else if (key == "eps") eps_ = (float) std::atof(c);
            else if (key == "conv_kernel") conv_kernel = std::atoi(c);
            else if (key == "block") block = std::atoi(c);
            else if (key == "top_k") top_k = std::atoi(c);
            else if (key == "conv_group") group_ = std::atoi(c);
            else if (key == "rank") rank_ = std::atoi(c);
            else if (key == "mask_token") mask_token_ = std::atoi(c);
            else if (key == "vocab") vocab_ = std::atoll(c);
            else if (key == "taps") {
                taps_.clear();
                for (const char* q = c; *q;) { taps_.push_back(std::atoi(q)); while (*q && *q != ',') ++q; if (*q == ',') ++q; }
            }
        } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
            if (v1 < 1 || v1 > INT_MAX || v2 < 1 || v2 > INT_MAX || v3 < 0 || v3 % 16 || v4 <= 0) {
                err = std::string("dflash2: invalid tensor dimensions or offset for ") + a;
                return false;
            }
            Tensor t;
            t.name = a; t.dtype = b; t.rows = v1; t.cols = v2; t.off = (uint64_t) v3; t.bytes = (uint64_t) v4;
            tensors_.push_back(t);
            total = std::max(total, t.off + t.bytes);
        }
    }
    auto sorted_taps = taps_;
    std::sort(sorted_taps.begin(), sorted_taps.end());
    if ((!sorted_taps.empty() && sorted_taps.front() < 0) ||
        std::adjacent_find(sorted_taps.begin(), sorted_taps.end()) != sorted_taps.end()) {
        err = "dflash2: target tap layers must be distinct and nonnegative";
        return false;
    }
    // The finish convolution holds three 1024-element tiles. The hidden, MLP and attention
    // widths are GEMM reduction dimensions (multiples of 512); projected outputs need 16 rows.
    if (tensors_.empty() || taps_.empty() || L_ < 1 || L_ > kMaxLayers ||
        HD_ != kernels::kDf2Hd || NH_ < 4 || NH_ % 4 ||
        NKV_ < 1 || (NH_ / 4) % NKV_ || (int64_t) NH_ + NKV_ > 65535 || N_ < 512 || N_ > 3072 || N_ % 512 ||
        I_ <= 0 || I_ > INT_MAX / 2 || I_ % 512 || group_ <= 0 || N_ % group_ || conv_stride() % 16 ||
        window_ < 1 || window_ > kRing - 16 || conv_kernel != 2 || block != kRows ||
        top_k != kernels::kDf2TopK || rank_ != 256 || vocab_ <= 0 || vocab_ > INT_MAX ||
        mask_token_ < 0 || mask_token_ >= vocab_) {
        err = "dflash2: unsupported DF2P geometry (check attention heads, 512-wide GEMM tiles, convolution, block, window and selector)";
        return false;
    }
    // Check the index before tiling or capturing: the GEMMs take their dimensions from
    // the weight tensors while their destination buffers are sized from the pack geometry.
    try {
        auto matrix = [&](const std::string& name, int rows, int cols) {
            const Tensor& t = find(name);
            if ((t.dtype != "q8_0" && t.dtype != "q4_0") || t.rows != rows || t.cols != cols)
                throw std::runtime_error("dflash2: unexpected matrix shape or type for " + name);
        };
        auto vector = [&](const std::string& name, int elements) {
            const Tensor& t = find(name);
            if (t.dtype != "f32" || t.rows * t.cols != elements)
                throw std::runtime_error("dflash2: unexpected float tensor shape or type for " + name);
        };
        for (const Tensor& t : tensors_) {
            const bool quant = t.dtype == "q4_0" || t.dtype == "q8_0";
            const uint64_t ne = (uint64_t) t.rows * t.cols;
            const bool book = t.name.find("_codebook") != std::string::npos;
            if ((quant && !book && (t.cols % 512 || t.rows % 16)) ||
                (quant && t.cols % 32) ||
                t.bytes != (quant ? ne / 32 * (t.dtype == "q4_0" ? 18 : 34) : ne * (t.dtype == "bf16" ? 2 : 4)))
                throw std::runtime_error("dflash2: invalid storage size or tile shape for " + t.name);
        }
        matrix("fc.weight", N_, (int) taps_.size() * N_);
        vector("hidden_norm.weight", N_);
        vector("norm.weight", N_);
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            for (const char* conv : {"attention_conv.", "mlp_conv."}) {
                matrix(p + conv + "kernel_projection.weight", conv_stride(), N_);
                vector(p + conv + "base_kernel", 4 * N_);
            }
            vector(p + "input_layernorm.weight", N_);
            vector(p + "post_attention_layernorm.weight", N_);
            vector(p + "self_attn.q_norm.weight", HD_);
            vector(p + "self_attn.k_norm.weight", HD_);
            matrix(p + "self_attn.q_proj.weight", NH_ * HD_, N_);
            matrix(p + "self_attn.k_proj.weight", NKV_ * HD_, N_);
            matrix(p + "self_attn.v_proj.weight", NKV_ * HD_, N_);
            matrix(p + "self_attn.o_proj.weight", N_, NH_ * HD_);
            matrix(p + "mlp.gate_proj.weight", I_, N_);
            matrix(p + "mlp.up_proj.weight", I_, N_);
            matrix(p + "mlp.down_proj.weight", N_, I_);
        }
        matrix("candidate_selector.hidden_projection.weight", rank_, N_);
        const auto& pred = find("candidate_selector.predecessor_codebook");
        const auto& succ = find("candidate_selector.successor_codebook");
        if ((pred.dtype != "bf16" && pred.dtype != "q4_0") || pred.dtype != succ.dtype ||
            pred.rows != vocab_ || succ.rows != vocab_ || pred.cols != rank_ || succ.cols != rank_)
            throw std::runtime_error("dflash2: selector codebooks disagree with the pack geometry");
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (cudaMalloc((void**) &blob_, total) != cudaSuccess) { err = "dflash2: the pack does not fit in VRAM (" + std::to_string(total >> 20) + " MiB)"; return false; }
    vram_ += total;
    uint64_t max_bytes = 0;
    for (const Tensor& t : tensors_) max_bytes = std::max(max_bytes, t.bytes);
    std::vector<uint8_t> stage(max_bytes);
    uint8_t* tmp = nullptr;
    if (cudaMalloc((void**) &tmp, max_bytes) != cudaSuccess) { err = "dflash2: upload scratch"; return false; }
    struct TmpFree { uint8_t* p; ~TmpFree() { cudaFree(p); } } tmp_free{tmp};
    for (Tensor& t : tensors_) {
#if defined(_WIN32)
        _fseeki64(f, data_off + (long long) t.off, SEEK_SET);
#else
        fseeko(f, data_off + (off_t) t.off, SEEK_SET);
#endif
        if (std::fread(stage.data(), 1, t.bytes, f) != t.bytes) { err = "dflash2: the pack is shorter than its index"; return false; }
        if (cpu_rewalk_) {
            if (t.name == "candidate_selector.predecessor_codebook") {
                pred_cb_q4_ = (t.dtype == "q4_0");
                pred_cb_host_ = std::make_shared<std::vector<uint8_t>>(stage.begin(), stage.begin() + t.bytes);
            } else if (t.name == "candidate_selector.successor_codebook") {
                succ_cb_host_ = std::make_shared<std::vector<uint8_t>>(stage.begin(), stage.begin() + t.bytes);
            }
        }
        if (t.dtype == "q8_0") {   // GGUF blocks -> the tiled qs plane at the tensor's offset, then the d plane (same total bytes)
            if (cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: weight upload failed"; return false; }
            kernels::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols, (int) t.cols, t.rows * t.cols / 32, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: weight conversion failed"; return false; }
        } else if (t.dtype == "q4_0" && t.name.find("_codebook") != std::string::npos) {   // the selector's Q4_0 rows stay in block order (read row by row)
            if (cudaMemcpy(blob_ + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: weight upload failed"; return false; }
        } else if (t.dtype == "q4_0") {   // GGML Q4_0 blocks -> Q4_REPACK or tiled nibble/d planes (same total bytes)
            if (cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: weight upload failed"; return false; }
            if ((df2_q4_repack_env() || df2_q4_repack_v2_env() || df2_q4_repack_v3_env() || df2_q4_repack_v4_env()) &&
                (t.cols % 1024 == 0) && (t.rows % 4 == 0)) {
                kernels::df2_q4_repack(tmp, blob_ + t.off, (int) t.rows, (int) t.cols, nullptr);
                t.q4_repack = true;
            } else {
                kernels::df2_q4_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols / 2, (int) t.cols, t.rows * t.cols / 32, nullptr);
            }
            if ((df2_fuse_ops_v2_env() || df2_fuse_ops_v3_env() || df2_fuse_ops_v4_env()) && N_ == 2048 && group_ == 16 && t.cols == 2048 && t.rows == 512) {
                const size_t dot = t.name.find('.');
                if (t.name.compare(0, 7, "layers.") == 0 && dot != std::string::npos) {
                    const int l = std::atoi(t.name.c_str() + 7);
                    if (l >= 0 && l < L_) {
                        const bool is_akp = t.name.find(".attention_conv.kernel_projection.weight") != std::string::npos;
                        const bool is_mkp = t.name.find(".mlp_conv.kernel_projection.weight") != std::string::npos;
                        if (is_akp || is_mkp) {
                            uint8_t** dst_conv = is_akp ? &akp_conv_[l] : &mkp_conv_[l];
                            if (cudaMalloc((void**) dst_conv, t.bytes) != cudaSuccess) { err = "dflash2: conv repack alloc failed"; return false; }
                            vram_ += t.bytes;
                            kernels::df2_q4_conv_repack(tmp, *dst_conv, nullptr);
                        }
                    }
                }
            }
            if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: weight conversion failed"; return false; }
            q4_ = true;
        } else if (cudaMemcpy(blob_ + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: weight upload failed";
            return false;
        }
    }
    if (df2_q4_repack_v3_env() && !df2_q4_repack_v4_env() && q4_) {
        auto is_repack = [&](const std::string& nm) {
            const Tensor& wt = find(nm);
            return wt.dtype == "q4_0" && wt.q4_repack;
        };
        q4_repack_v3_fc_ = is_repack("fc.weight");
        q4_repack_v3_kv_ = L_ > 0;
        q4_repack_v3_blk_ = L_ > 0 && is_repack("candidate_selector.hidden_projection.weight");
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            if (!is_repack(p + "self_attn.k_proj.weight") || !is_repack(p + "self_attn.v_proj.weight")) {
                q4_repack_v3_kv_ = false;
                q4_repack_v3_blk_ = false;
            }
            if (!is_repack(p + "self_attn.q_proj.weight") || !is_repack(p + "self_attn.o_proj.weight") ||
                !is_repack(p + "attention_conv.kernel_projection.weight") || !is_repack(p + "mlp_conv.kernel_projection.weight") ||
                !is_repack(p + "mlp.gate_proj.weight") || !is_repack(p + "mlp.up_proj.weight") ||
                !is_repack(p + "mlp.down_proj.weight")) {
                q4_repack_v3_blk_ = false;
            }
        }
    }
    if (df2_ctx_fuse_env()) {
        const Tensor& kp0 = find("layers.0.self_attn.k_proj.weight");
        bool can_fuse = (kp0.cols == N_ && kp0.rows == (int64_t) NKV_ * HD_);
        uint64_t kv_bytes = 0;
        for (int l = 0; l < L_ && can_fuse; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const Tensor& tk = find(p + "self_attn.k_proj.weight");
            const Tensor& tv = find(p + "self_attn.v_proj.weight");
            if (tk.dtype != kp0.dtype || tv.dtype != kp0.dtype ||
                tk.q4_repack != kp0.q4_repack || tv.q4_repack != kp0.q4_repack ||
                tk.rows != kp0.rows || tv.rows != kp0.rows || tk.cols != kp0.cols || tv.cols != kp0.cols) {
                can_fuse = false;
            }
            kv_bytes += tk.bytes + tv.bytes;
        }
        if (can_fuse && kv_bytes > 0) {
            if (cudaMalloc((void**) &ctx_kv_all_, kv_bytes) != cudaSuccess) { err = "dflash2: ctx_kv_all alloc failed"; return false; }
            vram_ += kv_bytes;
            ctx_kv_q4_ = (kp0.dtype == "q4_0");
            ctx_kv_repack_ = kp0.q4_repack;
            if (ctx_kv_repack_) {
                uint64_t off = 0;
                for (int l = 0; l < L_; ++l) {
                    const std::string p = "layers." + std::to_string(l) + ".";
                    const Tensor& tk = find(p + "self_attn.k_proj.weight");
                    const Tensor& tv = find(p + "self_attn.v_proj.weight");
                    if (cudaMemcpy(ctx_kv_all_ + off, blob_ + tk.off, tk.bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) { err = "dflash2: ctx_kv_all copy"; return false; }
                    off += tk.bytes;
                    if (cudaMemcpy(ctx_kv_all_ + off, blob_ + tv.off, tv.bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) { err = "dflash2: ctx_kv_all copy"; return false; }
                    off += tv.bytes;
                }
            } else {
                const uint64_t q_bytes = (uint64_t) kp0.rows * (uint64_t) kp0.cols / (ctx_kv_q4_ ? 2 : 1);
                const uint64_t d_bytes = kp0.bytes - q_bytes;
                uint64_t q_off = 0;
                uint64_t d_off = (uint64_t) (2 * L_) * q_bytes;
                for (int l = 0; l < L_; ++l) {
                    const std::string p = "layers." + std::to_string(l) + ".";
                    const Tensor& tk = find(p + "self_attn.k_proj.weight");
                    const Tensor& tv = find(p + "self_attn.v_proj.weight");
                    if (cudaMemcpy(ctx_kv_all_ + q_off, blob_ + tk.off, q_bytes, cudaMemcpyDeviceToDevice) != cudaSuccess ||
                        cudaMemcpy(ctx_kv_all_ + d_off, blob_ + tk.off + q_bytes, d_bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
                        err = "dflash2: ctx_kv_all copy"; return false;
                    }
                    q_off += q_bytes; d_off += d_bytes;
                    if (cudaMemcpy(ctx_kv_all_ + q_off, blob_ + tv.off, q_bytes, cudaMemcpyDeviceToDevice) != cudaSuccess ||
                        cudaMemcpy(ctx_kv_all_ + d_off, blob_ + tv.off + q_bytes, d_bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
                        err = "dflash2: ctx_kv_all copy"; return false;
                    }
                    q_off += q_bytes; d_off += d_bytes;
                }
            }
        }
    }
    if (!make_streams(err)) return false;
    if (!alloc(err)) return false;
    return run_v411_selftests(err);
}

bool Dflash2Drafter::make_streams(std::string& err) {
    // the draft round runs while the verifier's async commit still has work on the card: a high-priority stream keeps it from queueing behind that
    // (CUDA by default; on HIP only with STRATA_DF2_PRIO=1, where the engine's other streams keep the default priority)
    int prio_lo = 0, prio_hi = 0;
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    static const bool hi_prio = [] { const char* e = std::getenv("STRATA_DF2_PRIO"); return e && e[0] == '1'; }();
    if (hi_prio) hipDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    if (hipStreamCreateWithPriority(&cs_, hipStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess ||
        hipStreamCreateWithPriority(&cs2_, hipStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess) {
#else
    static const bool hi_prio = [] { const char* e = std::getenv("STRATA_DF2_PRIO"); return !(e && e[0] == '0'); }();
    cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    if (cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess ||
        cudaStreamCreateWithPriority(&cs2_, cudaStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess) {
#endif
        err = "dflash2: stream";
        return false;
    }
    if (hsel_dbuf_ && early_l36_env() && !cpu_rewalk_ && cudaStreamCreateWithFlags(&cs_rw_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "dflash2: rewalk stream";
        return false;
    }
    for (auto& e : ev_hs_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) { err = "dflash2: head events"; return false; }
    if (cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess || cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "dflash2: events";
        return false;
    }
    for (int l = 0; l < L_; ++l)
        if (cudaEventCreateWithFlags(&ev_ctx_[l], cudaEventDisableTiming) != cudaSuccess) { err = "dflash2: events"; return false; }
    if (const char* e = std::getenv("STRATA_DF2_PROFILE"); e && e[0] == '1') prof_ = new Prof();
    if (const char* e = std::getenv("STRATA_DF2_TIMING"); e && e[0] == '1') {
        timing_ = true;
        cudaEventCreate(&ev_a_);
        cudaEventCreate(&ev_b_);
    }
    return true;
}

bool Dflash2Drafter::alloc(std::string& err) {
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        if (cudaMalloc((void**) p, n * sizeof(T)) != cudaSuccess) return false;
        vram_ += n * sizeof(T);
        return true;
    };
    half_kv_ = df2_attn_v5_f16kv_env() || df2_attn_v4_f16kv_env() || (df2_attn_v2_env() && !df2_attn_v4_env());
    const size_t part_chunks = (half_kv_ && (df2_attn_v5_f16kv_env() || !df2_attn_v4_f16kv_env())) ? (size_t) kernels::kDf2PartChunks : (size_t) kernels::kDf2MaxChunks;
    const size_t top_blocks = (df2_head_fused_topk_env() || df2_head_repack_env() || df2_head_repack_v2_env() || df2_head_repack_v3_env()) ? std::max<size_t>(kernels::kDf2TopBlocks, 240) : (size_t) kernels::kDf2TopBlocks;
    const size_t topscratch_words = (size_t) kDrafts * top_blocks * (kernels::kDf2TopK * 2u + (full_lse_on_ ? 2u : 0u));
    const size_t B = kRows;
    const size_t context_width = taps_.size() * (size_t) N_;
    const size_t block_width = std::max({(size_t) N_, (size_t) NH_ * (size_t) HD_, (size_t) I_});
    const size_t landing_rows = (size_t) std::max({kRows, 16, kernels::kWindowMaxT, strata::kernels::kVerifyLongT});
    const size_t xdp_floats = (B * block_width / 32 + 64) * (q4_repack_v3_blk_ ? 2u : 1u);
    const size_t xdc_floats = (B * context_width / 32 + 64) * ((q4_repack_v3_fc_ || q4_repack_v3_kv_) ? 2u : 1u);
    const size_t xdp2_floats = (B * (size_t) N_ / 32 + 64) * (q4_repack_v3_blk_ ? 2u : 1u);
    const bool want_fuse_v4 = df2_fuse_ops_v4_env();
    bool ok = dev(&d_meta_, 32) && dev(&xq_, kernels::native_q8_1_bytes(N_, kRows) + 4096) && dev(&xil_, kernels::native_q8_1_il_bytes(N_, kRows) + 4096) &&
              dev(&xqp_, B * block_width + 4096) && dev(&xdp_, xdp_floats) &&
              dev(&xqc_, B * context_width + 4096) && dev(&xdc_, xdc_floats) && dev(&rt_ctx_, 2 * B * 128) && dev(&rope_inv_, 64) &&
              dev(&fcy_, B * N_) && dev(&hctx_, B * N_) && dev(&kc_, B * NKV_ * HD_) && dev(&vc_, B * NKV_ * HD_) && dev(&h_, B * N_) && dev(&xn_, B * N_) &&
              dev(&xc_, B * N_) && dev(&dyn_, B * conv_stride()) && dev(&q_, B * NH_ * HD_) && dev(&qn_, B * NH_ * HD_) && dev(&k_, B * NKV_ * HD_) && dev(&v_, B * NKV_ * HD_) &&
              dev(&kblk_, B * NKV_ * HD_) && dev(&ao_, B * NH_ * HD_) && dev(&o_, B * N_) && dev(&gate_, B * I_) && dev(&up_, B * I_) && dev(&mlp_, B * N_) &&
              dev(&part_, part_chunks * (NH_ / 4) * 32 * 130) && dev(&fn_, B * N_) &&
              dev(&topval_buf_[0], kDrafts * 16) && dev(&toptok_buf_[0], kDrafts * 16) && dev(&hsel_buf_[0], kDrafts * rank_) &&
              dev(&topscratch_, topscratch_words);
    if (ok && full_lse_on_) {
        ok = dev(&full_lse_, kMaxCols);
    }
    if (ok && hsel_dbuf_) {
        ok = dev(&topval_buf_[1], kDrafts * 16) && dev(&toptok_buf_[1], kDrafts * 16) && dev(&hsel_buf_[1], kDrafts * rank_);
    }
    topval_ = topval_buf_[0];
    toptok_ = toptok_buf_[0];
    hsel_ = hsel_buf_[0];
    if (ok && (df2_fuse_ops_env() || df2_fuse_ops_v2_env() || df2_fuse_ops_v3_env() || want_fuse_v4 || df2_swiglu_fuse_v5_env())) {
        ok = dev(&xqp2_, B * (size_t) N_ + 4096) && dev(&xdp2_, xdp2_floats);
    }
    if (ok && want_fuse_v4) {
        ok = dev(&part_ss_, B * 256);
    }
    if (ok && q4_repack_v3_blk_ && N_ == 2048) {
        ok = dev(&splitk_part_, 3 * B * (size_t) N_);
    }
    if (ok && q4_repack_v3_kv_) {
        ok = dev(&logd_dev_, B * (size_t) (N_ / 32));
    }
    if (ok && ctx_kv_all_ != nullptr) {
        ok = dev(&ctx_kv_out_, B * 2 * (size_t) L_ * (size_t) NKV_ * (size_t) HD_);
    }
    ok = ok && dev(&landing_, landing_rows * taps_.size() * (size_t) N_);
    ring_bf16_ = !half_kv_ && kernels::df2_bf16_ring_supported();
    const size_t ring_bytes = (size_t) kRing * (size_t) NKV_ * (size_t) HD_ * ((half_kv_ || ring_bf16_) ? sizeof(uint16_t) : sizeof(float));
    for (int l = 0; ok && l < L_; ++l) {
        ok = cudaMalloc(&kring_[l], ring_bytes) == cudaSuccess && cudaMalloc(&vring_[l], ring_bytes) == cudaSuccess;
        if (ok) vram_ += 2 * (uint64_t) ring_bytes;
    }
    if (!ok) { err = "dflash2: the drafter's buffers do not fit in VRAM"; return false; }
    void* hd = nullptr;
    void* dd = nullptr;
    if (!mapped(32 * 4, (void**) &hd, &dd)) { err = "dflash2: mapped staging"; return false; }
    h_meta_ = (int32_t*) hd;
    m_meta_ = (int32_t*) dd;
    if (!mapped(128 * 4, &hd, &dd)) { err = "dflash2: mapped output"; return false; }
    h_out_ = (int32_t*) hd;
    hp_out_ = (float*) hd + 16;
    h_alt_tok_ = (int32_t*) hd + 32;
    h_alt_prob_ = (float*) hd + 64;
    out_tok_ = (int32_t*) dd;            // the select kernel writes the 7 picks here (host-visible) ...
    out_prob_ = (float*) dd + 16;        // ... and their probabilities at +16 ints
    out_alt_tok_ = (int32_t*) dd + 32;   // ... and 7x3 alt runner-ups at +32 ints ...
    out_alt_prob_ = (float*) dd + 64;    // ... and their probabilities at +64 ints
    if (hsel_dbuf_ && !cpu_rewalk_) {
        if (!mapped(64 * 4, &hd, &dd)) { err = "dflash2: mapped rewalk output"; return false; }
        h_rw_out_ = (int32_t*) hd;
        hp_rw_out_ = (float*) hd + 16;
        rw_out_tok_ = (int32_t*) dd;
        rw_out_prob_ = (float*) dd + 16;
    }
    if (cpu_rewalk_) {
        const size_t hsel_bytes = (((size_t) kDrafts * (size_t) rank_ * sizeof(float)) + 63u) & ~size_t(63);
        const size_t top_bytes = (((size_t) kDrafts * kernels::kDf2TopK * sizeof(float)) + 63u) & ~size_t(63);
        const size_t rw_bytes = hsel_bytes + 2 * top_bytes;
        const int nslots = hsel_dbuf_ ? 2 : 1;
        for (int s = 0; s < nslots; ++s) {
            if (!mapped(rw_bytes, &hd, &dd)) { err = "dflash2: mapped cpu rewalk staging"; return false; }
            h_rw_buf_[s] = static_cast<uint8_t*>(hd);
            h_rw_hsel_[s] = reinterpret_cast<float*>(h_rw_buf_[s]);
            h_rw_topval_[s] = reinterpret_cast<float*>(h_rw_buf_[s] + hsel_bytes);
            h_rw_toptok_[s] = reinterpret_cast<int32_t*>(h_rw_buf_[s] + hsel_bytes + top_bytes);
            auto* dm = static_cast<uint8_t*>(dd);
            m_rw_hsel_[s] = reinterpret_cast<float*>(dm);
            m_rw_topval_[s] = reinterpret_cast<float*>(dm + hsel_bytes);
            m_rw_toptok_[s] = reinterpret_cast<int32_t*>(dm + hsel_bytes + top_bytes);
        }
    }
    if (!mapped(64, &hd, &dd)) { err = "dflash2: mapped sentinel"; return false; }
    h_sent_ = (int32_t*) hd;
    m_sent_ = (int32_t*) dd;
    rt_blk_ = rt_ctx_ + B * 128;
    // HIP 5.7 WDDM: enqueue clears onto non-blocking stream cs_ and synchronize explicitly before returning.
    cudaMemsetAsync(rt_ctx_, 0, 2 * B * 128 * 4, cs_);
    kernels::df2_rope_inv(theta_, rope_inv_, cs_);
    if (cudaMalloc((void**) &tag_, (size_t) kRing * 8) != cudaSuccess) { err = "dflash2: ring tags"; return false; }
    vram_ += (uint64_t) kRing * 8;
    cudaMemsetAsync(tag_, 0xff, (size_t) kRing * 8, cs_);   // -1: no slot holds a context row yet
    for (int64_t& t : slot_pos_) t = -1;
    init_ring_log();
    cudaMemsetAsync(xqp_, 0, B * block_width + 4096, cs_);
    cudaMemsetAsync(xdp_, 0, xdp_floats * 4, cs_);
    if (xqp2_) cudaMemsetAsync(xqp2_, 0, B * (size_t) N_ + 4096, cs_);
    if (xdp2_) cudaMemsetAsync(xdp2_, 0, xdp2_floats * 4, cs_);
    cudaMemsetAsync(xqc_, 0, B * context_width + 4096, cs_);
    cudaMemsetAsync(xdc_, 0, xdc_floats * 4, cs_);
    cudaMemsetAsync(topscratch_, 0, topscratch_words * sizeof(uint32_t), cs_);
    if (full_lse_) cudaMemsetAsync(full_lse_, 0, (size_t) kMaxCols * sizeof(float), cs_);
    for (int l = 0; l < L_; ++l) {
        cudaMemsetAsync(kring_[l], 0, ring_bytes, cs_);
        cudaMemsetAsync(vring_[l], 0, ring_bytes, cs_);
    }
    return cudaStreamSynchronize(cs_) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
}

bool Dflash2Drafter::bind_raw(EmbedFn embed, const void* head_w, int head_type, int64_t head_rows, const std::vector<int32_t>& vocab, std::string& err) {
    const OnDevice on_device(device_);
    embed_ = std::move(embed);
    head_w_ = head_w;
    head_type_ = head_type;
    n_dvocab_ = head_rows;
    if (!vocab.empty()) {
        n_dvocab_ = (int64_t) vocab.size();
        if (dhead_shared_) {   // the MTP drafter's copy of the same vocabulary (checked in bind)
            dvocab_ = const_cast<int32_t*>(shared_.vocab_dev);
        } else {
            if (cudaMalloc((void**) &dvocab_, vocab.size() * 4) != cudaSuccess) { err = "dflash2: draft vocabulary"; return false; }
            vram_ += vocab.size() * 4;
            cudaMemcpy(dvocab_, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice);
        }
    }
    if ((n_dvocab_ + kernels::kDf2TopBlocks - 1) / kernels::kDf2TopBlocks > 4096) { err = "dflash2: the head has too many rows for the top-k"; return false; }
    if (!head_off_ && !head_q4_ && head_w_ != nullptr && head_type_ == GGML_Q4_K &&
        df2_head_repack_v3_env() &&
        kernels::df2_head_repack_supported(head_type_, N_)) {
        const size_t qdm_bytes = (size_t) n_dvocab_ * 1280;
        if (cudaMalloc((void**) &head_qdm_, qdm_bytes) == cudaSuccess) {
            try {
                kernels::df2_head_repack_q4k_v3(head_w_, head_qdm_, N_, (int) n_dvocab_, cs_);
            } catch (const std::exception& e) {
                cudaFree(head_qdm_); head_qdm_ = nullptr;
                err = e.what();
                return false;
            }
            if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                cudaFree(head_qdm_); head_qdm_ = nullptr;
                err = std::string("dflash2: head repack v3 failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            vram_ += (uint64_t) qdm_bytes;
            head_repack_shared_ = false;
            if (dhead_ != nullptr && !dhead_shared_ && head_w_ == dhead_) {
                const uint64_t old_bytes = (uint64_t) n_dvocab_ * kernels::native_mmvq_weight_bytes(head_type_, N_, 1);
                cudaFree(dhead_);
                dhead_ = nullptr;
                head_w_ = nullptr;
                if (vram_ >= old_bytes) vram_ -= old_bytes;
            }
        } else {
            if (head_qdm_) { cudaFree(head_qdm_); head_qdm_ = nullptr; }
            (void) cudaGetLastError();
        }
    } else if (!head_off_ && !head_q4_ && head_w_ != nullptr && head_type_ == GGML_Q4_K &&
        (df2_head_repack_env() || df2_head_repack_v2_env()) &&
        kernels::df2_head_repack_supported(head_type_, N_)) {
        const size_t q_bytes = (size_t) n_dvocab_ * 1024;
        const size_t dm_bytes = (size_t) n_dvocab_ * 256;
        if (cudaMalloc((void**) &head_q_, q_bytes) == cudaSuccess &&
            cudaMalloc((void**) &head_dm_, dm_bytes) == cudaSuccess) {
            try {
                kernels::df2_head_repack_q4k(head_w_, head_q_, head_dm_, N_, (int) n_dvocab_, cs_);
            } catch (const std::exception& e) {
                cudaFree(head_q_); head_q_ = nullptr;
                cudaFree(head_dm_); head_dm_ = nullptr;
                err = e.what();
                return false;
            }
            if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                cudaFree(head_q_); head_q_ = nullptr;
                cudaFree(head_dm_); head_dm_ = nullptr;
                err = std::string("dflash2: head repack failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            vram_ += (uint64_t) (q_bytes + dm_bytes);
            head_repack_shared_ = false;
            if (dhead_ != nullptr && !dhead_shared_ && head_w_ == dhead_) {
                const uint64_t old_bytes = (uint64_t) n_dvocab_ * kernels::native_mmvq_weight_bytes(head_type_, N_, 1);
                cudaFree(dhead_);
                dhead_ = nullptr;
                head_w_ = nullptr;
                if (vram_ >= old_bytes) vram_ -= old_bytes;
            }
        } else {
            if (head_q_) { cudaFree(head_q_); head_q_ = nullptr; }
            if (head_dm_) { cudaFree(head_dm_); head_dm_ = nullptr; }
            (void) cudaGetLastError();
        }
    }
    if (!head_off_ && !head_repack_active() && !df2_head_fused_active(head_type_, N_, ndraft_, head_w_, xq_)) {
        if (!logits_ && cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) n_dvocab_ * 4) != cudaSuccess) { err = "dflash2: the draft logits do not fit"; return false; }
        vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;
    }
    bound_ = true;
    return true;
}

#ifndef STRATA_DF2_NO_BIND   // the split engine (src/split) binds through bind_raw only: bind() copies head rows between cards with host bounce fallback
bool Dflash2Drafter::bind(const WeightTable& wt, const NativeHead* head, const std::string& vocab_file, std::string& err, int head_device) {
    const OnDevice on_device(device_);
    if (!head_off_ && (head == nullptr || !head->loaded())) { err = "dflash2: the drafter needs the native head (--native)"; return false; }
    const WeightRef* we = wt.find("token_embd.weight");
    if (we == nullptr && native_embed() == nullptr) { err = "dflash2: token_embd.weight is missing"; return false; }   // (a later stage of a layer split may not carry it: the native table serves)
    EmbedFn embed = [we](const int32_t* tok, int n, float* out, cudaStream_t cs) {
        if (const NativeEmbed* ne = native_embed()) {
            ne->gather_dev(tok, n, out, cs);
        } else if (we != nullptr) {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            kernels::embedding_gather_dev(codes, scales, offsets, tok, n, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                          (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), out, cs);
        }
    };
    if (head_off_) {
        const int htype = head != nullptr && head->loaded() ? head->type() : GGML_Q8_0;
        return bind_raw(embed, nullptr, htype, vocab_, {}, err);
    }
    std::vector<int32_t> vocab;
    // STRATA_DF2_HEAD=native: the drafter runs its head on the target's own resident head (every vocabulary row, no pruned copy, no vocabulary file read)
    const bool head_native = Dflash2Drafter::head_native() && (head_device < 0 || head_device == device_);
    if (!vocab_file.empty() && !head_native) {
        if (std::FILE* vf = std::fopen(vocab_file.c_str(), "rb")) {
            std::fseek(vf, 0, SEEK_END);
            const long size = std::ftell(vf);
            std::fseek(vf, 0, SEEK_SET);
            if (size >= 4 && size % 4 == 0) {
                vocab.resize((size_t) size / 4);
                if (std::fread(vocab.data(), 4, vocab.size(), vf) != vocab.size()) vocab.clear();
            }
            std::fclose(vf);
        }
    }
    const void* hw = head->weights();
    const int64_t row_bytes = (int64_t) head->row_bytes();
    int64_t head_rows = row_bytes > 0 ? (int64_t) (head->weight_bytes() / (uint64_t) row_bytes) : 0;
    if (head_rows != vocab_ || kernels::native_mmvq_weight_bytes(head->type(), N_, 1) != head->row_bytes()) {
        err = "dflash2: the target head and drafter have different hidden or vocabulary sizes";
        return false;
    }
    if (std::any_of(vocab.begin(), vocab.end(), [&](int32_t id) { return id < 0 || id >= head_rows; })) {
        err = "dflash2: token outside the target vocabulary in the draft subset";
        return false;
    }
    const int src_dev = (head_device >= 0) ? head_device : head->device();
    const char* head_q4k_str = std::getenv("STRATA_DF2_HEAD_Q4K");
    const bool head_q4k_env = head_q4k_str != nullptr && head_q4k_str[0] == '1';
    const bool want_q4 = head_q4() && head->type() != GGML_Q4_0;
    const bool want_q4k = !head_q4() && head_q4k_env && (head->type() == GGML_Q5_K || head->type() == GGML_Q6_K) && (N_ % 256 == 0);
    const bool want_requant = want_q4 || want_q4k;
#if !defined(STRATA_DF2_HEAD_Q4_CAPABLE)
    if (want_requant) {
        err = want_q4k ? "dflash2: STRATA_DF2_HEAD_Q4K=1 requires host quantizer support (STRATA_OWN_CPU_QUANT or STRATA_NATIVE_EXPERTS)"
                       : "dflash2: --df2-head-q4 requires host quantizer support (STRATA_OWN_CPU_QUANT or STRATA_NATIVE_EXPERTS)";
        return false;
    }
#endif
    int bind_type = head->type();
    size_t bind_row_bytes = (size_t) row_bytes;
    bool q4_applied = false;
    if (want_q4) {
        bind_type = GGML_Q4_0;
        bind_row_bytes = kernels::native_mmvq_weight_bytes(GGML_Q4_0, N_, 1);
    } else if (want_q4k) {
        bind_type = GGML_Q4_K;
        bind_row_bytes = kernels::native_mmvq_weight_bytes(GGML_Q4_K, N_, 1);
    }

    auto quant_chunk_upload = [&](const uint8_t* h_src, int64_t count, int64_t dst_row0) -> bool {
#if defined(STRATA_DF2_HEAD_Q4_CAPABLE)
        constexpr int64_t kUploadChunk = 8192;
        std::vector<float> frow((size_t) N_);
        std::vector<uint8_t> q4_buf((size_t) std::min(count, kUploadChunk) * bind_row_bytes);
        const OnDevice on_dst(device_);
        for (int64_t c0 = 0; c0 < count; c0 += kUploadChunk) {
            const int64_t m = std::min(kUploadChunk, count - c0);
            for (int64_t r = 0; r < m; ++r) {
                if (!df2_head_to_float(head->type(), h_src + (size_t) (c0 + r) * (size_t) row_bytes, frow.data(), N_)) {
                    err = want_q4k ? "dflash2: STRATA_DF2_HEAD_Q4K=1 cannot dequantize target head format"
                                   : "dflash2: --df2-head-q4 cannot dequantize target head format";
                    return false;
                }
                if (want_q4k) df2_head_quant_q4_K(frow.data(), q4_buf.data() + (size_t) r * bind_row_bytes, N_);
                else df2_head_quant_q4_0(frow.data(), q4_buf.data() + (size_t) r * bind_row_bytes, N_);
            }
            if (cudaMemcpy(dhead_ + (size_t) (dst_row0 + c0) * bind_row_bytes, q4_buf.data(), (size_t) m * bind_row_bytes,
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                err = std::string("dflash2: ") + (want_q4k ? "Q4_K" : "Q4_0") + " head upload failed: " +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        return true;
#else
        (void) h_src; (void) count; (void) dst_row0;
        return false;
#endif
    };

    if (!vocab.empty() && shared_.rows != nullptr && !std::getenv("STRATA_DF2_SHARE_HEAD_OFF") &&
        shared_.type == bind_type &&
        shared_.n == (int64_t) vocab.size() && shared_.vocab_host != nullptr && *shared_.vocab_host == vocab && shared_.vocab_dev != nullptr) {
        // DF-05: the MTP drafter gathered these very rows (same vocabulary ids in the same order, same layout and type): use them
        dhead_ = const_cast<uint8_t*>(shared_.rows);
        dhead_shared_ = true;
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
        bind_type = shared_.type;
        bind_row_bytes = kernels::native_mmvq_weight_bytes(bind_type, N_, 1);
    } else if (!vocab.empty()) {
        const size_t src_bytes = (size_t) ((int64_t) vocab.size() * row_bytes);
        const size_t dst_bytes = (size_t) ((int64_t) vocab.size() * (int64_t) bind_row_bytes);
        if (cudaMalloc((void**) &dhead_, dst_bytes) != cudaSuccess) {
            err = "dflash2: the draft vocabulary's head rows do not fit";
            return false;
        }
        if (head->is_split()) {
            if (!want_requant) {
                if (!head->gather_rows(vocab.data(), (int64_t) vocab.size(), device_, dhead_, err)) {
                    cudaFree(dhead_); dhead_ = nullptr; return false;
                }
            } else {
                uint8_t* tmp = nullptr;
                if (cudaMalloc((void**) &tmp, src_bytes) != cudaSuccess) {
                    cudaFree(dhead_); dhead_ = nullptr; err = "dflash2: Q4_0 head gather scratch"; return false;
                }
                struct TmpFree { uint8_t* p; ~TmpFree() { if (p) cudaFree(p); } } tmp_free{tmp};
                if (!head->gather_rows(vocab.data(), (int64_t) vocab.size(), device_, tmp, err)) {
                    cudaFree(dhead_); dhead_ = nullptr; return false;
                }
                std::vector<uint8_t> h_src(src_bytes);
                if (cudaMemcpy(h_src.data(), tmp, src_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    cudaFree(dhead_); dhead_ = nullptr; err = "dflash2: reading gathered split head"; return false;
                }
                if (!quant_chunk_upload(h_src.data(), (int64_t) vocab.size(), 0)) {
                    cudaFree(dhead_); dhead_ = nullptr; return false;
                }
                q4_applied = true;
            }
        } else if (src_dev >= 0 && src_dev != device_) {
            // Head sits on another GPU (e.g. Radeon Pro VII -> RX 6800 without P2P): gather on source GPU, then P2P or host bounce.
            uint8_t* tmp = nullptr;
            int32_t* dv = nullptr;
            {
                const OnDevice on_head(src_dev);
                if (cudaMalloc((void**) &dv, vocab.size() * 4) != cudaSuccess || cudaMalloc((void**) &tmp, src_bytes) != cudaSuccess) {
                    if (dv) cudaFree(dv);
                    cudaFree(dhead_); dhead_ = nullptr;
                    err = "dflash2: the draft vocabulary's head rows do not fit on the head's card";
                    return false;
                }
                cudaMemcpy(dv, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice);
                kernels::gather_rows((const uint8_t*) hw, row_bytes, dv, (int64_t) vocab.size(), tmp, nullptr);
                cudaDeviceSynchronize();
                cudaFree(dv);
            }
            if (!want_requant) {
                const bool copied = df2_copy_peer_or_bounce(device_, dhead_, src_dev, tmp, src_bytes, err);
                { const OnDevice on_head(src_dev); cudaFree(tmp); }
                if (!copied) { cudaFree(dhead_); dhead_ = nullptr; return false; }
            } else {
                std::vector<uint8_t> h_src(src_bytes);
                cudaError_t ce = cudaSuccess;
                {
                    const OnDevice on_head(src_dev);
                    ce = cudaMemcpy(h_src.data(), tmp, src_bytes, cudaMemcpyDeviceToHost);
                    cudaFree(tmp);
                }
                if (ce != cudaSuccess) {
                    cudaFree(dhead_); dhead_ = nullptr;
                    err = std::string("dflash2: cross-GPU head D2H failed: ") + cudaGetErrorString(ce);
                    return false;
                }
                if (!quant_chunk_upload(h_src.data(), (int64_t) vocab.size(), 0)) {
                    cudaFree(dhead_); dhead_ = nullptr; return false;
                }
                q4_applied = true;
            }
        } else {
            int32_t* dv = nullptr;
            if (cudaMalloc((void**) &dv, vocab.size() * 4) != cudaSuccess) {
                cudaFree(dhead_); dhead_ = nullptr; err = "dflash2: the draft vocabulary's head rows do not fit"; return false;
            }
            cudaMemcpy(dv, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice);
            if (!want_requant) {
                kernels::gather_rows((const uint8_t*) hw, row_bytes, dv, (int64_t) vocab.size(), dhead_, nullptr);
                cudaDeviceSynchronize();
                cudaFree(dv);
            } else {
                uint8_t* tmp = nullptr;
                if (cudaMalloc((void**) &tmp, src_bytes) != cudaSuccess) {
                    cudaFree(dv); cudaFree(dhead_); dhead_ = nullptr; err = "dflash2: Q4_0 head gather scratch"; return false;
                }
                kernels::gather_rows((const uint8_t*) hw, row_bytes, dv, (int64_t) vocab.size(), tmp, nullptr);
                cudaDeviceSynchronize();
                cudaFree(dv);
                std::vector<uint8_t> h_src(src_bytes);
                const cudaError_t ce = cudaMemcpy(h_src.data(), tmp, src_bytes, cudaMemcpyDeviceToHost);
                cudaFree(tmp);
                if (ce != cudaSuccess) {
                    cudaFree(dhead_); dhead_ = nullptr; err = "dflash2: reading gathered head"; return false;
                }
                if (!quant_chunk_upload(h_src.data(), (int64_t) vocab.size(), 0)) {
                    cudaFree(dhead_); dhead_ = nullptr; return false;
                }
                q4_applied = true;
            }
        }
        vram_ += (uint64_t) dst_bytes;
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    } else if (want_requant || head->is_split() || (src_dev >= 0 && src_dev != device_)) {
        // Full vocabulary head requiring Q4_0/Q4_K conversion, split reassembly, or cross-GPU transfer without P2P.
        const size_t dst_bytes = (size_t) (head_rows * (int64_t) bind_row_bytes);
        if (cudaMalloc((void**) &dhead_, dst_bytes) != cudaSuccess) {
            err = "dflash2: the full draft head does not fit";
            return false;
        }
        constexpr int64_t kChunk = 8192;
        if (head->is_split()) {
            uint8_t* tmp = nullptr;
            if (want_requant && cudaMalloc((void**) &tmp, (size_t) (kChunk * row_bytes)) != cudaSuccess) {
                cudaFree(dhead_); dhead_ = nullptr; err = "dflash2: Q4_0 full-head chunk scratch"; return false;
            }
            struct TmpFree { uint8_t* p; ~TmpFree() { if (p) cudaFree(p); } } tmp_free{tmp};
            std::vector<int32_t> chunk_ids((size_t) kChunk);
            std::vector<uint8_t> h_src(want_requant ? (size_t) (kChunk * row_bytes) : 0);
            for (int64_t r0 = 0; r0 < head_rows; r0 += kChunk) {
                const int64_t m = std::min(kChunk, head_rows - r0);
                std::iota(chunk_ids.begin(), chunk_ids.begin() + m, (int32_t) r0);
                if (!want_requant) {
                    if (!head->gather_rows(chunk_ids.data(), m, device_, dhead_ + (size_t) r0 * bind_row_bytes, err)) {
                        cudaFree(dhead_); dhead_ = nullptr; return false;
                    }
                } else {
                    if (!head->gather_rows(chunk_ids.data(), m, device_, tmp, err)) {
                        cudaFree(dhead_); dhead_ = nullptr; return false;
                    }
                    if (cudaMemcpy(h_src.data(), tmp, (size_t) (m * row_bytes), cudaMemcpyDeviceToHost) != cudaSuccess ||
                        !quant_chunk_upload(h_src.data(), m, r0)) {
                        cudaFree(dhead_); dhead_ = nullptr; return false;
                    }
                }
            }
            q4_applied = want_requant;
        } else if (!want_requant) {
            if (!df2_copy_peer_or_bounce(device_, dhead_, src_dev, hw, dst_bytes, err)) {
                cudaFree(dhead_); dhead_ = nullptr; return false;
            }
        } else {
            std::vector<uint8_t> h_src((size_t) (kChunk * row_bytes));
            for (int64_t r0 = 0; r0 < head_rows; r0 += kChunk) {
                const int64_t m = std::min(kChunk, head_rows - r0);
                const size_t bytes = (size_t) (m * row_bytes);
                cudaError_t ce = cudaSuccess;
                if (src_dev < 0) {
                    std::memcpy(h_src.data(), static_cast<const uint8_t*>(hw) + (size_t) r0 * (size_t) row_bytes, bytes);
                } else {
                    const OnDevice on_src(src_dev);
                    ce = cudaMemcpy(h_src.data(), static_cast<const uint8_t*>(hw) + (size_t) r0 * (size_t) row_bytes, bytes, cudaMemcpyDeviceToHost);
                }
                if (ce != cudaSuccess) {
                    cudaFree(dhead_); dhead_ = nullptr;
                    err = std::string("dflash2: full-head Q4 source read failed: ") + cudaGetErrorString(ce);
                    return false;
                }
                if (!quant_chunk_upload(h_src.data(), m, r0)) {
                    cudaFree(dhead_); dhead_ = nullptr; return false;
                }
            }
            q4_applied = true;
        }
        vram_ += (uint64_t) dst_bytes;
        hw = dhead_;
    }
    if (!bind_raw(embed, hw, bind_type, head_rows, vocab, err)) return false;
    const double head_mib = (head_q_ != nullptr || head_qdm_ != nullptr) ? (double) (n_dvocab_ * 1280LL) / 1048576.0
                                               : (double) (n_dvocab_ * (int64_t) bind_row_bytes) / 1048576.0;
    const char* head_note = head_qdm_ != nullptr
                                ? (dhead_shared_ ? ", MTP copy repacked Wave32 AoS-1280B Q4_K" : ", repacked Wave32 AoS-1280B Q4_K")
                                : (head_q_ != nullptr ? (dhead_shared_ ? ", MTP copy repacked Wave32 SoA Q4_K" : ", repacked Wave32 SoA Q4_K")
                                                      : (dhead_shared_ ? ", the MTP drafter's copy, no second one"
                                                                       : (q4_applied ? (want_q4k ? ", quantized Q4_K" : ", quantized Q4_0") : "")));
    std::fprintf(stderr, "strata dflash2: %lld-token draft head (%.1f MiB%s), drafter %.0f MiB of VRAM (%s weights)\n", (long long) n_dvocab_,
                 head_mib, head_note,
                 (double) vram_ / 1048576.0, q4_ ? "Q4_0" : "Q8_0");
    // the pack's selector codebooks as Q4_0 rows (tools/dflash2_pack.py --q4_0-selector; strata_control/drafting.py reads this text from the program to know it can use that pack)
    if (find("candidate_selector.predecessor_codebook").dtype == "q4_0")
        std::fprintf(stderr, "strata dflash2: selector codebooks: Q4_0 rows (about 174 MiB less than bf16)\n");
    return true;
}

#endif  // STRATA_DF2_NO_BIND
void Dflash2Drafter::gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols, cudaStream_t cs, const uint8_t* xq, const float* xd, bool xd_pair, bool prefer_tc) {
    kernels::Df2Mat mats[3];
    int n = 0, n_in = 0;
    auto o = outs.begin();
    for (const char* name : names) {
        const Tensor& t = find(name);
        mats[n] = kernels::Df2Mat{blob_ + t.off, *o++, (int) t.rows, t.dtype == "q4_0", t.q4_repack};
        if (n == 0) n_in = (int) t.cols;
        ++n;
    }
    kernels::df2_gemm_ex(mats, n, xq, xd, n_in, ncols, xd_pair, splitk_part_, cs, prefer_tc);
}

// The part of a context update after the activations are quantized: per layer the keys and values (projection, k-norm, rope, ring write).  Also what a ring
// rebuild runs over logged rows: `xq` / `xd` are then the log's codes and scales, `pos` the rows' positions (device), rt_ctx_ their rope table.
bool Dflash2Drafter::record_kv(int n, cudaStream_t cs, const uint8_t* xq, const float* xd, const int32_t* pos, std::string& err, bool xd_pair) {
    using namespace kernels;
    try {
        if (ctx_kv_all_ != nullptr && ctx_kv_out_ != nullptr) {
            const int kv_dim = NKV_ * HD_;
            const Df2Mat m{ctx_kv_all_, ctx_kv_out_, 2 * L_ * kv_dim, ctx_kv_q4_, ctx_kv_repack_};
            df2_gemm_ex(&m, 1, xq, xd, N_, n, xd_pair, nullptr, cs);
            stamp("gemm:ctx_kv_all");
            const float* gks[kMaxLayers]{};
            void* krings[kMaxLayers]{};
            void* vrings[kMaxLayers]{};
            for (int l = 0; l < L_; ++l) {
                gks[l] = f32("layers." + std::to_string(l) + ".self_attn.k_norm.weight");
                krings[l] = kring_[l];
                vrings[l] = vring_[l];
            }
            df2_kv_ring_all(ctx_kv_out_, gks, pos, rt_ctx_, krings, vrings, kRing, n, L_, NKV_, eps_, half_kv_, cs, tag_, d_meta_ + 18);
            stamp("df2_kv_ring_all");
            if (fork_) {
                for (int l = 0; l < L_; ++l) cudaEventRecord(ev_ctx_[l], cs);
            }
            return true;
        }
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            gemm({kp.c_str(), vp.c_str()}, {kc_, vc_}, n, cs, xq, xd, xd_pair, /*prefer_tc=*/true);
            stamp("gemm:kp");
            if (half_kv_) {
                df2_kv_ring_f16(kc_, vc_, f32(p + "self_attn.k_norm.weight"), pos, rt_ctx_, kring_[l], vring_[l], kRing, n, NKV_, eps_, cs, tag_, d_meta_ + 18);
            } else if (ring_bf16_) {
                df2_kv_ring_bf16(kc_, vc_, f32(p + "self_attn.k_norm.weight"), pos, rt_ctx_, static_cast<uint16_t*>(kring_[l]), static_cast<uint16_t*>(vring_[l]), kRing, n, NKV_, eps_, cs, tag_, d_meta_ + 18);
            } else {
                df2_kv_ring(kc_, vc_, f32(p + "self_attn.k_norm.weight"), pos, rt_ctx_, static_cast<float*>(kring_[l]), static_cast<float*>(vring_[l]), kRing, n, NKV_, eps_, cs, tag_, d_meta_ + 18);
            }
            stamp("df2_kv_ring");
            if (fork_) cudaEventRecord(ev_ctx_[l], cs);   // layer l's keys and values are in the ring
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::record_context(const float* taps, int n, cudaStream_t cs, std::string& err, bool rope) {
    using namespace kernels;
    if (skip_part("ctx")) return true;
    try {
        const int tap_n = (int) taps_.size() * N_;
        if (rope) df2_rope_table_inv(d_meta_ + 0, n, rope_inv_, rt_ctx_, cs);
        stamp("df2_rope_table");
        df2_quant_rows_ex(taps, tap_n, n, xqc_, xdc_, q4_repack_v3_fc_, cs);
        stamp("df2_quant_rows");
        gemm({"fc.weight"}, {fcy_}, n, cs, xqc_, xdc_, q4_repack_v3_fc_, /*prefer_tc=*/true);
        stamp("gemm:fc");
        const bool map_log = log_on_ && m_logq_ != nullptr && m_logd_ != nullptr;
        if (map_log) {
            df2_rms_quant_log_ex(fcy_, f32("hidden_norm.weight"), nullptr, n, N_, eps_, xqc_, xdc_, q4_repack_v3_kv_, m_logq_, m_logd_, cs);
        } else if (log_on_ && q4_repack_v3_kv_ && logd_dev_ != nullptr) {
            df2_rms_quant_log_ex(fcy_, f32("hidden_norm.weight"), nullptr, n, N_, eps_, xqc_, xdc_, true, nullptr, logd_dev_, cs);
        } else {
            df2_rms_quant_ex(fcy_, f32("hidden_norm.weight"), nullptr, n, N_, eps_, xqc_, xdc_, q4_repack_v3_kv_, cs);
        }
        stamp("df2_rms_quant");
        if (log_on_ && !map_log) {   // the ring log: these codes and scales are all the K/V of all layers are made from (see begin_request)
            cudaMemcpyAsync(h_logq_, xqc_, (size_t) n * N_, cudaMemcpyDeviceToHost, cs);
            const float* src_logd = (q4_repack_v3_kv_ && logd_dev_ != nullptr) ? logd_dev_ : xdc_;
            cudaMemcpyAsync(h_logd_, src_logd, (size_t) n * (N_ / 32) * 4, cudaMemcpyDeviceToHost, cs);
        }
        if (!record_kv(n, cs, xqc_, xdc_, d_meta_ + 0, err, q4_repack_v3_kv_)) return false;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::record_block(cudaStream_t cs, std::string& err, bool rope, int hsel_slot, bool allow_sentinel_fuse, bool* sent_folded) {
    using namespace kernels;
    if (sent_folded != nullptr) *sent_folded = false;
    try {
        static const bool causal = [] {
            const char* mode = std::getenv("STRATA_DF2_ATTN_MODE");
            return dflash2_causal_attention(mode ? mode : "", kGeometryName);
        }();
        const int B = kRows;
        const int slot = (hsel_slot >= 0) ? (hsel_slot & 1) : (hsel_dbuf_ ? write_hsel_slot_ : 0);
        const bool xdp = q4_repack_v3_blk_;
        const bool tail_fuse = df2_tail_fuse_env();
        const bool swiglu_v5_env = df2_swiglu_fuse_v5_env();
        const bool use_repack_head = head_repack_active();
        const bool use_fused_head = !use_repack_head && df2_head_fused_active(head_type_, N_, ndraft_, head_w_, xq_);
        const bool head_active = !head_off_ && (use_repack_head || head_w_ != nullptr) && (use_repack_head || use_fused_head || logits_ != nullptr);
        bool tail_q81_done = false;
        if (rope) df2_rope_table_inv(d_meta_ + 8, B, rope_inv_, rt_blk_, cs);
        stamp("df2_rope_table");
        embed_(d_meta_ + 24, B, h_, cs);
        stamp("embed_");
        df2_rms_quant_ex(h_, f32("layers.0.input_layernorm.weight"), xn_, B, N_, eps_, xqp_, xdp_, xdp, cs);
        stamp("df2_rms_quant");
        const bool fuse_v4 = df2_fuse_ops_v4_env() && q4_ && N_ == 2048 && group_ == 16 && B <= 8 && xqp2_ != nullptr && xdp2_ != nullptr && part_ss_ != nullptr;
        const bool fuse_v2 = (fuse_v4 || df2_fuse_ops_v2_env() || df2_fuse_ops_v3_env()) && q4_ && N_ == 2048 && group_ == 16 && B <= 8 && xqp2_ != nullptr && xdp2_ != nullptr;
        const bool fuse_v1 = !fuse_v2 && df2_fuse_ops_env() && q4_ && N_ == 2048 && group_ == 16 && B <= 8 && xqp2_ != nullptr && xdp2_ != nullptr;
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float* base_a = f32(p + "attention_conv.base_kernel");
            const float* base_m = f32(p + "mlp_conv.base_kernel");
            const std::string akp = p + "attention_conv.kernel_projection.weight", mkp = p + "mlp_conv.kernel_projection.weight";
            const std::string qp = p + "self_attn.q_proj.weight", kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            const std::string gp = p + "mlp.gate_proj.weight", up = p + "mlp.up_proj.weight";
            const std::string op = p + "self_attn.o_proj.weight";
            const std::string dp = p + "mlp.down_proj.weight";
            const Tensor& t_akp = find(akp.c_str());
            const Tensor& t_mkp = find(mkp.c_str());
            const Tensor& t_gp = find(gp.c_str());
            const Tensor& t_up = find(up.c_str());
            const Tensor& t_op = find(op.c_str());
            const Tensor& t_dp = find(dp.c_str());
            const bool fuse_akp_v2 = fuse_v2 && !skip_part("tiny") && !skip_part("small") && akp_conv_[l] != nullptr &&
                                     t_akp.dtype == "q4_0" && t_akp.cols == 2048 && t_akp.rows == conv_stride();
            const bool fuse_akp_v1 = fuse_v1 && !skip_part("tiny") && !skip_part("small") && !t_akp.q4_repack &&
                                     t_akp.dtype == "q4_0" && t_akp.cols == 2048 && t_akp.rows == conv_stride();
            const bool fuse_akp = fuse_akp_v2 || fuse_akp_v1;
            const bool fuse_mkp_v2 = fuse_v2 && !skip_part("tiny") && !skip_part("small") && mkp_conv_[l] != nullptr &&
                                     t_mkp.dtype == "q4_0" && t_mkp.cols == 2048 && t_mkp.rows == conv_stride();
            const bool fuse_mkp_v1 = fuse_v1 && !skip_part("tiny") && !skip_part("small") && !t_mkp.q4_repack &&
                                     t_mkp.dtype == "q4_0" && t_mkp.cols == 2048 && t_mkp.rows == conv_stride();
            const bool fuse_mkp = fuse_mkp_v2 || fuse_mkp_v1;
            if (fuse_akp_v2) {
                df2_gemm_conv_quant_v2_ex(akp_conv_[l], xn_, xqp_, xdp_, dyn_, conv_stride(), base_a, xqp2_, xdp2_, B, N_, group_, xdp, cs);
                stamp(fuse_v4 ? "gemm:akp+conv_quant_v4" : "gemm:akp+conv_quant_v2");
            } else if (fuse_akp_v1) {
                df2_gemm_conv_quant_ex(blob_ + t_akp.off, xn_, xqp_, xdp_, dyn_, conv_stride(), base_a, xqp2_, xdp2_, B, N_, group_, xdp, cs);
                stamp("gemm:akp+conv_quant");
            } else {
                if (!skip_part("tiny")) gemm({akp.c_str()}, {dyn_}, B, cs, xqp_, xdp_, xdp);
                stamp("gemm:akp");
                if (!skip_part("small")) df2_conv_quant_ex(xn_, dyn_, conv_stride(), base_a, B, N_, group_, xqp_, xdp_, xdp, cs);
                stamp("df2_conv_quant");
            }
            const uint8_t* qkv_xq = fuse_akp ? xqp2_ : xqp_;
            const float* qkv_xd = fuse_akp ? xdp2_ : xdp_;
            if (!skip_part("qkvo")) gemm({qp.c_str(), kp.c_str(), vp.c_str()}, {q_, k_, v_}, B, cs, qkv_xq, qkv_xd, xdp);
            stamp("gemm:qp");
            if (!skip_part("small")) df2_norm_rope_qk(q_, k_, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"), rt_blk_, qn_, kblk_, B, NH_, NKV_, eps_, cs);
            stamp("df2_norm_rope_qk");
            if (fork_) cudaStreamWaitEvent(cs, ev_ctx_[l], 0);   // the context update has written this layer's ring
            if (!skip_part("attn")) {
                if (half_kv_) {
                    df2_attention_f16kv_ex(qn_, kring_[l], vring_[l], kblk_, v_, d_meta_ + 17, kRing, window_, NH_, NKV_, part_, xqp_, xdp_, xdp, cs, tag_, d_meta_ + 18, causal);
                } else if (ring_bf16_) {
                    df2_attention_bf16(qn_, static_cast<const uint16_t*>(kring_[l]), static_cast<const uint16_t*>(vring_[l]), kblk_, v_, d_meta_ + 17, kRing, window_, NH_, NKV_, part_, xqp_, xdp_, cs, tag_, d_meta_ + 18, causal);
                } else {
                    df2_attention_ex(qn_, static_cast<const float*>(kring_[l]), static_cast<const float*>(vring_[l]), kblk_, v_, d_meta_ + 17, kRing, window_, NH_, NKV_, part_, xqp_, xdp_, xdp, cs, tag_, d_meta_ + 18, causal);
                }
            }
            stamp("df2_attention");
            const bool fuse_op_v4 = fuse_v4 && !skip_part("qkvo") && !skip_part("small") &&
                                    t_op.dtype == "q4_0" && t_op.q4_repack && t_op.cols == 2048 && t_op.rows == 2048;
            if (fuse_op_v4) {
                df2_gemm_conv_rms_quant_v4(blob_ + t_op.off, xqp_, xdp_, N_, B, dyn_ + conv_stride() / 2, conv_stride(),
                                           base_a + 2 * N_, h_, f32(p + "post_attention_layernorm.weight"), xn_, eps_,
                                           xqp_, xdp_, xdp, part_ss_, cs);
                stamp("gemm:o_proj+conv_rms_quant_v4");
            } else {
                if (!skip_part("qkvo")) gemm({op.c_str()}, {o_}, B, cs, xqp_, xdp_, xdp);
                stamp("gemm:o_proj");
                if (!skip_part("small")) df2_conv_rms_quant_ex(o_, dyn_ + conv_stride() / 2, conv_stride(), base_a + 2 * N_, h_,
                                                               f32(p + "post_attention_layernorm.weight"), xn_, B, N_, group_, eps_, xqp_, xdp_, xdp, cs);
                stamp("df2_conv_rms_quant");
            }
            const bool swiglu_v5_ok = swiglu_v5_env && !skip_part("mlp") && !skip_part("small") &&
                                    t_gp.dtype == "q4_0" && t_up.dtype == "q4_0" && t_gp.cols == 2048 && t_up.cols == 2048 &&
                                    t_gp.q4_repack == t_up.q4_repack && (I_ % 32 == 0) && xqp2_ != nullptr && xdp2_ != nullptr;
            if (fuse_mkp_v2) {
                df2_gemm_conv_quant_v2_ex(mkp_conv_[l], xn_, xqp_, xdp_, dyn_, conv_stride(), base_m, xqp2_, xdp2_, B, N_, group_, xdp, cs);
                stamp(fuse_v4 ? "gemm:mkp+conv_quant_v4" : "gemm:mkp+conv_quant_v2");
            } else if (fuse_mkp_v1) {
                df2_gemm_conv_quant_ex(blob_ + t_mkp.off, xn_, xqp_, xdp_, dyn_, conv_stride(), base_m, xqp2_, xdp2_, B, N_, group_, xdp, cs);
                stamp("gemm:mkp+conv_quant");
            } else {
                if (!skip_part("tiny")) gemm({mkp.c_str()}, {dyn_}, B, cs, xqp_, xdp_, xdp);
                stamp("gemm:mkp");
                if (!skip_part("small")) df2_conv_quant_ex(xn_, dyn_, conv_stride(), base_m, B, N_, group_,
                                                           swiglu_v5_ok ? xqp2_ : xqp_, swiglu_v5_ok ? xdp2_ : xdp_, xdp, cs);
                stamp("df2_conv_quant");
            }
            const uint8_t* mlp_xq = (fuse_mkp || swiglu_v5_ok) ? xqp2_ : xqp_;
            const float* mlp_xd = (fuse_mkp || swiglu_v5_ok) ? xdp2_ : xdp_;
            const bool fuse_mlp_v5 = swiglu_v5_ok && mlp_xq != xqp_;
            const bool fuse_mlp_v2 = !fuse_mlp_v5 && fuse_v2 && !skip_part("mlp") && !skip_part("small") && mlp_xq != xqp_ &&
                                     t_gp.dtype == "q4_0" && t_up.dtype == "q4_0" && t_gp.cols == 2048 && t_up.cols == 2048 &&
                                     t_gp.q4_repack == t_up.q4_repack && (I_ % 32 == 0);
            const bool fuse_mlp_v1 = !fuse_mlp_v5 && fuse_v1 && !skip_part("mlp") && !skip_part("small") && mlp_xq != xqp_ &&
                                     !t_gp.q4_repack && !t_up.q4_repack &&
                                     t_gp.dtype == "q4_0" && t_up.dtype == "q4_0" && t_gp.cols == 2048 && t_up.cols == 2048 && (I_ % 32 == 0);
            if (fuse_mlp_v5) {
                df2_gemm_swiglu_quant_v5_ex(blob_ + t_gp.off, blob_ + t_up.off, mlp_xq, mlp_xd, xqp_, xdp_, I_, B, t_gp.q4_repack, xdp, cs);
                stamp("gemm:gp+swiglu_quant_v5");
            } else if (fuse_mlp_v2) {
                df2_gemm_swiglu_quant_v2_ex(blob_ + t_gp.off, blob_ + t_up.off, mlp_xq, mlp_xd, xqp_, xdp_, I_, B, t_gp.q4_repack, xdp, cs);
                stamp(fuse_v4 ? "gemm:gp+swiglu_quant_v4" : "gemm:gp+swiglu_quant_v2");
            } else if (fuse_mlp_v1) {
                df2_gemm_swiglu_quant_ex(blob_ + t_gp.off, blob_ + t_up.off, mlp_xq, mlp_xd, xqp_, xdp_, I_, B, xdp, cs);
                stamp("gemm:gp+swiglu_quant");
            } else {
                if (!skip_part("mlp")) gemm({gp.c_str(), up.c_str()}, {gate_, up_}, B, cs, mlp_xq, mlp_xd, xdp);
                stamp("gemm:gp");
                if (!skip_part("small")) df2_swiglu_quant_ex(gate_, up_, B, I_, xqp_, xdp_, xdp, cs);
                stamp("df2_swiglu_quant");
            }
            // the next layer's input norm, or after the last layer the final norm (-> fn_, the rows the head and the selector read)
            const std::string next_gamma = l + 1 < L_ ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
            const bool fuse_dp_v4 = fuse_v4 && !skip_part("mlp") && !skip_part("small") &&
                                    t_dp.dtype == "q4_0" && t_dp.q4_repack && t_dp.cols == (int64_t) I_ && t_dp.rows == 2048 && (I_ % 1024 == 0);
            if (fuse_dp_v4 && xdp && I_ == 6144 && splitk_part_ != nullptr) {
                df2_down_splitk3_conv_rms_quant_v4(blob_ + t_dp.off, xqp_, xdp_, B, dyn_ + conv_stride() / 2, conv_stride(),
                                                   base_m + 2 * N_, h_, f32(next_gamma), l + 1 < L_ ? xn_ : fn_, eps_,
                                                   xqp_, xdp_, true, splitk_part_, part_ss_, cs);
                stamp("gemm:mlp.down_splitk3+conv_rms_quant_v4");
            } else if (fuse_dp_v4) {
                df2_gemm_conv_rms_quant_v4(blob_ + t_dp.off, xqp_, xdp_, I_, B, dyn_ + conv_stride() / 2, conv_stride(),
                                           base_m + 2 * N_, h_, f32(next_gamma), l + 1 < L_ ? xn_ : fn_, eps_,
                                           xqp_, xdp_, xdp, part_ss_, cs);
                stamp("gemm:mlp.down+conv_rms_quant_v4");
            } else {
                if (!skip_part("mlp")) gemm({dp.c_str()}, {mlp_}, B, cs, xqp_, xdp_, xdp);
                stamp("gemm:mlp.down_proj");
                if (!skip_part("small")) {
                    const bool emit_head_q81 = tail_fuse && head_active && (l + 1 == L_) && N_ == 2048 && group_ == 16 && B <= 8 && xq_ != nullptr;
                    if (emit_head_q81) {
                        df2_conv_rms_quant_head_q81_ex(mlp_, dyn_ + conv_stride() / 2, conv_stride(), base_m + 2 * N_, h_,
                                                       f32(next_gamma), fn_, B, N_, group_, eps_, xqp_, xdp_, xdp, xq_, ndraft_, cs);
                        tail_q81_done = true;
                        stamp("df2_conv_rms_quant_head_q81");
                    } else {
                        df2_conv_rms_quant_ex(mlp_, dyn_ + conv_stride() / 2, conv_stride(), base_m + 2 * N_, h_,
                                              f32(next_gamma), l + 1 < L_ ? xn_ : fn_, B, N_, group_, eps_, xqp_, xdp_, xdp, cs);
                        stamp("df2_conv_rms_quant");
                    }
                }
            }
        }
        if (!head_active) {
            cudaMemsetAsync(out_tok_, 0, (size_t) kDrafts * sizeof(int32_t), cs);
            cudaMemsetAsync(out_prob_, 0, (size_t) kDrafts * sizeof(float), cs);
            if (alt_export_on_ && out_alt_tok_ != nullptr && out_alt_prob_ != nullptr) {
                cudaMemsetAsync(out_alt_tok_, 0xff, (size_t) kDrafts * 3 * sizeof(int32_t), cs);
                cudaMemsetAsync(out_alt_prob_, 0, (size_t) kDrafts * 3 * sizeof(float), cs);
            }
            return true;
        }
        // native_quantize_q8_1 writes AoS Q8_1 blocks (FP16 scale + block sum + roundf division) required by
        // native_mmvq / rdna_q6k_draft_head, whereas layer 4's df2_conv_rms_quant already wrote planar xqp_/xdp_
        // for rows 0..7 (exact bit-for-bit match for rows 1..ndraft_ at xqp_ + N_, xdp_ + N_/32).
        if (!tail_q81_done) native_quantize_q8_1(fn_ + N_, xq_, N_, ndraft_, cs);   // rows 1..7, the head's format
        static const bool reuse_fn_quant_env = [] {
            const char* e = std::getenv("STRATA_DF2_REUSE_FN_QUANT");
            return e == nullptr || e[0] != '0';
        }();
        const bool reuse_fn_quant = reuse_fn_quant_env && !skip_part("small");
        if (!reuse_fn_quant) df2_quant_rows_ex(fn_ + N_, N_, ndraft_, xqp_, xdp_, xdp, cs);   // and the selector projection's
        const uint8_t* sel_xq = reuse_fn_quant ? (xqp_ + N_) : xqp_;
        const float* sel_xd = reuse_fn_quant ? (xdp_ + (size_t) (N_ / 32) * (xdp ? 2u : 1u)) : xdp_;
        const bool hs_fork = fork_ && cs2_ != nullptr && ev_hs_[0] != nullptr;   // the selector's projection beside the head, the top-k and their launches
        if (hs_fork) {
            cudaEventRecord(ev_hs_[0], cs);
            cudaStreamWaitEvent(cs2_, ev_hs_[0], 0);
            gemm({"candidate_selector.hidden_projection.weight"}, {hsel_buf_[slot]}, ndraft_, cs2_, sel_xq, sel_xd, xdp);
            cudaEventRecord(ev_hs_[1], cs2_);
        }
        float* lse_ptr = (full_lse_on_ && full_lse_ != nullptr) ? full_lse_ : nullptr;
        if (use_repack_head) {
            if (!skip_part("head")) {
                const bool ok_h = head_qdm_ != nullptr
                    ? df2_head_repack_v3_fused_topk(head_qdm_, xq_, dvocab_, N_, (int) n_dvocab_, ndraft_, topscratch_, topval_buf_[slot], toptok_buf_[slot], cs, lse_ptr)
                    : df2_head_repack_fused_topk_ex(head_q_, head_dm_, xq_, dvocab_, N_, (int) n_dvocab_, ndraft_, topscratch_, topval_buf_[slot], toptok_buf_[slot], cs, lse_ptr);
                if (!ok_h) {
                    err = "dflash2: head_repack_fused_topk failed";
                    return false;
                }
            }
            stamp(head_qdm_ != nullptr ? "df2_head_repack_v3_fused_topk" : "df2_head_repack_fused_topk");
        } else if (use_fused_head) {
            if (!skip_part("head")) {
                df2_head_fused_topk_ex(head_type_, head_w_, xq_, dvocab_, N_, (int) n_dvocab_, ndraft_, topscratch_, topval_buf_[slot], toptok_buf_[slot], cs, lse_ptr);
            }
            stamp("df2_head_fused_topk");
        } else {
            if (!skip_part("head")) {
                // the verify window's head kernel (interleaved activations, rows a warp by the card's table): bitwise native_mmvq's output, so the drafts are the same
                static const bool il_on = [] { const char* e = std::getenv("STRATA_DF2_HEAD_IL"); return !(e && e[0] == '0'); }();
                static const bool head_rdna_on = [] {
                    const char* e = std::getenv("STRATA_DF2_HEAD_RDNA");
                    if (e != nullptr && e[0] != '\0') return e[0] != '0';
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
                    return true;
#else
                    return false;
#endif
                }();
                if (il_on && native_mmvq_il_supported(head_type_, ndraft_, (int) n_dvocab_)) {
                    if (ndraft_ >= 2) native_q8_1_interleave(xq_, xil_, N_, ndraft_, cs);
                    native_mmvq_il(head_type_, head_w_, xq_, xil_, logits_, N_, (int) n_dvocab_, ndraft_, cs);
                } else if (!(head_rdna_on && head_type_ == 14 &&
                             strata::kernels::rdna_q6k_draft_head(head_w_, xq_, logits_, N_, (int) n_dvocab_, ndraft_, cs))) {
                    native_mmvq(head_type_, head_w_, xq_, logits_, N_, (int) n_dvocab_, ndraft_, cs);
                }
            }
            stamp("native_mmvq");
            df2_topk_ex(logits_, (int) n_dvocab_, dvocab_, ndraft_, topscratch_, topval_buf_[slot], toptok_buf_[slot], cs, true, lse_ptr);
            stamp("df2_topk");
        }
        if (hs_fork) cudaStreamWaitEvent(cs, ev_hs_[1], 0);
        else gemm({"candidate_selector.hidden_projection.weight"}, {hsel_buf_[slot]}, ndraft_, cs, sel_xq, sel_xd, xdp);
        stamp("gemm:candidate_selector.hidden_projection");
        const auto& pred_t = find("candidate_selector.predecessor_codebook");
        const auto& succ_t = find("candidate_selector.successor_codebook");
        const bool cb_q4 = pred_t.dtype == "q4_0";
        const bool tree_fork = tree_mode_ && cs2_ != nullptr && ev_hs_[0] != nullptr && ev_hs_[1] != nullptr && prof_ == nullptr;
        if (tree_fork) {
            cudaEventRecord(ev_hs_[0], cs);
            cudaStreamWaitEvent(cs2_, ev_hs_[0], 0);
        }
        const bool fold_sent = allow_sentinel_fuse && tail_fuse && (m_sent_ != nullptr) && !tree_mode_;
        df2_select_ex(hsel_buf_[slot], topval_buf_[slot], toptok_buf_[slot],
                      reinterpret_cast<const uint16_t*>(blob_ + pred_t.off),
                      reinterpret_cast<const uint16_t*>(blob_ + succ_t.off),
                      rank_, ndraft_, d_meta_ + 16, out_tok_, out_prob_,
                      fold_sent ? m_sent_ : nullptr,
                      cpu_rewalk_ ? m_rw_hsel_[slot] : nullptr,
                      cpu_rewalk_ ? m_rw_topval_[slot] : nullptr,
                      cpu_rewalk_ ? m_rw_toptok_[slot] : nullptr,
                      cs, cb_q4,
                      alt_export_on_ ? out_alt_tok_ : nullptr,
                      alt_export_on_ ? out_alt_prob_ : nullptr,
                      lse_ptr);
        if (sent_folded != nullptr && fold_sent) *sent_folded = true;
        if (tree_mode_) {
            cudaStream_t tcs = tree_fork ? cs2_ : cs;
            float* d_lzt = nullptr;
            if (tree_sink_) {
                d_lzt = reinterpret_cast<float*>(out_tok_ + 72);
                df2_logits_tail_sink(logits_, (int) n_dvocab_, topval_buf_[slot], ndraft_, d_lzt, tcs,
                                     tree_fork ? fn_ : reinterpret_cast<float*>(topscratch_));
            }
            df2_select_tree(hsel_buf_[slot], topval_buf_[slot], toptok_buf_[slot],
                            reinterpret_cast<const uint16_t*>(blob_ + pred_t.off),
                            reinterpret_cast<const uint16_t*>(blob_ + succ_t.off),
                            rank_, ndraft_, d_meta_ + 16,
                            out_tok_ + 32, out_tok_ + 40, out_tok_ + 48,
                            reinterpret_cast<uint32_t*>(out_tok_ + 56),
                            reinterpret_cast<float*>(out_tok_ + 64),
                            nullptr, nullptr, tcs, cb_q4, d_lzt);
            if (tree_fork) {
                cudaEventRecord(ev_hs_[1], cs2_);
                cudaStreamWaitEvent(cs, ev_hs_[1], 0);
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::capture(int n, const float* taps, std::string& err) {
    return capture_slot(0, n, taps, err);
}

bool Dflash2Drafter::capture_slot(int slot, int n, const float* taps, std::string& err) {
    slot &= 1;
    cudaGraphExec_t& gslot = tree_mode_ ? exec_tree_[n] : exec_slot_[slot][n];
    if (gslot) return true;
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("dflash2: capture sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "dflash2: begin capture"; return false; }
    struct Df2PdlScope {
        bool prev;
        explicit Df2PdlScope(bool on) : prev(kernels::pdl_scope()) { kernels::pdl_scope() = on; }
        ~Df2PdlScope() { kernels::pdl_scope() = prev; }
    };
    const Df2PdlScope pdl_guard(kernels::pdl_supported());
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
    bool ok = true;
    bool sent_folded = false;
    const bool tail_fuse = df2_tail_fuse_env();
    if (n == 0) {
        // block-only draft graph used after wide (> kRows) verify commits or eager ctx_append
        kernels::df2_rope_table_inv(d_meta_ + 8, kRows, rope_inv_, rt_blk_, cs_);
        fork_ = false;
        ok = record_block(cs_, err, false, slot, tail_fuse && !tree_mode_, &sent_folded);
    } else {
        kernels::df2_rope_table_inv(d_meta_, 16, rope_inv_, rt_ctx_, cs_);   // the context rows' and the block rows' tables in one launch, before the branches split
        // the context update (fc, the keys and values) and the block's front run side by side: they meet before each layer's attention
        // measured: -0.3 ms a round on an RTX 3060, +0.0..0.7 on a Strix Halo (gfx1151), so the HIP builds keep one stream (STRATA_DF2_FORK=1 / 0 overrides)
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
        static const bool fork_default = false;
#else
        static const bool fork_default = true;
#endif
        static const bool fork_on = [] { const char* e = std::getenv("STRATA_DF2_FORK"); return e && e[0] ? e[0] == '1' : fork_default; }();
        fork_ = fork_on && prof_ == nullptr && cs2_ != nullptr;
        if (fork_) {
            cudaEventRecord(ev_fork_, cs_);
            cudaStreamWaitEvent(cs2_, ev_fork_, 0);
        }
        ok = record_context(taps, n, fork_ ? cs2_ : cs_, err, false);
        if (fork_) cudaEventRecord(ev_join_, cs2_);
        if (ok) ok = record_block(cs_, err, false, slot, tail_fuse && !fork_ && !tree_mode_, &sent_folded);
        if (fork_) cudaStreamWaitEvent(cs_, ev_join_, 0);
        fork_ = false;
    }
    if (ok && m_sent_ != nullptr && !sent_folded) {
        try {
            kernels::df2_write_sentinel(m_sent_, 1, cs_);
        } catch (const std::exception& e) {
            err = e.what();
            ok = false;
        }
    }
    cudaGraph_t graph = nullptr;
    cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) { if (graph) cudaGraphDestroy(graph); return false; }
    if (ce == cudaSuccess) ce = cudaGraphInstantiate(&gslot, graph, 0);
    if (graph) cudaGraphDestroy(graph);
    if (ce != cudaSuccess) {
        err = std::string("dflash2: capture: ") + cudaGetErrorString(ce);
        return false;
    }
    // Upload is optional; the first launch uploads a graph if the warm-up could not.
    if (cudaGraphUpload(gslot, cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess)
        (void) cudaGetLastError();
    return true;
}

bool Dflash2Drafter::capture_ctx(int n, const float* taps, std::string& err) {
    if (n < 1 || n > kRows) { err = "dflash2: capture_ctx rows out of range"; return false; }
    if (ctx_exec_[n]) return true;
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("dflash2: ctx capture sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "dflash2: ctx begin capture";
        return false;
    }
    fork_ = false;
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
    const bool ok = record_context(taps, n, cs_, err, true);
    cudaGraph_t graph = nullptr;
    cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) { if (graph) cudaGraphDestroy(graph); return false; }
    if (ce == cudaSuccess) ce = cudaGraphInstantiate(&ctx_exec_[n], graph, 0);
    if (graph) cudaGraphDestroy(graph);
    if (ce != cudaSuccess) {
        err = std::string("dflash2: ctx capture: ") + cudaGetErrorString(ce);
        return false;
    }
    if (cudaGraphUpload(ctx_exec_[n], cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess)
        (void) cudaGetLastError();
    return true;
}

bool Dflash2Drafter::clone_alloc(const Dflash2Drafter& parent, std::string& err) {
    if (parent.blob_ == nullptr) { err = "dflash2: the parent drafter has no pack loaded"; return false; }
    device_ = parent.device_;
    const OnDevice on_device(device_);
    N_ = parent.N_; L_ = parent.L_; NH_ = parent.NH_; NKV_ = parent.NKV_; HD_ = parent.HD_; I_ = parent.I_; window_ = parent.window_;
    group_ = parent.group_; rank_ = parent.rank_; mask_token_ = parent.mask_token_; theta_ = parent.theta_; eps_ = parent.eps_;
    taps_ = parent.taps_; vocab_ = parent.vocab_; q4_ = parent.q4_; tensors_ = parent.tensors_;
    blob_ = parent.blob_; blob_shared_ = true;
    ctx_kv_all_ = parent.ctx_kv_all_;
    ctx_kv_q4_ = parent.ctx_kv_q4_;
    ctx_kv_repack_ = parent.ctx_kv_repack_;
    q4_repack_v3_blk_ = parent.q4_repack_v3_blk_;
    q4_repack_v3_fc_ = parent.q4_repack_v3_fc_;
    q4_repack_v3_kv_ = parent.q4_repack_v3_kv_;
    cpu_rewalk_ = parent.cpu_rewalk_;
    alt_export_on_ = parent.alt_export_on_;
    full_lse_on_ = parent.full_lse_on_;
    pred_cb_q4_ = parent.pred_cb_q4_;
    pred_cb_host_ = parent.pred_cb_host_;
    succ_cb_host_ = parent.succ_cb_host_;
    for (int l = 0; l < kMaxLayers; ++l) {
        akp_conv_[l] = parent.akp_conv_[l];
        mkp_conv_[l] = parent.mkp_conv_[l];
    }
    return make_streams(err) && alloc(err);
}

bool Dflash2Drafter::clone_bind(const Dflash2Drafter& parent, std::string& err) {
    if (!parent.bound_ || !blob_shared_) { err = "dflash2: the parent drafter is not bound"; return false; }
    const OnDevice on_device(device_);
    embed_ = parent.embed_; head_w_ = parent.head_w_; head_type_ = parent.head_type_; n_dvocab_ = parent.n_dvocab_;
    dvocab_ = parent.dvocab_; dhead_ = parent.dhead_; dhead_shared_ = true;
    head_q_ = parent.head_q_; head_dm_ = parent.head_dm_; head_qdm_ = parent.head_qdm_; head_repack_shared_ = true;
    ndraft_ = parent.ndraft_;
    head_q4_ = parent.head_q4_;
    head_off_ = parent.head_off_;
    if (!head_off_ && !head_repack_active() && head_w_ != nullptr && !df2_head_fused_active(head_type_, N_, ndraft_, head_w_, xq_)) {
        if (cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) n_dvocab_ * 4) != cudaSuccess) { err = "dflash2: the slot drafter's draft logits do not fit"; return false; }
        vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;
    }
    bound_ = true;
    return true;
}

bool Dflash2Drafter::copy_state_from(Dflash2Drafter& src, std::string& err) {
    if (src.device_ != device_ || src.L_ != L_ || src.N_ != N_ || src.NKV_ != NKV_ || src.taps_ != taps_ || src.half_kv_ != half_kv_ || src.ring_bf16_ != ring_bf16_) {
        err = "dflash2: the two drafters are not alike";
        return false;
    }
    if (!src.context_wait(err) || !context_wait(err)) return false;
    const OnDevice on_device(device_);
    if (cudaStreamSynchronize(src.cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess) { err = "dflash2: sync before a state copy"; return false; }
    const size_t ring_bytes = (size_t) kRing * (size_t) NKV_ * (size_t) HD_ * ((half_kv_ || ring_bf16_) ? sizeof(uint16_t) : sizeof(float));
    for (int l = 0; l < L_; ++l)
        if (cudaMemcpyAsync(kring_[l], src.kring_[l], ring_bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
            cudaMemcpyAsync(vring_[l], src.vring_[l], ring_bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) { err = "dflash2: ring copy"; return false; }
    if (cudaMemcpyAsync(tag_, src.tag_, (size_t) kRing * 8, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) { err = "dflash2: tag copy"; return false; }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: state copy: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    clear_deferred();
    copy_log_state_from(src);   // history, the log (shared copy-on-write), the tag shadow, the epoch, ring_hi_ and have_ctx_
    return true;
}

float* Dflash2Drafter::defer_rows(int64_t pos0, int n, std::string& err) {
    if (dpend_ == nullptr) {
        const OnDevice on_device(device_);
        if (cudaHostAlloc((void**) &dpend_, (size_t) kRing2048 * taps_.size() * (size_t) N_ * 4, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            dpend_ = nullptr;
            err = "dflash2: the deferred-rows buffer does not fit in pinned memory";
            return nullptr;
        }
    }
    if (!has_deferred() || pos0 != dpend_hi_) { dpend_lo_ = pos0; dpend_hi_ = pos0; }
    dpend_hi_ = pos0 + n;
    if (dpend_hi_ - dpend_lo_ > kRing2048) dpend_lo_ = dpend_hi_ - kRing2048;
    n_deferred_rows += n;
    return dpend_ + (size_t) (pos0 % kRing2048) * (size_t) (taps_.size() * (size_t) N_);
}

bool Dflash2Drafter::catch_up(int64_t upto, std::string& err) {
    if (!has_deferred()) return true;
    const Clock::time_point t0 = Clock::now();
    const OnDevice on_device(device_);
    const size_t row = taps_.size() * (size_t) N_;
    int64_t from = std::max<int64_t>(dpend_lo_, upto - (window_ - 1));
    upto = std::min<int64_t>(upto, dpend_hi_);
    int64_t replayed = 0;
    while (from < upto) {
        const int m = (int) std::min<int64_t>(kRows, upto - from);
        if (!context_wait(err)) return false;
        for (int i = 0; i < m; ++i)   // (the held run wraps at 2048 positions: row by row)
            if (cudaMemcpyAsync(landing_ + (size_t) i * row, dpend_ + (size_t) ((from + i) % kRing2048) * row, row * 4, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
                err = "dflash2: the deferred rows' upload";
                return false;
            }
        if (!context(landing_, m, from, err)) return false;   // (waits for the stream, so the next chunk may reuse the landing)
        from += m;
        replayed += m;
    }
    dpend_lo_ = std::max<int64_t>(upto, dpend_lo_);
    if (dpend_lo_ >= dpend_hi_) dpend_lo_ = dpend_hi_ = 0;
    ++n_catchups;
    n_catchup_rows += replayed;
    ms_catchup += ms_since(t0);
    return true;
}

void Dflash2Drafter::set_head_off(bool off) {
    if (const char* e = std::getenv("STRATA_DF2_HEAD_OFF")) off = (e[0] == '1');
    if (off == head_off_) return;
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    for (int s = 0; s < 2; ++s) {
        for (auto& e : exec_slot_[s])
            if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    }
    for (auto& e : ctx_exec_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    graph_taps_ = nullptr;
    head_off_ = off;
    if (!head_off_ && bound_ && !head_repack_active() && head_w_ != nullptr && logits_ == nullptr && n_dvocab_ > 0 &&
        !df2_head_fused_active(head_type_, N_, ndraft_, head_w_, xq_)) {
        if (cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) n_dvocab_ * 4) == cudaSuccess) {
            vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;
        } else {
            (void) cudaGetLastError();
        }
    }
}

void Dflash2Drafter::set_max_drafts(int n) {
    n = std::max(1, std::min(n, (int) kDrafts));
    if (n == ndraft_) return;
    const OnDevice on_device(device_);
    cudaDeviceSynchronize();
    for (int s = 0; s < 2; ++s) {
        for (auto& e : exec_slot_[s])
            if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    }
    for (auto& e : ctx_exec_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& e : exec_tree_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    graph_taps_ = nullptr;
    ndraft_ = n;
    if (!head_off_ && bound_ && !head_repack_active() && head_w_ != nullptr && logits_ == nullptr && n_dvocab_ > 0 &&
        !df2_head_fused_active(head_type_, N_, ndraft_, head_w_, xq_)) {
        if (cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) n_dvocab_ * 4) == cudaSuccess) {
            vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;
        } else {
            (void) cudaGetLastError();
        }
    }
}

void Dflash2Drafter::set_tree_mode(bool on, bool tail_sink) {
    if (on == tree_mode_ && tail_sink == tree_sink_) return;
    if (tail_sink != tree_sink_) {
        const OnDevice on_device(device_);
        cudaDeviceSynchronize();
        for (auto& e : exec_tree_)
            if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    }
    tree_mode_ = on;
    tree_sink_ = tail_sink;
}

void Dflash2Drafter::last_tree(strata::spec::TreePlan& plan) const {
    plan = {};
    if (!tree_mode_ || h_out_ == nullptr) return;
    const int n_nodes = std::min(ndraft_ + 1, strata::spec::TreePlan::kMaxT);
    plan.T = n_nodes;
    const volatile int32_t* pi = h_out_;
    const volatile uint32_t* pu = reinterpret_cast<const volatile uint32_t*>(h_out_);
    const volatile float* pf = reinterpret_cast<const volatile float*>(h_out_);
    for (int u = 0; u < n_nodes; ++u) {
        plan.tok[u] = pi[32 + u];
        plan.parent[u] = pi[40 + u];
        plan.depth[u] = pi[48 + u];
        plan.anc_mask[u] = pu[56 + u];
        plan.reach[u] = pf[64 + u];
    }
}

bool Dflash2Drafter::prepare(const float* taps, std::string& err) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (prof_ != nullptr) return true;   // the profile runs without graphs
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    if (graph_taps_ != nullptr && graph_taps_ != taps) {
        if (cs_) cudaStreamSynchronize(cs_);
        for (int s = 0; s < 2; ++s) {
            for (cudaGraphExec_t& e : exec_slot_[s])
                if (e) { cudaGraphExecDestroy(e); e = nullptr; }
        }
        for (cudaGraphExec_t& e : ctx_exec_)
            if (e) { cudaGraphExecDestroy(e); e = nullptr; }
        for (cudaGraphExec_t& e : exec_)
            if (e) { cudaGraphExecDestroy(e); e = nullptr; }
        for (cudaGraphExec_t& e : exec_tree_)
            if (e) { cudaGraphExecDestroy(e); e = nullptr; }
        graph_taps_ = nullptr;
    }
    for (int i = 0; i < 8; ++i) { h_meta_[i] = i; h_meta_[8 + i] = i; }
    const int nslots = (hsel_dbuf_ && !tree_mode_) ? 2 : 1;
    for (int s = 0; s < nslots; ++s) {
        for (int n = 0; n <= kRows; ++n)
            if (!capture_slot(s, n, taps, err)) return false;
    }
    if (df2_ctx_graph_env()) {
        for (int n = 1; n <= kRows; ++n)
            if (!capture_ctx(n, taps, err)) return false;
    }
    graph_taps_ = taps;
    ms_capture = ms_since(t0);
    return true;
}

// ---- ring log -----------------------------------------------------------------------------------------------------------------------------------------
// The ring holds the last 2064 positions of the lineage it was filled for.  Resuming a prompt below the highest position written (a repeated or rewound
// prefix, a parked conversation brought back) leaves the part of the first draft's window [n - 2047, resume) either overwritten by the later positions
// (the slots are position % 2064) or never written for this lineage.  The drafts are then poor until the window refills, and the engine said nothing for the
// first kind.  The K/V rows are a function of the quantized hidden rows (codes and block scales after hidden_norm) alone, so those rows are logged as the
// updates make them, per lineage, and a rebuild runs record_kv over them: the same kernels on the
// same bytes, so the rebuilt K/V rows are bitwise those of the original update.
bool Dflash2Drafter::Lineage::logged(int64_t pos) const {
    const size_t c = (size_t) (pos / kLogChunk);
    return pos >= 0 && c < chunks.size() && chunks[c] && chunks[c]->ok[(size_t) (pos % kLogChunk)] != 0;
}

uint64_t Dflash2Drafter::Lineage::bytes() const {
    uint64_t b = (uint64_t) hist.capacity() * 4;
    for (const auto& c : chunks)
        if (c) b += c->q.size() + c->d.size() * 4 + c->ok.size();
    return b;
}

Dflash2Drafter::LogChunk& Dflash2Drafter::Lineage::writable(size_t chunk, int width) {
    if (chunks.size() <= chunk) chunks.resize(chunk + 1);
    if (!chunks[chunk]) {
        auto c = std::make_shared<LogChunk>();
        c->q.assign((size_t) kLogChunk * width, 0);
        c->d.assign((size_t) kLogChunk * (width / 32), 0.0f);
        c->ok.assign((size_t) kLogChunk, 0);
        chunks[chunk] = std::move(c);
    } else if (chunks[chunk].use_count() > 1) {
        chunks[chunk] = std::make_shared<LogChunk>(*chunks[chunk]);   // copy on write: a stashed copy keeps the old rows
    }
    return *chunks[chunk];
}

void Dflash2Drafter::Lineage::truncate(int64_t keep, int width) {
    keep = std::max<int64_t>(0, keep);
    const size_t c0 = (size_t) (keep / kLogChunk);
    for (size_t c = c0 + 1; c < chunks.size(); ++c) chunks[c].reset();
    if (chunks.size() > c0 + 1) chunks.resize(c0 + 1);
    if (c0 < chunks.size() && chunks[c0]) {
        if (keep % kLogChunk == 0) {
            chunks[c0].reset();
        } else {
            LogChunk& ch = writable(c0, width);
            for (int i = (int) (keep % kLogChunk); i < kLogChunk; ++i) ch.ok[(size_t) i] = 0;
        }
    }
}

uint64_t Dflash2Drafter::ring_log_bytes() const { return cur_.bytes(); }
uint64_t Dflash2Drafter::ring_stash_bytes() const {
    uint64_t b = 0;
    for (const Lineage& l : stash_) b += l.bytes();
    return b;
}

// The log is OFF until this has allocated its pinned staging: a drafter that never ran alloc() (a --parallel slot's clone) keeps the old behaviour instead of
// copying into a null staging buffer. Callable again by a clone's allocation, on the drafter's device.
void Dflash2Drafter::init_ring_log() {
    const OnDevice on_device(device_);
    for (int64_t& t : slot_pos_) t = -1;
    const char* off = std::getenv("STRATA_DF2_RING_LOG");
    if (off && off[0] == '0') { log_on_ = false; return; }
    if (const char* e = std::getenv("STRATA_DF2_LOG_MIB"); e && e[0]) stash_budget_ = (uint64_t) std::max(0, std::atoi(e)) << 20;
    static const bool map_want = [] {
        const char* e = std::getenv("STRATA_DF2_RING_LOG_MAP");
        if (e != nullptr && e[0] != '\0') return e[0] != '0';
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
        return true;
#else
        return false;
#endif
    }();
    const size_t q_bytes = (size_t) kRows * (size_t) N_;
    const size_t d_bytes = (size_t) kRows * (size_t) (N_ / 32) * sizeof(float);
    if (h_logq_ == nullptr && h_logd_ == nullptr && map_want) {
        void* hq = nullptr;
        void* dq = nullptr;
        void* hd = nullptr;
        void* dd = nullptr;
        if (mapped(q_bytes, &hq, &dq) && mapped(d_bytes, &hd, &dd)) {
            h_logq_ = static_cast<int8_t*>(hq);
            m_logq_ = static_cast<int8_t*>(dq);
            h_logd_ = static_cast<float*>(hd);
            m_logd_ = static_cast<float*>(dd);
        } else {
            if (hq) cudaFreeHost(hq);
            if (hd) cudaFreeHost(hd);
            (void) cudaGetLastError();
        }
    }
    if (h_logq_ == nullptr && cudaHostAlloc((void**) &h_logq_, q_bytes, cudaHostAllocDefault) != cudaSuccess) h_logq_ = nullptr;
    if (h_logd_ == nullptr && cudaHostAlloc((void**) &h_logd_, d_bytes, cudaHostAllocDefault) != cudaSuccess) h_logd_ = nullptr;
    log_on_ = h_logq_ != nullptr && h_logd_ != nullptr;
    if (!log_on_) {
        m_logq_ = nullptr;
        m_logd_ = nullptr;
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata dflash2: the ring log's staging does not fit in pinned memory: the log is off\n");
    }
}

void Dflash2Drafter::reset() {
    if (ctx_pending_) {
        std::string ign;
        (void) context_wait(ign);
    }
    clear_deferred();
    have_ctx_ = 0;
    cur_ = Lineage{};
    stash_.clear();
    invalidate_ring();
}

void Dflash2Drafter::copy_log_state_from(const Dflash2Drafter& src) {
    cur_.hist = src.cur_.hist;
    cur_.chunks = src.cur_.chunks;
    std::memcpy(slot_pos_, src.slot_pos_, sizeof(slot_pos_));
    epoch_ = src.epoch_;
    ring_hi_ = src.ring_hi_;
    have_ctx_ = src.have_ctx_;
}

void Dflash2Drafter::invalidate_ring() {
    ++epoch_;
    ring_hi_ = 0;
    for (int64_t& t : slot_pos_) t = -1;
}

void Dflash2Drafter::rewind_ring_hi(int64_t new_hi) {
    if (ctx_pending_) {
        std::string wait_err;
        (void) context_wait(wait_err);
    }
    const int64_t clamped = std::max<int64_t>(0, new_hi);
    ring_hi_ = std::min(ring_hi_, clamped);
    have_ctx_ = std::min(have_ctx_, ring_hi_);
}

void Dflash2Drafter::stash_push(Lineage&& l) {
    if (!log_on_ || stash_budget_ == 0 || l.hist.size() < 128 || l.chunks.empty()) return;
    stash_.push_back(std::move(l));
    ++ring_stats.stash_stores;
    uint64_t total = ring_stash_bytes();
    while (!stash_.empty() && total > stash_budget_) {
        total -= std::min(total, stash_.front().bytes());
        stash_.pop_front();
        ++ring_stats.stash_evictions;
    }
}

void Dflash2Drafter::log_stage(int64_t pos0, int n) {
    if (!log_on_) return;
    pend_pos0_ = pos0;
    pend_n_ = n;
    for (int i = 0; i < n; ++i) slot_pos_[(size_t) ((pos0 + i) % kRing)] = ((int64_t) epoch_ << 32) | (pos0 + i);
}

void Dflash2Drafter::log_flush() {
    if (!log_on_ || pend_pos0_ < 0) return;
    log_rows(pend_pos0_, pend_n_, h_logq_, h_logd_);
    pend_pos0_ = -1;
}

void Dflash2Drafter::log_rows(int64_t pos0, int n, const int8_t* q, const float* d) {
    const size_t blocks = N_ / 32;
    for (int i = 0; i < n; ++i) {
        const int64_t pos = pos0 + i;
        LogChunk& ch = cur_.writable((size_t) (pos / kLogChunk), N_);
        const size_t r = (size_t) (pos % kLogChunk);
        std::memcpy(&ch.q[r * N_], q + (size_t) i * N_, N_);
        std::memcpy(&ch.d[r * blocks], d + (size_t) i * blocks, blocks * sizeof(float));
        ch.ok[r] = 1;
    }
}

bool Dflash2Drafter::rebuild(int64_t lo, int64_t hi, int64_t* rebuilt, int64_t* missing, std::string& err) {
    *rebuilt = 0;
    *missing = 0;
    std::vector<int32_t> pos;
    static const bool verbose_missing = std::getenv("STRATA_DF2_RING_STATS") != nullptr;
    for (int64_t p = lo; p < hi; ++p) {
        if (slot_pos_[(size_t) (p % kRing)] == (((int64_t) epoch_ << 32) | p)) continue;   // the ring already holds this row
        if (cur_.logged(p)) pos.push_back((int32_t) p);
        else {
            if (++*missing <= 8 && verbose_missing) std::fprintf(stderr, "strata dflash2 ring: position %lld was never logged (hist %zu)\n", (long long) p, cur_.hist.size());
        }
    }
    if (pos.empty()) return true;
    const OnDevice on_device(device_);
    const size_t rows = pos.size();
    const size_t blocks = N_ / 32;
    const size_t cap = (size_t) kRing;   // a window is at most 2048 rows
    if (rb_q_ == nullptr) {
        if (cudaMalloc((void**) &rb_q_, (cap + kRows) * N_) != cudaSuccess || cudaMalloc((void**) &rb_d_, (cap + kRows) * blocks * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &rb_pos_, (cap + kRows) * sizeof(int32_t)) != cudaSuccess) {
            if (rb_q_) cudaFree(rb_q_);
            if (rb_d_) cudaFree(rb_d_);
            rb_q_ = nullptr; rb_d_ = nullptr; rb_pos_ = nullptr;
            (void) cudaGetLastError();
            err = "dflash2: the ring rebuild's scratch does not fit";
            return false;
        }
        cudaMemsetAsync(rb_q_, 0, (cap + kRows) * N_, cs_);
        cudaMemsetAsync(rb_d_, 0, (cap + kRows) * blocks * sizeof(float), cs_);
        rb_bytes_ = (cap + kRows) * (N_ + blocks * sizeof(float) + sizeof(int32_t));
        vram_ += rb_bytes_;
    }
    std::vector<int8_t> q(rows * N_);
    std::vector<float> d(rows * blocks);
    for (size_t i = 0; i < rows; ++i) {
        const int64_t p = pos[i];
        const LogChunk& ch = *cur_.chunks[(size_t) (p / kLogChunk)];
        const size_t r = (size_t) (p % kLogChunk);
        std::memcpy(&q[i * N_], &ch.q[r * N_], N_);
        std::memcpy(&d[i * blocks], &ch.d[r * blocks], blocks * sizeof(float));
    }
    h_meta_[18] = epoch_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
    cudaMemcpyAsync(rb_q_, q.data(), q.size(), cudaMemcpyHostToDevice, cs_);
    cudaMemcpyAsync(rb_d_, d.data(), d.size() * sizeof(float), cudaMemcpyHostToDevice, cs_);
    cudaMemcpyAsync(rb_pos_, pos.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice, cs_);
    // (the host vectors die with this scope: wait for the copies)
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: ring rebuild: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    static const bool batch_on = [] {
        const char* e = std::getenv("STRATA_DF2_CTX_BATCH");
        return !(e && e[0] == '0');
    }();
    const bool was_fork = fork_;
    fork_ = false;
    bool ok = true;
    if (batch_on && rows > (size_t) kRows && prof_ == nullptr && !q4_repack_v3_kv_ && ctx_kv_all_ == nullptr && ensure_ctx_batch(err)) {
        auto* cb = ctx_batch_;
        constexpr size_t B = (size_t) CtxBatch::kB;
        try {
            for (size_t r0 = 0; r0 < rows; r0 += B) {
                const int m = (int) std::min<size_t>(B, rows - r0);
                const uint8_t* xq_r = reinterpret_cast<const uint8_t*>(rb_q_) + r0 * N_;
                const float* xd_r = rb_d_ + r0 * blocks;
                const int32_t* pos_r = rb_pos_ + r0;
                kernels::df2_rope_table_inv(pos_r, m, rope_inv_, cb->rt, cs_);
                for (int l = 0; l < L_; ++l) {
                    const std::string p = "layers." + std::to_string(l) + ".";
                    const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
                    gemm({kp.c_str(), vp.c_str()}, {cb->kc, cb->vc}, m, cs_, xq_r, xd_r, false, /*prefer_tc=*/true);
                    if (half_kv_) {
                        kernels::df2_kv_ring_f16(cb->kc, cb->vc, f32(p + "self_attn.k_norm.weight"), pos_r, cb->rt,
                                                 kring_[l], vring_[l], kRing, m, NKV_, eps_, cs_, tag_, d_meta_ + 18);
                    } else if (ring_bf16_) {
                        kernels::df2_kv_ring_bf16(cb->kc, cb->vc, f32(p + "self_attn.k_norm.weight"), pos_r, cb->rt,
                                                  static_cast<uint16_t*>(kring_[l]), static_cast<uint16_t*>(vring_[l]), kRing, m, NKV_, eps_, cs_, tag_, d_meta_ + 18);
                    } else {
                        kernels::df2_kv_ring(cb->kc, cb->vc, f32(p + "self_attn.k_norm.weight"), pos_r, cb->rt,
                                             static_cast<float*>(kring_[l]), static_cast<float*>(vring_[l]), kRing, m, NKV_, eps_, cs_, tag_, d_meta_ + 18);
                    }
                }
            }
        } catch (const std::exception& e) {
            err = e.what();
            ok = false;
        }
    } else {
        for (size_t r0 = 0; ok && r0 < rows; r0 += kRows) {
            const int m = (int) std::min<size_t>(kRows, rows - r0);
            try { kernels::df2_rope_table_inv(rb_pos_ + r0, m, rope_inv_, rt_ctx_, cs_); } catch (const std::exception& e) { err = e.what(); ok = false; break; }
            ok = record_kv(m, cs_, reinterpret_cast<const uint8_t*>(rb_q_) + r0 * N_, rb_d_ + r0 * blocks, rb_pos_ + r0, err, false);
        }
    }
    fork_ = was_fork;
    if (!ok) return false;
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: ring rebuild: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    for (int32_t p : pos) slot_pos_[(size_t) (p % kRing)] = ((int64_t) epoch_ << 32) | p;
    *rebuilt = (int64_t) rows;
    return true;
}

bool Dflash2Drafter::begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold) {
    resume = std::max<int64_t>(0, std::min(resume, n));
    if (cold) *cold = false;
    ++ring_stats.requests;
    last_rebuilt = last_missing = 0;
    last_ms = 0;
    last_swapped = false;
    std::string err;
    (void) context_wait(err);
    const Clock::time_point t0 = Clock::now();
    auto lcp_of = [&](const std::vector<int32_t>& h) {
        int64_t l = 0;
        const int64_t lim = std::min<int64_t>((int64_t) h.size(), resume);
        while (l < lim && h[(size_t) l] == ids[l]) ++l;
        return l;
    };
    if (!log_on_) {   // the pre-log rule: a history that does not cover the resumed prefix starts the ring over
        const int64_t lcp = lcp_of(cur_.hist);
        const bool stale = ring_hi_ > lcp && lcp < resume;
        if (stale) { ++epoch_; ring_hi_ = 0; }
        if (cold) *cold = stale;
        cur_.hist.assign(ids, ids + resume);
        return true;
    }
    bool covered = lcp_of(cur_.hist) >= resume;
    bool swapped = false;
    if (!covered) {   // a parked lineage may be the one this request resumes
        for (size_t i = stash_.size(); i-- > 0;) {
            if (lcp_of(stash_[i].hist) < resume) continue;
            Lineage got = std::move(stash_[i]);
            stash_.erase(stash_.begin() + (std::ptrdiff_t) i);
            stash_push(std::move(cur_));
            cur_ = std::move(got);
            invalidate_ring();
            covered = swapped = true;
            ++ring_stats.stash_hits;
            break;
        }
    }
    if (!covered) {   // another conversation: the live lineage is parked, this one starts empty
        stash_push(std::move(cur_));
        cur_ = Lineage{};
        invalidate_ring();
        ++ring_stats.cold_starts;
    } else if ((int64_t) cur_.hist.size() >= resume + 128) {
        // the rows past `resume` are about to be rewritten (a rewound or branching request): keep the old branch as it is, sharing the log's chunks
        Lineage copy;
        copy.hist = cur_.hist;
        copy.chunks = cur_.chunks;
        stash_push(std::move(copy));
    }
    if ((int64_t) cur_.hist.size() > resume) { cur_.hist.resize((size_t) resume); cur_.truncate(resume, N_); }
    if (!covered) cur_.hist.assign(ids, ids + resume);
    // the window the first draft reads, below `resume` (the prompt's own taps cover [resume, n)): every slot that does not hold its row is rebuilt from the log
    int64_t rebuilt = 0, missing = 0;
    const int64_t lo = std::max<int64_t>(0, n - (window_ - 1)), hi = resume;
    if (hi > lo) {
        if (!rebuild(lo, hi, &rebuilt, &missing, err)) {
            std::fprintf(stderr, "strata dflash2: %s: the ring starts over for this request\n", err.c_str());
            invalidate_ring();
            missing = hi - lo;
            rebuilt = 0;
        }
    }
    static const bool verbose = std::getenv("STRATA_DF2_RING_STATS") != nullptr;
    if (verbose)
        std::fprintf(stderr, "strata dflash2 ring: request %lld resume %lld of %lld: live log %.1f MiB (%lld positions), parked %zu lineages %.1f MiB, rebuilt %lld rows (missing %lld) in %.2f ms%s\n",
                     (long long) ring_stats.requests, (long long) resume, (long long) n, (double) cur_.bytes() / 1048576.0, (long long) cur_.hist.size(), stash_.size(),
                     (double) ring_stash_bytes() / 1048576.0, (long long) rebuilt, (long long) missing, ms_since(t0), swapped ? " (swapped in)" : "");
    ring_stats.rows_rebuilt += rebuilt;
    ring_stats.rows_missing += missing;
    if (rebuilt > 0) ++ring_stats.rebuilds;
    const double ms = ms_since(t0);
    if (rebuilt > 0) ring_stats.ms_rebuild += ms;
    if (swapped) ring_stats.ms_swap += ms;
    if (cold) *cold = missing > 0;
    last_rebuilt = rebuilt;
    last_missing = missing;
    last_ms = ms;
    last_swapped = swapped;
    return true;
}

void Dflash2Drafter::note_rows(const int32_t* toks, int64_t n, int64_t pos0) {
    if (pos0 < 0) return;
    if ((int64_t) cur_.hist.size() > pos0) { cur_.hist.resize((size_t) pos0); if (log_on_) cur_.truncate(pos0, N_); }
    if ((int64_t) cur_.hist.size() < pos0) return;   // a gap: the history stops being a prefix, so it stays where it is (the next begin_request starts over)
    cur_.hist.insert(cur_.hist.end(), toks, toks + n);
}

bool Dflash2Drafter::context(const float* taps, int64_t n, int64_t pos0, std::string& err) {
    if (!context_wait(err)) return false;
    const OnDevice on_device(device_);
    const int tap_n = (int) taps_.size() * N_;
    static const bool batch_on = [] {
        const char* e = std::getenv("STRATA_DF2_CTX_BATCH");
        return !(e && e[0] == '0');
    }();
    if (batch_on && n > kRows && prof_ == nullptr && ensure_ctx_batch(err)) {
        auto* cb = ctx_batch_;
        constexpr int B = CtxBatch::kB;
        h_meta_[18] = epoch_;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);

        bool slot_pend[2] = {false, false};
        int64_t slot_p0[2] = {-1, -1};
        int slot_cnt[2] = {0, 0};
        auto flush_slot = [&](int s) -> bool {
            if (!slot_pend[s]) return true;
            slot_pend[s] = false;
            if (cudaEventSynchronize(cb->ev[s]) != cudaSuccess) {
                err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (log_on_) log_rows(slot_p0[s], slot_cnt[s], cb->h_logq[s], cb->h_logd[s]);
            return true;
        };

        try {
            int b_idx = 0;
            for (int64_t r0 = 0; r0 < n; r0 += B, ++b_idx) {
                const int m = (int) std::min<int64_t>(B, n - r0);
                const bool need_kv = (r0 + m) > (n - kRing);
                if (!log_on_ && !need_kv) continue;
                const int s = b_idx & 1;
                if (log_on_ && !flush_slot(s)) return false;

                kernels::df2_iota_pos(cb->pos, (int32_t) (pos0 + r0), m, cs_);
                kernels::df2_quant_rows_ex(taps + (size_t) r0 * (size_t) tap_n, tap_n, m, cb->xqc, cb->xdc, q4_repack_v3_fc_, cs_);
                gemm({"fc.weight"}, {cb->fcy}, m, cs_, cb->xqc, cb->xdc, q4_repack_v3_fc_, /*prefer_tc=*/true);
                if (log_on_ && q4_repack_v3_kv_ && cb->logd != nullptr) {
                    kernels::df2_rms_quant_log_ex(cb->fcy, f32("hidden_norm.weight"), nullptr, m, N_, eps_, cb->xqc, cb->xdc, true, nullptr, cb->logd, cs_);
                } else {
                    kernels::df2_rms_quant_ex(cb->fcy, f32("hidden_norm.weight"), nullptr, m, N_, eps_, cb->xqc, cb->xdc, q4_repack_v3_kv_, cs_);
                }
                if (log_on_) {
                    cudaMemcpyAsync(cb->h_logq[s], cb->xqc, (size_t) m * N_, cudaMemcpyDeviceToHost, cs_);
                    const float* src_logd = (q4_repack_v3_kv_ && cb->logd != nullptr) ? cb->logd : cb->xdc;
                    cudaMemcpyAsync(cb->h_logd[s], src_logd, (size_t) m * (N_ / 32) * sizeof(float), cudaMemcpyDeviceToHost, cs_);
                    cudaEventRecord(cb->ev[s], cs_);
                    slot_pend[s] = true;
                    slot_p0[s] = pos0 + r0;
                    slot_cnt[s] = m;
                }
                if (need_kv) {
                    kernels::df2_rope_table_inv(cb->pos, m, rope_inv_, cb->rt, cs_);
                    if (ctx_kv_all_ != nullptr && cb->ctx_kv_out != nullptr) {
                        const int kv_dim = NKV_ * HD_;
                        const kernels::Df2Mat mat{ctx_kv_all_, cb->ctx_kv_out, 2 * L_ * kv_dim, ctx_kv_q4_, ctx_kv_repack_};
                        kernels::df2_gemm_ex(&mat, 1, cb->xqc, cb->xdc, N_, m, q4_repack_v3_kv_, nullptr, cs_, /*prefer_tc=*/true);
                        const float* gks[kMaxLayers]{};
                        void* krings[kMaxLayers]{};
                        void* vrings[kMaxLayers]{};
                        for (int l = 0; l < L_; ++l) {
                            gks[l] = f32("layers." + std::to_string(l) + ".self_attn.k_norm.weight");
                            krings[l] = kring_[l];
                            vrings[l] = vring_[l];
                        }
                        kernels::df2_kv_ring_all(cb->ctx_kv_out, gks, cb->pos, cb->rt, krings, vrings, kRing, m, L_, NKV_, eps_, half_kv_, cs_, tag_, d_meta_ + 18);
                    } else {
                        for (int l = 0; l < L_; ++l) {
                            const std::string p = "layers." + std::to_string(l) + ".";
                            const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
                            gemm({kp.c_str(), vp.c_str()}, {cb->kc, cb->vc}, m, cs_, cb->xqc, cb->xdc, q4_repack_v3_kv_, /*prefer_tc=*/true);
                            if (half_kv_) {
                                kernels::df2_kv_ring_f16(cb->kc, cb->vc, f32(p + "self_attn.k_norm.weight"), cb->pos, cb->rt,
                                                         kring_[l], vring_[l], kRing, m, NKV_, eps_, cs_, tag_, d_meta_ + 18);
                            } else if (ring_bf16_) {
                                kernels::df2_kv_ring_bf16(cb->kc, cb->vc, f32(p + "self_attn.k_norm.weight"), cb->pos, cb->rt,
                                                          static_cast<uint16_t*>(kring_[l]), static_cast<uint16_t*>(vring_[l]), kRing, m, NKV_, eps_, cs_, tag_, d_meta_ + 18);
                            } else {
                                kernels::df2_kv_ring(cb->kc, cb->vc, f32(p + "self_attn.k_norm.weight"), cb->pos, cb->rt,
                                                     static_cast<float*>(kring_[l]), static_cast<float*>(vring_[l]), kRing, m, NKV_, eps_, cs_, tag_, d_meta_ + 18);
                            }
                        }
                    }
                    for (int i = 0; i < m; ++i)
                        slot_pos_[(size_t) ((pos0 + r0 + i) % kRing)] = ((int64_t) epoch_ << 32) | (pos0 + r0 + i);
                }
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (log_on_ && (!flush_slot(0) || !flush_slot(1))) return false;
        have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
        ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
        return true;
    }
    for (int64_t r0 = 0; r0 < n; r0 += kRows) {
        const int m = (int) std::min<int64_t>(kRows, n - r0);
        for (int i = 0; i < m; ++i) h_meta_[i] = (int32_t) (pos0 + r0 + i);
        h_meta_[18] = epoch_;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        log_stage(pos0 + r0, m);
        if (!record_context(taps + (size_t) r0 * (size_t) tap_n, m, cs_, err)) return false;
        if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError()); return false; }
        log_flush();
    }
    have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
    return true;
}

bool Dflash2Drafter::context_async(const float* taps, int64_t n, int64_t pos0, std::string& err) {
    if (n < 1) { err = "dflash2: context_async rows out of range"; return false; }
    if (n > kRows) return context(taps, n, pos0, err);
    if (!context_wait(err)) return false;   // h_meta_ is read by the queued copy: the previous call must be done
    const OnDevice on_device(device_);
    for (int i = 0; i < (int) n; ++i) h_meta_[i] = (int32_t) (pos0 + i);
    h_meta_[18] = epoch_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    log_stage(pos0, (int) n);
    if (prof_ == nullptr && df2_ctx_graph_env() && ctx_exec_[(int) n] != nullptr && graph_taps_ == taps) {
        if (cudaGraphLaunch(ctx_exec_[(int) n], cs_) != cudaSuccess) {
            err = std::string("dflash2 context_async: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    } else {
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        if (!record_context(taps, (int) n, cs_, err)) return false;
    }
    ctx_pending_ = true;
    have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
    return true;
}

bool Dflash2Drafter::context_wait(std::string& err) {
    if (!ctx_pending_) return true;
    ctx_pending_ = false;
    const OnDevice on_device(device_);
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    log_flush();
    return true;
}

bool Dflash2Drafter::update_taps(const float* src_taps, int src_device, int n_rows, int dst_row0, cudaStream_t src_stream, std::string& err) {
    if (n_rows <= 0) return true;
    const int cap = std::max({kRows, 16, kernels::kWindowMaxT});
    if (dst_row0 < 0 || dst_row0 + n_rows > cap || src_taps == nullptr) {
        err = "dflash2: update_taps row range out of bounds";
        return false;
    }
    const size_t floats = (size_t) n_rows * taps_.size() * (size_t) N_;
    const size_t bytes = floats * sizeof(float);
    float* dst = landing_ + (size_t) dst_row0 * taps_.size() * (size_t) N_;
    if (src_device < 0) {
        const OnDevice on_d(device_);
        if (cudaMemcpyAsync(dst, src_taps, bytes, cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
            cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("dflash2: update_taps H2D failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        return true;
    }
    if (src_device == device_) {
        const OnDevice on_d(device_);
        if (src_stream != nullptr && src_stream != cs_) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventRecord(ev, src_stream) != cudaSuccess ||
                cudaStreamWaitEvent(cs_, ev, 0) != cudaSuccess) {
                if (ev) cudaEventDestroy(ev);
                err = std::string("dflash2: update_taps sync failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            cudaEventDestroy(ev);
        }
        if (cudaMemcpyAsync(dst, src_taps, bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
            err = std::string("dflash2: update_taps D2D failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        return true;
    }
    if (src_stream != nullptr) {
        const OnDevice on_src(src_device);
        if (cudaStreamSynchronize(src_stream) != cudaSuccess) {
            err = std::string("dflash2: update_taps src stream sync failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    static const bool no_p2p = [] {
        const char* e = std::getenv("STRATA_DF2_NO_P2P");
        return e != nullptr && e[0] == '1';
    }();
    if (!no_p2p) {
        int can_peer = 0;
        if (cudaDeviceCanAccessPeer(&can_peer, device_, src_device) == cudaSuccess && can_peer) {
            if (cudaMemcpyPeer(dst, device_, src_taps, src_device, bytes) == cudaSuccess) return true;
        }
        (void) cudaGetLastError();
    }
    if (tap_bounce_floats_ < floats) {
        if (tap_bounce_) { cudaFreeHost(tap_bounce_); tap_bounce_ = nullptr; tap_bounce_floats_ = 0; }
        if (cudaHostAlloc((void**) &tap_bounce_, bytes, cudaHostAllocPortable) == cudaSuccess) {
            tap_bounce_floats_ = floats;
        } else {
            (void) cudaGetLastError();
            tap_bounce_ = nullptr;
            return df2_copy_peer_or_bounce(device_, dst, src_device, src_taps, bytes, err);
        }
    }
    {
        const OnDevice on_src(src_device);
        if (cudaMemcpy(tap_bounce_, src_taps, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = std::string("dflash2: update_taps bounce D2H failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    {
        const OnDevice on_d(device_);
        if (cudaMemcpyAsync(dst, tap_bounce_, bytes, cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
            cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("dflash2: update_taps bounce H2D failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    return true;
}

bool Dflash2Drafter::set_tap_dev_ptrs(const float* const* tap_ptrs, int n_taps, int64_t row_stride, std::string& err) {
    if (n_taps <= 0 || n_taps != (int) taps_.size() || tap_ptrs == nullptr || row_stride < N_) {
        err = "dflash2: invalid set_tap_dev_ptrs arguments";
        return false;
    }
    const OnDevice on_device(device_);
    if (d_tap_ptrs_ == nullptr || n_tap_ptrs_ != n_taps) {
        if (d_tap_ptrs_) { cudaFree(const_cast<float**>(d_tap_ptrs_)); d_tap_ptrs_ = nullptr; }
        if (cudaMalloc((void**) &d_tap_ptrs_, (size_t) n_taps * sizeof(const float*)) != cudaSuccess) {
            d_tap_ptrs_ = nullptr;
            err = std::string("dflash2: set_tap_dev_ptrs alloc failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (cudaMemcpyAsync(const_cast<float**>(d_tap_ptrs_), tap_ptrs, (size_t) n_taps * sizeof(const float*), cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
        cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("dflash2: set_tap_dev_ptrs copy failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    n_tap_ptrs_ = n_taps;
    tap_ptr_stride_ = row_stride;
    return true;
}

void Dflash2Drafter::clear_tap_dev_ptrs() {
    if (device_ >= 0 && d_tap_ptrs_ != nullptr) {
        const OnDevice on_device(device_);
        cudaFree(const_cast<float**>(d_tap_ptrs_));
    }
    d_tap_ptrs_ = nullptr;
    n_tap_ptrs_ = 0;
    tap_ptr_stride_ = 0;
}

bool Dflash2Drafter::gather_tap_dev_ptrs(int n_rows, int dst_row0, cudaStream_t wait_stream, std::string& err) {
    if (d_tap_ptrs_ == nullptr || n_tap_ptrs_ <= 0) {
        err = "dflash2: gather_tap_dev_ptrs called without registered pointers";
        return false;
    }
    const int cap = std::max({kRows, 16, kernels::kWindowMaxT});
    if (n_rows <= 0) return true;
    if (dst_row0 < 0 || dst_row0 + n_rows > cap) {
        err = "dflash2: gather_tap_dev_ptrs row range out of bounds";
        return false;
    }
    const OnDevice on_device(device_);
    if (wait_stream != nullptr && wait_stream != cs_) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventRecord(ev, wait_stream) != cudaSuccess ||
            cudaStreamWaitEvent(cs_, ev, 0) != cudaSuccess) {
            if (ev) cudaEventDestroy(ev);
            err = std::string("dflash2: gather_tap_dev_ptrs wait failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        cudaEventDestroy(ev);
    }
    try {
        kernels::df2_gather_tap_ptrs(d_tap_ptrs_, n_tap_ptrs_, tap_ptr_stride_, n_rows, N_, landing_, dst_row0, cs_);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::ctx_append(const float* taps_dev, int64_t n, int64_t pos0, std::string& err, cudaEvent_t ready_ev) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (n <= 0) return true;
    if (!context_wait(err)) return false;
    const OnDevice on_device(device_);
    if (ready_ev != nullptr && cudaStreamWaitEvent(cs_, ready_ev, 0) != cudaSuccess) {
        err = std::string("dflash2: ctx_append wait event failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return n <= kRows ? context_async(taps_dev, n, pos0, err) : context(taps_dev, n, pos0, err);
}

bool Dflash2Drafter::step_from_dev(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs,
                                   std::string& err, cudaEvent_t ready_ev) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (!context_wait(err)) return false;
    const OnDevice on_device(device_);
    if (ready_ev != nullptr && cudaStreamWaitEvent(cs_, ready_ev, 0) != cudaSuccess) {
        err = std::string("dflash2: step_from_dev wait event failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const float* src = taps_dev;
    if (src == nullptr && n_new > 0) {
        if (!gather_tap_dev_ptrs(n_new, 0, nullptr, err)) return false;
        src = landing_;
    }
    return draft(src, n_new, pos0, anchor, drafts, probs, err);
}

bool Dflash2Drafter::draft_block_launch(int64_t anchor_pos, int32_t anchor, std::string& err) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (!context_wait(err)) return false;
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    const int wslot = hsel_dbuf_ ? write_hsel_slot_ : 0;
    if (!prof_ && !exec_slot_[wslot][0]) {
        for (int i = 0; i < 8; ++i) { h_meta_[i] = (int32_t) (anchor_pos + i); h_meta_[8 + i] = (int32_t) (anchor_pos + i); }
        if (!capture_slot(wslot, 0, landing_, err)) return false;
    }
    for (int i = 0; i < 8; ++i) { h_meta_[i] = (int32_t) anchor_pos; h_meta_[8 + i] = (int32_t) (anchor_pos + i); }
    h_meta_[16] = anchor;
    h_meta_[17] = (int32_t) anchor_pos;
    h_meta_[18] = epoch_;
    h_meta_[24] = anchor;
    for (int i = 1; i < 8; ++i) h_meta_[24 + i] = mask_token_;
    for (int i = 0; i < kDrafts; ++i) { ((volatile int32_t*) h_out_)[i] = -1; }
    if (h_sent_ != nullptr) ((volatile int32_t*) h_sent_)[0] = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (timing_) cudaEventRecord(ev_a_, cs_);
    if (prof_) {
        cudaStreamSynchronize(cs_);
        for (cudaEvent_t e : prof_->ev) cudaEventDestroy(e);
        prof_->ev.clear();
        prof_->name.clear();
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        stamp("start");
        if (!record_block(cs_, err, true, wslot)) return false;
        prof_collect();
    } else if (cudaGraphLaunch(exec_slot_[wslot][0], cs_) != cudaSuccess) {
        err = std::string("dflash2 draft_block: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (timing_) cudaEventRecord(ev_b_, cs_);
    (void) cudaStreamQuery(cs_);
    launch_t0_ = t0;
    launch_flush_t0_ = Clock::now();
    launch_n_ = 0;
    launch_pos0_ = anchor_pos;
    launched_ = true;
    return true;
}

bool Dflash2Drafter::draft(const float* taps, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err) {
    return draft_launch(taps, n_new, pos0, anchor, err) && draft_finish(drafts, probs, err);
}

bool Dflash2Drafter::draft_launch(const float* taps, int n_new, int64_t pos0, int32_t anchor, std::string& err) {
    if (n_new == 0) return draft_block_launch(pos0, anchor, err);
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (!context_wait(err)) return false;
    if (n_new < 1) { err = "dflash2: draft rows out of range"; return false; }
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    const bool wide = n_new > kRows;
    if (wide) {
        // Wide commit (e.g. --lookup-max-t 12/16 accepting > kRows tokens): flush all n_new context rows into
        // the KV ring + ring log first, then launch block-only exec_slot_[wslot][0] (or exec_tree_[0]).
        if (!context(taps, n_new, pos0, err)) return false;
    } else if (graph_taps_ != nullptr && graph_taps_ != taps) {
        err = "dflash2: the taps buffer moved after capture";
        return false;
    }
    const int g_idx = wide ? 0 : n_new;
    const int wslot = (hsel_dbuf_ && !tree_mode_) ? write_hsel_slot_ : 0;
    cudaGraphExec_t& ex = tree_mode_ ? exec_tree_[g_idx] : exec_slot_[wslot][g_idx];
    if (!prof_ && !ex) {
        // the staging must hold valid positions while the capture runs the (empty) kernels' parameter checks
        for (int i = 0; i < 8; ++i) { h_meta_[i] = (int32_t) (pos0 + i); h_meta_[8 + i] = (int32_t) (pos0 + n_new + i); }
        if (!capture_slot(wslot, g_idx, taps, err)) return false;
        if (!wide) graph_taps_ = taps;
    }
    const int64_t s = pos0 + n_new;
    for (int i = 0; i < 8; ++i) { h_meta_[i] = (int32_t) (pos0 + std::min(i, n_new - 1)); h_meta_[8 + i] = (int32_t) (s + i); }
    h_meta_[16] = anchor;
    h_meta_[18] = epoch_;
    h_meta_[17] = (int32_t) s;
    h_meta_[24] = anchor;
    for (int i = 1; i < 8; ++i) h_meta_[24 + i] = mask_token_;
    for (int i = 0; i < kDrafts; ++i) { ((volatile int32_t*) h_out_)[i] = -1; }
    if (h_sent_ != nullptr) ((volatile int32_t*) h_sent_)[0] = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!wide) log_stage(pos0, n_new);
    if (timing_) cudaEventRecord(ev_a_, cs_);
    if (prof_) {   // the same round without its graph, an event after every stage
        cudaStreamSynchronize(cs_);
        for (cudaEvent_t e : prof_->ev) cudaEventDestroy(e);   // the stamps of context() calls are not a round
        prof_->ev.clear();
        prof_->name.clear();
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        stamp("start");
        if ((!wide && !record_context(taps, n_new, cs_, err)) || !record_block(cs_, err, true, wslot)) return false;
        prof_collect();
    } else
    if (cudaGraphLaunch(ex, cs_) != cudaSuccess) { err = std::string("dflash2 draft: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    if (timing_) cudaEventRecord(ev_b_, cs_);
    (void) cudaStreamQuery(cs_);
    launch_t0_ = t0;
    launch_flush_t0_ = Clock::now();
    launch_n_ = n_new;
    launch_pos0_ = pos0;
    launched_ = true;
    return true;
}

int Dflash2Drafter::draft_poll(std::string& err) {
    if (!launched_) return 1;
    if (h_sent_ != nullptr) {
        if (((const volatile int32_t*) h_sent_)[0] == 1) {
            std::atomic_thread_fence(std::memory_order_acquire);
            return 1;
        }
        const double flush_ms = wddm_flush_ms();
        if (ms_since(launch_flush_t0_) <= flush_ms) return 0;
        const OnDevice on_device(device_);
        const cudaError_t q = cudaStreamQuery(cs_);
        if (q == cudaErrorNotReady) {
            launch_flush_t0_ = Clock::now();
            return 0;
        }
        if (q != cudaSuccess) {
            launched_ = false;
            err = std::string("dflash2 draft: ") + cudaGetErrorString(q);
            return -1;
        }
        return 1;
    }
    const double flush_ms = wddm_flush_ms();
    const int idx = std::max(0, ndraft_ - 1);
    const int32_t last_tok = (h_out_ != nullptr) ? ((const volatile int32_t*) h_out_)[idx] : 0;
    if (last_tok < 0 && ms_since(launch_flush_t0_) <= flush_ms) return 0;
    const OnDevice on_device(device_);
    const cudaError_t q = cudaStreamQuery(cs_);
    if (q == cudaErrorNotReady) {
        if (last_tok < 0) launch_flush_t0_ = Clock::now();
        return 0;
    }
    if (q != cudaSuccess) {
        launched_ = false;
        err = std::string("dflash2 draft: ") + cudaGetErrorString(q);
        return -1;
    }
    return 1;
}

bool Dflash2Drafter::draft_finish(int32_t* drafts, float* probs, std::string& err,
                                  int32_t* alt_drafts, float* alt_probs) {
    if (!launched_) { err = "dflash2: draft_finish without draft_launch"; return false; }
    launched_ = false;
    const int n_new = launch_n_;
    const int64_t pos0 = launch_pos0_, s = pos0 + n_new;
    const Clock::time_point t0 = launch_t0_;
    const bool need_log_sync = log_on_ && (pend_pos0_ >= 0) && (m_logq_ == nullptr || m_logd_ == nullptr);
    const bool sentinel_done = !timing_ && !need_log_sync && h_sent_ != nullptr &&
                               ((const volatile int32_t*) h_sent_)[0] == 1;
    if (sentinel_done) {
        std::atomic_thread_fence(std::memory_order_acquire);
    } else {
        const OnDevice on_device(device_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2 draft: ") + cudaGetErrorString(cudaGetLastError()); return false; }
        if (timing_) {
            float ms = 0;
            if (cudaEventElapsedTime(&ms, ev_a_, ev_b_) == cudaSuccess) ms_gpu += ms;
        }
    }
    log_flush();
    for (int i = 0; i < kDrafts; ++i) {
        const bool made = i < ndraft_;
        drafts[i] = made ? ((volatile int32_t*) h_out_)[i] : 0;
        if (probs) probs[i] = made ? ((volatile float*) hp_out_)[i] : 0.0f;
        if (alt_drafts && alt_probs) {
            const bool copy_alt = made && alt_export_on_ && h_alt_tok_ != nullptr && h_alt_prob_ != nullptr;
            for (int k = 0; k < 3; ++k) {
                alt_drafts[i * 3 + k] = copy_alt ? ((volatile int32_t*) h_alt_tok_)[i * 3 + k] : -1;
                alt_probs[i * 3 + k] = copy_alt ? ((volatile float*) h_alt_prob_)[i * 3 + k] : 0.0f;
            }
        }
    }
    have_ctx_ = std::max<int64_t>(have_ctx_, s);
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n_new);
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

void Dflash2Drafter::set_hsel_write_slot(int slot) noexcept {
    if (!hsel_dbuf_) return;
    write_hsel_slot_ = slot & 1;
}

void Dflash2Drafter::commit_hsel_slot(int slot) noexcept {
    if (!hsel_dbuf_) return;
    active_hsel_slot_ = slot & 1;
}

bool Dflash2Drafter::cpu_rewalk_run(int rslot, int row0, int n_steps, int32_t anchor, int32_t* out_tok, float* out_prob, std::string& err) const {
    if (!pred_cb_host_ || !succ_cb_host_ || !h_rw_hsel_[rslot] || !h_rw_topval_[rslot] || !h_rw_toptok_[rslot]) {
        err = "dflash2: select_rewalk missing cpu rewalk staging";
        return false;
    }
    if (rank_ != 256) {
        err = "dflash2: select_rewalk requires rank == 256";
        return false;
    }
    const uint8_t* pred_raw = pred_cb_host_->data();
    const uint8_t* succ_raw = succ_cb_host_->data();
    const uint16_t* pred_bf16 = reinterpret_cast<const uint16_t*>(pred_raw);
    const uint16_t* succ_bf16 = reinterpret_cast<const uint16_t*>(succ_raw);
    const bool q4 = pred_cb_q4_;
    const size_t q4_row_bytes = static_cast<size_t>(rank_ / 32 * 18);
    int32_t prev = anchor;
    float vp[256];
    for (int step = 0; step < n_steps; ++step) {
        if (prev < 0 || prev >= vocab_) {
            err = "dflash2: cpu_rewalk prev token out of vocabulary";
            return false;
        }
        const int r = row0 + step;
        const float* hp = h_rw_hsel_[rslot] + static_cast<size_t>(r) * static_cast<size_t>(rank_);
        const float* unary = h_rw_topval_[rslot] + static_cast<size_t>(r) * kernels::kDf2TopK;
        const int32_t* tok = h_rw_toptok_[rslot] + static_cast<size_t>(r) * kernels::kDf2TopK;
        if (q4) {
            const uint8_t* prow = pred_raw + static_cast<size_t>(prev) * q4_row_bytes;
            for (int t = 0; t < rank_; ++t) vp[t] = df2_q4_0_row_at_cpu(prow, t) * hp[t];
        } else {
            const uint16_t* prow = pred_bf16 + static_cast<size_t>(prev) * static_cast<size_t>(rank_);
            for (int t = 0; t < rank_; ++t) vp[t] = df2_bf16_to_fp32_cpu(prow[t]) * hp[t];
        }
        float sc[kernels::kDf2TopK];
        for (int j = 0; j < kernels::kDf2TopK; ++j) {
            const int32_t t = tok[j];
            if (t < 0 || t >= vocab_) {
                err = "dflash2: cpu_rewalk candidate token out of vocabulary";
                return false;
            }
            float lane_acc[32];
            if (q4) {
                const uint8_t* srow = succ_raw + static_cast<size_t>(t) * q4_row_bytes;
                for (int lane = 0; lane < 32; ++lane) {
                    float a = 0.0f;
                    for (int e = 0; e < 8; ++e) a = std::fmaf(df2_q4_0_row_at_cpu(srow, lane * 8 + e), vp[lane * 8 + e], a);
                    lane_acc[lane] = a;
                }
            } else {
                const uint16_t* srow = succ_bf16 + static_cast<size_t>(t) * static_cast<size_t>(rank_);
                for (int lane = 0; lane < 32; ++lane) {
                    float a = 0.0f;
                    for (int e = 0; e < 8; ++e) a = std::fmaf(df2_bf16_to_fp32_cpu(srow[lane * 8 + e]), vp[lane * 8 + e], a);
                    lane_acc[lane] = a;
                }
            }
            for (int s = 0; s < 16; ++s) lane_acc[s] += lane_acc[s + 16];
            for (int s = 0; s < 8; ++s) lane_acc[s] += lane_acc[s + 8];
            for (int s = 0; s < 4; ++s) lane_acc[s] += lane_acc[s + 4];
            for (int s = 0; s < 2; ++s) lane_acc[s] += lane_acc[s + 2];
            sc[j] = unary[j] + (lane_acc[0] + lane_acc[1]);
        }
        int bj = 0;
        float bv = sc[0];
        for (int j = 1; j < kernels::kDf2TopK; ++j) {
            if (sc[j] > bv) { bv = sc[j]; bj = j; }
        }
        float z = 0.0f;
        for (int j = 0; j < kernels::kDf2TopK; ++j) z += std::exp2f(0x1.715476p+0f * (sc[j] - bv));
        const int32_t pick = tok[bj];
        if (out_prob) out_prob[step] = 1.0f / z;
        out_tok[step] = pick;
        prev = pick;
    }
    return true;
}

bool Dflash2Drafter::audit_topk_at(int row, int32_t anchor, int k_out, int32_t* out_toks, float* out_probs) const {
    if (!bound_ || head_off_ || !cpu_rewalk_ || row < 0 || row >= kDrafts || row >= ndraft_ || k_out <= 0 ||
        anchor < 0 || anchor >= vocab_ || rank_ != 256 || out_toks == nullptr || out_probs == nullptr) {
        return false;
    }
    const int rslot = hsel_dbuf_ ? active_hsel_slot_ : 0;
    const bool concur = launched_ && hsel_dbuf_ && (write_hsel_slot_ != rslot);
    if (launched_ && !concur) return false;
    if (!pred_cb_host_ || !succ_cb_host_ || !h_rw_hsel_[rslot] || !h_rw_topval_[rslot] || !h_rw_toptok_[rslot]) {
        return false;
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint8_t* pred_raw = pred_cb_host_->data();
    const uint8_t* succ_raw = succ_cb_host_->data();
    const uint16_t* pred_bf16 = reinterpret_cast<const uint16_t*>(pred_raw);
    const uint16_t* succ_bf16 = reinterpret_cast<const uint16_t*>(succ_raw);
    const bool q4 = pred_cb_q4_;
    const size_t q4_row_bytes = static_cast<size_t>(rank_ / 32 * 18);
    const float* hp = h_rw_hsel_[rslot] + static_cast<size_t>(row) * static_cast<size_t>(rank_);
    const float* unary = h_rw_topval_[rslot] + static_cast<size_t>(row) * kernels::kDf2TopK;
    const int32_t* tok = h_rw_toptok_[rslot] + static_cast<size_t>(row) * kernels::kDf2TopK;
    float vp[256];
    if (q4) {
        const uint8_t* prow = pred_raw + static_cast<size_t>(anchor) * q4_row_bytes;
        for (int t = 0; t < rank_; ++t) vp[t] = df2_q4_0_row_at_cpu(prow, t) * hp[t];
    } else {
        const uint16_t* prow = pred_bf16 + static_cast<size_t>(anchor) * static_cast<size_t>(rank_);
        for (int t = 0; t < rank_; ++t) vp[t] = df2_bf16_to_fp32_cpu(prow[t]) * hp[t];
    }
    float sc[kernels::kDf2TopK];
    for (int j = 0; j < kernels::kDf2TopK; ++j) {
        const int32_t t = tok[j];
        if (t < 0 || t >= vocab_) return false;
        float lane_acc[32];
        if (q4) {
            const uint8_t* srow = succ_raw + static_cast<size_t>(t) * q4_row_bytes;
            for (int lane = 0; lane < 32; ++lane) {
                float a = 0.0f;
                for (int e = 0; e < 8; ++e) a = std::fmaf(df2_q4_0_row_at_cpu(srow, lane * 8 + e), vp[lane * 8 + e], a);
                lane_acc[lane] = a;
            }
        } else {
            const uint16_t* srow = succ_bf16 + static_cast<size_t>(t) * static_cast<size_t>(rank_);
            for (int lane = 0; lane < 32; ++lane) {
                float a = 0.0f;
                for (int e = 0; e < 8; ++e) a = std::fmaf(df2_bf16_to_fp32_cpu(srow[lane * 8 + e]), vp[lane * 8 + e], a);
                lane_acc[lane] = a;
            }
        }
        for (int s = 0; s < 16; ++s) lane_acc[s] += lane_acc[s + 16];
        for (int s = 0; s < 8; ++s) lane_acc[s] += lane_acc[s + 8];
        for (int s = 0; s < 4; ++s) lane_acc[s] += lane_acc[s + 4];
        for (int s = 0; s < 2; ++s) lane_acc[s] += lane_acc[s + 2];
        sc[j] = unary[j] + (lane_acc[0] + lane_acc[1]);
    }
    int ord[kernels::kDf2TopK];
    std::iota(ord, ord + kernels::kDf2TopK, 0);
    std::sort(ord, ord + kernels::kDf2TopK, [&](int a, int b) {
        return sc[a] > sc[b];
    });
    const float bv = sc[ord[0]];
    float z = 0.0f;
    for (int j = 0; j < kernels::kDf2TopK; ++j) z += std::exp2f(0x1.715476p+0f * (sc[j] - bv));
    const int n = std::min<int>(k_out, kernels::kDf2TopK);
    for (int i = 0; i < n; ++i) {
        out_toks[i] = tok[ord[i]];
        out_probs[i] = std::exp2f(0x1.715476p+0f * (sc[ord[i]] - bv)) / z;
    }
    return true;
}

bool Dflash2Drafter::select_rewalk(int row0, int n_steps, int32_t anchor, int32_t* out_tok, float* out_prob, std::string& err) {
    if (!bound_) { err = "dflash2: select_rewalk called before bind"; return false; }
    const int rslot = hsel_dbuf_ ? active_hsel_slot_ : 0;
    const bool concur = launched_ && hsel_dbuf_ && (write_hsel_slot_ != rslot);
    if (launched_ && !concur) { err = "dflash2: select_rewalk called while draft is in flight"; return false; }
    if (head_off_) { err = "dflash2: select_rewalk requires head enabled"; return false; }
    if (row0 < 0 || n_steps <= 0 || row0 + n_steps > kDrafts || row0 + n_steps > ndraft_) {
        err = "dflash2: select_rewalk range out of bounds";
        return false;
    }
    if (anchor < 0 || anchor >= vocab_) {
        err = "dflash2: select_rewalk anchor out of vocabulary";
        return false;
    }
    if (out_tok == nullptr) {
        err = "dflash2: select_rewalk null output";
        return false;
    }
    if (cpu_rewalk_) {
        std::atomic_thread_fence(std::memory_order_acquire);
        return cpu_rewalk_run(rslot, row0, n_steps, anchor, out_tok, out_prob, err);
    }
    const float* s_hsel = hsel_buf_[rslot];
    const float* s_topval = topval_buf_[rslot];
    const int32_t* s_toptok = toptok_buf_[rslot];
    cudaStream_t rw_cs = concur ? cs_rw_ : cs_;
    int32_t* d_tok = concur ? rw_out_tok_ : out_tok_;
    float* d_prob = concur ? rw_out_prob_ : out_prob_;
    const int32_t* h_tok = concur ? h_rw_out_ : h_out_;
    const float* h_prob = concur ? hp_rw_out_ : hp_out_;
    if (!s_hsel || !s_topval || !s_toptok || !d_tok || !d_prob || !h_tok || !h_prob || !rw_cs) {
        err = "dflash2: select_rewalk missing device buffers";
        return false;
    }
    const OnDevice on_device(device_);
    try {
        const Tensor& pred = find("candidate_selector.predecessor_codebook");
        const Tensor& succ = find("candidate_selector.successor_codebook");
        kernels::df2_select_rewalk(
            s_hsel + (size_t) row0 * (size_t) rank_,
            s_topval + (size_t) row0 * kernels::kDf2TopK,
            s_toptok + (size_t) row0 * kernels::kDf2TopK,
            reinterpret_cast<const uint16_t*>(blob_ + pred.off),
            reinterpret_cast<const uint16_t*>(blob_ + succ.off),
            rank_, n_steps, anchor, d_tok, d_prob, rw_cs, pred.dtype == "q4_0");
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (cudaStreamSynchronize(rw_cs) != cudaSuccess) {
        err = std::string("dflash2: select_rewalk sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    for (int i = 0; i < n_steps; ++i) {
        out_tok[i] = ((const volatile int32_t*) h_tok)[i];
        if (out_prob) out_prob[i] = ((const volatile float*) h_prob)[i];
    }
    return true;
}

bool Dflash2Drafter::run_v411_selftests(std::string& err) {
    const bool test_conv = df2_conv_1launch_env();
    const bool test_tail = df2_tail_fuse_env();
    const bool test_attn = df2_attn_v5_f16kv_env();
    const bool test_gemm = df2_q4_repack_v4_env();
    const bool test_swiglu = df2_swiglu_fuse_v5_env();
    const bool test_cpu_rw = cpu_rewalk_;
    if (!test_conv && !test_tail && !test_attn && !test_gemm && !test_swiglu && !test_cpu_rw) return true;

    const OnDevice on_device(device_);
    auto h2d = [&](void* dst, const void* src, size_t bytes, const char* what) -> bool {
        if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            err = std::string("dflash2 selftest upload ") + what + ": " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        return true;
    };
    auto d2h = [&](void* dst, const void* src, size_t bytes, const char* what) -> bool {
        if (cudaStreamSynchronize(cs_) != cudaSuccess || cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = std::string("dflash2 selftest readback ") + what + ": " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        return true;
    };
    auto fill_f32 = [](std::vector<float>& v, size_t n, int seed) {
        v.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const int m = static_cast<int>((i * 131u + static_cast<size_t>(seed) * 17u) % 257u) - 128;
            v[i] = static_cast<float>(m) * 0.015625f;
        }
    };

    try {
        const int B = kRows;
        const size_t xq_bytes_max = (size_t) B * (size_t) std::max({N_, NH_ * HD_, I_});
        const size_t xd_floats_max = xq_bytes_max / 32;

        if ((test_conv || test_tail) && N_ == 2048 && group_ == 16 && L_ > 0) {
            const std::string p_last = "layers." + std::to_string(L_ - 1) + ".";
            const float* base_ptr = f32(p_last + "mlp_conv.base_kernel") + 2 * N_;
            const float* gamma_ptr = f32("norm.weight");
            std::vector<float> h_mlp, h_dyn, h_h0;
            fill_f32(h_mlp, (size_t) B * N_, 11);
            fill_f32(h_dyn, (size_t) B * conv_stride(), 23);
            fill_f32(h_h0, (size_t) B * N_, 37);
            const size_t c_xq_bytes = (size_t) B * (size_t) N_;
            const size_t c_xd_bytes = (size_t) B * (size_t) (N_ / 32) * sizeof(float);

            if (test_conv) {
                if (!h2d(mlp_, h_mlp.data(), h_mlp.size() * 4, "conv mlp") ||
                    !h2d(dyn_, h_dyn.data(), h_dyn.size() * 4, "conv dyn") ||
                    !h2d(h_, h_h0.data(), h_h0.size() * 4, "conv h0")) return false;
                kernels::df2_conv_rms_quant_baseline_ex(mlp_, dyn_ + conv_stride() / 2, conv_stride(), base_ptr, h_, gamma_ptr, fn_, B, N_, group_, eps_, xqp_, xdp_, false, cs_);
                std::vector<uint8_t> ref_h(h_h0.size() * 4), ref_fn(h_h0.size() * 4), ref_xq(c_xq_bytes), ref_xd(c_xd_bytes);
                if (!d2h(ref_h.data(), h_, ref_h.size(), "conv ref h") ||
                    !d2h(ref_fn.data(), fn_, ref_fn.size(), "conv ref fn") ||
                    !d2h(ref_xq.data(), xqp_, ref_xq.size(), "conv ref xq") ||
                    !d2h(ref_xd.data(), xdp_, ref_xd.size(), "conv ref xd")) return false;

                if (!h2d(h_, h_h0.data(), h_h0.size() * 4, "conv h1")) return false;
                kernels::df2_conv_rms_quant_ex(mlp_, dyn_ + conv_stride() / 2, conv_stride(), base_ptr, h_, gamma_ptr, fn_, B, N_, group_, eps_, xqp_, xdp_, false, cs_);
                std::vector<uint8_t> got_h(ref_h.size()), got_fn(ref_fn.size()), got_xq(ref_xq.size()), got_xd(ref_xd.size());
                if (!d2h(got_h.data(), h_, got_h.size(), "conv got h") ||
                    !d2h(got_fn.data(), fn_, got_fn.size(), "conv got fn") ||
                    !d2h(got_xq.data(), xqp_, got_xq.size(), "conv got xq") ||
                    !d2h(got_xd.data(), xdp_, got_xd.size(), "conv got xd")) return false;
                if (ref_h != got_h || ref_fn != got_fn || ref_xq != got_xq || ref_xd != got_xd) {
                    err = "dflash2 selftest STRATA_DF2_CONV_1LAUNCH=1 FAILED (non-zero diff)";
                    return false;
                }
                std::fprintf(stderr, "strata dflash2[dev=%d]: STRATA_DF2_CONV_1LAUNCH=1 selftest (rows=%d H=%d) 0-diff PASS\n", device_, B, N_);
            }

            if (test_tail) {
                if (!h2d(mlp_, h_mlp.data(), h_mlp.size() * 4, "tail mlp") ||
                    !h2d(dyn_, h_dyn.data(), h_dyn.size() * 4, "tail dyn") ||
                    !h2d(h_, h_h0.data(), h_h0.size() * 4, "tail h0")) return false;
                const size_t q81_bytes = kernels::native_q8_1_bytes(N_, ndraft_);
                cudaMemsetAsync(xq_, 0, q81_bytes, cs_);
                kernels::df2_conv_rms_quant_baseline_ex(mlp_, dyn_ + conv_stride() / 2, conv_stride(), base_ptr, h_, gamma_ptr, fn_, B, N_, group_, eps_, xqp_, xdp_, false, cs_);
                kernels::native_quantize_q8_1(fn_ + N_, xq_, N_, ndraft_, cs_);
                std::vector<uint8_t> ref_fn(h_h0.size() * 4), ref_xq(c_xq_bytes), ref_xd(c_xd_bytes), ref_q81(q81_bytes);
                if (!d2h(ref_fn.data(), fn_, ref_fn.size(), "tail ref fn") ||
                    !d2h(ref_xq.data(), xqp_, ref_xq.size(), "tail ref xq") ||
                    !d2h(ref_xd.data(), xdp_, ref_xd.size(), "tail ref xd") ||
                    !d2h(ref_q81.data(), xq_, ref_q81.size(), "tail ref q81")) return false;

                if (!h2d(h_, h_h0.data(), h_h0.size() * 4, "tail h1")) return false;
                cudaMemsetAsync(xq_, 0, q81_bytes, cs_);
                kernels::df2_conv_rms_quant_head_q81_ex(mlp_, dyn_ + conv_stride() / 2, conv_stride(), base_ptr, h_, gamma_ptr, fn_, B, N_, group_, eps_, xqp_, xdp_, false, xq_, ndraft_, cs_);
                std::vector<uint8_t> got_fn(ref_fn.size()), got_xq(ref_xq.size()), got_xd(ref_xd.size()), got_q81(q81_bytes);
                if (!d2h(got_fn.data(), fn_, got_fn.size(), "tail got fn") ||
                    !d2h(got_xq.data(), xqp_, got_xq.size(), "tail got xq") ||
                    !d2h(got_xd.data(), xdp_, got_xd.size(), "tail got xd") ||
                    !d2h(got_q81.data(), xq_, got_q81.size(), "tail got q81")) return false;
                if (ref_fn != got_fn || ref_xq != got_xq || ref_xd != got_xd || ref_q81 != got_q81) {
                    err = "dflash2 selftest STRATA_DF2_TAIL_FUSE=1 head_q81 FAILED (non-zero diff)";
                    return false;
                }
            }
        }

        if (test_tail || test_cpu_rw) {
            std::vector<float> h_hsel, h_topval((size_t) ndraft_ * kernels::kDf2TopK);
            std::vector<int32_t> h_toptok((size_t) ndraft_ * kernels::kDf2TopK);
            fill_f32(h_hsel, (size_t) ndraft_ * (size_t) rank_, 53);
            const int32_t max_v = static_cast<int32_t>(std::max<int64_t>(1, vocab_));
            for (int r = 0; r < ndraft_; ++r) {
                for (int j = 0; j < kernels::kDf2TopK; ++j) {
                    h_topval[(size_t) r * kernels::kDf2TopK + j] = -0.25f * static_cast<float>(j) + 0.05f * static_cast<float>((r + j) % 5);
                    h_toptok[(size_t) r * kernels::kDf2TopK + j] = static_cast<int32_t>(((r * 37 + j * 13 + 3) % std::min<int32_t>(max_v, 1024)));
                }
            }
            const int32_t anchor = static_cast<int32_t>(1 % max_v);
            h_meta_[16] = anchor;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
            if (!h2d(hsel_buf_[0], h_hsel.data(), h_hsel.size() * 4, "sel hsel") ||
                !h2d(topval_buf_[0], h_topval.data(), h_topval.size() * 4, "sel topval") ||
                !h2d(toptok_buf_[0], h_toptok.data(), h_toptok.size() * 4, "sel toptok")) return false;
            const Tensor& pred = find("candidate_selector.predecessor_codebook");
            const Tensor& succ = find("candidate_selector.successor_codebook");
            const auto* p_ptr = reinterpret_cast<const uint16_t*>(blob_ + pred.off);
            const auto* s_ptr = reinterpret_cast<const uint16_t*>(blob_ + succ.off);
            const bool cb_q4 = (pred.dtype == "q4_0");

            if (test_tail) {
                ((volatile int32_t*) h_sent_)[0] = 0;
                kernels::df2_select(hsel_buf_[0], topval_buf_[0], toptok_buf_[0], p_ptr, s_ptr, rank_, ndraft_, d_meta_ + 16, out_tok_, out_prob_, cs_, cb_q4);
                kernels::df2_write_sentinel(m_sent_, 1, cs_);
                if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = "dflash2 selftest tail ref sync"; return false; }
                std::vector<int32_t> ref_tok((size_t) ndraft_);
                std::vector<float> ref_prob((size_t) ndraft_);
                for (int i = 0; i < ndraft_; ++i) { ref_tok[i] = h_out_[i]; ref_prob[i] = hp_out_[i]; }

                ((volatile int32_t*) h_sent_)[0] = 0;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                kernels::df2_select_ex(hsel_buf_[0], topval_buf_[0], toptok_buf_[0], p_ptr, s_ptr, rank_, ndraft_, d_meta_ + 16, out_tok_, out_prob_,
                                       m_sent_, nullptr, nullptr, nullptr, cs_, cb_q4);
                if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = "dflash2 selftest tail fused sync"; return false; }
                if (((const volatile int32_t*) h_sent_)[0] != 1) {
                    err = "dflash2 selftest STRATA_DF2_TAIL_FUSE=1 sentinel not set";
                    return false;
                }
                for (int i = 0; i < ndraft_; ++i) {
                    if (h_out_[i] != ref_tok[i] || std::memcmp(&hp_out_[i], &ref_prob[i], sizeof(float)) != 0) {
                        err = "dflash2 selftest STRATA_DF2_TAIL_FUSE=1 select output mismatch";
                        return false;
                    }
                }
                std::fprintf(stderr, "strata dflash2[dev=%d]: STRATA_DF2_TAIL_FUSE=1 selftest (head_q81+sentinel ndraft=%d) 0-diff PASS\n", device_, ndraft_);
            }

            if (test_cpu_rw) {
                ((volatile int32_t*) h_sent_)[0] = 0;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                kernels::df2_select_ex(hsel_buf_[0], topval_buf_[0], toptok_buf_[0], p_ptr, s_ptr, rank_, ndraft_, d_meta_ + 16, out_tok_, out_prob_,
                                       m_sent_, m_rw_hsel_[0], m_rw_topval_[0], m_rw_toptok_[0], cs_, cb_q4);
                if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = "dflash2 selftest cpu_rewalk sync"; return false; }
                std::atomic_thread_fence(std::memory_order_acquire);
                if (std::memcmp(h_rw_hsel_[0], h_hsel.data(), h_hsel.size() * 4) != 0 ||
                    std::memcmp(h_rw_topval_[0], h_topval.data(), h_topval.size() * 4) != 0 ||
                    std::memcmp(h_rw_toptok_[0], h_toptok.data(), h_toptok.size() * 4) != 0) {
                    err = "dflash2 selftest STRATA_DF2_CPU_REWALK=1 mapped copy mismatch";
                    return false;
                }
                std::vector<int32_t> cpu_tok((size_t) ndraft_);
                std::vector<float> cpu_prob((size_t) ndraft_);
                if (!cpu_rewalk_run(0, 0, ndraft_, anchor, cpu_tok.data(), cpu_prob.data(), err)) return false;
                float max_pdiff = 0.0f;
                for (int i = 0; i < ndraft_; ++i) {
                    if (cpu_tok[i] != h_out_[i]) {
                        err = "dflash2 selftest STRATA_DF2_CPU_REWALK=1 token mismatch";
                        return false;
                    }
                    max_pdiff = std::max(max_pdiff, std::fabs(cpu_prob[i] - hp_out_[i]));
                }
                if (ndraft_ >= 3) {
                    const int row0 = 2, n_sub = ndraft_ - row0;
                    const int32_t anchor2 = static_cast<int32_t>(3 % max_v);
                    kernels::df2_select_rewalk(hsel_buf_[0] + (size_t) row0 * rank_, topval_buf_[0] + (size_t) row0 * kernels::kDf2TopK,
                                               toptok_buf_[0] + (size_t) row0 * kernels::kDf2TopK, p_ptr, s_ptr, rank_, n_sub, anchor2, out_tok_, out_prob_, cs_, cb_q4);
                    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = "dflash2 selftest cpu_rewalk partial sync"; return false; }
                    std::atomic_thread_fence(std::memory_order_acquire);
                    if (!cpu_rewalk_run(0, row0, n_sub, anchor2, cpu_tok.data(), cpu_prob.data(), err)) return false;
                    for (int i = 0; i < n_sub; ++i) {
                        if (cpu_tok[i] != h_out_[i]) {
                            err = "dflash2 selftest STRATA_DF2_CPU_REWALK=1 partial rewalk token mismatch";
                            return false;
                        }
                        max_pdiff = std::max(max_pdiff, std::fabs(cpu_prob[i] - hp_out_[i]));
                    }
                }
                if (max_pdiff > 1e-5f) {
                    err = "dflash2 selftest STRATA_DF2_CPU_REWALK=1 prob diff exceeded 1e-5";
                    return false;
                }
                std::fprintf(stderr, "strata dflash2[dev=%d]: STRATA_DF2_CPU_REWALK=1 selftest (tok=0-diff prob_max_diff=%.2e) 0-diff PASS\n",
                             device_, static_cast<double>(max_pdiff));
            }
        }

        if (test_attn && half_kv_) {
            std::vector<float> h_q, h_kb, h_vb;
            fill_f32(h_q, (size_t) B * NH_ * HD_, 71);
            fill_f32(h_kb, (size_t) B * NKV_ * HD_, 83);
            fill_f32(h_vb, (size_t) B * NKV_ * HD_, 97);
            std::vector<uint16_t> h_kr((size_t) kRing * NKV_ * HD_), h_vr((size_t) kRing * NKV_ * HD_);
            for (size_t i = 0; i < h_kr.size(); ++i) {
                const uint16_t sgn_k = (i % 3u == 0u) ? 0x8000u : 0u;
                const uint16_t sgn_v = (i % 5u == 0u) ? 0x8000u : 0u;
                h_kr[i] = static_cast<uint16_t>(sgn_k | (0x3000u + (i * 17u) % 0x0b00u));
                h_vr[i] = static_cast<uint16_t>(sgn_v | (0x3100u + (i * 29u) % 0x0b00u));
            }
            if (!h2d(q_, h_q.data(), h_q.size() * 4, "attn q") ||
                !h2d(kblk_, h_kb.data(), h_kb.size() * 4, "attn kb") ||
                !h2d(v_, h_vb.data(), h_vb.size() * 4, "attn vb") ||
                !h2d(kring_[0], h_kr.data(), h_kr.size() * 2, "attn kr") ||
                !h2d(vring_[0], h_vr.data(), h_vr.size() * 2, "attn vr")) return false;
            const size_t axq_bytes = (size_t) B * (size_t) NH_ * (size_t) HD_;
            const size_t axd_bytes = (axq_bytes / 32) * sizeof(float);
            for (int s_pos : {97, 2183}) {
                std::vector<int64_t> tags(kRing, -1);
                const int lo = std::max(0, s_pos - (window_ - 1));
                for (int j = lo; j < s_pos; ++j) tags[j % kRing] = ((int64_t) (epoch_ - (j % 13 == 0 ? 1 : 0)) << 32) | j;
                if (!h2d(tag_, tags.data(), tags.size() * sizeof(int64_t), "attn tags")) return false;
                h_meta_[17] = s_pos;
                h_meta_[18] = epoch_;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
                for (bool causal : {false, true}) {
                    kernels::df2_attention_f16kv_v2_ref_ex(q_, kring_[0], vring_[0], kblk_, v_, d_meta_ + 17, kRing, window_, NH_, NKV_, part_, xqp_, xdp_, false, cs_, tag_, d_meta_ + 18, causal);
                    std::vector<uint8_t> ref_xq(axq_bytes), ref_xd(axd_bytes);
                    if (!d2h(ref_xq.data(), xqp_, ref_xq.size(), "attn ref xq") ||
                        !d2h(ref_xd.data(), xdp_, ref_xd.size(), "attn ref xd")) return false;
                    kernels::df2_attention_f16kv_ex(q_, kring_[0], vring_[0], kblk_, v_, d_meta_ + 17, kRing, window_, NH_, NKV_, part_, xqp_, xdp_, false, cs_, tag_, d_meta_ + 18, causal);
                    std::vector<uint8_t> got_xq(axq_bytes), got_xd(axd_bytes);
                    if (!d2h(got_xq.data(), xqp_, got_xq.size(), "attn got xq") ||
                        !d2h(got_xd.data(), xdp_, got_xd.size(), "attn got xd")) return false;
                    if (ref_xq != got_xq || ref_xd != got_xd) {
                        err = "dflash2 selftest STRATA_DF2_ATTN_V5_F16KV=1 FAILED (non-zero diff)";
                        return false;
                    }
                }
            }
            std::fprintf(stderr, "strata dflash2[dev=%d]: STRATA_DF2_ATTN_V5_F16KV=1 selftest (short+long causal+noncausal) 0-diff PASS\n", device_);
        }

        if (test_gemm && q4_ && L_ > 0) {
            const Tensor& t_akp = find("layers.0.attention_conv.kernel_projection.weight");
            const Tensor& t_qp = find("layers.0.self_attn.q_proj.weight");
            const Tensor& t_kp = find("layers.0.self_attn.k_proj.weight");
            const Tensor& t_vp = find("layers.0.self_attn.v_proj.weight");
            const Tensor& t_gp = find("layers.0.mlp.gate_proj.weight");
            const Tensor& t_up = find("layers.0.mlp.up_proj.weight");
            const Tensor& t_dp = find("layers.0.mlp.down_proj.weight");
            if (t_akp.q4_repack && t_qp.q4_repack && t_gp.q4_repack && t_dp.q4_repack) {
                std::vector<float> h_xn, h_dn_in;
                fill_f32(h_xn, (size_t) B * N_, 101);
                fill_f32(h_dn_in, (size_t) B * I_, 109);

                auto cmp_gemm = [&](std::initializer_list<const Tensor*> ts, std::initializer_list<float*> outs, int n_in, int ncols, const char* tag_name) -> bool {
                    kernels::Df2Mat mats[3];
                    int n = 0;
                    auto o = outs.begin();
                    for (const Tensor* t : ts) {
                        mats[n++] = kernels::Df2Mat{blob_ + t->off, *o++, static_cast<int>(t->rows), true, true};
                    }
                    kernels::df2_gemm_repack_v1_ref_ex(mats, n, xqp_, xdp_, n_in, ncols, cs_);
                    std::vector<std::vector<uint8_t>> refs(n);
                    for (int i = 0; i < n; ++i) {
                        refs[i].resize((size_t) ncols * mats[i].n_out * sizeof(float));
                        if (!d2h(refs[i].data(), mats[i].y, refs[i].size(), tag_name)) return false;
                    }
                    kernels::df2_gemm_ex(mats, n, xqp_, xdp_, n_in, ncols, false, nullptr, cs_);
                    for (int i = 0; i < n; ++i) {
                        std::vector<uint8_t> got(refs[i].size());
                        if (!d2h(got.data(), mats[i].y, got.size(), tag_name)) return false;
                        if (got != refs[i]) {
                            err = std::string("dflash2 selftest STRATA_DF2_Q4_REPACK_V4=1 FAILED on ") + tag_name;
                            return false;
                        }
                    }
                    return true;
                };

                if (!h2d(xn_, h_xn.data(), h_xn.size() * 4, "gemm x")) return false;
                kernels::df2_quant_rows_ex(xn_, N_, B, xqp_, xdp_, false, cs_);
                if (!cmp_gemm({&t_akp}, {dyn_}, N_, 3, "r512_c3")) return false;
                if (!cmp_gemm({&t_akp}, {dyn_}, N_, 8, "r512_c8")) return false;
                if (!cmp_gemm({&t_qp, &t_kp, &t_vp}, {q_, k_, v_}, N_, 8, "qkv_c8")) return false;
                if (!cmp_gemm({&t_gp, &t_up}, {gate_, up_}, N_, 7, "mlp_c7")) return false;

                if (!h2d(gate_, h_dn_in.data(), h_dn_in.size() * 4, "gemm down x")) return false;
                kernels::df2_quant_rows_ex(gate_, I_, B, xqp_, xdp_, false, cs_);
                if (!cmp_gemm({&t_dp}, {mlp_}, I_, 8, "down_c8")) return false;
                std::fprintf(stderr, "strata dflash2[dev=%d]: STRATA_DF2_Q4_REPACK_V4=1 selftest (r512+qkv+mlp+down ncols=3,7,8) 0-diff PASS\n", device_);
            }
        }

        if (test_swiglu && q4_ && L_ > 0 && N_ == 2048 && (I_ % 32 == 0) && xqp2_ != nullptr && xdp2_ != nullptr) {
            const Tensor& t_gp = find("layers.0.mlp.gate_proj.weight");
            const Tensor& t_up = find("layers.0.mlp.up_proj.weight");
            std::vector<float> h_in;
            fill_f32(h_in, (size_t) B * N_, 131);
            if (!h2d(xn_, h_in.data(), h_in.size() * 4, "swiglu in")) return false;
            kernels::df2_quant_rows_ex(xn_, N_, B, xqp2_, xdp2_, false, cs_);
            const kernels::Df2Mat mats[2] = {
                {blob_ + t_gp.off, gate_, I_, true, t_gp.q4_repack},
                {blob_ + t_up.off, up_, I_, true, t_up.q4_repack},
            };
            for (int ncols : {5, 8}) {
                if (t_gp.q4_repack && t_up.q4_repack) {
                    kernels::df2_gemm_repack_v1_ref_ex(mats, 2, xqp2_, xdp2_, N_, ncols, cs_);
                } else {
                    kernels::df2_gemm_ex(mats, 2, xqp2_, xdp2_, N_, ncols, false, nullptr, cs_);
                }
                kernels::df2_swiglu_quant_ex(gate_, up_, ncols, I_, xqp_, xdp_, false, cs_);
                std::vector<uint8_t> ref_xq((size_t) ncols * I_), ref_xd((size_t) ncols * (I_ / 32) * sizeof(float));
                if (!d2h(ref_xq.data(), xqp_, ref_xq.size(), "swiglu ref xq") ||
                    !d2h(ref_xd.data(), xdp_, ref_xd.size(), "swiglu ref xd")) return false;
                kernels::df2_gemm_swiglu_quant_v5_ex(blob_ + t_gp.off, blob_ + t_up.off, xqp2_, xdp2_, xqp_, xdp_, I_, ncols, t_gp.q4_repack, false, cs_);
                std::vector<uint8_t> got_xq(ref_xq.size()), got_xd(ref_xd.size());
                if (!d2h(got_xq.data(), xqp_, got_xq.size(), "swiglu got xq") ||
                    !d2h(got_xd.data(), xdp_, got_xd.size(), "swiglu got xd")) return false;
                if (ref_xq != got_xq || ref_xd != got_xd) {
                    err = "dflash2 selftest STRATA_DF2_SWIGLU_FUSE_V5=1 FAILED (non-zero diff)";
                    return false;
                }
            }
            std::fprintf(stderr, "strata dflash2[dev=%d]: STRATA_DF2_SWIGLU_FUSE_V5=1 selftest (I=%d ncols=5,8) 0-diff PASS\n", device_, I_);
        }

        // Restore touched device/mapped staging cleanly back to initial alloc() state.
        std::memset(h_meta_, 0, 32 * sizeof(int32_t));
        std::memset(h_out_, 0, 128 * sizeof(int32_t));
        ((volatile int32_t*) h_sent_)[0] = 0;
        for (int s = 0; s < 2; ++s) {
            if (h_rw_hsel_[s] != nullptr) std::memset(h_rw_buf_[s], 0, (((size_t) kDrafts * rank_ * 4 + 63u) & ~size_t(63)) + 2 * (((size_t) kDrafts * kernels::kDf2TopK * 4 + 63u) & ~size_t(63)));
        }
        cudaMemsetAsync(d_meta_, 0, 32 * sizeof(int32_t), cs_);
        cudaMemsetAsync(tag_, 0xff, (size_t) kRing * 8, cs_);
        cudaMemsetAsync(xqp_, 0, xq_bytes_max + 4096, cs_);
        cudaMemsetAsync(xdp_, 0, (xd_floats_max + 64) * (q4_repack_v3_blk_ ? 8u : 4u), cs_);
        if (xqp2_) cudaMemsetAsync(xqp2_, 0, (size_t) B * N_ + 4096, cs_);
        if (xdp2_) cudaMemsetAsync(xdp2_, 0, ((size_t) B * N_ / 32 + 64) * (q4_repack_v3_blk_ ? 8u : 4u), cs_);
        cudaMemsetAsync(xq_, 0, kernels::native_q8_1_bytes(N_, kRows) + 4096, cs_);
        const size_t top_blocks = (df2_head_fused_topk_env() || df2_head_repack_env() || df2_head_repack_v2_env() || df2_head_repack_v3_env()) ? std::max<size_t>(kernels::kDf2TopBlocks, 240) : (size_t) kernels::kDf2TopBlocks;
        const size_t topscratch_words = (size_t) kDrafts * top_blocks * (kernels::kDf2TopK * 2u + (full_lse_on_ ? 2u : 0u));
        cudaMemsetAsync(topscratch_, 0, topscratch_words * sizeof(uint32_t), cs_);
        if (full_lse_) cudaMemsetAsync(full_lse_, 0, (size_t) kMaxCols * sizeof(float), cs_);
        const size_t ring_bytes = (size_t) kRing * NKV_ * HD_ * (half_kv_ ? 2 : 4);
        cudaMemsetAsync(kring_[0], 0, ring_bytes, cs_);
        cudaMemsetAsync(vring_[0], 0, ring_bytes, cs_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("dflash2 selftest cleanup sync: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    } catch (const std::exception& e) {
        err = std::string("dflash2 selftest exception: ") + e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::debug_ring(std::vector<float>& kv, std::vector<int64_t>& tags, std::string& err) {
    const OnDevice on_device(device_);
    if (!context_wait(err)) return false;
    const size_t per = (size_t) kRing * NKV_ * HD_;
    kv.resize((size_t) L_ * 2 * per);
    tags.resize((size_t) kRing);
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: debug ring sync"; return false; }
    if (half_kv_) {
        std::vector<uint16_t> tmp(per);
        for (int l = 0; l < L_; ++l) {
            if (cudaMemcpy(tmp.data(), kring_[l], per * 2, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "dflash2: debug ring copy"; return false; }
            float* dk = kv.data() + ((size_t) l * 2) * per;
            for (size_t i = 0; i < per; ++i) dk[i] = df2_fp16_to_fp32_cpu(tmp[i]);
            if (cudaMemcpy(tmp.data(), vring_[l], per * 2, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "dflash2: debug ring copy"; return false; }
            float* dv = kv.data() + ((size_t) l * 2 + 1) * per;
            for (size_t i = 0; i < per; ++i) dv[i] = df2_fp16_to_fp32_cpu(tmp[i]);
        }
    } else if (ring_bf16_) {
        std::vector<uint16_t> tmp(per);
        auto expand = [&](const void* src, float* dst) -> bool {
            if (cudaMemcpy(tmp.data(), src, per * 2, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            for (size_t i = 0; i < per; ++i) {
                const uint32_t u = (uint32_t) tmp[i] << 16;
                std::memcpy(dst + i, &u, 4);
            }
            return true;
        };
        for (int l = 0; l < L_; ++l) {
            if (!expand(kring_[l], kv.data() + ((size_t) l * 2) * per) ||
                !expand(vring_[l], kv.data() + ((size_t) l * 2 + 1) * per)) { err = "dflash2: debug ring copy"; return false; }
        }
    } else {
        for (int l = 0; l < L_; ++l) {
            if (cudaMemcpy(kv.data() + ((size_t) l * 2) * per, kring_[l], per * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(kv.data() + ((size_t) l * 2 + 1) * per, vring_[l], per * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "dflash2: debug ring copy"; return false; }
        }
    }
    if (cudaMemcpy(tags.data(), tag_, (size_t) kRing * 8, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "dflash2: debug tag copy"; return false; }
    return true;
}

bool Dflash2Drafter::debug_rows(std::vector<float>& rows, std::string& err) {
    rows.resize((size_t) kRows * (size_t) N_);
    if (cudaMemcpy(rows.data(), fn_, rows.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "dflash2: debug copy"; return false; }
    return true;
}

}  // namespace strata::core
