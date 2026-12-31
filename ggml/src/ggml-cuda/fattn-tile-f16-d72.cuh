#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "fattn-common.cuh"

// Pascal (sm_61) FP32 tile FlashAttention kernel for DKQ == DV == 72, F16 K/V, ncols2 == 1.
// Keeps Q, the K/V tile, and the online softmax in FP32 and uses 24 KiB of shared memory (4 CTAs/SM).

static __device__ __forceinline__ void fattn_f16_d72_store_k8(
        float * __restrict__ K_s, const int k, const int d0, const uint4 raw) {
    const half2 * h2 = reinterpret_cast<const half2 *>(&raw);
    const float2 f0 = __half22float2(h2[0]);
    const float2 f1 = __half22float2(h2[1]);
    const float2 f2 = __half22float2(h2[2]);
    const float2 f3 = __half22float2(h2[3]);
    const int r = k & 7;
    const int p = ((k >> 3) << 2) + (r & 3) + ((r >> 2) << 5);
    K_s[(d0 + 0) * 64 + p] = f0.x;
    K_s[(d0 + 1) * 64 + p] = f0.y;
    K_s[(d0 + 2) * 64 + p] = f1.x;
    K_s[(d0 + 3) * 64 + p] = f1.y;
    K_s[(d0 + 4) * 64 + p] = f2.x;
    K_s[(d0 + 5) * 64 + p] = f2.y;
    K_s[(d0 + 6) * 64 + p] = f3.x;
    K_s[(d0 + 7) * 64 + p] = f3.y;
}

static __device__ __forceinline__ void fattn_f16_d72_store_k2(
        float * __restrict__ K_s, const int k, const int d0, const half2 raw) {
    const float2 f = __half22float2(raw);
    const int r = k & 7;
    const int p = ((k >> 3) << 2) + (r & 3) + ((r >> 2) << 5);
    K_s[(d0 + 0) * 64 + p] = f.x;
    K_s[(d0 + 1) * 64 + p] = f.y;
}

template <bool OOB>
static __device__ __forceinline__ void fattn_f16_d72_load_k(
        const half2 * __restrict__ K_h2, const int s11, const int k0, const int k_VKQ_max,
        const int d_begin, const int tid, const bool aligned,
        float * __restrict__ K_s) {
    const int valid_rows = OOB ? (k_VKQ_max - k0) : 64;
    if (aligned) {
        // 64 rows x 24 half = 192 uint4
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 128;
            if (idx < 192) {
                const int row = idx / 3;
                const int c = idx - row * 3;
                uint4 raw = make_uint4(0, 0, 0, 0);
                if (!OOB || row < valid_rows) {
                    const half2 * row_p = K_h2 + int64_t(k0 + row) * s11 + d_begin / 2;
                    raw = __ldg(reinterpret_cast<const uint4 *>(row_p) + c);
                }
                fattn_f16_d72_store_k8(K_s, row, c * 8, raw);
            }
        }
    } else {
        // 64 rows x 24 half = 768 half2
        #pragma unroll
        for (int it = 0; it < 6; ++it) {
            const int idx = tid + it * 128;
            const int row = idx / 12;
            const int c = idx - row * 12;
            half2 raw = make_half2(0.0f, 0.0f);
            if (!OOB || row < valid_rows) {
                raw = __ldg(K_h2 + int64_t(k0 + row) * s11 + d_begin / 2 + c);
            }
            fattn_f16_d72_store_k2(K_s, row, c * 2, raw);
        }
    }
}

template <bool OOB>
static __device__ __forceinline__ void fattn_f16_d72_load_v(
        const half2 * __restrict__ V_h2, const int s21, const int k0, const int k_VKQ_max,
        const int vh, const int tid, const bool aligned,
        float * __restrict__ V_s) {
    const int rows_valid = OOB ? (k_VKQ_max - k0 - vh * 16) : 16;
    const int vr = rows_valid > 16 ? 16 : (rows_valid > 0 ? rows_valid : 0);
    const half2 * V_row0 = V_h2 + int64_t(k0 + vh * 16) * s21;
    if (aligned) {
        // 16 rows x 72 half = 16 x 18 uint2
        float4 * V_f4 = reinterpret_cast<float4 *>(V_s);
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int idx = tid + it * 128;
            if (idx < 288) {
                const int row = idx / 18;
                const int c = idx - row * 18;
                uint2 raw = make_uint2(0, 0);
                if (!OOB || row < vr) {
                    raw = __ldg(reinterpret_cast<const uint2 *>(V_row0 + int64_t(row) * s21) + c);
                }
                const half2 h0 = *reinterpret_cast<const half2 *>(&raw.x);
                const half2 h1 = *reinterpret_cast<const half2 *>(&raw.y);
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                V_f4[idx] = make_float4(f0.x, f0.y, f1.x, f1.y);
            }
        }
    } else {
        // 16 rows x 72 half = 576 half2
        float2 * V_f2 = reinterpret_cast<float2 *>(V_s);
        #pragma unroll
        for (int it = 0; it < 5; ++it) {
            const int idx = tid + it * 128;
            if (idx < 576) {
                const int row = idx / 36;
                const int c = idx - row * 36;
                half2 raw = make_half2(0.0f, 0.0f);
                if (!OOB || row < vr) {
                    raw = __ldg(V_row0 + int64_t(row) * s21 + c);
                }
                V_f2[idx] = __half22float2(raw);
            }
        }
    }
}

static __device__ __forceinline__ void fattn_f16_d72_kq_d_range(
        const float * __restrict__ Q_s,
        const float * __restrict__ K_s,
        const int d_begin, const int q_base, const int k_grp,
        float (&acc)[4][8]) {
    #pragma unroll 8
    for (int di = 0; di < 24; ++di) {
        const float4 qv = *reinterpret_cast<const float4 *>(Q_s + (d_begin + di) * 64 + q_base);
        const float4 kv0 = *reinterpret_cast<const float4 *>(K_s + di * 64 + k_grp * 4);
        const float4 kv1 = *reinterpret_cast<const float4 *>(K_s + di * 64 + 32 + k_grp * 4);
        const float qa[4] = {qv.x, qv.y, qv.z, qv.w};
        const float ka[8] = {kv0.x, kv0.y, kv0.z, kv0.w, kv1.x, kv1.y, kv1.z, kv1.w};
        #pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                acc[qi][r] = fmaf(qa[qi], ka[r], acc[qi][r]);
            }
        }
    }
}

static __device__ __forceinline__ void fattn_f16_d72_pv_step(
        const float * __restrict__ V_s, const int kv_row, const int src_lane, const int k_grp,
        const float (&acc)[4][8], const int r,
        float (&O)[4][9]) {
    const float p0 = __shfl_sync(0xffffffffu, acc[0][r], src_lane);
    const float p1 = __shfl_sync(0xffffffffu, acc[1][r], src_lane);
    const float p2 = __shfl_sync(0xffffffffu, acc[2][r], src_lane);
    const float p3 = __shfl_sync(0xffffffffu, acc[3][r], src_lane);
    const float * vrow = V_s + kv_row * 72;
    const float4 v0 = *reinterpret_cast<const float4 *>(vrow + k_grp * 4);
    const float4 v1 = *reinterpret_cast<const float4 *>(vrow + 32 + k_grp * 4);
    const float  v2 = vrow[64 + k_grp];
    const float p[4] = {p0, p1, p2, p3};
    const float va[9] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2};
    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        #pragma unroll
        for (int j = 0; j < 9; ++j) {
            O[qi][j] = fmaf(p[qi], va[j], O[qi][j]);
        }
    }
}

template <bool OOB>
static __device__ __forceinline__ void fattn_f16_d72_process_tile(
        const half2 * __restrict__ K_h2, const half2 * __restrict__ V_h2,
        const int s11, const int s21, const int k0, const int k_VKQ_max,
        const bool aligned_k, const bool aligned_v,
        const half * __restrict__ maskh, const int s31, const float slope,
        const int col_Q_0, const int n_q, const int tid, const int q_grp, const int k_grp, const int q_base,
        const float * __restrict__ Q_s, float * __restrict__ KV_s,
        float (&O)[4][9], float (&KQ_max)[4], float (&KQ_sum)[4]) {
    float acc[4][8];
    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            acc[qi][r] = 0.0f;
        }
    }

    for (int kh = 0; kh < 3; ++kh) {
        fattn_f16_d72_load_k<OOB>(K_h2, s11, k0, k_VKQ_max, kh * 24, tid, aligned_k, KV_s);
        __syncthreads();
        fattn_f16_d72_kq_d_range(Q_s, KV_s, kh * 24, q_base, k_grp, acc);
        __syncthreads();
    }

    if constexpr (OOB) {
        const int valid_k = k_VKQ_max - k0;
        #pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            const int j = col_Q_0 + q_base + qi;
            const bool mask_ok = maskh != nullptr && j < n_q;
            const half * mask_row = mask_ok ? maskh + int64_t(j) * s31 + k0 : nullptr;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int k = k_grp * 8 + r;
                if (k >= valid_k) {
                    acc[qi][r] = -INFINITY;
                } else if (mask_ok) {
                    acc[qi][r] += slope * __half2float(mask_row[k]);
                }
            }
        }
    } else if (maskh != nullptr) {
        #pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            const int j = col_Q_0 + q_base + qi;
            if (j < n_q) {
                const half * mask_row = maskh + int64_t(j) * s31 + k0;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    acc[qi][r] += slope * __half2float(mask_row[k_grp * 8 + r]);
                }
            }
        }
    }

    // Warp-local online softmax: 8 k_grp lanes cover the 64 keys of the tile.
    const int valid_k = OOB ? (k_VKQ_max - k0) : 64;
    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        float lmax = acc[qi][0];
        #pragma unroll
        for (int r = 1; r < 8; ++r) {
            lmax = fmaxf(lmax, acc[qi][r]);
        }
        float m_new = fmaxf(KQ_max[qi], lmax + FATTN_KQ_MAX_OFFSET);
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            m_new = fmaxf(m_new, __shfl_xor_sync(0xffffffffu, m_new, off));
        }
        const float alpha = expf(KQ_max[qi] - m_new);
        KQ_max[qi] = m_new;
        KQ_sum[qi] *= alpha;
        #pragma unroll
        for (int j = 0; j < 9; ++j) {
            O[qi][j] *= alpha;
        }

        float sadd = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float e = 0.0f;
            if constexpr (OOB) {
                if (k_grp * 8 + r < valid_k) {
                    e = expf(acc[qi][r] - m_new);
                }
            } else {
                e = expf(acc[qi][r] - m_new);
            }
            acc[qi][r] = e;
            sadd += e;
        }
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            sadd += __shfl_xor_sync(0xffffffffu, sadd, off);
        }
        KQ_sum[qi] += sadd;
    }

    for (int vh = 0; vh < 4; ++vh) {
        fattn_f16_d72_load_v<OOB>(V_h2, s21, k0, k_VKQ_max, vh, tid, aligned_v, KV_s);
        __syncthreads();
        #pragma unroll
        for (int sl = 0; sl < 2; ++sl) {
            const int s = vh * 2 + sl;
            const int src_lane = (q_grp << 3) | s;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                fattn_f16_d72_pv_step(KV_s, sl * 8 + r, src_lane, k_grp, acc, r, O);
            }
        }
        __syncthreads();
    }
}

static __global__ void __launch_bounds__(128, 4) flash_attn_tile_f16_d72(
        const float2 * __restrict__ Q_ptr,
        const char   * __restrict__ K_ptr,
        const char   * __restrict__ V_ptr,
        const half   * __restrict__ mask_ptr,
        const float  * __restrict__ sinks_ptr,
        const int    * __restrict__ KV_max_ptr,
        const int    * __restrict__ KV_rows_ptr,
        float        * __restrict__ dst_ptr,
        float2       * __restrict__ dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t s11,  const int32_t s12,  const int64_t s13,
                            const int32_t s21,  const int32_t s22,  const int64_t s23,
        const int32_t ne31, const int32_t ne32, const int32_t ne33,
        const int32_t s31,  const int64_t s32,  const int64_t s33,
        const fattn_bias_indexed bias) {
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
    constexpr int DKQ = 72;
    constexpr int DV  = 72;

    GGML_UNUSED_VARS(ne00, ne10, ne13, logit_softcap, KV_rows_ptr, ne31, bias);

    __shared__ __align__(16) float Q_s[DKQ][64];
    __shared__ __align__(16) float KV_s[24 * 64];

    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int q_grp = lane >> 3;
    const int k_grp = lane & 7;
    const int q_base = warp * 16 + q_grp * 4;

    const int col_Q_0 = blockIdx.x * 64;
    const int n_q = static_cast<int>(ne01.z);

    const int sequence  = blockIdx.z / ne02;
    const int head0     = blockIdx.z - sequence * ne02;
    const int gqa_ratio = ne02 / ne12;

    const float2 * Q_f2 = Q_ptr + int64_t(s03) * sequence + int64_t(s02) * head0;
    const half2  * K_h2 = reinterpret_cast<const half2 *>(K_ptr) + s13 * sequence + int64_t(s12) * (head0 / gqa_ratio);
    const half2  * V_h2 = reinterpret_cast<const half2 *>(V_ptr) + s23 * sequence + int64_t(s22) * (head0 / gqa_ratio);
    const half   * maskh = mask_ptr ? mask_ptr + s33 * (sequence % ne33) + s32 * (head0 % ne32) : nullptr;
    const float slope = get_alibi_slope(max_bias, head0, n_head_log2, m0, m1);

    // Load Q [64][72], scale, transpose to Q_s[72][64].
    #pragma unroll
    for (int it = 0; it < 18; ++it) {
        const int idx = tid + it * 128;
        const int q = idx / 36;
        const int c = idx - q * 36;
        const int j = col_Q_0 + q;
        float2 v = make_float2(0.0f, 0.0f);
        if (j < n_q) {
            const float2 qv = __ldg(Q_f2 + int64_t(j) * s01 + c);
            v = make_float2(qv.x * scale, qv.y * scale);
        }
        Q_s[c * 2 + 0][q] = v.x;
        Q_s[c * 2 + 1][q] = v.y;
    }
    __syncthreads();

    float O[4][9];
    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        #pragma unroll
        for (int j = 0; j < 9; ++j) {
            O[qi][j] = 0.0f;
        }
    }
    float KQ_max[4];
    float KQ_sum[4];
    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        KQ_max[qi] = -FLT_MAX / 2.0f;
        KQ_sum[qi] = 0.0f;
    }

    const int k_VKQ_max = KV_max_ptr ? KV_max_ptr[sequence * gridDim.x + blockIdx.x] : ne11;
    const bool aligned_k = ((reinterpret_cast<uintptr_t>(K_h2) & 15u) == 0) && ((s11 & 3) == 0);
    const bool aligned_v = ((reinterpret_cast<uintptr_t>(V_h2) & 15u) == 0) && ((s21 & 3) == 0);
    const int kv_step = gridDim.y * 64;
    int k0 = blockIdx.y * 64;
    for (; k0 <= k_VKQ_max - 64; k0 += kv_step) {
        fattn_f16_d72_process_tile<false>(
            K_h2, V_h2, s11, s21, k0, k_VKQ_max, aligned_k, aligned_v,
            maskh, s31, slope, col_Q_0, n_q, tid, q_grp, k_grp, q_base,
            &Q_s[0][0], KV_s, O, KQ_max, KQ_sum);
    }
    if (k0 < k_VKQ_max) {
        fattn_f16_d72_process_tile<true>(
            K_h2, V_h2, s11, s21, k0, k_VKQ_max, aligned_k, aligned_v,
            maskh, s31, slope, col_Q_0, n_q, tid, q_grp, k_grp, q_base,
            &Q_s[0][0], KV_s, O, KQ_max, KQ_sum);
    }

    if (sinks_ptr && blockIdx.y == 0) {
        const float sink = sinks_ptr[head0];
        #pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            const float KQ_max_new = fmaxf(KQ_max[qi], sink);
            const float KQ_max_scale = expf(KQ_max[qi] - KQ_max_new);
            KQ_max[qi] = KQ_max_new;
            const float val = expf(sink - KQ_max_new);
            KQ_sum[qi] = KQ_sum[qi] * KQ_max_scale + val;
            #pragma unroll
            for (int j = 0; j < 9; ++j) {
                O[qi][j] *= KQ_max_scale;
            }
        }
    }

    const int gy = gridDim.y;
    const int by = blockIdx.y;
    #pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        const int j = col_Q_0 + q_base + qi;
        if (j >= n_q) {
            continue;
        }
        const float rowsum = gy == 1 ? KQ_sum[qi] : 1.0f;
        const int j_dst_unrolled = ((sequence * n_q + j) * ne02 + head0) * gy + by;
        float * dst_row = dst_ptr + int64_t(j_dst_unrolled) * DV;
        if ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0) {
            const float4 v0 = make_float4(
                fattn_normalize(O[qi][0], rowsum), fattn_normalize(O[qi][1], rowsum),
                fattn_normalize(O[qi][2], rowsum), fattn_normalize(O[qi][3], rowsum));
            const float4 v1 = make_float4(
                fattn_normalize(O[qi][4], rowsum), fattn_normalize(O[qi][5], rowsum),
                fattn_normalize(O[qi][6], rowsum), fattn_normalize(O[qi][7], rowsum));
            *reinterpret_cast<float4 *>(dst_row + k_grp * 4) = v0;
            *reinterpret_cast<float4 *>(dst_row + 32 + k_grp * 4) = v1;
        } else {
            dst_row[k_grp * 4 + 0] = fattn_normalize(O[qi][0], rowsum);
            dst_row[k_grp * 4 + 1] = fattn_normalize(O[qi][1], rowsum);
            dst_row[k_grp * 4 + 2] = fattn_normalize(O[qi][2], rowsum);
            dst_row[k_grp * 4 + 3] = fattn_normalize(O[qi][3], rowsum);
            dst_row[32 + k_grp * 4 + 0] = fattn_normalize(O[qi][4], rowsum);
            dst_row[32 + k_grp * 4 + 1] = fattn_normalize(O[qi][5], rowsum);
            dst_row[32 + k_grp * 4 + 2] = fattn_normalize(O[qi][6], rowsum);
            dst_row[32 + k_grp * 4 + 3] = fattn_normalize(O[qi][7], rowsum);
        }
        dst_row[64 + k_grp] = fattn_normalize(O[qi][8], rowsum);
        if (gy != 1 && k_grp == 0) {
            dst_meta_ptr[j_dst_unrolled] = make_float2(KQ_max[qi], KQ_sum[qi]);
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, KV_rows_ptr, dst_ptr, dst_meta_ptr, scale,
        max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03, s01, s02, s03,
        ne10, ne11, ne12, ne13, s11, s12, s13, s21, s22, s23,
        ne31, ne32, ne33, s31, s32, s33, bias);
    NO_DEVICE_CODE;
#endif
}
