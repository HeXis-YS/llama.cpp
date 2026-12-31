#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "fattn-common.cuh"

// Direct BF16 tile FlashAttention kernel for Pascal (sm_61/sm_62), D=512, GQA (ncols2 >= 2).
// Reads BF16 directly into FP32 registers (single bit-shift, no temporary BF16->FP16 conversion).
// Keeps Q in warp registers and uses at most 24 KiB of shared memory.
// When use_k_eq_v is true, loads shared V once per tile and reconstructs rotated K on the fly.

struct fattn_bf16_d512_k_eq_v_rope {
    const float   * k_norm;
    const int32_t * k_pos;
    int32_t         s_k_pos;
    float           theta_scale;
    float           freq_scale;
    float           ext_factor;
    float           attn_factor;
    float           corr_dim0;
    float           corr_dim1;
};

template <bool use_k_eq_v>
struct fattn_bf16_d512_k_eq_v_smem {
    float2 K_rope_f32[1][1];
};

template <>
struct fattn_bf16_d512_k_eq_v_smem<true> {
    float2 K_rope_f32[16][64]; // dims 0..63 and 256..319
};

static constexpr __host__ __device__ int fattn_tile_bf16_d512_nwarps(const int ncols) {
    return ncols <= 8 ? ncols : (ncols == 16 ? 8 : 16);
}

static constexpr __host__ __device__ int fattn_tile_bf16_d512_occupancy(const int ncols) {
    return ncols <= 16 ? 2 : 1;
}

template <int nwarps>
static __device__ __forceinline__ void fattn_tile_bf16_d512_load_kv(
        const uint4 * __restrict__ kv_base,
        const int stride_kv,
        const int k_base,
        const int nrows,
        uint4 (&kv_bf16)[16][64]) {
    const int tx = threadIdx.x;
#pragma unroll
    for (int r0 = 0; r0 < 16; r0 += nwarps) {
        const int row = r0 + threadIdx.y;
        if (row >= nrows) {
            kv_bf16[row][tx] = kv_bf16[row][32 + tx] = make_uint4(0, 0, 0, 0);
            continue;
        }
        const uint4 * row_u4 = kv_base + int64_t(k_base + row) * stride_kv;
        kv_bf16[row][tx]      = row_u4[tx];
        kv_bf16[row][32 + tx] = row_u4[32 + tx];
    }
}

template <int nwarps>
static __device__ __forceinline__ void fattn_tile_bf16_d512_load_v_and_rope(
        const uint4 * __restrict__ v_base,
        const int stride_v,
        const int k_base,
        const int32_t * __restrict__ k_pos_seq,
        const fattn_bf16_d512_k_eq_v_rope & k_eq_v,
        const float kn0_0, const float kn0_1,
        const float kn1_0, const float kn1_1,
        const float ifreq_0, const float ifreq_1,
        const int nrows,
        uint4 (&kv_bf16)[16][64],
        float2 (&k_rope_f32)[16][64]) {
    const int tx = threadIdx.x;
    const bool use_yarn  = k_eq_v.ext_factor != 0.0f;
    const float inv_corr = use_yarn ? (1.0f / fmaxf(0.001f, k_eq_v.corr_dim1 - k_eq_v.corr_dim0)) : 0.0f;
    const float mscale   = use_yarn ? (k_eq_v.attn_factor * (1.0f + 0.1f * logf(1.0f / k_eq_v.freq_scale))) : k_eq_v.attn_factor;

#pragma unroll
    for (int r0 = 0; r0 < 16; r0 += nwarps) {
        const int row = r0 + threadIdx.y;
        if (row >= nrows) {
            kv_bf16[row][tx] = kv_bf16[row][32 + tx] = make_uint4(0, 0, 0, 0);
            k_rope_f32[row][tx] = k_rope_f32[row][32 + tx] = make_float2(0.0f, 0.0f);
            continue;
        }
        const uint4 * row_u4 = v_base + int64_t(k_base + row) * stride_v;
        kv_bf16[row][tx]      = row_u4[tx];
        kv_bf16[row][32 + tx] = row_u4[32 + tx];

        // Same warp loaded row into kv_bf16, so a warp barrier suffices before reconstructing rotated K.
        ggml_cuda_syncwarp();

        const uint32_t * row_s = reinterpret_cast<const uint32_t *>(&kv_bf16[row][0]);
        const float pos_f = static_cast<float>(k_pos_seq[k_base + row]);

#pragma unroll
        for (int pg = 0; pg < 2; ++pg) {
            const uint32_t p0_in = row_s[pg * 16 + (tx >> 1)];
            const uint32_t p1_in = row_s[128 + pg * 16 + (tx >> 1)];

            const float raw0 = __uint_as_float((tx & 1) ? (p0_in & 0xFFFF0000u) : (p0_in << 16));
            const float raw1 = __uint_as_float((tx & 1) ? (p1_in & 0xFFFF0000u) : (p1_in << 16));

            const float kn_a  = pg == 0 ? kn0_0 : kn1_0;
            const float kn_b  = pg == 0 ? kn0_1 : kn1_1;
            const float ifreq = pg == 0 ? ifreq_0 : ifreq_1;

            const float v0 = raw0 * kn_a;
            const float v1 = raw1 * kn_b;

            float theta = pos_f * ifreq;
            if (use_yarn) {
                const float theta_extrap = theta;
                const float d0 = static_cast<float>(pg * 32 + tx);
                const float y = (d0 - k_eq_v.corr_dim0) * inv_corr;
                const float ramp_mix = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * k_eq_v.ext_factor;
                theta = (k_eq_v.freq_scale * theta_extrap) * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
            }

            float sin_t, cos_t;
            __sincosf(theta, &sin_t, &cos_t);
            cos_t *= mscale;
            sin_t *= mscale;

            const float k0 = v0 * cos_t - v1 * sin_t;
            const float k1 = v0 * sin_t + v1 * cos_t;

            float * dst = reinterpret_cast<float *>(k_rope_f32[row]);
            dst[pg * 32 + tx] = k0;
            dst[64 + pg * 32 + tx] = k1;
        }
    }
}

template <int ncols1, int ncols2, bool use_logit_softcap, bool use_k_eq_v>
__launch_bounds__(fattn_tile_bf16_d512_nwarps(ncols1 * ncols2) * 32, fattn_tile_bf16_d512_occupancy(ncols1 * ncols2))
static __global__ void flash_attn_tile_bf16_d512(
        const float2   * __restrict__ Q_ptr,
        const uint4    * __restrict__ K_ptr,
        const uint4    * __restrict__ V_ptr,
        const half     * __restrict__ mask_ptr,
        const int2     * __restrict__ mask_i32_ptr,
        const float    * __restrict__ sinks_ptr,
        const int      * __restrict__ KV_max_ptr,
        float          * __restrict__ dst_ptr,
        float2         * __restrict__ dst_meta_ptr,
        const float scale,
        const float logit_softcap,
        const uint3   ne01, const int32_t ne02,
        const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne11, const int32_t ne12,
        const int32_t s11,  const int32_t s12,  const int64_t s13,
        const int32_t s21,  const int32_t s22,  const int64_t s23,
        const int32_t ne32, const int32_t ne33,
        const int32_t s31,  const int64_t s32,  const int64_t s33,
        const fattn_bf16_d512_k_eq_v_rope k_eq_v) {
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    constexpr int DV        = 512;
    constexpr int warp_size = 32;
    constexpr int nbatch_fa = 16;
    constexpr int ncols     = ncols1 * ncols2;
    constexpr int nwarps    = fattn_tile_bf16_d512_nwarps(ncols);
    constexpr int cpw       = ncols / nwarps;
    static_assert(ncols % nwarps == 0 && cpw >= 1, "bad ncols / nwarps");
    static_assert(ncols2 >= 2, "bf16 d512 kernel requires GQA ncols2 >= 2");

    const int tx      = threadIdx.x;
    const int ty      = threadIdx.y;
    constexpr bool rs4 = ncols1 == 4 && ncols2 == 8;
    const int row     = rs4 ? (tx & 3) * 4 + (tx >> 3) : tx & 15;
    const int col_Q_0 = blockIdx.x * ncols1;

    const int sequence  = blockIdx.z / (ne02 / ncols2);
    const int head0     = blockIdx.z * ncols2 - sequence * ne02;
    const int gqa_ratio = ne02 / ne12;

    const float2   * Q_f2 = Q_ptr + int64_t(s03) * sequence + int64_t(s02) * head0;
    const uint4    * K_u4 = K_ptr + s13 * sequence + int64_t(s12) * (head0 / gqa_ratio);
    const uint4    * V_u4 = V_ptr + s23 * sequence + int64_t(s22) * (head0 / gqa_ratio);
    const half     * maskh      = mask_ptr ? mask_ptr + s33 * (sequence % ne33) + s32 * (head0 % ne32) : nullptr;
    const int2     * mask_i32_s = mask_i32_ptr ? mask_i32_ptr + s33 * (sequence % ne33) : nullptr;
    const int2     * mask_q_ptr = mask_i32_s ? mask_i32_s + ne11 : nullptr;

    // Each warp reads consecutive words within one row.
    __shared__ uint4 KV_bf16[nbatch_fa][64];
    __shared__ fattn_bf16_d512_k_eq_v_smem<use_k_eq_v> k_eq_v_smem;

    float2 Q_r[cpw][8];
    float  VKQ[cpw][16];
    float  KQ_max[cpw];
    float  KQ_sum[cpw];
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        KQ_max[jc0] = -FLT_MAX / 2.0f;
        KQ_sum[jc0] = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            VKQ[jc0][i] = 0.0f;
        }
    }

    ggml_cuda_pdl_sync();

    float kn0_0 = 0.0f, kn0_1 = 0.0f, kn1_0 = 0.0f, kn1_1 = 0.0f;
    float ifreq_0 = 0.0f, ifreq_1 = 0.0f;
    if constexpr (use_k_eq_v) {
        kn0_0   = k_eq_v.k_norm[tx];
        kn0_1   = k_eq_v.k_norm[256 + tx];
        kn1_0   = k_eq_v.k_norm[32 + tx];
        kn1_1   = k_eq_v.k_norm[288 + tx];
        ifreq_0 = powf(k_eq_v.theta_scale, static_cast<float>(tx));
        ifreq_1 = powf(k_eq_v.theta_scale, static_cast<float>(32 + tx));
        if (k_eq_v.ext_factor == 0.0f) {
            ifreq_0 *= k_eq_v.freq_scale;
            ifreq_1 *= k_eq_v.freq_scale;
        }
    }

    // Each lane owns one pair in each group of 64 dimensions.
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        const int jc = ty * cpw + jc0;
        const int j  = jc / ncols2;
        const int c  = jc % ncols2;
        const float2 * Q_col = Q_f2 + int64_t(c) * s02 + int64_t(fastmodulo(col_Q_0 + j, ne01)) * s01;

#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int idx_f2 = p * warp_size + tx;
            float2 q = Q_col[idx_f2];
            q.x *= scale;
            q.y *= scale;
            if constexpr (use_k_eq_v) {
                // Only groups 0 and 4 are rotated.
                if (p != 0 && p != 4) {
                    const int d = idx_f2 * 2;
                    q.x *= k_eq_v.k_norm[d + 0];
                    q.y *= k_eq_v.k_norm[d + 1];
                }
            }
            Q_r[jc0][p] = q;
        }
    }

    int2 q_meta[cpw];
    if (mask_q_ptr) {
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            const int jc = ty * cpw + jc0;
            const int j  = fastmodulo(col_Q_0 + jc / ncols2, ne01);
            q_meta[jc0] = mask_q_ptr[j];
        }
    }

    const int k_VKQ_max = KV_max_ptr ? min(ne11, KV_max_ptr[sequence * gridDim.x + blockIdx.x]) : ne11;
    const int32_t * k_pos_seq = use_k_eq_v ? (k_eq_v.k_pos + int64_t(sequence) * k_eq_v.s_k_pos) : nullptr;

    for (int k_VKQ_0 = blockIdx.y * nbatch_fa; k_VKQ_0 < k_VKQ_max; k_VKQ_0 += gridDim.y * nbatch_fa) {
        const int nrows = min(nbatch_fa, k_VKQ_max - k_VKQ_0);
        const int2 km = mask_i32_s && row < nrows ? mask_i32_s[k_VKQ_0 + row] : make_int2(0, 0);
        float bias[cpw];
        bool any_valid = false;
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            const int j = col_Q_0 + (ty * cpw + jc0) / ncols2;
            float b = -INFINITY;
            if (row < nrows && j < int(ne01.z)) {
                if (mask_i32_s) {
                    const int2 qm = q_meta[jc0];
                    b = (km.y & qm.y) != 0 && km.x <= qm.x ? 0.0f : -INFINITY;
                } else {
                    b = maskh ? __half2float(maskh[int64_t(j) * s31 + k_VKQ_0 + row]) : 0.0f;
                }
            }
            bias[jc0] = b;
            any_valid |= b != -INFINITY;
        }
        // Physical slots can be unordered. All warps must agree before skipping the tile.
        if ((maskh || mask_i32_s) && !__syncthreads_or(any_valid)) {
            continue;
        }

        // 1. Load 16 rows of K (or shared V + fused rotated K reconstruction in FP32 when use_k_eq_v).
        if constexpr (use_k_eq_v) {
            fattn_tile_bf16_d512_load_v_and_rope<nwarps>(
                V_u4, s21, k_VKQ_0, k_pos_seq, k_eq_v,
                kn0_0, kn0_1, kn1_0, kn1_1, ifreq_0, ifreq_1,
                nrows, KV_bf16, k_eq_v_smem.K_rope_f32);
        } else {
            fattn_tile_bf16_d512_load_kv<nwarps>(K_u4, s11, k_VKQ_0, nrows, KV_bf16);
        }
        __syncthreads();

        // 2. Scatter four scores to groups of eight lanes during the first two reduction steps.
        float KQ_acc[cpw] = {};
        if constexpr (rs4) {
#pragma unroll 4
            for (int k = 0; k < nbatch_fa; k += 4) {
                float dot[cpw][4] = {};
#pragma unroll
                for (int p = 0; p < 8; ++p) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 key;
                        if (use_k_eq_v && (p == 0 || p == 4)) {
                            key = k_eq_v_smem.K_rope_f32[k + i][(p / 4) * warp_size + tx];
                        } else {
                            const uint32_t bits = reinterpret_cast<const uint32_t *>(KV_bf16[k + i])[p * warp_size + tx];
                            key = make_float2(__uint_as_float(bits << 16), __uint_as_float(bits & 0xFFFF0000u));
                        }
#pragma unroll
                        for (int j = 0; j < cpw; ++j) {
                            dot[j][i] = fmaf(key.x, Q_r[j][p].x, dot[j][i]);
                            dot[j][i] = fmaf(key.y, Q_r[j][p].y, dot[j][i]);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < cpw; ++j) {
                    const float a = ((tx & 16) ? dot[j][2] : dot[j][0]) + ggml_cuda_shfl_xor((tx & 16) ? dot[j][0] : dot[j][2], 16);
                    const float b = ((tx & 16) ? dot[j][3] : dot[j][1]) + ggml_cuda_shfl_xor((tx & 16) ? dot[j][1] : dot[j][3], 16);
                    const float s = ((tx & 8) ? b : a) + ggml_cuda_shfl_xor((tx & 8) ? a : b, 8);
                    const float score = warp_reduce_sum<8>(s);
                    if (row / 4 == k / 4) {
                        KQ_acc[j] = score;
                    }
                }
            }
        } else {
#pragma unroll 2
            for (int k = 0; k < nbatch_fa; ++k) {
                const uint32_t * kv = reinterpret_cast<const uint32_t *>(KV_bf16[k]);
                float dot[cpw] = {};
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    float2 key;
                    if (use_k_eq_v && (p == 0 || p == 4)) {
                        key = k_eq_v_smem.K_rope_f32[k][(p / 4) * warp_size + tx];
                    } else {
                        const uint32_t bits = kv[p * warp_size + tx];
                        key = make_float2(__uint_as_float(bits << 16), __uint_as_float(bits & 0xFFFF0000u));
                    }
#pragma unroll
                    for (int jc0 = 0; jc0 < cpw; ++jc0) {
                        dot[jc0] = fmaf(key.x, Q_r[jc0][p].x, dot[jc0]);
                        dot[jc0] = fmaf(key.y, Q_r[jc0][p].y, dot[jc0]);
                    }
                }
#pragma unroll
                for (int jc0 = 0; jc0 < cpw; ++jc0) {
                    const float score = warp_reduce_sum<warp_size>(dot[jc0]);
                    if (row == k) {
                        KQ_acc[jc0] = score;
                    }
                }
            }
        }

        // 3. Apply softcap and mask before the online softmax.
        float KQ_reg[cpw];
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            if constexpr (use_logit_softcap) {
                KQ_acc[jc0] = logit_softcap * tanhf(KQ_acc[jc0]);
            }
            KQ_acc[jc0] = bias[jc0] == -INFINITY ? -INFINITY : KQ_acc[jc0] + bias[jc0];

            float KQ_max_new = fmaxf(KQ_max[jc0], KQ_acc[jc0] + FATTN_KQ_MAX_OFFSET);
            if constexpr (rs4) {
                KQ_max_new = fmaxf(KQ_max_new, ggml_cuda_shfl_xor(KQ_max_new, 16));
                KQ_max_new = fmaxf(KQ_max_new, ggml_cuda_shfl_xor(KQ_max_new, 8));
                KQ_max_new = warp_reduce_max<4>(KQ_max_new);
            } else {
                KQ_max_new = warp_reduce_max<16>(KQ_max_new);
            }

            const float KQ_max_scale = expf(KQ_max[jc0] - KQ_max_new);
            KQ_max[jc0] = KQ_max_new;

            const float val = expf(KQ_acc[jc0] - KQ_max_new);
            KQ_sum[jc0] = KQ_sum[jc0] * KQ_max_scale + val;
            KQ_reg[jc0] = val;

#pragma unroll
            for (int i = 0; i < 16; ++i) {
                VKQ[jc0][i] *= KQ_max_scale;
            }
        }

        // 4. Load 16 rows of V into shared memory (already resident when use_k_eq_v).
        if constexpr (!use_k_eq_v) {
            __syncthreads();
            fattn_tile_bf16_d512_load_kv<nwarps>(V_u4, s21, k_VKQ_0, nrows, KV_bf16);
            __syncthreads();
        }

        // 5. VKQ += V @ KQ in exact FP32 using 128-bit shared loads.
#pragma unroll 4
        for (int k = 0; k < nbatch_fa; ++k) {
            float kq_w[cpw];
#pragma unroll
            for (int jc0 = 0; jc0 < cpw; ++jc0) {
                const int lane = rs4 ? (k >> 2) | ((k & 3) << 3) : k;
                kq_w[jc0] = ggml_cuda_shfl(KQ_reg[jc0], lane, warp_size);
            }

#pragma unroll
            for (int p4 = 0; p4 < 2; ++p4) {
                const uint4 vp4 = KV_bf16[k][p4 * 32 + tx];
                const uint32_t vps[4] = { vp4.x, vp4.y, vp4.z, vp4.w };
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float v0 = __uint_as_float(vps[i] << 16);
                    const float v1 = __uint_as_float(vps[i] & 0xFFFF0000u);
#pragma unroll
                    for (int jc0 = 0; jc0 < cpw; ++jc0) {
                        VKQ[jc0][p4 * 8 + i * 2 + 0] = fmaf(kq_w[jc0], v0, VKQ[jc0][p4 * 8 + i * 2 + 0]);
                        VKQ[jc0][p4 * 8 + i * 2 + 1] = fmaf(kq_w[jc0], v1, VKQ[jc0][p4 * 8 + i * 2 + 1]);
                    }
                }
            }
        }

        // The next masked tile votes before it overwrites shared memory.
        if (!maskh && !mask_i32_s) {
            __syncthreads();
        }
    }

#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        if constexpr (rs4) {
            // Preserve the original row reduction order (8, 4, 2, 1). Lane bit 2 selects a duplicate.
            KQ_sum[jc0] = warp_reduce_sum<4>(KQ_sum[jc0]);
            KQ_sum[jc0] += ggml_cuda_shfl_xor(KQ_sum[jc0], 16);
            KQ_sum[jc0] += ggml_cuda_shfl_xor(KQ_sum[jc0], 8);
        } else {
            KQ_sum[jc0] = warp_reduce_sum<16>(KQ_sum[jc0]);
        }
    }

    if (sinks_ptr && blockIdx.y == 0) {
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            const int   jc   = ty * cpw + jc0;
            const float sink = sinks_ptr[head0 + jc % ncols2];

            const float KQ_max_new_j = fmaxf(KQ_max[jc0], sink);
            const float KQ_max_scale = expf(KQ_max[jc0] - KQ_max_new_j);
            KQ_max[jc0] = KQ_max_new_j;

            const float val = expf(sink - KQ_max[jc0]);
            KQ_sum[jc0] = KQ_sum[jc0] * KQ_max_scale + val;

#pragma unroll
            for (int i = 0; i < 16; ++i) {
                VKQ[jc0][i] *= KQ_max_scale;
            }
        }
    }

#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        const int jc = ty * cpw + jc0;
        const int j  = jc / ncols2;
        const int c  = jc % ncols2;

        if (ncols1 > 1 && col_Q_0 + j >= int(ne01.z)) {
            return;
        }

        const float rowsum = gridDim.y == 1 ? KQ_sum[jc0] : 1.0f;
        const int j_dst_unrolled = ((sequence * int(ne01.z) + col_Q_0 + j) * ne02 + head0 + c) * gridDim.y + blockIdx.y;

#pragma unroll
        for (int p4 = 0; p4 < 2; ++p4) {
            float4 out0 = make_float4(
                fattn_normalize(VKQ[jc0][p4 * 8 + 0], rowsum),
                fattn_normalize(VKQ[jc0][p4 * 8 + 1], rowsum),
                fattn_normalize(VKQ[jc0][p4 * 8 + 2], rowsum),
                fattn_normalize(VKQ[jc0][p4 * 8 + 3], rowsum));
            float4 out1 = make_float4(
                fattn_normalize(VKQ[jc0][p4 * 8 + 4], rowsum),
                fattn_normalize(VKQ[jc0][p4 * 8 + 5], rowsum),
                fattn_normalize(VKQ[jc0][p4 * 8 + 6], rowsum),
                fattn_normalize(VKQ[jc0][p4 * 8 + 7], rowsum));
            const int off = p4 * 256 + tx * 8;
            ggml_cuda_memcpy_1<sizeof(float4)>(&dst_ptr[int64_t(j_dst_unrolled) * DV + off + 0], &out0);
            ggml_cuda_memcpy_1<sizeof(float4)>(&dst_ptr[int64_t(j_dst_unrolled) * DV + off + 4], &out1);
        }

        if (gridDim.y != 1 && tx == 0) {
            dst_meta_ptr[j_dst_unrolled] = make_float2(KQ_max[jc0], KQ_sum[jc0]);
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, mask_i32_ptr, sinks_ptr, KV_max_ptr, dst_ptr, dst_meta_ptr, scale,
        logit_softcap, ne01, ne02, s01, s02, s03, ne11, ne12, s11, s12, s13, s21, s22, s23,
        ne32, ne33, s31, s32, s33, k_eq_v);
    NO_DEVICE_CODE;
#endif
}

template <int ncols1, int ncols2, bool use_logit_softcap, bool use_k_eq_v>
static void launch_fattn_bf16_d512(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    constexpr int DV        = 512;
    constexpr int warp_size = 32;
    constexpr int nbatch_fa = 16;
    constexpr int ncols     = ncols1 * ncols2;
    constexpr int nwarps    = fattn_tile_bf16_d512_nwarps(ncols);

    const ggml_tensor * Q      = dst->src[0];
    const ggml_tensor * K      = dst->src[1];
    const ggml_tensor * V      = dst->src[2];
    const ggml_tensor * mask   = dst->src[3];
    const ggml_tensor * sinks  = dst->src[4];
    const ggml_tensor * k_norm = use_k_eq_v ? dst->src[8] : nullptr;
    const ggml_tensor * k_pos  = use_k_eq_v ? dst->src[9] : nullptr;

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t main_stream = ctx.stream();
    const int id  = ggml_cuda_get_device();
    const int nsm = ggml_cuda_info().devices[id].nsm;

    ggml_cuda_pool_alloc<int>    KV_max(pool);
    ggml_cuda_pool_alloc<float>  dst_tmp(pool);
    ggml_cuda_pool_alloc<float2> dst_tmp_meta(pool);

    const int gqa_ratio    = Q->ne[2] / V->ne[2];
    const int ntiles_x     = (Q->ne[1] + ncols1 - 1) / ncols1;
    const int ntiles_z_gqa = (gqa_ratio + ncols2 - 1) / ncols2;
    const int ntiles_dst   = ntiles_x * ntiles_z_gqa * V->ne[2] * Q->ne[3];
    const int64_t n_kv     = V->ne[1];

    const bool implicit_mask = mask && mask->type == GGML_TYPE_I32;
    const bool scan_mask = mask && !implicit_mask && mask->ne[2] == 1 && mask->ne[1] / ncols1 >= ntiles_x &&
        n_kv % FATTN_KQ_STRIDE == 0 && (Q->ne[1] >= 1024 || Q->ne[3] > 1);
    if (scan_mask) {
        const int64_t s31 = mask->nb[1] / sizeof(half2);
        const int64_t s33 = mask->nb[3] / sizeof(half2);

        const dim3 blocks_num_KV_max(ntiles_x, Q->ne[3], 1);
        const dim3 block_dim_KV_max(FATTN_KQ_STRIDE / 2, 1, 1);
        const int iter_k = n_kv / FATTN_KQ_STRIDE;

        KV_max.alloc(blocks_num_KV_max.x * blocks_num_KV_max.y);
        ggml_cuda_kernel_launch_params lp_mask(blocks_num_KV_max, block_dim_KV_max, 0, main_stream);
        launch_fattn_mask_to_KV_max<ncols1>(lp_mask,
            (const half2 *) mask->data, KV_max.ptr, iter_k, s31, init_fastdiv_values(mask->ne[3]), s33);
        CUDA_CHECK(cudaGetLastError());
    }

    auto kernel = flash_attn_tile_bf16_d512<ncols1, ncols2, use_logit_softcap, use_k_eq_v>;
    const dim3 block_dim(warp_size, nwarps, 1);
    int max_blocks_per_sm = 1;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, kernel, block_dim.x * block_dim.y, 0));
    GGML_ASSERT(max_blocks_per_sm > 0);

    const int ntiles_KV = (n_kv + nbatch_fa - 1) / nbatch_fa;
    int parallel_blocks = std::min(max_blocks_per_sm, ntiles_KV);

    const int blocks_per_wave = nsm * max_blocks_per_sm;
    int nwaves_best = 0;
    int efficiency_percent_best = 0;
    for (int pb = parallel_blocks; pb <= ntiles_KV; ++pb) {
        const int nblocks_total = ntiles_dst * pb;
        const int nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
        const int eff = 100 * nblocks_total / (nwaves * blocks_per_wave);
        if (efficiency_percent_best >= 95 && nwaves > nwaves_best) {
            break;
        }
        if (eff > efficiency_percent_best) {
            nwaves_best = nwaves;
            efficiency_percent_best = eff;
            parallel_blocks = pb;
        }
    }

    const dim3 blocks_num(ntiles_x, parallel_blocks, ntiles_z_gqa * V->ne[2] * Q->ne[3]);
    if (parallel_blocks > 1) {
        dst_tmp.alloc(parallel_blocks * ggml_nelements(dst));
        dst_tmp_meta.alloc(parallel_blocks * ggml_nrows(dst));
    }

    float scale         = 1.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    fattn_bf16_d512_k_eq_v_rope k_eq_v = {};
    if constexpr (use_k_eq_v) {
        const float freq_base   = ggml_get_op_params_f32(dst,  5);
        const float freq_scale  = ggml_get_op_params_f32(dst,  6);
        const float ext_factor  = ggml_get_op_params_f32(dst,  7);
        const float attn_factor = ggml_get_op_params_f32(dst,  8);
        const float corr_dim0   = ggml_get_op_params_f32(dst,  9);
        const float corr_dim1   = ggml_get_op_params_f32(dst, 10);

        k_eq_v = {
            (const float   *) k_norm->data,
            (const int32_t *) k_pos->data,
            int32_t(k_pos->nb[1] / sizeof(int32_t)),
            powf(freq_base, -2.0f / float(DV)),
            freq_scale,
            ext_factor,
            attn_factor,
            corr_dim0,
            corr_dim1,
        };
    }

    const uint3 ne01 = init_fastdiv_values(Q->ne[1]);
    ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, main_stream);
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const float2 *) Q->data,
        (const uint4 *) K->data,
        (const uint4 *) V->data,
        (mask && !implicit_mask) ? (const half *) mask->data : nullptr,
        implicit_mask ? (const int2 *) mask->data : nullptr,
        sinks ? (const float *) sinks->data : nullptr,
        KV_max.ptr,
        parallel_blocks > 1 ? dst_tmp.ptr : (float *) dst->data,
        dst_tmp_meta.ptr,
        scale, logit_softcap,
        ne01, int32_t(Q->ne[2]),
        int32_t(Q->nb[1] / sizeof(float2)), int32_t(Q->nb[2] / sizeof(float2)), int32_t(Q->nb[3] / sizeof(float2)),
        int32_t(n_kv), int32_t(V->ne[2]),
        int32_t(K->nb[1] / sizeof(uint4)), int32_t(K->nb[2] / sizeof(uint4)), int64_t(K->nb[3] / sizeof(uint4)),
        int32_t(V->nb[1] / sizeof(uint4)), int32_t(V->nb[2] / sizeof(uint4)), int64_t(V->nb[3] / sizeof(uint4)),
        mask ? int32_t(mask->ne[2]) : 0, mask ? int32_t(mask->ne[3]) : 0,
        (mask && !implicit_mask) ? int32_t(mask->nb[1] / sizeof(half)) : 0,
        (mask && !implicit_mask) ? int64_t(mask->nb[2] / sizeof(half)) : 0,
        mask ? int64_t(mask->nb[3] / (implicit_mask ? sizeof(int2) : sizeof(half))) : 0,
        k_eq_v);
    CUDA_CHECK(cudaGetLastError());

    if (parallel_blocks > 1) {
        const dim3 block_dim_combine(DV, 1, 1);
        const dim3 blocks_num_combine(Q->ne[1], Q->ne[2], Q->ne[3]);
        const size_t nbytes_shared_combine = parallel_blocks * sizeof(float2);

        ggml_cuda_kernel_launch_params lp_combine(blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream);
        launch_fattn_combine_results<DV>(lp_combine,
            dst_tmp.ptr, dst_tmp_meta.ptr, (float *) dst->data, parallel_blocks);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int ncols2, bool use_logit_softcap, bool use_k_eq_v>
static void launch_fattn_tile_bf16_d512_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];

    if (Q->ne[1] > 16 / ncols2) {
        launch_fattn_bf16_d512<32 / ncols2, ncols2, use_logit_softcap, use_k_eq_v>(ctx, dst);
        return;
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] > 8 / ncols2) {
            launch_fattn_bf16_d512<16 / ncols2, ncols2, use_logit_softcap, use_k_eq_v>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 8) {
        if (Q->ne[1] > 4 / ncols2) {
            launch_fattn_bf16_d512<8 / ncols2, ncols2, use_logit_softcap, use_k_eq_v>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 4) {
        if (Q->ne[1] > 2 / ncols2) {
            launch_fattn_bf16_d512<4 / ncols2, ncols2, use_logit_softcap, use_k_eq_v>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 2) {
        launch_fattn_bf16_d512<2 / ncols2, ncols2, use_logit_softcap, use_k_eq_v>(ctx, dst);
        return;
    }

    GGML_ABORT("fatal error");
}

template <bool use_logit_softcap, bool use_k_eq_v>
static void launch_fattn_tile_bf16_d512_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    if (gqa_ratio % 8 == 0) {
        launch_fattn_tile_bf16_d512_switch_ncols1<8, use_logit_softcap, use_k_eq_v>(ctx, dst);
        return;
    }
    if (gqa_ratio % 4 == 0) {
        launch_fattn_tile_bf16_d512_switch_ncols1<4, use_logit_softcap, use_k_eq_v>(ctx, dst);
        return;
    }
    if (gqa_ratio % 2 == 0) {
        launch_fattn_tile_bf16_d512_switch_ncols1<2, use_logit_softcap, use_k_eq_v>(ctx, dst);
        return;
    }
    GGML_ABORT("fatal error");
}

bool ggml_cuda_flash_attn_ext_tile_can_use_bf16_d512(const int cc, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(cc, dst);
    return false;
#else
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_DP4A || cc >= GGML_CUDA_CC_VOLTA) {
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    if (Q->type != GGML_TYPE_F32 || K->ne[0] != 512 || V->ne[0] != 512) {
        return false;
    }
    if (K->type != GGML_TYPE_BF16 || V->type != GGML_TYPE_BF16) {
        return false;
    }
    if (K->nb[1] % sizeof(uint4) != 0 || V->nb[1] % sizeof(uint4) != 0) {
        return false;
    }
    if (dst->src[5] != nullptr || ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return false;
    }

    if (ggml_flash_attn_ext_has_k_eq_v_rope(dst)) {
        const int32_t n_rot_pairs = ggml_get_op_params_i32(dst, 11);
        if (n_rot_pairs != 64 || dst->src[8]->type != GGML_TYPE_F32 || dst->src[9]->type != GGML_TYPE_I32) {
            return false;
        }
    }

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    const bool mask_ok = mask != nullptr && mask->ne[2] == 1 && (
        mask->type == GGML_TYPE_F16 ||
        (mask->type == GGML_TYPE_I32 && mask->ne[0] == 2 && mask->ne[1] == K->ne[1] + Q->ne[1] && mask->ne[3] == Q->ne[3]));
    return mask_ok && max_bias == 0.0f &&
           K->ne[1] % FATTN_KQ_STRIDE == 0 && gqa_ratio % 2 == 0;
#endif
}

static void ggml_cuda_flash_attn_ext_tile_bf16_d512(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    float logit_softcap = 0.0f;
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    const bool use_k_eq_v = ggml_flash_attn_ext_has_k_eq_v_rope(dst);

    if (use_k_eq_v) {
        if (logit_softcap == 0.0f) {
            launch_fattn_tile_bf16_d512_switch_ncols2<false, true>(ctx, dst);
        } else {
            launch_fattn_tile_bf16_d512_switch_ncols2<true, true>(ctx, dst);
        }
    } else {
        if (logit_softcap == 0.0f) {
            launch_fattn_tile_bf16_d512_switch_ncols2<false, false>(ctx, dst);
        } else {
            launch_fattn_tile_bf16_d512_switch_ncols2<true, false>(ctx, dst);
        }
    }
}
