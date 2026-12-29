#pragma once

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "fattn-common.cuh"

// Compact shared-memory DP4A tile FlashAttention kernel for Pascal (sm_61/sm_62),
// specialized for DKQ == 512, DV == 512, Q8_0 K/V cache, and GQA (ncols2 >= 2).
// Q is quantized to symmetric q8_0 in shared memory so ncols=32 fits in 48 KiB
// and K @ Q runs on __dp4a instead of FP32 software dequantization.
// When use_k_eq_v is true, a single Q8_0 V cache is loaded once per tile:
// - unrotated dims (ib = 2..7, 10..15) fold attn_k_norm into Q and reuse V directly
// - rotated dims (ib = 0, 1 paired with 8, 9) apply attn_k_norm + NEOX RoPE on the fly

struct fattn_d512_k_eq_v_rope {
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
struct fattn_d512_k_eq_v_smem {
    int   K_rope_qs[1][1];
    float K_rope_d [1][1];
    float k_norm_s [1];
    float inv_freq_s[1];
};

template <>
struct fattn_d512_k_eq_v_smem<true> {
    int   K_rope_qs[32][33]; // 4 blocks (ib = 0, 1, 8, 9) * 8 int32 + 1 pad
    float K_rope_d [32][5];  // 4 blocks + 1 pad
    float k_norm_s [128];    // dims 0..63 and 256..319
    float inv_freq_s[64];    // powf(theta_scale, d0) for d0 = 0..63
};

static constexpr __host__ __device__ int fattn_tile_dp4a_d512_nwarps(const int ncols) {
    return ncols <= 8 ? ncols : (ncols == 16 ? 8 : 16);
}

static constexpr __host__ __device__ int fattn_tile_dp4a_d512_occupancy(const int ncols, const bool use_k_eq_v = false) {
    return (use_k_eq_v || ncols == 32) ? 1 : 2;
}

template <int nwarps>
static __device__ __forceinline__ void fattn_tile_dp4a_d512_load_kv(
        const block_q8_0 * __restrict__ kv_base,
        const int stride_kv,
        const int k_base,
        int   (&kv_qs)[32][129],
        float (&kv_d) [32][17]) {
    static_assert(sizeof(block_q8_0) == 34, "unexpected block_q8_0 size");
    static_assert(QK8_0 == 32, "unexpected QK8_0");

    const uint32_t tx = threadIdx.x;

#pragma unroll
    for (int r0 = 0; r0 < 32; r0 += nwarps) {
        const int row = r0 + threadIdx.y;
        const uint16_t * row_u16 = reinterpret_cast<const uint16_t *>(kv_base + int64_t(k_base + row) * stride_kv);
        uint16_t * dst_qs_u16 = reinterpret_cast<uint16_t *>(&kv_qs[row][0]);

        // 16 block_q8_0 per row = 272 uint16_t (17 uint16_t per block: 1 half d + 16 uint16_t qs).
#pragma unroll
        for (uint32_t u0 = 0; u0 < 272u; u0 += 32u) {
            const uint32_t u = u0 + tx;
            if (u0 + 32u <= 272u || u < 272u) {
                const uint16_t val = row_u16[u];
                const uint32_t ib  = (u * 3856u) >> 16; // exact u / 17 for 0 <= u < 272
                const uint32_t off = u - ib * 17u;
                if (off == 0u) {
                    half h;
                    memcpy(&h, &val, sizeof(half));
                    kv_d[row][ib] = __half2float(h);
                } else {
                    dst_qs_u16[ib * 16u + (off - 1u)] = val;
                }
            }
        }
    }
}

template <int ncols1, int ncols2, bool use_logit_softcap, bool use_k_eq_v>
static __device__ __forceinline__ void flash_attn_tile_dp4a_d512_body(
        const float2 * __restrict__ Q_ptr,
        const char   * __restrict__ K_ptr,
        const char   * __restrict__ V_ptr,
        const half   * __restrict__ mask_ptr,
        const float  * __restrict__ sinks_ptr,
        const int    * __restrict__ KV_max_ptr,
        float        * __restrict__ dst_ptr,
        float2       * __restrict__ dst_meta_ptr,
        const float scale,
        const float logit_softcap,
        const uint3   ne01, const int32_t ne02,
        const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne11, const int32_t ne12,
        const int32_t s11,  const int32_t s12,  const int64_t s13,
        const int32_t s21,  const int32_t s22,  const int64_t s23,
        const int32_t ne32, const int32_t ne33,
        const int32_t s31,  const int64_t s32,  const int64_t s33,
        const fattn_d512_k_eq_v_rope k_eq_v) {
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    constexpr int DV        = 512;
    constexpr int warp_size = 32;
    constexpr int nbatch_fa = 32;
    constexpr int ncols     = ncols1 * ncols2;
    constexpr int nwarps    = fattn_tile_dp4a_d512_nwarps(ncols);
    constexpr int cpw       = ncols / nwarps;
    static_assert(ncols % nwarps == 0 && cpw >= 1, "bad ncols / nwarps");
    static_assert(ncols2 >= 2, "dp4a d512 kernel requires GQA ncols2 >= 2");

    const int tx      = threadIdx.x;
    const int ty      = threadIdx.y;
    const int col_Q_0 = blockIdx.x * ncols1;

    const int sequence  = blockIdx.z / (ne02 / ncols2);
    const int head0     = blockIdx.z * ncols2 - sequence * ne02;
    const int gqa_ratio = ne02 / ne12;

    const float2     * Q_f2 = Q_ptr + int64_t(s03) * sequence + int64_t(s02) * head0;
    const block_q8_0 * K_q8 = reinterpret_cast<const block_q8_0 *>(K_ptr) + s13 * sequence + int64_t(s12) * (head0 / gqa_ratio);
    const block_q8_0 * V_q8 = reinterpret_cast<const block_q8_0 *>(V_ptr) + s23 * sequence + int64_t(s22) * (head0 / gqa_ratio);
    const half       * maskh = mask_ptr ? mask_ptr + s33 * (sequence % ne33) + s32 * (head0 % ne32) : nullptr;

    // Padded row strides (+1) eliminate shared-memory bank conflicts across 32 threads.
    __shared__ int   Q_qs [ncols][128];
    __shared__ float Q_d  [ncols][16];
    __shared__ int   KV_qs[nbatch_fa][129];
    __shared__ float KV_d [nbatch_fa][17];
    __shared__ float KQ   [ncols][nbatch_fa];
    __shared__ fattn_d512_k_eq_v_smem<use_k_eq_v> k_eq_v_smem;

    float VKQ[cpw][16];
    float KQ_max[cpw];
    float KQ_sum[cpw];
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

    if constexpr (use_k_eq_v) {
        const int tid      = ty * warp_size + tx;
        const int nthreads = nwarps * warp_size;
        for (int i = tid; i < 128; i += nthreads) {
            const int src_d = i < 64 ? i : (i + 192); // dims 0..63 and 256..319
            k_eq_v_smem.k_norm_s[i] = k_eq_v.k_norm[src_d];
            if (i < 64) {
                k_eq_v_smem.inv_freq_s[i] = powf(k_eq_v.theta_scale, static_cast<float>(i));
            }
        }
    }

    // Load Q and quantize each 32-element block to symmetric q8_0.
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        const int jc = ty * cpw + jc0;
        const int j  = jc / ncols2;
        const int c  = jc % ncols2;
        const float2 * Q_col = Q_f2 + int64_t(c) * s02 + int64_t(fastmodulo(col_Q_0 + j, ne01)) * s01;

#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 q01 = Q_col[p * 64 + tx * 2 + 0];
            const float2 q23 = Q_col[p * 64 + tx * 2 + 1];
            float v0 = q01.x * scale;
            float v1 = q01.y * scale;
            float v2 = q23.x * scale;
            float v3 = q23.y * scale;

            if constexpr (use_k_eq_v) {
                const int ib = p * 4 + (tx >> 3);
                // Fold k_norm into Q for unrotated blocks (ib = 2..7 and 10..15).
                if ((ib & 7) >= 2) {
                    const int d = p * 128 + tx * 4;
                    v0 *= k_eq_v.k_norm[d + 0];
                    v1 *= k_eq_v.k_norm[d + 1];
                    v2 *= k_eq_v.k_norm[d + 2];
                    v3 *= k_eq_v.k_norm[d + 3];
                }
            }

            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 4, warp_size));
            amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 2, warp_size));
            amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, 1, warp_size));

            const float d     = amax / 127.0f;
            const float inv_d = amax > 0.0f ? 127.0f / amax : 0.0f;

            int q32 = 0;
            int8_t * q8 = reinterpret_cast<int8_t *>(&q32);
            q8[0] = static_cast<int8_t>(__float2int_rn(v0 * inv_d));
            q8[1] = static_cast<int8_t>(__float2int_rn(v1 * inv_d));
            q8[2] = static_cast<int8_t>(__float2int_rn(v2 * inv_d));
            q8[3] = static_cast<int8_t>(__float2int_rn(v3 * inv_d));

            Q_qs[jc][p * 32 + tx] = q32;
            if ((tx & 7) == 0) {
                Q_d[jc][p * 4 + (tx >> 3)] = d;
            }
        }
    }

    __syncthreads();

    const int k_VKQ_max = KV_max_ptr ? KV_max_ptr[sequence * gridDim.x + blockIdx.x] : ne11;
    const int32_t * k_pos_seq = use_k_eq_v ? (k_eq_v.k_pos + int64_t(sequence) * k_eq_v.s_k_pos) : nullptr;

    for (int k_VKQ_0 = blockIdx.y * nbatch_fa; k_VKQ_0 < k_VKQ_max; k_VKQ_0 += gridDim.y * nbatch_fa) {
        // 1. Load 32 rows of K (or shared V when use_k_eq_v) into shared memory.
        fattn_tile_dp4a_d512_load_kv<nwarps>(use_k_eq_v ? V_q8 : K_q8, use_k_eq_v ? s21 : s11, k_VKQ_0, KV_qs, KV_d);
        __syncthreads();

        // 1b. Reconstruct rotated K blocks (ib = 0, 1 paired with 8, 9) from V in shared memory.
        if constexpr (use_k_eq_v) {
#pragma unroll
            for (int task = ty; task < nbatch_fa * 2; task += nwarps) {
                const int row = task >> 1;
                const int pg  = task & 1; // 0 -> dims 0..31 & 256..287; 1 -> dims 32..63 & 288..319
                const int d0  = pg * 32 + tx;
                const int ib0 = pg;
                const int ib1 = 8 + pg;

                const int shift = (tx & 3) * 8;
                const int q32_0 = KV_qs[row][ib0 * 8 + (tx >> 2)];
                const int q32_1 = KV_qs[row][ib1 * 8 + (tx >> 2)];

                const float v0 = static_cast<float>(static_cast<int8_t>(q32_0 >> shift)) * KV_d[row][ib0] * k_eq_v_smem.k_norm_s[d0];
                const float v1 = static_cast<float>(static_cast<int8_t>(q32_1 >> shift)) * KV_d[row][ib1] * k_eq_v_smem.k_norm_s[64 + d0];

                const int32_t pos = k_pos_seq[k_VKQ_0 + row];
                const float theta_extrap = static_cast<float>(pos) * k_eq_v_smem.inv_freq_s[d0];
                float theta  = k_eq_v.freq_scale * theta_extrap;
                float mscale = k_eq_v.attn_factor;
                if (k_eq_v.ext_factor != 0.0f) {
                    const float y = (static_cast<float>(d0) - k_eq_v.corr_dim0) / fmaxf(0.001f, k_eq_v.corr_dim1 - k_eq_v.corr_dim0);
                    const float ramp_mix = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * k_eq_v.ext_factor;
                    theta = theta * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
                    mscale *= 1.0f + 0.1f * logf(1.0f / k_eq_v.freq_scale);
                }

                float sin_t, cos_t;
                sincosf(theta, &sin_t, &cos_t);
                cos_t *= mscale;
                sin_t *= mscale;

                const float k0 = v0 * cos_t - v1 * sin_t;
                const float k1 = v0 * sin_t + v1 * cos_t;

                const float amax0 = warp_reduce_max<warp_size>(fabsf(k0));
                const float amax1 = warp_reduce_max<warp_size>(fabsf(k1));

                const float d_r0   = amax0 / 127.0f;
                const float inv_d0 = amax0 > 0.0f ? 127.0f / amax0 : 0.0f;
                const float d_r1   = amax1 / 127.0f;
                const float inv_d1 = amax1 > 0.0f ? 127.0f / amax1 : 0.0f;

                const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(k0 * inv_d0)));
                const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(k1 * inv_d1)));

                // Pack 4 consecutive lanes into one int32 using 2 xor shuffles.
                const uint32_t u01_0 = b0 | (ggml_cuda_shfl_xor(b0, 1, warp_size) << 8);
                const uint32_t p0    = u01_0 | (ggml_cuda_shfl_xor(u01_0, 2, warp_size) << 16);

                const uint32_t u01_1 = b1 | (ggml_cuda_shfl_xor(b1, 1, warp_size) << 8);
                const uint32_t p1    = u01_1 | (ggml_cuda_shfl_xor(u01_1, 2, warp_size) << 16);

                if ((tx & 3) == 0) {
                    k_eq_v_smem.K_rope_qs[row][pg * 8 + (tx >> 2)]       = static_cast<int>(p0);
                    k_eq_v_smem.K_rope_qs[row][(2 + pg) * 8 + (tx >> 2)] = static_cast<int>(p1);
                }
                if (tx == 0) {
                    k_eq_v_smem.K_rope_d[row][pg]     = d_r0;
                    k_eq_v_smem.K_rope_d[row][2 + pg] = d_r1;
                }
            }
            __syncthreads();
        }

        // 2. KQ = K @ Q via DP4A (16 blocks of 32 = 512 dims, no inner syncthreads).
        float KQ_acc[cpw];
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            KQ_acc[jc0] = 0.0f;
        }

#pragma unroll 2
        for (int ib = 0; ib < 16; ++ib) {
            float d_K;
            int k_qs[8];
            if constexpr (use_k_eq_v) {
                if ((ib & 7) < 2) {
                    const int rb = ib < 2 ? ib : (ib - 6); // 0->0, 1->1, 8->2, 9->3
                    d_K = k_eq_v_smem.K_rope_d[tx][rb];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        k_qs[i] = k_eq_v_smem.K_rope_qs[tx][rb * 8 + i];
                    }
                } else {
                    d_K = KV_d[tx][ib];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        k_qs[i] = KV_qs[tx][ib * 8 + i];
                    }
                }
            } else {
                d_K = KV_d[tx][ib];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    k_qs[i] = KV_qs[tx][ib * 8 + i];
                }
            }
#pragma unroll
            for (int jc0 = 0; jc0 < cpw; ++jc0) {
                const int   jc  = ty * cpw + jc0;
                const float d_Q = Q_d[jc][ib];
                int sumi = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sumi = ggml_cuda_dp4a(k_qs[i], Q_qs[jc][ib * 8 + i], sumi);
                }
                KQ_acc[jc0] += (d_K * d_Q) * static_cast<float>(sumi);
            }
        }

        // 3. Softcap, mask, online softmax, and rescale VKQ.
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            const int jc = ty * cpw + jc0;
            const int j  = fastmodulo(col_Q_0 + jc / ncols2, ne01);

            if constexpr (use_logit_softcap) {
                KQ_acc[jc0] = logit_softcap * tanhf(KQ_acc[jc0]);
            }

            if (maskh) {
                KQ_acc[jc0] += __half2float(maskh[int64_t(j) * s31 + k_VKQ_0 + tx]);
            }

            float KQ_max_new = fmaxf(KQ_max[jc0], KQ_acc[jc0] + FATTN_KQ_MAX_OFFSET);
            KQ_max_new = warp_reduce_max<warp_size>(KQ_max_new);

            const float KQ_max_scale = expf(KQ_max[jc0] - KQ_max_new);
            KQ_max[jc0] = KQ_max_new;

            const float val = expf(KQ_acc[jc0] - KQ_max_new);
            KQ_sum[jc0] = KQ_sum[jc0] * KQ_max_scale + val;
            KQ[jc][tx]  = val;

#pragma unroll
            for (int i = 0; i < 16; ++i) {
                VKQ[jc0][i] *= KQ_max_scale;
            }
        }

        __syncthreads();

        // 4. Load 32 rows of V into shared memory (already resident when use_k_eq_v).
        if constexpr (!use_k_eq_v) {
            fattn_tile_dp4a_d512_load_kv<nwarps>(V_q8, s21, k_VKQ_0, KV_qs, KV_d);
            __syncthreads();
        }

        // 5. VKQ += V @ KQ in exact FP32.
#pragma unroll 4
        for (int k = 0; k < nbatch_fa; ++k) {
            float kq_w[cpw];
#pragma unroll
            for (int jc0 = 0; jc0 < cpw; ++jc0) {
                kq_w[jc0] = KQ[ty * cpw + jc0][k];
            }

#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int   v_q32 = KV_qs[k][p * 32 + tx];
                const float d_V   = KV_d [k][p * 4 + (tx >> 3)];

                const float v0 = static_cast<float>(static_cast<int8_t>(v_q32 >>  0));
                const float v1 = static_cast<float>(static_cast<int8_t>(v_q32 >>  8));
                const float v2 = static_cast<float>(static_cast<int8_t>(v_q32 >> 16));
                const float v3 = static_cast<float>(static_cast<int8_t>(v_q32 >> 24));

#pragma unroll
                for (int jc0 = 0; jc0 < cpw; ++jc0) {
                    const float w = kq_w[jc0] * d_V;
                    VKQ[jc0][p * 4 + 0] += w * v0;
                    VKQ[jc0][p * 4 + 1] += w * v1;
                    VKQ[jc0][p * 4 + 2] += w * v2;
                    VKQ[jc0][p * 4 + 3] += w * v3;
                }
            }
        }

        __syncthreads();
    }

#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        KQ_sum[jc0] = warp_reduce_sum<warp_size>(KQ_sum[jc0]);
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
        for (int p = 0; p < 4; ++p) {
            float4 out;
            out.x = fattn_normalize(VKQ[jc0][p * 4 + 0], rowsum);
            out.y = fattn_normalize(VKQ[jc0][p * 4 + 1], rowsum);
            out.z = fattn_normalize(VKQ[jc0][p * 4 + 2], rowsum);
            out.w = fattn_normalize(VKQ[jc0][p * 4 + 3], rowsum);
            ggml_cuda_memcpy_1<sizeof(float4)>(&dst_ptr[int64_t(j_dst_unrolled) * DV + p * 128 + tx * 4], &out);
        }

        if (gridDim.y != 1 && tx == 0) {
            dst_meta_ptr[j_dst_unrolled] = make_float2(KQ_max[jc0], KQ_sum[jc0]);
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, dst_ptr, dst_meta_ptr, scale,
        logit_softcap, ne01, ne02, s01, s02, s03, ne11, ne12, s11, s12, s13, s21, s22, s23,
        ne32, ne33, s31, s32, s33, k_eq_v);
    NO_DEVICE_CODE;
#endif
}

template <int ncols1, int ncols2, bool use_logit_softcap>
__launch_bounds__(fattn_tile_dp4a_d512_nwarps(ncols1 * ncols2) * 32, fattn_tile_dp4a_d512_occupancy(ncols1 * ncols2, false))
static __global__ void flash_attn_tile_dp4a_d512(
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
    GGML_UNUSED_VARS(KV_rows_ptr, max_bias, m0, m1, n_head_log2, ne00, ne03, ne10, ne13, ne31, bias);
    const fattn_d512_k_eq_v_rope dummy_k_eq_v = {};
    flash_attn_tile_dp4a_d512_body<ncols1, ncols2, use_logit_softcap, false>(
        Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, dst_ptr, dst_meta_ptr,
        scale, logit_softcap,
        ne01, ne02, s01, s02, s03,
        ne11, ne12, s11, s12, s13,
        s21, s22, s23,
        ne32, ne33, s31, s32, s33,
        dummy_k_eq_v);
}

template <int ncols1, int ncols2, bool use_logit_softcap>
__launch_bounds__(fattn_tile_dp4a_d512_nwarps(ncols1 * ncols2) * 32, fattn_tile_dp4a_d512_occupancy(ncols1 * ncols2, true))
static __global__ void flash_attn_tile_dp4a_d512_k_eq_v(
        const float2 * __restrict__ Q_ptr,
        const char   * __restrict__ V_ptr,
        const half   * __restrict__ mask_ptr,
        const float  * __restrict__ sinks_ptr,
        const int    * __restrict__ KV_max_ptr,
        float        * __restrict__ dst_ptr,
        float2       * __restrict__ dst_meta_ptr,
        const float scale,
        const float logit_softcap,
        const uint3   ne01, const int32_t ne02,
        const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne11, const int32_t ne12,
        const int32_t s21,  const int32_t s22,  const int64_t s23,
        const int32_t ne32, const int32_t ne33,
        const int32_t s31,  const int64_t s32,  const int64_t s33,
        const fattn_d512_k_eq_v_rope k_eq_v) {
    flash_attn_tile_dp4a_d512_body<ncols1, ncols2, use_logit_softcap, true>(
        Q_ptr, V_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, dst_ptr, dst_meta_ptr,
        scale, logit_softcap,
        ne01, ne02, s01, s02, s03,
        ne11, ne12, s21, s22, s23,
        s21, s22, s23,
        ne32, ne33, s31, s32, s33,
        k_eq_v);
}

template <int ncols1, int ncols2, bool use_logit_softcap>
static void launch_fattn_d512_k_eq_v(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    constexpr int DV        = 512;
    constexpr int warp_size = 32;
    constexpr int nbatch_fa = 32;
    constexpr int ncols     = ncols1 * ncols2;
    constexpr int nwarps    = fattn_tile_dp4a_d512_nwarps(ncols);

    const ggml_tensor * Q      = dst->src[0];
    const ggml_tensor * V      = dst->src[2];
    const ggml_tensor * mask   = dst->src[3];
    const ggml_tensor * sinks  = dst->src[4];
    const ggml_tensor * k_norm = dst->src[8];
    const ggml_tensor * k_pos  = dst->src[9];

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

    const bool scan_mask = mask && mask->ne[2] == 1 && mask->ne[1] / ncols1 >= ntiles_x &&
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

    auto kernel = flash_attn_tile_dp4a_d512_k_eq_v<ncols1, ncols2, use_logit_softcap>;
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

    const float freq_base   = ggml_get_op_params_f32(dst,  5);
    const float freq_scale  = ggml_get_op_params_f32(dst,  6);
    const float ext_factor  = ggml_get_op_params_f32(dst,  7);
    const float attn_factor = ggml_get_op_params_f32(dst,  8);
    const float corr_dim0   = ggml_get_op_params_f32(dst,  9);
    const float corr_dim1   = ggml_get_op_params_f32(dst, 10);

    const fattn_d512_k_eq_v_rope k_eq_v = {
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

    const uint3 ne01 = init_fastdiv_values(Q->ne[1]);
    ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, main_stream);
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const float2 *) Q->data,
        (const char *) V->data,
        mask ? (const half *) mask->data : nullptr,
        sinks ? (const float *) sinks->data : nullptr,
        KV_max.ptr,
        parallel_blocks > 1 ? dst_tmp.ptr : (float *) dst->data,
        dst_tmp_meta.ptr,
        scale, logit_softcap,
        ne01, int32_t(Q->ne[2]),
        int32_t(Q->nb[1] / sizeof(float2)), int32_t(Q->nb[2] / sizeof(float2)), int32_t(Q->nb[3] / sizeof(float2)),
        int32_t(n_kv), int32_t(V->ne[2]),
        int32_t(V->nb[1] / sizeof(block_q8_0)), int32_t(V->nb[2] / sizeof(block_q8_0)), int64_t(V->nb[3] / sizeof(block_q8_0)),
        mask ? int32_t(mask->ne[2]) : 0, mask ? int32_t(mask->ne[3]) : 0,
        mask ? int32_t(mask->nb[1] / sizeof(half)) : 0,
        mask ? int64_t(mask->nb[2] / sizeof(half)) : 0,
        mask ? int64_t(mask->nb[3] / sizeof(half)) : 0,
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

    if (getenv("LLAMA_DEBUG_KEQV") != nullptr) {
        static bool printed = false;
        if (!printed) {
            printed = true;
            CUDA_CHECK(cudaStreamSynchronize(main_stream));

            const int n_chk = int(n_kv < 32 ? n_kv : 32);
            const int j_dbg = int(Q->ne[1] > 1 ? (Q->ne[1] - 1 < 5 ? Q->ne[1] - 1 : 5) : 0);

            int32_t    h_kpos[32] = {};
            float      h_knorm[512] = {};
            float      h_q[512] = {};
            ggml_fp16_t h_mask[32] = {};
            block_q8_0 h_v[32][16];
            float      h_dst[512] = {};

            CUDA_CHECK(cudaMemcpy(h_kpos, k_pos->data, n_chk * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_knorm, k_norm->data, 512 * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_q, (const char *) Q->data + j_dbg * Q->nb[1], 512 * sizeof(float), cudaMemcpyDeviceToHost));
            if (mask) {
                CUDA_CHECK(cudaMemcpy(h_mask, (const char *) mask->data + j_dbg * mask->nb[1], n_chk * sizeof(ggml_fp16_t), cudaMemcpyDeviceToHost));
            }
            for (int r = 0; r < n_chk; ++r) {
                CUDA_CHECK(cudaMemcpy(h_v[r], (const char *) V->data + r * V->nb[1], 16 * sizeof(block_q8_0), cudaMemcpyDeviceToHost));
            }
            CUDA_CHECK(cudaMemcpy(h_dst, (const char *) dst->data + j_dbg * dst->nb[2], 512 * sizeof(float), cudaMemcpyDeviceToHost));

            fprintf(stderr, "[KEQV_DBG] Q=[%lld,%lld,%lld,%lld] V=[%lld,%lld,%lld,%lld] V.nb=[%zu,%zu,%zu] ncols=%dx%d pb=%d j_dbg=%d\n",
                (long long) Q->ne[0], (long long) Q->ne[1], (long long) Q->ne[2], (long long) Q->ne[3],
                (long long) V->ne[0], (long long) V->ne[1], (long long) V->ne[2], (long long) V->ne[3],
                V->nb[1], V->nb[2], V->nb[3], ncols1, ncols2, parallel_blocks, j_dbg);
            fprintf(stderr, "[KEQV_DBG] scale=%.6f softcap=%.6f fbase=%.1f fscale=%.6f ext=%.6f attn=%.6f cd=[%.3f,%.3f] tscale=%.6f\n",
                scale, logit_softcap, freq_base, freq_scale, ext_factor, attn_factor, corr_dim0, corr_dim1, k_eq_v.theta_scale);
            fprintf(stderr, "[KEQV_DBG] k_pos[0..7]=%d %d %d %d %d %d %d %d\n",
                h_kpos[0], h_kpos[1], h_kpos[2], h_kpos[3], h_kpos[4], h_kpos[5], h_kpos[6], h_kpos[7]);
            fprintf(stderr, "[KEQV_DBG] k_norm[0..3]=%.4f %.4f %.4f %.4f [64..67]=%.4f %.4f %.4f %.4f [256..259]=%.4f %.4f %.4f %.4f\n",
                h_knorm[0], h_knorm[1], h_knorm[2], h_knorm[3],
                h_knorm[64], h_knorm[65], h_knorm[66], h_knorm[67],
                h_knorm[256], h_knorm[257], h_knorm[258], h_knorm[259]);
            fprintf(stderr, "[KEQV_DBG] mask[0..7]=%.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f Q[0..3]=%.4f %.4f %.4f %.4f\n",
                ggml_fp16_to_fp32(h_mask[0]), ggml_fp16_to_fp32(h_mask[1]), ggml_fp16_to_fp32(h_mask[2]), ggml_fp16_to_fp32(h_mask[3]),
                ggml_fp16_to_fp32(h_mask[4]), ggml_fp16_to_fp32(h_mask[5]), ggml_fp16_to_fp32(h_mask[6]), ggml_fp16_to_fp32(h_mask[7]),
                h_q[0], h_q[1], h_q[2], h_q[3]);

            float vf[32][512];
            float scores[32];
            float smax = -1e30f;
            for (int r = 0; r < n_chk; ++r) {
                for (int ib = 0; ib < 16; ++ib) {
                    ggml_fp16_t d16;
                    memcpy(&d16, &h_v[r][ib].d, sizeof(d16));
                    const float d = ggml_fp16_to_fp32(d16);
                    for (int l = 0; l < 32; ++l) {
                        vf[r][ib * 32 + l] = d * float(h_v[r][ib].qs[l]);
                    }
                }
                float kf[512];
                for (int d = 0; d < 512; ++d) {
                    kf[d] = vf[r][d] * h_knorm[d];
                }
                for (int d0 = 0; d0 < 64; ++d0) {
                    const float th = float(h_kpos[r]) * powf(k_eq_v.theta_scale, float(d0)) * freq_scale;
                    const float c = cosf(th) * attn_factor;
                    const float s = sinf(th) * attn_factor;
                    const float x0 = kf[d0];
                    const float x1 = kf[256 + d0];
                    kf[d0]       = x0 * c - x1 * s;
                    kf[256 + d0] = x0 * s + x1 * c;
                }
                float dot = 0.0f;
                for (int d = 0; d < 512; ++d) {
                    dot += h_q[d] * kf[d];
                }
                dot *= scale;
                if (mask) {
                    dot += ggml_fp16_to_fp32(h_mask[r]);
                }
                scores[r] = dot;
                if (dot > smax) {
                    smax = dot;
                }
            }
            float ssum = 0.0f;
            float ref[512] = {};
            for (int r = 0; r < n_chk; ++r) {
                const float w = expf(scores[r] - smax);
                ssum += w;
                for (int d = 0; d < 512; ++d) {
                    ref[d] += w * vf[r][d];
                }
            }
            float max_diff = 0.0f;
            int bad = 0;
            for (int d = 0; d < 512; ++d) {
                ref[d] /= ssum;
                if (!std::isfinite(h_dst[d])) {
                    ++bad;
                } else {
                    const float diff = fabsf(h_dst[d] - ref[d]);
                    if (diff > max_diff) {
                        max_diff = diff;
                    }
                }
            }
            ggml_fp16_t v0d;
            memcpy(&v0d, &h_v[0][0].d, sizeof(v0d));
            fprintf(stderr, "[KEQV_DBG] V[0][0].d=%.6f scores[0..7]=%.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f\n",
                ggml_fp16_to_fp32(v0d), scores[0], scores[1], scores[2], scores[3], scores[4], scores[5], scores[6], scores[7]);
            fprintf(stderr, "[KEQV_DBG] GPU[0..7]=%.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",
                h_dst[0], h_dst[1], h_dst[2], h_dst[3], h_dst[4], h_dst[5], h_dst[6], h_dst[7]);
            fprintf(stderr, "[KEQV_DBG] REF[0..7]=%.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f max_diff=%.6f nonfinite=%d\n",
                ref[0], ref[1], ref[2], ref[3], ref[4], ref[5], ref[6], ref[7], max_diff, bad);
        }
    }
}

template <int ncols1, int ncols2, bool use_logit_softcap, bool use_k_eq_v>
static void launch_fattn_tile_dp4a_d512_dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if constexpr (use_k_eq_v) {
        launch_fattn_d512_k_eq_v<ncols1, ncols2, use_logit_softcap>(ctx, dst);
    } else {
        constexpr int DV        = 512;
        constexpr int warp_size = 32;
        constexpr int nbatch_fa = 32;
        constexpr int nwarps    = fattn_tile_dp4a_d512_nwarps(ncols1 * ncols2);
        fattn_kernel_t kernel   = flash_attn_tile_dp4a_d512<ncols1, ncols2, use_logit_softcap>;
        launch_fattn<DV, ncols1, ncols2, block_q8_0, block_q8_0>(
            ctx, dst, kernel, nwarps, 0, nbatch_fa, false, false, false, false, warp_size);
    }
}

template <int ncols2, bool use_logit_softcap, bool use_k_eq_v>
static void launch_fattn_tile_dp4a_d512_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];

    if (Q->ne[1] > 16 / ncols2) {
        launch_fattn_tile_dp4a_d512_dispatch<32 / ncols2, ncols2, use_logit_softcap, use_k_eq_v>(ctx, dst);
        return;
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] > 8 / ncols2) {
            launch_fattn_tile_dp4a_d512_dispatch<16 / ncols2, ncols2, use_logit_softcap, use_k_eq_v>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 8) {
        if (Q->ne[1] > 4 / ncols2) {
            launch_fattn_tile_dp4a_d512_dispatch<8 / ncols2, ncols2, use_logit_softcap, use_k_eq_v>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 4) {
        if (Q->ne[1] > 2 / ncols2) {
            launch_fattn_tile_dp4a_d512_dispatch<4 / ncols2, ncols2, use_logit_softcap, use_k_eq_v>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 2) {
        launch_fattn_tile_dp4a_d512_dispatch<2 / ncols2, ncols2, use_logit_softcap, use_k_eq_v>(ctx, dst);
        return;
    }

    GGML_ABORT("fatal error");
}

template <bool use_logit_softcap, bool use_k_eq_v>
static void launch_fattn_tile_dp4a_d512_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    if (gqa_ratio % 8 == 0) {
        launch_fattn_tile_dp4a_d512_switch_ncols1<8, use_logit_softcap, use_k_eq_v>(ctx, dst);
        return;
    }
    if (gqa_ratio % 4 == 0) {
        launch_fattn_tile_dp4a_d512_switch_ncols1<4, use_logit_softcap, use_k_eq_v>(ctx, dst);
        return;
    }
    if (gqa_ratio % 2 == 0) {
        launch_fattn_tile_dp4a_d512_switch_ncols1<2, use_logit_softcap, use_k_eq_v>(ctx, dst);
        return;
    }
    GGML_ABORT("fatal error");
}

bool ggml_cuda_flash_attn_ext_tile_can_use_dp4a_d512(const int cc, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(cc, dst);
    return false;
#else
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_DP4A || cc >= GGML_CUDA_CC_VOLTA) {
        return false;
    }
    if constexpr (!GGML_CUDA_FA_Q8_0_Q8_0) {
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    if (K->ne[0] != 512 || V->ne[0] != 512) {
        return false;
    }
    if (K->type != GGML_TYPE_Q8_0 || V->type != GGML_TYPE_Q8_0) {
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
    return mask != nullptr && mask->ne[2] == 1 && max_bias == 0.0f &&
           K->ne[1] % FATTN_KQ_STRIDE == 0 && gqa_ratio % 2 == 0;
#endif
}

static void ggml_cuda_flash_attn_ext_tile_dp4a_d512(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    float logit_softcap = 0.0f;
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    const bool use_k_eq_v = ggml_flash_attn_ext_has_k_eq_v_rope(dst);

    if (use_k_eq_v) {
        if (logit_softcap == 0.0f) {
            launch_fattn_tile_dp4a_d512_switch_ncols2<false, true>(ctx, dst);
        } else {
            launch_fattn_tile_dp4a_d512_switch_ncols2<true, true>(ctx, dst);
        }
    } else {
        if (logit_softcap == 0.0f) {
            launch_fattn_tile_dp4a_d512_switch_ncols2<false, false>(ctx, dst);
        } else {
            launch_fattn_tile_dp4a_d512_switch_ncols2<true, false>(ctx, dst);
        }
    }
}
