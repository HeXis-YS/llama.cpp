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

static constexpr __host__ __device__ int fattn_tile_dp4a_d512_nwarps(const int ncols) {
    return ncols <= 8 ? ncols : (ncols == 16 ? 8 : 16);
}

static constexpr __host__ __device__ int fattn_tile_dp4a_d512_occupancy(const int ncols) {
    return ncols == 32 ? 1 : 2;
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

template <int ncols1, int ncols2, bool use_logit_softcap>
__launch_bounds__(fattn_tile_dp4a_d512_nwarps(ncols1 * ncols2) * 32, fattn_tile_dp4a_d512_occupancy(ncols1 * ncols2))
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
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    GGML_UNUSED_VARS(KV_rows_ptr, max_bias, m0, m1, n_head_log2, ne00, ne03, ne10, ne13, ne31, bias);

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
            const float v0 = q01.x * scale;
            const float v1 = q01.y * scale;
            const float v2 = q23.x * scale;
            const float v3 = q23.y * scale;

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

    for (int k_VKQ_0 = blockIdx.y * nbatch_fa; k_VKQ_0 < k_VKQ_max; k_VKQ_0 += gridDim.y * nbatch_fa) {
        // 1. Load 32 rows of K into shared memory.
        fattn_tile_dp4a_d512_load_kv<nwarps>(K_q8, s11, k_VKQ_0, KV_qs, KV_d);
        __syncthreads();

        // 2. KQ = K @ Q via DP4A (16 blocks of 32 = 512 dims, no inner syncthreads).
        float KQ_acc[cpw];
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            KQ_acc[jc0] = 0.0f;
        }

#pragma unroll 2
        for (int ib = 0; ib < 16; ++ib) {
            const float d_K = KV_d[tx][ib];
            int k_qs[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                k_qs[i] = KV_qs[tx][ib * 8 + i];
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

        // 4. Load 32 rows of V into shared memory.
        fattn_tile_dp4a_d512_load_kv<nwarps>(V_q8, s21, k_VKQ_0, KV_qs, KV_d);
        __syncthreads();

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
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, KV_rows_ptr, dst_ptr, dst_meta_ptr, scale,
        max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03,
              s01,  s02,  s03,
        ne10, ne11, ne12, ne13,
              s11,  s12,  s13,
              s21,  s22,  s23,
              ne31, ne32, ne33,
              s31,  s32,  s33, bias);
    NO_DEVICE_CODE;
#endif
}

template <int ncols2, bool use_logit_softcap>
static void launch_fattn_tile_dp4a_d512_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];

    constexpr int DV        = 512;
    constexpr int warp_size = 32;
    constexpr int nbatch_fa = 32;
    constexpr size_t nbytes_shared = 0;

    if (Q->ne[1] > 16 / ncols2) {
        constexpr int cols_per_block = 32;
        constexpr int nwarps = fattn_tile_dp4a_d512_nwarps(cols_per_block);
        fattn_kernel_t kernel = flash_attn_tile_dp4a_d512<cols_per_block / ncols2, ncols2, use_logit_softcap>;
        launch_fattn<DV, cols_per_block / ncols2, ncols2, block_q8_0, block_q8_0>(
            ctx, dst, kernel, nwarps, nbytes_shared, nbatch_fa, false, false, false, false, warp_size);
        return;
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] > 8 / ncols2) {
            constexpr int cols_per_block = 16;
            constexpr int nwarps = fattn_tile_dp4a_d512_nwarps(cols_per_block);
            fattn_kernel_t kernel = flash_attn_tile_dp4a_d512<cols_per_block / ncols2, ncols2, use_logit_softcap>;
            launch_fattn<DV, cols_per_block / ncols2, ncols2, block_q8_0, block_q8_0>(
                ctx, dst, kernel, nwarps, nbytes_shared, nbatch_fa, false, false, false, false, warp_size);
            return;
        }
    }

    if constexpr (ncols2 <= 8) {
        if (Q->ne[1] > 4 / ncols2) {
            constexpr int cols_per_block = 8;
            constexpr int nwarps = fattn_tile_dp4a_d512_nwarps(cols_per_block);
            fattn_kernel_t kernel = flash_attn_tile_dp4a_d512<cols_per_block / ncols2, ncols2, use_logit_softcap>;
            launch_fattn<DV, cols_per_block / ncols2, ncols2, block_q8_0, block_q8_0>(
                ctx, dst, kernel, nwarps, nbytes_shared, nbatch_fa, false, false, false, false, warp_size);
            return;
        }
    }

    if constexpr (ncols2 <= 4) {
        if (Q->ne[1] > 2 / ncols2) {
            constexpr int cols_per_block = 4;
            constexpr int nwarps = fattn_tile_dp4a_d512_nwarps(cols_per_block);
            fattn_kernel_t kernel = flash_attn_tile_dp4a_d512<cols_per_block / ncols2, ncols2, use_logit_softcap>;
            launch_fattn<DV, cols_per_block / ncols2, ncols2, block_q8_0, block_q8_0>(
                ctx, dst, kernel, nwarps, nbytes_shared, nbatch_fa, false, false, false, false, warp_size);
            return;
        }
    }

    if constexpr (ncols2 <= 2) {
        constexpr int cols_per_block = 2;
        constexpr int nwarps = fattn_tile_dp4a_d512_nwarps(cols_per_block);
        fattn_kernel_t kernel = flash_attn_tile_dp4a_d512<cols_per_block / ncols2, ncols2, use_logit_softcap>;
        launch_fattn<DV, cols_per_block / ncols2, ncols2, block_q8_0, block_q8_0>(
            ctx, dst, kernel, nwarps, nbytes_shared, nbatch_fa, false, false, false, false, warp_size);
        return;
    }

    GGML_ABORT("fatal error");
}

template <bool use_logit_softcap>
static void launch_fattn_tile_dp4a_d512_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    if (gqa_ratio % 8 == 0) {
        launch_fattn_tile_dp4a_d512_switch_ncols1<8, use_logit_softcap>(ctx, dst);
        return;
    }
    if (gqa_ratio % 4 == 0) {
        launch_fattn_tile_dp4a_d512_switch_ncols1<4, use_logit_softcap>(ctx, dst);
        return;
    }
    if (gqa_ratio % 2 == 0) {
        launch_fattn_tile_dp4a_d512_switch_ncols1<2, use_logit_softcap>(ctx, dst);
        return;
    }
    GGML_ABORT("fatal error");
}

static bool ggml_cuda_flash_attn_ext_tile_can_use_dp4a_d512(const int cc, const ggml_tensor * dst) {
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

    if (logit_softcap == 0.0f) {
        launch_fattn_tile_dp4a_d512_switch_ncols2<false>(ctx, dst);
    } else {
        launch_fattn_tile_dp4a_d512_switch_ncols2<true>(ctx, dst);
    }
}
