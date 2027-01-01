// neon_fw.cu — NVIDIA CUDA C++ compute kernels for NeonFW-SLM v2.
//
// Implements:
//   1. neon_fw_backbone_batch — Batched pre-fused FP16 backbone embedding lookup + SiLU.
//   2. neon_fw_block_predict  — Batched fast-weight neural block forward pass using
//      warp-level __shfl_xor_sync softmax reduction and __shfl_up_sync CDF prefix sum.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

static constexpr uint32_t N_FW        = 5u;
static constexpr uint32_t D_HID       = 32u;
static constexpr uint32_t N_SYM       = 16u;
static constexpr uint32_t TFREQ       = 4096u;
static constexpr float    Q_INV_SCALE = 0.0625f;

__device__ __forceinline__ float neon_fw_silu(float x) {
    float nx = fminf(fmaxf(-x, -10.0f), 10.0f);
    return x / (1.0f + __expf(nx));
}

/// Batched pretrained NeonBackbone hidden-layer warmup.
/// Launch with total threads >= n_contexts * 32 (e.g. blockDim.x = 256).
extern "C" __global__ void neon_fw_backbone_batch(
    const __half*   __restrict__ fe_tables,
    const uint32_t* __restrict__ contexts,
    float*          __restrict__ out_hidden,
    uint32_t                     n_contexts)
{
    const uint32_t gid     = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t ctx_idx = gid >> 5;
    const uint32_t j       = gid & 31u;
    if (ctx_idx >= n_contexts) {
        return;
    }

    const uint32_t packed = contexts[ctx_idx];
    const uint32_t p1     =  packed        & 255u;
    const uint32_t p2     = (packed >> 8)  & 255u;
    const uint32_t p3     = (packed >> 16) & 255u;
    const uint32_t p4     = (packed >> 24) & 255u;
    const uint32_t delta  = (p1 - p2)      & 255u;

    constexpr uint32_t TABLE_STRIDE = 256u * D_HID;
    float acc = __half2float(fe_tables[0u * TABLE_STRIDE + p1    * D_HID + j])
              + __half2float(fe_tables[1u * TABLE_STRIDE + p2    * D_HID + j])
              + __half2float(fe_tables[2u * TABLE_STRIDE + p3    * D_HID + j])
              + __half2float(fe_tables[3u * TABLE_STRIDE + p4    * D_HID + j])
              + __half2float(fe_tables[4u * TABLE_STRIDE + delta * D_HID + j]);

    out_hidden[ctx_idx * D_HID + j] = neon_fw_silu(acc);
}

/// Batched NeonFW-SLM fast-weight neural block prediction + warp-level softmax + CDF.
/// Launch with 16 threads per item (e.g. blockDim.x = 256 => 16 items per block).
extern "C" __global__ void neon_fw_block_predict(
    const int8_t*   __restrict__ fw_rows,
    const float*    __restrict__ gate_w,
    const float*    __restrict__ bb_logits,
    const float*    __restrict__ bias,
    float*          __restrict__ out_probs,
    uint16_t*       __restrict__ out_cum,
    uint32_t                     n_items)
{
    const uint32_t gid      = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t item_idx = gid >> 4;   // 16 lanes per item (half-warp)
    const uint32_t lane16   = gid & 15u;
    if (item_idx >= n_items) {
        return;
    }

    // Active mask for the 16-lane half-warp containing this thread.
    const uint32_t half_warp_shift = (threadIdx.x & 16u);
    const uint32_t mask            = 0x0000FFFFu << half_warp_shift;

    const uint32_t fw_base = item_idx * (N_FW * N_SYM);
    const uint32_t g_base  = item_idx * (N_FW + 1u);
    const uint32_t s_base  = item_idx * N_SYM;

    // 1. Mix 5 int8 Q3.4 fast-weight layers + backbone logits via ReLU-deadzone neural gate.
    float logit = bias[s_base + lane16];
    #pragma unroll
    for (uint32_t h = 0u; h < N_FW; ++h) {
        float gw = fmaxf(gate_w[g_base + h], 0.0f);
        float fw = static_cast<float>(fw_rows[fw_base + h * N_SYM + lane16]) * Q_INV_SCALE;
        logit += gw * fw;
    }
    float g_bb = fmaxf(gate_w[g_base + N_FW], 0.0f);
    logit += g_bb * bb_logits[s_base + lane16];

    // 2. Warp-level 16-lane max reduction via __shfl_xor_sync.
    float max_logit = logit;
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        max_logit = fmaxf(max_logit, __shfl_xor_sync(mask, max_logit, offset, 16));
    }

    // 3. Exponentiate + warp-level 16-lane sum reduction via __shfl_xor_sync.
    float e   = __expf(fmaxf(logit - max_logit, -10.0f));
    float sum = e;
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(mask, sum, offset, 16);
    }

    const float inv_sum = 1.0f / sum;
    out_probs[s_base + lane16] = e * inv_sum;

    // 4. Quantize to strictly positive 12-bit frequencies + warp inclusive prefix sum.
    uint32_t q = 1u + static_cast<uint32_t>(e * inv_sum * static_cast<float>(TFREQ - 32u));
    #pragma unroll
    for (int offset = 1; offset < 16; offset <<= 1) {
        uint32_t prev = __shfl_up_sync(mask, q, offset, 16);
        if (lane16 >= static_cast<uint32_t>(offset)) {
            q += prev;
        }
    }

    const uint32_t cum_base = item_idx * (N_SYM + 1u);
    if (lane16 == 0u) {
        out_cum[cum_base] = 0u;
    }
    out_cum[cum_base + lane16 + 1u] = (lane16 == N_SYM - 1u)
        ? static_cast<uint16_t>(TFREQ)
        : static_cast<uint16_t>(q);
}
