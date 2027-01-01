// neon_fw.metal — Apple Metal Shading Language (MSL) compute kernels for NeonFW-SLM v2.
//
// Implements:
//   1. neon_fw_backbone_batch — Batched pre-fused FP16 backbone embedding lookup + SiLU
//      for 4-byte lag context (p1, p2, p3, p4) + first-order delta ((p1 - p2) & 255).
//   2. neon_fw_block_predict  — Batched fast-weight neural block forward pass:
//      int8 Q3.4 multi-scale mixing (5 layers) + ReLU-deadzone neural gate +
//      parallel 16-symbol softmax + quantized CDF (TFREQ = 4096, strictly positive).

#include <metal_stdlib>
using namespace metal;

constant uint  N_FW        = 5u;
constant uint  D_HID       = 32u;
constant uint  N_SYM       = 16u;
constant uint  TFREQ       = 4096u;
constant float Q_INV_SCALE = 0.0625f;

inline float neon_fw_silu(float x) {
    float nx = clamp(-x, -10.0f, 10.0f);
    return x / (1.0f + exp(nx));
}

/// Batched pretrained NeonBackbone hidden-layer warmup.
///
/// Layout:
///   fe_tables : 5 concatenated [256][32] FP16 tables (fe1, fe2, fe3, fe4, fed) = 40960 halfs.
///   contexts  : [n_contexts] packed u32 = p1 | (p2 << 8) | (p3 << 16) | (p4 << 24).
///   out_hidden: [n_contexts][32] float32 SiLU hidden activations.
///
/// Dispatch: total threads >= n_contexts * 32 (recommended threadsPerThreadgroup = 32 or 64).
kernel void neon_fw_backbone_batch(
    device const half*  fe_tables  [[buffer(0)]],
    device const uint*  contexts   [[buffer(1)]],
    device float*       out_hidden [[buffer(2)]],
    constant uint&      n_contexts [[buffer(3)]],
    uint                gid        [[thread_position_in_grid]])
{
    uint ctx_idx = gid >> 5;   // gid / 32
    uint j       = gid & 31u;  // gid % 32
    if (ctx_idx >= n_contexts) {
        return;
    }

    uint packed = contexts[ctx_idx];
    uint p1     =  packed        & 255u;
    uint p2     = (packed >> 8)  & 255u;
    uint p3     = (packed >> 16) & 255u;
    uint p4     = (packed >> 24) & 255u;
    uint delta  = (p1 - p2)      & 255u;

    const uint TABLE_STRIDE = 256u * D_HID;
    float acc = float(fe_tables[0u * TABLE_STRIDE + p1    * D_HID + j])
              + float(fe_tables[1u * TABLE_STRIDE + p2    * D_HID + j])
              + float(fe_tables[2u * TABLE_STRIDE + p3    * D_HID + j])
              + float(fe_tables[3u * TABLE_STRIDE + p4    * D_HID + j])
              + float(fe_tables[4u * TABLE_STRIDE + delta * D_HID + j]);

    out_hidden[ctx_idx * D_HID + j] = neon_fw_silu(acc);
}

/// Batched NeonFW-SLM fast-weight neural block prediction + softmax + quantized CDF.
///
/// Layout:
///   fw_rows  : [n_items][5][16] int8 Q3.4 fast-weight logits (O1, O2, O4, O7, S3).
///   gate_w   : [n_items][6]     float32 neural gate weights (5 FW heads + 1 backbone head).
///   bb_logits: [n_items][16]    float32 pretrained backbone logits.
///   bias     : [n_items][16]    float32 per-symbol bias logits.
///   out_probs: [n_items][16]    float32 normalized softmax probabilities.
///   out_cum  : [n_items][17]    uint16 strictly increasing CDF (cum[0]=0, cum[16]=4096).
///
/// Dispatch: threadgroups = (n_items, 1, 1), threadsPerThreadgroup = (16, 1, 1).
kernel void neon_fw_block_predict(
    device const char*   fw_rows   [[buffer(0)]],
    device const float*  gate_w    [[buffer(1)]],
    device const float*  bb_logits [[buffer(2)]],
    device const float*  bias      [[buffer(3)]],
    device float*        out_probs [[buffer(4)]],
    device ushort*       out_cum   [[buffer(5)]],
    constant uint&       n_items   [[buffer(6)]],
    uint                 item_idx  [[threadgroup_position_in_grid]],
    uint                 lane      [[thread_position_in_threadgroup]])
{
    if (item_idx >= n_items || lane >= N_SYM) {
        return;
    }

    threadgroup float  s_val[N_SYM];
    threadgroup ushort s_q[N_SYM];

    // 1. Mix 5 int8 Q3.4 fast-weight layers + backbone logits via ReLU-deadzone neural gate.
    const uint fw_base = item_idx * (N_FW * N_SYM);
    const uint g_base  = item_idx * (N_FW + 1u);
    const uint s_base  = item_idx * N_SYM;

    float logit = bias[s_base + lane];
    for (uint h = 0u; h < N_FW; ++h) {
        float gw = max(gate_w[g_base + h], 0.0f);
        float fw = float(fw_rows[fw_base + h * N_SYM + lane]) * Q_INV_SCALE;
        logit += gw * fw;
    }
    float g_bb = max(gate_w[g_base + N_FW], 0.0f);
    logit += g_bb * bb_logits[s_base + lane];

    // 2. Parallel 16-lane max reduction.
    s_val[lane] = logit;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 8u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            s_val[lane] = max(s_val[lane], s_val[lane + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_logit = s_val[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Exponentiate + parallel 16-lane sum reduction.
    float e = exp(max(logit - max_logit, -10.0f));
    s_val[lane] = e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 8u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            s_val[lane] += s_val[lane + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = 1.0f / s_val[0];
    float prob    = e * inv_sum;
    out_probs[s_base + lane] = prob;

    // 4. Quantize to strictly positive 12-bit frequencies + Hillis-Steele inclusive prefix sum.
    float scale = inv_sum * float(TFREQ - 32u);
    ushort q = ushort(1u + uint(e * scale));
    s_q[lane] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint offset = 1u; offset < N_SYM; offset <<= 1u) {
        ushort prev = (lane >= offset) ? s_q[lane - offset] : ushort(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_q[lane] = ushort(s_q[lane] + prev);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint cum_base = item_idx * (N_SYM + 1u);
    if (lane == 0u) {
        out_cum[cum_base] = ushort(0u);
    }
    out_cum[cum_base + lane + 1u] = (lane == N_SYM - 1u) ? ushort(TFREQ) : s_q[lane];
}
