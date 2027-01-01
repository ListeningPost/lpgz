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

// ============================================================================
// Phase 4: Batched Multi-Block GPU Compression & Decompression Kernels
// ============================================================================
// 1 SIMDgroup (32 threads, lanes 0..15 active for the 16 nibble symbols) per
// independent block (e.g. 64 KiB).
//
// Compact 3-layer L1/L2-sized int8 fast-weight tables per block:
//   High nibble: HI0 (256, O1 exact) + HI1 (1024, O2) + HI2 (2048, O4) = 3328 rows
//   Low nibble : LO0 (1024, O1+hi)   + LO1 (1024, O2) + LO2 (2048, O4) = 4096 rows
//   Total      : 7424 rows * 16 bytes = 118,784 bytes (~116 KiB) per block.

constant uint  RANS_L         = 65536u;
constant uint  SC_BYTES       = 512u;
constant uint  SC_NIBBLES     = SC_BYTES * 2u;   // 1024 nibbles per super-chunk (4 KiB TG mem)

constant uint  HI0_SZ         = 256u;
constant uint  HI1_SZ         = 1024u;
constant uint  HI2_SZ         = 2048u;
constant uint  LO0_SZ         = 1024u;
constant uint  LO1_SZ         = 1024u;
constant uint  LO2_SZ         = 2048u;

constant uint  HI0_OFF        = 0u;
constant uint  HI1_OFF        = HI0_OFF + HI0_SZ * N_SYM;
constant uint  HI2_OFF        = HI1_OFF + HI1_SZ * N_SYM;
constant uint  LO0_OFF        = HI2_OFF + HI2_SZ * N_SYM;
constant uint  LO1_OFF        = LO0_OFF + LO0_SZ * N_SYM;
constant uint  LO2_OFF        = LO1_OFF + LO1_SZ * N_SYM;
constant uint  FW_BLOCK_BYTES = LO2_OFF + LO2_SZ * N_SYM; // 118,784 bytes
constant uint  FW_BLOCK_U4    = FW_BLOCK_BYTES >> 4;      // 7,424 uint4s

constant float GPU_Q_SCALE    = 16.0f;
constant float GPU_LR_FW0     = 0.70f;
constant float GPU_LR_FW1     = 1.00f;
constant float GPU_LR_FW2     = 1.25f;
constant float GPU_WD_FW      = 0.0020f;
constant float GPU_LR_GATE    = 0.015f;
constant float GPU_WD_GATE    = 0.0010f;
constant float GPU_LR_BIAS    = 0.005f;
constant uint  GPU_SKIP_FREQ  = 3880u;

inline uint neon_fw_hash32(uint x) {
    x *= 0x9e3779b1u;
    return x ^ (x >> 16);
}

struct NibblePred {
    float prob;
    uint  cum_lo;
    uint  cum_hi;
    char  r0;
    char  r1;
    char  r2;
    float f0;
    float f1;
    float f2;
};

/// Parallel 16-lane nibble prediction + SIMDgroup softmax + inclusive prefix sum.
/// All 32 lanes of the SIMDgroup must execute in lockstep; lanes 16..31 pass neutral values.
inline NibblePred neon_fw_predict_nibble(
    device const char* row0,
    device const char* row1,
    device const char* row2,
    float w0,
    float w1,
    float w2,
    float bias,
    uint  lane)
{
    NibblePred p;
    bool active = (lane < N_SYM);

    p.r0 = active ? row0[lane] : char(0);
    p.r1 = active ? row1[lane] : char(0);
    p.r2 = active ? row2[lane] : char(0);

    p.f0 = float(p.r0) * Q_INV_SCALE;
    p.f1 = float(p.r1) * Q_INV_SCALE;
    p.f2 = float(p.r2) * Q_INV_SCALE;

    float logit = active ? (bias + w0 * p.f0 + w1 * p.f1 + w2 * p.f2) : -1e30f;

    // 1. SIMDgroup max-subtraction (1 instruction on Apple GPU).
    float max_l = simd_max(logit);

    // 2. Exponentiate + SIMDgroup sum normalization.
    float e     = active ? exp(max(logit - max_l, -10.0f)) : 0.0f;
    float sum_e = simd_sum(e);
    float inv_s = 1.0f / sum_e;
    p.prob      = active ? (e * inv_s) : 0.0f;

    // 3. Strictly positive 12-bit quantized frequencies + SIMDgroup inclusive prefix sum.
    uint q      = active ? (1u + uint(e * inv_s * float(TFREQ - 32u))) : 0u;
    uint pref   = simd_prefix_inclusive_sum(q);
    uint c_hi   = (lane == N_SYM - 1u) ? TFREQ : pref;
    uint c_lo   = (lane == 0u) ? 0u : simd_shuffle_up(c_hi, 1u);

    p.cum_lo = active ? c_lo : 0u;
    p.cum_hi = active ? c_hi : 0u;
    return p;
}

/// Parallel 16-lane online SGD update for 3 int8 fast-weight rows, neural gate weights, and bias.
inline void neon_fw_update_nibble(
    device char* row0,
    device char* row1,
    device char* row2,
    thread float& w0,
    thread float& w1,
    thread float& w2,
    thread float& bias,
    NibblePred    p,
    uint          sym,
    uint          lane)
{
    bool active = (lane < N_SYM);

    // Gate gradient: dL/dw_h = f_h[sym] - sum_i(prob_i * f_h[i])
    float ef0 = simd_sum(p.prob * p.f0);
    float ef1 = simd_sum(p.prob * p.f1);
    float ef2 = simd_sum(p.prob * p.f2);

    float sf0 = simd_broadcast(p.f0, ushort(sym));
    float sf1 = simd_broadcast(p.f1, ushort(sym));
    float sf2 = simd_broadcast(p.f2, ushort(sym));

    w0 = clamp(w0 + GPU_LR_GATE * (sf0 - ef0) - GPU_WD_GATE * w0, 0.0f, 3.0f);
    w1 = clamp(w1 + GPU_LR_GATE * (sf1 - ef1) - GPU_WD_GATE * w1, 0.0f, 3.0f);
    w2 = clamp(w2 + GPU_LR_GATE * (sf2 - ef2) - GPU_WD_GATE * w2, 0.0f, 3.0f);

    if (active) {
        float grad = ((lane == sym) ? 1.0f : 0.0f) - p.prob;
        bias = clamp(bias + GPU_LR_BIAS * grad, -4.0f, 4.0f);

        float n0 = float(p.r0) + (GPU_LR_FW0 * grad - GPU_WD_FW * p.f0) * GPU_Q_SCALE;
        float n1 = float(p.r1) + (GPU_LR_FW1 * grad - GPU_WD_FW * p.f1) * GPU_Q_SCALE;
        float n2 = float(p.r2) + (GPU_LR_FW2 * grad - GPU_WD_FW * p.f2) * GPU_Q_SCALE;

        row0[lane] = char(rint(clamp(n0, -127.0f, 127.0f)));
        row1[lane] = char(rint(clamp(n1, -127.0f, 127.0f)));
        row2[lane] = char(rint(clamp(n2, -127.0f, 127.0f)));
    }
}

/// Batched multi-block GPU compressor: 1 SIMDgroup (32 threads) per independent block.
///
/// Dispatch: threadgroups = (n_blocks, 1, 1), threadsPerThreadgroup = (32, 1, 1).
kernel void neon_fw_compress_blocks_gpu(
    device const uchar* in_data     [[buffer(0)]],
    device const uint*  in_offsets  [[buffer(1)]],
    device const uint*  in_lens     [[buffer(2)]],
    device uchar*       out_data    [[buffer(3)]],
    device const uint*  out_offsets [[buffer(4)]],
    device uint*        out_lens    [[buffer(5)]],
    device char*        fw_tables   [[buffer(6)]],
    constant uint&      n_blocks    [[buffer(7)]],
    uint                block_id    [[threadgroup_position_in_grid]],
    uint                lane        [[thread_position_in_threadgroup]])
{
    if (block_id >= n_blocks) {
        return;
    }

    uint orig_len = in_lens[block_id];
    if (orig_len == 0u) {
        if (lane == 0u) {
            out_lens[block_id] = 0u;
        }
        return;
    }

    threadgroup uint tg_sym[SC_NIBBLES];

    device const uchar* src = in_data + in_offsets[block_id];
    device uchar*       dst = out_data + out_offsets[block_id];
    device char*        fw  = fw_tables + ulong(block_id) * ulong(FW_BLOCK_BYTES);

    // Zero this block's 3-layer INT8 fast-weight tables in parallel across all 32 lanes.
    device uint4* fw_u4 = reinterpret_cast<device uint4*>(fw);
    for (uint i = lane; i < FW_BLOCK_U4; i += 32u) {
        fw_u4[i] = uint4(0u);
    }
    simdgroup_barrier(mem_flags::mem_device);

    device char* hi0_tbl = fw + HI0_OFF;
    device char* hi1_tbl = fw + HI1_OFF;
    device char* hi2_tbl = fw + HI2_OFF;
    device char* lo0_tbl = fw + LO0_OFF;
    device char* lo1_tbl = fw + LO1_OFF;
    device char* lo2_tbl = fw + LO2_OFF;

    float w_hi0 = 0.40f, w_hi1 = 0.20f, w_hi2 = 0.20f;
    float w_lo0 = 0.40f, w_lo1 = 0.20f, w_lo2 = 0.20f;
    float bias_hi = 0.0f;
    float bias_lo = 0.0f;

    uint p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u;
    uint out_pos = 0u;

    for (uint chunk_start = 0u; chunk_start < orig_len; chunk_start += SC_BYTES) {
        uint chunk_len = min(SC_BYTES, orig_len - chunk_start);
        uint n_nibbles = chunk_len * 2u;

        // Forward neural prediction + online SGD over the super-chunk.
        for (uint step = 0u; step < chunk_len; ++step) {
            uint b  = uint(src[chunk_start + step]);
            uint hi = b >> 4;
            uint lo = b & 15u;

            // --- High nibble ---
            uint hc0 = p1;
            uint hc1 = neon_fw_hash32(p1 | (p2 << 8)) & (HI1_SZ - 1u);
            uint hc2 = neon_fw_hash32(p1 | (p2 << 8) | (p3 << 16) | (p4 << 24)) & (HI2_SZ - 1u);

            device char* hr0 = hi0_tbl + (hc0 << 4);
            device char* hr1 = hi1_tbl + (hc1 << 4);
            device char* hr2 = hi2_tbl + (hc2 << 4);

            NibblePred hp = neon_fw_predict_nibble(hr0, hr1, hr2, w_hi0, w_hi1, w_hi2, bias_hi, lane);
            uint h_lo   = simd_broadcast(hp.cum_lo, ushort(hi));
            uint h_freq = simd_broadcast(hp.cum_hi - hp.cum_lo, ushort(hi));
            if (lane == 0u) {
                tg_sym[step * 2u] = h_lo | (h_freq << 16);
            }
            if (h_freq < GPU_SKIP_FREQ) {
                neon_fw_update_nibble(hr0, hr1, hr2, w_hi0, w_hi1, w_hi2, bias_hi, hp, hi, lane);
            }

            // --- Low nibble ---
            uint lc0 = neon_fw_hash32((p1 << 4) | hi) & (LO0_SZ - 1u);
            uint lc1 = neon_fw_hash32((p1 << 12) | (p2 << 4) | hi) & (LO1_SZ - 1u);
            uint lc2 = neon_fw_hash32(((p1 | (p2 << 8) | (p3 << 16) | (p4 << 24)) ^ (hi * 0x9e3779b1u))) & (LO2_SZ - 1u);

            device char* lr0 = lo0_tbl + (lc0 << 4);
            device char* lr1 = lo1_tbl + (lc1 << 4);
            device char* lr2 = lo2_tbl + (lc2 << 4);

            NibblePred lp = neon_fw_predict_nibble(lr0, lr1, lr2, w_lo0, w_lo1, w_lo2, bias_lo, lane);
            uint l_lo   = simd_broadcast(lp.cum_lo, ushort(lo));
            uint l_freq = simd_broadcast(lp.cum_hi - lp.cum_lo, ushort(lo));
            if (lane == 0u) {
                tg_sym[step * 2u + 1u] = l_lo | (l_freq << 16);
            }
            if (l_freq < GPU_SKIP_FREQ) {
                neon_fw_update_nibble(lr0, lr1, lr2, w_lo0, w_lo1, w_lo2, bias_lo, lp, lo, lane);
            }

            p4 = p3;
            p3 = p2;
            p2 = p1;
            p1 = b;
        }

        // Backward rANS encoding on lane 0 for this super-chunk (division-free).
        if (lane == 0u) {
            uint state      = RANS_L;
            uint words_base = out_pos + 4u;
            uint n_words    = 0u;
            for (int k = int(n_nibbles) - 1; k >= 0; --k) {
                uint packed = tg_sym[k];
                uint c_lo   = packed & 0xFFFFu;
                uint freq   = packed >> 16;
                if (state >= (freq << 20)) {
                    uint wpos = words_base + n_words * 2u;
                    dst[wpos]      = uchar(state & 0xFFu);
                    dst[wpos + 1u] = uchar((state >> 8) & 0xFFu);
                    n_words++;
                    state >>= 16;
                }
                // Division-free exact quotient/remainder: state < (freq << 20) => q <= 0xFFFFF.
                uint q = min(uint(float(state) * (1.0f / float(freq))), 0xFFFFFu);
                uint prod = q * freq;
                while (prod > state) {
                    q -= 1u;
                    prod -= freq;
                }
                while (state - prod >= freq) {
                    q += 1u;
                    prod += freq;
                }
                uint rem = state - prod;
                state = (q << 12) + rem + c_lo;
            }

            // Write 4-byte final rANS state (LE).
            dst[out_pos]      = uchar(state & 0xFFu);
            dst[out_pos + 1u] = uchar((state >> 8) & 0xFFu);
            dst[out_pos + 2u] = uchar((state >> 16) & 0xFFu);
            dst[out_pos + 3u] = uchar((state >> 24) & 0xFFu);

            // Reverse u16 words in-place so decoder reads forward.
            for (uint lo_i = 0u, hi_i = n_words; lo_i + 1u < hi_i; ) {
                --hi_i;
                uint a = words_base + lo_i * 2u;
                uint b = words_base + hi_i * 2u;
                uchar t0 = dst[a];
                uchar t1 = dst[a + 1u];
                dst[a]      = dst[b];
                dst[a + 1u] = dst[b + 1u];
                dst[b]      = t0;
                dst[b + 1u] = t1;
                ++lo_i;
            }
            out_pos = words_base + n_words * 2u;
        }
    }

    if (lane == 0u) {
        out_lens[block_id] = out_pos;
    }
}

/// Batched multi-block GPU decompressor: 1 SIMDgroup (32 threads) per independent block.
///
/// Dispatch: threadgroups = (n_blocks, 1, 1), threadsPerThreadgroup = (32, 1, 1).
kernel void neon_fw_decompress_blocks_gpu(
    device const uchar* in_data     [[buffer(0)]],
    device const uint*  in_offsets  [[buffer(1)]],
    device const uint*  in_lens     [[buffer(2)]],
    device uchar*       out_data    [[buffer(3)]],
    device const uint*  out_offsets [[buffer(4)]],
    device const uint*  out_lens    [[buffer(5)]],
    device char*        fw_tables   [[buffer(6)]],
    constant uint&      n_blocks    [[buffer(7)]],
    uint                block_id    [[threadgroup_position_in_grid]],
    uint                lane        [[thread_position_in_threadgroup]])
{
    if (block_id >= n_blocks) {
        return;
    }

    uint orig_len = out_lens[block_id];
    if (orig_len == 0u) {
        return;
    }

    device const uchar* src = in_data + in_offsets[block_id];
    device uchar*       dst = out_data + out_offsets[block_id];
    device char*        fw  = fw_tables + ulong(block_id) * ulong(FW_BLOCK_BYTES);

    // Zero this block's 3-layer INT8 fast-weight tables in parallel across all 32 lanes.
    device uint4* fw_u4 = reinterpret_cast<device uint4*>(fw);
    for (uint i = lane; i < FW_BLOCK_U4; i += 32u) {
        fw_u4[i] = uint4(0u);
    }
    simdgroup_barrier(mem_flags::mem_device);

    device char* hi0_tbl = fw + HI0_OFF;
    device char* hi1_tbl = fw + HI1_OFF;
    device char* hi2_tbl = fw + HI2_OFF;
    device char* lo0_tbl = fw + LO0_OFF;
    device char* lo1_tbl = fw + LO1_OFF;
    device char* lo2_tbl = fw + LO2_OFF;

    float w_hi0 = 0.40f, w_hi1 = 0.20f, w_hi2 = 0.20f;
    float w_lo0 = 0.40f, w_lo1 = 0.20f, w_lo2 = 0.20f;
    float bias_hi = 0.0f;
    float bias_lo = 0.0f;

    uint p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u;
    uint in_pos = 0u;

    for (uint chunk_start = 0u; chunk_start < orig_len; chunk_start += SC_BYTES) {
        uint chunk_len = min(SC_BYTES, orig_len - chunk_start);

        // Read 4-byte initial rANS state (LE) on lane 0.
        uint state = 0u;
        if (lane == 0u) {
            state = uint(src[in_pos])
                  | (uint(src[in_pos + 1u]) << 8)
                  | (uint(src[in_pos + 2u]) << 16)
                  | (uint(src[in_pos + 3u]) << 24);
            in_pos += 4u;
        }

        for (uint step = 0u; step < chunk_len; ++step) {
            // --- High nibble ---
            uint hc0 = p1;
            uint hc1 = neon_fw_hash32(p1 | (p2 << 8)) & (HI1_SZ - 1u);
            uint hc2 = neon_fw_hash32(p1 | (p2 << 8) | (p3 << 16) | (p4 << 24)) & (HI2_SZ - 1u);

            device char* hr0 = hi0_tbl + (hc0 << 4);
            device char* hr1 = hi1_tbl + (hc1 << 4);
            device char* hr2 = hi2_tbl + (hc2 << 4);

            NibblePred hp = neon_fw_predict_nibble(hr0, hr1, hr2, w_hi0, w_hi1, w_hi2, bias_hi, lane);

            uint h_slot  = simd_broadcast_first(state & (TFREQ - 1u));
            bool h_match = (lane < N_SYM) && (h_slot >= hp.cum_lo) && (h_slot < hp.cum_hi);
            uint hi      = simd_max(h_match ? lane : 0u);
            uint h_lo    = simd_broadcast(hp.cum_lo, ushort(hi));
            uint h_freq  = simd_broadcast(hp.cum_hi - hp.cum_lo, ushort(hi));

            if (lane == 0u) {
                state = h_freq * (state >> 12) + (h_slot - h_lo);
                if (state < RANS_L) {
                    uint w = uint(src[in_pos]) | (uint(src[in_pos + 1u]) << 8);
                    in_pos += 2u;
                    state = (state << 16) | w;
                }
            }
            if (h_freq < GPU_SKIP_FREQ) {
                neon_fw_update_nibble(hr0, hr1, hr2, w_hi0, w_hi1, w_hi2, bias_hi, hp, hi, lane);
            }

            // --- Low nibble ---
            uint lc0 = neon_fw_hash32((p1 << 4) | hi) & (LO0_SZ - 1u);
            uint lc1 = neon_fw_hash32((p1 << 12) | (p2 << 4) | hi) & (LO1_SZ - 1u);
            uint lc2 = neon_fw_hash32(((p1 | (p2 << 8) | (p3 << 16) | (p4 << 24)) ^ (hi * 0x9e3779b1u))) & (LO2_SZ - 1u);

            device char* lr0 = lo0_tbl + (lc0 << 4);
            device char* lr1 = lo1_tbl + (lc1 << 4);
            device char* lr2 = lo2_tbl + (lc2 << 4);

            NibblePred lp = neon_fw_predict_nibble(lr0, lr1, lr2, w_lo0, w_lo1, w_lo2, bias_lo, lane);

            uint l_slot  = simd_broadcast_first(state & (TFREQ - 1u));
            bool l_match = (lane < N_SYM) && (l_slot >= lp.cum_lo) && (l_slot < lp.cum_hi);
            uint lo      = simd_max(l_match ? lane : 0u);
            uint l_lo    = simd_broadcast(lp.cum_lo, ushort(lo));
            uint l_freq  = simd_broadcast(lp.cum_hi - lp.cum_lo, ushort(lo));

            if (lane == 0u) {
                state = l_freq * (state >> 12) + (l_slot - l_lo);
                if (state < RANS_L) {
                    uint w = uint(src[in_pos]) | (uint(src[in_pos + 1u]) << 8);
                    in_pos += 2u;
                    state = (state << 16) | w;
                }
            }
            if (l_freq < GPU_SKIP_FREQ) {
                neon_fw_update_nibble(lr0, lr1, lr2, w_lo0, w_lo1, w_lo2, bias_lo, lp, lo, lane);
            }

            uint b = (hi << 4) | lo;
            if (lane == 0u) {
                dst[chunk_start + step] = uchar(b);
            }

            p4 = p3;
            p3 = p2;
            p2 = p1;
            p1 = b;
        }
    }
}
