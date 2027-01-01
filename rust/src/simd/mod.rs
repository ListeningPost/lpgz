//! SIMD-accelerated neural and rANS primitives with bit-identical cross-platform math.
//!
//! Backends:
//! - `aarch64`: ARM64 NEON (`std::arch::aarch64`)
//! - `x86_64`: Runtime-dispatched AVX2 / SSE4.1 (`std::arch::x86_64`)
//! - Fallback: 100% portable deterministic scalar (`scalar.rs`)
//!
//! All three backends execute identical IEEE-754 f32 operations (no FMA divergence,
//! identical tree-reduction order, identical ties-to-even rounding) so compressed
//! frames and containers are bit-for-bit portable across every CPU architecture.

pub(crate) mod scalar;

#[cfg(target_arch = "aarch64")]
pub(crate) mod neon;

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86;

use crate::model::Model;

/// Mixes 5 INT8 fast-weight rows (16 elements each) with gate weights `gw` (0..=50),
/// scales by 1/256, and adds `bias`.
#[inline]
pub(crate) fn mix_fw_5_i8_to_f32(
    rows: [&[i8; 16]; 5],
    gw: [i8; 5],
    bias: &[f32; 16],
) -> [f32; 16] {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all AArch64 targets.
        unsafe { neon::mix_fw_5_i8_to_f32(rows, gw, bias) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::mix_fw_5_i8_to_f32(rows, gw, bias)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::mix_fw_5_i8_to_f32(rows, gw, bias)
    }
}

/// Computes `dst[i] = dst[i] + src[i] * w` for `i in 0..16`.
#[inline]
pub(crate) fn add_scaled_16(dst: &mut [f32; 16], src: &[f32; 16], w: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::add_scaled_16(dst, src, w) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::add_scaled_16(dst, src, w)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::add_scaled_16(dst, src, w)
    }
}

/// Forward pass of the pretrained NSLM0001 backbone for the high nibble.
#[inline]
pub(crate) fn backbone_forward_hi(
    m: &Model,
    p1: usize,
    p2: usize,
    p3: usize,
    p4: usize,
    h_out: &mut [f32; 32],
    lg_hi: &mut [f32; 16],
) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::backbone_forward_hi(m, p1, p2, p3, p4, h_out, lg_hi) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::backbone_forward_hi(m, p1, p2, p3, p4, h_out, lg_hi)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::backbone_forward_hi(m, p1, p2, p3, p4, h_out, lg_hi)
    }
}

/// Forward pass of the pretrained NSLM0001 backbone for the low nibble.
#[inline]
pub(crate) fn backbone_forward_lo(
    m: &Model,
    h_in: &[f32; 32],
    hi: usize,
    lg_lo: &mut [f32; 16],
) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::backbone_forward_lo(m, h_in, hi, lg_lo) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::backbone_forward_lo(m, h_in, hi, lg_lo)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::backbone_forward_lo(m, h_in, hi, lg_lo)
    }
}

/// Fast softmax + quantization to PREC=12 (TFREQ=4096) cumulative frequency table.
#[inline]
pub(crate) fn softmax_quantize(logits: &[f32; 16], probs: &mut [f32; 16], cum: &mut [u16; 17]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::softmax_quantize(logits, probs, cum) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::softmax_quantize(logits, probs, cum)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::softmax_quantize(logits, probs, cum)
    }
}

/// Branchless rANS symbol lookup: returns `sym in 0..16` such that `cum[sym] <= v < cum[sym+1]`.
#[inline]
pub(crate) fn rans_find_sym(cum: &[u16; 17], v: u32) -> usize {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::rans_find_sym(cum, v) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::rans_find_sym(cum, v)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::rans_find_sym(cum, v)
    }
}

/// 16-element dot product of two f32 vectors using fixed tree-reduction order.
#[inline]
pub(crate) fn dot_f32_16(g: &[f32; 16], l: &[f32; 16]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::dot_f32_16(g, l) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::dot_f32_16(g, l)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::dot_f32_16(g, l)
    }
}

/// 16-element dot product of an f32 gradient vector and an INT8 Q3.4 row (scaled by 1/16).
#[inline]
pub(crate) fn dot_f32_i8_16(g: &[f32; 16], v: &[i8; 16]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::dot_f32_i8_16(g, v) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::dot_f32_i8_16(g, v)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::dot_f32_i8_16(g, v)
    }
}

/// Online-SGD update of a 16-element INT8 fast-weight row with ties-to-even rounding and saturation.
#[inline]
pub(crate) fn update_i8_row(row: &mut [i8; 16], g: &[f32; 16], lr_q: f32, decay: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::update_i8_row(row, g, lr_q, decay) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::update_i8_row(row, g, lr_q, decay)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::update_i8_row(row, g, lr_q, decay)
    }
}

/// Online-SGD update of a 16-element f32 bias vector.
#[inline]
pub(crate) fn update_bias_row(row: &mut [f32; 16], g: &[f32; 16], lr: f32, decay: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::update_bias_row(row, g, lr, decay) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::update_bias_row(row, g, lr, decay)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::update_bias_row(row, g, lr, decay)
    }
}
