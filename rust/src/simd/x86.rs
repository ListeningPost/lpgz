//! x86_64 AVX2 / SSE4.1 (`std::arch::x86_64`) kernels with runtime feature dispatch.
//!
//! Every floating-point operation matches `scalar.rs` and `neon.rs` bit-for-bit
//! (no FMA, identical tree-reduction order, identical ties-to-even rounding).

#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;

use crate::engine::TFREQ;
use crate::model::Model;
use crate::simd::scalar::{self, EXP_A, EXP_B, MIX_INV_SCALE, Q_INV_SCALE};

/* ============================== AVX2 Kernels ============================== */

#[target_feature(enable = "avx2")]
unsafe fn avx2_exp_ps(x: __m256) -> __m256 {
    let xc = _mm256_max_ps(x, _mm256_set1_ps(-10.0));
    let scaled = _mm256_mul_ps(xc, _mm256_set1_ps(EXP_A));
    let i = _mm256_add_epi32(_mm256_cvttps_epi32(scaled), _mm256_set1_epi32(EXP_B));
    _mm256_castsi256_ps(i)
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_silu_ps(x: __m256) -> __m256 {
    let neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
    let nx = _mm256_max_ps(_mm256_min_ps(neg_x, _mm256_set1_ps(10.0)), _mm256_set1_ps(-10.0));
    let scaled = _mm256_mul_ps(nx, _mm256_set1_ps(EXP_A));
    let i = _mm256_add_epi32(_mm256_cvttps_epi32(scaled), _mm256_set1_epi32(EXP_B));
    let ex = _mm256_castsi256_ps(i);
    let den = _mm256_add_ps(_mm256_set1_ps(1.0), ex);
    _mm256_div_ps(x, den)
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_sum16_tree(lo: __m256, hi: __m256) -> f32 {
    let v = _mm256_add_ps(lo, hi);
    let v0 = _mm256_castps256_ps128(v);
    let v1 = _mm256_extractf128_ps::<1>(v);
    let s = _mm_add_ps(v0, v1);
    let mut tmp = [0.0f32; 4];
    _mm_storeu_ps(tmp.as_mut_ptr(), s);
    (tmp[0] + tmp[2]) + (tmp[1] + tmp[3])
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_mix_fw_5_i8_to_f32(
    rows: [&[i8; 16]; 5],
    gw: [i8; 5],
    bias: &[f32; 16],
) -> [f32; 16] {
    let r0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(rows[0].as_ptr() as *const __m128i));
    let r1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(rows[1].as_ptr() as *const __m128i));
    let r2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(rows[2].as_ptr() as *const __m128i));
    let r3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(rows[3].as_ptr() as *const __m128i));
    let r4 = _mm256_cvtepi8_epi16(_mm_loadu_si128(rows[4].as_ptr() as *const __m128i));

    let mut acc = _mm256_mullo_epi16(r0, _mm256_set1_epi16(gw[0] as i16));
    acc = _mm256_add_epi16(acc, _mm256_mullo_epi16(r1, _mm256_set1_epi16(gw[1] as i16)));
    acc = _mm256_add_epi16(acc, _mm256_mullo_epi16(r2, _mm256_set1_epi16(gw[2] as i16)));
    acc = _mm256_add_epi16(acc, _mm256_mullo_epi16(r3, _mm256_set1_epi16(gw[3] as i16)));
    acc = _mm256_add_epi16(acc, _mm256_mullo_epi16(r4, _mm256_set1_epi16(gw[4] as i16)));

    let lo16 = _mm256_castsi256_si128(acc);
    let hi16 = _mm256_extracti128_si256::<1>(acc);
    let vscale = _mm256_set1_ps(MIX_INV_SCALE);

    let flo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(lo16)), vscale);
    let fhi = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(hi16)), vscale);

    let mut out = [0.0f32; 16];
    let bp = bias.as_ptr();
    let op = out.as_mut_ptr();
    _mm256_storeu_ps(op, _mm256_add_ps(_mm256_loadu_ps(bp), flo));
    _mm256_storeu_ps(op.add(8), _mm256_add_ps(_mm256_loadu_ps(bp.add(8)), fhi));
    out
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_add_scaled_16(dst: &mut [f32; 16], src: &[f32; 16], w: f32) {
    let vw = _mm256_set1_ps(w);
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let d0 = _mm256_add_ps(_mm256_loadu_ps(dp), _mm256_mul_ps(_mm256_loadu_ps(sp), vw));
    let d1 = _mm256_add_ps(
        _mm256_loadu_ps(dp.add(8)),
        _mm256_mul_ps(_mm256_loadu_ps(sp.add(8)), vw),
    );
    _mm256_storeu_ps(dp, d0);
    _mm256_storeu_ps(dp.add(8), d1);
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_matvec_32x16(
    h: &[f32; 32],
    wt: &[f32; 32 * 16],
    b: &[f32; 16],
    out: &mut [f32; 16],
) {
    let bp = b.as_ptr();
    let mut l0 = _mm256_loadu_ps(bp);
    let mut l1 = _mm256_loadu_ps(bp.add(8));
    let wp = wt.as_ptr();
    for j in 0..32 {
        let hj = _mm256_set1_ps(*h.get_unchecked(j));
        let w = wp.add(j * 16);
        l0 = _mm256_add_ps(l0, _mm256_mul_ps(_mm256_loadu_ps(w), hj));
        l1 = _mm256_add_ps(l1, _mm256_mul_ps(_mm256_loadu_ps(w.add(8)), hj));
    }
    let op = out.as_mut_ptr();
    _mm256_storeu_ps(op, l0);
    _mm256_storeu_ps(op.add(8), l1);
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_backbone_forward_hi(
    m: &Model,
    p1: usize,
    p2: usize,
    p3: usize,
    p4: usize,
    h_out: &mut [f32; 32],
    lg_hi: &mut [f32; 16],
) {
    let delta = p1.wrapping_sub(p2) & 255;
    let a = m.fe1.0.as_ptr().add(p1 * 32);
    let b = m.fe2.0.as_ptr().add(p2 * 32);
    let c = m.fe3.0.as_ptr().add(p3 * 32);
    let d = m.fe4.0.as_ptr().add(p4 * 32);
    let e = m.fed.0.as_ptr().add(delta * 32);
    let hp = h_out.as_mut_ptr();
    for k in 0..4 {
        let off = k * 8;
        let s = _mm256_add_ps(
            _mm256_add_ps(_mm256_loadu_ps(a.add(off)), _mm256_loadu_ps(b.add(off))),
            _mm256_add_ps(
                _mm256_loadu_ps(c.add(off)),
                _mm256_add_ps(_mm256_loadu_ps(d.add(off)), _mm256_loadu_ps(e.add(off))),
            ),
        );
        _mm256_storeu_ps(hp.add(off), avx2_silu_ps(s));
    }
    avx2_matvec_32x16(h_out, &m.hi_wt.0, &m.hi_b.0, lg_hi);
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_backbone_forward_lo(
    m: &Model,
    h_in: &[f32; 32],
    hi: usize,
    lg_lo: &mut [f32; 16],
) {
    let he = m.hi_emb.0.as_ptr().add(hi * 32);
    let hp = h_in.as_ptr();
    let mut g = [0.0f32; 32];
    let gp = g.as_mut_ptr();
    for k in 0..4 {
        let off = k * 8;
        let s = _mm256_add_ps(_mm256_loadu_ps(hp.add(off)), _mm256_loadu_ps(he.add(off)));
        _mm256_storeu_ps(gp.add(off), avx2_silu_ps(s));
    }
    avx2_matvec_32x16(&g, &m.lo_wt.0, &m.lo_b.0, lg_lo);
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_softmax_quantize(
    logits: &[f32; 16],
    probs: &mut [f32; 16],
    cum: &mut [u16; 17],
) {
    let lp = logits.as_ptr();
    let l0 = _mm256_loadu_ps(lp);
    let l1 = _mm256_loadu_ps(lp.add(8));

    let m8 = _mm256_max_ps(l0, l1);
    let m4 = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps::<1>(m8));
    let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    let m1 = _mm_max_ss(m2, _mm_shuffle_ps::<1>(m2, m2));
    let mx = _mm_cvtss_f32(m1);
    let vmx = _mm256_set1_ps(mx);

    let e0 = avx2_exp_ps(_mm256_sub_ps(l0, vmx));
    let e1 = avx2_exp_ps(_mm256_sub_ps(l1, vmx));

    let sum = avx2_sum16_tree(e0, e1);
    let inv = 1.0f32 / sum;
    let vinv = _mm256_set1_ps(inv);

    let pp = probs.as_mut_ptr();
    _mm256_storeu_ps(pp, _mm256_mul_ps(e0, vinv));
    _mm256_storeu_ps(pp.add(8), _mm256_mul_ps(e1, vinv));

    let scale = inv * ((TFREQ - 32) as f32);
    let vscale = _mm256_set1_ps(scale);
    let q0 = _mm256_cvttps_epi32(_mm256_mul_ps(e0, vscale));
    let q1 = _mm256_cvttps_epi32(_mm256_mul_ps(e1, vscale));

    let mut q_arr = [0i32; 16];
    _mm256_storeu_si256(q_arr.as_mut_ptr() as *mut __m256i, q0);
    _mm256_storeu_si256(q_arr.as_mut_ptr().add(8) as *mut __m256i, q1);

    cum[0] = 0;
    let mut acc = 0u16;
    for i in 0..15 {
        acc = acc.wrapping_add(1u16 + (q_arr[i] as u16));
        cum[i + 1] = acc;
    }
    cum[16] = TFREQ as u16;
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_rans_find_sym(cum: &[u16; 17], v: u32) -> usize {
    // All cum values are in 0..=4096 (< 32768), so signed i16 comparison (v + 1) > cum[i]
    // is exact for v >= cum[i].
    let q = _mm256_loadu_si256(cum.as_ptr().add(1) as *const __m256i);
    let vp1 = _mm256_set1_epi16((v + 1) as i16);
    let cmp = _mm256_cmpgt_epi16(vp1, q);
    let mask = _mm256_movemask_epi8(cmp) as u32;
    (mask.count_ones() >> 1) as usize
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_dot_f32_16(g: &[f32; 16], l: &[f32; 16]) -> f32 {
    let gp = g.as_ptr();
    let lp = l.as_ptr();
    let p0 = _mm256_mul_ps(_mm256_loadu_ps(gp), _mm256_loadu_ps(lp));
    let p1 = _mm256_mul_ps(_mm256_loadu_ps(gp.add(8)), _mm256_loadu_ps(lp.add(8)));
    avx2_sum16_tree(p0, p1)
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_dot_f32_i8_16(g: &[f32; 16], v: &[i8; 16]) -> f32 {
    let v16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(v.as_ptr() as *const __m128i));
    let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(v16)));
    let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(v16)));
    let gp = g.as_ptr();
    let p0 = _mm256_mul_ps(_mm256_loadu_ps(gp), f0);
    let p1 = _mm256_mul_ps(_mm256_loadu_ps(gp.add(8)), f1);
    avx2_sum16_tree(p0, p1) * Q_INV_SCALE
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_update_i8_row(row: &mut [i8; 16], g: &[f32; 16], lr_q: f32, decay: f32) {
    let v16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(row.as_ptr() as *const __m128i));
    let r0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(v16)));
    let r1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(v16)));

    let vdec = _mm256_set1_ps(decay);
    let vlr = _mm256_set1_ps(lr_q);
    let gp = g.as_ptr();

    let n0 = _mm256_sub_ps(
        _mm256_mul_ps(r0, vdec),
        _mm256_mul_ps(_mm256_loadu_ps(gp), vlr),
    );
    let n1 = _mm256_sub_ps(
        _mm256_mul_ps(r1, vdec),
        _mm256_mul_ps(_mm256_loadu_ps(gp.add(8)), vlr),
    );

    let i0 = _mm256_cvtps_epi32(n0);
    let i1 = _mm256_cvtps_epi32(n1);

    let p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256::<1>(i0));
    let p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256::<1>(i1));
    let packed = _mm_packs_epi16(p0, p1);
    _mm_storeu_si128(row.as_mut_ptr() as *mut __m128i, packed);
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_update_bias_row(row: &mut [f32; 16], g: &[f32; 16], lr: f32, decay: f32) {
    let vdec = _mm256_set1_ps(decay);
    let vlr = _mm256_set1_ps(lr);
    let rp = row.as_mut_ptr();
    let gp = g.as_ptr();
    let n0 = _mm256_sub_ps(
        _mm256_mul_ps(_mm256_loadu_ps(rp), vdec),
        _mm256_mul_ps(_mm256_loadu_ps(gp), vlr),
    );
    let n1 = _mm256_sub_ps(
        _mm256_mul_ps(_mm256_loadu_ps(rp.add(8)), vdec),
        _mm256_mul_ps(_mm256_loadu_ps(gp.add(8)), vlr),
    );
    _mm256_storeu_ps(rp, n0);
    _mm256_storeu_ps(rp.add(8), n1);
}

/* ============================== SSE4.1 Kernels ============================== */

#[target_feature(enable = "sse4.1")]
unsafe fn sse41_sum4_tree(e0: __m128, e1: __m128, e2: __m128, e3: __m128) -> f32 {
    let s = _mm_add_ps(_mm_add_ps(e0, e2), _mm_add_ps(e1, e3));
    let mut tmp = [0.0f32; 4];
    _mm_storeu_ps(tmp.as_mut_ptr(), s);
    (tmp[0] + tmp[2]) + (tmp[1] + tmp[3])
}

#[target_feature(enable = "sse4.1")]
unsafe fn sse41_mix_fw_5_i8_to_f32(
    rows: [&[i8; 16]; 5],
    gw: [i8; 5],
    bias: &[f32; 16],
) -> [f32; 16] {
    let mut acc_lo = _mm_setzero_si128();
    let mut acc_hi = _mm_setzero_si128();
    for k in 0..5 {
        let raw = _mm_loadu_si128(rows[k].as_ptr() as *const __m128i);
        let lo = _mm_cvtepi8_epi16(raw);
        let hi = _mm_cvtepi8_epi16(_mm_srli_si128::<8>(raw));
        let vg = _mm_set1_epi16(gw[k] as i16);
        acc_lo = _mm_add_epi16(acc_lo, _mm_mullo_epi16(lo, vg));
        acc_hi = _mm_add_epi16(acc_hi, _mm_mullo_epi16(hi, vg));
    }

    let vscale = _mm_set1_ps(MIX_INV_SCALE);
    let f0 = _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(acc_lo)), vscale);
    let f1 = _mm_mul_ps(
        _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128::<8>(acc_lo))),
        vscale,
    );
    let f2 = _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(acc_hi)), vscale);
    let f3 = _mm_mul_ps(
        _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128::<8>(acc_hi))),
        vscale,
    );

    let mut out = [0.0f32; 16];
    let bp = bias.as_ptr();
    let op = out.as_mut_ptr();
    _mm_storeu_ps(op, _mm_add_ps(_mm_loadu_ps(bp), f0));
    _mm_storeu_ps(op.add(4), _mm_add_ps(_mm_loadu_ps(bp.add(4)), f1));
    _mm_storeu_ps(op.add(8), _mm_add_ps(_mm_loadu_ps(bp.add(8)), f2));
    _mm_storeu_ps(op.add(12), _mm_add_ps(_mm_loadu_ps(bp.add(12)), f3));
    out
}

#[target_feature(enable = "sse4.1")]
unsafe fn sse41_rans_find_sym(cum: &[u16; 17], v: u32) -> usize {
    let q0 = _mm_loadu_si128(cum.as_ptr().add(1) as *const __m128i);
    let q1 = _mm_loadu_si128(cum.as_ptr().add(9) as *const __m128i);
    let vp1 = _mm_set1_epi16((v + 1) as i16);
    let m0 = _mm_movemask_epi8(_mm_cmpgt_epi16(vp1, q0)) as u32;
    let m1 = _mm_movemask_epi8(_mm_cmpgt_epi16(vp1, q1)) as u32;
    ((m0.count_ones() + m1.count_ones()) >> 1) as usize
}

#[target_feature(enable = "sse4.1")]
unsafe fn sse41_dot_f32_16(g: &[f32; 16], l: &[f32; 16]) -> f32 {
    let gp = g.as_ptr();
    let lp = l.as_ptr();
    let p0 = _mm_mul_ps(_mm_loadu_ps(gp), _mm_loadu_ps(lp));
    let p1 = _mm_mul_ps(_mm_loadu_ps(gp.add(4)), _mm_loadu_ps(lp.add(4)));
    let p2 = _mm_mul_ps(_mm_loadu_ps(gp.add(8)), _mm_loadu_ps(lp.add(8)));
    let p3 = _mm_mul_ps(_mm_loadu_ps(gp.add(12)), _mm_loadu_ps(lp.add(12)));
    sse41_sum4_tree(p0, p1, p2, p3)
}

#[target_feature(enable = "sse4.1")]
unsafe fn sse41_update_i8_row(row: &mut [i8; 16], g: &[f32; 16], lr_q: f32, decay: f32) {
    let raw = _mm_loadu_si128(row.as_ptr() as *const __m128i);
    let lo16 = _mm_cvtepi8_epi16(raw);
    let hi16 = _mm_cvtepi8_epi16(_mm_srli_si128::<8>(raw));

    let r0 = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(lo16));
    let r1 = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128::<8>(lo16)));
    let r2 = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(hi16));
    let r3 = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128::<8>(hi16)));

    let vdec = _mm_set1_ps(decay);
    let vlr = _mm_set1_ps(lr_q);
    let gp = g.as_ptr();

    let n0 = _mm_sub_ps(_mm_mul_ps(r0, vdec), _mm_mul_ps(_mm_loadu_ps(gp), vlr));
    let n1 = _mm_sub_ps(
        _mm_mul_ps(r1, vdec),
        _mm_mul_ps(_mm_loadu_ps(gp.add(4)), vlr),
    );
    let n2 = _mm_sub_ps(
        _mm_mul_ps(r2, vdec),
        _mm_mul_ps(_mm_loadu_ps(gp.add(8)), vlr),
    );
    let n3 = _mm_sub_ps(
        _mm_mul_ps(r3, vdec),
        _mm_mul_ps(_mm_loadu_ps(gp.add(12)), vlr),
    );

    let p0 = _mm_packs_epi32(_mm_cvtps_epi32(n0), _mm_cvtps_epi32(n1));
    let p1 = _mm_packs_epi32(_mm_cvtps_epi32(n2), _mm_cvtps_epi32(n3));
    _mm_storeu_si128(row.as_mut_ptr() as *mut __m128i, _mm_packs_epi16(p0, p1));
}

/* ============================== Runtime Dispatch ============================== */

#[inline]
pub(crate) fn mix_fw_5_i8_to_f32(
    rows: [&[i8; 16]; 5],
    gw: [i8; 5],
    bias: &[f32; 16],
) -> [f32; 16] {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_mix_fw_5_i8_to_f32(rows, gw, bias) }
    } else if is_x86_feature_detected!("sse4.1") {
        unsafe { sse41_mix_fw_5_i8_to_f32(rows, gw, bias) }
    } else {
        scalar::mix_fw_5_i8_to_f32(rows, gw, bias)
    }
}

#[inline]
pub(crate) fn add_scaled_16(dst: &mut [f32; 16], src: &[f32; 16], w: f32) {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_add_scaled_16(dst, src, w) }
    } else {
        scalar::add_scaled_16(dst, src, w)
    }
}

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
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_backbone_forward_hi(m, p1, p2, p3, p4, h_out, lg_hi) }
    } else {
        scalar::backbone_forward_hi(m, p1, p2, p3, p4, h_out, lg_hi)
    }
}

#[inline]
pub(crate) fn backbone_forward_lo(
    m: &Model,
    h_in: &[f32; 32],
    hi: usize,
    lg_lo: &mut [f32; 16],
) {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_backbone_forward_lo(m, h_in, hi, lg_lo) }
    } else {
        scalar::backbone_forward_lo(m, h_in, hi, lg_lo)
    }
}

#[inline]
pub(crate) fn softmax_quantize(logits: &[f32; 16], probs: &mut [f32; 16], cum: &mut [u16; 17]) {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_softmax_quantize(logits, probs, cum) }
    } else {
        scalar::softmax_quantize(logits, probs, cum)
    }
}

#[inline]
pub(crate) fn rans_find_sym(cum: &[u16; 17], v: u32) -> usize {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_rans_find_sym(cum, v) }
    } else if is_x86_feature_detected!("sse4.1") {
        unsafe { sse41_rans_find_sym(cum, v) }
    } else {
        scalar::rans_find_sym(cum, v)
    }
}

#[inline]
pub(crate) fn dot_f32_16(g: &[f32; 16], l: &[f32; 16]) -> f32 {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_dot_f32_16(g, l) }
    } else if is_x86_feature_detected!("sse4.1") {
        unsafe { sse41_dot_f32_16(g, l) }
    } else {
        scalar::dot_f32_16(g, l)
    }
}

#[inline]
pub(crate) fn dot_f32_i8_16(g: &[f32; 16], v: &[i8; 16]) -> f32 {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_dot_f32_i8_16(g, v) }
    } else {
        scalar::dot_f32_i8_16(g, v)
    }
}

#[inline]
pub(crate) fn update_i8_row(row: &mut [i8; 16], g: &[f32; 16], lr_q: f32, decay: f32) {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_update_i8_row(row, g, lr_q, decay) }
    } else if is_x86_feature_detected!("sse4.1") {
        unsafe { sse41_update_i8_row(row, g, lr_q, decay) }
    } else {
        scalar::update_i8_row(row, g, lr_q, decay)
    }
}

#[inline]
pub(crate) fn update_bias_row(row: &mut [f32; 16], g: &[f32; 16], lr: f32, decay: f32) {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_update_bias_row(row, g, lr, decay) }
    } else {
        scalar::update_bias_row(row, g, lr, decay)
    }
}
