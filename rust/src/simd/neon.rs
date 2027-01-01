//! ARM64 NEON (`std::arch::aarch64`) kernels for NeonFW-SLM v2.
//!
//! Uses real `int8x16_t` `vmull_s8`/`vmull_high_s8`/`vmlal_s8`/`vmlal_high_s8`,
//! `float32x4_t` fast exp/softmax/matvec, and branchless `uint16x8_t` `vcgeq_u16` lookup.
//! Every floating-point operation matches `scalar.rs` bit-for-bit.

#![cfg(target_arch = "aarch64")]

use std::arch::aarch64::*;

use crate::engine::TFREQ;
use crate::model::Model;
use crate::simd::scalar::{EXP_A, EXP_B, MIX_INV_SCALE, Q_INV_SCALE};

#[inline(always)]
unsafe fn vexpq_f32_fast(x: float32x4_t) -> float32x4_t {
    let xc = vmaxq_f32(x, vdupq_n_f32(-10.0));
    let scaled = vmulq_f32(xc, vdupq_n_f32(EXP_A));
    let i = vaddq_s32(vcvtq_s32_f32(scaled), vdupq_n_s32(EXP_B));
    vreinterpretq_f32_s32(i)
}

#[inline(always)]
unsafe fn vsiluq_f32_fast(x: float32x4_t) -> float32x4_t {
    let nx = vmaxq_f32(vminq_f32(vnegq_f32(x), vdupq_n_f32(10.0)), vdupq_n_f32(-10.0));
    let scaled = vmulq_f32(nx, vdupq_n_f32(EXP_A));
    let i = vaddq_s32(vcvtq_s32_f32(scaled), vdupq_n_s32(EXP_B));
    let ex = vreinterpretq_f32_s32(i);
    let den = vaddq_f32(vdupq_n_f32(1.0), ex);
    vdivq_f32(x, den)
}

#[inline(always)]
unsafe fn sum4_tree(e0: float32x4_t, e1: float32x4_t, e2: float32x4_t, e3: float32x4_t) -> f32 {
    let s = vaddq_f32(vaddq_f32(e0, e2), vaddq_f32(e1, e3));
    let a = vgetq_lane_f32::<0>(s) + vgetq_lane_f32::<2>(s);
    let b = vgetq_lane_f32::<1>(s) + vgetq_lane_f32::<3>(s);
    a + b
}

#[inline]
pub(crate) unsafe fn mix_fw_5_i8_to_f32(
    rows: [&[i8; 16]; 5],
    gw: [i8; 5],
    bias: &[f32; 16],
) -> [f32; 16] {
    let v0 = vld1q_s8(rows[0].as_ptr());
    let v1 = vld1q_s8(rows[1].as_ptr());
    let v2 = vld1q_s8(rows[2].as_ptr());
    let v3 = vld1q_s8(rows[3].as_ptr());
    let v4 = vld1q_s8(rows[4].as_ptr());

    let vq0 = vdupq_n_s8(gw[0]);
    let vq1 = vdupq_n_s8(gw[1]);
    let vq2 = vdupq_n_s8(gw[2]);
    let vq3 = vdupq_n_s8(gw[3]);
    let vq4 = vdupq_n_s8(gw[4]);

    let mut a0 = vmull_s8(vget_low_s8(v0), vget_low_s8(vq0));
    let mut a1 = vmull_high_s8(v0, vq0);
    a0 = vmlal_s8(a0, vget_low_s8(v1), vget_low_s8(vq1));
    a1 = vmlal_high_s8(a1, v1, vq1);
    a0 = vmlal_s8(a0, vget_low_s8(v2), vget_low_s8(vq2));
    a1 = vmlal_high_s8(a1, v2, vq2);
    a0 = vmlal_s8(a0, vget_low_s8(v3), vget_low_s8(vq3));
    a1 = vmlal_high_s8(a1, v3, vq3);
    a0 = vmlal_s8(a0, vget_low_s8(v4), vget_low_s8(vq4));
    a1 = vmlal_high_s8(a1, v4, vq4);

    let vscale = vdupq_n_f32(MIX_INV_SCALE);
    let f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a0))), vscale);
    let f1 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a0)), vscale);
    let f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a1))), vscale);
    let f3 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a1)), vscale);

    let mut out = [0.0f32; 16];
    let bp = bias.as_ptr();
    let op = out.as_mut_ptr();
    vst1q_f32(op, vaddq_f32(vld1q_f32(bp), f0));
    vst1q_f32(op.add(4), vaddq_f32(vld1q_f32(bp.add(4)), f1));
    vst1q_f32(op.add(8), vaddq_f32(vld1q_f32(bp.add(8)), f2));
    vst1q_f32(op.add(12), vaddq_f32(vld1q_f32(bp.add(12)), f3));
    out
}

#[inline]
pub(crate) unsafe fn add_scaled_16(dst: &mut [f32; 16], src: &[f32; 16], w: f32) {
    let vw = vdupq_n_f32(w);
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    for k in 0..4 {
        let off = k * 4;
        let d = vld1q_f32(dp.add(off));
        let s = vld1q_f32(sp.add(off));
        vst1q_f32(dp.add(off), vaddq_f32(d, vmulq_f32(s, vw)));
    }
}

#[inline(always)]
unsafe fn matvec_32x16(h: &[f32; 32], wt: &[f32; 32 * 16], b: &[f32; 16], out: &mut [f32; 16]) {
    let bp = b.as_ptr();
    let mut l0 = vld1q_f32(bp);
    let mut l1 = vld1q_f32(bp.add(4));
    let mut l2 = vld1q_f32(bp.add(8));
    let mut l3 = vld1q_f32(bp.add(12));
    let wp = wt.as_ptr();

    for j in 0..32 {
        let hj = vdupq_n_f32(*h.get_unchecked(j));
        let w = wp.add(j * 16);
        l0 = vaddq_f32(l0, vmulq_f32(vld1q_f32(w), hj));
        l1 = vaddq_f32(l1, vmulq_f32(vld1q_f32(w.add(4)), hj));
        l2 = vaddq_f32(l2, vmulq_f32(vld1q_f32(w.add(8)), hj));
        l3 = vaddq_f32(l3, vmulq_f32(vld1q_f32(w.add(12)), hj));
    }

    let op = out.as_mut_ptr();
    vst1q_f32(op, l0);
    vst1q_f32(op.add(4), l1);
    vst1q_f32(op.add(8), l2);
    vst1q_f32(op.add(12), l3);
}

#[inline]
pub(crate) unsafe fn backbone_forward_hi(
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

    for k in 0..8 {
        let off = k * 4;
        let s = vaddq_f32(
            vaddq_f32(vld1q_f32(a.add(off)), vld1q_f32(b.add(off))),
            vaddq_f32(
                vld1q_f32(c.add(off)),
                vaddq_f32(vld1q_f32(d.add(off)), vld1q_f32(e.add(off))),
            ),
        );
        vst1q_f32(hp.add(off), vsiluq_f32_fast(s));
    }
    matvec_32x16(h_out, &m.hi_wt.0, &m.hi_b.0, lg_hi);
}

#[inline]
pub(crate) unsafe fn backbone_forward_lo(
    m: &Model,
    h_in: &[f32; 32],
    hi: usize,
    lg_lo: &mut [f32; 16],
) {
    let he = m.hi_emb.0.as_ptr().add(hi * 32);
    let hp = h_in.as_ptr();
    let mut g = [0.0f32; 32];
    let gp = g.as_mut_ptr();

    for k in 0..8 {
        let off = k * 4;
        let s = vaddq_f32(vld1q_f32(hp.add(off)), vld1q_f32(he.add(off)));
        vst1q_f32(gp.add(off), vsiluq_f32_fast(s));
    }
    matvec_32x16(&g, &m.lo_wt.0, &m.lo_b.0, lg_lo);
}

#[inline]
pub(crate) unsafe fn softmax_quantize(
    logits: &[f32; 16],
    probs: &mut [f32; 16],
    cum: &mut [u16; 17],
) {
    let lp = logits.as_ptr();
    let l0 = vld1q_f32(lp);
    let l1 = vld1q_f32(lp.add(4));
    let l2 = vld1q_f32(lp.add(8));
    let l3 = vld1q_f32(lp.add(12));

    let mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(l0, l1), vmaxq_f32(l2, l3)));
    let vmx = vdupq_n_f32(mx);

    let e0 = vexpq_f32_fast(vsubq_f32(l0, vmx));
    let e1 = vexpq_f32_fast(vsubq_f32(l1, vmx));
    let e2 = vexpq_f32_fast(vsubq_f32(l2, vmx));
    let e3 = vexpq_f32_fast(vsubq_f32(l3, vmx));

    let sum = sum4_tree(e0, e1, e2, e3);
    let inv = 1.0f32 / sum;
    let vinv = vdupq_n_f32(inv);

    let pp = probs.as_mut_ptr();
    vst1q_f32(pp, vmulq_f32(e0, vinv));
    vst1q_f32(pp.add(4), vmulq_f32(e1, vinv));
    vst1q_f32(pp.add(8), vmulq_f32(e2, vinv));
    vst1q_f32(pp.add(12), vmulq_f32(e3, vinv));

    let scale = inv * ((TFREQ - 32) as f32);
    let vscale = vdupq_n_f32(scale);
    let one = vdupq_n_u16(1);

    let u0 = vmovn_u32(vcvtq_u32_f32(vmulq_f32(e0, vscale)));
    let u1 = vmovn_u32(vcvtq_u32_f32(vmulq_f32(e1, vscale)));
    let u2 = vmovn_u32(vcvtq_u32_f32(vmulq_f32(e2, vscale)));
    let u3 = vmovn_u32(vcvtq_u32_f32(vmulq_f32(e3, vscale)));

    let mut q0 = vaddq_u16(one, vcombine_u16(u0, u1));
    let mut q1 = vaddq_u16(one, vcombine_u16(u2, u3));

    // Parallel prefix sum across both uint16x8_t halves.
    let z = vdupq_n_u16(0);
    q0 = vaddq_u16(q0, vextq_u16::<7>(z, q0));
    q0 = vaddq_u16(q0, vextq_u16::<6>(z, q0));
    q0 = vaddq_u16(q0, vextq_u16::<4>(z, q0));

    q1 = vaddq_u16(q1, vextq_u16::<7>(z, q1));
    q1 = vaddq_u16(q1, vextq_u16::<6>(z, q1));
    q1 = vaddq_u16(q1, vextq_u16::<4>(z, q1));
    q1 = vaddq_u16(q1, vdupq_laneq_u16::<7>(q0));
    q1 = vsetq_lane_u16::<7>(TFREQ as u16, q1);

    cum[0] = 0;
    vst1q_u16(cum.as_mut_ptr().add(1), q0);
    vst1q_u16(cum.as_mut_ptr().add(9), q1);
}

#[inline]
pub(crate) unsafe fn rans_find_sym(cum: &[u16; 17], v: u32) -> usize {
    let q0 = vld1q_u16(cum.as_ptr().add(1));
    let q1 = vld1q_u16(cum.as_ptr().add(9));
    let vv = vdupq_n_u16(v as u16);
    let m0 = vreinterpretq_s16_u16(vcgeq_u16(vv, q0));
    let m1 = vreinterpretq_s16_u16(vcgeq_u16(vv, q1));
    (-(vaddvq_s16(vaddq_s16(m0, m1)) as i32)) as usize
}

#[inline]
pub(crate) unsafe fn dot_f32_16(g: &[f32; 16], l: &[f32; 16]) -> f32 {
    let gp = g.as_ptr();
    let lp = l.as_ptr();
    let p0 = vmulq_f32(vld1q_f32(gp), vld1q_f32(lp));
    let p1 = vmulq_f32(vld1q_f32(gp.add(4)), vld1q_f32(lp.add(4)));
    let p2 = vmulq_f32(vld1q_f32(gp.add(8)), vld1q_f32(lp.add(8)));
    let p3 = vmulq_f32(vld1q_f32(gp.add(12)), vld1q_f32(lp.add(12)));
    sum4_tree(p0, p1, p2, p3)
}

#[inline]
pub(crate) unsafe fn dot_f32_i8_16(g: &[f32; 16], v: &[i8; 16]) -> f32 {
    let raw = vld1q_s8(v.as_ptr());
    let lo16 = vmovl_s8(vget_low_s8(raw));
    let hi16 = vmovl_high_s8(raw);

    let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
    let f1 = vcvtq_f32_s32(vmovl_high_s16(lo16));
    let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
    let f3 = vcvtq_f32_s32(vmovl_high_s16(hi16));

    let gp = g.as_ptr();
    let p0 = vmulq_f32(vld1q_f32(gp), f0);
    let p1 = vmulq_f32(vld1q_f32(gp.add(4)), f1);
    let p2 = vmulq_f32(vld1q_f32(gp.add(8)), f2);
    let p3 = vmulq_f32(vld1q_f32(gp.add(12)), f3);
    sum4_tree(p0, p1, p2, p3) * Q_INV_SCALE
}

#[inline]
pub(crate) unsafe fn update_i8_row(row: &mut [i8; 16], g: &[f32; 16], lr_q: f32, decay: f32) {
    let raw = vld1q_s8(row.as_ptr());
    let lo16 = vmovl_s8(vget_low_s8(raw));
    let hi16 = vmovl_high_s8(raw);

    let r0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
    let r1 = vcvtq_f32_s32(vmovl_high_s16(lo16));
    let r2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
    let r3 = vcvtq_f32_s32(vmovl_high_s16(hi16));

    let vdec = vdupq_n_f32(decay);
    let vlr = vdupq_n_f32(lr_q);
    let gp = g.as_ptr();

    let n0 = vsubq_f32(vmulq_f32(r0, vdec), vmulq_f32(vld1q_f32(gp), vlr));
    let n1 = vsubq_f32(vmulq_f32(r1, vdec), vmulq_f32(vld1q_f32(gp.add(4)), vlr));
    let n2 = vsubq_f32(vmulq_f32(r2, vdec), vmulq_f32(vld1q_f32(gp.add(8)), vlr));
    let n3 = vsubq_f32(vmulq_f32(r3, vdec), vmulq_f32(vld1q_f32(gp.add(12)), vlr));

    let q0 = vqmovn_s32(vcvtnq_s32_f32(n0));
    let q1 = vqmovn_s32(vcvtnq_s32_f32(n1));
    let q2 = vqmovn_s32(vcvtnq_s32_f32(n2));
    let q3 = vqmovn_s32(vcvtnq_s32_f32(n3));

    let b0 = vqmovn_s16(vcombine_s16(q0, q1));
    let b1 = vqmovn_s16(vcombine_s16(q2, q3));
    vst1q_s8(row.as_mut_ptr(), vcombine_s8(b0, b1));
}

#[inline]
pub(crate) unsafe fn update_bias_row(row: &mut [f32; 16], g: &[f32; 16], lr: f32, decay: f32) {
    let vdec = vdupq_n_f32(decay);
    let vlr = vdupq_n_f32(lr);
    let rp = row.as_mut_ptr();
    let gp = g.as_ptr();
    for k in 0..4 {
        let off = k * 4;
        let r = vld1q_f32(rp.add(off));
        let gv = vld1q_f32(gp.add(off));
        let n = vsubq_f32(vmulq_f32(r, vdec), vmulq_f32(gv, vlr));
        vst1q_f32(rp.add(off), n);
    }
}
