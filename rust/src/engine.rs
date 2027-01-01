//! NeonFW-SLM v2 core compression/decompression engine and LPZF frame codec.
//!
//! 4-stream lockstep INT8 fast-weight neural layers (O1, O2, O4, O7, S3) +
//! pretrained NSLM0001 backbone warm-up + online-SGD neural gate +
//! 4-way branchless division-free rANS.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::gpu::Backend;
use crate::model::{Model, NeuralBackbone};
use crate::simd;

pub const BLOCK_SIZE: usize = 65536;
pub const BLOCK_SIZE_MED: usize = 131072;
pub const BLOCK_SIZE_LARGE: usize = 262144;
pub const SC_STEPS: usize = 4096;

/// Deterministic block size chosen from uncompressed input length.
///
/// Uses 256 KiB blocks for >= 1 MiB payloads, 128 KiB for 512 KiB..1 MiB,
/// and 64 KiB for smaller payloads to balance ratio and multi-core parallelism.
#[inline]
pub const fn block_size_for_len(orig_size: usize) -> usize {
    if orig_size >= 1024 * 1024 {
        BLOCK_SIZE_LARGE
    } else if orig_size >= 512 * 1024 {
        BLOCK_SIZE_MED
    } else {
        BLOCK_SIZE
    }
}
pub const PREC: u32 = 12;
pub const TFREQ: u32 = 1 << PREC;

const RANS_L: u32 = 1 << 16;
const N_FW: usize = 5;
const N_HEADS: usize = N_FW + 1;
const Q_SCALE: f32 = 24.0;

const HI0_SZ: usize = 256;
const HI1_SZ: usize = 2048;
const HI2_SZ: usize = 4096;
const HI3_SZ: usize = 2048;
const HI4_SZ: usize = 512;
const LO0_SZ: usize = 4096;
const LO1_SZ: usize = 2048;
const LO2_SZ: usize = 4096;
const LO3_SZ: usize = 2048;
const LO4_SZ: usize = 512;

const HI1_MASK: usize = HI1_SZ - 1;
const HI2_MASK: usize = HI2_SZ - 1;
const HI3_MASK: usize = HI3_SZ - 1;
const HI4_MASK: usize = HI4_SZ - 1;
const LO1_MASK: usize = LO1_SZ - 1;
const LO2_MASK: usize = LO2_SZ - 1;
const LO3_MASK: usize = LO3_SZ - 1;
const LO4_MASK: usize = LO4_SZ - 1;

const LR_FW: [f32; N_FW] = [0.65, 0.90, 1.15, 1.35, 1.00];
const WD_FW: f32 = 0.0020;
const LR_GATE: f32 = 0.012;
const WD_GATE: f32 = 0.001;
const L1_GATE: f32 = 0.003;
const LR_BIAS: f32 = 0.005;
const SKIP_THRESH: u32 = 3880;
const BB_WARMUP: usize = 128;

const LPZF_MAGIC: &[u8; 4] = b"LPZF";
const LPZF_HEADER_LEN: usize = 24;

/* ============================== Compile-Time Tables ============================== */

const CRC32_TABLE: [u32; 256] = {
    let mut tbl = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if (c & 1) != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        tbl[i] = c;
        i += 1;
    }
    tbl
};

const RANS_RCP64: [u64; (TFREQ as usize) + 1] = {
    let mut tbl = [0u64; (TFREQ as usize) + 1];
    let mut d = 2usize;
    while d <= TFREQ as usize {
        let num: u128 = (1u128 << 64) + ((d as u128) - 1);
        tbl[d] = (num / (d as u128)) as u64;
        d += 1;
    }
    tbl
};

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32_aarch64_hw(data: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32b, __crc32d, __crc32h, __crc32w};
    let mut c = 0xFFFF_FFFFu32;
    let mut ptr = data.as_ptr();
    let mut rem = data.len();
    while rem >= 8 {
        let v = (ptr as *const u64).read_unaligned().to_le();
        c = __crc32d(c, v);
        ptr = ptr.add(8);
        rem -= 8;
    }
    if rem >= 4 {
        let v = (ptr as *const u32).read_unaligned().to_le();
        c = __crc32w(c, v);
        ptr = ptr.add(4);
        rem -= 4;
    }
    if rem >= 2 {
        let v = (ptr as *const u16).read_unaligned().to_le();
        c = __crc32h(c, v);
        ptr = ptr.add(2);
        rem -= 2;
    }
    if rem == 1 {
        c = __crc32b(c, *ptr);
    }
    c ^ 0xFFFF_FFFF
}

/// Computes IEEE 802.3 CRC-32 checksum.
pub fn crc32(data: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("crc") {
            return unsafe { crc32_aarch64_hw(data) };
        }
    }
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = CRC32_TABLE[((c ^ (b as u32)) & 0xFF) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFF_FFFF
}

/* ============================== Public Options & Context ============================== */

/// Compression options shared across LPZF frames, LPGZ containers, and C/Zstd APIs.
#[derive(Debug, Clone, Copy)]
pub struct CompressOptions {
    pub level: i32,
    pub threads: usize,
    pub backend: Backend,
}

impl Default for CompressOptions {
    fn default() -> Self {
        Self {
            level: 3,
            threads: 0,
            backend: Backend::Auto,
        }
    }
}

/// L2-cache-resident INT8 fast-weight neural state (~308 KB per worker).
struct FWState {
    hi0: Box<[[i8; 16]]>,
    hi1: Box<[[i8; 16]]>,
    hi2: Box<[[i8; 16]]>,
    hi3: Box<[[i8; 16]]>,
    hi4: Box<[[i8; 16]]>,
    lo0: Box<[[i8; 16]]>,
    lo1: Box<[[i8; 16]]>,
    lo2: Box<[[i8; 16]]>,
    lo3: Box<[[i8; 16]]>,
    lo4: Box<[[i8; 16]]>,
    w_hi: [f32; N_HEADS],
    w_lo: [f32; N_HEADS],
    bias_hi: [f32; 16],
    bias_lo: [f32; 16],
}

impl FWState {
    fn new() -> Self {
        Self {
            hi0: vec![[0i8; 16]; HI0_SZ].into_boxed_slice(),
            hi1: vec![[0i8; 16]; HI1_SZ].into_boxed_slice(),
            hi2: vec![[0i8; 16]; HI2_SZ].into_boxed_slice(),
            hi3: vec![[0i8; 16]; HI3_SZ].into_boxed_slice(),
            hi4: vec![[0i8; 16]; HI4_SZ].into_boxed_slice(),
            lo0: vec![[0i8; 16]; LO0_SZ].into_boxed_slice(),
            lo1: vec![[0i8; 16]; LO1_SZ].into_boxed_slice(),
            lo2: vec![[0i8; 16]; LO2_SZ].into_boxed_slice(),
            lo3: vec![[0i8; 16]; LO3_SZ].into_boxed_slice(),
            lo4: vec![[0i8; 16]; LO4_SZ].into_boxed_slice(),
            w_hi: [0.35, 0.10, 0.10, 0.10, 0.10, 0.10],
            w_lo: [0.35, 0.10, 0.10, 0.10, 0.10, 0.10],
            bias_hi: [0.0; 16],
            bias_lo: [0.0; 16],
        }
    }

    fn reset(&mut self) {
        self.hi0.fill([0; 16]);
        self.hi1.fill([0; 16]);
        self.hi2.fill([0; 16]);
        self.hi3.fill([0; 16]);
        self.hi4.fill([0; 16]);
        self.lo0.fill([0; 16]);
        self.lo1.fill([0; 16]);
        self.lo2.fill([0; 16]);
        self.lo3.fill([0; 16]);
        self.lo4.fill([0; 16]);
        self.bias_hi = [0.0; 16];
        self.bias_lo = [0.0; 16];
        self.w_hi[0] = 0.35;
        self.w_lo[0] = 0.35;
        for k in 1..N_HEADS {
            self.w_hi[k] = 0.10;
            self.w_lo[k] = 0.10;
        }
    }
}

/// Reusable per-thread worker context (~308 KB FWState + rANS super-chunk scratch).
pub struct WorkerContext {
    fw: FWState,
    sym_buf: [Box<[u32]>; 4],
    rans_scratch: [Box<[u16]>; 4],
}

// Compile-time check that WorkerContext is Send.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<WorkerContext>();
};

impl WorkerContext {
    /// Allocates a new reusable worker context.
    pub fn new() -> Self {
        Self {
            fw: FWState::new(),
            sym_buf: [
                vec![0u32; SC_STEPS * 2].into_boxed_slice(),
                vec![0u32; SC_STEPS * 2].into_boxed_slice(),
                vec![0u32; SC_STEPS * 2].into_boxed_slice(),
                vec![0u32; SC_STEPS * 2].into_boxed_slice(),
            ],
            rans_scratch: [
                vec![0u16; SC_STEPS * 2 + 16].into_boxed_slice(),
                vec![0u16; SC_STEPS * 2 + 16].into_boxed_slice(),
                vec![0u16; SC_STEPS * 2 + 16].into_boxed_slice(),
                vec![0u16; SC_STEPS * 2 + 16].into_boxed_slice(),
            ],
        }
    }
}

impl Default for WorkerContext {
    fn default() -> Self {
        Self::new()
    }
}

/* ============================== Math & Context Helpers ============================== */

#[inline(always)]
fn hash32(mut x: u32) -> u32 {
    x = x.wrapping_mul(0x9e37_79b1);
    x ^ (x >> 16)
}

#[inline(always)]
fn hash64(mut x: u64) -> u32 {
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    (x ^ (x >> 32)) as u32
}

#[inline(always)]
fn relu_w(w: f32) -> f32 {
    if w > 0.0 { w } else { 0.0 }
}

#[inline(always)]
fn quant_gw(w: f32) -> i8 {
    if w <= 0.0 {
        return 0;
    }
    let v = (w * 16.0 + 0.5) as i32;
    v.min(50) as i8
}

#[inline(always)]
fn compute_ctx5(h: u64) -> [u32; N_FW] {
    let b1 = (h & 0xFF) as u32;
    let b3 = ((h >> 16) & 0xFF) as u32;
    let b6 = ((h >> 40) & 0xFF) as u32;
    let d3 = (b3.wrapping_sub(b6) >> 3) & 0x1F;
    let s3 = (b3 << 5) | d3;
    [
        b1,
        hash32((h & 0xFFFF) as u32),
        hash32((h & 0xFFFF_FFFF) as u32),
        hash64(h & 0x00FF_FFFF_FFFF_FFFF),
        hash32(s3),
    ]
}

#[inline(always)]
fn rans_enc_sym(mut x: u32, cum: u32, freq: u32, buf: &mut [u16], ptr: &mut usize) -> u32 {
    if x >= (freq << 20) {
        *ptr -= 1;
        // SAFETY: rans_scratch has SC_STEPS*2 + 16 entries and each symbol emits at most 1 u16.
        unsafe { *buf.get_unchecked_mut(*ptr) = (x & 0xFFFF) as u16 };
        x >>= 16;
    }
    let q = if freq == 1 {
        x
    } else {
        // SAFETY: freq is in 1..=TFREQ, which is within RANS_RCP64's 0..=TFREQ bounds.
        let rcp = unsafe { *RANS_RCP64.get_unchecked(freq as usize) };
        (((x as u128) * (rcp as u128)) >> 64) as u32
    };
    let r = x - q * freq;
    (q << PREC) + r + cum
}

#[inline(always)]
fn rans_renorm_dec(mut x: u32, pay: &[u8], off: &mut usize, end: usize) -> u32 {
    if x < RANS_L {
        let w = if *off + 2 <= end {
            // SAFETY: caller verified end <= pay.len() before the decode loop.
            let v = unsafe {
                u16::from_le_bytes([*pay.get_unchecked(*off), *pay.get_unchecked(*off + 1)]) as u32
            };
            *off += 2;
            v
        } else {
            0
        };
        x = (x << 16) | w;
    }
    x
}

/* ============================== Block Compress / Decompress ============================== */

pub(crate) fn compress_block_with_ctx(
    bb: &Model,
    ctx: &mut WorkerContext,
    data: &[u8],
    out: &mut Vec<u8>,
) {
    let fw = &mut ctx.fw;
    fw.reset();
    out.clear();
    out.reserve(data.len() / 2 + 4096);

    let n = data.len();
    let l = n / 4;
    let rem = n - l * 4;
    out.push(rem as u8);
    out.extend_from_slice(&data[l * 4..n]);
    if l == 0 {
        return;
    }

    let src: [&[u8]; 4] = [
        &data[0..l],
        &data[l..2 * l],
        &data[2 * l..3 * l],
        &data[3 * l..4 * l],
    ];
    let mut h8 = [0u64; 4];

    let decay = 1.0f32 - WD_FW;
    let lr0 = LR_FW[0] * Q_SCALE;
    let lr1 = LR_FW[1] * Q_SCALE;
    let lr2 = LR_FW[2] * Q_SCALE;
    let lr3 = LR_FW[3] * Q_SCALE;
    let lr4 = LR_FW[4] * Q_SCALE;

    let mut ctx5 = [[0u32; N_FW]; 4];
    let mut bb_h = [[0.0f32; 32]; 4];
    let mut bb_lg_hi = [[0.0f32; 16]; 4];
    let mut bb_lg_lo = [[0.0f32; 16]; 4];
    let mut r_hi = [[[0i8; 16]; N_FW]; 4];
    let mut r_lo = [[[0i8; 16]; N_FW]; 4];
    let mut slot_hi = [[0usize; N_FW]; 4];
    let mut slot_lo = [[0usize; N_FW]; 4];
    let mut m = [[0.0f32; 16]; 4];
    let mut pf = [[0.0625f32; 16]; 4];
    let mut cum = [[0u16; 17]; 4];

    let mut sc_start = 0usize;
    while sc_start < l {
        let sc_len = (l - sc_start).min(SC_STEPS);

        for j in 0..sc_len {
            let t = sc_start + j;
            let run_bb = t < BB_WARMUP;
            let upd_gate = (t < 64) || ((t & 7) == 0);

            let mut b = [0u8; 4];
            let mut hi = [0usize; 4];
            let mut lo = [0usize; 4];
            for s in 0..4 {
                let bv = unsafe { *src[s].get_unchecked(t) };
                b[s] = bv;
                hi[s] = (bv >> 4) as usize;
                lo[s] = (bv & 15) as usize;
            }

            let mut ctx5_computed = false;
            let mut bb_h_computed = false;

            /* ---- HIGH NIBBLE ---- */
            let mut gwh = [0i8; N_FW];
            let mut sum_gwh = 0i32;
            for k in 0..N_FW {
                gwh[k] = quant_gw(fw.w_hi[k + 1]);
                sum_gwh += gwh[k] as i32;
            }
            let w0_hi = if run_bb { relu_w(fw.w_hi[0]) } else { 0.0 };
            let active_hi = (sum_gwh > 0) || (w0_hi > 0.0);

            if !active_hi && !upd_gate {
                for s in 0..4 {
                    unsafe {
                        *ctx.sym_buf[s].get_unchecked_mut(j * 2) =
                            (((hi[s] as u32) * 256) << 16) | 256;
                    }
                }
            } else {
                for s in 0..4 {
                    ctx5[s] = compute_ctx5(h8[s]);
                    let s0 = ctx5[s][0] as usize;
                    let s1 = (ctx5[s][1] as usize) & HI1_MASK;
                    let s2 = (ctx5[s][2] as usize) & HI2_MASK;
                    let s3 = (ctx5[s][3] as usize) & HI3_MASK;
                    let s4 = (ctx5[s][4] as usize) & HI4_MASK;
                    slot_hi[s] = [s0, s1, s2, s3, s4];

                    let (v0, v1, v2, v3, v4) = unsafe {
                        (
                            fw.hi0.get_unchecked(s0),
                            fw.hi1.get_unchecked(s1),
                            fw.hi2.get_unchecked(s2),
                            fw.hi3.get_unchecked(s3),
                            fw.hi4.get_unchecked(s4),
                        )
                    };
                    if upd_gate {
                        r_hi[s] = [*v0, *v1, *v2, *v3, *v4];
                    }

                    m[s] = simd::mix_fw_5_i8_to_f32([v0, v1, v2, v3, v4], gwh, &fw.bias_hi);
                    if run_bb {
                        let h = h8[s];
                        bb.forward_hi(
                            (h & 0xFF) as usize,
                            ((h >> 8) & 0xFF) as usize,
                            ((h >> 16) & 0xFF) as usize,
                            ((h >> 24) & 0xFF) as usize,
                            &mut bb_h[s],
                            &mut bb_lg_hi[s],
                        );
                        simd::add_scaled_16(&mut m[s], &bb_lg_hi[s], w0_hi);
                    }
                }
                ctx5_computed = true;
                if run_bb {
                    bb_h_computed = true;
                }

                let mut freq = [256u32; 4];
                if !active_hi {
                    pf = [[0.0625f32; 16]; 4];
                    for s in 0..4 {
                        unsafe {
                            *ctx.sym_buf[s].get_unchecked_mut(j * 2) =
                                (((hi[s] as u32) * 256) << 16) | 256;
                        }
                    }
                } else {
                    for s in 0..4 {
                        simd::softmax_quantize(&m[s], &mut pf[s], &mut cum[s]);
                    }
                    for s in 0..4 {
                        let sym = hi[s];
                        let (c, f) = unsafe {
                            let c0 = *cum[s].get_unchecked(sym) as u32;
                            let c1 = *cum[s].get_unchecked(sym + 1) as u32;
                            (c0, c1 - c0)
                        };
                        freq[s] = f;
                        unsafe {
                            *ctx.sym_buf[s].get_unchecked_mut(j * 2) = (c << 16) | f;
                        }
                    }
                }

                let lrg = if t < 64 { LR_GATE } else { LR_GATE * 2.0 };
                for s in 0..4 {
                    if freq[s] <= SKIP_THRESH || upd_gate {
                        let mut g = pf[s];
                        unsafe { *g.get_unchecked_mut(hi[s]) -= 1.0 };
                        if active_hi {
                            simd::update_bias_row(&mut fw.bias_hi, &g, LR_BIAS, 0.995);
                        }
                        if upd_gate {
                            if run_bb {
                                let d = simd::dot_f32_16(&g, &bb_lg_hi[s]);
                                let nw = (fw.w_hi[0] * (1.0 - WD_GATE) - lrg * d - L1_GATE)
                                    .clamp(-0.30, 3.125);
                                fw.w_hi[0] = nw;
                            }
                            for k in 0..N_FW {
                                let d = simd::dot_f32_i8_16(&g, &r_hi[s][k]);
                                let nw = (fw.w_hi[k + 1] * (1.0 - WD_GATE) - lrg * d - L1_GATE)
                                    .clamp(-0.30, 3.125);
                                fw.w_hi[k + 1] = nw;
                            }
                        }
                        if freq[s] <= SKIP_THRESH {
                            unsafe {
                                simd::update_i8_row(fw.hi0.get_unchecked_mut(slot_hi[s][0]), &g, lr0, decay);
                                simd::update_i8_row(fw.hi1.get_unchecked_mut(slot_hi[s][1]), &g, lr1, decay);
                                simd::update_i8_row(fw.hi2.get_unchecked_mut(slot_hi[s][2]), &g, lr2, decay);
                                simd::update_i8_row(fw.hi3.get_unchecked_mut(slot_hi[s][3]), &g, lr3, decay);
                                simd::update_i8_row(fw.hi4.get_unchecked_mut(slot_hi[s][4]), &g, lr4, decay);
                            }
                        }
                    }
                }
            }

            /* ---- LOW NIBBLE ---- */
            let mut gwl = [0i8; N_FW];
            let mut sum_gwl = 0i32;
            for k in 0..N_FW {
                gwl[k] = quant_gw(fw.w_lo[k + 1]);
                sum_gwl += gwl[k] as i32;
            }
            let w0_lo = if run_bb { relu_w(fw.w_lo[0]) } else { 0.0 };
            let active_lo = (sum_gwl > 0) || (w0_lo > 0.0);

            if !active_lo && !upd_gate {
                for s in 0..4 {
                    unsafe {
                        *ctx.sym_buf[s].get_unchecked_mut(j * 2 + 1) =
                            (((lo[s] as u32) * 256) << 16) | 256;
                    }
                }
            } else {
                if !ctx5_computed {
                    for s in 0..4 {
                        ctx5[s] = compute_ctx5(h8[s]);
                    }
                }
                if run_bb && !bb_h_computed {
                    let mut dummy = [0.0f32; 16];
                    for s in 0..4 {
                        let h = h8[s];
                        bb.forward_hi(
                            (h & 0xFF) as usize,
                            ((h >> 8) & 0xFF) as usize,
                            ((h >> 16) & 0xFF) as usize,
                            ((h >> 24) & 0xFF) as usize,
                            &mut bb_h[s],
                            &mut dummy,
                        );
                    }
                }

                for s in 0..4 {
                    let hi_mix = (hi[s] as u32).wrapping_mul(0x9e37_79b9);
                    let s0 = ((ctx5[s][0] as usize) << 4) | hi[s];
                    let s1 = ((ctx5[s][1] ^ hi_mix) as usize) & LO1_MASK;
                    let s2 = ((ctx5[s][2] ^ hi_mix) as usize) & LO2_MASK;
                    let s3 = ((ctx5[s][3] ^ hi_mix) as usize) & LO3_MASK;
                    let s4 = ((ctx5[s][4] ^ hi_mix) as usize) & LO4_MASK;
                    slot_lo[s] = [s0, s1, s2, s3, s4];

                    let (v0, v1, v2, v3, v4) = unsafe {
                        (
                            fw.lo0.get_unchecked(s0),
                            fw.lo1.get_unchecked(s1),
                            fw.lo2.get_unchecked(s2),
                            fw.lo3.get_unchecked(s3),
                            fw.lo4.get_unchecked(s4),
                        )
                    };
                    if upd_gate {
                        r_lo[s] = [*v0, *v1, *v2, *v3, *v4];
                    }

                    m[s] = simd::mix_fw_5_i8_to_f32([v0, v1, v2, v3, v4], gwl, &fw.bias_lo);
                    if run_bb {
                        bb.forward_lo(&bb_h[s], hi[s], &mut bb_lg_lo[s]);
                        simd::add_scaled_16(&mut m[s], &bb_lg_lo[s], w0_lo);
                    }
                }

                let mut freq = [256u32; 4];
                if !active_lo {
                    pf = [[0.0625f32; 16]; 4];
                    for s in 0..4 {
                        unsafe {
                            *ctx.sym_buf[s].get_unchecked_mut(j * 2 + 1) =
                                (((lo[s] as u32) * 256) << 16) | 256;
                        }
                    }
                } else {
                    for s in 0..4 {
                        simd::softmax_quantize(&m[s], &mut pf[s], &mut cum[s]);
                    }
                    for s in 0..4 {
                        let sym = lo[s];
                        let (c, f) = unsafe {
                            let c0 = *cum[s].get_unchecked(sym) as u32;
                            let c1 = *cum[s].get_unchecked(sym + 1) as u32;
                            (c0, c1 - c0)
                        };
                        freq[s] = f;
                        unsafe {
                            *ctx.sym_buf[s].get_unchecked_mut(j * 2 + 1) = (c << 16) | f;
                        }
                    }
                }

                let lrg = if t < 64 { LR_GATE } else { LR_GATE * 2.0 };
                for s in 0..4 {
                    if freq[s] <= SKIP_THRESH || upd_gate {
                        let mut g = pf[s];
                        unsafe { *g.get_unchecked_mut(lo[s]) -= 1.0 };
                        if active_lo {
                            simd::update_bias_row(&mut fw.bias_lo, &g, LR_BIAS, 0.995);
                        }
                        if upd_gate {
                            if run_bb {
                                let d = simd::dot_f32_16(&g, &bb_lg_lo[s]);
                                let nw = (fw.w_lo[0] * (1.0 - WD_GATE) - lrg * d - L1_GATE)
                                    .clamp(-0.30, 3.125);
                                fw.w_lo[0] = nw;
                            }
                            for k in 0..N_FW {
                                let d = simd::dot_f32_i8_16(&g, &r_lo[s][k]);
                                let nw = (fw.w_lo[k + 1] * (1.0 - WD_GATE) - lrg * d - L1_GATE)
                                    .clamp(-0.30, 3.125);
                                fw.w_lo[k + 1] = nw;
                            }
                        }
                        if freq[s] <= SKIP_THRESH {
                            unsafe {
                                simd::update_i8_row(fw.lo0.get_unchecked_mut(slot_lo[s][0]), &g, lr0, decay);
                                simd::update_i8_row(fw.lo1.get_unchecked_mut(slot_lo[s][1]), &g, lr1, decay);
                                simd::update_i8_row(fw.lo2.get_unchecked_mut(slot_lo[s][2]), &g, lr2, decay);
                                simd::update_i8_row(fw.lo3.get_unchecked_mut(slot_lo[s][3]), &g, lr3, decay);
                                simd::update_i8_row(fw.lo4.get_unchecked_mut(slot_lo[s][4]), &g, lr4, decay);
                            }
                        }
                    }
                }
            }

            for s in 0..4 {
                h8[s] = (h8[s] << 8) | (b[s] as u64);
            }
        }

        /* Reverse branchless rANS encode for the 4 streams */
        let mut x = [RANS_L; 4];
        let mut start_idx = [0usize; 4];
        let mut nw = [0u32; 4];
        let mut tot_words = 0usize;

        for s in 0..4 {
            let end = ctx.rans_scratch[s].len();
            let mut p = end;
            let mut xs = RANS_L;
            let sb = &ctx.sym_buf[s];
            for i in (0..sc_len).rev() {
                let (slo, shi) = unsafe { (*sb.get_unchecked(i * 2 + 1), *sb.get_unchecked(i * 2)) };
                xs = rans_enc_sym(xs, slo >> 16, slo & 0xFFFF, &mut ctx.rans_scratch[s], &mut p);
                xs = rans_enc_sym(xs, shi >> 16, shi & 0xFFFF, &mut ctx.rans_scratch[s], &mut p);
            }
            x[s] = xs;
            start_idx[s] = p;
            nw[s] = (end - p) as u32;
            tot_words += nw[s] as usize;
        }

        out.reserve(32 + tot_words * 2 + 8);
        for &w in &nw {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for &xs in &x {
            out.extend_from_slice(&xs.to_le_bytes());
        }
        for s in 0..4 {
            let words = &ctx.rans_scratch[s][start_idx[s]..];
            #[cfg(target_endian = "little")]
            {
                let bytes = unsafe {
                    std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 2)
                };
                out.extend_from_slice(bytes);
            }
            #[cfg(not(target_endian = "little"))]
            {
                for &word in words {
                    out.extend_from_slice(&word.to_le_bytes());
                }
            }
        }

        sc_start += SC_STEPS;
    }

    out.extend_from_slice(&[0u8; 8]);
}

pub(crate) fn decompress_block_with_ctx(
    bb: &Model,
    ctx: &mut WorkerContext,
    pay: &[u8],
    out_len: usize,
    out: &mut [u8],
) -> Result<(), String> {
    if out.len() < out_len {
        return Err("output buffer too small for block".to_string());
    }
    let fw = &mut ctx.fw;
    fw.reset();

    let l = out_len / 4;
    if pay.is_empty() {
        return Err("truncated block payload".to_string());
    }
    let rem = pay[0] as usize;
    if rem != out_len - l * 4 || 1 + rem > pay.len() {
        return Err("corrupt block remainder header".to_string());
    }
    out[l * 4..l * 4 + rem].copy_from_slice(&pay[1..1 + rem]);
    if l == 0 {
        return Ok(());
    }

    let mut pos = 1 + rem;
    let mut h8 = [0u64; 4];

    let decay = 1.0f32 - WD_FW;
    let lr0 = LR_FW[0] * Q_SCALE;
    let lr1 = LR_FW[1] * Q_SCALE;
    let lr2 = LR_FW[2] * Q_SCALE;
    let lr3 = LR_FW[3] * Q_SCALE;
    let lr4 = LR_FW[4] * Q_SCALE;

    let mut ctx5 = [[0u32; N_FW]; 4];
    let mut bb_h = [[0.0f32; 32]; 4];
    let mut bb_lg_hi = [[0.0f32; 16]; 4];
    let mut bb_lg_lo = [[0.0f32; 16]; 4];
    let mut r_hi = [[[0i8; 16]; N_FW]; 4];
    let mut r_lo = [[[0i8; 16]; N_FW]; 4];
    let mut slot_hi = [[0usize; N_FW]; 4];
    let mut slot_lo = [[0usize; N_FW]; 4];
    let mut m = [[0.0f32; 16]; 4];
    let mut pf = [[0.0625f32; 16]; 4];
    let mut cum = [[0u16; 17]; 4];

    let mut sc_start = 0usize;
    while sc_start < l {
        let sc_len = (l - sc_start).min(SC_STEPS);
        if pos + 32 > pay.len() {
            return Err("truncated super-chunk header".to_string());
        }
        let mut nw = [0u32; 4];
        let mut x = [0u32; 4];
        for s in 0..4 {
            let o = pos + s * 4;
            nw[s] = u32::from_le_bytes([pay[o], pay[o + 1], pay[o + 2], pay[o + 3]]);
        }
        for s in 0..4 {
            let o = pos + 16 + s * 4;
            x[s] = u32::from_le_bytes([pay[o], pay[o + 1], pay[o + 2], pay[o + 3]]);
        }

        let mut r_off = [0usize; 4];
        let mut r_end = [0usize; 4];
        let mut off = pos + 32;
        for s in 0..4 {
            let bytes = (nw[s] as usize)
                .checked_mul(2)
                .ok_or_else(|| "super-chunk stream length overflow".to_string())?;
            let end = off
                .checked_add(bytes)
                .ok_or_else(|| "super-chunk stream offset overflow".to_string())?;
            if end > pay.len() {
                return Err("truncated super-chunk rANS stream".to_string());
            }
            r_off[s] = off;
            r_end[s] = end;
            off = end;
        }
        pos = off;

        for j in 0..sc_len {
            let t = sc_start + j;
            let run_bb = t < BB_WARMUP;
            let upd_gate = (t < 64) || ((t & 7) == 0);

            let mut hi = [0usize; 4];
            let mut lo = [0usize; 4];
            let mut ctx5_computed = false;
            let mut bb_h_computed = false;

            /* ---- HIGH NIBBLE ---- */
            let mut gwh = [0i8; N_FW];
            let mut sum_gwh = 0i32;
            for k in 0..N_FW {
                gwh[k] = quant_gw(fw.w_hi[k + 1]);
                sum_gwh += gwh[k] as i32;
            }
            let w0_hi = if run_bb { relu_w(fw.w_hi[0]) } else { 0.0 };
            let active_hi = (sum_gwh > 0) || (w0_hi > 0.0);

            if !active_hi && !upd_gate {
                for s in 0..4 {
                    let xs = x[s];
                    let v = xs & (TFREQ - 1);
                    hi[s] = (v >> 8) as usize;
                    let nx = 256 * (xs >> PREC) + (v & 255);
                    x[s] = rans_renorm_dec(nx, pay, &mut r_off[s], r_end[s]);
                }
            } else {
                for s in 0..4 {
                    ctx5[s] = compute_ctx5(h8[s]);
                    let s0 = ctx5[s][0] as usize;
                    let s1 = (ctx5[s][1] as usize) & HI1_MASK;
                    let s2 = (ctx5[s][2] as usize) & HI2_MASK;
                    let s3 = (ctx5[s][3] as usize) & HI3_MASK;
                    let s4 = (ctx5[s][4] as usize) & HI4_MASK;
                    slot_hi[s] = [s0, s1, s2, s3, s4];

                    let (v0, v1, v2, v3, v4) = unsafe {
                        (
                            fw.hi0.get_unchecked(s0),
                            fw.hi1.get_unchecked(s1),
                            fw.hi2.get_unchecked(s2),
                            fw.hi3.get_unchecked(s3),
                            fw.hi4.get_unchecked(s4),
                        )
                    };
                    if upd_gate {
                        r_hi[s] = [*v0, *v1, *v2, *v3, *v4];
                    }

                    m[s] = simd::mix_fw_5_i8_to_f32([v0, v1, v2, v3, v4], gwh, &fw.bias_hi);
                    if run_bb {
                        let h = h8[s];
                        bb.forward_hi(
                            (h & 0xFF) as usize,
                            ((h >> 8) & 0xFF) as usize,
                            ((h >> 16) & 0xFF) as usize,
                            ((h >> 24) & 0xFF) as usize,
                            &mut bb_h[s],
                            &mut bb_lg_hi[s],
                        );
                        simd::add_scaled_16(&mut m[s], &bb_lg_hi[s], w0_hi);
                    }
                }
                ctx5_computed = true;
                if run_bb {
                    bb_h_computed = true;
                }

                let mut freq = [256u32; 4];
                if !active_hi {
                    pf = [[0.0625f32; 16]; 4];
                    for s in 0..4 {
                        let xs = x[s];
                        let v = xs & (TFREQ - 1);
                        hi[s] = (v >> 8) as usize;
                        let nx = 256 * (xs >> PREC) + (v & 255);
                        x[s] = rans_renorm_dec(nx, pay, &mut r_off[s], r_end[s]);
                    }
                } else {
                    for s in 0..4 {
                        simd::softmax_quantize(&m[s], &mut pf[s], &mut cum[s]);
                    }
                    for s in 0..4 {
                        let xs = x[s];
                        let v = xs & (TFREQ - 1);
                        let sym = simd::rans_find_sym(&cum[s], v);
                        let (c, f) = unsafe {
                            let c0 = *cum[s].get_unchecked(sym) as u32;
                            let c1 = *cum[s].get_unchecked(sym + 1) as u32;
                            (c0, c1 - c0)
                        };
                        let nx = f * (xs >> PREC) + (v - c);
                        x[s] = rans_renorm_dec(nx, pay, &mut r_off[s], r_end[s]);
                        hi[s] = sym;
                        freq[s] = f;
                    }
                }

                let lrg = if t < 64 { LR_GATE } else { LR_GATE * 2.0 };
                for s in 0..4 {
                    if freq[s] <= SKIP_THRESH || upd_gate {
                        let mut g = pf[s];
                        unsafe { *g.get_unchecked_mut(hi[s]) -= 1.0 };
                        if active_hi {
                            simd::update_bias_row(&mut fw.bias_hi, &g, LR_BIAS, 0.995);
                        }
                        if upd_gate {
                            if run_bb {
                                let d = simd::dot_f32_16(&g, &bb_lg_hi[s]);
                                let nw = (fw.w_hi[0] * (1.0 - WD_GATE) - lrg * d - L1_GATE)
                                    .clamp(-0.30, 3.125);
                                fw.w_hi[0] = nw;
                            }
                            for k in 0..N_FW {
                                let d = simd::dot_f32_i8_16(&g, &r_hi[s][k]);
                                let nw = (fw.w_hi[k + 1] * (1.0 - WD_GATE) - lrg * d - L1_GATE)
                                    .clamp(-0.30, 3.125);
                                fw.w_hi[k + 1] = nw;
                            }
                        }
                        if freq[s] <= SKIP_THRESH {
                            unsafe {
                                simd::update_i8_row(fw.hi0.get_unchecked_mut(slot_hi[s][0]), &g, lr0, decay);
                                simd::update_i8_row(fw.hi1.get_unchecked_mut(slot_hi[s][1]), &g, lr1, decay);
                                simd::update_i8_row(fw.hi2.get_unchecked_mut(slot_hi[s][2]), &g, lr2, decay);
                                simd::update_i8_row(fw.hi3.get_unchecked_mut(slot_hi[s][3]), &g, lr3, decay);
                                simd::update_i8_row(fw.hi4.get_unchecked_mut(slot_hi[s][4]), &g, lr4, decay);
                            }
                        }
                    }
                }
            }

            /* ---- LOW NIBBLE ---- */
            let mut gwl = [0i8; N_FW];
            let mut sum_gwl = 0i32;
            for k in 0..N_FW {
                gwl[k] = quant_gw(fw.w_lo[k + 1]);
                sum_gwl += gwl[k] as i32;
            }
            let w0_lo = if run_bb { relu_w(fw.w_lo[0]) } else { 0.0 };
            let active_lo = (sum_gwl > 0) || (w0_lo > 0.0);

            if !active_lo && !upd_gate {
                for s in 0..4 {
                    let xs = x[s];
                    let v = xs & (TFREQ - 1);
                    lo[s] = (v >> 8) as usize;
                    let nx = 256 * (xs >> PREC) + (v & 255);
                    x[s] = rans_renorm_dec(nx, pay, &mut r_off[s], r_end[s]);
                }
            } else {
                if !ctx5_computed {
                    for s in 0..4 {
                        ctx5[s] = compute_ctx5(h8[s]);
                    }
                }
                if run_bb && !bb_h_computed {
                    let mut dummy = [0.0f32; 16];
                    for s in 0..4 {
                        let h = h8[s];
                        bb.forward_hi(
                            (h & 0xFF) as usize,
                            ((h >> 8) & 0xFF) as usize,
                            ((h >> 16) & 0xFF) as usize,
                            ((h >> 24) & 0xFF) as usize,
                            &mut bb_h[s],
                            &mut dummy,
                        );
                    }
                }

                for s in 0..4 {
                    let hi_mix = (hi[s] as u32).wrapping_mul(0x9e37_79b9);
                    let s0 = ((ctx5[s][0] as usize) << 4) | hi[s];
                    let s1 = ((ctx5[s][1] ^ hi_mix) as usize) & LO1_MASK;
                    let s2 = ((ctx5[s][2] ^ hi_mix) as usize) & LO2_MASK;
                    let s3 = ((ctx5[s][3] ^ hi_mix) as usize) & LO3_MASK;
                    let s4 = ((ctx5[s][4] ^ hi_mix) as usize) & LO4_MASK;
                    slot_lo[s] = [s0, s1, s2, s3, s4];

                    let (v0, v1, v2, v3, v4) = unsafe {
                        (
                            fw.lo0.get_unchecked(s0),
                            fw.lo1.get_unchecked(s1),
                            fw.lo2.get_unchecked(s2),
                            fw.lo3.get_unchecked(s3),
                            fw.lo4.get_unchecked(s4),
                        )
                    };
                    if upd_gate {
                        r_lo[s] = [*v0, *v1, *v2, *v3, *v4];
                    }

                    m[s] = simd::mix_fw_5_i8_to_f32([v0, v1, v2, v3, v4], gwl, &fw.bias_lo);
                    if run_bb {
                        bb.forward_lo(&bb_h[s], hi[s], &mut bb_lg_lo[s]);
                        simd::add_scaled_16(&mut m[s], &bb_lg_lo[s], w0_lo);
                    }
                }

                let mut freq = [256u32; 4];
                if !active_lo {
                    pf = [[0.0625f32; 16]; 4];
                    for s in 0..4 {
                        let xs = x[s];
                        let v = xs & (TFREQ - 1);
                        lo[s] = (v >> 8) as usize;
                        let nx = 256 * (xs >> PREC) + (v & 255);
                        x[s] = rans_renorm_dec(nx, pay, &mut r_off[s], r_end[s]);
                    }
                } else {
                    for s in 0..4 {
                        simd::softmax_quantize(&m[s], &mut pf[s], &mut cum[s]);
                    }
                    for s in 0..4 {
                        let xs = x[s];
                        let v = xs & (TFREQ - 1);
                        let sym = simd::rans_find_sym(&cum[s], v);
                        let (c, f) = unsafe {
                            let c0 = *cum[s].get_unchecked(sym) as u32;
                            let c1 = *cum[s].get_unchecked(sym + 1) as u32;
                            (c0, c1 - c0)
                        };
                        let nx = f * (xs >> PREC) + (v - c);
                        x[s] = rans_renorm_dec(nx, pay, &mut r_off[s], r_end[s]);
                        lo[s] = sym;
                        freq[s] = f;
                    }
                }

                let lrg = if t < 64 { LR_GATE } else { LR_GATE * 2.0 };
                for s in 0..4 {
                    if freq[s] <= SKIP_THRESH || upd_gate {
                        let mut g = pf[s];
                        unsafe { *g.get_unchecked_mut(lo[s]) -= 1.0 };
                        if active_lo {
                            simd::update_bias_row(&mut fw.bias_lo, &g, LR_BIAS, 0.995);
                        }
                        if upd_gate {
                            if run_bb {
                                let d = simd::dot_f32_16(&g, &bb_lg_lo[s]);
                                let nw = (fw.w_lo[0] * (1.0 - WD_GATE) - lrg * d - L1_GATE)
                                    .clamp(-0.30, 3.125);
                                fw.w_lo[0] = nw;
                            }
                            for k in 0..N_FW {
                                let d = simd::dot_f32_i8_16(&g, &r_lo[s][k]);
                                let nw = (fw.w_lo[k + 1] * (1.0 - WD_GATE) - lrg * d - L1_GATE)
                                    .clamp(-0.30, 3.125);
                                fw.w_lo[k + 1] = nw;
                            }
                        }
                        if freq[s] <= SKIP_THRESH {
                            unsafe {
                                simd::update_i8_row(fw.lo0.get_unchecked_mut(slot_lo[s][0]), &g, lr0, decay);
                                simd::update_i8_row(fw.lo1.get_unchecked_mut(slot_lo[s][1]), &g, lr1, decay);
                                simd::update_i8_row(fw.lo2.get_unchecked_mut(slot_lo[s][2]), &g, lr2, decay);
                                simd::update_i8_row(fw.lo3.get_unchecked_mut(slot_lo[s][3]), &g, lr3, decay);
                                simd::update_i8_row(fw.lo4.get_unchecked_mut(slot_lo[s][4]), &g, lr4, decay);
                            }
                        }
                    }
                }
            }

            for s in 0..4 {
                let bv = ((hi[s] << 4) | lo[s]) as u8;
                unsafe { *out.get_unchecked_mut(s * l + t) = bv };
                h8[s] = (h8[s] << 8) | (bv as u64);
            }
        }

        sc_start += SC_STEPS;
    }

    Ok(())
}

/* ============================== Parallel Block Helpers ============================== */

pub(crate) fn resolve_threads(requested: usize, n_jobs: usize) -> usize {
    if n_jobs <= 1 {
        return 1;
    }
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let target = if requested == 0 { avail } else { requested };
    target.max(1).min(n_jobs)
}

pub(crate) fn compress_blocks_parallel(
    model: &Model,
    src: &[u8],
    opts: &CompressOptions,
    reuse_ctx: Option<&mut WorkerContext>,
) -> Vec<Vec<u8>> {
    if src.is_empty() {
        return Vec::new();
    }
    let block_size = block_size_for_len(src.len());
    let n_blocks = src.len().div_ceil(block_size);
    let nt = resolve_threads(opts.threads, n_blocks);

    if nt <= 1 {
        let mut owned_ctx;
        let ctx = match reuse_ctx {
            Some(c) => c,
            None => {
                owned_ctx = WorkerContext::new();
                &mut owned_ctx
            }
        };
        let mut blocks = Vec::with_capacity(n_blocks);
        for b in 0..n_blocks {
            let start = b * block_size;
            let end = (start + block_size).min(src.len());
            let mut buf = Vec::new();
            compress_block_with_ctx(model, ctx, &src[start..end], &mut buf);
            blocks.push(buf);
        }
        return blocks;
    }

    let next_block = AtomicUsize::new(0);
    let results: Vec<std::sync::Mutex<Vec<u8>>> = (0..n_blocks)
        .map(|_| std::sync::Mutex::new(Vec::new()))
        .collect();

    std::thread::scope(|scope| {
        for _ in 0..nt {
            let next_ref = &next_block;
            let results_ref = &results;
            scope.spawn(move || {
                let mut local_ctx = WorkerContext::new();
                loop {
                    let b = next_ref.fetch_add(1, Ordering::Relaxed);
                    if b >= n_blocks {
                        break;
                    }
                    let start = b * block_size;
                    let end = (start + block_size).min(src.len());
                    let mut buf = Vec::new();
                    compress_block_with_ctx(model, &mut local_ctx, &src[start..end], &mut buf);
                    *results_ref[b].lock().unwrap() = buf;
                }
            });
        }
    });

    results
        .into_iter()
        .map(|m| m.into_inner().unwrap())
        .collect()
}

/* ============================== Public LPZF Frame API ============================== */

/// Returns a safe upper bound on the compressed LPZF frame size for `src_len` input bytes.
pub fn compress_bound(src_len: usize) -> usize {
    let n_blocks = if src_len == 0 {
        0
    } else {
        src_len.div_ceil(BLOCK_SIZE)
    };
    LPZF_HEADER_LEN
        .saturating_add(n_blocks.saturating_mul(512))
        .saturating_add(src_len.saturating_mul(2))
        .saturating_add(1024)
}

/// Reads the original uncompressed size from an LPZF frame header without decompressing.
pub fn frame_content_size(src: &[u8]) -> Option<u64> {
    if src.len() < LPZF_HEADER_LEN || &src[0..4] != LPZF_MAGIC || src[4] != 1 {
        return None;
    }
    Some(u64::from_le_bytes([
        src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
    ]))
}

/// Compresses `src` into a standalone LPZF v1 frame.
pub fn compress_frame(
    model: &Model,
    src: &[u8],
    opts: &CompressOptions,
) -> Result<Vec<u8>, String> {
    let blocks = compress_blocks_parallel(model, src, opts, None);
    Ok(assemble_lpzf_frame(src, &blocks))
}

/// Compresses `src` into an LPZF v1 frame, reusing `ctx` when running single-threaded.
pub fn compress_frame_with_ctx(
    model: &Model,
    ctx: &mut WorkerContext,
    src: &[u8],
    opts: &CompressOptions,
) -> Result<Vec<u8>, String> {
    let blocks = compress_blocks_parallel(model, src, opts, Some(ctx));
    Ok(assemble_lpzf_frame(src, &blocks))
}

fn assemble_lpzf_frame(src: &[u8], blocks: &[Vec<u8>]) -> Vec<u8> {
    let n_blocks = blocks.len();
    let payload_total: usize = blocks.iter().map(|b| b.len()).sum();
    let total_len = LPZF_HEADER_LEN + n_blocks * 8 + payload_total;

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(LPZF_MAGIC);
    out.push(1u8); // ver = 1
    out.push(0u8); // flags = 0
    out.extend_from_slice(&0u16.to_le_bytes()); // rsv = 0
    out.extend_from_slice(&(src.len() as u64).to_le_bytes());
    out.extend_from_slice(&crc32(src).to_le_bytes());
    out.extend_from_slice(&(n_blocks as u32).to_le_bytes());

    let mut rel_off = (LPZF_HEADER_LEN + n_blocks * 8) as u32;
    for b in blocks {
        out.extend_from_slice(&rel_off.to_le_bytes());
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        rel_off = rel_off.wrapping_add(b.len() as u32);
    }
    for b in blocks {
        out.extend_from_slice(b);
    }
    out
}

/// Decompresses a standalone LPZF v1 frame.
pub fn decompress_frame(model: &Model, src: &[u8]) -> Result<Vec<u8>, String> {
    let mut ctx = WorkerContext::new();
    decompress_frame_with_ctx(model, &mut ctx, src)
}

/// Decompresses a standalone LPZF v1 frame, reusing `ctx` for single-block frames.
pub fn decompress_frame_with_ctx(
    model: &Model,
    ctx: &mut WorkerContext,
    src: &[u8],
) -> Result<Vec<u8>, String> {
    if src.len() < LPZF_HEADER_LEN || &src[0..4] != LPZF_MAGIC {
        return Err("not an LPZF frame".to_string());
    }
    if src[4] != 1 {
        return Err(format!("unsupported LPZF version: {}", src[4]));
    }

    let orig_size = u64::from_le_bytes([
        src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
    ]) as usize;
    let expected_crc = u32::from_le_bytes([src[16], src[17], src[18], src[19]]);
    let n_blocks = u32::from_le_bytes([src[20], src[21], src[22], src[23]]) as usize;

    if orig_size == 0 {
        if n_blocks != 0 {
            return Err("empty LPZF frame has non-zero block count".to_string());
        }
        if crc32(&[]) != expected_crc {
            return Err("LPZF CRC32 mismatch".to_string());
        }
        return Ok(Vec::new());
    }

    let block_size = block_size_for_len(orig_size);
    let expected_blocks = orig_size.div_ceil(block_size);
    if n_blocks != expected_blocks {
        return Err(format!(
            "LPZF block count mismatch: got {n_blocks}, expected {expected_blocks}"
        ));
    }

    let table_end = LPZF_HEADER_LEN
        .checked_add(n_blocks.checked_mul(8).ok_or("block table overflow")?)
        .ok_or("block table overflow")?;
    if table_end > src.len() {
        return Err("LPZF frame truncated in block table".to_string());
    }

    let mut specs: Vec<(usize, usize, usize)> = Vec::with_capacity(n_blocks);
    for b in 0..n_blocks {
        let toff = LPZF_HEADER_LEN + b * 8;
        let rel_off = u32::from_le_bytes([src[toff], src[toff + 1], src[toff + 2], src[toff + 3]])
            as usize;
        let blen = u32::from_le_bytes([
            src[toff + 4],
            src[toff + 5],
            src[toff + 6],
            src[toff + 7],
        ]) as usize;
        let bend = rel_off
            .checked_add(blen)
            .ok_or("LPZF block offset overflow")?;
        if rel_off < table_end || bend > src.len() {
            return Err("LPZF block payload out of bounds".to_string());
        }
        let bout = if b == n_blocks - 1 {
            orig_size - b * block_size
        } else {
            block_size
        };
        specs.push((rel_off, blen, bout));
    }

    let mut out = vec![0u8; orig_size];
    let nt = resolve_threads(0, n_blocks);

    if nt <= 1 {
        for (b, &(rel_off, blen, bout)) in specs.iter().enumerate() {
            let dst_slice = &mut out[b * block_size..b * block_size + bout];
            decompress_block_with_ctx(model, ctx, &src[rel_off..rel_off + blen], bout, dst_slice)?;
        }
    } else {
        let mut chunks: Vec<&mut [u8]> = out.chunks_mut(block_size).collect();
        let jobs: Vec<(&[u8], usize, &mut [u8])> = specs
            .iter()
            .zip(chunks.iter_mut())
            .map(|(&(rel_off, blen, bout), dst)| (&src[rel_off..rel_off + blen], bout, &mut **dst))
            .collect();

        let next_job = AtomicUsize::new(0);
        let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        let jobs_mutex: Vec<std::sync::Mutex<Option<(&[u8], usize, &mut [u8])>>> =
            jobs.into_iter().map(|j| std::sync::Mutex::new(Some(j))).collect();

        std::thread::scope(|scope| {
            for _ in 0..nt {
                let next_ref = &next_job;
                let jobs_ref = &jobs_mutex;
                let err_ref = &first_err;
                scope.spawn(move || {
                    let mut local_ctx = WorkerContext::new();
                    loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= jobs_ref.len() {
                            break;
                        }
                        if err_ref.lock().unwrap().is_some() {
                            break;
                        }
                        let (pay, bout, dst) = jobs_ref[idx].lock().unwrap().take().unwrap();
                        if let Err(e) =
                            decompress_block_with_ctx(model, &mut local_ctx, pay, bout, dst)
                        {
                            let mut guard = err_ref.lock().unwrap();
                            if guard.is_none() {
                                *guard = Some(e);
                            }
                            break;
                        }
                    }
                });
            }
        });

        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
    }

    let actual_crc = crc32(&out);
    if actual_crc != expected_crc {
        return Err(format!(
            "LPZF CRC32 mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
        ));
    }

    Ok(out)
}
