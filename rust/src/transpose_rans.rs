//! Fast byte-plane stride transpose + 4-way interleaved 12-bit static rANS codec.
//!
//! Targets float32 / bf16 / f16 tensors (`.safetensors`, model weights) and
//! low-order-entropy binary blobs (`neon_slm.bin`) where LZ77 finds few matches
//! and the text-trained neural model underperforms.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::engine::resolve_threads;

const PROB_BITS: u32 = 12;
const PROB_SCALE: u32 = 1 << PROB_BITS; // 4096
const PROB_MASK: u32 = PROB_SCALE - 1;
const RANS_L: u32 = 1 << 16;

const PLANE_RAW: u8 = 0;
const PLANE_CONST: u8 = 1;
const PLANE_RANS4: u8 = 2;

/// Result of a fast strided entropy probe over 16 KiB of interior samples.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StrideProbe {
    pub h1: f64,
    pub h2: f64,
    pub h4: f64,
    pub min_h2: f64,
    pub max_h2: f64,
    pub min_h4: f64,
    pub max_h4: f64,
}

impl StrideProbe {
    /// Best stride and its average per-lane entropy.
    pub fn best_stride(&self) -> (usize, f64) {
        if self.h4 + 0.15 < self.h2 && self.h4 + 0.15 < self.h1 {
            (4, self.h4)
        } else if self.h2 + 0.15 < self.h1 {
            (2, self.h2)
        } else {
            (1, self.h1)
        }
    }

    /// Detects strong float/tensor byte-lane structure (high-entropy mantissa lane +
    /// low-entropy exponent lane) where LZ77 will find negligible matches.
    pub fn detect_float_stride(&self) -> Option<usize> {
        if self.max_h4 > 7.4 && self.min_h4 < 6.2 && self.h4 + 0.15 < self.h2 && self.h4 + 0.15 < self.h1 {
            Some(4)
        } else if self.max_h2 > 7.4 && self.min_h2 < 6.2 && self.h2 + 0.15 < self.h1 {
            Some(2)
        } else {
            None
        }
    }
}

#[inline]
fn hist_entropy(counts: &[u32; 256], n: usize) -> f64 {
    if n == 0 {
        return 8.0;
    }
    let inv = 1.0f64 / (n as f64);
    let mut h = 0.0f64;
    for &c in counts {
        if c > 0 {
            let p = (c as f64) * inv;
            h -= p * p.log2();
        }
    }
    h
}

/// Samples up to 16 KiB across 4 aligned interior slices to estimate order-0 entropy
/// at strides 1, 2, and 4 in ~15 microseconds.
pub(crate) fn probe_stride(src: &[u8]) -> StrideProbe {
    let mut c4 = [[0u32; 256]; 4];
    let mut lane_n = 0usize;

    if src.len() <= 16384 {
        let n4 = src.len() / 4;
        for chunk in src[..n4 * 4].chunks_exact(4) {
            c4[0][chunk[0] as usize] += 1;
            c4[1][chunk[1] as usize] += 1;
            c4[2][chunk[2] as usize] += 1;
            c4[3][chunk[3] as usize] += 1;
        }
        lane_n = n4;
    } else {
        let slice_len = 4096usize;
        let max_start = (src.len() - slice_len) & !3;
        const PCTS: [usize; 4] = [15, 38, 62, 85];
        for &pct in &PCTS {
            let start = ((max_start * pct) / 100) & !3;
            for chunk in src[start..start + slice_len].chunks_exact(4) {
                c4[0][chunk[0] as usize] += 1;
                c4[1][chunk[1] as usize] += 1;
                c4[2][chunk[2] as usize] += 1;
                c4[3][chunk[3] as usize] += 1;
            }
            lane_n += slice_len / 4;
        }
    }

    let mut h_lanes4 = [0.0f64; 4];
    for l in 0..4 {
        h_lanes4[l] = hist_entropy(&c4[l], lane_n);
    }
    let h4 = 0.25 * (h_lanes4[0] + h_lanes4[1] + h_lanes4[2] + h_lanes4[3]);
    let min_h4 = h_lanes4[0].min(h_lanes4[1]).min(h_lanes4[2]).min(h_lanes4[3]);
    let max_h4 = h_lanes4[0].max(h_lanes4[1]).max(h_lanes4[2]).max(h_lanes4[3]);

    let mut c2_0 = [0u32; 256];
    let mut c2_1 = [0u32; 256];
    let mut c1 = [0u32; 256];
    for s in 0..256 {
        let e = c4[0][s] + c4[2][s];
        let o = c4[1][s] + c4[3][s];
        c2_0[s] = e;
        c2_1[s] = o;
        c1[s] = e + o;
    }
    let h2_0 = hist_entropy(&c2_0, lane_n * 2);
    let h2_1 = hist_entropy(&c2_1, lane_n * 2);
    let h2 = 0.5 * (h2_0 + h2_1);
    let min_h2 = h2_0.min(h2_1);
    let max_h2 = h2_0.max(h2_1);
    let h1 = hist_entropy(&c1, lane_n * 4);

    StrideProbe {
        h1,
        h2,
        h4,
        min_h2,
        max_h2,
        min_h4,
        max_h4,
    }
}

/* ============================== Normalization & Tables ============================== */

fn normalize_freqs(counts: &[u64; 256], total: usize) -> ([u16; 256], [u16; 256]) {
    let mut norm = [0u16; 256];
    let mut sum = 0u32;
    let tot = total as u128;

    for s in 0..256 {
        let c = counts[s];
        if c > 0 {
            let scaled = ((c as u128 * PROB_SCALE as u128 + (tot >> 1)) / tot) as u32;
            let f = scaled.clamp(1, PROB_SCALE - 1) as u16;
            norm[s] = f;
            sum += f as u32;
        }
    }

    while sum > PROB_SCALE {
        let mut best_s = 0usize;
        let mut best_f = 1u16;
        for s in 0..256 {
            if norm[s] > best_f {
                best_f = norm[s];
                best_s = s;
            }
        }
        norm[best_s] -= 1;
        sum -= 1;
    }

    if sum < PROB_SCALE {
        let mut best_s = 0usize;
        let mut best_c = 0u64;
        for s in 0..256 {
            if counts[s] > best_c {
                best_c = counts[s];
                best_s = s;
            }
        }
        norm[best_s] += (PROB_SCALE - sum) as u16;
    }

    let mut cum = [0u16; 256];
    let mut acc = 0u16;
    for s in 0..256 {
        cum[s] = acc;
        acc += norm[s];
    }
    debug_assert_eq!(acc as u32, PROB_SCALE);
    (norm, cum)
}

#[derive(Clone, Copy)]
struct EncSym {
    freq: u32,
    cum: u32,
    rcp: u64,
    shift: u32,
}

fn build_enc_table(norm: &[u16; 256], cum: &[u16; 256]) -> [EncSym; 256] {
    let mut tbl = [EncSym {
        freq: 1,
        cum: 0,
        rcp: 0,
        shift: 32,
    }; 256];
    for s in 0..256 {
        let f = norm[s] as u32;
        if f > 0 {
            let (rcp, shift) = if f == 1 {
                (1u64 << 32, 32)
            } else {
                // Exact u32 division by f using 64-bit multiply-shift:
                // ceil(2^(32 + k) / f) where k = 31 - (f - 1).leading_zeros() (so 2^k >= f).
                let k = 32 - (f - 1).leading_zeros();
                let shift = 32 + k;
                let rcp = ((1u128 << shift) + (f as u128 - 1)) / (f as u128);
                (rcp as u64, shift)
            };
            tbl[s] = EncSym {
                freq: f,
                cum: cum[s] as u32,
                rcp,
                shift,
            };
        }
    }
    tbl
}

fn rans_encode_segment(seg: &[u8], enc: &[EncSym; 256]) -> Vec<u8> {
    let mut states = [RANS_L; 4];
    let mut words: Vec<u16> = Vec::with_capacity((seg.len() >> 1) + 16);

    for i in (0..seg.len()).rev() {
        let k = i & 3;
        let sym = enc[seg[i] as usize];
        let mut x = states[k];
        let x_max = sym.freq << 20;
        if x >= x_max {
            words.push((x & 0xFFFF) as u16);
            x >>= 16;
        }
        let q = (((x as u64) * sym.rcp) >> sym.shift) as u32;
        let r = x - q * sym.freq;
        states[k] = (q << PROB_BITS) + r + sym.cum;
    }

    let mut out = Vec::with_capacity(16 + words.len() * 2);
    for &st in &states {
        out.extend_from_slice(&st.to_le_bytes());
    }
    for &w in words.iter().rev() {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

#[allow(unused_assignments)]
fn rans_decode_segment(
    src: &[u8],
    out: &mut [u8],
    sym_lut: &[u8; PROB_SCALE as usize],
    freq_cum: &[u32; 256],
) -> Result<(), String> {
    if src.len() < 16 {
        return Err("rans4 segment truncated in header".to_string());
    }
    let mut s0 = u32::from_le_bytes(src[0..4].try_into().unwrap());
    let mut s1 = u32::from_le_bytes(src[4..8].try_into().unwrap());
    let mut s2 = u32::from_le_bytes(src[8..12].try_into().unwrap());
    let mut s3 = u32::from_le_bytes(src[12..16].try_into().unwrap());

    let mut pos = 16usize;
    let src_len = src.len();
    let n = out.len();

    macro_rules! step {
        ($st:expr, $dst:expr) => {{
            let slot = ($st & PROB_MASK) as usize;
            let sym = sym_lut[slot];
            let fc = freq_cum[sym as usize];
            let freq = fc & 0xFFFF;
            let cum = fc >> 16;
            $dst = sym;
            $st = freq * ($st >> PROB_BITS) + (slot as u32) - cum;
            if $st < RANS_L {
                if pos + 2 > src_len {
                    return Err("rans4 segment truncated in stream".to_string());
                }
                let w = u16::from_le_bytes([src[pos], src[pos + 1]]) as u32;
                pos += 2;
                $st = ($st << 16) | w;
            }
        }};
    }

    let mut i = 0usize;
    while i + 4 <= n {
        step!(s0, out[i]);
        step!(s1, out[i + 1]);
        step!(s2, out[i + 2]);
        step!(s3, out[i + 3]);
        i += 4;
    }
    if i < n {
        step!(s0, out[i]);
        i += 1;
    }
    if i < n {
        step!(s1, out[i]);
        i += 1;
    }
    if i < n {
        step!(s2, out[i]);
    }
    Ok(())
}

/* ============================== Plane Codec ============================== */

pub(crate) fn encode_plane(plane: &[u8], threads: usize) -> Vec<u8> {
    let n = plane.len();
    if n == 0 {
        return vec![PLANE_RAW];
    }

    // Fast 16 KiB sample entropy gate on large planes: skip full histogram on random mantissas.
    if n > 65536 {
        let mut sc = [0u32; 256];
        let slice_len = 4096usize;
        let max_start = n - slice_len;
        for &pct in &[15usize, 38, 62, 85] {
            let start = (max_start * pct) / 100;
            for &b in &plane[start..start + slice_len] {
                sc[b as usize] += 1;
            }
        }
        if hist_entropy(&sc, slice_len * 4) >= 7.88 {
            let mut raw = Vec::with_capacity(1 + n);
            raw.push(PLANE_RAW);
            raw.extend_from_slice(plane);
            return raw;
        }
    }

    let mut counts = [0u64; 256];
    for &b in plane {
        counts[b as usize] += 1;
    }

    // Check single-symbol constant plane
    let mut nonzero = 0usize;
    let mut single_sym = 0u8;
    for s in 0..256 {
        if counts[s] > 0 {
            nonzero += 1;
            single_sym = s as u8;
        }
    }
    if nonzero == 1 {
        return vec![PLANE_CONST, single_sym];
    }

    // Fast entropy check: if >= 7.88 bits/byte, raw store immediately without encoding
    let inv = 1.0f64 / (n as f64);
    let mut h = 0.0f64;
    for &c in &counts {
        if c > 0 {
            let p = (c as f64) * inv;
            h -= p * p.log2();
        }
    }
    if h >= 7.88 {
        let mut raw = Vec::with_capacity(1 + n);
        raw.push(PLANE_RAW);
        raw.extend_from_slice(plane);
        return raw;
    }

    let (norm, cum) = normalize_freqs(&counts, n);
    let enc = build_enc_table(&norm, &cum);

    // Choose segment count for parallel encoding/decoding
    let nt = resolve_threads(threads, 16);
    let n_segs = if n < 65536 || nt <= 1 {
        1usize
    } else {
        (n / 65536).clamp(1, nt.min(16))
    };
    let seg_size = n.div_ceil(n_segs);

    let segs: Vec<Vec<u8>> = if n_segs == 1 {
        vec![rans_encode_segment(plane, &enc)]
    } else {
        let next = AtomicUsize::new(0);
        let results: Vec<Mutex<Vec<u8>>> = (0..n_segs).map(|_| Mutex::new(Vec::new())).collect();
        std::thread::scope(|scope| {
            for _ in 0..nt.min(n_segs) {
                let next_ref = &next;
                let res_ref = &results;
                let enc_ref = &enc;
                scope.spawn(move || loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= n_segs {
                        break;
                    }
                    let start = idx * seg_size;
                    let end = (start + seg_size).min(n);
                    let encoded = if start < end {
                        rans_encode_segment(&plane[start..end], enc_ref)
                    } else {
                        Vec::new()
                    };
                    *res_ref[idx].lock().unwrap() = encoded;
                });
            }
        });
        results.into_iter().map(|m| m.into_inner().unwrap()).collect()
    };

    // Serialize header + table + segments
    let mut body = Vec::with_capacity(512 + n);
    body.push((nonzero - 1) as u8);
    for s in 0..256 {
        let f = norm[s];
        if f > 0 {
            body.push(s as u8);
            if f < 128 {
                body.push(f as u8);
            } else {
                body.push(((f & 0x7F) as u8) | 0x80);
                body.push((f >> 7) as u8);
            }
        }
    }
    body.push(n_segs as u8);
    for seg in &segs {
        body.extend_from_slice(&(seg.len() as u32).to_le_bytes());
    }
    for seg in &segs {
        body.extend_from_slice(seg);
    }

    if body.len() + 5 < 1 + n {
        let mut out = Vec::with_capacity(5 + body.len());
        out.push(PLANE_RANS4);
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    } else {
        let mut raw = Vec::with_capacity(1 + n);
        raw.push(PLANE_RAW);
        raw.extend_from_slice(plane);
        raw
    }
}

pub(crate) fn decode_plane(
    payload: &[u8],
    cursor: &mut usize,
    plane_len: usize,
    threads: usize,
) -> Result<Vec<u8>, String> {
    decode_plane_cow(payload, cursor, plane_len, threads).map(std::borrow::Cow::into_owned)
}

fn decode_plane_cow<'a>(
    payload: &'a [u8],
    cursor: &mut usize,
    plane_len: usize,
    threads: usize,
) -> Result<std::borrow::Cow<'a, [u8]>, String> {
    use std::borrow::Cow;
    if *cursor >= payload.len() {
        return Err("transpose_rans plane mode truncated".to_string());
    }
    let mode = payload[*cursor];
    *cursor += 1;

    match mode {
        PLANE_RAW => {
            if *cursor + plane_len > payload.len() {
                return Err("transpose_rans raw plane truncated".to_string());
            }
            let slice = &payload[*cursor..*cursor + plane_len];
            *cursor += plane_len;
            Ok(Cow::Borrowed(slice))
        }
        PLANE_CONST => {
            if *cursor >= payload.len() {
                return Err("transpose_rans const plane truncated".to_string());
            }
            let val = payload[*cursor];
            *cursor += 1;
            Ok(Cow::Owned(vec![val; plane_len]))
        }
        PLANE_RANS4 => {
            if *cursor + 4 > payload.len() {
                return Err("transpose_rans rans4 length truncated".to_string());
            }
            let body_len =
                u32::from_le_bytes(payload[*cursor..*cursor + 4].try_into().unwrap()) as usize;
            *cursor += 4;
            if *cursor + body_len > payload.len() {
                return Err("transpose_rans rans4 body truncated".to_string());
            }
            let body = &payload[*cursor..*cursor + body_len];
            *cursor += body_len;

            if body.is_empty() {
                return Err("transpose_rans empty rans4 body".to_string());
            }
            let mut pos = 0usize;
            let n_sym = (body[pos] as usize) + 1;
            pos += 1;

            let mut norm = [0u16; 256];
            let mut total_f = 0u32;
            for _ in 0..n_sym {
                if pos + 2 > body.len() {
                    return Err("transpose_rans freq table truncated".to_string());
                }
                let sym = body[pos] as usize;
                pos += 1;
                let lo = body[pos] as u16;
                pos += 1;
                let f = if (lo & 0x80) == 0 {
                    lo
                } else {
                    if pos >= body.len() {
                        return Err("transpose_rans freq varint truncated".to_string());
                    }
                    let hi = body[pos] as u16;
                    pos += 1;
                    (lo & 0x7F) | (hi << 7)
                };
                if f == 0 || f >= PROB_SCALE as u16 {
                    return Err("transpose_rans invalid symbol freq".to_string());
                }
                norm[sym] = f;
                total_f += f as u32;
            }
            if total_f != PROB_SCALE {
                return Err(format!(
                    "transpose_rans freq sum mismatch: got {total_f}, expected {PROB_SCALE}"
                ));
            }

            let mut sym_lut = [0u8; PROB_SCALE as usize];
            let mut freq_cum = [0u32; 256];
            let mut acc = 0usize;
            for s in 0..256 {
                let f = norm[s] as usize;
                if f > 0 {
                    freq_cum[s] = (f as u32) | ((acc as u32) << 16);
                    sym_lut[acc..acc + f].fill(s as u8);
                    acc += f;
                }
            }

            if pos >= body.len() {
                return Err("transpose_rans n_segs truncated".to_string());
            }
            let n_segs = body[pos] as usize;
            pos += 1;
            if n_segs == 0 || pos + n_segs * 4 > body.len() {
                return Err("transpose_rans segment table truncated".to_string());
            }

            let mut seg_lens = Vec::with_capacity(n_segs);
            for _ in 0..n_segs {
                let sl = u32::from_le_bytes(body[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                seg_lens.push(sl);
            }

            let mut seg_slices = Vec::with_capacity(n_segs);
            for sl in seg_lens {
                if pos + sl > body.len() {
                    return Err("transpose_rans segment payload truncated".to_string());
                }
                seg_slices.push(&body[pos..pos + sl]);
                pos += sl;
            }

            let mut out = Vec::with_capacity(plane_len);
            // SAFETY: u8 has no drop glue; every byte of `out` is overwritten by
            // `rans_decode_segment` before returning `Ok`, and discarded on `Err`.
            #[allow(clippy::uninit_vec)]
            unsafe {
                out.set_len(plane_len);
            }
            let seg_size = plane_len.div_ceil(n_segs);
            let nt = resolve_threads(threads, n_segs);

            if n_segs == 1 || nt <= 1 {
                for (idx, seg_src) in seg_slices.iter().enumerate() {
                    let start = idx * seg_size;
                    let end = (start + seg_size).min(plane_len);
                    if start < end {
                        rans_decode_segment(seg_src, &mut out[start..end], &sym_lut, &freq_cum)?;
                    }
                }
            } else {
                let mut out_chunks: Vec<&mut [u8]> = out.chunks_mut(seg_size).collect();
                let jobs: Vec<Mutex<Option<(&[u8], &mut [u8])>>> = seg_slices
                    .iter()
                    .zip(out_chunks.iter_mut())
                    .map(|(&s, d)| Mutex::new(Some((s, &mut **d))))
                    .collect();
                let next = AtomicUsize::new(0);
                let first_err: Mutex<Option<String>> = Mutex::new(None);

                std::thread::scope(|scope| {
                    for _ in 0..nt {
                        let next_ref = &next;
                        let jobs_ref = &jobs;
                        let err_ref = &first_err;
                        let lut_ref = &sym_lut;
                        let fc_ref = &freq_cum;
                        scope.spawn(move || loop {
                            let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                            if idx >= jobs_ref.len() {
                                break;
                            }
                            if err_ref.lock().unwrap().is_some() {
                                break;
                            }
                            let (seg_src, dst) = jobs_ref[idx].lock().unwrap().take().unwrap();
                            if !dst.is_empty() {
                                if let Err(e) = rans_decode_segment(seg_src, dst, lut_ref, fc_ref) {
                                    let mut g = err_ref.lock().unwrap();
                                    if g.is_none() {
                                        *g = Some(e);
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

            Ok(Cow::Owned(out))
        }
        other => Err(format!("unknown transpose_rans plane mode: {other}")),
    }
}

/* ============================== Public Chunk Encode / Decode ============================== */

#[inline]
fn plane_len_for(total: usize, stride: usize, lane: usize) -> usize {
    (total + stride - 1 - lane) / stride
}

/// Encodes `chunk` with byte-plane transpose (`stride` in {1, 2, 4}) + 4-way rANS.
/// Returns payload WITHOUT the leading `CHUNK_KIND_TRANSPOSE_RANS` byte.
pub(crate) fn encode_transpose_rans(chunk: &[u8], stride: usize, threads: usize) -> Vec<u8> {
    debug_assert!(stride == 1 || stride == 2 || stride == 4);
    let n = chunk.len();

    if stride == 1 {
        let p0 = encode_plane(chunk, threads);
        let mut out = Vec::with_capacity(1 + p0.len());
        out.push(1u8);
        out.extend_from_slice(&p0);
        return out;
    }

    let mut planes: Vec<Vec<u8>> = (0..stride)
        .map(|l| {
            let plen = plane_len_for(n, stride, l);
            let mut v = Vec::with_capacity(plen);
            // SAFETY: every byte in `0..plen` is written by the transpose loop below.
            #[allow(clippy::uninit_vec)]
            unsafe {
                v.set_len(plen);
            }
            v
        })
        .collect();

    if stride == 2 {
        let (p0_slice, p1_slice) = planes.split_at_mut(1);
        let p0 = &mut p0_slice[0];
        let p1 = &mut p1_slice[0];
        let pairs = n / 2;
        let mut i = 0usize;
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::*;
            let mask_lo = _mm_set1_epi16(0x00FF);
            while i + 16 <= pairs {
                let sp = chunk.as_ptr().add(i * 2);
                let a = _mm_loadu_si128(sp as *const __m128i);
                let b = _mm_loadu_si128(sp.add(16) as *const __m128i);
                let even = _mm_packus_epi16(_mm_and_si128(a, mask_lo), _mm_and_si128(b, mask_lo));
                let odd = _mm_packus_epi16(_mm_srli_epi16::<8>(a), _mm_srli_epi16::<8>(b));
                _mm_storeu_si128(p0.as_mut_ptr().add(i) as *mut __m128i, even);
                _mm_storeu_si128(p1.as_mut_ptr().add(i) as *mut __m128i, odd);
                i += 16;
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            while i + 16 <= pairs {
                let v = vld2q_u8(chunk.as_ptr().add(i * 2));
                vst1q_u8(p0.as_mut_ptr().add(i), v.0);
                vst1q_u8(p1.as_mut_ptr().add(i), v.1);
                i += 16;
            }
        }
        while i < pairs {
            p0[i] = chunk[i * 2];
            p1[i] = chunk[i * 2 + 1];
            i += 1;
        }
        if (n & 1) != 0 {
            p0[pairs] = chunk[n - 1];
        }
    } else {
        let (s0, rest) = planes.split_at_mut(1);
        let (s1, rest) = rest.split_at_mut(1);
        let (s2, s3) = rest.split_at_mut(1);
        let (p0, p1, p2, p3) = (&mut s0[0], &mut s1[0], &mut s2[0], &mut s3[0]);
        let quads = n / 4;
        let mut i = 0usize;
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::*;
            let mask_lo = _mm_set1_epi16(0x00FF);
            while i + 16 <= quads {
                let sp = chunk.as_ptr().add(i * 4);
                let r0 = _mm_loadu_si128(sp as *const __m128i);
                let r1 = _mm_loadu_si128(sp.add(16) as *const __m128i);
                let r2 = _mm_loadu_si128(sp.add(32) as *const __m128i);
                let r3 = _mm_loadu_si128(sp.add(48) as *const __m128i);
                // Split even (0,2) and odd (1,3) bytes within 16-bit lanes
                let e01 = _mm_packus_epi16(_mm_and_si128(r0, mask_lo), _mm_and_si128(r1, mask_lo));
                let e23 = _mm_packus_epi16(_mm_and_si128(r2, mask_lo), _mm_and_si128(r3, mask_lo));
                let o01 = _mm_packus_epi16(_mm_srli_epi16::<8>(r0), _mm_srli_epi16::<8>(r1));
                let o23 = _mm_packus_epi16(_mm_srli_epi16::<8>(r2), _mm_srli_epi16::<8>(r3));
                let b0 = _mm_packus_epi16(_mm_and_si128(e01, mask_lo), _mm_and_si128(e23, mask_lo));
                let b2 = _mm_packus_epi16(_mm_srli_epi16::<8>(e01), _mm_srli_epi16::<8>(e23));
                let b1 = _mm_packus_epi16(_mm_and_si128(o01, mask_lo), _mm_and_si128(o23, mask_lo));
                let b3 = _mm_packus_epi16(_mm_srli_epi16::<8>(o01), _mm_srli_epi16::<8>(o23));
                _mm_storeu_si128(p0.as_mut_ptr().add(i) as *mut __m128i, b0);
                _mm_storeu_si128(p1.as_mut_ptr().add(i) as *mut __m128i, b1);
                _mm_storeu_si128(p2.as_mut_ptr().add(i) as *mut __m128i, b2);
                _mm_storeu_si128(p3.as_mut_ptr().add(i) as *mut __m128i, b3);
                i += 16;
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            while i + 16 <= quads {
                let v = vld4q_u8(chunk.as_ptr().add(i * 4));
                vst1q_u8(p0.as_mut_ptr().add(i), v.0);
                vst1q_u8(p1.as_mut_ptr().add(i), v.1);
                vst1q_u8(p2.as_mut_ptr().add(i), v.2);
                vst1q_u8(p3.as_mut_ptr().add(i), v.3);
                i += 16;
            }
        }
        while i < quads {
            p0[i] = chunk[i * 4];
            p1[i] = chunk[i * 4 + 1];
            p2[i] = chunk[i * 4 + 2];
            p3[i] = chunk[i * 4 + 3];
            i += 1;
        }
        for rem in 0..(n & 3) {
            match rem {
                0 => p0[quads] = chunk[quads * 4],
                1 => p1[quads] = chunk[quads * 4 + 1],
                2 => p2[quads] = chunk[quads * 4 + 2],
                _ => unreachable!(),
            }
        }
    }

    let encoded_planes: Vec<Vec<u8>> = planes
        .iter()
        .map(|p| encode_plane(p, threads))
        .collect();

    let total_len: usize = 1 + encoded_planes.iter().map(|p| p.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total_len);
    out.push(stride as u8);
    for ep in &encoded_planes {
        out.extend_from_slice(ep);
    }
    out
}

/// Decodes a `CHUNK_KIND_TRANSPOSE_RANS` payload (without the leading chunk-kind byte).
pub(crate) fn decode_transpose_rans(
    payload: &[u8],
    orig_len: usize,
    threads: usize,
) -> Result<Vec<u8>, String> {
    if payload.is_empty() {
        return Err("transpose_rans payload empty".to_string());
    }
    let stride = payload[0] as usize;
    if stride != 1 && stride != 2 && stride != 4 {
        return Err(format!("invalid transpose_rans stride: {stride}"));
    }

    let mut cursor = 1usize;
    if stride == 1 {
        let out = decode_plane(payload, &mut cursor, orig_len, threads)?;
        if cursor != payload.len() {
            return Err("transpose_rans trailing bytes".to_string());
        }
        return Ok(out);
    }

    let mut planes = Vec::with_capacity(stride);
    for l in 0..stride {
        let plen = plane_len_for(orig_len, stride, l);
        planes.push(decode_plane_cow(payload, &mut cursor, plen, threads)?);
    }
    if cursor != payload.len() {
        return Err("transpose_rans trailing bytes".to_string());
    }

    let mut out: Vec<u8> = Vec::with_capacity(orig_len);
    // SAFETY: every byte in `0..orig_len` is written by the un-transpose loop below.
    #[allow(clippy::uninit_vec)]
    unsafe {
        out.set_len(orig_len);
    }
    if stride == 2 {
        let p0 = &planes[0];
        let p1 = &planes[1];
        let pairs = orig_len / 2;
        let mut i = 0usize;
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::*;
            while i + 16 <= pairs {
                let v0 = _mm_loadu_si128(p0.as_ptr().add(i) as *const __m128i);
                let v1 = _mm_loadu_si128(p1.as_ptr().add(i) as *const __m128i);
                let lo = _mm_unpacklo_epi8(v0, v1);
                let hi = _mm_unpackhi_epi8(v0, v1);
                let dp = out.as_mut_ptr().add(i * 2);
                _mm_storeu_si128(dp as *mut __m128i, lo);
                _mm_storeu_si128(dp.add(16) as *mut __m128i, hi);
                i += 16;
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            while i + 16 <= pairs {
                let v = uint8x16x2_t(
                    vld1q_u8(p0.as_ptr().add(i)),
                    vld1q_u8(p1.as_ptr().add(i)),
                );
                vst2q_u8(out.as_mut_ptr().add(i * 2), v);
                i += 16;
            }
        }
        while i < pairs {
            out[i * 2] = p0[i];
            out[i * 2 + 1] = p1[i];
            i += 1;
        }
        if (orig_len & 1) != 0 {
            out[orig_len - 1] = p0[pairs];
        }
    } else {
        let p0 = &planes[0];
        let p1 = &planes[1];
        let p2 = &planes[2];
        let p3 = &planes[3];
        let quads = orig_len / 4;
        let mut i = 0usize;
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::*;
            while i + 16 <= quads {
                let v0 = _mm_loadu_si128(p0.as_ptr().add(i) as *const __m128i);
                let v1 = _mm_loadu_si128(p1.as_ptr().add(i) as *const __m128i);
                let v2 = _mm_loadu_si128(p2.as_ptr().add(i) as *const __m128i);
                let v3 = _mm_loadu_si128(p3.as_ptr().add(i) as *const __m128i);
                let t0 = _mm_unpacklo_epi8(v0, v1);
                let t1 = _mm_unpackhi_epi8(v0, v1);
                let t2 = _mm_unpacklo_epi8(v2, v3);
                let t3 = _mm_unpackhi_epi8(v2, v3);
                let o0 = _mm_unpacklo_epi16(t0, t2);
                let o1 = _mm_unpackhi_epi16(t0, t2);
                let o2 = _mm_unpacklo_epi16(t1, t3);
                let o3 = _mm_unpackhi_epi16(t1, t3);
                let dp = out.as_mut_ptr().add(i * 4);
                _mm_storeu_si128(dp as *mut __m128i, o0);
                _mm_storeu_si128(dp.add(16) as *mut __m128i, o1);
                _mm_storeu_si128(dp.add(32) as *mut __m128i, o2);
                _mm_storeu_si128(dp.add(48) as *mut __m128i, o3);
                i += 16;
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            while i + 16 <= quads {
                let v = uint8x16x4_t(
                    vld1q_u8(p0.as_ptr().add(i)),
                    vld1q_u8(p1.as_ptr().add(i)),
                    vld1q_u8(p2.as_ptr().add(i)),
                    vld1q_u8(p3.as_ptr().add(i)),
                );
                vst4q_u8(out.as_mut_ptr().add(i * 4), v);
                i += 16;
            }
        }
        while i < quads {
            out[i * 4] = p0[i];
            out[i * 4 + 1] = p1[i];
            out[i * 4 + 2] = p2[i];
            out[i * 4 + 3] = p3[i];
            i += 1;
        }
        for rem in 0..(orig_len & 3) {
            out[quads * 4 + rem] = planes[rem][quads];
        }
    }
    Ok(out)
}
