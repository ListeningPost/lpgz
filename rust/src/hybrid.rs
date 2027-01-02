//! Hybrid 5 MiB sliding-window copy/match cache layered over the unchanged LPGZ neural model.
//!
//! Architecture:
//! - Input is partitioned into independent 5 MiB (`5 * 1024 * 1024` bytes) chunks so files
//!   <= 5 MiB share a single full-file 5 MiB match cache while larger files run LZ77 + neural
//!   encoding/decoding in parallel across CPU cores.
//! - Each chunk is parsed with a level-adaptive LZ77 match finder (5 MiB cache + 3-slot MRU
//!   repeat-offset cache `rep[0..3]`):
//!   - Fast (levels 1..=3): Dual 4-byte + 8-byte hash tables + `rep[0]` check + miss-run skip.
//!   - Balanced (levels 4..=9): 5 MiB hash chain (depth 12) + lazy matching.
//!   - MaxRatio (levels 10..=19): Deeper 5 MiB hash chain (depth 48) + lazy2 matching.
//! - Sequences are separated into 4 neural-friendly streams (`literals`, `tokens`, `off_codes`,
//!   `ext_len`) compressed by the unchanged neural model (`engine::compress_blocks_parallel`),
//!   plus 1 raw bit-packed stream (`off_extra_bits`) that bypasses the neural model completely.
//! - Chunks with sparse matches automatically fall back to pure neural (preserving neural wins
//!   on e.g. raw images) or raw store (for incompressible/random data).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::engine::{
    block_size_from_code, block_size_to_code, compress_blocks_parallel, crc32,
    decompress_block_with_ctx, resolve_threads, CompressOptions, NeuralTier, WorkerContext,
    LPZF_HEADER_LEN, LPZF_MAGIC,
};
use crate::model::Model;

/// Exact 5 MiB (5,242,880 bytes) copy/match cache window per chunk.
pub const HYBRID_WINDOW_SIZE: usize = 5 * 1024 * 1024;
/// LPZF frame version for hybrid 5 MiB cache frames.
pub const LPZF_VERSION_HYBRID: u8 = 2;

const MIN_MATCH: usize = 4;
const HASH_BITS_FAST: usize = 18; // up to 256K entries (1 MiB)
const HASH_BITS_DEEP: usize = 19; // up to 512K entries (2 MiB, scaled to input size)
const EMPTY_POS: u32 = u32::MAX;

const CHUNK_KIND_RAW: u8 = 0;
const CHUNK_KIND_NEURAL: u8 = 1;
const CHUNK_KIND_HYBRID: u8 = 2;
const CHUNK_KIND_TRANSPOSE_RANS: u8 = 3;

const SUBSTREAM_RAW: u8 = 0;
const SUBSTREAM_NEURAL: u8 = 1;
const SUBSTREAM_RANS4: u8 = 2;

/* ============================== Fast Unaligned Helpers ============================== */

#[inline(always)]
fn read_u32_le(buf: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap())
}

#[inline(always)]
fn read_u64_le(buf: &[u8], pos: usize) -> u64 {
    u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap())
}

#[inline(always)]
fn hash4(v: u32, bits: usize) -> usize {
    (v.wrapping_mul(0x9E37_79B1) >> (32 - bits)) as usize
}

#[inline(always)]
fn hash8(v: u64, bits: usize) -> usize {
    (v.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - bits)) as usize
}

/// Counts matching bytes between `src[a..]` and `src[b..]` (with `b > a`) using
/// fast 64-bit XOR for short matches and 16-byte SIMD (AArch64 NEON / x86_64 SSE2) for long matches.
#[inline(always)]
fn match_len_fast(src: &[u8], a: usize, b: usize) -> usize {
    let max_len = src.len() - a.max(b);
    let mut len = 0usize;

    // Fast path for short matches / immediate mismatches (< 8 bytes).
    if len + 8 <= max_len {
        let diff = read_u64_le(src, a) ^ read_u64_le(src, b);
        if diff != 0 {
            return diff.trailing_zeros() as usize >> 3;
        }
        len = 8;
    }

    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let ptr = src.as_ptr();
        // SAFETY: NEON is mandatory on all AArch64 targets; `max_len = src.len() - a.max(b)`
        // guarantees both `a + len + 16 <= src.len()` and `b + len + 16 <= src.len()`.
        unsafe {
            while len + 16 <= max_len {
                let va = vld1q_u8(ptr.add(a + len));
                let vb = vld1q_u8(ptr.add(b + len));
                if vminvq_u8(vceqq_u8(va, vb)) != 0xFF {
                    break;
                }
                len += 16;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        let ptr = src.as_ptr();
        // SAFETY: SSE2 is mandatory on all x86_64 targets; `max_len = src.len() - a.max(b)`
        // guarantees both `a + len + 16 <= src.len()` and `b + len + 16 <= src.len()`.
        unsafe {
            while len + 16 <= max_len {
                let va = _mm_loadu_si128(ptr.add(a + len) as *const __m128i);
                let vb = _mm_loadu_si128(ptr.add(b + len) as *const __m128i);
                let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) as u32;
                if mask != 0xFFFF {
                    return len + ((!mask) & 0xFFFF).trailing_zeros() as usize;
                }
                len += 16;
            }
        }
    }

    while len + 8 <= max_len {
        let diff = read_u64_le(src, a + len) ^ read_u64_le(src, b + len);
        if diff != 0 {
            return len + (diff.trailing_zeros() as usize >> 3);
        }
        len += 8;
    }
    while len < max_len && src[a + len] == src[b + len] {
        len += 1;
    }
    len
}

/* ============================== Bit Packer & Varint ============================== */

struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            acc: 0,
            bits: 0,
        }
    }

    #[inline(always)]
    fn write_bits(&mut self, val: u32, nbits: u32) {
        if nbits == 0 {
            return;
        }
        self.acc |= (val as u64) << self.bits;
        self.bits += nbits;
        while self.bits >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push(self.acc as u8);
        }
        self.out
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    acc: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            acc: 0,
            bits: 0,
        }
    }

    #[inline(always)]
    fn read_bits(&mut self, nbits: u32) -> Result<u32, String> {
        if nbits == 0 {
            return Ok(0);
        }
        while self.bits < nbits {
            if self.byte_pos >= self.data.len() {
                return Err("hybrid offset extra-bits stream truncated".to_string());
            }
            self.acc |= (self.data[self.byte_pos] as u64) << self.bits;
            self.byte_pos += 1;
            self.bits += 8;
        }
        let mask = (1u64 << nbits) - 1;
        let val = (self.acc & mask) as u32;
        self.acc >>= nbits;
        self.bits -= nbits;
        Ok(val)
    }
}

#[inline(always)]
fn write_varint(out: &mut Vec<u8>, mut v: usize) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline(always)]
fn read_varint(buf: &[u8], pos: &mut usize) -> Result<usize, String> {
    let mut val = 0usize;
    let mut shift = 0u32;
    loop {
        if *pos >= buf.len() {
            return Err("hybrid varint stream truncated".to_string());
        }
        let b = buf[*pos];
        *pos += 1;
        val |= ((b & 0x7F) as usize)
            .checked_shl(shift)
            .ok_or_else(|| "hybrid varint overflow".to_string())?;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
        if shift >= 35 {
            return Err("hybrid varint too long".to_string());
        }
    }
}

/* ============================== Parsed Hybrid Streams ============================== */

struct ParsedStreams {
    n_seq: usize,
    literals: Vec<u8>,
    tokens: Vec<u8>,
    off_codes: Vec<u8>,
    ext_len: Vec<u8>,
    extra_bits: Vec<u8>,
}

struct SeqBuilder {
    n_seq: usize,
    literals: Vec<u8>,
    tokens: Vec<u8>,
    off_codes: Vec<u8>,
    ext_len: Vec<u8>,
    bits: BitWriter,
    rep: [usize; 3],
}

impl SeqBuilder {
    fn new(src_len: usize) -> Self {
        Self {
            n_seq: 0,
            literals: Vec::with_capacity(src_len / 2),
            tokens: Vec::with_capacity(src_len / 12),
            off_codes: Vec::with_capacity(src_len / 16),
            ext_len: Vec::with_capacity(src_len / 32),
            bits: BitWriter::with_capacity(src_len / 16),
            rep: [1, 4, 8],
        }
    }

    #[inline(always)]
    fn emit(&mut self, lits: &[u8], match_len: usize, offset: usize) {
        self.literals.extend_from_slice(lits);
        let ll = lits.len();
        let ml_adj = match_len - MIN_MATCH;

        let ll_code = if ll < 7 {
            ll as u8
        } else {
            write_varint(&mut self.ext_len, ll - 7);
            7u8
        };
        let ml_code = if ml_adj < 7 {
            ml_adj as u8
        } else {
            write_varint(&mut self.ext_len, ml_adj - 7);
            7u8
        };

        let off_mode: u8 = if offset == self.rep[0] {
            0
        } else if offset == self.rep[1] {
            self.rep.swap(0, 1);
            1
        } else if offset == self.rep[2] {
            self.rep = [self.rep[2], self.rep[0], self.rep[1]];
            2
        } else {
            self.rep = [offset, self.rep[0], self.rep[1]];
            let code = (31 - (offset as u32).leading_zeros()) as u8;
            self.off_codes.push(code);
            let extra = (offset as u32) - (1u32 << code);
            self.bits.write_bits(extra, code as u32);
            3
        };

        self.tokens.push((ll_code << 5) | (ml_code << 2) | off_mode);
        self.n_seq += 1;
    }

    fn finish(mut self, trailing_lits: &[u8]) -> ParsedStreams {
        self.literals.extend_from_slice(trailing_lits);
        ParsedStreams {
            n_seq: self.n_seq,
            literals: self.literals,
            tokens: self.tokens,
            off_codes: self.off_codes,
            ext_len: self.ext_len,
            extra_bits: self.bits.finish(),
        }
    }
}

/* ============================== Match Finders (5 MiB Cache) ============================== */

#[inline(always)]
fn adaptive_hash_bits(len: usize, max_bits: usize) -> usize {
    let needed = len.next_power_of_two().trailing_zeros() as usize;
    needed.clamp(11, max_bits)
}

/// Fast tier (levels 1..=3): Dual 4-byte + 8-byte hash tables + `rep[0]` check + miss-run skip.
fn parse_lz_fast(src: &[u8]) -> ParsedStreams {
    let len = src.len();
    let mut sb = SeqBuilder::new(len);
    if len < 16 {
        return sb.finish(src);
    }

    let hbits = adaptive_hash_bits(len, HASH_BITS_FAST);
    let hsize = 1usize << hbits;
    let mut ht4 = vec![EMPTY_POS; hsize];
    let mut ht8 = vec![EMPTY_POS; hsize];

    let limit = len - 8;
    let mut anchor = 0usize;
    let mut pos = 1usize;

    ht4[hash4(read_u32_le(src, 0), hbits)] = 0;
    ht8[hash8(read_u64_le(src, 0), hbits)] = 0;

    while pos <= limit {
        let v4 = read_u32_le(src, pos);
        let v8 = read_u64_le(src, pos);
        let h4 = hash4(v4, hbits);
        let h8 = hash8(v8, hbits);

        let c4 = ht4[h4];
        let c8 = ht8[h8];
        ht4[h4] = pos as u32;
        ht8[h8] = pos as u32;

        let mut best_len = 0usize;
        let mut best_off = 0usize;
        let mut best_pos = pos;

        // 1. Check rep[0] (zero offset bits!)
        let r0 = sb.rep[0];
        if pos >= r0 && read_u32_le(src, pos - r0) == v4 {
            best_len = MIN_MATCH + match_len_fast(src, pos - r0 + MIN_MATCH, pos + MIN_MATCH);
            best_off = r0;
        }

        // 2. Check 8-byte hash (finds long matches across full 5 MiB cache)
        if c8 != EMPTY_POS {
            let cand = c8 as usize;
            if cand < pos && (pos - cand) <= HYBRID_WINDOW_SIZE && read_u64_le(src, cand) == v8 {
                let mut p = pos;
                let mut c = cand;
                while p > anchor && c > 0 && src[p - 1] == src[c - 1] {
                    p -= 1;
                    c -= 1;
                }
                let ml = (pos - p) + 8 + match_len_fast(src, cand + 8, pos + 8);
                // Prefer 8-byte match over rep0 only if meaningfully longer
                if best_len == 0 || ml >= best_len + 3 {
                    best_len = ml;
                    best_off = pos - cand;
                    best_pos = p;
                }
            }
        }

        // 3. Check 4-byte hash if we didn't already get a long match
        if best_len < 8 && c4 != EMPTY_POS {
            let cand = c4 as usize;
            let off = pos.saturating_sub(cand);
            if cand < pos && off <= HYBRID_WINDOW_SIZE && read_u32_le(src, cand) == v4 {
                let mut p = pos;
                let mut c = cand;
                while p > anchor && c > 0 && src[p - 1] == src[c - 1] {
                    p -= 1;
                    c -= 1;
                }
                let ml = (pos - p) + MIN_MATCH + match_len_fast(src, cand + MIN_MATCH, pos + MIN_MATCH);
                // Avoid emitting 4-byte matches with huge >64KB offsets (net negative)
                let worth_it = ml >= 5 || off < 65536 || off == sb.rep[1] || off == sb.rep[2];
                if worth_it && ml > best_len + 1 {
                    best_len = ml;
                    best_off = off;
                    best_pos = p;
                }
            }
        }

        if best_len >= MIN_MATCH {
            sb.emit(&src[anchor..best_pos], best_len, best_off);
            let next_pos = best_pos + best_len;
            anchor = next_pos;

            // Keep cache warm at match tail
            if next_pos <= limit && next_pos >= 2 {
                let p_prev = next_pos - 2;
                ht4[hash4(read_u32_le(src, p_prev), hbits)] = p_prev as u32;
                if p_prev + 8 <= len {
                    ht8[hash8(read_u64_le(src, p_prev), hbits)] = p_prev as u32;
                }
            }
            pos = next_pos;
        } else {
            // Accelerate through incompressible stretches
            let step = 1 + ((pos - anchor) >> 6);
            pos += step;
        }
    }

    sb.finish(&src[anchor..])
}

#[inline(always)]
fn offset_bit_cost(off: usize, rep: &[usize; 3]) -> i32 {
    if off == rep[0] {
        0
    } else if off == rep[1] || off == rep[2] {
        2
    } else {
        (31 - (off as u32).leading_zeros()) as i32 + 5
    }
}

/// Searches the 5 MiB hash chain + `rep[0..3]` at `pos` and returns `(best_len, best_off, best_score)`.
#[inline(always)]
fn find_best_chain(
    src: &[u8],
    pos: usize,
    head: &[u32],
    prev: &[u32],
    rep: &[usize; 3],
    max_depth: usize,
    hash_bits: usize,
) -> (usize, usize, i32) {
    let v4 = read_u32_le(src, pos);
    let mut best_len = 0usize;
    let mut best_off = 0usize;
    let mut best_score = 0i32;

    // Check repeat offsets first
    for &r in rep {
        if pos >= r && read_u32_le(src, pos - r) == v4 {
            let ml = MIN_MATCH + match_len_fast(src, pos - r + MIN_MATCH, pos + MIN_MATCH);
            let score = (ml as i32) * 8 - offset_bit_cost(r, rep);
            if score > best_score {
                best_score = score;
                best_len = ml;
                best_off = r;
            }
        }
    }

    let h = hash4(v4, hash_bits);
    let mut cand = head[h];
    let mut depth = 0usize;
    let min_cand = pos.saturating_sub(HYBRID_WINDOW_SIZE);

    while cand != EMPTY_POS && depth < max_depth {
        let c = cand as usize;
        if c < min_cand {
            break;
        }
        // Quick byte check at current best_len to skip doomed candidates
        if (best_len < MIN_MATCH || (pos + best_len < src.len() && src[c + best_len] == src[pos + best_len]))
            && read_u32_le(src, c) == v4
        {
            let ml = MIN_MATCH + match_len_fast(src, c + MIN_MATCH, pos + MIN_MATCH);
            let off = pos - c;
            let score = (ml as i32) * 8 - offset_bit_cost(off, rep);
            if score > best_score && (ml >= 5 || off < 65536 || off == rep[1] || off == rep[2]) {
                best_score = score;
                best_len = ml;
                best_off = off;
                if best_len >= 128 {
                    break;
                }
            }
        }
        cand = prev[c];
        depth += 1;
    }

    (best_len, best_off, best_score)
}

/// Balanced (levels 4..=9) & MaxRatio (levels 10..=19): 5 MiB hash chain + lazy matching.
fn parse_lz_chain(src: &[u8], max_depth: usize, lazy2: bool) -> ParsedStreams {
    let len = src.len();
    let mut sb = SeqBuilder::new(len);
    if len < 16 {
        return sb.finish(src);
    }

    // Size hash table proportionally to input length so small files (< 256 KiB)
    // stay L1/L2-resident instead of zeroing a full 2 MiB table per file.
    let hash_bits = ((len.next_power_of_two().trailing_zeros() as usize) + 1)
        .clamp(10, HASH_BITS_DEEP);
    let mut head = vec![EMPTY_POS; 1usize << hash_bits];
    let mut prev = vec![EMPTY_POS; len];

    let limit = len - 8;
    let mut anchor = 0usize;
    let mut pos = 0usize;

    #[inline(always)]
    fn insert(src: &[u8], p: usize, head: &mut [u32], prev: &mut [u32], hash_bits: usize) {
        let h = hash4(read_u32_le(src, p), hash_bits);
        prev[p] = head[h];
        head[h] = p as u32;
    }

    while pos <= limit {
        let miss = pos - anchor;
        let depth = if miss > 1024 { 2 } else { max_depth };
        let (mut ml, mut off, mut score) =
            find_best_chain(src, pos, &head, &prev, &sb.rep, depth, hash_bits);
        if miss <= 1024 {
            insert(src, pos, &mut head, &mut prev, hash_bits);
        }

        if ml < MIN_MATCH {
            let step = if miss > 1024 {
                1 + ((miss - 1024) >> 7)
            } else {
                1
            };
            pos += step;
            continue;
        }

        let mut match_pos = pos;

        // Lazy evaluation: check pos + 1 (and optionally pos + 2)
        if ml < 64 && pos + 1 <= limit {
            let (ml1, off1, score1) =
                find_best_chain(src, pos + 1, &head, &prev, &sb.rep, max_depth / 2 + 1, hash_bits);
            if score1 > score + 6 {
                insert(src, pos + 1, &mut head, &mut prev, hash_bits);
                match_pos = pos + 1;
                ml = ml1;
                off = off1;
                score = score1;

                if lazy2 && ml < 64 && pos + 2 <= limit {
                    let (ml2, off2, score2) =
                        find_best_chain(src, pos + 2, &head, &prev, &sb.rep, max_depth / 2 + 1, hash_bits);
                    if score2 > score + 6 {
                        insert(src, pos + 2, &mut head, &mut prev, hash_bits);
                        match_pos = pos + 2;
                        ml = ml2;
                        off = off2;
                    }
                }
            }
        }

        sb.emit(&src[anchor..match_pos], ml, off);
        let next_pos = match_pos + ml;

        // Insert skipped positions into the 5 MiB chain (bounded so long RLE runs stay fast)
        let mut p = match_pos + 1;
        let insert_end = next_pos.min(limit + 1);
        let max_ins = if ml > 64 { 32 } else { ml };
        let mut inserted = 0usize;
        while p < insert_end && inserted < max_ins {
            insert(src, p, &mut head, &mut prev, hash_bits);
            p += 1;
            inserted += 1;
        }

        anchor = next_pos;
        pos = next_pos;
    }

    sb.finish(&src[anchor..])
}

/* ============================== Linux Magic-Byte Filetype Detection ============================== */

/// Coarse content class detected from Linux-standard magic bytes (encoder-only).
///
/// Because this only tunes encoder strategy while emitting standard `LPZF v2`
/// chunks (`RAW`, `NEURAL`, `HYBRID`), decompression remains completely unchanged
/// and trivial — and detection works identically on files, stdin pipes, and C ABI buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FileKind {
    /// Already compressed media/archives (PNG, JPEG, WebP, GIF, ZIP/DOCX/JAR,
    /// GZIP, ZSTD, XZ, BZ2, 7Z, LZ4, MP4/MOV, WebM/MKV, OGG, FLAC, WOFF2).
    AlreadyCompressed,
    /// PDF document (either Flate-image heavy or compressible text/vector).
    Pdf,
    /// Native executables / shared objects (Linux ELF, Mach-O, PE/MZ, WebAssembly).
    Executable,
    /// Plaintext, Markdown, source code, JSON, HTML, XML, CSV, shell scripts (UTF-8/ASCII).
    TextOrSource,
    /// Generic binary data.
    GenericBinary,
}

/// Detect common Linux base filetypes from magic bytes + a tiny ASCII/UTF-8 check.
pub(crate) fn detect_file_kind(src: &[u8]) -> FileKind {
    let n = src.len();
    if n >= 8 {
        match &src[..4] {
            // PNG
            [0x89, b'P', b'N', b'G'] => return FileKind::AlreadyCompressed,
            // GZIP, ZSTD, XZ, BZIP2, LZ4, ZIP/DOCX/XLSX/JAR/APK, 7Z, GIF, OGG, FLAC, WOFF2, WebM/MKV
            [0x1F, 0x8B, ..]
            | [0x28, 0xB5, 0x2F, 0xFD]
            | [0xFD, b'7', b'z', b'X']
            | [b'B', b'Z', b'h', ..]
            | [0x04, 0x22, 0x4D, 0x18]
            | [b'P', b'K', 0x03, 0x04]
            | [b'7', b'z', 0xBC, 0xAF]
            | [b'G', b'I', b'F', b'8']
            | [b'O', b'g', b'g', b'S']
            | [b'f', b'L', b'a', b'C']
            | [b'w', b'O', b'F', b'2']
            | [0x1A, 0x45, 0xDF, 0xA3] => return FileKind::AlreadyCompressed,
            // JPEG
            [0xFF, 0xD8, 0xFF, ..] => return FileKind::AlreadyCompressed,
            // RIFF....WEBP
            [b'R', b'I', b'F', b'F'] if n >= 12 && &src[8..12] == b"WEBP" => {
                return FileKind::AlreadyCompressed;
            }
            // PDF
            [b'%', b'P', b'D', b'F'] => return FileKind::Pdf,
            // Linux ELF, WebAssembly, Mach-O (32/64/universal)
            [0x7F, b'E', b'L', b'F']
            | [0x00, b'a', b's', b'm']
            | [0xFE, 0xED, 0xFA, 0xCE]
            | [0xFE, 0xED, 0xFA, 0xCF]
            | [0xCE, 0xFA, 0xED, 0xFE]
            | [0xCF, 0xFA, 0xED, 0xFE]
            | [0xCA, 0xFE, 0xBA, 0xBE] => return FileKind::Executable,
            _ => {}
        }
        // ISO BMFF (MP4 / MOV / HEIC / AVIF): `....ftyp`
        if &src[4..8] == b"ftyp" {
            return FileKind::AlreadyCompressed;
        }
        // PE / Windows executable (`MZ`)
        if src[0] == b'M' && src[1] == b'Z' && n >= 64 {
            return FileKind::Executable;
        }
    }

    // Fast plaintext/source heuristic on first 256 bytes (covers .txt, .md, .rs, .c, .ts, .json, .csv, .html, .sh)
    let probe_len = n.min(256);
    if probe_len > 0 {
        let mut printable = 0usize;
        for &b in &src[..probe_len] {
            if b == b'\n' || b == b'\r' || b == b'\t' || (0x20..=0x7E).contains(&b) || b >= 0xC2 {
                printable += 1;
            } else if b == 0 {
                return FileKind::GenericBinary;
            }
        }
        if printable * 100 >= probe_len * 92 {
            return FileKind::TextOrSource;
        }
    }

    FileKind::GenericBinary
}

/* ============================== Entropy Probe ============================== */

/// Fast strided Shannon entropy estimate (4 x 4 KiB slices = 16 KiB) with
/// Miller-Madow finite-sample bias correction.
/// Avoids header skew (e.g. `%PDF-1.x`, ZIP/PNG headers) and finite-sample
/// downward bias on already-compressed streams (Flate, JPEG, MP4, encrypted).
fn sample_entropy(src: &[u8]) -> f64 {
    if src.len() < 4096 {
        return 0.0;
    }
    let mut counts = [0u32; 256];
    let n: usize;
    if src.len() <= 16384 {
        for &b in src {
            counts[b as usize] += 1;
        }
        n = src.len();
    } else {
        // 4 interior 4 KiB slices (15%, 38%, 62%, 85%) to avoid header/trailer skew
        // (e.g. PNG IHDR/iCCP, PDF %PDF/xref, ZIP central directory).
        let slice_len = 4096usize;
        let max_start = src.len() - slice_len;
        const PCTS: [usize; 4] = [15, 38, 62, 85];
        for &pct in &PCTS {
            let start = (max_start * pct) / 100;
            for &b in &src[start..start + slice_len] {
                counts[b as usize] += 1;
            }
        }
        n = slice_len * 4;
    }

    let nf = n as f64;
    let inv = 1.0f64 / nf;
    let mut h = 0.0f64;
    let mut nonzero = 0u32;
    for &c in &counts {
        if c > 0 {
            nonzero += 1;
            let p = (c as f64) * inv;
            h -= p * p.log2();
        }
    }
    // Miller-Madow finite-sample bias correction: +(K_obs - 1) / (2 * N * ln 2)
    if nonzero > 1 {
        h += ((nonzero - 1) as f64) / (2.0 * nf * std::f64::consts::LN_2);
    }
    h
}

/* ============================== Neural Sub-Stream Codec ============================== */

fn encode_neural_blocks(
    model: &Model,
    data: &[u8],
    opts: &CompressOptions,
    out: &mut Vec<u8>,
) {
    let (blocks, block_size, _tier) = compress_blocks_parallel(model, data, opts, None);
    out.push(block_size_to_code(block_size));
    out.extend_from_slice(&(blocks.len() as u32).to_le_bytes());
    for b in &blocks {
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    }
    for b in &blocks {
        out.extend_from_slice(b);
    }
}

fn decode_neural_blocks(
    model: &Model,
    payload: &[u8],
    orig_len: usize,
    tier: NeuralTier,
    threads: usize,
) -> Result<Vec<u8>, String> {
    if orig_len == 0 {
        return Ok(Vec::new());
    }
    if payload.len() < 5 {
        return Err("neural sub-stream truncated".to_string());
    }
    let bs_code = payload[0];
    let block_size = block_size_from_code(bs_code)
        .ok_or_else(|| format!("invalid neural sub-stream block_size code: {bs_code}"))?;
    let n_blocks = u32::from_le_bytes(payload[1..5].try_into().unwrap()) as usize;
    let expected_blocks = orig_len.div_ceil(block_size);
    if n_blocks != expected_blocks {
        return Err(format!(
            "neural sub-stream block count mismatch: got {n_blocks}, expected {expected_blocks}"
        ));
    }
    let table_end = 5 + n_blocks * 4;
    if table_end > payload.len() {
        return Err("neural sub-stream block table truncated".to_string());
    }

    let mut specs = Vec::with_capacity(n_blocks);
    let mut cursor = table_end;
    for b in 0..n_blocks {
        let blen =
            u32::from_le_bytes(payload[5 + b * 4..9 + b * 4].try_into().unwrap()) as usize;
        if cursor + blen > payload.len() {
            return Err("neural sub-stream block payload truncated".to_string());
        }
        let bout = if b == n_blocks - 1 {
            orig_len - b * block_size
        } else {
            block_size
        };
        specs.push((cursor, blen, bout));
        cursor += blen;
    }

    let mut out = vec![0u8; orig_len];
    let nt = resolve_threads(threads, n_blocks);
    if nt <= 1 {
        let mut ctx = WorkerContext::new_for_tier(tier);
        for (b, &(off, blen, bout)) in specs.iter().enumerate() {
            decompress_block_with_ctx(
                model,
                &mut ctx,
                &payload[off..off + blen],
                bout,
                &mut out[b * block_size..b * block_size + bout],
                tier,
            )?;
        }
    } else {
        let mut chunks: Vec<&mut [u8]> = out.chunks_mut(block_size).collect();
        let jobs: Vec<Mutex<Option<(&[u8], usize, &mut [u8])>>> = specs
            .iter()
            .zip(chunks.iter_mut())
            .map(|(&(off, blen, bout), dst)| {
                Mutex::new(Some((&payload[off..off + blen], bout, &mut **dst)))
            })
            .collect();
        let next_job = AtomicUsize::new(0);
        let first_err: Mutex<Option<String>> = Mutex::new(None);

        std::thread::scope(|scope| {
            for _ in 0..nt {
                let next_ref = &next_job;
                let jobs_ref = &jobs;
                let err_ref = &first_err;
                scope.spawn(move || {
                    let mut local_ctx = WorkerContext::new_for_tier(tier);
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
                            decompress_block_with_ctx(model, &mut local_ctx, pay, bout, dst, tier)
                        {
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

    Ok(out)
}

fn encode_substream(
    model: &Model,
    data: &[u8],
    opts: &CompressOptions,
    out: &mut Vec<u8>,
) {
    if data.len() < 32 {
        out.push(SUBSTREAM_RAW);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        return;
    }
    if opts.level <= 3 {
        let comp = crate::transpose_rans::encode_plane(data, opts.threads);
        if comp.len() < data.len() {
            out.push(SUBSTREAM_RANS4);
            out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            out.extend_from_slice(&comp);
        } else {
            out.push(SUBSTREAM_RAW);
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(data);
        }
        return;
    }
    if data.len() < 64 {
        out.push(SUBSTREAM_RAW);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        return;
    }
    let mut comp = Vec::with_capacity(data.len());
    encode_neural_blocks(model, data, opts, &mut comp);
    if comp.len() < data.len() {
        out.push(SUBSTREAM_NEURAL);
        out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        out.extend_from_slice(&comp);
    } else {
        out.push(SUBSTREAM_RAW);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
}

/* ============================== Chunk Codec (5 MiB) ============================== */

fn compress_chunk(model: &Model, chunk: &[u8], opts: &CompressOptions) -> Vec<u8> {
    // Tiny chunks: skip LZ overhead, pick smaller of pure-neural vs raw
    if chunk.len() < 256 {
        let mut neural = Vec::with_capacity(chunk.len() + 16);
        neural.push(CHUNK_KIND_NEURAL);
        encode_neural_blocks(model, chunk, opts, &mut neural);
        if neural.len() < chunk.len() + 1 {
            return neural;
        }
        let mut raw = Vec::with_capacity(chunk.len() + 1);
        raw.push(CHUNK_KIND_RAW);
        raw.extend_from_slice(chunk);
        return raw;
    }

    // Encoder-only magic-byte filetype dispatch (decoder stays 100% unchanged).
    let kind = detect_file_kind(chunk);
    let ent = sample_entropy(chunk);

    // Fast path for float32/bf16 tensor weights & structured binary tables:
    // skip LZ77 + neural completely when byte-plane transpose reveals strong lane structure.
    let stride_probe = if kind == FileKind::GenericBinary && chunk.len() >= 4096 {
        let p = crate::transpose_rans::probe_stride(chunk);
        if let Some(stride) = p.detect_float_stride() {
            let body = crate::transpose_rans::encode_transpose_rans(chunk, stride, opts.threads);
            if body.len() + 1 < chunk.len() + 1 {
                let mut out = Vec::with_capacity(body.len() + 1);
                out.push(CHUNK_KIND_TRANSPOSE_RANS);
                out.extend_from_slice(&body);
                return out;
            }
        }
        Some(p)
    } else {
        None
    };

    let (raw_ent_thresh, fast_lz_thresh, chain_depth_cap) = match kind {
        // Already compressed (PNG, JPEG, ZIP, GZ, ZSTD, MP4, WebM, WOFF2, etc.):
        // fast-store high-entropy payloads immediately instead of burning CPU.
        FileKind::AlreadyCompressed => (7.70, 7.55, 4usize),
        // PDFs: fast-store Flate-image heavy PDFs, keep full hybrid for text/vector PDFs.
        FileKind::Pdf => (7.85, 7.75, 12usize),
        // Linux ELF / Mach-O / PE / WASM: cap deep chain to avoid stalling on .rodata blobs.
        FileKind::Executable => (7.92, 7.82, 8usize),
        // Plaintext / Markdown / Source / JSON / HTML / CSV: full hybrid + neural power.
        FileKind::TextOrSource => (7.96, 7.92, 48usize),
        // Generic binary: balanced entropy-guarded hybrid.
        FileKind::GenericBinary => (7.90, 7.80, 48usize),
    };

    if ent > raw_ent_thresh && opts.level <= 9 {
        // Quick low-overhead check for rare duplicated compressed blobs
        let fast = parse_lz_fast(chunk);
        let fast_matched = chunk.len().saturating_sub(fast.literals.len());
        if fast_matched * 100 < chunk.len() * 5 {
            let mut raw = Vec::with_capacity(chunk.len() + 1);
            raw.push(CHUNK_KIND_RAW);
            raw.extend_from_slice(chunk);
            return raw;
        }
    }

    // Run level-adaptive 5 MiB copy/match cache parser
    let parsed = if opts.level <= 3 || ent > fast_lz_thresh {
        parse_lz_fast(chunk)
    } else if opts.level <= 9 {
        parse_lz_chain(chunk, 12usize.min(chain_depth_cap), false)
    } else {
        parse_lz_chain(chunk, 48usize.min(chain_depth_cap), true)
    };

    let matched_bytes = chunk.len().saturating_sub(parsed.literals.len());

    // Fast path for sparse-match chunks (e.g. raw pixels, binary weights, or random data)
    if matched_bytes * 100 < chunk.len() * 12 {
        if matched_bytes * 100 < chunk.len() * 5 && ent > raw_ent_thresh {
            let mut raw = Vec::with_capacity(chunk.len() + 1);
            raw.push(CHUNK_KIND_RAW);
            raw.extend_from_slice(chunk);
            return raw;
        }
        if kind != FileKind::TextOrSource && chunk.len() >= 1024 {
            let probe = stride_probe.unwrap_or_else(|| crate::transpose_rans::probe_stride(chunk));
            let (best_stride, best_h) = probe.best_stride();
            if best_h < 7.88 {
                let body =
                    crate::transpose_rans::encode_transpose_rans(chunk, best_stride, opts.threads);
                if body.len() + 1 < chunk.len() + 1 {
                    let mut out = Vec::with_capacity(body.len() + 1);
                    out.push(CHUNK_KIND_TRANSPOSE_RANS);
                    out.extend_from_slice(&body);
                    return out;
                }
            }
            let mut raw = Vec::with_capacity(chunk.len() + 1);
            raw.push(CHUNK_KIND_RAW);
            raw.extend_from_slice(chunk);
            return raw;
        }
        let mut neural = Vec::with_capacity(chunk.len() + 16);
        neural.push(CHUNK_KIND_NEURAL);
        encode_neural_blocks(model, chunk, opts, &mut neural);
        if neural.len() < chunk.len() + 1 {
            return neural;
        }
        let mut raw = Vec::with_capacity(chunk.len() + 1);
        raw.push(CHUNK_KIND_RAW);
        raw.extend_from_slice(chunk);
        return raw;
    }

    // Encode the 4 neural-friendly streams (in parallel when multiple threads are available)
    let mut out = Vec::with_capacity(chunk.len() / 2 + 64);
    out.push(CHUNK_KIND_HYBRID);
    out.extend_from_slice(&(parsed.n_seq as u32).to_le_bytes());
    out.extend_from_slice(&(parsed.literals.len() as u32).to_le_bytes());
    out.extend_from_slice(&(parsed.ext_len.len() as u32).to_le_bytes());
    out.extend_from_slice(&(parsed.off_codes.len() as u32).to_le_bytes());
    out.extend_from_slice(&(parsed.extra_bits.len() as u32).to_le_bytes());

    let total_t = resolve_threads(opts.threads, 128);
    if total_t >= 2 && (parsed.tokens.len() >= 16384 || parsed.literals.len() >= 65536) {
        let mut lit_buf = Vec::new();
        let mut tok_buf = Vec::new();
        let mut off_buf = Vec::new();
        let mut ext_buf = Vec::new();
        let lit_opts = CompressOptions {
            threads: total_t.saturating_sub(2).max(1),
            ..*opts
        };
        let meta_opts = CompressOptions {
            threads: 1,
            ..*opts
        };
        std::thread::scope(|s| {
            s.spawn(|| encode_substream(model, &parsed.literals, &lit_opts, &mut lit_buf));
            s.spawn(|| encode_substream(model, &parsed.tokens, &meta_opts, &mut tok_buf));
            s.spawn(|| encode_substream(model, &parsed.off_codes, &meta_opts, &mut off_buf));
            encode_substream(model, &parsed.ext_len, &meta_opts, &mut ext_buf);
        });
        out.extend_from_slice(&lit_buf);
        out.extend_from_slice(&tok_buf);
        out.extend_from_slice(&off_buf);
        out.extend_from_slice(&ext_buf);
    } else {
        encode_substream(model, &parsed.literals, opts, &mut out);
        encode_substream(model, &parsed.tokens, opts, &mut out);
        encode_substream(model, &parsed.off_codes, opts, &mut out);
        encode_substream(model, &parsed.ext_len, opts, &mut out);
    }
    out.extend_from_slice(&parsed.extra_bits);

    if out.len() < chunk.len() + 1 {
        out
    } else {
        let mut raw = Vec::with_capacity(chunk.len() + 1);
        raw.push(CHUNK_KIND_RAW);
        raw.extend_from_slice(chunk);
        raw
    }
}

fn decompress_chunk(
    model: &Model,
    payload: &[u8],
    orig_len: usize,
    tier: NeuralTier,
    threads: usize,
) -> Result<Vec<u8>, String> {
    if payload.is_empty() {
        return Err("empty hybrid chunk payload".to_string());
    }
    match payload[0] {
        CHUNK_KIND_RAW => {
            if payload.len() != orig_len + 1 {
                return Err(format!(
                    "raw chunk length mismatch: got {}, expected {}",
                    payload.len() - 1,
                    orig_len
                ));
            }
            Ok(payload[1..].to_vec())
        }
        CHUNK_KIND_NEURAL => decode_neural_blocks(model, &payload[1..], orig_len, tier, threads),
        CHUNK_KIND_TRANSPOSE_RANS => {
            crate::transpose_rans::decode_transpose_rans(&payload[1..], orig_len, threads)
        }
        CHUNK_KIND_HYBRID => {
            if payload.len() < 21 {
                return Err("hybrid chunk header truncated".to_string());
            }
            let n_seq = u32::from_le_bytes(payload[1..5].try_into().unwrap()) as usize;
            let lit_len = u32::from_le_bytes(payload[5..9].try_into().unwrap()) as usize;
            let ext_len = u32::from_le_bytes(payload[9..13].try_into().unwrap()) as usize;
            let off_code_len = u32::from_le_bytes(payload[13..17].try_into().unwrap()) as usize;
            let extra_bits_len = u32::from_le_bytes(payload[17..21].try_into().unwrap()) as usize;

            let mut cursor = 21usize;
            // Parse sub-stream slices upfront so all 4 can decode concurrently
            let mut sub_slices = [(0u8, &payload[0..0]); 4];
            for slot in &mut sub_slices {
                if cursor + 5 > payload.len() {
                    return Err("hybrid sub-stream header truncated".to_string());
                }
                let mode = payload[cursor];
                let clen = u32::from_le_bytes(payload[cursor + 1..cursor + 5].try_into().unwrap())
                    as usize;
                cursor += 5;
                if cursor + clen > payload.len() {
                    return Err("hybrid sub-stream payload truncated".to_string());
                }
                *slot = (mode, &payload[cursor..cursor + clen]);
                cursor += clen;
            }

            if cursor + extra_bits_len != payload.len() {
                return Err("hybrid extra-bits length mismatch".to_string());
            }
            let extra_bits = &payload[cursor..cursor + extra_bits_len];

            let decode_one = |(mode, slice): (u8, &[u8]), o_len: usize, nt: usize| -> Result<Vec<u8>, String> {
                match mode {
                    SUBSTREAM_RAW => {
                        if slice.len() != o_len {
                            return Err(format!(
                                "hybrid raw sub-stream length mismatch: got {}, expected {o_len}",
                                slice.len()
                            ));
                        }
                        Ok(slice.to_vec())
                    }
                    SUBSTREAM_NEURAL => decode_neural_blocks(model, slice, o_len, tier, nt),
                    SUBSTREAM_RANS4 => {
                        let mut cur = 0usize;
                        let dec = crate::transpose_rans::decode_plane(slice, &mut cur, o_len, nt)?;
                        if cur != slice.len() {
                            return Err("hybrid rans4 sub-stream trailing bytes".to_string());
                        }
                        Ok(dec)
                    }
                    other => Err(format!("unknown hybrid sub-stream mode: {other}")),
                }
            };

            let (literals, tokens, off_codes, ext_stream) = if threads >= 2
                && (n_seq >= 16384 || lit_len >= 65536)
            {
                let lit_nt = (threads.saturating_sub(2)).max(1);
                let mut r_lit: Result<Vec<u8>, String> = Ok(Vec::new());
                let mut r_tok: Result<Vec<u8>, String> = Ok(Vec::new());
                let mut r_off: Result<Vec<u8>, String> = Ok(Vec::new());
                let mut r_ext: Result<Vec<u8>, String> = Ok(Vec::new());
                std::thread::scope(|s| {
                    let h1 = s.spawn(|| decode_one(sub_slices[0], lit_len, lit_nt));
                    let h2 = s.spawn(|| decode_one(sub_slices[1], n_seq, 1));
                    let h3 = s.spawn(|| decode_one(sub_slices[2], off_code_len, 1));
                    r_ext = decode_one(sub_slices[3], ext_len, 1);
                    r_lit = h1.join().unwrap();
                    r_tok = h2.join().unwrap();
                    r_off = h3.join().unwrap();
                });
                (r_lit?, r_tok?, r_off?, r_ext?)
            } else {
                (
                    decode_one(sub_slices[0], lit_len, threads)?,
                    decode_one(sub_slices[1], n_seq, threads)?,
                    decode_one(sub_slices[2], off_code_len, threads)?,
                    decode_one(sub_slices[3], ext_len, threads)?,
                )
            };

            reconstruct_chunk(
                orig_len,
                n_seq,
                &literals,
                &tokens,
                &off_codes,
                &ext_stream,
                extra_bits,
            )
        }
        other => Err(format!("unknown hybrid chunk kind: {other}")),
    }
}

fn reconstruct_chunk(
    orig_len: usize,
    n_seq: usize,
    literals: &[u8],
    tokens: &[u8],
    off_codes: &[u8],
    ext_stream: &[u8],
    extra_bits: &[u8],
) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(orig_len);
    let mut lit_pos = 0usize;
    let mut ext_pos = 0usize;
    let mut off_pos = 0usize;
    let mut br = BitReader::new(extra_bits);
    let mut rep = [1usize, 4, 8];

    for &tok in tokens.iter().take(n_seq) {
        let ll_code = (tok >> 5) as usize;
        let ml_code = ((tok >> 2) & 0x07) as usize;
        let off_mode = tok & 0x03;

        let ll = if ll_code < 7 {
            ll_code
        } else {
            7 + read_varint(ext_stream, &mut ext_pos)?
        };
        let ml = MIN_MATCH
            + if ml_code < 7 {
                ml_code
            } else {
                7 + read_varint(ext_stream, &mut ext_pos)?
            };

        if lit_pos + ll > literals.len() {
            return Err("hybrid literal stream overrun".to_string());
        }
        out.extend_from_slice(&literals[lit_pos..lit_pos + ll]);
        lit_pos += ll;

        let offset = match off_mode {
            0 => rep[0],
            1 => {
                rep.swap(0, 1);
                rep[0]
            }
            2 => {
                rep = [rep[2], rep[0], rep[1]];
                rep[0]
            }
            3 => {
                if off_pos >= off_codes.len() {
                    return Err("hybrid offset code stream overrun".to_string());
                }
                let code = off_codes[off_pos] as u32;
                off_pos += 1;
                if code > 22 {
                    return Err(format!("invalid hybrid offset code: {code}"));
                }
                let extra = br.read_bits(code)? as usize;
                let off = (1usize << code) + extra;
                rep = [off, rep[0], rep[1]];
                off
            }
            _ => unreachable!(),
        };

        if offset == 0 || offset > out.len() {
            return Err(format!(
                "invalid hybrid match offset {offset} at out_pos {}",
                out.len()
            ));
        }
        if out.len() + ml > orig_len {
            return Err("hybrid match extends past chunk size".to_string());
        }

        let match_start = out.len() - offset;
        if offset >= ml {
            out.extend_from_within(match_start..match_start + ml);
        } else if offset == 1 {
            let b = out[match_start];
            out.resize(out.len() + ml, b);
        } else {
            // Doubling copy for overlapping short-offset repeats
            let mut rem = ml;
            let mut cur_off = offset;
            while rem > 0 {
                let step = rem.min(cur_off);
                let start = out.len() - cur_off;
                out.extend_from_within(start..start + step);
                rem -= step;
                cur_off += step;
            }
        }
    }

    // Trailing literals after the last match
    if lit_pos < literals.len() {
        out.extend_from_slice(&literals[lit_pos..]);
    }
    if out.len() != orig_len {
        return Err(format!(
            "hybrid reconstructed length mismatch: got {}, expected {}",
            out.len(),
            orig_len
        ));
    }

    Ok(out)
}

/* ============================== Public LPZF v2 Frame API ============================== */

/// Compresses `src` into an LPZF v2 hybrid frame using the 5 MiB copy/match cache
/// + the unchanged neural model.
pub fn compress_hybrid_frame(
    model: &Model,
    src: &[u8],
    opts: &CompressOptions,
) -> Result<Vec<u8>, String> {
    let tier = NeuralTier::from_level(opts.level);
    let flags: u8 = 0x04 | ((tier as u8) & 0x03);

    if src.is_empty() {
        let mut out = Vec::with_capacity(LPZF_HEADER_LEN);
        out.extend_from_slice(LPZF_MAGIC);
        out.push(LPZF_VERSION_HYBRID);
        out.push(flags);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&crc32(&[]).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        return Ok(out);
    }

    let n_chunks = src.len().div_ceil(HYBRID_WINDOW_SIZE);
    let total_threads = resolve_threads(opts.threads, 128);
    let chunk_threads = total_threads.min(n_chunks);
    let inner_threads = (total_threads / chunk_threads).max(1);
    let inner_opts = CompressOptions {
        threads: inner_threads,
        ..*opts
    };

    let chunks: Vec<Vec<u8>> = if chunk_threads <= 1 {
        (0..n_chunks)
            .map(|c| {
                let start = c * HYBRID_WINDOW_SIZE;
                let end = (start + HYBRID_WINDOW_SIZE).min(src.len());
                compress_chunk(model, &src[start..end], &inner_opts)
            })
            .collect()
    } else {
        let next_chunk = AtomicUsize::new(0);
        let results: Vec<Mutex<Vec<u8>>> = (0..n_chunks).map(|_| Mutex::new(Vec::new())).collect();

        std::thread::scope(|scope| {
            for _ in 0..chunk_threads {
                let next_ref = &next_chunk;
                let results_ref = &results;
                scope.spawn(move || loop {
                    let c = next_ref.fetch_add(1, Ordering::Relaxed);
                    if c >= n_chunks {
                        break;
                    }
                    let start = c * HYBRID_WINDOW_SIZE;
                    let end = (start + HYBRID_WINDOW_SIZE).min(src.len());
                    let buf = compress_chunk(model, &src[start..end], &inner_opts);
                    *results_ref[c].lock().unwrap() = buf;
                });
            }
        });
        results
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect()
    };

    let payload_total: usize = chunks.iter().map(|c| c.len()).sum();
    let total_len = LPZF_HEADER_LEN + n_chunks * 8 + payload_total;

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(LPZF_MAGIC);
    out.push(LPZF_VERSION_HYBRID);
    out.push(flags);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(src.len() as u64).to_le_bytes());
    out.extend_from_slice(&crc32(src).to_le_bytes());
    out.extend_from_slice(&(n_chunks as u32).to_le_bytes());

    let mut rel_off = (LPZF_HEADER_LEN + n_chunks * 8) as u32;
    for c in &chunks {
        out.extend_from_slice(&rel_off.to_le_bytes());
        out.extend_from_slice(&(c.len() as u32).to_le_bytes());
        rel_off = rel_off.wrapping_add(c.len() as u32);
    }
    for c in &chunks {
        out.extend_from_slice(c);
    }
    Ok(out)
}

/// Decompresses an LPZF v2 hybrid frame.
pub fn decompress_hybrid_frame(model: &Model, src: &[u8]) -> Result<Vec<u8>, String> {
    if src.len() < LPZF_HEADER_LEN || &src[0..4] != LPZF_MAGIC {
        return Err("not an LPZF frame".to_string());
    }
    if src[4] != LPZF_VERSION_HYBRID {
        return Err(format!("expected LPZF v2 hybrid frame, got v{}", src[4]));
    }

    let flags = src[5];
    let tier = NeuralTier::from_u8(flags & 0x03)?;
    let orig_size = u64::from_le_bytes(src[8..16].try_into().unwrap()) as usize;
    let expected_crc = u32::from_le_bytes(src[16..20].try_into().unwrap());
    let n_chunks = u32::from_le_bytes(src[20..24].try_into().unwrap()) as usize;

    if orig_size == 0 {
        if n_chunks != 0 {
            return Err("empty LPZF v2 frame has non-zero chunk count".to_string());
        }
        if crc32(&[]) != expected_crc {
            return Err("LPZF v2 CRC32 mismatch".to_string());
        }
        return Ok(Vec::new());
    }

    let expected_chunks = orig_size.div_ceil(HYBRID_WINDOW_SIZE);
    if n_chunks != expected_chunks {
        return Err(format!(
            "LPZF v2 chunk count mismatch: got {n_chunks}, expected {expected_chunks}"
        ));
    }

    let table_end = LPZF_HEADER_LEN
        .checked_add(n_chunks.checked_mul(8).ok_or("chunk table overflow")?)
        .ok_or("chunk table overflow")?;
    if table_end > src.len() {
        return Err("LPZF v2 frame truncated in chunk table".to_string());
    }

    let mut specs = Vec::with_capacity(n_chunks);
    for c in 0..n_chunks {
        let toff = LPZF_HEADER_LEN + c * 8;
        let rel_off = u32::from_le_bytes(src[toff..toff + 4].try_into().unwrap()) as usize;
        let clen = u32::from_le_bytes(src[toff + 4..toff + 8].try_into().unwrap()) as usize;
        let cend = rel_off.checked_add(clen).ok_or("chunk offset overflow")?;
        if rel_off < table_end || cend > src.len() {
            return Err("LPZF v2 chunk payload out of bounds".to_string());
        }
        let cout = if c == n_chunks - 1 {
            orig_size - c * HYBRID_WINDOW_SIZE
        } else {
            HYBRID_WINDOW_SIZE
        };
        specs.push((rel_off, clen, cout));
    }

    let total_threads = resolve_threads(0, 128);
    let chunk_threads = total_threads.min(n_chunks);
    let inner_threads = (total_threads / chunk_threads).max(1);

    let out: Vec<u8> = if n_chunks == 1 {
        let (rel_off, clen, cout) = specs[0];
        decompress_chunk(model, &src[rel_off..rel_off + clen], cout, tier, inner_threads)?
    } else if chunk_threads <= 1 {
        let mut assembled = Vec::with_capacity(orig_size);
        for &(rel_off, clen, cout) in &specs {
            let chunk =
                decompress_chunk(model, &src[rel_off..rel_off + clen], cout, tier, inner_threads)?;
            assembled.extend_from_slice(&chunk);
        }
        assembled
    } else {
        let next_chunk = AtomicUsize::new(0);
        let decoded_chunks: Vec<Mutex<Option<Vec<u8>>>> =
            (0..n_chunks).map(|_| Mutex::new(None)).collect();
        let first_err: Mutex<Option<String>> = Mutex::new(None);

        std::thread::scope(|scope| {
            for _ in 0..chunk_threads {
                let next_ref = &next_chunk;
                let specs_ref = &specs;
                let dec_ref = &decoded_chunks;
                let err_ref = &first_err;
                scope.spawn(move || loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= specs_ref.len() {
                        break;
                    }
                    if err_ref.lock().unwrap().is_some() {
                        break;
                    }
                    let (rel_off, clen, cout) = specs_ref[idx];
                    match decompress_chunk(
                        model,
                        &src[rel_off..rel_off + clen],
                        cout,
                        tier,
                        inner_threads,
                    ) {
                        Ok(chunk) => {
                            *dec_ref[idx].lock().unwrap() = Some(chunk);
                        }
                        Err(e) => {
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
        let mut assembled = Vec::with_capacity(orig_size);
        for m in decoded_chunks {
            assembled.extend_from_slice(&m.into_inner().unwrap().unwrap());
        }
        assembled
    };

    let actual_crc = crc32(&out);
    if actual_crc != expected_crc {
        return Err(format!(
            "LPZF v2 CRC32 mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_roundtrip_overlapping_rle_and_long_distance() {
        let model = Model::default_embedded();
        // Mix of RLE, short-period overlap, and 2 MB-separated repeated chunks
        let mut data = Vec::new();
        let pattern = b"The quick brown fox jumps over the lazy dog 0123456789!\n";
        for _ in 0..200 {
            data.extend_from_slice(pattern);
        }
        data.extend(std::iter::repeat_n(b'Z', 5000)); // RLE offset=1
        for i in 0..4000u32 {
            data.extend_from_slice(&[b'A', b'B', b'C']); // offset=3 overlap
            if i % 500 == 0 {
                data.extend_from_slice(&i.to_le_bytes());
            }
        }
        // Append 1.5 MB of pseudo-random filler then repeat the original pattern
        let mut x = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..(1_500_000 / 8) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            data.extend_from_slice(&x.to_le_bytes());
        }
        for _ in 0..200 {
            data.extend_from_slice(pattern);
        }

        for level in [3, 6, 12] {
            let opts = CompressOptions {
                level,
                ..CompressOptions::default()
            };
            let comp = compress_hybrid_frame(model, &data, &opts).unwrap();
            let dec = decompress_hybrid_frame(model, &comp).unwrap();
            assert_eq!(dec, data, "mismatch at level {level}");
        }
    }

    #[test]
    fn hybrid_roundtrip_multi_chunk_over_5mb() {
        let model = Model::default_embedded();
        // 6.2 MiB > HYBRID_WINDOW_SIZE (5 MiB) to exercise multi-chunk parallelism
        let unit = b"{\"ts\":1735776000,\"host\":\"m6-node-01\",\"cpu\":0.42,\"mem\":8192}\n";
        let mut data = Vec::with_capacity(6_500_000);
        while data.len() < 6_500_000 {
            data.extend_from_slice(unit);
        }
        let opts = CompressOptions {
            level: 3,
            ..CompressOptions::default()
        };
        let comp = compress_hybrid_frame(model, &data, &opts).unwrap();
        assert!(comp.len() < data.len() / 20, "expected >20x ratio on repetitive JSON");
        let dec = decompress_hybrid_frame(model, &comp).unwrap();
        assert_eq!(dec, data);
    }

    #[test]
    fn detect_file_kind_linux_magic_bytes() {
        assert_eq!(detect_file_kind(b"\x89PNG\r\n\x1a\n1234"), FileKind::AlreadyCompressed);
        assert_eq!(detect_file_kind(b"\x1f\x8b\x08\x00\x00\x00\x00\x00"), FileKind::AlreadyCompressed);
        assert_eq!(detect_file_kind(b"\x28\xb5\x2f\xfd\x00\x00\x00\x00"), FileKind::AlreadyCompressed);
        assert_eq!(detect_file_kind(b"PK\x03\x04\x14\x00\x00\x00"), FileKind::AlreadyCompressed);
        assert_eq!(detect_file_kind(b"\x00\x00\x00\x18ftypmp42"), FileKind::AlreadyCompressed);
        assert_eq!(detect_file_kind(b"%PDF-1.7\n"), FileKind::Pdf);
        assert_eq!(detect_file_kind(b"\x7fELF\x02\x01\x01\x00"), FileKind::Executable);
        assert_eq!(detect_file_kind(b"\x00asm\x01\x00\x00\x00"), FileKind::Executable);
        assert_eq!(detect_file_kind(b"#!/usr/bin/env bash\necho hello\n"), FileKind::TextOrSource);
        assert_eq!(detect_file_kind(b"\x00\x01\x02\x03\x04\x05\x06\x07"), FileKind::GenericBinary);
    }
}
