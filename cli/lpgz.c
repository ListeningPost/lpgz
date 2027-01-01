/*
 * lpgz.c — Pied Piper (LPGZ v1) AI-only lossless compressor (*.lp.gz).
 *
 * Compression comes strictly from NeonFW-SLM:
 *   - Pretrained NeonBackbone (NSLM0001, 90 KB, pre-fused FP16 NEON tables)
 *     active during block warm-up (t < 1024) for strong small-file / cold-start priors.
 *   - 6 Multi-Scale Online-SGD Fast-Weight Neural Layers (O1, O2, O4, O7, S3, S4)
 *     storing 16-logit __fp16 rows (2x float16x8_t NEON registers) updated per byte
 *     via online cross-entropy SGD.
 *   - Online-SGD ReLU-deadzone Neural Gate / Logit Mixer with L1 regularization
 *     (auto-collapses to uniform 1/16 on incompressible/random streams).
 *   - Zero-loop FP16 NEON softmax + parallel prefix sum (PREC=12, TFREQ=4096).
 *   - FIFO 32-bit carryless range coder (strictly a lossless probability serializer).
 *
 * ZERO classical compression algorithms (no LZ77/LZSS/DEFLATE/BWT/MTF/RLE/Huffman).
 *
 * LPGZ v1 container:
 *   header(32B): "LPGZ"|u8 ver(1)|u8 mode(0=file,1=dir)|u16 flags|u64 orig_size
 *                |u64 n_items|u64 meta_off
 *   manifest @meta_off: n_items x { u32 path_len|path|u32 perm|u64 orig_size
 *                |u32 crc32|u64 payload_off|u64 payload_len }
 *   item payload: u32 n_blocks | n_blocks x {u32 rel_off,u32 len} | block data
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <pthread.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <time.h>
#include <errno.h>
#include <arm_neon.h>

#define BLOCK_SIZE 131072u
#define PREC       12
#define TFREQ      (1u << PREC)
#define RC_TOP     (1u << 24)
#define RC_BOT     (1u << 16)

typedef uint8_t  u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "lpgz: out of memory\n"); exit(2); }
    return p;
}
static void *xmalloc64(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 64, n ? n : 64) != 0 || !p) {
        fprintf(stderr, "lpgz: out of memory\n");
        exit(2);
    }
    return p;
}
static void *xrealloc(void *q, size_t n) {
    void *p = realloc(q, n ? n : 1);
    if (!p) { fprintf(stderr, "lpgz: out of memory\n"); exit(2); }
    return p;
}
static void die(const char *m) { fprintf(stderr, "lpgz: %s\n", m); exit(1); }

/* ------------------------------ CRC32 ------------------------------ */
static u32 crc_table[256];
static void crc_init(void) {
    for (int i = 0; i < 256; i++) {
        u32 c = (u32)i;
        for (int k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        crc_table[i] = c;
    }
}
static u32 crc32_buf(const u8 *p, size_t n) {
    u32 c = 0xFFFFFFFFu;
    while (n--) c = crc_table[(c ^ *p++) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

/* ------------------------------ LE helpers ------------------------------ */
static u32 rd32(const u8 *p) { return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24); }
static u64 rd64(const u8 *p) { return (u64)rd32(p) | ((u64)rd32(p + 4) << 32); }
static void wr32(u8 *p, u32 v) { p[0] = v; p[1] = v >> 8; p[2] = v >> 16; p[3] = v >> 24; }
static void wr64(u8 *p, u64 v) { wr32(p, (u32)v); wr32(p + 4, (u32)(v >> 32)); }

static u8 *read_file_all(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0) { fclose(f); return NULL; }
    u8 *buf = xmalloc((size_t)n);
    size_t got = (n) ? fread(buf, 1, (size_t)n, f) : 0;
    fclose(f);
    if (got != (size_t)n) { free(buf); return NULL; }
    *out_len = (size_t)n;
    return buf;
}
static void write_file_all(const char *path, const u8 *data, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot open output file");
    if (n && fwrite(data, 1, n, f) != n) die("write failed");
    fclose(f);
}

/* ========================= Ultra-Fast FP16 NEON Math ========================= */
static inline float16x8_t vexpq_f16_fast(float16x8_t x) {
    x = vmaxq_f16(x, vdupq_n_f16((__fp16)-10.0f));
    int16x8_t i = vaddq_s16(vcvtq_s16_f16(vmulq_n_f16(x, (__fp16)1477.3f)), vdupq_n_s16(15316));
    return vreinterpretq_f16_s16(i);
}

static inline float16x8_t vsiluq_f16_fast(float16x8_t x) {
    float16x8_t nx = vmaxq_f16(vminq_f16(vnegq_f16(x), vdupq_n_f16((__fp16)10.0f)), vdupq_n_f16((__fp16)-10.0f));
    int16x8_t i = vaddq_s16(vcvtq_s16_f16(vmulq_n_f16(nx, (__fp16)1477.3f)), vdupq_n_s16(15316));
    float16x8_t ex  = vreinterpretq_f16_s16(i);
    float16x8_t den = vaddq_f16(vdupq_n_f16((__fp16)1.0f), ex);
    float16x8_t inv = vrecpeq_f16(den);
    inv = vmulq_f16(inv, vrecpsq_f16(den, inv));
    return vmulq_f16(x, inv);
}

/* ==================== Pretrained NeonBackbone (Fused FP16) ==================== */
typedef struct {
    __fp16 fe1[256 * 32]   __attribute__((aligned(64)));
    __fp16 fe2[256 * 32]   __attribute__((aligned(64)));
    __fp16 fe3[256 * 32]   __attribute__((aligned(64)));
    __fp16 fe4[256 * 32]   __attribute__((aligned(64)));
    __fp16 fed[256 * 32]   __attribute__((aligned(64)));
    __fp16 hi_wt[32 * 16]  __attribute__((aligned(64)));
    __fp16 hi_b[16]        __attribute__((aligned(64)));
    __fp16 hi_emb[16 * 32] __attribute__((aligned(64)));
    __fp16 lo_wt[32 * 16]  __attribute__((aligned(64)));
    __fp16 lo_b[16]        __attribute__((aligned(64)));
} Model;

static void fuse_emb(const float *emb, const float *fc1_w, const float *bias, __fp16 *out) {
    for (int b = 0; b < 256; b++) {
        for (int j = 0; j < 32; j++) {
            float acc = bias ? bias[j] : 0.0f;
            const float *w = fc1_w + j * 16;
            const float *e = emb + b * 16;
            for (int i = 0; i < 16; i++) acc += w[i] * e[i];
            out[b * 32 + j] = (__fp16)acc;
        }
    }
}

static Model *model_load(const char *path) {
    size_t n;
    u8 *buf = read_file_all(path, &n);
    if (!buf) die("cannot open model file");
    if (n < 20 || memcmp(buf, "NSLM0001", 8) != 0) die("not an NSLM0001 model");
    u32 d_emb = rd32(buf + 8), d_hid = rd32(buf + 12), n_t = rd32(buf + 16);
    if (d_emb != 16 || d_hid != 32 || n_t != 12) die("unsupported NSLM0001 dims");
    const float *slots[12];
    size_t off = 20;
    for (int i = 0; i < 12; i++) {
        if (off + 4 > n) die("model truncated");
        u32 nf = rd32(buf + off); off += 4;
        if (off + (size_t)nf * 4 > n) die("model truncated");
        slots[i] = (const float *)(buf + off);
        off += (size_t)nf * 4;
    }
    Model *m = (Model *)xmalloc64(sizeof(Model));
    fuse_emb(slots[0], slots[5], slots[6], m->fe1);
    fuse_emb(slots[1], slots[5], NULL,     m->fe2);
    fuse_emb(slots[2], slots[5], NULL,     m->fe3);
    fuse_emb(slots[3], slots[5], NULL,     m->fe4);
    fuse_emb(slots[4], slots[5], NULL,     m->fed);
    for (int k = 0; k < 16; k++) {
        m->hi_b[k] = (__fp16)slots[8][k];
        m->lo_b[k] = (__fp16)slots[11][k];
        for (int j = 0; j < 32; j++) {
            m->hi_wt[j * 16 + k] = (__fp16)slots[7][k * 32 + j];
            m->lo_wt[j * 16 + k] = (__fp16)slots[10][k * 32 + j];
        }
    }
    for (int i = 0; i < 16 * 32; i++) m->hi_emb[i] = (__fp16)slots[9][i];
    free(buf);
    return m;
}

static inline void matvec_32x16_f16(const float16x8_t h[4], const __fp16 *wt, const __fp16 *b,
                                    float16x8_t out[2]) {
    float16x8_t l0 = vld1q_f16(b + 0);
    float16x8_t l1 = vld1q_f16(b + 8);
    for (int k = 0; k < 4; k++) {
        float16x8_t hk = h[k];
        const __fp16 *w = wt + k * 8 * 16;
        l0 = vfmaq_laneq_f16(l0, vld1q_f16(w + 0 * 16 + 0), hk, 0);
        l1 = vfmaq_laneq_f16(l1, vld1q_f16(w + 0 * 16 + 8), hk, 0);
        l0 = vfmaq_laneq_f16(l0, vld1q_f16(w + 1 * 16 + 0), hk, 1);
        l1 = vfmaq_laneq_f16(l1, vld1q_f16(w + 1 * 16 + 8), hk, 1);
        l0 = vfmaq_laneq_f16(l0, vld1q_f16(w + 2 * 16 + 0), hk, 2);
        l1 = vfmaq_laneq_f16(l1, vld1q_f16(w + 2 * 16 + 8), hk, 2);
        l0 = vfmaq_laneq_f16(l0, vld1q_f16(w + 3 * 16 + 0), hk, 3);
        l1 = vfmaq_laneq_f16(l1, vld1q_f16(w + 3 * 16 + 8), hk, 3);
        l0 = vfmaq_laneq_f16(l0, vld1q_f16(w + 4 * 16 + 0), hk, 4);
        l1 = vfmaq_laneq_f16(l1, vld1q_f16(w + 4 * 16 + 8), hk, 4);
        l0 = vfmaq_laneq_f16(l0, vld1q_f16(w + 5 * 16 + 0), hk, 5);
        l1 = vfmaq_laneq_f16(l1, vld1q_f16(w + 5 * 16 + 8), hk, 5);
        l0 = vfmaq_laneq_f16(l0, vld1q_f16(w + 6 * 16 + 0), hk, 6);
        l1 = vfmaq_laneq_f16(l1, vld1q_f16(w + 6 * 16 + 8), hk, 6);
        l0 = vfmaq_laneq_f16(l0, vld1q_f16(w + 7 * 16 + 0), hk, 7);
        l1 = vfmaq_laneq_f16(l1, vld1q_f16(w + 7 * 16 + 8), hk, 7);
    }
    out[0] = l0;
    out[1] = l1;
}

static inline void backbone_forward_hi(const Model *m, int p1, int p2, int p3, int p4,
                                       float16x8_t h_out[4], float16x8_t lg_hi[2]) {
    int delta = (p1 - p2) & 255;
    const __fp16 *a = m->fe1 + p1 * 32, *b = m->fe2 + p2 * 32,
                 *c = m->fe3 + p3 * 32, *d = m->fe4 + p4 * 32, *e = m->fed + delta * 32;
    for (int k = 0; k < 4; k++) {
        float16x8_t s = vaddq_f16(vaddq_f16(vld1q_f16(a + k * 8), vld1q_f16(b + k * 8)),
                                  vaddq_f16(vld1q_f16(c + k * 8),
                                            vaddq_f16(vld1q_f16(d + k * 8), vld1q_f16(e + k * 8))));
        h_out[k] = vsiluq_f16_fast(s);
    }
    matvec_32x16_f16(h_out, m->hi_wt, m->hi_b, lg_hi);
}

static inline void backbone_forward_lo(const Model *m, const float16x8_t h_in[4], int hi,
                                       float16x8_t lg_lo[2]) {
    const __fp16 *he = m->hi_emb + hi * 32;
    float16x8_t g[4];
    for (int k = 0; k < 4; k++) g[k] = vsiluq_f16_fast(vaddq_f16(h_in[k], vld1q_f16(he + k * 8)));
    matvec_32x16_f16(g, m->lo_wt, m->lo_b, lg_lo);
}

/* ==================== FIFO Carryless Range Coder ==================== */
typedef struct { u8 *buf; size_t len, cap; u32 low, range; } Buf;
static void buf_init(Buf *b) { b->buf = NULL; b->len = 0; b->cap = 0; b->low = 0; b->range = 0xFFFFFFFFu; }

static void rc_enc_init(Buf *rc, size_t init_cap) {
    rc->cap = init_cap > 4096 ? init_cap : 4096;
    rc->buf = (u8 *)xmalloc(rc->cap);
    rc->len = 0;
    rc->low = 0;
    rc->range = 0xFFFFFFFFu;
}
static inline void rc_put(Buf *rc, u8 b) {
    if (__builtin_expect(rc->len == rc->cap, 0)) {
        rc->cap *= 2;
        rc->buf = (u8 *)xrealloc(rc->buf, rc->cap);
    }
    rc->buf[rc->len++] = b;
}
static inline void rc_encode(Buf *rc, u32 cum_lo, u32 freq) {
    rc->range >>= PREC;
    rc->low += rc->range * cum_lo;
    rc->range *= freq;
    while ((rc->low ^ (rc->low + rc->range)) < RC_TOP ||
           (rc->range < RC_BOT && ((rc->range = (u32)(-(int32_t)rc->low) & (RC_BOT - 1)), 1))) {
        rc_put(rc, (u8)(rc->low >> 24));
        rc->range <<= 8;
        rc->low <<= 8;
    }
}
static void rc_enc_finish(Buf *rc) {
    for (int i = 0; i < 4; i++) {
        rc_put(rc, (u8)(rc->low >> 24));
        rc->low <<= 8;
    }
}

typedef struct { const u8 *buf; size_t len, pos; u32 low, range, code; } RangeDec;
static inline u8 rc_get(RangeDec *rc) { return (rc->pos < rc->len) ? rc->buf[rc->pos++] : 0; }
static void rc_dec_init(RangeDec *rc, const u8 *buf, size_t len) {
    rc->buf = buf; rc->len = len; rc->pos = 0;
    rc->low = 0; rc->range = 0xFFFFFFFFu; rc->code = 0;
    for (int i = 0; i < 4; i++) rc->code = (rc->code << 8) | rc_get(rc);
}
static inline int rc_decode(RangeDec *rc, const u16 *cum) {
    rc->range >>= PREC;
    u32 v = (rc->code - rc->low) / rc->range;
    int sym = 0;
    if (v >= cum[sym + 8]) sym += 8;
    if (v >= cum[sym + 4]) sym += 4;
    if (v >= cum[sym + 2]) sym += 2;
    if (v >= cum[sym + 1]) sym += 1;
    u32 c = cum[sym], f = cum[sym + 1] - c;
    rc->low += rc->range * c;
    rc->range *= f;
    while ((rc->low ^ (rc->low + rc->range)) < RC_TOP ||
           (rc->range < RC_BOT && ((rc->range = (u32)(-(int32_t)rc->low) & (RC_BOT - 1)), 1))) {
        rc->code = (rc->code << 8) | rc_get(rc);
        rc->range <<= 8;
        rc->low <<= 8;
    }
    return sym;
}

/* ==================== Zero-Loop FP16 NEON Softmax ==================== */
static __fp16 ONE_HOT_F16[16][16] __attribute__((aligned(64)));
static const u16 UNIFORM_CUM[17] = {
    0, 256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096
};
static void init_one_hot(void) {
    memset(ONE_HOT_F16, 0, sizeof(ONE_HOT_F16));
    for (int i = 0; i < 16; i++) ONE_HOT_F16[i][i] = (__fp16)1.0f;
}

static inline void neon_softmax_quantize_fast(float16x8_t lg0, float16x8_t lg1,
                                              float16x8_t p_f16[2], u16 cum[17]) {
    __fp16 mx = vmaxvq_f16(vmaxq_f16(lg0, lg1));
    float16x8_t vmx = vdupq_n_f16(mx);
    float16x8_t e0 = vexpq_f16_fast(vsubq_f16(lg0, vmx));
    float16x8_t e1 = vexpq_f16_fast(vsubq_f16(lg1, vmx));

    float16x8_t es = vaddq_f16(e0, e1);
    float16x4_t s4 = vadd_f16(vget_low_f16(es), vget_high_f16(es));
    float16x4_t s2 = vpadd_f16(s4, s4);
    float16x4_t s1 = vpadd_f16(s2, s2);
    float16x4_t r1 = vrecpe_f16(s1);
    r1 = vmul_f16(r1, vrecps_f16(s1, r1));
    __fp16 hinv = vget_lane_f16(r1, 0);

    p_f16[0] = vmulq_n_f16(e0, hinv);
    p_f16[1] = vmulq_n_f16(e1, hinv);

    __fp16 hscale = hinv * (__fp16)(TFREQ - 32);
    uint16x8_t one = vdupq_n_u16(1);
    uint16x8_t q0 = vaddq_u16(one, vcvtq_u16_f16(vmulq_n_f16(e0, hscale)));
    uint16x8_t q1 = vaddq_u16(one, vcvtq_u16_f16(vmulq_n_f16(e1, hscale)));

    const uint16x8_t z = vdupq_n_u16(0);
    q0 = vaddq_u16(q0, vextq_u16(z, q0, 7));
    q0 = vaddq_u16(q0, vextq_u16(z, q0, 6));
    q0 = vaddq_u16(q0, vextq_u16(z, q0, 4));

    q1 = vaddq_u16(q1, vextq_u16(z, q1, 7));
    q1 = vaddq_u16(q1, vextq_u16(z, q1, 6));
    q1 = vaddq_u16(q1, vextq_u16(z, q1, 4));
    q1 = vaddq_u16(q1, vdupq_laneq_u16(q0, 7));

    cum[0] = 0;
    vst1q_u16(cum + 1, q0);
    vst1q_u16(cum + 9, q1);
    cum[16] = TFREQ;
}

/* ==================== NeonFW-SLM Fast-Weight State ==================== */
#define N_HEADS 7
#define N_FW    6

static const u32 HI_SIZES[N_FW] = { 256u, 4096u, 8192u, 8192u, 512u, 2048u };
static const u32 LO_SIZES[N_FW] = { 4096u, 4096u, 8192u, 8192u, 1024u, 2048u };
static const float LR_FW[N_FW]  = { 0.85f, 1.15f, 1.45f, 1.65f, 1.30f, 1.30f };
#define WD_FW       0.0025f
#define LR_GATE     0.012f
#define WD_GATE     0.001f
#define L1_GATE     0.003f
#define LR_BIAS     0.005f
#define SKIP_THRESH 3920u
#define BB_WARMUP   1024u

typedef struct {
    __fp16 *hi_tab[N_FW];
    __fp16 *lo_tab[N_FW];
    u32     hi_mask[N_FW];
    u32     lo_mask[N_FW];
    float   w_hi[N_HEADS];
    float   w_lo[N_HEADS];
    __fp16  bias_hi[16] __attribute__((aligned(32)));
    __fp16  bias_lo[16] __attribute__((aligned(32)));
} FWState;

static void fw_alloc(FWState *s) {
    for (int i = 0; i < N_FW; i++) {
        s->hi_tab[i]  = (__fp16 *)xmalloc64((size_t)HI_SIZES[i] * 16 * sizeof(__fp16));
        s->lo_tab[i]  = (__fp16 *)xmalloc64((size_t)LO_SIZES[i] * 16 * sizeof(__fp16));
        s->hi_mask[i] = HI_SIZES[i] - 1;
        s->lo_mask[i] = LO_SIZES[i] - 1;
    }
}
static void fw_reset(FWState *s) {
    for (int i = 0; i < N_FW; i++) {
        memset(s->hi_tab[i], 0, (size_t)HI_SIZES[i] * 16 * sizeof(__fp16));
        memset(s->lo_tab[i], 0, (size_t)LO_SIZES[i] * 16 * sizeof(__fp16));
    }
    memset(s->bias_hi, 0, sizeof(s->bias_hi));
    memset(s->bias_lo, 0, sizeof(s->bias_lo));
    s->w_hi[0] = 0.35f;
    s->w_lo[0] = 0.35f;
    for (int k = 1; k < N_HEADS; k++) {
        s->w_hi[k] = 0.10f;
        s->w_lo[k] = 0.10f;
    }
}
static void fw_free(FWState *s) {
    for (int i = 0; i < N_FW; i++) { free(s->hi_tab[i]); free(s->lo_tab[i]); }
}

static inline u32 hash32(u32 x) { x *= 0x9e3779b1u; x ^= x >> 16; return x; }
static inline u32 hash64(u64 x) { x *= 0xff51afd7ed558ccdULL; x ^= x >> 32; return (u32)x; }
static inline float relu_w(float w) { return w > 0.0f ? w : 0.0f; }

static inline float dot_f16(float16x8_t g0, float16x8_t g1, float16x8_t l0, float16x8_t l1) {
    float16x8_t prod = vfmaq_f16(vmulq_f16(g0, l0), g1, l1);
    float16x4_t s4 = vadd_f16(vget_low_f16(prod), vget_high_f16(prod));
    float16x4_t s2 = vpadd_f16(s4, s4);
    float16x4_t s1 = vpadd_f16(s2, s2);
    return (float)vget_lane_f16(s1, 0);
}

static inline void fw_update_row(__fp16 *row, float16x8_t r0, float16x8_t r1,
                                 float16x8_t g0, float16x8_t g1, __fp16 lr, __fp16 decay) {
    r0 = vfmsq_n_f16(vmulq_n_f16(r0, decay), g0, lr);
    r1 = vfmsq_n_f16(vmulq_n_f16(r1, decay), g1, lr);
    vst1q_f16(row + 0, r0);
    vst1q_f16(row + 8, r1);
}

static inline void compute_contexts(u64 h8, size_t t, u32 idx_hi[N_FW]) {
    u32 b1 = (u32)(h8 & 0xFF);
    u32 b3 = (u32)((h8 >> 16) & 0xFF);
    u32 b4 = (u32)((h8 >> 24) & 0xFF);
    u32 b6 = (u32)((h8 >> 40) & 0xFF);
    u32 c2 = (u32)(h8 & 0xFFFFu);
    u32 c4 = (u32)(h8 & 0xFFFFFFFFu);
    u64 c7 = h8 & 0x00FFFFFFFFFFFFFFULL;
    u32 d3 = ((b3 - b6) >> 3) & 0x1F;
    u32 s3 = (b3 << 5) | d3;
    u32 s4 = ((u32)(t & 3) << 12) | (b4 << 4) | (b1 >> 4);
    idx_hi[0] = b1;
    idx_hi[1] = hash32(c2);
    idx_hi[2] = hash32(c4);
    idx_hi[3] = hash64(c7);
    idx_hi[4] = hash32(s3);
    idx_hi[5] = hash32(s4);
}

static void compress_block(const Model *bb, FWState *fw, const u8 *data, size_t n, Buf *rc) {
    fw_reset(fw);
    rc_enc_init(rc, n / 2 + 4096);
    u64 h8 = 0;
    const __fp16 decay = (__fp16)(1.0f - WD_FW);
    const float16x8_t v_unif = vdupq_n_f16((__fp16)0.0625f);
    __fp16 lrs[N_FW];
    for (int k = 0; k < N_FW; k++) lrs[k] = (__fp16)LR_FW[k];

    for (size_t t = 0; t < n; t++) {
        u8 b = data[t];
        int hi = b >> 4, lo = b & 15;
        int run_bb = (t < BB_WARMUP);
        int upd_gate = (t < 128) || ((t & 7) == 0);
        u32 idx_hi[N_FW];
        compute_contexts(h8, t, idx_hi);
        float16x8_t L0[N_HEADS], L1[N_HEADS], bb_h[4];

        /* High nibble */
        float sum_w_hi = (run_bb ? relu_w(fw->w_hi[0]) : 0.0f);
        for (int k = 1; k < N_HEADS; k++) sum_w_hi += relu_w(fw->w_hi[k]);
        if (__builtin_expect(sum_w_hi == 0.0f && !upd_gate, 0)) {
            rc_encode(rc, (u32)hi * 256u, 256u);
        } else {
            float16x8_t mix0 = vld1q_f16(fw->bias_hi + 0);
            float16x8_t mix1 = vld1q_f16(fw->bias_hi + 8);
            if (run_bb) {
                float16x8_t bb_lg[2];
                backbone_forward_hi(bb, (int)(h8 & 0xFF), (int)((h8 >> 8) & 0xFF),
                                    (int)((h8 >> 16) & 0xFF), (int)((h8 >> 24) & 0xFF), bb_h, bb_lg);
                L0[0] = bb_lg[0]; L1[0] = bb_lg[1];
                __fp16 w0 = (__fp16)relu_w(fw->w_hi[0]);
                mix0 = vfmaq_n_f16(mix0, L0[0], w0);
                mix1 = vfmaq_n_f16(mix1, L1[0], w0);
            }
            __fp16 *rows_hi[N_FW];
            #pragma unroll
            for (int k = 0; k < N_FW; k++) {
                __fp16 *r = fw->hi_tab[k] + (idx_hi[k] & fw->hi_mask[k]) * 16;
                rows_hi[k] = r;
                L0[k + 1] = vld1q_f16(r + 0);
                L1[k + 1] = vld1q_f16(r + 8);
                __fp16 wk = (__fp16)relu_w(fw->w_hi[k + 1]);
                mix0 = vfmaq_n_f16(mix0, L0[k + 1], wk);
                mix1 = vfmaq_n_f16(mix1, L1[k + 1], wk);
            }
            float16x8_t p_f16[2];
            u16 cum[17];
            u32 freq_hi;
            if (__builtin_expect(sum_w_hi == 0.0f, 0)) {
                p_f16[0] = v_unif; p_f16[1] = v_unif; freq_hi = 256u;
                rc_encode(rc, (u32)hi * 256u, 256u);
            } else {
                neon_softmax_quantize_fast(mix0, mix1, p_f16, cum);
                freq_hi = cum[hi + 1] - cum[hi];
                rc_encode(rc, cum[hi], freq_hi);
            }
            if (freq_hi <= SKIP_THRESH || upd_gate) {
                float16x8_t g0 = vsubq_f16(p_f16[0], vld1q_f16(ONE_HOT_F16[hi] + 0));
                float16x8_t g1 = vsubq_f16(p_f16[1], vld1q_f16(ONE_HOT_F16[hi] + 8));
                if (sum_w_hi > 0.0f) {
                    fw_update_row(fw->bias_hi, vld1q_f16(fw->bias_hi), vld1q_f16(fw->bias_hi + 8),
                                  g0, g1, (__fp16)LR_BIAS, (__fp16)0.995f);
                }
                if (upd_gate) {
                    float lrg = (t < 128) ? LR_GATE : LR_GATE * 2.0f;
                    int kstart = run_bb ? 0 : 1;
                    for (int k = kstart; k < N_HEADS; k++) {
                        float d = dot_f16(g0, g1, L0[k], L1[k]);
                        float nw = fw->w_hi[k] * (1.0f - WD_GATE) - lrg * d - L1_GATE;
                        if (nw < -0.30f) nw = -0.30f;
                        if (nw > 4.0f) nw = 4.0f;
                        fw->w_hi[k] = nw;
                    }
                }
                if (freq_hi <= SKIP_THRESH) {
                    #pragma unroll
                    for (int k = 0; k < N_FW; k++)
                        fw_update_row(rows_hi[k], L0[k + 1], L1[k + 1], g0, g1, lrs[k], decay);
                }
            }
        }

        /* Low nibble */
        float sum_w_lo = (run_bb ? relu_w(fw->w_lo[0]) : 0.0f);
        for (int k = 1; k < N_HEADS; k++) sum_w_lo += relu_w(fw->w_lo[k]);
        if (__builtin_expect(sum_w_lo == 0.0f && !upd_gate, 0)) {
            rc_encode(rc, (u32)lo * 256u, 256u);
        } else {
            float16x8_t mix0 = vld1q_f16(fw->bias_lo + 0);
            float16x8_t mix1 = vld1q_f16(fw->bias_lo + 8);
            if (run_bb) {
                float16x8_t bb_lg[2];
                backbone_forward_lo(bb, bb_h, hi, bb_lg);
                L0[0] = bb_lg[0]; L1[0] = bb_lg[1];
                __fp16 w0 = (__fp16)relu_w(fw->w_lo[0]);
                mix0 = vfmaq_n_f16(mix0, L0[0], w0);
                mix1 = vfmaq_n_f16(mix1, L1[0], w0);
            }
            __fp16 *rows_lo[N_FW];
            u32 hi_mix = (u32)hi * 0x9e3779b9u;
            #pragma unroll
            for (int k = 0; k < N_FW; k++) {
                u32 slot = (k == 0) ? ((idx_hi[0] << 4) | (u32)hi)
                                    : ((idx_hi[k] ^ hi_mix) & fw->lo_mask[k]);
                __fp16 *r = fw->lo_tab[k] + slot * 16;
                rows_lo[k] = r;
                L0[k + 1] = vld1q_f16(r + 0);
                L1[k + 1] = vld1q_f16(r + 8);
                __fp16 wk = (__fp16)relu_w(fw->w_lo[k + 1]);
                mix0 = vfmaq_n_f16(mix0, L0[k + 1], wk);
                mix1 = vfmaq_n_f16(mix1, L1[k + 1], wk);
            }
            float16x8_t p_f16[2];
            u16 cum[17];
            u32 freq_lo;
            if (__builtin_expect(sum_w_lo == 0.0f, 0)) {
                p_f16[0] = v_unif; p_f16[1] = v_unif; freq_lo = 256u;
                rc_encode(rc, (u32)lo * 256u, 256u);
            } else {
                neon_softmax_quantize_fast(mix0, mix1, p_f16, cum);
                freq_lo = cum[lo + 1] - cum[lo];
                rc_encode(rc, cum[lo], freq_lo);
            }
            if (freq_lo <= SKIP_THRESH || upd_gate) {
                float16x8_t g0 = vsubq_f16(p_f16[0], vld1q_f16(ONE_HOT_F16[lo] + 0));
                float16x8_t g1 = vsubq_f16(p_f16[1], vld1q_f16(ONE_HOT_F16[lo] + 8));
                if (sum_w_lo > 0.0f) {
                    fw_update_row(fw->bias_lo, vld1q_f16(fw->bias_lo), vld1q_f16(fw->bias_lo + 8),
                                  g0, g1, (__fp16)LR_BIAS, (__fp16)0.995f);
                }
                if (upd_gate) {
                    float lrg = (t < 128) ? LR_GATE : LR_GATE * 2.0f;
                    int kstart = run_bb ? 0 : 1;
                    for (int k = kstart; k < N_HEADS; k++) {
                        float d = dot_f16(g0, g1, L0[k], L1[k]);
                        float nw = fw->w_lo[k] * (1.0f - WD_GATE) - lrg * d - L1_GATE;
                        if (nw < -0.30f) nw = -0.30f;
                        if (nw > 4.0f) nw = 4.0f;
                        fw->w_lo[k] = nw;
                    }
                }
                if (freq_lo <= SKIP_THRESH) {
                    #pragma unroll
                    for (int k = 0; k < N_FW; k++)
                        fw_update_row(rows_lo[k], L0[k + 1], L1[k + 1], g0, g1, lrs[k], decay);
                }
            }
        }
        h8 = (h8 << 8) | (u64)b;
    }
    rc_enc_finish(rc);
}

static void decompress_block(const Model *bb, FWState *fw, const u8 *pay, size_t pay_len,
                             size_t out_len, u8 *out) {
    fw_reset(fw);
    RangeDec rc;
    rc_dec_init(&rc, pay, pay_len);
    u64 h8 = 0;
    const __fp16 decay = (__fp16)(1.0f - WD_FW);
    const float16x8_t v_unif = vdupq_n_f16((__fp16)0.0625f);
    __fp16 lrs[N_FW];
    for (int k = 0; k < N_FW; k++) lrs[k] = (__fp16)LR_FW[k];

    for (size_t t = 0; t < out_len; t++) {
        int run_bb = (t < BB_WARMUP);
        int upd_gate = (t < 128) || ((t & 7) == 0);
        u32 idx_hi[N_FW];
        compute_contexts(h8, t, idx_hi);
        float16x8_t L0[N_HEADS], L1[N_HEADS], bb_h[4];

        /* High nibble */
        int hi;
        float sum_w_hi = (run_bb ? relu_w(fw->w_hi[0]) : 0.0f);
        for (int k = 1; k < N_HEADS; k++) sum_w_hi += relu_w(fw->w_hi[k]);
        if (__builtin_expect(sum_w_hi == 0.0f && !upd_gate, 0)) {
            hi = rc_decode(&rc, UNIFORM_CUM);
        } else {
            float16x8_t mix0 = vld1q_f16(fw->bias_hi + 0);
            float16x8_t mix1 = vld1q_f16(fw->bias_hi + 8);
            if (run_bb) {
                float16x8_t bb_lg[2];
                backbone_forward_hi(bb, (int)(h8 & 0xFF), (int)((h8 >> 8) & 0xFF),
                                    (int)((h8 >> 16) & 0xFF), (int)((h8 >> 24) & 0xFF), bb_h, bb_lg);
                L0[0] = bb_lg[0]; L1[0] = bb_lg[1];
                __fp16 w0 = (__fp16)relu_w(fw->w_hi[0]);
                mix0 = vfmaq_n_f16(mix0, L0[0], w0);
                mix1 = vfmaq_n_f16(mix1, L1[0], w0);
            }
            __fp16 *rows_hi[N_FW];
            #pragma unroll
            for (int k = 0; k < N_FW; k++) {
                __fp16 *r = fw->hi_tab[k] + (idx_hi[k] & fw->hi_mask[k]) * 16;
                rows_hi[k] = r;
                L0[k + 1] = vld1q_f16(r + 0);
                L1[k + 1] = vld1q_f16(r + 8);
                __fp16 wk = (__fp16)relu_w(fw->w_hi[k + 1]);
                mix0 = vfmaq_n_f16(mix0, L0[k + 1], wk);
                mix1 = vfmaq_n_f16(mix1, L1[k + 1], wk);
            }
            float16x8_t p_f16[2];
            u16 cum[17];
            u32 freq_hi;
            if (__builtin_expect(sum_w_hi == 0.0f, 0)) {
                p_f16[0] = v_unif; p_f16[1] = v_unif; freq_hi = 256u;
                hi = rc_decode(&rc, UNIFORM_CUM);
            } else {
                neon_softmax_quantize_fast(mix0, mix1, p_f16, cum);
                hi = rc_decode(&rc, cum);
                freq_hi = cum[hi + 1] - cum[hi];
            }
            if (freq_hi <= SKIP_THRESH || upd_gate) {
                float16x8_t g0 = vsubq_f16(p_f16[0], vld1q_f16(ONE_HOT_F16[hi] + 0));
                float16x8_t g1 = vsubq_f16(p_f16[1], vld1q_f16(ONE_HOT_F16[hi] + 8));
                if (sum_w_hi > 0.0f) {
                    fw_update_row(fw->bias_hi, vld1q_f16(fw->bias_hi), vld1q_f16(fw->bias_hi + 8),
                                  g0, g1, (__fp16)LR_BIAS, (__fp16)0.995f);
                }
                if (upd_gate) {
                    float lrg = (t < 128) ? LR_GATE : LR_GATE * 2.0f;
                    int kstart = run_bb ? 0 : 1;
                    for (int k = kstart; k < N_HEADS; k++) {
                        float d = dot_f16(g0, g1, L0[k], L1[k]);
                        float nw = fw->w_hi[k] * (1.0f - WD_GATE) - lrg * d - L1_GATE;
                        if (nw < -0.30f) nw = -0.30f;
                        if (nw > 4.0f) nw = 4.0f;
                        fw->w_hi[k] = nw;
                    }
                }
                if (freq_hi <= SKIP_THRESH) {
                    #pragma unroll
                    for (int k = 0; k < N_FW; k++)
                        fw_update_row(rows_hi[k], L0[k + 1], L1[k + 1], g0, g1, lrs[k], decay);
                }
            }
        }

        /* Low nibble */
        int lo;
        float sum_w_lo = (run_bb ? relu_w(fw->w_lo[0]) : 0.0f);
        for (int k = 1; k < N_HEADS; k++) sum_w_lo += relu_w(fw->w_lo[k]);
        if (__builtin_expect(sum_w_lo == 0.0f && !upd_gate, 0)) {
            lo = rc_decode(&rc, UNIFORM_CUM);
        } else {
            float16x8_t mix0 = vld1q_f16(fw->bias_lo + 0);
            float16x8_t mix1 = vld1q_f16(fw->bias_lo + 8);
            if (run_bb) {
                float16x8_t bb_lg[2];
                backbone_forward_lo(bb, bb_h, hi, bb_lg);
                L0[0] = bb_lg[0]; L1[0] = bb_lg[1];
                __fp16 w0 = (__fp16)relu_w(fw->w_lo[0]);
                mix0 = vfmaq_n_f16(mix0, L0[0], w0);
                mix1 = vfmaq_n_f16(mix1, L1[0], w0);
            }
            __fp16 *rows_lo[N_FW];
            u32 hi_mix = (u32)hi * 0x9e3779b9u;
            #pragma unroll
            for (int k = 0; k < N_FW; k++) {
                u32 slot = (k == 0) ? ((idx_hi[0] << 4) | (u32)hi)
                                    : ((idx_hi[k] ^ hi_mix) & fw->lo_mask[k]);
                __fp16 *r = fw->lo_tab[k] + slot * 16;
                rows_lo[k] = r;
                L0[k + 1] = vld1q_f16(r + 0);
                L1[k + 1] = vld1q_f16(r + 8);
                __fp16 wk = (__fp16)relu_w(fw->w_lo[k + 1]);
                mix0 = vfmaq_n_f16(mix0, L0[k + 1], wk);
                mix1 = vfmaq_n_f16(mix1, L1[k + 1], wk);
            }
            float16x8_t p_f16[2];
            u16 cum[17];
            u32 freq_lo;
            if (__builtin_expect(sum_w_lo == 0.0f, 0)) {
                p_f16[0] = v_unif; p_f16[1] = v_unif; freq_lo = 256u;
                lo = rc_decode(&rc, UNIFORM_CUM);
            } else {
                neon_softmax_quantize_fast(mix0, mix1, p_f16, cum);
                lo = rc_decode(&rc, cum);
                freq_lo = cum[lo + 1] - cum[lo];
            }
            if (freq_lo <= SKIP_THRESH || upd_gate) {
                float16x8_t g0 = vsubq_f16(p_f16[0], vld1q_f16(ONE_HOT_F16[lo] + 0));
                float16x8_t g1 = vsubq_f16(p_f16[1], vld1q_f16(ONE_HOT_F16[lo] + 8));
                if (sum_w_lo > 0.0f) {
                    fw_update_row(fw->bias_lo, vld1q_f16(fw->bias_lo), vld1q_f16(fw->bias_lo + 8),
                                  g0, g1, (__fp16)LR_BIAS, (__fp16)0.995f);
                }
                if (upd_gate) {
                    float lrg = (t < 128) ? LR_GATE : LR_GATE * 2.0f;
                    int kstart = run_bb ? 0 : 1;
                    for (int k = kstart; k < N_HEADS; k++) {
                        float d = dot_f16(g0, g1, L0[k], L1[k]);
                        float nw = fw->w_lo[k] * (1.0f - WD_GATE) - lrg * d - L1_GATE;
                        if (nw < -0.30f) nw = -0.30f;
                        if (nw > 4.0f) nw = 4.0f;
                        fw->w_lo[k] = nw;
                    }
                }
                if (freq_lo <= SKIP_THRESH) {
                    #pragma unroll
                    for (int k = 0; k < N_FW; k++)
                        fw_update_row(rows_lo[k], L0[k + 1], L1[k + 1], g0, g1, lrs[k], decay);
                }
            }
        }

        u8 b = (u8)((hi << 4) | lo);
        out[t] = b;
        h8 = (h8 << 8) | (u64)b;
    }
}

/* ------------------------------ parallel block drivers ------------------------------ */
static int n_threads_for(size_t nb) {
    long nc = sysconf(_SC_NPROCESSORS_ONLN);
    if (nc < 1) nc = 1;
    if ((size_t)nc > nb) nc = (long)nb;
    return (int)nc;
}

typedef struct {
    const Model *m; const u8 *src; size_t n, block_size; Buf *blocks; size_t nb;
    size_t *next_b; pthread_mutex_t *mtx;
} CTask;
static void *cworker(void *a) {
    CTask *t = (CTask *)a;
    FWState fw;
    fw_alloc(&fw);
    for (;;) {
        pthread_mutex_lock(t->mtx);
        size_t b = (*t->next_b)++;
        pthread_mutex_unlock(t->mtx);
        if (b >= t->nb) break;
        size_t off = b * t->block_size;
        size_t len = (t->n - off > t->block_size) ? t->block_size : (t->n - off);
        compress_block(t->m, &fw, t->src + off, len, &t->blocks[b]);
    }
    fw_free(&fw);
    return NULL;
}

typedef struct { const u8 *pay; u32 pay_len, out_len; u8 *dst; } DJob;
typedef struct {
    const Model *m; DJob *jobs; size_t njobs; size_t *next_j; pthread_mutex_t *mtx;
} DTask;
static void *dworker(void *a) {
    DTask *t = (DTask *)a;
    FWState fw;
    fw_alloc(&fw);
    for (;;) {
        pthread_mutex_lock(t->mtx);
        size_t i = (*t->next_j)++;
        pthread_mutex_unlock(t->mtx);
        if (i >= t->njobs) break;
        decompress_block(t->m, &fw, t->jobs[i].pay, t->jobs[i].pay_len,
                         t->jobs[i].out_len, t->jobs[i].dst);
    }
    fw_free(&fw);
    return NULL;
}

static void run_decompress_jobs(const Model *m, DJob *jobs, size_t njobs) {
    if (njobs == 0) return;
    int nt = n_threads_for(njobs);
    if (nt <= 1) {
        FWState fw; fw_alloc(&fw);
        for (size_t i = 0; i < njobs; i++)
            decompress_block(m, &fw, jobs[i].pay, jobs[i].pay_len, jobs[i].out_len, jobs[i].dst);
        fw_free(&fw);
        return;
    }
    pthread_t *tids = xmalloc((size_t)nt * sizeof(pthread_t));
    size_t next_j = 0;
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    DTask task = { m, jobs, njobs, &next_j, &mtx };
    for (int i = 0; i < nt; i++) pthread_create(&tids[i], NULL, dworker, &task);
    for (int i = 0; i < nt; i++) pthread_join(tids[i], NULL);
    free(tids);
}

static Buf *compress_all_blocks(const Model *m, const u8 *src, size_t n, size_t nb) {
    Buf *blocks = xmalloc(nb * sizeof(Buf));
    for (size_t i = 0; i < nb; i++) buf_init(&blocks[i]);
    if (nb == 0) return blocks;
    int nt = n_threads_for(nb);
    if (nt <= 1) {
        FWState fw; fw_alloc(&fw);
        for (size_t b = 0; b < nb; b++) {
            size_t off = b * BLOCK_SIZE;
            size_t len = (n - off > BLOCK_SIZE) ? BLOCK_SIZE : (n - off);
            compress_block(m, &fw, src + off, len, &blocks[b]);
        }
        fw_free(&fw);
        return blocks;
    }
    pthread_t *tids = xmalloc((size_t)nt * sizeof(pthread_t));
    size_t next_b = 0;
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    CTask task = { m, src, n, BLOCK_SIZE, blocks, nb, &next_b, &mtx };
    for (int i = 0; i < nt; i++) pthread_create(&tids[i], NULL, cworker, &task);
    for (int i = 0; i < nt; i++) pthread_join(tids[i], NULL);
    free(tids);
    return blocks;
}

/* ------------------------------ item payload ------------------------------ */
static u8 *build_item_payload(const Model *m, const u8 *src, size_t n, size_t *out_len) {
    size_t nb = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (n == 0) {
        u8 *p = xmalloc(4);
        wr32(p, 0);
        *out_len = 4;
        return p;
    }
    Buf *blocks = compress_all_blocks(m, src, n, nb);
    size_t idx_size = 4 + nb * 8;
    size_t data_size = 0;
    for (size_t i = 0; i < nb; i++) data_size += blocks[i].len;
    u8 *payload = xmalloc(idx_size + data_size);
    wr32(payload, (u32)nb);
    u32 rel = (u32)idx_size;
    for (size_t i = 0; i < nb; i++) {
        wr32(payload + 4 + i * 8, rel);
        wr32(payload + 4 + i * 8 + 4, (u32)blocks[i].len);
        memcpy(payload + rel, blocks[i].buf, blocks[i].len);
        rel += (u32)blocks[i].len;
        free(blocks[i].buf);
    }
    free(blocks);
    *out_len = idx_size + data_size;
    return payload;
}

/* ------------------------------ directory collection ------------------------------ */
typedef struct { char *rel; u8 *data; size_t len; u32 perm; } Item;
typedef struct { Item *v; size_t n, cap; } ItemList;
static void il_push(ItemList *l, Item it) {
    if (l->n == l->cap) { l->cap = l->cap ? l->cap * 2 : 16; l->v = xrealloc(l->v, l->cap * sizeof(Item)); }
    l->v[l->n++] = it;
}
static void walk_dir(const char *root, const char *relbase, ItemList *out) {
    char dir[4096];
    if (relbase[0]) snprintf(dir, sizeof dir, "%s/%s", root, relbase);
    else snprintf(dir, sizeof dir, "%s", root);
    DIR *d = opendir(dir);
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        char full[4096], rel[4096];
        snprintf(full, sizeof full, "%s/%s", dir, e->d_name);
        if (relbase[0]) snprintf(rel, sizeof rel, "%s/%s", relbase, e->d_name);
        else snprintf(rel, sizeof rel, "%s", e->d_name);
        struct stat st;
        if (lstat(full, &st)) continue;
        if (S_ISDIR(st.st_mode)) {
            walk_dir(root, rel, out);
        } else if (S_ISREG(st.st_mode)) {
            size_t len; u8 *data = read_file_all(full, &len);
            if (!data) continue;
            Item it; it.rel = strdup(rel); it.data = data; it.len = len; it.perm = (u32)(st.st_mode & 07777);
            il_push(out, it);
        }
    }
    closedir(d);
}
static void mkdirs_for(const char *path) {
    char tmp[4096];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') { *p = 0; mkdir(tmp, 0777); *p = '/'; }
    }
}

/* ------------------------------ compress / decompress ------------------------------ */
static u8 *compress_items(const Model *m, int mode, ItemList *items, size_t *out_len) {
    size_t n_items = items->n;
    u8 **pays = xmalloc(n_items * sizeof(u8 *));
    size_t *paylens = xmalloc(n_items * sizeof(size_t));
    u64 total_orig = 0;
    for (size_t i = 0; i < n_items; i++) {
        pays[i] = build_item_payload(m, items->v[i].data, items->v[i].len, &paylens[i]);
        total_orig += items->v[i].len;
    }
    size_t manifest_size = 0;
    for (size_t i = 0; i < n_items; i++) {
        size_t plen = strlen(items->v[i].rel);
        manifest_size += 4 + plen + 4 + 8 + 4 + 8 + 8;
    }
    size_t header_size = 32;
    size_t total = header_size + manifest_size;
    for (size_t i = 0; i < n_items; i++) total += paylens[i];
    u8 *out = xmalloc(total);
    memcpy(out, "LPGZ", 4);
    out[4] = 1;
    out[5] = (u8)mode;
    out[6] = 0; out[7] = 0;
    wr64(out + 8, total_orig);
    wr64(out + 16, n_items);
    wr64(out + 24, header_size);
    size_t mo = header_size;
    u64 payload_cursor = header_size + manifest_size;
    for (size_t i = 0; i < n_items; i++) {
        size_t plen = strlen(items->v[i].rel);
        u8 *e = out + mo;
        wr32(e, (u32)plen); e += 4;
        memcpy(e, items->v[i].rel, plen); e += plen;
        wr32(e, items->v[i].perm); e += 4;
        wr64(e, items->v[i].len); e += 8;
        wr32(e, crc32_buf(items->v[i].data, items->v[i].len)); e += 4;
        wr64(e, payload_cursor); e += 8;
        wr64(e, paylens[i]); e += 8;
        mo += 4 + plen + 4 + 8 + 4 + 8 + 8;
        memcpy(out + payload_cursor, pays[i], paylens[i]);
        payload_cursor += paylens[i];
        free(pays[i]);
    }
    free(pays); free(paylens);
    *out_len = total;
    return out;
}

static void decompress_container(const Model *m, const u8 *in, size_t in_len, const char *outdir) {
    if (in_len < 32 || memcmp(in, "LPGZ", 4) != 0) die("not an LPGZ container");
    if (in[4] != 1) die("unsupported version");
    u64 n_items = rd64(in + 16);
    u64 meta_off = rd64(in + 24);
    size_t ni = n_items ? (size_t)n_items : 1;
    u8 **datas = xmalloc(ni * sizeof(u8 *));
    u32 *crcs = xmalloc(ni * sizeof(u32));
    u64 *sizes = xmalloc(ni * sizeof(u64));
    char **relsc = xmalloc(ni * sizeof(char *));
    DJob *jobs = NULL; size_t njobs = 0, jcap = 0;
    size_t off = (size_t)meta_off;
    for (u64 i = 0; i < n_items; i++) {
        u32 plen = rd32(in + off); off += 4;
        if (plen >= 4096 || off + plen > in_len) die("manifest path out of bounds");
        char *rel = xmalloc(plen + 1);
        memcpy(rel, in + off, plen); rel[plen] = 0; off += plen;
        u32 perm = rd32(in + off); off += 4;
        u64 orig_size = rd64(in + off); off += 8;
        u32 crc = rd32(in + off); off += 4;
        u64 payload_off = rd64(in + off); off += 8;
        u64 payload_len = rd64(in + off); off += 8;
        (void)perm; (void)payload_len;
        relsc[i] = rel; crcs[i] = crc; sizes[i] = orig_size;
        const u8 *payload = in + payload_off;
        u32 nb = rd32(payload);
        u8 *data = xmalloc((size_t)orig_size + 1);
        data[0] = 0;
        datas[i] = data;
        if (nb == 0) continue;
        for (u32 b = 0; b < nb; b++) {
            u32 rel_off = rd32(payload + 4 + b * 8);
            u32 blen = rd32(payload + 4 + b * 8 + 4);
            size_t block_out = (b == nb - 1) ? (size_t)(orig_size - (u64)(nb - 1) * BLOCK_SIZE) : BLOCK_SIZE;
            if (njobs == jcap) { jcap = jcap ? jcap * 2 : 64; jobs = xrealloc(jobs, jcap * sizeof(DJob)); }
            jobs[njobs].pay = payload + rel_off;
            jobs[njobs].pay_len = blen;
            jobs[njobs].out_len = (u32)block_out;
            jobs[njobs].dst = data + (size_t)b * BLOCK_SIZE;
            njobs++;
        }
    }
    run_decompress_jobs(m, jobs, njobs);
    for (u64 i = 0; i < n_items; i++) {
        u32 got = crc32_buf(datas[i], (size_t)sizes[i]);
        if (got != crcs[i]) { fprintf(stderr, "lpgz: CRC mismatch for %s\n", relsc[i]); exit(3); }
        char path[4096];
        snprintf(path, sizeof path, "%s/%s", outdir, relsc[i]);
        mkdirs_for(path);
        write_file_all(path, datas[i], (size_t)sizes[i]);
        free(datas[i]); free(relsc[i]);
    }
    free(jobs); free(datas); free(crcs); free(sizes); free(relsc);
}

/* ------------------------------ CLI ------------------------------ */
static const char *basename_of(const char *p) {
    const char *s = strrchr(p, '/');
    return s ? s + 1 : p;
}

int main(int argc, char **argv) {
    crc_init();
    init_one_hot();
    if (argc < 3) {
        fprintf(stderr,
                "usage:\n"
                "  lpgz compress <input|dir> -o <out.lp.gz> [-m model]\n"
                "  lpgz decompress <in.lp.gz> [-d outdir] [-m model]\n");
        return 1;
    }
    const char *cmd = argv[1];
    const char *input = argv[2];
    const char *outpath = NULL, *outdir = NULL, *modelpath = "models/neon_slm.bin";
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "-o") && i + 1 < argc) outpath = argv[++i];
        else if (!strcmp(argv[i], "-d") && i + 1 < argc) outdir = argv[++i];
        else if (!strcmp(argv[i], "-m") && i + 1 < argc) modelpath = argv[++i];
        else { fprintf(stderr, "lpgz: unknown arg %s\n", argv[i]); return 1; }
    }
    Model *m = model_load(modelpath);
    double t0 = now_sec();

    if (!strcmp(cmd, "compress")) {
        struct stat st;
        if (stat(input, &st)) die("input not found");
        ItemList items = {0};
        int mode;
        if (S_ISDIR(st.st_mode)) {
            mode = 1;
            walk_dir(input, "", &items);
        } else {
            mode = 0;
            size_t len; u8 *data = read_file_all(input, &len);
            if (!data) die("cannot read input");
            Item it; it.rel = strdup(basename_of(input)); it.data = data; it.len = len; it.perm = 0644;
            il_push(&items, it);
        }
        if (items.n == 0) { fprintf(stderr, "lpgz: no files to compress\n"); return 1; }
        size_t out_len;
        u8 *out = compress_items(m, mode, &items, &out_len);
        char tmp[4096];
        if (!outpath) {
            snprintf(tmp, sizeof tmp, "%s.lp.gz", input);
            outpath = tmp;
        }
        write_file_all(outpath, out, out_len);
        u64 total_in = 0;
        for (size_t i = 0; i < items.n; i++) total_in += items.v[i].len;
        double dt = now_sec() - t0;
        printf("compressed %zu item(s): %llu -> %llu bytes (%.2f%%) in %.2fs (%.2f MB/s)\n",
               items.n, (unsigned long long)total_in, (unsigned long long)out_len,
               100.0 * (double)out_len / (double)(total_in ? total_in : 1), dt,
               (double)total_in / 1e6 / (dt > 0 ? dt : 1e-9));
        free(out);
        free(m);
        return 0;
    } else if (!strcmp(cmd, "decompress")) {
        size_t in_len; u8 *in = read_file_all(input, &in_len);
        if (!in) die("cannot read input");
        if (!outdir) outdir = ".";
        mkdir(outdir, 0777);
        decompress_container(m, in, in_len, outdir);
        double dt = now_sec() - t0;
        printf("decompressed %s -> %s in %.2fs\n", input, outdir, dt);
        free(in);
        free(m);
        return 0;
    }
    fprintf(stderr, "lpgz: unknown command %s\n", cmd);
    return 1;
}
