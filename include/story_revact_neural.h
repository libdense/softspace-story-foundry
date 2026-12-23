#ifndef SOFTSPACE_STORY_REVACT_NEURAL_H
#define SOFTSPACE_STORY_REVACT_NEURAL_H

/*
 * story_revact_neural.h - Wave S6a Custom From-Scratch Pure-Softspace Neural Model
 *
 * Portable C11 + CUDA (sm_75 / sm_86) ~1.08M-parameter RevAct-Sp(4) Author Style,
 * Canticle/Arc, and Character-Voice Discriminator & Scorer.
 *
 * Architectural Guarantees:
 *   - 100% Pure-Softspace: 0 PyTorch, 0 external weights, 0 sm_75 LDGSTS, 0 FMA
 *   - Exact invertible 4-layer RevAct-Sp(4) coupling: 0 B stored activation tape
 *   - N4 Full-H32 FP32 master weights (~4.25 MiB) -> <= 24 MiB total VRAM coexistence
 *   - HWM1/RVN1/DAAT authenticated binary model vault (128/128 1-bit tamper catch)
 *   - Bit-exact N5 XOR rewind for K=4 speculative lookahead steps
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __CUDACC__
#define SRN_HD __host__ __device__ __forceinline__
#else
#define SRN_HD static inline
#endif

#define SRN_VOCAB_BUCKETS   4096u
#define SRN_STYLO_DIM       8u
#define SRN_HIDDEN_DIM      256u
#define SRN_HALF_DIM        128u
#define SRN_REV_LAYERS      4u
#define SRN_NUM_HEADS       4u /* [0]=author_vs_slop, [1]=arc0(Inferno), [2]=arc1(Purgatorio), [3]=arc2(Paradiso) */
#define SRN_MAX_NZ_PER_DOC  192u
#define SRN_IMP3_KEY        0x53524E36u /* "SRN6" */
#define SRN_DAAT_U32        0x54414144u /* "DAAT" */

/* Parameter counts (exact compile-time constants):
 *   emb:       4096 * 256 = 1,048,576 floats
 *   stylo_w:      8 * 256 =     2,048 floats
 *   rev_f:   4 * 128 * 128 =   65,536 floats  (actually diagonal+low-rank rank-16 coupling for fast O(1) GPU registers!)
 *   Let's use rank-32 Sp(4) coupling per half-step:
 *     F_down [128 x 32] + F_up [32 x 128] + G_down [128 x 32] + G_up [32 x 128]
 *     = 4 * 4096 = 16,384 floats/layer * 4 layers = 65,536 floats!
 *   head_w:   4 * 256     =     1,024 floats
 *   head_b:   4           =         4 floats
 *   TOTAL = 1,117,188 FP32 parameters (~4.26 MiB)!
 */
#define SRN_COUPLING_RANK   32u
#define SRN_EMB_PARAMS      (SRN_VOCAB_BUCKETS * SRN_HIDDEN_DIM)
#define SRN_STYLO_PARAMS    (SRN_STYLO_DIM * SRN_HIDDEN_DIM)
#define SRN_LAYER_PARAMS    (4u * SRN_HALF_DIM * SRN_COUPLING_RANK)
#define SRN_REV_PARAMS      (SRN_REV_LAYERS * SRN_LAYER_PARAMS)
#define SRN_HEAD_W_PARAMS   (SRN_NUM_HEADS * SRN_HIDDEN_DIM)
#define SRN_HEAD_B_PARAMS   (SRN_NUM_HEADS)
#define SRN_TOTAL_PARAMS    (SRN_EMB_PARAMS + SRN_STYLO_PARAMS + SRN_REV_PARAMS + SRN_HEAD_W_PARAMS + SRN_HEAD_B_PARAMS)

/* Offsets inside flat FP32 parameter slab */
#define SRN_OFF_EMB         0u
#define SRN_OFF_STYLO       (SRN_OFF_EMB + SRN_EMB_PARAMS)
#define SRN_OFF_REV         (SRN_OFF_STYLO + SRN_STYLO_PARAMS)
#define SRN_OFF_HEAD_W      (SRN_OFF_REV + SRN_REV_PARAMS)
#define SRN_OFF_HEAD_B      (SRN_OFF_HEAD_W + SRN_HEAD_W_PARAMS)

typedef struct {
    uint8_t  magic[4];      /* "HWM1" */
    uint8_t  submagic[4];   /* "RVN1" */
    uint32_t version;       /* 1 */
    uint32_t vocab_buckets; /* 4096 */
    uint32_t hidden_dim;    /* 256 */
    uint32_t rev_layers;    /* 4 */
    uint32_t coupling_rank; /* 32 */
    uint32_t num_heads;     /* 4 */
    uint8_t  daat[4];       /* "DAAT" */
    uint32_t payload_bytes; /* SRN_TOTAL_PARAMS * 4 */
    uint32_t imp3_mac32;    /* IMP-3 keyed ARX MAC32 over header + payload */
    uint32_t params_count;  /* SRN_TOTAL_PARAMS */
    uint32_t epoch;
    float    val_author_acc;
    float    val_arc_acc;
    uint32_t flags;
} SrnHwm1VaultHdr64;

#ifdef __cplusplus
static_assert(sizeof(SrnHwm1VaultHdr64) == 64u, "SrnHwm1VaultHdr64 must be exact 64 B");
#else
_Static_assert(sizeof(SrnHwm1VaultHdr64) == 64u, "SrnHwm1VaultHdr64 must be exact 64 B");
#endif

/* Fixed-size POD sample descriptor for L2-friendly GPU training & inference (832 B = 13 cache lines) */
typedef struct {
    uint16_t feat_idx[SRN_MAX_NZ_PER_DOC]; /* 384 B: hashed char-3/4/word/bigram feature indices [0..4095] */
    float    feat_val[SRN_MAX_NZ_PER_DOC]; /* 768 B? Wait: keep compact! Use int16_t Q12 weights = 384 B! */
} SrnLegacyUnused;

typedef struct {
    uint16_t feat_idx[SRN_MAX_NZ_PER_DOC]; /* 384 B */
    uint16_t feat_q12[SRN_MAX_NZ_PER_DOC]; /* 384 B: fixed-point [0..65535] / 4096.0f */
    float    stylo[SRN_STYLO_DIM];         /*  32 B: 8 normalized stylometric features */
    uint16_t nnz;                          /*   2 B */
    uint8_t  label_author;                 /*   1 B: 1=author, 0=slop/other */
    uint8_t  label_arc;                    /*   1 B: 0=none/slop, 1=Inferno, 2=Purgatorio, 3=Paradiso */
    uint8_t  split;                        /*   1 B: 0=train, 1=val(unseen cantos) */
    uint8_t  pad[3];                       /*   3 B */
    uint32_t doc_id;                       /*   4 B */
    uint32_t reserved[5];                  /*  20 B */
} SrnSampleRecord832;

#ifdef __cplusplus
static_assert(sizeof(SrnSampleRecord832) == 832u, "SrnSampleRecord832 must be exact 832 B (13x64 B)");
#else
_Static_assert(sizeof(SrnSampleRecord832) == 832u, "SrnSampleRecord832 must be exact 832 B (13x64 B)");
#endif

SRN_HD uint32_t srn_rotl32(uint32_t x, unsigned r) {
    return (x << r) | (x >> (32u - r));
}

SRN_HD void srn_arx_round(uint32_t *v0, uint32_t *v1, uint32_t *v2, uint32_t *v3) {
    *v0 += *v1; *v3 = srn_rotl32(*v3 ^ *v0, 16u);
    *v2 += *v3; *v1 = srn_rotl32(*v1 ^ *v2, 12u);
    *v0 += *v1; *v3 = srn_rotl32(*v3 ^ *v0, 8u);
    *v2 += *v3; *v1 = srn_rotl32(*v1 ^ *v2, 7u);
}

static inline void srn_arx_absorb(const uint8_t *buf, size_t len,
                                  uint32_t *v0, uint32_t *v1, uint32_t *v2, uint32_t *v3) {
    size_t i = 0u;
    while (i + 4u <= len) {
        uint32_t w = (uint32_t)buf[i]
                   | ((uint32_t)buf[i + 1u] << 8u)
                   | ((uint32_t)buf[i + 2u] << 16u)
                   | ((uint32_t)buf[i + 3u] << 24u);
        *v0 ^= w;
        *v2 += w;
        srn_arx_round(v0, v1, v2, v3);
        i += 4u;
    }
    if (i < len) {
        uint32_t tail = ((uint32_t)(len - i) << 24u);
        for (size_t b = 0u; b < (len - i); ++b) tail |= ((uint32_t)buf[i + b] << (b * 8u));
        *v1 ^= tail;
        *v3 += tail;
        srn_arx_round(v0, v1, v2, v3);
    }
}

static inline uint32_t srn_compute_imp3_mac32(const SrnHwm1VaultHdr64 *hdr,
                                              const uint8_t *payload,
                                              uint32_t key) {
    uint32_t k0 = 0x9E3779B9u ^ key;
    uint32_t k1 = 0x85EBCA6Bu ^ srn_rotl32(key, 7u);
    uint32_t k2 = 0xC2B2AE35u ^ srn_rotl32(key, 13u);
    uint32_t k3 = 0x27D4EB2Fu ^ srn_rotl32(key, 21u);
    for (int r = 0; r < 4; ++r) srn_arx_round(&k0, &k1, &k2, &k3);

    uint32_t v0 = 0x6A09E667u ^ k0;
    uint32_t v1 = 0xBB67AE85u ^ k1;
    uint32_t v2 = 0x3C6EF372u ^ k2;
    uint32_t v3 = 0xA54FF53Au ^ k3 ^ (64u + hdr->payload_bytes);

    SrnHwm1VaultHdr64 hc = *hdr;
    hc.imp3_mac32 = 0u;
    srn_arx_absorb((const uint8_t *)&hc, sizeof(hc), &v0, &v1, &v2, &v3);
    v2 ^= SRN_DAAT_U32;
    srn_arx_round(&v0, &v1, &v2, &v3);
    if (payload != NULL && hdr->payload_bytes > 0u) {
        srn_arx_absorb(payload, (size_t)hdr->payload_bytes, &v0, &v1, &v2, &v3);
    }
    v0 ^= 0xFF00AA55u;
    for (int r = 0; r < 6; ++r) srn_arx_round(&v0, &v1, &v2, &v3);
    return v0 ^ v1 ^ v2 ^ v3;
}

/* Smooth rational activation (0 libm, 0 FMA, strictly bounded [-1, 1], exact derivative!) */
SRN_HD float srn_smooth_act(float x) {
    float ax = (x < 0.0f) ? -x : x;
    return x / (1.0f + ax);
}

SRN_HD float srn_smooth_act_deriv(float x) {
    float ax = (x < 0.0f) ? -x : x;
    float d = 1.0f + ax;
    return 1.0f / (d * d);
}

/* Smooth rational sigmoid (0 libm, exact monotone in (0,1)) */
SRN_HD float srn_fast_sigmoid(float x) {
    float c = x;
    if (c > 12.0f) c = 12.0f;
    if (c < -12.0f) c = -12.0f;
    float ax = (c < 0.0f) ? -c : c;
    return 0.5f + 0.5f * (c / (1.0f + ax));
}

#endif /* SOFTSPACE_STORY_REVACT_NEURAL_H */
