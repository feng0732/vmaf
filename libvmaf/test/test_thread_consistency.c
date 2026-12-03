/**
 *
 *  Copyright 2026 Netflix, Inc.
 *
 *     Licensed under the BSD+Patent License (the "License");
 *     you may not use this file except in compliance with the License.
 *     You may obtain a copy of the License at
 *
 *         https://opensource.org/licenses/BSDplusPatent
 *
 *     Unless required by applicable law or agreed to in writing, software
 *     distributed under the License is distributed on an "AS IS" BASIS,
 *     WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *     See the License for the specific language governing permissions and
 *     limitations under the License.
 *
 */

/*
 * Threading consistency contract for libvmaf.
 *
 * VmafConfiguration.n_threads only controls how feature extraction is
 * scheduled; it must never change the temporal features or the final VMAF
 * score of the same sequence.  These tests feed one deterministic, fully
 * in-memory sequence (moving content with a deterministic distortion; no
 * external video files) through the built-in vmaf_v0.6.1 model under
 * several thread configurations and compare the *per-frame* scoring
 * contract -- the VMAF index scores together with the motion / ADM / VIF
 * feature vectors -- frame by frame.
 *
 * The semantic surface being protected is the shared behaviour of:
 *   - motion dependency: the integer-motion extractor compares each
 *     reference frame against its predecessor (VMAF_FEATURE_EXTRACTOR_
 *     PREV_REF), so motion_sad / motion2 exist for every frame and the
 *     values must be identical regardless of which worker thread computes
 *     them;
 *   - subsampling: n_subsample skips only the spatial (non temporal,
 *     non prev-ref) extractors at indices not divisible by the step, while
 *     the motion path still covers every frame and the public scoring
 *     contract only exposes ADM / VIF / VMAF scores at sampled indices;
 *   - tail flush: motion2 / motion3 are produced by the extractor flush
 *     after all frame jobs have completed; the last frame has no future
 *     neighbour and its motion2 value is the raw tail SAD.
 *
 * Comparing only the pooled sequence mean would miss an index shift or a
 * dropped tail frame, so every fetched per-frame value is compared exactly
 * (the pipeline is deterministic and thread count cannot perturb its
 * arithmetic).
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test.h"
#include "libvmaf/libvmaf.h"
#include "libvmaf/model.h"
#include "libvmaf/picture.h"

#define TC_WIDTH 192
#define TC_HEIGHT 144
#define TC_FRAMES 12
#define TC_CHROMA_WIDTH (TC_WIDTH / 2)
#define TC_CHROMA_HEIGHT (TC_HEIGHT / 2)
#define TC_MAX_FRAMES 32
#define TC_VIF_SCALES 4
#define TC_REPEAT 2

#define TC_FEATURE_MOTION_SAD "VMAF_integer_feature_motion_sad_score"
#define TC_FEATURE_MOTION2 "VMAF_integer_feature_motion2_score"
#define TC_FEATURE_ADM2 "VMAF_integer_feature_adm2_score"

static const char *tc_vif_names[TC_VIF_SCALES] = {
    "VMAF_integer_feature_vif_scale0_score",
    "VMAF_integer_feature_vif_scale1_score",
    "VMAF_integer_feature_vif_scale2_score",
    "VMAF_integer_feature_vif_scale3_score",
};

/* One deterministic synthetic sequence, held in plain packed planes. */
typedef struct {
    unsigned w, h, n;
    unsigned cw, ch;
    uint8_t *ref_y, *ref_u, *ref_v;
    uint8_t *dist_y, *dist_u, *dist_v;
} TcSequence;

typedef struct {
    unsigned n_threads;
    unsigned n_subsample;

    int init_rc;
    int model_rc;
    int use_rc;
    int read_rc;
    unsigned read_failed_at;
    int flush_rc;
    int pooled_rc;

    double vmaf[TC_MAX_FRAMES];
    double motion_sad[TC_MAX_FRAMES];
    double motion2[TC_MAX_FRAMES];
    double adm2[TC_MAX_FRAMES];
    double vif[TC_VIF_SCALES][TC_MAX_FRAMES];

    int vmaf_rc[TC_MAX_FRAMES];
    int sad_rc[TC_MAX_FRAMES];
    int motion2_rc[TC_MAX_FRAMES];
    int adm_rc[TC_MAX_FRAMES];
    int vif_rc[TC_VIF_SCALES][TC_MAX_FRAMES];

    double pooled_mean;
} TcRun;

/* Scratch buffer for detailed failure messages; tests run sequentially. */
static char tc_message[1400];

static unsigned tc_clamp_u8(int v)
{
    if (v < 0) return 0;
    if (v > 255) return 255;
    return (unsigned)v;
}

/* Deterministic LCG noise so the sequence is reproducible without files. */
static uint32_t tc_lcg(uint32_t seed)
{
    return seed * UINT32_C(1103515245) + UINT32_C(12345);
}

static int tc_sequence_init(TcSequence *s)
{
    memset(s, 0, sizeof(*s));
    s->w = TC_WIDTH;
    s->h = TC_HEIGHT;
    s->n = TC_FRAMES;
    s->cw = TC_CHROMA_WIDTH;
    s->ch = TC_CHROMA_HEIGHT;

    const size_t y_sz = (size_t) s->n * s->w * s->h;
    const size_t c_sz = (size_t) s->n * s->cw * s->ch;

    s->ref_y = malloc(y_sz);
    s->dist_y = malloc(y_sz);
    s->ref_u = malloc(c_sz);
    s->ref_v = malloc(c_sz);
    s->dist_u = malloc(c_sz);
    s->dist_v = malloc(c_sz);
    if (!s->ref_y || !s->dist_y || !s->ref_u || !s->ref_v ||
        !s->dist_u || !s->dist_v) {
        free(s->ref_y); free(s->dist_y);
        free(s->ref_u); free(s->ref_v);
        free(s->dist_u); free(s->dist_v);
        return -1;
    }

    for (unsigned f = 0; f < s->n; f++) {
        /* A block travels across the frame and wraps, guaranteeing large
         * adjacent-frame differences on every frame including the tail. */
        const int block_x = 10 + (int) (f * 23u % (s->w - 56));
        const int block_y = 12 + (int) (f * 17u % (s->h - 46));

        for (unsigned y = 0; y < s->h; y++) {
            for (unsigned x = 0; x < s->w; x++) {
                const int grad = (int) (x * 2u / s->w) +
                                 (int) (y * 2u / s->h);
                const int checker =
                    (((x >> 4) + (y >> 4) + f) & 1u) ? 26 : -26;
                const int stripe_pos =
                    ((int) x - (int) f * 13) % 48;
                const int stripe =
                    (((stripe_pos % 48) + 48) % 48) < 6 ? 42 : 0;
                const int moving_block =
                    (x >= (unsigned) block_x &&
                     x < (unsigned) (block_x + 46) &&
                     y >= (unsigned) block_y &&
                     y < (unsigned) (block_y + 34)) ? 90 : 0;

                const int ref_val =
                    118 + grad * 9 + checker + stripe + moving_block;

                const size_t yi =
                    (size_t) f * s->w * s->h + (size_t) y * s->w + x;
                s->ref_y[yi] = (uint8_t) tc_clamp_u8(ref_val);

                /* Strong deterministic distortion: seeded noise plus coarse
                 * quantization, giving per-frame VMAF scores a wide spread
                 * instead of a clipped constant. */
                uint32_t st = UINT32_C(0x12345678) ^
                              (f * UINT32_C(2654435761)) ^
                              ((uint32_t) x * UINT32_C(2246822519)) ^
                              ((uint32_t) y * UINT32_C(3266489917));
                st = tc_lcg(st);
                const int noise = (int) ((st >> 16) & 63u) - 32;
                int dist_val = ref_val + noise;
                dist_val = (dist_val / 12) * 12;
                s->dist_y[yi] = (uint8_t) tc_clamp_u8(dist_val);
            }
        }

        for (unsigned y = 0; y < s->ch; y++) {
            for (unsigned x = 0; x < s->cw; x++) {
                const int cu = 128 +
                    18 * (int) (((x + f * 3) % 17) - 8) +
                    10 * (int) (((y + f) % 9) - 4);
                const int cv = 128 +
                    16 * (int) (((x + f * 5) % 13) - 6) +
                    12 * (int) (((y + f * 2) % 11) - 5);

                const size_t ci =
                    (size_t) f * s->cw * s->ch + (size_t) y * s->cw + x;
                s->ref_u[ci] = (uint8_t) tc_clamp_u8(cu);
                s->ref_v[ci] = (uint8_t) tc_clamp_u8(cv);

                uint32_t st = UINT32_C(0xABCDEF01) ^ (f * 40503u) ^
                              ((uint32_t) x * 73856093u) ^
                              ((uint32_t) y * 19349663u);
                st = tc_lcg(st);
                const int nu = (int) ((st >> 16) & 15u) - 7;
                const int nv = (int) ((st >> 8) & 15u) - 7;
                s->dist_u[ci] = (uint8_t) tc_clamp_u8(cu + nu);
                s->dist_v[ci] = (uint8_t) tc_clamp_u8(cv + nv);
            }
        }
    }

    return 0;
}

static void tc_sequence_free(TcSequence *s)
{
    if (!s) return;
    free(s->ref_y);
    free(s->dist_y);
    free(s->ref_u);
    free(s->ref_v);
    free(s->dist_u);
    free(s->dist_v);
    memset(s, 0, sizeof(*s));
}

/* Copy one packed plane of the generated sequence into an allocated
 * VmafPicture, honouring the picture's own strides. */
static void tc_picture_fill(VmafPicture *pic, const TcSequence *s,
                            unsigned frame, int distorted)
{
    const uint8_t *yp = distorted ? s->dist_y : s->ref_y;
    const uint8_t *up = distorted ? s->dist_u : s->ref_u;
    const uint8_t *vp = distorted ? s->dist_v : s->ref_v;

    const size_t y_off = (size_t) frame * s->w * s->h;
    const size_t c_off = (size_t) frame * s->cw * s->ch;

    for (unsigned row = 0; row < s->h; row++) {
        memcpy((uint8_t *) pic->data[0] + (size_t) row * pic->stride[0],
               yp + y_off + (size_t) row * s->w, s->w);
    }
    for (unsigned row = 0; row < s->ch; row++) {
        memcpy((uint8_t *) pic->data[1] + (size_t) row * pic->stride[1],
               up + c_off + (size_t) row * s->cw, s->cw);
        memcpy((uint8_t *) pic->data[2] + (size_t) row * pic->stride[2],
               vp + c_off + (size_t) row * s->cw, s->cw);
    }
}

/* Run the complete scoring contract for one thread/subsample configuration.
 * Returns 0 when the context pipeline ran to completion; per-index fetch
 * statuses are recorded in *r and must be inspected by the caller. */
static int tc_run(const TcSequence *s, unsigned n_threads,
                  unsigned n_subsample, TcRun *r)
{
    memset(r, 0, sizeof(*r));
    r->n_threads = n_threads;
    r->n_subsample = n_subsample;
    const unsigned n = s->n;

    VmafConfiguration cfg = {
        .log_level = VMAF_LOG_LEVEL_NONE,
        .n_threads = n_threads,
        .n_subsample = n_subsample,
        .cpumask = 0,
        .gpumask = 0,
    };

    VmafContext *vmaf = NULL;
    r->init_rc = vmaf_init(&vmaf, cfg);
    if (r->init_rc) return r->init_rc;

    VmafModelConfig model_cfg = { 0 };
    VmafModel *model = NULL;
    r->model_rc = vmaf_model_load(&model, &model_cfg, "vmaf_v0.6.1");
    if (r->model_rc) {
        vmaf_close(vmaf);
        return r->model_rc;
    }

    r->use_rc = vmaf_use_features_from_model(vmaf, model);
    if (r->use_rc) {
        vmaf_model_destroy(model);
        vmaf_close(vmaf);
        return r->use_rc;
    }

    for (unsigned f = 0; f < n; f++) {
        VmafPicture ref, dist;
        int err = vmaf_picture_alloc(&ref, VMAF_PIX_FMT_YUV420P, 8,
                                     s->w, s->h);
        if (err) {
            r->read_rc = err;
            r->read_failed_at = f;
            goto out;
        }
        err = vmaf_picture_alloc(&dist, VMAF_PIX_FMT_YUV420P, 8,
                                 s->w, s->h);
        if (err) {
            vmaf_picture_unref(&ref);
            r->read_rc = err;
            r->read_failed_at = f;
            goto out;
        }

        tc_picture_fill(&ref, s, f, 0);
        tc_picture_fill(&dist, s, f, 1);

        err = vmaf_read_pictures(vmaf, &ref, &dist, f);
        if (err) {
            /* On failure the context does not take ownership; release the
             * pictures allocated for this frame. */
            vmaf_picture_unref(&ref);
            vmaf_picture_unref(&dist);
            r->read_rc = err;
            r->read_failed_at = f;
            goto out;
        }
    }

    /* NULL/NULL call flushes all extractors, including the motion
     * post-processing that finalises the tail frames. */
    r->flush_rc = vmaf_read_pictures(vmaf, NULL, NULL, 0);
    if (r->flush_rc) goto out;

    for (unsigned i = 0; i < n; i++) {
        r->vmaf_rc[i] = vmaf_score_at_index(vmaf, model, &r->vmaf[i], i);
        r->sad_rc[i] = vmaf_feature_score_at_index(
            vmaf, TC_FEATURE_MOTION_SAD, &r->motion_sad[i], i);
        r->motion2_rc[i] = vmaf_feature_score_at_index(
            vmaf, TC_FEATURE_MOTION2, &r->motion2[i], i);
        r->adm_rc[i] = vmaf_feature_score_at_index(
            vmaf, TC_FEATURE_ADM2, &r->adm2[i], i);
        for (int k = 0; k < TC_VIF_SCALES; k++) {
            r->vif_rc[k][i] = vmaf_feature_score_at_index(
                vmaf, tc_vif_names[k], &r->vif[k][i], i);
        }
    }

    r->pooled_rc = vmaf_score_pooled(vmaf, model, VMAF_POOL_METHOD_MEAN,
                                    &r->pooled_mean, 0, n - 1);

out:
    vmaf_model_destroy(model);
    vmaf_close(vmaf);
    return 0;
}

/* Compare one per-frame vector: score availability must match and every
 * written value must be bit-identical. Returns NULL on success or a pointer
 * to tc_message describing the first mismatch. */
static char *tc_compare_vector(const char *label,
                               const double *want, const double *got,
                               const int *want_rc, const int *got_rc,
                               unsigned n)
{
    for (unsigned i = 0; i < n; i++) {
        const int want_written = (want_rc[i] == 0);
        const int got_written = (got_rc[i] == 0);
        if (want_written != got_written) {
            snprintf(tc_message, sizeof(tc_message),
                     "%s: frame %u score availability differs "
                     "(single rc=%d, threaded rc=%d)",
                     label, i, want_rc[i], got_rc[i]);
            return tc_message;
        }
        if (!want_written) continue;
        if (want[i] != got[i]) {
            snprintf(tc_message, sizeof(tc_message),
                     "%s: frame %u value changed with thread count: "
                     "single=%.17g threaded=%.17g",
                     label, i, want[i], got[i]);
            return tc_message;
        }
    }
    return NULL;
}

static char *tc_compare_run(const TcRun *single, const TcRun *threaded)
{
    char *msg = tc_compare_vector("VMAF score", single->vmaf, threaded->vmaf,
                                  single->vmaf_rc, threaded->vmaf_rc,
                                  TC_FRAMES);
    if (msg) return msg;

    msg = tc_compare_vector("motion_sad", single->motion_sad,
                            threaded->motion_sad, single->sad_rc,
                            threaded->sad_rc, TC_FRAMES);
    if (msg) return msg;

    msg = tc_compare_vector("motion2", single->motion2, threaded->motion2,
                            single->motion2_rc, threaded->motion2_rc,
                            TC_FRAMES);
    if (msg) return msg;

    msg = tc_compare_vector("adm2", single->adm2, threaded->adm2,
                            single->adm_rc, threaded->adm_rc, TC_FRAMES);
    if (msg) return msg;

    for (int k = 0; k < TC_VIF_SCALES; k++) {
        char label[32];
        snprintf(label, sizeof(label), "vif_scale%d", k);
        msg = tc_compare_vector(label, single->vif[k], threaded->vif[k],
                                single->vif_rc[k], threaded->vif_rc[k],
                                TC_FRAMES);
        if (msg) return msg;
    }

    if (single->pooled_rc != 0 || threaded->pooled_rc != 0) {
        snprintf(tc_message, sizeof(tc_message),
                 "pooled score fetch failed (single rc=%d, threaded rc=%d)",
                 single->pooled_rc, threaded->pooled_rc);
        return tc_message;
    }
    if (single->pooled_mean != threaded->pooled_mean) {
        snprintf(tc_message, sizeof(tc_message),
                 "pooled mean changed with thread count: "
                 "single=%.17g threaded=%.17g",
                 single->pooled_mean, threaded->pooled_mean);
        return tc_message;
    }

    return NULL;
}

/* Run the matrix for one subsampling step: n_threads=1 is the single-worker
 * reference (same batch/flush machinery as the multi-worker path),
 * n_threads=0 covers the no-pool sequential path, and n_threads=2/4 are
 * repeated to shake out scheduling races. */
static char *tc_check_matrix(const TcSequence *seq, unsigned n_subsample)
{
    TcRun single;
    if (tc_run(seq, 1, n_subsample, &single) != 0 ||
        single.init_rc || single.model_rc || single.use_rc ||
        single.read_rc || single.flush_rc || single.pooled_rc) {
        snprintf(tc_message, sizeof(tc_message),
                 "reference n_threads=1 n_subsample=%u run did not complete "
                 "(init=%d model=%d use=%d read=%d@%u flush=%d pooled=%d)",
                 n_subsample, single.init_rc, single.model_rc,
                 single.use_rc, single.read_rc, single.read_failed_at,
                 single.flush_rc, single.pooled_rc);
        return tc_message;
    }

    TcRun sequential;
    if (tc_run(seq, 0, n_subsample, &sequential) != 0 ||
        sequential.read_rc || sequential.flush_rc || sequential.pooled_rc) {
        snprintf(tc_message, sizeof(tc_message),
                 "n_threads=0 n_subsample=%u sequential run did not complete",
                 n_subsample);
        return tc_message;
    }
    char *msg = tc_compare_run(&single, &sequential);
    if (msg) return msg;

    static const unsigned multi_threads[] = { 2, 4 };
    for (unsigned t = 0; t < sizeof(multi_threads) / sizeof(multi_threads[0]);
         t++) {
        for (unsigned rep = 0; rep < TC_REPEAT; rep++) {
            TcRun multi;
            if (tc_run(seq, multi_threads[t], n_subsample, &multi) != 0 ||
                multi.read_rc || multi.flush_rc || multi.pooled_rc) {
                snprintf(tc_message, sizeof(tc_message),
                         "n_threads=%u n_subsample=%u repetition=%u did not "
                         "complete (read=%d@%u flush=%d pooled=%d)",
                         multi_threads[t], n_subsample, rep, multi.read_rc,
                         multi.read_failed_at, multi.flush_rc,
                         multi.pooled_rc);
                return tc_message;
            }
            msg = tc_compare_run(&single, &multi);
            if (msg) return msg;
        }
    }

    return NULL;
}

/* Test 1: full-rate scoring (n_subsample=1). Every frame carries the complete
 * feature set and the per-frame VMAF score; all thread counts must agree. */
static char *test_full_rate_thread_consistency(void)
{
    TcSequence seq;
    mu_assert("failed to build deterministic in-memory sequence",
              tc_sequence_init(&seq) == 0);

    char *msg = tc_check_matrix(&seq, 1);
    mu_assert(msg ? msg : "full-rate thread consistency failed", msg == NULL);

    tc_sequence_free(&seq);
    return NULL;
}

/* Test 2: subsampled scoring. The contract explicitly allows (and the
 * header warns about) n_subsample > 1; the threading invariance must hold at
 * both an even step (2, where the tail index is a non-sampled spatial
 * frame) and an odd step (3). */
static char *test_subsampled_thread_consistency(void)
{
    TcSequence seq;
    mu_assert("failed to build deterministic in-memory sequence",
              tc_sequence_init(&seq) == 0);

    static const unsigned subsamples[] = { 2, 3 };
    for (unsigned i = 0; i < sizeof(subsamples) / sizeof(subsamples[0]); i++) {
        char *msg = tc_check_matrix(&seq, subsamples[i]);
        mu_assert(msg ? msg : "subsampled thread consistency failed",
                  msg == NULL);
    }

    tc_sequence_free(&seq);
    return NULL;
}

/* Test 3: pin the shared temporal / subsampling / tail-flush semantics on a
 * multi-threaded, subsampled run using the public scoring contract. This is
 * the semantic oracle that the frame-by-frame equality tests alone do not
 * express. */
static char *test_motion_subsample_tail_flush_contract(void)
{
    TcSequence seq;
    mu_assert("failed to build deterministic in-memory sequence",
              tc_sequence_init(&seq) == 0);

    TcRun r;
    const int run_err = tc_run(&seq, 2, 2, &r);
    mu_assert("contract run (n_threads=2, n_subsample=2) failed",
              run_err == 0 && r.init_rc == 0 && r.model_rc == 0 &&
              r.use_rc == 0 && r.read_rc == 0 && r.flush_rc == 0 &&
              r.pooled_rc == 0);

    const unsigned n = seq.n;
    const unsigned step = r.n_subsample;

    /* The sequence must be non-vacuous: real motion on every adjacent pair
     * and a wide spread of per-frame final scores. */
    double sad_min = r.motion_sad[0], sad_max = r.motion_sad[0];
    double vmaf_min = 0.0, vmaf_max = 0.0;
    unsigned sampled_cnt = 0;
    for (unsigned i = 0; i < n; i++) {
        mu_assert("motion_sad must be available at every frame even with "
                  "n_subsample=2", r.sad_rc[i] == 0);
        mu_assert("motion2 must be available at every frame even with "
                  "n_subsample=2", r.motion2_rc[i] == 0);
        if (r.motion_sad[i] < sad_min) sad_min = r.motion_sad[i];
        if (r.motion_sad[i] > sad_max) sad_max = r.motion_sad[i];

        const int sampled = (i % step) == 0;
        mu_assert("adm2 availability must follow n_subsample",
                  (r.adm_rc[i] == 0) == sampled);
        for (int k = 0; k < TC_VIF_SCALES; k++) {
            mu_assert("vif scale availability must follow n_subsample",
                      (r.vif_rc[k][i] == 0) == sampled);
        }
        mu_assert("per-frame VMAF availability must follow n_subsample",
                  (r.vmaf_rc[i] == 0) == sampled);

        if (sampled) {
            mu_assert("sampled VMAF score unexpectedly missing",
                      r.vmaf_rc[i] == 0);
            if (!sampled_cnt) {
                vmaf_min = vmaf_max = r.vmaf[i];
            } else {
                if (r.vmaf[i] < vmaf_min) vmaf_min = r.vmaf[i];
                if (r.vmaf[i] > vmaf_max) vmaf_max = r.vmaf[i];
            }
            sampled_cnt++;
        }
    }
    mu_assert("synthetic sequence has no meaningful frame-to-frame motion",
              sad_max - sad_min > 1.0);
    mu_assert("tail frame lacks motion (tail-flush case vacuous)",
              r.motion_sad[n - 1] > 1.0);
    mu_assert("per-frame VMAF scores must vary (not a constant sequence)",
              vmaf_max - vmaf_min > 5.0);
    mu_assert("expected six sampled frames for 12 frames / step 2",
              sampled_cnt == n / step);

    /* First-frame temporal dependency: no predecessor exists, so both the
     * raw SAD and the flushed motion2 are exactly zero. */
    mu_assert("first-frame motion_sad must be zero", r.motion_sad[0] == 0.0);
    mu_assert("first-frame motion2 must be zero", r.motion2[0] == 0.0);

    /* motion2 flush contract for the default (stride-1) configuration:
     * frame 0 is stamped zero; every later frame is the minimum of its own
     * raw SAD and the next frame's SAD; the final frame has no successor
     * and passes its raw tail SAD through unchanged at flush time. */
    for (unsigned i = 1; i < n; i++) {
        double expected = r.motion_sad[i];
        if (i + 1 < n && r.motion_sad[i + 1] < expected)
            expected = r.motion_sad[i + 1];
        if (r.motion2[i] != expected) {
            snprintf(tc_message, sizeof(tc_message),
                     "motion2 temporal contract broken at frame %u: "
                     "motion2=%.17g but adjacent-min SAD=%.17g",
                     i, r.motion2[i], expected);
            return tc_message;
        }
    }
    mu_assert("tail flush must finalise the last motion2 as the last raw SAD",
              r.motion2[n - 1] == r.motion_sad[n - 1]);

    /* The pooled final score is the temporal mean of the contracted
     * per-frame scores over the sampled indices -- never an unrelated
     * aggregate. */
    double sum = 0.0;
    for (unsigned i = 0; i < n; i++) {
        if (i % step == 0) sum += r.vmaf[i];
    }
    const double expected_pooled = sum / (double) sampled_cnt;
    mu_assert("pooled VMAF must equal the mean of the per-frame sampled "
              "VMAF scores",
              fabs(r.pooled_mean - expected_pooled) < 1e-12);

    tc_sequence_free(&seq);
    return NULL;
}

char *run_tests(void)
{
    mu_run_test(test_full_rate_thread_consistency);
    mu_run_test(test_subsampled_thread_consistency);
    mu_run_test(test_motion_subsample_tail_flush_contract);
    return NULL;
}
