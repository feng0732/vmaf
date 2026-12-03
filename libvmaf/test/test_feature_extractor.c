/**
 *
 *  Copyright 2016-2020 Netflix, Inc.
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

#include <stdint.h>
#include <string.h>

#include "config.h"
#include "dict.h"
#include "feature/feature_extractor.h"
#include "feature/feature_collector.h"
#include "feature/feature_name.h"
#include "feature/motion_blend_tools.h"
#include "test.h"
#include "picture.h"
#include "libvmaf/picture.h"

static char *test_get_feature_extractor_by_name_and_feature_name()
{
    VmafFeatureExtractor *fex;
    fex = vmaf_get_feature_extractor_by_name("");
    mu_assert("problem during vmaf_get_feature_extractor_by_name", !fex);
    fex = vmaf_get_feature_extractor_by_name("vif");
    mu_assert("problem vmaf_get_feature_extractor_by_name",
              !strcmp(fex->name, "vif"));

    fex = vmaf_get_feature_extractor_by_feature_name(
            "VMAF_integer_feature_adm2_score", 0);
    mu_assert("problem during vmaf_get_feature_extractor_by_feature_name",
              fex && !strcmp(fex->name, "adm"));

#if HAVE_CUDA
    unsigned flags = VMAF_FEATURE_EXTRACTOR_CUDA;
    fex = vmaf_get_feature_extractor_by_feature_name(
            "VMAF_integer_feature_adm2_score", flags);
    mu_assert("problem during vmaf_get_feature_extractor_by_feature_name",
              fex && !strcmp(fex->name, "adm_cuda"));
#endif

    return NULL;
}

static char *test_feature_extractor_context_pool()
{
    int err = 0;

    enum { n_threads = 8 };
    VmafFeatureExtractorContextPool *pool;
    err = vmaf_fex_ctx_pool_create(&pool, n_threads);
    mu_assert("problem during vmaf_fex_ctx_pool_create", !err);

    VmafFeatureExtractor *fex =
        vmaf_get_feature_extractor_by_name("float_ssim");
    mu_assert("problem during vmaf_get_feature_extractor_by_name", fex);

    VmafFeatureExtractorContext *fex_ctx[n_threads];
    for (unsigned i = 0; i < n_threads; i++) {
        err = vmaf_fex_ctx_pool_aquire(pool, fex, NULL, &fex_ctx[i]);
        mu_assert("problem during vmaf_fex_ctx_pool_aquire", !err);
        mu_assert("fex_ctx[i] should be float_ssim feature extractor",
                  !strcmp(fex_ctx[i]->fex->name, "float_ssim"));
    }

    for (unsigned i = 0; i < n_threads; i++) {
        err = vmaf_fex_ctx_pool_release(pool, fex_ctx[i]);
        mu_assert("problem during vmaf_fex_ctx_pool_release", !err);
    }

    err = vmaf_fex_ctx_pool_destroy(pool);
    mu_assert("problem during vmaf_fex_ctx_pool_destroy", !err);

    return NULL;
}

static char *test_feature_extractor_flush()
{
    int err = 0;

    VmafFeatureExtractor *fex;
    fex = vmaf_get_feature_extractor_by_name("motion");
    mu_assert("problem vmaf_get_feature_extractor_by_name",
              !strcmp(fex->name, "motion"));
    VmafFeatureExtractorContext *fex_ctx;
    err = vmaf_feature_extractor_context_create(&fex_ctx, fex, NULL);
    mu_assert("problem during vmaf_feature_extractor_context_create", !err);

    VmafPicture ref, dist;
    err = vmaf_picture_alloc(&ref, VMAF_PIX_FMT_YUV420P, 8, 1920, 1080);
    mu_assert("problem during vmaf_picture_alloc", !err);
    err = vmaf_picture_alloc(&dist, VMAF_PIX_FMT_YUV420P, 8, 1920, 1080);
    mu_assert("problem during vmaf_picture_alloc", !err);

    VmafFeatureCollector *vfc;
    err = vmaf_feature_collector_init(&vfc);
    mu_assert("vmaf_feature_collector_init", !err);

    double score;
    err = vmaf_feature_extractor_context_extract(fex_ctx, &ref, NULL, &dist,
                                                 NULL, 0, vfc);
    mu_assert("problem during vmaf_feature_extractor_context_extract", !err);
    if (fex_ctx->fex->flags & VMAF_FEATURE_EXTRACTOR_PREV_REF)
        fex_ctx->fex->prev_ref = ref;
    err = vmaf_feature_extractor_context_extract(fex_ctx, &ref, NULL, &dist,
                                                 NULL, 1, vfc);
    mu_assert("problem during vmaf_feature_extractor_context_extract", !err);
    err = vmaf_feature_extractor_context_flush(fex_ctx, vfc);
    mu_assert("problem during vmaf_feature_extractor_context_flush", !err);
    err = vmaf_feature_collector_get_score(vfc, "VMAF_integer_feature_motion2_score",
                                           &score, 0);
    mu_assert("problem during vmaf_feature_collector_get_score", !err);
    err = vmaf_feature_collector_get_score(vfc, "VMAF_integer_feature_motion2_score",
                                           &score, 1);
    mu_assert("problem during vmaf_feature_collector_get_score", !err);

    err = vmaf_feature_extractor_context_close(fex_ctx);
    mu_assert("problem during vmaf_feature_extractor_context_close", !err);
    err = vmaf_feature_extractor_context_destroy(fex_ctx);
    mu_assert("problem during vmaf_feature_extractor_context_destroy", !err);

    vmaf_feature_collector_destroy(vfc);
    vmaf_picture_unref(&ref);
    vmaf_picture_unref(&dist);

    return NULL;
}

static char *incremental_motion_case(VmafDictionary *opts_dict,
                                     bool mffw, bool mma,
                                     double mbf, double mbo)
{
    int err = 0;
    enum { n_frames = 8 };
    const unsigned min_idx = mffw ? 2 : 1;
    const unsigned stride = mffw ? 2 : 1;

    VmafFeatureExtractor *fex;
    fex = vmaf_get_feature_extractor_by_name("motion");
    mu_assert("problem vmaf_get_feature_extractor_by_name",
              !strcmp(fex->name, "motion"));

    VmafFeatureExtractorContext *fex_ctx;
    err = vmaf_feature_extractor_context_create(&fex_ctx, fex, opts_dict);
    mu_assert("problem during vmaf_feature_extractor_context_create", !err);

    /* feature names carry a suffix when non-default options are used */
    char *sad_name = vmaf_feature_name_from_options(
            "VMAF_integer_feature_motion_sad_score", fex->options,
            fex_ctx->fex->priv);
    char *motion2_name = vmaf_feature_name_from_options(
            "VMAF_integer_feature_motion2_score", fex->options,
            fex_ctx->fex->priv);
    char *motion3_name = vmaf_feature_name_from_options(
            "VMAF_integer_feature_motion3_score", fex->options,
            fex_ctx->fex->priv);
    mu_assert("problem during vmaf_feature_name_from_options",
              sad_name && motion2_name && motion3_name);

    VmafPicture pics[n_frames];
    for (unsigned i = 0; i < n_frames; i++) {
        err = vmaf_picture_alloc(&pics[i], VMAF_PIX_FMT_YUV420P, 8, 64, 64);
        mu_assert("problem during vmaf_picture_alloc", !err);
        uint8_t *data = pics[i].data[0];
        const ptrdiff_t stride_y = pics[i].stride[0];
        for (unsigned y = 0; y < 64; y++)
            for (unsigned x = 0; x < 64; x++)
                data[y * stride_y + x] = (uint8_t)(i * 37 + x * 13 + y * 7);
    }

    VmafFeatureCollector *vfc;
    err = vmaf_feature_collector_init(&vfc);
    mu_assert("vmaf_feature_collector_init", !err);

    /* motion2[k]/motion3[k] must become available as soon as their temporal
     * dependencies are met, and no earlier */
    for (unsigned i = 0; i < n_frames; i++) {
        if (i > 0)
            fex_ctx->fex->prev_ref = pics[i - 1];
        if (i > 1)
            fex_ctx->fex->prev_prev_ref = pics[i - 2];
        err = vmaf_feature_extractor_context_extract(fex_ctx, &pics[i], NULL,
                                                     &pics[i], NULL, i, vfc);
        mu_assert("problem during vmaf_feature_extractor_context_extract", !err);

        double score;
        for (unsigned k = 0; k <= i; k++) {
            const bool expect =
                (k < min_idx) ? (i >= min_idx) : (k + 1 <= i);
            err = vmaf_feature_collector_get_score(vfc,
                    motion2_name, &score, k);
            mu_assert("motion2 availability does not match its "
                      "temporal dependency", !err == expect);
            err = vmaf_feature_collector_get_score(vfc,
                    motion3_name, &score, k);
            mu_assert("motion3 availability does not match its "
                      "temporal dependency", !err == expect);
        }
    }

    err = vmaf_feature_extractor_context_flush(fex_ctx, vfc);
    mu_assert("problem during vmaf_feature_extractor_context_flush", !err);

    /* the incrementally produced scores must match the whole-sequence
     * computation */
    double sad[n_frames];
    for (unsigned i = 0; i < n_frames; i++) {
        err = vmaf_feature_collector_get_score(vfc,
                sad_name, &sad[i], i);
        mu_assert("problem during vmaf_feature_collector_get_score", !err);
    }

    double stamp = 0.;
    if (n_frames > min_idx)
        stamp = MIN(motion_blend(sad[min_idx], mbf, mbo), 10000.);

    double prev_processed = 0.;
    for (unsigned i = 0; i < n_frames; i++) {
        double motion2;
        if (i < min_idx) {
            motion2 = 0.;
        } else if (i + 1 >= n_frames) {
            motion2 = sad[i];
        } else if (i + 1 - stride >= min_idx) {
            const double lo = sad[i + 1 - stride];
            motion2 = lo < sad[i + 1] ? lo : sad[i + 1];
        } else {
            motion2 = sad[i + 1];
        }

        double motion3;
        if (i < min_idx) {
            motion3 = stamp;
            prev_processed = stamp;
        } else {
            const double processed = MIN(motion_blend(motion2, mbf, mbo),
                                         10000.);
            motion3 = mma ? (processed + prev_processed) / 2. : processed;
            prev_processed = processed;
        }

        double score;
        err = vmaf_feature_collector_get_score(vfc,
                motion2_name, &score, i);
        mu_assert("problem during vmaf_feature_collector_get_score", !err);
        mu_assert("motion2 score does not match whole-sequence computation",
                  score == motion2);
        err = vmaf_feature_collector_get_score(vfc,
                motion3_name, &score, i);
        mu_assert("problem during vmaf_feature_collector_get_score", !err);
        mu_assert("motion3 score does not match whole-sequence computation",
                  score == motion3);
    }

    err = vmaf_feature_extractor_context_close(fex_ctx);
    mu_assert("problem during vmaf_feature_extractor_context_close", !err);
    err = vmaf_feature_extractor_context_destroy(fex_ctx);
    mu_assert("problem during vmaf_feature_extractor_context_destroy", !err);

    vmaf_feature_collector_destroy(vfc);
    for (unsigned i = 0; i < n_frames; i++)
        vmaf_picture_unref(&pics[i]);
    free(sad_name);
    free(motion2_name);
    free(motion3_name);

    return NULL;
}

static char *test_feature_extractor_incremental_motion()
{
    char *msg;

    msg = incremental_motion_case(NULL, false, false, 1.0, 40.0);
    if (msg) return msg;

    VmafDictionary *opts_dict = NULL;
    int err = vmaf_dictionary_set(&opts_dict, "motion_five_frame_window",
                                  "true", 0);
    mu_assert("problem during vmaf_dictionary_set", !err);
    err = vmaf_dictionary_set(&opts_dict, "motion_moving_average", "true", 0);
    mu_assert("problem during vmaf_dictionary_set", !err);
    err = vmaf_dictionary_set(&opts_dict, "motion_blend_factor", "0.5", 0);
    mu_assert("problem during vmaf_dictionary_set", !err);
    err = vmaf_dictionary_set(&opts_dict, "motion_blend_offset", "30", 0);
    mu_assert("problem during vmaf_dictionary_set", !err);
    msg = incremental_motion_case(opts_dict, true, true, 0.5, 30.0);
    if (msg) return msg;

    opts_dict = NULL;
    err = vmaf_dictionary_set(&opts_dict, "motion_force_zero", "true", 0);
    mu_assert("problem during vmaf_dictionary_set", !err);
    msg = incremental_motion_case(opts_dict, false, false, 1.0, 40.0);
    if (msg) return msg;

    return NULL;
}

static char *test_feature_extractor_initialization_options()
{
    int err = 0;

    VmafFeatureExtractor *fex;
    fex = vmaf_get_feature_extractor_by_name("psnr");
    mu_assert("problem vmaf_get_feature_extractor_by_name",
              !strcmp(fex->name, "psnr"));

    VmafDictionary *opts_dict = NULL;
    err = vmaf_dictionary_set(&opts_dict, "enable_chroma", "false", 0);
    mu_assert("problem during vmaf_dictionary_set", !err);

    VmafFeatureExtractorContext *fex_ctx;
    err = vmaf_feature_extractor_context_create(&fex_ctx, fex, opts_dict);
    mu_assert("problem during vmaf_feature_extractor_context_create", !err);

    VmafPicture ref, dist;
    err = vmaf_picture_alloc(&ref, VMAF_PIX_FMT_YUV420P, 8, 1920, 1080);
    mu_assert("problem during vmaf_picture_alloc", !err);
    err = vmaf_picture_alloc(&dist, VMAF_PIX_FMT_YUV420P, 8, 1920, 1080);
    mu_assert("problem during vmaf_picture_alloc", !err);

    VmafFeatureCollector *vfc;
    err = vmaf_feature_collector_init(&vfc);
    mu_assert("problem during vmaf_feature_collector_init", !err);

    err = vmaf_feature_extractor_context_extract(fex_ctx, &ref, NULL, &dist,
                                                 NULL, 0, vfc);
    mu_assert("problem during vmaf_feature_extractor_context_extract", !err);

    double score;
    err = vmaf_feature_collector_get_score(vfc, "psnr_cb", &score, 0);
    mu_assert("chroma PSNR was not disabled via option", err);

    err = vmaf_feature_extractor_context_close(fex_ctx);
    mu_assert("problem during vmaf_feature_extractor_context_close", !err);
    err = vmaf_feature_extractor_context_destroy(fex_ctx);
    mu_assert("problem during vmaf_feature_extractor_context_destroy", !err);

    vmaf_feature_collector_destroy(vfc);
    vmaf_picture_unref(&ref);
    vmaf_picture_unref(&dist);

    return NULL;
}

static char *adm_ctx_with_opts(VmafFeatureExtractor *fex,
                               VmafFeatureExtractorContext **ctx,
                               const char *nvd, const char *csf_mode)
{
    int err = 0;
    VmafDictionary *opts_dict = NULL;
    err = vmaf_dictionary_set(&opts_dict, "adm_norm_view_dist", nvd, 0);
    mu_assert("problem during vmaf_dictionary_set", !err);
    if (csf_mode) {
        err = vmaf_dictionary_set(&opts_dict, "adm_csf_mode", csf_mode, 0);
        mu_assert("problem during vmaf_dictionary_set", !err);
    }
    err = vmaf_feature_extractor_context_create(ctx, fex, opts_dict);
    mu_assert("problem during vmaf_feature_extractor_context_create", !err);
    return NULL;
}

static char *test_adm_view_dist_merge()
{
    char *msg;
    VmafFeatureExtractor *fex = vmaf_get_feature_extractor_by_feature_name(
            "VMAF_integer_feature_adm3_score", 0);
    mu_assert("could not find adm feature extractor",
              fex && !strcmp(fex->name, "adm"));
    mu_assert("adm extractor should expose a merge hook", fex->merge);

    // identical except adm_norm_view_dist (3 vs 5) -> should merge
    VmafFeatureExtractorContext *ctx_a, *ctx_b;
    msg = adm_ctx_with_opts(fex, &ctx_a, "3.0", NULL); if (msg) return msg;
    msg = adm_ctx_with_opts(fex, &ctx_b, "5.0", NULL); if (msg) return msg;
    mu_assert("adm extractors differing only in nvd should merge",
              ctx_a->fex->merge(ctx_a, ctx_b) == 1);

    // ctx_a now carries a secondary view distance; a third must not merge
    VmafFeatureExtractorContext *ctx_c;
    msg = adm_ctx_with_opts(fex, &ctx_c, "7.0", NULL); if (msg) return msg;
    mu_assert("a third view distance must not merge",
              ctx_a->fex->merge(ctx_a, ctx_c) == 0);

    // a fresh existing at nvd=3 (default csf) vs incoming differing in
    // a non-nvd param (csf_mode) -> must not merge
    VmafFeatureExtractorContext *ctx_e, *ctx_d, *ctx_f;
    msg = adm_ctx_with_opts(fex, &ctx_e, "3.0", NULL);  if (msg) return msg;
    msg = adm_ctx_with_opts(fex, &ctx_d, "5.0", "1");   if (msg) return msg;
    mu_assert("differing csf_mode must not merge",
              ctx_e->fex->merge(ctx_e, ctx_d) == 0);

    // identical nvd -> must not merge (handled by the regular dedup path)
    msg = adm_ctx_with_opts(fex, &ctx_f, "3.0", NULL); if (msg) return msg;
    mu_assert("identical nvd must not merge",
              ctx_e->fex->merge(ctx_e, ctx_f) == 0);

    vmaf_feature_extractor_context_destroy(ctx_a);
    vmaf_feature_extractor_context_destroy(ctx_b);
    vmaf_feature_extractor_context_destroy(ctx_c);
    vmaf_feature_extractor_context_destroy(ctx_d);
    vmaf_feature_extractor_context_destroy(ctx_e);
    vmaf_feature_extractor_context_destroy(ctx_f);

    return NULL;
}

char *run_tests()
{
    mu_run_test(test_get_feature_extractor_by_name_and_feature_name);
    mu_run_test(test_feature_extractor_context_pool);
    mu_run_test(test_feature_extractor_flush);
    mu_run_test(test_feature_extractor_incremental_motion);
    mu_run_test(test_feature_extractor_initialization_options);
    mu_run_test(test_adm_view_dist_merge);
    return NULL;
}
