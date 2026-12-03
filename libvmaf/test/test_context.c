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

#include "test.h"
#include "libvmaf/libvmaf.h"

static char *test_context_init_and_close()
{
    int err = 0;
    VmafContext *vmaf;
    VmafConfiguration cfg = { 0 };

    err = vmaf_init(&vmaf, cfg);
    mu_assert("problem during vmaf_init", !err);
    err = vmaf_close(vmaf);
    mu_assert("problem during vmaf_close", !err);

    return NULL;
}

static char *test_get_feature_score()
{
    int err = 0;
    VmafContext *vmaf;
    VmafConfiguration cfg = { 0 };

    err = vmaf_init(&vmaf, cfg);
    mu_assert("problem during vmaf_init", !err);

    err = vmaf_import_feature_score(vmaf, "feature_a", 100., 0);
    err |= vmaf_import_feature_score(vmaf, "feature_a", 200., 1);
    err |= vmaf_import_feature_score(vmaf, "feature_a", 300., 2);
    mu_assert("problem during vmaf_import_feature_score", !err);

    double score;
    err = vmaf_feature_score_at_index(vmaf, "feature_a", &score, 0);
    mu_assert("problem during vmaf_feature_score_at_index", !err);
    mu_assert("retrieved feature score does not match", score == 100.);
    err = vmaf_feature_score_at_index(vmaf, "feature_a", &score, 1);
    mu_assert("problem during vmaf_feature_score_at_index", !err);
    mu_assert("retrieved feature score does not match", score == 200.);
    err = vmaf_feature_score_at_index(vmaf, "feature_a", &score, 2);
    mu_assert("problem during vmaf_feature_score_at_index", !err);
    mu_assert("retrieved feature score does not match", score == 300.);

    err = vmaf_feature_score_pooled(vmaf, "feature_a", VMAF_POOL_METHOD_MEAN,
                                    &score, 0, 2);
    mu_assert("problem during vmaf_feature_score_pooled", !err);
    mu_assert("pooled feature score does not match expected value",
              score == 200.);

    err = vmaf_close(vmaf);
    mu_assert("problem during vmaf_close", !err);

    return NULL;
}

static char *test_get_pooled_feature_score_subsample()
{
    int err = 0;
    VmafContext *vmaf;
    /* scores are only present every 3rd frame, as with n_subsample = 3 */
    VmafConfiguration cfg = { .n_subsample = 3 };

    err = vmaf_init(&vmaf, cfg);
    mu_assert("problem during vmaf_init", !err);

    /* indices 0, 3, 6 carry scores; 1, 2, 4, 5 do not */
    err = vmaf_import_feature_score(vmaf, "feature_a", 10., 0);
    err |= vmaf_import_feature_score(vmaf, "feature_a", 40., 3);
    err |= vmaf_import_feature_score(vmaf, "feature_a", 70., 6);
    mu_assert("problem during vmaf_import_feature_score", !err);

    double score;

    /* mean over the whole interval only counts the 3 sampled frames */
    err = vmaf_feature_score_pooled(vmaf, "feature_a", VMAF_POOL_METHOD_MEAN,
                                    &score, 0, 6);
    mu_assert("problem during vmaf_feature_score_pooled (mean)", !err);
    mu_assert("pooled mean must only consider sampled frames",
              score == 40.);

    /* min/max must come from the scored frames, not stale initialization */
    err = vmaf_feature_score_pooled(vmaf, "feature_a", VMAF_POOL_METHOD_MIN,
                                    &score, 0, 6);
    mu_assert("problem during vmaf_feature_score_pooled (min)", !err);
    mu_assert("pooled min must only consider sampled frames", score == 10.);

    err = vmaf_feature_score_pooled(vmaf, "feature_a", VMAF_POOL_METHOD_MAX,
                                    &score, 0, 6);
    mu_assert("problem during vmaf_feature_score_pooled (max)", !err);
    mu_assert("pooled max must only consider sampled frames", score == 70.);

    /* harmonic mean: 3 / (1/11 + 1/41 + 1/71) - 1 */
    err = vmaf_feature_score_pooled(vmaf, "feature_a",
                                    VMAF_POOL_METHOD_HARMONIC_MEAN,
                                    &score, 0, 6);
    mu_assert("problem during vmaf_feature_score_pooled (hmean)", !err);
    const double expect_hmean =
        3. / (1. / 11. + 1. / 41. + 1. / 71.) - 1.;
    mu_assert("pooled harmonic mean must only consider sampled frames",
              score == expect_hmean);

    /* an interval starting on a non-sampled index must still work */
    err = vmaf_feature_score_pooled(vmaf, "feature_a", VMAF_POOL_METHOD_MEAN,
                                    &score, 1, 4);
    mu_assert("interval starting off the sampling grid failed", !err);
    mu_assert("only the sampled frame inside the interval must be pooled",
              score == 40.);

    err = vmaf_feature_score_pooled(vmaf, "feature_a", VMAF_POOL_METHOD_MIN,
                                    &score, 1, 4);
    mu_assert("interval starting off the sampling grid failed (min)", !err);
    mu_assert("min over a single sampled frame must equal that frame",
              score == 40.);

    /* an interval with no sampled frame cannot be pooled */
    err = vmaf_feature_score_pooled(vmaf, "feature_a", VMAF_POOL_METHOD_MEAN,
                                    &score, 1, 2);
    mu_assert("pooling an interval without a score must fail", err);

    /* an unknown feature has no written scores either */
    err = vmaf_feature_score_pooled(vmaf, "feature_b", VMAF_POOL_METHOD_MEAN,
                                    &score, 0, 6);
    mu_assert("pooling a feature without scores must fail", err);

    err = vmaf_close(vmaf);
    mu_assert("problem during vmaf_close", !err);

    return NULL;
}

char *run_tests()
{
    mu_run_test(test_context_init_and_close);
    mu_run_test(test_get_feature_score);
    mu_run_test(test_get_pooled_feature_score_subsample);
    return NULL;
}
