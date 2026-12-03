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

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>

#include "feature/alias.h"
#include "feature/feature_collector.h"

#include "libvmaf/libvmaf.h"

static unsigned max_capacity(VmafFeatureCollector *fc)
{
    unsigned capacity = 0;

    for (unsigned j = 0; j < fc->cnt; j++) {
        if (fc->feature_vector[j]->capacity > capacity)
            capacity = fc->feature_vector[j]->capacity;
    }

    return capacity;
}

static const char *pool_method_name[] = {
    [VMAF_POOL_METHOD_MIN] = "min",
    [VMAF_POOL_METHOD_MAX] = "max",
    [VMAF_POOL_METHOD_MEAN] = "mean",
    [VMAF_POOL_METHOD_HARMONIC_MEAN] = "harmonic_mean",
};

static int count_leading_zeros_d(double x)
{
    if(x < 0)
        x = fabs(x);

    int int_part = (int)x;
    double fractional_part = x - int_part;

    // Count leading zeroes in the fractional part
    int leading_zeros_count = 0;

    while (fractional_part < 1.0 && fractional_part != 0)
    {
        fractional_part *= 10; // Shift decimal point to the right
        leading_zeros_count++;
    }

    return leading_zeros_count;
}

/* Number of feature scores actually written for frame `i`. All four log
 * formats use this same predicate so that the set of attributed frame numbers
 * is identical across CSV, JSON, XML and subtitle output. */
static unsigned frame_written_count(VmafFeatureCollector *fc, unsigned i)
{
    unsigned cnt = 0;
    for (unsigned j = 0; j < fc->cnt; j++) {
        if (i >= fc->feature_vector[j]->capacity)
            continue;
        if (fc->feature_vector[j]->score[i].written)
            cnt++;
    }
    return cnt;
}

/* True when feature column `j` carries a written score at frame `i`. */
static bool frame_score_written(VmafFeatureCollector *fc, unsigned j,
                                 unsigned i)
{
    if (i >= fc->feature_vector[j]->capacity)
        return false;
    return fc->feature_vector[j]->score[i].written;
}

/* Write a numeric score in the historical precision style: %.6f unless the
 * value has more than six leading fractional zeros, in which case %.16f is
 * used to preserve the significant digits.
 *
 * Non-finite scores are rendered as canonical, locale-independent tokens
 * ("nan", "inf", "-inf") which C strtod() and Python float() (and therefore
 * CSV/XML/subtitle downstream readers) can parse. The leading-zero
 * heuristic is only applied to finite values; casting NaN/Inf to int would
 * otherwise be undefined behavior. */
static void write_score(FILE *outfile, double value)
{
    switch (fpclassify(value)) {
    case FP_NORMAL:
    case FP_ZERO:
    case FP_SUBNORMAL: {
        int leading_zeros_count = count_leading_zeros_d(value);
        if (leading_zeros_count <= 6)
            fprintf(outfile, "%.6f", value);
        else
            fprintf(outfile, "%.16f", value);
        break;
    }
    case FP_INFINITE:
        fputs(value < 0.0 ? "-inf" : "inf", outfile);
        break;
    case FP_NAN:
    default:
        fputs("nan", outfile);
        break;
    }
}

/* Write a JSON score value. JSON has no NaN/Infinity literal, so non-finite
 * scores are represented as null, matching the pre-existing JSON convention.
 * Finite scores keep the same precision formatting as the other formats. */
static void write_json_score(FILE *outfile, double value)
{
    switch (fpclassify(value)) {
    case FP_INFINITE:
    case FP_NAN:
        fputs("null", outfile);
        break;
    default:
        write_score(outfile, value);
        break;
    }
}

int vmaf_write_output_xml(VmafContext *vmaf, VmafFeatureCollector *fc,
                          FILE *outfile, unsigned subsample, unsigned width,
                          unsigned height, double fps, unsigned pic_cnt)
{
    if (!vmaf) return -EINVAL;
    if (!fc) return -EINVAL;
    if (!outfile) return -EINVAL;

    fprintf(outfile, "<VMAF version=\"%s\">\n", vmaf_version());
    fprintf(outfile, "  <params qualityWidth=\"%d\" qualityHeight=\"%d\" />\n",
            width, height);
    fprintf(outfile, "  <fyi fps=\"%.2f\" />\n", fps);

    fprintf(outfile, "  <frames>\n");
    for (unsigned i = 0 ; i < max_capacity(fc); i++) {
        if ((subsample > 1) && (i % subsample))
            continue;

        if (!frame_written_count(fc, i))
            continue;

        fprintf(outfile, "    <frame frameNum=\"%d\" ", i);
        for (unsigned j = 0; j < fc->cnt; j++) {
            if (!frame_score_written(fc, j, i))
                continue;
            fprintf(outfile, "%s=\"",
                    vmaf_feature_name_alias(fc->feature_vector[j]->name));
            write_score(outfile, fc->feature_vector[j]->score[i].value);
            fputs("\" ", outfile);
        }
        fprintf(outfile, "/>\n");
    }
    fprintf(outfile, "  </frames>\n");

    fprintf(outfile, "  <pooled_metrics>\n");
    for (unsigned i = 0; i < fc->cnt; i++) {
        const char *feature_name = fc->feature_vector[i]->name;
        fprintf(outfile, "    <metric name=\"%s\" ",
                vmaf_feature_name_alias(feature_name));

        for (unsigned j = 1; j < VMAF_POOL_METHOD_NB; j++) {
            double score;
            int err = vmaf_feature_score_pooled(vmaf, feature_name, j, &score,
                                                0, pic_cnt - 1);
            if (err)
                continue;
            fprintf(outfile, "%s=\"", pool_method_name[j]);
            write_score(outfile, score);
            fputs("\" ", outfile);
        }
        fprintf(outfile, "/>\n");
    }
    fprintf(outfile, "  </pooled_metrics>\n");


    fprintf(outfile, "  <aggregate_metrics ");
    for (unsigned i = 0; i < fc->aggregate_vector.cnt; i++) {
        fprintf(outfile, "%s=\"",
                fc->aggregate_vector.metric[i].name);
        write_score(outfile, fc->aggregate_vector.metric[i].value);
        fputs("\" ", outfile);
    }
    fprintf(outfile, "/>\n");

    fprintf(outfile, "</VMAF>\n");

    return 0;
}

int vmaf_write_output_json(VmafContext *vmaf, VmafFeatureCollector *fc,
                           FILE *outfile, unsigned subsample, double fps,
                           unsigned pic_cnt)
{
    if (!vmaf) return -EINVAL;
    if (!fc) return -EINVAL;
    if (!outfile) return -EINVAL;

    fprintf(outfile, "{\n");
    fprintf(outfile, "  \"version\": \"%s\",\n", vmaf_version());
    switch(fpclassify(fps)) {
    case FP_NORMAL:
    case FP_ZERO:
    case FP_SUBNORMAL:
        fprintf(outfile, "  \"fps\": %.2f,\n", fps);
        break;
    case FP_INFINITE:
    case FP_NAN:
        fprintf(outfile, "  \"fps\": null,\n");
        break;
    }

    unsigned n_frames = 0;
    fprintf(outfile, "  \"frames\": [");
    for (unsigned i = 0 ; i < max_capacity(fc); i++) {
        if ((subsample > 1) && (i % subsample))
            continue;

        unsigned cnt = frame_written_count(fc, i);
        if (!cnt) continue;

        /* Separate frame objects by commas based on how many frames have
         * actually been emitted, not on the loop index: an empty leading
         * frame (sparse features) must not produce a leading comma. */
        fprintf(outfile, "%s", n_frames ? ",\n" : "\n");
        n_frames++;

        fprintf(outfile, "    {\n");
        fprintf(outfile, "      \"frameNum\": %d,\n", i);
        fprintf(outfile, "      \"metrics\": {\n");

        unsigned cnt2 = 0;
        for (unsigned j = 0; j < fc->cnt; j++) {
            if (!frame_score_written(fc, j, i))
                continue;
            cnt2++;
            fprintf(outfile, "        \"%s\": ",
                vmaf_feature_name_alias(fc->feature_vector[j]->name));
            write_json_score(outfile, fc->feature_vector[j]->score[i].value);
            fprintf(outfile, "%s\n", cnt2 < cnt ? "," : "");
        }
        fprintf(outfile, "      }\n");
        fprintf(outfile, "    }");
    }
    fprintf(outfile, "\n  ],\n");

    fprintf(outfile, "  \"pooled_metrics\": {");
    for (unsigned i = 0; i < fc->cnt; i++) {
        const char *feature_name = fc->feature_vector[i]->name;
        fprintf(outfile, "%s", i > 0 ? ",\n" : "\n");
        fprintf(outfile, "    \"%s\": {",
                vmaf_feature_name_alias(feature_name));
        unsigned n_methods = 0;
        for (unsigned j = 1; j < VMAF_POOL_METHOD_NB; j++) {
            double score;
            int err = vmaf_feature_score_pooled(vmaf, feature_name, j, &score,
                                                0, pic_cnt - 1);
            if (err)
                continue;
            fprintf(outfile, "%s", n_methods ? ",\n" : "\n");
            n_methods++;
            fprintf(outfile, "      \"%s\": ", pool_method_name[j]);
            write_json_score(outfile, score);
        }
        fprintf(outfile, "\n");
        fprintf(outfile, "    }");
    }
    fprintf(outfile, "\n  },\n");

    fprintf(outfile, "  \"aggregate_metrics\": {");
    for (unsigned i = 0; i < fc->aggregate_vector.cnt; i++) {
        fprintf(outfile, "\n    \"%s\": ",
                fc->aggregate_vector.metric[i].name);
        write_json_score(outfile, fc->aggregate_vector.metric[i].value);
        fprintf(outfile, "%s", i < fc->aggregate_vector.cnt - 1 ? "," : "");
    }
    fprintf(outfile, "\n  }\n");
    fprintf(outfile, "}\n");

    return 0;
}

int vmaf_write_output_csv(VmafFeatureCollector *fc, FILE *outfile,
                           unsigned subsample)
{
    if (!fc) return -EINVAL;
    if (!outfile) return -EINVAL;

    /* One column per registered metric, in collector (header) order. */
    fprintf(outfile, "Frame,");
    for (unsigned i = 0; i < fc->cnt; i++) {
        fprintf(outfile, "%s,",
                vmaf_feature_name_alias(fc->feature_vector[i]->name));
    }
    fprintf(outfile, "\n");

    for (unsigned i = 0 ; i < max_capacity(fc); i++) {
        if ((subsample > 1) && (i % subsample))
            continue;

        if (!frame_written_count(fc, i))
            continue;

        fprintf(outfile, "%d,", i);
        for (unsigned j = 0; j < fc->cnt; j++) {
            /* Emit one field per header column. A missing/sparse score is
             * written as an empty field so that later metrics keep their
             * column positions and downstream readers can join on the
             * header metric names. */
            if (frame_score_written(fc, j, i))
                write_score(outfile, fc->feature_vector[j]->score[i].value);
            fputc(',', outfile);
        }
        fprintf(outfile, "\n");
    }

    return 0;
}

int vmaf_write_output_sub(VmafFeatureCollector *fc, FILE *outfile,
                          unsigned subsample)
{
    if (!fc) return -EINVAL;
    if (!outfile) return -EINVAL;

    for (unsigned i = 0 ; i < max_capacity(fc); i++) {
        if ((subsample > 1) && (i % subsample))
            continue;

        if (!frame_written_count(fc, i))
            continue;

        fprintf(outfile, "{%d}{%d}frame: %d|", i, i + 1, i);
        for (unsigned j = 0; j < fc->cnt; j++) {
            if (!frame_score_written(fc, j, i))
                continue;
            fprintf(outfile, "%s: ",
                    vmaf_feature_name_alias(fc->feature_vector[j]->name));
            write_score(outfile, fc->feature_vector[j]->score[i].value);
            fputc('|', outfile);
        }
        fprintf(outfile, "\n");
    }

    return 0;
}
