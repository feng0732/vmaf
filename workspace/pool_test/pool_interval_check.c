/*
 * pool_interval_check.c - exercise vmaf interval pooling with subsampling.
 *
 * Drives the real libvmaf pipeline on raw YUV420p frames with
 * VmafConfiguration.n_subsample = 3, then reports the API return values for
 * model predictions (vmaf_score_pooled) and a feature score
 * (vmaf_feature_score_pooled) over arbitrary intervals. The same context also
 * writes a JSON quality log, so a checker can verify that the interface
 * return values and the log's pooled_metrics agree and that empty windows are
 * reported as errors.
 *
 * Usage: pool_interval_check <ref.yuv> <dist.yuv> <model.json> <out.json>
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

#include "libvmaf/libvmaf.h"
#include "libvmaf/picture.h"
#include "libvmaf/model.h"

#define W 160u
#define H 120u
#define NFRAMES 12u
#define SUBSAMPLE 3u

static unsigned char *read_file(const char *path, size_t *out_len)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno));
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "short read on %s\n", path);
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

/* Copy one raw YUV420p frame (tightly packed) into a VmafPicture whose
 * planes may have aligned strides. */
static int fill_picture(VmafPicture *pic, const unsigned char *frame)
{
    const unsigned y_sz = W * H;
    const unsigned c_w = W / 2, c_h = H / 2;
    const unsigned c_sz = c_w * c_h;

    for (unsigned r = 0; r < H; r++)
        memcpy((unsigned char *)pic->data[0] + (size_t)r * pic->stride[0],
               frame + (size_t)r * W, W);
    for (unsigned r = 0; r < c_h; r++)
        memcpy((unsigned char *)pic->data[1] + (size_t)r * pic->stride[1],
               frame + y_sz + (size_t)r * c_w, c_w);
    for (unsigned r = 0; r < c_h; r++)
        memcpy((unsigned char *)pic->data[2] + (size_t)r * pic->stride[2],
               frame + y_sz + c_sz + (size_t)r * c_w, c_w);
    return 0;
}

static void check_model_interval(VmafContext *vmaf, VmafModel *model,
                                 const char *name, unsigned lo, unsigned hi,
                                 enum VmafPoolingMethod method)
{
    double score = -12345.0;
    int err = vmaf_score_pooled(vmaf, model, method, &score, lo, hi);
    printf("CHECK|model|%s|%u|%u|%d|%d|%.12f\n",
           name, lo, hi, (int)method, err, score);
}

static void check_feature_interval(VmafContext *vmaf, const char *feature,
                                  const char *name, unsigned lo, unsigned hi,
                                  enum VmafPoolingMethod method)
{
    double score = -12345.0;
    int err = vmaf_feature_score_pooled(vmaf, feature, method, &score,
                                        lo, hi);
    printf("CHECK|feature|%s|%s|%u|%u|%d|%d|%.12f\n",
           feature, name, lo, hi, (int)method, err, score);
}

int main(int argc, char **argv)
{
    if (argc != 5) {
        fprintf(stderr, "usage: %s <ref.yuv> <dist.yuv> <model.json> <out.json>\n",
                argv[0]);
        return 2;
    }
    const char *ref_path = argv[1];
    const char *dist_path = argv[2];
    const char *model_path = argv[3];
    const char *out_path = argv[4];

    const size_t frame_sz = W * H * 3 / 2;
    size_t ref_len = 0, dist_len = 0;
    unsigned char *ref_buf = read_file(ref_path, &ref_len);
    unsigned char *dist_buf = read_file(dist_path, &dist_len);
    if (!ref_buf || !dist_buf)
        return 1;
    if (ref_len < frame_sz * NFRAMES || dist_len < frame_sz * NFRAMES) {
        fprintf(stderr, "input too small: ref=%zu dist=%zu expected=%zu\n",
                ref_len, dist_len, frame_sz * NFRAMES);
        return 1;
    }

    VmafConfiguration cfg = {
        .log_level = VMAF_LOG_LEVEL_ERROR,
        .n_threads = 0,
        .n_subsample = SUBSAMPLE,
    };
    VmafContext *vmaf = NULL;
    int err = vmaf_init(&vmaf, cfg);
    if (err) {
        fprintf(stderr, "vmaf_init failed: %d\n", err);
        return 1;
    }

    VmafModelConfig model_cfg = { 0 };
    VmafModel *model = NULL;
    err = vmaf_model_load_from_path(&model, &model_cfg, model_path);
    if (err) {
        fprintf(stderr, "model load failed: %d (%s)\n", err, model_path);
        return 1;
    }
    err = vmaf_use_features_from_model(vmaf, model);
    if (err) {
        fprintf(stderr, "vmaf_use_features_from_model failed: %d\n", err);
        return 1;
    }

    for (unsigned i = 0; i < NFRAMES; i++) {
        VmafPicture ref_pic, dist_pic;
        err = vmaf_picture_alloc(&ref_pic, VMAF_PIX_FMT_YUV420P, 8, W, H);
        if (err) return 1;
        err = vmaf_picture_alloc(&dist_pic, VMAF_PIX_FMT_YUV420P, 8, W, H);
        if (err) return 1;
        fill_picture(&ref_pic, ref_buf + (size_t)i * frame_sz);
        fill_picture(&dist_pic, dist_buf + (size_t)i * frame_sz);
        err = vmaf_read_pictures(vmaf, &ref_pic, &dist_pic, i);
        if (err) {
            fprintf(stderr, "vmaf_read_pictures at %u failed: %d\n", i, err);
            return 1;
        }
        /* vmaf_read_pictures unrefs the pictures on the synchronous path. */
    }

    err = vmaf_read_pictures(vmaf, NULL, NULL, 0);
    if (err) {
        fprintf(stderr, "flush failed: %d\n", err);
        return 1;
    }

    /* Full interval: API values must equal the JSON log pooled_metrics. */
    check_model_interval(vmaf, model, "full_mean", 0, NFRAMES - 1,
                         VMAF_POOL_METHOD_MEAN);
    check_model_interval(vmaf, model, "full_min", 0, NFRAMES - 1,
                         VMAF_POOL_METHOD_MIN);
    check_model_interval(vmaf, model, "full_max", 0, NFRAMES - 1,
                         VMAF_POOL_METHOD_MAX);
    check_model_interval(vmaf, model, "full_hmean", 0, NFRAMES - 1,
                         VMAF_POOL_METHOD_HARMONIC_MEAN);

    /* Off-grid intervals whose only sampled frame is index 3 / 9 / 6,9. */
    check_model_interval(vmaf, model, "lo1_hi4_mean", 1, 4,
                         VMAF_POOL_METHOD_MEAN);
    check_model_interval(vmaf, model, "lo1_hi4_min", 1, 4,
                         VMAF_POOL_METHOD_MIN);
    check_model_interval(vmaf, model, "lo1_hi4_max", 1, 4,
                         VMAF_POOL_METHOD_MAX);
    check_model_interval(vmaf, model, "lo7_hi11_mean", 7, 11,
                         VMAF_POOL_METHOD_MEAN);
    check_model_interval(vmaf, model, "lo6_hi9_mean", 6, 9,
                         VMAF_POOL_METHOD_MEAN);
    check_model_interval(vmaf, model, "lo6_hi9_min", 6, 9,
                         VMAF_POOL_METHOD_MIN);
    check_model_interval(vmaf, model, "lo6_hi9_max", 6, 9,
                         VMAF_POOL_METHOD_MAX);

    /* Windows containing no sampling-grid frame: must report failure. */
    check_model_interval(vmaf, model, "empty_1_2_mean", 1, 2,
                         VMAF_POOL_METHOD_MEAN);
    check_model_interval(vmaf, model, "empty_4_5_min", 4, 5,
                         VMAF_POOL_METHOD_MIN);

    /* Feature scores go through the same pooling entry point. */
    check_feature_interval(vmaf, "VMAF_integer_feature_adm2_score", "adm2_full_mean", 0,
                           NFRAMES - 1, VMAF_POOL_METHOD_MEAN);
    check_feature_interval(vmaf, "VMAF_integer_feature_adm2_score", "adm2_full_min", 0,
                           NFRAMES - 1, VMAF_POOL_METHOD_MIN);
    check_feature_interval(vmaf, "VMAF_integer_feature_adm2_score", "adm2_full_max", 0,
                           NFRAMES - 1, VMAF_POOL_METHOD_MAX);
    check_feature_interval(vmaf, "VMAF_integer_feature_adm2_score", "adm2_offgrid_1_4", 1, 4,
                           VMAF_POOL_METHOD_MEAN);
    check_feature_interval(vmaf, "VMAF_integer_feature_adm2_score", "adm2_empty_1_2", 1, 2,
                           VMAF_POOL_METHOD_MEAN);

    err = vmaf_write_output(vmaf, out_path, VMAF_OUTPUT_FORMAT_JSON);
    if (err) {
        fprintf(stderr, "vmaf_write_output failed: %d\n", err);
        return 1;
    }
    printf("HARNESS_DONE|%s\n", out_path);

    vmaf_model_destroy(model);
    vmaf_close(vmaf);
    free(ref_buf);
    free(dist_buf);
    return 0;
}
