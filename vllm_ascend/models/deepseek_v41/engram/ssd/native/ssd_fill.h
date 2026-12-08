/* SPDX-License-Identifier: Apache-2.0 */
#ifndef ENGRAM_SSD_FILL_H
#define ENGRAM_SSD_FILL_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t code;
    char detail[256];
} ssdf_error;

/* Rows are global packed IDs. layer is the zero-based logical interval index.
 * On return all I/O has completed, or the reader has been permanently poisoned. */
int ssdf_fill_layer(void *handle, int layer, const uint64_t *ids, const int32_t *slots,
                    int64_t n, uint8_t *codes, uint8_t *scales, int64_t capacity,
                    double *wall_ms, ssdf_error *error);

#ifdef __cplusplus
}
#endif
#endif
