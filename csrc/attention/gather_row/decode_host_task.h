// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
//
// C ABI of the decode CPU gather shared library.
//
// The library is loaded through ctypes by vllm_ascend.hisparse.decode_host_task
// and links only libascendcl / libpthread / libstdc++: no torch, no torch_npu,
// no Python. Its ABI version 2 is self-contained.

#ifndef GATHER_ROW_DECODE_HOST_TASK_H
#define GATHER_ROW_DECODE_HOST_TASK_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GATHER_ROW_DECODE_HOST_TASK_ABI_VERSION 2

// enqueue()/run() result codes.
//
//   2  DONE: run() executed the CPU gather synchronously.
//   1  ARMED: the HOST task was recorded on the capturing copy stream.
//   0  NOT_CAPTURING: enqueue() found the stream is not capturing; run() executes it.
//  -1  GEOMETRY_REJECTED: layout/HMA/attention/row-size unsupported; nothing was
//                         recorded.
//  -2  BUDGET_REJECTED: not prepared, or rows/topk exceed the prepared capacity;
//                       nothing was recorded.
//  -3  CAPTURE_QUERY_FAILED: aclmdlRICaptureGetInfo failed or the capture was
//                            invalidated; the caller aborts the capture.
//  -4  REGISTER_FAILED: aclmdlRIDestroyRegisterCallback failed; nothing was
//                       recorded.
//  -5  LAUNCH_FAILED: aclrtLaunchHostFunc failed; the caller aborts the capture.
//  -6  DEVICE_MISMATCH: the current ACL device differs from the prepared target
//                       device (or could not be queried); nothing was recorded,
//                       or run() did not execute.
//  -7  CAPTURING: run() was called while the stream was capturing; use enqueue().
//  -8  RUN_FAILED: run() could not copy the plan or synchronize the current
//                  stream; no gather was executed.
#define GATHER_ROW_DECODE_HOST_TASK_STATUS_DONE 2
#define GATHER_ROW_DECODE_HOST_TASK_STATUS_ARMED 1
#define GATHER_ROW_DECODE_HOST_TASK_STATUS_NOT_CAPTURING 0
#define GATHER_ROW_DECODE_HOST_TASK_STATUS_GEOMETRY_REJECTED (-1)
#define GATHER_ROW_DECODE_HOST_TASK_STATUS_BUDGET_REJECTED (-2)
#define GATHER_ROW_DECODE_HOST_TASK_STATUS_CAPTURE_QUERY_FAILED (-3)
#define GATHER_ROW_DECODE_HOST_TASK_STATUS_REGISTER_FAILED (-4)
#define GATHER_ROW_DECODE_HOST_TASK_STATUS_LAUNCH_FAILED (-5)
#define GATHER_ROW_DECODE_HOST_TASK_STATUS_DEVICE_MISMATCH (-6)
#define GATHER_ROW_DECODE_HOST_TASK_STATUS_CAPTURING (-7)
#define GATHER_ROW_DECODE_HOST_TASK_STATUS_RUN_FAILED (-8)

// Fixed fields of the int64_t statistics array returned by
// gather_row_decode_host_task_stats(). Counters are cumulative since process
// start; resource fields (graphs_live, payloads_live, retired_payloads, arenas,
// pinned_bytes, in_flight) are current values summed over all devices.
enum GatherRowDecodeHostTaskStat {
    GATHER_ROW_DECODE_STAT_CALLBACKS = 0,
    GATHER_ROW_DECODE_STAT_EMPTY_CALLBACKS,
    GATHER_ROW_DECODE_STAT_GUARD_SKIPS,
    GATHER_ROW_DECODE_STAT_GUARD_QUERY_ERRORS,
    GATHER_ROW_DECODE_STAT_ERRORS,
    GATHER_ROW_DECODE_STAT_D2H_BYTES,
    GATHER_ROW_DECODE_STAT_H2D_BYTES,
    GATHER_ROW_DECODE_STAT_SEGMENTS,
    GATHER_ROW_DECODE_STAT_ACTIVE_PAIRS,
    GATHER_ROW_DECODE_STAT_MAX_ACTIVE_PAIRS,
    GATHER_ROW_DECODE_STAT_MAX_SEGMENTS,
    GATHER_ROW_DECODE_STAT_ENQUEUE_ARMED,
    GATHER_ROW_DECODE_STAT_ENQUEUE_NOT_CAPTURING,
    GATHER_ROW_DECODE_STAT_ENQUEUE_GEOMETRY_REJECTED,
    GATHER_ROW_DECODE_STAT_ENQUEUE_BUDGET_REJECTED,
    GATHER_ROW_DECODE_STAT_ENQUEUE_REGISTER_FAILED,
    GATHER_ROW_DECODE_STAT_ENQUEUE_LAUNCH_FAILED,
    GATHER_ROW_DECODE_STAT_ENQUEUE_CAPTURE_FAILED,
    GATHER_ROW_DECODE_STAT_GRAPHS_DESTROYED,
    GATHER_ROW_DECODE_STAT_GRAPHS_LIVE,
    GATHER_ROW_DECODE_STAT_PAYLOADS_LIVE,
    GATHER_ROW_DECODE_STAT_RETIRED_PAYLOADS,
    GATHER_ROW_DECODE_STAT_ARENAS,
    GATHER_ROW_DECODE_STAT_PINNED_BYTES,
    GATHER_ROW_DECODE_STAT_IN_FLIGHT,
    GATHER_ROW_DECODE_STAT_TOTAL_SUM_NS,
    GATHER_ROW_DECODE_STAT_TOTAL_MAX_NS,
    GATHER_ROW_DECODE_STAT_D2H_SUM_NS,
    GATHER_ROW_DECODE_STAT_D2H_MAX_NS,
    GATHER_ROW_DECODE_STAT_PACK_SUM_NS,
    GATHER_ROW_DECODE_STAT_PACK_MAX_NS,
    GATHER_ROW_DECODE_STAT_SUBMIT_SUM_NS,
    GATHER_ROW_DECODE_STAT_SUBMIT_MAX_NS,
    GATHER_ROW_DECODE_STAT_SYNC_SUM_NS,
    GATHER_ROW_DECODE_STAT_SYNC_MAX_NS,
    // Captured value-wait handshake: signals issued by callbacks (non-empty +
    // empty plans) and payloads whose capture stream accepted the value wait.
    GATHER_ROW_DECODE_STAT_HANDSHAKE_SIGNALS,
    GATHER_ROW_DECODE_STAT_ENQUEUE_HANDSHAKE,
    GATHER_ROW_DECODE_STAT_ENQUEUE_DEVICE_MISMATCH,
    // Staging batch H2D: successful aclrtMemcpyBatchAsync calls and per-flush
    // fallbacks to the per-segment aclrtMemcpyAsync loop (batch API rejected).
    GATHER_ROW_DECODE_STAT_BATCH_H2D,
    GATHER_ROW_DECODE_STAT_BATCH_FALLBACKS,
    GATHER_ROW_DECODE_STAT_HIST_TOTAL,
    GATHER_ROW_DECODE_STAT_HIST_D2H = GATHER_ROW_DECODE_STAT_HIST_TOTAL + 32,
    GATHER_ROW_DECODE_STAT_HIST_PACK = GATHER_ROW_DECODE_STAT_HIST_D2H + 32,
    GATHER_ROW_DECODE_STAT_HIST_SUBMIT = GATHER_ROW_DECODE_STAT_HIST_PACK + 32,
    GATHER_ROW_DECODE_STAT_HIST_SYNC = GATHER_ROW_DECODE_STAT_HIST_SUBMIT + 32,
    GATHER_ROW_DECODE_STAT_HIST_SEGMENTS = GATHER_ROW_DECODE_STAT_HIST_SYNC + 32,
    GATHER_ROW_DECODE_STAT_FIELD_COUNT = GATHER_ROW_DECODE_STAT_HIST_SEGMENTS + 32,
};

// Returns GATHER_ROW_DECODE_HOST_TASK_ABI_VERSION.
int gather_row_decode_host_task_abi_version(void);

// Returns GATHER_ROW_DECODE_STAT_FIELD_COUNT (layout discovery for ctypes).
int gather_row_decode_host_task_stat_field_count(void);

// Allocates the per-device arenas, pinned staging and DMA streams before graph
// capture. `device_id` is the target torch device index (== ACL logical device
// id within the visible-device set); every allocation and the callback use that
// target device, and enqueue rejects a different current ACL device with
// DEVICE_MISMATCH instead of silently overriding it. `max_rows`
// and `max_topk` are monotonic maxima: a smaller request is a no-op, a larger
// one is only accepted when no graph is live. `timeout_ms` 0 selects the default
// (5000 ms). Returns 1 when ready, 0 when unsupported/refused, negative on
// invalid arguments.
int gather_row_decode_host_task_prepare(int device_id, int64_t max_rows, int64_t max_topk, int32_t timeout_ms);

// Records one HOST task for a decode _swap_rows call when `stream` is capturing.
//
// `stream` is the raw aclrtStream handle of the current copy stream. The
// function is authoritative about capture: it queries
// aclmdlRICaptureGetInfo(stream) and only records when ACTIVE with a modelRI.
// All geometry/HMA/attention checks happen here, before any graph registration
// or launch, so a rejected call never leaves a partial task behind. Returns one
// of the GATHER_ROW_DECODE_HOST_TASK_STATUS_* codes.
int gather_row_decode_host_task_enqueue(void *stream, int device_id, uint64_t host_ptr, uint64_t hot_ptr,
                                        uint64_t source_ptr, uint64_t destination_ptr, uint64_t counts_ptr,
                                        int64_t rows, int64_t topk, int64_t row_bytes, int64_t hot_block,
                                        int64_t hot_stride_bytes, int64_t hot_rows, int64_t host_rows,
                                        int64_t hot_bytes, int64_t attention_block_stride);

// Runs the same CPU gather synchronously on a non-capturing stream.
//
// The plan is copied to the pinned mirror on `stream` and synchronized, then
// the CPU packs the rows and submits the H2D copies on the arena DMA stream;
// the function waits for that DMA stream before returning so the next op on the
// caller's stream sees the hot-cache writes. Used for eager decode and warmup.
// Returns STATUS_DONE on success, STATUS_CAPTURING when the stream is capturing
// (use enqueue()), or one of the negative status codes above.
int gather_row_decode_host_task_run(void *stream, int device_id, uint64_t host_ptr, uint64_t hot_ptr,
                                    uint64_t source_ptr, uint64_t destination_ptr, uint64_t counts_ptr,
                                    int64_t rows, int64_t topk, int64_t row_bytes, int64_t hot_block,
                                    int64_t hot_stride_bytes, int64_t hot_rows, int64_t host_rows,
                                    int64_t hot_bytes, int64_t attention_block_stride);

// Fills `out` with GATHER_ROW_DECODE_STAT_FIELD_COUNT int64 values and returns
// the number of fields written, or a negative value when `capacity` is too small.
int gather_row_decode_host_task_stats(int64_t *out, int64_t capacity);

// Fills `out` with [num_graphs, model_ri_0, payloads_0, model_ri_1, ...] for
// live graphs and returns the number of entries written, or negative when
// `capacity` is too small.
int gather_row_decode_host_task_graph_info(int64_t *out, int64_t capacity);

// Fills a 32-entry array with the count of each aclmdlRITaskType over all live
// graphs (ACL_MODEL_RI_TASK_HOST == 11) and returns the total task count, or a
// negative value on error. Diagnostic/verification only: the caller must not
// replay or destroy graphs concurrently with this query.
int gather_row_decode_host_task_task_types(int64_t *out, int64_t capacity);

// Releases all arenas/pinned buffers/DMA streams once no graph is live and no
// callback is in flight. This also drains every DMA stream before freeing
// staging/payload mirrors. Returns 1 when released (or already empty), 0 when
// refused because a graph is still live or a callback is running, -1 when a DMA
// stream failed to synchronize (nothing is freed). Call after the graphs are
// destroyed; payloads of destroyed graphs are kept until this call.
int gather_row_decode_host_task_release_all(void);

// Synchronizes every DMA stream (waits for in-flight H2D work) after the caller
// has drained the device. Returns 1 when synced and no callback is in flight, 0
// when a callback is still running, -1 when a DMA stream failed to synchronize.
int gather_row_decode_host_task_quiesce(void);

// Test hook: 0 disables, 1..4 inject a fatal error at the D2H/build/pack/H2D
// stages (1 = host mirror read, 2 = build, 3 = pack, 4 = H2D submit). The
// callback exits the process with code 1. Returns the previous value. Not used
// by production callers.
int gather_row_decode_host_task_debug_fail_stage(int stage);

#ifdef __cplusplus
}
#endif

#endif  // GATHER_ROW_DECODE_HOST_TASK_H
