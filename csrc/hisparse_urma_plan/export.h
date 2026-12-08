// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
// rows and topk are positive and fit int32_t. Zero means invalid shape/size.
uint64_t a5_plan_mailbox_bytes(uint32_t rows, uint32_t topk);

// All input pointers reference contiguous NPU int32 storage. mapped_host is the
// 64-byte-aligned, device-visible alias of registered Host storage. Pass the
// actual byte capacity and a live ACL stream. The caller pins all allocation
// addresses for the lifetime of any captured graph.
//
// Compact mailbox, in int32 elements: counts at 0, source at round16(rows),
// destination at round16(rows) + rows * round16(topk). Source and destination
// have row pitch round16(topk), original signed IDs, and only [0,count) valid.
// count=clamp(input_count,0,topk). Other words can contain past generations.
int a5_export_compact_plan(void* stream, void* source, void* destination,
                           void* counts, void* mapped_host, uint64_t mailbox_bytes,
                           uint32_t rows, uint32_t topk);

struct UrmaLayerLayout {
    uint64_t host_base;
    uint64_t hot_base;
    uint64_t host_rows;
    uint64_t hot_rows;
    uint64_t hot_stride;
    uint32_t width;
    uint32_t page;
};

// bank contains 3 * lanes packets in [layer][lane] order, each packet_stride bytes.
// Within a packet the columns are uint64 src[slots], uint64 dst[slots],
// uint32 len[slots], and one uint32 count per 65536 records.
int a5_build_urma_descriptors_lanes(void* stream, void* source, void* destination, void* counts, void* bank,
                                    uint32_t rows, uint32_t topk, uint32_t slots, uint32_t lanes,
                                    uint64_t packet_stride, uint64_t zero_base, const struct UrmaLayerLayout* layouts);

// The launch returns submission status. Order Host access after a
// completion event and wait for the Host reader before reusing the mailbox.

// CPU-side descriptor construction. words holds a completed compact mailbox of
// a5_plan_mailbox_bytes(rows, topk) bytes. UINTPTR_MAX denotes a pinned zero row
// of width bytes. Offsets are relative to each follower's real source and Hot
// bases; the shape/page stride must be identical to reuse the output.
// Status: 0 success, 1 invalid input, 2 capacity, 3 conflicting copies to one
// Hot row, 4 scratch allocation failed. Only use descriptors on success.
int a5_build_spans(const int32_t* words, uint32_t rows, uint32_t topk,
                   uint64_t host_rows, uint64_t hot_rows, uint32_t width,
                   uint32_t page, uint64_t stride, uintptr_t* src_offsets,
                   uintptr_t* dst_offsets, size_t* sizes, size_t capacity,
                   size_t* span_count);
#ifdef __cplusplus
}
#endif
