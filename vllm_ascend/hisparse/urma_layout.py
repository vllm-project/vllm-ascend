# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Single-source binary packet layout for HiSparse URMA follower descriptors."""

from dataclasses import dataclass

MAX_BATCH = 65_536  # public DeviceCopy descriptor limit
PACKET_ALIGNMENT = 64
SRC_ITEMSIZE = 8  # int64 byte addresses
DST_ITEMSIZE = 8  # int64 byte addresses
SIZE_ITEMSIZE = 4  # int32 byte lengths
COUNT_ITEMSIZE = 4  # int32 per-batch used counts
NUM_FOLLOWERS = 3


@dataclass(frozen=True)
class UrmaPacketLayout:
    slots: int
    bins: int
    src_offset_bytes: int
    dst_offset_bytes: int
    sizes_offset_bytes: int
    counts_offset_bytes: int
    used_bytes: int
    aligned_stride_bytes: int

    @property
    def dst_offset_i64(self) -> int:
        return self.dst_offset_bytes // SRC_ITEMSIZE

    @property
    def sizes_offset_i32(self) -> int:
        return self.sizes_offset_bytes // SIZE_ITEMSIZE

    @property
    def counts_offset_i32(self) -> int:
        return self.counts_offset_bytes // COUNT_ITEMSIZE


def urma_packet_layout(slots: int) -> UrmaPacketLayout:
    """Derive column byte offsets, active byte span and 64-byte aligned packet stride."""
    if slots <= 0:
        raise ValueError("URMA descriptor packet must have positive slot count")
    bins = (slots + MAX_BATCH - 1) // MAX_BATCH
    src_offset = 0
    dst_offset = src_offset + slots * SRC_ITEMSIZE
    sizes_offset = dst_offset + slots * DST_ITEMSIZE
    counts_offset = sizes_offset + slots * SIZE_ITEMSIZE
    used_bytes = counts_offset + bins * COUNT_ITEMSIZE
    aligned_stride = (used_bytes + PACKET_ALIGNMENT - 1) // PACKET_ALIGNMENT * PACKET_ALIGNMENT
    return UrmaPacketLayout(
        slots=slots,
        bins=bins,
        src_offset_bytes=src_offset,
        dst_offset_bytes=dst_offset,
        sizes_offset_bytes=sizes_offset,
        counts_offset_bytes=counts_offset,
        used_bytes=used_bytes,
        aligned_stride_bytes=aligned_stride,
    )
