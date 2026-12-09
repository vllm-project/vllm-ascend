# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 P(BF16)/D(TQ4) pull staging.

The D worker pulls BF16 pages from the P worker, converts the long-KV
plane into 258-byte TurboQuant rows with the same quantizer the single-node
lane uses, and writes the remaining planes byte-for-byte into its own page.
"""

import torch
from vllm.logger import logger

from vllm_ascend.core.kv_cache_interface import AscendSlidingWindowMLASpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import (
    as_kv_cache_tensors,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant import (
    HEAD_DIM,
    SLOT_BYTES,
    TURBOQUANT_CACHE_DTYPE,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.latent import (
    TurboQuantLatent,
)


def collect_page_planes(kv_cache_config, pages):
    """Return ``[{layer: [offset_bytes, length_bytes]}]`` for each page."""
    spec_of = {}
    for group in kv_cache_config.kv_cache_groups:
        spec = getattr(group, "kv_cache_spec", None)
        inner = getattr(spec, "kv_cache_specs", None)
        if inner:
            spec_of.update(inner)
        elif spec is not None:
            for name in group.layer_names:
                spec_of[name] = spec
    out = []
    for page in pages:
        planes = {}
        for name, off in page.placements:
            spec = spec_of.get(name)
            length = getattr(spec, "unpadded_page_size_bytes", 0) or 0
            planes[name] = [int(off), int(length)]
        out.append(planes)
    return out


def _is_tq4(spec):
    return (
        getattr(spec, "cache_dtype_str", None) == TURBOQUANT_CACHE_DTYPE
        and int(getattr(spec, "head_size", 0) or 0) == SLOT_BYTES
    )


def _rows(spec):
    block = int(getattr(spec, "block_size", 0) or 0)
    tps = int(getattr(spec, "tokens_per_state", 1) or 1)
    return block // tps


class TQ4PullConverter:
    """Chunked staging buffer that converts BF16 long-KV planes to TQ4 rows."""

    # Widest V4.1 source plane seen at ratio 1: 128 rows * 512 * 2B = 131072B,
    # plus the index plane for the same page (16640B) when they share a page.
    MAX_SOURCE_PLANE = 160 * 1024

    def __init__(self, kv_cache_config, kv_caches, page_planes, device, chunk=64):
        self.kv_cache_config = kv_cache_config
        self.kv_caches = kv_caches
        self.page_planes = page_planes
        self.device = device
        self.spec_of = {}
        for group in kv_cache_config.kv_cache_groups:
            spec = getattr(group, "kv_cache_spec", None)
            inner = getattr(spec, "kv_cache_specs", None)
            if inner:
                self.spec_of.update(inner)
            elif spec is not None:
                for name in group.layer_names:
                    self.spec_of[name] = spec

        self.local = {}
        for pi, planes in enumerate(page_planes):
            for name, (off, length) in planes.items():
                self.local[name] = (pi, int(off), int(length))
        self.tq4_names = {name for name in self.local if _is_tq4(self.spec_of.get(name))}
        self.enabled = bool(self.tq4_names)
        # The TQ4 consumer rotates q before the operator, so the producer's
        # SWA plane must be rotated on pull. The producer itself keeps its
        # local SWA plane in the original basis (see AscendDSAV41Impl).
        self.swa_names = {
            name
            for name in self.local
            if isinstance(self.spec_of.get(name), AscendSlidingWindowMLASpec)
            and getattr(self.spec_of.get(name), "cache_dtype_str", None) == "bfloat16"
            and int(getattr(self.spec_of.get(name), "head_size", 0) or 0) == HEAD_DIM
        }

        self.chunk = max(1, int(chunk))
        if self.enabled:
            self.staging = torch.empty(
                self.chunk * self.MAX_SOURCE_PLANE, dtype=torch.uint8, device=device
            )
            self.staging_address = self.staging.data_ptr()
            self.quantizer = TurboQuantLatent(legacy_hadamard=True)
        else:
            self.staging = None
            self.staging_address = 0
            self.quantizer = None
        self._logged = False

    def register_extra(self, ptrs, lengths):
        if self.enabled:
            ptrs.append(self.staging.data_ptr())
            lengths.append(self.staging.numel())

    def applies(self, remote_page_planes):
        if not self.enabled or not remote_page_planes:
            return False
        # Any TQ4 layer routes through the converter so a source-plane mismatch
        # is a hard error in ``transfer`` instead of silently falling back to a
        # byte-for-byte copy into a TQ4 destination.
        return any(name in self.tq4_names for planes in remote_page_planes for name in planes)

    def _drain_staging(self):
        """Wait for the previous conversion before overwriting staging.

        ``compress`` and ``dst.copy_`` are enqueued on the current NPU stream;
        the next chunk's DMA writes the same staging buffer. The transfer
        engine's sync read only waits for the DMA, not for the compute stream.
        """
        if getattr(self.device, "type", None) == "npu":
            torch.npu.current_stream().synchronize()

    # -- conversion -----------------------------------------------------
    def transfer(
        self,
        engine,
        session_id,
        remote_addrs,
        remote_page_planes,
        remote_strides,
        local_addrs,
        local_strides,
        pairs_by_layer,
    ):
        """Pull the requested layers; returns the number of converted layers.

        ``pairs_by_layer`` is ``[(layer_name, [(remote_block, local_block), ...])]``.
        """
        remote = {}
        for pi, planes in enumerate(remote_page_planes):
            for name, (off, length) in planes.items():
                remote[name] = (pi, int(off), int(length))
        if not self._logged and remote_page_planes:
            logger.info("[DS41_TQ4_PD] remote_page0=%s", remote_page_planes[0])

        verbatim_buffers, verbatim_peers, verbatim_lengths = [], [], []
        tq4_jobs = []
        swa_jobs = []
        swa_seen = set()
        for name, pairs in pairs_by_layer:
            if not pairs:
                continue
            local = self.local.get(name)
            peer = remote.get(name)
            if local is None or peer is None:
                continue
            d_pi, d_off, d_len = local
            p_pi, p_off, p_len = peer
            spec = self.spec_of.get(name)
            tq4 = name in self.tq4_names
            if tq4:
                expected = _rows(spec) * HEAD_DIM * 2
                if p_len != expected:
                    raise ValueError(
                        f"DS41 TQ4 source plane mismatch for {name}: {p_len} != {expected}"
                    )
                tq4_jobs.append((name, spec, pairs, p_pi, p_off, p_len, d_pi, d_off))
                continue
            if name in self.swa_names:
                rows = p_len // (HEAD_DIM * 2)
                if rows <= 0 or rows * HEAD_DIM * 2 != p_len:
                    raise ValueError(
                        f"DS41 SWA source plane mismatch for {name}: "
                        f"{p_len} is not a whole BF16 row"
                    )
                if d_len and d_len != p_len:
                    raise ValueError(
                        f"DS41 SWA destination plane mismatch for {name}: {d_len} != {p_len}"
                    )
                key = (p_pi, p_off, p_len, d_pi, d_off)
                if key in swa_seen:
                    # Multiple layer names can alias the same physical SWA
                    # page; rotating it twice would apply R twice.
                    continue
                swa_seen.add(key)
                swa_jobs.append((name, pairs, p_pi, p_off, p_len, d_pi, d_off, rows))
                continue
            if isinstance(spec, AscendSlidingWindowMLASpec):
                raise ValueError(
                    f"DS41 SWA plane {name} is not a supported BF16/{HEAD_DIM} layout"
                )
            length = min(p_len, d_len) if d_len else p_len
            if length <= 0:
                continue
            for remote_block, local_block in pairs:
                verbatim_buffers.append(local_addrs[d_pi] + local_block * local_strides[d_pi] + d_off)
                verbatim_peers.append(remote_addrs[p_pi] + remote_block * remote_strides[p_pi] + p_off)
                verbatim_lengths.append(length)

        if verbatim_buffers:
            ret = engine.batch_transfer_sync_read(
                session_id, verbatim_buffers, verbatim_peers, verbatim_lengths
            )
            if ret < 0:
                raise RuntimeError(f"Mooncake staging (verbatim) failed, ret: {ret}")

        converted = 0
        for job in tq4_jobs:
            self._convert_layer(engine, session_id, remote_addrs, remote_strides,
                                local_addrs, local_strides, *job)
            converted += 1
        for job in swa_jobs:
            self._rotate_swa_layer(engine, session_id, remote_addrs, remote_strides,
                                   local_addrs, local_strides, *job)
            converted += 1

        if converted:
            # The last chunk's compress/copy is still on the compute stream.
            # Do not return until the destination pages are materialized.
            self._drain_staging()

        if converted and not self._logged:
            self._logged = True
            logger.info(
                "[DS41_TQ4_PD] converted %d DS41 layer planes (TQ4 + rotated SWA) with chunk=%d",
                converted,
                self.chunk,
            )
        return converted

    def _convert_layer(
        self,
        engine,
        session_id,
        remote_addrs,
        remote_strides,
        local_addrs,
        local_strides,
        name,
        spec,
        pairs,
        p_pi,
        p_off,
        p_len,
        d_pi,
        d_off,
    ):
        rows = _rows(spec)
        if p_len > self.MAX_SOURCE_PLANE:
            raise ValueError(
                f"DS41 TQ4 staging source plane too wide: {p_len} > {self.MAX_SOURCE_PLANE}"
            )
        tensor = as_kv_cache_tensors(self.kv_caches[name])[0]
        storage = tensor.untyped_storage()
        storage_base = storage.data_ptr()
        elem = tensor.element_size()

        for start in range(0, len(pairs), self.chunk):
            self._drain_staging()
            chunk = pairs[start : start + self.chunk]
            buffers, peers, lengths = [], [], []
            for j, (remote_block, _local_block) in enumerate(chunk):
                buffers.append(self.staging_address + j * p_len)
                peers.append(remote_addrs[p_pi] + remote_block * remote_strides[p_pi] + p_off)
                lengths.append(p_len)
            ret = engine.batch_transfer_sync_read(session_id, buffers, peers, lengths)
            if ret < 0:
                raise RuntimeError(f"Mooncake staging (TQ4 pull) failed for {name}, ret: {ret}")

            count = len(chunk)
            latent = self.staging[: count * p_len].view(torch.bfloat16).view(count * rows, HEAD_DIM)
            packed = self.quantizer.compress(latent)
            packed = packed.view(torch.uint8).reshape(count, rows, SLOT_BYTES)

            for j, (_remote_block, local_block) in enumerate(chunk):
                addr = local_addrs[d_pi] + local_block * local_strides[d_pi] + d_off
                storage_offset = (addr - storage_base) // elem
                dst = torch.as_strided(
                    tensor, (rows, SLOT_BYTES), (SLOT_BYTES, 1),
                    storage_offset=storage_offset,
                )
                dst.copy_(packed[j])

    def _rotate_swa_layer(
        self,
        engine,
        session_id,
        remote_addrs,
        remote_strides,
        local_addrs,
        local_strides,
        name,
        pairs,
        p_pi,
        p_off,
        p_len,
        d_pi,
        d_off,
        rows,
    ):
        """Pull a BF16 SWA plane and rotate its rows on the decode side.

        The producer keeps its local SWA cache unrotated so its own prefill
        attention stays in the same basis as q and the long-KV BF16 plane.
        The TQ4 consumer rotates q, so the transferred SWA rows are rotated
        here, before they land in the decode-side SWA cache.
        """
        if p_len > self.MAX_SOURCE_PLANE:
            raise ValueError(
                f"DS41 SWA staging source plane too wide: {p_len} > {self.MAX_SOURCE_PLANE}"
            )
        if self.quantizer is None:
            raise RuntimeError("DS41 SWA rotation requires the TQ4 converter quantizer")
        tensor = as_kv_cache_tensors(self.kv_caches[name])[0]
        storage = tensor.untyped_storage()
        storage_base = storage.data_ptr()
        elem = tensor.element_size()
        row_stride = int(tensor.stride(1)) if tensor.dim() >= 3 else HEAD_DIM

        for start in range(0, len(pairs), self.chunk):
            self._drain_staging()
            chunk = pairs[start : start + self.chunk]
            buffers, peers, lengths = [], [], []
            for j, (remote_block, _local_block) in enumerate(chunk):
                buffers.append(self.staging_address + j * p_len)
                peers.append(remote_addrs[p_pi] + remote_block * remote_strides[p_pi] + p_off)
                lengths.append(p_len)
            ret = engine.batch_transfer_sync_read(session_id, buffers, peers, lengths)
            if ret < 0:
                raise RuntimeError(f"Mooncake staging (SWA pull) failed for {name}, ret: {ret}")

            count = len(chunk)
            latent = self.staging[: count * p_len].view(torch.bfloat16).view(count * rows, HEAD_DIM)
            rotated = self.quantizer.forward(latent).view(count, rows, HEAD_DIM)
            for j, (_remote_block, local_block) in enumerate(chunk):
                addr = local_addrs[d_pi] + local_block * local_strides[d_pi] + d_off
                storage_offset = (addr - storage_base) // elem
                dst = torch.as_strided(
                    tensor, (rows, HEAD_DIM), (row_stride, 1),
                    storage_offset=storage_offset,
                )
                dst.copy_(rotated[j])
