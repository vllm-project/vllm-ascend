# SPDX-License-Identifier: Apache-2.0
"""Request-scoped import of complete Qwen4 DFlash context on a PD consumer."""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm_ascend.models.qwen4_exp.dflash_aux import fetch_aux_objects, project_complete_aux_tail

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.dflash_aux_protocol import DFlashAuxTransfer


@dataclass
class _PendingTail:
    request_id: str
    transfer: "DFlashAuxTransfer"
    ready: bool = False
    failed: bool = False


class DFlashAuxConsumer:
    """Descriptors are pending until native reads, projection and an event finish.

    add_request never accesses the device: the runner has not zeroed newly
    allocated private blocks yet. import_batch is called only by real propose,
    after runner state updates/zeroing and the target forward on the same stream.
    A slot reassignment invalidates its old incarnation even if validation fails.
    """

    def __init__(self, config, store, *, parse_transfer, read_manifest, event_factory):
        self.config = config
        self.schema = config.schema()
        self.store = store
        self.parse_transfer = parse_transfer
        self.read_manifest = read_manifest
        self.event_factory = event_factory
        self.pending: dict[int, _PendingTail] = {}
        self._import_suspended = False

    @contextmanager
    def suspend_import(self):
        """Retain strict real-request binding outside owner-controlled warmup."""
        previous = self._import_suspended
        self._import_suspended = True
        try:
            yield
        finally:
            self._import_suspended = previous

    def add_request(self, index, data):
        if self._import_suspended:
            return
        self.pending.pop(index, None)
        transfer = self.parse_transfer(data, role="consumer")
        if transfer is None:
            raise ValueError("Qwen4 DFlash PD requires a complete auxiliary transfer descriptor")
        if transfer.schema != self.schema:
            raise ValueError("Qwen4 DFlash auxiliary transfer schema does not match the configured draft")
        prompt = data.prompt_token_ids
        if prompt is None or transfer.endpoint != len(prompt) - 1 or transfer.endpoint <= 0:
            raise ValueError("Qwen4 DFlash auxiliary transfer requires a positive original prompt endpoint")
        self.pending[index] = _PendingTail(data.req_id, transfer)

    def finish(self, request_ids):
        finished = set(request_ids)
        self.pending = {index: value for index, value in self.pending.items() if value.request_id not in finished}

    def reset(self):
        self.pending.clear()

    def import_batch(self, speculator, batch):
        """Import before draft context preparation; failure never becomes cold-ready."""
        if self._import_suspended:
            return
        if speculator.block_tables.cp_size != 1:
            raise ValueError("Qwen4 DFlash auxiliary import currently requires unsharded private context slots")
        work = []
        for row, request_id in enumerate(batch.req_ids[: batch.num_reqs]):
            index = int(batch.idx_mapping_np[row])
            state = self.pending.get(index)
            if state is None or state.request_id != request_id:
                raise ValueError("Qwen4 DFlash auxiliary request-state slot has no matching incarnation")
            if state.failed:
                raise ValueError("Qwen4 DFlash auxiliary import previously failed for this incarnation")
            if state.ready:
                continue
            if int(batch.num_computed_tokens_np[row]) != state.transfer.endpoint:
                raise ValueError("Qwen4 DFlash auxiliary import must precede the original held-token replay")
            slots = private_context_slots(speculator, row, state.transfer.endpoint, self.schema.window)
            work.append((state, slots))
        # Validate all current imports before any projector mutates private KV.
        # Check each group independently: different groups may share block ids.
        import torch

        for offset, (_, slots) in enumerate(work):
            for _, previous in work[:offset]:
                if len(slots) != len(previous):
                    raise ValueError("DFlash auxiliary per-group slot mappings changed within one batch")
                if any(torch.isin(left, right).any() for left, right in zip(slots, previous)):
                    raise ValueError("DFlash auxiliary requests alias private context slots")
        for state, group_slots in work:
            state.failed = True
            transfer = state.transfer
            descriptors = self.read_manifest(self.store, transfer, timeout_s=self.config.timeout_s)
            chunks = fetch_aux_objects(self.store, descriptors, timeout_s=self.config.timeout_s)
            layer_groups = speculator._layer_group_idx
            slots = [group_slots[index] for index in layer_groups] if layer_groups is not None else group_slots[0]
            project_complete_aux_tail(
                speculator.model,
                chunks,
                transfer.source_request_id,
                transfer.generation,
                transfer.endpoint,
                self.schema,
                slots,
                device=speculator.device,
            )
            # Native store on_done only stages host bytes; it is never this
            # barrier. Record on the projector's current device stream and wait
            # before making the imported context visible to draft execution.
            event = self.event_factory()
            event.record()
            event.synchronize()
            state.failed = False
            state.ready = True


def private_context_slots(speculator, batch_row, endpoint, window):
    """Match upstream DFlash's manager lookup and physical kernel block stride."""
    import torch

    start = max(0, endpoint - window)
    positions = torch.arange(start, endpoint, device=speculator.device, dtype=torch.int64)
    result = []
    for gid in speculator.draft_kv_cache_group_ids:
        size = speculator.block_tables.block_sizes[gid]
        group = speculator.attn_groups[gid][0]
        stride = size
        if group.kernel_block_stride:
            if group.kernel_block_size is None:
                raise ValueError("DFlash auxiliary mapping lacks physical kernel block size")
            stride = group.kernel_block_stride * group.kernel_block_size
        if size <= 0 or stride < size:
            raise ValueError("DFlash auxiliary mapping has invalid manager/physical block geometry")
        table = speculator.block_tables.input_block_tables[gid]
        columns = positions // size
        if endpoint <= start or (endpoint - 1) // size >= table.shape[1]:
            raise ValueError("DFlash auxiliary tail exceeds the private block table")
        blocks = table[batch_row, columns].to(torch.int64)
        if torch.any(blocks <= 0):
            raise ValueError("DFlash auxiliary tail contains missing or null private blocks")
        mapping = blocks * stride + positions % size
        if torch.unique(mapping).numel() != positions.numel():
            raise ValueError("DFlash auxiliary tail aliases its private context slots")
        result.append(mapping)
    if not result:
        raise ValueError("DFlash auxiliary import has no private draft KV groups")
    return result


def validate_private_aux_groups(kv_cache_config, draft_names, window):
    """Historical projection may write only noncached, natively retained pages."""
    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager

    found = set()
    for group in kv_cache_config.kv_cache_groups:
        names = set(group.layer_names) & set(draft_names)
        if not names:
            continue
        found.update(names)
        if (
            set(group.layer_names) != names
            or group.enable_kv_transfer
            or group.prefix_cacheable
            or not issubclass(group.manager_cls, DFlashSlidingWindowManager)
            or group.sliding_window_reach < window
        ):
            raise ValueError("DFlash auxiliary history requires unshared, fully retained native draft pages")
    if found != set(draft_names) or not found or not kv_cache_config.needs_kv_cache_zeroing:
        raise ValueError("DFlash auxiliary history requires complete zeroed private draft allocation")


def validate_consumer_model(config, vllm_config):
    """Tie the wire schema to the actual target taps and draft context model."""
    from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config

    spec = vllm_config.speculative_config
    model = vllm_config.model_config
    target = getattr(model, "hf_text_config", model.hf_config)
    draft = spec.draft_model_config.hf_config
    schema = config.schema()
    if spec.method != "dflash" or getattr(target, "model_type", None) not in ("qwen4_exp", "qwen4_exp_text"):
        raise ValueError("DFlash auxiliary consumer requires a Qwen4 DFlash target")
    if not model.enforce_eager or not spec.enforce_eager:
        raise ValueError("DFlash auxiliary consumer currently requires eager target and draft execution")
    if (
        schema.source != getattr(draft, "aux_hidden_state", None)
        or schema.layer_ids != get_eagle3_aux_layers_from_config(spec)
        or schema.hidden_size != model.get_hidden_size()
        or schema.window != getattr(draft, "sliding_window", None)
    ):
        raise ValueError("DFlash auxiliary schema disagrees with the loaded target/draft context model")


def create_dflash_aux_consumer(vllm_config, device):
    """Use the existing typed configuration and native shared-directory store."""
    from vllm_ascend.ascend_config import get_dflash_aux_config

    config = get_dflash_aux_config(vllm_config)
    transfer = vllm_config.kv_transfer_config
    if not config.enabled or transfer is None or not transfer.is_kv_consumer:
        return None
    validate_consumer_model(config, vllm_config)
    import torch

    from vllm_ascend.distributed.kv_transfer.dflash_aux_protocol import (
        make_aux_store,
        read_transfer_manifest,
        transfer_from_worker_request,
    )

    return DFlashAuxConsumer(
        config,
        make_aux_store(config),
        parse_transfer=transfer_from_worker_request,
        read_manifest=read_transfer_manifest,
        event_factory=torch.get_device_module(device).Event,
    )
