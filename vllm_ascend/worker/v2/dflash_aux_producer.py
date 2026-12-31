# SPDX-License-Identifier: Apache-2.0
"""Producer runtime binding to native request, PP, and auxiliary object owners."""

from contextlib import contextmanager
from dataclasses import dataclass, field

from vllm_ascend.models.qwen4_exp.dflash_aux import DFlashAuxSpan, queue_aux_objects, require_complete_tail


@dataclass
class _CaptureRequest:
    transfer: object
    descriptors: list = field(default_factory=list)
    published: bool = False


class DFlashAuxProducer:
    def __init__(self, config, model, *, is_last_pp_rank):
        from vllm.distributed.aux_output_connector.object_store import AuxObjectWriter

        from vllm_ascend.distributed.kv_transfer.dflash_aux_protocol import make_aux_store

        self.config = config
        self.schema = config.schema()
        self.model = model
        self.requests = {}
        self.plan = []
        self._capture_suspended = False
        if getattr(model, "_dflash_aux_schema", None) != self.schema:
            raise ValueError("DFlash auxiliary producer model/worker schemas disagree")
        self.writer = AuxObjectWriter(make_aux_store(config), timeout_s=config.timeout_s) if is_last_pp_rank else None

    @contextmanager
    def suspend_capture(self):
        """Skip auxiliary I/O only inside the trusted worker kernel-warmup scope."""
        previous = self._capture_suspended
        self._capture_suspended = True
        self.abort_step()
        try:
            yield
        finally:
            self.abort_step()
            self._capture_suspended = previous

    def add_request(self, data):
        from vllm_ascend.distributed.kv_transfer.dflash_aux_protocol import transfer_from_worker_request

        if self._capture_suspended:
            return
        transfer = transfer_from_worker_request(data, role="producer")
        if transfer is None:
            raise ValueError("DFlash auxiliary producer request lacks transfer binding")
        if transfer.schema != self.schema or transfer.source_request_id != data.req_id:
            raise ValueError("DFlash auxiliary producer request identity/schema mismatch")
        if data.num_computed_tokens > max(0, transfer.endpoint - self.schema.window):
            raise ValueError("DFlash auxiliary producer APC skipped required tail rows")
        self.requests[data.req_id] = _CaptureRequest(transfer)

    def remove_request(self, req_id):
        self.requests.pop(req_id, None)

    def abort_step(self):
        self.plan = []
        self.model._dflash_aux_row_slices = ()
        self.model._dflash_aux_completed = None

    def prepare(self, batch):
        self.abort_step()
        if self._capture_suspended:
            return
        for index, req_id in enumerate(batch.req_ids):
            request = self.requests.get(req_id)
            if request is None:
                raise ValueError("DFlash auxiliary producer batch has no request binding")
            transfer = request.transfer
            if request.published:
                continue
            computed = int(batch.num_computed_tokens_np[index])
            scheduled = int(batch.num_scheduled_tokens[index])
            left = max(computed, transfer.endpoint - self.schema.window, 0)
            right = min(computed + scheduled, transfer.endpoint)
            if right <= left:
                continue
            row_start = int(batch.query_start_loc_np[index]) + left - computed
            if row_start + right - left > int(batch.query_start_loc_np[index + 1]):
                raise ValueError("DFlash auxiliary producer tail rows exceed packed request bounds")
            span = DFlashAuxSpan(
                transfer.source_request_id, transfer.generation, transfer.endpoint, left, right, self.schema
            )
            self.plan.append((req_id, span, slice(row_start, row_start + right - left)))
        self.model._dflash_aux_row_slices = tuple(part for _, _, part in self.plan)

    def publish(self):
        from vllm_ascend.distributed.kv_transfer.dflash_aux_protocol import queue_transfer_manifest

        try:
            if self.writer is None or not self.plan:
                return
            taps = self.model._dflash_aux_completed
            total_rows = sum(span.end - span.start for _, span, _ in self.plan)
            if taps is None or taps.keys() != set(self.schema.layer_ids):
                raise ValueError("DFlash auxiliary producer forward omitted PP taps")
            if any(rows.shape[0] != total_rows for rows in taps.values()):
                raise ValueError("DFlash auxiliary producer row coverage changed during forward")
            offset = 0
            for req_id, span, _ in self.plan:
                count = span.end - span.start
                request = self.requests[req_id]
                chunk = {index: rows[offset : offset + count] for index, rows in taps.items()}
                offset += count
                request.descriptors.extend(queue_aux_objects(self.writer, request.transfer.key_prefix, [(span, chunk)]))
                if span.end == request.transfer.endpoint:
                    transfer = request.transfer
                    require_complete_tail(
                        [value for _, value in request.descriptors],
                        transfer.source_request_id,
                        transfer.generation,
                        transfer.endpoint,
                        transfer.schema,
                    )
                    queue_transfer_manifest(self.writer, transfer, request.descriptors)
                    # Published means queued locator, never remote-readable ACK.
                    request.published = True
        finally:
            self.abort_step()

    def close(self):
        try:
            if self.writer is not None:
                self.writer.close()
        finally:
            self.writer = None
            self.requests.clear()
            self.abort_step()
