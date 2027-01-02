# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-rank checkpoint oracle for the opt-in HIXL example verification."""

import hashlib
import json
import os
from pathlib import Path

import torch

from vllm_ascend.worker.worker import NPUWorker


def _digest(param):
    data = param.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(data).hexdigest()


class CheckpointWorker(NPUWorker):
    _probe = "model.norm.weight"

    def _parameter_hashes(self) -> dict[str, str]:
        torch.npu.synchronize()
        hashes = {}
        for name, param in self.model_runner.get_model().named_parameters():
            hashes[name] = _digest(param)
        return hashes

    def init_weight_transfer_engine(self, init_info: dict) -> None:
        self._reference = self._parameter_hashes()
        # Derive B independently from the checkpoint, before any synchronization.
        norm = self.model_runner.get_model().get_parameter(self._probe)
        self._negative_hash = _digest(-norm.detach())
        assert self._negative_hash != self._reference[self._probe]
        self._changed_rounds: list[int] = []
        self._verified_round = 0
        super().init_weight_transfer_engine(init_info)

    def start_weight_update(self) -> None:
        # Generation is paused. Clear each round so an omitted write cannot
        # pass by inheriting the previous round's checkpoint values.
        with torch.no_grad():
            for param in self.model_runner.get_model().parameters():
                param.zero_()
        torch.npu.synchronize()
        super().start_weight_update()
        # The first start builds the plan. Count each fallback name once,
        # even when it is assembled from several wire buckets.
        buckets = self.weight_transfer_engine._buckets
        self._bucket_count = len(buckets)
        self._waits_before = self.weight_transfer_engine.slot_waits
        self._read_bytes = sum(bucket.nbytes for bucket in buckets)
        self._norm_sent = any(name == self._probe for b in buckets for name, _ in b.pieces)
        self._fallbacks = sorted({staging.name for bucket in buckets for _, staging, _ in bucket.staged})

    def finish_weight_update(self) -> None:
        super().finish_weight_update()
        rank = self.parallel_config.data_parallel_index
        directory = Path(os.environ["RDT_CHECKPOINT_VERIFY_DIR"])
        # The four-card regression requests one bad install, while paused.
        fault = directory / "inject-rank-1"
        inject = rank == 1 and self._verified_round == 1 and fault.exists()
        if inject:
            fault.unlink()
            with torch.no_grad():
                self.model_runner.get_model().get_parameter(self._probe).zero_()
        actual = self._parameter_hashes()
        expected = self._reference.copy()
        if self._verified_round % 2:
            expected[self._probe] = self._negative_hash
        replay = (directory / "replay").exists() and rank != 1
        if replay:
            expected[self._probe] = self._negative_hash
        if not replay and actual.get(self._probe) == self._negative_hash:
            self._changed_rounds.append(self._verified_round + 1)
        mismatches = {
            name: (expected.get(name), actual.get(name))
            for name in expected.keys() | actual.keys()
            if actual.get(name) != expected.get(name)
        }
        if inject:
            assert set(mismatches) == {self._probe}, mismatches
            (directory / "failed-rank-1.json").write_text(json.dumps(mismatches))
            return
        if not replay:
            self._verified_round += 1
        path = directory / f"rank-{rank}.json"
        path.write_text(
            json.dumps(
                {
                    "round": self._verified_round,
                    "parameters": len(actual),
                    "buckets": self._bucket_count,
                    "slots": self.weight_transfer_engine._num_buffers,
                    "slot_waits": self.weight_transfer_engine.slot_waits - self._waits_before,
                    "planned_read_bytes": self._read_bytes,
                    "fallback_names": self._fallbacks,
                    "norm_direct": self._norm_sent and self._probe not in self._fallbacks,
                    "changed_rounds": self._changed_rounds,
                    "mismatches": mismatches,
                }
            )
        )
        if mismatches:
            raise AssertionError(f"Rank {rank}, sync {self._verified_round}: checkpoint mismatch: {mismatches}")
