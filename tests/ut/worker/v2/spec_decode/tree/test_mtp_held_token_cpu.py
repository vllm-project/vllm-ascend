# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU execution of producer metadata and real MTP state/hook definitions."""

import ast
import importlib.util
import pickle
import sys
import unittest
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[6]
KEY = "_ascend_mtp_held_token"


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


metadata = load_file("held_metadata", "vllm_ascend/distributed/kv_transfer/mtp_held_token.py")


class CPUWrites:
    """Replace only the device staging transport, not production state logic."""

    def __init__(self, size, dtype, device):
        self.gpu = torch.zeros(size, dtype=dtype, device="cpu")
        self.pending = []

    def stage_write(self, index, start, value):
        self.pending.append((index, start, value))

    def apply_write(self):
        assert len({i for i, _, _ in self.pending}) == len(self.pending)
        for index, start, value in self.pending:
            self.gpu[index, start : start + len(value)] = torch.tensor(value)
        self.pending.clear()


modules = {
    "vllm.v1.worker.gpu.buffer_utils": SimpleNamespace(StagedWriteTensor=CPUWrites),
    "vllm_ascend.distributed.kv_transfer.mtp_held_token": metadata,
}
with patch.dict(sys.modules, modules):
    state_module = load_file("held_state", "vllm_ascend/worker/v2/spec_decode/mtp/held_token.py")


def definition(path, name, namespace):
    nodes = ast.parse((ROOT / path).read_text(encoding="utf-8")).body
    node = next(n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), namespace)
    return namespace[name]


truncate = definition(
    "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/utils.py", "truncate_request_for_prefill", {}
)


def data(req_id="p", token=44, boundary=3):
    extra = {} if token is None else {KEY: {"token_id": token, "boundary": boundary}}
    return SimpleNamespace(req_id=req_id, prompt_len=boundary, sampling_params=SimpleNamespace(extra_args=extra))


def batch(indices=(2,), starts=(0, 3), padding=(False, False, False)):
    return SimpleNamespace(
        num_reqs=len(indices),
        idx_mapping=torch.tensor(indices, dtype=torch.int32),
        query_start_loc=torch.tensor(starts, dtype=torch.int32),
        is_padding=torch.tensor(padding),
    )


class BaseSpeculator:
    def __init__(self, config, device):
        self.max_num_reqs, self.vocab_size = 8, 128
        self.pcp_manager = None
        self._eplb_dummy_run = False
        self.input_batch = None
        self.calls = []
        self.reset_state()  # Exercise a possible virtual hook during base init.
        self.calls.clear()

    def add_request(self, *args):
        self.calls.append("add")

    def on_requests_finished(self, *args):
        self.finished_input = args[0]
        self.finished_seen = tuple(args[0])  # A consuming parent hook.
        self.calls.append("finish")

    def reset_state(self):
        self.calls.append("reset")

    def on_prefill_begin(self, *args):
        self.calls.append("prefill")


spec_class = definition(
    "vllm_ascend/worker/v2/spec_decode/mtp/speculator.py",
    "AscendMTPSpeculator",
    {
        "AscendTargetDependentARSpeculator": BaseSpeculator,
        "MTPSpeculator": type("MTPBase", (), {}),
        "Iterator": Iterator,
    },
)


class TestMTPHeldToken(unittest.TestCase):
    def test_real_sampling_params_and_worker_request_roundtrip(self):
        from vllm.sampling_params import SamplingParams
        from vllm.v1.core.sched.output import NewRequestData

        original = SamplingParams(max_tokens=1, extra_args={"user": 7})
        request = SimpleNamespace(prompt_token_ids=[11, 22, 33, 44], num_prompt_tokens=4, sampling_params=original)
        metadata.preserve_mtp_held_token(request)
        worker = NewRequestData(
            req_id="p",
            prompt_token_ids=[11, 22, 33],
            mm_features=[],
            sampling_params=request.sampling_params,
            pooling_params=None,
            packed_block_ids=(),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=[11, 22, 33],
        )
        restored = pickle.loads(pickle.dumps(worker))
        self.assertEqual(metadata.read_mtp_held_token(restored, 128), (44, 3))
        self.assertEqual(restored.prefill_token_ids, [11, 22, 33])
        self.assertEqual(original.extra_args, {"user": 7})

    def test_real_truncate_preserves_token_without_changing_target_contract(self):
        shared = SimpleNamespace(extra_args={"user": 7})
        request = SimpleNamespace(
            prompt_token_ids=[11, 22, 33, 44],
            _all_token_ids=[11, 22, 33, 44],
            prompt_embeds=None,
            num_prompt_tokens=4,
            max_tokens=1024,
            sampling_params=shared,
            kv_transfer_params={},
            block_hashes=[],
            update_block_hashes=lambda: None,
        )
        with patch.dict(sys.modules, modules):
            truncate(request, preserve_mtp=True)
            truncate(request, preserve_mtp=True)
        self.assertEqual(request.prompt_token_ids, [11, 22, 33])
        self.assertEqual(request._all_token_ids, [11, 22, 33])
        self.assertEqual((request.num_prompt_tokens, request.max_tokens), (3, 1))
        self.assertEqual(request.sampling_params.extra_args[KEY], {"token_id": 44, "boundary": 3})
        self.assertEqual(shared.extra_args, {"user": 7})
        self.assertEqual(metadata.read_mtp_held_token(data(), 128), (44, 3))

    def test_final_chunk_only_and_target_buffers_untouched(self):
        state = state_module.MTPHeldTokenState(8, 128, "cpu")
        state.add_request(2, data())
        ids = torch.tensor([22, 33, 99], dtype=torch.int32)
        pointer = state.values.gpu.data_ptr()
        state.apply(ids, torch.tensor([0, 1, 2]), torch.tensor([2]), batch())
        self.assertEqual(ids.tolist(), [22, 33, 44])
        self.assertEqual(state.values.gpu.data_ptr(), pointer)
        intermediate = torch.tensor([22, 33])
        state.apply(intermediate, torch.tensor([0, 1]), torch.tensor([1]), batch(starts=(0, 2), padding=(False, False)))
        self.assertEqual(intermediate.tolist(), [22, 33])
        # D continuation position is beyond the held boundary; never overwrite.
        ids = torch.tensor([55])
        state.apply(ids, torch.tensor([3]), torch.tensor([0]), batch(starts=(0, 1), padding=(False,)))
        self.assertEqual(ids.tolist(), [55])

    def test_reorder_and_padding_alias_do_not_overwrite_real_row(self):
        state = state_module.MTPHeldTokenState(8, 128, "cpu")
        state.add_request(2, data())
        state.add_request(5, data("other", None))
        ids = torch.tensor([33, 99, 77])
        state.apply(
            ids,
            torch.tensor([1, 2, 0]),
            torch.tensor([1, 1, 2]),
            batch(indices=(2, 5, 5), starts=(0, 2, 2, 3), padding=(False, False, True)),
        )
        self.assertEqual(ids.tolist(), [33, 44, 77])
        ids = torch.tensor([99])
        state.apply(ids, torch.tensor([2]), torch.tensor([0]), batch(starts=(0, 1), padding=(True,)))
        self.assertEqual(ids.tolist(), [99])

    def test_slot_reuse_preemption_finish_and_reset(self):
        state = state_module.MTPHeldTokenState(8, 128, "cpu")
        state.add_request(2, data())
        state.add_request(2, data("normal", None))
        state.finish({"p"})  # Late finish must not clear a new slot owner.
        state.add_request(2, data("new", 66))
        state.add_request(5, data("new", 66))  # Resume in a different slot.
        ids = torch.tensor([99, 99])
        state.apply(
            ids,
            torch.tensor([2, 2]),
            torch.tensor([0, 1]),
            batch(indices=(2, 5), starts=(0, 1, 2), padding=(False, False)),
        )
        self.assertEqual(ids.tolist(), [99, 66])
        state.finish({"new"})
        state.add_request(5, data("latest", 77))
        state.reset()
        state.apply(
            ids,
            torch.tensor([2, 2]),
            torch.tensor([0, 1]),
            batch(indices=(2, 5), starts=(0, 1, 2), padding=(False, False)),
        )
        self.assertEqual(state.values.gpu.sum().item(), 0)

    def test_negative_and_out_of_range_empty_tail_rows(self):
        state = state_module.MTPHeldTokenState(8, 128, "cpu")
        state.add_request(2, data())
        for invalid in (-1, 999):
            # Leading empty request has no valid tail. Its safe clamped row
            # aliases a real tail; its zero delta must not undo the update.
            ids = torch.tensor([99])
            state.apply(
                ids,
                torch.tensor([2]),
                torch.tensor([invalid, 0]),
                batch(indices=(2, 2), starts=(0, 0, 1), padding=(False,)),
            )
            self.assertEqual(ids.tolist(), [44])
            ids = torch.tensor([99])
            state.apply(
                ids,
                torch.tensor([2]),
                torch.tensor([invalid]),
                batch(starts=(0, 1), padding=(False,)),
            )
            self.assertEqual(ids.tolist(), [99])
        empty = torch.empty(0, dtype=torch.int64)
        state.apply(empty, empty, torch.tensor([-1]), batch(starts=(0, 0), padding=()))

    def test_finished_generator_shared_with_consuming_parent(self):
        with patch.dict(sys.modules, {"vllm_ascend.worker.v2.spec_decode.mtp.held_token": state_module}):
            p = spec_class(SimpleNamespace(kv_transfer_config=SimpleNamespace(is_kv_producer=True)), "cpu")
        p.add_request(2, data())
        p.on_requests_finished(iter(["p"]))
        self.assertEqual(p.finished_seen, ("p",))
        self.assertFalse(p._held_token_state.requests)
        finished = {"normal"}
        p.on_requests_finished(finished)
        self.assertIs(p.finished_input, finished)
        d = spec_class(SimpleNamespace(kv_transfer_config=None), "cpu")
        iterator = iter(["d"])
        d.on_requests_finished(iterator)
        self.assertIs(d.finished_input, iterator)
        self.assertEqual(d.finished_seen, ("d",))

    def test_invalid_metadata_rejected(self):
        for token, boundary in ((True, 3), (-1, 3), (128, 3), (44, True), (44, 0)):
            with self.subTest(token=token, boundary=boundary), self.assertRaises(ValueError):
                metadata.read_mtp_held_token(data(token=token, boundary=boundary), 128)
        bad = data()
        bad.prompt_len = 4
        with self.assertRaises(ValueError):
            metadata.read_mtp_held_token(bad, 128)

    def test_single_token_and_default_truncation_do_not_arm_override(self):
        for tokens, preserve in (([11], True), ([11, 22], False)):
            request = SimpleNamespace(
                prompt_token_ids=tokens.copy(),
                _all_token_ids=tokens.copy(),
                prompt_embeds=None,
                num_prompt_tokens=len(tokens),
                max_tokens=8,
                sampling_params=SimpleNamespace(extra_args=None),
                kv_transfer_params={},
                block_hashes=[],
                update_block_hashes=lambda: None,
            )
            with patch.dict(sys.modules, modules):
                truncate(request, preserve_mtp=preserve)
            self.assertIsNone(request.sampling_params.extra_args)

    def test_prefill_hooks_reject_unadapted_pcp_only_for_held_requests(self):
        with patch.dict(sys.modules, {"vllm_ascend.worker.v2.spec_decode.mtp.held_token": state_module}):
            p = spec_class(SimpleNamespace(kv_transfer_config=SimpleNamespace(is_kv_producer=True)), "cpu")
        p.pcp_manager = object()
        p.add_request(2, data(token=None))
        with self.assertRaisesRegex(ValueError, "PCP=1"):
            p.add_request(2, data())

    def test_real_speculator_hooks_producer_only_and_dummy_safe(self):
        with patch.dict(sys.modules, {"vllm_ascend.worker.v2.spec_decode.mtp.held_token": state_module}):
            p = spec_class(SimpleNamespace(kv_transfer_config=SimpleNamespace(is_kv_producer=True)), "cpu")
        for transfer in (None, SimpleNamespace(is_kv_producer=False)):
            d = spec_class(SimpleNamespace(kv_transfer_config=transfer), "cpu")
            d.add_request(2, data())
            d.on_prefill_begin(1)
            self.assertIsNone(d._held_token_state)
            self.assertEqual(d.calls, ["add", "prefill"])
        p.add_request(2, data())
        p.input_buffers = SimpleNamespace(input_ids=torch.tensor([99]), positions=torch.tensor([2]))
        p.last_token_indices = torch.tensor([0])
        p.input_batch = batch(starts=(0, 1), padding=(False,))
        p._eplb_dummy_run = True
        p.on_prefill_begin(1)
        self.assertEqual(p.input_buffers.input_ids.tolist(), [99])
        p._eplb_dummy_run = False
        p.on_prefill_begin(1)
        self.assertEqual(p.input_buffers.input_ids.tolist(), [44])
        p.on_requests_finished({"p"})
        self.assertFalse(p._held_token_state.requests)
        p.reset_state()

    def test_non_pd_default_and_empty_batch(self):
        state = state_module.MTPHeldTokenState(8, 128, "cpu")
        state.add_request(2, data(token=None))
        ids = torch.tensor([99])
        state.apply(ids, torch.tensor([2]), torch.tensor([0]), batch(starts=(0, 1), padding=(False,)))
        self.assertEqual(ids.tolist(), [99])
        state.add_request(2, data())
        state.apply(ids, torch.tensor([2]), torch.tensor([], dtype=torch.int64), batch(indices=(), starts=(0,)))
        self.assertEqual(ids.tolist(), [99])


if __name__ == "__main__":
    unittest.main()
