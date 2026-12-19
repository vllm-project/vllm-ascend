# SPDX-License-Identifier: Apache-2.0
"""Offline-only TP8/EP8 worker for observing full DSpark7 verification cycles."""

import hashlib
import json
from functools import wraps
from pathlib import Path

import numpy as np
import torch
import torch_npu

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.ops.fused_moe.moe_comm_method import get_moe_comm_method
from vllm_ascend.worker.worker import NPUWorker


def _observe_counts(comm, slots):
    # Capture one persistent output address per Target layer. The shared
    # communication object must keep its own output for all other callers.
    original = comm.fused_experts

    @wraps(original)
    def observe(fused_experts_input, *args, **kwargs):
        slot = slots.get(id(fused_experts_input.layer))
        if slot is None:
            return original(fused_experts_input, *args, **kwargs)
        previous = comm.expert_token_nums
        try:
            comm.expert_token_nums = slot
            return original(fused_experts_input, *args, **kwargs)
        finally:
            comm.expert_token_nums = previous

    comm.fused_experts = observe


def _eligible(scheduler, size, states):
    scheduled = scheduler.num_scheduled_tokens
    cached = scheduler.scheduled_cached_reqs
    return (
        len(scheduled) == size
        and scheduler.total_num_scheduled_tokens == 8 * size
        and all(value == 8 for value in scheduled.values())
        and not scheduler.scheduled_new_reqs
        and not scheduler.finished_req_ids
        and not scheduler.preempted_req_ids
        and all(len(scheduler.scheduled_spec_decode_tokens.get(key, ())) == 7 for key in scheduled)
        and len(cached.req_ids) == size
        and set(cached.req_ids) == scheduled.keys()
        and all(
            computed >= states.prompt_len.np[states.req_id_to_index[key]]
            for key, computed in zip(cached.req_ids, cached.num_computed_tokens, strict=True)
        )
    )


class DecodeWorker(NPUWorker):
    """Diagnostic worker selected explicitly by the benchmark, never by a server."""

    def load_model(self):
        super().load_model()
        self._window = None
        self._counts = torch.zeros((40, 48), device=self.device, dtype=torch.int32)
        slots, comms = {}, {}
        self._mapping = {}
        self._panel = self.vllm_config.additional_config["enable_w4a8_weight_prepack"]
        shapes = ((48, 18, 256, 640), (48, 20, 256, 288)) if self._panel else ((48, 5120, 576), (48, 2304, 640))
        for module in self.model_runner.model.modules():
            if type(module).__name__ != "DeepseekV41MoE":
                continue
            layer = module.layer_idx
            routed = module.experts.routed_experts
            if layer in self._mapping or not 0 <= layer < 40:
                raise RuntimeError(f"Unexpected Target layer {layer}")
            if (
                tuple(routed.w13_weight.shape),
                tuple(routed.w2_weight.shape),
            ) != shapes or routed.prepack_w4a8 != self._panel:
                raise RuntimeError(f"Unexpected W4A8 layout in layer {layer}")
            mapping = routed.ascend_expert_map.detach().cpu().reshape(-1).tolist()
            local = sorted((slot, eid) for eid, slot in enumerate(mapping) if slot >= 0)
            if len(mapping) != 384 or [slot for slot, _ in local] != list(range(48)):
                raise RuntimeError("Expected static EP8 with 48 experts per rank")
            self._mapping[layer] = [eid for _, eid in local]
            slots[id(routed)] = self._counts[layer]
            comm = get_moe_comm_method(MoECommType.FUSED_MC2, routed.moe_config)
            comms[id(comm)] = comm
        if len(self._mapping) != 40:
            raise RuntimeError("Missing Target MoE layers")
        for comm in comms.values():
            if comm is None or comm.expert_token_nums is None:
                raise RuntimeError("Missing native fused MC2 expert counts")
            _observe_counts(comm, slots)

    def arm_decode(self, root, size, profile, panel):
        if self._window is not None or panel != self._panel:
            raise RuntimeError("Wrong layout or unfinished window")
        directory = Path(root) / f"rank{self.rank}"
        directory.mkdir(parents=True, exist_ok=False)
        self._directory = directory
        self._size = size
        self._profile = profile
        self._streak = 0
        self._previous = None
        self._rows = []
        self._graphs = []
        self._log = torch.empty((30, 40, 48), device=self.device, dtype=torch.int32)
        self._events = [torch.npu.Event(enable_timing=True) for _ in range(31)]
        runner = self.model_runner
        if not hasattr(self, "_observers"):
            self._observers = []
            for label, manager in (
                ("target", runner.cudagraph_manager),
                ("draft", runner.speculator.query_cudagraph_manager),
            ):
                original = manager.run_fullgraph

                def replay(desc, *args, _fn=original, _label=label, **kwargs):
                    if self._window == "record":
                        self._graphs.append((_label, int(desc.num_tokens), desc.cg_mode.name))
                        if self._profile:
                            with torch.profiler.record_function(f"w4a8/{_label}/{len(self._rows)}"):
                                return _fn(desc, *args, **kwargs)
                    return _fn(desc, *args, **kwargs)

                self._observers.append(original)
                manager.run_fullgraph = replay
        self._window = "warmup"
        return self.rank

    def _start(self):
        if self._profile:
            p = torch_npu.profiler
            self._prof = p.profile(
                activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
                experimental_config=p._ExperimentalConfig(
                    profiler_level=p.ProfilerLevel.Level1,
                    aic_metrics=p.AiCMetrics.PipeUtilization,
                ),
                record_shapes=True,
                on_trace_ready=p.tensorboard_trace_handler(str(self._directory / "profile"), analyse_flag=False),
            )
            self._prof.start()
        self._window = "record"

    def _finish(self, valid):
        self._events[len(self._rows)].record()
        torch.npu.synchronize()
        if self._profile:
            self._prof.stop()
        counts = self._log.cpu().numpy() if self._profile and valid else None
        if counts is not None:
            np.save(self._directory / "expert_counts.npy", counts)
        times = [a.elapsed_time(b) for a, b in zip(self._events[:-1], self._events[1:])] if valid else []
        self._window = "complete" if valid else "invalid"
        data = dict(
            state=self._window,
            rank=self.rank,
            panel=self._panel,
            size=self._size,
            profile=self._profile,
            steps=self._rows,
            expert_ids=self._mapping,
            cycle_ms=times,
        )
        (self._directory / "window.json").write_text(json.dumps(data))

    def execute_model(self, scheduler_output):
        if self._window not in ("warmup", "record"):
            return super().execute_model(scheduler_output)
        current = frozenset(scheduler_output.num_scheduled_tokens)
        ok = current == self._previous and _eligible(scheduler_output, self._size, self.model_runner.req_states)
        self._previous = current
        # sample_tokens (including drafting) runs after execute_model. Close the
        # preceding cycle only when the next execute_model arrives.
        if self._window == "record":
            self._rows[-1]["graphs"] = self._graphs
            expected = [("target", 8 * self._size, "FULL"), ("draft", 7 * self._size, "FULL")]
            if self._graphs != expected or not ok or len(self._rows) == 30:
                self._finish(self._graphs == expected and len(self._rows) == 30)
                return super().execute_model(scheduler_output)
        elif not ok or self._streak < 100:
            self._streak = self._streak + 1 if ok else 0
            return super().execute_model(scheduler_output)
        else:
            self._id_digest = hashlib.sha256(json.dumps(sorted(current)).encode()).hexdigest()
            self._start()
        step = len(self._rows)
        self._graphs = []
        self._rows.append({"step": step + 1, "request_hash": self._id_digest})
        self._events[step].record()
        result = super().execute_model(scheduler_output)
        if self._profile:
            self._log[step].copy_(self._counts)
        return result

    def finish_decode(self):
        if self._window == "record":
            self._finish(False)
        state = self._window
        self._window = None
        return {"rank": self.rank, "state": state, "streak": self._streak, "steps": len(self._rows)}
