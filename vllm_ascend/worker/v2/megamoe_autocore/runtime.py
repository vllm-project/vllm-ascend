# SPDX-License-Identifier: Apache-2.0
"""V2 target-only integration. The DP collective transports all control and timing fields."""

import hashlib
import json
import os
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from . import consensus, telemetry
from .config import Config
from .controller import Controller, Sample
from .graphs import Variants, preflight


def setup(runner):
    raw = runner.ascend_config.megamoe_autocore
    if not raw or raw.get("mode", "off") == "off":
        return None
    cfg = Config.parse(raw)
    group, manifest = preflight(runner, cfg)
    return Variants(cfg, group, manifest)


class Runtime:
    def __init__(self, runner, graphs):
        self.runner, self.graphs = runner, graphs
        runner.eplb.track_mapping = True
        cfg = self.cfg = replace(graphs.cfg, candidates=tuple(graphs.managers))
        self.rank = graphs.group.rank_in_group
        self.ctrl = Controller(cfg, cfg.calibration)
        self.proto = consensus.Consensus(
            self.rank,
            self.ctrl.committed,
            group_epoch=cfg.group_epoch,
            graph_epoch=graphs.epoch,
            lead_steps=cfg.commit_lead_steps,
        )
        self.log = telemetry.AsyncLog(Path(cfg.log_dir) / f"rank{self.rank}-{os.getpid()}-g{graphs.epoch}.jsonl")
        self.ring = telemetry.EventRing(torch.npu, cfg.event_ring_size, cfg.group_epoch, self.rank, self.log)
        self.group = telemetry.GroupTelemetry(history_size=cfg.event_ring_size)
        identity = {k: v for k, v in graphs.manifest.items() if k != "config"}
        identity.update(descriptor=str(graphs.desc), graph_epoch=graphs.epoch)
        self.bucket = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.log.write(
            dict(
                kind="startup",
                rank=self.rank,
                manifest=graphs.manifest,
                bucket=self.bucket,
                ledger=graphs.ledger,
                ready=list(graphs.managers),
            )
        )
        self.kv_ready = {}
        self.ticket = self.plan = self.batch = None
        self.selected = self.observed = 0
        self.history = {}
        self.recover = False
        self.cancel = False
        self.window = []
        self.fatal = False
        self.draft_width = {}
        self.mapping_epoch = 0

    def begin(self, schedule, dummy):
        if self.ticket is not None:
            raise consensus.ProtocolError("unfinished logical step")
        self.ring.poll()
        self.begin_ns = time.monotonic_ns()
        self.ticket = self.ring.begin(self.proto.step_id + 1)
        self.schedule, self.dummy = schedule, dummy
        self.batch = self.plan = self.quality = None
        self.selected = 0
        for req in schedule.finished_req_ids:
            self.draft_width.pop(req, None)
        for req in schedule.scheduled_new_reqs:
            self.draft_width.pop(req.req_id, None)

    def _draft_count(self, req):
        # The async scheduler deliberately sends [-1]*width. Only dense DSpark
        # results from the preceding real proposal may certify such placeholders.
        tokens = self.schedule.scheduled_spec_decode_tokens.get(req, ())
        if len(tokens) == 3 and all(t == -1 for t in tokens):
            return self.draft_width.get(req, 0)
        return sum(t >= 0 for t in tokens)

    def encode(self, desc, rows, requests, uniform, skip):
        for sid in tuple(self.kv_ready):
            if sid < self.proto.step_id + 1 - self.cfg.lag:
                del self.kv_ready[sid]
        r, b = self.runner, self.batch
        cfg = self.cfg
        mapping = getattr(r.eplb, "mapping_epoch", 0)
        ready = [n for n, m in self.graphs.managers.items() if self.graphs.desc in m.graphs]
        eligible = consensus.eligible_batch(
            requests=requests,
            rows=rows,
            drafts=[] if b is None else [self._draft_count(q) for q in b.req_ids],
            pure_decode=b is not None
            and not b.has_prefill
            and uniform == 4
            and bool((b.num_scheduled_tokens == 4).all())
            and b.num_tokens == 256,
            graph_ready=desc == self.graphs.desc,
            dummy=self.dummy,
            skip_drafts=skip,
            compressed=r.adaptive_verification is not None,
            lora=bool(desc.num_active_loras),
            overlap=desc.num_ubatches != 1,
        )
        self.local = dict(
            monotonic_ns=self.begin_ns,
            rows=int(rows),
            requests=int(requests),
            padded=int(desc.num_tokens),
            uniform=int(uniform or 0),
            dummy=self.dummy,
            skip_drafts=bool(skip),
            mapping_epoch=mapping,
            local_eligible=eligible,
        )
        proposal = None
        if self.rank == 0 and not self.proto.pending_cores:
            target = self.ctrl.propose()
            if target != self.proto.cores:
                proposal = target
        control = self.proto.encode_local(
            eligible,
            consensus.core_mask(ready),
            mapping_epoch=mapping,
            completed=max(0, self.ring.watermark),
            proposal=proposal,
            observed_cores=self.observed,
            cancel=self.cancel,
            hold=self.recover and self.rank == 0 and self.proto.cores != self.ctrl.recovery_target,
        )
        self.cancel = False
        hist = self.proto.step_id + 1 - cfg.lag
        total, minimum = self.kv_ready.pop(hist, (0, 0))
        return control + list(self.ring.encode(hist if hist > 0 else None)) + [total, minimum, int(self.fatal)]

    def reset(self, reason):
        self.ctrl.reset(reason)
        self.window.clear()
        self.history.clear()
        self.recover = self.proto.cores != self.ctrl.recovery_target
        self.cancel = bool(self.proto.pending_cores)
        self.log.write(dict(event="reset", reason=reason, step_id=self.proto.step_id))

    def resolve(self, columns):
        if any(c[-1] for c in columns):
            raise consensus.ProtocolError("invalid DSpark proposal or prior dispatch")
        width = consensus.WIDTH
        self.plan = plan = self.proto.resolve_group([c[:width] for c in columns])
        self.selected = plan.cores
        self.observed = 0
        self.local.update(asdict(plan), graph_epoch=self.graphs.epoch)
        if self.rank:
            return
        s = self.group.resolve([c[width:-3] for c in columns], plan.step_id)
        if s is not None and s.step_id in self.history:
            bucket = self.history.pop(s.step_id)
            kv_mean = sum(c[-3] for c in columns) / 1024
            if min(c[-2] for c in columns) < 131072:
                self.reset("short_or_missing_device_kv")
            elif not s.valid or not s.route_skew:
                self.reset(s.reason or "missing_route")
            else:
                sample = Sample(s.step_id, s.cores, s.device_step_us, kv_mean, s.route_skew, bucket, s.completed_us)
                self.log.write(
                    dict(
                        event="sample",
                        **asdict(sample),
                        slow_rank=s.slow_rank,
                        target_graph_us=s.target_graph_us,
                        watermark=self.group.watermark,
                        span=self.group.span,
                        wall_us_per_step=self.group.wall_us_per_step,
                    )
                )
                previous = self.ctrl.decision
                self.ctrl.observe(sample)
                if previous is not self.ctrl.decision:
                    self.log.write({"kind": "decision", "step_id": plan.step_id, **self.ctrl.decision})
                    if self.ctrl.decision["action"] == "reset":
                        self.recover = self.proto.cores != self.ctrl.recovery_target
                        self.cancel = bool(plan.pending_cores)
                if self.window and self.window[-1].config_epoch != s.config_epoch:
                    self.window.clear()
                self.window.append(s)
                if len(self.window) >= self.cfg.fast_window_steps:
                    self.log.write(dict(kind="window", **telemetry.summarize(self.window)))
                    self.window.clear()
        if not plan.eligible:
            if plan.reason == "current_unavailable":
                self.ctrl.retire_to_safe()
                self.reset(plan.reason)
            elif plan.reason != "holding":
                self.reset(plan.reason)
            return
        if plan.reason:
            self.reset(plan.reason)
        self.history[plan.step_id] = self.bucket + ":" + str(self.local["mapping_epoch"])
        self.ctrl.dispatched(plan.step_id, plan.cores)
        if self.recover and self.selected == self.ctrl.recovery_target:
            self.recover = False
        self.log.write(
            dict(
                event="dispatch",
                step_id=plan.step_id,
                cores=plan.cores,
                proposed=self.ctrl.proposal,
                committed=self.ctrl.committed,
                safety_requested=self.ctrl.safety_requested,
                recovery_target=self.ctrl.recovery_target,
                calibration_id=getattr(self.ctrl, "calibration_id", None),
            )
        )

    def replay(self, desc):
        self.ring.mark_graph_start(self.ticket, self.plan.graph_id, self.selected, self.plan.policy_epoch)
        out = self.graphs.replay(desc, self.selected)
        self.ring.mark_graph_end(self.ticket)
        self.observed = self.selected
        return out

    def quality_before_proposal(self, drafted, verified, rejected, seq_lens):
        if self.selected and self.ticket is not None and drafted is not None and verified is not None:
            amounts = torch.stack((drafted, verified, rejected.to(verified.dtype))).sum(dim=1)
            self.quality = torch.cat((amounts, seq_lens[:64].to(amounts.dtype)))

    def finish(self, output=None, batch=None, width=0):
        if self.plan is None:
            raise consensus.ProtocolError("no real DP agreement for this forward")
        if batch is not None:
            for req in batch.req_ids:
                self.draft_width[req] = width
        if self.selected != self.observed:
            raise consensus.ProtocolError("selected variant not replayed")
        local = self.local
        deps = []
        r = self.runner
        for stream in (
            r.update_stream,
            r.output_copy_stream,
            r.num_computed_tokens_stream,
            r.draft_tokens_handler.copy_stream,
        ):
            if stream is not None:
                event = torch.npu.Event()
                event.record(stream)
                deps.append(event)
        # output_copy_stream already fences the upstream AsyncOutput.copy_event.
        complete = (
            self.selected != 0
            and self.quality is not None
            and not self.dummy
            and r.sparse_kv_offload_manager is None
            and r.aux_output_connector is None
        )
        meta = local
        if self.ticket is not None and complete:
            counts = torch.stack(self.graphs.counters).sum()
            stats = torch.cat((self.quality, counts.reshape(1)))
            cpu = torch.empty_like(stats, device="cpu", pin_memory=True)
            cpu.copy_(stats, non_blocking=True)

            def meta():
                drafted, verified, rejected, *lengths, rows = cpu.tolist()
                lengths = [n - 4 for n in lengths]
                if len(lengths) != 64:
                    self.fatal = True
                    return dict(
                        **local, route_rows=rows, drafted=drafted, verified=verified, accepted=verified - rejected
                    )
                total, minimum = sum(lengths), min(lengths)
                self.kv_ready[local["step_id"]] = (total, minimum)
                local.update(
                    kv_mean=total / 64, kv_min=minimum, kv_max=max(lengths), kv_source="device_seq_lens_minus_4"
                )
                if drafted != 192 or verified != 192 or not 0 <= rejected <= verified:
                    self.fatal = True
                return dict(**local, route_rows=rows, drafted=drafted, verified=verified, accepted=verified - rejected)

        self.ring.finish(self.ticket, deps, complete, meta)
        self.ticket = self.plan = None
        self.selected = 0

    def close(self):
        self.ring.poll()
        self.log.close()
