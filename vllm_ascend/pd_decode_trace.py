"""Optional single-host PD trace for token 3/4 timing and full-run graph ownership."""

import csv
import json
import mmap
import os
import re
import stat
import struct
from collections import Counter
from functools import lru_cache, wraps
from pathlib import Path
from time import monotonic_ns

SHM = Path("/dev/shm")
# One fixed slot per benchmark row in each rank's shared-memory array.
# Admissions flag proxy retries so that separate attempts cannot be joined.
HEADER = struct.Struct("<I")
# Preserve the first three fields of each observation. The two additional
# clocks bracket the interval between scheduling and consuming model output.
# The six signed integers contain batch size, token count, new requests, KV
# receive submissions/completions and observed worker path (-1 if unavailable).
EVENT = struct.Struct("<5Q6i")
PATH_NAMES = {-1: "unknown", 0: "eager", 1: "token_cut_graph_replay",
              2: "other:FULL", 3: "other:PIECEWISE", 4: "other_mode", 5: "other:NONE"}
_PATH_CODES = {name: code for code, name in PATH_NAMES.items()}
# Scheduled visits after token 3 through the step producing token 4:
# scheduled, known, cut count/first/last step, restore count/first/last step.
GAP_OWNERSHIP = struct.Struct("<8Q")
SLOT = HEADER.size + 2 * EVENT.size + GAP_OWNERSHIP.size


@lru_cache(maxsize=4)
def _rank_buffer(run, rank, width=0):
    directory = SHM / run
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError("invalid private PD diagnostic directory")
    count = int((directory / "rows").read_text())
    size = _agreement_record(width).size if width else SLOT
    path = directory / (f"agreement-{rank}-{width}" if width else f"rank-{rank}")
    try:
        stream = path.open("x+b")
    except FileExistsError:
        stream = path.open("r+b")
    with stream:
        if os.fstat(stream.fileno()).st_size == 0:
            stream.truncate(count * size)
        elif os.fstat(stream.fileno()).st_size != count * size:
            raise ValueError("incompatible PD trace buffer size")
        return mmap.mmap(stream.fileno(), 0)


@lru_cache(maxsize=8)
def _event_stream(run, rank):
    # Open after _rank_buffer validates the private run directory. Unbuffered
    # tmpfs writes are visible to the bench exporter before the server exits.
    return (SHM / run / f"ownership-{rank}").open("ab", buffering=0)


def _export_full_events(directory, output, ranks):
    counts = Counter()
    covered = set()
    with output.with_name("decode-cut-events.csv").open("x", newline="") as events, \
            output.with_name("decode-watched-steps.csv").open("x", newline="") as watches:
        event_writer = csv.writer(events)
        watch_writer = csv.writer(watches)
        event_writer.writerow(("dataset_row", "dp_rank", "step", "event", "output_tokens_before"))
        watch_writer.writerow(("dataset_row", "dp_rank", "step", "scheduler_allow_cut", "ownership_known"))
        for path in sorted(directory.glob("ownership-*")):
            rank = int(path.name.removeprefix("ownership-"))
            covered.add(rank)
            with path.open(newline="") as stream:
                for kind, step, row, before, allow_cut, known in csv.reader(stream):
                    if kind in ("cut", "restore"):
                        event_writer.writerow((row, rank, step, kind, before))
                    elif kind == "scheduled":
                        watch_writer.writerow((row, rank, step, allow_cut, known))
                    elif kind != "unknown":
                        raise ValueError(f"unexpected ownership event {kind!r} in {path}")
                    counts[kind] += 1
    print(f"Full D trace: cuts={counts['cut']} restores={counts['restore']} "
          f"rank_steps_without_ownership={counts['unknown']} "
          f"ranks_missing_event_trace={sorted(ranks - covered)}")


def install_scheduler_trace(scheduler_cls):
    """Install only in the D EngineCore, after normal scheduler patches."""
    add = scheduler_cls.add_request
    if getattr(add, "_pd_decode_34", False):
        return
    schedule = scheduler_cls.schedule
    update = scheduler_cls.update_from_output
    watch_rows = frozenset(int(value) for value in
                           os.environ.get("ASCEND_PD_TRACE_WATCH_ROWS", "651,652,653").split(",")
                           if value.strip())

    @wraps(add)
    def add_request(self, request):
        args = getattr(request.sampling_params, "extra_args", None) or {}
        run, row = args.get("pd_trace_run"), args.get("pd_trace_row")
        if isinstance(run, str) and re.fullmatch(r"pd34-[a-z0-9_]{6,64}", run) and type(row) is int:
            rank = self.vllm_config.parallel_config.data_parallel_rank
            try:
                buf = _rank_buffer(run, rank)
                if 0 <= row < len(buf) // SLOT:
                    journal = _event_stream(run, rank)
            except (OSError, ValueError):
                # An expired or unrecognised client tag must not stop serving.
                buf = None
            if buf is not None and 0 <= row < len(buf) // SLOT:
                offset = row * SLOT
                admissions, = HEADER.unpack_from(buf, offset)
                HEADER.pack_into(buf, offset, admissions + 1)
                request._pd_trace_34 = (buf, offset, run)
                request._pd_event_stream = journal
        return add(self, request)

    @wraps(schedule)
    def traced_schedule(self, *args, **kwargs):
        start = monotonic_ns()
        result = schedule(self, *args, **kwargs)
        returned = monotonic_ns()
        if any(getattr(self.requests.get(rid), "_pd_trace_34", None) is not None
               for rid in result.num_scheduled_tokens):
            # This boolean crosses the scheduler/worker boundary. Never attach
            # request objects, mmap buffers, or other unpicklable trace state.
            result._pd_trace_route = True
            result._pd_trace_step = (self.current_step, start, returned)
        return result

    @wraps(update)
    def update_from_output(self, scheduler_output, model_runner_output):
        update_entry = monotonic_ns()
        if not getattr(scheduler_output, "_pd_trace_route", False):
            return update(self, scheduler_output, model_runner_output)
        # Keep references across the upstream update, which can free finished requests.
        targets = {}
        for rid in scheduler_output.num_scheduled_tokens:
            request = self.requests.get(rid)
            tag = getattr(request, "_pd_trace_34", None)
            if tag is not None:
                targets[rid] = (request, tag, request.num_output_tokens)
        result = update(self, scheduler_output, model_runner_output)
        if targets:
            ready = monotonic_ns()
            step, start, returned = scheduler_output._pd_trace_step
            kv_meta = getattr(scheduler_output.kv_connector_metadata, "requests", None)
            # Mooncake can emit virtual entries that do not submit a read.
            submitted = -1 if kv_meta is None else sum(
                not getattr(value, "do_virtual", False) for value in kv_meta.values()
            )
            kv_out = model_runner_output.kv_connector_output
            completed = -1 if kv_out is None else len(kv_out.finished_recving or ())
            route = getattr(model_runner_output, "_pd_trace_route", None)
            path_code = _PATH_CODES.get(route, -1 if route is None else 4)
            event = (step, start, ready, returned, update_entry,
                     len(scheduler_output.num_scheduled_tokens),
                     scheduler_output.total_num_scheduled_tokens,
                     len(scheduler_output.scheduled_new_reqs), submitted, completed, path_code)
            ownership = getattr(model_runner_output, "_pd_trace_ownership", None)
            if ownership is not None:
                cut_ids, restored_ids = map(set, ownership)
            records = {}
            unknown_streams = set()
            allow_cut = getattr(scheduler_output, "moe_token_cut_allow_cut", None)
            allow_field = "" if allow_cut is None else int(allow_cut)
            # A parked request can be absent from batch.outputs. Inspect all
            # scheduled rows, using the output count saved before the update.
            for rid, (request, (buf, offset, _run), previous) in targets.items():
                row = offset // SLOT
                journal = request._pd_event_stream
                if ownership is None:
                    unknown_streams.add(journal)
                else:
                    if rid in restored_ids:
                        records.setdefault(journal, []).append(f"restore,{step},{row},{previous},,1\n")
                    if rid in cut_ids:
                        records.setdefault(journal, []).append(f"cut,{step},{row},{previous},,1\n")
                if row in watch_rows:
                    records.setdefault(journal, []).append(
                        f"scheduled,{step},{row},{previous},{allow_field},{int(ownership is not None)}\n")
                if previous != 3:
                    continue
                pos = offset + HEADER.size + 2 * EVENT.size
                visits, known, cuts, first_cut, last_cut, restores, first_restore, last_restore = (
                    GAP_OWNERSHIP.unpack_from(buf, pos)
                )
                if ownership is not None:
                    known += 1
                    if rid in cut_ids:
                        cuts += 1
                        first_cut = first_cut or step
                        last_cut = step
                    if rid in restored_ids:
                        restores += 1
                        first_restore = first_restore or step
                        last_restore = step
                GAP_OWNERSHIP.pack_into(buf, pos, visits + 1, known, cuts, first_cut, last_cut,
                                        restores, first_restore, last_restore)
            for journal in unknown_streams:
                records.setdefault(journal, []).append(f"unknown,{step},,,,0\n")
            for journal, lines in records.items():
                journal.write("".join(lines).encode("ascii"))
            for batch in result.values():
                for out in batch.outputs:
                    if out.request_id not in targets:
                        continue
                    request, (buf, offset, run), previous = targets[out.request_id]
                    emitted = previous + len(out.new_token_ids)
                    for token in (3, 4):
                        if previous < token <= emitted:
                            pos = offset + HEADER.size + (token - 3) * EVENT.size
                            EVENT.pack_into(buf, pos, *event)
                    if previous < 4 <= emitted:
                        agreement = getattr(model_runner_output, "_pd_trace_agreement", None)
                        if agreement is not None:
                            rank = self.vllm_config.parallel_config.data_parallel_rank
                            _save_agreement(run, rank, offset // SLOT, step, agreement)
                    # Keep the tag on the request through completion for later
                    # cut/restore events. Request teardown owns its lifetime.
        return result

    add_request._pd_decode_34 = True
    scheduler_cls.add_request = add_request
    scheduler_cls.schedule = traced_schedule
    scheduler_cls.update_from_output = update_from_output


# One positive int32 per MC2 member, carried in the existing MAX collective.
_COMM_CODES = {"ALLGATHER": 1, "MC2": 2, "ALLTOALL": 3, "FUSED_MC2": 4}
_COMM_NAMES = {code: name for name, code in _COMM_CODES.items()}
_COMM_SHIFT = 9
_COMM_MASK = 7
_VETO, _ACTIVE, _HAS_REQUESTS = 1, 2, 4
_SPEC, _NEW, _NONUNIT, _PROMPT = 8, 16, 32, 64
_CAPACITY, _NO_INPUTS, _IDENTITY_TAIL, _LARGE_PROMPT_GAP = 128, 256, 4096, 8192


def encode_rank_vote(state, local_eligible, comm_name, decode_inputs, capacity, *, identity_tail=False):
    code = _COMM_CODES.get(comm_name, 0) << _COMM_SHIFT
    if not local_eligible:
        code |= _VETO
    if identity_tail:
        code |= _IDENTITY_TAIL
    if state.active:
        code |= _ACTIVE
    if state._request_ids:
        code |= _HAS_REQUESTS
        if decode_inputs is None:
            return code | _NO_INPUTS
        spec, new, nonunit, incomplete_prompt, ntokens, shortfall_gt_one = decode_inputs
        if spec:
            code |= _SPEC
        if new:
            code |= _NEW
        if nonunit:
            code |= _NONUNIT
        if incomplete_prompt:
            code |= _PROMPT
        if not 0 < ntokens <= capacity:
            code |= _CAPACITY
        if shortfall_gt_one:
            code |= _LARGE_PROMPT_GAP
    return code


def _decode_vote(code):
    comm = _COMM_NAMES.get((code >> _COMM_SHIFT) & _COMM_MASK, "unknown")
    incompatible, active, has_requests = (bool(code & bit) for bit in (_VETO, _ACTIVE, _HAS_REQUESTS))
    reasons = []
    if incompatible:
        if comm != "MC2":
            reasons.append("non_mc2")
        if has_requests and not active:
            for bit, name in ((_SPEC, "spec_decode"), (_NEW, "new_request"), (_NONUNIT, "nonunit_tokens"),
                              (_CAPACITY, "token_count_out_of_range"), (_NO_INPUTS, "decode_inputs_unavailable")):
                if code & bit:
                    reasons.append(name)
            if code & _PROMPT:
                reasons.append("prompt_gap_gt1" if code & _LARGE_PROMPT_GAP else "prompt_gap_one")
            if not (code & (_SPEC | _NEW | _NONUNIT | _PROMPT | _CAPACITY | _NO_INPUTS)):
                reasons.append("nonempty_inactive_other")
    return {"active": active, "has_requests": has_requests, "incompatible": incompatible,
            "comm": comm, "reasons": reasons, "identity_tail": bool(code & _IDENTITY_TAIL)}


@lru_cache(maxsize=8)
def _agreement_record(width):
    # One token-4 observation per dataset row, including the same group's vote vector.
    return struct.Struct(f"<Qiii{width}I")


def _save_agreement(run, rank, row, step, observation):
    incompatible, any_active, member, votes = observation
    record = _agreement_record(len(votes))
    try:
        buf = _rank_buffer(run, rank, len(votes))
    except OSError:
        # The benchmark client can exit and remove its tmpfs directory while D is still draining.
        return
    record.pack_into(buf, row * record.size, step, incompatible, any_active, member, *votes)


def _load_agreements(directory, count):
    observations = {}
    for path in directory.glob("agreement-*-*"):
        _, rank, width = path.name.split("-")
        record = _agreement_record(int(width))
        data = path.read_bytes()
        if len(data) != record.size * count:
            raise ValueError(f"invalid graph agreement trace size in {path}")
        for step, incompatible, any_active, member, *votes in record.iter_unpack(data):
            if not step:
                continue
            key = (int(rank), step)
            observation = (incompatible, any_active, member, votes)
            if observations.setdefault(key, observation) != observation:
                raise ValueError(f"conflicting graph agreement snapshots for rank and step {key}")
    return observations


def _describe_agreement(observation):
    if observation is None:
        return {"agreement_decision": "unobserved", "observer_mc2_rank": "",
                "incompatible": "", "any_active": "", "trigger_mc2_ranks": "", "rank_votes": ""}
    incompatible, any_active, member, votes = observation
    decoded = [_decode_vote(code) for code in votes]
    if (not all(votes) or not 0 <= member < len(votes) or bool(incompatible) != any(v["incompatible"] for v in decoded)
            or bool(any_active) != any(v["active"] or v["identity_tail"] for v in decoded)):
        raise ValueError("inconsistent MC2 agreement flags; verify D and benchmark use the same diagnostic version")
    triggers = [i for i, vote in enumerate(decoded) if vote["incompatible"]]
    if any_active == -1:
        decision = "identity_conflict"
    elif incompatible and not any_active:
        decision = "incompatible_and_all_inactive"
    elif incompatible:
        decision = "incompatible"
    elif not any_active:
        decision = "all_inactive"
    else:
        decision = "allowed"
    return {"agreement_decision": decision, "observer_mc2_rank": member,
            "incompatible": incompatible, "any_active": int(bool(any_active)),
            "trigger_mc2_ranks": json.dumps(triggers),
            "rank_votes": json.dumps(dict(enumerate(decoded)), separators=(",", ":"))}


def _print_eager_reasons(steps):
    decisions = Counter()
    causes = Counter()
    tail_replays = 0
    for row in steps.values():
        if row["execution_path"] == "token_cut_graph_replay" and row["rank_votes"]:
            tail_replays += any(v["identity_tail"] for v in json.loads(row["rank_votes"]).values())
        if row["execution_path"] != "eager":
            continue
        decisions[row["agreement_decision"]] += 1
        if not row["rank_votes"]:
            continue
        for rank, vote in json.loads(row["rank_votes"]).items():
            if vote["incompatible"]:
                causes[(int(rank), vote["comm"], "+".join(vote["reasons"]))] += 1
    print(f"Verified prompt-tail replays (local token-4 steps): {tail_replays}")
    print("Eager agreement decisions (local token-4 steps):", dict(sorted(decisions.items())))
    print("mc2_rank comm veto_reasons observed_eager_steps")
    for (rank, comm, reason), number in sorted(causes.items(), key=lambda item: (-item[1], item[0])):
        print(rank, comm, reason, number)


def _collect_step4(steps, rank, fourth, d_gap_ns, client_gap):
    step, start, ready, schedule_return, update_entry = fourth[:5]
    key = (rank, step)
    if key not in steps:
        if not start <= schedule_return <= update_entry <= ready:
            raise ValueError(f"invalid monotonic timestamps for D rank {rank} step {step}")
        steps[key] = {
            "dp_rank": rank, "step4": step, "observed_requests": 0, "paired_requests": 0,
            "d_slow_requests": 0, "client_slow_requests": 0,
            "execution_path": PATH_NAMES.get(fourth[10], "unknown"),
            "scheduled_reqs": fourth[5], "scheduled_tokens": fourth[6], "new_reqs": fourth[7],
            "kv_recv_submitted": fourth[8], "kv_recv_completed": fourth[9],
            "schedule_start_ns": start, "schedule_return_ns": schedule_return,
            "update_entry_ns": update_entry, "output_ready_ns": ready,
            "schedule_ms": round((schedule_return - start) / 1e6, 3),
            "engine_result_ms": round((update_entry - schedule_return) / 1e6, 3),
            "output_update_ms": round((ready - update_entry) / 1e6, 3),
            "step4_ms": round((ready - start) / 1e6, 3),
        }

    record = steps[key]
    record["observed_requests"] += 1
    record["d_slow_requests"] += d_gap_ns >= 150_000_000
    if client_gap is not None:
        record["paired_requests"] += 1
        record["client_slow_requests"] += client_gap >= 0.150


def _export_steps(steps, path):
    if not steps:
        return
    from statistics import median

    groups = {}
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=next(iter(steps.values())).keys())
        writer.writeheader()
        for key in sorted(steps):
            row = steps[key]
            writer.writerow(row)
            duration_ns = row["output_ready_ns"] - row["schedule_start_ns"]
            group = ("slow" if duration_ns >= 150_000_000 else "normal", row["execution_path"])
            groups.setdefault(group, []).append(row)

    print(f"Unique D steps producing token 4: {len(steps)} ({path})")
    print("step4_group path steps schedule_p50_ms engine_result_p50_ms "
          "output_update_p50_ms step4_p50_ms steps_with_new/known "
          "steps_with_kv_submit/known steps_with_kv_complete/known")
    for (group, route), rows in sorted(groups.items()):
        timings = [f"{median(r[key] for r in rows):.2f}" for key in
                   ("schedule_ms", "engine_result_ms", "output_update_ms", "step4_ms")]
        counts = [f"{sum(r[key] > 0 for r in rows)}/{sum(r[key] >= 0 for r in rows)}"
                  for key in ("new_reqs", "kv_recv_submitted", "kv_recv_completed")]
        print(group, route, len(rows), *timings, *counts)
    if any(row["execution_path"] == "unknown" for row in steps.values()):
        print("Unknown execution paths have no usable forward marker; check the D worker version.")


_GAP_FIELDS = (
    "gap_ownership", "gap_scheduled_steps", "gap_known_steps", "gap_unscheduled_steps",
    "gap_cut_count", "first_cut_step", "last_cut_step",
    "gap_restore_count", "first_restore_step", "last_restore_step",
)


def _gap_ownership(third, fourth, evidence):
    """Describe visits of this request in local D steps (third, fourth], including the emitting step."""
    delta = fourth - third
    if evidence is None:
        return {"gap_ownership": "unknown"}
    if delta == 0:
        return {"gap_ownership": "same_step"}
    visits, known, cuts, first_cut, last_cut, restores, first_restore, last_restore = evidence
    if not 0 <= known <= visits <= delta:
        raise ValueError(f"inconsistent PD ownership visits for D steps {third} to {fourth}: {evidence}")
    for count, first, last in ((cuts, first_cut, last_cut), (restores, first_restore, last_restore)):
        if count > known or (count and not third < first <= last <= fourth) or (not count and (first or last)):
            raise ValueError(f"inconsistent PD ownership events for D steps {third} to {fourth}: {evidence}")

    if cuts and restores and first_cut < last_restore:
        label = "cut_then_restore_observed"
    elif cuts:
        label = "cut_observed"
    elif restores:
        label = "restore_observed"
    elif not visits or known < visits:
        label = "unknown"
    elif visits < delta:
        label = "no_cut_with_unscheduled_steps"
    else:
        label = "no_local_cut"
    # A zero count means no observed event among known visits. Only complete
    # ownership coverage allows a negative verdict. Token 4 itself is a visit,
    # so zero visits indicates missing telemetry, even when the timing is valid.
    return {
        "gap_ownership": label, "gap_scheduled_steps": visits, "gap_known_steps": known,
        "gap_unscheduled_steps": delta - visits if visits else "",
        "gap_cut_count": cuts, "first_cut_step": first_cut or "", "last_cut_step": last_cut or "",
        "gap_restore_count": restores, "first_restore_step": first_restore or "", "last_restore_step": last_restore or "",
    }


def export_trace(directory, output, count, metrics):
    ranks_by_row = [[] for _ in range(count)]
    for path in sorted(directory.glob("rank-*")):
        rank = int(path.name.removeprefix("rank-"))
        data = path.read_bytes()
        timing_only_slot = HEADER.size + 2 * EVENT.size
        slot = timing_only_slot if len(data) == count * timing_only_slot else SLOT
        if len(data) != count * slot:
            raise ValueError(f"invalid trace buffer size in {path}; verify D and benchmark use the same pd_decode_trace.py and restart D")
        for row, entries in enumerate(ranks_by_row):
            offset = row * slot
            admissions, = HEADER.unpack_from(data, offset)
            if admissions:
                evidence = GAP_OWNERSHIP.unpack_from(data, offset + timing_only_slot) if slot == SLOT else None
                offset += HEADER.size
                entries.append((rank, admissions, EVENT.unpack_from(data, offset),
                                EVENT.unpack_from(data, offset + EVENT.size), evidence))

    agreements = _load_agreements(directory, count)
    itl_rows, output_lens = metrics["itls"], metrics["output_lens"]
    if len(itl_rows) != count or len(output_lens) != count:
        raise ValueError("client metrics do not contain one entry per measured request")
    fields = ("request_index", "status", "dp_rank", "step3", "schedule3_ns", "ready3_ns",
              "step4", "schedule4_ns", "ready4_ns", "step_delta", "d_gap_ms", "client_gap_ms",
              "ready3_to_schedule4_ms", "schedule4_to_ready4_ms", *_GAP_FIELDS)
    invalid = 0
    matched = 0
    slow_client = slow_both = 0
    ownership_pairs = Counter()
    ownership_slow = Counter()
    steps = {}
    with output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row, entries in enumerate(ranks_by_row):
            d_gap_ns = None
            record = {"request_index": row, "status": "ok"}
            if not entries:
                record["status"] = "missing_request"
            elif len(entries) != 1 or entries[0][1] != 1:
                record["status"] = "multiple_admissions"
            else:
                rank, _, third, fourth, evidence = entries[0]
                record.update(dp_rank=rank, step3=third[0], schedule3_ns=third[1], ready3_ns=third[2],
                              step4=fourth[0], schedule4_ns=fourth[1], ready4_ns=fourth[2])
                if not third[2] or not fourth[2]:
                    record["status"] = "missing_token"
                else:
                    record.update(_gap_ownership(third[0], fourth[0], evidence))
                    d_gap_ns = fourth[2] - third[2]
                    record.update(step_delta=fourth[0] - third[0], d_gap_ms=round(d_gap_ns / 1e6, 3),
                                  ready3_to_schedule4_ms=round((fourth[1] - third[2]) / 1e6, 3),
                                  schedule4_to_ready4_ms=round((fourth[2] - fourth[1]) / 1e6, 3))
            # bench measures SSE inter-chunk gaps. Only join 1:1 streams.
            itls = itl_rows[row]
            if len(itls) == output_lens[row] - 1 and len(itls) >= 3:
                record["client_gap_ms"] = round(itls[2] * 1000, 3)
                matched += 1
                if d_gap_ns is not None and itls[2] >= 0.150:
                    slow_client += 1
                    slow_both += d_gap_ns >= 150_000_000
            if d_gap_ns is not None:
                _collect_step4(steps, rank, fourth, d_gap_ns, itls[2] if "client_gap_ms" in record else None)
                if "client_gap_ms" in record:
                    group = record["gap_ownership"]
                    ownership_pairs[group] += 1
                    ownership_slow[group] += itls[2] >= 0.150
            invalid += record["status"] != "ok"
            writer.writerow(record)
    print(f"D trace: {count - invalid}/{count} complete, {matched}/{count} client gaps aligned: {output}")
    print(f"Paired gaps >=150 ms: client={slow_client}, both client and D={slow_both}")
    print("gap_ownership                 paired_requests  client_gap_ge_150ms")
    for group in sorted(ownership_pairs):
        print(f"{group:28} {ownership_pairs[group]:15} {ownership_slow[group]:20}")
    for key, row in steps.items():
        row.update(_describe_agreement(agreements.get(key)))
    _export_steps(steps, output.with_name("decode-step4.csv"))
    _export_full_events(directory, output, {entry[0] for entries in ranks_by_row for entry in entries})
    _print_eager_reasons(steps)
    if invalid:
        raise ValueError(f"{invalid} requests have missing or ambiguous D observations; see {output}")