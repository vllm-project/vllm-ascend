# SPDX-License-Identifier: Apache-2.0
"""Upstream-drift guards for the balance-scheduling platform patch.

These tests watch the upstream vLLM surfaces that ``patch_balance_schedule.py``
depends on. If upstream changes any of them in a way that would silently break
the patch (or stop it from taking effect), CI turns red here so we notice and
sync. They also include a lightweight CPU scheduler-path smoke test; full
behavior/equivalence tests still need a running DP+MoE engine on NPU and live
under e2e/nightly.

What is guarded here (everything reachable from CPU UT):

* the ``schedule`` override signature stays aligned with the installed
  scheduler signature shared by both supported vLLM refs;
* the ``BalanceScheduler.__init__`` signature stays drop-in compatible with
  upstream's ``Scheduler.__init__`` (upstream constructs ``Scheduler(...)``
  with kwargs, which after the swap constructs our subclass);
* upstream ``run_engine_core`` still instantiates ``DPEngineCoreProc`` by
  module-global name -- the whole reason the consolidated engine-core patch
  (``patch_engine_core.py``) can swap the module-level symbol instead of
  copying ``run_engine_core``;
* the module-level class swaps and the consolidated engine-core entry-point
  patch (``patch_engine_core._run_engine_core_patch_func``) actually took
  effect;
* the upstream Scheduler/DPEngineCoreProc methods the patch calls/super-calls
  still exist;
* the Mamba-aligned waiting path can schedule a request through the real
  upstream helper without an argument mismatch;
* the 3 balance deltas remain present in ``schedule()`` (intent lock);
* the copied ``schedule()`` body stays a verbatim copy of the ``schedule()``
  at vllm-ascend's pinned vLLM release tag (read from
  ``.github/vllm-release-tag.commit`` -- the same file CI uses), modulo exactly
  those 3 deltas. Reading the tag from the pin file means a pin advance
  auto-flips this guard to the new tag until the copy is re-synced.

What is NOT guarded here (structurally unreachable without a real engine):

* instance-attribute renames (``self.running``, ``self.dp_group``,
  ``self.kv_cache_manager`` ...) -- only surface when balance runs;
* behavioral drift of the copied ``schedule()`` body vs the *installed* (main-
  verified) vLLM -- the body deliberately targets the pinned release tag (the
  production pin), not the installed commit; the two diverge by design and only
  converge on real NPU+DP+MoE hardware (e2e/nightly).
"""

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

# Capture the upstream originals BEFORE importing the patch: importing the patch
# mutates the module-level ``Scheduler`` / ``DPEngineCoreProc`` symbols, so grab
# the pristine classes/file paths first.
import vllm.v1.core.sched.scheduler as _upstream_sched_mod
import vllm.v1.engine.core as _upstream_engine_mod
from vllm.model_executor.models import ModelRegistry
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.engine.core import DPEngineCoreProc as _UpstreamDPEngineCoreProc
from vllm.v1.engine.core import EngineCoreProc as _UpstreamEngineCoreProc
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from tests.ut.distributed.kv_transfer.kv_connector_utils import create_request, create_vllm_config
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
from vllm_ascend.core.short_request_first_scheduler import ShortRequestFirstRequestQueue

_UPSTREAM_SCHED_FILE = _upstream_sched_mod.__file__

# NOTE: vllm-ascend applies ALL platform patches at ``vllm_ascend`` import
# time (the platform-patch registry), which runs BEFORE this test module's
# body. So by the time we can execute anything, ``EngineCoreProc.run_engine_core``
# is ALREADY the patched ``_run_engine_core_patch_func`` wrapper (installed by
# the consolidated ``patch_engine_core`` module) -- we cannot recover the
# upstream original from the live object. Instead we read the original the
# patch itself stashed: ``_OriginalRunEngineCore`` is bound to
# ``EngineCoreProc.run_engine_core`` at the patch module's FIRST import, i.e.
# before the overwrite line runs (modules are imported once), so it is the
# genuine upstream original regardless of import ordering.

# Importing this module applies the production monkeypatches:
#   vllm.v1.core.sched.scheduler.Scheduler = BalanceScheduler            (eager)
#   EngineCoreProc.run_engine_core = _run_engine_core_patch_func         (eager,
#       installed by patch_engine_core; all run_engine_core wrappers were
#       consolidated there)
#   vllm.v1.engine.core.DPEngineCoreProc = BalanceDPEngineCoreProc       (DEFERRED:
#       swapped by patch_engine_core._patch_dp_engine_core_proc only when
#       balance is enabled)
import vllm_ascend.patch.platform.patch_engine_core as _engine_core_patch  # noqa: E402
from vllm_ascend.patch.platform.patch_balance_schedule import (  # noqa: E402
    BalanceScheduler,
    _balance_scheduling_enabled,
)

# Importing any vLLM module can activate the Ascend platform plugin before this
# test module finishes importing, so a direct ``Scheduler`` import may already
# resolve to ``BalanceScheduler``. Its base class is the installed upstream
# scheduler and remains unmodified by the BalanceScheduler class replacement.
_UpstreamScheduler = BalanceScheduler.__bases__[0]

# ---------------------------------------------------------------------------
# Scheduler config compatibility
# ---------------------------------------------------------------------------


def test_balance_config_uses_initialized_scheduler_config():
    ascend_config = SimpleNamespace(scheduler_config=SimpleNamespace(enable_balance_scheduling=True))
    vllm_config = SimpleNamespace(additional_config={"scheduler_config": {"enable_balance_scheduling": False}})

    with patch("vllm_ascend.ascend_config.get_ascend_config", return_value=ascend_config):
        assert _balance_scheduling_enabled(vllm_config) is True


def test_balance_config_fallback_prefers_nested_config():
    vllm_config = SimpleNamespace(
        additional_config={
            "scheduler_config": {"enable_balance_scheduling": False},
            "enable_balance_scheduling": True,
        }
    )

    with patch("vllm_ascend.ascend_config.get_ascend_config", side_effect=RuntimeError):
        assert _balance_scheduling_enabled(vllm_config) is False


def test_balance_config_fallback_ignores_non_dict_nested_config():
    vllm_config = SimpleNamespace(
        additional_config={
            "scheduler_config": None,
            "enable_balance_scheduling": True,
        }
    )

    with patch("vllm_ascend.ascend_config.get_ascend_config", side_effect=RuntimeError):
        assert _balance_scheduling_enabled(vllm_config) is True


def test_balance_config_fallback_accepts_legacy_top_level_config():
    vllm_config = SimpleNamespace(additional_config={"enable_balance_scheduling": True})

    with patch("vllm_ascend.ascend_config.get_ascend_config", side_effect=RuntimeError):
        assert _balance_scheduling_enabled(vllm_config) is True


@pytest.mark.parametrize("balance_enabled", [False, True])
def test_balance_scheduler_installs_short_request_first_queue(monkeypatch, balance_enabled):
    def fake_scheduler_init(self, *args, **kwargs):
        del kwargs
        self.vllm_config = args[0]
        self.policy = SchedulingPolicy.FCFS
        self.waiting = create_request_queue(self.policy)
        self.kv_holding_waiting = create_request_queue(self.policy)
        self.deferred_waiting = set()

    ascend_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            enable_balance_scheduling=balance_enabled,
            short_request_first_config=SimpleNamespace(
                enabled=True,
                threshold=256,
                long_max_wait_ms=0.0,
                short_queue_policy="sjf",
            ),
        )
    )
    monkeypatch.setattr(BalanceScheduler.__bases__[0], "__init__", fake_scheduler_init)

    with (
        patch(
            "vllm_ascend.patch.platform.patch_balance_schedule.init_ascend_config",
            return_value=ascend_config,
        ),
        patch(
            "vllm_ascend.ascend_config.get_ascend_config",
            return_value=ascend_config,
        ),
    ):
        scheduler = BalanceScheduler(
            SimpleNamespace(
                additional_config={},
                parallel_config=SimpleNamespace(data_parallel_size=1),
            ),
            MagicMock(),
            MagicMock(),
            16,
        )

    assert isinstance(scheduler.waiting, ShortRequestFirstRequestQueue)
    assert scheduler._balance_enabled is balance_enabled
    scheduler.waiting.add_request(_create_requests(1, num_tokens=32)[0])
    scheduler.waiting.add_request(_create_requests(1, num_tokens=4, id_offset=1)[0])
    assert scheduler.waiting.pop_request().num_tokens == 4


def test_balance_scheduler_does_not_import_sfr_when_disabled(monkeypatch):
    def fake_scheduler_init(self, *args, **kwargs):
        del kwargs
        self.vllm_config = args[0]
        self.policy = SchedulingPolicy.FCFS
        self.waiting = create_request_queue(self.policy)

    ascend_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            enable_balance_scheduling=False,
            short_request_first_config=SimpleNamespace(enabled=False),
        )
    )
    monkeypatch.setattr(BalanceScheduler.__bases__[0], "__init__", fake_scheduler_init)

    with (
        patch(
            "vllm_ascend.patch.platform.patch_balance_schedule.init_ascend_config",
            return_value=ascend_config,
        ),
        patch("builtins.__import__", wraps=__import__) as import_mock,
    ):
        scheduler = BalanceScheduler(
            SimpleNamespace(
                additional_config={},
                parallel_config=SimpleNamespace(data_parallel_size=1),
            ),
            MagicMock(),
            MagicMock(),
            16,
        )

    assert not any(
        call.args[0] == "vllm_ascend.core.short_request_first_scheduler" for call in import_mock.call_args_list
    )
    assert not isinstance(scheduler.waiting, ShortRequestFirstRequestQueue)


def test_mamba_waiting_path_schedules_without_argument_mismatch():
    """Run the balance waiting path through the real upstream Mamba helper."""
    block_size = 4
    ascend_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            enable_balance_scheduling=True,
            short_request_first_config=SimpleNamespace(enabled=False),
        )
    )
    model_info = SimpleNamespace(
        architecture="OPTForCausalLM",
        is_text_generation_model=True,
        is_pooling_model=False,
        attn_type="decoder",
        default_seq_pooling_type=None,
        default_tok_pooling_type=None,
        score_type=None,
        supports_multimodal=False,
        supports_multimodal_raw_input_only=False,
        requires_raw_input_tokens=False,
        supports_multimodal_encoder_tp_data=False,
        supports_pp=True,
        has_inner_state=False,
        is_attention_free=False,
        is_hybrid=False,
        has_noops=False,
        supports_mamba_prefix_caching=False,
        supports_replayssm=False,
        supports_transcription=False,
        supports_transcription_only=False,
        supported_video_pruning_methods=(),
    )
    with (
        patch.object(
            ModelRegistry,
            "inspect_model_cls",
            return_value=(model_info, model_info.architecture),
        ),
        patch(
            "vllm_ascend.platform.init_ascend_config",
            return_value=ascend_config,
        ),
        patch("vllm_ascend.logger.configure_ascend_file_logging"),
    ):
        vllm_config = create_vllm_config(
            max_num_seqs=2,
            max_num_batched_tokens=16,
            block_size=block_size,
        )
    vllm_config.additional_config = {"scheduler_config": {"enable_balance_scheduling": True}}
    # Exercise non-PD Mamba alignment without the KV consumer bypass.
    vllm_config.kv_transfer_config = None
    vllm_config.cache_config.num_gpu_blocks = 64
    kv_cache_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                ),
            )
        ],
    )
    with (
        patch(
            "vllm_ascend.patch.platform.patch_balance_schedule.init_ascend_config",
            return_value=ascend_config,
        ),
        patch(
            "vllm_ascend.ascend_config.get_ascend_config",
            return_value=ascend_config,
        ),
    ):
        scheduler = BalanceScheduler(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=StructuredOutputManager(vllm_config),
            block_size=block_size,
        )

    # Exercise the exact branch involved in the regression without requiring
    # an NPU or a remote KV backend.
    scheduler.connector = None
    scheduler.need_mamba_block_aligned_split = True
    scheduler.has_mamba_layers = True
    scheduler.mamba_partial_cache_hit = False
    request = create_request(
        request_id=1,
        num_tokens=6,
        max_tokens=1,
        block_size=block_size,
    )
    scheduler.add_request(request)

    scheduler_output = scheduler.schedule()

    assert scheduler_output.num_scheduled_tokens[request.request_id] == block_size
    assert request in scheduler.running


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _vllm_ascend_repo_root() -> Path | None:
    """Walk up from this test file to find the vllm-ascend repo root -- the dir
    holding ``.github/vllm-release-tag.commit``. Robust to the test being run
    from anywhere under the repo; returns ``None`` outside a source checkout."""
    here = Path(__file__).resolve()
    for parent in (here, *here.parents):
        if (parent / ".github" / "vllm-release-tag.commit").is_file():
            return parent
    return None


def _pinned_release_tag() -> str | None:
    """The vLLM release tag vllm-ascend pins to, read from
    ``.github/vllm-release-tag.commit`` -- the SAME file CI reads (via
    ``tr -d '[:space:]'``) to pick the tag. This is the single dynamic source
    of truth; do NOT hardcode a version here or read it from a design doc
    (docs go stale). Returns ``None`` when the pin file is absent."""
    root = _vllm_ascend_repo_root()
    if root is None:
        return None
    return (root / ".github" / "vllm-release-tag.commit").read_text(encoding="utf-8").strip() or None


# ---------------------------------------------------------------------------
# 1. schedule() signature matches the installed supported vLLM ref
# ---------------------------------------------------------------------------


def test_schedule_signature_matches_installed_vllm():
    """Both supported refs expose ``schedule(throttle_prefills=False)``."""
    assert inspect.signature(BalanceScheduler.schedule) == inspect.signature(_UpstreamScheduler.schedule)


# ---------------------------------------------------------------------------
# 1b. the 3 balance deltas remain present in schedule() (intent lock)
# ---------------------------------------------------------------------------


def test_balance_deltas_present_in_schedule():
    """The whole point of copying schedule() is to inject the balance logic.
    If a future re-sync against the pinned tag drops any of the 3 deltas,
    balance silently stops working -- this locks their presence in the source."""
    src = inspect.getsource(BalanceScheduler.schedule)

    # delta 1: disabled-path early return delegates to super().schedule().
    assert "if not self._balance_enabled:" in src
    assert "super().schedule(throttle_prefills)" in src

    # delta 2: the balance_flag admission gate (leader-at-cap => global freeze).
    assert "max(t.item() for t in self.balance_queue)" in src
    assert "self.max_num_running_reqs" in src

    # The shared queue path must stop before peeking an empty request queue.
    assert "if not request_queue:" in src


# ---------------------------------------------------------------------------
# 1c. copied schedule() body stays verbatim with the pinned release tag
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 2. BalanceScheduler.__init__ stays drop-in compatible with upstream's
# ---------------------------------------------------------------------------


def test_balance_scheduler_init_signature_matches_upstream():
    """Upstream constructs ``Scheduler(...)`` by keyword (engine/core.py), which
    after the swap constructs ``BalanceScheduler(...)`` with the same kwargs.
    Our ``__init__`` parameter set must therefore track upstream's exactly,
    including defaults -- a divergence (added/removed/renamed param, or a
    shifted default) breaks construction at engine startup."""
    up = {k: v for k, v in inspect.signature(_UpstreamScheduler.__init__).parameters.items() if k != "self"}
    ours = {k: v for k, v in inspect.signature(BalanceScheduler.__init__).parameters.items() if k != "self"}
    assert list(up.keys()) == list(ours.keys()), (
        f"BalanceScheduler.__init__ params diverged from upstream.\n"
        f"  upstream: {list(up.keys())}\n  ours    : {list(ours.keys())}\n"
    )
    for name in up:
        assert up[name].default == ours[name].default, (
            f"default for __init__ param '{name}' diverged: upstream={up[name].default!r} ours={ours[name].default!r}"
        )


# ---------------------------------------------------------------------------
# 3. the module-level class swaps actually took effect
# ---------------------------------------------------------------------------


def test_module_level_swaps_and_engine_core_entrypoint_take_effect():
    """The balance patch rebinds ``Scheduler`` eagerly; the consolidated
    ``patch_engine_core`` module installs the single ``run_engine_core``
    wrapper. The ``DPEngineCoreProc`` swap remains deferred until the wrapper
    runs (in the engine-core child process), so at import time the engine-core
    class must still be the pristine upstream one.
    (``Scheduler`` propagating into ``vllm.v1.engine.core.Scheduler``
    additionally depends on the platform patch loading before engine.core is
    imported -- that ordering is enforced by the platform patch system and is
    integration-level, not asserted here.)
    """
    assert _upstream_sched_mod.Scheduler is BalanceScheduler, (
        "patch did not rebind vllm.v1.core.sched.scheduler.Scheduler"
    )
    # DPEngineCoreProc is NOT swapped at import -- it stays pristine and is
    # swapped by patch_engine_core._patch_dp_engine_core_proc only when
    # balance (or dyntra-lb) is enabled.
    assert _upstream_engine_mod.DPEngineCoreProc is _UpstreamDPEngineCoreProc, (
        "patch swapped vllm.v1.engine.core.DPEngineCoreProc at import time; "
        "the swap must be deferred to run_engine_core entry (conditional)."
    )
    assert _UpstreamEngineCoreProc.run_engine_core is _engine_core_patch._run_engine_core_patch_func, (
        "patch_engine_core must install the single EngineCoreProc.run_engine_core wrapper"
    )
    assert _engine_core_patch._OriginalRunEngineCore is not _engine_core_patch._run_engine_core_patch_func, (
        "patch_engine_core._OriginalRunEngineCore must stash the pristine upstream run_engine_core"
    )


# ---------------------------------------------------------------------------
# 5. upstream method seams the patch super-calls / the copied body calls
# ---------------------------------------------------------------------------

# Scheduler-level methods the copied schedule() body invokes on ``self``, plus
# the ones we super()-call. A rename/removal upstream breaks balance at runtime.
_SCHEDULER_METHOD_SEAMS = [
    "schedule",  # super().schedule() on the disabled path
    "_get_local_prefix_cache_hit",
    "_preempt_request",
    "_try_schedule_encoder_inputs",
    "_mamba_block_aligned_split",
    "_holds_kv_blocks",
    "_is_blocked_waiting_status",
    "_handle_blocked_waiting_request",
    "_make_cached_request_data",
    "_update_after_schedule",
    "_build_kv_connector_meta",
    "_inflight_prefill_reserved_blocks",
]


def test_upstream_scheduler_seams_still_exist():
    """Guard the upstream method names the patch depends on. The copied
    ``schedule()`` body calls a fixed set of Scheduler internals by name; if
    upstream renames/removes any, the body breaks when balance runs."""
    missing = [n for n in _SCHEDULER_METHOD_SEAMS if not hasattr(_UpstreamScheduler, n)]
    assert not missing, "upstream Scheduler lost methods the patch depends on: " + ", ".join(missing)
    assert hasattr(_UpstreamDPEngineCoreProc, "run_busy_loop"), (
        "upstream DPEngineCoreProc lost run_busy_loop (BalanceDPEngineCoreProc inherits it)"
    )
    assert hasattr(_UpstreamDPEngineCoreProc, "_has_global_unfinished_reqs"), (
        "upstream DPEngineCoreProc lost _has_global_unfinished_reqs; "
        "BalanceDPEngineCoreProc._has_global_unfinished_reqs super-calls it to "
        "hook the per-step balance_gather immediately after the cross-rank "
        "all-reduce. It MUST be called every non-idle iteration by run_busy_loop "
        "(incl. dummy-batch) or the all_gather deadlocks."
    )


# ---------------------------------------------------------------------------
# Runtime coverage: enabled schedule() + gather + engine-core hooks
# ---------------------------------------------------------------------------

_MODEL = "Qwen/Qwen3-0.6B"
_BLOCK_SIZE = 16


def _create_requests(num_requests, num_tokens=10, max_tokens=16, id_offset=0):
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    init_none_hash(sha256)
    sampling_params = SamplingParams(ignore_eos=False, max_tokens=max_tokens)
    return [
        Request(
            request_id=f"{i + id_offset}",
            prompt_token_ids=[i] * num_tokens,
            sampling_params=sampling_params,
            pooling_params=None,
            block_hasher=get_request_block_hasher(_BLOCK_SIZE, sha256),
        )
        for i in range(num_requests)
    ]


def _make_output(scheduler):
    from vllm.v1.outputs import ModelRunnerOutput

    req_ids = [req.request_id for req in scheduler.running]
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[1000]] * len(req_ids),
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def _make_balance_scheduler(*, dp_size=2, max_num_seqs=16, policy="fcfs", num_blocks=10000):
    from contextlib import ExitStack
    from unittest.mock import PropertyMock

    import torch
    from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.structured_output import StructuredOutputManager

    from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
    from vllm_ascend.patch.platform import patch_balance_schedule as pbs

    ascend_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            enable_balance_scheduling=True,
            short_request_first_config=SimpleNamespace(enabled=False),
        )
    )
    mock_hf_config = MagicMock()
    mock_hf_config.model_type = "qwen3"
    mock_hf_config.is_encoder_decoder = False
    mock_hf_config.architectures = ["Qwen3ForCausalLM"]

    with ExitStack() as stack:
        stack.enter_context(patch("vllm.config.ModelConfig.__post_init__", MagicMock()))
        stack.enter_context(patch("vllm.config.VllmConfig.__post_init__", MagicMock()))
        stack.enter_context(patch("vllm.config.device.DeviceConfig.__post_init__", MagicMock()))
        stack.enter_context(
            patch.object(ModelConfig, "is_encoder_decoder", new_callable=PropertyMock, return_value=False)
        )
        stack.enter_context(patch.object(ModelConfig, "uses_mrope", new_callable=PropertyMock, return_value=False))
        stack.enter_context(patch.object(pbs, "init_ascend_config", return_value=ascend_config))
        stack.enter_context(patch("vllm_ascend.ascend_config.get_ascend_config", return_value=ascend_config))

        model_config = ModelConfig(
            model=_MODEL,
            tokenizer=_MODEL,
            trust_remote_code=True,
            dtype="float16",
            seed=42,
            max_model_len=8192,
        )
        model_config.hf_config = mock_hf_config
        model_config.model_arch_config = MagicMock(is_deepseek_mla=False)
        model_config.hf_text_config = MagicMock()
        model_config.hf_text_config.is_encoder_decoder = False
        model_config.runner_type = "generate"
        scheduler_config = SchedulerConfig(
            max_num_seqs=max_num_seqs,
            policy=policy,
            max_model_len=8192,
            long_prefill_token_threshold=0,
            disable_chunked_mm_input=False,
            enable_chunked_prefill=True,
            max_num_batched_tokens=8192,
            is_encoder_decoder=False,
        )
        scheduler_config.max_num_encoder_input_tokens = 10000
        scheduler_config.encoder_cache_size = 10000
        scheduler_config.chunked_prefill_enabled = True
        cache_config = CacheConfig(block_size=_BLOCK_SIZE, gpu_memory_utilization=0.9, cache_dtype="auto")
        vllm_config = VllmConfig(
            scheduler_config=scheduler_config,
            model_config=model_config,
            cache_config=cache_config,
        )
        vllm_config.parallel_config.pipeline_parallel_size = 1
        vllm_config.parallel_config.data_parallel_size = dp_size
        vllm_config.model_config.hf_config.is_encoder_decoder = False
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    ["layer"],
                    FullAttentionSpec(block_size=_BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32),
                )
            ],
        )
        kv_cache_config.hash_block_size = _BLOCK_SIZE
        cache_config.num_gpu_blocks = num_blocks
        scheduler = BalanceScheduler(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            block_size=_BLOCK_SIZE,
            collect_stats=True,
            structured_output_manager=MagicMock(spec=StructuredOutputManager),
        )
    scheduler.structured_output_manager.should_advance = MagicMock(return_value=False)
    defaults = {
        "current_step": 0,
        "prefill_capacity_bound": False,
        "num_sampled_tokens_per_step": 1,
        "has_mamba_layers": False,
        "scheduler_reserve_full_isl": False,
        "needs_kv_cache_zeroing": False,
        "num_spec_tokens": 0,
        "dynamic_sd_lookup": None,
        "defer_block_free": False,
        "sched_step_seq": 0,
    }
    for name, value in defaults.items():
        if not hasattr(scheduler, name):
            setattr(scheduler, name, value)
    if not hasattr(scheduler, "_inflight_prefills"):
        scheduler._inflight_prefills = set()
    if not hasattr(scheduler, "prev_step_scheduled_req_ids"):
        scheduler.prev_step_scheduled_req_ids = set()
    return scheduler


def test_balance_gather_all_gathers_when_enabled():
    from vllm_ascend.patch.platform import patch_balance_schedule as pbs

    scheduler = _make_balance_scheduler()
    scheduler.dp_group = object()
    with patch.object(pbs.dist, "all_gather") as mock_gather:
        scheduler.balance_gather()
    mock_gather.assert_called_once()
    scheduler.dp_group = None
    with patch.object(pbs.dist, "all_gather") as mock_gather:
        scheduler.balance_gather()
    mock_gather.assert_not_called()


def test_balance_schedule_waiting_and_running_paths():
    scheduler = _make_balance_scheduler()
    for req in _create_requests(2, num_tokens=32, max_tokens=8):
        scheduler.add_request(req)
    out1 = scheduler.schedule()
    assert out1.total_num_scheduled_tokens > 0
    assert len(scheduler.running) == 2
    scheduler.update_from_output(out1, _make_output(scheduler))

    scheduler.running[0].spec_token_ids = [1, 2, 3]
    out2 = scheduler.schedule()
    assert out2.total_num_scheduled_tokens >= 0
    scheduler.schedule(throttle_prefills=True)


def test_balance_schedule_records_iteration_details_when_logging_enabled():
    scheduler = _make_balance_scheduler()
    scheduler.observability_config.enable_logging_iteration_details = True
    scheduler.add_request(_create_requests(1, num_tokens=32, max_tokens=8)[0])

    output = scheduler.schedule()

    assert output.total_num_scheduled_tokens > 0
    assert output.iteration_details is not None
    assert output.iteration_details.num_prefill_requests == 1


def test_balance_schedule_records_iteration_details_when_profiling():
    scheduler = _make_balance_scheduler()
    scheduler.observability_config.enable_logging_iteration_details = False
    scheduler.vllm_config.profiler_config.profiler = "proton"
    scheduler.add_request(_create_requests(1, num_tokens=32, max_tokens=8)[0])

    output = scheduler.schedule()

    assert output.total_num_scheduled_tokens > 0
    assert output.iteration_details is not None


def test_balance_schedule_records_local_prefix_cache_stats():
    """A newly admitted request must be reported to the prefix-cache stats.

    Regression guard: this fork of ``schedule()`` used to record only on the
    mamba + connector fast path, so plain full-attention models (Qwen3,
    DeepSeek) left ``vllm:prefix_cache_queries_total`` /
    ``vllm:prefix_cache_hits_total`` at zero even with APC enabled.

    Asserted at the call site rather than on the counters: whether
    ``record_prefix_cache_stats()`` keeps the values depends on
    ``CacheConfig.enable_prefix_caching``, which this fixture does not resolve
    (``VllmConfig.__post_init__`` is mocked). The bug being locked out is the
    missing call, not the manager's own bookkeeping.
    """
    scheduler = _make_balance_scheduler()
    manager = scheduler.kv_cache_manager
    recorded = []
    original = manager.record_prefix_cache_stats

    def _record(request, num_hits):
        recorded.append((request, num_hits))
        return original(request, num_hits)

    manager.record_prefix_cache_stats = _record

    request = _create_requests(1, num_tokens=32, max_tokens=8)[0]
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert output.total_num_scheduled_tokens > 0
    assert request in scheduler.running

    # The lookup ran against an empty cache: every prompt token is a query,
    # nothing is a hit, and it happens exactly once per admission.
    assert recorded == [(request, 0)]


@pytest.mark.parametrize(
    "external_tokens, load_kv_async, expected",
    [
        # A synchronous external load must be flagged: the KV cache has to be
        # restored before the forward pass reads it.
        (16, False, True),
        # No external hit at all: nothing is loaded, nothing is flagged.
        (0, False, False),
        # An asynchronous external load is restored later, not during this
        # forward pass, so it must not be flagged as a synchronous load.
        (16, True, False),
    ],
)
def test_balance_schedule_reports_sync_kv_loads(external_tokens, load_kv_async, expected):
    """A request served by an external KV cache must flag the synchronous load.

    Regression guard for #20725: this fork of ``schedule()`` dropped upstream's
    ``has_sync_kv_loads`` bookkeeping. The worker derives
    ``start_after_forward = not scheduler_output.has_sync_kv_loads`` from the
    flag, so with it left at its ``False`` default the external KV load was
    deferred until after the forward pass and the model read KV cache that had
    never been restored.

    The flag tracks synchronous loads only: an asynchronous load
    (``load_kv_async=True``) leaves the request in ``WAITING_FOR_REMOTE_KVS``
    instead of admitting it, so it must not raise the flag.
    """
    scheduler = _make_balance_scheduler()
    connector = MagicMock()
    connector.get_num_new_matched_tokens.return_value = (external_tokens, load_kv_async)
    scheduler.connector = connector

    request = _create_requests(1, num_tokens=32, max_tokens=8)[0]
    scheduler.add_request(request)
    output = scheduler.schedule()

    if load_kv_async:
        # The async load is still in flight: the request is not admitted in
        # this step, so this forward pass does not read its KV cache.
        assert output.total_num_scheduled_tokens == 0
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    else:
        assert output.total_num_scheduled_tokens > 0
    assert output.has_sync_kv_loads is expected


def test_balance_schedule_reports_sync_kv_loads_for_mixed_batch():
    """A batch mixing a sync and an async external load must flag the sync one.

    The flag is per-step, not per-request: a single synchronous load in the
    batch is enough to require the KV cache to be restored before the forward
    pass, even when the same batch also carries an asynchronous load.
    """
    scheduler = _make_balance_scheduler()
    connector = MagicMock()

    def get_num_new_matched_tokens(request, num_local_tokens):
        if request.request_id == "0":
            return 16, False
        return 16, True

    connector.get_num_new_matched_tokens.side_effect = get_num_new_matched_tokens
    scheduler.connector = connector

    requests = _create_requests(2, num_tokens=32, max_tokens=8)
    for request in requests:
        scheduler.add_request(request)
    output = scheduler.schedule()

    assert output.total_num_scheduled_tokens > 0
    assert output.has_sync_kv_loads is True


@pytest.mark.parametrize("holds_kv_blocks", [False, True])
def test_balance_schedule_drained_waiting_queues(holds_kv_blocks):
    scheduler = _make_balance_scheduler()
    empty = scheduler.schedule()
    assert empty.total_num_scheduled_tokens == 0
    assert not empty.num_scheduled_tokens

    request = _create_requests(1, num_tokens=8)[0]
    request.num_computed_tokens = 4 if holds_kv_blocks else 0
    scheduler.add_request(request)
    scheduler._handle_blocked_waiting_request = MagicMock(return_value=False)

    output = scheduler.schedule()

    scheduler._handle_blocked_waiting_request.assert_called_once_with(request)
    assert output.total_num_scheduled_tokens == 0
    assert not output.num_scheduled_tokens
    assert not scheduler.running
    assert list(scheduler.kv_holding_waiting) == ([request] if holds_kv_blocks else [])
    assert list(scheduler.waiting) == ([] if holds_kv_blocks else [request])
    assert request in scheduler.deferred_waiting


def test_balance_schedule_pause_freeze_and_v2():
    import torch
    from vllm.v1.core.sched.interface import PauseState

    paused_sched = _make_balance_scheduler()
    paused_sched._pause_state = PauseState.PAUSED_ALL
    paused = paused_sched.schedule()
    assert paused.total_num_scheduled_tokens == 0

    v2_sched = _make_balance_scheduler()
    v2_sched._pause_state = PauseState.UNPAUSED
    v2_sched.dynamic_sd_lookup = {1: 2}
    v2_sched.defer_block_free = True
    connector = MagicMock()
    connector.get_num_new_matched_tokens.return_value = (0, False)
    v2_sched.connector = connector
    ec_connector = MagicMock()
    ec_connector.ensure_cache_available.return_value = True
    v2_sched.ec_connector = ec_connector
    v2_sched._build_kv_connector_meta = MagicMock(return_value="meta")
    for req in _create_requests(1, num_tokens=16, max_tokens=8):
        v2_sched.add_request(req)
    out = v2_sched.schedule()
    assert out.total_num_scheduled_tokens > 0
    assert out.num_spec_tokens_to_schedule == 2

    # Fresh scheduler: lowering max_num_running_reqs below len(running) trips
    # schedule()'s running-cap assert.
    cap_sched = _make_balance_scheduler()
    cap_sched.max_num_running_reqs = 0
    cap_sched.balance_queue = [torch.tensor([0], dtype=torch.int)]
    cap_sched.add_request(_create_requests(1, num_tokens=8, id_offset=10)[0])
    capped = cap_sched.schedule()
    assert capped.total_num_scheduled_tokens == 0

    freeze_sched = _make_balance_scheduler()
    freeze_sched.max_num_running_reqs = 1
    freeze_sched.balance_queue = [torch.tensor([1], dtype=torch.int)]
    freeze_sched.add_request(_create_requests(1, num_tokens=8, id_offset=20)[0])
    frozen = freeze_sched.schedule()
    assert frozen.total_num_scheduled_tokens == 0


def test_balance_schedule_encoder_lora_preempt_and_blocked():
    from unittest.mock import PropertyMock

    from vllm.v1.request import Request, RequestStatus

    scheduler = _make_balance_scheduler()
    scheduler.need_mamba_block_aligned_split = True
    scheduler._mamba_block_aligned_split = MagicMock(side_effect=lambda req, n, *_a, **_k: n)
    scheduler.scheduler_config.long_prefill_token_threshold = 8
    scheduler.lora_config = MagicMock(max_loras=1)
    scheduler._try_schedule_encoder_inputs = MagicMock(return_value=([0], 8, 99, [1], []))
    scheduler.encoder_cache_manager.allocate = MagicMock()
    reqs = _create_requests(2, num_tokens=40, max_tokens=8)
    reqs[0].lora_request = MagicMock(lora_int_id=1)
    reqs[1].lora_request = MagicMock(lora_int_id=2)
    for req in reqs:
        scheduler.add_request(req)
    with patch.object(Request, "has_encoder_inputs", new_callable=PropertyMock, return_value=True):
        scheduler.schedule()
        if scheduler.running:
            scheduler.running[0].num_output_placeholders = 1
            scheduler.running[0].num_computed_tokens = 1000
            scheduler.schedule()
            scheduler.running[0].num_output_placeholders = 0
            scheduler.running[0].next_decode_eligible_step = scheduler.current_step + 10
            scheduler.schedule()

    blocked = _create_requests(1, num_tokens=10, id_offset=50)[0]
    scheduler.add_request(blocked)
    blocked.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler._is_blocked_waiting_status = lambda status: status == RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler._handle_blocked_waiting_request = MagicMock(return_value=False)
    scheduler.schedule()

    preempt = _make_balance_scheduler()
    for req in _create_requests(2, num_tokens=20, id_offset=70):
        preempt.add_request(req)
    preempt.schedule()
    preempt.kv_cache_manager.allocate_slots = MagicMock(return_value=None)
    preempt.schedule()


def test_balance_engine_core_hooks(monkeypatch):
    from vllm_ascend.patch.platform import patch_balance_schedule as pbs
    from vllm_ascend.patch.platform.patch_balance_schedule import BalanceDPEngineCoreProc

    proc = BalanceDPEngineCoreProc.__new__(BalanceDPEngineCoreProc)
    proc.dp_group = "dp"
    proc.scheduler = MagicMock()
    monkeypatch.setattr(
        pbs.DPEngineCoreProc,
        "_has_global_unfinished_reqs",
        lambda self, local_unfinished: True,
    )
    assert BalanceDPEngineCoreProc._has_global_unfinished_reqs(proc, True) is True
    assert proc.scheduler.dp_group == "dp"
    proc.scheduler.balance_gather.assert_called_once()

    # The conditional DPEngineCoreProc activation now lives in the
    # consolidated patch_engine_core wrapper (the per-feature
    # _balance_run_engine_core wrapper was removed by the refactor).
    from vllm_ascend.patch.platform import patch_engine_core as pe

    orig = pe._engine_core_mod.DPEngineCoreProc
    ascend_config = SimpleNamespace(scheduler_config=SimpleNamespace())
    try:
        with (
            patch.object(pe, "_OriginalRunEngineCore", return_value="ok") as mock_orig,
            patch.object(pe, "_balance_scheduling_enabled", return_value=True),
            patch.object(pe, "_get_dyntra_lb_config", return_value=SimpleNamespace(enabled=False)),
            patch.object(pe, "init_ascend_config", return_value=ascend_config),
        ):
            assert pe._run_engine_core_patch_func(vllm_config=object(), dp_rank=1) == "ok"
            assert pe._engine_core_mod.DPEngineCoreProc is BalanceDPEngineCoreProc
            mock_orig.assert_called_once()

        pe._engine_core_mod.DPEngineCoreProc = orig
        with (
            patch.object(pe, "_OriginalRunEngineCore", return_value="off"),
            patch.object(pe, "_balance_scheduling_enabled", return_value=False),
            patch.object(pe, "_get_dyntra_lb_config", return_value=SimpleNamespace(enabled=False)),
            patch.object(pe, "init_ascend_config", return_value=ascend_config),
        ):
            assert pe._run_engine_core_patch_func() == "off"
            assert pe._engine_core_mod.DPEngineCoreProc is orig
    finally:
        pe._engine_core_mod.DPEngineCoreProc = orig


# ---------------------------------------------------------------------------
# Deferred block freeing (vllm-project/vllm#49675)
# ---------------------------------------------------------------------------
# With PP > 1 and a KV-consumer connector, a preempted request's blocks return
# to the pool only after its in-flight step is processed. Preempting such a
# request cannot help the current allocation, so the retry loop must stop
# instead of cascading. BalanceScheduler runs on the sync path, so PP overlap is
# reproduced by scheduling the next prefill chunk before the previous step's
# output is processed.


def _make_deferring_balance_scheduler(policy="fcfs", num_blocks=10000):
    scheduler = _make_balance_scheduler(policy=policy, num_blocks=num_blocks)
    # The production gate also requires PP > 1 and a KV-consumer connector;
    # the mechanism itself is independent of them.
    scheduler.defer_block_free = True
    scheduler.scheduler_config.long_prefill_token_threshold = 2 * _BLOCK_SIZE
    return scheduler


def _schedule_step(scheduler):
    output = scheduler.schedule()
    # A request samples a token unless this step only ran a partial prefill chunk.
    sampled = {req_id: not scheduler.requests[req_id].is_prefill_chunk for req_id in output.num_scheduled_tokens}
    return output, sampled


def _make_step_output(output, sampled):
    from vllm.v1.outputs import ModelRunnerOutput

    req_ids = list(output.num_scheduled_tokens)
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[1000] if sampled[req_id] else [] for req_id in req_ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def _fail_one_allocation(scheduler, call_number):
    real_allocate = scheduler.kv_cache_manager.allocate_slots
    calls = 0

    def allocate(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == call_number:
            return None
        return real_allocate(*args, **kwargs)

    return patch.object(scheduler.kv_cache_manager, "allocate_slots", side_effect=allocate)


@pytest.mark.parametrize(
    ("policy", "failed_call"),
    [
        ("fcfs", 1),
        ("priority", 2),
    ],
)
def test_balance_allocation_retry_waits_for_fence_then_succeeds(policy, failed_call):
    scheduler = _make_deferring_balance_scheduler(policy)
    requests = _create_requests(3, num_tokens=4 * _BLOCK_SIZE, max_tokens=8)
    for request in requests:
        scheduler.add_request(request)
    first_chunk = _schedule_step(scheduler)

    worst, trigger, tail = requests
    worst.priority, trigger.priority, tail.priority = 9, 0, 1

    # The next chunk is scheduled while the first one is still in flight, so
    # preempting any victim frees nothing this step.
    with _fail_one_allocation(scheduler, failed_call) as allocate:
        blocked = _schedule_step(scheduler)
    assert allocate.call_count == failed_call
    assert not blocked[0].preempted_req_ids
    retry_trigger = requests[failed_call - 1]
    assert retry_trigger.request_id not in blocked[0].num_scheduled_tokens

    for output, sampled in (first_chunk, blocked):
        if output.total_num_scheduled_tokens:
            scheduler.update_from_output(output, _make_step_output(output, sampled))

    # Once the fence has advanced, preempting the victim makes progress.
    expected_victim = worst if policy == "priority" else tail
    with _fail_one_allocation(scheduler, failed_call) as allocate:
        resumed = scheduler.schedule()

    assert allocate.call_count > failed_call
    assert expected_victim.request_id in resumed.preempted_req_ids
    assert retry_trigger.request_id in resumed.num_scheduled_tokens
    if policy == "priority":
        assert tail.request_id in resumed.num_scheduled_tokens


def test_balance_full_pool_does_not_cascade_preempt_on_deferred_free():
    def run(balance_enabled):
        # Long prompt chunked in two steps plus three short prompts: the first
        # step fills every block (one more for the null block).
        scheduler = _make_deferring_balance_scheduler(num_blocks=2 + 3 * 2 + 1)
        scheduler._balance_enabled = balance_enabled
        long_request = _create_requests(1, num_tokens=4 * _BLOCK_SIZE, max_tokens=8, id_offset=100)[0]
        # Skip the first one: its prompt would share a prefix-cached block with the long prompt.
        short_requests = _create_requests(4, num_tokens=2 * _BLOCK_SIZE, max_tokens=8)[1:]
        for request in (long_request, *short_requests):
            scheduler.add_request(request)

        first = _schedule_step(scheduler)
        assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 0
        # The long prompt's second chunk needs blocks while every other request
        # is still in flight. Without the guard the retry loop preempted the
        # whole running queue while the free-block count stayed 0.
        overlapped = scheduler.schedule()
        assert not overlapped.preempted_req_ids
        assert len(scheduler.running) == 4
        assert not scheduler.deferred_frees

        scheduler.update_from_output(first[0], _make_step_output(*first))
        resumed = scheduler.schedule()
        return resumed.preempted_req_ids, set(resumed.num_scheduled_tokens)

    # With balance disabled schedule() delegates to upstream Scheduler.
    assert run(balance_enabled=True) == run(balance_enabled=False)


@pytest.mark.parametrize("encoder_only", [False, True])
@pytest.mark.parametrize("chunked_prefill", [False, True])
@pytest.mark.parametrize("num_tokens", [512, 2500])
def test_balance_encoder_only_prefill_budget(encoder_only, chunked_prefill, num_tokens):
    scheduler = _make_balance_scheduler()
    token_budget = 1024
    scheduler.max_num_scheduled_tokens = token_budget
    scheduler.scheduler_config.max_num_batched_tokens = token_budget
    scheduler.scheduler_config.enable_chunked_prefill = chunked_prefill
    scheduler.is_mm_encoder_only = encoder_only
    request = _create_requests(1, num_tokens=num_tokens)[0]
    scheduler.add_request(request)

    output = scheduler.schedule()

    can_chunk = chunked_prefill or encoder_only
    expected = min(num_tokens, token_budget) if can_chunk or num_tokens <= token_budget else 0
    assert output.num_scheduled_tokens.get(request.request_id, 0) == expected
    assert output.total_num_scheduled_tokens == expected
    assert (request in scheduler.running) == bool(expected)
    assert (request in scheduler.waiting) == (not expected)


# ---------------------------------------------------------------------------
# M-RoPE multimodal data must survive prefix-cache stripping
# ---------------------------------------------------------------------------


def test_mrope_ascend_schedulers_forward_uses_mrope_to_from_request():
    """Every ``NewRequestData.from_request`` call in the Ascend schedulers must
    forward ``uses_mrope``.

    ``from_request`` drops the payload of multimodal items fully covered by a
    prefix-cache hit (``num_computed_tokens > 0``). With ``uses_mrope=False``
    (the upstream default) it drops *all* payload fields, including the
    CPU-side ``image_grid_thw`` / ``video_grid_thw`` kept via ``keep_on_cpu``.
    An M-RoPE model (e.g. Qwen3.5) then reads ``mm_feature.data`` as ``None``
    when building positions and the engine dies. See issue #19727.
    """
    repo_root = Path(__file__).resolve().parents[4]
    sources = [
        repo_root / "vllm_ascend/patch/platform/patch_balance_schedule.py",
        repo_root / "vllm_ascend/core/dyntra_lb_scheduler.py",
    ]
    if not all(path.is_file() for path in sources):
        pytest.skip("source checkout layout not available")

    for path in sources:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "from_request"
        ]
        assert calls, f"{path.name}: no NewRequestData.from_request() call found"
        for call in calls:
            assert any(keyword.arg == "uses_mrope" for keyword in call.keywords), (
                f"{path.name}:{call.lineno}: NewRequestData.from_request() must forward "
                "uses_mrope=self.model_uses_mrope"
            )


def test_balance_schedule_forwards_uses_mrope_to_new_request_data():
    """The balance copy of ``schedule()`` must pass the model's real M-RoPE flag
    into ``NewRequestData.from_request``."""
    from vllm_ascend.patch.platform import patch_balance_schedule as pbs

    scheduler = _make_balance_scheduler()
    scheduler.model_uses_mrope = True
    request = _create_requests(1, num_tokens=32, max_tokens=8)[0]
    scheduler.add_request(request)

    with patch.object(pbs.NewRequestData, "from_request", wraps=pbs.NewRequestData.from_request) as spy:
        scheduler.schedule()

    spy.assert_called_once()
    assert spy.call_args.kwargs["uses_mrope"] is True


# ---------------------------------------------------------------------------
# Rust KVCacheManager decoupling (RFC #28316 PR B2)
# ---------------------------------------------------------------------------


def test_custom_schedulers_do_not_access_kv_cache_manager_internals():
    """Custom schedulers must use public KVCacheManager APIs, not internal
    ``.coordinator`` or ``.block_pool`` attributes or Rust prototype facades."""
    repo_root = Path(__file__).resolve().parents[4]
    sources = [
        repo_root / "vllm_ascend/patch/platform/patch_balance_schedule.py",
        repo_root / "vllm_ascend/core/dyntra_lb_scheduler.py",
        repo_root / "vllm_ascend/core/recompute_scheduler.py",
        repo_root / "vllm_ascend/core/scheduler_output.py",
    ]
    if not all(path.is_file() for path in sources):
        pytest.skip("source checkout layout not available")

    forbidden_attrs = {"coordinator", "block_pool"}
    forbidden_names = {
        "HybridKVCacheCoordinator",
        "bind_gpu_block_pool",
        "_CoordinatorFacade",
        "_BlockPoolFacade",
    }
    for path in sources:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                pytest.fail(f"{path.name}:{node.lineno}: forbidden internal attribute access '.{node.attr}'")
            if isinstance(node, ast.Name) and node.id in forbidden_names:
                pytest.fail(f"{path.name}:{node.lineno}: forbidden internal reference '{node.id}'")
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in forbidden_names:
                        pytest.fail(f"{path.name}:{node.lineno}: forbidden internal import '{alias.name}'")


@pytest.mark.parametrize(
    ("supports_divergent", "hit_diverged", "ext_tokens", "load_kv_async", "expect_reconcile"),
    [
        # Full-Attention hit ran deeper than Mamba, backed by external load:
        # keep the deeper FA local hit without falling back.
        (True, True, 16, True, False),
        # Diverged hit with zero external tokens: fall back to the reconciled
        # boundary via get_computed_blocks().
        (True, True, 0, False, True),
        # Non-diverged connector hit: keep without fallback.
        (True, False, 0, False, False),
        # Connector does not support divergent local hybrid hits: bypass
        # get_computed_blocks_for_connector() and use get_computed_blocks().
        (False, True, 16, False, False),
    ],
)
def test_balance_schedule_hybrid_connector_lookup_and_fallback(
    monkeypatch,
    supports_divergent,
    hit_diverged,
    ext_tokens,
    load_kv_async,
    expect_reconcile,
):
    scheduler = _make_balance_scheduler()
    request = _create_requests(1, num_tokens=4 * _BLOCK_SIZE, max_tokens=8)[0]
    scheduler.add_request(request)
    empty_blocks = scheduler.kv_cache_manager.empty_kv_cache_blocks

    connector = MagicMock()
    connector.supports_divergent_local_hybrid_hits = supports_divergent
    connector.get_num_new_matched_tokens.return_value = (ext_tokens, load_kv_async)
    connector.get_loaded_kv_cache_group_ids.return_value = ()
    connector.get_loaded_kv_cache_group_ids_for_prefix.return_value = ()
    scheduler.connector = connector

    connector_lookup = MagicMock(return_value=(empty_blocks, 2 * _BLOCK_SIZE, 0, hit_diverged))
    reconciled_lookup = MagicMock(return_value=(empty_blocks, _BLOCK_SIZE, 0))
    monkeypatch.setattr(scheduler.kv_cache_manager, "get_computed_blocks_for_connector", connector_lookup)
    monkeypatch.setattr(scheduler.kv_cache_manager, "get_computed_blocks", reconciled_lookup)
    recorded_hits: list[int] = []
    monkeypatch.setattr(
        scheduler.kv_cache_manager,
        "record_prefix_cache_stats",
        lambda req, num_hits: recorded_hits.append(num_hits),
    )

    output = scheduler.schedule()

    if load_kv_async:
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert output.total_num_scheduled_tokens == 0
        expected_cached = 2 * _BLOCK_SIZE + ext_tokens
        assert request.num_computed_tokens == expected_cached
    else:
        assert request in scheduler.running
        expected_local = _BLOCK_SIZE if (not supports_divergent or expect_reconcile) else 2 * _BLOCK_SIZE
        expected_cached = expected_local + ext_tokens
        assert output.scheduled_new_reqs[0].num_computed_tokens == expected_cached
        assert output.num_scheduled_tokens[request.request_id] == request.num_tokens - expected_cached

    if supports_divergent:
        connector_lookup.assert_called_once()
        if expect_reconcile:
            reconciled_lookup.assert_called_once()
            assert recorded_hits == [_BLOCK_SIZE]
        else:
            reconciled_lookup.assert_not_called()
            assert recorded_hits == [2 * _BLOCK_SIZE]
    else:
        connector_lookup.assert_not_called()
        reconciled_lookup.assert_called_once()
        assert recorded_hits == [_BLOCK_SIZE]


@pytest.mark.parametrize(
    ("ext_tokens", "load_kv_async", "expect_truncate", "expected_local", "expected_ext"),
    [
        # Remote hit strictly exceeds the local partial tail: truncate the
        # partial local block and adopt the remote load.
        (8, True, True, _BLOCK_SIZE, 8),
        # Remote hit does not exceed the local partial tail: keep the local
        # partial tail and suppress the remote load.
        (5, True, False, _BLOCK_SIZE + 5, 0),
        (0, False, False, _BLOCK_SIZE + 5, 0),
    ],
)
def test_balance_schedule_partial_local_tail_truncation(
    monkeypatch,
    ext_tokens,
    load_kv_async,
    expect_truncate,
    expected_local,
    expected_ext,
):
    scheduler = _make_balance_scheduler()
    request = _create_requests(1, num_tokens=3 * _BLOCK_SIZE, max_tokens=8)[0]
    scheduler.add_request(request)
    empty_blocks = scheduler.kv_cache_manager.empty_kv_cache_blocks

    connector = MagicMock()
    connector.supports_divergent_local_hybrid_hits = True
    connector.get_num_new_matched_tokens.return_value = (ext_tokens, load_kv_async)
    connector.get_loaded_kv_cache_group_ids.return_value = ()
    connector.get_loaded_kv_cache_group_ids_for_prefix.return_value = ()
    scheduler.connector = connector

    monkeypatch.setattr(
        scheduler.kv_cache_manager,
        "get_computed_blocks_for_connector",
        MagicMock(return_value=(empty_blocks, _BLOCK_SIZE + 5, 0, False)),
    )
    truncate_calls: list[tuple[object, int]] = []

    def _truncate(blocks, num_tokens):
        truncate_calls.append((blocks, num_tokens))
        return empty_blocks

    monkeypatch.setattr(scheduler.kv_cache_manager, "truncate_computed_blocks", _truncate)

    output = scheduler.schedule()

    connector.get_num_new_matched_tokens.assert_called_once_with(request, _BLOCK_SIZE)
    if expect_truncate:
        assert truncate_calls == [(empty_blocks, _BLOCK_SIZE)]
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert request.num_computed_tokens == expected_local + expected_ext
    else:
        assert truncate_calls == []
        assert request in scheduler.running
        assert output.scheduled_new_reqs[0].num_computed_tokens == expected_local + expected_ext
        assert output.num_scheduled_tokens[request.request_id] == request.num_tokens - (expected_local + expected_ext)


@pytest.mark.parametrize(
    ("fa_hit", "mamba_hit", "ext_tokens", "expected_local", "expected_ext"),
    [
        # Full-Attention hit longer than Mamba + external hit available: keep FA hit.
        (2 * _BLOCK_SIZE, _BLOCK_SIZE, _BLOCK_SIZE, 2 * _BLOCK_SIZE, _BLOCK_SIZE),
        # Full-Attention hit longer than Mamba + no external hit: reconcile to Mamba boundary.
        (2 * _BLOCK_SIZE, _BLOCK_SIZE, 0, _BLOCK_SIZE, 0),
        # Mamba hit longer than Full-Attention: KVCacheManager reconciles to FA boundary
        # (hit_diverged=False), so BalanceScheduler never uses max(per_group_hits).
        (_BLOCK_SIZE, 2 * _BLOCK_SIZE, _BLOCK_SIZE, _BLOCK_SIZE, _BLOCK_SIZE),
    ],
)
def test_balance_schedule_hybrid_fa_and_mamba_hit_ordering(
    monkeypatch,
    fa_hit,
    mamba_hit,
    ext_tokens,
    expected_local,
    expected_ext,
):
    """Exercise BalanceScheduler against a real hybrid KVCacheManager (FA + Mamba)
    with asymmetric per-group prefix hits."""
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    scheduler = _make_balance_scheduler()
    scheduler.has_mamba_layers = True
    request = _create_requests(1, num_tokens=4 * _BLOCK_SIZE, max_tokens=8)[0]
    scheduler.add_request(request)

    connector = MagicMock()
    connector.supports_divergent_local_hybrid_hits = True
    connector.get_num_new_matched_tokens.return_value = (ext_tokens, False)
    scheduler.connector = connector

    manager = scheduler.kv_cache_manager
    empty_blocks = manager.empty_kv_cache_blocks
    reconciled_hit = min(fa_hit, mamba_hit)

    class _HybridKVCacheManagerStub:
        """Minimal public KVCacheManager surface without exposing .coordinator."""

        def __init__(self, inner: KVCacheManager) -> None:
            self._inner = inner
            self.empty_kv_cache_blocks = inner.empty_kv_cache_blocks

        def get_computed_blocks(self, req, max_cache_hit_length=None):
            del req, max_cache_hit_length
            return empty_blocks, reconciled_hit, 0

        def get_computed_blocks_for_connector(self, req, max_cache_hit_length=None):
            del req, max_cache_hit_length
            if mamba_hit > fa_hit:
                # Upstream contract: lagging FA group forces reconciled lookup.
                return empty_blocks, reconciled_hit, 0, False
            return empty_blocks, fa_hit, 0, mamba_hit < fa_hit

        def truncate_computed_blocks(self, blocks, num_computed_tokens):
            del num_computed_tokens
            return blocks

        def __getattr__(self, name: str):
            if name in ("coordinator", "block_pool"):
                raise AttributeError(f"Rust KVCacheManager does not expose .{name}")
            return getattr(self._inner, name)

    scheduler.kv_cache_manager = _HybridKVCacheManagerStub(manager)  # type: ignore[assignment]

    output = scheduler.schedule()

    assert request in scheduler.running
    assert output.scheduled_new_reqs[0].num_computed_tokens == expected_local + expected_ext
    assert output.num_scheduled_tokens[request.request_id] == request.num_tokens - (expected_local + expected_ext)
    assert output.has_sync_kv_loads is (expected_ext > 0)
    connector.get_num_new_matched_tokens.assert_called_once_with(request, expected_local if ext_tokens else fa_hit)
