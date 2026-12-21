# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

from .controller import Calibration


@dataclass(frozen=True)
class Config:
    mode: str = "off"
    fixed_cores: int = 20
    initial_cores: int = 20
    safe_cores: int = 20
    candidates: tuple = (20, 24, 28)
    scope: str = "target_decode"
    ep_size: int = 16
    requests_per_rank: int = 64
    verified_drafts_per_request: int = 3
    require_actual_rows: int = 256
    require_low_latency: bool = True
    fast_window_steps: int = 8
    transition_steps: int = 2
    min_residence_steps: int = 32
    slow_window_steps: int = 128
    min_relative_gain: float = 0.02
    max_aba_drift: float = 0.03
    confirmations: int = 2
    trial_budget_steps: int = 64
    trial_budget_period_steps: int = 1024
    event_ring_size: int = 256
    commit_lead_steps: int = 2
    frequency_telemetry: str = "optional"
    calibration: Calibration | None = None
    log_dir: str = "/tmp/megamoe_autocore"
    min_free_mib: int = 512
    min_kv_blocks: int = 0
    profile_startup: bool = False
    group_epoch: int = 1
    lag: int = 5

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw, dict):
            raise ValueError("megamoe_autocore must be a dictionary")
        raw = raw.copy()
        if "candidates" in raw:
            raw["candidates"] = tuple(raw["candidates"])
        raw["calibration"] = Calibration.from_dict(raw.get("calibration"))
        cfg = cls(**raw)
        if (
            not isinstance(cfg.log_dir, str)
            or not cfg.log_dir.strip()
            or cfg.frequency_telemetry not in ("optional", "off")
        ):
            raise ValueError("invalid log directory or unsupported frequency mode")
        if cfg.mode not in ("off", "shadow", "fixed", "adaptive"):
            raise ValueError("use a string mode: off, shadow, fixed, adaptive")
        if (
            cfg.scope != "target_decode"
            or cfg.require_low_latency is not True
            or (
                cfg.ep_size,
                cfg.requests_per_rank,
                cfg.verified_drafts_per_request,
                cfg.require_actual_rows,
                cfg.initial_cores,
                cfg.safe_cores,
            )
            != (16, 64, 3, 256, 20, 20)
        ):
            raise ValueError("unsupported EP16 workload or initial/safe configuration")
        if (
            cfg.candidates != tuple(n for n in (20, 24, 28) if n in cfg.candidates)
            or 20 not in cfg.candidates
            or cfg.fixed_cores not in cfg.candidates
            or any(type(x) is not int for x in cfg.candidates)
        ):
            raise ValueError("expected ordered, unique 20/24/28 tiers including safe and fixed cores")
        for name, value in vars(cfg).items():
            if type(getattr(cls, name)) is int and (
                type(value) is not int or value < (0 if name == "min_kv_blocks" else 1)
            ):
                raise ValueError(f"invalid {name}")
        if cfg.group_epoch > 2**31 - 1 or type(cfg.fixed_cores) is not int or type(cfg.profile_startup) is not bool:
            raise ValueError("invalid epoch or fixed tier")
        arm = cfg.fast_window_steps + cfg.transition_steps
        if not (
            2 <= cfg.commit_lead_steps < arm
            and cfg.confirmations >= 2
            and 3 * arm * cfg.confirmations <= cfg.trial_budget_steps <= cfg.trial_budget_period_steps
            and cfg.event_ring_size > cfg.lag
            and cfg.slow_window_steps >= cfg.fast_window_steps
            and 0 < cfg.min_relative_gain < 1
            and 0 <= cfg.max_aba_drift < 1
        ):
            raise ValueError("invalid confirmation, window, budget, lead or threshold")
        return cfg

    @staticmethod
    def shared_prefix_benchmark(runner):
        """Only the forced-routing recompute benchmark uses a reduced KV budget."""
        transfer = getattr(runner.vllm_config, "kv_transfer_config", None)
        return bool(
            runner.ascend_config.enable_force_eplb
            and transfer is not None
            and transfer.kv_role == "kv_consumer"
            and transfer.kv_connector == "MooncakeConnectorV2"
            and not transfer.get_from_extra_config("local_decode_benchmark", False)
            and not transfer.get_from_extra_config("use_layerwise", False)
            and runner.ascend_config.scheduler_config.recompute_scheduler_enable
            and runner.vllm_config.cache_config.enable_prefix_caching
            and runner.parallel_config.eplb_config.step_interval == 100000
            and runner.parallel_config.eplb_config.use_async
        )

    def check_runner(self, runner):
        transfer = getattr(runner.vllm_config, "kv_transfer_config", None)
        if transfer is not None and (
            transfer.kv_role != "kv_consumer"
            or transfer.kv_connector != "MooncakeConnectorV2"
            or transfer.get_from_extra_config("use_layerwise", False)
        ):
            raise ValueError("autocore requires a non-layerwise MooncakeConnectorV2 consumer or no KV transfer")
        p = runner.parallel_config
        spec = runner.vllm_config.speculative_config
        if (
            p.data_parallel_size != 16
            or not p.enable_expert_parallel
            or p.tensor_parallel_size != 1
            or p.pipeline_parallel_size != 1
            or p.use_ubatching
            or runner.lora_config is not None
            or p.prefill_context_parallel_size != 1
            or p.decode_context_parallel_size != 1
            or getattr(p, "enable_fault_tolerance", False)
            or not p.enable_eplb
            or p.eplb_config.num_redundant_experts != 32
            or (runner.ascend_config.enable_force_eplb and not self.shared_prefix_benchmark(runner))
            or runner.adaptive_verification is not None
            or runner.compilation_config.cudagraph_mode.name != "FULL_DECODE_ONLY"
            or spec is None
            or spec.method != "dspark"
            or runner.num_speculative_steps != 3
            or runner.model_config.architecture != "DeepseekV41ForCausalLM"
        ):
            raise ValueError("autocore requires V4.1 Flash DSpark3 FULL_DECODE_ONLY EP=DP=16 TP=PP=1 R32")
