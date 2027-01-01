import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from tempfile import TemporaryDirectory
from typing import Any

import regex as re
import yaml
from vllm.utils.network_utils import get_open_port, get_open_ports_list

from tests.e2e.common.kv_pool.config import KVPoolConfig, parse_kv_pool_config

CONFIG_BASE_PATH = os.getenv("CONFIG_BASE_PATH") or "tests/SIT/cases/models/configs/Kimi"

logger = logging.getLogger(__name__)

# Default prompts and API args fallback
PROMPTS = [
    "San Francisco is a",
]

API_KEYWORD_ARGS = {
    "max_tokens": 10,
}


@dataclass
class SingleNodeConfig:
    name: str
    model: str
    envs: dict[str, Any] = field(default_factory=dict)
    special_dependencies: dict[str, Any] = field(default_factory=dict)
    prompts: list[str] = field(default_factory=lambda: PROMPTS)
    api_keyword_args: dict[str, Any] = field(default_factory=lambda: API_KEYWORD_ARGS)
    benchmarks: dict[str, Any] = field(default_factory=dict)
    server_cmd: list[str] = field(default_factory=list)
    test_content: list[str] = field(default_factory=lambda: ["completion"])
    service_mode: str = "openai"
    epd_server_cmds: list[list[str]] = field(default_factory=list)
    epd_proxy_args: list[str] = field(default_factory=list)
    # Single-node PD disaggregation: per-instance `vllm serve` arg lists.
    # Each list must start with the model id and carry `--port` plus a
    # `--kv-transfer-config` whose `kv_role` is kv_producer or kv_consumer.
    pd_server_cmds: list[list[str]] = field(default_factory=list)
    # Optional per-instance env overrides, merged over the shared `envs`;
    # pd_server_envs[i] applies to pd_server_cmds[i] (entries may be empty).
    pd_server_envs: list[dict[str, Any]] = field(default_factory=list)
    mm_request: dict[str, Any] = field(default_factory=dict)
    expected_response: dict[str, Any] = field(default_factory=dict)
    kv_pool: KVPoolConfig | None = None
    extra_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        port_keys = ["SERVER_PORT", "ENCODE_PORT", "PD_PORT", "PROXY_PORT", "PREFILL_PORT", "DECODE_PORT"]
        default_keys = [key for key in port_keys if self.envs.get(key) in ("DEFAULT_PORT", None)]
        if self.service_mode == "epd":
            # YAML accepts integer port overrides, but Popen needs strings in env.
            for key in port_keys:
                if key not in default_keys:
                    self.envs[key] = str(self.envs[key])
        if self.service_mode == "epd" and default_keys:
            # Before any service binds, individual probes can all return VLLM_PORT.
            # Request a full group so excluding explicitly configured ports leaves enough candidates.
            configured = {int(self.envs[key]) for key in port_keys if key not in default_keys}
            available = (port for port in get_open_ports_list(len(port_keys)) if port not in configured)
            for key in default_keys:
                self.envs[key] = str(next(available))
        else:
            for env_key in default_keys:
                self.envs[env_key] = str(get_open_port())

        if self.prompts is None:
            self.prompts = PROMPTS
        if self.api_keyword_args is None:
            self.api_keyword_args = API_KEYWORD_ARGS
        if self.benchmarks is None:
            self.benchmarks = {}
        if self.special_dependencies is None:
            self.special_dependencies = {}
        if self.test_content is None:
            self.test_content = []
        if self.mm_request is None:
            self.mm_request = {}
        if self.expected_response is None:
            self.expected_response = {}
        self.server_cmd = self._expand_values(self.server_cmd or [], self.envs)
        self.epd_server_cmds = [self._expand_values(cmd, self.envs) for cmd in self.epd_server_cmds]
        self.pd_server_cmds = [self._expand_values(cmd, self.envs) for cmd in self.pd_server_cmds]
        self.epd_proxy_args = self._expand_values(self.epd_proxy_args or [], self.envs)

        for key, value in self.extra_config.items():
            setattr(self, key, value)

    @contextmanager
    def epd_server_commands(self) -> Iterator[list[list[str]]]:
        """Share an opt-in temporary EC directory across this round's servers."""
        placeholder = "{TEMP_EC_STORAGE}"
        if not any(placeholder in arg for cmd in self.epd_server_cmds for arg in cmd):
            yield self.epd_server_cmds
            return

        # Expand on each launch. Never remove an explicitly configured directory.
        with TemporaryDirectory(prefix="epd_", dir="/dev/shm") as storage:
            yield [[arg.replace(placeholder, storage) for arg in cmd] for cmd in self.epd_server_cmds]

    @staticmethod
    def _expand_values(values: list[str], envs: dict[str, Any]) -> list[str]:
        """Interpolate $VAR/${VAR} placeholders with provided env values."""
        pattern = re.compile(r"\$(\w+)|\$\{(\w+)\}")

        def repl(m: re.Match[str]) -> str:
            key = m.group(1) or m.group(2)
            return str(envs.get(key, m.group(0)))

        return [pattern.sub(repl, str(arg)) for arg in values]

    def _get_required_port(self, key: str) -> int:
        value = self.envs.get(key)
        if value is None:
            raise ValueError(f"Missing required port env: {key}")
        return int(value)

    @property
    def server_port(self) -> int:
        return self._get_required_port("SERVER_PORT")

    @property
    def encode_port(self) -> int:
        return self._get_required_port("ENCODE_PORT")

    @property
    def pd_port(self) -> int:
        return self._get_required_port("PD_PORT")

    @property
    def proxy_port(self) -> int:
        return self._get_required_port("PROXY_PORT")


class SingleNodeConfigLoader:
    """Load SingleNodeConfig from yaml file."""

    DEFAULT_CONFIG_NAME = "Kimi-K3-W4A8-E256-A5.yaml"
    STANDARD_CASE_FIELDS = {
        "name",
        "model",
        "envs",
        "special_dependencies",
        "prompts",
        "api_keyword_args",
        "benchmarks",
        "service_mode",
        "server_cmd",
        "server_cmd_extra",
        "test_content",
        "epd_server_cmds",
        "epd_proxy_args",
        "pd_server_cmds",
        "pd_server_envs",
        "expected_response",
        "mm_request",
        "kv_pool",
    }

    @classmethod
    def from_yaml_cases(cls, yaml_path: str | None = None) -> list[SingleNodeConfig]:
        config = cls._load_yaml(yaml_path)

        if "test_cases" not in config:
            raise KeyError("test_cases field is required in config yaml")

        cases = config.get("test_cases")
        if not isinstance(cases, list):
            raise TypeError("test_cases must be a list")
        cls._validate_para(cases)

        return cls._parse_test_cases(cases)

    @classmethod
    def _load_yaml(cls, yaml_path: str | None) -> dict[str, Any]:
        if not yaml_path:
            yaml_path = os.getenv("CONFIG_YAML_PATH", cls.DEFAULT_CONFIG_NAME)

        full_path = os.path.join(CONFIG_BASE_PATH, yaml_path)
        logger.info("Loading config yaml: %s", full_path)

        with open(full_path) as f:
            return yaml.safe_load(f)

    @staticmethod
    def _validate_para(cases: list[dict[str, Any]]) -> None:
        if not cases:
            raise ValueError("test_cases is empty")
        for case in cases:
            mode = case.get("service_mode", "openai")
            required = ["name", "model", "envs"]
            if mode == "epd":
                required.extend(["epd_server_cmds", "epd_proxy_args"])
            elif mode == "pd":
                required.append("pd_server_cmds")
            else:
                required.append("server_cmd")
            missing = [k for k in required if k not in case]
            if missing:
                raise KeyError(f"Missing required config fields: {missing}")

            if not isinstance(case["name"], str) or not case["name"].strip():
                raise ValueError("test case field 'name' must be a non-empty string")

            if "prefix_cache_pair" in (case.get("test_content") or []):
                if mode != "openai" or case.get("kv_pool"):
                    raise ValueError("prefix_cache_pair requires a single OpenAI service with local cache only")
                if case["test_content"] != ["prefix_cache_pair"] or case.get("benchmarks"):
                    raise ValueError("prefix_cache_pair uses a dedicated paired case")
            elif "apc_performance_args" in case:
                raise ValueError("apc_performance_args requires prefix_cache_pair")

            if mode == "pd":
                cmds = case["pd_server_cmds"]
                if not isinstance(cmds, list) or not cmds:
                    raise TypeError("pd_server_cmds must be a non-empty list of command lists")
                if not all(isinstance(cmd, list) and cmd for cmd in cmds):
                    raise TypeError("each pd_server_cmds entry must be a non-empty command list")
                per_instance_envs = case.get("pd_server_envs", [])
                if not isinstance(per_instance_envs, list) or not all(
                    isinstance(envs, dict) for envs in per_instance_envs
                ):
                    raise TypeError("pd_server_envs must be a list of env dicts")
                if per_instance_envs and len(per_instance_envs) != len(cmds):
                    raise ValueError(
                        f"pd_server_envs has {len(per_instance_envs)} entries "
                        f"pd_server_envs has {len(per_instance_envs)} entries but pd_server_cmds has {len(cmds)}"
                    )

            test_content = case.get("test_content") or []
            if "prefix_cache" in test_content and mode != "openai":
                raise ValueError("prefix_cache test requires service_mode='openai'")
            if "prefix_cache_args" in case:
                from tests.e2e.common.prefix_cache import validate_prefix_cache_args

                validate_prefix_cache_args(case["prefix_cache_args"])

    @classmethod
    def _parse_test_cases(cls, cases: list[dict[str, Any]]) -> list[SingleNodeConfig]:
        result: list[SingleNodeConfig] = []
        for case in cases:
            server_cmd = case.get("server_cmd", [])
            server_cmd_extra = case.get("server_cmd_extra", [])
            full_cmd = list(server_cmd) + list(server_cmd_extra)
            extra_case_fields = {key: value for key, value in case.items() if key not in cls.STANDARD_CASE_FIELDS}

            # Safe parsing mapping
            result.append(
                SingleNodeConfig(
                    name=case["name"],
                    model=case["model"],
                    envs=case.get("envs", {}),
                    special_dependencies=case.get("special_dependencies", {}),
                    server_cmd=full_cmd,
                    epd_server_cmds=case.get("epd_server_cmds", []),
                    epd_proxy_args=case.get("epd_proxy_args", []),
                    pd_server_cmds=case.get("pd_server_cmds", []),
                    pd_server_envs=case.get("pd_server_envs", []),
                    benchmarks=case.get("benchmarks", {}),
                    prompts=case.get("prompts", PROMPTS),
                    api_keyword_args=case.get("api_keyword_args", API_KEYWORD_ARGS),
                    test_content=case.get("test_content", ["completion"]),
                    service_mode=case.get("service_mode", "openai"),
                    extra_config=extra_case_fields,
                    expected_response=case.get("expected_response", {}),
                    mm_request=case.get("mm_request", {}),
                    kv_pool=parse_kv_pool_config(case.get("kv_pool")),
                )
            )
        return result
