"""Veriflow configuration model and YAML loader.

One config file = one customer *project*. The top-level YAML dict (minus
a few global keys like ``results_dir``/``env``) describes the project:
its models, datasets, compute nodes, default vLLM flags, and an ordered
list of *test cases*. A test case ties together: which model to
serve, on which node, which test tool to run against it, on which
dataset, and the acceptance criteria that decide pass/fail.
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Optional

import yaml
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Environment scripts sourced into every subprocess (CANN/NPU). Configured
# ONLY via the `env.ascend_scripts` key in YAML (a path string or a list) —
# there is no built-in default; nothing configured = nothing is sourced.
# --------------------------------------------------------------------------- #
# Live module global read by veriflow.env_utils.source_ascend_env. Every
# load_config call fully determines it (the YAML list, or empty when the key
# is absent) so loading several configs in one process can't leak an override.
ASCEND_ENV_SCRIPTS: list[str] = []

# A valid env-var / shell-identifier name. Keys outside this shape work for
# local subprocesses but a remote node's `export` silently drops them.
_ENV_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def _normalize_env_block(env: dict, where: str) -> dict:
    """Normalize a YAML env-var mapping into ``{name: str}``.

    YAML nulls become the empty string (shell ``export K=`` semantics —
    ``str(None)`` would export the truthy string "None") and bools become
    ``"true"``/``"false"`` (``str(False)`` would export "False", which
    ``!= "0"``-style checks read as enabled). Non-identifier names warn:
    they survive into local subprocess envs but the remote ``export``
    prefix can't carry them.
    """
    out: dict[str, str] = {}
    for k, v in env.items():
        k = str(k)
        if not _ENV_NAME_RE.match(k):
            logger.warning(
                "%s: env var name %r is not a valid shell identifier — "
                "remote nodes' export will drop it (local subprocesses "
                "still receive it)", where, k)
        if v is None:
            logger.warning("%s: env var %r has no value — exporting the "
                           "empty string", where, k)
            v = ""
        elif isinstance(v, bool):
            v = "true" if v else "false"
        else:
            v = str(v)
        out[k] = v
    return out


class TestTool(str, Enum):
    """Available test tools."""

    VLLM_BENCH = "vllm_bench"        # performance (vllm bench serve)
    LM_EVAL = "lm_eval"              # accuracy (lm-evaluation-harness)
    EVALSCOPE = "evalscope"          # accuracy (evalscope eval)
    EVALSCOPE_PERF = "evalscope_perf"  # performance (evalscope perf)
    LONG_STABILITY = "long_stability"  # long-run stability (loops a perf tool)
    PREFIX_REPEAT = "prefix_repeat"  # prefix-cache perf (two-phase vllm bench)
    BADCASE = "badcase"            # badcase regression (replay badcase JSON files)


# Maps the spec-method names accepted in YAML to vLLM speculative method
# values. `baseline` means no speculation.
SPEC_METHOD_MAP: dict[str, str] = {
    "baseline": "none",
    "suffix": "suffix",
    "eagle3": "eagle3",
    "dflash": "dflash",
    "dspark": "dspark",
    "mtp": "mtp",
    "deepseek_mtp": "deepseek_mtp",
    "qwen3_5_mtp": "qwen3_5_mtp",
    "ngram": "ngram",
}


class Operator(str, Enum):
    """Comparison operators for acceptance criteria."""

    GE = ">="
    LE = "<="
    GT = ">"
    LT = "<"
    EQ = "=="
    NE = "!="


@dataclass
class Criterion:
    """A single acceptance criterion, e.g. ``output_throughput >= 50``."""

    metric: str
    op: str
    value: float
    description: str = ""

    def evaluate(self, actual: Optional[float]) -> tuple[bool, str]:
        """Return (passed, message). Unknown/None actual => fail."""
        if actual is None:
            return False, (f"{self.metric} {self.op} {self.value}: "
                           f"no metric value (test produced no result)")
        op = self.op
        try:
            if op == Operator.GE:
                ok = actual >= self.value
            elif op == Operator.LE:
                ok = actual <= self.value
            elif op == Operator.GT:
                ok = actual > self.value
            elif op == Operator.LT:
                ok = actual < self.value
            elif op == Operator.EQ:
                ok = abs(actual - self.value) < 1e-9
            elif op == Operator.NE:
                ok = abs(actual - self.value) >= 1e-9
            else:
                return False, f"unsupported operator '{op}'"
        except TypeError as exc:
            return False, f"{self.metric}: cannot compare ({exc})"
        msg = f"{self.metric}={actual} {self.op} {self.value} -> {'PASS' if ok else 'FAIL'}"
        return ok, msg


@dataclass
class NodeConfig:
    """A compute node where a vLLM server can be launched.

    ``host == "localhost"`` (or empty) marks a *local* node: the server is
    started as a local subprocess. Any other host means the server is
    started over SSH (cross-node). SSH uses key-based auth (``key_path``);
    no password support by design.

    ``env`` carries environment variables specific to this node — for a
    multi-node data-parallel deploy this is where per-node values such as
    ``nic_name`` / ``local_ip`` / ``node0_ip`` live (the shell ``export
    HCCL_IF_IP=$local_ip`` pattern is derived from these in
    :func:`veriflow.env_utils.resolve_node_env`). Project-level shared env
    vars (flat keys under ``env:`` in YAML, or the nested ``env.vars`` map)
    are merged into this dict at load time, so a node's own entries
    override the shared ones.
    """

    name: str
    host: str = "localhost"
    user: str = ""
    port: int = 22
    key_path: str = ""
    work_dir: str = ""
    vllm_bin: str = "vllm"   # vllm executable on the node
    env: dict = field(default_factory=dict)

    @property
    def is_local(self) -> bool:
        return not self.host or self.host in ("localhost", "127.0.0.1", "::1")


@dataclass
class NodeRole:
    """One node's part in a multi-node distributed deployment.

    ``node`` references a key in ``project.nodes``. The first role in a
    ``MultiNodeDeploy`` is the *master* (it serves the API and is
    health-checked); the rest are *workers* (started headless, not
    health-checked). ``vllm_flags`` are per-node overrides applied on top
    of the shared base flags (e.g. a worker carries ``headless`` /
    ``data_parallel_start_rank``); ``env`` adds per-node env overrides.
    """

    node: str
    role: str = ""                              # "master" | "worker" (info)
    vllm_flags: dict = field(default_factory=dict)
    env: dict = field(default_factory=dict)


@dataclass
class MultiNodeDeploy:
    """A multi-node distributed vLLM deployment (e.g. 2-node data-parallel).

    ``nodes[0]`` is the master; the rest are workers.
    """

    nodes: list[NodeRole] = field(default_factory=list)


@dataclass
class PDPlacement:
    """Where one slice of a PD group's instances runs.

    ``dp_rank_start`` is the starting DP rank for this node's instances;
    ``dp_size_local`` is how many vLLM processes (ranks) to spawn on it.
    Mirrors ``launch_online_dp.py``'s ``--dp-rank-start`` / ``--dp-size-local``.
    """

    node: str
    dp_rank_start: int = 0
    dp_size_local: int = 1


@dataclass
class PDGroup:
    """A role group (prefill or decode) in a PD-disaggregation deploy.

    Every group runs its own set of vLLM processes (one per DP rank),
    sharing ``dp_size``/``tp_size``/``dp_address``/``dp_rpc_port`` and the
    group's vllm flags (which carry ``kv_transfer_config`` with the role's
    ``kv_role``). ``vllm_flags`` are layered on top of the project's shared
    vllm flags; ``env`` adds group-level env overrides (P vs D differ, e.g.
    HCCL_EXEC_TIMEOUT).
    """

    role: str                              # "prefill" | "decode"
    dp_size: int                           # --data-parallel-size
    tp_size: int                           # --tensor-parallel-size
    dp_address: str = ""                   # --data-parallel-address
    dp_rpc_port: int = 12321               # --data-parallel-rpc-port
    vllm_start_port: int = 7100            # per-instance base port
    placements: list[PDPlacement] = field(default_factory=list)
    vllm_flags: dict = field(default_factory=dict)
    env: dict = field(default_factory=dict)


@dataclass
class PDProxy:
    """The PD disaggregation proxy (load_balance_proxy_*.py).

    The bench targets the proxy (not any single vLLM instance).
    ``prefiller_*`` / ``decoder_*`` routing lists are auto-generated from
    the groups' placements when left empty. ``ready`` selects the
    readiness probe: ``tcp`` (port open, default for a custom proxy),
    ``http`` (GET ``ready_path`` expect 200, for vLLM-style), ``none``.
    """

    script: str = ""                       # path to load_balance_proxy_*.py
    node: str = ""                         # where the proxy runs
    host: str = "0.0.0.0"                  # --host
    port: int = 1999                       # --port
    ready: str = "tcp"
    prefiller_hosts: list = field(default_factory=list)
    prefiller_ports: list = field(default_factory=list)
    decoder_hosts: list = field(default_factory=list)
    decoder_ports: list = field(default_factory=list)
    extra_args: list = field(default_factory=list)


@dataclass
class PDDeploy:
    """A Prefill/Decode disaggregation deployment."""

    kind: str = "pd_disaggregation"
    groups: list[PDGroup] = field(default_factory=list)
    proxy: Optional[PDProxy] = None


@dataclass
class ModelConfig:
    name: str
    path: str
    draft_models: dict = field(default_factory=dict)
    tensor_parallel_size: int = 0
    max_model_len: int = 0
    trust_remote_code: bool = True
    dtype: str = ""
    served_model_name: str = ""
    extra_args: dict = field(default_factory=dict)


# Keys veriflow itself puts on the `evalscope eval` command line — the
# runner owns them, so writing them inside an `evalscope_args:` block would
# silently fight the runner. The loader warns and drops them.
EVALSCOPE_MANAGED_FLAGS = frozenset((
    "model", "model_id", "api_url", "api_key", "eval_type", "datasets",
    "work_dir", "no_timestamp"))

# Keys veriflow itself puts on the `evalscope perf` command line — same
# rule for the `evalscope_perf_args:` blocks (dataset + case level).
# `number`/`parallel` are deliberately NOT managed: they are the tool's
# load knobs and belong in the block.
EVALSCOPE_PERF_MANAGED_FLAGS = frozenset((
    "model", "api", "url", "api_key", "dataset", "dataset_path",
    "tokenizer_path", "outputs_dir", "no_timestamp"))

# Keys that only ever live INSIDE the `--dataset-args` payload, never as a
# top-level `evalscope eval` flag. Seeing one at block top level almost
# surely means a pre-migration payload written flat — warn loudly but KEEP
# the key (dropping it would silently eval the wrong subset; a late
# argparse error is better than a wrong result). `few_shot_num` is
# deliberately absent: it is both a real CLI flag and a payload key.
EVALSCOPE_PAYLOAD_HINT_KEYS = frozenset((
    "subset_list", "eval_split", "prompt_template", "extra_params"))

# prefix-repeat knobs a test case's `prefix:` block may override on top of
# the referenced dataset's fields (resolution-time merge via
# apply_prefix_overrides; the case wins per key, absent keys inherit the
# dataset value). Corpus-source fields (dataset_path/subset/split) are
# deliberately NOT overridable — use a second dataset entry instead.
PREFIX_FIELDS = ("repeat_rate",
                 "prefix_input_len", "prefix_output_len",
                 "prefix_num", "prefix_dp", "prefix_seed",
                 "prefix_length_mean", "prefix_length_std",
                 "prefix_length_min", "prefix_length_max",
                 "random_range_ratio",
                 "prefix_apply_chat_template")


def merge_evalscope_config(base: dict, override: dict) -> dict:
    """Deep-merge two evalscope config dicts; ``override`` wins per key.

    Nested dicts (e.g. ``generation_config``) merge recursively, so a common
    block can set ``retries`` while a dataset overrides only ``max_tokens``.
    Returns a new dict.
    """
    out = dict(base or {})
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge_evalscope_config(out[key], value)
        else:
            out[key] = value
    return out


def _parse_evalscope_args_block(where: str, raw) -> Optional[dict]:
    """Parse one ``evalscope_args:`` block — the top-level ``evalscope:``
    common block, the dataset level, and the test-case level all share this
    parser.

    One schema, CLI-mirror semantics: every key is a parameter of the
    ``evalscope eval`` command. Keys are normalized (leading ``--``
    stripped, dashes -> underscores), so ``dataset-args`` and
    ``dataset_args`` are the same key (a post-normalization collision
    warns; the later spelling wins). Guards, per key:

    - an in-block ``modelscope_dataset_id`` raises ValueError (it is a
      dataset-level field, not an evalscope eval parameter);
    - veriflow-managed flags and other ``evalscope_``-prefixed keys are
      warned and dropped;
    - ``generation_config`` / ``dataset_args`` take a dict (structured,
      deep-merged across levels; ``dataset_args`` is the INNER payload —
      veriflow wraps the task key and injects the resolved dataset_id) or
      a string (verbatim CLI value: whole-key replace, no merge, no
      injection) — anything else raises;
    - payload-hint keys (``subset_list`` ...) warn but stay, so a leftover
      flat payload fails loudly at the tool instead of silently evaluating
      the wrong subset.

    Returns ``None`` for an absent or empty block.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: must be a mapping of evalscope eval "
                         f"parameters (got: {raw!r})")
    values: dict = {}    # normalized key -> value
    raw_keys: dict = {}  # normalized key -> first raw spelling (messages)
    for key, value in raw.items():
        norm = str(key).lstrip("-").replace("-", "_")
        if not norm:
            continue
        if norm in values and values[norm] != value:
            logger.warning("%s: '%s' and '%s' normalize to the same key "
                           "'%s' — the latter wins", where, raw_keys[norm],
                           key, norm)
        if norm not in values:
            raw_keys[norm] = key
        values[norm] = value
    if "modelscope_dataset_id" in values:
        raise ValueError(
            f"{where}: 'modelscope_dataset_id' is a dataset-level field (it "
            f"feeds the raw dataset store), not an evalscope_args block "
            f"key — write it next to the block, not inside")
    out: dict = {}
    for norm, value in values.items():
        if norm in EVALSCOPE_MANAGED_FLAGS:
            logger.warning("%s: key '%s' is managed by veriflow (the runner "
                           "builds it) — dropped", where, raw_keys[norm])
            continue
        if norm.startswith("evalscope_"):
            logger.warning("%s: unknown key '%s' (looks like an old "
                           "evalscope_* spelling) — dropped", where,
                           raw_keys[norm])
            continue
        if norm in EVALSCOPE_PAYLOAD_HINT_KEYS:
            logger.warning("%s: key '%s' only makes sense INSIDE the "
                           "dataset_args payload, not as a top-level "
                           "evalscope flag — kept as a plain flag, so the "
                           "tool (not veriflow) rejects it if that is wrong",
                           where, raw_keys[norm])
            out[norm] = value
            continue
        if norm in ("generation_config", "dataset_args") and \
                not isinstance(value, (dict, str)):
            raise ValueError(
                f"{where}: '{norm}' takes a mapping (structured, "
                f"deep-merged across levels) or a string (verbatim CLI "
                f"value) — got: {value!r}")
        out[norm] = value
    return out or None


def _parse_evalscope_perf_args_block(where: str, raw) -> Optional[dict]:
    """Parse one ``evalscope_perf_args:`` block (dataset or case level).

    Keys are ``evalscope perf`` parameters, passed through verbatim like
    ``vllm_bench_args`` (the runner converts underscores to dashes at emit
    time). Veriflow-managed flags (model/url/dataset/... — see
    ``EVALSCOPE_PERF_MANAGED_FLAGS``) are warned and dropped: the runner
    builds them itself and a duplicate would silently fight it.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: must be a mapping of evalscope perf "
                         f"parameters (got: {raw!r})")
    out: dict = {}
    for key, value in raw.items():
        norm = str(key).lstrip("-").replace("-", "_")
        if norm in EVALSCOPE_PERF_MANAGED_FLAGS:
            logger.warning("%s: key '%s' is managed by veriflow (the runner "
                           "builds it) — dropped", where, key)
            continue
        out[key] = value
    return out or None


# Keys the badcase runner owns (resolved from the case's external_server /
# model entry); writing them in a `badcase_args:` block would override a
# value veriflow already derives, so they are passed through verbatim WITHOUT
# a managed-flag drop — an explicit `judge_base_url` / `judge_model` /
# `judge_api_key` is the supported way to point the judge at a DIFFERENT
# endpoint than the server under test (self-judge is the default).
BADCASE_KNOWN_KEYS = frozenset((
    "cases_dir", "k_override", "skip_judge",
    "judge_base_url", "judge_api_key", "judge_model",
    "only", "max_response_chars", "max_prompt_chars",
    "http_timeout", "retry", "max_tokens_cap"))


def _parse_badcase_args_block(where: str, raw) -> Optional[dict]:
    """Parse one ``badcase_args:`` block (case level only).

    A passthrough dict of runner knobs (see :class:`BadCaseRunner`). Keys are
    normalized (leading ``--`` stripped, dashes -> underscores); unknown keys
    warn but are KEPT (forward-compat for new runner knobs without a config
    release) — the runner ignores keys it does not read. ``k_override`` and
    ``retry`` are coerced to int when given.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: must be a mapping of badcase runner "
                         f"parameters (got: {raw!r})")
    out: dict = {}
    for key, value in raw.items():
        norm = str(key).lstrip("-").replace("-", "_")
        if not norm:
            continue
        if norm not in BADCASE_KNOWN_KEYS:
            logger.warning("%s: unknown key '%s' — kept (the runner ignores "
                           "keys it does not read)", where, key)
        if norm in ("k_override", "retry", "http_timeout",
                    "max_response_chars", "max_prompt_chars",
                    "max_tokens_cap") \
                and value is not None:
            try:
                value = int(value)
            except (TypeError, ValueError):
                raise ValueError(
                    f"{where}: '{norm}' must be an integer, got: {value!r}")
        out[norm] = value
    return out or None


def apply_prefix_overrides(dataset_config: DatasetConfig,
                           overrides: Optional[dict],
                           case_name: str = "") -> DatasetConfig:
    """Apply a test case's ``prefix:`` block onto its dataset (case wins).

    Returns the dataset unchanged (the SAME object, no copy) when there is
    nothing to override; otherwise a ``dataclasses.replace`` copy with the
    overridden fields swapped. NEVER mutates the shared dataset object —
    several cases may reference it with different overrides. All overridden
    fields are scalars, so the copy's remaining fields safely share
    references with the original (downstream code only ever ``replace``s
    datasets further, never mutates them).

    ``overrides`` is expected to carry only PREFIX_FIELDS keys (the loader
    guarantees this); it is filtered once more so the function is total.
    """
    if dataset_config is None or not overrides:
        return dataset_config
    clean = {k: v for k, v in overrides.items() if k in PREFIX_FIELDS}
    if not clean:
        return dataset_config
    logger.info("test case '%s': prefix knobs %s override dataset '%s'",
                case_name, sorted(clean), dataset_config.name)
    return replace(dataset_config, **clean)


@dataclass
class DatasetConfig:
    """A dataset definition.

    ``dataset_name`` is the tool-agnostic dataset identity: vllm_bench
    passes it as ``--dataset-name`` (random / spec_bench / custom / ...),
    evalscope uses it as the ``--datasets`` task name. When unset, the
    evalscope runner falls back to the dataset key, so datasets whose key
    already equals the task name need no ``dataset_name`` line.
    lm_eval uses ``lm_eval_task`` + ``num_fewshot``.

    ``lm_eval_model_args`` optionally overrides the ``--model_args`` string
    passed to ``lm_eval`` verbatim (a ``{base_url}`` placeholder is
    substituted with the running server's completions URL). Use it to
    reproduce an exact lm_eval invocation, e.g.
    ``model=Qwen/Qwen2.5-0.5B-Instruct,base_url={base_url},tokenized_requests=False,trust_remote_code=True``.
    When unset, the runner builds a default ``model_args`` from the model
    path. Request concurrency, when needed, is a ``num_concurrent=`` entry
    inside this verbatim string.
    """

    name: str
    lm_eval_task: str = ""
    lm_eval_model_args: Optional[str] = None
    num_fewshot: int = 0
    limit: Optional[int] = None
    gen_kwargs: Optional[str] = None
    # vllm_bench dataset fields
    dataset_name: Optional[str] = None
    dataset_path: Optional[str] = None
    dataset_category: Optional[str] = None
    spec_bench_output_len: int = 0
    # evalscope (accuracy) fields — see runners/evalscope.py + dataset_store.py
    # `modelscope_dataset_id` is local-first: when the path exists on disk the
    # dataset is loaded from it; otherwise it is treated as a remote repo id
    # (e.g. "AI-ModelScope/gsm8k") whose ORIGINAL files are downloaded into
    # the raw store `datasets/<task>/` (one tool-agnostic copy per dataset).
    modelscope_dataset_id: Optional[str] = None
    # unified `evalscope_args:` block — parameters of the `evalscope eval`
    # command: `generation_config` / `dataset_args` (dict = structured
    # payload, string = verbatim CLI value), `dataset_dir`, and any plain
    # CLI flag (`limit`, `eval_batch_size`, `judge_strategy`, ...).
    # Deep-merged across levels: top-level `evalscope:` common block < this
    # < case `evalscope_args:` block. A dict `dataset_args`
    # is the INNER payload — veriflow wraps the task key and injects the
    # resolved dataset_id.
    evalscope_args: Optional[dict] = None
    # evalscope perf fields (test_tool: evalscope_perf) — see runners/evalscope_perf.py
    evalscope_perf_dataset: Optional[str] = None  # perf dataset plugin (openqa | custom | random | ...); dataset_name/ dataset_path carry the plugin + local jsonl
    # perf passthrough args (max_tokens, stream, seed, ...) — the case-level
    # `evalscope_perf_args:` block shallow-merges on top (case wins per key)
    evalscope_perf_args: Optional[dict] = None
    # pick the parquet(s) inside a raw-store dir (dataset_path: datasets/gsm8k
    # + dataset_subset: main + dataset_split: test -> main/test-*.parquet,
    # derived to JSONL in the out-of-repo cache)
    dataset_subset: Optional[str] = None
    dataset_split: Optional[str] = None
    # an existing local corpus file used as-is (cli.py raw-store hints +
    # evalscope_perf's --dataset-path fallback)
    local_path: Optional[str] = None
    # prefix-repeat perf fields (test_tool: prefix_repeat) — see
    # veriflow/prefix_dataset.py + runners/prefix_repeat.py. Each request's
    # input = shared prefix + 3 unique tokens + private suffix, so the
    # cache-hit token share is exactly `repeat_rate`.
    repeat_rate: Optional[float] = None  # 0.9 or "90%"; None -> 0.9
    prefix_num: int = 0     # distinct shared prefixes (0 -> 1)
    prefix_dp: int = 0      # DP-domain count: warmup repeats each prefix dp times (0 -> 1)
    prefix_seed: int = 0    # generation seed (0 -> 1024)
    prefix_input_len: int = 0   # fixed input token length
    prefix_output_len: int = 0  # main-phase output tokens (0 -> 16)
    # variable-length mode: gaussian (mean/std) or uniform (min/max)
    prefix_length_mean: Optional[float] = None
    prefix_length_std: Optional[float] = None
    prefix_length_min: Optional[float] = None
    prefix_length_max: Optional[float] = None
    # vllm-bench random-dataset parity: expand prefix_input_len into a
    # uniform per-request range [len - int(len*ratio), len + int(len*ratio)]
    # (resolved in runners/prefix_repeat._resolve_prefix_knobs; needs
    # prefix_input_len as the base). None/0 = fixed mode. NB: same NAME as
    # the vllm_bench_args.random_range_ratio bench flag, different channel —
    # this one shapes veriflow's generated prefix corpus.
    random_range_ratio: Optional[float] = None
    # apply the model's chat template to the prompts (default False: raw
    # prompts keep the measured hit rate == repeat_rate exactly)
    prefix_apply_chat_template: bool = False


@dataclass
class VLLMServerConfig:
    """vLLM serve passthrough config. Every YAML key becomes a CLI flag."""

    flags: dict = field(default_factory=dict)

    @property
    def port(self) -> int:
        return int(self.flags.get("port", 8000))

    @property
    def host(self) -> str:
        return str(self.flags.get("host", "0.0.0.0"))


@dataclass
class SpecMethod:
    name: str
    method: str = "none"
    draft_model: Optional[str] = None
    num_speculative_tokens: int = 0
    extra_args: dict = field(default_factory=dict)


@dataclass
class PrefillerEndpoint:
    """One prefiller node's engine ports for ``/metrics`` collection.

    A PD-disaggregation server started OUTSIDE veriflow fans the prefill
    role across several vLLM engine processes — each a separate process
    listening on its own port, and each port's ``/metrics`` exposes ONLY
    that engine's counters (port 7100 → engine="0", 7101 → engine="1", …).
    The decode role's engines are NOT collected (their prefix-cache
    counters are irrelevant to the prefill hit rate). veriflow sums the
    counters across every ``(host, port)`` listed here before taking the
    before/after delta — the same sum the in-process-DP collector already
    does across engine labels, here spread across ports instead.
    """
    host: str
    ports: list = field(default_factory=list)


@dataclass
class MooncakeMaster:
    """The Mooncake master service behind a Mooncake-wired vLLM server.

    Configured via the top-level ``mooncake_master:`` block (sibling of
    ``vllm:`` / ``external_server:`` — engine-agnostic: it applies to
    veriflow-managed vLLM servers AND external ones). When set, the per-case
    DRAM/SSD prefix-cache hit rates are collected PREFERENTIALLY from the
    master's own ``/metrics`` (``mem_cache_hit_nums_`` /
    ``file_cache_hit_nums_`` — see
    :func:`veriflow.metrics.collect_mooncake_master_cache`): many vLLM builds
    expose no Mooncake tier counters on their own ``/metrics``, leaving
    DRAM/SSD unmeasurable ('-') even though the server is Mooncake-wired.

    The master is a METRICS source only, never a routing target — the test
    tool still talks to the case's own server exactly as before. NB the
    master serves EVERY engine connected to it: the per-case before/after
    delta covers all of them during the case window (fine on a dedicated
    test cluster; another workload hammering the same master mid-case
    pollutes the delta).
    """

    host: str = "127.0.0.1"
    port: int = 0

    def __str__(self) -> str:
        return f"{self.host}:{self.port}"


@dataclass
class ExternalServer:
    """A model server started OUTSIDE veriflow (manually / by another system).

    A test case with ``external_server`` set skips the whole serve phase: no
    ``vllm serve`` is launched, nothing is stopped afterwards, and the case
    does not take part in server reuse or startup cleanup — veriflow only
    waits for the server to answer and then runs the test tool against it.
    ``host`` may be any reachable machine (remote included; the tool runs
    locally and speaks HTTP). ``wait_timeout`` bounds the readiness wait
    (GET ``/health``) before giving up — the server may still be loading
    when veriflow is launched, so it defaults to a generous 10 minutes.

    Two flavors:

    - **host:port** (a pre-started vLLM): ``host``/``port`` where it
      listens; readiness = any HTTP answer on ``GET /health``.
    - **online service** (``base_url`` set): an OpenAI-compatible endpoint
      anywhere on the network — e.g. a vendor API
      (``https://api.deepseek.com/v1``) or an internal gateway.
      ``base_url`` follows the OpenAI-SDK convention (include the version
      path) and WINS over host/port (which are then only parsed from the
      URL for display). ``api_key`` is the Bearer token, delivered to
      the tool per-tool (``--api-key`` / the ``OPENAI_API_KEY`` env var)
      and masked in every log/report. ``model`` overrides the model name
      sent in requests (the online service's model id, e.g.
      ``deepseek-chat``) — with it set, the model entry needs neither
      ``path`` nor ``served_model_name``.

    For a **PD-disaggregation** external server (host:port flavor only),
    ``prefillers`` lists every prefiller node + its engine ports so veriflow
    can collect the prefix-cache hit rate by summing each engine's
    ``/metrics`` counters across all ``(host, port)`` pairs (decode is not
    collected). The bench still targets ``host``/``port`` (the proxy); the
    prefiller list is a METRICS source only, never a routing target. An
    empty/absent list falls back to the single ``base_url`` (the bench
    target itself) — the pre-PD behavior. Ignored (with a warning) for the
    online-service flavor (a vendor API exposes no ``/metrics``).
    """

    host: str = "127.0.0.1"
    port: int = 0
    wait_timeout: int = 600
    # online-service flavor: full OpenAI-compatible API root (with the
    # version path, OpenAI-SDK convention). None = host:port flavor.
    api_base_url: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None
    # PD prefiller engine ports for /metrics collection (host:port flavor
    # only). Empty = collect from the single bench-target base_url.
    prefillers: list = field(default_factory=list)

    @property
    def base_url(self) -> str:
        """Where the server lives (display + ``/metrics`` probes): the
        explicit online ``base_url`` when set, else ``http://host:port``."""
        if self.api_base_url:
            return self.api_base_url
        return f"http://{self.host}:{self.port}"

    @property
    def api_url(self) -> str:
        """The OpenAI API root the tools target (version path included)."""
        return self.api_base_url or f"http://{self.host}:{self.port}/v1"

    @property
    def probe_url(self) -> str:
        """Readiness probe: vLLM's ``/health`` for host:port servers, the
        OpenAI ``/models`` listing (sent with the Bearer token) for online
        services — a 401/403 there means the token is rejected."""
        if self.api_base_url:
            return f"{self.api_base_url}/models"
        return f"http://{self.host}:{self.port}/health"

    def __str__(self) -> str:
        return self.api_base_url or f"{self.host}:{self.port}"

    @property
    def metrics_endpoints(self) -> list:
        """Flat ``[(host, port), ...]`` list of prefiller engine ``/metrics``
        endpoints. Empty when no ``prefillers`` are configured (the caller
        then falls back to the single ``base_url``). Online-service flavor
        never has prefillers (they're dropped at load time), so this is
        always empty there too."""
        eps = []
        for p in self.prefillers:
            for port in p.ports:
                eps.append((p.host, int(port)))
        return eps


@dataclass
class TestCase:
    """One test case: serve model → run test tool → check criteria.

    Tool-command parameters live in the per-tool args blocks
    (``vllm_bench_args`` / ``evalscope_perf_args`` / ``evalscope_args`` /
    the dataset's ``lm_eval_model_args``), not in case-level fields.
    ``limit`` is the ONE mapped field left: the CLI ``--limit`` lands in
    it, and each tool falls back to its sampler flag from it (bench family
    ``--num-prompts``, evalscope/lm_eval ``--limit``, evalscope_perf
    ``--number``) when the args block doesn't carry the flag explicitly.
    """

    name: str
    model: str
    test_tool: str
    dataset: str = ""
    spec_method: str = "baseline"
    node: str = "local"
    limit: Optional[int] = None
    # per-case overrides
    vllm_flags: dict = field(default_factory=dict)
    vllm_bench_args: dict = field(default_factory=dict)
    # per-case `evalscope_args:` block — same schema as the dataset level
    # (parameters of the `evalscope eval` command). Deep-merged on top of
    # the dataset-level block at build time; only the `evalscope` accuracy
    # tool consumes it (the loader warns and drops it on other tools).
    evalscope_args: Optional[dict] = None
    # per-case `evalscope_perf_args:` block — same schema as the dataset
    # level (parameters of the `evalscope perf` command), shallow-merged on
    # top of it (case wins per key). Only the evalscope_perf tool consumes
    # it (the loader warns and drops it on other tools).
    evalscope_perf_args: Optional[dict] = None
    # per-case prefix-repeat knob overrides (keys = PREFIX_FIELDS, values
    # coerced like the dataset's). Applied at dataset-resolution time via
    # apply_prefix_overrides(): each present key wins over the referenced
    # dataset's field, absent keys inherit it. Only meaningful for
    # test_tool: prefix_repeat (the loader warns and drops it otherwise).
    prefix: Optional[dict] = None
    # per-case `badcase_args:` block — parameters of the badcase runner
    # (cases_dir / k_override / skip_judge / judge_base_url / judge_model /
    # judge_api_key / only / max_response_chars / max_prompt_chars /
    # http_timeout / retry). Only the ``badcase`` tool consumes it (the
    # loader warns and drops it on other tools).
    badcase_args: Optional[dict] = None
    criteria: list[Criterion] = field(default_factory=list)
    # long_stability: run the perf tool in a loop for this many hours
    duration_hours: float = 0.0
    # ``"tune_max"`` = auto-tune the MAXIMUM request rate whose run still
    # satisfies ALL criteria (veriflow/request_rate_tuner.py), then run the
    # case's real test at the tuned rate. A FIXED rate is a bench flag:
    # ``vllm_bench_args.request_rate``. Only meaningful for the vllm_bench /
    # long_stability / prefix_repeat tools (a prefix_repeat case
    # tunes/probes over its generated prefix corpus — see
    # runners/prefix_repeat.py prepare_rate_tune_setup).
    request_rate: object = None
    # Per-invocation subprocess timeout (seconds) for the test tool
    # (vllm_bench / lm_eval / evalscope). Default 0 (and null) → unbounded:
    # the tool runs to completion however long it takes. Set a positive
    # value to cap each invocation (e.g. 7200 = 2h). long_stability loops
    # the inner tool, so this caps each iteration, not the whole loop (the
    # loop runs for ``duration_hours``).
    tool_timeout: Optional[int] = 0
    # multi-node distributed deployment. When set, ``node`` is ignored:
    # the case spans several nodes (master + workers) instead of one.
    deploy: Optional[MultiNodeDeploy] = None
    # A server already running OUTSIDE veriflow (manually started). When
    # set, the case skips the serve phase entirely — no start, no stop, no
    # startup cleanup participation — and just runs the test tool against
    # ``host:port`` (``node`` / ``vllm_flags`` / ``spec_method`` are ignored:
    # they only configure a server veriflow would have started itself).
    external_server: Optional[ExternalServer] = None
    # Report-only text-quality scan (乱码/重复/火星文/协议标记) gate,
    # configured per test case via `text_quality: true` (default False = OFF);
    # the evalscope runner only scans when this is True.
    text_quality_enabled: bool = False

    def display_concurrency(self, dataset_config=None) -> Optional[int]:
        """The case's effective concurrency, for the report's 并发 column.

        Bench-family cases read it from the merged ``vllm_bench_args``
        (``max_concurrency``), evalscope_perf cases from the merged
        ``evalscope_perf_args`` (``parallel``) — both accept dash and
        underscore spellings. Accuracy tools have no concurrency (None
        renders as ``-``). Normalization is inlined (3 lines) rather than
        importing runners.base.bench_arg — config must not depend on the
        runner package.
        """
        if self.test_tool in _RATE_TOOLS:
            args, key = self.vllm_bench_args or {}, "max_concurrency"
        elif self.test_tool == "evalscope_perf":
            args = {**((dataset_config and dataset_config.evalscope_perf_args)
                       or {}), **(self.evalscope_perf_args or {})}
            key = "parallel"
        else:
            return None
        # Last spelling match wins (case-level keys merge after the
        # common block's) — mirroring argparse's last-occurrence
        # semantics on the emitted command line.
        value = None
        for k, v in args.items():
            if str(k).lstrip("-").replace("-", "_") == key:
                value = v
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None


@dataclass
class Project:
    """A customer project: its models, datasets, nodes, and test cases."""

    name: str
    description: str = ""
    models: dict = field(default_factory=dict)
    datasets: dict = field(default_factory=dict)
    nodes: dict = field(default_factory=dict)
    spec_methods: dict = field(default_factory=dict)
    vllm: VLLMServerConfig = field(default_factory=VLLMServerConfig)
    test_cases: list[TestCase] = field(default_factory=list)
    # Which serving engine this project uses — "vllm" (veriflow launches
    # `vllm serve`) or "external_server" (veriflow targets a pre-started /
    # online server). The two are mutually exclusive per project (enforced
    # in _build_project); "sglang" is recognized as a peer for the mutual-
    # exclusivity check but never stored here — a pure `sglang:` project is
    # rejected at load (sglang serving is not implemented).
    engine: str = "vllm"
    # The top-level `mooncake_master:` block, when configured: the Mooncake
    # master service whose /metrics is the PREFERRED source for the per-case
    # DRAM/SSD prefix-cache hit rates (a metrics source only — see
    # MooncakeMaster / veriflow.metrics.collect_mooncake_master_cache).
    # None = not configured (DRAM/SSD come from the server's own /metrics
    # tier counters, connector-detected).
    mooncake_master: Optional[MooncakeMaster] = None


@dataclass
class VeriflowConfig:
    projects: list[Project] = field(default_factory=list)
    results_dir: str = "results"
    seed: int = 42
    # The parsed `env:` block, kept for the report's chapter 2 (测试环境配置):
    # ``ascend_scripts`` (normalized to a list) + ``vars`` (flat keys +
    # ``env.vars`` merged, normalized — the effective export-equivalent
    # values) + ``node_env`` (each node's effective overrides over the shared
    # ones). Empty dict = the config has no `env:` block.
    env: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# YAML loading
# --------------------------------------------------------------------------- #


def _build_criterion(raw: dict) -> Criterion:
    return Criterion(
        metric=raw["metric"],
        op=raw.get("op", ">="),
        value=float(raw["value"]),
        description=raw.get("description", ""),
    )


def _build_model(name: str, m: dict) -> ModelConfig:
    # `path` is optional: external-server test cases never serve the model,
    # they only need `served_model_name` (request routing) and — for tools
    # that tokenize locally (vllm_bench / evalscope_perf) — a local
    # tokenizer path. Veriflow-managed cases warn at load time when it's
    # empty (see _build_project).
    return ModelConfig(
        name=name,
        path=m.get("path", ""),
        draft_models=m.get("draft_models", {}),
        tensor_parallel_size=m.get("tensor_parallel_size", 0),
        max_model_len=m.get("max_model_len", 0),
        trust_remote_code=m.get("trust_remote_code", True),
        dtype=m.get("dtype", ""),
        served_model_name=m.get("served_model_name", ""),
        extra_args=m.get("extra_args", {}),
    )


def _parse_repeat_rate(where: str, raw) -> Optional[float]:
    """``repeat_rate``: ``0.9`` or ``"90%"`` -> float in [0, 1]."""
    if raw is None:
        return None
    from veriflow.prefix_dataset import parse_prefix_ratio
    try:
        return parse_prefix_ratio(raw)
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from None


def _parse_random_range_ratio(where: str, raw) -> Optional[float]:
    """``random_range_ratio``: float in [0, 1] (None/0 = fixed mode).

    A ± band around ``prefix_input_len`` (vllm bench ``--random-range-ratio``
    parity), not a share — so unlike ``repeat_rate`` it takes no ``"20%"``
    spelling, and bools are rejected outright (``float(True) == 1.0`` would
    otherwise slip through).
    """
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(f"{where}: random_range_ratio must be a number in "
                         f"[0,1] (got: {raw!r})")
    try:
        v = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{where}: random_range_ratio must be a number in "
                         f"[0,1] (got: {raw!r})") from None
    if not (0.0 <= v <= 1.0):
        raise ValueError(f"{where}: random_range_ratio must be in [0,1] "
                         f"(got: {raw!r})")
    return v


def _parse_prefix_fields(where: str, raw: dict) -> dict:
    """Coerce the PREFIX_FIELDS keys PRESENT in ``raw`` (absent -> default).

    Shared by the dataset loader (``_build_dataset``) and the per-test-case
    ``prefix:`` block, so a case-level override value is coerced exactly
    like the same key written on the dataset: ``repeat_rate`` accepts
    ``0.9``/``"90%"``/null, the five int knobs coerce via ``int(v or 0)``,
    ``random_range_ratio`` via a [0,1] float (bools rejected),
    ``prefix_apply_chat_template`` via ``bool()``, the variable-length
    fields pass through raw. Returns only the present keys.
    """
    out: dict = {}
    if "repeat_rate" in raw:
        out["repeat_rate"] = _parse_repeat_rate(where, raw.get("repeat_rate"))
    for key in ("prefix_num", "prefix_dp", "prefix_seed",
                "prefix_input_len", "prefix_output_len"):
        if key in raw:
            out[key] = int(raw.get(key, 0) or 0)
    for key in ("prefix_length_mean", "prefix_length_std",
                "prefix_length_min", "prefix_length_max"):
        if key in raw:
            out[key] = raw.get(key)
    if "random_range_ratio" in raw:
        out["random_range_ratio"] = _parse_random_range_ratio(
            where, raw.get("random_range_ratio"))
    if "prefix_apply_chat_template" in raw:
        out["prefix_apply_chat_template"] = bool(raw.get(
            "prefix_apply_chat_template", False))
    return out


def _build_dataset(name: str, t: dict) -> DatasetConfig:
    where = f"dataset '{name}'"
    if not isinstance(t, dict):
        raise ValueError(f"{where}: must be a mapping (got: {t!r})")
    return DatasetConfig(
        name=name,
        lm_eval_task=t.get("lm_eval_task", ""),
        lm_eval_model_args=t.get("lm_eval_model_args"),
        num_fewshot=t.get("num_fewshot", 0),
        limit=t.get("limit"),
        gen_kwargs=t.get("gen_kwargs"),
        dataset_name=t.get("dataset_name"),
        dataset_path=t.get("dataset_path"),
        dataset_category=t.get("dataset_category"),
        spec_bench_output_len=t.get("spec_bench_output_len", 0),
        modelscope_dataset_id=t.get("modelscope_dataset_id"),
        evalscope_args=_parse_evalscope_args_block(
            f"{where}: evalscope_args", t.get("evalscope_args")),
        evalscope_perf_dataset=t.get("evalscope_perf_dataset"),
        evalscope_perf_args=_parse_evalscope_perf_args_block(
            f"{where}: evalscope_perf_args", t.get("evalscope_perf_args")),
        dataset_subset=t.get("dataset_subset"),
        dataset_split=t.get("dataset_split"),
        local_path=t.get("local_path"),
        # prefix knobs coerced via the shared helper (same rules as a test
        # case's `prefix:` block overrides)
        **_parse_prefix_fields(f"dataset '{name}'", t),
    )


def _build_node(name: str, n: dict, shared_env: Optional[dict] = None) -> NodeConfig:
    env = dict(shared_env or {})
    # node-level env overrides project-level shared env (normalized: YAML
    # nulls/bools become ""/"true"/"false", not "None"/"False")
    env.update(_normalize_env_block(n.get("env", {}) or {},
                                    f"nodes.{name}.env"))
    return NodeConfig(
        name=name,
        host=n.get("host", "localhost"),
        user=n.get("user", ""),
        port=int(n.get("port", 22)),
        key_path=n.get("key_path", ""),
        work_dir=n.get("work_dir", ""),
        vllm_bin=n.get("vllm_bin", "vllm"),
        env=env,
    )


def _build_node_role(raw: dict) -> NodeRole:
    return NodeRole(
        node=raw.get("node", ""),
        role=raw.get("role", ""),
        vllm_flags=raw.get("vllm_flags", {}) or {},
        env=raw.get("env", {}) or {},
    )


def _build_deploy(raw: dict):
    """Polymorphic deploy: dispatch on ``kind``.

    ``kind: pd_disaggregation`` → :class:`PDDeploy`; otherwise (absent)
    → :class:`MultiNodeDeploy` (single-instance-per-node, master+workers).
    """
    kind = (raw.get("kind") or "").strip()
    if kind == "pd_disaggregation":
        return _build_pd_deploy(raw)
    return _build_multinode_deploy(raw)


def _build_multinode_deploy(raw: dict) -> MultiNodeDeploy:
    roles = [_build_node_role(r) for r in (raw.get("nodes", []) or [])]
    return MultiNodeDeploy(nodes=roles)


def _build_pd_placement(raw: dict) -> PDPlacement:
    return PDPlacement(
        node=raw.get("node", ""),
        dp_rank_start=int(raw.get("dp_rank_start", 0)),
        dp_size_local=int(raw.get("dp_size_local", 1)),
    )


def _build_pd_group(raw: dict) -> PDGroup:
    return PDGroup(
        role=raw.get("role", ""),
        dp_size=int(raw.get("dp_size", 1)),
        tp_size=int(raw.get("tp_size", 1)),
        dp_address=raw.get("dp_address", ""),
        dp_rpc_port=int(raw.get("dp_rpc_port", 12321)),
        vllm_start_port=int(raw.get("vllm_start_port", 7100)),
        placements=[_build_pd_placement(p) for p in (raw.get("placements", []) or [])],
        vllm_flags=raw.get("vllm_flags", {}) or {},
        env=raw.get("env", {}) or {},
    )


def _build_pd_proxy(raw: dict) -> PDProxy:
    return PDProxy(
        script=raw.get("script", ""),
        node=raw.get("node", ""),
        host=raw.get("host", "0.0.0.0"),
        port=int(raw.get("port", 1999)),
        ready=raw.get("ready", "tcp"),
        prefiller_hosts=list(raw.get("prefiller_hosts", []) or []),
        prefiller_ports=list(raw.get("prefiller_ports", []) or []),
        decoder_hosts=list(raw.get("decoder_hosts", []) or []),
        decoder_ports=list(raw.get("decoder_ports", []) or []),
        extra_args=list(raw.get("extra_args", []) or []),
    )


def _build_pd_deploy(raw: dict) -> PDDeploy:
    groups = [_build_pd_group(g) for g in (raw.get("groups", []) or [])]
    proxy = _build_pd_proxy(raw["proxy"]) if raw.get("proxy") else None
    return PDDeploy(kind="pd_disaggregation", groups=groups, proxy=proxy)


def _build_spec_method(name: str, s: dict) -> SpecMethod:
    return SpecMethod(
        name=name,
        method=s.get("method", name),
        draft_model=s.get("draft_model"),
        num_speculative_tokens=s.get("num_speculative_tokens", 0),
        extra_args=s.get("extra_args", {}),
    )


# Keys the external_server block understands (project defaults block +
# case block, merged per key): host:port for a pre-started vLLM, or
# base_url (+api_key/model) for an online OpenAI-compatible service.
# prefillers (host:port list, host:port flavor only) is the metrics source
# for a PD-disaggregation external server — veriflow sums each engine's
# /metrics counters across the listed (host, port) pairs.
_EXTERNAL_SERVER_KEYS = ("host", "port", "wait_timeout",
                         "base_url", "api_key", "model", "prefillers")


def _build_external_server(name: str, raw,
                           defaults: Optional[dict] = None
                           ) -> Optional[ExternalServer]:
    """Parse a test case's ``external_server`` block.

    Two flavors: ``{host, port, wait_timeout}`` for a pre-started vLLM
    (only ``port`` required), or ``{base_url, api_key, model}`` for an
    online OpenAI-compatible service (``base_url`` is the full API root,
    OpenAI-SDK convention incl. the version path). Returns ``None`` when
    ``raw is None``: the CALLER decides whether a case with no case-level
    key becomes external — in a vllm-managed project the caller passes
    ``raw=None`` (case stays managed), in an ``external_server`` project
    the caller passes ``raw={}`` so the case inherits ``defaults`` (the
    implicit ``external_server: {}`` marker). ``defaults`` is the
    project-level ``external_server:`` block: its keys are merged under
    the case block (per key, case wins; a case key explicitly set to null
    wins as null and then falls back to the built-in default — it does
    not re-inherit the project value). The merged result is validated
    here, per case, so the project block itself may be partial (e.g. host
    only — or base_url only, with each case adding its own ``model``).
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(
            f"test case '{name}': external_server must be a mapping with at "
            f"least 'port' (got: {raw!r})")
    merged = {**(defaults or {}), **raw}
    unknown = [k for k in merged if k not in _EXTERNAL_SERVER_KEYS]
    if unknown:
        raise ValueError(
            f"test case '{name}': unknown external_server key(s) "
            f"{', '.join(sorted(map(str, unknown)))} — understood keys: "
            f"{', '.join(_EXTERNAL_SERVER_KEYS)}")

    api_base_url = str(merged.get("base_url") or "").strip().rstrip("/") \
        or None
    api_key = (str(merged["api_key"]).strip()
               if merged.get("api_key") else None)
    model = (str(merged["model"]).strip()
             if merged.get("model") else None)

    if api_base_url:
        # Online-service flavor: base_url wins over host/port (the block
        # may still carry them from the project defaults — for THIS case
        # they don't apply). host/port are parsed out of the URL purely
        # for display / the synthetic node.
        if not (api_base_url.startswith("http://")
                or api_base_url.startswith("https://")):
            raise ValueError(
                f"test case '{name}': external_server.base_url must be a "
                f"full http(s) URL (OpenAI-SDK convention, version path "
                f"included — e.g. https://api.example.com/v1; got: "
                f"{api_base_url!r})")
        if int(merged.get("port", 0) or 0) > 0:
            logger.warning(
                "test case '%s': external_server carries both base_url and "
                "port — base_url wins, host/port are ignored for this case",
                name)
        if merged.get("prefillers"):
            logger.warning(
                "test case '%s': external_server carries both base_url and "
                "prefillers — base_url wins, prefillers are ignored for "
                "this case (an online service exposes no /metrics to "
                "collect from)", name)
        parts = urlsplit(api_base_url)
        host = parts.hostname or "127.0.0.1"
        port = parts.port or (443 if parts.scheme == "https" else 80)
        prefillers = []
    else:
        # host:port flavor (pre-started vLLM).
        port = int(merged.get("port", 0) or 0)
        if port <= 0:
            raise ValueError(
                f"test case '{name}': external_server.port is required — set "
                f"it in the case's external_server block or the project-level "
                f"external_server block (the port the pre-started server "
                f"listens on)")
        host = str(merged.get("host") or "127.0.0.1")
        prefillers = _parse_prefillers(name, merged.get("prefillers"))
    return ExternalServer(
        host=host,
        port=port,
        wait_timeout=int(merged.get("wait_timeout", 600) or 600),
        api_base_url=api_base_url,
        api_key=api_key,
        model=model,
        prefillers=prefillers,
    )


def _parse_prefillers(name: str, raw) -> list:
    """Parse the ``prefillers`` block: a list of ``{host, ports}`` entries.

    ``ports`` accepts a YAML list of ints (``[7100, 7101]``) or a single
    space-separated string (``"7100 7101"`` — matches vllm bench's
    multi-value flag habit). Each port must be a positive int. Returns a
    list of :class:`PrefillerEndpoint`. ``None``/empty → ``[]``.
    """
    if not raw:
        return []
    if not isinstance(raw, list):
        raise ValueError(
            f"test case '{name}': external_server.prefillers must be a list "
            f"of '{{host, ports}}' mappings (got: {raw!r})")
    out = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(
                f"test case '{name}': external_server.prefillers[{i}] must "
                f"be a mapping with 'host' and 'ports' (got: {item!r})")
        host = str(item.get("host") or "").strip()
        if not host:
            raise ValueError(
                f"test case '{name}': external_server.prefillers[{i}] is "
                f"missing 'host'")
        ports_raw = item.get("ports")
        if ports_raw is None:
            raise ValueError(
                f"test case '{name}': external_server.prefillers[{i}] is "
                f"missing 'ports'")
        if isinstance(ports_raw, str):
            ports_seq = ports_raw.split()
        elif isinstance(ports_raw, (list, tuple)):
            ports_seq = list(ports_raw)
        else:
            raise ValueError(
                f"test case '{name}': external_server.prefillers[{i}].ports "
                f"must be a list or space-separated string (got: "
                f"{ports_raw!r})")
        ports = []
        for p in ports_seq:
            try:
                pi = int(p)
            except (TypeError, ValueError):
                raise ValueError(
                    f"test case '{name}': external_server.prefillers[{i}] "
                    f"has a non-integer port {p!r}")
            if pi <= 0:
                raise ValueError(
                    f"test case '{name}': external_server.prefillers[{i}] "
                    f"port must be a positive int (got: {pi})")
            ports.append(pi)
        if not ports:
            raise ValueError(
                f"test case '{name}': external_server.prefillers[{i}] has "
                f"no ports")
        out.append(PrefillerEndpoint(host=host, ports=ports))
    return out


# Keys the top-level `mooncake_master:` block understands.
_MOONCAKE_MASTER_KEYS = ("host", "port")


def _build_mooncake_master(project_name: str, raw) -> Optional[MooncakeMaster]:
    """Parse the top-level ``mooncake_master:`` block.

    ``raw=None`` (absent, or present-but-null — a natural mid-edit state,
    same tolerance as the engine blocks) → ``None``: DRAM/SSD keep coming from
    the server's own ``/metrics`` tier counters. The block needs ``port``
    (there is no sensible default for a separate service); ``host`` defaults
    to 127.0.0.1. Unknown keys are a hard error (the block is small enough
    that a typo'd key must not pass silently).
    """
    if raw is None:
        return None
    where = f"project '{project_name}': mooncake_master"
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be a mapping of host/port "
                         f"(got: {raw!r})")
    unknown = [k for k in raw if k not in _MOONCAKE_MASTER_KEYS]
    if unknown:
        raise ValueError(f"{where} has unknown key(s): "
                         f"{', '.join(sorted(unknown))} "
                         f"(understood: host, port)")
    host = str(raw.get("host") or "127.0.0.1").strip()
    port_raw = raw.get("port")
    if port_raw is None:
        raise ValueError(f"{where}.port is required — set it to the Mooncake "
                         f"master service port (e.g. 9003)")
    try:
        port = int(port_raw)
    except (TypeError, ValueError):
        raise ValueError(f"{where}.port must be an integer "
                         f"(got: {port_raw!r})") from None
    if port <= 0:
        raise ValueError(f"{where}.port must be a positive int (got: {port})")
    return MooncakeMaster(host=host, port=port)


# Tools that consume ``vllm_bench_args`` (the vllm bench command family):
# the only tools that understand ``request_rate: tune_max``, and the only
# ones the project's ``vllm_bench:`` common block merges into.
_RATE_TOOLS = ("vllm_bench", "long_stability", "prefix_repeat")


def _parse_request_rate(name: str, raw_rr, test_tool: str):
    """Parse a test case's ``request_rate`` field.

    ``tune_max`` (auto-tune the maximum rate whose run satisfies ALL
    criteria — veriflow/request_rate_tuner.py) enables tuning; anything
    else means no tuning. A FIXED rate is a bench flag
    (``vllm_bench_args.request_rate``). Only the vllm_bench /
    long_stability / prefix_repeat tools understand it (a prefix_repeat
    case tunes over its generated prefix corpus — see
    runners/prefix_repeat.py ``prepare_rate_tune_setup``).
    """
    if not (isinstance(raw_rr, str) and raw_rr.strip() == "tune_max"):
        return None
    if test_tool not in _RATE_TOOLS:
        logger.warning("test case '%s': request_rate is set but test_tool "
                       "is '%s' — it only applies to %s; ignoring it",
                       name, test_tool, "/".join(_RATE_TOOLS))
        return None
    return "tune_max"


def _parse_prefix_block(name: str, raw, test_tool: str) -> Optional[dict]:
    """Parse a test case's ``prefix:`` block (prefix_repeat knob overrides).

    Unlike the case-level ``evalscope:`` block — which keeps unknown keys
    verbatim for the runner to merge — this block's keys feed
    ``dataclasses.replace()`` in apply_prefix_overrides(), so unknown keys
    are DROPPED after warning (they would raise TypeError at resolution
    time). Wrong-tool blocks are dropped whole (same precedent as
    ``request_rate``), and values are coerced exactly like the same keys
    written on the dataset (_parse_prefix_fields).
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        logger.warning("test case '%s': `prefix:` block must be a mapping "
                       "of prefix knobs, got %s — ignoring it",
                       name, type(raw).__name__)
        return None
    if test_tool != "prefix_repeat":
        logger.warning("test case '%s': `prefix:` block set but test_tool "
                       "is '%s' — it only applies to the prefix_repeat "
                       "tool; ignoring it", name, test_tool)
        return None
    unknown = set(raw) - set(PREFIX_FIELDS)
    if unknown:
        logger.warning("test case '%s': unknown prefix key(s) %s (expected "
                       "one of %s); dropping them. Corpus-source fields "
                       "(dataset_path/subset/split) belong on the dataset "
                       "— define a second dataset entry instead",
                       name, sorted(unknown), ", ".join(PREFIX_FIELDS))
        raw = {k: v for k, v in raw.items() if k in PREFIX_FIELDS}
    clean = _parse_prefix_fields(f"test case '{name}': prefix", raw)
    if (int(clean.get("prefix_input_len", 0) or 0) > 0
            and any(clean.get(k) is not None for k in
                    ("prefix_length_mean", "prefix_length_std",
                     "prefix_length_min", "prefix_length_max"))):
        logger.warning("test case '%s': prefix block sets both "
                       "prefix_input_len and a prefix_length_* knob — "
                       "variable-length mode wins and prefix_input_len is "
                       "ignored", name)
    if ((clean.get("random_range_ratio") or 0) > 0
            and any(clean.get(k) is not None for k in
                    ("prefix_length_mean", "prefix_length_std",
                     "prefix_length_min", "prefix_length_max"))):
        logger.warning("test case '%s': prefix block sets both "
                       "random_range_ratio and a prefix_length_* knob — "
                       "the explicit length knobs win and the ratio is "
                       "ignored (null-clear the prefix_length_* keys to "
                       "use the ratio)", name)
    return clean or None


def _build_test_case(raw: dict,
                     external_defaults: Optional[dict] = None,
                     *,
                     engine: str = "vllm",
                     project_name: str = "") -> TestCase:
    criteria = [_build_criterion(c) for c in raw.get("criteria", [])]
    deploy_raw = raw.get("deploy")
    # Engine consistency: a project declares ONE engine (vllm or
    # external_server); cases must match it. Mixing is a hard config error
    # (the old mixed-project handling code is gone — it misled users).
    raw_ext = raw.get("external_server")
    case_name = raw.get("name")
    if engine == "vllm":
        # A case-level `external_server` key (even the empty {} marker) in a
        # vllm-managed project is a mixed config — reject, do not silently
        # treat the case as external. `external_server: null` (.get -> None)
        # reads as "not set" and is allowed (no-op, not an error).
        if raw_ext is not None:
            raise ValueError(
                f"project '{project_name}', test case '{case_name}': this is a "
                f"vllm-managed project (project-level 'vllm:' or default) but "
                f"the case carries a case-level 'external_server' key — vllm "
                f"and external_server engines cannot be mixed in one project. "
                f"Move this case to a separate external_server project file.")
    else:  # engine == "external_server"
        # The flip: in an external_server project, a case with NO case-level
        # key defaults to external (inherits the project block — i.e. the
        # implicit `external_server: {}` marker). A case-level key (incl. {})
        # is the per-case override.
        if raw_ext is None:
            raw_ext = {}
        # Reject any vllm-managed serving config on an external case — the
        # engine is external, these fields would be ignored / misleading.
        reasons = []
        if raw.get("vllm_flags"):
            reasons.append("vllm_flags")
        if deploy_raw is not None:
            reasons.append("deploy")
        sm = raw.get("spec_method", "baseline")
        if sm != "baseline":
            reasons.append(f"spec_method={sm!r}")
        if reasons:
            raise ValueError(
                f"project '{project_name}', test case '{case_name}': this is an "
                f"external_server project but the case configures vllm-managed "
                f"serving ({', '.join(reasons)}) — vllm and external_server "
                f"engines cannot be mixed. Move this case to a separate vllm "
                f"project file.")
    external_server = _build_external_server(case_name, raw_ext,
                                             defaults=external_defaults)
    if external_server and deploy_raw:
        # Unreachable after the checks above (external project rejects
        # deploy_raw; vllm project rejects case-level external_server), but
        # kept as a defensive guard in case the routing ever changes.
        logger.warning("test case '%s': both deploy and external_server are "
                       "set — deploy wins, external_server is ignored",
                       case_name)
        external_server = None
    tool = raw.get("test_tool", "vllm_bench")
    evalscope_block = None
    if raw.get("evalscope_args") is not None:
        if tool != "evalscope":
            hint = ("evalscope perf takes its case-level flags in "
                    "`evalscope_perf_args:`"
                    if tool == "evalscope_perf" else
                    "it only applies to the evalscope accuracy tool")
            logger.warning("test case '%s': `evalscope_args:` block set but "
                           "test_tool is '%s' — dropped (%s)",
                           raw.get("name"), tool, hint)
        else:
            evalscope_block = _parse_evalscope_args_block(
                f"test case '{raw.get('name')}': evalscope_args",
                raw.get("evalscope_args"))
    evalscope_perf_block = None
    if raw.get("evalscope_perf_args") is not None:
        if tool != "evalscope_perf":
            logger.warning("test case '%s': `evalscope_perf_args:` block set "
                           "but test_tool is '%s' — it only applies to the "
                           "evalscope_perf tool; dropped",
                           raw.get("name"), tool)
        else:
            evalscope_perf_block = _parse_evalscope_perf_args_block(
                f"test case '{raw.get('name')}': evalscope_perf_args",
                raw.get("evalscope_perf_args"))
    # vllm_bench_args only applies to the bench command family — on other
    # tools it would silently do nothing.
    if raw.get("vllm_bench_args") and tool not in _RATE_TOOLS:
        logger.warning("test case '%s': `vllm_bench_args` set but test_tool "
                       "is '%s' — it only applies to %s; dropped",
                       raw.get("name"), tool, "/".join(_RATE_TOOLS))
    # Old per-tool field spellings, warned and ignored — every tool now
    # takes its load knobs in its args block (see the TestCase docstring).
    prefix_cfg = _parse_prefix_block(raw.get("name"), raw.get("prefix"),
                                     raw.get("test_tool", "vllm_bench"))
    # badcase_args only applies to the badcase tool — a passthrough dict of
    # runner knobs (cases_dir / k_override / skip_judge / judge_* / ...).
    badcase_block = None
    if raw.get("badcase_args") is not None:
        if tool != "badcase":
            logger.warning("test case '%s': `badcase_args:` block set but "
                           "test_tool is '%s' — it only applies to the "
                           "badcase tool; dropped", raw.get("name"), tool)
        else:
            badcase_block = _parse_badcase_args_block(
                f"test case '{raw.get('name')}': badcase_args",
                raw.get("badcase_args"))
    request_rate = _parse_request_rate(
        raw["name"], raw.get("request_rate"), raw.get("test_tool", "vllm_bench"))
    vllm_bench_args = dict(raw.get("vllm_bench_args", {}) or {}) \
        if tool in _RATE_TOOLS else {}
    # Report-only text-quality scan toggle, configured PER TEST CASE
    # (default OFF). Single supported style: the boolean `text_quality: true`.
    tq_raw = raw.get("text_quality")
    if tq_raw is None:
        tq_enabled = False
    elif isinstance(tq_raw, bool):
        tq_enabled = tq_raw
    else:
        raise ValueError(
            f"test case '{raw.get('name')}': text_quality must be a boolean "
            f"(e.g. `text_quality: true`), got: {tq_raw!r}")
    if tq_enabled:
        logger.info("test case '%s': text-quality scan enabled", raw.get("name"))
    return TestCase(
        name=raw["name"],
        model=raw["model"],
        test_tool=raw.get("test_tool", "vllm_bench"),
        dataset=raw.get("dataset", ""),
        spec_method=raw.get("spec_method", "baseline"),
        node=raw.get("node", "local"),
        limit=raw.get("limit"),
        vllm_flags=raw.get("vllm_flags", {}) or {},
        vllm_bench_args=vllm_bench_args,
        evalscope_args=evalscope_block,
        evalscope_perf_args=evalscope_perf_block,
        prefix=prefix_cfg,
        badcase_args=badcase_block,
        criteria=criteria,
        duration_hours=float(raw.get("duration_hours", 0.0)),
        request_rate=request_rate,
        tool_timeout=raw.get("tool_timeout", 0),
        deploy=_build_deploy(deploy_raw) if deploy_raw else None,
        external_server=external_server,
        text_quality_enabled=tq_enabled,
    )


def _build_project(name: str, p: dict,
                   shared_env: Optional[dict] = None) -> Project:
    models = {n: _build_model(n, m) for n, m in p.get("models", {}).items()}
    datasets = {n: _build_dataset(n, d) for n, d in p.get("datasets", {}).items()}
    nodes_raw = p.get("nodes", {}) or {}
    # Always have an implicit "local" node available.
    nodes = {"local": NodeConfig(name="local", env=dict(shared_env or {}))}
    for n, nd in nodes_raw.items():
        nodes[n] = _build_node(n, nd, shared_env=shared_env)
    spec_methods = {n: _build_spec_method(n, s)
                    for n, s in p.get("spec_methods", {}).items()}
    if "baseline" not in spec_methods:
        spec_methods["baseline"] = SpecMethod(name="baseline", method="none")
    vllm = VLLMServerConfig(flags=p.get("vllm", {}) or {})
    # Common vllm bench args shared across all test cases. Per-case
    # `vllm_bench_args` override these (case-level wins). Baked into each
    # bench-family case at load so the runner/dry-run see the merged args
    # with no change; other tools' cases never read them.
    vllm_bench_common = p.get("vllm_bench", {}) or {}
    # Common evalscope params shared across the project (top-level
    # `evalscope:` block, same schema as the dataset/case `evalscope_args:`
    # blocks). Deep-merged into EVERY dataset's `evalscope_args` at load
    # time (common < dataset), so the runner sees one merged dict; the
    # case-level block merges on top at build time. Plain flags here do
    # NOT flow into evalscope_perf cases (different command — perf reads
    # `evalscope_perf_args`).
    evalscope_common = _parse_evalscope_args_block(
        f"project '{name}': evalscope", p.get("evalscope")) or {}
    if evalscope_common:
        for ds in datasets.values():
            ds.evalscope_args = merge_evalscope_config(
                evalscope_common, ds.evalscope_args or {}) or None
    # Common external-server defaults (top-level `external_server:` block):
    # merged per key under each case's own `external_server` block (case
    # wins). In an external_server project, cases with no case-level key
    # DEFAULT to external (inherit this block — the implicit `{}`
    # marker); in a vllm project, a case-level `external_server` key is a
    # config error (engines cannot be mixed). The block may be partial
    # (port is validated per case, after merge).
    external_common_raw = p.get("external_server")
    if external_common_raw is None:
        external_common = {}
    elif not isinstance(external_common_raw, dict):
        raise ValueError(
            f"project '{name}': external_server must be a mapping of "
            f"host/port/wait_timeout/base_url/api_key/model defaults "
            f"(got: {external_common_raw!r})")
    else:
        external_common = external_common_raw
    # Engine mutual exclusivity: a project declares AT MOST ONE of
    # `vllm:`, `external_server:`, `sglang:`. They cannot be mixed — a
    # mixed project makes the "one engine per project" mental model fuzzy
    # and risks startup cleanup killing a manually-started server. A
    # present-but-null block counts as absent (tolerates mid-edit files /
    # commented-out blocks).
    has_vllm_key = "vllm" in p and p.get("vllm") is not None
    has_external = external_common_raw is not None
    has_sglang = "sglang" in p and p.get("sglang") is not None
    present = []
    if has_vllm_key:
        present.append("vllm")
    if has_external:
        present.append("external_server")
    if has_sglang:
        present.append("sglang")
    if len(present) > 1:
        raise ValueError(
            f"project '{name}': engines are mutually exclusive — configure "
            f"AT MOST ONE of 'vllm:', 'external_server:', 'sglang:' per "
            f"project. Found: {', '.join(present)}. Put each engine in its "
            f"own project file.")
    if has_sglang:
        # sglang is recognized as a peer for the mutual-exclusivity check
        # above, but sglang serving is NOT implemented in veriflow (it
        # appears only in stale-process cleanup patterns). Reject upfront
        # so a pure `sglang:` project fails loudly at config load, not
        # silently at serve time.
        raise ValueError(
            f"project '{name}': sglang serving is not yet implemented in "
            f"veriflow (it appears only in stale-process cleanup patterns). "
            f"To target a pre-started sglang server, use an "
            f"'external_server:' block (host/port or base_url) instead.")
    engine = "external_server" if has_external else "vllm"
    # Top-level `mooncake_master:` block — the Mooncake master service behind
    # Mooncake-wired vLLM servers. When configured, the per-case DRAM/SSD
    # prefix-cache hit rates are collected PREFERENTIALLY from the master's
    # own /metrics (many vLLM builds expose no Mooncake tier counters on
    # their own /metrics). Engine-agnostic: applies to managed and external
    # servers alike, and it is a metrics source only — never a routing
    # target.
    mooncake_master = _build_mooncake_master(name, p.get("mooncake_master"))
    if mooncake_master is not None:
        logger.info("Mooncake master configured: %s — DRAM/SSD prefix-cache "
                    "hit rates will be collected from its /metrics",
                    mooncake_master)
    test_cases = [_build_test_case(tc, external_defaults=external_common,
                                   engine=engine, project_name=name)
                  for tc in (p.get("test_cases", []) or [])]
    if vllm_bench_common:
        for tc in test_cases:
            if tc.test_tool in _RATE_TOOLS:
                tc.vllm_bench_args = {**vllm_bench_common,
                                      **(tc.vllm_bench_args or {})}
    # A veriflow-managed case serves the model itself, so it needs a model
    # path; external-server cases don't (someone else started the server).
    for tc in test_cases:
        mc = models.get(tc.model)
        if tc.external_server is None:
            if mc is not None and not mc.path:
                logger.warning(
                    "test case '%s': model '%s' has no path — veriflow-managed "
                    "serving needs one (only external_server cases may omit it)",
                    tc.name, tc.model)
        elif (mc is not None and not tc.external_server.model
              and not mc.served_model_name and not mc.path):
            # nothing to put in the requests' model field: vllm bench falls
            # back to the server's first model; evalscope/lm_eval would send
            # an empty name.
            logger.warning(
                "test case '%s': external-server case has no model name to "
                "request — set external_server.model (the online service's "
                "model id) or the model entry's served_model_name/path",
                tc.name)
    return Project(
        name=name,
        description=p.get("description", ""),
        models=models,
        datasets=datasets,
        nodes=nodes,
        spec_methods=spec_methods,
        vllm=vllm,
        test_cases=test_cases,
        engine=engine,
        mooncake_master=mooncake_master,
    )


def load_config(config_path: str) -> VeriflowConfig:
    """Load veriflow config from a YAML file.

    One file = one project. The top-level YAML dict (minus global keys
    ``results_dir`` / ``env``) is the project. ``results_dir`` and ``env``
    are global. The project name defaults to the config file's stem when
    not given in YAML.
    """
    global ASCEND_ENV_SCRIPTS

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Config {config_path} is not a mapping")

    # --- global globals ---
    results_dir = raw.get("results_dir", "results")
    seed = int(raw.get("seed", 42))

    # --- the `env:` block: CANN scripts to source + shared env vars ---
    # Tolerate a null/empty block (a natural mid-edit state) and warn on
    # non-mapping garbage instead of crashing with an opaque TypeError.
    env_block = raw.get("env")
    if env_block is not None and not isinstance(env_block, dict):
        logger.warning("env: block is a %s, not a mapping — ignored",
                       type(env_block).__name__)
        env_block = None

    # ascend_scripts: a path string or a list of paths. Every load fully
    # determines the value — an absent key CLEARS the list (nothing is
    # sourced), so a config never inherits a previous config's override.
    raw_scripts = (env_block or {}).get("ascend_scripts")
    if raw_scripts is None:
        ASCEND_ENV_SCRIPTS = []
    elif isinstance(raw_scripts, str):
        ASCEND_ENV_SCRIPTS = [raw_scripts]
    elif isinstance(raw_scripts, list):
        ASCEND_ENV_SCRIPTS = [str(s) for s in raw_scripts]
    else:
        raise ValueError(
            "env.ascend_scripts must be a path string or a list of paths, "
            f"got {type(raw_scripts).__name__}")

    # Shared env vars applied to every node's vllm serve process
    # (HCCL/GLOO/OMP ...) — the equivalent of `export K=V` in the shell
    # before running the flow. Two spellings, freely mixed: flat keys
    # directly under `env:` (any key other than the reserved
    # `ascend_scripts`/`vars`) and the nested `env.vars` map; on a
    # collision the nested `vars` entry wins. Per-node `nodes.<name>.env`
    # overrides both.
    shared_env: dict = {}
    if env_block:
        flat = {k: v for k, v in env_block.items()
                if k not in ("ascend_scripts", "vars")}
        nested = env_block.get("vars")
        if nested is None:
            nested = {}
        elif not isinstance(nested, dict):
            raise ValueError("env.vars must be a mapping of environment "
                             f"variables, got {type(nested).__name__}")
        for k in sorted(set(flat) & set(nested)):
            logger.warning(
                "env: key %r set both flat and under env.vars — "
                "using the env.vars value %r", k, nested[k])
        shared_env = _normalize_env_block({**flat, **nested}, "env:")

    # Export equivalence: the shared vars also apply to the veriflow
    # process itself — its own HTTP calls (health checks, /metrics, dataset
    # downloads) read them from os.environ — exactly like `export K=V`
    # before starting the flow. This is also how the locally-run test
    # tools receive them on remote-node / multinode / PD / external-server
    # cases, where the runner's env is built from the local machine's
    # os.environ (see TestRunner.__init__). Serve/tool processes
    # additionally get them through the explicit node-env layering
    # (resolve_node_env), so both paths agree.
    if shared_env:
        for k, v in shared_env.items():
            os.environ[k] = v
        # Re-merge so a config no_proxy / NO_PROXY takes effect for the
        # process's own `requests` calls (deferred import: env_utils
        # imports this module).
        from veriflow.env_utils import _update_process_no_proxy
        _update_process_no_proxy()

    # --- the project: everything except the global keys ---
    pdef = {k: v for k, v in raw.items() if k not in {"results_dir", "env"}}
    # seed is also a vllm flag in this schema, so don't strip it from the
    # project (it lives under `vllm:`). Top-level seed is separate.
    pname = pdef.get("name") or os.path.splitext(
        os.path.basename(config_path))[0]
    project = _build_project(pname, pdef, shared_env=shared_env)

    logger.info(
        "Loaded veriflow config from %s: project '%s', results_dir=%s",
        config_path, project.name, results_dir,
    )
    logger.info("  %d model(s), %d dataset(s), %d test case(s)",
                len(project.models), len(project.datasets),
                len(project.test_cases))
    if project.models:
        logger.info("  models: %s", ", ".join(project.models))
    if project.datasets:
        logger.info("  datasets: %s", ", ".join(project.datasets))
    if project.nodes:
        logger.info("  nodes: %s", ", ".join(project.nodes))
    if project.spec_methods:
        logger.info("  spec_methods: %s", ", ".join(project.spec_methods))
    for i, tc in enumerate(project.test_cases, 1):
        logger.info(
            "  test_case %d/%d: %s (tool=%s, model=%s, dataset=%s, node=%s, spec=%s, criteria=%d)",
            i, len(project.test_cases), tc.name, tc.test_tool, tc.model,
            tc.dataset, tc.node, tc.spec_method, len(tc.criteria),
        )

    # Each node's values that differ from the shared ones (its own
    # `nodes.<name>.env` overrides; node.env = shared + node raw) — for
    # the report's per-node-override section. Nodes with nothing of their
    # own contribute no entry.
    node_env: dict = {}
    for name, node in project.nodes.items():
        overrides = {k: v for k, v in node.env.items()
                     if shared_env.get(k) != v}
        if overrides:
            node_env[name] = overrides

    return VeriflowConfig(
        projects=[project], results_dir=results_dir, seed=seed,
        env={
            # the env: block as configured, for the report's chapter 2 —
            # effective values (flat + env.vars merged), not YAML spelling
            "ascend_scripts": list(ASCEND_ENV_SCRIPTS),
            "vars": dict(shared_env),
            "node_env": node_env,
        })
