"""Render a published single-node or dual-node PD Recipe into a temporary SIT config."""

import argparse
import json
import os
import shlex
import socket
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode
from urllib.request import urlopen

import regex as re
import yaml

RECIPE_SITE = "https://recipes.vllm.ai"
RENDER_TIMEOUT_SECONDS = 20
SIT_SERVICE_FLAGS = {"--host", "--port", "--served-model-name"}
# The Recipe site renders `docker run -e VAR=...:$VAR`, where the outer shell
# expands the reference. SIT passes the env dict straight to the server process,
# so only these reference-style path lists are expanded here.
ENV_REFERENCE_KEYS = {"LD_PRELOAD", "LD_LIBRARY_PATH"}
ENV_REFERENCE_PATTERN = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")


def recipe_url(recipe: dict[str, Any]) -> str:
    model = quote(recipe["hf_id"], safe="/")
    if recipe.get("deploy_type") == "pd_cluster":
        return f"{RECIPE_SITE}/{model}/presets/{quote(recipe['preset'], safe='')}.json"
    query = urlencode(
        {
            "hardware": recipe["hardware"],
            "variant": recipe["variant"],
            "frontend": "python",
            "nodes": recipe.get("nodes", 1),
        }
    )
    return f"{RECIPE_SITE}/{model}.json?{query}"


def select_recipe_point(recipe_config: dict[str, Any], render: dict[str, Any]) -> dict[str, Any]:
    """Select the recipe point requested by the Nightly config."""
    points = render.get("points")
    if not isinstance(points, dict) or not points:
        return render
    point = recipe_config.get("point") or render.get("default_point") or "default"
    try:
        selected = points[point]
    except KeyError:
        choices = ", ".join(sorted(points))
        raise ValueError(f"Recipe point {point!r} is not available; choices: {choices}") from None
    if not isinstance(selected, dict):
        raise ValueError(f"Recipe point {point!r} must be an object")
    return selected


def sit_server_args(args: list[str], port_var: str = "$SERVER_PORT") -> list[str]:
    # SIT manages the listening port and queries the server with its checkpoint name.
    result = []
    remaining = iter(args)
    for arg in remaining:
        flag, equals, _ = arg.partition("=")
        if flag.replace("_", "-") in SIT_SERVICE_FLAGS:
            if not equals:
                next(remaining, None)
        else:
            result.append(arg)
    return [*result, "--port", port_var]


def expand_env_references(env: dict[str, str]) -> dict[str, str]:
    """Expand shell-style $VAR / ${VAR} references left over from the Recipe site.

    References resolve against the environment the renderer runs in, matching
    what the shell would have expanded before ``docker run -e``. Undefined
    variables become empty, as in the shell. Other env values stay literal.
    """

    def replace(match: re.Match[str]) -> str:
        return os.environ.get(match.group(1) or match.group(2), "")

    return {
        key: ENV_REFERENCE_PATTERN.sub(replace, value) if key in ENV_REFERENCE_KEYS else value
        for key, value in env.items()
    }


def recipe_envs(recipe_env: dict[str, str]) -> dict[str, str]:
    # SIT replaces this placeholder with a free port at runtime.
    return {**expand_env_references(recipe_env), "SERVER_PORT": "DEFAULT_PORT"}


def serve_launch(render: dict[str, Any]) -> tuple[list[str], dict[str, str]]:
    argv = render["argv"]
    env = render["env"]
    if (
        not isinstance(argv, list)
        or len(argv) < 3
        or argv[:2] != ["vllm", "serve"]
        or not all(isinstance(arg, str) for arg in argv)
        or not isinstance(env, dict)
        or not all(isinstance(value, str) for value in env.values())
    ):
        raise ValueError("Recipe response must contain a vllm serve argv and string environment")

    return argv, env


def render_single_node(config: dict[str, Any], render: dict[str, Any]) -> dict[str, Any]:
    recipe = config["recipe"]
    selection = render["selection"]
    if (
        selection.get("adjusted")
        or selection.get("pd")
        or selection.get("hardware") != recipe["hardware"]
        or selection.get("variant") != recipe["variant"]
        or render.get("deploy_type") != "single_node"
        or render.get("node_count") != recipe.get("nodes", 1)
    ):
        raise ValueError("Recipe selection differs from the requested single-node configuration")

    argv, env = serve_launch(render)
    cases = []
    for case in config["test_cases"]:
        if case.get("service_mode", "openai") != "openai" or case["model"] != argv[2]:
            raise ValueError("Recipe checkpoint or service mode does not match the SIT case")
        if case.get("server_cmd_extra"):
            raise ValueError("server_cmd_extra must be empty for Recipe Nightly runs")
        cases.append(
            {
                **case,
                "envs": recipe_envs(env),
                "server_cmd": sit_server_args(argv[3:]),
            }
        )
    if not cases:
        raise ValueError("Recipe config has no SIT test cases")
    return {**config, "test_cases": cases}


def pd_flag(argv: list[str], flag: str, default: str | None = None) -> str:
    for index, arg in enumerate(argv):
        if arg == flag and index + 1 < len(argv) and not argv[index + 1].startswith("--"):
            return argv[index + 1]
        if arg.startswith(f"{flag}="):
            return arg.split("=", 1)[1]
    if default is None:
        raise ValueError(f"PD Recipe is missing {flag}")
    return default


def _resolve_single_node_ip() -> str:
    for key in ("LOCAL_IP", "VLLM_HOST_IP", "HCCL_IF_IP", "HOST_IP"):
        value = os.environ.get(key, "").strip()
        if value and not value.startswith("$"):
            return value
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    return "127.0.0.1"


def _resolve_single_node_nic() -> str:
    for key in ("NIC_NAME", "IFACE_NAME", "HCCL_SOCKET_IFNAME"):
        value = os.environ.get(key, "").strip()
        if value and not value.startswith("$"):
            return value
    return ""


def _strip_missing_comm_res_path(args: list[str]) -> tuple[list[str], bool]:
    """Drop ascend_local_comm_res_path from --kv-transfer-config when the dir is missing or empty."""
    updated = list(args)
    stripped = False
    for index, arg in enumerate(updated):
        raw_json: str | None = None
        value_index: int | None = None
        if arg in ("--kv-transfer-config", "--kv_transfer_config") and index + 1 < len(updated):
            raw_json = updated[index + 1]
            value_index = index + 1
        elif arg.startswith(("--kv-transfer-config=", "--kv_transfer_config=")):
            raw_json = arg.split("=", 1)[1]
            value_index = index
        if raw_json is None or value_index is None:
            continue
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError:
            continue
        extra = payload.get("kv_connector_extra_config") if isinstance(payload, dict) else None
        if not isinstance(extra, dict) or not isinstance(extra.get("ascend_local_comm_res_path"), str):
            continue
        comm_dir = Path(extra["ascend_local_comm_res_path"])
        if comm_dir.is_dir() and any(comm_dir.glob("ub_endpoint_npu_*.json")):
            continue
        extra.pop("ascend_local_comm_res_path", None)
        encoded = json.dumps(payload, separators=(",", ":"))
        if value_index == index:
            updated[index] = f"{arg.split('=', 1)[0]}={encoded}"
        else:
            updated[value_index] = encoded
        stripped = True
    return updated, stripped


def render_single_node_pd(config: dict[str, Any], render: dict[str, Any]) -> dict[str, Any]:
    recipe = config["recipe"]
    if any(render.get(key) != recipe[key] for key in ("hardware", "variant", "preset")):
        raise ValueError("Recipe selection differs from the requested PD preset")
    if render.get("strategy") != "pd_cluster":
        raise ValueError("Recipe selection is missing the pd_cluster strategy")

    host_ip = _resolve_single_node_ip()
    nic_name = _resolve_single_node_nic()
    placeholders = {
        "$PREFILL_NODE_1": host_ip,
        "$DECODE_NODE_1": host_ip,
    }
    if nic_name:
        placeholders["$IFACE_NAME"] = nic_name

    role_launches: dict[str, tuple[list[str], dict[str, str]]] = {}
    role_devices: list[str] = []
    for role in ("prefill", "decode"):
        pool = render[role]
        if pool["nodes"] != 1 or len(pool["node_commands"]) != 1 or pool["node_commands"][0]["node_rank"] != 0:
            raise ValueError(f"PD Recipe must contain one node command for {role}")
        argv, env = serve_launch(pool["node_commands"][0])
        role_launches[role] = (argv, env)
        devices = env.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
        if devices and not devices.startswith("$"):
            role_devices.append(devices)

    cases = []
    for case in config["test_cases"]:
        if case.get("service_mode") != "pd":
            raise ValueError("Single-node PD Recipe requires service_mode: pd")
        pd_server_cmds: list[list[str]] = []
        pd_server_envs: list[dict[str, str]] = []
        base_envs = dict(case.get("envs", {}))
        if (
            os.environ.get("ASCEND_GLOBAL_RESOURCE_CONFIG")
            and base_envs.get("ASCEND_LOCAL_COMM_RES") == '{"version":"1.3"}'
        ):
            base_envs.pop("ASCEND_LOCAL_COMM_RES", None)
        if os.environ.get("ASCEND_LOCAL_COMM_RES") and base_envs.get("ASCEND_LOCAL_COMM_RES") == '{"version":"1.3"}':
            base_envs["ASCEND_LOCAL_COMM_RES"] = os.environ["ASCEND_LOCAL_COMM_RES"]
        for role, port_var in (("prefill", "$PREFILL_PORT"), ("decode", "$DECODE_PORT")):
            argv, env = role_launches[role]
            if argv[2] != case["model"]:
                raise ValueError(f"Recipe checkpoint does not match the SIT case for {role}")
            args = [placeholders.get(arg, arg) for arg in sit_server_args(argv[3:], port_var=port_var)]
            args, stripped_comm_res = _strip_missing_comm_res_path(args)
            pd_server_cmds.append([case["model"], "--host", "0.0.0.0", "--served-model-name", case["model"], *args])
            expanded_env: dict[str, str] = {}
            for key, value in expand_env_references(env).items():
                if key == "ASCEND_RT_VISIBLE_DEVICES":
                    continue
                if value == "$IFACE_NAME" and not nic_name:
                    continue
                expanded_env[key] = placeholders.get(value, value)
            if (
                os.environ.get("ASCEND_GLOBAL_RESOURCE_CONFIG")
                and expanded_env.get("ASCEND_LOCAL_COMM_RES") == '{"version":"1.3"}'
            ):
                expanded_env.pop("ASCEND_LOCAL_COMM_RES", None)
            if (
                os.environ.get("ASCEND_LOCAL_COMM_RES")
                and expanded_env.get("ASCEND_LOCAL_COMM_RES") == '{"version":"1.3"}'
            ):
                expanded_env["ASCEND_LOCAL_COMM_RES"] = os.environ["ASCEND_LOCAL_COMM_RES"]
            if stripped_comm_res and not any(
                k in os.environ or k in expanded_env or k in base_envs
                for k in ("ASCEND_LOCAL_COMM_RES", "ASCEND_GLOBAL_RESOURCE_CONFIG")
            ):
                expanded_env["ASCEND_LOCAL_COMM_RES"] = '{"version":"1.3"}'
            pd_server_envs.append(expanded_env)
        if not base_envs.get("ASCEND_RT_VISIBLE_DEVICES") and len(role_devices) == 2:
            base_envs["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(role_devices)
        for port_key in ("PREFILL_PORT", "DECODE_PORT", "PROXY_PORT"):
            base_envs.setdefault(port_key, "DEFAULT_PORT")
        cases.append(
            {
                **case,
                "envs": base_envs,
                "pd_server_envs": pd_server_envs,
                "pd_server_cmds": pd_server_cmds,
            }
        )
    if not cases:
        raise ValueError("Recipe config has no SIT test cases")
    return {**config, "test_cases": cases}


def _replace_pd_placeholder(value: str, placeholders: dict[str, str]) -> str:
    if value in placeholders:
        return placeholders[value]
    if value.startswith("--") and "=" in value:
        flag, rhs = value.split("=", 1)
        if rhs in placeholders:
            return f"{flag}={placeholders[rhs]}"
    return value


def _strip_served_model_name(args: list[str]) -> list[str]:
    result = []
    skipping_aliases = False
    for arg in args:
        if skipping_aliases and not arg.startswith("-"):
            continue
        flag, equals, _ = arg.partition("=")
        is_alias = flag.replace("_", "-") == "--served-model-name"
        skipping_aliases = is_alias and not equals
        if not is_alias:
            result.append(arg)
    return result


def _pd_instance_commands(commands: Any, label: str, expected: int | None = None) -> list[dict[str, Any]]:
    if not isinstance(commands, list) or not commands or (expected is not None and len(commands) != expected):
        need = expected if expected is not None else "at least 1"
        raise ValueError(f"PD Recipe must contain {need} node command(s) for {label}")
    count = len(commands)
    by_rank: dict[int, dict[str, Any]] = {}
    for entry in commands:
        if not isinstance(entry, dict) or type(entry.get("node_rank")) is not int:
            raise ValueError(f"PD Recipe node command for {label} is missing an integer node_rank")
        rank = entry["node_rank"]
        if rank in by_rank or not 0 <= rank < count:
            raise ValueError(f"PD Recipe has invalid or duplicate node_rank {rank} for {label}")
        by_rank[rank] = entry
    return [by_rank[rank] for rank in range(count)]


def _pd_role_commands(pool: dict[str, Any], role: str, count: int) -> list[tuple[int, int, int, dict[str, Any]]]:
    instances = pool.get("instances")
    if instances is None:
        if pool.get("nodes") != count:
            raise ValueError(f"PD Recipe must contain {count} node command(s) for {role}")
        entries = _pd_instance_commands(pool.get("node_commands"), role, expected=count)
        return [(rank, 0, rank, entry) for rank, entry in enumerate(entries)]

    if not isinstance(instances, list) or not instances or not all(isinstance(item, dict) for item in instances):
        raise ValueError(f"PD Recipe instances for {role} must be a non-empty list")

    if any("instance_index" in item for item in instances):
        ordered: dict[int, dict[str, Any]] = {}
        for item in instances:
            idx = item.get("instance_index")
            if type(idx) is not int or idx in ordered or not 0 <= idx < len(instances):
                raise ValueError(f"PD Recipe has invalid or duplicate instance_index {idx!r} for {role}")
            ordered[idx] = item
        ordered_instances = [ordered[idx] for idx in range(len(instances))]
    else:
        ordered_instances = instances

    resolved: list[tuple[int, int, int, dict[str, Any]]] = []
    instance_sizes: list[int] = []
    offset = 0
    for inst_idx, inst in enumerate(ordered_instances):
        inst_nodes = inst.get("nodes")
        if inst_nodes is not None and (type(inst_nodes) is not int or inst_nodes < 1):
            raise ValueError(f"PD Recipe has invalid nodes {inst_nodes!r} for {role} instance {inst_idx}")
        entries = _pd_instance_commands(inst.get("node_commands"), f"{role} instance {inst_idx}", expected=inst_nodes)
        instance_sizes.append(len(entries))
        for local_rank, entry in enumerate(entries):
            resolved.append((offset + local_rank, offset, local_rank, entry))
        offset += len(entries)

    if offset != count:
        raise ValueError(f"PD Recipe must contain {count} node command(s) for {role}")
    pool_nodes = pool.get("nodes")
    if pool_nodes is not None:
        valid_pool_nodes = {count}
        if len(set(instance_sizes)) == 1:
            valid_pool_nodes.add(instance_sizes[0])
        if type(pool_nodes) is not int or pool_nodes not in valid_pool_nodes:
            raise ValueError(f"PD Recipe nodes count {pool_nodes!r} does not match instances for {role}")
    return resolved


def render_pd_cluster(config: dict[str, Any], render: dict[str, Any]) -> dict[str, Any]:
    if "test_cases" in config:
        return render_single_node_pd(config, render)
    recipe = config["recipe"]
    if any(render.get(key) != recipe[key] for key in ("hardware", "variant", "preset")):
        raise ValueError("Recipe selection differs from the requested PD preset")
    if render.get("strategy") != "pd_cluster":
        raise ValueError("Recipe selection is missing the pd_cluster strategy")
    routing = config["routing"]
    num_nodes = config.get("num_nodes")
    groups = routing.get("groups") or {}
    prefill = list(groups.get("prefiller") or [])
    decode = list(groups.get("decoder") or [])
    if (
        config.get("dp_load_balancing") != "external"
        or routing.get("type") != "disaggregated_prefill"
        or not isinstance(num_nodes, int)
        or not prefill
        or not decode
        or len(prefill) + len(decode) != num_nodes
        or sorted(prefill + decode) != list(range(num_nodes))
    ):
        raise ValueError("PD Recipe Nightly requires external DP with non-empty prefiller and decoder node groups")

    role_groups = {"prefill": prefill, "decode": decode}
    extra_env = recipe.get("extra_env", {})
    if not isinstance(extra_env, dict) or any(
        not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) or not isinstance(value, str)
        for key, value in extra_env.items()
    ):
        raise ValueError("PD Recipe extra_env must map shell variable names to strings")

    placeholders = {"$IFACE_NAME": "$NIC_NAME", "${IFACE_NAME}": "$NIC_NAME"}
    for role, indices in role_groups.items():
        prefix = role.upper()
        for rank_idx, node_idx in enumerate(indices):
            target = f"${{NODE_{node_idx}_IP}}"
            placeholders[f"${prefix}_NODE_{rank_idx + 1}"] = target
            placeholders[f"${{{prefix}_NODE_{rank_idx + 1}}}"] = target

    existing_configs = list(config.get("config") or [])
    existing_templates = list(config.get("templates") or [])
    nodes: list[dict[str, Any]] = [{} for _ in range(num_nodes)]
    templates: list[dict[str, Any]] = [{} for _ in range(num_nodes)]
    for role, indices in role_groups.items():
        role_commands = _pd_role_commands(render[role], role, len(indices))
        role_prefix = role.upper()
        role_fallback_config = existing_configs[indices[0]] if indices[0] < len(existing_configs) else {}
        role_fallback_template = (
            existing_templates[indices[0]] if indices[0] < len(existing_templates) else {"envs": {}}
        )

        for pool_offset, instance_start, local_rank, command_entry in role_commands:
            index = indices[pool_offset]
            argv, env = serve_launch(command_entry)
            instance_first_index = indices[instance_start]
            instance_fallback_config = (
                existing_configs[instance_first_index]
                if instance_first_index < len(existing_configs)
                else role_fallback_config
            )
            instance_fallback_template = (
                existing_templates[instance_first_index]
                if instance_first_index < len(existing_templates)
                else role_fallback_template
            )
            base_node_cfg = existing_configs[index] if index < len(existing_configs) else instance_fallback_config
            default_rpc_port = int(
                base_node_cfg.get("dp_rpc_port")
                or instance_fallback_config.get("dp_rpc_port")
                or role_fallback_config.get("dp_rpc_port")
                or 12321
            )
            node_placeholders = {
                **placeholders,
                f"${role_prefix}_DP_RPC_PORT": str(default_rpc_port),
                f"${{{role_prefix}_DP_RPC_PORT}}": str(default_rpc_port),
            }

            instance_master_num = instance_start + 1
            self_node_num = pool_offset + 1
            instance_master_addresses = {
                f"${role_prefix}_NODE_{instance_master_num}",
                f"${{{role_prefix}_NODE_{instance_master_num}}}",
            }
            allowed_addresses = {
                *instance_master_addresses,
                f"${role_prefix}_NODE_{self_node_num}",
                f"${{{role_prefix}_NODE_{self_node_num}}}",
            }
            dp_size = int(pd_flag(argv, "--data-parallel-size", "1"))
            address = pd_flag(argv, "--data-parallel-address", "")
            has_dp_rank = any(arg == "--data-parallel-rank" or arg.startswith("--data-parallel-rank=") for arg in argv)
            local_size = pd_flag(argv, "--data-parallel-size-local", "")
            if not local_size and dp_size != 1 and not has_dp_rank:
                raise ValueError(f"PD Recipe is missing --data-parallel-size-local for {role} node {pool_offset}")
            dp_size_local = int(local_size or "1")
            if argv[2] != config["model"]:
                raise ValueError(f"PD Recipe launch does not match the SIT checkpoint for {role} node {pool_offset}")
            if dp_size_local > 1 and ("--data-parallel-multi-port-external-lb" not in argv or has_dp_rank):
                raise ValueError(
                    f"PD Recipe with dp_size_local > 1 requires multi-port external LB for {role} node {pool_offset}"
                )

            if address and address not in allowed_addresses:
                raise ValueError(f"PD Recipe --data-parallel-address {address!r} invalid for {role} node {pool_offset}")
            if not address and dp_size != 1:
                raise ValueError(f"PD Recipe is missing --data-parallel-address for {role} node {pool_offset}")
            dp_address = node_placeholders[address] if address else f"${{NODE_{index}_IP}}"

            rpc_port = pd_flag(argv, "--data-parallel-rpc-port", "")
            if not rpc_port and dp_size != 1:
                raise ValueError(f"PD Recipe is missing --data-parallel-rpc-port for {role} node {pool_offset}")
            dp_rpc_port = int(_replace_pd_placeholder(rpc_port, node_placeholders)) if rpc_port else default_rpc_port
            dp_rank_start = int(pd_flag(argv, "--data-parallel-start-rank", pd_flag(argv, "--data-parallel-rank", "0")))
            node_cfg: dict[str, Any] = {
                "node_index": index,
                "port_start": int(pd_flag(argv, "--port")),
                "dp_rpc_port": dp_rpc_port,
                "dp_size": dp_size,
                "dp_size_local": dp_size_local,
                "dp_rank_start": dp_rank_start,
                "tp_size": int(pd_flag(argv, "--tensor-parallel-size", "1")),
                "cp_size": int(pd_flag(argv, "--prefill-context-parallel-size", "1")),
                "pp_size": int(pd_flag(argv, "--pipeline-parallel-size", "1")),
                "dp_address": dp_address,
            }
            nnodes = int(pd_flag(argv, "--nnodes", "1"))
            if nnodes > 1:
                master_addr_flag = pd_flag(argv, "--master-addr")
                if master_addr_flag not in instance_master_addresses:
                    raise ValueError(
                        f"PD Recipe --master-addr {master_addr_flag!r} is not valid for {role} node {pool_offset}"
                    )
                argv_node_rank = int(pd_flag(argv, "--node-rank", str(local_rank)))
                if argv_node_rank != local_rank:
                    raise ValueError(
                        f"PD Recipe --node-rank {argv_node_rank} does not match local rank {local_rank} "
                        f"for {role} node {pool_offset}"
                    )
                node_cfg["nnodes"] = nnodes
                node_cfg["node_rank"] = argv_node_rank
                node_cfg["master_addr"] = node_placeholders[master_addr_flag]
                node_cfg["master_port"] = int(pd_flag(argv, "--master-port", "7060"))
                exec_backend = pd_flag(argv, "--distributed-executor-backend", "")
                if exec_backend:
                    node_cfg["distributed_executor_backend"] = exec_backend
            if "--headless" in argv:
                node_cfg["is_headless"] = True
            nodes[index] = node_cfg

            base_template = existing_templates[index] if index < len(existing_templates) else instance_fallback_template
            base_envs = base_template.get("envs") or instance_fallback_template.get("envs") or {}
            sit_env = {
                key: value
                for key, value in base_envs.items()
                if key.lower() in {"http_proxy", "https_proxy", "all_proxy", "no_proxy", "ld_library_path"}
            }
            role_env = {key: _replace_pd_placeholder(value, node_placeholders) for key, value in env.items()}
            role_env.update(extra_env)
            # A self-reference needs the target node's SIT value, not the CI runner's environment.
            comm_key = "ASCEND_LOCAL_COMM_RES"
            if role_env.get(comm_key) in ("$ASCEND_LOCAL_COMM_RES", "${ASCEND_LOCAL_COMM_RES}"):
                resource = base_envs.get(comm_key)
                if not resource or ENV_REFERENCE_PATTERN.fullmatch(resource):
                    raise ValueError(f"Cannot resolve {role} {comm_key} from the SIT template")
                role_env[comm_key] = resource
            cleaned_args = _strip_served_model_name(argv[3:])
            templates[index] = {
                "node_index": index,
                "envs": {
                    **sit_env,
                    **role_env,
                    "ASCEND_RT_VISIBLE_DEVICES": "${VISIBLE_DEVICES}",
                },
                "server_cmd_template": [_replace_pd_placeholder(arg, node_placeholders) for arg in cleaned_args],
            }

    return {
        **config,
        "test_name": f"{config['test_name']}-Recipe",
        "data_parallel_multi_port": True,
        "config": nodes,
        "templates": templates,
    }


DEPLOY_RENDERERS: dict[str, Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]] = {
    "single_node": render_single_node,
    "pd_cluster": render_pd_cluster,
}


def apply_render(config: dict[str, Any], render: dict[str, Any]) -> dict[str, Any]:
    recipe = config["recipe"]
    deploy_type = recipe.get("deploy_type", "single_node")
    renderer = DEPLOY_RENDERERS.get(deploy_type)
    if renderer is None:
        raise ValueError(f"Recipe deploy type {deploy_type!r} is not validated by Nightly yet")
    if render.get("deploy_type") != deploy_type:
        raise ValueError(f"Recipe renderer returned {render.get('deploy_type')!r}, expected {deploy_type!r}")
    return renderer(config, render)


def print_recipe_banner(url: str, render: dict[str, Any], case: dict[str, Any]) -> None:
    selection = render["selection"]
    border = "#" * 80
    print(border, flush=True)
    print("#  RECIPE NIGHTLY: running the published Recipe configuration", flush=True)
    print(border, flush=True)
    print(f"Recipe  : {url}", flush=True)
    print(f"Case    : {case['name']}", flush=True)
    print(f"Model   : {case['model']}", flush=True)
    print(
        f"Target  : {selection.get('hardware')} / {selection.get('variant')} / "
        f"{render.get('deploy_type')} (nodes={render.get('node_count')})",
        flush=True,
    )
    print(f"Serve   : vllm serve {case['model']} {' '.join(case['server_cmd'])}", flush=True)
    print(f"Env     : {json.dumps(case['envs'], sort_keys=True)}", flush=True)
    print(border, flush=True)


def print_pd_recipe_banner(config: dict[str, Any]) -> None:
    print("This testcase runs on Recipe. The commands are below.", flush=True)
    print("Pod IP placeholders are resolved at startup.", flush=True)
    for label, role in (("Prefill", "prefiller"), ("Decode", "decoder")):
        for index in config["routing"]["groups"][role]:
            template = config["templates"][index]
            print(f"{label} (node {index}):", flush=True)
            for key in config["recipe"].get("extra_env", {}):
                print(f"export {key}={shlex.quote(template['envs'][key])}", flush=True)
            argv = ["vllm", "serve", config["model"], *template["server_cmd_template"]]
            print(shlex.join(argv), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        url = recipe_url(config["recipe"])
        print(f"Rendering Nightly Recipe from {url}", flush=True)
        with urlopen(url, timeout=RENDER_TIMEOUT_SECONDS) as response:
            render = json.load(response)
        if config["recipe"].get("deploy_type") == "pd_cluster":
            render = select_recipe_point(config["recipe"], render)
        effective = apply_render(config, render)
        if render["deploy_type"] == "pd_cluster" and "routing" in effective:
            print(f"RECIPE NIGHTLY: {effective['test_name']} ({render['docker_image']})", flush=True)
            print_pd_recipe_banner(effective)
        elif render["deploy_type"] == "pd_cluster":
            case = effective["test_cases"][0]
            print(f"RECIPE NIGHTLY (single-node PD): {case['name']} ({render['docker_image']})", flush=True)
            for label, cmd in zip(("Prefill", "Decode"), case["pd_server_cmds"]):
                print(f"{label}: vllm serve {shlex.join(cmd)}", flush=True)
        else:
            print_recipe_banner(url, render, effective["test_cases"][0])
        args.output.write_text(yaml.safe_dump(effective, sort_keys=False), encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError) as error:
        print(f"Recipe preparation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
