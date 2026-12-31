from __future__ import annotations

import importlib.util
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import yaml

from tests.e2e.common.glm53flash_comm_res import comm_resource_signature
from tests.e2e.common.multi_node.external_dp import runtime
from tests.e2e.common.multi_node.external_dp.external_dp_config import ExternalDPConfigLoader, RankResolver

HELPER = Path(__file__).resolve().parents[3] / ".github/workflows/scripts/nightly_recipe.py"
SPEC = importlib.util.spec_from_file_location("nightly_recipe", HELPER)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Could not load nightly_recipe module from {HELPER}")
nightly_recipe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(nightly_recipe)


class TestNightlyRecipe(unittest.TestCase):
    def setUp(self) -> None:
        self.launch: dict[str, Any] = {
            "argv": [
                "vllm",
                "serve",
                "org/checkpoint",
                "--served-model-name",
                "site-alias",
                "--port=8000",
                "--tensor-parallel-size",
                "2",
            ],
            "env": {"HCCL_BUFFSIZE": "512", "OMP_PROC_BIND": "false"},
        }
        self.config: dict[str, Any] = {
            "recipe": {
                "hf_id": "org/model",
                "hardware": "ascend_910b",
                "variant": "ascend_w8a8",
                "deploy_type": "single_node",
            },
            "test_cases": [
                {
                    "name": "pilot",
                    "model": "org/checkpoint",
                    "envs": {
                        "HCCL_BUFFSIZE": "1024",
                        "TASK_QUEUE_ENABLE": "1",
                        "SERVER_PORT": "DEFAULT_PORT",
                    },
                    "server_cmd": ["--old-arg"],
                    "benchmarks": {"perf": {"baseline": 90}},
                }
            ],
        }
        self.render: dict[str, Any] = {
            **self.launch,
            "deploy_type": "single_node",
            "node_count": 1,
            "selection": {"hardware": "ascend_910b", "variant": "ascend_w8a8", "adjusted": []},
        }

    def test_only_launch_fields_change(self) -> None:
        config = nightly_recipe.apply_render(self.config, self.render)
        case = config["test_cases"][0]
        self.assertEqual(case["server_cmd"], ["--tensor-parallel-size", "2", "--port", "$SERVER_PORT"])
        self.assertEqual(
            case["envs"],
            {"HCCL_BUFFSIZE": "512", "OMP_PROC_BIND": "false", "SERVER_PORT": "DEFAULT_PORT"},
        )
        self.assertEqual(case["benchmarks"], {"perf": {"baseline": 90}})
        self.assertEqual(self.config["test_cases"][0]["server_cmd"], ["--old-arg"])

    def test_renderer_fallback_is_rejected(self) -> None:
        self.render["selection"]["adjusted"] = [{"param": "hardware"}]
        with self.assertRaisesRegex(ValueError, "selection"):
            nightly_recipe.apply_render(self.config, self.render)

    def test_checkpoint_must_match_sit(self) -> None:
        self.config["test_cases"][0]["model"] = "org/other-checkpoint"
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            nightly_recipe.apply_render(self.config, self.render)

    def test_server_cmd_extra_is_rejected(self) -> None:
        self.config["test_cases"][0]["server_cmd_extra"] = ["--extra-arg"]
        with self.assertRaisesRegex(ValueError, "server_cmd_extra"):
            nightly_recipe.apply_render(self.config, self.render)

    def test_unsupported_deploy_type_is_rejected(self) -> None:
        self.config["recipe"]["deploy_type"] = "multi_node"
        with self.assertRaisesRegex(ValueError, "not validated"):
            nightly_recipe.apply_render(self.config, self.render)

    def test_env_references_are_expanded(self) -> None:
        with patch.dict(os.environ, {"LD_PRELOAD": "/opt/keep.so", "LD_LIBRARY_PATH": "/opt/lib"}):
            envs = nightly_recipe.recipe_envs(
                {
                    "LD_PRELOAD": "/usr/lib/libjemalloc.so.2:$LD_PRELOAD",
                    "LD_LIBRARY_PATH": "${LD_LIBRARY_PATH}:/opt/extra",
                }
            )
        self.assertEqual(envs["LD_PRELOAD"], "/usr/lib/libjemalloc.so.2:/opt/keep.so")
        self.assertEqual(envs["LD_LIBRARY_PATH"], "/opt/lib:/opt/extra")

    def test_undefined_env_references_expand_to_empty(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            envs = nightly_recipe.recipe_envs({"LD_PRELOAD": "/usr/lib/libjemalloc.so.2:$LD_PRELOAD"})
        self.assertEqual(envs["LD_PRELOAD"], "/usr/lib/libjemalloc.so.2:")

    def test_other_env_values_keep_dollar_signs(self) -> None:
        with patch.dict(os.environ, {"SOME_PATH": "/opt/x"}):
            envs = nightly_recipe.recipe_envs({"SOME_OTHER": "$SOME_PATH/lib"})
        self.assertEqual(envs["SOME_OTHER"], "$SOME_PATH/lib")


class TestNightlyPDRecipe(unittest.TestCase):
    def setUp(self) -> None:
        self.config: dict[str, Any] = {
            "test_name": "legacy",
            "model": "org/checkpoint",
            "num_nodes": 2,
            "npu_per_node": 16,
            "dp_load_balancing": "external",
            "routing": {"type": "disaggregated_prefill", "groups": {"prefiller": [0], "decoder": [1]}},
            "config": [{"node_index": 0}, {"node_index": 1}],
            "templates": [
                {"node_index": 0, "envs": {"HCCL_BUFFSIZE": "old", "NO_PROXY": "localhost"}},
                {"node_index": 1, "envs": {}},
            ],
            "benchmarks": {"warmup": {"baseline": 0}, "legacy-load": {"baseline": 500}},
            "test_content": ["spec_decode_acceptance", "chat_completion"],
            "acceptance_rate": {"baseline": 0.69, "tolerance": 0.05, "benchmark": "legacy-load"},
            "chat_prompts": ["Use the SIT prompt."],
            "api_keyword_args": {"max_tokens": 128},
            "recipe": {
                "hf_id": "org/model",
                "hardware": "ascend_910c",
                "variant": "ascend_w4a8",
                "deploy_type": "pd_cluster",
                "preset": "a3_pd",
                "smoke_benchmark": "warmup",
            },
        }
        self.render: dict[str, Any] = {
            "hardware": "ascend_910c",
            "variant": "ascend_w4a8",
            "deploy_type": "pd_cluster",
            "strategy": "pd_cluster",
            "preset": "a3_pd",
            "docker_image": "quay.io/ascend/vllm-ascend:v0.34.0rc1-a3",
        }
        for role, dp, cp, hcco in [("prefill", "4", "4", "1024"), ("decode", "16", "1", "4096")]:
            node = {
                "argv": [
                    "vllm",
                    "serve",
                    "org/checkpoint",
                    "--data-parallel-multi-port-external-lb",
                    "--data-parallel-address",
                    f"${role.upper()}_NODE_1",
                    "--port",
                    "7100",
                    "--data-parallel-rpc-port",
                    "12321",
                    "--data-parallel-size",
                    dp,
                    "--data-parallel-size-local",
                    dp,
                    "--data-parallel-start-rank",
                    "0",
                    "--tensor-parallel-size",
                    "1",
                    "--prefill-context-parallel-size",
                    cp,
                ],
                "env": {"HCCL_BUFFSIZE": hcco, "HCCL_SOCKET_IFNAME": "$IFACE_NAME"},
            }
            self.render[role] = {"nodes": 1, "node_commands": [{"node_rank": 0, **node}]}

    def test_recipe_commands_drive_topology_without_replacing_routing(self) -> None:
        result = nightly_recipe.apply_render(self.config, self.render)
        self.assertTrue(result["data_parallel_multi_port"])
        self.assertEqual(result["routing"], self.config["routing"])
        self.assertEqual(
            [(n["dp_size_local"], n["tp_size"], n["cp_size"]) for n in result["config"]], [(4, 1, 4), (16, 1, 1)]
        )
        self.assertEqual([t["envs"]["HCCL_BUFFSIZE"] for t in result["templates"]], ["1024", "4096"])
        self.assertEqual(result["templates"][0]["envs"]["NO_PROXY"], "localhost")
        self.assertEqual(result["templates"][1]["envs"]["ASCEND_RT_VISIBLE_DEVICES"], "${VISIBLE_DEVICES}")
        self.assertIn("${NODE_1_IP}", result["templates"][1]["server_cmd_template"])
        self.assertEqual(
            nightly_recipe.recipe_url(self.config["recipe"]), "https://recipes.vllm.ai/org/model/presets/a3_pd.json"
        )

    def test_pd_recipe_keeps_sit_tests_and_order(self) -> None:
        effective = nightly_recipe.apply_render(self.config, self.render)
        for key in ("benchmarks", "test_content", "acceptance_rate", "chat_prompts", "api_keyword_args"):
            with self.subTest(key=key):
                self.assertEqual(effective[key], self.config[key])
        self.assertEqual(list(effective["benchmarks"]), ["warmup", "legacy-load"])

    def test_pd_recipe_logs_extra_exports_and_role_commands(self) -> None:
        self.config["recipe"]["extra_env"] = {"TORCH_EXTENSIONS_DIR": "/tmp/a b", "HCCL_BUFFSIZE": "1600"}
        effective = nightly_recipe.apply_render(self.config, self.render)

        output = StringIO()
        with redirect_stdout(output):
            nightly_recipe.print_pd_recipe_banner(effective)
        log = output.getvalue()

        self.assertIn("This testcase runs on Recipe", log)
        prefill, decode = log.split("Decode (node 1):")
        self.assertIn("Prefill (node 0):", prefill)
        for index, section in enumerate((prefill, decode)):
            with self.subTest(index=index):
                self.assertIn("export TORCH_EXTENSIONS_DIR='/tmp/a b'", section)
                self.assertIn("export HCCL_BUFFSIZE=1600", section)
                self.assertIn("vllm serve org/checkpoint", section)
                self.assertIn(f"NODE_{index}_IP", section)
                self.assertEqual(effective["templates"][index]["envs"]["HCCL_BUFFSIZE"], "1600")

    def test_pd_recipe_rejects_invalid_extra_env(self) -> None:
        for extra_env in (["A=B"], {"INVALID-KEY": "value"}, {"CACHE_PATH": 1}):
            with self.subTest(extra_env=extra_env):
                self.config["recipe"]["extra_env"] = extra_env
                with self.assertRaisesRegex(ValueError, "extra_env"):
                    nightly_recipe.apply_render(self.config, self.render)

    def test_pd_resolves_comm_resources_per_role(self) -> None:
        key = "ASCEND_LOCAL_COMM_RES"
        self.config["templates"][0]["envs"][key] = '{"version":"1.3"}'
        self.render["prefill"]["node_commands"][0]["env"][key] = "$ASCEND_LOCAL_COMM_RES"
        self.render["decode"]["node_commands"][0]["env"][key] = "published"
        result = nightly_recipe.apply_render(self.config, self.render)
        self.assertEqual([t["envs"][key] for t in result["templates"]], ['{"version":"1.3"}', "published"])
        self.assertEqual(result["templates"][0]["envs"]["HCCL_SOCKET_IFNAME"], "$NIC_NAME")

    def test_pd_rejects_unresolved_comm_resources(self) -> None:
        self.render["decode"]["node_commands"][0]["env"]["ASCEND_LOCAL_COMM_RES"] = "${ASCEND_LOCAL_COMM_RES}"
        with self.assertRaisesRegex(ValueError, "decode.*ASCEND_LOCAL_COMM_RES"):
            nightly_recipe.apply_render(self.config, self.render)

    def test_single_node_pd_recipe_renders_pd_server_cmds_and_envs(self) -> None:
        single_node_pd_config: dict[str, Any] = {
            "recipe": {
                "hf_id": "Qwen/Qwen4-35B-A3B",
                "hardware": "ascend_950dt",
                "variant": "ascend_a5_w4a8c8_mxfp",
                "deploy_type": "pd_cluster",
                "preset": "ascend_950dt_pd",
            },
            "test_cases": [
                {
                    "name": "Qwen4-35B-A3B-W4A8C8-A5-PD",
                    "model": "Eco-Tech/Qwen4-35B-A3B-w4a8c8-mxfp",
                    "service_mode": "pd",
                    "envs": {"ASCEND_RT_VISIBLE_DEVICES": "2,3"},
                    "pd_server_cmds": [],
                    "benchmarks": {"acc-gpqa": {"case_type": "accuracy"}},
                }
            ],
        }
        render: dict[str, Any] = {
            "hardware": "ascend_950dt",
            "variant": "ascend_a5_w4a8c8_mxfp",
            "deploy_type": "pd_cluster",
            "strategy": "pd_cluster",
            "preset": "ascend_950dt_pd",
            "docker_image": "quay.io/ascend/vllm-ascend:nightly-main-a5",
        }
        for role, port, dev in [("prefill", "8111", "2"), ("decode", "8112", "3")]:
            render[role] = {
                "nodes": 1,
                "node_commands": [
                    {
                        "node_rank": 0,
                        "argv": [
                            "vllm",
                            "serve",
                            "Eco-Tech/Qwen4-35B-A3B-w4a8c8-mxfp",
                            "--host",
                            f"${role.upper()}_NODE_1",
                            "--port",
                            port,
                            "--tensor-parallel-size",
                            "1",
                            "--kv-transfer-config",
                            '{"kv_connector":"MooncakeConnectorV2","kv_connector_extra_config":{"ascend_local_comm_res_path":"/nonexistent/hixlep","prefill":{"dp_size":1}}}',
                        ],
                        "env": {
                            "ASCEND_RT_VISIBLE_DEVICES": dev,
                            "VLLM_HOST_IP": f"${role.upper()}_NODE_1",
                            "HCCL_IF_IP": f"${role.upper()}_NODE_1",
                            "GLOO_SOCKET_IFNAME": "$IFACE_NAME",
                        },
                    }
                ],
            }
        with patch.dict(os.environ, {"LOCAL_IP": "10.0.0.111"}, clear=False):
            os.environ.pop("NIC_NAME", None)
            os.environ.pop("IFACE_NAME", None)
            os.environ.pop("HCCL_SOCKET_IFNAME", None)
            os.environ.pop("ASCEND_LOCAL_COMM_RES", None)
            os.environ.pop("ASCEND_GLOBAL_RESOURCE_CONFIG", None)
            result = nightly_recipe.apply_render(single_node_pd_config, render)
            del single_node_pd_config["test_cases"][0]["envs"]["ASCEND_RT_VISIBLE_DEVICES"]
            derived = nightly_recipe.apply_render(single_node_pd_config, render)
            self.assertEqual(derived["test_cases"][0]["envs"]["ASCEND_RT_VISIBLE_DEVICES"], "2,3")
            del render["decode"]["node_commands"][0]["env"]["ASCEND_RT_VISIBLE_DEVICES"]
            incomplete = nightly_recipe.apply_render(single_node_pd_config, render)
            self.assertNotIn("ASCEND_RT_VISIBLE_DEVICES", incomplete["test_cases"][0]["envs"])
        case = result["test_cases"][0]
        self.assertEqual(case["envs"]["ASCEND_RT_VISIBLE_DEVICES"], "2,3")
        self.assertEqual(case["envs"]["PREFILL_PORT"], "DEFAULT_PORT")
        self.assertEqual(case["envs"]["DECODE_PORT"], "DEFAULT_PORT")
        self.assertEqual(case["envs"]["PROXY_PORT"], "DEFAULT_PORT")
        self.assertEqual(case["pd_server_cmds"][0][-2:], ["--port", "$PREFILL_PORT"])
        self.assertEqual(case["pd_server_cmds"][1][-2:], ["--port", "$DECODE_PORT"])
        self.assertNotIn("ascend_local_comm_res_path", " ".join(case["pd_server_cmds"][0]))
        self.assertEqual(case["pd_server_envs"][0]["ASCEND_LOCAL_COMM_RES"], '{"version":"1.3"}')
        self.assertNotIn("ASCEND_RT_VISIBLE_DEVICES", case["pd_server_envs"][0])
        self.assertNotIn("GLOO_SOCKET_IFNAME", case["pd_server_envs"][0])
        self.assertEqual(case["pd_server_envs"][0]["VLLM_HOST_IP"], "10.0.0.111")
        self.assertEqual(case["pd_server_envs"][1]["HCCL_IF_IP"], "10.0.0.111")
        self.assertEqual(case["benchmarks"], {"acc-gpqa": {"case_type": "accuracy"}})

    def test_each_pod_starts_one_process_but_proxy_keeps_all_endpoints(self) -> None:
        effective = nightly_recipe.apply_render(self.config, self.render)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "case.yaml"
            path.write_text(yaml.safe_dump(effective), encoding="utf-8")
            config = ExternalDPConfigLoader.from_yaml(str(path), cluster_ips=["192.0.2.10", "192.0.2.11"])
            ranks = RankResolver(config).resolve()

            proxy = runtime.build_proxy_server_cmd(config, ranks)
            p_ports = proxy.index("--prefiller-ports")
            d_hosts = proxy.index("--decoder-hosts")
            d_ports = proxy.index("--decoder-ports")
            self.assertEqual(proxy[p_ports + 1 : d_hosts], ["7100", "7101", "7102", "7103"])
            self.assertEqual(proxy[d_ports + 1 :], [str(port) for port in range(7100, 7116)])

            for index, count, buffer_size, address in [(0, 4, "1024", "192.0.2.10"), (1, 16, "4096", "192.0.2.11")]:
                with (
                    patch.object(runtime, "get_net_interface", return_value="eth0"),
                    patch.object(runtime, "start_logged_process") as start,
                    patch.object(runtime, "wait_ranks_ready") as ready,
                    self.assertLogs(runtime.logger, level="INFO") as logs,
                ):
                    manager = runtime.ExternalDPServerManager(
                        config=config, ranks=ranks, current_node_index=index, log_root=Path(directory)
                    )
                    manager.start_current_node()
                launch = [call.args for call in start.call_args_list]
                self.assertEqual(len(launch), 1)
                cmd, env, _ = launch[0]
                self.assertIn(address, cmd)
                self.assertEqual(env["HCCL_BUFFSIZE"], buffer_size)
                self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], ",".join(str(device) for device in range(16)))
                self.assertEqual(len(ready.call_args.args[0]), count)
                role = "prefiller" if index == 0 else "decoder"
                display_cmd = runtime.format_server_cmd(cmd, env)
                command_logs = [record.getMessage() for record in logs.records if "vllm serve" in record.getMessage()]
                self.assertEqual(
                    command_logs,
                    [f"External DP server command node={index} role={role} rank=0: {display_cmd}"],
                )

    def test_comm_resource_signature_supports_two_device_single_node_pd(self) -> None:
        assigned_two, _ = comm_resource_signature({"ASCEND_RT_VISIBLE_DEVICES": "2,3"}, device_count=2)
        self.assertEqual(assigned_two, ("2", "3"))
        assigned_four, _ = comm_resource_signature({"ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"})
        self.assertEqual(assigned_four, ("0", "1", "2", "3"))

    def test_pd_recipe_strips_served_model_name(self) -> None:
        prefill = self.render["prefill"]["node_commands"][0]["argv"]
        prefill.extend(["--served-model-name", "chat", "chat-v2", "--enforce-eager"])
        self.render["decode"]["node_commands"][0]["argv"].append("--served-model-name=dsv41")
        result = nightly_recipe.apply_render(self.config, self.render)
        for template in result["templates"]:
            args = template["server_cmd_template"]
            self.assertFalse(any(arg.startswith("--served-model-name") for arg in args), args)
            for alias in ("chat", "chat-v2", "dsv41"):
                self.assertNotIn(alias, args)
        self.assertIn("--enforce-eager", result["templates"][0]["server_cmd_template"])

    def _mpnd_config(self, num_p: int, num_d: int, npu_per_node: int = 8) -> dict[str, Any]:
        total = num_p + num_d
        groups = {"prefiller": list(range(num_p)), "decoder": list(range(num_p, total))}
        return {
            **self.config,
            "num_nodes": total,
            "npu_per_node": npu_per_node,
            "routing": {**self.config["routing"], "groups": groups},
            "config": [{"node_index": i} for i in range(total)],
            "templates": [{"node_index": i, "envs": {}} for i in range(total)],
        }

    def _node_cmd(self, role: str, local_rank: int, flags: str, pool_offset: int | None = None) -> dict[str, Any]:
        node_num = (local_rank if pool_offset is None else pool_offset) + 1
        ip = f"${role.upper()}_NODE_{node_num}"
        return {
            "node_rank": local_rank,
            "argv": ["vllm", "serve", self.config["model"], "--host", "0.0.0.0", *flags.split()],
            "env": {"HCCL_IF_IP": ip, "VLLM_HOST_IP": ip, "HCCL_SOCKET_IFNAME": "$IFACE_NAME"},
        }

    def _set_pd_pool(self, role: str, commands: list[str]) -> None:
        nodes = [self._node_cmd(role, rank, flags) for rank, flags in enumerate(commands)]
        self.render[role] = {"nodes": len(nodes), "node_commands": nodes}

    def _load_effective(self, effective: dict[str, Any]) -> tuple[Any, list[Any]]:
        ips = [f"192.0.2.{10 + i}" for i in range(effective["num_nodes"])]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "case.yaml"
            path.write_text(yaml.safe_dump(effective), encoding="utf-8")
            loaded = ExternalDPConfigLoader.from_yaml(str(path), cluster_ips=ips)
        return loaded, RankResolver(loaded).resolve()

    def _assert_devices_and_build_proxy(self, effective: dict[str, Any]) -> list[str]:
        loaded, ranks = self._load_effective(effective)
        variables = runtime.ServerCommandBuilder(loaded)._build_variables(ranks[0])
        self.assertEqual(variables["VISIBLE_DEVICES"], ",".join(map(str, range(effective["npu_per_node"]))))
        return runtime.build_proxy_server_cmd(loaded, ranks)

    def test_pd_recipe_shared_and_independent_dp(self) -> None:
        cfg = self._mpnd_config(2, 2)
        cfg["recipe"]["hardware"] = self.render["hardware"] = "ascend_950dt"
        cfg["recipe"]["preset"] = self.render["preset"] = "a5_pd"
        for mode, size, starts, hosts in (
            ("shared", 16, [0, 8], [0, 0, 2, 2]),
            ("independent", 8, [0, 0], [0, 1, 2, 3]),
        ):
            with self.subTest(mode=mode):
                for role in ("prefill", "decode"):
                    commands = [
                        f"--served-model-name alias --port 7100 --tensor-parallel-size 1 --data-parallel-size {size} "
                        f"--data-parallel-size-local 8 --data-parallel-start-rank {start} "
                        f"--data-parallel-address ${role.upper()}_NODE_{1 if mode == 'shared' else rank + 1} "
                        "--data-parallel-rpc-port 12321 --data-parallel-multi-port-external-lb"
                        for rank, start in enumerate(starts)
                    ]
                    self._set_pd_pool(role, commands)
                effective = nightly_recipe.apply_render(cfg, self.render)
                nodes = effective["config"]
                self.assertEqual([n["dp_rank_start"] for n in nodes], starts * 2)
                self.assertEqual([n["dp_address"] for n in nodes], [f"${{NODE_{i}_IP}}" for i in hosts])
                banner = StringIO()
                with redirect_stdout(banner):
                    nightly_recipe.print_pd_recipe_banner(effective)
                for i, template in enumerate(effective["templates"]):
                    self.assertNotIn("--served-model-name", template["server_cmd_template"])
                    self.assertEqual(template["envs"]["VLLM_HOST_IP"], f"${{NODE_{i}_IP}}")
                    self.assertIn(f"(node {i}):", banner.getvalue())
                proxy = self._assert_devices_and_build_proxy(effective)
                self.assertIn("192.0.2.11", proxy)
                self.assertIn("192.0.2.13", proxy)

    def test_pd_recipe_asymmetric_groups_and_invalid_ranks(self) -> None:
        cfg = self._mpnd_config(2, 1, npu_per_node=16)
        with self.assertRaisesRegex(ValueError, "must contain 2 node command"):
            nightly_recipe.apply_render(cfg, self.render)
        first = self.render["prefill"]["node_commands"][0]
        argv = [arg.replace("$PREFILL_NODE_1", "$PREFILL_NODE_2") for arg in first["argv"]]
        second = {**first, "node_rank": 1, "argv": argv}
        self.render["prefill"] = {"nodes": 2, "node_commands": [first, second]}
        result = nightly_recipe.apply_render(cfg, self.render)
        self.assertEqual(result["config"][2]["dp_address"], "${NODE_2_IP}")
        self.render["prefill"]["node_commands"].reverse()
        self.assertEqual(nightly_recipe.apply_render(cfg, self.render), result)
        with self.assertRaisesRegex(ValueError, "node groups"):
            nightly_recipe.apply_render({**cfg, "num_nodes": 4}, self.render)
        for rank, error in ((0, "duplicate node_rank"), (2, "invalid"), (True, "integer node_rank")):
            with self.subTest(rank=rank), self.assertRaisesRegex(ValueError, error):
                second["node_rank"] = rank
                nightly_recipe.apply_render(cfg, self.render)

    def test_pd_recipe_a2_multinode_pp(self) -> None:
        cfg = self._mpnd_config(2, 4)
        cfg["recipe"]["hardware"] = self.render["hardware"] = "ascend_910b"
        cfg["recipe"]["preset"] = self.render["preset"] = "a2_pd"
        prefill = [
            f"--port 8000 --tensor-parallel-size 4 --pipeline-parallel-size 4 --nnodes 2 --node-rank {rank} "
            "--master-addr $PREFILL_NODE_1 --master-port 29501 --distributed-executor-backend mp "
            "--data-parallel-size 1" + (" --headless" if rank else "")
            for rank in range(2)
        ]
        decode = [
            "--port 8000 --tensor-parallel-size 4 --data-parallel-size 8 --data-parallel-size-local 2 "
            f"--data-parallel-address $DECODE_NODE_1 --data-parallel-start-rank {rank * 2} "
            "--data-parallel-rpc-port 12321 --data-parallel-multi-port-external-lb"
            for rank in range(4)
        ]
        self._set_pd_pool("prefill", prefill)
        self._set_pd_pool("decode", decode)
        effective = nightly_recipe.apply_render(cfg, self.render)
        leader, worker = effective["config"][:2]
        self.assertEqual(leader["nnodes"], 2)
        self.assertEqual(leader["master_addr"], "${NODE_0_IP}")
        self.assertTrue(worker["is_headless"])
        proxy = self._assert_devices_and_build_proxy(effective)
        self.assertEqual(proxy[proxy.index("--prefiller-hosts") + 1 : proxy.index("--prefiller-ports")], ["192.0.2.10"])
        self.assertEqual(len(proxy[proxy.index("--decoder-hosts") + 1 : proxy.index("--decoder-ports")]), 8)

    def test_pd_recipe_a3_rpc_placeholders_and_multi_port_validation(self) -> None:
        cfg = self._mpnd_config(2, 2, npu_per_node=16)
        ports = [29500, 29500, 29600, 29600]
        for node, port in zip(cfg["config"], ports):
            node["dp_rpc_port"] = port
        prefill = [
            "--port 8001 --tensor-parallel-size 16 --data-parallel-size 2 --data-parallel-size-local 1 "
            "--data-parallel-address $PREFILL_NODE_1 --data-parallel-rpc-port $PREFILL_DP_RPC_PORT "
            f"--data-parallel-rank {r}"
            for r in range(2)
        ]
        decode = [
            "--port 8002 --tensor-parallel-size 4 --data-parallel-size 8 --data-parallel-size-local 4 "
            "--data-parallel-address $DECODE_NODE_1 --data-parallel-rpc-port $DECODE_DP_RPC_PORT "
            f"--data-parallel-start-rank {r * 4} --data-parallel-multi-port-external-lb"
            for r in range(2)
        ]
        self._set_pd_pool("prefill", prefill)
        self._set_pd_pool("decode", decode)
        nodes = nightly_recipe.apply_render(cfg, self.render)["config"]
        self.assertEqual([n["dp_rpc_port"] for n in nodes], ports)
        self.assertEqual([n["dp_rank_start"] for n in nodes], [0, 1, 0, 4])
        args = self.render["decode"]["node_commands"][1]["argv"]
        args[args.index("$DECODE_DP_RPC_PORT")] = "${DECODE_DP_RPC_PORT}"
        args[args.index("$DECODE_NODE_1")] = "${DECODE_NODE_1}"
        self.assertEqual(nightly_recipe.apply_render(cfg, self.render)["config"], nodes)
        for omitted, error in (
            ("--data-parallel-multi-port-external-lb", "multi-port external LB"),
            ("--data-parallel-size-local 4", "missing --data-parallel-size-local"),
        ):
            with self.subTest(omitted=omitted), self.assertRaisesRegex(ValueError, error):
                self._set_pd_pool("decode", [cmd.replace(omitted, "") for cmd in decode])
                nightly_recipe.apply_render(cfg, self.render)

    def test_pd_recipe_multi_instance_prefill_pp2_and_dp32_decode(self) -> None:
        import json

        cfg = self._mpnd_config(4, 4, npu_per_node=8)
        cfg["recipe"]["hardware"] = self.render["hardware"] = "ascend_950dt"
        cfg["recipe"]["preset"] = self.render["preset"] = "ascend_950dt_pd"
        # Instance-scoped RPC port and template inheritance (inst 0 -> node 0, inst 1 -> node 2).
        cfg["config"][0]["dp_rpc_port"] = 29100
        cfg["config"][2]["dp_rpc_port"] = 29200
        cfg["templates"][0]["envs"] = {"NO_PROXY": "p-inst0"}
        cfg["templates"][2]["envs"] = {"NO_PROXY": "p-inst1"}

        def pp_instance(inst_idx: int, start_offset: int, kv_port: str, engine_id: str) -> dict[str, Any]:
            master = f"$PREFILL_NODE_{start_offset + 1}"
            kv = json.dumps({"kv_port": kv_port, "engine_id": engine_id}, separators=(",", ":"))
            return {
                "instance_index": inst_idx,
                "engine_id": int(engine_id),
                "node_commands": [
                    self._node_cmd(
                        "prefill",
                        local_rank,
                        f"--port 8000 --tensor-parallel-size 1 --pipeline-parallel-size 2 "
                        f"--prefill-context-parallel-size 8 --nnodes 2 --node-rank {local_rank} "
                        f"--master-addr {master} --distributed-executor-backend mp "
                        f"--kv-transfer-config {kv}" + (" --headless" if local_rank else ""),
                        pool_offset=start_offset + local_rank,
                    )
                    for local_rank in range(2)
                ],
            }

        inst0 = pp_instance(0, 0, "30000", "0")
        inst1 = pp_instance(1, 2, "30200", "2")
        decode_cmds = [
            self._node_cmd(
                "decode",
                rank,
                f"--port 8000 --tensor-parallel-size 1 --data-parallel-size 32 --data-parallel-size-local 8 "
                f"--data-parallel-address $DECODE_NODE_1 --data-parallel-start-rank {rank * 8} "
                "--data-parallel-rpc-port 12321 --data-parallel-multi-port-external-lb "
                '--kv-transfer-config {"kv_port":"30100","engine_id":"1"}',
            )
            for rank in range(4)
        ]
        self.render["prefill"] = {"nodes": 2, "node_commands": inst0["node_commands"], "instances": [inst0, inst1]}
        self.render["decode"] = {
            "nodes": 4,
            "node_commands": decode_cmds,
            "instances": [{"instance_index": 0, "engine_id": 1, "node_commands": decode_cmds}],
        }

        effective = nightly_recipe.apply_render(cfg, self.render)
        p_nodes = effective["config"][:4]
        self.assertEqual([n["master_addr"] for n in p_nodes], ["${NODE_0_IP}"] * 2 + ["${NODE_2_IP}"] * 2)
        self.assertEqual([n["node_rank"] for n in p_nodes], [0, 1, 0, 1])
        self.assertEqual([n.get("is_headless", False) for n in p_nodes], [False, True, False, True])
        self.assertEqual([n["dp_rpc_port"] for n in p_nodes], [29100, 29100, 29200, 29200])
        self.assertEqual([t["envs"]["NO_PROXY"] for t in effective["templates"][:4]], ["p-inst0"] * 2 + ["p-inst1"] * 2)
        self.assertIn('"kv_port":"30000"', " ".join(effective["templates"][0]["server_cmd_template"]))
        self.assertIn('"kv_port":"30200"', " ".join(effective["templates"][2]["server_cmd_template"]))
        self.assertIn('"engine_id":"2"', " ".join(effective["templates"][3]["server_cmd_template"]))

        proxy = self._assert_devices_and_build_proxy(effective)
        p_hosts = proxy[proxy.index("--prefiller-hosts") + 1 : proxy.index("--prefiller-ports")]
        d_hosts = proxy[proxy.index("--decoder-hosts") + 1 : proxy.index("--decoder-ports")]
        self.assertEqual(p_hosts, ["192.0.2.10", "192.0.2.12"])
        self.assertEqual(len(d_hosts), 32)

        # Out-of-order commands and instances render identically.
        inst0_rev = {**inst0, "node_commands": list(reversed(inst0["node_commands"]))}
        inst1_rev = {**inst1, "node_commands": list(reversed(inst1["node_commands"]))}
        self.render["prefill"] = {"nodes": 2, "instances": [inst1_rev, inst0_rev]}
        self.assertEqual(nightly_recipe.apply_render(cfg, self.render), effective)

        # Cross-instance wrong --master-addr on instance 1 is rejected.
        bad_inst1 = {
            **inst1,
            "node_commands": [
                {**cmd, "argv": [arg.replace("$PREFILL_NODE_3", "$PREFILL_NODE_1") for arg in cmd["argv"]]}
                for cmd in inst1["node_commands"]
            ],
        }
        self.render["prefill"] = {"nodes": 2, "instances": [inst0, bad_inst1]}
        with self.assertRaisesRegex(ValueError, "--master-addr"):
            nightly_recipe.apply_render(cfg, self.render)

    def test_devices_per_rank_multinode_pp_and_dp_topologies(self) -> None:
        from tests.e2e.common.multi_node.external_dp.external_dp_config import NodeInfo

        def make_node(**kwargs: Any) -> NodeInfo:
            defaults = dict(
                ip="192.0.2.10",
                port_start=8000,
                dp_rpc_port=12321,
                dp_size=1,
                dp_size_local=1,
                dp_rank_start=0,
                tp_size=1,
                dp_address="192.0.2.10",
            )
            return NodeInfo(**{**defaults, **kwargs})

        cases = [
            ("tp6_pp4_3n", dict(tp_size=6, pp_size=4, nnodes=3), 8, 8),
            ("tp4_pp4_2n", dict(tp_size=4, pp_size=4, nnodes=2), 8, 8),
            ("tp1_pcp8_pp4_4n", dict(tp_size=1, cp_size=8, pp_size=4, nnodes=4), 8, 8),
            ("sit_sp2_tp4", dict(tp_size=4, sp_size=2, pp_size=1, nnodes=1), 8, 8),
            ("single_node_multi_dp", dict(tp_size=2, dp_size=4, dp_size_local=4, nnodes=1), 2, 8),
            ("cross_node_dp_local8", dict(tp_size=1, dp_size=32, dp_size_local=8, nnodes=1), 1, 8),
            ("cross_node_dp_with_pp", dict(tp_size=4, pp_size=4, dp_size=2, dp_size_local=1, nnodes=2), 8, 8),
        ]
        for label, params, expected_rank, expected_node in cases:
            with self.subTest(case=label):
                node = make_node(**params)
                self.assertEqual(node.devices_per_rank, expected_rank)
                self.assertEqual(node.devices_per_node, expected_node)

        with self.assertRaisesRegex(ValueError, "divisible by nnodes=4"):
            _ = make_node(tp_size=6, pp_size=3, nnodes=4).devices_per_rank
        with self.assertRaisesRegex(ValueError, "does not support dp_size_local > 1"):
            _ = make_node(tp_size=4, pp_size=4, dp_size=4, dp_size_local=2, nnodes=2).devices_per_rank

    def test_headless_decode_filtered_in_proxies_and_runner_while_worker_starts(self) -> None:
        cfg = self._mpnd_config(1, 2, npu_per_node=8)
        self._set_pd_pool("prefill", ["--port 8000 --tensor-parallel-size 8 --data-parallel-size 1"])
        self._set_pd_pool(
            "decode",
            [
                f"--port 8000 --tensor-parallel-size 4 --pipeline-parallel-size 4 --nnodes 2 --node-rank {r} "
                "--master-addr $DECODE_NODE_1 --master-port 29502 --distributed-executor-backend mp "
                "--data-parallel-size 1" + (" --headless" if r else "")
                for r in range(2)
            ],
        )
        effective = nightly_recipe.apply_render(cfg, self.render)
        loaded, ranks = self._load_effective(effective)

        # Toy Proxy routes only to D0 (192.0.2.11), excluding headless D1 (192.0.2.12).
        toy_cmd = runtime.build_proxy_server_cmd(loaded, ranks)
        self.assertEqual(
            toy_cmd[toy_cmd.index("--decoder-hosts") + 1 : toy_cmd.index("--decoder-ports")], ["192.0.2.11"]
        )
        self.assertEqual(toy_cmd[toy_cmd.index("--decoder-ports") + 1 :], ["8000"])

        # Motor Proxy routes only to D0.
        motor_effective = {**effective, "routing": {**effective["routing"], "backend": "motor"}}
        motor_loaded, motor_ranks = self._load_effective(motor_effective)
        motor_cmd = runtime.build_proxy_server_cmd(motor_loaded, motor_ranks)
        self.assertEqual(motor_cmd[motor_cmd.index("--decode") + 1], "192.0.2.11:8000")

        # Runner metrics servers exclude headless D1.
        from tests.e2e.common.multi_node.external_dp import runner

        _, tokenize_server, metrics_servers = runner._build_external_dp_servers(loaded, ranks)
        self.assertEqual((tokenize_server.host, tokenize_server.port), ("192.0.2.10", 8000))
        self.assertEqual([(s.host, s.port) for s in metrics_servers], [("192.0.2.11", 8000)])

        # Headless decode worker (node 2) still launches its vllm serve worker process.
        with (
            TemporaryDirectory() as directory,
            patch.object(runtime, "get_net_interface", return_value="eth0"),
            patch.object(runtime, "start_logged_process") as start,
            patch.object(runtime, "wait_ranks_ready"),
        ):
            manager = runtime.ExternalDPServerManager(
                config=loaded, ranks=ranks, current_node_index=2, log_root=Path(directory)
            )
            manager.start_current_node()
        self.assertEqual(start.call_count, 1)
        self.assertIn("--headless", start.call_args.args[0])

        # All-headless decode is rejected by both proxies and runner.
        all_headless_decode = [
            rank if rank.role != "decoder" else type(rank)(**{**rank.__dict__, "is_headless": True}) for rank in ranks
        ]
        for target_cfg in (loaded, motor_loaded):
            with self.assertRaisesRegex(ValueError, "non-headless"):
                runtime.build_proxy_server_cmd(target_cfg, all_headless_decode)
        with self.assertRaisesRegex(ValueError, "non-headless"):
            runner._build_external_dp_servers(loaded, all_headless_decode)

    def test_profiling_targets_unique_across_independent_2p2d_and_exclude_headless(self) -> None:
        import json
        from unittest.mock import Mock

        from tools.profiling import capture

        # Independent 2P2D: both single-port (32 processes) and multi-port dp_supervisor (4 processes x 8 ports).
        cfg = self._mpnd_config(2, 2, npu_per_node=8)
        for role in ("prefill", "decode"):
            self._set_pd_pool(
                role,
                [
                    f"--port 7100 --tensor-parallel-size 1 --data-parallel-size 8 --data-parallel-size-local 8 "
                    f"--data-parallel-start-rank 0 --data-parallel-address ${role.upper()}_NODE_{r + 1} "
                    "--data-parallel-rpc-port 12321 --data-parallel-multi-port-external-lb"
                    for r in range(2)
                ],
            )
        effective = nightly_recipe.apply_render(cfg, self.render)
        with TemporaryDirectory() as directory:
            profile_dir = Path(directory) / "profile_artifact"
            with patch.dict(
                os.environ,
                {"ASCEND_PROFILE_ENABLED": "true", "ASCEND_PROFILE_ROOT": str(profile_dir)},
                clear=False,
            ):
                # Multi-port (dp_supervisor): 4 unique node targets, 32 HTTP endpoints, exact dir parity with launch.
                loaded_mp, ranks_mp = self._load_effective(effective)
                targets_mp = runtime.profile_instances_for_ranks(loaded_mp, ranks_mp)
                self.assertEqual(len(targets_mp), 4)
                self.assertEqual(len({t.name for t in targets_mp}), 4)
                self.assertEqual(len({t.raw_trace_dir for t in targets_mp}), 4)
                all_endpoints = [ep for t in targets_mp for ep in t.control_endpoints]
                self.assertEqual(len(all_endpoints), 32)
                self.assertEqual(len(set(all_endpoints)), 32)

                builder_mp = runtime.ServerCommandBuilder(loaded_mp)
                launch_dirs = []
                for node_idx in range(4):
                    leader = next(r for r in ranks_mp if r.node_index == node_idx and r.local_rank == 0)
                    cmd = builder_mp.build(leader, loaded_mp.launch_templates[node_idx]).cmd
                    prof_cfg = json.loads(cmd[cmd.index("--profiler-config") + 1])
                    launch_dirs.append(prof_cfg["torch_profiler_dir"])
                self.assertEqual([t.raw_trace_dir for t in targets_mp], launch_dirs)

                # End-to-end capture + raw archiving produces 4 non-empty archives with no empty/duplicate dirs.
                capture.initialize_profile_run(profile_dir, capture.ProfileSpec(enabled=True, output="raw"))
                capture.prepare_capture(profile_dir, "perf", "case__perf", targets_mp)
                for trace_dir in launch_dirs:
                    Path(trace_dir).mkdir(parents=True, exist_ok=True)
                    (Path(trace_dir) / "rank_trace.bin").write_bytes(b"trace")
                client = Mock()
                controller = capture.ProfileController(
                    capture.ProfileSpec(enabled=True, start_after=0, duration=1),
                    targets_mp,
                    profile_dir / "first_request",
                    client,
                )
                self.assertEqual(
                    controller._call_profile_endpoints(client.start_profile, targets_mp),
                    {t.name: None for t in targets_mp},
                )
                self.assertEqual(client.start_profile.call_count, 32)
                capture.collect_raw_artifacts(
                    profile_dir,
                    "case__perf",
                    targets_mp,
                    {"status": "success", "reason": "duration_reached", "targets": {t.name: {} for t in targets_mp}},
                )
                manifest = json.loads((profile_dir / "profile_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["status"], "success")
                self.assertEqual(len(manifest["benchmarks"][0]["targets"]), 4)

                # Single-port (non-multi-port): 32 independent HTTP targets, all names and raw dirs unique.
                loaded_sp, ranks_sp = self._load_effective({**effective, "data_parallel_multi_port": False})
                targets_sp = runtime.profile_instances_for_ranks(loaded_sp, ranks_sp)
                self.assertEqual(len(targets_sp), 32)
                self.assertEqual(len({t.name for t in targets_sp}), 32)
                self.assertEqual(len({t.raw_trace_dir for t in targets_sp}), 32)

                # A2 multi-node PP: headless prefill worker (node 1) excluded from profiling manifest.
                cfg_a2 = self._mpnd_config(2, 1, npu_per_node=8)
                self._set_pd_pool(
                    "prefill",
                    [
                        f"--port 8000 --tensor-parallel-size 4 --pipeline-parallel-size 4 --nnodes 2 --node-rank {r} "
                        "--master-addr $PREFILL_NODE_1 --master-port 29501 --distributed-executor-backend mp "
                        "--data-parallel-size 1" + (" --headless" if r else "")
                        for r in range(2)
                    ],
                )
                self._set_pd_pool("decode", ["--port 8000 --tensor-parallel-size 8 --data-parallel-size 1"])
                loaded_a2, ranks_a2 = self._load_effective(nightly_recipe.apply_render(cfg_a2, self.render))
                targets_a2 = runtime.profile_instances_for_ranks(loaded_a2, ranks_a2)
                self.assertEqual([t.node_index for t in targets_a2], [0, 2])
                self.assertNotIn("192.0.2.11", " ".join(ep for t in targets_a2 for ep in t.control_endpoints))


class TestRecipePointSelection(unittest.TestCase):
    def test_selects_default_point(self) -> None:
        points = {"pcp4": {"preset": "pcp4"}, "dp16": {"preset": "dp16"}}
        render = {"points": points, "default_point": "pcp4"}
        self.assertEqual(nightly_recipe.select_recipe_point({}, render), points["pcp4"])

    def test_selects_explicit_point(self) -> None:
        points = {"pcp4": {"preset": "pcp4"}, "dp16": {"preset": "dp16"}}
        render = {"points": points, "default_point": "pcp4"}
        self.assertEqual(nightly_recipe.select_recipe_point({"point": "dp16"}, render), points["dp16"])

    def test_selects_single_default_point(self) -> None:
        points = {"default": {"preset": "default"}}
        self.assertEqual(nightly_recipe.select_recipe_point({}, {"points": points}), points["default"])

    def test_rejects_unknown_point(self) -> None:
        render = {"points": {"pcp4": {}, "dp16": {}}, "default_point": "pcp4"}
        with self.assertRaisesRegex(ValueError, "not available; choices: dp16, pcp4"):
            nightly_recipe.select_recipe_point({"point": "missing"}, render)

    def test_keeps_render_without_points(self) -> None:
        render = {"preset": "legacy"}
        self.assertIs(nightly_recipe.select_recipe_point({}, render), render)
