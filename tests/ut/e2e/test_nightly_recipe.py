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
        self.render["prefill"]["node_commands"][0]["argv"].extend(
            ["--served-model-name", "chat", "chat-v2", "--enforce-eager"]
        )
        self.render["decode"]["node_commands"][0]["argv"].append("--served-model-name=dsv41")
        result = nightly_recipe.apply_render(self.config, self.render)
        for template in result["templates"]:
            for forbidden in ("--served-model-name", "chat", "chat-v2", "dsv41"):
                self.assertNotIn(forbidden, template["server_cmd_template"])
        self.assertIn("--enforce-eager", result["templates"][0]["server_cmd_template"])

    def _mpnd_config(
        self,
        num_p: int,
        num_d: int,
        *,
        npu_per_node: int = 8,
        rpc_ports: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        total = num_p + num_d
        configs = [{"node_index": i} for i in range(total)]
        if rpc_ports is not None:
            for i in range(total):
                configs[i]["dp_rpc_port"] = rpc_ports[0 if i < num_p else 1]
        return {
            **self.config,
            "num_nodes": total,
            "npu_per_node": npu_per_node,
            "routing": {
                "type": "disaggregated_prefill",
                "groups": {"prefiller": list(range(num_p)), "decoder": list(range(num_p, total))},
            },
            "config": configs,
            "templates": [{"node_index": i, "envs": {}} for i in range(total)],
        }

    @staticmethod
    def _pd_cmd(role: str, node_rank: int, extra_args: list[str]) -> dict[str, Any]:
        self_var = f"${role.upper()}_NODE_{node_rank + 1}"
        return {
            "node_rank": node_rank,
            "argv": ["vllm", "serve", "org/checkpoint", "--host", "0.0.0.0", *extra_args],
            "env": {"HCCL_IF_IP": self_var, "VLLM_HOST_IP": self_var, "HCCL_SOCKET_IFNAME": "$IFACE_NAME"},
        }

    def test_pd_recipe_supports_mpnd_dp_modes_and_rejects_bad_topology(self) -> None:
        def dp_args(addr: str, dp_size: int, start_rank: int) -> list[str]:
            return [
                "--served-model-name",
                "alias",
                "--port",
                "7100",
                "--tensor-parallel-size",
                "1",
                "--data-parallel-size",
                str(dp_size),
                "--data-parallel-size-local",
                "8",
                "--data-parallel-start-rank",
                str(start_rank),
                "--data-parallel-address",
                addr,
                "--data-parallel-rpc-port",
                "12321",
                "--data-parallel-multi-port-external-lb",
            ]

        for mode, shared, dp_size, starts in (
            ("shared_dp", True, 16, (0, 8)),
            ("independent", False, 8, (0, 0)),
        ):
            with self.subTest(mode=mode):
                cfg = self._mpnd_config(2, 2, npu_per_node=8)
                render = {
                    **self.render,
                    "prefill": {
                        "nodes": 2,
                        "node_commands": [
                            self._pd_cmd(
                                "prefill",
                                r,
                                dp_args("$PREFILL_NODE_1" if shared else f"$PREFILL_NODE_{r + 1}", dp_size, starts[r]),
                            )
                            for r in range(2)
                        ],
                    },
                    "decode": {
                        "nodes": 2,
                        "node_commands": [
                            self._pd_cmd(
                                "decode",
                                r,
                                dp_args("$DECODE_NODE_1" if shared else f"$DECODE_NODE_{r + 1}", dp_size, starts[r]),
                            )
                            for r in range(2)
                        ],
                    },
                }
                effective = nightly_recipe.apply_render(cfg, render)
                self.assertEqual([n["dp_rank_start"] for n in effective["config"]], [*starts, *starts])
                expected_addrs = (
                    ["${NODE_0_IP}", "${NODE_0_IP}", "${NODE_2_IP}", "${NODE_2_IP}"]
                    if mode == "shared_dp"
                    else ["${NODE_0_IP}", "${NODE_1_IP}", "${NODE_2_IP}", "${NODE_3_IP}"]
                )
                self.assertEqual([n["dp_address"] for n in effective["config"]], expected_addrs)
                for template in effective["templates"]:
                    self.assertNotIn("--served-model-name", template["server_cmd_template"])

                banner = StringIO()
                with redirect_stdout(banner):
                    nightly_recipe.print_pd_recipe_banner(effective)
                self.assertTrue(all(f"(node {i}):" in banner.getvalue() for i in range(4)))

                with TemporaryDirectory() as directory:
                    path = Path(directory) / "case_2p2d.yaml"
                    path.write_text(yaml.safe_dump(effective), encoding="utf-8")
                    loaded = ExternalDPConfigLoader.from_yaml(
                        str(path), cluster_ips=[f"192.0.2.{10 + i}" for i in range(4)]
                    )
                    proxy = runtime.build_proxy_server_cmd(loaded, RankResolver(loaded).resolve())
                    self.assertIn("192.0.2.11", proxy)
                    self.assertIn("192.0.2.13", proxy)

        # Asymmetric 2P1D succeeds; node count mismatch and duplicate node_rank fail.
        cfg_2p1d = self._mpnd_config(2, 1, npu_per_node=16)
        p0 = self.render["prefill"]["node_commands"][0]
        p1 = {
            "node_rank": 1,
            "argv": [a.replace("$PREFILL_NODE_1", "$PREFILL_NODE_2") for a in p0["argv"]],
            "env": dict(p0["env"]),
        }
        self.assertEqual(
            nightly_recipe.apply_render(cfg_2p1d, {**self.render, "prefill": {"nodes": 2, "node_commands": [p0, p1]}})[
                "config"
            ][2]["dp_address"],
            "${NODE_2_IP}",
        )
        with self.assertRaisesRegex(ValueError, "must contain 2 node command"):
            nightly_recipe.apply_render(cfg_2p1d, self.render)
        with self.assertRaisesRegex(ValueError, "duplicate node_rank"):
            nightly_recipe.apply_render(
                cfg_2p1d, {**self.render, "prefill": {"nodes": 2, "node_commands": [p0, dict(p0)]}}
            )

    def test_pd_recipe_supports_a2_multinode_pp_and_a3_rpc_port_placeholders(self) -> None:
        # A2 2P4D: multi-node PP Prefill (tp=4, pp=4, nnodes=2 -> 8 NPUs/node, rank 1 headless) + 4-node DP Decode.
        cfg_a2 = self._mpnd_config(2, 4, npu_per_node=8)
        p_cmds = [
            self._pd_cmd(
                "prefill",
                r,
                [
                    "--port",
                    "8000",
                    "--tensor-parallel-size",
                    "4",
                    "--pipeline-parallel-size",
                    "4",
                    "--nnodes",
                    "2",
                    "--node-rank",
                    str(r),
                    "--master-addr",
                    "$PREFILL_NODE_1",
                    "--master-port",
                    "29501",
                    "--distributed-executor-backend",
                    "mp",
                    "--data-parallel-size",
                    "1",
                    *(["--headless"] if r == 1 else []),
                ],
            )
            for r in range(2)
        ]
        d_cmds = [
            self._pd_cmd(
                "decode",
                r,
                [
                    "--port",
                    "8000",
                    "--tensor-parallel-size",
                    "4",
                    "--data-parallel-size",
                    "8",
                    "--data-parallel-size-local",
                    "2",
                    "--data-parallel-address",
                    "$DECODE_NODE_1",
                    "--data-parallel-start-rank",
                    str(r * 2),
                    "--data-parallel-rpc-port",
                    "12321",
                    "--data-parallel-multi-port-external-lb",
                ],
            )
            for r in range(4)
        ]
        eff_a2 = nightly_recipe.apply_render(
            cfg_a2,
            {
                **self.render,
                "prefill": {"nodes": 2, "node_commands": p_cmds},
                "decode": {"nodes": 4, "node_commands": d_cmds},
            },
        )
        self.assertEqual(
            (eff_a2["config"][0]["nnodes"], eff_a2["config"][0]["master_addr"], eff_a2["config"][1]["is_headless"]),
            (2, "${NODE_0_IP}", True),
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "a2_2p4d.yaml"
            path.write_text(yaml.safe_dump(eff_a2), encoding="utf-8")
            loaded = ExternalDPConfigLoader.from_yaml(str(path), cluster_ips=[f"192.0.2.{10 + i}" for i in range(6)])
            ranks = RankResolver(loaded).resolve()
            self.assertEqual(
                runtime.ServerCommandBuilder(loaded)._build_variables(ranks[0])["VISIBLE_DEVICES"], "0,1,2,3,4,5,6,7"
            )
            proxy = runtime.build_proxy_server_cmd(loaded, ranks)
            self.assertEqual(
                proxy[proxy.index("--prefiller-hosts") + 1 : proxy.index("--prefiller-ports")], ["192.0.2.10"]
            )
            self.assertEqual(len(proxy[proxy.index("--decoder-hosts") + 1 : proxy.index("--decoder-ports")]), 8)

        # A3 2P2D: dp_size_local=1 (--data-parallel-rank), RPC port placeholders, and multi-port guard.
        cfg_a3 = self._mpnd_config(2, 2, npu_per_node=16, rpc_ports=(29500, 29600))
        a3_p = [
            self._pd_cmd(
                "prefill",
                r,
                [
                    "--port",
                    "8001",
                    "--tensor-parallel-size",
                    "16",
                    "--data-parallel-size",
                    "2",
                    "--data-parallel-size-local",
                    "1",
                    "--data-parallel-address",
                    "$PREFILL_NODE_1",
                    "--data-parallel-rpc-port",
                    "$PREFILL_DP_RPC_PORT",
                    "--data-parallel-rank",
                    str(r),
                ],
            )
            for r in range(2)
        ]
        a3_d = [
            self._pd_cmd(
                "decode",
                r,
                [
                    "--port",
                    "8002",
                    "--tensor-parallel-size",
                    "4",
                    "--data-parallel-size",
                    "8",
                    "--data-parallel-size-local",
                    "4",
                    "--data-parallel-address",
                    "$DECODE_NODE_1",
                    "--data-parallel-rpc-port",
                    "$DECODE_DP_RPC_PORT",
                    "--data-parallel-start-rank",
                    str(r * 4),
                    "--data-parallel-multi-port-external-lb",
                ],
            )
            for r in range(2)
        ]
        eff_a3 = nightly_recipe.apply_render(
            cfg_a3,
            {
                **self.render,
                "prefill": {"nodes": 2, "node_commands": a3_p},
                "decode": {"nodes": 2, "node_commands": a3_d},
            },
        )
        self.assertEqual([n["dp_rpc_port"] for n in eff_a3["config"]], [29500, 29500, 29600, 29600])
        self.assertEqual([n["dp_rank_start"] for n in eff_a3["config"]], [0, 1, 0, 4])
        bad_d = [{**c, "argv": [a for a in c["argv"] if a != "--data-parallel-multi-port-external-lb"]} for c in a3_d]
        with self.assertRaisesRegex(ValueError, "multi-port external LB"):
            nightly_recipe.apply_render(
                cfg_a3,
                {
                    **self.render,
                    "prefill": {"nodes": 2, "node_commands": a3_p},
                    "decode": {"nodes": 2, "node_commands": bad_d},
                },
            )
        no_local_d = [
            {
                **c,
                "argv": [
                    a
                    for i, a in enumerate(c["argv"])
                    if a != "--data-parallel-size-local"
                    and (i == 0 or c["argv"][i - 1] != "--data-parallel-size-local")
                ],
            }
            for c in a3_d
        ]
        with self.assertRaisesRegex(ValueError, "missing --data-parallel-size-local"):
            nightly_recipe.apply_render(
                cfg_a3,
                {
                    **self.render,
                    "prefill": {"nodes": 2, "node_commands": a3_p},
                    "decode": {"nodes": 2, "node_commands": no_local_d},
                },
            )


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
