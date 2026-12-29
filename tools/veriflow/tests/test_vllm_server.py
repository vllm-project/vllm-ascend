"""Unit tests for :mod:`veriflow.vllm_server` — command building.

Covers the flag helpers (key normalization, True→bare-flag emission,
flag layering), the ``--speculative-config`` JSON construction (draft-model
resolution per method, SGLang-only args stripped), the single-node
``VLLMServerManager`` (base URL / port / health host), the multi-node
master+worker command split, and the PD-disaggregation instance math
(ranks, ports, ASCEND_RT_VISIBLE_DEVICES slices, auto routing lists,
proxy command).
"""
from __future__ import annotations

import json

import pytest

from veriflow.config import (ModelConfig, NodeConfig,
                             NodeRole, PDDeploy, PDGroup, PDPlacement,
                             PDProxy, SpecMethod)
from veriflow.vllm_server import (PDDeploymentManager, VLLMServerManager,
                                  MultiNodeVLLMServerManager,
                                  _build_spec_config,
                                  _merge_flags, _normalize_keys,
                                  build_serve_command)

MODEL = ModelConfig(name="m", path="/models/m")
REMOTE_MODEL = ModelConfig(name="m", path="/models/m",
                           tensor_parallel_size=2, max_model_len=8192,
                           dtype="bfloat16")


# --------------------------------------------------------------------------- #
# flag helpers
# --------------------------------------------------------------------------- #
def test_normalize_keys_dash_to_underscore():
    assert _normalize_keys({"max-model-len": 1, "port": 2}) == \
        {"max_model_len": 1, "port": 2}
    # underscore keys pass through untouched
    assert _normalize_keys({"max_model_len": 1}) == {"max_model_len": 1}
    # a key that already has an underscore keeps its dash (no double fixup)
    assert _normalize_keys({"a-b_c": 1}) == {"a-b_c": 1}


def test_merge_flags_layering():
    flags = _merge_flags({"dtype": "float16", "port": 8000},
                         REMOTE_MODEL,
                         extra_flags={"dtype": "bfloat16", "seed": 7})
    assert flags["dtype"] == "bfloat16"      # extra wins over base
    assert flags["tensor_parallel_size"] == 2   # model overrides
    assert flags["max_model_len"] == 8192
    assert flags["port"] == 8000             # base survives
    assert flags["seed"] == 7


def test_merge_flags_pops_untrusted_remote_code():
    m = ModelConfig(name="m", path="/p", trust_remote_code=False)
    flags = _merge_flags({"trust_remote_code": True}, m)
    assert "trust_remote_code" not in flags


def test_merge_flags_empty_model_overrides():
    """tp/max_model_len/dtype == 0/'' mean 'not set' — base flags survive."""
    flags = _merge_flags({"dtype": "float16"}, MODEL)
    assert flags == {"dtype": "float16"}


# --------------------------------------------------------------------------- #
# speculative config
# --------------------------------------------------------------------------- #
def test_spec_config_none_cases():
    assert _build_spec_config(MODEL, None) is None
    assert _build_spec_config(MODEL, SpecMethod(name="b", method="none")) is None


def test_spec_config_eagle3_draft_from_model():
    m = ModelConfig(name="m", path="/models/m",
                    draft_models={"eagle3": "/models/m-eagle3-draft"})
    spec = SpecMethod(name="e3", method="eagle3", num_speculative_tokens=3)
    cfg = json.loads(_build_spec_config(m, spec))
    assert cfg["method"] == "eagle3"
    assert cfg["model"] == "/models/m-eagle3-draft"
    assert cfg["num_speculative_tokens"] == 3


def test_spec_config_draft_model_fallback():
    spec = SpecMethod(name="e3", method="eagle3", draft_model="/draft",
                      num_speculative_tokens=2)
    cfg = json.loads(_build_spec_config(MODEL, spec))
    assert cfg["model"] == "/draft"


def test_spec_config_extra_args_normalized_and_sglang_args_stripped():
    spec = SpecMethod(name="ng", method="ngram", num_speculative_tokens=4,
                      extra_args={"prompt-lookup-max": 4,
                                  "eagle_topk": 8})
    cfg = json.loads(_build_spec_config(MODEL, spec))
    assert cfg["prompt_lookup_max"] == 4     # dash -> underscore
    assert "eagle_topk" not in cfg           # SGLang-only, vLLM rejects it
    assert "model" not in cfg                # ngram needs no draft


# --------------------------------------------------------------------------- #
# build_serve_command
# --------------------------------------------------------------------------- #
def test_build_serve_command_basic():
    cmd = build_serve_command("vllm", MODEL, {"port": 8000})
    assert cmd == ["vllm", "serve", "/models/m", "--port", "8000"]


def test_build_serve_command_spec_and_served_name():
    m = ModelConfig(name="m", path="/models/m", served_model_name="smn")
    spec = SpecMethod(name="ng", method="ngram", num_speculative_tokens=2)
    cmd = build_serve_command("vllm", m, {"port": 8000}, spec)
    assert cmd[:3] == ["vllm", "serve", "/models/m"]
    i = cmd.index("--speculative-config")
    assert json.loads(cmd[i + 1])["method"] == "ngram"
    # served-model-name defaults in from the model config
    assert "--served_model_name" in cmd
    assert cmd[cmd.index("--served_model_name") + 1] == "smn"


def test_build_serve_command_explicit_served_name_wins():
    m = ModelConfig(name="m", path="/models/m", served_model_name="smn")
    cmd = build_serve_command("vllm", m, {"served_model_name": "explicit"})
    assert cmd[cmd.index("--served_model_name") + 1] == "explicit"


# --------------------------------------------------------------------------- #
# VLLMServerManager (single node)
# --------------------------------------------------------------------------- #
def test_manager_local_base_url():
    mgr = VLLMServerManager(NodeConfig(name="local"),
                            base_flags={"port": 8123})
    assert mgr.base_url == "http://127.0.0.1:8123"
    assert mgr.port == 8123


def test_manager_remote_base_url():
    mgr = VLLMServerManager(NodeConfig(name="n1", host="192.168.1.5"),
                            base_flags={})
    assert mgr.base_url == "http://192.168.1.5:8000"   # default port 8000


def test_manager_build_command_uses_node_vllm_bin():
    mgr = VLLMServerManager(NodeConfig(name="local", vllm_bin="/opt/vllm"),
                            base_flags={"port": 8000})
    cmd = mgr.build_command(MODEL)
    assert cmd[0] == "/opt/vllm"
    assert cmd[:3] == ["/opt/vllm", "serve", "/models/m"]


# --------------------------------------------------------------------------- #
# MultiNodeVLLMServerManager
# --------------------------------------------------------------------------- #
def _multinode_mgr():
    nodes = [NodeConfig(name="n0"), NodeConfig(name="n1", host="192.168.1.2")]
    roles = [NodeRole(node="n0", role="master"),
             NodeRole(node="n1", role="worker",
                      vllm_flags={"headless": True,
                                  "data_parallel_start_rank": 1})]
    return MultiNodeVLLMServerManager(nodes, roles,
                                      base_flags={"port": 8000,
                                                  "data_parallel_size": 2},
                                      model_config=MODEL)


def test_multinode_master_worker_commands():
    mgr = _multinode_mgr()
    cmds = mgr.build_commands()
    assert len(cmds) == 2
    (master_role, _, master_cmd) = cmds[0]
    (worker_role, _, worker_cmd) = cmds[1]
    assert master_role.role == "master"
    # shared flags on both
    for cmd in (master_cmd, worker_cmd):
        assert cmd[:3] == ["vllm", "serve", "/models/m"]
        assert cmd[cmd.index("--data_parallel_size") + 1] == "2"
    # worker-only overrides
    assert "--headless" in worker_cmd
    assert worker_cmd[worker_cmd.index("--data_parallel_start_rank") + 1] == "1"
    assert "--headless" not in master_cmd


def test_multinode_role_env_merged_into_node():
    mgr = _multinode_mgr()
    mgr.roles[1].env = {"local_ip": "192.168.1.2"}
    mgr.build_commands()
    assert mgr.node_configs[1].env["local_ip"] == "192.168.1.2"


def test_multinode_master_is_first_node():
    mgr = _multinode_mgr()
    assert mgr.master_node_config.name == "n0"
    assert mgr.base_url == "http://127.0.0.1:8000"


def test_multinode_mismatched_lengths_assert():
    with pytest.raises(AssertionError):
        MultiNodeVLLMServerManager([NodeConfig(name="n0")],
                                   [NodeRole(node="n0"),
                                    NodeRole(node="n1")],
                                   base_flags={}, model_config=MODEL)


# --------------------------------------------------------------------------- #
# PDDeploymentManager
# --------------------------------------------------------------------------- #
def _pd_mgr(nodes=None):
    nodes = nodes or {
        "p0": NodeConfig(name="p0", host="10.0.0.1"),
        "d0": NodeConfig(name="d0", host="10.0.0.2", vllm_bin="/opt/vllm"),
    }
    deploy = PDDeploy(groups=[
        PDGroup(role="prefill", dp_size=1, tp_size=4, dp_address="10.0.0.1",
                dp_rpc_port=12321, vllm_start_port=7100,
                placements=[PDPlacement(node="p0", dp_rank_start=0,
                                        dp_size_local=1)],
                vllm_flags={"kv_transfer_config": '{"kv_role":"kv_producer"}'}),
        PDGroup(role="decode", dp_size=2, tp_size=2, dp_address="10.0.0.1",
                dp_rpc_port=12321, vllm_start_port=7200,
                placements=[PDPlacement(node="d0", dp_rank_start=0,
                                        dp_size_local=2)]),
    ], proxy=PDProxy(script="/opt/proxy.py", node="p0", host="0.0.0.0",
                     port=1999))
    return PDDeploymentManager(nodes, deploy,
                               base_flags={"dtype": "bfloat16"},
                               model_config=MODEL)


def test_pd_instance_math():
    """One prefill rank (tp4, devices 0-3, port 7100) + two decode ranks
    (tp2 each, devices 0-1 / 2-3, ports 7200/7201)."""
    instances = _pd_mgr().build_instances()
    assert [(i["role"], i["node"], i["rank"], i["port"])
            for i in instances] == [
        ("prefill", "p0", 0, 7100),
        ("decode", "d0", 0, 7200),
        ("decode", "d0", 1, 7201),
    ]
    visible = [i["env_extra"]["ASCEND_RT_VISIBLE_DEVICES"] for i in instances]
    assert visible == ["0,1,2,3", "0,1", "2,3"]


def test_pd_instance_commands():
    instances = _pd_mgr().build_instances()
    (prefill, dec0, dec1) = instances
    for inst in (prefill, dec0, dec1):
        cmd = inst["cmd"]
        assert cmd[1:3] == ["serve", "/models/m"]
        assert cmd[cmd.index("--data_parallel_rank") + 1] == str(inst["rank"])
        assert cmd[cmd.index("--port") + 1] == str(inst["port"])
        # group dp/tp/address defaults become flags
        assert "--data_parallel_address" in cmd
        assert "--data_parallel_rpc_port" in cmd
        assert "--tensor_parallel_size" in cmd
        assert cmd[cmd.index("--dtype") + 1] == "bfloat16"  # base flags
    # group-level vllm_flags ride along (prefill carries the kv role)
    assert prefill["cmd"][prefill["cmd"].index("--kv_transfer_config") + 1] \
        == '{"kv_role":"kv_producer"}'
    # per-node vllm binary honored
    assert prefill["cmd"][0] == "vllm"
    assert dec0["cmd"][0] == "/opt/vllm"
    assert dec0["cmd"][dec0["cmd"].index("--tensor_parallel_size") + 1] == "2"


def test_pd_unknown_placement_node_raises():
    mgr = _pd_mgr()
    mgr.nodes_by_name.pop("d0")
    with pytest.raises(RuntimeError, match="unknown node 'd0'"):
        mgr.build_instances()


def test_pd_routing_lists_auto_generated():
    ph, pp, dh, dp = _pd_mgr()._routing_lists()
    assert ph == ["10.0.0.1"]
    assert pp == ["7100"]
    assert dh == ["10.0.0.2", "10.0.0.2"]
    assert dp == ["7200", "7201"]


def test_pd_routing_lists_explicit_win():
    mgr = _pd_mgr()
    mgr.deploy.proxy.prefiller_hosts = ["1.1.1.1"]
    mgr.deploy.proxy.prefiller_ports = ["7000"]
    ph, pp, dh, dp = mgr._routing_lists()
    assert (ph, pp) == (["1.1.1.1"], ["7000"])
    # decode still auto-generated
    assert dh == ["10.0.0.2", "10.0.0.2"]


def test_pd_proxy_command():
    nc, cmd = _pd_mgr().build_proxy_command()
    assert nc.name == "p0"
    assert cmd[:7] == ["python", "/opt/proxy.py", "--port", "1999",
                       "--host", "0.0.0.0", "--prefiller-hosts"]
    assert cmd[cmd.index("--prefiller-hosts") + 1:] == \
        ["10.0.0.1", "--prefiller-ports", "7100",
         "--decoder-hosts", "10.0.0.2", "10.0.0.2",
         "--decoder-ports", "7200", "7201"]


def test_pd_proxy_command_extra_args_and_absent():
    mgr = _pd_mgr()
    mgr.deploy.proxy.extra_args = ["--extra", "1"]
    _, cmd = mgr.build_proxy_command()
    assert cmd[-2:] == ["--extra", "1"]
    # no proxy / no script -> nothing to launch
    mgr.deploy.proxy = None
    assert mgr.build_proxy_command() == (None, [])
    mgr.deploy.proxy = PDProxy()          # empty script
    assert mgr.build_proxy_command() == (None, [])


def test_pd_proxy_defaults_to_first_node():
    mgr = _pd_mgr()
    mgr.deploy.proxy.node = ""            # unset -> first node in the map
    nc, _ = mgr.build_proxy_command()
    assert nc.name == "p0"
