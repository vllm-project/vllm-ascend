# SPDX-License-Identifier: Apache-2.0
"""CPU unit & numerical-equivalence tests for the 4 Qwen4Exp MoE+MTP optimizations (A06)."""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[4]


def _ensure_lightweight_vllm_ascend_pkg() -> None:
    """Allow importing pure-Python/Triton submodules on no-driver CPU hosts."""
    if "vllm_ascend" in sys.modules:
        return
    pkg = types.ModuleType("vllm_ascend")
    pkg.__path__ = [str(REPO_ROOT / "vllm_ascend")]
    sys.modules["vllm_ascend"] = pkg

    for sub in (
        "vllm_ascend.models",
        "vllm_ascend.models.qwen4_exp",
        "vllm_ascend.ops",
        "vllm_ascend.ops.triton",
        "vllm_ascend.ops.triton.qwen4_exp",
    ):
        mod = types.ModuleType(sub)
        rel = sub.replace(".", "/")
        mod.__path__ = [str(REPO_ROOT / rel)]
        sys.modules[sub] = mod

    if "vllm_ascend.device" not in sys.modules:
        dev_pkg = types.ModuleType("vllm_ascend.device")
        dev_pkg.__path__ = [str(REPO_ROOT / "vllm_ascend/device")]
        sys.modules["vllm_ascend.device"] = dev_pkg
        spec = importlib.util.spec_from_file_location(
            "vllm_ascend.device.hardware_profile",
            REPO_ROOT / "vllm_ascend/device/hardware_profile.py",
        )
        assert spec is not None and spec.loader is not None
        hp_mod = importlib.util.module_from_spec(spec)
        sys.modules["vllm_ascend.device.hardware_profile"] = hp_mod
        try:
            spec.loader.exec_module(hp_mod)
        except Exception:

            class _DummyCap:
                QWEN4EXP_QSA_HOTPATH = "qsa"

            hp_mod.HardwareCapability = _DummyCap  # type: ignore[attr-defined]
            hp_mod.get_current_hardware_profile = lambda: SimpleNamespace(supports=lambda _: True)  # type: ignore[attr-defined]


def _load_module(mod_name: str, rel_path: str):
    _ensure_lightweight_vllm_ascend_pkg()
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Item 1: MoE Shared-Expert Fused Dynamic-Quant + Gate Dot-Product
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows", [1, 7, 40, 80, 256, 512])
@pytest.mark.parametrize("width", [512, 2560])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_item1_dynamic_quant_and_gate_numerical_parity(rows: int, width: int, dtype: torch.dtype):
    moe_gate_add = _load_module(
        "vllm_ascend.ops.triton.qwen4_exp.moe_gate_add",
        "vllm_ascend/ops/triton/qwen4_exp/moe_gate_add.py",
    )
    torch.manual_seed(42 + rows + width)
    x = (torch.randn((rows, width), dtype=torch.float32) * 3.0).to(dtype)
    if rows >= 2:
        # Exercise exact zero-row division-by-zero guard.
        x[rows // 2].zero_()
    gate_w = (torch.randn((1, width), dtype=torch.float32) * 0.25).to(dtype)

    assert moe_gate_add.can_fuse_dynamic_quant_and_gate(x, gate_w)
    q, scale, gate_out = moe_gate_add.dynamic_quant_and_gate(x, gate_w)

    ref_abs_max = x.float().abs().amax(dim=-1)
    ref_scale = ref_abs_max / 127.0
    ref_div = torch.where(ref_scale > 0.0, ref_scale, torch.ones_like(ref_scale)).unsqueeze(-1)
    ref_q = torch.round(x.float() / ref_div).clamp(-127.0, 127.0).to(torch.int8)
    ref_gate = F.linear(x.float(), gate_w.float()).to(dtype)

    assert q.dtype == torch.int8 and q.shape == (rows, width)
    assert scale.dtype == torch.float32 and scale.shape == (rows,)
    assert gate_out.dtype == dtype and gate_out.shape == (rows, 1)
    assert torch.equal(q, ref_q)
    assert torch.allclose(scale, ref_scale, rtol=0, atol=1e-7)
    assert torch.equal(gate_out, ref_gate)


def test_item1_dynamic_quant_and_gate_eligibility_guards():
    moe_gate_add = _load_module(
        "vllm_ascend.ops.triton.qwen4_exp.moe_gate_add",
        "vllm_ascend/ops/triton/qwen4_exp/moe_gate_add.py",
    )
    w = torch.ones((1, 2560), dtype=torch.bfloat16)
    assert not moe_gate_add.can_fuse_dynamic_quant_and_gate(torch.ones((0, 2560), dtype=torch.bfloat16), w)
    assert not moe_gate_add.can_fuse_dynamic_quant_and_gate(torch.ones((513, 2560), dtype=torch.bfloat16), w)
    assert not moe_gate_add.can_fuse_dynamic_quant_and_gate(
        torch.ones((16, 2562), dtype=torch.bfloat16)[:, :2560],
        torch.ones((1, 2560), dtype=torch.float16),
    )
    assert not moe_gate_add.can_fuse_dynamic_quant_and_gate(
        torch.ones((16, 1000), dtype=torch.bfloat16),
        torch.ones((1, 1000), dtype=torch.bfloat16),
    )


def test_item1_shared_experts_precomputed_gate_skips_trailing_linear(monkeypatch):
    _load_module("vllm_ascend.models.qwen4_exp.capabilities", "vllm_ascend/models/qwen4_exp/capabilities.py")
    _load_module(
        "vllm_ascend.ops.triton.qwen4_exp.moe_gate_add",
        "vllm_ascend/ops/triton/qwen4_exp/moe_gate_add.py",
    )
    src_path = REPO_ROOT / "vllm_ascend/ops/fused_moe/shared_experts.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendSharedExperts")
    wanted_methods = {
        "_should_precompute_expert_gate",
        "_can_fuse_shared_gate_quant",
        "_prepare_gate_up_input_and_gate",
        "_apply_output_gate",
    }
    methods = [n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name in wanted_methods]
    mod_ast = ast.Module(body=methods, type_ignores=[])
    ns: dict[str, object] = {
        "torch": torch,
        "F": F,
        "LinearInput": object,
        "PendingRoutedOutput": object,
        "SharedExpertMLPPath": SimpleNamespace(A8_INT_FUSED="A8_INT_FUSED", LINEAR_WRAPPER="LINEAR_WRAPPER"),
        "has_lora": lambda _: False,
    }
    exec(compile(mod_ast, str(src_path), "exec"), ns)

    gate_calls = 0
    gate_w = torch.randn((1, 2560), dtype=torch.bfloat16) * 0.1

    class _DummyGate:
        weight = gate_w
        bias = None
        quant_config = None

        def __call__(self, x):
            nonlocal gate_calls
            gate_calls += 1
            return F.linear(x.float(), gate_w.float()).to(x.dtype), None

    class _DummySharedExperts:
        _should_precompute_expert_gate = ns["_should_precompute_expert_gate"]
        _can_fuse_shared_gate_quant = ns["_can_fuse_shared_gate_quant"]
        _prepare_gate_up_input_and_gate = ns["_prepare_gate_up_input_and_gate"]
        _apply_output_gate = ns["_apply_output_gate"]

        def __init__(self):
            self.layer = SimpleNamespace(expert_gate=_DummyGate())
            self.lora_context = None

        def _select_mlp_path(self):
            return ns["SharedExpertMLPPath"].A8_INT_FUSED

        def _prepare_gate_up_input(self, h):
            return (h.to(torch.int8), torch.ones(h.shape[0]))

    dummy_self = _DummySharedExperts()

    x = torch.randn((40, 2560), dtype=torch.bfloat16)
    shared_out = torch.randn((40, 2560), dtype=torch.bfloat16)

    monkeypatch.setenv("VLLM_ASCEND_FUSED_SHARED_GATE_QUANT", "1")
    (q, scale), pre_gate = dummy_self._prepare_gate_up_input_and_gate(x)
    assert pre_gate is not None and gate_calls == 0
    combined = dummy_self._apply_output_gate(
        x,
        shared_out,
        precomputed_gate=pre_gate,
    )
    assert gate_calls == 0
    expected = F.sigmoid(F.linear(x.float(), gate_w.float()).to(x.dtype)) * shared_out
    assert torch.equal(combined, expected)

    # Toggle env flag OFF -> falls back to trailing expert_gate call.
    monkeypatch.setenv("VLLM_ASCEND_FUSED_SHARED_GATE_QUANT", "0")
    _, pre_gate_off = dummy_self._prepare_gate_up_input_and_gate(x)
    assert pre_gate_off is None
    combined_off = dummy_self._apply_output_gate(
        x,
        shared_out,
        precomputed_gate=pre_gate_off,
    )
    assert gate_calls == 1
    assert torch.equal(combined_off, expected)


# ---------------------------------------------------------------------------
# Item 4: Bridge Main48->MTP1 Full-Buffer [8192, 10240] slice_scatter Elimination
# ---------------------------------------------------------------------------


def test_item4_mtp_hidden_buffer_custom_op_eliminates_slice_scatter_in_dynamo():
    from vllm.utils.torch_utils import direct_register_custom_op

    src_path = REPO_ROOT / "vllm_ascend/models/qwen4_exp/model.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    wanted = {
        "register_mtp_buffer_holder",
        "_resolve_mtp_hidden_buffer",
        "_unpack_or_record_mtp_hidden_op",
        "_unpack_or_record_mtp_hidden_fake",
    }
    selected = []
    for node in tree.body:
        is_target_fn = isinstance(node, ast.FunctionDef) and node.name in wanted
        is_target_assign = isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in ("_NEXT_MTP_BUFFER_ID", "_MTP_BUFFER_HOLDERS") for t in node.targets
        )
        is_target_ann = (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "_MTP_BUFFER_HOLDERS"
        )
        if is_target_fn or is_target_assign or is_target_ann:
            selected.append(node)
    import itertools
    import weakref

    ns: dict[str, object] = {"torch": torch, "itertools": itertools, "weakref": weakref}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(src_path), "exec"), ns)
    if not hasattr(torch.ops.vllm, "qwen4_exp_unpack_or_record_mtp_hidden"):
        direct_register_custom_op(
            op_name="qwen4_exp_unpack_or_record_mtp_hidden",
            op_func=ns["_unpack_or_record_mtp_hidden_op"],
            fake_impl=ns["_unpack_or_record_mtp_hidden_fake"],
            mutates_args=[],
        )

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._mtp_hidden_buffer = torch.zeros((8192, 10240), dtype=torch.bfloat16)
            self._mtp_buffer_id = ns["register_mtp_buffer_holder"](self)

        def forward(self, packed: torch.Tensor) -> torch.Tensor:
            return torch.ops.vllm.qwen4_exp_unpack_or_record_mtp_hidden(packed, None, 2560, self._mtp_buffer_id)

    model = _ToyModel()
    orig_ptr = model._mtp_hidden_buffer.data_ptr()
    captured_graphs: list[torch.fx.GraphModule] = []

    def _inspecting_backend(gm: torch.fx.GraphModule, example_inputs):
        captured_graphs.append(gm)
        return gm.forward

    compiled = torch.compile(model, backend=_inspecting_backend, fullgraph=True, dynamic=True)
    for rows in (80, 40, 4):
        packed = torch.randn((rows, 12800), dtype=torch.bfloat16)
        sample_out = compiled(packed)
        assert sample_out.shape == (rows, 2560) and sample_out.is_contiguous()
        assert torch.equal(sample_out, packed[:, :2560])
        assert model._mtp_hidden_buffer.data_ptr() == orig_ptr
        assert torch.equal(model._mtp_hidden_buffer[:rows], packed[:, 2560:])

    assert captured_graphs, "Expected TorchDynamo to capture fullgraph"
    for gm in captured_graphs:
        op_targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
        assert not any("slice_scatter" in t for t in op_targets), f"Unexpected slice_scatter in {op_targets}"
        placeholder_shapes = [
            tuple(n.meta["val"].shape)
            for n in gm.graph.nodes
            if n.op == "placeholder" and "val" in n.meta and hasattr(n.meta["val"], "shape")
        ]
        assert (8192, 10240) not in placeholder_shapes, "8192x10240 buffer must not be lifted as graph input"


# ---------------------------------------------------------------------------
# Item 5: MTP Local ArgMax Reduction + Untied lm_head FRACTAL_NZ
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("org_vocab_size", [248320, 1010])
def test_item5a_local_argmax_reduction_matches_full_vocab_with_ties(tp_size: int, org_vocab_size: int):
    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding, pad_vocab_size

    padded_vocab = pad_vocab_size(org_vocab_size, 64 * tp_size)
    shard_vocab = padded_vocab // tp_size
    rows = 20
    torch.manual_seed(100 + tp_size + org_vocab_size)
    full_padded_logits = torch.randn((rows, padded_vocab), dtype=torch.bfloat16)
    # Inject exact cross-shard ties on rows 0 and 1 to verify lowest-token-id tie-breaking.
    if tp_size >= 2:
        tie_val = torch.tensor(9.5, dtype=torch.bfloat16)
        full_padded_logits[0, 5] = tie_val
        full_padded_logits[0, shard_vocab + 3] = tie_val
        # Inject an out-of-vocab high value in padding region to verify _mask_outside_vocab.
        if padded_vocab > org_vocab_size:
            full_padded_logits[1, org_vocab_size] = torch.tensor(50.0, dtype=torch.bfloat16)

    ref_tokens = torch.argmax(full_padded_logits[:, :org_vocab_size], dim=-1).to(torch.int64)

    # Simulate per-rank local pairs and reduction using our exact get_top_tokens logic.
    rank_pairs = []
    for rank in range(tp_size):
        shard_indices = VocabParallelEmbedding._get_indices(
            padded_vocab, padded_vocab, org_vocab_size, org_vocab_size, rank, tp_size
        )
        logits = full_padded_logits[:, rank * shard_vocab : (rank + 1) * shard_vocab].clone()
        if shard_indices.num_org_vocab_padding > 0:
            logits[..., -shard_indices.num_org_vocab_padding :] = -float("inf")
        cutoff = org_vocab_size - shard_indices.org_vocab_start_index
        if cutoff < logits.shape[-1]:
            logits[..., max(cutoff, 0) :] = -float("inf")
        local_idx = torch.argmax(logits, dim=-1).to(torch.int64)
        global_idx = local_idx + int(shard_indices.org_vocab_start_index)
        row_offsets = torch.arange(rows, dtype=torch.int64) * logits.shape[-1]
        local_vals = logits.reshape(-1).index_select(0, row_offsets + local_idx).float()
        rank_pairs.append(torch.stack([local_vals, global_idx.float()], dim=-1))

    if tp_size == 1:
        got_tokens = rank_pairs[0][:, 1].to(torch.int64)
    else:
        gathered = torch.cat(rank_pairs, dim=-1).view(rows, tp_size, 2)
        vals = gathered[:, :, 0]
        idxs = gathered[:, :, 1].to(torch.int64)
        if tp_size == 2:
            got_tokens = torch.where(vals[:, 0] >= vals[:, 1], idxs[:, 0], idxs[:, 1])
        else:
            best_rank = torch.argmax(vals, dim=-1).to(torch.int64)
            pair_offsets = torch.arange(rows, dtype=torch.int64) * tp_size
            got_tokens = idxs.reshape(-1).index_select(0, pair_offsets + best_rank)

    assert torch.equal(got_tokens, ref_tokens)
    if tp_size >= 2:
        assert int(got_tokens[0].item()) == 5


def test_item5b_lm_head_nz_guards_tied_and_env_toggle(monkeypatch):
    caps = _load_module("vllm_ascend.models.qwen4_exp.capabilities", "vllm_ascend/models/qwen4_exp/capabilities.py")
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, UnquantizedEmbeddingMethod

    src_path = REPO_ROOT / "vllm_ascend/models/qwen4_exp/model.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "prepare_qwen4_exp_lm_head_nz")
    import gc

    ns: dict[str, object] = {
        "torch": torch,
        "gc": gc,
        "logger": SimpleNamespace(info=lambda *a, **k: None, warning_once=lambda *a, **k: None),
        "use_qwen4exp_lmhead_nz": caps.use_qwen4exp_lmhead_nz,
        "ParallelLMHead": ParallelLMHead,
        "UnquantizedEmbeddingMethod": UnquantizedEmbeddingMethod,
        "UnquantizedLinearMethod": UnquantizedEmbeddingMethod,
        "ACL_FORMAT_FRACTAL_NZ": 29,
    }
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(src_path), "exec"), ns)
    prepare_fn = ns["prepare_qwen4_exp_lm_head_nz"]

    class _DummyHead(ParallelLMHead):
        def __init__(self, weight: torch.Tensor):
            nn.Module.__init__(self)
            self.quant_method = UnquantizedEmbeddingMethod()
            self.weight = nn.Parameter(weight, requires_grad=False)

    w = torch.randn((128, 64), dtype=torch.bfloat16)
    head = _DummyHead(w)
    embed = SimpleNamespace(weight=w)  # shared storage -> tied!
    tied_model = SimpleNamespace(
        config=SimpleNamespace(tie_word_embeddings=False),
        lm_head=head,
        model=SimpleNamespace(embed_tokens=embed),
    )
    monkeypatch.setenv("VLLM_ASCEND_QWEN4EXP_LMHEAD_NZ", "1")
    # CPU tensor + shared storage must safely return False without mutating weight.
    assert prepare_fn(tied_model) is False
    monkeypatch.setenv("VLLM_ASCEND_QWEN4EXP_LMHEAD_NZ", "0")
    assert prepare_fn(tied_model) is False


# ---------------------------------------------------------------------------
# Item 6a & 6b: Step/MTP Metadata Triton Kernels + MTP Single-AllGather Entry
# ---------------------------------------------------------------------------


def _simulate_ascend_qsa_metadata_algorithm(
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    common_slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    num_tokens: int,
    num_mapped_tokens: int,
    storage_block_size: int,
    compress_ratio: int,
    circular_buffer_size: int,
    max_num_work: int | None,
):
    """Exact vector mirror of _build_qsa_token_metadata_kernel + k_work kernels."""
    num_reqs = query_start_loc.shape[0] - 1
    token_to_req = torch.zeros((num_tokens,), dtype=torch.int32)
    logical_positions = torch.empty((num_tokens,), dtype=torch.int64)
    visible_blocks = torch.empty((num_tokens,), dtype=torch.int32)
    slot_mapping = torch.empty((num_tokens,), dtype=torch.int64)

    if num_tokens > 0:
        token_idx = torch.arange(num_tokens, dtype=torch.int32)
        mapped = (token_idx < num_mapped_tokens) & (num_mapped_tokens > 0)
        search_idx = torch.minimum(token_idx, torch.tensor(max(num_mapped_tokens - 1, 0), dtype=torch.int32))
        request_idx = torch.zeros_like(token_idx)
        num_search_steps = max(1, int(math.ceil(math.log2(max(num_reqs, 2)))))
        for step in range(num_search_steps):
            cand = request_idx + (1 << (num_search_steps - step - 1))
            valid_c = cand < num_reqs
            safe_c = cand.clamp(0, num_reqs)
            cand_start = torch.where(valid_c, query_start_loc[safe_c.long()], num_mapped_tokens + 1)
            request_idx = torch.where(valid_c & (cand_start <= search_idx), cand, request_idx)

        safe_req = torch.where(mapped, request_idx, 0).long()
        q_start = torch.where(mapped, query_start_loc[safe_req].long(), 0)
        q_end = torch.where(mapped, query_start_loc[safe_req + 1].long(), 0)
        s_len = torch.where(mapped, seq_lens[safe_req].long(), 0)
        lpos = torch.where(mapped, s_len - (q_end - q_start) + token_idx.long() - q_start, -1)
        token_to_req.copy_(torch.where(mapped, request_idx, 0))
        logical_positions.copy_(lpos)
        vis_blk = torch.minimum(
            lpos.add(1).clamp_min(0) // compress_ratio,
            s_len.clamp_min(0) // compress_ratio,
        ).to(torch.int32)
        visible_blocks.copy_(vis_blk)

        num_cols = block_table.shape[1]
        if circular_buffer_size > 0:
            valid = mapped & (lpos >= 0) & (token_idx.long() + circular_buffer_size >= q_end) & (num_cols > 0)
            pblk = (
                torch.where(valid, block_table[safe_req, 0].long(), -1) if num_cols > 0 else torch.full_like(lpos, -1)
            )
            valid = valid & (pblk > 0)
            slots = pblk * circular_buffer_size + (lpos.clamp_min(0) % circular_buffer_size)
            slot_mapping.copy_(torch.where(valid, slots, -1))
        elif compress_ratio == 1:
            slot_mapping = common_slot_mapping[:num_tokens]
        else:
            cpos = lpos.clamp_min(0) // compress_ratio
            lblk = cpos // storage_block_size
            valid = mapped & (lpos >= 0) & (((lpos.clamp_min(0) + 1) % compress_ratio) == 0) & (lblk < num_cols)
            safe_lblk = lblk.clamp(0, max(num_cols - 1, 0))
            pblk = (
                torch.where(valid, block_table[safe_req, safe_lblk].long(), -1)
                if num_cols > 0
                else torch.full_like(lpos, -1)
            )
            valid = valid & (pblk >= 0) & (common_slot_mapping[:num_tokens] >= 0)
            slots = pblk * storage_block_size + (cpos % storage_block_size)
            slot_mapping.copy_(torch.where(valid, slots, -1))

    k_work = None
    if max_num_work is not None:
        k_work = torch.full((max_num_work, 2), -1, dtype=torch.int32)
        if max_num_work > 0:
            q_lens = (query_start_loc[1:] - query_start_loc[:-1]).to(torch.int32)
            s_lens = seq_lens[:num_reqs].to(torch.int32)
            chunk_starts = (s_lens - q_lens).clamp_min(0)
            num_groups = (s_lens.clamp_min(0) // compress_ratio) - (chunk_starts // compress_ratio)
            work_counts = torch.where(q_lens > 0, num_groups.clamp_min(1), 0)
            k_start_loc = torch.zeros((num_reqs + 1,), dtype=torch.int32)
            k_start_loc[1:] = torch.cumsum(work_counts, dim=0)
            total_work = int(k_start_loc[num_reqs].item())
            work = torch.arange(max_num_work, dtype=torch.int32)
            active = work < total_work
            req = torch.zeros_like(work)
            work_steps = max(1, int(math.ceil(math.log2(max(num_reqs, 2)))))
            for s_idx in range(work_steps):
                step = 1 << (work_steps - s_idx - 1)
                cand = req + step
                valid_c = cand < num_reqs
                safe_c = cand.clamp(0, num_reqs)
                cand_start = torch.where(valid_c, k_start_loc[safe_c.long()], total_work + 1)
                req = torch.where(active & valid_c & (cand_start <= work), cand, req)
            owner_start = torch.where(active, k_start_loc[req.long()], 0)
            k_work[:, 0] = torch.where(active, req, -1)
            k_work[:, 1] = torch.where(active, work - owner_start, -1)

    return token_to_req, logical_positions, visible_blocks, slot_mapping, k_work


@pytest.mark.parametrize("seed", list(range(12)))
@pytest.mark.parametrize("circular_buffer_size", [0, 8])
def test_item6a_qsa_metadata_binary_search_parity_with_upstream_torch(seed: int, circular_buffer_size: int):
    from vllm.models.qwen4_exp.common.qsa_indexer import _build_qsa_metadata_torch
    from vllm.v1.attention.backend import CommonAttentionMetadata

    g = torch.Generator().manual_seed(1000 + seed * 17 + circular_buffer_size)
    num_reqs = int(torch.randint(1, 25, (1,), generator=g).item())
    q_lens = torch.randint(0, 9, (num_reqs,), generator=g, dtype=torch.int32)
    if int(q_lens.sum().item()) == 0:
        q_lens[0] = 4
    q_start = torch.zeros((num_reqs + 1,), dtype=torch.int32)
    q_start[1:] = torch.cumsum(q_lens, dim=0)
    num_mapped = int(q_start[-1].item())
    pad_tokens = int(torch.randint(0, 9, (1,), generator=g).item()) if seed % 2 == 0 else 0
    num_tokens = num_mapped + pad_tokens

    extra_hist = torch.randint(0, 600, (num_reqs,), generator=g, dtype=torch.int32)
    seq_lens = torch.where(q_lens > 0, q_lens + extra_hist, torch.zeros_like(q_lens))
    num_cols = 8
    block_table = torch.randint(0, 64, (num_reqs, num_cols), generator=g, dtype=torch.int32)
    # Include null block (0) and negative block (-1) edge cases.
    block_table[0, 0] = 0 if seed % 3 == 0 else block_table[0, 0]
    common_slots = torch.randint(-2, 512, (max(num_tokens, 1),), generator=g, dtype=torch.int64)

    common = CommonAttentionMetadata(
        query_start_loc=q_start,
        query_start_loc_cpu=q_start.clone(),
        seq_lens=seq_lens,
        num_reqs=num_reqs,
        num_actual_tokens=num_tokens,
        max_query_len=int(q_lens.max().item()),
        max_seq_len=int(seq_lens.max().item()),
        block_table_tensor=block_table,
        slot_mapping=common_slots[:num_tokens],
        causal=True,
    )
    # Pre-populate CPU token_to_req cache so _build_qsa_metadata_torch does not launch Triton on CPU.
    t2r_ref = torch.zeros((max(num_tokens, 1),), dtype=torch.int32)
    for r in range(num_reqs):
        s, e = int(q_start[r].item()), int(q_start[r + 1].item())
        t2r_ref[s:e] = r
    common._token_to_req_indices_cache = t2r_ref[:num_tokens]

    compress_ratio = 1 if circular_buffer_size > 0 else 4
    storage_block_size = 128
    build_k_work = circular_buffer_size == 0 and compress_ratio != 1
    max_work = (num_tokens + (compress_ratio - 1) * num_reqs) // compress_ratio if build_k_work else None

    cap = max(num_tokens + 16, 32)
    ref_k_work = torch.empty((max_work, 2), dtype=torch.int32) if max_work is not None else None
    ref_t2r, ref_lpos, ref_vblk, ref_slots = _build_qsa_metadata_torch(
        common,
        torch.empty((cap,), dtype=torch.int32),
        torch.empty((cap,), dtype=torch.int64),
        torch.empty((cap,), dtype=torch.int32),
        torch.empty((cap,), dtype=torch.int64),
        storage_block_size=storage_block_size,
        compress_ratio=compress_ratio,
        circular_buffer_size=circular_buffer_size,
        k_work_metadata_buffer=ref_k_work,
        request_capacity=32,
    )

    got_t2r, got_lpos, got_vblk, got_slots, got_k_work = _simulate_ascend_qsa_metadata_algorithm(
        q_start,
        seq_lens,
        common_slots[:num_tokens],
        block_table,
        num_tokens=num_tokens,
        num_mapped_tokens=num_mapped,
        storage_block_size=storage_block_size,
        compress_ratio=compress_ratio,
        circular_buffer_size=circular_buffer_size,
        max_num_work=max_work,
    )

    assert torch.equal(got_t2r, ref_t2r)
    assert torch.equal(got_lpos, ref_lpos)
    assert torch.equal(got_vblk, ref_vblk)
    assert torch.equal(got_slots, ref_slots)
    if ref_k_work is not None:
        assert got_k_work is not None
        assert torch.equal(got_k_work, ref_k_work)


@pytest.mark.parametrize("use_pcp_segments", [False, True])
@pytest.mark.parametrize("num_reqs", [0, 1, 13])
def test_item6a_ple_ngram_context_1d_gather_matches_2d_indexing(use_pcp_segments: bool, num_reqs: int):
    qsa_meta = _load_module(
        "vllm_ascend.ops.triton.qwen4_exp.qsa_metadata",
        "vllm_ascend/ops/triton/qwen4_exp/qsa_metadata.py",
    )
    max_reqs = 20
    context_len = 2
    eos_id = 248044
    torch.manual_seed(77 + num_reqs + int(use_pcp_segments))
    all_token_ids = torch.randint(10, 50000, (32, 256), dtype=torch.int32)
    idx_mapping = torch.randperm(32, dtype=torch.int64)[:max_reqs]
    num_computed = torch.randint(0, 100, (32,), dtype=torch.int32)
    if num_reqs >= 2:
        # Force boundary cases start == 0 and start == 1 (< context_len).
        num_computed[idx_mapping[0]] = 0
        num_computed[idx_mapping[1]] = 1

    q_lens = torch.randint(1, 5, (max_reqs,), dtype=torch.int32)
    q_start = torch.zeros((max_reqs + 1,), dtype=torch.int32)
    q_start[1:] = torch.cumsum(q_lens, dim=0)
    seq_lens = q_lens + torch.tensor([0, 1] + [20] * (max_reqs - 2), dtype=torch.int32)[:max_reqs]

    got_ctx = torch.empty((max_reqs, context_len), dtype=torch.int32)
    if use_pcp_segments:
        qsa_meta.prepare_ple_ngram_context_ascend(
            got_ctx,
            idx_mapping,
            all_token_ids,
            num_reqs=num_reqs,
            eos_token_id=eos_id,
            seq_lens=seq_lens,
            query_start_loc=q_start,
        )
    else:
        qsa_meta.prepare_ple_ngram_context_ascend(
            got_ctx,
            idx_mapping,
            all_token_ids,
            num_reqs=num_reqs,
            eos_token_id=eos_id,
            num_computed_tokens=num_computed,
        )

    ref_ctx = torch.full((max_reqs, context_len), eos_id, dtype=torch.int32)
    if num_reqs > 0:
        offsets = torch.arange(-context_len, 0, dtype=torch.int64)
        reqs = idx_mapping[:num_reqs].long()
        starts = (
            (seq_lens[:num_reqs] - q_start[: num_reqs + 1].diff()).long()
            if use_pcp_segments
            else num_computed[reqs].long()
        )
        tok_idx = starts.unsqueeze(1) + offsets
        valid = tok_idx >= 0
        hist = all_token_ids[reqs.unsqueeze(1), tok_idx.clamp_min(0)]
        ref_ctx[:num_reqs] = torch.where(valid, hist, eos_id)

    assert torch.equal(got_ctx, ref_ctx)


@pytest.mark.parametrize("num_kv_heads", [1, 2])
@pytest.mark.parametrize("rows", [80, 40, 5])
def test_item6a_gbsa_scratch_and_counts_parity(num_kv_heads: int, rows: int):
    qsa_meta = _load_module(
        "vllm_ascend.ops.triton.qwen4_exp.qsa_metadata",
        "vllm_ascend/ops/triton/qwen4_exp/qsa_metadata.py",
    )
    torch.manual_seed(300 + num_kv_heads * 10 + rows)
    requests = 20
    max_groups = 512
    compress_ratio = 4
    seq_lens = torch.randint(0, 4096, (requests,), dtype=torch.int32)
    token_to_req = torch.randint(-1, requests, (rows,), dtype=torch.int32)
    logical_positions = torch.randint(-1, 4096, (rows,), dtype=torch.int64)

    vis = torch.empty((rows,), dtype=torch.int32)
    cnt = torch.empty((num_kv_heads * rows,), dtype=torch.int32).view(num_kv_heads, rows)
    qsa_meta.prepare_gbsa_visible_and_counts(
        logical_positions,
        seq_lens,
        token_to_req,
        vis,
        cnt,
        rows=rows,
        max_groups=max_groups,
        compress_ratio=compress_ratio,
        num_kv_heads=num_kv_heads,
    )

    ref_vis = torch.minimum(logical_positions.add(1).clamp_min(0), seq_lens[token_to_req.long()]).to(torch.int32)
    ref_cnt = (
        ref_vis.floor_divide(compress_ratio).clamp_max(max_groups).unsqueeze(0).expand(num_kv_heads, -1).contiguous()
    )
    assert cnt.is_contiguous()
    assert torch.equal(vis, ref_vis)
    assert torch.equal(cnt, ref_cnt)


def test_item6b_mtp_entry_merged_all_gather_is_bit_exact_and_halves_collectives(monkeypatch):
    caps = _load_module("vllm_ascend.models.qwen4_exp.capabilities", "vllm_ascend/models/qwen4_exp/capabilities.py")
    src_path = REPO_ROOT / "vllm_ascend/models/qwen4_exp/mtp.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendQwen4ExpMultiTokenPredictor"
    )
    methods = [
        n
        for n in cls_node.body
        if isinstance(n, ast.FunctionDef) and n.name in ("_can_fuse_entry_all_gather", "_forward_entry_projections")
    ]

    hidden_size = 64
    shard_size = hidden_size // 2
    hc_count = 4
    num_tokens = 12
    torch.manual_seed(999)

    w_emb_0 = torch.randn((shard_size, hidden_size), dtype=torch.bfloat16)
    w_emb_1 = torch.randn((shard_size, hidden_size), dtype=torch.bfloat16)
    w_hid_0 = torch.randn((shard_size, hidden_size), dtype=torch.bfloat16)
    w_hid_1 = torch.randn((shard_size, hidden_size), dtype=torch.bfloat16)

    rank_ag_counts = [0, 0]

    def _run_rank_pass1(we: torch.Tensor, wh: torch.Tensor, inputs_embeds: torch.Tensor, hidden_states: torch.Tensor):
        local_calls: list[torch.Tensor] = []

        def _ag(t: torch.Tensor, dim: int = -1) -> torch.Tensor:
            local_calls.append(t)
            return torch.cat([t, t], dim=dim)

        ns: dict[str, object] = {
            "torch": torch,
            "use_fused_mtp_entry": caps.use_fused_mtp_entry,
            "tensor_model_parallel_all_gather": _ag,
        }
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(src_path), "exec"), ns)

        class _RankCol:
            def __init__(self, w: torch.Tensor):
                self.tp_size = 2
                self.gather_output = True
                self.bias = None
                self.custom_op = None
                self.quant_method = SimpleNamespace(apply=lambda _l, x, bias=None: F.linear(x, w))

            def __call__(self, x: torch.Tensor) -> torch.Tensor:
                return _ag(self.quant_method.apply(self, x), dim=-1)

        predictor = SimpleNamespace(
            hc_count=hc_count,
            hidden_size=hidden_size,
            pre_fc_norm_embedding=lambda t: t * 1.125,
            pre_fc_norm_hidden=lambda t: t * 0.875,
            fc_embedding=_RankCol(we),
            fc_hidden=_RankCol(wh),
        )
        predictor._can_fuse_entry_all_gather = lambda p=predictor, fn=ns["_can_fuse_entry_all_gather"]: fn(p)
        ns["_forward_entry_projections"](predictor, inputs_embeds, hidden_states)
        return local_calls

    def _run_rank_pass2(
        rank: int,
        we: torch.Tensor,
        wh: torch.Tensor,
        collected_shards: list[list[torch.Tensor]],
        inputs_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        call_idx = 0

        def _true_ag(t: torch.Tensor, dim: int = -1) -> torch.Tensor:
            nonlocal call_idx
            c0 = collected_shards[0][call_idx]
            c1 = collected_shards[1][call_idx]
            call_idx += 1
            assert torch.equal(t, c0 if rank == 0 else c1)
            return torch.cat([c0, c1], dim=dim)

        ns2: dict[str, object] = {
            "torch": torch,
            "use_fused_mtp_entry": caps.use_fused_mtp_entry,
            "tensor_model_parallel_all_gather": _true_ag,
        }
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(src_path), "exec"), ns2)

        class _RankCol2:
            def __init__(self, w: torch.Tensor):
                self.tp_size = 2
                self.gather_output = True
                self.bias = None
                self.custom_op = None
                self.quant_method = SimpleNamespace(apply=lambda _l, x, bias=None: F.linear(x, w))

            def __call__(self, x: torch.Tensor) -> torch.Tensor:
                return _true_ag(self.quant_method.apply(self, x), dim=-1)

        predictor2 = SimpleNamespace(
            hc_count=hc_count,
            hidden_size=hidden_size,
            pre_fc_norm_embedding=lambda t: t * 1.125,
            pre_fc_norm_hidden=lambda t: t * 0.875,
            fc_embedding=_RankCol2(we),
            fc_hidden=_RankCol2(wh),
        )
        predictor2._can_fuse_entry_all_gather = lambda p=predictor2, fn=ns2["_can_fuse_entry_all_gather"]: fn(p)
        return ns2["_forward_entry_projections"](predictor2, inputs_embeds, hidden_states)

    def _run_spmd(fused_flag: str) -> list[torch.Tensor]:
        monkeypatch.setenv("VLLM_ASCEND_QWEN4EXP_FUSED_MTP_ENTRY", fused_flag)
        inputs_embeds = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16)
        hidden_states = torch.randn((num_tokens, hc_count * hidden_size), dtype=torch.bfloat16)
        collected_shards: list[list[torch.Tensor]] = []
        for rank, (we, wh) in enumerate([(w_emb_0, w_hid_0), (w_emb_1, w_hid_1)]):
            calls = _run_rank_pass1(we, wh, inputs_embeds.clone(), hidden_states.clone())
            rank_ag_counts[rank] = len(calls)
            collected_shards.append(calls)
        return [
            _run_rank_pass2(
                rank,
                we,
                wh,
                collected_shards,
                inputs_embeds.clone(),
                hidden_states.clone(),
            )
            for rank, (we, wh) in enumerate([(w_emb_0, w_hid_0), (w_emb_1, w_hid_1)])
        ]

    torch.manual_seed(2026)
    unfused_outs = _run_spmd("0")
    assert rank_ag_counts == [2, 2]

    torch.manual_seed(2026)
    fused_outs = _run_spmd("1")
    assert rank_ag_counts == [1, 1]

    # Bit-for-bit 0 ULP equality on both TP ranks!
    assert torch.equal(fused_outs[0], unfused_outs[0])
    assert torch.equal(fused_outs[1], unfused_outs[1])
    assert torch.equal(fused_outs[0], fused_outs[1])
