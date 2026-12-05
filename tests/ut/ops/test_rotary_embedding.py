#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#


import inspect
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.rotary_embedding import (
    DynamicNTKAlphaRotaryEmbedding,
    DynamicNTKScalingRotaryEmbedding,
    Gemma4RotaryEmbedding,
    Llama3RotaryEmbedding,
    MRotaryEmbedding,
    NTKScalingRotaryEmbedding,
    RotaryEmbedding,
    YaRNScalingRotaryEmbedding,
)
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

from vllm_ascend.ops.rotary_embedding import (
    AscendDynamicNTKAlphaRotaryEmbedding,
    AscendDynamicNTKScalingRotaryEmbedding,
    AscendGemma4RotaryEmbedding,
    AscendLlama3RotaryEmbedding,
    AscendMRotaryEmbedding,
    AscendNTKScalingRotaryEmbedding,
    AscendRotaryEmbedding,
    AscendYaRNRotaryEmbedding,
    rope_forward_oot,
)

HEAD_SIZE = 64
ROTARY_DIM = 64
MAX_POS = 2048
BASE = 10000.0
DTYPE = torch.bfloat16
SEQ_LEN = 4
NUM_HEADS = 2


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("is_neox_style", [False, True])
@pytest.mark.parametrize("sections,rotary_dim", [([44, 44, 40], 256), ([11, 11, 10], 64), ([16, 24, 24], 128)])
def test_mrope_text_key_only_matches_native(dtype, is_neox_style, sections, rotary_dim):
    # Use real RoPE math without requiring the CustomOp device dispatcher.
    rope = AscendMRotaryEmbedding.__new__(AscendMRotaryEmbedding)
    torch.nn.Module.__init__(rope)
    rope.head_size = 256
    rope.rotary_dim = rotary_dim
    rope.is_neox_style = is_neox_style
    rope.mrope_section = sections
    rope.mrope_interleaved = True
    rope.apply_rotary_emb = ApplyRotaryEmb.__new__(ApplyRotaryEmb)
    torch.nn.Module.__init__(rope.apply_rotary_emb)
    rope.apply_rotary_emb.is_neox_style = is_neox_style
    rope.apply_rotary_emb.enable_fp32_compute = False
    positions = torch.tensor([0, 2, 5, 9])
    frequencies = 10000.0 ** (-torch.arange(0, rotary_dim, 2).float() / rotary_dim)
    angles = torch.outer(torch.arange(16).float(), frequencies)
    rope.cos_sin_cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(dtype=dtype)
    keys = torch.randn(4, 2 * rope.head_size, dtype=dtype)

    actual, unused_key = AscendMRotaryEmbedding.forward_oot(rope, positions, keys.clone(), None)
    expected, _ = MRotaryEmbedding.forward_native(rope, positions, keys.clone(), keys.clone())

    assert unused_key is None
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _make_tensors(seq_len=SEQ_LEN, num_heads=NUM_HEADS, head_size=HEAD_SIZE):
    positions = torch.arange(seq_len, dtype=torch.long)
    query = torch.randn(seq_len, num_heads * head_size)
    key = torch.randn(seq_len, num_heads * head_size)
    return positions, query, key


def check_parent_init_signature_has_not_changed(parent_func, child_func, allowed_child_extra=()):
    parent_sig = inspect.signature(parent_func)
    parent_params = set(parent_sig.parameters) - {"self"}

    child_sig = inspect.signature(child_func)
    child_params = set(child_sig.parameters) - {"self"}

    added = parent_params - child_params
    # The child may intentionally keep extra parameters, e.g. the Ascend YaRN
    # subclass carries both the legacy and the new mscale parameter sets.
    removed = (child_params - parent_params) - set(allowed_child_extra)

    assert not added, (
        f"{parent_func.__name__} added new parameter(s): {added}. "
        f"Check whether {child_func.__name__} needs to forward them."
    )
    assert not removed, (
        f"{parent_func.__name__} removed parameter(s): {removed}. "
        f"Check whether {child_func.__name__} needs to forward them."
    )


class TestRopeForwardOOT:
    @patch("vllm_ascend.ops.rotary_embedding.rope_forward_triton", create=True)
    def test_fp8_dispatch_preserves_index_head_inference(self, mock_rope_triton):
        positions = torch.arange(SEQ_LEN, dtype=torch.long)
        query = torch.empty(SEQ_LEN, 2 * 96, dtype=torch.bfloat16)
        key = torch.empty(SEQ_LEN, 96, dtype=torch.bfloat16)
        cos_sin_cache = torch.empty(MAX_POS, ROTARY_DIM, dtype=torch.bfloat16)
        query_fp8 = torch.empty(SEQ_LEN, 2, 96, dtype=torch.float8_e4m3fn)
        key_fp8 = torch.empty(SEQ_LEN, 1, 96, dtype=torch.float8_e4m3fn)
        mock_rope_triton.return_value = query_fp8, key_fp8

        with patch("vllm_ascend.ops.rotary_embedding.HAS_TRITON", True):
            query_out, key_out = rope_forward_oot(
                positions,
                query,
                key,
                cos_sin_cache,
                HEAD_SIZE,
                ROTARY_DIM,
                True,
                out_dtype=torch.float8_e4m3fn,
            )

        query_arg, key_arg = mock_rope_triton.call_args.args
        assert query_arg.shape == (SEQ_LEN, 2, 96)
        assert key_arg.shape == (SEQ_LEN, 1, 96)
        kwargs = mock_rope_triton.call_args.kwargs
        assert kwargs["cos_sin_cache"] is cos_sin_cache
        assert kwargs["positions"] is positions
        assert kwargs["rope_dim"] == ROTARY_DIM
        assert kwargs["is_neox_style"] is True
        assert kwargs["out_dtype"] == torch.float8_e4m3fn
        assert query_out.shape == query.shape
        assert key_out.shape == key.shape
        assert query_out.dtype == torch.float8_e4m3fn
        assert key_out.dtype == torch.float8_e4m3fn

    @patch("vllm_ascend.ops.rotary_embedding.rope_forward_triton", create=True)
    def test_fp8_empty_tokens_returns_empty_fp8_tensors(self, mock_rope_triton):
        fp8_dtype = torch.float8_e4m3fn
        positions = torch.empty(0, dtype=torch.long)
        query = torch.empty(0, 2 * HEAD_SIZE, dtype=torch.bfloat16)
        key = torch.empty(0, HEAD_SIZE, dtype=torch.bfloat16)
        cos_sin_cache = torch.empty(MAX_POS, ROTARY_DIM, dtype=torch.bfloat16)

        with patch("vllm_ascend.ops.rotary_embedding.HAS_TRITON", True):
            q_out, k_out = rope_forward_oot(
                positions,
                query,
                key,
                cos_sin_cache,
                HEAD_SIZE,
                ROTARY_DIM,
                True,
                out_dtype=fp8_dtype,
            )

        mock_rope_triton.assert_not_called()
        assert q_out.shape == query.shape
        assert k_out.shape == key.shape
        assert q_out.dtype == fp8_dtype
        assert k_out.dtype == fp8_dtype

    def test_fp8_zero_width_key_raises_value_error(self):
        positions = torch.arange(SEQ_LEN, dtype=torch.long)
        query = torch.empty(SEQ_LEN, 96, dtype=torch.bfloat16)
        key = torch.empty(SEQ_LEN, 0, dtype=torch.bfloat16)
        cos_sin_cache = torch.empty(MAX_POS, ROTARY_DIM, dtype=torch.bfloat16)

        with (
            patch("vllm_ascend.ops.rotary_embedding.HAS_TRITON", True),
            pytest.raises(ValueError, match="Cannot infer the FP8 RoPE head size"),
        ):
            rope_forward_oot(
                positions,
                query,
                key,
                cos_sin_cache,
                HEAD_SIZE,
                ROTARY_DIM,
                True,
                out_dtype=torch.float8_e4m3fn,
            )


class TestAscendMRotaryEmbedding:
    def _make_emb(self, mrope_section):
        emb = AscendMRotaryEmbedding.__new__(AscendMRotaryEmbedding)
        emb.head_size = HEAD_SIZE
        emb.mrope_section = mrope_section
        emb.mrope_interleaved = False
        emb.is_neox_style = True
        emb.cos_sin_cache = torch.empty(MAX_POS, ROTARY_DIM, dtype=torch.float32)
        return emb

    @patch("vllm_ascend.ops.rotary_embedding.HAS_TRITON", False)
    @patch("torch_npu.npu_mrope", create=True)
    def test_npu_mrope_output_is_copied_back_to_input_buffers(self, mock_npu_mrope):
        """Caller-facing query/key buffers must hold the rotated values."""
        emb = self._make_emb([16, 24, 24])
        positions = torch.arange(SEQ_LEN, dtype=torch.long)
        query = torch.zeros(SEQ_LEN, NUM_HEADS * HEAD_SIZE, dtype=torch.float32)
        key = torch.zeros(SEQ_LEN, NUM_HEADS * HEAD_SIZE, dtype=torch.float32)
        rotated_q = torch.full_like(query, 3.0)
        rotated_k = torch.full_like(key, 5.0)
        mock_npu_mrope.return_value = rotated_q, rotated_k

        query_out, key_out = emb.forward_oot(positions, query, key)

        assert query_out is query
        assert key_out is key
        torch.testing.assert_close(query, rotated_q)
        torch.testing.assert_close(key, rotated_k)

    @patch("vllm_ascend.ops.rotary_embedding.HAS_TRITON", False)
    def test_super_forward_oot_output_is_copied_back_to_input_buffers(self):
        """Non-[16,24,24] MRoPE (e.g. Qwen3.8) must still copy back into inputs."""
        emb = self._make_emb([11, 11, 10])
        positions = torch.arange(SEQ_LEN, dtype=torch.long)
        query = torch.zeros(SEQ_LEN, NUM_HEADS * HEAD_SIZE, dtype=torch.float32)
        key = torch.zeros(SEQ_LEN, NUM_HEADS * HEAD_SIZE, dtype=torch.float32)
        rotated_q = torch.full_like(query, 3.0)
        rotated_k = torch.full_like(key, 5.0)

        with patch.object(
            AscendMRotaryEmbedding.__bases__[0],
            "forward_oot",
            create=True,
            return_value=(rotated_q, rotated_k),
        ) as mock_super_forward_oot:
            query_out, key_out = emb.forward_oot(positions, query, key)

        mock_super_forward_oot.assert_called_once()
        assert query_out is query
        assert key_out is key
        torch.testing.assert_close(query, rotated_q)
        torch.testing.assert_close(key, rotated_k)


@pytest.fixture(autouse=True)
def patch_init_side_effects():
    """
    Suppress all side-effects that fire during __init__ so every test starts
    from a clean, predictable state without needing real NPU ops or vLLM
    global config.
    """
    with (
        patch("vllm_ascend.ops.rotary_embedding._record_cos_sin_cache"),
        patch("vllm_ascend.ops.rotary_embedding._record_cos_and_sin_cache_interleaved"),
        patch("vllm_ascend.ops.rotary_embedding.get_current_vllm_config") as mock_cfg,
    ):
        # Default: speculative_config is None → use_mtp = False
        mock_cfg.return_value.speculative_config = None
        yield mock_cfg


@pytest.fixture()
def make_embedding(patch_init_side_effects):
    """Factory that creates an AscendRotaryEmbedding with controllable use_mtp."""

    def _factory(use_mtp: bool = False, is_neox_style: bool = True):
        spec_cfg = MagicMock(method="mtp") if use_mtp else None
        patch_init_side_effects.return_value.speculative_config = spec_cfg

        with patch("vllm_ascend.ops.rotary_embedding.RotaryEmbedding.__init__") as mock_parent_init:
            mock_parent_init.return_value = None
            from vllm_ascend.ops.rotary_embedding import AscendRotaryEmbedding

            emb = AscendRotaryEmbedding.__new__(AscendRotaryEmbedding)
            # Manually set attrs that the real parent would set
            emb.head_size = HEAD_SIZE
            emb.rotary_dim = ROTARY_DIM
            emb.is_neox_style = is_neox_style
            emb.cos_sin_cache = torch.zeros(MAX_POS, ROTARY_DIM)
            # Call __init__ to exercise our code path
            AscendRotaryEmbedding.__init__(emb, HEAD_SIZE, ROTARY_DIM, MAX_POS, BASE, is_neox_style, DTYPE)
        return emb

    return _factory


@pytest.fixture()
def make_yarn_embedding(patch_init_side_effects):
    """
    Factory for AscendYaRNRotaryEmbedding with parent __init__ suppressed.
    patch_init_side_effects is the same autouse fixture as before.
    """

    def _factory(is_neox_style: bool = True):
        with patch("vllm_ascend.ops.rotary_embedding.YaRNScalingRotaryEmbedding.__init__") as mock_parent_init:
            mock_parent_init.return_value = None
            from vllm_ascend.ops.rotary_embedding import AscendYaRNRotaryEmbedding

            emb = AscendYaRNRotaryEmbedding.__new__(AscendYaRNRotaryEmbedding)
            emb.head_size = HEAD_SIZE
            emb.rotary_dim = ROTARY_DIM
            emb.is_neox_style = is_neox_style
            emb.cos_sin_cache = torch.zeros(MAX_POS, ROTARY_DIM)
            AscendYaRNRotaryEmbedding.__init__(
                emb,
                head_size=HEAD_SIZE,
                rotary_dim=ROTARY_DIM,
                max_position_embeddings=MAX_POS,
                base=BASE,
                is_neox_style=is_neox_style,
                scaling_factor=1.0,
                dtype=DTYPE,
            )
        return emb

    return _factory


@pytest.fixture()
def make_gemma4_embedding(patch_init_side_effects):
    """Factory for AscendGemma4RotaryEmbedding with parent __init__ suppressed."""

    def _factory(use_mtp: bool = False, is_neox_style: bool = True):
        spec_cfg = MagicMock(method="mtp") if use_mtp else None
        patch_init_side_effects.return_value.speculative_config = spec_cfg

        with patch("vllm_ascend.ops.rotary_embedding.Gemma4RotaryEmbedding.__init__") as mock_parent_init:
            mock_parent_init.return_value = None
            emb = AscendGemma4RotaryEmbedding.__new__(AscendGemma4RotaryEmbedding)
            # Gemma4RotaryEmbedding always hands the base class rotary_dim=head_size
            emb.head_size = HEAD_SIZE
            emb.rotary_dim = HEAD_SIZE
            emb.is_neox_style = is_neox_style
            emb.cos_sin_cache = torch.zeros(MAX_POS, HEAD_SIZE)
            AscendGemma4RotaryEmbedding.__init__(emb, HEAD_SIZE, ROTARY_DIM, MAX_POS, BASE, is_neox_style, DTYPE)
        return emb

    return _factory


class TestAscendEmbeddingForwardOOT:
    @patch("torch.ops.vllm.npu_rotary_embedding")
    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    def test_basic_call_delegates_to_npu_op(self, mock_get_forward_context, mock_npu_op, make_embedding):
        """forward_oot always calls npu_rotary_embedding and returns its result."""
        mock_get_forward_context.return_value = MagicMock()
        mock_get_forward_context.return_value.is_draft_model = False
        expected_output = (torch.randn(SEQ_LEN, NUM_HEADS * HEAD_SIZE),) * 2
        mock_npu_op.return_value = expected_output

        emb = make_embedding()
        positions, query, key = _make_tensors()

        result = emb.forward_oot(positions, query, key)

        mock_npu_op.assert_called_once_with(
            positions,
            query,
            key,
            emb.cos_sin_cache,
            HEAD_SIZE,
            ROTARY_DIM,
            emb.is_neox_style,
        )
        assert result is expected_output

    @patch("vllm_ascend.ops.rotary_embedding.is_forward_context_available", return_value=False)
    @patch("vllm_ascend.ops.rotary_embedding.rope_forward_oot")
    def test_q_only_uses_throwaway_key(self, mock_rope, _mock_is_ctx, make_embedding):
        """key=None (Gemma4 MTP Q-only RoPE) routes to rope_forward_oot with a
        throwaway key buffer and returns (rotated_query, None)."""
        emb = make_embedding()
        positions, query, _ = _make_tensors()
        expected_query = torch.randn_like(query)
        mock_rope.return_value = expected_query, torch.empty_like(query)
        with patch("vllm_ascend.ops.rotary_embedding.HAS_TRITON", False):
            result = emb.forward_oot(positions, query, None)
        assert result[0] is expected_query
        assert result[1] is None
        dummy_key = mock_rope.call_args.args[2]
        assert dummy_key.shape == (query.shape[0], HEAD_SIZE)
        assert dummy_key.dtype == query.dtype
        assert dummy_key.device == query.device

    @patch("torch.ops.vllm.npu_rotary_embedding")
    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    def test_fp8_output_delegates_to_npu_op(self, mock_get_forward_context, mock_npu_op, make_embedding):
        """The public OOT custom op owns FP8 backend dispatch."""
        mock_get_forward_context.return_value = MagicMock()
        mock_get_forward_context.return_value.is_draft_model = False
        expected_output = (torch.empty(SEQ_LEN, NUM_HEADS * HEAD_SIZE, dtype=torch.float8_e4m3fn),) * 2
        mock_npu_op.return_value = expected_output

        emb = make_embedding()
        positions, query, key = _make_tensors()

        result = emb.forward_oot(positions, query, key, out_dtype=torch.float8_e4m3fn)

        mock_npu_op.assert_called_once_with(
            positions,
            query,
            key,
            emb.cos_sin_cache,
            HEAD_SIZE,
            ROTARY_DIM,
            emb.is_neox_style,
            out_dtype=torch.float8_e4m3fn,
        )
        assert result is expected_output

    @pytest.mark.parametrize("with_key", [True, False])
    @patch("vllm_ascend.ops.rotary_embedding.rope_forward_oot")
    @patch("torch.ops.vllm.npu_rotary_embedding")
    def test_offsets_raises_not_implemented(self, mock_npu_op, mock_rope, with_key, make_embedding):
        emb = make_embedding()
        positions, query, key = _make_tensors()
        offsets = torch.zeros_like(positions)

        with pytest.raises(NotImplementedError, match="Batched rotary embedding"):
            emb.forward_oot(positions, query, key if with_key else None, offsets=offsets)

        mock_npu_op.assert_not_called()
        mock_rope.assert_not_called()

    @patch("vllm_ascend.ops.rotary_embedding.is_forward_context_available", return_value=False)
    @patch("vllm_ascend.ops.rotary_embedding.rope_forward_oot")
    def test_q_only_fp8_out_dtype_raises_value_error(self, mock_rope, _mock_is_ctx, make_embedding):
        emb = make_embedding()
        positions, query, _ = _make_tensors()

        with pytest.raises(ValueError, match="float8_e4m3fn RoPE output requires a key tensor"):
            emb.forward_oot(positions, query, None, out_dtype=torch.float8_e4m3fn)

        mock_rope.assert_not_called()

    @patch("vllm_ascend.ops.rotary_embedding.is_forward_context_available", return_value=False)
    @patch("vllm_ascend.ops.rotary_embedding.rope_forward_oot")
    def test_q_only_unsupported_out_dtype_raises_not_implemented(self, mock_rope, _mock_is_ctx, make_embedding):
        emb = make_embedding()
        positions, query, _ = _make_tensors()

        with pytest.raises(NotImplementedError, match="Unsupported RoPE output dtype"):
            emb.forward_oot(positions, query, None, out_dtype=torch.float16)

        mock_rope.assert_not_called()

    @patch("torch.ops.vllm.npu_rotary_embedding")
    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    def test_neox_style_override_true(self, mock_get_forward_context, mock_npu_op, make_embedding):
        """is_neox_style_override=True wins over self.is_neox_style=False."""
        mock_get_forward_context.return_value = MagicMock()
        mock_get_forward_context.return_value.is_draft_model = False
        mock_npu_op.return_value = MagicMock()

        emb = make_embedding(is_neox_style=False)
        positions, query, key = _make_tensors()

        emb.forward_oot(positions, query, key, is_neox_style_override=True)

        _, kwargs = mock_npu_op.call_args
        # Verify the override was forwarded correctly
        assert mock_npu_op.call_args[0][-1] is True  # last positional arg = is_neox_style

    @patch("torch.ops.vllm.npu_rotary_embedding")
    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    def test_neox_style_override_false(self, mock_get_forward_context, mock_npu_op, make_embedding):
        """is_neox_style_override=False wins over self.is_neox_style=True."""
        mock_get_forward_context.return_value = MagicMock()
        mock_get_forward_context.return_value.is_draft_model = False
        mock_npu_op.return_value = MagicMock()

        emb = make_embedding(is_neox_style=True)
        positions, query, key = _make_tensors()

        emb.forward_oot(positions, query, key, is_neox_style_override=False)

        assert mock_npu_op.call_args[0][-1] is False

    @patch("torch.ops.vllm.npu_rotary_embedding")
    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    def test_neox_style_override_none_uses_self(self, mock_get_forward_context, mock_npu_op, make_embedding):
        """When override is None, self.is_neox_style is used unchanged."""
        mock_get_forward_context.return_value = MagicMock()
        mock_get_forward_context.return_value.is_draft_model = False
        mock_npu_op.return_value = MagicMock()

        emb = make_embedding(is_neox_style=True)
        positions, query, key = _make_tensors()

        emb.forward_oot(positions, query, key, is_neox_style_override=None)

        assert mock_npu_op.call_args[0][-1] is True

    def test_parent_init_signature_has_not_changed(self):
        """
        Fail loudly if RotaryEmbedding.__init__ adds, removes, or
        renames parameters, so a developer knows to update AscendRotaryEmbedding
        accordingly.
        """
        check_parent_init_signature_has_not_changed(RotaryEmbedding.__init__, AscendRotaryEmbedding.__init__)


class TestAscendMRotaryEmbeddingForwardTriton:
    @pytest.mark.parametrize("is_neox_style", [True, False])
    @patch("vllm_ascend.ops.rotary_embedding.triton_mrope", create=True)
    def test_forwards_is_neox_style(self, mock_mrope, is_neox_style):
        emb = AscendMRotaryEmbedding.__new__(AscendMRotaryEmbedding)
        emb.head_size = HEAD_SIZE
        emb.rotary_dim = ROTARY_DIM
        emb.mrope_section = [11, 11, 10]
        emb.mrope_interleaved = True
        emb.is_neox_style = is_neox_style
        emb.cos_sin_cache = torch.zeros(MAX_POS, ROTARY_DIM * 2)
        emb._match_cos_sin_cache_dtype = MagicMock()

        positions = torch.arange(SEQ_LEN, dtype=torch.long).repeat(3, 1)
        query = torch.randn(SEQ_LEN, NUM_HEADS * HEAD_SIZE)
        key = torch.randn(SEQ_LEN, HEAD_SIZE)
        mock_mrope.return_value = query, key

        query_out, key_out = emb.forward_triton(positions, query, key)

        mock_mrope.assert_called_once_with(
            query,
            key,
            emb.cos,
            emb.sin,
            emb.mrope_section,
            emb.head_size,
            emb.rotary_dim,
            emb.mrope_interleaved,
            is_neox_style,
        )
        assert query_out.shape == query.shape
        assert key_out.shape == key.shape


class TestAscendMRotaryEmbeddingForwardOOT:
    @staticmethod
    def _build_mrope(mrope_section=None):
        emb = AscendMRotaryEmbedding.__new__(AscendMRotaryEmbedding)
        emb.mrope_interleaved = False
        emb.mrope_section = mrope_section if mrope_section is not None else [16, 24, 24]
        emb.is_neox_style = True
        emb.head_size = HEAD_SIZE
        emb.cos_sin_cache = torch.zeros(MAX_POS, HEAD_SIZE, dtype=torch.float32)
        return emb

    @pytest.mark.parametrize("positions_dtype", [torch.int32, torch.int64])
    @patch("torch_npu.npu_mrope", create=True)
    def test_npu_mrope_receives_contiguous_int64_positions(self, mock_npu_mrope, positions_dtype):
        """forward_oot must normalize positions to contiguous int64 before
        calling npu_mrope, so the spec-decode int32 path works and the
        already-int64 path is a no-op."""
        emb = self._build_mrope()
        positions = torch.arange(SEQ_LEN, dtype=positions_dtype).repeat(3, 1)
        query = torch.randn(SEQ_LEN, NUM_HEADS * HEAD_SIZE)
        key = torch.randn(SEQ_LEN, HEAD_SIZE)
        mock_npu_mrope.return_value = query, key

        query_out, key_out = emb.forward_oot(positions, query, key)

        mock_npu_mrope.assert_called_once()
        positions_arg = mock_npu_mrope.call_args.args[0]
        assert positions_arg.dtype == torch.int64
        assert positions_arg.is_contiguous()
        assert positions_arg.device == positions.device
        torch.testing.assert_close(positions_arg, positions.to(torch.int64))
        assert query_out is query
        assert key_out is key

    @pytest.mark.parametrize("mrope_section", [[16, 24, 24], [8, 12, 12]])
    @patch("vllm_ascend.ops.rotary_embedding.HAS_TRITON", False)
    @patch("torch_npu.npu_mrope", create=True)
    def test_whitelisted_sections_use_npu_mrope(self, mock_npu_mrope, mrope_section):
        """Qwen2.5-VL uses [16, 24, 24] and MinerU2.5 (Qwen2-VL) uses
        [8, 12, 12]; both must take the fused npu_mrope path instead of the
        decomposed base-class fallback."""
        emb = self._build_mrope(mrope_section)
        positions = torch.arange(SEQ_LEN, dtype=torch.long).repeat(3, 1)
        query = torch.randn(SEQ_LEN, NUM_HEADS * HEAD_SIZE)
        key = torch.randn(SEQ_LEN, HEAD_SIZE)
        mock_npu_mrope.return_value = query, key

        query_out, key_out = emb.forward_oot(positions, query, key)

        mock_npu_mrope.assert_called_once()
        assert mock_npu_mrope.call_args.kwargs["mrope_section"] == mrope_section
        assert mock_npu_mrope.call_args.kwargs["rotary_mode"] == "half"
        assert query_out is query
        assert key_out is key

    @patch("vllm_ascend.ops.rotary_embedding.HAS_TRITON", False)
    @patch("torch_npu.npu_mrope", create=True)
    def test_1d_positions_degrade_to_standard_rope_section(self, mock_npu_mrope):
        """1D positions are not multimodal: the section degrades to
        [0, 0, 0] so npu_mrope runs in standard RoPE mode."""
        emb = self._build_mrope([8, 12, 12])
        positions = torch.arange(SEQ_LEN, dtype=torch.long)
        query = torch.randn(SEQ_LEN, NUM_HEADS * HEAD_SIZE)
        key = torch.randn(SEQ_LEN, HEAD_SIZE)
        mock_npu_mrope.return_value = query, key

        emb.forward_oot(positions, query, key)

        mock_npu_mrope.assert_called_once()
        assert mock_npu_mrope.call_args.kwargs["mrope_section"] == [0, 0, 0]

    @patch("vllm_ascend.ops.rotary_embedding.HAS_TRITON", False)
    @patch("torch_npu.npu_mrope", create=True)
    def test_cos_sin_cache_dtype_follows_query(self, mock_npu_mrope):
        """The cache is converted to the query dtype before npu_mrope, and
        the converted cache is what the operator receives."""
        emb = self._build_mrope([8, 12, 12])
        positions = torch.arange(SEQ_LEN, dtype=torch.long).repeat(3, 1)
        query = torch.randn(SEQ_LEN, NUM_HEADS * HEAD_SIZE, dtype=torch.float16)
        key = torch.randn(SEQ_LEN, HEAD_SIZE, dtype=torch.float16)
        mock_npu_mrope.return_value = query, key

        emb.forward_oot(positions, query, key)

        assert emb.cos_sin_cache.dtype == torch.float16
        cache_arg = mock_npu_mrope.call_args.args[3]
        assert cache_arg.dtype == torch.float16


class TestAscendYaRNRotaryEmbeddingForwardOOT:
    @patch("vllm_ascend.ops.rotary_embedding.AscendRotaryEmbedding.forward_oot")
    def test_delegates_to_ascend_rotary_forward_oot(self, mock_delegate, make_yarn_embedding):
        """forward_oot must delegate to AscendRotaryEmbedding.forward_oot."""
        expected = MagicMock()
        mock_delegate.return_value = expected

        emb = make_yarn_embedding()
        positions, query, key = _make_tensors()

        result = emb.forward_oot(positions, query, key)

        mock_delegate.assert_called_once_with(emb, positions, query, key, None, None, None)
        assert result is expected

    @patch("vllm_ascend.ops.rotary_embedding.AscendRotaryEmbedding.forward_oot")
    def test_return_value_passed_through(self, mock_delegate, make_yarn_embedding):
        """Return value from the delegate is returned unchanged."""
        sentinel = (torch.randn(SEQ_LEN, HEAD_SIZE), torch.randn(SEQ_LEN, HEAD_SIZE))
        mock_delegate.return_value = sentinel

        emb = make_yarn_embedding()
        positions, query, key = _make_tensors()

        result = emb.forward_oot(positions, query, key)

        assert result is sentinel

    @pytest.mark.parametrize("override", [True, False])
    @patch("vllm_ascend.ops.rotary_embedding.AscendRotaryEmbedding.forward_oot")
    def test_is_neox_style_override_forwarded(self, mock_delegate, override, make_yarn_embedding):
        """is_neox_style_override must be forwarded verbatim, both True and False."""
        mock_delegate.return_value = MagicMock()

        emb = make_yarn_embedding()
        positions, query, key = _make_tensors()

        emb.forward_oot(positions, query, key, is_neox_style_override=override)

        _, call_args, _ = mock_delegate.mock_calls[0]
        assert call_args[5] is override  # 6th positional arg

    @patch("vllm_ascend.ops.rotary_embedding.AscendRotaryEmbedding.forward_oot")
    def test_all_args_forwarded_together(self, mock_delegate, make_yarn_embedding):
        """Smoke test: all args passed simultaneously are all forwarded correctly."""
        mock_delegate.return_value = MagicMock()

        emb = make_yarn_embedding()
        positions, query, key = _make_tensors()
        offsets = torch.ones(SEQ_LEN, dtype=torch.long)

        emb.forward_oot(positions, query, key, offsets=offsets, is_neox_style_override=False)

        mock_delegate.assert_called_once_with(emb, positions, query, key, offsets, False, None)

    def test_parent_init_signature_has_not_changed(self):
        """
        Fail loudly if YaRNScalingRotaryEmbedding.__init__ adds, removes, or
        renames parameters, so a developer knows to update AscendYaRNRotaryEmbedding
        accordingly.
        """
        check_parent_init_signature_has_not_changed(
            YaRNScalingRotaryEmbedding.__init__,
            AscendYaRNRotaryEmbedding.__init__,
            # vLLM main (#56446) replaced the legacy YaRN mscale parameters;
            # the Ascend subclass keeps forwarding both sets.
            allowed_child_extra={"extrapolation_factor", "attn_factor", "apply_yarn_scaling"},
        )


class TestAscendGemma4RotaryEmbedding:
    @patch("vllm_ascend.ops.rotary_embedding.AscendRotaryEmbedding.forward_oot")
    def test_delegates_to_ascend_rotary_forward_oot(self, mock_delegate, make_gemma4_embedding):
        """forward_oot must delegate to AscendRotaryEmbedding.forward_oot and return its result."""
        expected = MagicMock()
        mock_delegate.return_value = expected

        emb = make_gemma4_embedding()
        positions, query, key = _make_tensors()

        result = emb.forward_oot(positions, query, key)

        mock_delegate.assert_called_once_with(emb, positions, query, key, None, None, None)
        assert result is expected

    @patch("vllm_ascend.ops.rotary_embedding.AscendRotaryEmbedding.forward_oot")
    def test_all_args_forwarded_together(self, mock_delegate, make_gemma4_embedding):
        mock_delegate.return_value = MagicMock()

        emb = make_gemma4_embedding()
        positions, query, key = _make_tensors()
        offsets = torch.ones(SEQ_LEN, dtype=torch.long)

        emb.forward_oot(
            positions, query, key, offsets=offsets, is_neox_style_override=False, out_dtype=torch.float8_e4m3fn
        )

        mock_delegate.assert_called_once_with(emb, positions, query, key, offsets, False, torch.float8_e4m3fn)

    @patch("vllm_ascend.ops.rotary_embedding.AscendRotaryEmbedding.forward_oot")
    def test_q_only_call_forwards_none_key(self, mock_delegate, make_gemma4_embedding):
        """KV-shared Gemma4 layers rotate q alone, passing key=None."""
        mock_delegate.return_value = MagicMock()

        emb = make_gemma4_embedding()
        positions, query, _ = _make_tensors()

        emb.forward_oot(positions, query, None)

        mock_delegate.assert_called_once_with(emb, positions, query, None, None, None, None)

    @pytest.mark.parametrize("use_mtp", [True, False])
    def test_sets_use_mtp_read_by_the_delegate(self, use_mtp, make_gemma4_embedding):
        """AscendRotaryEmbedding.forward_oot reads self.use_mtp, so __init__ must set it."""
        emb = make_gemma4_embedding(use_mtp=use_mtp)

        assert bool(emb.use_mtp) is use_mtp

    def test_upstream_class_builds_override_with_proportional_cache(self):
        """Gemma4RotaryEmbedding resolves to the Ascend override and keeps Gemma4's cos/sin cache.

        The override exists so that the zero-padded inverse frequencies of
        proportional RoPE still build the cache: the non-rotated pairs hold
        cos=1 and sin=0, so a full-width rotation leaves them unchanged. The
        fused q/k/v norm + RoPE kernel relies on that full-width cache.
        """
        partial_rotary_dim = HEAD_SIZE // 4
        rope_angles = partial_rotary_dim // 2
        vllm_config = MagicMock()
        vllm_config.compilation_config.custom_ops = ["all"]

        with set_current_vllm_config(vllm_config):
            emb = Gemma4RotaryEmbedding(HEAD_SIZE, partial_rotary_dim, MAX_POS, BASE, True, DTYPE)

        assert isinstance(emb, AscendGemma4RotaryEmbedding)
        assert emb.rotary_dim == HEAD_SIZE
        assert emb.cos_sin_cache.shape == (MAX_POS, HEAD_SIZE)
        cos, sin = emb.cos_sin_cache.chunk(2, dim=-1)
        torch.testing.assert_close(cos[:, rope_angles:], torch.ones_like(cos[:, rope_angles:]))
        torch.testing.assert_close(sin[:, rope_angles:], torch.zeros_like(sin[:, rope_angles:]))

    def test_parent_init_signature_has_not_changed(self):
        """
        Fail loudly if Gemma4RotaryEmbedding.__init__ adds, removes, or renames
        parameters, so a developer knows to update AscendGemma4RotaryEmbedding
        accordingly.
        """
        check_parent_init_signature_has_not_changed(
            Gemma4RotaryEmbedding.__init__, AscendGemma4RotaryEmbedding.__init__
        )


class TestAscendMRotaryEmbeddingRotaryMode:
    """The npu_mrope branch must pick rotary_mode from is_neox_style.

    NeoX-style models rotate split-half pairs and need "half"; GPT-J style
    models (e.g. GLM-OCR/GLM-4V) rotate even/odd pairs and need "interleave".
    """

    @staticmethod
    def _build_mrope(is_neox_style: bool) -> AscendMRotaryEmbedding:
        emb = AscendMRotaryEmbedding.__new__(AscendMRotaryEmbedding)
        emb.mrope_interleaved = False  # bypass the Triton path
        emb.mrope_section = [16, 24, 24]  # required to reach the npu_mrope branch
        emb.is_neox_style = is_neox_style
        emb.head_size = HEAD_SIZE
        emb.cos_sin_cache = torch.zeros(MAX_POS, HEAD_SIZE, dtype=torch.float32)
        return emb

    @pytest.mark.parametrize("is_neox_style, expected_mode", [(True, "half"), (False, "interleave")])
    @patch("torch_npu.npu_mrope", create=True)
    def test_rotary_mode_follows_is_neox_style(self, mock_npu_mrope, is_neox_style, expected_mode):
        emb = self._build_mrope(is_neox_style)
        # 2D positions with a non-None key selects the npu_mrope branch rather
        # than the DFlash, Triton, or fallback paths.
        positions = torch.arange(SEQ_LEN, dtype=torch.int64).repeat(3, 1)
        query = torch.randn(SEQ_LEN, NUM_HEADS * HEAD_SIZE)
        key = torch.randn(SEQ_LEN, HEAD_SIZE)
        mock_npu_mrope.return_value = query, key

        emb.forward_oot(positions, query, key)

        mock_npu_mrope.assert_called_once()
        assert mock_npu_mrope.call_args.kwargs["rotary_mode"] == expected_mode


# Scaled RoPE variants that differ from the base class only in how the cos/sin
# table is built, and are therefore routed to the NPU kernel through
# `_AscendScaledRopeMixin`. Each entry carries the extra `__init__` arguments
# that variant takes on top of the shared ones.
SCALED_ROPE_VARIANTS = [
    pytest.param(
        AscendDynamicNTKScalingRotaryEmbedding,
        DynamicNTKScalingRotaryEmbedding,
        {"max_trained_positions": MAX_POS, "scaling_factor": 2.0},
        id="dynamic-factor",
    ),
    pytest.param(
        AscendDynamicNTKAlphaRotaryEmbedding,
        DynamicNTKAlphaRotaryEmbedding,
        {"scaling_alpha": 2.0},
        id="dynamic-alpha",
    ),
    pytest.param(
        AscendNTKScalingRotaryEmbedding,
        NTKScalingRotaryEmbedding,
        {"scaling_factor": 2.0},
        id="ntk",
    ),
    pytest.param(
        AscendLlama3RotaryEmbedding,
        Llama3RotaryEmbedding,
        {
            "scaling_factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "orig_max_position": MAX_POS // 2,
        },
        id="llama3",
    ),
]


def _build_scaled_rope(ascend_cls, upstream_cls, extra_kwargs, use_mtp=False, is_neox_style=True):
    """Instantiate an Ascend scaled-rope subclass with the parent init suppressed."""
    with patch(f"vllm_ascend.ops.rotary_embedding.{upstream_cls.__name__}.__init__") as mock_parent_init:
        mock_parent_init.return_value = None
        emb = ascend_cls.__new__(ascend_cls)
        emb.head_size = HEAD_SIZE
        emb.rotary_dim = ROTARY_DIM
        emb.is_neox_style = is_neox_style
        emb.cos_sin_cache = torch.zeros(MAX_POS, ROTARY_DIM)
        ascend_cls.__init__(
            emb,
            head_size=HEAD_SIZE,
            rotary_dim=ROTARY_DIM,
            max_position_embeddings=MAX_POS,
            base=BASE,
            is_neox_style=is_neox_style,
            dtype=DTYPE,
            **extra_kwargs,
        )
    return emb


@pytest.mark.parametrize("ascend_cls, upstream_cls, extra_kwargs", SCALED_ROPE_VARIANTS)
class TestAscendScaledRopeVariants:
    """Scaled RoPE variants must reach the NPU rope kernel.

    `CustomOp.__new__` resolves the out-of-tree replacement by class name, so a
    variant missing from `REGISTERED_ASCEND_OPS` silently keeps running
    `forward_native` on the NPU, with nothing in the log to say so. InternLM2
    declares `rope_scaling.type=dynamic` with a `factor`, Hunyuan declares one
    with an `alpha`, and the `ntk` and `llama3` types reach the same code path.
    """

    @staticmethod
    def _vllm_config():
        vllm_config = MagicMock()
        vllm_config.compilation_config.custom_ops = ["all"]
        return vllm_config

    def test_resolves_to_ascend_override(self, ascend_cls, upstream_cls, extra_kwargs):
        """Constructing the upstream class must hand back the Ascend one."""
        with set_current_vllm_config(self._vllm_config()):
            emb = upstream_cls(
                head_size=HEAD_SIZE,
                rotary_dim=ROTARY_DIM,
                max_position_embeddings=MAX_POS,
                base=BASE,
                is_neox_style=True,
                dtype=DTYPE,
                **extra_kwargs,
            )

        assert isinstance(emb, ascend_cls)

    def test_cache_construction_is_inherited(self, ascend_cls, upstream_cls, extra_kwargs):
        """Only the forward may be overridden; the cache must stay upstream's.

        Each variant folds its correction into the base or the inverse
        frequencies once, inside `_compute_cos_sin_cache`. Overriding that hook
        in the Ascend subclass would change the table itself rather than just
        the kernel that reads it.
        """
        assert ascend_cls._compute_cos_sin_cache is upstream_cls._compute_cos_sin_cache, (
            f"{ascend_cls.__name__} overrides _compute_cos_sin_cache; the Ascend subclass must only swap the forward."
        )

    @pytest.mark.parametrize("use_mtp", [True, False])
    def test_sets_use_mtp_read_by_the_delegate(self, ascend_cls, upstream_cls, extra_kwargs, use_mtp, request):
        """AscendRotaryEmbedding.forward_oot reads self.use_mtp, so __init__ must set it."""
        request.getfixturevalue("patch_init_side_effects").return_value.speculative_config = (
            MagicMock(method="mtp") if use_mtp else None
        )
        emb = _build_scaled_rope(ascend_cls, upstream_cls, extra_kwargs)

        assert bool(emb.use_mtp) is use_mtp

    @patch("vllm_ascend.ops.rotary_embedding._record_cos_sin_cache")
    def test_init_publishes_cos_sin_cache(self, mock_record, ascend_cls, upstream_cls, extra_kwargs):
        """`update_cos_sin` serves the gathered slice from this global.

        Model runner v2 calls `update_cos_sin` once per step and the GQA rope
        path reads the slice back, so a subclass that never publishes its cache
        leaves that lookup on a stale table.
        """
        emb = _build_scaled_rope(ascend_cls, upstream_cls, extra_kwargs)

        mock_record.assert_called_once_with(emb.cos_sin_cache)

    @patch("vllm_ascend.ops.rotary_embedding.AscendRotaryEmbedding.forward_oot")
    def test_forward_oot_forwards_every_argument(self, mock_delegate, ascend_cls, upstream_cls, extra_kwargs):
        expected = MagicMock()
        mock_delegate.return_value = expected

        emb = _build_scaled_rope(ascend_cls, upstream_cls, extra_kwargs)
        positions, query, key = _make_tensors()
        offsets = torch.ones(SEQ_LEN, dtype=torch.long)

        defaults = emb.forward_oot(positions, query, key)
        mock_delegate.assert_called_once_with(emb, positions, query, key, None, None, None)
        assert defaults is expected

        mock_delegate.reset_mock()
        emb.forward_oot(positions, query, key, offsets=offsets, is_neox_style_override=False)
        mock_delegate.assert_called_once_with(emb, positions, query, key, offsets, False, None)

    def test_parent_init_signature_has_not_changed(self, ascend_cls, upstream_cls, extra_kwargs):
        """Fail loudly if the upstream signature moves, so the subclass is updated with it."""
        check_parent_init_signature_has_not_changed(upstream_cls.__init__, ascend_cls.__init__)


class TestAscendDynamicNTKScalingCache:
    def test_untrained_scaling_factor_leaves_base_untouched(self):
        """`max_trained_positions == max_position` must be a no-op correction.

        This is the InternLM2-20B-Chat case: `factor=2.0` with no
        `max_trained_positions`, so `get_rope` defaults it to `max_position`
        and the correction term collapses to 1. The cache then equals a plain
        RoPE cache at the same theta, which is what makes the declared 32K
        context numerically equivalent to the unscaled model and lets the same
        NPU kernel serve both.
        """
        vllm_config = MagicMock()
        vllm_config.compilation_config.custom_ops = ["all"]

        with set_current_vllm_config(vllm_config):
            scaled = DynamicNTKScalingRotaryEmbedding(
                HEAD_SIZE, ROTARY_DIM, MAX_POS, MAX_POS, BASE, True, 2.0, torch.float32
            )
            plain = RotaryEmbedding(HEAD_SIZE, ROTARY_DIM, MAX_POS, BASE, True, torch.float32)

        torch.testing.assert_close(scaled.cos_sin_cache, plain.cos_sin_cache)
