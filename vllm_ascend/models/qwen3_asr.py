#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
#
"""Ascend Qwen3-ASR: encoder ACL/NPU graph capture for the audio tower.

Subclass of ``Qwen3ASRForConditionalGeneration`` wiring the audio tower into
the vLLM encoder graph framework (``EncoderAclGraphManager``). The conv
front-end stays host-eager (data-dependent, needs D2H syncs); the transformer
layers + output head run inside an NPUGraph. The budget unit is one attention
window (``window_aftercnn`` = 104 after-CNN frames): a batch's frames are
padded to ``n_windows * window_aftercnn`` and the real window endpoints are
carried in a host cu_seqlens buffer that FIA re-binds via
``graph_task_update_begin/end`` (no device copy, so capture stays legal).
Padding is isolated in one trailing segment so varlen FIA never mixes it into
real frames; every other behaviour is inherited from upstream.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import SupportsEncoderCudaGraph
from vllm.model_executor.models.qwen2_5_omni_thinker import (
    unpad_and_flat_audio_features,
)
from vllm.model_executor.models.qwen3_asr import (
    Qwen3ASRForConditionalGeneration,
    _get_feat_extract_output_lengths,
)
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.torch_utils import async_tensor_h2d

__all__ = ["AscendQwen3ASRForConditionalGeneration"]

# After-CNN time-steps per ``n_window*2`` chunk (see ``_get_cnn_output_lengths``).
_CHUNK_AFTERCNN = 13

# Graph buffers: packed (padded) hidden states, plus host windowed endpoints
# (read by the FIA task update, not by the graph itself).
_INPUT_BUFFER = "hidden_states"
_CU_SEQLENS_BUFFER = "cu_seqlens"

# Capture and replay share this length: the manager's capacity check compares
# row counts, so equal lengths avoid an eager fallback. Overflow degrades to
# eager; the endpoint count is bounded by items * windows + 2 (<= ~53 under
# the default caps of 32 items x 19 windows), far below 512.
# TODO: derive the capacity from max_batch_size and the largest captured
# budget instead of a fixed constant.
_CU_BUF_CAPACITY = 512


def _encode_host_cu(cu: list[int]) -> torch.Tensor:
    """int32 ``[0, end1, ...]`` padded to ``_CU_BUF_CAPACITY`` by repeating the
    last endpoint; ``maybe_compute_actual_seq_lengths`` ignores repeated tails.
    """
    if len(cu) > _CU_BUF_CAPACITY:
        return torch.tensor(cu, dtype=torch.int32)
    buf = torch.full((_CU_BUF_CAPACITY,), cu[-1], dtype=torch.int32)
    buf[: len(cu)] = torch.tensor(cu, dtype=torch.int32)
    return buf


class AscendQwen3ASRForConditionalGeneration(
    Qwen3ASRForConditionalGeneration, SupportsEncoderCudaGraph
):
    """Qwen3-ASR with the audio tower wired into the encoder graph manager."""

    supports_encoder_cudagraph: bool = True

    # ------------------------------------------------------------------
    # small helpers
    # ------------------------------------------------------------------
    def _window_aftercnn(self) -> int:
        tower = self.audio_tower
        return _CHUNK_AFTERCNN * (tower.n_window_infer // (tower.n_window * 2))

    @staticmethod
    def _feature_lengths(mm_kwargs: dict[str, Any]) -> list[int]:
        lens = mm_kwargs["audio_feature_lengths"]
        if isinstance(lens, torch.Tensor):
            return lens.tolist()
        return [int(x) for x in lens]

    @staticmethod
    def _flat_features(mm_kwargs: dict[str, Any]) -> torch.Tensor:
        """Return the ``[n_mels, sum(lens)]`` stacked audio features.

        Accepts the same layouts as the upstream parser: flat
        ``[n_mels, total]``, a padded ``[B, n_mels, T]`` batch, or a list of
        ``[n_mels, T_i]`` tensors (rust frontend); the latter two are
        unpadded and concatenated with the upstream helper.
        """
        feats = mm_kwargs["input_audio_features"]
        if isinstance(feats, (list, tuple)) or (
            isinstance(feats, torch.Tensor) and feats.dim() == 3
        ):
            feats = unpad_and_flat_audio_features(
                feats, mm_kwargs["audio_feature_lengths"]
            )
        return feats

    def _per_item_aftercnn(self, feature_lens: list[int]) -> list[int]:
        return _get_feat_extract_output_lengths(torch.tensor(feature_lens)).tolist()

    def _window_count(self, aftercnn_lens: list[int]) -> int:
        """Windows covering the padded batch envelope.

        Must use the same global ceiling rounding as the manager's budget
        pick, or the padded buffer can outgrow the captured one (eager miss).
        """
        window = self._window_aftercnn()
        return max(1, -(-sum(aftercnn_lens) // window))

    def _windows_for(self, cnn_len: int, window: int) -> list[int]:
        """Split ``cnn_len`` frames into (full windows..., remainder)."""
        num_full, rem = divmod(cnn_len, window)
        windows = [window] * num_full
        if rem:
            windows.append(rem)
        return windows

    # ------------------------------------------------------------------
    # SupportsEncoderCudaGraph: static contract
    # ------------------------------------------------------------------
    def get_encoder_cudagraph_config(self):
        from vllm.v1.worker.encoder_cudagraph_defs import (
            EncoderCudaGraphConfig,
            EncoderCudaGraphPathConfig,
        )

        return EncoderCudaGraphConfig(
            modalities=["audio"],
            buffer_keys=[_INPUT_BUFFER, _CU_SEQLENS_BUFFER],
            out_hidden_size=self.config.audio_config.output_dim,
            max_frames_per_video=1,
            # Per-item budget = one window: generated budgets are exact window multiples.
            paths={
                "default": EncoderCudaGraphPathConfig(
                    min_token_budget=self._window_aftercnn()
                )
            },
        )

    def get_input_modality(self, mm_kwargs: dict[str, Any]) -> str:
        return "audio"

    def get_max_frames_per_video(self) -> int:
        return 1

    def get_encoder_cudagraph_budget_range(self, vllm_config: VllmConfig) -> tuple[int, int]:
        max_frames = min(
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.model_config.max_model_len,
        )
        return (self._window_aftercnn(), max_frames)

    # ------------------------------------------------------------------
    # item-level helpers
    # ------------------------------------------------------------------
    def get_encoder_cudagraph_item_specs(self, mm_kwargs: dict[str, Any]):
        from vllm.v1.worker.encoder_cudagraph_defs import EncoderItemSpec

        feature_lens = self._feature_lengths(mm_kwargs)
        aftercnn = self._per_item_aftercnn(feature_lens)
        # output_tokens is the real after-CNN frame count (budget fitting + scatter).
        return [
            EncoderItemSpec(input_size=fl, output_tokens=ac)
            for fl, ac in zip(feature_lens, aftercnn)
        ]

    def select_encoder_cudagraph_items(
        self, mm_kwargs: dict[str, Any], indices: list[int]
    ) -> dict[str, Any]:
        feature_lens = self._feature_lengths(mm_kwargs)
        feats = self._flat_features(mm_kwargs)
        cum = [0]
        for fl in feature_lens:
            cum.append(cum[-1] + fl)
        cols = [feats[:, cum[i] : cum[i + 1]] for i in indices]
        selected = (
            torch.cat(cols, dim=1)
            if cols
            else feats.new_empty((feats.shape[0], 0))
        )
        return {
            "input_audio_features": selected,
            "audio_feature_lengths": torch.tensor(
                [feature_lens[i] for i in indices], dtype=torch.long
            ),
        }

    # ------------------------------------------------------------------
    # conv front-end (host-eager) + layer body, shared by eager & graph
    # ------------------------------------------------------------------
    def _conv_forward(
        self,
        input_features: torch.Tensor,
        feature_lens: torch.Tensor,
        n_windows: int | None = None,
    ) -> torch.Tensor:
        """Host-eager conv front-end -> packed (n_windows*window, dim) frames.

        ``n_windows`` zero-pads to a fixed-size envelope; the real frame
        count is carried by the host cu_seqlens.
        """
        tower = self.audio_tower
        chunk_num = torch.ceil(feature_lens / (tower.n_window * 2)).long()
        with gpu_sync_allowed():
            total_chunks = int(chunk_num.sum())

        chunk_lengths = async_tensor_h2d(
            [tower.n_window * 2] * total_chunks,
            dtype=torch.long,
            device=feature_lens.device,
        )
        tail_chunk_index = F.pad(chunk_num, (1, 0), value=-1).cumsum(0)[1:]
        chunk_lengths[tail_chunk_index] = feature_lens % (tower.n_window * 2)
        chunk_lengths[chunk_lengths == 0] = tower.n_window * 2

        with gpu_sync_allowed():
            chunk_lengths_list = chunk_lengths.tolist()
        chunk_list = input_features.T.split(chunk_lengths_list, dim=0)
        padded_feature = nn.utils.rnn.pad_sequence(
            chunk_list, batch_first=True
        ).transpose(1, 2)

        feature_lens_after_cnn = tower._get_cnn_output_lengths(chunk_lengths)
        with gpu_sync_allowed():
            max_len_after_cnn = feature_lens_after_cnn.max().item()
        indices = torch.arange(max_len_after_cnn, device=padded_feature.device)
        padded_mask_after_cnn = indices.unsqueeze(0) < feature_lens_after_cnn.unsqueeze(1)

        padded_feature = padded_feature.unsqueeze(1)
        if padded_feature.size(0) <= tower.conv_chunksize:
            padded_embed = F.gelu(tower.conv2d1(padded_feature))
            padded_embed = F.gelu(tower.conv2d2(padded_embed))
            padded_embed = F.gelu(tower.conv2d3(padded_embed))
        else:
            padded_embeds = []
            for chunk in padded_feature.split(tower.conv_chunksize, dim=0):
                x = F.gelu(tower.conv2d1(chunk))
                x = F.gelu(tower.conv2d2(x))
                x = F.gelu(tower.conv2d3(x))
                padded_embeds.append(x)
            padded_embed = torch.cat(padded_embeds, dim=0)

        b, c, f, t = padded_embed.size()
        padded_embed = tower.conv_out(
            padded_embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)
        )
        positional_embedding = (
            tower.positional_embedding.positional_embedding[: padded_embed.shape[1], :]
            .unsqueeze(0)
            .to(padded_embed.dtype)
        )
        padded_embed = padded_embed + positional_embedding
        with gpu_sync_allowed():
            hidden_states = padded_embed[padded_mask_after_cnn]
        if n_windows is not None:
            target = n_windows * self._window_aftercnn()
            if target > hidden_states.shape[0]:
                pad = hidden_states.new_zeros(target - hidden_states.shape[0], hidden_states.shape[-1])
                hidden_states = torch.cat([hidden_states, pad], dim=0)
            elif target < hidden_states.shape[0]:
                hidden_states = hidden_states[:target]
        return hidden_states

    def _run_body(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
    ) -> torch.Tensor:
        """Transformer layers + ln_post/proj1/act/proj2 (the graphed region)."""
        tower = self.audio_tower
        max_seqlen = (
            tower.compute_attn_mask_seqlen(cu_seqlens)
            if cu_seqlens is not None
            else None
        )
        for encoder_layer in tower.layers:
            hidden_states = encoder_layer(hidden_states, cu_seqlens, max_seqlen)
        hidden_states = tower.ln_post(hidden_states)
        hidden_states = tower.proj1(hidden_states)
        hidden_states = tower.act(hidden_states)
        hidden_states = tower.proj2(hidden_states)
        return hidden_states

    def _host_cu_seqlens(self, aftercnn: list[int]) -> list[int]:
        """Windowed endpoints of the real frames (eager: queryT == real total)."""
        window = self._window_aftercnn()
        cu = [0]
        for cnn_len in aftercnn:
            for seg in self._windows_for(cnn_len, window):
                cu.append(cu[-1] + seg)
        return cu

    def _graph_cu_seqlens(self, aftercnn: list[int]) -> list[int]:
        """Endpoints over the padded envelope.

        ``maybe_compute_actual_seq_lengths`` forces the terminal endpoint to
        ``total``: real frames end at ``real_total``, one trailing segment
        covers the padding, and varlen FIA segments are mutually isolated --
        never insert an extra endpoint before ``total``.
        """
        window = self._window_aftercnn()
        real = self._host_cu_seqlens(aftercnn)
        total = self._window_count(aftercnn) * window
        if real[-1] == total:
            return real
        return [*real, total]

    # ------------------------------------------------------------------
    # eager forward (fallback + capture-time probe)
    # ------------------------------------------------------------------
    def encoder_eager_forward(
        self, mm_kwargs: dict[str, Any], path: str = "default"
    ) -> torch.Tensor:
        tower = self.audio_tower
        feature_lens = torch.tensor(self._feature_lengths(mm_kwargs), dtype=torch.long)
        input_features = self._flat_features(mm_kwargs)
        device = tower.device
        feature_lens = feature_lens.to(device)
        aftercnn = _get_feat_extract_output_lengths(feature_lens).tolist()
        # Unpadded: queryT is the real frame count.
        hidden_states = self._conv_forward(
            input_features.to(tower.dtype), feature_lens
        )
        cu = torch.tensor(self._host_cu_seqlens(aftercnn), dtype=torch.int32)
        return self._run_body(hidden_states, cu)

    # ------------------------------------------------------------------
    # capture / replay hooks
    # ------------------------------------------------------------------
    def prepare_encoder_cudagraph_capture_inputs(
        self,
        token_budget: int,
        max_batch_size: int,
        max_frames_per_batch: int,
        device: torch.device,
        dtype: torch.dtype,
        path: str = "default",
        axis_keys: tuple[Hashable, ...] | None = None,
    ):
        from vllm.v1.worker.encoder_cudagraph_defs import (
            EncoderCudaGraphCaptureInputs,
        )

        # The dummy spans full windows ending exactly on queryT: the eager
        # probe must never see an endpoint past it, and captured FIA tasks
        # depend only on segment widths, so replay stays within queryT.
        window = self._window_aftercnn()
        dim = self.config.audio_config.d_model
        total = token_budget
        hidden_states = torch.zeros(total, dim, device=device, dtype=dtype)
        cu = list(range(0, total + 1, window))
        cu_seqlens = _encode_host_cu(cu)
        return EncoderCudaGraphCaptureInputs(
            values={_INPUT_BUFFER: hidden_states, _CU_SEQLENS_BUFFER: cu_seqlens}
        )

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ):
        from vllm.v1.worker.encoder_cudagraph_defs import (
            EncoderCudaGraphReplayBuffers,
        )

        tower = self.audio_tower
        feature_lens = torch.tensor(self._feature_lengths(mm_kwargs), dtype=torch.long)
        input_features = self._flat_features(mm_kwargs)
        device = tower.device
        feature_lens = feature_lens.to(device)
        aftercnn = _get_feat_extract_output_lengths(feature_lens).tolist()
        n_windows = self._window_count(aftercnn)
        hidden_states = self._conv_forward(
            input_features.to(tower.dtype), feature_lens, n_windows=n_windows
        )
        cu = self._graph_cu_seqlens(aftercnn)
        cu_seqlens = _encode_host_cu(cu)
        return EncoderCudaGraphReplayBuffers(
            values={_INPUT_BUFFER: hidden_states, _CU_SEQLENS_BUFFER: cu_seqlens}
        )

    def encoder_cudagraph_forward(
        self, inputs: dict[str, torch.Tensor], path: str = "default"
    ) -> torch.Tensor:
        # Capture: pre-create the FIA task registry entry the op's capture
        # path requires; replay endpoints are re-bound by the manager from
        # the recorded buffer.
        cu_buf = inputs[_CU_SEQLENS_BUFFER]
        from vllm_ascend.worker.encoder_acl_graph import (
            _context,
            _ensure_graph_params,
            _graph_key,
        )

        if _context.capturing:
            _ensure_graph_params(
                _graph_key(_context.token_budget, _context.path, _context.axis_keys)
            )
            _context.cu_seqlens_cpu = cu_buf.clone()
        return self._run_body(inputs[_INPUT_BUFFER], cu_buf)
