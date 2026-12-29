#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
# mypy: ignore-errors
"""Ascend Qwen3.5-VL: offload image preprocessing to the NPU.

When active, the front-end emits flat raw uint8 plus the original (H, W) and
the target grid; resize, patchify and rescale+normalize all run on the device.
Normalize reuses vLLM's fused mm input norm. smart_resize stays on the CPU so
placeholder accounting is unchanged. Payload drops ~8x (uint8, no temporal
replication).

The raw-pixel path is only taken when the effective processor settings match
what the device pipeline implements (resize enabled, bicubic resample,
uint8-only input, and mm_device_do_normalize enabled so the CPU skips
rescale/normalize). Any other configuration -- device normalization disabled
(e.g. --multimodal-config mm_device_do_normalize=false), do_resize=False, a
non-bicubic resample filter, or non-uint8 (floating-point) pixels -- falls
back to the complete stock CPU pipeline, and the emitted keys (no
``image_hw``) tell the field config and the model to keep the stock
behaviour as well, so rescale+normalize is applied exactly once in every
configuration.

Encoder ACL graph path: sub-batch selection slices the raw payloads first and
preprocesses only the selected items, so resize/patchify/normalize run exactly
once per item no matter how many sub-batches or capture paths consume it.
"""

import torch
import torch.nn.functional as F
from PIL import Image
from transformers.image_processing_utils import BatchFeature
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
    Qwen2VLImageProcessor,
    smart_resize,
)
from vllm.model_executor.layers.fusion.mm_input_norm import IdentityInputNorm, build_mm_input_norm
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeForConditionalGeneration,
    Qwen3_5MoeProcessingInfo,
    Qwen3_5ProcessingInfo,
)
from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
)
from vllm.model_executor.models.vision import run_dp_sharded_mrope_vision_model
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig

from vllm_ascend.models.qwen_gdn_recoverssm import (
    gdn_mamba_state_dtype_from_config,
    gdn_mamba_state_shape_from_config,
)

# Marker stored in the mm_kwargs dicts produced by select_encoder_cudagraph_items
# once device-side preprocessing has been applied. The graph manager re-packs
# sub-batches (and the DP path re-selects rank-local subsets), so without this
# marker a nested selection would normalize the patches a second time.
_DEVICE_PREPROCESS_DONE = "_ascend_device_preprocess_done"

# Upper bound on the input gather copy used to coalesce non-adjacent resize
# runs of the same shape. Larger copies cost more than the saved kernel launch.
_MAX_RESIZE_GATHER_BYTES = 64 * 1024 * 1024


def _all_uint8(images) -> bool:
    """The device pipeline quantizes pixels with clamp+round, which would
    alter valid floating-point values (e.g. 128.4 -> 128); only uint8 inputs
    may take the raw path, everything else keeps the stock CPU pipeline."""
    for image in images:
        dtype = image.dtype
        if torch.is_tensor(image):
            if dtype != torch.uint8:
                return False
        elif str(dtype) != "uint8":  # numpy arrays
            return False
    return True


class AscendQwen2VLImageProcessor(Qwen2VLImageProcessor):
    """Emit flat raw uint8 + original (H, W) + target grid; skip everything else.

    Falls back to the stock CPU pipeline whenever the effective settings are
    not what the device pipeline implements (see the class docstring above).
    """

    def _preprocess(
        self,
        images,
        do_resize,
        size,
        resample,
        do_rescale,
        rescale_factor,
        do_normalize,
        image_mean,
        image_std,
        patch_size,
        temporal_patch_size,
        merge_size,
        disable_grouping,
        return_tensors,
        **kwargs,
    ):
        if (
            not do_resize
            or do_rescale
            or do_normalize
            or resample != Image.Resampling.BICUBIC
            or not _all_uint8(images)
        ):
            # Unsupported or non-default settings: do_resize disabled (the
            # grid must come from the original resolution), a non-bicubic
            # resample filter (the device path hardcodes bicubic+antialias),
            # device normalization disabled (mm_device_do_normalize off
            # leaves do_rescale/do_normalize enabled, so the CPU must run the
            # full pipeline), or non-uint8 (floating-point) pixels that the
            # device path's clamp+round quantization would alter. Keep the
            # stock behaviour so grids, values and token counts match
            # upstream exactly.
            return Qwen2VLImageProcessor._preprocess(
                self,
                images,
                do_resize,
                size,
                resample,
                do_rescale,
                rescale_factor,
                do_normalize,
                image_mean,
                image_std,
                patch_size,
                temporal_patch_size,
                merge_size,
                disable_grouping,
                return_tensors,
                **kwargs,
            )
        flats, grids, hws = [], [], []
        for image in images:  # (C, H, W) uint8 at original resolution
            _, h, w = image.shape
            rh, rw = smart_resize(
                h, w, factor=patch_size * merge_size, min_pixels=size.shortest_edge, max_pixels=size.longest_edge
            )
            grids.append([1, rh // patch_size, rw // patch_size])
            hws.append([h, w])
            flats.append(image.reshape(-1).contiguous())
        return BatchFeature(
            data={
                "pixel_values": torch.cat(flats),
                "image_grid_thw": torch.tensor(grids, dtype=torch.long),
                "image_hw": torch.tensor(hws, dtype=torch.long),
            },
            tensor_type=return_tensors,
        )


class _AscendProcessorMixin:
    def get_hf_processor(self, **kwargs):
        # Install the raw-pixel image processor unconditionally: its
        # _preprocess falls back to the stock pipeline per call whenever the
        # effective settings are not supported (mm_device_do_normalize off,
        # do_resize=False, non-bicubic resample, non-uint8 pixels), so the
        # swap is inert there. mm_device_do_normalize=false (per-engine,
        # shared by processor and worker) restores the complete stock CPU
        # pipeline; the worker follows the emitted keys.
        processor = super().get_hf_processor(**kwargs)
        if processor.image_processor.__class__ is not AscendQwen2VLImageProcessor:
            processor.image_processor.__class__ = AscendQwen2VLImageProcessor
        return processor


class AscendQwen3_5ProcessingInfo(_AscendProcessorMixin, Qwen3_5ProcessingInfo):
    pass


class AscendQwen3_5MoeProcessingInfo(_AscendProcessorMixin, Qwen3_5MoeProcessingInfo):
    pass


class AscendQwen3_5VLProcessor(Qwen3VLMultiModalProcessor):
    def __init__(self, info, dummy_inputs):
        super().__init__(info, dummy_inputs)
        # Pruned frames carry their own markers. Opt into upstream's wrapper-first
        # matching (with bare-token fallback) on Transformers < 5.25 only.
        if getattr(self, "_expands_only_video_token", False) and info.ctx.get_mm_config().get_video_pruning_spec():
            self._expands_only_video_token = False

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        config = dict(super()._get_mm_fields_config(hf_inputs, hf_processor_mm_kwargs))
        if "image_hw" not in hf_inputs:
            # Stock CPU pipeline (offload disabled, or unsupported processor
            # settings): keep the stock field mapping.
            return config
        channel = self.info.get_hf_config().vision_config.in_channels
        image_hw = hf_inputs["image_hw"]
        config["pixel_values"] = MultiModalFieldConfig.flat_from_sizes("image", image_hw.prod(-1) * channel)
        config["image_hw"] = MultiModalFieldConfig.batched("image", keep_on_cpu=True)
        return config


class _AscendVLPreprocessMixin:
    """Device-side resize/patchify + normalize for Qwen3.5-VL."""

    supports_mm_device_do_normalize = True

    def __init__(self, *, vllm_config, prefix="model"):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.input_norm = build_mm_input_norm(self.model_config)
        # Ascend normalizes before the ViT, including encoder graph selection.
        # Upstream also installs a normalizer inside the ViT as of v0.32;
        # retain its dtype conversion but do not normalize our patches again.
        self.visual.input_norm = IdentityInputNorm()
        vc = self.config.vision_config
        self._c = vc.in_channels
        self._ps = vc.patch_size
        self._tps = vc.temporal_patch_size
        self._ms = vc.spatial_merge_size

    @property
    def _device_do_normalize(self) -> bool:
        return bool(self.model_config.multimodal_config.mm_device_do_normalize)

    def _resize_images(self, image_input, grid_thw):
        """Flat raw uint8 -> list of resized (C, rh, rw) FP32 images.

        Upload the uint8 payload once and upcast in a single vectorized op:
        CANN's antialias bicubic kernel rejects uint8 anyway (the float
        kernel differs slightly from the HF/PIL one), and one cast kernel
        beats one per image inside the loop.

        Consecutive images sharing both the source (H, W) and the target
        (rh, rw) form a zero-copy view of the flat payload and are resized in
        one batched ``F.interpolate`` call. Non-adjacent runs of the same
        shape are also coalesced when the input gather copy is small
        (<= 64 MiB and <= 4x the resized output); otherwise they stay on the
        zero-copy path. Each sample is computed independently by the kernel,
        so the result is bit-identical to resizing them one by one.
        """
        flat = image_input["pixel_values"].to(self.visual.device, non_blocking=True).float()
        hw_list = image_input["image_hw"].tolist()
        grids = grid_thw.tolist()
        c, ps = self._c, self._ps
        offsets = [0]
        for h, w in hw_list:
            offsets.append(offsets[-1] + c * h * w)
        runs: list[tuple[int, int, int, int, int, int]] = []
        i = 0
        while i < len(hw_list):
            h, w = hw_list[i]
            rh, rw = grids[i][1] * ps, grids[i][2] * ps
            j = i + 1
            while j < len(hw_list) and hw_list[j] == [h, w] and grids[j][1] * ps == rh and grids[j][2] * ps == rw:
                j += 1
            runs.append((i, j, h, w, rh, rw))
            i = j
        by_shape: dict[tuple[int, int, int, int], list[int]] = {}
        for ri, (_, _, h, w, rh, rw) in enumerate(runs):
            by_shape.setdefault((h, w, rh, rw), []).append(ri)
        elem = flat.element_size()
        coalesced: set[int] = set()
        for (h, w, rh, rw), run_ids in by_shape.items():
            if len(run_ids) <= 1:
                continue
            n_imgs = sum(runs[r][1] - runs[r][0] for r in run_ids)
            copy_bytes = n_imgs * c * h * w * elem
            out_bytes = n_imgs * c * rh * rw * elem
            if copy_bytes <= _MAX_RESIZE_GATHER_BYTES and copy_bytes <= 4 * out_bytes:
                coalesced.update(run_ids)
        resized: list[torch.Tensor | None] = [None] * len(hw_list)
        processed: set[int] = set()
        for ri, (i, j, h, w, rh, rw) in enumerate(runs):
            if ri in coalesced:
                if ri in processed:
                    continue
                run_ids = by_shape[(h, w, rh, rw)]
                processed.update(run_ids)
                views = [
                    flat[offsets[runs[r][0]] : offsets[runs[r][1]]].view(runs[r][1] - runs[r][0], c, h, w)
                    for r in run_ids
                ]
                batch = views[0] if len(views) == 1 else torch.cat(views, dim=0)
                target_idxs = [k for r in run_ids for k in range(runs[r][0], runs[r][1])]
            else:
                batch = flat[offsets[i] : offsets[j]].view(j - i, c, h, w)
                target_idxs = list(range(i, j))
            # bicubic + antialias reproduces HF/PIL resize (cosine sim
            # 0.999996); clamp+round replicate the original uint8
            # quantization.
            out = F.interpolate(batch, size=[rh, rw], mode="bicubic", align_corners=False, antialias=True)
            out = out.clamp(0, 255).round()
            for pos, k in enumerate(target_idxs):
                resized[k] = out[pos]
        return resized

    def _patchify_images(self, resized, grid_thw):
        """List of (C, rh, rw) images -> concatenated (gh*gw, C*tps*ps*ps) patches."""
        c, tps, ps, ms = self._c, self._tps, self._ps, self._ms
        patch_dim = c * tps * ps * ps
        patches = []
        for img, (_, gh, gw) in zip(resized, grid_thw.tolist()):
            # patchify: (C, rh, rw) -> (gh*gw, C*tps*ps*ps), HF layout.
            # Drop the batch dim before unsqueeze/expand: keeping it (as HF's
            # batched patchify does) creates a 9-D tensor, which CANN rejects
            # ("self tensor cannot be larger than 8 dimensions").
            x = img.reshape(c, gh // ms, ms, ps, gw // ms, ms, ps)
            x = x.permute(1, 4, 2, 5, 0, 3, 6)
            x = x.unsqueeze(5).expand(-1, -1, -1, -1, -1, tps, -1, -1)
            patches.append(x.reshape(gh * gw, patch_dim))
        if not patches:
            # Empty batch (e.g. profiling with no images): torch.cat([]) raises.
            return torch.empty((0, patch_dim), dtype=torch.float32, device=self.visual.device)
        return torch.cat(patches)

    def _resize_and_patchify(self, image_input, grid_thw):
        """Flat raw uint8 -> per-image resize -> patchify -> concat patches."""
        return self._patchify_images(self._resize_images(image_input, grid_thw), grid_thw)

    def _parse_and_validate_image_input(self, **kwargs):
        pixel_values = kwargs.pop("pixel_values", None)
        image_embeds = kwargs.pop("image_embeds", None)
        image_grid_thw = kwargs.pop("image_grid_thw", None)
        if pixel_values is None and image_embeds is None:
            return None
        if pixel_values is not None:
            return {
                "type": "pixel_values",
                "pixel_values": pixel_values,
                "image_grid_thw": image_grid_thw,
                "image_hw": kwargs.pop("image_hw", None),
            }
        return {
            "type": "image_embeds",
            "image_embeds": image_embeds,
            "image_grid_thw": image_grid_thw,
        }

    def _run_visual(self, pixel_values, grid_thw):
        """Shared tail: optional DP sharding, then ViT forward, then split."""
        if self.use_data_parallel:
            return run_dp_sharded_mrope_vision_model(self.visual, pixel_values, grid_thw.tolist(), rope_type="rope_3d")
        embeds = self.visual(pixel_values, grid_thw=grid_thw)
        sizes = (grid_thw.prod(-1) // self._ms // self._ms).tolist()
        return embeds.split(sizes)

    def select_encoder_cudagraph_items(self, mm_kwargs, indices):
        """Slice the raw payloads BEFORE preprocessing.

        With cudagraph_mm_encoder enabled, the graph manager packs sub-batches
        (and the DP path re-selects rank-local subsets), calling this hook once
        per sub-batch. Preprocessing inside _get_pixel_values_by_modality would
        re-run resize/patchify/normalize on the whole batch for every
        sub-batch. Instead, slice first and preprocess only the selected items,
        then mark the result so nested selections pass it through unchanged.
        Downstream consumers (replay buffers, eager forward) receive
        graph-ready patches, exactly like the stock selector's output.
        """
        if "image_hw" in mm_kwargs:
            # Raw flat uint8: element offsets are (C*H*W) per item, not patch
            # counts, so the stock slicing logic does not apply.
            flat = mm_kwargs["pixel_values"]
            hw_list = mm_kwargs["image_hw"].tolist()
            grid_thw = self._get_grid_thw_by_modality(mm_kwargs)
            selected_hw = [hw_list[i] for i in indices]
            selected_grid = [grid_thw[i] for i in indices]
            if not indices:
                # Nothing selected: skip preprocessing entirely.
                return {
                    "pixel_values": torch.empty(
                        (0, self._c * self._tps * self._ps * self._ps),
                        dtype=self.visual.dtype,
                        device=self.visual.device,
                    ),
                    "image_grid_thw": [],
                    _DEVICE_PREPROCESS_DONE: True,
                }
            c = self._c
            sizes = [c * h * w for h, w in hw_list]
            cum = [0]
            for s in sizes:
                cum.append(cum[-1] + s)
            selected_flat = torch.cat([flat[cum[i] : cum[i + 1]] for i in indices])
            image_input = {
                "type": "pixel_values",
                "pixel_values": selected_flat,
                "image_grid_thw": torch.tensor(selected_grid, dtype=torch.long),
                "image_hw": torch.tensor(selected_hw, dtype=torch.long),
            }
            patches = self._resize_and_patchify(image_input, image_input["image_grid_thw"])
            pixel_values = self.input_norm(patches, self.visual.dtype)
            return {
                "pixel_values": pixel_values,
                "image_grid_thw": selected_grid,
                _DEVICE_PREPROCESS_DONE: True,
            }
        # Stock image patches / video patches: slice by patch counts exactly
        # like the upstream selector, then apply device-side normalization
        # once (with mm_device_do_normalize enabled the CPU processor ran
        # with do_rescale/do_normalize disabled).
        modality = self.get_input_modality(mm_kwargs)
        pv_key, grid_key = (
            ("pixel_values", "image_grid_thw") if modality == "image" else ("pixel_values_videos", "video_grid_thw")
        )
        pixel_values = mm_kwargs[pv_key]
        grid_thw = self._get_grid_thw_by_modality(mm_kwargs)
        patches_per_item = [t * h * w for t, h, w in grid_thw]
        cum_patches = [0]
        for p in patches_per_item:
            cum_patches.append(cum_patches[-1] + p)
        selected_pv = (
            torch.cat([pixel_values[cum_patches[i] : cum_patches[i + 1]] for i in indices])
            if indices
            else pixel_values[:0]
        )
        selected_grid = [grid_thw[i] for i in indices]
        if indices and not mm_kwargs.get(_DEVICE_PREPROCESS_DONE) and self._device_do_normalize:
            selected_pv = self.input_norm(selected_pv, self.visual.dtype)
        return {
            pv_key: selected_pv,
            grid_key: selected_grid,
            _DEVICE_PREPROCESS_DONE: True,
        }

    def _process_image_input(self, image_input):
        grid_thw = image_input["image_grid_thw"]
        if image_input["type"] == "image_embeds":
            embeds = image_input["image_embeds"].type(self.visual.dtype)
            sizes = (grid_thw.prod(-1) // self._ms // self._ms).tolist()
            return embeds.split(sizes)
        if image_input.get("image_hw") is not None:
            # Raw uint8 payload from the Ascend processor: resize, patchify
            # and normalize on device (exactly once).
            patches = self._resize_and_patchify(image_input, grid_thw)
            pixel_values = self.input_norm(patches, self.visual.dtype)
        else:
            # Stock patchified input. When mm_device_do_normalize is enabled
            # the CPU processor ran with do_rescale/do_normalize disabled, so
            # the normalizer (identity when the feature is off) runs here
            # instead -- rescale+normalize happens exactly once either way.
            pixel_values = self.input_norm(image_input["pixel_values"], self.visual.dtype)
        return self._run_visual(pixel_values, grid_thw)

    def _process_video_input(self, video_input):
        grid_thw = video_input["video_grid_thw"]
        if video_input["type"] == "video_embeds":
            embeds = video_input["video_embeds"].type(self.visual.dtype)
            sizes = (grid_thw.prod(-1) // self._ms // self._ms).tolist()
            return embeds.split(sizes)
        # With mm_device_do_normalize enabled the CPU video processor ran
        # with do_rescale/do_normalize disabled; the normalizer (identity
        # when the feature is off) runs here exactly once.
        pixel_values = self.input_norm(video_input["pixel_values_videos"], self.visual.dtype)
        return self._run_visual(pixel_values, grid_thw)


@MULTIMODAL_REGISTRY.register_processor(
    AscendQwen3_5VLProcessor,
    info=AscendQwen3_5ProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class AscendQwen3_5ForConditionalGeneration(_AscendVLPreprocessMixin, Qwen3_5ForConditionalGeneration):
    @classmethod
    def get_mamba_state_shape_from_config(cls, config):
        return gdn_mamba_state_shape_from_config(config)

    @classmethod
    def get_mamba_state_dtype_from_config(cls, config):
        return gdn_mamba_state_dtype_from_config(config)


@MULTIMODAL_REGISTRY.register_processor(
    AscendQwen3_5VLProcessor,
    info=AscendQwen3_5MoeProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class AscendQwen3_5MoeForConditionalGeneration(_AscendVLPreprocessMixin, Qwen3_5MoeForConditionalGeneration):
    def process_weights_after_loading(self) -> None:
        # vLLM finalizes the model after W4A8 packing and before the first profile.
        parent_hook = getattr(super(), "process_weights_after_loading", None)
        if callable(parent_hook):
            parent_hook()

        from vllm_ascend.ops.fused_moe.qwen_add_rms_norm_moe import initialize_qwen_moe_adapters

        initialize_qwen_moe_adapters(self, getattr(self.language_model, "vllm_config", None))

    @classmethod
    def get_mamba_state_shape_from_config(cls, config):
        return gdn_mamba_state_shape_from_config(config)

    @classmethod
    def get_mamba_state_dtype_from_config(cls, config):
        return gdn_mamba_state_dtype_from_config(config)
