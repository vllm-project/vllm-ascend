# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Temporary CI tracing for the multimodal encoder-cache profiling path.

Set ``VLLM_ASCEND_ENCODER_PROFILE_TRACE=1`` to emit flushed checkpoints with an
explicit device synchronize around the encoder profiling forward, plus a
periodic compact stack of the profiling thread.  The PD harness prints the last
lines of each per-rank log every 30 seconds, so the final checkpoint and the
stack line identify the step that is blocked when encoder profiling stalls.
This module is diagnostic only and can be removed once the stall is understood.
"""

import os
import sys
import threading
import time
import traceback

_ENABLED = os.environ.get("VLLM_ASCEND_ENCODER_PROFILE_TRACE", "0") == "1"

if _ENABLED:
    try:
        import torch

        from vllm.v1.worker.gpu.mm import encoder_runner

        _encoder_cls = encoder_runner.EncoderRunner
        _encoder_cls.profile_encoder_cache
        _encoder_cls.execute_mm_encoder
    except Exception:  # unsupported vLLM layout: leave the patch inert
        _ENABLED = False

if _ENABLED:
    _STATE = {"profiling": False}
    _VISION_WRAPPED = False

    def _trace(message: str) -> None:
        ts = time.strftime("%H:%M:%S")
        parts = [f"pid={os.getpid()}"]
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                parts.append(f"rank={dist.get_rank()}")
        except Exception:
            pass
        try:
            from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

            parts.append(
                f"tp={get_tensor_model_parallel_rank()}/{get_tensor_model_parallel_world_size()}"
            )
        except Exception:
            pass
        print(
            f"[ascend-encoder-trace] {ts} {' '.join(parts)} {message}",
            file=sys.stderr,
            flush=True,
        )

    def _sync() -> None:
        try:
            if hasattr(torch, "npu"):
                torch.npu.synchronize()
            else:
                torch.accelerator.synchronize()
        except Exception as exc:  # noqa: BLE001 - diagnostics must not hide the real failure
            _trace(f"SYNC_FAILED {type(exc).__name__}: {exc}")

    def _watchdog(stop: threading.Event, started: float) -> None:
        while not stop.wait(15.0):
            elapsed = time.monotonic() - started
            try:
                frames = sys._current_frames()
                chosen = None
                for frame in frames.values():
                    summary = traceback.extract_stack(frame)
                    text = " ".join(item.filename for item in summary[-30:])
                    if "encoder_runner" in text or "vl_model" in text or "vision.py" in text:
                        chosen = summary
                        break
                if chosen is None:
                    main_frame = frames.get(threading.main_thread().ident)
                    chosen = traceback.extract_stack(main_frame) if main_frame is not None else []
                parts = [
                    f"{os.path.basename(item.filename)}:{item.lineno}:{item.name}"
                    for item in reversed(chosen[-24:])
                ]
                _trace(f"STACK after {elapsed:.0f}s (innermost first): " + " <- ".join(parts))
            except Exception as exc:  # noqa: BLE001
                _trace(f"STACK_FAILED {type(exc).__name__}: {exc}")

    def _wrap_vision() -> None:
        global _VISION_WRAPPED
        if _VISION_WRAPPED:
            return
        _VISION_WRAPPED = True
        try:
            from vllm.models.deepseek_v4.common import vision as v4vision
        except Exception as exc:  # noqa: BLE001 - other models have no such tower
            _trace(f"VISION_WRAP_SKIP {type(exc).__name__}: {exc}")
            return

        def wrap_method(cls, name, label):
            original = getattr(cls, name, None)
            if original is None:
                return

            def traced(*args, **kwargs):
                if not _STATE["profiling"]:
                    return original(*args, **kwargs)
                _trace(f"{label} START")
                result = original(*args, **kwargs)
                _sync()
                _trace(f"{label} DONE")
                return result

            setattr(cls, name, traced)

        wrap_method(v4vision.DeepseekV4ViT, "forward", "ViT.forward")
        wrap_method(v4vision.DeepseekV4Aligner, "forward", "Aligner.forward")

        original_all_gather = v4vision.tensor_model_parallel_all_gather

        def traced_all_gather(*args, **kwargs):
            if not _STATE["profiling"]:
                return original_all_gather(*args, **kwargs)
            tensor = args[0] if args else kwargs.get("input_")
            shape = tuple(tensor.shape) if hasattr(tensor, "shape") else None
            _trace(f"all_gather START shape={shape}")
            result = original_all_gather(*args, **kwargs)
            _sync()
            _trace("all_gather DONE")
            return result

        v4vision.tensor_model_parallel_all_gather = traced_all_gather

        original_tower = v4vision.run_dp_sharded_vision_tower

        def traced_tower(vision_model, aligner, patches, vit_grid):
            if not _STATE["profiling"]:
                return original_tower(vision_model, aligner, patches, vit_grid)
            _trace(f"run_dp_sharded_vision_tower START grids={len(vit_grid)}")
            result = original_tower(vision_model, aligner, patches, vit_grid)
            _sync()
            _trace("run_dp_sharded_vision_tower DONE")
            return result

        v4vision.run_dp_sharded_vision_tower = traced_tower

        original_encode = v4vision.encode_images

        def traced_encode(vision_model, aligner, patches, vit_grid):
            if not _STATE["profiling"]:
                return original_encode(vision_model, aligner, patches, vit_grid)
            _trace(f"encode_images START grids={len(vit_grid)}")
            result = original_encode(vision_model, aligner, patches, vit_grid)
            _sync()
            _trace("encode_images DONE")
            return result

        v4vision.encode_images = traced_encode

        # vl_model imported these helpers by value, so rebind its module globals.
        for module_name in (
            "vllm.models.deepseek_v41.nvidia.vl_model",
            "vllm.models.deepseek_v41.amd.vl_model",
        ):
            module = sys.modules.get(module_name)
            if module is None:
                continue
            for attr, wrapped in (
                ("run_dp_sharded_vision_tower", traced_tower),
                ("encode_images", traced_encode),
            ):
                if hasattr(module, attr):
                    setattr(module, attr, wrapped)

    def _install_embed_trace(model):
        original = getattr(model, "embed_multimodal", None)
        if original is None or getattr(original, "_ascend_traced", False):
            return None

        def traced_embed_multimodal(*args, **kwargs):
            if not _STATE["profiling"]:
                return original(*args, **kwargs)
            _trace(f"embed_multimodal START keys={sorted(kwargs)}")
            result = original(*args, **kwargs)
            _sync()
            _trace(f"embed_multimodal DONE items={len(result)}")
            return result

        traced_embed_multimodal._ascend_traced = True  # type: ignore[attr-defined]
        try:
            model.embed_multimodal = traced_embed_multimodal
        except Exception as exc:  # noqa: BLE001
            _trace(f"EMBED_WRAP_SKIP {type(exc).__name__}: {exc}")
            return None
        return original, traced_embed_multimodal

    def _restore_embed_trace(model, saved) -> None:
        if saved is None:
            return
        original, traced = saved
        if getattr(model, "embed_multimodal", None) is traced:
            model.embed_multimodal = original

    _original_profile_encoder_cache = encoder_runner.EncoderRunner.profile_encoder_cache
    _original_execute_mm_encoder = encoder_runner.EncoderRunner.execute_mm_encoder

    def _profile_encoder_cache(self, *args, **kwargs):
        dummy_mm_inputs = args[0] if args else kwargs.get("dummy_mm_inputs", [])
        started = time.monotonic()
        _STATE["profiling"] = True
        _trace(
            f"profile_encoder_cache START n_items={len(dummy_mm_inputs)} "
            f"modalities={[item[0] for item in dummy_mm_inputs[:4]]}"
        )
        try:
            _wrap_vision()
        except Exception as exc:  # noqa: BLE001
            _trace(f"VISION_WRAP_FAILED {type(exc).__name__}: {exc}")
        model = getattr(self, "model", None)
        saved_embed = None
        if model is not None:
            try:
                saved_embed = _install_embed_trace(model)
            except Exception as exc:  # noqa: BLE001
                _trace(f"EMBED_WRAP_FAILED {type(exc).__name__}: {exc}")
        stop = threading.Event()
        threading.Thread(
            target=_watchdog, args=(stop, started), name="ascend-encoder-trace", daemon=True
        ).start()
        try:
            result = _original_profile_encoder_cache(self, *args, **kwargs)
            _sync()
            _trace(f"profile_encoder_cache DONE elapsed={time.monotonic() - started:.1f}s")
            return result
        finally:
            _STATE["profiling"] = False
            stop.set()
            if model is not None:
                _restore_embed_trace(model, saved_embed)

    def _execute_mm_encoder(self, *args, **kwargs):
        if not _STATE["profiling"]:
            return _original_execute_mm_encoder(self, *args, **kwargs)
        mm_kwargs = args[0] if args else kwargs.get("mm_kwargs", [])
        _trace(f"execute_mm_encoder START n={len(mm_kwargs)}")
        result = _original_execute_mm_encoder(self, *args, **kwargs)
        _sync()
        _trace(f"execute_mm_encoder DONE n={len(result)}")
        return result

    encoder_runner.EncoderRunner.profile_encoder_cache = _profile_encoder_cache
    encoder_runner.EncoderRunner.execute_mm_encoder = _execute_mm_encoder
