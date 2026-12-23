# SPDX-License-Identifier: Apache-2.0
"""Check DeepSeek-V3.2 BF16 indexer recovery on two A2 devices and a fresh host_tcp store."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BLOCK = 128
PREFIX = 3 * BLOCK
LAYERS = 2


class PageAudit:
    """Hooks run only inside a dedicated single-request, eager test worker."""

    def observe_pages(self, length):
        import torch

        from vllm_ascend.attention.indexer import DeviceOperator
        from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps

        select = DeviceOperator.indexer_select_post_process
        gather = HiSparseNPUOps._gather
        self.observations = []
        self.test_pages = []
        self.checked_rows = 0

        def audit_select(*args, **kwargs):
            result = select(*args, **kwargs)
            if args[9].numel() == 1 and args[9].item() == length:
                cache = args[4][args[5]]
                page_size = cache.size(1)
                assert page_size == BLOCK and cache.device.type == "npu"
                block_ids = args[7].block_table[0, : PREFIX // page_size].tolist()
                pages = [cache[i] for i in block_ids]
                self.test_pages.extend(pages)

                def digest(tensor):
                    return hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

                self.observations.append(
                    {
                        "pages": [digest(page) for page in pages],
                        "topk": digest(result),
                        "bytes": sum(page.numel() * page.element_size() for page in pages),
                    }
                )
            return result

        def audit_gather(ops, host, hot, src, dst, counts, mask, state, attention, attention_block):
            gather(ops, host, hot, src, dst, counts, mask, state, attention, attention_block)
            if src.shape[0] == 1:
                source, dest = src.cpu(), dst.cpu()
                valid = (source >= 0) & (source < len(host)) & (dest >= 0) & (dest < hot.size(0) * hot.size(1))
                if counts is None:
                    valid &= mask.cpu().bool()
                else:
                    valid &= torch.arange(src.shape[1]) < counts.cpu()[:, None]
                if state is not None:
                    valid &= state.cpu().view(-1, 1) >= 0
                source, dest = source[valid].long(), dest[valid].long()
                if dest.numel():
                    actual = hot[(dest // hot.size(1)).to(hot.device), (dest % hot.size(1)).to(hot.device)]
                    expected = host[source].contiguous().view(torch.uint8)
                    assert torch.equal(actual.cpu().contiguous().view(torch.uint8), expected)
                    self.checked_rows += dest.numel()

        DeviceOperator.indexer_select_post_process = staticmethod(audit_select)
        HiSparseNPUOps._gather = audit_gather

    def page_results(self):
        return {"layers": list(self.observations), "verified_main_rows": self.checked_rows}

    def clear_observed_pages(self):
        import torch

        assert len(self.test_pages) == LAYERS * PREFIX // BLOCK
        for page in self.test_pages:
            assert torch.count_nonzero(page).item() > 0
            page.zero_()
            assert torch.count_nonzero(page).item() == 0
        count = len(self.test_pages)
        self.test_pages.clear()
        self.observations.clear()
        self.checked_rows = 0
        return count


def run_engine(role, directory, model, store_connector, cold_reads):
    from vllm import LLM, SamplingParams

    store = {
        "kv_connector": store_connector,
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "backend": "memcache",
            "lookup_rpc_port": int(os.environ["DS_LOOKUP_PORT"]),
            "save_decode_cache": True,
            "discard_partial_chunks": True,
            "load_async": True,
            "use_layerwise": False,
        },
    }
    if store_connector == "AscendUnifiedMemoryPoolConnector":
        store["kv_connector_extra_config"].update(
            mode="ascend", cache_prefix="ds-cold-probe", store_tp_size=1, enable_lookup=True, load_async=False
        )
    hisparse = {
        "kv_connector": "HiSparseConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"host_pool_gib": 0.1},
    }
    transfer = (
        hisparse
        if role == "control"
        else {
            "kv_connector": "MultiConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"connectors": [hisparse, store]},
        }
    )
    llm = LLM(
        model=model,
        load_format="dummy",
        seed=0,
        dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        block_size=BLOCK,
        max_model_len=512,
        max_num_batched_tokens=512,
        max_num_seqs=1,
        gpu_memory_utilization=0.16,
        enforce_eager=True,
        enable_prefix_caching=True,
        attention_config={"indexer_kv_dtype": "bf16", "hisparse_config": {"eager_host_mirror": True}},
        worker_extension_cls=f"{Path(__file__).stem}.PageAudit",
        kv_transfer_config=transfer,
    )
    try:
        ids = list(range(10, 10 + PREFIX - 1))
        inspect_length = PREFIX
        if role != "writer":
            writer = json.loads((directory / "writer.json").read_text())
            ids += writer["tokens"][:1] + [860, 861]
            inspect_length = len(ids) + 1
        llm.collective_rpc("observe_pages", args=(inspect_length,))
        prompts = [{"prompt_token_ids": ids}]
        sampling = SamplingParams(temperature=0, max_tokens=6, ignore_eos=True)
        output = llm.generate(prompts, sampling, use_tqdm=False)[0]
        result = {
            "role": role,
            "prompt_len": len(ids),
            "cached": output.num_cached_tokens,
            "tokens": list(output.outputs[0].token_ids),
            **llm.collective_rpc("page_results")[0],
        }
        if role == "writer":
            assert llm.reset_prefix_cache(reset_connector=False), "local prefix cache reset failed"
            result["zeroed_indexer_pages"] = llm.collective_rpc("clear_observed_pages")[0]
        if role == "reader":
            total_rows = result["verified_main_rows"]
            assert result["cached"] == PREFIX and total_rows > 0
            started = time.monotonic()
            for _ in range(1, cold_reads):
                assert llm.reset_prefix_cache(reset_connector=False)
                assert llm.collective_rpc("clear_observed_pages") == [LAYERS * (PREFIX // BLOCK)]
                output = llm.generate(prompts, sampling, use_tqdm=False)[0]
                audit = llm.collective_rpc("page_results")[0]
                assert output.num_cached_tokens == PREFIX and list(output.outputs[0].token_ids) == result["tokens"]
                assert audit["layers"] == result["layers"] and audit["verified_main_rows"] > 0
                total_rows += audit["verified_main_rows"]
            result.update(
                cold_reads=cold_reads,
                total_verified_main_rows=total_rows,
                repeat_elapsed_seconds=round(time.monotonic() - started, 3),
            )
        path = directory / f"{role}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result))
        tmp.rename(path)
        if role == "writer":
            # The embedded MemCache provider owns the host allocation until shutdown.
            while not (directory / "release").exists():
                time.sleep(0.5)
    finally:
        llm.llm_engine.engine_core.shutdown()


def verify(directory):
    writer, reader, control = [
        json.loads((directory / f"{role}.json").read_text()) for role in ("writer", "reader", "control")
    ]
    assert writer["zeroed_indexer_pages"] == 6 and writer["cached"] == control["cached"] == 0
    assert reader["cached"] == PREFIX
    assert len(reader["tokens"]) == 6 and reader["tokens"] == control["tokens"]
    assert len(reader["layers"]) == LAYERS
    assert reader["verified_main_rows"] > 0
    for written, restored, recomputed in zip(writer["layers"], reader["layers"], control["layers"], strict=True):
        assert len(written["pages"]) == 3 and written["pages"] == restored["pages"] == recomputed["pages"]
        assert written["bytes"] == restored["bytes"] == recomputed["bytes"] == PREFIX * 128 * 2
        assert restored["topk"] == recomputed["topk"]
    print(
        f"PASS cold_prefix={reader['cached']} cleared_pages=6 indexer_bytes=196608 "
        f"topk_layers=2 continuation_tokens=6 verified_main_rows={reader['verified_main_rows']}",
        flush=True,
    )


def experiment(args):
    from vllm.utils.network_utils import get_open_port

    from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
    from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager

    directory = Path(tempfile.mkdtemp(prefix="ds-indexer-host-"))
    print(f"Evidence directory {directory}", flush=True)
    config = MemcacheKVPoolConfig(
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        config={
            "meta": {"ock.mmc.log_level": "info"},
            "local": {
                "ock.mmc.log_level": "info",
                "ock.mmc.local_service.world_size": 256,
                "ock.mmc.local_service.protocol": "host_tcp",
                "ock.mmc.local_service.dram.size": "1GB",
            },
        },
    )
    with SingleNodeMemcacheManager(config, directory.name) as pool:

        def start(role, device):
            env = {
                **os.environ,
                **pool.server_envs,
                "PYTHONHASHSEED": "141",
                "ASCEND_RT_VISIBLE_DEVICES": str(device),
                "DS_LOOKUP_PORT": str(get_open_port()),
                "PYTHONPATH": os.pathsep.join([str(Path(__file__).resolve().parent), os.environ.get("PYTHONPATH", "")]),
            }
            with (directory / f"{role}.log").open("w") as log:
                return subprocess.Popen(
                    [
                        sys.executable,
                        __file__,
                        "--role",
                        role,
                        "--directory",
                        str(directory),
                        "--model",
                        args.model,
                        "--store-connector",
                        args.store_connector,
                        "--cold-reads",
                        str(args.cold_reads),
                    ],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )

        writer = start("writer", args.writer_device)
        try:
            deadline = time.monotonic() + 300
            while not (directory / "writer.json").exists():
                if writer.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"Writer failed or timed out. See {directory}/writer.log")
                time.sleep(0.5)
            for role in ("reader", "control"):
                proc = start(role, args.reader_device)
                try:
                    if proc.wait(timeout=300 + (args.cold_reads * 2 if role == "reader" else 0)):
                        raise RuntimeError(f"{role} failed. See {directory}/{role}.log")
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait(timeout=30)
            verify(directory)
        finally:
            (directory / "release").touch()
            try:
                writer.wait(timeout=60)
            except subprocess.TimeoutExpired:
                writer.terminate()
                writer.wait(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/inputs/deepseek-v32-mini")
    parser.add_argument(
        "--store-connector",
        choices=["AscendStoreConnector", "AscendUnifiedMemoryPoolConnector"],
        default="AscendStoreConnector",
    )
    parser.add_argument("--cold-reads", type=int, default=1, help="Reader requests, resetting local pages between runs")
    parser.add_argument("--writer-device", type=int, default=0)
    parser.add_argument("--reader-device", type=int, default=1)
    parser.add_argument("--role", choices=["writer", "reader", "control"])
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args()
    if args.cold_reads < 1:
        parser.error("--cold-reads must be positive")
    if args.role:
        run_engine(args.role, args.directory, args.model, args.store_connector, args.cold_reads)
    elif args.writer_device == args.reader_device:
        parser.error("select two different A2 devices")
    else:
        experiment(args)
