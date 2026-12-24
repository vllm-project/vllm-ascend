#!/usr/bin/env python3
"""按eager诊断快照读取真实Store页，与CopySFA安装后的HBM字节对拍（需CPU torch）。"""
import argparse
import csv
import json
from pathlib import Path
import struct
from types import SimpleNamespace

from dump_remote_kv import MAX_PAGES, OPEN, PAGE_TOKENS, TOKEN_BYTES, call, read_pages


def page_ranges(tokens):
    """只读实际miss涉及的页；相邻页最多合并16页，不扫描整个请求。"""
    pages = sorted({token // PAGE_TOKENS for token in tokens})
    start = previous = None
    for page in pages:
        if start is not None and (page != previous + 1 or page - start >= MAX_PAGES):
            yield start, previous - start + 1
            start = None
        if start is None:
            start = page
        previous = page
    if start is not None:
        yield start, previous - start + 1


def fetch_kv(endpoint, metadata, tokens):
    args = SimpleNamespace(endpoint=endpoint, store_id=int(metadata["store_id"]),
                           request_handle=int(metadata["request_handle"]))
    version, layer = int(metadata["kv_version"]), int(metadata["payload_layer"])
    if args.store_id <= 0 or args.request_handle <= 0 or version <= 0 or layer < 0:
        raise ValueError("快照Store/handle/version/layer无效，禁止退回最新版本")
    header = call(endpoint, args.store_id, OPEN, b"")
    store, layers, _, _, features = struct.unpack("<QIIIQ", header)
    if store != args.store_id or layer >= layers or not features & (1 << 5):
        raise ValueError("Store身份/层数/DEBUG_READ能力不匹配；请保留原服务或更新Store")
    result = bytearray(len(tokens) * TOKEN_BYTES)
    per_page = {}
    for ordinal, token in enumerate(tokens):
        per_page.setdefault(token // PAGE_TOKENS, []).append((ordinal, token % PAGE_TOKENS))
    done_pages = None
    for first, count in page_ranges(tokens):
        meta, raw = read_pages(args, layer, first, count, version)
        if done_pages is not None and meta["done_pages"] != done_pages:
            raise ValueError("同一版本的PUT_DONE页数发生变化")
        done_pages = meta["done_pages"]
        for page in range(first, first + count):
            for ordinal, offset in per_page[page]:
                source = ((page - first) * PAGE_TOKENS + offset) * TOKEN_BYTES
                result[ordinal * TOKEN_BYTES:(ordinal + 1) * TOKEN_BYTES] = raw[source:source + TOKEN_BYTES]
    return result


def check_snapshot(torch, path, endpoint, output, index, dump_only):
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    meta, records = snapshot["metadata"], snapshot["records"]
    if records.dtype != torch.int32 or records.ndim != 2 or records.shape[1] != 3:
        raise ValueError("records应为INT32[M,3] token/slot/victim")
    tokens = records[:, 0].tolist()
    if len(set(tokens)) != len(tokens) or any(token < 0 for token in tokens):
        raise ValueError("miss tokens包含重复或负数")
    if (len(tokens) != meta["fetch_tokens"] or len(tokens) * TOKEN_BYTES != meta["payload_bytes"]
            or meta["status"] != 0 or meta["generation"] != meta["completion"]):
        raise ValueError("快照miss数、字节数或completion/status不一致")
    if not set(tokens) <= set(snapshot["logical_topk"].flatten().tolist()):
        raise ValueError("miss不是当前逻辑TopK的子集")
    if "sent_topk" in snapshot and not torch.equal(snapshot["sent_topk"], snapshot["logical_topk"]):
        raise ValueError("实际发送TopK与逻辑TopK不同")
    row = dict(snapshot=str(path), **{key: meta[key] for key in (
        "step", "dp", "tp", "source_layer", "payload_layer", "pool_row", "request_handle",
        "store_id", "kv_version", "generation", "fetch_tokens")})
    row.update(status="no_misses", compared_tokens=0, mismatch_tokens=0, mismatch_bytes=0,
               first_mismatch=None, dump=None, error=None)
    if not tokens:
        return row
    raw = fetch_kv(endpoint, meta, tokens)
    name = f"{index:05d}_{path.stem}"
    dump = output / (name + ".bin")
    dump.write_bytes(raw)
    dump.with_suffix(".json").write_text(json.dumps(dict(
        metadata=meta, shape=[len(tokens), TOKEN_BYTES], dtype="uint8", complete=True,
        token_ids=tokens, destination_slots=records[:, 1].tolist(),
        source="Store DEBUG_READ", reference=str(path)), ensure_ascii=False, indent=2) + "\n")
    row["dump"] = dump.name
    if dump_only:
        row["status"] = "dumped_not_verified"
        return row
    if "installed_kv" not in snapshot:
        row.update(status="missing_reference", error="旧快照无HBM字节；启用debug.capture_kv后重跑")
        return row
    expected = snapshot["installed_kv"]
    if expected.dtype != torch.uint8 or tuple(expected.shape) != (len(tokens), TOKEN_BYTES):
        raise ValueError("installed_kv应为UINT8[M,656]；禁止FP8数值转换")
    remote = torch.frombuffer(raw, dtype=torch.uint8).reshape(len(tokens), TOKEN_BYTES)
    mismatch = remote != expected
    row.update(compared_tokens=len(tokens), mismatch_tokens=int(mismatch.any(dim=1).sum()),
               mismatch_bytes=int(mismatch.sum()), status="pass" if not bool(mismatch.any()) else "fail")
    if row["mismatch_bytes"]:
        ordinal, byte = mismatch.nonzero()[0].tolist()
        row["first_mismatch"] = dict(ordinal=ordinal, token=tokens[ordinal],
                                    slot=int(records[ordinal, 1]), byte=byte,
                                    store=int(remote[ordinal, byte]), installed=int(expected[ordinal, byte]))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote-shared-config", type=Path, help="读取store_endpoint与debug.directory")
    parser.add_argument("--debug-dir", type=Path, help="覆盖debug.directory；递归查找step*_layer*_row*_gen*.pt")
    parser.add_argument("--endpoint", help="覆盖Store控制地址；不是DU端口，不改变身份校验")
    parser.add_argument("--output", type=Path, required=True, help="新目录，保存Store miss字节和汇总")
    parser.add_argument("--dump-only", action="store_true", help="只dump，明确不声称KV对拍通过")
    args = parser.parse_args()
    config = json.loads(args.remote_shared_config.read_text()) if args.remote_shared_config else {}
    directory = args.debug_dir or config.get("debug", {}).get("directory")
    endpoint = args.endpoint or config.get("store_endpoint")
    if not directory or not endpoint:
        parser.error("需要配置文件，或同时指定--debug-dir和--endpoint")
    # 相对debug.directory与框架保持一致：相对启动时cwd，不是配置文件所在目录。
    paths = sorted(Path(directory).rglob("step*_layer*_row*_gen*.pt"))
    if not paths:
        parser.error(f"{directory}没有请求快照；请检查实际debug目录和rank子目录")
    import torch  # 只需CPU torch，不导入torch_npu或框架/算子扩展。

    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, path in enumerate(paths):
        try:
            row = check_snapshot(torch, path, endpoint, args.output, index, args.dump_only)
        except Exception as error:
            row = dict(snapshot=str(path), status="error", error=str(error))
        rows.append(row)
        print("DSA_KV_CHECK " + json.dumps(row, ensure_ascii=False), flush=True)
    failures = sum(row["status"] in ("error", "fail") for row in rows)
    missing = sum(row["status"] == "missing_reference" for row in rows)
    compared = sum(row.get("compared_tokens", 0) for row in rows)
    summary = dict(snapshots=len(rows), compared_tokens=compared, failed=failures, missing_reference=missing,
                   no_miss_snapshots=sum(row["status"] == "no_misses" for row in rows),
                   status="fail" if failures else "dumped_not_verified" if args.dump_only else
                   "incomplete" if missing or not compared else "pass",
                   scope="Store KV vs post-CopySFA HBM misses; not pre-PUT producer or attention accuracy")
    (args.output / "report.json").write_text(json.dumps(dict(summary=summary, results=rows),
                                                       ensure_ascii=False, indent=2) + "\n")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (args.output / "summary.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print("DSA_KV_CHECK_SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 1 if failures else 2 if summary["status"] == "incomplete" else 0


if __name__ == "__main__":
    raise SystemExit(main())
