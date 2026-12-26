#!/usr/bin/env python3
"""从Store控制端口读取已PUT_DONE的原始KV；纯标准库，Pool主机无需torch/NPU。"""
import argparse
import json
from pathlib import Path
import shlex
import socket
import struct
import sys

MAGIC, VERSION, OPEN, DEBUG_READ = 0x504B5631, 1, 1, 8
PAGE_TOKENS, TOKEN_BYTES, MAX_PAGES = 128, 656, 16


def recv_exact(sock, count):
    out = bytearray()
    while len(out) < count:
        chunk = sock.recv(count - len(out))
        if not chunk:
            raise RuntimeError("Store连接提前关闭")
        out.extend(chunk)
    return bytes(out)


def call(endpoint, store, op, body):
    host, port = endpoint.rsplit(":", 1)
    with socket.create_connection((host, int(port)), timeout=30) as sock:
        sock.sendall(struct.pack("<IIIIQQ", MAGIC, VERSION, op, 0, store, len(body)) + body)
        magic, version, received_op, status, actual_store, size = struct.unpack("<IIIIQQ", recv_exact(sock, 32))
        if (magic, version, received_op) != (MAGIC, VERSION, op) or (store and actual_store != store):
            raise RuntimeError("Store身份或协议不匹配")
        if size > 64 * 1024 * 1024:
            raise RuntimeError("Store响应过大")
        data = recv_exact(sock, size)
        if status:
            raise RuntimeError(data.decode(errors="replace"))
        return data


def read_pages(args, layer, first, count, version):
    body = struct.pack("<QQIII", args.request_handle, version, layer, first, count)
    data = call(args.endpoint, args.store_id, DEBUG_READ, body)
    if len(data) < 36:
        raise RuntimeError("DEBUG_READ响应缺少header")
    handle, actual_version, pages, actual_layer, start, size, closed = struct.unpack("<QQIIIII", data[:36])
    if ((handle, actual_layer, start, size) != (args.request_handle, layer, first, count)
            or not actual_version or (version and version != actual_version) or closed not in (0, 1)
            or first + count > pages or len(data) != 36 + count * PAGE_TOKENS * TOKEN_BYTES):
        raise RuntimeError("DEBUG_READ版本、页范围或字节数不匹配")
    return dict(store_id=args.store_id, request_handle=handle, version=actual_version,
                done_pages=pages, layer=layer, closed=bool(closed)), data[36:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="Store的host:port，不是DU端口")
    parser.add_argument("--store-id", type=int, required=True)
    parser.add_argument("--request-handle", type=int, required=True)
    parser.add_argument("--layer", required=True, help="层号或all")
    parser.add_argument("--page-start", type=int, default=0)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--page-count", type=int, help="默认1页；内部按最多16页分包")
    selection.add_argument("--all-pages", action="store_true", help="从page-start到固定PUT_DONE版本末尾")
    parser.add_argument("--version", type=int, default=0, help="0取最新；首次响应后固定版本")
    parser.add_argument("--output", type=Path, required=True, help="调用端新目录；拒绝覆盖已有目录")
    args = parser.parse_args()
    if (args.store_id <= 0 or args.request_handle <= 0 or args.version < 0 or args.page_start < 0
            or (args.page_count is not None and args.page_count <= 0)):
        parser.error("身份/页数必须为正数，version/page-start不能为负数")
    print("+ " + shlex.join([sys.executable, *sys.argv]), flush=True)
    header = call(args.endpoint, args.store_id, OPEN, b"")
    store, layers, _, _, features = struct.unpack("<QIIIQ", header)
    if store != args.store_id or not features & (1 << 5):
        raise RuntimeError("Store身份不匹配或不支持DEBUG_READ；需部署新版Store")
    selected = list(range(layers)) if args.layer == "all" else [int(args.layer)]
    if any(layer < 0 or layer >= layers for layer in selected):
        parser.error("layer不在Store范围内")
    version = args.version
    args.output.mkdir(parents=True, exist_ok=False)
    for layer in selected:
        # 首次1页响应确定版本及可读前缀，后续RPC和其它层均固定同一版本。
        meta, raw = read_pages(args, layer, args.page_start, 1, version)
        version = meta["version"]
        count = meta["done_pages"] - args.page_start if args.all_pages else (args.page_count or 1)
        if count > meta["done_pages"] - args.page_start:
            raise ValueError("请求范围超出PUT_DONE版本")
        path = args.output / f"layer{layer}.bin"
        with path.open("xb") as output:
            output.write(raw)
            for offset in range(1, count, MAX_PAGES):
                chunk_meta, raw = read_pages(args, layer, args.page_start + offset, min(MAX_PAGES, count-offset), version)
                if chunk_meta["done_pages"] != meta["done_pages"]:
                    raise RuntimeError("固定版本的可读前缀发生变化")
                output.write(raw)
        meta.update(page_start=args.page_start, page_count=count, shape=[count, PAGE_TOKENS, TOKEN_BYTES],
                    dtype="uint8", bytes=count * PAGE_TOKENS * TOKEN_BYTES, complete=True)
        path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        print("STORE_KV_DUMP_OK " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
