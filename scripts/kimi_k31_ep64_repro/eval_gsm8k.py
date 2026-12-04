"""Concurrent N-node GSM8K accuracy and garbled-output evaluator for Kimi K3.1 Pro."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from pathlib import Path

import httpx


def extract_gold(answer: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", answer)
    return m.group(1).replace(",", "").strip() if m else ""


def extract_pred(text: str) -> str:
    if not text:
        return ""
    m = re.findall(r"####\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m[-1].replace(",", "").strip()
    m = re.findall(r"\\boxed\{([^}]*)\}", text)
    if m:
        nums = re.findall(r"[-+]?[\d,]+(?:\.\d+)?", m[-1])
        if nums:
            return nums[-1].replace(",", "").strip()
    nums = re.findall(r"[-+]?[\d,]+(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else ""


def is_garbled(text: str) -> bool:
    if not text or len(text.strip()) < 5:
        return True
    if "\ufffd" in text:
        return True
    return bool(re.search(r"(.{1,6})\1{25,}", text))


def numbers_match(pred: str, gold: str) -> bool:
    if not pred or not gold:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except ValueError:
        return pred == gold


async def main_async(args: argparse.Namespace) -> None:
    node_ips = [ip.strip() for ip in args.node_ips.split(",") if ip.strip()]
    if not node_ips:
        raise ValueError("--node-ips must contain at least one IP or hostname")

    items = [json.loads(line) for line in Path(args.dataset).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        items = items[: args.limit]

    sem = asyncio.Semaphore(args.concurrency)
    results: list[dict] = [{} for _ in items]
    t0 = time.monotonic()

    async with httpx.AsyncClient(
        limits=httpx.Limits(max_connections=args.concurrency + 32),
        timeout=httpx.Timeout(connect=20, read=240, write=30, pool=30),
        trust_env=False,
    ) as client:

        async def eval_one(idx: int, item: dict) -> None:
            ip = node_ips[idx % len(node_ips)]
            url = f"http://{ip}:{args.port}/v1/chat/completions"
            payload = {
                "model": args.model,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Solve the following math problem step by step, and end with "
                            "'#### <final number>'.\n\n" + item["question"]
                        ),
                    }
                ],
                "temperature": 0.0,
                "max_tokens": args.max_tokens,
            }
            async with sem:
                try:
                    resp = await client.post(url, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    msg = data["choices"][0]["message"]
                    content = msg.get("content") or ""
                    reasoning = msg.get("reasoning_content") or ""
                    full_text = content if content.strip() else reasoning
                    gold = extract_gold(item["answer"])
                    pred = extract_pred(content) if content.strip() else ""
                    if not pred and reasoning.strip():
                        pred = extract_pred(reasoning)
                    results[idx] = {
                        "idx": idx,
                        "gold": gold,
                        "pred": pred,
                        "correct": numbers_match(pred, gold),
                        "garbled": is_garbled(full_text),
                        "finish_reason": data["choices"][0].get("finish_reason"),
                        "completion_tokens": data.get("usage", {}).get("completion_tokens"),
                        "sample": full_text[:300],
                    }
                except Exception as exc:
                    results[idx] = {"idx": idx, "error": str(exc), "correct": False, "garbled": False}

        await asyncio.gather(*(eval_one(i, it) for i, it in enumerate(items)))

    elapsed = time.monotonic() - t0
    errors = sum(1 for r in results if "error" in r)
    correct = sum(1 for r in results if r.get("correct"))
    garbled = sum(1 for r in results if r.get("garbled"))
    valid = len(results) - errors
    acc = (correct / valid * 100.0) if valid else 0.0
    summary = {
        "node_ips": node_ips,
        "total": len(results),
        "valid": valid,
        "errors": errors,
        "correct": correct,
        "accuracy_pct": round(acc, 2),
        "garbled_count": garbled,
        "elapsed_s": round(elapsed, 2),
        "samples": results[:5],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrent N-node GSM8K evaluator for Kimi K3.1 Pro")
    parser.add_argument("--dataset", required=True, help="Path to GSM8K.jsonl")
    parser.add_argument("--node-ips", required=True, help="Comma-separated server IPs/hostnames")
    parser.add_argument("--port", type=int, default=21264)
    parser.add_argument("--model", default="kimi")
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--out", required=True, help="Output JSON path")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
