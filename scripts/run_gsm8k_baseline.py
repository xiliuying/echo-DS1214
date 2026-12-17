#!/usr/bin/env python3
"""Small, reproducible GSM8K smoke baseline against an OpenAI-compatible API."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path


def parse_number(text: str) -> str | None:
    value = text.strip().replace(",", "").replace("$", "")
    value = value.rstrip(".")
    try:
        number = float(value)
    except ValueError:
        return None
    if number.is_integer():
        return str(int(number))
    return format(number, ".12g")


def expected_answer(answer: str) -> str | None:
    match = re.search(r"####\s*\$?(-?[\d,]+(?:\.\d+)?)", answer)
    return parse_number(match.group(1)) if match else None


def predicted_answer(answer: str) -> str | None:
    # Score only an explicitly marked final answer, so intermediate arithmetic
    # in the model's reasoning cannot accidentally count as the answer.
    match = re.search(r"####\s*\$?(-?[\d,]+(?:\.\d+)?)", answer)
    return parse_number(match.group(1)) if match else None


def chat_completion(base_url: str, model: str, question: str, max_tokens: int) -> dict:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Solve this math word problem. Show enough work to be clear. "
                    "At the very end, put the final numeric answer on its own line "
                    "in exactly this format: #### number\n\n"
                    f"Problem: {question}"
                ),
            }
        ],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail[:2000]}") from exc
    elapsed = time.perf_counter() - started
    choice = body["choices"][0]
    content = choice.get("message", {}).get("content") or ""
    usage = body.get("usage") or {}
    return {
        "text": content,
        "finish_reason": choice.get("finish_reason"),
        "elapsed_seconds": elapsed,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()

    raw_dataset = args.dataset.read_bytes()
    dataset_sha256 = hashlib.sha256(raw_dataset).hexdigest()
    records = [
        json.loads(line)
        for line in raw_dataset.decode("utf-8").splitlines()
        if line.strip()
    ][: args.limit]
    if not records:
        raise SystemExit("Dataset has no JSONL records")

    results = []
    for index, record in enumerate(records, start=1):
        response = chat_completion(
            args.base_url, args.model, record["question"], args.max_tokens
        )
        expected = expected_answer(record["answer"])
        predicted = predicted_answer(response["text"])
        result = {
            "index": index,
            "expected": expected,
            "predicted": predicted,
            "correct": predicted is not None and predicted == expected,
            "finish_reason": response["finish_reason"],
            "elapsed_seconds": round(response["elapsed_seconds"], 4),
            "prompt_tokens": response["prompt_tokens"],
            "completion_tokens": response["completion_tokens"],
            "question": record["question"],
            "response": response["text"],
        }
        results.append(result)
        print(
            f"{index:02d}/{len(records)} correct={result['correct']} "
            f"latency={result['elapsed_seconds']:.2f}s "
            f"completion_tokens={result['completion_tokens']} "
            f"answer={predicted!r} expected={expected!r}",
            flush=True,
        )

    latencies = [item["elapsed_seconds"] for item in results]
    completion_counts = [
        item["completion_tokens"]
        for item in results
        if isinstance(item["completion_tokens"], int)
    ]
    decode_rates = [
        item["completion_tokens"] / item["elapsed_seconds"]
        for item in results
        if isinstance(item["completion_tokens"], int)
        and item["elapsed_seconds"] > 0
    ]
    summary = {
        "dataset": str(args.dataset),
        "dataset_sha256": dataset_sha256,
        "base_url": args.base_url,
        "model": args.model,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": args.max_tokens,
        "sample_count": len(results),
        "correct_count": sum(item["correct"] for item in results),
        "accuracy": sum(item["correct"] for item in results) / len(results),
        "mean_request_latency_seconds": round(statistics.mean(latencies), 4),
        "median_request_latency_seconds": round(statistics.median(latencies), 4),
        "mean_completion_tokens": (
            round(statistics.mean(completion_counts), 2) if completion_counts else None
        ),
        "mean_completion_tokens_per_second": (
            round(statistics.mean(decode_rates), 3) if decode_rates else None
        ),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, ensure_ascii=False, indent=2))
    print(f"result_file={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
