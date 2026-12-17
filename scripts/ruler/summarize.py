"""Audit the local RULER chat archive and export tables, without a GPU."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import median

from measure import parse_cache


def audit_sample(out, item, log):
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    req = json.loads((out / "request.json").read_text(encoding="utf-8"))
    if req["messages"] != [{"role": "user", "content": item["input"]}]:
        raise ValueError(f"Wrong request: {out}")
    raw = (out / "response.sse").read_text(encoding="utf-8").splitlines()
    data = [v[5:].strip() for v in raw if v.startswith("data:")]
    if not data or data.pop() != "[DONE]":
        raise ValueError(f"Missing DONE: {out}")
    events = list(map(json.loads, data))
    content = "".join(c["delta"].get("content") or ""
                      for ev in events for c in ev.get("choices", []))
    usage = next(ev["usage"] for ev in reversed(events) if ev.get("usage"))
    lo, hi = result["log_range"]
    cache = parse_cache(log[lo:hi].decode(errors="replace"))
    ref, = item["outputs"]
    hit = ref in content
    single = re.findall(r"\d+", content) == [ref]
    if (result["content"], result["usage"], result["cache"], result["ref"],
        result["hit"], result["single_number"]) != (content, usage, cache, ref, hit, single):
        raise ValueError(f"Result differs from raw files: {out}")
    return dict(index=item["index"], expected=ref, answer=content, hit=hit, single_number=single,
                prompt=usage["prompt_tokens"], output=usage["completion_tokens"],
                first_text_s=result["first_text_s"], total_s=result["total_s"],
                finish=result["finish_reason"], full=cache["#full token"],
                window=cache["#window_128 token"], full_fraction=cache["full token usage"],
                cached=cache["#cached-token"], position=item["token_position_answer"])


def summarize(root):
    log = (root / "server.log").read_bytes()
    records, groups, peaks = [], {}, {}
    with (root / "gpu.csv").open() as gpu:
        for sample in csv.reader(gpu):
            if len(sample) == 4:
                _, idx, mib, _ = sample
                peaks[idx.strip()] = max(int(mib), peaks.get(idx.strip(), 0))
    for length in (4096, 16384, 32768):
        folder = root / str(length)
        src = (folder / "validation.jsonl").read_bytes()
        data = list(map(json.loads, src.splitlines()))
        if [d["index"] for d in data] != list(range(4)):
            raise ValueError("Expected four samples")
        rows = [audit_sample(folder / str(d["index"]), d, log) for d in data]
        records.extend(dict(budget=length, **r) for r in rows)
        groups[length] = dict(
            sha256=hashlib.sha256(src).hexdigest(),
            hits=sum(r["hit"] for r in rows), single_number=sum(r["single_number"] for r in rows),
            prompt_range=[min(r["prompt"] for r in rows), max(r["prompt"] for r in rows)],
            output_tokens=sum(r["output"] for r in rows),
            max_full=max((r["full"] for r in rows if r["full"] is not None), default=None),
            **{f"{k}_median_{part}": median(r[k] for r in selected)
               for k in ("first_text_s", "total_s")
               for part, selected in (("all", rows), ("last3", rows[1:]))
               if all(r[k] is not None for r in selected)})
    return records, dict(results=groups, gpu_peak_mib=peaks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    root = parser.parse_args().run
    records, report = summarize(root)
    with (root / "samples.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
