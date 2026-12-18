"""Validate raw v9 streams, inputs, counts, pool sizes and per-pass timing."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ruler"))
from summarize import audit_sample


def pool_summary(records):
    if not records:
        return None
    if len(records) != 8:
        raise ValueError("Partial GPU inventory")
    sizes = []
    devices = set()
    for inv in records:
        groups = Counter()
        buffers = inv["buffers"]
        devices.add(buffers[0]["device"])
        for buf in buffers:
            if not buf["cuda"] or buf["device"] != buffers[0]["device"]:
                raise ValueError("Unexpected buffer device")
            groups[buf["group"]] += buf["bytes"]
        if sum(groups.values()) != inv["total"]:
            raise ValueError("Storage sum inconsistent")
        sizes.append(groups)
    if len(devices) != 8 or any(group != sizes[0] for group in sizes):
        raise ValueError("Devices or buffer sizes differ")
    # Paged V4.1 pools only: measure page stride, do not count padding pages
    # allocated by the service at start as pages actively held by a query.
    stride = Counter()
    for buf in records[0]["buffers"]:
        name = buf["group"]
        if name in ("kv1", "kv2", "index1", "index2"):
            ratio = int(name[-1])
            if buf["bytes"] % buf["shape"][0]:
                raise ValueError("Non-integral page size")
            stride[name] += buf["bytes"] // buf["shape"][0] / (buf["page"] * ratio)
    return dict(per_device_bytes=dict(sizes[0]), total_per_device=sum(sizes[0].values()),
                all_devices=sum(sum(group.values()) for group in sizes),
                bytes_per_full_slot=dict(stride), sources=records[0]["sources"])


def audit(root):
    log = (root / "server.log").read_bytes()
    observations = [json.loads(line) for file in sorted(root.glob("observer-*.jsonl"))
                    for line in file.read_text().splitlines()]
    pools = pool_summary([r for r in observations if r["event"] == "pool"])
    peaks = Counter()
    with (root / "gpu.csv").open() as f:
        for row in csv.reader(f):
            if len(row) == 4:
                _, idx, used, _ = row
                peaks[idx.strip()] = max(peaks[idx.strip()], int(used))
    stats = dict(events=dict(Counter(r["event"] for r in observations)),
                 pool=pools, gpu_peak_mib=dict(peaks), rounds={})
    results, first = [], {}
    for phase in ("initial", "replay"):
        if not (root / phase).exists():
            continue
        groups = {}
        for folder in sorted((root / phase).iterdir(), key=lambda p: int(p.name)):
            src = (folder / "validation.jsonl").read_bytes()
            rows = []
            data = list(map(json.loads, src.splitlines()))
            if [r["index"] for r in data] != list(range(4)):
                raise ValueError("Expected four ordered samples")
            for item in data:
                out = folder / str(item["index"])
                row = audit_sample(out, item, log)
                r = json.loads((out / "result.json").read_bytes())
                a, b = r["log_range"]
                segment = log[a:b].decode(errors="replace")
                prefill = sum(map(int, re.findall(r"#new-token: (\d+)", segment)))
                if row["prompt"] != prefill or row["cached"] != 0 or row["finish"] != "stop":
                    raise ValueError(f"Check prefill/caching/finish: {out}")
                key = (folder.name, item["index"])
                req_hash = hashlib.sha256((out / "request.json").read_bytes()).hexdigest()
                if phase == "initial":
                    first[key] = req_hash, row["answer"]
                if first[key][0] != req_hash:
                    raise ValueError(f"Different replay request: {out}")
                full = row["full"]
                if int(folder.name) >= 65536 and (full is None or full < prefill):
                    raise ValueError("Missing peak full-slot measurement")
                row.update(request_sha256=req_hash, same_text=row["answer"] == first[key][1],
                           estimated_history_bytes=(full * sum(pools["bytes_per_full_slot"].values())
                                                    if full and pools else None))
                rows.append(row)
                results.append(dict(phase=phase, budget=int(folder.name), **row))
            groups[folder.name] = dict(
                sha256=hashlib.sha256(src).hexdigest(),
                hits=sum(x["hit"] for x in rows), strict=sum(x["single_number"] for x in rows),
                same=sum(x["same_text"] for x in rows),
                input_range=[min(x["prompt"] for x in rows), max(x["prompt"] for x in rows)],
                full_max=max((x["full"] for x in rows if x["full"] is not None), default=None),
                first_s=median(x["first_text_s"] for x in rows),
                total_s=median(x["total_s"] for x in rows))
        stats["rounds"][phase] = groups
    return stats, results


if __name__ == "__main__":
    root = Path(sys.argv[1])
    stats, rows = audit(root)
    (root / "summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    if rows:
        with (root / "samples.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(root.name, stats["events"], len(rows), "requests validated")
