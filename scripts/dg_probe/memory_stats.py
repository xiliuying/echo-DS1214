"""Group independent PyTorch allocator observations by benchmark request."""
import datetime
import json
from pathlib import Path
import sys


def summarize(folder):
    logs = sorted(folder.glob("allocator-*.jsonl"))
    if len(logs) != 8:
        raise ValueError("Expected eight independent workers")
    events = [list(map(json.loads, f.read_text().splitlines())) for f in logs]
    samples = {}
    for p in sorted(folder.glob("sample-*/result.json")):
        result = json.loads(p.read_bytes())
        if not result["single_number"]:
            raise ValueError("Memory diagnostic answer mismatch")
        a, b = [datetime.datetime.fromisoformat(result[k]).timestamp()
                for k in ("started", "ended")]
        per_gpu = []
        for series in events:
            inside = [r for r in series if a <= r["ts"] <= b]
            if not inside:
                raise ValueError(f"No observations in {p}")
            last = inside[-1]
            per_gpu.append(dict(
                device=last["device"], count=len(inside), allocated=last["allocated_bytes.all.current"],
                reserved=last["reserved_bytes.all.current"],
                inactive_split=last["inactive_split_bytes.all.current"],
                max_allocated_since_start=last["allocated_bytes.all.peak"],
                max_reserved_since_start=last["reserved_bytes.all.peak"],
                retries=last["num_alloc_retries"], oom=last["num_ooms"]))
        samples[p.parent.name] = per_gpu
    if len(samples) != 4:
        raise ValueError("Incomplete memory diagnostic")
    return samples


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = summarize(root)
    (root / "allocation.json").write_text(json.dumps(result, indent=2) + "\n")
    for key, rows in result.items():
        print(key, {field: [round(f(row[field] for row in rows) / 2**20, 3) for f in (min, max)]
                    for field in ("allocated", "reserved", "inactive_split", "max_allocated_since_start")})
