"""Read-only archive verification and request-local KV reuse replay (standard library)."""
import argparse
from collections import defaultdict, OrderedDict
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "ruler"), str(HERE.parent / "dg_probe")]
from audit import pool_summary
from summarize import audit_sample

SOURCES = (2, 8, 14, 20)
HEADS = (2, 8, 14, 20, 24, 28, 32, 36)
LATE = HEADS[3:]
K = 512
MIB = 2**20


def require(test, note):
    if not test:
        raise ValueError(str(note))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def planner_tokens(log):
    return [int(v) for v in re.findall(
        rb"DSV4 memory calculation: [^\n]*?, full_token=(\d+)\b", log)]


def estimate_mib(concurrency, tokens):
    """Extrapolate from this explicit request cap, including reserved and partial pages."""
    require(concurrency > 0 and tokens > 0, "invalid size")
    aligned = (tokens + 255)//256*256
    window = (768*concurrency + 8448 + 256) * 40 * 585
    pair_states = 3 * (2*concurrency + 6) * 4096
    fixed_kv = 4*256*585 + (256 + 3*128 + 4*64)*68
    return (aligned*concurrency*1632.5 + fixed_kv + window + pair_states) / MIB


def check(root):
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(sha(root / name) == digest, name)
    for name in ("STOPPED", "DONE"):
        require((root / name).exists(), name)
    log = (root / "server.log").read_bytes()
    require(not re.search(rb"CUDA out of memory|Traceback \(most recent call last\)", log), root)
    budget = planner_tokens(log)
    records = [json.loads(line) for file in root.glob("observer-*.jsonl")
               for line in file.read_bytes().splitlines()]
    raw = [r for r in records if r["event"] == "pool"]
    pool = pool_summary(raw)
    require(len(budget) == 8 and pool and len({r["full"] for r in raw}) == 1, "inventory")
    require(min(budget) >= raw[0]["full"], "pre-cap budget smaller than allocated pool")
    require(sum(pool["bytes_per_full_slot"].values()) == 1632.5, "layout changed")
    with (root / "gpu.csv").open() as f:
        peak = max(int(r[2]) for r in csv.reader(f) if len(r) == 4)
    return log, dict(run=root.name, full=raw[0]["full"], pool_mib=pool["total_per_device"]/MIB,
                     peak_gpu_mib=peak, min_planner_tokens=min(budget), max_planner_tokens=max(budget),
                     pool=pool)


def inspect_group(g, log):
    meta = read(g / "group.json")
    src = g / "validation.jsonl"
    require(meta["dataset_sha256"] == sha(src), src)
    data = list(map(json.loads, src.read_bytes().splitlines()))
    start, end = meta["start"], read(g / "end.json")["end"]
    seg = log[start:end].decode(errors="replace")
    items = []
    for f in sorted(g.glob("*/request.json")):
        folder = f.parent
        ref = data[int(folder.name)]
        record = read(folder / "result.json")
        if g.name.startswith("extended"):
            response = read(folder / "response.json")
            require(response["usage"] == record["usage"] and
                    read(f)["messages"][0]["content"].startswith(ref["input"] + "\nAfter answering"),
                    f)
            row = dict(index=ref["index"], prompt=record["usage"]["prompt_tokens"],
                       output=record["usage"]["completion_tokens"], finish=record["finish_reason"])
            require(row["finish"] == "length" and row["output"] == 192, f)
        else:
            row = audit_sample(folder, ref, log)
            require(row["finish"] == "stop" and row["cached"] == 0, f)
            row.update(started=record["started"], ended=record["ended"])
        items.append(dict(tag=g.name, request_sha=sha(f), **row))
    require(len(items) == meta["concurrency"], g)
    num = sum(int(v) for v in re.findall(r"#new-token: (\d+)", seg))
    require(num == sum(r["prompt"] for r in items), (g.name, num))
    require(not re.search(r"#cached-token: [1-9]|retract", seg, re.I), g.name)
    return items, seg


def bursts(root, log, stat, samples):
    rows = []
    for key in ["warmup", "burst-32768", "burst-65536", "burst-131072"]:
        items, seg = inspect_group(root / key, log)
        decodes = [s for s in seg.splitlines() if "Decode batch" in s]
        def max_field(field):
            return max(int(v) for line in decodes for v in re.findall(field + r": (\d+)", line))
        starts = [datetime.fromisoformat(r["started"]) for r in items]
        ends = [datetime.fromisoformat(r["ended"]) for r in items]
        peak = max_field("#full token")
        require(peak <= stat["full"] and all("cuda graph: True" in l for l in decodes), key)
        rows.append(dict(run=root.name, group=key, sent=len(items), strict=sum(i["single_number"] for i in items),
                         start_spread_ms=(max(starts)-min(starts)).total_seconds()*1000,
                         concurrent_decode=max_field("#running-req"), queued_decode=max_field("#queue-req"),
                         slots=peak, history_mib=peak*1632.5/MIB, pool_pct=100*peak/stat["full"],
                         first_median_s=median(r["first_text_s"] for r in items),
                         earliest_s=(min(ends)-min(starts)).total_seconds(),
                         batch_s=(max(ends)-min(starts)).total_seconds(),
                         latency_median_s=median(r["total_s"] for r in items),
                         output=sum(r["output"] for r in items)))
        # Overlapping requests share the same server log. Do not attribute peaks to individuals.
        for item in items:
            samples.append(dict(run=root.name, **{k: v for k, v in item.items()
                               if k not in {"full", "window", "full_fraction", "cached"}}))
    return rows


def local_slots(values, bases, ratio, pos):
    size = 256 // ratio
    lookup = {base//256: i for i, base in enumerate(bases)}
    require(len(lookup) == len(bases) == pos//256+1 and
            all(b >= 0 and b % 256 == 0 for b in bases), "bad full page table")
    result = {lookup[v//size]*size+v%size for v in values}
    require(len(values) == len(result) == K and min(result) >= 0 and
            max(result) < (pos+1)//ratio, "padding, repeated slot or future position")
    return result


def verify(step):
    picks = step["picks"]
    require(set(map(int, picks)) == set(range(2, 40)), "missing layer")
    out = {}
    for i in range(2, 40):
        s = str(i)
        owner = max(j for j in SOURCES if j <= i)
        leader = max(j for j in HEADS if j <= i)
        ratio = 2 if i < 20 else 1
        require(step["sources"][s] == step["storage"][s] == owner, ("owner", i))
        require(step["pages"][s] == 256//ratio and step["lengths"][s] == [K], ("shape", i))
        require(picks[s] == picks[str(leader)], ("in-group difference", i))
        if i == leader:
            out[i] = local_slots(picks[s], step["bases"], ratio, step["pos"])
    return out


class LRU:
    """All selected items are probed before eviction, then protected as a batch."""
    def __init__(self, budget):
        self.budget = budget
        self.data = OrderedDict()

    def access(self, chosen):
        require(len(chosen) <= self.budget, "list larger than cache")
        misses = len(chosen - self.data.keys())
        for v in sorted(chosen):
            self.data[v] = None
            self.data.move_to_end(v)
        while len(self.data) > self.budget:
            self.data.popitem(last=False)
        return misses


def analyze(tag, steps, item):
    prompt, output = item["prompt"], item["output"]
    require(len(steps) in (output-1, output) and len({r["req"] for r in steps}) == 1, tag)
    # First generated token comes from prefill. Ignore any scheduled look-ahead past the last output.
    accesses = []
    for i, row in enumerate(steps):
        require(row["pos"] == prompt+i, ("decode gap", tag, i))
        accesses.append(verify(row))
    accesses = accesses[:output-1]
    require(len(accesses) >= 2, "need successive decode calls")
    budgets = (512, 1024, 2048, 2560, 4096, 5120)
    united = {b: LRU(b) for b in budgets}
    independent = {b: {h: LRU(b//5) for h in LATE} for b in (2560, 5120)}
    prefix = dict(kind=tag.split("-")[0], length=int(tag.split("-")[1]),
                  sample=item["index"], tag=tag)
    detail, overlap, memo = [], [], []
    for i, now in enumerate(accesses):
        late = set.union(*(now[h] for h in LATE))
        rows = {h: now[h] for h in SOURCES[:3]}
        rows[20] = late
        prev = accesses[i-1] if i else None
        key = dict(**prefix, step=i, pos=prompt+i)
        temporal = {}
        if prev:
            for h in HEADS:
                temporal[h] = len(now[h] & prev[h])
            previous = set.union(*(prev[h] for h in LATE))
            cross = len(late & previous)
            combined = sum(temporal[h] for h in SOURCES[:3])+cross
            overlap.append(dict(**key, **{f"same_{h}": temporal[h] for h in HEADS},
                                same_total=sum(temporal.values()), late_previous=cross,
                                previous_any=combined, unique_late=len(late),
                                unique_all=3*K+len(late)))
        span = sum(len({x//(128 if h < 20 else 256) for x in bag}) *
                   (128 if h < 20 else 256) for h, bag in rows.items())
        detail.append(dict(**key, unique_late=len(late), unique_all=3*K+len(late),
                           page_slots=span, **{f"shared_20_{h}": len(now[20] & now[h]) for h in LATE[1:]}))
        for b, cache in united.items():
            misses = sum(cache.access(now[h]) for h in LATE)
            separate = (sum(independent[b][h].access(now[h]) for h in LATE)
                        if b in independent else None)
            memo.append(dict(**key, budget=b, shared_miss=misses, separate_miss=separate))
    return detail, overlap, memo


def save_table(folder, name, items):
    with (folder / name).open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=items[0].keys())
        w.writeheader()
        w.writerows(items)


def aggregate(detail, overlap, memo):
    table, caches = [], []
    for kind, n in sorted(set((x["kind"], x["length"]) for x in detail)):
        def subset(rows):
            return [r for r in rows if (r["kind"], r["length"]) == (kind, n)]
        d, o, m = map(subset, (detail, overlap, memo))
        def ratio(a, b):
            return sum(r[a] for r in o) / sum(r[b] for r in o)
        u = mean(r["unique_late"] for r in d)
        table.append(dict(kind=kind, length=n, steps=len(d), pairs=len(o),
                          same_pct=mean(r["same_total"] for r in o)*100/(8*K),
                          **{f"same_pct_{h}": mean(r[f"same_{h}"] for r in o)*100/K for h in HEADS},
                          any_pct=100*ratio("previous_any", "unique_all"),
                          late_any_pct=100*ratio("late_previous", "unique_late"),
                          unique_late=u, late_dedup_pct=100*(1-u/(5*K)),
                          all_dedup_pct=100*(1-(u+3*K)/(8*K)),
                          page_amplification=sum(r["page_slots"] for r in d)/sum(r["unique_all"] for r in d),
                          **{f"overlap20_{h}": mean(r[f"shared_20_{h}"] for r in d)*100/K for h in LATE[1:]}))
        for b in sorted({r["budget"] for r in m}):
            sample = [r for r in m if r["budget"] == b]
            shared = mean(r["shared_miss"] for r in sample)
            separate = (mean(r["separate_miss"] for r in sample)
                        if sample[0]["separate_miss"] is not None else None)
            caches.append(dict(kind=kind, length=n, total_slots=b, steps=len(sample),
                               shared_miss_per_step=shared, shared_hit_pct=(1-shared/(5*K))*100,
                               separate_miss_per_step=separate,
                               separate_hit_pct=100*(1-separate/(5*K)) if separate else None,
                               reduction_pct=100*(1-shared/separate) if separate else None))
    return table, caches


def main(base, output):
    runs = {}
    for mode in ["small", "wide", "trace"]:
        root, = base.glob(f"ctx*-{mode}/*/DONE")
        runs[mode] = root.parent
    stats, checks, samples, capacity = {}, {}, [], []
    trace_items = {}
    for mode, root in runs.items():
        log, stats[mode] = check(root)
        slots = stats[mode]["full"]
        n = 1 if mode == "trace" else 4
        require(estimate_mib(n, slots//n) == stats[mode]["pool_mib"], "pool equation")
        if mode != "trace":
            capacity.extend(bursts(root, log, stats[mode], samples))
            checks[mode] = {(s["tag"], s["index"]): s["request_sha"] for s in samples
                            if s["run"] == root.name}
            continue
        for f in sorted(root.glob("*/group.json")):
            (item,), seg = inspect_group(f.parent, log)
            require("cuda graph: True" not in seg and "Decode batch" in seg, "trace mode")
            trace_items[f.parent.name] = item
    require(checks["small"] == checks["wide"] and len(checks["wide"]) == 13, "request mismatch")
    require(len(trace_items) == 18, "missing trace samples")
    grouped = defaultdict(list)
    trace, = runs["trace"].glob("steps-*.jsonl")
    with trace.open() as f:
        for line in f:
            row = json.loads(line)
            grouped[row["tag"]].append(row)
    require(grouped.keys() == trace_items.keys(), "trace mismatch")
    detail, overlap, memo, overview = [], [], [], []
    for tag, steps in grouped.items():
        item = trace_items[tag]
        d, o, m = analyze(tag, steps, item)
        detail.extend(d)
        overlap.extend(o)
        memo.extend(m)
        if tag.startswith("trace"):
            length = tag.split("-")[1]
            if length != "4096" or item["index"] == 0:
                k = ("warmup" if length == "4096" else f"burst-{length}", item["index"])
                require(checks["small"][k] == item["request_sha"], k)
        overview.append(dict(tag=tag, prompt=item["prompt"], output=item["output"],
                             finish=item["finish"], strict=item.get("single_number"),
                             captured=len(steps), used=len(d), adjacent=len(o),
                             same_pct=mean(r["same_total"] for r in o)*100/(8*K),
                             late_dedup_pct=100*(1-mean(r["unique_late"] for r in d)/(5*K)),
                             request_sha=item["request_sha"]))
    table, caches = aggregate(detail, overlap, memo)
    estimates = []
    for length in [32768, 65536, 131072, 262144, 524288, 1048576]:
        for gib in [4, 8, 16, 22.93]:
            n = 1
            while estimate_mib(n+1, length) <= gib*1024:
                n += 1
            estimates.append(dict(length=length, hypothetical_gib=gib, fit=n,
                                  mib=estimate_mib(n, length), next_mib=estimate_mib(n+1, length)))
    output.mkdir(parents=True, exist_ok=False)
    for name, data in [("capacity", capacity), ("samples", samples), ("trace_samples", overview),
                       ("steps", detail), ("adjacent", overlap), ("reuse", table),
                       ("lru_steps", memo), ("lru", caches), ("pool_forecast", estimates)]:
        save_table(output, name+".csv", data)
    (output / "pools.json").write_text(json.dumps(stats, indent=2)+"\n")
    print("Archive checks passed:", len(samples), "capacity including warmup,",
          len(overview), "trace requests,", len(detail), "decode steps,", len(overlap), "pairs")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    main(args.data, args.output)
