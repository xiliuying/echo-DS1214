"""Replay v8 requests and the two longer tiers, with a single server for both passes."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ruler"))
from measure import HTTP, URL, TASK, now, measure


def wait(root):
    for _ in range(320):
        if (root / "STOPPED").exists():
            raise RuntimeError("Service stopped")
        if b"The server is fired up and ready" in (root / "server.log").read_bytes():
            try:
                with HTTP.open(URL + "/health", timeout=4) as health:
                    if health.status == 200:
                        return
            except OSError:
                pass
        time.sleep(2)
    raise TimeoutError("Startup timeout")


def run(root, dataset, tiers, repeat):
    wait(root)
    for phase in (["initial", "replay"] if repeat else ["initial"]):
        folder = root / phase
        folder.mkdir()
        print(now(), phase, "ready", flush=True)
        for n in tiers:
            src = dataset / str(n) / TASK / "validation.jsonl"
            data = src.read_bytes()
            rows = list(map(json.loads, data.splitlines()))
            if len(rows) != 4:
                raise RuntimeError("Unexpected data")
            dest = folder / str(n)
            dest.mkdir()
            (dest / src.name).write_bytes(data)
            print(n, hashlib.sha256(data).hexdigest(), flush=True)
            for item in rows:
                sample = dest / str(item["index"])
                sample.mkdir()
                r = measure(item, sample, root / "server.log")
                print(now(), n, r["index"], r["usage"]["prompt_tokens"],
                      r["usage"]["completion_tokens"], r["hit"], r["single_number"],
                      r["first_text_s"], r["total_s"], r["cache"], flush=True)
    print(now(), "completed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dataset", type=Path)
    p.add_argument("tiers", type=int, nargs="+")
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--stop", action="store_true")
    a = p.parse_args()
    if not (a.root / "server.pid").is_file() or (a.root / "initial").exists():
        raise RuntimeError("Expected a fresh, dedicated run")
    try:
        run(a.root, a.dataset, a.tiers, a.repeat)
    finally:
        if a.stop:
            (a.root / "STOP").touch()
