"""Bounded, isolated RULER runs. Requires the existing v7, v8 and v9 scripts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request

HERE = Path(__file__).resolve().parent
A = Path("/data/gbw/echo_ds1214_adapt")
D = A.parent / "datasets/ruler/db43f92/ds1214-s42"
TASK = "niah_multikey_2"
sys.path[:0] = [str(A / "scripts/ruler"), str(A / "scripts/dg_probe")]
from measure import HTTP, URL, measure, now, save
from bench import wait

SETTINGS = {"small": (139264, 4), "wide": (557056, 4), "trace": (139264, 1)}


def check(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"Changed prerequisite {path}")


def launch(mode, root):
    size, parallel = SETTINGS[mode]
    driver = A / "scripts/ruler/serve.sh"
    check(driver, "351d992f503b5c9ed40cadd13ed03b3fc2d2d0adbe05bf3df8344398cfb11b37")
    check(A / "scripts/dg_probe/sitecustomize.py",
          "92e2f5cf7030fcfdab3eb48bff43d5999c05ac64b278073d1aa3034cb957e758")
    src = driver.read_text()
    start, end = src.index("export SGLANG_DS1214"), src.index("mkdir -p")
    custom = HERE if mode == "trace" else A / "scripts/dg_probe"
    src = src[:start] + f"""unset SGLANG_DS1214_SM120_TORCH_INDEXER
out={root}
export PYTHONPATH={custom} GBW_PROBE_RUN="$out" GBW_PROBE_MODE={mode}
""" + src[end:]
    flags = "--enable-deepseek-v4-fp4-indexer"
    if mode == "trace":
        flags += " --disable-decode-cuda-graph --disable-prefill-cuda-graph"
    src = src.replace("8192/--context-length 40960", f"8192/{flags} --context-length 139264")
    src = src.replace("8192/--max-total-tokens 40960", f"8192/--max-total-tokens {size}")
    src = src.replace("    scripts/start_ds1214_baseline.sh >",
                      f"    -e 's/--max-running-requests 1/--max-running-requests {parallel}/' "
                      "scripts/start_ds1214_baseline.sh >")
    assert flags in src and "40960" not in src and f"requests {parallel}/" in src
    src = src.replace('echo "$$" >', f'sha256sum {HERE}/*.py scripts/dg_probe/*.py '
                      'scripts/ruler/*py scripts/ruler/serve.sh scripts/start_ds1214_baseline.sh '
                      '> "$out/inputs.sha256"\necho "$$" >')
    script = A / "logs/kv_study" / (root.parent.name + "-" + root.name + ".sh")
    script.parent.mkdir(exist_ok=True)
    with script.open("x") as f:
        f.write(src)
    return subprocess.Popen(["bash", str(script)], cwd=A)


def extended(row, path):
    # A separate, unscored generation probe on the same long background.
    body = row["input"] + ("\nAfter answering, write a self-contained 500-word tutorial "
                           "about indexing these records in Python, with a worked example, "
                           "code, complexity analysis, and common mistakes.")
    obj = dict(model="DeepSeek-V4.1-Flash-1214", temperature=0, top_p=1, max_tokens=192,
               messages=[dict(role="user", content=body)], stream=False)
    save(path / "request.json", obj)
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(obj).encode(),
                                 {"Content-Type": "application/json"})
    start = time.perf_counter()
    with HTTP.open(req, timeout=300) as resp:
        data = json.load(resp)
    save(path / "response.json", data)
    result = dict(usage=data["usage"], single_number=None,
                  finish_reason=data["choices"][0]["finish_reason"],
                  total_s=time.perf_counter() - start)
    save(path / "result.json", result)
    return result


def group(root, tag, length, count, mode, offset=0, long=False):
    src = D / str(length) / TASK / "validation.jsonl"
    data = src.read_bytes()
    rows = list(map(json.loads, data.splitlines()))
    assert [r["index"] for r in rows] == list(range(4))
    dest = root / tag
    dest.mkdir()
    (dest / src.name).write_bytes(data)
    barrier = threading.Barrier(count, timeout=30)
    log = root / "server.log"
    start = log.stat().st_size
    if mode == "trace":
        (root / "active").write_text(tag)
        mark = {f: f.stat().st_size for f in root.glob("steps-*.jsonl")}
    info = dict(tag=tag, length=length, concurrency=count, start=start, start_utc=now(),
                dataset_sha256=hashlib.sha256(data).hexdigest())
    save(dest / "group.json", info)

    def issue(row):
        path = dest / str(row["index"])
        path.mkdir()
        barrier.wait()
        return extended(row, path) if long else measure(row, path, log)

    with ThreadPoolExecutor(max_workers=count) as pool:
        results = list(pool.map(issue, rows[offset:offset+count]))
    if mode == "trace":
        (root / "active").unlink(missing_ok=True)
    save(dest / "end.json", dict(end=log.stat().st_size, end_utc=now()))
    print(now(), tag, [(r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"],
                        r["single_number"], round(r["total_s"], 3)) for r in results], flush=True)
    if mode == "trace":
        files = list(root.glob("steps-*.jsonl"))
        if not any(f.stat().st_size > mark.get(f, 0) for f in files):
            raise RuntimeError("No intercepted decode steps for " + tag)
    if (root / "STOP").exists() or (root / "STOPPED").exists():
        raise RuntimeError("Service interrupted")
    time.sleep(0.5)


def main(mode):
    size, parallel = SETTINGS[mode]
    kind = f"ctx139264-pool{size}-bs{parallel}-tp8-sm120-flag-{mode}"
    root = (A / "results/kv_study/ruler" / TASK / kind /
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    assert HERE.is_relative_to(A / "scripts") and not root.exists()
    print("RUN", root, flush=True)
    runner = launch(mode, root)
    try:
        for _ in range(60):
            if runner.poll() is not None:
                raise RuntimeError("Guard exited, inspect control.log and before-*.csv")
            if (root / "server.log").exists():
                break
            time.sleep(.5)
        wait(root)
        print(now(), "health OK", flush=True)
        if mode == "trace":
            for n in [4096, 32768, 65536, 131072]:
                for i in range(4):
                    group(root, f"trace-{n}-{i}", n, 1, mode, i)
            for n in [32768, 131072]:
                group(root, f"extended-{n}-0", n, 1, mode, long=True)
        else:
            group(root, "warmup", 4096, 1, mode)
            for n in [32768, 65536, 131072]:
                group(root, f"burst-{n}", n, 4, mode)
        (root / "DONE").touch()
    finally:
        if root.exists():
            (root / "STOP").touch()
        code = runner.wait(timeout=150)
        if code or not (root / "STOPPED").exists():
            raise RuntimeError(f"Verify shutdown {root} code={code}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=SETTINGS)
    main(parser.parse_args().mode)
