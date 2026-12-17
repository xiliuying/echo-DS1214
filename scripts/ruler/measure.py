"""Serial RULER chat baseline. Preserve even interrupted SSE streams."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

TASK = "niah_multikey_2"
URL = "http://127.0.0.1:30000"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def parse_cache(segment):
    fields = ["#full token", "#window_128 token", "full token usage", "window_128 token usage",
              "#cached-token"]
    result = {}
    for name in fields:
        vals = re.findall(re.escape(name) + r":\s*([0-9.]+)", segment)
        result[name] = max(map(float, vals), default=None)
    return result


def measure(row, out, log):
    ref, = row["outputs"]
    key = row["input"].rsplit(" for ", 1)[1].split(" mentioned")[0]
    if row["input"].count(key) != 2 or row["input"].count(ref) != 1:
        raise ValueError("Ambiguous question")
    payload = dict(model="DeepSeek-V4.1-Flash-1214", temperature=0, top_p=1, max_tokens=128,
                   messages=[dict(role="user", content=row["input"])],
                   stream=True, stream_options=dict(include_usage=True))
    save(out / "request.json", payload)
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    content, reason, usage, finish = "", "", {}, None
    first_text = first_delta = None
    done = False
    start_offset = log.stat().st_size
    started = now()
    with (out / "response.sse").open("xb") as raw:
        t0 = time.perf_counter()
        try:
            with HTTP.open(req, timeout=360) as resp:
                for line in resp:
                    elapsed = time.perf_counter() - t0
                    raw.write(line)
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        done = True
                        break
                    event = json.loads(data)
                    if event.get("usage"):
                        usage = event["usage"]
                    if not event.get("choices"):
                        continue
                    c = event["choices"][0]
                    finish = c.get("finish_reason") or finish
                    delta = c.get("delta", {})
                    text = delta.get("content") or ""
                    thought = delta.get("reasoning_content") or ""
                    if (text or thought) and first_delta is None:
                        first_delta = elapsed
                    if text and first_text is None:
                        first_text = elapsed
                    content += text
                    reason += thought
        except urllib.error.HTTPError as exc:
            raw.write(exc.read())
            raise
    ended = now()
    if not done or not usage or not finish:
        raise RuntimeError(f"Incomplete stream: see {out}")
    time.sleep(0.35)
    with log.open("rb") as f:
        f.seek(start_offset)
        segment = f.read()
    result = dict(index=row["index"], started=started, ended=ended, key=key, ref=ref,
                  position=row.get("token_position_answer"), content=content, reasoning=reason,
                  hit=ref in content, single_number=re.findall(r"\d+", content) == [ref],
                  first_delta_s=first_delta, first_text_s=first_text, total_s=elapsed,
                  usage=usage, finish_reason=finish, log_range=[start_offset, start_offset + len(segment)],
                  cache=parse_cache(segment.decode(errors="replace")))
    save(out / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    log = args.run / "server.log"
    for _ in range(240):
        if (args.run / "STOPPED").exists():
            raise RuntimeError("Server exited")
        if log.read_bytes().count(b"[ds1214-baseline] SM120 detected") >= 8:
            try:
                with HTTP.open(URL + "/health", timeout=4) as health:
                    if health.status == 200:
                        break
            except OSError:
                pass
        time.sleep(2)
    else:
        raise TimeoutError("No healthy fallback server")
    print(now(), "health OK", flush=True)
    for n in (4096, 16384, 32768):
        src = args.dataset / str(n) / TASK / "validation.jsonl"
        rows = list(map(json.loads, src.read_text().splitlines()))
        if [r["index"] for r in rows] != list(range(4)):
            raise ValueError("Unexpected RULER validation file")
        dest = args.run / str(n)
        dest.mkdir()
        (dest / src.name).write_bytes(src.read_bytes())
        print(n, hashlib.sha256(src.read_bytes()).hexdigest(), flush=True)
        for row in rows:
            out = dest / str(row["index"])
            out.mkdir()
            result = measure(row, out, log)
            print(n, json.dumps(result, ensure_ascii=False), flush=True)
    print(now(), "completed", flush=True)


if __name__ == "__main__":
    main()
