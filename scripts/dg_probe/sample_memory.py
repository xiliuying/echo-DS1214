"""Small separate allocator diagnostic. Do not merge with the timing rounds."""
import argparse
import json
from pathlib import Path
from bench import wait, measure, TASK

parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("dataset", type=Path)
args = parser.parse_args()
try:
    wait(args.run)
    for i, n in enumerate([4096, 65536, 131072, 4096]):
        dest = args.run / f"sample-{i}-{n}"
        dest.mkdir()
        with (args.dataset / str(n) / TASK / "validation.jsonl").open() as f:
            item = json.loads(next(f))
        result = measure(item, dest, args.run / "server.log")
        print(n, result["started"], result["ended"], result["single_number"], flush=True)
    print("completed", flush=True)
finally:
    (args.run / "STOP").touch()
