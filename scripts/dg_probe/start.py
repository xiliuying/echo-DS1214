"""Derive isolated test runs from the verified v8 guarded launch script."""
import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path

A = Path("/data/gbw/echo_ds1214_adapt")
task = "baseline/ruler/niah_multikey_2"
parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=["default", "flag", "torch", "clean", "memory"])
parser.add_argument("context", choices=[8192, 139264], type=int)
args = parser.parse_args()
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
kind = f"ctx{args.context}-tp8-sm120-{args.mode}-probe"
target = A / "results" / task / kind / stamp
target.parent.mkdir(parents=True, exist_ok=True)
out = A / "logs/baseline/sm120-20261218"
src = (A / "scripts/ruler/serve.sh").read_text()
if hashlib.sha256(src.encode()).hexdigest() != "351d992f503b5c9ed40cadd13ed03b3fc2d2d0adbe05bf3df8344398cfb11b37":
    raise RuntimeError("v8 controller changed")
script = src.replace('export PYTHONPATH="$base/compat/sm120_torch_indexer"',
                     'export PYTHONPATH="$base/scripts/dg_probe"')
if args.mode != "torch":
    script = script.replace("export SGLANG_DS1214_SM120_TORCH_INDEXER=1",
                            "unset SGLANG_DS1214_SM120_TORCH_INDEXER")
if args.mode == "clean":
    script = script.replace('export PYTHONPATH="$base/scripts/dg_probe"', 'unset PYTHONPATH')
script = script.replace("40960", str(args.context))
first = script.index("out=$base/")
last = script.index("mkdir -p", first)
script = script[:first] + f"out={target}\nexport GBW_PROBE_RUN=$out GBW_PROBE_MODE={args.mode}\n" + script[last:]
if args.context == 8192:
    script = script.replace(" --chunked-prefill-size 4096 --decode-log-interval 1", "")
if args.mode in ("flag", "clean", "memory"):
    script = script.replace("s/--context-length 8192/--context-length",
                            "s/--context-length 8192/--enable-deepseek-v4-fp4-indexer --context-length")
script = script.replace('echo "$$" >', 'sha256sum scripts/dg_probe/*.py scripts/ruler/*.py scripts/ruler/serve.sh > "$out/inputs.sha256"\necho "$$" >')
script = script.replace("SECONDS >= 1200", "SECONDS >= 1500")
copy = out / f"{kind}-{stamp}.sh"
with copy.open("x") as f:
    f.write(script)
print("run", target, "controller", hashlib.sha256(script.encode()).hexdigest(), flush=True)
os.execv("/bin/bash", ["bash", str(copy)])
