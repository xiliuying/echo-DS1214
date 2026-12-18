"""Record PyTorch allocator counters without synchronizing or emptying GPU caches."""
from pathlib import Path
import json
import os
import time


def enable(out):
    import torch
    from sglang.srt.model_executor.model_runner import ModelRunner

    if getattr(ModelRunner.forward, "_observed", False):
        return
    original = ModelRunner.forward

    def forward(self, forward_batch, *args, **kwargs):
        result = original(self, forward_batch, *args, **kwargs)
        stats = torch.cuda.memory_stats()
        fields = {n: stats.get(n) for n in (
            "allocated_bytes.all.current", "reserved_bytes.all.current",
            "allocated_bytes.all.peak", "reserved_bytes.all.peak",
            "inactive_split_bytes.all.current", "active_bytes.all.current",
            "num_alloc_retries", "num_ooms")}
        item = dict(ts=time.time(), device=torch.cuda.current_device(),
                    mode=str(forward_batch.forward_mode), **fields)
        with (Path(out) / f"allocator-{os.getpid()}.jsonl").open("a") as f:
            print(json.dumps(item), file=f)
        return result

    forward._observed = True
    ModelRunner.forward = forward
