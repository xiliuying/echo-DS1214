"""Process-local diagnostics for SGLang 1.0.0. Never read tensor contents."""
import json
import os
from pathlib import Path

if os.getenv("GBW_PROBE_RUN"):
    import torch
    from sglang.srt.layers.attention.dsv4 import v41_indexer
    from sglang.srt.layers.attention.dsv4.v41_indexer import full_topk
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    out = Path(os.environ["GBW_PROBE_RUN"])
    mode = os.environ["GBW_PROBE_MODE"]

    def emit(event, **fields):
        with (out / f"observer-{os.getpid()}.jsonl").open("a") as f:
            print(json.dumps(dict(event=event, pid=os.getpid(), **fields)), file=f)

    def describe(x):
        if isinstance(x, torch.Tensor):
            return dict(shape=list(x.shape), stride=list(x.stride()), dtype=str(x.dtype),
                        device=str(x.device), cuda=x.is_cuda)
        if isinstance(x, (tuple, list)):
            return [describe(y) for y in x]
        return None if x is None else str(x)

    original = full_topk.deep_gemm_fp4_paged_mqa_logits
    observed = set()

    def probe(*args, **kw):
        key = (args[5] is None, kw.get("indices") is None)
        first = key not in observed
        if first:
            observed.add(key)
            names = ["q", "cache", "weights", "lens", "table", "schedule", "max_len"]
            emit("call", **{k: describe(x) for k, x in zip(names, args)},
                 indices=describe(kw.get("indices")))
        try:
            ret = original(*args, **kw)
        except Exception as exc:
            emit("failed", error=str(exc)[:700])
            raise
        if first:
            emit("returned", logits=describe(ret))
        return ret

    full_topk.deep_gemm_fp4_paged_mqa_logits = probe

    init_pool = DeepSeekV4TokenToKVPool.__init__

    def pool_probe(self, *args, **kw):
        init_pool(self, *args, **kw)
        if mode == "memory":
            import allocator_probe
            allocator_probe.enable(out)
        try:
            buffers = []
            seen = set()

            def record(name, pool, tensors, size=None):
                for i, tensor in enumerate(tensors):
                    storage = tensor.untyped_storage()
                    key = (str(tensor.device), storage.data_ptr())
                    if key not in seen:
                        seen.add(key)
                        buffers.append(dict(group=name, layer_slot=i,
                                            size=int(pool.size if size is None else size),
                                            page=int(pool.page_size), bytes=storage.nbytes(),
                                            **describe(tensor)))

            for ratio, pool in self.kv_pools.items():
                record(f"kv{ratio}", pool, pool.kv_buffer)
            for ratio, pool in self.index_pools.items():
                record(f"index{ratio}", pool, pool.contiguous_page_row_buffers())
            if self.swa_kv_pool is not None:
                record("window", self.swa_kv_pool, self.swa_kv_pool.kv_buffer)
            for i, pool in enumerate(self.compress_state_pools):
                if pool is not None:
                    record(f"state_{i}", pool, [pool.kv_score_buffer.kv_score], pool._size)
            emit("pool", mode=mode, full=self.full_size, sources=self.sources_by_ratio,
                 buffers=buffers, total=sum(b["bytes"] for b in buffers))
        except Exception as exc:
            emit("pool_error", error=repr(exc))
    DeepSeekV4TokenToKVPool.__init__ = pool_probe

    if mode == "torch":
        import runpy
        runpy.run_path("/data/gbw/echo_ds1214_adapt/compat/sm120_torch_indexer/sitecustomize.py")
