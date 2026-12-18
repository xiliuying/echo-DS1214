"""Single-request decode observer for SGLang 1.0.0. Eager attention, rank 0 only."""
import json
import os
from pathlib import Path
import runpy

if os.getenv("GBW_PROBE_MODE") == "trace":
    runpy.run_path("/data/gbw/echo_ds1214_adapt/scripts/dg_probe/sitecustomize.py")
    import torch
    from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend

    out = Path(os.environ["GBW_PROBE_RUN"])
    original = DeepseekV4AttnBackend._forward_attention
    picks, lengths, sources, pages, refs = {}, {}, {}, {}, {}

    def watch(self, q, k, v, layer, forward_batch, compress_ratio, *args, **kwargs):
        fb = forward_batch
        i = layer.layer_id
        if (q.device.index == 0 and fb.forward_mode.is_decode() and
                compress_ratio in (1, 2) and not torch.cuda.is_current_stream_capturing()):
            core = self.forward_metadata.core_attn_metadata
            pool = self.token_to_kv_pool
            # Snapshot before the same metadata buffer is overwritten by the next group.
            picks[i] = core.sparse_page_indices(compress_ratio).reshape(-1).clone()
            n = core.sparse_topk_lengths(compress_ratio)
            if n is not None:
                lengths[i] = n.reshape(-1).clone()
            sources[i] = int(pool.source_layer_of(i))
            pages[i] = int(pool.get_extra_key_page_size(i))
            refs[i] = pool.get_extra_key_buffer(i).data_ptr()
            if i == 39:
                marker = out / "active"
                if marker.exists():
                    label = marker.read_text().strip()
                    req, = fb.req_pool_indices.tolist()
                    pos, = fb.positions.tolist()
                    bases = self.req_to_token[req, :pos+1:256].tolist()
                    slots = torch.stack(list(picks.values())).tolist()
                    lens = torch.stack(list(lengths.values())).tolist() if lengths else []
                    groups = {addr: min(j for j in refs if refs[j] == addr)
                              for addr in set(refs.values())}
                    row = dict(tag=label, req=req, pos=pos, bases=bases,
                               picks=dict(zip(picks, slots)), lengths=dict(zip(lengths, lens)),
                               sources=sources, pages=pages,
                               storage={j: groups[addr] for j, addr in refs.items()})
                    with (out / f"steps-{os.getpid()}.jsonl").open("a") as f:
                        print(json.dumps(row, separators=(",", ":")), file=f)
                for buf in (picks, lengths, sources, pages, refs):
                    buf.clear()
        return original(self, q, k, v, layer, forward_batch, compress_ratio, *args, **kwargs)

    DeepseekV4AttnBackend._forward_attention = watch
