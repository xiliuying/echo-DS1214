"""Reproduce the observed 8K service call with tiny, synthetic GPU tensors."""
import json
import torch
import deep_gemm as dg

if torch.cuda.get_device_capability() != (12, 0):
    raise RuntimeError("Expected SM120")
args = dict(device="cuda")
q = (torch.zeros((1, 1, 32, 64), dtype=torch.int8, **args),
     torch.full((1, 1, 32), 0x7f7f7f7f, dtype=torch.int32, **args))
kv = torch.zeros((67, 64, 1, 68), dtype=torch.uint8, **args)
weights = torch.ones((1, 32), dtype=torch.float32, **args)
lens = torch.tensor([[32]], dtype=torch.int32, **args)
table = torch.arange(66, dtype=torch.int32, **args).view(1, -1)
plan = dg.get_paged_mqa_logits_metadata(lens, 64, dg.get_num_sms())
for schedule in [None, plan, None, plan]:
    event = dict(schedule=None if schedule is None else list(schedule.shape))
    try:
        y = dg.fp8_fp4_paged_mqa_logits(q, kv, weights, lens, table, schedule, 4224,
                                        False, logits_dtype=torch.float32)
        torch.cuda.synchronize()
        event.update(output=list(y.shape), finite=bool(y[0, :32].isfinite().all()))
    except RuntimeError as exc:
        event["error"] = str(exc)[:500]
    print(json.dumps(event), flush=True)
    if schedule is None:
        assert "t.is_cuda()" in event.get("error", "")
    else:
        assert event.get("finite") and event["output"] == [1, 4224]
