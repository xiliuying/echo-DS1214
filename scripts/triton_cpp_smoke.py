#!/usr/bin/env python3
"""Compile and run one tiny Triton CUDA kernel without loading the model."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _add_kernel(x_ptr, y_ptr, out_ptr, count: tl.constexpr, block: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    mask = offsets < count
    x = tl.load(x_ptr + offsets, mask=mask, other=0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    count = 1024
    x = torch.arange(count, dtype=torch.float32, device="cuda")
    y = torch.full((count,), 2.0, dtype=torch.float32, device="cuda")
    output = torch.empty_like(x)
    _add_kernel[(triton.cdiv(count, 256),)](x, y, output, count, 256)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, x + y)

    print(f"torch={torch.__version__}")
    print(f"triton={triton.__version__}")
    print(f"device={torch.cuda.get_device_name(0)}")
    print(f"elements={count} result=PASS")


if __name__ == "__main__":
    main()
