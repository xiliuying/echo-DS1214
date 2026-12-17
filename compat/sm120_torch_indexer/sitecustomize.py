"""Opt-in SM120 fallback for the ds1214 SGLang smoke baseline.

SGLang 1.0.0 selects its DeepGEMM FP4 V4.1 indexer for all SM100+ devices.
The RTX PRO 6000 used here is SM120 and currently fails during server warmup
inside that DeepGEMM path. SGLang already ships PyTorch/Triton FP4 indexer
implementations, so this opt-in hook routes only the full top-k indexer through
those existing fallbacks. It does not alter model weights or enable offload.
"""

from __future__ import annotations

import os
import sys


if os.environ.get("SGLANG_DS1214_SM120_TORCH_INDEXER") == "1":
    from sglang.srt.layers.attention.dsv4 import v41_indexer
    from sglang.srt.runtime_context import get_platform

    _original_make_full_topk_indexer = v41_indexer.make_full_topk_indexer

    def _make_full_topk_indexer_sm120_fallback(*args, **kwargs):
        indexer = _original_make_full_topk_indexer(*args, **kwargs)
        if get_platform().is_sm120:
            indexer.use_deep_gemm_prefill = False
            indexer.use_deep_gemm_decode = False
            indexer.use_deep_select_decode = False
            print(
                "[ds1214-baseline] SM120 detected. Using SGLang's existing "
                "PyTorch/Triton FP4 full-topk indexer for prefill and decode.",
                file=sys.stderr,
                flush=True,
            )
        return indexer

    v41_indexer.make_full_topk_indexer = _make_full_topk_indexer_sm120_fallback
