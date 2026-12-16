#!/usr/bin/env python3
"""Read a DeepSeek V4.1 config and report cache-related fields.

This is a dependency-free configuration preflight. It does not load model
weights and cannot prove that an inference runtime or ECHO offload works.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


EXPECTED_ARCHITECTURE = "DeepseekV41ForCausalLM"
SUPPORTED_COMPRESSION_RATIOS = {0, 1, 2, 4, 128}


def inspect_config(config: dict[str, Any]) -> dict[str, Any]:
    text = config.get("text_config")
    if not isinstance(text, dict):
        text = {}

    architectures = config.get("architectures") or []
    ratios = text.get("compress_ratios") or []
    source_fields = ("kv_source_layer_ids", "index_source_layer_ids")
    sources = {
        name: text.get(name) or []
        for name in source_fields
    }
    ratio_counts = Counter(ratios)
    num_layers = text.get("num_hidden_layers")
    num_mtp_layers = text.get("num_nextn_predict_layers", 0)
    expected_ratio_count = (
        num_layers + num_mtp_layers
        if isinstance(num_layers, int) and isinstance(num_mtp_layers, int)
        else None
    )

    errors: list[str] = []
    warnings: list[str] = []

    if config.get("model_type") != "deepseek_v41":
        errors.append("顶层 model_type 不是 deepseek_v41")
    if EXPECTED_ARCHITECTURE not in architectures:
        errors.append(f"architectures 中没有 {EXPECTED_ARCHITECTURE}")
    if not text:
        errors.append("缺少 text_config")
    if not isinstance(text.get("index_topk"), int) or text.get("index_topk", 0) <= 0:
        errors.append("text_config.index_topk 缺失或不是正整数")
    if not isinstance(num_layers, int) or num_layers <= 0:
        errors.append("text_config.num_hidden_layers 缺失或无效")
    if not ratios:
        errors.append("text_config.compress_ratios 缺失")

    unknown_ratios = sorted(set(ratios) - SUPPORTED_COMPRESSION_RATIOS)
    if unknown_ratios:
        errors.append(f"发现本检查器未识别的 compress_ratios: {unknown_ratios}")
    if expected_ratio_count is not None and len(ratios) != expected_ratio_count:
        warnings.append(
            "compress_ratios 项数与 num_hidden_layers + "
            "num_nextn_predict_layers 不相等，需回到目标 runtime 确认层映射"
        )

    for field, layer_ids in sources.items():
        if not isinstance(layer_ids, list):
            errors.append(f"text_config.{field} 不是列表")
            continue
        invalid = [
            layer_id
            for layer_id in layer_ids
            if not isinstance(layer_id, int) or layer_id < 0 or layer_id >= len(ratios)
        ]
        if invalid:
            errors.append(f"text_config.{field} 有越界或无效层号: {invalid}")

    return {
        "model_type": config.get("model_type"),
        "architectures": architectures,
        "num_hidden_layers": num_layers,
        "num_nextn_predict_layers": num_mtp_layers,
        "compress_ratios_count": len(ratios),
        "compress_ratios_histogram": {
            str(key): ratio_counts[key] for key in sorted(ratio_counts)
        },
        "index_topk": text.get("index_topk"),
        "index_n_heads": text.get("index_n_heads"),
        "index_head_dim": text.get("index_head_dim"),
        "kv_source_layer_ids": sources["kv_source_layer_ids"],
        "index_source_layer_ids": sources["index_source_layer_ids"],
        "candidate_topk_blocks": text.get("candidate_topk_blocks"),
        "candidate_block_size": text.get("candidate_block_size"),
        "weight_quant_method": (config.get("quantization_config") or {}).get(
            "quant_method"
        ),
        "errors": errors,
        "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="模型 config.json 路径")
    args = parser.parse_args()

    try:
        config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"读取配置失败: {exc}", file=sys.stderr)
        return 2

    report = inspect_config(config)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("配置结构检查通过。此结果不代表 ECHO runtime 已适配。" if not report["errors"] else "配置结构检查未通过。")
    return 0 if not report["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
