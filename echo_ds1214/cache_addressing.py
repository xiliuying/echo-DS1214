"""CPU-only address planning for the DeepSeek V4.1 low-ratio cache path.

This module translates request-local compressed positions into physical cache
slots. It does not allocate GPU memory or copy data to a host pool. The API is
kept independent of SGLang so that its addressing assumptions can be tested
without loading the model or installing CUDA dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


LOW_RATIOS = frozenset({1, 2})
PAD_POSITION = -1


@dataclass(frozen=True)
class LayerCacheOwner:
    """The physical compressed-KV owner used by one attention layer."""

    layer_id: int
    compress_ratio: int
    source_layer_id: int


@dataclass(frozen=True)
class SparseRecallPlan:
    """A deterministic list of selected slots missing from the GPU hot set."""

    attention_layer_id: int
    cache_owner_layer_id: int
    compress_ratio: int
    selected_physical_slots: tuple[int, ...]
    missing_physical_slots: tuple[int, ...]
    missing_physical_pages: tuple[int, ...]


def build_low_ratio_owner_map(
    compress_ratios: Sequence[int], kv_source_layer_ids: Sequence[int]
) -> dict[int, LayerCacheOwner]:
    """Mirror SGLang's ``source_layer_of`` rule for V4.1 ratios 1 and 2.

    A consuming layer uses the closest preceding configured KV source with the
    same compression ratio. Ratio 0 has no compressed owner and is omitted.
    Other compression families are deliberately rejected by this prototype.
    """

    ratios = tuple(compress_ratios)
    if not ratios:
        raise ValueError("compress_ratios must not be empty")

    sources = tuple(kv_source_layer_ids)
    if len(set(sources)) != len(sources):
        raise ValueError("kv_source_layer_ids must not contain duplicates")
    for source in sources:
        if not isinstance(source, int) or isinstance(source, bool):
            raise ValueError(f"invalid KV source layer id: {source!r}")
        if source < 0 or source >= len(ratios):
            raise ValueError(f"KV source layer id {source} is out of range")
        if ratios[source] not in LOW_RATIOS:
            raise ValueError(
                f"KV source layer {source} has unsupported compression ratio "
                f"{ratios[source]!r}; this prototype covers ratios 1 and 2"
            )

    owners: dict[int, LayerCacheOwner] = {}
    for layer_id, ratio in enumerate(ratios):
        if ratio == 0:
            continue
        if ratio not in LOW_RATIOS:
            raise ValueError(
                f"layer {layer_id} has unsupported compression ratio {ratio!r}; "
                "this prototype covers ratios 1 and 2"
            )
        eligible_sources = [
            source
            for source in sources
            if source <= layer_id and ratios[source] == ratio
        ]
        if not eligible_sources:
            raise ValueError(
                f"layer {layer_id} (ratio {ratio}) has no preceding KV source"
            )
        owners[layer_id] = LayerCacheOwner(
            layer_id=layer_id,
            compress_ratio=ratio,
            source_layer_id=max(eligible_sources),
        )
    return owners


def selected_positions_to_physical_slots(
    *,
    request_row: int,
    selected_positions: Sequence[int],
    compressed_seq_len: int,
    page_table: Sequence[Sequence[int]],
    page_size: int,
) -> tuple[int, ...]:
    """Translate request-local compressed positions through a paged KV table.

    ``selected_positions`` are positions within one request's compressed
    sequence, as emitted by the V4.1 sparse indexer. ``page_table`` contains
    physical page ids. The result is stable-deduplicated physical slot ids.
    A value of -1 is the selector's padding sentinel and is ignored.
    """

    if not isinstance(page_size, int) or isinstance(page_size, bool) or page_size <= 0:
        raise ValueError("page_size must be a positive integer")
    if not isinstance(request_row, int) or isinstance(request_row, bool):
        raise ValueError("request_row must be an integer")
    if request_row < 0 or request_row >= len(page_table):
        raise IndexError(f"request row {request_row} is outside the page table")
    if (
        not isinstance(compressed_seq_len, int)
        or isinstance(compressed_seq_len, bool)
        or compressed_seq_len < 0
    ):
        raise ValueError("compressed_seq_len must be a non-negative integer")

    row = page_table[request_row]
    result: list[int] = []
    seen: set[int] = set()
    for position in selected_positions:
        if not isinstance(position, int) or isinstance(position, bool):
            raise ValueError(f"selected position must be an integer, got {position!r}")
        if position == PAD_POSITION:
            continue
        if position < 0:
            raise ValueError(f"unsupported negative selected position {position}")
        if position >= compressed_seq_len:
            raise ValueError(
                f"selected position {position} exceeds compressed sequence length "
                f"{compressed_seq_len}"
            )
        logical_page, offset = divmod(position, page_size)
        if logical_page >= len(row):
            raise ValueError(
                f"page table row {request_row} has no entry for logical page "
                f"{logical_page}"
            )
        physical_page = row[logical_page]
        if not isinstance(physical_page, int) or isinstance(physical_page, bool):
            raise ValueError(f"invalid physical page id {physical_page!r}")
        if physical_page < 0:
            raise ValueError(
                f"selected position {position} maps to invalid physical page "
                f"{physical_page}"
            )
        physical_slot = physical_page * page_size + offset
        if physical_slot not in seen:
            result.append(physical_slot)
            seen.add(physical_slot)
    return tuple(result)


def build_sparse_recall_plan(
    *,
    attention_layer_id: int,
    owner_map: dict[int, LayerCacheOwner],
    request_row: int,
    selected_positions: Sequence[int],
    compressed_seq_len: int,
    page_table: Sequence[Sequence[int]],
    page_size: int,
    resident_physical_slots: set[int] | frozenset[int],
) -> SparseRecallPlan:
    """Plan which selected compressed slots/pages need a host-to-device recall.

    The caller remains responsible for synchronized transfer, mapping updates,
    and ensuring that attention sees the recalled slots. Page ids are reported
    for coalescing; the runtime must still obey its backend's transfer rules.
    """

    try:
        owner = owner_map[attention_layer_id]
    except KeyError as exc:
        raise ValueError(
            f"attention layer {attention_layer_id} has no low-ratio KV owner"
        ) from exc

    slots = selected_positions_to_physical_slots(
        request_row=request_row,
        selected_positions=selected_positions,
        compressed_seq_len=compressed_seq_len,
        page_table=page_table,
        page_size=page_size,
    )
    missing = tuple(slot for slot in slots if slot not in resident_physical_slots)
    missing_pages = tuple(sorted({slot // page_size for slot in missing}))
    return SparseRecallPlan(
        attention_layer_id=attention_layer_id,
        cache_owner_layer_id=owner.source_layer_id,
        compress_ratio=owner.compress_ratio,
        selected_physical_slots=slots,
        missing_physical_slots=missing,
        missing_physical_pages=missing_pages,
    )
