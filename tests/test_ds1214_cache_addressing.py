import json
from pathlib import Path
import unittest

from echo_ds1214.cache_addressing import (
    build_low_ratio_owner_map,
    build_sparse_recall_plan,
    selected_positions_to_physical_slots,
)


class Ds1214CacheAddressingTests(unittest.TestCase):
    def setUp(self):
        fixture = Path(__file__).parent / "fixtures" / "ds1214-config.json"
        config = json.loads(fixture.read_text(encoding="utf-8"))["text_config"]
        self.ratios = config["compress_ratios"]
        self.sources = config["kv_source_layer_ids"]
        self.assertEqual(len(self.ratios), 43)

    def test_maps_consumers_to_nearest_preceding_source_of_same_ratio(self):
        owners = build_low_ratio_owner_map(self.ratios, self.sources)
        self.assertEqual(owners[2].source_layer_id, 2)
        self.assertEqual(owners[7].source_layer_id, 2)
        self.assertEqual(owners[8].source_layer_id, 8)
        self.assertEqual(owners[19].source_layer_id, 14)
        self.assertEqual(owners[20].source_layer_id, 20)
        self.assertEqual(owners[39].source_layer_id, 20)
        self.assertNotIn(0, owners)
        self.assertNotIn(40, owners)

    def test_rejects_a_layer_without_a_preceding_source(self):
        with self.assertRaisesRegex(ValueError, "no preceding KV source"):
            build_low_ratio_owner_map([0, 2, 2], [2])

    def test_maps_request_relative_slots_and_ignores_padding(self):
        slots = selected_positions_to_physical_slots(
            request_row=0,
            selected_positions=[0, 3, 4, 9, -1, 4],
            compressed_seq_len=10,
            page_table=[[3, 1, 6]],
            page_size=4,
        )
        self.assertEqual(slots, (12, 15, 4, 25))

    def test_recall_plan_deduplicates_slots_and_pages_and_marks_misses(self):
        owners = build_low_ratio_owner_map(self.ratios, self.sources)
        plan = build_sparse_recall_plan(
            attention_layer_id=10,
            owner_map=owners,
            request_row=0,
            selected_positions=[0, 1, 4, 9, -1],
            compressed_seq_len=10,
            page_table=[[3, 1, 6]],
            page_size=4,
            resident_physical_slots={12, 25},
        )
        self.assertEqual(plan.cache_owner_layer_id, 8)
        self.assertEqual(plan.compress_ratio, 2)
        self.assertEqual(plan.selected_physical_slots, (12, 13, 4, 25))
        self.assertEqual(plan.missing_physical_slots, (13, 4))
        self.assertEqual(plan.missing_physical_pages, (1, 3))

    def test_rejects_selection_outside_the_request_sequence(self):
        with self.assertRaisesRegex(ValueError, "exceeds compressed sequence"):
            selected_positions_to_physical_slots(
                request_row=0,
                selected_positions=[8],
                compressed_seq_len=8,
                page_table=[[0, 1]],
                page_size=4,
            )


if __name__ == "__main__":
    unittest.main()
