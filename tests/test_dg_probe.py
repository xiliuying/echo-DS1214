import copy
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/dg_probe"))
from audit import pool_summary
sys.path.pop(0)


def fixture():
    rows = []
    for i in range(8):
        buffers = []
        for group, layers, slots, width in (
                ("kv1", 1, 256, 149760), ("kv2", 3, 128, 74880),
                ("index1", 1, 64, 4352), ("index2", 3, 64, 4352),
                ("window", 40, 256, 149760), ("state_2", 1, 1, 4096)):
            for _ in range(layers):
                buffers.append(dict(device=f"cuda:{i}", cuda=True, group=group,
                                    shape=[2, width], bytes=2 * width, page=slots))
        rows.append(dict(buffers=buffers, total=sum(b["bytes"] for b in buffers),
                         sources={"1": [20], "2": [2, 8, 14]}))
    return rows


class TestGpuInventory(unittest.TestCase):
    def test_padded_strides_and_partial_history_estimate(self):
        result = pool_summary(fixture())
        self.assertEqual(result["all_devices"], 8 * result["total_per_device"])
        self.assertEqual(result["bytes_per_full_slot"],
                         dict(kv1=585, kv2=877.5, index1=68, index2=102))
        self.assertEqual(sum(result["bytes_per_full_slot"].values()) * 131072 / 2**20, 204.0625)
        self.assertIn("window", result["per_device_bytes"])
        self.assertIn("state_2", result["per_device_bytes"])

    def test_no_inferred_missing_cards(self):
        self.assertIsNone(pool_summary([]))
        with self.assertRaisesRegex(ValueError, "Partial"):
            pool_summary(fixture()[:-1])
        inventories = fixture()
        inventories[-1] = copy.deepcopy(inventories[0])
        with self.assertRaisesRegex(ValueError, "Devices"):
            pool_summary(inventories)

    def test_corrupt_total(self):
        rows = fixture()
        rows[2]["total"] += 1
        with self.assertRaisesRegex(ValueError, "sum"):
            pool_summary(rows)
