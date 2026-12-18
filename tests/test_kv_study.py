import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/kv_study"))
from analyze import HEADS, K, LRU, SOURCES, analyze, estimate_mib, local_slots, planner_tokens, verify


def example(pos):
    row = dict(pos=pos, req=1, bases=[256*page for page in (9, 5, 11, 3, 7)],
               sources={}, storage={}, picks={}, lengths={}, pages={})
    for i in range(2, 40):
        key = str(i)
        source = max(j for j in SOURCES if j <= i)
        row["storage"][key] = row["sources"][key] = source
        width = 128 if i < 20 else 256
        row["pages"][key] = width
        row["picks"][key] = [b//256*width+j for b in row["bases"][:K//width] for j in range(width)]
        row["lengths"][key] = [K]
    return row


class TestStudy(unittest.TestCase):
    def test_planner_field(self):
        self.assertEqual(planner_tokens(b"DSV4 memory calculation: bytes_per_full_token=1632.50, "
                                        b"available_bytes=22.93 GB, full_token=14915584\n"), [14915584])

    def test_observed_sizes(self):
        self.assertEqual(estimate_mib(4, 34816), 503738880/2**20)
        self.assertEqual(estimate_mib(4, 139264), 1185784320/2**20)
        self.assertEqual(estimate_mib(1, 139264), 449751552/2**20)

    def test_disjoint_pages_and_invalid_tail(self):
        row = example(1024)
        self.assertEqual(verify(row), {h: set(range(K)) for h in HEADS})
        with self.assertRaises(ValueError):
            local_slots(row["picks"]["2"], row["bases"][:4], 2, 1022)

    def test_mismatched_owner_or_order(self):
        row = example(1024)
        row["storage"]["24"] = 24
        with self.assertRaises(ValueError):
            verify(row)
        row = example(1024)
        row["picks"]["25"].reverse()
        with self.assertRaises(ValueError):
            verify(row)

    def test_lru_protects_current_batch(self):
        c = LRU(3)
        self.assertEqual(c.access({1, 2, 3}), 3)
        self.assertEqual(c.access({1, 4}), 1)
        self.assertEqual(set(c.data), {1, 3, 4})
        self.assertEqual(c.access({3, 4}), 0)

    def test_shared_versus_independent_and_extra_step(self):
        d, o, m = analyze("trace-4096-0", [example(i) for i in range(1024, 1027)],
                          dict(index=0, prompt=1024, output=3))
        self.assertEqual((len(d), len(o)), (2, 1))
        self.assertEqual(d[0]["unique_all"], 4*K)
        self.assertEqual(o[0]["same_total"], 8*K)
        self.assertEqual([(x["shared_miss"], x["separate_miss"]) for x in m
                          if x["budget"] == 2560], [(512, 2560), (0, 0)])
