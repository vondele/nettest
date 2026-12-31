import unittest
from collections import Counter

import yaml

from report import HERE, split_entry, summarize


class TagMixTest(unittest.TestCase):
    def test_logging_prefix(self):
        self.assertEqual(split_entry("bt4::foo.binpack"), ("bt4", "foo.binpack"))
        self.assertEqual(split_entry("foo.binpack"), ("untagged", "foo.binpack"))
        for bad in ("::foo", "a::"):
            with self.assertRaises(ValueError):
                split_entry(bad)

    def test_sum_rows_across_ranks_and_repeated_files(self):
        tags = ["tree", "game", "tree", "ltc"]
        ranks = [[[1, 1, 2, 0], [1, 2, 1, 0]], [[0, 3, 1, 0], [2, 2, 0, 0]]]
        counts = dict(summarize(tags, ranks, 8))
        self.assertEqual(counts[1], {"tree": 4, "game": 4, "ltc": 0})
        self.assertEqual(counts["both"], {"tree": 8, "game": 8, "ltc": 0})
        with self.assertRaises(RuntimeError):
            list(summarize(tags, ranks, 9))

    def test_snapshot(self):
        stages = yaml.safe_load((HERE / "mix.yaml").read_text())["stages"]
        entries = [list(map(split_entry, s["binpacks"])) for s in stages.values()]
        self.assertEqual(list(map(len, entries)), [60, 60, 60, 91, 91])
        self.assertEqual(entries[0], entries[1])
        self.assertEqual(entries[3], entries[4])
        ltc = Counter(path for tag, path in entries[3] if tag == "ltc")
        self.assertEqual(list(ltc.values()), [8] * 6)
        for stage in stages.values():
            self.assertTrue(stage["tree-pc-filter"])
            self.assertEqual(stage["tree-sample-accept"], 0.12)
            self.assertEqual(stage["decided-score"], 1000)
            self.assertEqual(stage["decided-accept"], 0.3)
