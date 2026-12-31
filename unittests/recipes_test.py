import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from nettest.meta_recipe import expand_meta_recipe

# What makes the smoke test short
LENGTH = {
    "check-val-every-n-epoch",
    "ema-decay",
    "epoch-size",
    "fake-quant-warmup-steps",
    "lambda-schedule-steps",
    "one-cycle-steps",
    "validation-size",
}

# Parts of file names that the trainer or the options depend on
KINDS = ("relabel-BT4", "relabel-BT6", "leela96", "tb5dtm", "ltc-2026", "searchtree")


def load(name):
    with open(ROOT / name) as f:
        return expand_meta_recipe(yaml.safe_load(f))


class TestSmokeTest(unittest.TestCase):
    """testing.yaml must run into the problems that threats.yaml would have"""

    def setUp(self):
        self.full, self.smoke = load("threats.yaml"), load("testing.yaml")
        self.steps = list(
            zip(
                self.full["training"]["steps"],
                self.smoke["training"]["steps"],
                strict=True,
            )
        )

    def test_same_options(self):
        for i, (full, smoke) in enumerate(self.steps, 1):
            with self.subTest(step=i):
                a, b = full["run"]["other_options"], smoke["run"]["other_options"]
                self.assertEqual(set(a), set(b))
                self.assertEqual({k for k in a if a[k] != b[k]} - LENGTH, set())
                self.assertEqual(full["run"]["resume"], smoke["run"]["resume"])
                self.assertEqual(full["trainer"], smoke["trainer"])
                self.assertEqual(full["convert"], smoke["convert"])

    def test_same_kinds_of_files(self):
        for i, (full, smoke) in enumerate(self.steps, 1):
            with self.subTest(step=i):
                a, b = full["run"]["binpacks"], smoke["run"]["binpacks"]
                self.assertLessEqual(set(b), set(a))
                for kind in KINDS:
                    self.assertEqual(
                        any(kind in f for f in a), any(kind in f for f in b), kind
                    )

    def test_same_engines(self):
        for engine in ("reference", "testing"):
            self.assertEqual(
                self.full["testing"][engine], self.smoke["testing"][engine]
            )


if __name__ == "__main__":
    unittest.main()
