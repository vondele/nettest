import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import yaml

from diagnostics.tag_mix.report import HERE, split_entry, summarize
from nettest.generate_pipeline import parse_recipe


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

    def test_ci_recipe(self):
        recipe = yaml.safe_load((HERE.parents[1] / "testing.yaml").read_text())
        production = yaml.safe_load((HERE.parents[1] / "threats.yaml").read_text())
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            Path, "cwd", return_value=Path(tmp)
        ), redirect_stdout(io.StringIO()):
            pipeline, schedule, expanded = parse_recipe(
                recipe, "environments/clariden.yaml"
            )
        self.assertEqual(len(schedule["train"]), 5)
        self.assertEqual(schedule["test"], [])
        self.assertNotIn("::", str(pipeline["ensureDataJob"]["script"]))
        required = set()
        for step, original in zip(
            expanded["training"]["steps"], production["training"]["steps"], strict=True
        ):
            run = step["run"]
            self.assertIn("tag_mix", run)
            self.assertEqual(run["max_epochs"], 2)
            self.assertEqual(step["trainer"], original["trainer"])
            for key, value in run["other_options"].items():
                self.assertEqual(value, original["run"]["other_options"][key])
            files = [split_entry(x)[1] for x in run["binpacks"]]
            self.assertEqual(files, original["run"]["binpacks"])
            required.update(files)
            job = pipeline[step["stage"] + "_rep_0_train"]
            self.assertIn("step_" + step["sha"], job["artifacts"]["paths"])
        downloaded = {
            f"{entry['owner']}/{entry['repo']}/{file}"
            for entry in schedule["data"]
            for file in entry["filenames"]
        }
        self.assertEqual(downloaded, required)
