import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import yaml

from nettest.generate_pipeline import parse_recipe
from nettest.train import training_inputs


class TaggedTrainingTest(unittest.TestCase):
    def test_smoke_pipeline(self):
        recipe = yaml.safe_load(
            (Path(__file__).parents[1] / "testing.yaml").read_text()
        )
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            Path, "cwd", return_value=Path(tmp)
        ), redirect_stdout(io.StringIO()):
            pipeline, schedule, expanded = parse_recipe(
                recipe, "environments/clariden.yaml"
            )
            first, second = expanded["training"]["steps"]
            staged = Path(tmp, "scratch", second["sha"], "step.yaml")
            run = yaml.safe_load(staged.read_text())["run"]
        self.assertEqual(len(schedule["train"]), 2)
        self.assertEqual(len(schedule["test"]), 1)
        self.assertNotIn("::", str(pipeline["ensureDataJob"]["script"]))
        self.assertNotIn("tag_mix", run)
        self.assertEqual(run["resume"], "previous_checkpoint")
        self.assertEqual(first["run"]["sources"], run["sources"])
        self.assertEqual(first["trainer"], second["trainer"])
        opts = run["other_options"]
        self.assertEqual(
            opts["source-steps"],
            run["max_epochs"] * (opts["epoch-size"] // opts["batch-size"]),
        )
        self.assertEqual(
            first["run"]["other_options"]["source-steps"], opts["source-steps"]
        )
        *files, sources = training_inputs(run, Path("/data"))
        self.assertEqual(json.loads(sources.removeprefix("--sources=")), run["sources"])
        self.assertEqual({arg.split("::")[0] for arg in files}, set(run["sources"]))
        self.assertEqual(len(set(files)), len(files))
        fetched = {
            f"/data/{entry['owner']}/{entry['repo']}/{file}"
            for entry in schedule["data"]
            for file in entry["filenames"]
        }
        self.assertEqual(
            {arg.split("::")[1] for arg in files}
            | {"/data/" + second["convert"]["binpack"]},
            fetched,
        )
        self.assertFalse(run["sources"]["bt6_tree"]["has_outcome"])
        self.assertEqual(run["sources"]["bt6_tree"]["random_reject"], 0.25)

    def test_legacy_and_default_inputs(self):
        run = {"binpacks": ["a.binpack", "a.binpack"]}
        self.assertEqual(training_inputs(run, Path("/data")), ["/data/a.binpack"] * 2)
        run["sources"] = {"default": {"weights": 1}}
        self.assertEqual(
            training_inputs(run, Path("/data"))[:-1], ["/data/a.binpack"] * 2
        )
