import copy
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

sys.path.append(str(Path(__file__).resolve().parents[1]))
from nettest import generate_pipeline, test, train
from nettest.utils import load_final_net, net_variants

STEP = {
    "convert": {
        "binpack": "o/r/opt.binpack",
        "checkpoint2nnue": {"l1": 1024},
        "optimize": {"ft-optimize": True},
    },
    "trainer": {"owner": "o", "sha": "0"},
    "run": {
        "resume": "none",
        "binpacks": ["o/r/a.binpack"],
        "max_epochs": 1,
        "other_options": {},
    },
}


def make_step(**options):
    step = copy.deepcopy(STEP)
    step["run"]["other_options"].update(options)
    return step


class TestNetVariants(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)

    def test_only_steps_with_ema_have_an_ema_net(self):
        self.assertEqual(net_variants(make_step()), ["net"])
        self.assertEqual(net_variants(make_step(**{"ema-decay": 0})), ["net"])
        self.assertEqual(
            net_variants(make_step(**{"ema-decay": "0.999"})), ["net", "ema"]
        )

    def test_pipeline_tests_both_nets_in_parallel(self):
        recipe = {
            "training": {"steps": [make_step(), make_step(**{"ema-decay": 0.999})]},
            "testing": {"steps": "all"},
        }
        ci, schedule, _ = generate_pipeline.parse_recipe(recipe, None)

        jobs = {k: v for k, v in ci.items() if k.endswith("_test")}
        sha1, sha2 = (step["sha"] for step in recipe["training"]["steps"])
        self.assertEqual(
            set(jobs),
            {f"step_1_{sha1}_test", f"step_2_{sha2}_test", f"step_2_{sha2}_ema_test"},
        )
        net, ema = jobs[f"step_2_{sha2}_test"], jobs[f"step_2_{sha2}_ema_test"]
        self.assertEqual(ema["script"][-1], net["script"][-1] + " --variant ema")
        self.assertEqual(ema["needs"], net["needs"])
        self.assertEqual(ema["stage"], net["stage"])
        self.assertEqual(
            sorted((t["testing_sha"], t["variant"]) for t in schedule["test"]),
            sorted([(sha1, "net"), (sha2, "net"), (sha2, "ema")]),
        )

    def convert(self, variants):
        """run_conversion with a stand-in for the trainer; returns its commands"""
        checkpoint = Path.cwd() / "scratch/abc/run/last.ckpt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.touch()
        Path("cidir").mkdir()
        commands = []

        def execute(name, cmd, cwd, fail_is_ok):
            commands.append(cmd)
            # different nets for different destinations
            Path(cmd[4]).write_text(cmd[4])

        with mock.patch.object(train, "execute", execute):
            train.run_conversion({}, "abc", STEP["convert"], Path.cwd(), variants)
        return commands

    def test_conversion_exports_both_nets(self):
        commands = self.convert(["net", "ema"])

        # .pt, and a conversion and an optimization for each net
        self.assertEqual(len(commands), 5)
        self.assertEqual([c for c in commands if "--ema" in c], [commands[3]])
        self.assertEqual(commands[4][3], commands[3][4])

        net, ema = load_final_net("abc"), load_final_net("abc", "ema")
        self.assertEqual(net["checkpoint"], ema["checkpoint"])
        self.assertNotEqual(net["short_nnue"], ema["short_nnue"])
        self.assertEqual(
            {p.name for p in Path("cidir/step_abc").iterdir()},
            {net["short_nnue"], ema["short_nnue"]},
        )

    def test_conversion_without_ema(self):
        self.assertEqual(len(self.convert(["net"])), 3)
        with open("scratch/abc/final.yaml") as f:
            self.assertEqual(
                set(yaml.safe_load(f)),
                {"short_nnue", "std_nnue", "checkpoint", "artifact_url"},
            )
        with self.assertRaises(AssertionError):
            load_final_net("abc", "ema")

    def test_run_test_plays_the_net_of_the_variant(self):
        self.convert(["net", "ema"])
        Path("scratch/abc/step.yaml").write_text(yaml.dump(STEP))
        Path("scratch/cfg").mkdir()
        code = {"code": {"owner": "o", "sha": "0"}}
        config = {
            "crosscheck": {"binpack": "opt.binpack"},
            "fastchess": {
                **code,
                "options": {"hash": 16, "tc": "1+1", "max_rounds": 1},
            },
            "reference": code,
            "testing": code,
        }
        Path("scratch/cfg/testing.yaml").write_text(yaml.dump(config))
        Path("data").mkdir()
        for f in ("data/opt.binpack", "data/UHO_Lichess_4852_v1.epd", "tool"):
            Path(f).touch()
        tool = Path.cwd() / "tool"

        results = {}
        for variant in ("net", "ema"):
            commands = []

            def execute(name, cmd, *args, _commands=commands, **kwargs):
                _commands.append(" ".join(cmd))
                return ["nElo: 1.5"]

            with mock.patch.multiple(
                test,
                execute=execute,
                ensure_fastchess=lambda _: tool,
                ensure_stockfish=lambda *_: tool,
                ensure_matecheck=lambda: (tool, tool),
                ensure_trainer=lambda _: Path.cwd(),
            ):
                results[variant] = test.run_test({}, "cfg", "abc", variant)

            net = load_final_net("abc", variant)["short_nnue"]
            crosscheck = next(c for c in commands if "cross_check_eval.py" in c)
            self.assertEqual("--ema" in crosscheck, variant == "ema")
            # cross check, matecheck and match
            self.assertEqual(sum(net in c for c in commands), 3)
            self.assertEqual(results[variant], (net, 1.5))

        self.assertNotEqual(results["net"], results["ema"])
        self.assertEqual(
            {p.name for p in Path("cidir/test_cfg_result").iterdir()},
            {"abc_result.txt", "abc_ema_result.txt"},
        )


if __name__ == "__main__":
    unittest.main()
