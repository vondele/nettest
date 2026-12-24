import base64
import hashlib
import json
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

from nettest import test, train


class BiasComparisonTest(unittest.TestCase):
    def test_only_lut_changes_and_matches_use_distinct_nets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            step = root / "scratch" / "step"
            run = step / "run"
            run.mkdir(parents=True)
            checkpoint = run / "last.ckpt"
            checkpoint.touch()
            (step / "step.yaml").write_text("trainer: {}")
            (root / "cidir").mkdir()
            (root / "data").mkdir()
            for name in ("UHO_Lichess_4852_v1.epd", "sample.binpack"):
                (root / "data" / name).touch()
            engine = root / "engine"
            engine.touch()
            prefix = (
                struct.pack("<III", 1, 2, 3)
                + b"abc"
                + struct.pack("<III", 0x4D4F453D, 3, 128)
            )
            original = prefix + b"abc" + b"weights"
            alt = prefix + b"xyz" + b"weights"
            settings = run / "routing-settings.json"
            settings.write_text(
                json.dumps(
                    {
                        "bias_0.85_lut": {
                            "expert_ids_uint8_base64": base64.b64encode(
                                b"def"
                            ).decode(),
                            "bias_multiplier": 0.85,
                            "primary_sha256": hashlib.sha256(b"abc").hexdigest(),
                        },
                        "comparison_lut": {
                            "expert_ids_uint8_base64": base64.b64encode(
                                b"xyz"
                            ).decode(),
                            "bias_multiplier": 0.5,
                            "primary_sha256": hashlib.sha256(b"abc").hexdigest(),
                        },
                    }
                )
            )

            def serialize(name, cmd, *args, **kwargs):
                Path(cmd[4]).write_bytes(original)

            config = root / "scratch" / "test"
            config.mkdir()
            code = {"code": {"sha": "abc"}}
            (config / "testing.yaml").write_text(
                yaml.safe_dump(
                    {
                        "fastchess": dict(
                            code,
                            options={
                                "hash": 16,
                                "max_rounds": 5000,
                                "tc": "10+0.1",
                                "opening_seed": 123,
                            },
                        ),
                        "reference": code,
                        "testing": code,
                        "crosscheck": {"binpack": "sample.binpack"},
                    }
                )
            )
            with (
                patch.object(Path, "cwd", return_value=root),
                patch("nettest.train.find_most_recent", return_value=checkpoint),
                patch("nettest.train.execute", side_effect=serialize),
                patch("nettest.test.ensure_stockfish", return_value=engine),
                patch("nettest.test.ensure_fastchess", return_value=engine),
                patch("nettest.test.ensure_matecheck", return_value=(engine, engine)),
                patch("nettest.test.ensure_trainer", return_value=root),
                patch("nettest.test.run_matecheck") as mates,
                patch("nettest.test.execute", return_value=["nElo: -10"]) as calls,
            ):
                train.run_conversion(
                    {},
                    "step",
                    {
                        "checkpoint2nnue": {},
                        "compare_eval_bias": True,
                        "primary_eval_bias": 0.85,
                    },
                    root,
                )
                final = test.load_final("step")
                self.assertEqual(
                    Path(final["std_nnue"]).read_bytes(), prefix + b"defweights"
                )
                variant = Path(final["comparison"]["std_nnue"])
                self.assertEqual(variant.read_bytes(), alt)
                with self.assertRaises(ValueError):
                    train.export_bias_variant(variant, settings)
                test.run_test({}, "test", "step")
                test.run_test({}, "test", "step")
                self.assertEqual(mates.call_count, 2)
                checks = [
                    c.args[1]
                    for c in calls.call_args_list
                    if "cross_check_eval.py" in c.args[1]
                ]
                self.assertEqual(len(checks), 2)
                self.assertIn("--eval-bias-multiplier=0.85", checks[0])
                self.assertEqual(
                    len(
                        list((root / "cidir" / "test_test_result").glob("*_result.txt"))
                    ),
                    2,
                )
                self.assertIn("--eval-bias-multiplier=0.5", checks[1])
                matches = [c for c in calls.call_args_list if "-rounds" in c.args[1]]
                self.assertEqual(len(matches), 2)
                self.assertNotEqual(matches[0].args[2], matches[1].args[2])
                for call, net in zip(matches, [final, final["comparison"]]):
                    cmd = call.args[1]
                    self.assertIn("option.EvalFile=" + net["std_nnue"], cmd)
                    self.assertEqual(cmd[cmd.index("-srand") + 1], "123")
                    self.assertEqual(cmd[cmd.index("-rounds") + 1], "5000")
