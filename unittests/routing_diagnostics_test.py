import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nettest.train import run_step


class TestRoutingDiagnostics(unittest.TestCase):
    def test_publish_for_finished_interrupted_and_failed_training(self):
        for outcome in (True, False, RuntimeError("test failure")):
            with self.subTest(outcome=outcome), TemporaryDirectory() as tmp:
                root = Path(tmp)
                stage = root / "scratch" / "job"
                run = stage / "run"
                run.mkdir(parents=True)
                (root / "cidir").mkdir()
                (stage / "step.yaml").write_text(
                    "sha: job\ntrainer: {}\nrun: {}\nconvert: {routing_diagnostics: true}\n"
                )
                paths = ["routing-settings.json", "routing-history.csv"]
                if outcome is True:
                    paths.extend(("final-routing.csv", "routing-profile.txt"))
                for name in paths:
                    (run / name).write_text(f"{name} contents")
                (run / "last.ckpt").touch()
                (run / "last.pt").touch()

                output = io.StringIO()
                with (
                    redirect_stdout(output),
                    patch.object(Path, "cwd", return_value=root),
                    patch("nettest.train.ensure_trainer", return_value=root),
                    patch(
                        "nettest.train.run_trainer",
                        return_value=outcome,
                        side_effect=outcome if isinstance(outcome, Exception) else None,
                    ),
                    patch("nettest.train.run_conversion") as convert,
                ):
                    if isinstance(outcome, Exception):
                        with self.assertRaisesRegex(RuntimeError, "test failure"):
                            run_step({}, "job", "None")
                    else:
                        run_step({}, "job", "None")
                self.assertEqual(convert.call_count, int(outcome is True))
                artifacts = root / "cidir" / "step_job"
                artifact_names = {
                    "routing-settings.json": "routing-settings-job.json",
                    "routing-history.csv": "routing-history-job.csv",
                    "final-routing.csv": "final-routing-job.csv",
                    "routing-profile.txt": "routing-profile-job.txt",
                }
                self.assertEqual(
                    sorted(p.name for p in artifacts.iterdir()),
                    sorted(artifact_names[name] for name in paths),
                )
                for name in paths:
                    artifact_name = artifact_names[name]
                    self.assertEqual(
                        (artifacts / artifact_name).read_text(), f"{name} contents"
                    )
                    self.assertIn(f"/artifacts/raw/step_job/{artifact_name}", output.getvalue())
