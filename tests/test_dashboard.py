"""Exercise the local dashboard without loading models or videos."""
from importlib.util import module_from_spec, spec_from_file_location
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import dashboard


class DashboardTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.runs = self.root / "runs"
        self.runs.mkdir()
        self.legacy = self.root / "logs"
        self.legacy.mkdir()
        config = patch.multiple(
            dashboard, RUNS_DIR=self.runs,
            INPUT_VIDEO=self.root / "missing.mp4", EXTERNAL_VIDEOS_DIR=self.root / "external",
        )
        config.start()
        self.addCleanup(config.stop)
        self.client = dashboard.app.test_client()

    def make_run(self, name):
        folder = self.runs / name
        folder.mkdir(parents=True)
        (folder / "prediction_log.csv").write_text("frame,track_id\n1,2\n", encoding="utf-8")
        return folder

    def test_no_runs_renders(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"No saved analytics runs", response.data)

    def test_missing_source_video_does_not_hide_tracking_output(self):
        run = self.make_run("nested/camera A")
        (run / "tracked.mp4").write_bytes(b"tracked placeholder")
        response = self.client.get("/", query_string={"run": "nested/camera A"})
        self.assertEqual(response.status_code, 200)
        self.assertNotIn(b"/source-video/", response.data)
        self.assertIn(b"/runs/nested/camera%20A/tracked.mp4", response.data)
        download = self.client.get("/runs/nested/camera%20A/tracked.mp4")
        with download:
            self.assertEqual(download.status_code, 200)
            self.assertEqual(download.mimetype, "video/mp4")

    def test_unknown_run_is_not_replaced_with_a_different_run(self):
        self.make_run("valid")
        (self.runs / "empty").mkdir()
        for name in ("unknown", "empty", str(self.runs / "valid")):
            with self.subTest(name=name):
                self.assertEqual(self.client.get("/", query_string={"run": name}).status_code, 404)

    def test_occlusion_log_is_bound_to_selected_run(self):
        first = self.make_run("first")
        self.make_run("second")
        event = [{"frame": 1, "track_id": 2, "status": "occluded"}]
        # Load the lightweight writer without importing torch or the tracking stack.
        logger_path = Path(dashboard.__file__).parent / (
            "boxmot/boxmot/addons/occlusion/occlusion_logger.py"
        )
        spec = spec_from_file_location("test_occlusion_logger", logger_path)
        writer = module_from_spec(spec)
        spec.loader.exec_module(writer)
        log = writer.write_occlusion_log(first, event)
        self.assertEqual(log, first / "occlusion_log.json")
        self.assertEqual(json.loads(log.read_text(encoding="utf-8")), event)
        (self.legacy / "occlusion_log.json").write_text(json.dumps(event), encoding="utf-8")
        response = self.client.get("/?run=first")
        self.assertIn(b"/runs/first/occlusion_log.json", response.data)
        response = self.client.get("/?run=second")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Occlusion log: missing.", response.data)
        self.assertNotIn(b"/runs/first/occlusion_log.json", response.data)
        second = self.runs / "second"
        writer.write_occlusion_log(second, [])
        response = self.client.get("/?run=second")
        self.assertIn(b"Occlusion log: empty.", response.data)
        self.assertNotIn(b"Occlusion log: missing.", response.data)

    def test_corrupt_and_valid_empty_logs_are_distinct(self):
        run = self.make_run("check")
        (run / "planning_log.csv").write_text("frame,track_id\n1,2,3\n", encoding="utf-8")
        (run / "occlusion_log.json").write_text('[{"frame":"bad"}]', encoding="utf-8")
        (run / "lane_validation_log.csv").write_text("frame,track_id\n", encoding="utf-8")
        with self.assertLogs(dashboard.app.logger, level="WARNING"):
            response = self.client.get("/?run=check")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Planning log: unreadable.", response.data)
        self.assertIn(b"Occlusion log: unreadable.", response.data)
        self.assertIn(b"Lane log: empty.", response.data)

    def test_linked_directory_is_not_a_run(self):
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "prediction_log.csv").write_text("frame\n1\n", encoding="utf-8")
        try:
            (self.runs / "alias").symlink_to(outside, target_is_directory=True)
        except (NotImplementedError, OSError):
            self.skipTest("This environment cannot create directory links")
        self.assertEqual(self.client.get("/?run=alias").status_code, 404)
        self.assertEqual(self.client.get("/runs/alias/prediction_log.csv").status_code, 404)


if __name__ == "__main__":
    unittest.main()
