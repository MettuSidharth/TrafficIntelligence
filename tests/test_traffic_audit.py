"""Regression coverage for custom analytics rather than upstream vendor tests."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import dashboard
from eval.evaluate_metrics import evaluate_occlusion_events
from eval.mot_eval import evaluate, load_mot

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_log", ROOT / "boxmot/boxmot/addons/occlusion/run_log.py")
run_log = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_log)


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.runs = self.base / "runs"
        self.logs = self.base / "logs"
        self.logs.mkdir()
        self.external = self.base / "external"
        self.external.mkdir()
        for name in ("predict", "second"):
            d = self.runs / name
            d.mkdir(parents=True)
            (d / "prediction_log.csv").write_text("frame,track_id,KEEP_LANE,LANE_CHANGE,SLOW_DOWN\n")
        # A legacy shared log must never contaminate the selected run.
        (self.logs / "occlusion_log.json").write_text(json.dumps([
            {"frame": 1, "track_id": 1, "status": "occluded"},
            {"frame": 2, "track_id": 1, "status": "reappeared"},
        ]))
        patcher = patch.multiple(dashboard, RUNS_DIR=self.runs, PREDICT_DIR=self.runs / "predict",
                                 EXP_DIR=self.runs / "exp", LOGS_DIR=self.logs,
                                 INPUT_VIDEO=self.base / "traffic.mp4", EXTERNAL_VIDEOS_DIR=self.external)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = dashboard.app.test_client()

    def test_missing_legacy_run_is_unknown_not_zero(self):
        response = self.client.get("/?run=predict")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Occlusion metrics pending", response.data)
        self.assertNotIn(b"Download audit log", response.data)

    def test_unknown_and_traversal_run_rejected(self):
        for path in ("/?run=exp", "/?run=../logs", "/?run=../../"):
            self.assertEqual(self.client.get(path).status_code, 404)

    def test_unknown_source_does_not_crash(self):
        response = self.client.get("/?run=second")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Input video unavailable", response.data)

    def test_run_scoped_complete_zero_and_recovery(self):
        d = self.runs / "predict"
        run_log.begin_run(d, True, "traffic.mp4")
        run_log.finish_run(d, [], "complete", "traffic.mp4")
        events, metrics, status = dashboard.run_occlusion(d)
        self.assertEqual(events, [])
        self.assertEqual(metrics["occlusion_events"], 0)
        self.assertIsNone(status)
        d2 = self.runs / "second"
        run_log.begin_run(d2, True, "other.mp4")
        run_log.finish_run(d2, [{"frame": 1, "track_id": 2, "status": "occluded"},
                               {"frame": 9, "track_id": 2, "status": "reappeared"}],
                           "complete", "other.mp4")
        self.assertEqual(dashboard.run_occlusion(d2)[1]["recovered_occlusions"], 1)
        self.assertEqual(dashboard.run_occlusion(d)[1]["occlusion_events"], 0)

    def test_partial_and_reused_runs_do_not_expose_old_metrics(self):
        d = self.runs / "predict"
        run_log.finish_run(d, [], "complete", "traffic.mp4")
        run_log.begin_run(d, True, "traffic.mp4")
        self.assertIsNone(dashboard.run_occlusion(d)[1])
        run_log.finish_run(d, [], "interrupted", "traffic.mp4")
        self.assertIsNone(dashboard.run_occlusion(d)[1])
        run_log.begin_run(d, False, "traffic.mp4")
        self.assertIsNone(dashboard.run_occlusion(d)[1])

    def test_manifest_mismatch_is_not_evidence(self):
        d = self.runs / "predict"
        run_log.finish_run(d, [], "complete", "traffic.mp4")
        (d / "occlusion_log.json").write_text('[{"frame":1}]')
        self.assertIsNone(dashboard.run_occlusion(d)[1])

    def test_preview_is_bounded_but_total_is_not(self):
        d = self.runs / "predict"
        (d / "prediction_log.csv").write_text(
            "frame,track_id,KEEP_LANE,LANE_CHANGE,SLOW_DOWN\n" +
            "".join(f"{i},{i},1,0,0\n" for i in range(1, 1001)))
        response = self.client.get("/?run=predict")
        self.assertEqual(response.status_code, 200)
        body = response.get_data(as_text=True)
        self.assertIn("1000 behavior evaluations", body)
        self.assertIn("Tables preview up to 250 rows", body)
        self.assertNotIn("#1000", body)
        self.assertIn("#250", body)

    def test_download_route_does_not_serve_shared_log(self):
        self.assertEqual(self.client.get("/occlusion-log").status_code, 404)


class OcclusionStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("occlusion_state", ROOT / "boxmot/boxmot/addons/occlusion/occlusion_state.py")
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_threshold_and_reappearance_occur_once(self):
        s = self.module.OcclusionState(missing_threshold=3, max_occlusion_frames=5)
        self.assertFalse(s.update_visible(9, (1, 2)))
        self.assertEqual([s.mark_missed(9) for _ in range(4)], [False, False, True, False])
        self.assertTrue(s.is_occluded(9))
        self.assertTrue(s.update_visible(9, (2, 3)))
        self.assertFalse(s.update_visible(9, (3, 4)))

    def test_expired_track_does_not_count_as_recovered(self):
        s = self.module.OcclusionState(missing_threshold=2, max_occlusion_frames=3)
        s.update_visible(3, (0, 0))
        for _ in range(4):
            s.mark_missed(3)
        self.assertEqual(s.expire_stale_tracks(), [3])
        self.assertFalse(s.update_visible(3, (1, 1)))

    def test_legacy_duplicate_and_invalid_transitions_are_counted(self):
        rows = [{"frame": frame, "track_id": 3, "status": status}
                for frame, status in [(1, "reappeared"), (2, "occluded"),
                                      (3, "occluded"), (4, "reappeared")]]
        m = evaluate_occlusion_events(rows)
        self.assertEqual((m["recovered_occlusions"], m["invalid_reappearances"],
                          m["duplicate_occlusion_rows"]), (1, 1, 1))


class MOTTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.gt = root / "gt.txt"
        self.pred = root / "pred.txt"
        self.gt.write_text("1,1,0,0,10,10,1\n1,2,20,0,10,10,1\n2,1,1,0,10,10,1\n2,2,21,0,10,10,1\n")

    def test_perfect_tracking(self):
        self.pred.write_text(self.gt.read_text())
        m = evaluate(self.gt, self.pred, 2)
        for key in ("HOTA", "MOTA", "IDF1"):
            self.assertAlmostEqual(m[key], 1)
        self.assertEqual(m["ID_switches"], 0)

    def test_identity_swap_despite_perfect_boxes(self):
        self.pred.write_text("1,1,0,0,10,10,1\n1,2,20,0,10,10,1\n2,2,1,0,10,10,1\n2,1,21,0,10,10,1\n")
        m = evaluate(self.gt, self.pred, 2)
        self.assertEqual(m["ID_switches"], 2)
        self.assertAlmostEqual(m["MOTA"], .5)
        self.assertAlmostEqual(m["IDF1"], .5)
        self.assertLess(m["HOTA"], 1)
        self.assertEqual(m["FP"], 0)
        self.assertEqual(m["FN"], 0)

    def test_empty_tracker(self):
        self.pred.write_text("")
        m = evaluate(self.gt, self.pred, 2)
        self.assertEqual(m["FN"], 4)
        self.assertEqual(m["HOTA"], 0)
        self.assertEqual(m["IDF1"], 0)

    def test_duplicate_and_invalid_boxes_rejected(self):
        for data in ("1,1,0,0,10,10,1\n1,1,1,0,10,10,1\n",
                     "1,1,0,0,-10,10,1\n", "3,1,0,0,10,10,1\n", "1,1,nan,0,10,10,1\n"):
            self.pred.write_text(data)
            with self.assertRaises(ValueError):
                load_mot(self.pred, 2)

    def test_ignored_ground_truth_requires_preprocessing(self):
        self.gt.write_text("1,1,0,0,10,10,0\n")
        with self.assertRaises(ValueError):
            load_mot(self.gt, 2, ground_truth=True)


if __name__ == "__main__":
    unittest.main()
