"""Additional review of nested runs, video serving, larger logs and event lifecycle."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import dashboard
from eval.evaluate_metrics import evaluate_occlusion_events
from eval.mot_eval import evaluate

class RepeatDashboardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.runs = self.root / "runs"
        self.runs.mkdir()
        self.external = self.root / "external"
        self.external.mkdir()
        self.parent = self.make_run("batch")
        self.child = self.make_run("batch/child")
        self.sibling = self.make_run("other")
        patcher = patch.multiple(dashboard, RUNS_DIR=self.runs, PREDICT_DIR=self.parent, EXP_DIR=self.parent,
                                 LOGS_DIR=self.root / "logs", INPUT_VIDEO=self.root / "traffic.mp4",
                                 EXTERNAL_VIDEOS_DIR=self.external)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = dashboard.app.test_client()

    def make_run(self, name):
        folder = self.runs / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "prediction_log.csv").write_text("frame,track_id,KEEP_LANE,LANE_CHANGE,SLOW_DOWN\n")
        return folder

    def mkvideo(self, folder, name, n=100, stamp=1000):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"X" * n)
        os.utime(path, (stamp, stamp))
        return path

    def test_parent_never_plays_newer_child_run(self):
        self.mkvideo(self.parent, "parent.mp4")
        self.mkvideo(self.child, "child.mp4", stamp=1001)
        body = self.client.get("/?run=batch").get_data(as_text=True)
        self.assertIn("/runs/batch/parent.mp4", body)
        self.assertNotIn("/runs/batch/child/child.mp4", body)
        body = self.client.get("/?run=batch/child").get_data(as_text=True)
        self.assertIn("/runs/batch/child/child.mp4", body)
        self.assertNotIn("/runs/batch/parent.mp4", body)

    def test_parent_with_child_only_has_no_tracked_video(self):
        self.mkvideo(self.child, "child.mp4")
        body = self.client.get("/?run=batch").get_data(as_text=True)
        self.assertNotIn("/runs/batch/child/child.mp4", body)

    def test_nested_media_subdir_is_allowed_but_temp_and_directory_are_not(self):
        self.mkvideo(self.parent, "video/output.mp4")
        self.mkvideo(self.parent, "video/temp_unfinished.mp4", stamp=1001)
        fake = self.parent / "folder.mp4"
        fake.mkdir()
        os.utime(fake, (1002,1002))
        body = self.client.get("/?run=batch").get_data(as_text=True)
        self.assertIn("/runs/batch/video/output.mp4", body)
        self.assertNotIn("temp_unfinished.mp4", body)
        self.assertNotIn("folder.mp4", body)

    def test_video_content_type_range_and_unknown_paths(self):
        self.mkvideo(self.parent, "parent.mp4", n=512)
        r=self.client.get("/runs/batch/parent.mp4",headers={"Range":"bytes=2-11"})
        self.assertEqual(r.status_code,206)
        self.assertEqual(r.mimetype,"video/mp4")
        self.assertEqual(r.data,b"XXXXXXXXXX")
        r.close()
        for path in ["/runs/../traffic.mp4","/runs/other/unknown.mp4","/source-video/unknown.mp4"]:
            self.assertEqual(self.client.get(path).status_code,404)

    def test_symbolic_link_video_outside_selected_run_excluded(self):
        outside=self.mkvideo(self.sibling,"elsewhere.mp4")
        link=self.parent/"symlink.mp4"
        try: link.symlink_to(outside)
        except OSError: self.skipTest("symlinks unsupported")
        body=self.client.get("/?run=batch").get_data(as_text=True)
        self.assertNotIn("symlink.mp4", body)

    def test_5000_row_preview_and_run_isolation(self):
        header="frame,track_id,KEEP_LANE,LANE_CHANGE,SLOW_DOWN\n"
        data=header+"".join(f"{i},{i},1,0,0\n" for i in range(1,5001))
        (self.parent/"prediction_log.csv").write_text(data)
        (self.child/"prediction_log.csv").write_text(header+"1,99,0,0,1\n")
        parent=self.client.get("/?run=batch").get_data(as_text=True)
        child=self.client.get("/?run=batch/child").get_data(as_text=True)
        self.assertIn("5000 behavior evaluations", parent)
        self.assertIn("1 behavior evaluations", child)
        self.assertIn("#250", parent)
        self.assertNotIn("#5000", parent)

class RepeatMetricsTests(unittest.TestCase):
    def test_1000_tracks_multiple_lifecycle_outcomes(self):
        events=[]
        for tid in range(1,1001):
            events.extend([{"track_id":tid,"frame":3,"status":"occluded"},
                           {"track_id":tid,"frame":4,"status":"occluded"}])
            if tid % 4 == 0:
                events.append({"track_id":tid,"frame":5,"status":"reappeared"})
                events.append({"track_id":tid,"frame":6,"status":"reappeared"})
            elif tid % 4 == 1:
                events.append({"track_id":tid,"frame":8,"status":"expired"})
            elif tid % 4 == 2:
                events.extend([{"track_id":tid,"frame":8,"status":"reappeared"},
                               {"track_id":tid,"frame":9,"status":"occluded"}])
        metrics=evaluate_occlusion_events(events)
        self.assertEqual((metrics["tracks_seen"],metrics["occlusion_events"],metrics["recovered_occlusions"],
                          metrics["expired_occlusions"],metrics["unresolved_occlusions"],
                          metrics["duplicate_occlusion_rows"],metrics["invalid_reappearances"]),
                         (1000,1250,500,250,500,1000,250))

    def test_100_frame_20_object_perfect_and_no_detections(self):
        with tempfile.TemporaryDirectory() as path:
            path=Path(path);gt=path/"gt.txt"; pred=path/"pred.txt"
            gt.write_text("".join(f"{f},{id},{id*30},{f},20,10,1\n" for f in range(1,101) for id in range(1,21)))
            pred.write_text(gt.read_text())
            result=evaluate(gt,pred,100)
            self.assertAlmostEqual(result["HOTA"],1)
            self.assertAlmostEqual(result["MOTA"],1)
            self.assertAlmostEqual(result["IDF1"],1)
            pred.write_text("")
            result=evaluate(gt,pred,100)
            self.assertEqual(result["FN"],2000)
            self.assertEqual(result["HOTA"],0)
            self.assertEqual(result["IDF1"],0)
