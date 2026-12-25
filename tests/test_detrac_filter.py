import unittest
from eval.detrac import clip,excluded

class RegionTests(unittest.TestCase):
    def test_majority_rule(self):
        self.assertTrue(excluded((0,0,10,10),[(0,0,6,10)]))
        self.assertFalse(excluded((0,0,10,10),[(0,0,5,10)]))
        self.assertFalse(excluded((0,0,10,10),[(20,20,30,30)]))
    def test_clip_to_image(self):
        self.assertEqual(clip((-1,-3,20,30),12,10),(0,0,12,10))

class DetectorTests(unittest.TestCase):
    def test_confidence_floor_changes_recall_not_identity(self):
        from eval.detection_diagnostics import score
        gt={1:[(1,(0,0,10,10)),(2,(20,0,10,10))]}
        cache={"frames":[{"index":1,"detections":[[0,0,10,10,.9,2],[20,0,30,10,.2,2]]}]}
        self.assertEqual(score(gt,cache,.05)["recall"],1)
        self.assertEqual(score(gt,cache,.6)["recall"],.5)
