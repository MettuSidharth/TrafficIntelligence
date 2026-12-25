import unittest,tempfile
from pathlib import Path
from eval.aggregate_multiscene import evaluate_scenes

class MultisceneTests(unittest.TestCase):
    def test_sequence_identity_is_independent_and_misses_count(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/"a.gt").write_text("1,1,0,0,10,10,1\n2,1,0,0,10,10,1\n")
            (p/"a.pred").write_text("1,7,0,0,10,10,1\n2,7,0,0,10,10,1\n")
            (p/"b.gt").write_text("1,1,20,20,10,10,1\n2,1,20,20,10,10,1\n")
            (p/"b.pred").write_text("1,8,20,20,10,10,1\n")
            result=evaluate_scenes({"a":(p/"a.gt",p/"a.pred",2),"b":(p/"b.gt",p/"b.pred",2)})
            self.assertEqual(result["ID_switches"],0);self.assertEqual(result["FN"],1)
            self.assertAlmostEqual(result["MOTA"],.75)
            self.assertAlmostEqual(result["IDF1"],6/7)
    def test_no_scenes_is_error(self):
        with self.assertRaises(ValueError):evaluate_scenes({})
