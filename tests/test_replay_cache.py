import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import cv2
import numpy as np

from eval.replay_trackers import iter_frames, load_cache, replay
from eval.synthetic_traffic import generate


class RecordingAdapter:
    def __init__(self):
        self.seen = []

    def update(self, dets, image):
        self.seen.append((dets.copy(), image.copy()))
        # deliberately mutate the input to prove another replay sees originals
        dets[:] = 0
        return []


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        generate(self.root,"clear",123,8)
        self.cachepath=self.root/"cache.json"

    def test_identical_replay_inputs_even_after_mutation(self):
        cache=load_cache(self.cachepath)
        a,b=RecordingAdapter(),RecordingAdapter()
        for name,adapt in [("a",a),("b",b)]:
            result=replay(cache,self.root/"images",adapt,self.root/f"{name}.txt")
            self.assertEqual(result["frames"],8)
        for left,right in zip(a.seen,b.seen):
            np.testing.assert_array_equal(left[0],right[0])
            np.testing.assert_array_equal(left[1],right[1])

    def test_corrupted_image_fails_before_tracker(self):
        cache=load_cache(self.cachepath)
        p=self.root/"images"/cache["frames"][0]["name"]
        p.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError,"checksum"):
            next(iter_frames(cache,self.root/"images"))

    def test_cache_order_and_source_provenance(self):
        raw=json.loads(self.cachepath.read_text())
        raw["frames"][0]["index"]=2
        self.cachepath.write_text(json.dumps(raw))
        with self.assertRaises(ValueError):
            load_cache(self.cachepath)
        raw["frames"][0]["index"]=1
        raw.pop("source_kind")
        self.cachepath.write_text(json.dumps(raw))
        with self.assertRaises(ValueError):
            load_cache(self.cachepath)

    def test_synthetic_sequences_reproduce_bytes(self):
        another=self.root/"another"
        generate(another,"clear",123,8)
        self.assertEqual(self.cachepath.read_bytes(),(another/"cache.json").read_bytes())
        self.assertEqual((self.root/"gt.txt").read_bytes(),(another/"gt.txt").read_bytes())
