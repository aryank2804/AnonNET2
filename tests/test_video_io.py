"""CPU smoke tests with real MP4 files and stand-ins for the GPU models."""
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import cv2
    import imageio
    import imageio_ffmpeg
    import numpy as np
except ImportError:
    cv2 = None

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(cv2, "requires OpenCV, imageio, imageio-ffmpeg and NumPy")
class VideoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "clips/test.mp4"
        self.source.parent.mkdir()
        self.check = self.root / "check.json"
        self.addCleanup(os.chdir, os.getcwd())

    def make_video(self, n):
        with imageio.get_writer(str(self.source), fps=24, codec="libx264", quality=9) as writer:
            for i in range(n):
                writer.append_data(np.full((64, 96, 3), i, np.uint8))

    def test_validation(self):
        self.make_video(155)
        face = SimpleNamespace(bbox=np.array([110, 110, 130, 130]), det_score=0.9)
        for second in (None, 132):
            indices = iter(range(155))
            app = SimpleNamespace(prepare=lambda **kw: None,
                                  det_model=SimpleNamespace(session=SimpleNamespace(get_providers=lambda: ["CPU"])),
                                  get=lambda img: [face] * (2 if next(indices) == second else 1))
            modules = {"insightface.app": SimpleNamespace(FaceAnalysis=lambda **kw: app),
                       "runtime": SimpleNamespace(configure_ort=lambda: None)}
            args = ["check_input.py", str(self.check), "81", str(self.root), f"test={self.source}"]
            with patch.dict(sys.modules, modules), patch.object(sys, "argv", args):
                runpy.run_path(str(ROOT / "image/check_input.py"))
            report = json.loads(self.check.read_text())["test"]
            self.assertEqual(report["ok"], second is None)
            if second is None:
                self.assertEqual(report["frames"], 155)
            else:
                self.assertIn("frame 132", report["reason"])

    def test_swap(self):
        (self.root / "dvx/DreamID-V").mkdir(parents=True)
        (self.root / "work/faces").mkdir(parents=True)
        (self.root / "work/faces/test.png").write_bytes(b"fixed identity")
        csv = self.root / "crop.csv"
        csv.write_text("clip,left,top,right,bottom\ntest,0.125,0,0.875,1\n")
        env = dict(R=str(self.root), WORK="work", CLIPS="clips", CROPS_CSV=str(csv),
                   ANONNET2_CHECK=str(self.check))
        calls = []

        fail_middle = False

        def pose(path, ref):
            if fail_middle and Path(path).parent.parts[-2:] == ("00000073", "initial"):
                raise AssertionError("face lost for 46 frames (19-64), more than 8: not swapped safely")
            for name in ("pose", "mask"):
                target = Path(path).parent / f"temp_generated/input_{name}.mp4"
                target.write_bytes(Path(path).read_bytes())

        def generate(prompt, paths, **kw):
            self.assertEqual(prompt, "chang face")
            self.assertEqual(Path(paths[2]).read_bytes(), b"fixed identity")
            self.assertEqual(kw["seed"], 42)
            cap = cv2.VideoCapture(paths[0])
            values = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                values.append(round(frame.mean()))
            cap.release()
            self.assertEqual(len(values), kw["frame_num"])
            calls.append(values)
            # Distinct output per window makes duplicate context visible.
            data = np.full((len(values), 64, 96, 3), 50 * len(calls), np.uint8)
            tensor = SimpleNamespace(numpy=lambda: data)
            for name in ("round", "byte", "permute", "cpu"):
                setattr(tensor, name, lambda *args: tensor)
            class Result:
                def clamp(self, *args): return self
                def __add__(self, value): return self
                def __mul__(self, value): return tensor
            return Result()

        cuda = SimpleNamespace(reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 0)
        modules = {"torch": SimpleNamespace(cuda=cuda),
                   "generate_dreamidv": SimpleNamespace(generate_pose_and_mask_videos=pose),
                   "tolerant_v2": SimpleNamespace(get_video_npy=None),
                   "dreamidv_wan": SimpleNamespace(DreamIDV=lambda **kw: SimpleNamespace(generate=generate)),
                   "dreamidv_wan.configs": SimpleNamespace(WAN_CONFIGS={"swapface": 0}, SIZE_CONFIGS={"832*480": 0})}
        for script, n, sizes in [("swap_sets", 81, [81]), ("swap_sets", 155, [81, 81, 9]),
                                 ("swap_crops", 83, [81, 13])]:
            self.make_video(n)
            calls.clear()
            self.check.write_text(json.dumps({"test": {"ok": True, "frames": n}}))
            args = [script, "test", "--out-name", str(n)]
            with patch.dict(os.environ, env), patch.dict(sys.modules, modules), \
                    patch.object(sys, "argv", args), patch.object(sys, "path", [str(ROOT / "pipeline"), *sys.path]):
                with self.assertRaises(SystemExit) as exit_code:
                    runpy.run_path(str(ROOT / f"pipeline/{script}.py"))
                self.assertEqual(exit_code.exception.code, 0)
            self.assertEqual(list(map(len, calls)), sizes)
            for i, values in enumerate(calls):
                np.testing.assert_allclose(values, np.minimum(np.arange(len(values)) + 73*i, n-1), atol=6)
            cap = cv2.VideoCapture(str(self.root / f"anon2v3/{n}/test.mp4"))
            self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), 24)
            for i in range(n):
                ok, frame = cap.read()
                self.assertTrue(ok)
                self.assertEqual(frame.shape, (64, 96, 3))
                self.assertAlmostEqual(frame[32, 48].mean(), 50 * (1 + (i >= 81) + (i >= 154)), delta=5)
            self.assertFalse(cap.read()[0])
            cap.release()

        self.make_video(155)
        self.check.write_text(json.dumps({"test": {"ok": True, "frames": 155}}))
        calls.clear()
        fail_middle = True
        work = self.root / "anon2v3/work/retry/test/windows"
        for script, status in [("swap_sets", 1), ("swap_crops", 0)]:
            args = [script, "test", "--out-name", "retry"]
            with patch.dict(os.environ, env), patch.dict(sys.modules, modules), \
                    patch.object(sys, "argv", args), patch.object(sys, "path", [str(ROOT / "pipeline"), *sys.path]), \
                    patch("traceback.print_exc"):
                with self.assertRaises(SystemExit) as exit_code:
                    runpy.run_path(str(ROOT / f"pipeline/{script}.py"))
                self.assertEqual(exit_code.exception.code, status)
            if status:
                self.assertFalse((self.root / "anon2v3/retry/test.mp4").exists())
                self.assertTrue((work / "00000000/result_hr.mp4").exists())
                (work / "00000073/retry_crop.txt").write_text("0.25,0,0.75,1")
        self.assertEqual(list(map(len, calls)), [81, 9, 81])
        self.assertEqual((work / "00000073/crop.txt").read_text(), "0.25,0,0.75,1")
        for start in (0, 73, 146):
            self.assertTrue((work / f"{start:08d}/result_hr.mp4").exists())
        self.assertTrue((work / "00000073/initial/input.mp4").exists())
        self.assertTrue((work / "00000073/retry/input.mp4").exists())
        cap = cv2.VideoCapture(str(self.root / "anon2v3/retry/test.mp4"))
        for i in range(155):
            ok, frame = cap.read()
            self.assertTrue(ok)
            self.assertAlmostEqual(frame[32, 48].mean(), 50 if i < 81 else 150 if i < 154 else 100, delta=5)
        self.assertFalse(cap.grab())
        cap.release()

        # A truncated second decode must not publish a partial clip as a success.
        fail_middle = False
        self.make_video(83)
        self.check.write_text(json.dumps({"test": {"ok": True, "frames": 84}}))
        calls.clear()
        args = ["swap_sets", "test", "--out-name", "incomplete"]
        with patch.dict(os.environ, env), patch.dict(sys.modules, modules), \
                patch.object(sys, "argv", args), patch.object(sys, "path", [str(ROOT / "pipeline"), *sys.path]), \
                patch("traceback.print_exc") as error:
            with self.assertRaises(SystemExit) as exit_code:
                runpy.run_path(str(ROOT / "pipeline/swap_sets.py"))
            self.assertEqual(exit_code.exception.code, 1)
            error.assert_called_once()
        self.assertEqual(list(map(len, calls)), [81, 13])
        self.assertFalse((self.root / "anon2v3/incomplete/test.mp4").exists())
