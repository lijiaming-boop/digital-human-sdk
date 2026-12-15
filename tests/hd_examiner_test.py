"""Check the Colab exchange format locally, without claiming GPU inference."""
from argparse import Namespace
import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/voice"))
import part2
import latentsync_a100 as hd


class ColabWorker(unittest.TestCase):
    def test_notebook_uses_current_worker(self):
        worker = Path(hd.__file__)
        notebook = json.loads(worker.with_name("IELTS_LatentSync_A100.ipynb").read_text(encoding="utf-8"))
        cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        for source in cells:
            compile(source, "<notebook>", "exec")
        self.assertIn(worker.read_text(encoding="utf-8").split("if __name__")[0].rstrip(), cells)
        self.assertTrue(any("sample_only = True" in source for source in cells))

    def test_child_process_diagnostics_and_isolation(self):
        output = io.StringIO()
        code = ("import os, sys\n"
                "assert 'PYTHONPATH' not in os.environ and 'PYTHONHOME' not in os.environ\n"
                "assert sys.flags.no_user_site\n"
                "sys.exit('inference dependency missing')")
        with patch.dict("os.environ", PYTHONPATH="kernel", PYTHONHOME="kernel"), \
             contextlib.redirect_stdout(output), self.assertRaises(subprocess.CalledProcessError):
            hd.run([sys.executable, "-c", code])
        self.assertIn("Stage error: inference dependency missing", output.getvalue())


class Exchange(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.opt = Namespace(avatar=part2.PROJECT / "assets/face.jpg",
                             cache=self.root / "cache", export_hd=self.root / "examiner.zip",
                             hd_pack=self.root / "clips.zip", audio_only=False)
        wav = self.root / "prompt.wav"
        with wave.open(str(wav), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", ""))
            out.writeframes(bytes(86400))
        self.files = {"/clips/start": (wav, "audio/wav")}

    def pack(self):
        with patch("part2.prepare_clips", return_value=self.files):
            part2.export_examiner(self.opt, [])
        with zipfile.ZipFile(self.opt.export_hd) as archive:
            self.assertEqual(set(archive.namelist()), {"job.json", "portrait.jpg", "start.wav"})
        return hd.unpack(self.opt.export_hd, self.root, True)

    def test_reject_changed_inputs(self):
        portrait, clips = self.pack()
        clips["start"]["text"] = "unrelated"
        with zipfile.ZipFile(self.opt.hd_pack, "w") as z:
            z.writestr("result.json", json.dumps(dict(model=hd.MODEL, code=hd.CODE, gpu="A100",
                                                       portrait=portrait, clips=clips)))
        with patch("part2.prepare_clips", return_value=self.files):
            with self.assertRaisesRegex(ValueError, "does not match"):
                part2.load_hd(self.opt, [])

    def test_no_other_device(self):
        with patch("subprocess.check_output", return_value="NVIDIA T4"), patch.object(hd, "setup") as prepare:
            with self.assertRaisesRegex(RuntimeError, "Select A100"):
                hd.render(self.opt.export_hd, self.opt.hd_pack, self.root, True)
            prepare.assert_not_called()

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_roundtrip_with_synthetic_video(self):
        self.pack()

        def fixture(py, repo, image, audio, dest, samples):
            subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                            "color=c=green:s=1280x720:r=25", "-i", audio, "-t", "2.7",
                            "-c:v", "libx264", "-c:a", "aac", dest], check=True)

        query = subprocess.check_output

        def device(args, **kwargs):
            return "Test A100" if args[0] == "nvidia-smi" else query(args, **kwargs)
        with patch("subprocess.check_output", device), patch.object(hd, "setup", return_value=(None, None)), \
             patch.object(hd, "infer", fixture), patch("part2.prepare_clips", return_value=self.files):
            hd.render(self.opt.export_hd, self.opt.hd_pack, self.root, True)
            assets = part2.load_hd(self.opt, [])
            clip, kind = assets["/clips/start"]
            self.assertEqual(kind, "video/mp4")
            self.assertEqual(hd.probe(clip, 43200), [1280, 720])
            with self.assertRaises(ValueError):
                hd.probe(clip, 32000)


if __name__ == "__main__":
    unittest.main()
