"""Local scoring checks with generated PCM. No microphone or network."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/voice"))
import listening
import scoring

SAMPLE = ("last weekend i went to a park with my sister because she wanted to draw the lake "
          "we had a very good day when i was looking for a bench i noticed the ducks "
          "although it was raining i could hear a bird and the water was quiet")


def reference(_):
    return [(w, i * 350) for i, w in enumerate(SAMPLE.split())]


def recording(pause=2, variation=30):
    t = np.arange(20 * 16000) / 16000
    voice = np.sin(2*np.pi*170*t + variation * np.sin(2*np.pi*t))
    envelope = .1 + .7 * np.sin(3*np.pi*t)**2
    data = np.asarray(voice*envelope*22000, dtype="<i2").tobytes()
    return bytes(32000) + data[:320000] + bytes(32000*pause) + data[320000:] + bytes(64000)


class ReviewTest(unittest.TestCase):
    def test_pauses_and_pitch(self):
        data = scoring.analyse(recording(), dict(text=SAMPLE), reference)
        self.assertEqual(data["status"], "estimated")
        self.assertEqual(len(data["criteria"]), 4)
        self.assertEqual(data["metrics"]["pauses"], [dict(start_ms=11000, end_ms=13000, duration=2)])
        self.assertGreater(data["metrics"]["pitch_st"], 2)
        scores = [d["score"] for d in data["criteria"].values()]
        self.assertTrue(all(1 <= v <= 8 and v*2 == int(v*2) for v in scores))
        self.assertEqual(data["overall"], scoring.estimate(sum(scores)/4))
        self.assertIn("very good", data["criteria"]["lexical"]["advice"])
        json.dumps(data, allow_nan=False)

    def test_same_words_different_audio(self):
        baseline = scoring.analyse(recording(0), dict(text=SAMPLE), reference)
        slower = scoring.analyse(recording(7, 0), dict(text=SAMPLE), reference)
        for key in ("fluency", "pronunciation"):
            self.assertLess(slower["criteria"][key]["score"], baseline["criteria"][key]["score"])
        for key in ("grammar", "lexical"):
            self.assertEqual(slower["criteria"][key], baseline["criteria"][key])

    def test_unreliable_inputs(self):
        for data, text in [(bytes(16000*30), SAMPLE), (recording(), "Just a few words"),
                           (recording(), ""), (b"\xff\x7f\x00\x80"*160000, SAMPLE)]:
            result = scoring.analyse(data, dict(text=text), reference)
            self.assertIsNone(result["overall"])
            self.assertTrue(result["flags"])
        result = scoring.analyse(recording(), dict(text=SAMPLE), lambda _: [("unknown", 1)] * 25)
        self.assertEqual(result["status"], "insufficient")

    def test_missing_listener(self):
        def broken(_):
            raise RuntimeError("No model")
        for engine in [None, broken]:
            report = scoring.analyse(recording(), dict(text=SAMPLE), engine)
            self.assertEqual(report["status"], "partial")
            self.assertIsNone(report["overall"])
            self.assertIsNone(report["criteria"]["pronunciation"]["score"])

    def test_grammar(self):
        _, fixes = scoring.grammar("we was tired he go to school i did went i enjoy to read", 30)
        self.assertEqual({f["after"] for f in fixes}, {"we were", "he goes", "did go", "enjoy reading"})
        self.assertFalse(scoring.grammar("if i were there i would ask does he like reading", 10)[1])

    def test_alignment(self):
        tokens = ("i go to the park every weekend " * 4).split()
        heard = ("i go to thepark every weekend " * 3 + "i go to the park every weekand").split()
        agreement, checks = listening.compare(tokens, [(t, 200*i) for i, t in enumerate(heard)])
        self.assertGreaterEqual(agreement, 95)
        self.assertEqual(checks, [dict(start_ms=4800, text="weekend", heard="weekand")])

    def test_primary_asr_preserved(self):
        import part2
        with patch("part2.transcribe", return_value=dict(text=SAMPLE)), \
             patch("scoring.analyse", side_effect=ValueError):
            result = part2.assessor(None, None, Path("absent"))(b"xx")
        self.assertEqual(result["text"], SAMPLE)
        self.assertTrue(result["review_error"])


def real(sdk, model, scoring_dir):
    import part2
    with wave.open(str(Path(model) / "test_wavs/0.wav")) as wav:
        pcm = wav.readframes(wav.getnframes())
    clip = (pcm + bytes(2*32000)) * 3
    result = part2.assessor(sdk, model, Path(scoring_dir))(clip)
    assert result["text"] and result["review"]["status"] == "estimated", result
    report = result["review"]
    assert len(report["metrics"]["pauses"]) >= 2 and report["metrics"]["agreement"] >= 35
    assert all(0 <= x["start_ms"] < len(clip) // 32 for x in report["checks"])
    print("Speech models, pause detection, four criteria and final score OK")


if __name__ == "__main__":
    if len(sys.argv) == 4:
        real(*sys.argv[1:])
    else:
        unittest.main()
