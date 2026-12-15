"""Run without models, or pass the SDK bridge and English model for real ASR."""
import http.client
import json
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/voice"))
import part2
import prepare


class PracticeTest(unittest.TestCase):
    def test_cards(self):
        cards = json.loads((part2.PAGE / "cards.json").read_text(encoding="utf-8"))
        lines = dict(part2.prompts(cards))
        self.assertEqual(len(lines), 1 + 2 * len(cards))
        for card in cards:
            self.assertIn(card["prompt"], lines[card["id"] + "-intro"])
            self.assertIn(card["followup"], lines[card["id"] + "-end"])
            self.assertTrue(card["points"] and card["explain"])
        self.assertNotEqual(prepare.ASR_MODELS["zh"][0], prepare.ASR_MODELS["en"][0])

    def test_answer(self):
        # A repeated word after a pause is still part of the candidate's speech.
        raw = b"0\t1000\tfirst\n1000\t3000\tfirst\n3000\t120000\tlast\n"
        pcm = bytes(part2.MAX_BYTES)
        with patch("part2.subprocess.run", return_value=subprocess.CompletedProcess([], 0, raw)) as run:
            result = part2.transcribe("sdk", "model", pcm)
            self.assertEqual(result["text"], "first first last")
            self.assertEqual(len(result["segments"]), 3)
            for bad in (b"", b"x", pcm + b"xx"):
                with self.assertRaises(ValueError):
                    part2.transcribe("sdk", "model", bad)
            self.assertEqual(run.call_count, 1)
            with self.assertRaises(ValueError):
                part2.transcribe("sdk", "model", b"xx")

    def test_loopback(self):
        seen = []

        def recognize(pcm):
            seen.append(pcm)
            return {"text": "one answer"}

        assets = {"/clips/start": (part2.PAGE / "cards.json", "audio/wav")}
        with part2.practice_server(0, [], assets, recognize) as srv:
            thread = threading.Thread(target=srv.serve_forever, args=(.02,))
            thread.start()
            try:
                def call(path, body=None, **headers):
                    conn = http.client.HTTPConnection(part2.HOST, srv.server_port, timeout=5)
                    if body is not None:
                        headers.setdefault("Content-Type", "application/octet-stream")
                    conn.request("GET" if body is None else "POST", path, body, headers)
                    response = conn.getresponse()
                    data = response.read()
                    conn.close()
                    return response.status, data

                config = json.loads(call("/session")[1])
                self.assertEqual((config["prep"], config["talk"], config["rate"]), (60, 120, 16000))
                self.assertEqual(call("/../prepare.py")[0], 404)
                self.assertEqual(call("/", Host="unrelated.invalid")[0], 403)
                self.assertEqual(call("/answer", b"xx", Origin="https://unrelated.invalid")[0], 403)
                self.assertEqual(call("/answer", b"xx", **{"Content-Type": "text/plain"})[0], 415)
                self.assertEqual(call("/answer", b"x")[0], 400)
                self.assertEqual(call("/answer", b"", **{"Content-Length": "3840002"})[0], 400)
                self.assertEqual(json.loads(call("/answer", b"ok")[1])["text"], "one answer")
                self.assertEqual(seen, [b"ok"])
            finally:
                srv.shutdown()
                thread.join()


def real_asr(sdk, model):
    with wave.open(str(Path(model) / "test_wavs/0.wav"), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
        sample = wav.readframes(wav.getnframes())
    # No padding after the second copy. Stop must flush its final words.
    result = part2.transcribe(sdk, model, sample + bytes(3 * 32000) + sample)
    assert result["text"].lower().count("nightfall") == 2, result
    assert len(result["segments"]) >= 2
    assert result["segments"][-1]["end_ms"] <= (len(sample) * 2 + 3 * 32000) // 32
    assert part2.transcribe(sdk, model, bytes(3 * 32000))["text"] == ""
    print("English ASR pause, tail and silence passed")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        real_asr(*sys.argv[1:])
    else:
        unittest.main()
