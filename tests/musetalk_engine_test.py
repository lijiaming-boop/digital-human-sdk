"""Optional CPU and CUDA tests of the inference code using small, untrained networks.

Requires tools/musetalk/requirements.txt. No network or trained weights needed.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
from diffusers import AutoencoderKL, UNet2DConditionModel
from transformers import WhisperConfig, WhisperFeatureExtractor, WhisperModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "musetalk"))
from engine import MuseTalk
from server import IMAGE_BYTES, PCM_BYTES


def save_models(root):
    whisper = WhisperModel(WhisperConfig(
        d_model=384, encoder_layers=4, decoder_layers=1, encoder_attention_heads=6,
        decoder_attention_heads=6, encoder_ffn_dim=384, decoder_ffn_dim=384,
        vocab_size=128, pad_token_id=0, bos_token_id=1, eos_token_id=2,
        decoder_start_token_id=1, begin_suppress_tokens=None,
    ))
    whisper.save_pretrained(root / "whisper")
    WhisperFeatureExtractor().save_pretrained(root / "whisper")
    vae = AutoencoderKL(
        block_out_channels=(8,) * 4, down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4, norm_num_groups=4,
    )
    vae.save_pretrained(root / "sd-vae")
    net = UNet2DConditionModel(
        in_channels=8, out_channels=4, block_out_channels=(16, 32),
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=384, norm_num_groups=4, layers_per_block=1,
        attention_head_dim=4, sample_size=32,
    )
    directory = root / "musetalkV15"
    directory.mkdir()
    (directory / "musetalk.json").write_text(json.dumps(dict(net.config)), encoding="utf-8")
    torch.save(net.state_dict(), directory / "unet.pth")


class EngineTest(unittest.TestCase):
    def test_modes_require_cuda(self):
        for mode in ("channels-last", "graph"):
            with self.assertRaisesRegex(ValueError, "require --device cuda"):
                MuseTalk(None, "cpu", mode)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cuda_replay(self):
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            save_models(root)
            image = bytes([50, 100, 220]) * (IMAGE_BYTES // 3)
            tone = (np.sin(np.arange(16000) * 0.1) * 8000).astype("<i2").tobytes()
            cases = [(image, bytes(PCM_BYTES)), (image, tone), (bytes(IMAGE_BYTES), tone)]
            eager = MuseTalk(root, "cuda", "eager")
            reference = [eager(*case) for case in cases]
            del eager
            for mode in ("channels-last", "graph"):
                with self.subTest(mode=mode):
                    engine = MuseTalk(root, "cuda", mode)
                    first = engine(*cases[0])
                    graph = engine.graph
                    self.assertEqual(graph is not None, mode == "graph")
                    out = [first, engine(*cases[1]), engine(*cases[2])]
                    self.assertNotEqual(out[0], out[1])
                    self.assertNotEqual(out[1], out[2])
                    self.assertEqual(first, engine(*cases[0]))
                    self.assertIs(engine.graph, graph)
                    for actual, expected in zip(out, reference):
                        diff = (np.frombuffer(actual, np.uint8).astype(np.int16)
                                - np.frombuffer(expected, np.uint8))
                        self.assertLess(np.mean(np.abs(diff)), 3.)
                    del engine

    @torch.inference_mode()
    def test_whisper_capture_path(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        class NoScalarRead(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func == torch.ops.aten._local_scalar_dense.default:
                    raise AssertionError("GPU graph would read a scalar on the host")
                return func(*args, **(kwargs or {}))

        torch.set_num_threads(2)
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as folder:
            save_models(Path(folder))
            engine = MuseTalk(Path(folder), "cpu")
            mel = torch.randn(1, 80, 100)
            for dtype in (torch.float32, torch.float16):
                engine.encoder.to(dtype)
                features = mel.to(dtype)
                expected = engine.encoder(features, output_hidden_states=True).hidden_states
                with NoScalarRead():
                    actual = engine.whisper_states(features)
                self.assertEqual(len(actual), 5)
                for x, y in zip(actual, expected):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
            # Exercise the entire graph region in half precision on CPU.
            engine.unet.half()
            engine.vae.half()
            engine.pe = engine.pe.half()
            latent = torch.randn(1, 8, 32, 32).half()
            reference = engine.predict(features, latent)
            engine.channels_last = True
            with NoScalarRead():
                frame = engine.predict(features, latent)
            torch.testing.assert_close(frame, reference, rtol=0, atol=0)

    def test_frame(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as folder:
            save_models(Path(folder))
            engine = MuseTalk(Path(folder), "cpu")
            image = bytes([50, 100, 220]) * (IMAGE_BYTES // 3)
            silence = bytes(PCM_BYTES)
            tone = (np.sin(np.arange(16000) * 0.1) * 8000).astype("<i2").tobytes()
            quiet = engine(image, silence)
            latent = engine.cached_latent
            self.assertEqual(len(quiet), IMAGE_BYTES)
            self.assertEqual(tuple(latent.shape), (1, 8, 32, 32))
            self.assertNotEqual(quiet, engine(image, tone))
            self.assertIs(engine.cached_latent, latent)
            self.assertEqual(quiet, engine(image, silence))
            self.assertNotEqual(quiet, engine(bytes(IMAGE_BYTES), silence))
            self.assertIsNot(engine.cached_latent, latent)
            for face, audio in [(image[:-1], tone), (image, tone[2:])]:
                with self.assertRaises(ValueError):
                    engine(face, audio)


if __name__ == "__main__":
    unittest.main()
