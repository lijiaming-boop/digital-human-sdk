"""Optional CPU test of the inference code using small, untrained networks.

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
