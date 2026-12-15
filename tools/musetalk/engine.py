"""Single-frame MuseTalk 1.5 inference using the SDK's crop and PCM timeline."""
import json
import math

import numpy as np
import torch
from diffusers import AutoencoderKL, UNet2DConditionModel
from transformers import WhisperFeatureExtractor, WhisperModel


class MuseTalk:
    def __init__(self, root, device):
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.cached_bgr = self.cached_latent = None
        unet_dir = root / "musetalkV15"
        config = json.loads((unet_dir / "musetalk.json").read_text(encoding="utf-8"))
        if (config["in_channels"], config["out_channels"], config["cross_attention_dim"]) != (8, 4, 384):
            raise ValueError("Expected the MuseTalk 1.5 U-Net configuration")
        # Avoid constructing a second copy of a multi-GB checkpoint in RAM.
        with torch.device("meta"):
            net = UNet2DConditionModel.from_config(config)
        weights = torch.load(unet_dir / "unet.pth", weights_only=True, map_location="cpu", mmap=True)
        net.load_state_dict(weights, strict=True, assign=True)
        del weights
        self.unet = net.eval().to(self.device, self.dtype)
        self.vae = AutoencoderKL.from_pretrained(
            root / "sd-vae", local_files_only=True, use_safetensors=True,
            low_cpu_mem_usage=False,
        ).eval().to(self.device, self.dtype)
        self.scale = self.vae.config.scaling_factor

        extractor = WhisperFeatureExtractor.from_pretrained(root / "whisper", local_files_only=True)
        self.filters = torch.as_tensor(extractor.mel_filters.T, device=self.device, dtype=torch.float32)
        self.hann = torch.hann_window(400, device=self.device)
        self.encoder = WhisperModel.from_pretrained(
            root / "whisper", local_files_only=True, use_safetensors=True,
        ).encoder.eval().to(self.device, self.dtype)
        # A rolling second of audio gives 100 Mel frames and 50 encoder frames.
        # Truncate only the fixed position table, keeping all learned layers.
        self.encoder.config.max_source_positions = 50
        self.encoder.max_source_positions = 50
        table = self.encoder.embed_positions.weight[:50].clone()
        self.encoder.embed_positions = torch.nn.Embedding.from_pretrained(table)
        positions = torch.arange(50).unsqueeze(1)
        phase = positions * torch.exp(torch.arange(0, 384, 2) * (-math.log(10000.) / 384))
        self.pe = torch.stack((phase.sin(), phase.cos()), dim=-1).reshape(1, 50, 384)
        self.pe = self.pe.to(self.device, self.dtype)
        self.timestep = torch.zeros(1, device=self.device, dtype=torch.long)

    def audio_prompt(self, pcm):
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        signal = torch.from_numpy(samples).to(self.device) / 32768.0
        spectrum = torch.stft(signal, 400, 160, window=self.hann, return_complex=True)
        power = spectrum[:, :-1].abs().square()
        logmel = (self.filters @ power).clamp_min(1e-10).log10()
        mel = (torch.maximum(logmel, logmel.max() - 8.0) + 4.0) / 4.0
        layers = self.encoder(mel[None].to(self.dtype), output_hidden_states=True).hidden_states
        # The video timestamp is at 840 ms (index 42). Take 2 video frames
        # before it and 3 starting there, then interleave the 5 encoder states.
        states = torch.stack([layer[:, 38:48] for layer in layers], dim=2)
        if states.shape != (1, 10, 5, 384):
            raise ValueError(f"Unexpected Whisper shape {states.shape}")
        return states.reshape(1, 50, 384) + self.pe

    def face_latent(self, bgr):
        if self.cached_bgr != bgr:
            rgb = np.frombuffer(bgr, np.uint8).reshape(256, 256, 3)[:, :, ::-1].copy()
            image = torch.from_numpy(rgb).permute(2, 0, 1).to(self.device, self.dtype)
            image = image / 127.5 - 1.0
            masked = image.clone()
            masked[:, 128:] = -1.0
            # The posterior mode avoids sampling jitter on repeated avatars.
            pair = self.vae.encode(torch.stack([masked, image])).latent_dist.mode()
            self.cached_latent = pair.reshape(1, 8, 32, 32) * self.scale
            self.cached_bgr = bgr
        return self.cached_latent

    @torch.inference_mode()
    def __call__(self, bgr, pcm):
        if len(bgr) != 256 * 256 * 3 or len(pcm) != 32000:
            raise ValueError("Invalid MuseTalk frame")
        context = self.audio_prompt(pcm)
        latent = self.face_latent(bgr)
        prediction = self.unet(latent, self.timestep, encoder_hidden_states=context).sample
        decoded = self.vae.decode(prediction / self.scale).sample[0]
        if not torch.isfinite(decoded).all():
            raise ValueError("Non-finite VAE output")
        rgb = ((decoded.float() + 1) * 127.5).clamp(0, 255).round().byte()
        return rgb.flip(0).permute(1, 2, 0).contiguous().cpu().numpy().tobytes()
