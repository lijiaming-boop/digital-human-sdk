"""Single-frame MuseTalk 1.5 inference using the SDK's crop and PCM timeline."""
import json
import math

import numpy as np
import torch
from diffusers import AutoencoderKL, UNet2DConditionModel
from transformers import WhisperFeatureExtractor, WhisperModel


class MuseTalk:
    def __init__(self, root, device, cuda_mode=None):
        self.device = torch.device(device)
        gpu = self.device.type == "cuda"
        self.mode = cuda_mode or ("channels-last" if gpu else "eager")
        if self.mode not in ("eager", "channels-last", "graph") or (not gpu and self.mode != "eager"):
            raise ValueError("channels-last and graph require --device cuda")
        if gpu and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check the driver and PyTorch build, or use --device cpu.")
        self.graph = None
        self.channels_last = self.mode != "eager"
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
        if self.channels_last:
            self.unet.to(memory_format=torch.channels_last)
            self.vae.to(memory_format=torch.channels_last)
            # The loopback worker is serial. Every call waits for its output
            # before reusing the pinned host buffer on the next call.
            self.host_pcm = torch.empty(16000, dtype=torch.int16, pin_memory=True)
            self.gpu_pcm = torch.empty_like(self.host_pcm, device=self.device)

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

    def log_mel(self, pcm):
        samples = np.frombuffer(pcm, dtype="<i2")
        if self.channels_last:
            np.copyto(self.host_pcm.numpy(), samples)
            self.gpu_pcm.copy_(self.host_pcm, non_blocking=True)
            signal = self.gpu_pcm.float() / 32768.0
        else:
            signal = torch.from_numpy(samples.astype(np.float32)).to(self.device) / 32768.0
        spectrum = torch.stft(signal, 400, 160, window=self.hann, return_complex=True)
        power = spectrum[:, :-1].abs().square()
        logmel = (self.filters @ power).clamp_min(1e-10).log10()
        mel = (torch.maximum(logmel, logmel.max() - 8.0) + 4.0) / 4.0
        return mel[None].to(self.dtype)

    def whisper_states(self, mel):
        # Transformers 4.39.2 checks FP16 overflow with a Python bool per
        # encoder layer. That forces a GPU sync and is illegal during graph
        # capture. Run the same eval-only layers with a tensor-only guard.
        encoder = self.encoder
        x = torch.nn.functional.gelu(encoder.conv1(mel))
        x = torch.nn.functional.gelu(encoder.conv2(x))
        x = x.transpose(1, 2) + encoder.embed_positions.weight
        states = []
        for layer in encoder.layers:
            states.append(x)
            attention = layer.self_attn(layer.self_attn_layer_norm(x),
                                        attention_mask=None, layer_head_mask=None)[0]
            x = x + attention
            y = layer.activation_fn(layer.fc1(layer.final_layer_norm(x)))
            x = x + layer.fc2(y)
            if x.dtype == torch.float16:
                limit = torch.finfo(x.dtype).max - 1000
                x = torch.where(torch.isfinite(x).all(), x, x.clamp(-limit, limit))
        states.append(encoder.layer_norm(x))
        return states

    def audio_prompt(self, mel):
        layers = (self.whisper_states(mel) if self.channels_last else
                  self.encoder(mel, output_hidden_states=True).hidden_states)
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
            inputs = torch.stack([masked, image])
            if self.channels_last:
                inputs = inputs.contiguous(memory_format=torch.channels_last)
            pair = self.vae.encode(inputs).latent_dist.mode()
            latent = pair.reshape(1, 8, 32, 32) * self.scale
            if self.channels_last:
                latent = latent.contiguous(memory_format=torch.channels_last)
            self.cached_latent = latent
            self.cached_bgr = bgr
        return self.cached_latent

    def predict(self, mel, latent):
        context = self.audio_prompt(mel)
        prediction = self.unet(latent, self.timestep, encoder_hidden_states=context).sample
        decoded = self.vae.decode(prediction / self.scale).sample[0]
        rgb = ((decoded.float() + 1) * 127.5).clamp(0, 255).round().byte()
        pixels = rgb.flip(0).permute(1, 2, 0).reshape(-1)
        # Combine status and pixels into a single device-to-host transfer.
        # No scalar CPU read or device synchronization inside capture.
        valid = torch.isfinite(decoded).all().reshape(1).byte()
        return torch.cat((pixels, valid))

    def capture(self, mel, latent):
        # Fixed 1 x 80 x 100 Mel and 1 x 8 x 32 x 32 face. Keep references
        # alive across replays. STFT and per-avatar VAE encoding stay dynamic.
        self.static_mel = mel.clone()
        self.static_latent = latent.clone()
        stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.predict(self.static_mel, self.static_latent)
        current.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.static_output = self.predict(self.static_mel, self.static_latent)
        self.graph = graph

    @torch.inference_mode()
    def __call__(self, bgr, pcm):
        if len(bgr) != 256 * 256 * 3 or len(pcm) != 32000:
            raise ValueError("Invalid MuseTalk frame")
        mel = self.log_mel(pcm)
        latent = self.face_latent(bgr)
        if self.mode == "graph":
            if self.graph is None:
                self.capture(mel, latent)
            self.static_mel.copy_(mel)
            self.static_latent.copy_(latent)
            self.graph.replay()
            packed = self.static_output
        else:
            packed = self.predict(mel, latent)
        host = packed.cpu().numpy()
        if not host[-1]:
            raise ValueError("Non-finite VAE output")
        return host[:-1].tobytes()
