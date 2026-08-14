"""MiniMax Music 3 DAV: ComfyUI decoder plus a DAC-symmetric encoder."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

from trainer.keys import DAV_FOLDED_CHANNELS, DAV_HOP, DAV_LATENT_CHANNELS, DAV_SAMPLE_RATE


def snake(x, alpha):
    shape = x.shape
    flat = x.reshape(shape[0], shape[1], -1)
    alpha = alpha.to(dtype=flat.dtype, device=flat.device)
    flat = flat + (alpha + 1e-9).reciprocal() * torch.sin(alpha * flat).pow(2)
    return flat.reshape(shape)


class Snake1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x):
        return snake(x, self.alpha)


def _wn_conv(*args, **kwargs):
    return nn.utils.weight_norm(nn.Conv1d(*args, **kwargs))


def _wn_conv_transpose(*args, **kwargs):
    return nn.utils.weight_norm(nn.ConvTranspose1d(*args, **kwargs))


class ResidualUnit(nn.Module):
    def __init__(self, dim, dilation):
        super().__init__()
        padding = 3 * dilation
        self.block = nn.Sequential(
            Snake1d(dim),
            _wn_conv(dim, dim, kernel_size=7, dilation=dilation, padding=padding),
            Snake1d(dim),
            _wn_conv(dim, dim, kernel_size=1),
        )

    def forward(self, x):
        residual = self.block(x)
        if residual.shape[-1] != x.shape[-1]:
            padding = (x.shape[-1] - residual.shape[-1]) // 2
            x = x[..., padding:x.shape[-1] - padding]
        return x + residual


class DecoderBlock(nn.Module):
    def __init__(self, input_dim, output_dim, stride):
        super().__init__()
        self.block = nn.Sequential(
            Snake1d(input_dim),
            _wn_conv_transpose(
                input_dim,
                output_dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
            ResidualUnit(output_dim, 1),
            ResidualUnit(output_dim, 3),
            ResidualUnit(output_dim, 9),
        )

    def forward(self, x):
        return self.block(x)


class EncoderBlock(nn.Module):
    def __init__(self, input_dim, output_dim, stride):
        super().__init__()
        self.block = nn.Sequential(
            ResidualUnit(input_dim, 1),
            ResidualUnit(input_dim, 3),
            ResidualUnit(input_dim, 9),
            Snake1d(input_dim),
            _wn_conv(
                input_dim,
                output_dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        )

    def forward(self, x):
        return self.block(x)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [_wn_conv(1024, 1536, kernel_size=7, padding=3)]
        channels = 1536
        output_dim = channels
        for index, stride in enumerate((8, 8, 4, 2)):
            input_dim = channels // (2 ** index)
            output_dim = channels // (2 ** (index + 1))
            layers.append(DecoderBlock(input_dim, output_dim, stride))
        layers.extend((
            Snake1d(output_dim),
            _wn_conv(output_dim, 1, kernel_size=7, padding=3),
            nn.Tanh(),
        ))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class Encoder(nn.Module):
    """Official MiniMax Music 3 Flow-VAE conv encoder (dav.pth `encoder.block`)."""

    def __init__(self):
        super().__init__()
        layers = [_wn_conv(1, 64, kernel_size=7, padding=3)]
        channels = 64
        for stride in (2, 4, 8, 8):
            layers.append(EncoderBlock(channels, channels * 2, stride))
            channels *= 2
        layers.extend((
            Snake1d(channels),
            _wn_conv(channels, 1024, kernel_size=3, padding=1),
        ))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


def remap_dav_key(key: str) -> str:
    key = key.replace('parametrizations.weight.original', 'weight_v')
    key = key.replace('parametrizations.weight.0', 'weight_g')
    for prefix in ('vae.', 'model.', 'dav.'):
        if key.startswith(prefix):
            key = key[len(prefix):]
            break
    return key


class MiniMaxMusic3DAV(nn.Module):
    def __init__(self):
        super().__init__()
        self.dec_in_proj = nn.Conv1d(DAV_FOLDED_CHANNELS, 1024, kernel_size=1)
        self.decoder = Decoder()
        self.encoder = Encoder()
        self.mean_proj = nn.Conv1d(1024, DAV_FOLDED_CHANNELS, kernel_size=1)
        self.logs_proj = nn.Conv1d(1024, DAV_FOLDED_CHANNELS, kernel_size=1)
        self.has_encoder_weights = False

    def decode(self, latent):
        batch, _channels, _frames = latent.shape
        folded = latent.reshape(batch * 2, DAV_FOLDED_CHANNELS, latent.shape[-1])
        waveform = self.decoder(self.dec_in_proj(folded))
        return waveform.reshape(batch, 2, -1)

    def encode(self, waveform):
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(0)
        if waveform.shape[1] == 1:
            waveform = waveform.repeat(1, 2, 1)
        batch = waveform.shape[0]
        length = waveform.shape[-1]
        pad = (DAV_HOP - (length % DAV_HOP)) % DAV_HOP
        if pad:
            waveform = torch.nn.functional.pad(waveform, (0, pad))
        folded = waveform.reshape(batch * 2, 1, waveform.shape[-1])
        hidden = self.encoder(folded)
        latent = self.mean_proj(hidden)
        frames = max(1, length // DAV_HOP)
        if latent.shape[-1] > frames:
            latent = latent[..., :frames]
        elif latent.shape[-1] < frames:
            latent = torch.nn.functional.pad(latent, (0, frames - latent.shape[-1]))
        return latent.reshape(batch, DAV_LATENT_CHANNELS, latent.shape[-1])

    def invert_encode(
        self,
        waveform,
        steps=24,
        lr=0.25,
        window_seconds=0.0,
        on_progress=None,
        allow_cpu_overflow=True,
        target_vram_fraction=0.85,
        max_window_seconds=None,
        should_stop=None,
    ):
        """Optimize latents so decode(z) matches waveform when encoder weights are missing.

        Larger windows = fewer passes = faster, but more VRAM. window_seconds<=0 auto-picks
        from free VRAM. On CUDA OOM, windows shrink; if still OOM and allow_cpu_overflow,
        that window finishes on system RAM (much slower).
        """
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(0)
        if waveform.shape[1] == 1:
            waveform = waveform.repeat(1, 2, 1)
        waveform = waveform.detach()
        total = waveform.shape[-1]
        total_seconds = total / DAV_SAMPLE_RATE
        if max_window_seconds is None:
            max_window_seconds = total_seconds

        if window_seconds and window_seconds > 0:
            chosen = float(window_seconds)
        else:
            chosen = suggest_invert_window_seconds(
                device=str(waveform.device),
                target_fraction=target_vram_fraction,
                max_seconds=max_window_seconds,
            )

        chosen = max(1.0, min(float(chosen), float(max_window_seconds), total_seconds))
        # Soft guard: if the card is already near the target, force tiny windows.
        if waveform.device.type == 'cuda' and torch.cuda.is_available():
            free_mem, total_mem = torch.cuda.mem_get_info()
            used_frac = 1.0 - (free_mem / max(total_mem, 1))
            if used_frac >= float(target_vram_fraction) * 0.92:
                chosen = min(chosen, 1.5)
            elif total_mem / (1024 ** 3) <= 12.5:
                chosen = min(chosen, 3.0)
        pieces = []
        spans = _hop_spans(total, chosen)
        if not spans:
            raise RuntimeError('Audio too short to encode with DAV hop size')

        total_windows = len(spans)
        window_i = 0
        span_queue = list(spans)
        while span_queue:
            if should_stop and should_stop():
                raise InterruptedError('stopped')
            start, end = span_queue.pop(0)
            window_i += 1
            piece = waveform[..., start:end]
            if on_progress:
                on_progress({
                    'window': window_i,
                    'windows': max(total_windows, window_i + len(span_queue)),
                    'seconds': (end - start) / DAV_SAMPLE_RATE,
                    'window_seconds': chosen,
                })
            try:
                latent = self._invert_window(piece, steps=steps, lr=lr, should_stop=should_stop)
            except torch.cuda.OutOfMemoryError:
                if waveform.device.type != 'cuda':
                    raise
                torch.cuda.empty_cache()
                span_len = end - start
                # Prefer shrinking the GPU window over jumping to CPU.
                if span_len > DAV_HOP * 4:
                    mid = start + ((span_len // 2) // DAV_HOP) * DAV_HOP
                    if mid > start and mid < end:
                        span_queue = [(start, mid), (mid, end)] + span_queue
                        total_windows += 1  # one window became two
                        chosen = max(1.0, chosen * 0.5)
                        window_i -= 1  # retry; don't count the failed attempt
                        continue
                if not allow_cpu_overflow:
                    raise RuntimeError(
                        'CUDA OOM during DAV inversion. Enable preprocess.allow_cpu_overflow '
                        'or lower preprocess.dav_window_seconds.'
                    )
                cpu_piece = piece.cpu()
                self.to('cpu')
                try:
                    latent = self._invert_window(
                        cpu_piece,
                        steps=max(12, steps // 2),
                        lr=lr,
                        should_stop=should_stop,
                    ).to(waveform.device)
                finally:
                    self.to(waveform.device)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            pieces.append(latent)
            if waveform.device.type == 'cuda':
                torch.cuda.empty_cache()
        return torch.cat(pieces, dim=-1)

    def _invert_window(self, waveform, steps=24, lr=0.25, should_stop=None):
        target_frames = max(1, waveform.shape[-1] // DAV_HOP)
        target = waveform[..., :target_frames * DAV_HOP]
        with torch.enable_grad():
            z = nn.Parameter(torch.zeros(
                waveform.shape[0],
                DAV_LATENT_CHANNELS,
                target_frames,
                device=waveform.device,
                dtype=waveform.dtype,
            ))
            opt = torch.optim.Adam([z], lr=lr)
            best = None
            stall = 0
            prev = None
            for step_i in range(steps):
                if should_stop and should_stop():
                    raise InterruptedError('stopped')
                opt.zero_grad(set_to_none=True)
                recon = self.decode(z)[..., :target.shape[-1]]
                if recon.shape[-1] < target.shape[-1]:
                    target_step = target[..., :recon.shape[-1]]
                else:
                    target_step = target
                loss = torch.nn.functional.mse_loss(recon, target_step)
                loss.backward()
                opt.step()
                value = float(loss.detach())
                if best is None or value < best * 0.995:
                    best = value
                    stall = 0
                else:
                    stall += 1
                if step_i >= 8 and stall >= 4:
                    break
                if prev is not None and value < 1e-4:
                    break
                prev = value
            return z.detach()

    forward = decode


def _hop_spans(total_samples: int, window_seconds: float) -> list[tuple[int, int]]:
    window = max(DAV_HOP, int(window_seconds * DAV_SAMPLE_RATE))
    window = (window // DAV_HOP) * DAV_HOP
    spans = []
    start = 0
    while start + DAV_HOP <= total_samples:
        end = min(start + window, total_samples)
        end = (end // DAV_HOP) * DAV_HOP
        if end <= start:
            break
        spans.append((start, end))
        start = end
    return spans


def suggest_invert_window_seconds(
    device: str = 'cuda',
    target_fraction: float = 0.85,
    max_seconds: float = 45.0,
) -> float:
    """Pick a DAV inversion window that stays under target VRAM fraction.

    On 8–12 GB cards the old fit was too optimistic and spilled into shared
    system memory (slow). We now size from *free* VRAM with a hard card cap.
    """
    max_seconds = max(1.0, float(max_seconds))
    if not str(device).startswith('cuda') or not torch.cuda.is_available():
        return min(3.0, max_seconds)
    try:
        free, total = torch.cuda.mem_get_info()
        free_gb = free / (1024 ** 3)
        total_gb = total / (1024 ** 3)
        target_gb = total_gb * float(target_fraction)
        used_gb = max(0.0, total_gb - free_gb)
        # Only spend part of the remaining room under the target; leave slack
        # for Adam + decode activations + fragmentation.
        headroom_gb = max(0.4, target_gb - used_gb) * 0.55
        # ~1.6–2.0 GiB per stereo second of fp32 invert (decode + grads + Adam).
        gb_per_sec = 2.0 if total_gb <= 12.5 else 1.2
        seconds = headroom_gb / gb_per_sec
        # Small GPUs: never open huge windows even if free looks high at start.
        hard_cap = 3.0 if total_gb <= 12.5 else (6.0 if total_gb <= 16.5 else 12.0)
        seconds = max(1.0, min(max_seconds, hard_cap, seconds))
        for candidate in (12.0, 10.0, 8.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.5, 1.0):
            if seconds + 1e-6 >= candidate and candidate <= max_seconds and candidate <= hard_cap:
                return candidate
        return min(1.0, max_seconds)
    except Exception:
        return min(2.0, max_seconds)


def _encoder_keys_missing(missing: list[str]) -> list[str]:
    return [k for k in missing if k.startswith('encoder.') or k.startswith('mean_proj.')]


def load_dav(path: str, encoder_path: str | None = None, device='cpu', dtype=torch.float32):
    from safetensors.torch import load_file

    def _read(file_path: Path) -> dict:
        blob = load_file(str(file_path)) if str(file_path).endswith('.safetensors') else torch.load(
            str(file_path), map_location='cpu', weights_only=True
        )
        if not isinstance(blob, dict):
            blob = blob.get('state_dict', blob)
        return {remap_dav_key(k): v for k, v in blob.items()}

    model = MiniMaxMusic3DAV()
    mapped = _read(Path(path))
    extra_path = Path(encoder_path) if encoder_path else None
    if extra_path and extra_path.exists() and extra_path.resolve() != Path(path).resolve():
        mapped.update(_read(extra_path))
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    encoder_loaded = not _encoder_keys_missing(missing)
    model.has_encoder_weights = encoder_loaded
    model.to(device=device, dtype=dtype)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model, {'missing': missing, 'unexpected': unexpected, 'encoder_loaded': encoder_loaded}


def encode_audio(
    model: MiniMaxMusic3DAV,
    waveform: torch.Tensor,
    on_progress=None,
    window_seconds: float = 0.0,
    steps: int = 24,
    allow_cpu_overflow: bool = True,
    target_vram_fraction: float = 0.85,
    max_window_seconds: float | None = None,
    should_stop=None,
):
    if model.has_encoder_weights:
        with torch.no_grad():
            if on_progress:
                on_progress({'window': 1, 'windows': 1, 'seconds': waveform.shape[-1] / DAV_SAMPLE_RATE, 'window_seconds': 0})
            return model.encode(waveform)
    return model.invert_encode(
        waveform,
        steps=steps,
        window_seconds=window_seconds,
        on_progress=on_progress,
        allow_cpu_overflow=allow_cpu_overflow,
        target_vram_fraction=target_vram_fraction,
        max_window_seconds=max_window_seconds,
        should_stop=should_stop,
    )
