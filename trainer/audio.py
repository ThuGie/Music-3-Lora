"""Load, resample, and chunk training audio.

torchaudio 2.9+ routes load/save through TorchCodec, which is not installed
on Windows CUDA wheels. Decode with soundfile (wav/flac/ogg) or ffmpeg (mp3).
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio

from trainer.keys import DAV_SAMPLE_RATE


AUDIO_SUFFIXES = {'.mp3', '.wav', '.flac', '.ogg', '.m4a', '.aac'}


def list_audio_files(folder: str | Path, extensions: list[str] | None = None) -> list[Path]:
    folder = Path(folder)
    suffixes = {ext.lower() if ext.startswith('.') else f'.{ext.lower()}' for ext in (extensions or AUDIO_SUFFIXES)}
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in suffixes]
    return sorted(files)


def find_ffmpeg() -> str | None:
    found = shutil.which('ffmpeg')
    if found:
        return found
    extras = [
        Path(r'C:\ffmpeg\bin\ffmpeg.exe'),
        Path.home() / 'ffmpeg' / 'bin' / 'ffmpeg.exe',
    ]
    for path in extras:
        if path.exists():
            return str(path)
    return None


def find_ffprobe() -> str | None:
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        probe = Path(ffmpeg).with_name('ffprobe.exe' if ffmpeg.lower().endswith('.exe') else 'ffprobe')
        if probe.exists():
            return str(probe)
    return shutil.which('ffprobe')


def load_audio(path: str | Path, sample_rate: int = DAV_SAMPLE_RATE) -> torch.Tensor:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    waveform, sr = _decode_audio(path)
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.shape[0] == 1:
        waveform = waveform.repeat(2, 1)
    elif waveform.shape[0] > 2:
        waveform = waveform[:2]
    if sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform.float(), sr, sample_rate)
    return waveform.float().contiguous()


def normalize_audio(
    waveform: torch.Tensor,
    mode: str = 'none',
    peak_db: float = -1.0,
    lufs: float = -14.0,
) -> torch.Tensor:
    """Peak or LUFS-style normalize (Side-Step preprocess). mode=none returns input."""
    mode = (mode or 'none').lower()
    if mode in {'', 'none', 'off'}:
        return waveform
    audio = waveform.float()
    if mode == 'peak':
        peak = audio.abs().amax().clamp_min(1e-8)
        target = 10 ** (float(peak_db) / 20.0)
        return (audio * (target / peak)).contiguous()
    if mode == 'lufs':
        # Lightweight loudness proxy (RMS) toward target LUFS — no pyloudnorm dependency.
        rms = torch.sqrt(torch.mean(audio.square()).clamp_min(1e-12))
        current_db = 20.0 * torch.log10(rms)
        gain = 10 ** ((float(lufs) - float(current_db)) / 20.0)
        out = audio * gain
        peak = out.abs().amax()
        if peak > 0.99:
            out = out * (0.99 / peak)
        return out.contiguous()
    return waveform


def _decode_audio(path: Path) -> tuple[torch.Tensor, int]:
    # Never use torchaudio.load — recent wheels require TorchCodec, which is
    # often missing on Windows. Prefer ffmpeg for mp3/m4a/aac; soundfile for wav/flac/ogg.
    suffix = path.suffix.lower()
    if suffix in {'.mp3', '.m4a', '.aac'}:
        loaders = (_load_ffmpeg, _load_soundfile)
    else:
        loaders = (_load_soundfile, _load_ffmpeg)
    errors = []
    for loader in loaders:
        try:
            waveform, sr = loader(path)
            if waveform.numel() == 0 or not sr:
                raise RuntimeError('empty decode')
            return waveform, int(sr)
        except Exception as err:
            errors.append(f'{loader.__name__}: {err}')
    raise RuntimeError(
        f'Could not load {path.name}. Install ffmpeg (on PATH) or: pip install soundfile. '
        + ' | '.join(errors)
    )


def _load_soundfile(path: Path) -> tuple[torch.Tensor, int]:
    import soundfile as sf

    data, sr = sf.read(str(path), always_2d=True, dtype='float32')
    return torch.from_numpy(np.ascontiguousarray(data.T)), sr


def _load_ffmpeg(path: Path) -> tuple[torch.Tensor, int]:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError('ffmpeg not on PATH')
    proc = subprocess.run(
        [
            ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error',
            '-i', str(path),
            '-f', 'f32le', '-acodec', 'pcm_f32le', '-ac', '2',
            'pipe:1',
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode('utf-8', 'replace').strip() or f'exit {proc.returncode}'
        raise RuntimeError(err)
    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    if audio.size == 0:
        raise RuntimeError('ffmpeg produced no samples')
    stereo = audio.reshape(-1, 2).T.copy()
    return torch.from_numpy(stereo), _ffmpeg_sample_rate(path)


def _ffmpeg_sample_rate(path: Path) -> int:
    probe = find_ffprobe()
    if probe:
        proc = subprocess.run(
            [
                probe, '-v', 'error', '-select_streams', 'a:0',
                '-show_entries', 'stream=sample_rate', '-of', 'csv=p=0',
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip().isdigit():
            return int(proc.stdout.strip())
    ffmpeg = find_ffmpeg()
    proc = subprocess.run(
        [ffmpeg, '-hide_banner', '-i', str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    blob = (proc.stderr or '') + (proc.stdout or '')
    for token in blob.replace(',', ' ').split():
        if token.endswith('Hz') and token[:-2].isdigit():
            return int(token[:-2])
    return DAV_SAMPLE_RATE


def audio_duration(path: str | Path) -> float | None:
    path = Path(path)
    try:
        import soundfile as sf
        return round(float(sf.info(str(path)).duration), 2)
    except Exception:
        pass
    try:
        from mutagen import File as MutagenFile
        meta = MutagenFile(str(path))
        length = getattr(getattr(meta, 'info', None), 'length', None)
        if length:
            return round(float(length), 2)
    except Exception:
        pass
    probe = find_ffprobe()
    if probe:
        proc = subprocess.run(
            [
                probe, '-v', 'error', '-show_entries', 'format=duration',
                '-of', 'csv=p=0', str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            return round(float(proc.stdout.strip()), 2)
        except ValueError:
            pass
    return None


def waveform_peaks(path: str | Path, bins: int = 240) -> list[float]:
    waveform = load_audio(path)
    mono = waveform.mean(dim=0).abs()
    bins = max(32, min(int(bins), 800))
    if mono.numel() < bins:
        values = [float(v) for v in mono.tolist()]
    else:
        step = mono.numel() / bins
        values = [
            float(mono[int(i * step):int((i + 1) * step)].mean())
            for i in range(bins)
        ]
    peak = max(values) or 1.0
    return [v / peak for v in values]


def chunk_waveform(waveform: torch.Tensor, chunk_seconds: float, overlap_seconds: float, sample_rate: int):
    chunk_samples = max(int(chunk_seconds * sample_rate), sample_rate)
    hop = max(chunk_samples - int(overlap_seconds * sample_rate), sample_rate // 4)
    total = waveform.shape[-1]
    if total <= chunk_samples:
        return [waveform]
    chunks = []
    start = 0
    while start < total:
        end = min(start + chunk_samples, total)
        piece = waveform[:, start:end]
        if piece.shape[-1] < sample_rate * 4:
            break
        if piece.shape[-1] < chunk_samples:
            piece = torch.nn.functional.pad(piece, (0, chunk_samples - piece.shape[-1]))
        chunks.append(piece)
        if end >= total:
            break
        start += hop
    return chunks


def save_wav(path: str | Path, waveform: torch.Tensor, sample_rate: int = DAV_SAMPLE_RATE) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = waveform.detach().cpu().float()
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    audio = audio.clamp(-1, 1)
    try:
        import soundfile as sf
        sf.write(str(path), audio.numpy().T, sample_rate)
        return
    except Exception:
        pass
    torchaudio.save(str(path), audio, sample_rate)


_DEMUCS_MODEL = None


def _demucs_model(log=None):
    global _DEMUCS_MODEL
    if _DEMUCS_MODEL is None:
        try:
            from demucs.pretrained import get_model
        except ImportError as err:
            raise RuntimeError('Demucs is not installed. pip install demucs, or turn off vocal_forward.') from err
        if log:
            log('Loading Demucs htdemucs (first call may download weights)…')
        model = get_model('htdemucs')
        model.eval()
        _DEMUCS_MODEL = model
        if log:
            log('Demucs htdemucs ready.')
    return _DEMUCS_MODEL


def try_demucs_vocals(
    waveform: torch.Tensor,
    sample_rate: int,
    log=None,
    on_progress=None,
    name: str = '',
) -> torch.Tensor:
    try:
        from demucs.apply import apply_model
    except ImportError as err:
        raise RuntimeError('Demucs is not installed. pip install demucs, or turn off vocal_forward.') from err
    model = _demucs_model(log=log)
    seconds = float(waveform.shape[-1] / max(sample_rate, 1))
    label = name or 'audio'
    device = 'cuda' if waveform.is_cuda else 'cpu'
    if log:
        log(f'Demucs vocal split {label} · {seconds:.0f}s audio · {device} (this is the slow part)')
    mix = waveform.unsqueeze(0)
    if sample_rate != model.samplerate:
        mix = torchaudio.functional.resample(mix.squeeze(0), sample_rate, model.samplerate).unsqueeze(0)
    stop_beat = threading.Event()
    started = time.time()

    def beat():
        last_log = 0.0
        while not stop_beat.wait(2.0):
            elapsed = time.time() - started
            detail = f'HTDemucs {device} · {label} · {elapsed:.0f}s elapsed · {seconds:.0f}s source'
            if on_progress:
                on_progress({
                    'phase': 'demucs',
                    'message': f'Demucs vocal split: {label}',
                    'detail': detail,
                    'action': 'demucs',
                })
            if log and elapsed - last_log >= 15:
                last_log = elapsed
                log(f'  Demucs still running on {label} ({elapsed:.0f}s)')

    if on_progress:
        on_progress({
            'phase': 'demucs',
            'message': f'Demucs vocal split: {label}',
            'detail': f'HTDemucs {device} · {seconds:.0f}s source — often 1–3 min/song',
            'action': 'demucs',
        })
    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        with torch.no_grad():
            sources = apply_model(model, mix, device=device)
    finally:
        stop_beat.set()
        thread.join(timeout=0.2)
    names = model.sources
    vocals = sources[0, names.index('vocals')]
    if vocals.shape[-1] != waveform.shape[-1] or sample_rate != model.samplerate:
        vocals = torchaudio.functional.resample(vocals, model.samplerate, sample_rate)
        if vocals.shape[-1] > waveform.shape[-1]:
            vocals = vocals[..., :waveform.shape[-1]]
        elif vocals.shape[-1] < waveform.shape[-1]:
            vocals = torch.nn.functional.pad(vocals, (0, waveform.shape[-1] - vocals.shape[-1]))
    if vocals.shape[0] == 1:
        vocals = vocals.repeat(2, 1)
    if log:
        log(f'Demucs done {label} in {time.time() - started:.0f}s')
    return vocals


def to_numpy_preview(waveform: torch.Tensor) -> np.ndarray:
    return waveform.detach().cpu().float().numpy()
