"""JobConfig schema — AI Toolkit parity, adapted for Music 3 audio LoRA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from trainer.keys import DAV_SAMPLE_RATE, DEFAULT_LORA_TARGETS
from trainer.models import ALL_MODEL_FILES, resolve_model_path
from trainer.paths import public_path, resolve_app_path, safe_job_name


DEFAULT_CAPTION = (
    'Global Metadata: studio vocal recording, dry close-mic, original mix.\n\n'
    'Vocal Details: [trigger], distinctive singer identity, keep the original '
    'vocal timbre, phrasing, accent, and emotion.\n\n'
    'Arrangement: follow the reference recording.'
)

DEFAULT_LYRICS = '[Verse]\n(vocals)\n\n[Chorus]\n(vocals)'


class JobMeta(BaseModel):
    name: str = 'voice_lora'
    device: Literal['cuda', 'cpu'] = 'cuda'
    output_path: str = ''

    @field_validator('name')
    @classmethod
    def _safe_job_name(cls, value: str) -> str:
        return safe_job_name(value)


class TriggerConfig(BaseModel):
    word: str = 'myvoice'
    caption_template: str = DEFAULT_CAPTION


class DatasetConfig(BaseModel):
    folder: str = ''
    sample_rate: int = DAV_SAMPLE_RATE
    # Overlapping tiles (not a 45s window). DAV + text encode the full tile so
    # train_crop cannot silently train only the first 16s of a longer chunk.
    chunk_seconds: float = 16.0
    chunk_overlap_seconds: float = 2.0
    caption_dropout_rate: float = 0.05
    shuffle: bool = True
    vocal_forward: bool = False
    lyrics_fallback: str = DEFAULT_LYRICS
    extensions: list[str] = Field(default_factory=lambda: ['.mp3', '.wav', '.flac', '.ogg', '.m4a'])
    # Side-Step-style loudness normalize before DAV encode (preprocess only).
    normalize: Literal['none', 'peak', 'lufs'] = 'none'
    normalize_peak_db: float = -1.0
    normalize_lufs: float = -14.0


class NetworkConfig(BaseModel):
    type: Literal['lora'] = 'lora'
    linear_rank: int = 32
    linear_alpha: float | None = None
    dropout: float = 0.0
    target_modules: list[str] = Field(default_factory=lambda: list(DEFAULT_LORA_TARGETS))
    only_if_contains: list[str] = Field(default_factory=list)
    ignore_if_contains: list[str] = Field(default_factory=list)

    @model_validator(mode='after')
    def default_alpha(self):
        if self.linear_alpha is None:
            self.linear_alpha = float(self.linear_rank)
        return self


class TrainConfig(BaseModel):
    steps: int = 3000
    epochs: float | None = None
    batch_size: int = 1
    gradient_accumulation: int = 4
    learning_rate: float = 1e-4
    lr_scheduler: Literal['constant', 'cosine', 'linear'] = 'constant'
    warmup_steps: int = 0
    optimizer: Literal['adamw8bit', 'adamw', 'adafactor'] = 'adamw8bit'
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    dtype: Literal['bf16', 'fp16', 'fp32'] = 'bf16'
    gradient_checkpointing: bool = True
    cache_text_embeddings: bool = True
    unload_text_encoder: bool = True
    noise_scheduler: Literal['flowmatch'] = 'flowmatch'
    timestep_sampling: Literal['sigmoid', 'uniform', 'shift'] = 'sigmoid'
    sigmoid_scale: float = 1.0
    shift: float = 1.0
    seed: int = 42
    resume_from: str = ''
    auto_resume: bool = True
    skip_preprocess_if_cached: bool = True
    force_preprocess: bool = False
    force_dav: bool = False
    # 0 = train on the full cached tile. Default 16 matches the default 16s chunks
    # so the whole song is covered by overlapping tiles, not a prefix of a 45s window.
    train_crop_seconds: float = 16.0
    # Prefer under-sampled regions of each chunk when cropping (Side-Step-like coverage).
    crop_coverage: bool = True
    allow_tf32: bool = True
    # EMA of LoRA weights (0 = off). Typical 0.999 / 0.9999.
    ema_decay: float = 0.0
    # Stop after N steps without MA improvement (0 = off). Checked after best_after_steps.
    early_stop_patience: int = 0
    # Hold out this fraction of cached chunks from training (0 = off). Used for validation best.
    holdout_fraction: float = 0.0
    # How often to measure holdout loss (optimizer steps). 0 = every logging step.
    holdout_every_n_steps: int = 10


class SaveConfig(BaseModel):
    every_n_steps: int = 250
    max_checkpoints: int = 4
    dtype: Literal['bf16', 'fp16', 'fp32'] = 'bf16'
    copy_to_comfy: bool = True
    keep_best: bool = True
    best_after_steps: int = 50
    best_ma_window: int = 5
    best_min_delta: float = 0.001
    copy_best_to_comfy: bool = True
    # When EMA is on, also export EMA weights as the best/latest optional files.
    save_ema: bool = True
    # Which signal drives keep_best. holdout needs train.holdout_fraction > 0.
    best_metric: Literal['train_ma', 'holdout'] = 'train_ma'


class SamplePrompt(BaseModel):
    caption: str = (
        'Global Metadata: pop ballad, 80 BPM, intimate.\n\n'
        'Vocal Details: [trigger], lead singer, close-mic, emotional.\n\n'
        'Arrangement: piano and soft drums.'
    )
    lyrics: str = '[Verse]\nI can hear my voice in this song\n\n[Chorus]\nThis is how I sound'


class SampleConfig(BaseModel):
    every_n_steps: int = 250
    # Opt-in baseline at step 1 (otherwise first sample is at every_n_steps).
    sample_first: bool = False
    disable: bool = False
    duration_seconds: float = 16.0
    cfg: float = 1.7
    sampler_steps: int = 30
    seed: int = 1234
    prompts: list[SamplePrompt] = Field(default_factory=lambda: [SamplePrompt()])

    @model_validator(mode='before')
    @classmethod
    def _migrate_first_flags(cls, data: Any) -> Any:
        """Old jobs had skip_first + force_first; collapse to sample_first."""
        if not isinstance(data, dict):
            return data
        if 'sample_first' not in data and ('skip_first' in data or 'force_first' in data):
            skip = bool(data.get('skip_first'))
            force = bool(data.get('force_first'))
            data['sample_first'] = force and not skip
        data.pop('skip_first', None)
        data.pop('force_first', None)
        return data


class ModelConfig(BaseModel):
    dit_path: str = ''
    text_encoder_path: str = ''
    vae_path: str = ''
    dav_encoder_path: str = ''
    low_vram: bool = False

    @field_validator('dit_path')
    @classmethod
    def reject_int8(cls, value: str) -> str:
        lowered = value.replace('\\', '/').lower()
        if value and ('int8' in lowered or 'convrot' in lowered and 'dit' in lowered):
            if 'int8' in lowered:
                raise ValueError('INT8 convrot DiT is not a supported train target. Use minimax_music3_dit_fp16.safetensors')
        return value


class PreprocessConfig(BaseModel):
    """DAV encode speed / memory knobs (only matter when cache must be rebuilt)."""
    dav_window_seconds: float = 0.0  # 0 = auto from free VRAM
    dav_invert_steps: int = 24
    allow_cpu_overflow: bool = True  # on CUDA OOM, finish window on system RAM (slow)
    target_vram_fraction: float = 0.75  # stay under this fraction of total VRAM (auto DAV windows)
    # Text Hybrid-LM: auto tries GPU → kv (weights GPU) → layers. allow_cpu_overflow does NOT affect this.
    text_offload: Literal['auto', 'gpu', 'kv', 'layers'] = 'auto'


class LoggingConfig(BaseModel):
    every_n_steps: int = 10
    tensorboard: bool = False


class JobConfig(BaseModel):
    job: JobMeta = Field(default_factory=JobMeta)
    trigger: TriggerConfig = Field(default_factory=TriggerConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    network: NetworkConfig = Field(default_factory=NetworkConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    save: SaveConfig = Field(default_factory=SaveConfig)
    sample: SampleConfig = Field(default_factory=SampleConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    def apply_settings_defaults(self, settings: dict[str, Any]) -> 'JobConfig':
        for spec in ALL_MODEL_FILES.values():
            field = spec['settings_key']
            current = getattr(self.model, field)
            if current and (not spec['required'] or Path(current).is_file()):
                continue
            resolved = resolve_model_path(spec, settings)
            if resolved is not None and (spec['required'] or settings.get(field) or resolved.is_file()):
                setattr(self.model, field, str(resolved))
            else:
                setattr(self.model, field, '')
        if not self.job.output_path:
            out = resolve_app_path(settings.get('output_dir'), default='./output') / 'jobs' / self.job.name
            self.job.output_path = public_path(out)
        else:
            self.job.output_path = public_path(self.job.output_path)
        if not self.dataset.folder:
            folder = resolve_app_path(settings.get('datasets_dir'), default='./datasets') / self.job.name
            self.dataset.folder = public_path(folder)
        else:
            self.dataset.folder = public_path(self.dataset.folder)
        return self


def load_job_config(path: str | Path) -> JobConfig:
    path = Path(path)
    text = path.read_text(encoding='utf-8')
    if path.suffix.lower() in {'.yaml', '.yml'}:
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text)
    return JobConfig.model_validate(data)


def save_job_config(config: JobConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {'.yaml', '.yml'}:
        path.write_text(yaml.safe_dump(config.model_dump(), sort_keys=False), encoding='utf-8')
        return
    path.write_text(json.dumps(config.model_dump(), indent=2), encoding='utf-8')
