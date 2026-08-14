"""Dataset checks and split helpers used before the expensive training phases.

The trainer learns a voice from cached chunks, so a split must understand the
recording that produced each chunk.  A manual set of cuts can therefore share
``source_group`` in its sidecar and stay together during holdout validation.
"""

from __future__ import annotations

import math
import random
from pathlib import Path


def normalized_trigger(value: object) -> str:
    return str(value or '').strip()


def trigger_values(metas: list[dict]) -> list[str]:
    """Return distinct non-empty trigger tags in stable order."""
    values = {normalized_trigger(meta.get('custom_tag') or meta.get('trigger')) for meta in metas}
    return sorted(value for value in values if value)


def resolve_dataset_trigger(metas: list[dict], fallback: str = '') -> str:
    """Resolve one trigger for a dataset and reject conflicting sidecars."""
    values = trigger_values(metas)
    if len(values) > 1:
        joined = ', '.join(values)
        raise ValueError(
            f'Conflicting dataset triggers: {joined}. '
            'Use Datasets → Apply trigger to all clips, then start again.'
        )
    return values[0] if values else normalized_trigger(fallback)


def source_group_for(audio_path: str | Path, meta: dict | None = None) -> str:
    """Return the recording group used for leakage-safe holdout splits."""
    meta = meta or {}
    explicit = normalized_trigger(meta.get('source_group'))
    if explicit:
        return explicit
    path = Path(audio_path)
    # Use the clip name, never a machine-specific folder path.
    return path.stem or path.name or 'clip'


def _estimate_chunks(seconds: float, chunk_seconds: float, overlap_seconds: float) -> int:
    chunk = max(1.0, float(chunk_seconds))
    stride = max(1.0, chunk - max(0.0, float(overlap_seconds or 0.0)))
    if seconds <= 0:
        return 1
    return max(1, int(math.ceil(seconds / stride)))


def summarize_dataset(
    files: list[Path],
    metas: list[dict],
    *,
    durations: list[float] | None = None,
    chunk_seconds: float = 16.0,
    overlap_seconds: float = 2.0,
    crop_seconds: float = 16.0,
) -> tuple[dict, list[str]]:
    """Return compact preflight facts and actionable diversity warnings."""
    durations = durations or [0.0] * len(files)
    groups = [source_group_for(path, meta) for path, meta in zip(files, metas)]
    unique_groups = sorted(set(groups))
    total_seconds = sum(max(0.0, float(seconds or 0.0)) for seconds in durations)
    chunks = sum(
        _estimate_chunks(seconds, chunk_seconds, overlap_seconds)
        for seconds in durations
    )
    summary = {
        'files': len(files),
        'source_groups': len(unique_groups),
        'total_seconds': round(total_seconds, 2),
        'estimated_chunks': chunks,
        'chunk_seconds': float(chunk_seconds),
        'crop_seconds': float(crop_seconds or 0.0),
        'trigger': resolve_dataset_trigger(metas),
    }
    warnings: list[str] = []
    if len(unique_groups) == 1 and files:
        warnings.append(
            'All clips belong to one source group; the LoRA may memorize one performance. '
            'Use 5–10 varied songs or set source_group for related cuts.'
        )
    elif 1 < len(unique_groups) < 3:
        warnings.append(
            f'Only {len(unique_groups)} source groups are available; holdout validation '
            'needs at least 3 groups to avoid chunk leakage.'
        )
    if len(files) == 1:
        warnings.append(
            'Only one audio file is present. This is useful for a smoke test, not a '
            'reliable voice-identity LoRA.'
        )
    if 0 < crop_seconds < chunk_seconds:
        warnings.append(
            f'Text encodes the full {chunk_seconds:g}s tile; train randomly crops {crop_seconds:g}s. '
            f'For a faster cache, set chunk_seconds to {crop_seconds:g}.'
        )
    if crop_seconds <= 0 and chunk_seconds >= 30:
        warnings.append(
            'Training uses full long chunks. Prefer a 16–20 second randomized crop '
            'for voice identity unless you intentionally need full-song context.'
        )
    return summary, warnings


def group_holdout_indices(
    records: list[dict],
    fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Split records by source group; never split chunks from one recording."""
    all_indices = list(range(len(records)))
    if not records or not (0.0 < float(fraction) < 0.5):
        return all_indices, []

    groups: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        group = source_group_for(record.get('audio', f'record-{index}'), record)
        groups.setdefault(group, []).append(index)
    if len(groups) < 3:
        return all_indices, []

    group_names = list(groups)
    random.Random(int(seed) + 17).shuffle(group_names)
    holdout_count = max(1, int(round(len(group_names) * float(fraction))))
    holdout_count = min(holdout_count, len(group_names) - 2)
    holdout_groups = set(group_names[:holdout_count])
    holdout = sorted(index for group in holdout_groups for index in groups[group])
    train = sorted(index for index in all_indices if index not in holdout)
    return train, holdout
