"""Clip sidecars: song.txt (caption/genre/bpm/key/lyrics) plus legacy .caption.txt."""

from __future__ import annotations

import re
from pathlib import Path

META_KEYS = (
    'caption',
    'genre',
    'bpm',
    'key',
    'signature',
    'is_instrumental',
    'custom_tag',
    'source_group',
)

SECTION_HEAD = re.compile(
    r'^(verse|chorus|pre[-\s]?chorus|bridge|intro|outro|drop|break|instrumental)(?:\s+\d+)?$',
    re.I,
)
KEY_LINE = re.compile(r'^([a-z_]+):\s?(.*)$', re.I)

SECTION_NAMES = {
    'verse': 'Verse',
    'chorus': 'Chorus',
    'pre-chorus': 'Pre-Chorus',
    'pre chorus': 'Pre-Chorus',
    'prechorus': 'Pre-Chorus',
    'bridge': 'Bridge',
    'intro': 'Intro',
    'outro': 'Outro',
    'drop': 'Drop',
    'break': 'Break',
    'instrumental': 'Instrumental',
}


def empty_meta() -> dict:
    data = {key: '' for key in META_KEYS}
    data['lyrics'] = ''
    data['is_instrumental'] = 'false'
    return data


def sidecar_txt_path(audio_path: Path) -> Path:
    return audio_path.with_suffix('.txt')


def parse_clip_txt(text: str) -> dict:
    data = empty_meta()
    if not text or not text.strip():
        return data
    lines = text.replace('\r\n', '\n').split('\n')
    lyrics_mode = False
    lyrics_lines = []
    current = None
    for line in lines:
        if lyrics_mode:
            lyrics_lines.append(line)
            continue
        match = KEY_LINE.match(line)
        if match and match.group(1).lower() in (*META_KEYS, 'lyrics', 'trigger'):
            key = match.group(1).lower()
            value = match.group(2)
            if key == 'trigger':
                key = 'custom_tag'
            if key == 'lyrics':
                lyrics_mode = True
                if value.strip():
                    lyrics_lines.append(value)
                continue
            data[key] = value.strip()
            current = key
            continue
        if current and line.strip():
            data[current] = (data[current] + ' ' + line.strip()).strip()
    data['lyrics'] = '\n'.join(lyrics_lines).strip('\n')
    while data['lyrics'].startswith('\n'):
        data['lyrics'] = data['lyrics'][1:]
    data['lyrics'] = data['lyrics'].strip()
    return data


def dump_clip_txt(meta: dict) -> str:
    instrumental = meta.get('is_instrumental', 'false')
    if isinstance(instrumental, bool):
        instrumental = 'true' if instrumental else 'false'
    lines = [
        f'caption: {meta.get("caption", "").strip()}',
        f'genre: {meta.get("genre", "").strip()}',
        f'bpm: {meta.get("bpm", "").strip()}',
        f'key: {meta.get("key", "").strip()}',
        f'signature: {meta.get("signature", "").strip()}',
        f'is_instrumental: {instrumental}',
        f'custom_tag: {meta.get("custom_tag", "").strip()}',
        f'source_group: {meta.get("source_group", "").strip()}',
        'lyrics:',
        meta.get('lyrics', '').strip(),
    ]
    return '\n'.join(lines).rstrip() + '\n'


def load_clip_meta(audio_path: Path) -> dict:
    txt = sidecar_txt_path(audio_path)
    if txt.exists():
        return parse_clip_txt(txt.read_text(encoding='utf-8'))
    data = empty_meta()
    caption_legacy = audio_path.with_suffix('.caption.txt')
    lyrics_legacy = audio_path.with_suffix('.lyrics.txt')
    if caption_legacy.exists():
        data['caption'] = caption_legacy.read_text(encoding='utf-8').strip()
    if lyrics_legacy.exists():
        data['lyrics'] = lyrics_legacy.read_text(encoding='utf-8').strip()
    return data


def save_clip_meta(audio_path: Path, meta: dict) -> Path:
    dest = sidecar_txt_path(audio_path)
    dest.write_text(dump_clip_txt(meta), encoding='utf-8')
    return dest


def apply_trigger(text: str, trigger_word: str) -> str:
    return text.replace('[trigger]', trigger_word)


def clip_trigger(meta: dict, fallback: str = '') -> str:
    return (meta.get('custom_tag') or fallback or '').strip()


def majority_trigger(metas: list[dict], fallback: str = '') -> str:
    from collections import Counter

    words = [clip_trigger(meta) for meta in metas]
    words = [word for word in words if word]
    if not words:
        return (fallback or '').strip()
    return Counter(words).most_common(1)[0][0]


def to_music3_lyrics(raw: str) -> str:
    if not raw.strip():
        return raw
    if re.search(r'\[[^\]]+\]', raw):
        return raw.strip()
    out = []
    for line in raw.splitlines():
        stripped = line.strip()
        match = SECTION_HEAD.match(stripped)
        if match:
            head = re.sub(r'\s+\d+$', '', stripped.lower())
            head = head.replace('pre chorus', 'pre-chorus').replace('prechorus', 'pre-chorus')
            tag = SECTION_NAMES.get(head, stripped.title())
            out.append(f'[{tag}]')
        else:
            out.append(line)
    return '\n'.join(out).strip()


def to_music3_caption(meta: dict, template: str) -> str:
    body = (meta.get('caption') or '').strip()
    if not body and not any(meta.get(key) for key in ('genre', 'bpm', 'key')):
        return template
    bits = []
    if meta.get('genre'):
        bits.append(meta['genre'])
    if meta.get('bpm'):
        bits.append(f'{meta["bpm"]} BPM')
    if meta.get('key'):
        bits.append(meta['key'])
    if meta.get('signature'):
        bits.append(meta['signature'])
    header = ', '.join(bits) if bits else 'reference recording'
    instrumental = str(meta.get('is_instrumental', '')).lower() in {'true', '1', 'yes'}
    if instrumental:
        vocal = 'Vocal Details: instrumental, no lead vocal.'
    else:
        vocal = (
            'Vocal Details: [trigger], distinctive singer identity, '
            'keep the original vocal timbre, phrasing, accent, and emotion.'
        )
    return (
        f'Global Metadata: {header}. {body}\n\n'
        f'{vocal}\n\n'
        'Arrangement: follow the reference mix and the described production.'
    )


def resolve_caption(audio_path: Path, template: str, trigger_word: str) -> str:
    meta = load_clip_meta(audio_path)
    caption = to_music3_caption(meta, template)
    # The dataset preflight resolves one canonical trigger.  Missing per-clip
    # tags inherit it; conflicting tags are rejected before DAV/text caching.
    return apply_trigger(caption, trigger_word)


def resolve_lyrics(audio_path: Path, fallback: str) -> str:
    meta = load_clip_meta(audio_path)
    lyrics = to_music3_lyrics(meta.get('lyrics') or '')
    return lyrics or fallback


def read_sidecar(audio_path: Path, suffix: str) -> str:
    """Legacy helper. Prefer load_clip_meta."""
    if suffix in {'.txt', 'txt'}:
        path = sidecar_txt_path(audio_path)
        return path.read_text(encoding='utf-8').strip() if path.exists() else ''
    meta = load_clip_meta(audio_path)
    if 'caption' in suffix:
        return meta.get('caption') or ''
    if 'lyrics' in suffix:
        return meta.get('lyrics') or ''
    candidate = audio_path.with_suffix(suffix if suffix.startswith('.') else f'.{suffix}')
    if candidate.exists():
        return candidate.read_text(encoding='utf-8').strip()
    return ''
