# Datasets

Put one singer’s audio in a folder under `datasets/`. The Datasets page in the UI creates this folder and the matching `.txt` sidecars.

```text
datasets/my_voice/
  song-a.mp3
  song-a.txt
  song-b.wav
  song-b.txt
```

Each sidecar can include `caption`, `lyrics`, `custom_tag` (the trigger), and `source_group` (same value for cuts from one recording). Use **Apply trigger to all clips** if tags disagree.

Audio stays local and is gitignored. This file is only the layout note.
