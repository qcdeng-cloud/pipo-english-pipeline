# Pipo English Video Pipeline

An automated pipeline that produces daily vertical English-learning videos for kids aged 3-6, featuring Pipo, an original 3D red-panda character.

## What it does
- Generates 2 episodes per day from a topic queue (60+ topics, 3 target words per episode)
- Script template with 11 fixed elements per episode
- Piper TTS English narration + Chinese parent tip
- Original synthesized BGM/SFX, FFmpeg assembly, burned bilingual subtitles with yellow keyword highlighting
- Word-card review frames (2.2s+) and core-sentence cards (3.0s+)
- 8-point QC: grammar, pronunciation, translation, subtitle timing, character consistency, picture quality, A/V sync, completeness

## Layout
- `run_daily.py` — daily runner: picks topics from queue, builds episodes
- `build_video.py` — video assembly (subtitles, cards, audio mix)
- `gen_queue.py` — topic queue generator
- `script_template.md` — episode script template

## Status
Running daily since Nov 2026; 60 episodes produced and publishing on Xiaohongshu as 「Pipo英语小森林」.
