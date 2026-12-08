#!/usr/bin/env python3
"""Build one Pipo episode MP4 from a script JSON.

Pipeline: Piper TTS (EN) + built-in tts (ZH tip) + numpy synth BGM/SFX
+ PIL cards + FFmpeg assembly (concat, Ken Burns, bilingual subtitles,
watermark) + QC report.

Usage (run from pipeline/):
    .venv/bin/python build_video.py scripts/v01_hello_forest.json
Output: pipeline/videos/<video_id>.mp4  (+ .srt + qc_report.json)
"""
import json, math, os, re, subprocess, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent          # pipeline/
ROOT = BASE.parent                              # kids-english-pipo/
EPISODES = BASE / "episodes"
VIDEOS = BASE / "videos"
VOICES = BASE / "voices"
PIPER = BASE / ".venv" / "bin" / "piper"
PIPER_MODEL = VOICES / "en_US-amy-medium.onnx"
TTS_BIN = "/opt/hatch/bin/tts"

W, H, FPS = 1080, 1920, 25
FONT_EN = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_EN_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_ZH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_ZH_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

CARD_COLORS = ["#7EC8E3", "#FFD54F", "#8BC34A"]   # sky, sun, leaf
ORANGE = "#E8602C"
DARK = "#5D4037"


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"CMD FAILED: {' '.join(map(str, cmd))}\n{r.stderr[-1500:]}")
    return r


def probe_duration(path):
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "csv=p=0", str(path)]).stdout.strip()
    return float(out)


# ---------------- TTS ----------------
def piper_tts(text, out_wav):
    """English narration via local Piper. Returns duration seconds."""
    p = subprocess.run([str(PIPER), "--model", str(PIPER_MODEL),
                        "--output_file", str(out_wav)],
                       input=text.encode(), capture_output=True)
    if p.returncode != 0 or not out_wav.exists():
        raise RuntimeError(f"Piper failed for {text!r}: {p.stderr.decode()[-500:]}")
    return probe_duration(out_wav)


def zh_tts(text, out_mp3):
    """Chinese parent tip via built-in tts. Returns duration seconds."""
    r = subprocess.run([TTS_BIN, "speak", "--language", "zh", "--text", text,
                        "--output", str(out_mp3), "--speed", "95"],
                       capture_output=True, text=True)
    try:
        ok = json.loads(r.stdout).get("ok")
    except Exception:
        ok = False
    if r.returncode != 0 or not ok or not out_mp3.exists():
        raise RuntimeError(f"Built-in zh TTS failed: {r.stdout[-500:]} {r.stderr[-500:]}")
    return probe_duration(out_mp3)


# ---------------- BGM / SFX synth ----------------
NOTE = lambda m: 440.0 * 2 ** ((m - 69) / 12)

# Original cheerful music-box phrase, 32 eighth-notes = 9.6 s @100 BPM.
MELODY = [72, 76, 79, 76, 81, 79, 76, 72,
          74, 77, 81, 77, 79, 76, 74, 72,
          76, 79, 84, 79, 81, 79, 76, 74,
          72, 76, 79, 76, 84, 79, 76, 72]
BASS = [48, 43, 45, 43]  # C3 G2 A2 G2, one root per bar


def synth_bgm(total_s, sr=44100):
    eighth = 0.3
    phrase_s = len(MELODY) * eighth
    t = np.arange(int(total_s * sr)) / sr
    y = np.zeros_like(t)
    # melody (loop the phrase)
    n_phrases = math.ceil(total_s / phrase_s)
    for rep in range(n_phrases):
        for i, m in enumerate(MELODY):
            s0 = rep * phrase_s + i * eighth
            if s0 >= total_s:
                break
            e0 = min(s0 + eighth * 1.8, total_s)
            idx = (t >= s0) & (t < e0)
            tt = t[idx] - s0
            env = np.exp(-tt * 4.5)
            f = NOTE(m)
            y[idx] += 0.45 * env * np.sin(2 * np.pi * f * tt) \
                      + 0.12 * env * np.sin(2 * np.pi * 2 * f * tt)
    # bass roots, one per bar (2.4 s)
    for bar, root in enumerate(BASS * math.ceil(total_s / 9.6)):
        s0 = bar * 2.4
        if s0 >= total_s:
            break
        e0 = min(s0 + 2.2, total_s)
        idx = (t >= s0) & (t < e0)
        tt = t[idx] - s0
        env = np.exp(-tt * 1.2)
        y[idx] += 0.18 * env * np.sin(2 * np.pi * NOTE(root) * tt)
    y = y / max(np.max(np.abs(y)), 1e-6) * 0.5
    return (y * 32767).astype(np.int16)


def synth_ding(sr=44100):
    t = np.arange(int(0.4 * sr)) / sr
    y = np.exp(-t * 9) * (np.sin(2 * np.pi * 1568 * t) + 0.3 * np.sin(2 * np.pi * 2093 * t))
    return (y / np.max(np.abs(y)) * 0.4 * 32767).astype(np.int16)


def synth_pop(sr=44100):
    t = np.arange(int(0.12 * sr)) / sr
    f = 800 - (800 - 200) * (t / 0.12)
    phase = 2 * np.pi * np.cumsum(f) / sr
    y = np.exp(-t * 25) * np.sin(phase)
    return (y / np.max(np.abs(y)) * 0.5 * 32767).astype(np.int16)


def synth_crunch(sr=44100):
    rng = np.random.default_rng(7)
    t = np.arange(int(0.09 * sr)) / sr
    noise = rng.standard_normal(len(t))
    y = np.exp(-t * 55) * noise
    return (y / np.max(np.abs(y)) * 0.45 * 32767).astype(np.int16)


def write_wav(path, pcm, sr=44100):
    import wave
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


# ---------------- PIL cards ----------------
def font(path, size):
    return ImageFont.truetype(path, size)


def cover_crop(img, w, h):
    iw, ih = img.size
    s = max(w / iw, h / ih)
    img = img.resize((int(iw * s) + 1, int(ih * s) + 1), Image.LANCZOS)
    x = (img.width - w) // 2
    y = (img.height - h) // 2
    return img.crop((x, y, x + w, y + h))


def text_center(draw, y, text, fnt, fill, stroke=0, stroke_fill=None):
    x = (W - draw.textlength(text, font=fnt)) / 2
    draw.text((x, y), text, font=fnt, fill=fill,
              stroke_width=stroke, stroke_fill=stroke_fill or (0, 0, 0))
    return y + fnt.size + 8


def make_intro_card(bg_path, title_en, title_zh, out):
    img = cover_crop(Image.open(bg_path).convert("RGB"), W, H)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rectangle([0, H - 620, W, H], fill=(0, 0, 0, 150))
    img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
    d = ImageDraw.Draw(img)
    y = H - 590
    y = text_center(d, y, "Pipo’s English Forest", font(FONT_EN, 74), "white", 2)
    y = text_center(d, y + 10, title_en, font(FONT_EN, 62), "#FFD54F", 2)
    text_center(d, y + 10, title_zh, font(FONT_ZH_BOLD, 56), "white", 2)
    img.save(out)


def fit_font(path, text, size, max_w, draw):
    """Shrink a font until the text fits max_w (never split a word)."""
    f = font(path, size)
    while draw.textlength(text, font=f) > max_w and size > 40:
        size -= 8
        f = font(path, size)
    return f


def wrap_tokens(text, fnt, max_w, draw):
    """Greedy wrap that never splits a word: tokens are Latin words and
    single CJK characters."""
    import re
    tokens = re.findall(r"[A-Za-z0-9'!?.]+|\s|[^A-Za-z0-9'!?.\s]", text)
    lines, cur = [], ""
    for tok in tokens:
        trial = cur + tok
        if draw.textlength(trial, font=fnt) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = tok
    if cur:
        lines.append(cur)
    return lines


def make_outro_card(pipo_path, tip_zh, out):
    # solid sky-blue card + Pipo's main figure (cropped from the design
    # sheet's left half) + dark band with the farewell + parent tip.
    # (Do NOT use the whole design sheet as a full-bleed background:
    # cover-cropping it to 9:16 slices through its header/footer text.)
    img = Image.new("RGB", (W, H), "#7EC8E3")
    pipo = Image.open(pipo_path).convert("RGB")
    iw, ih = pipo.size
    fig = pipo.crop((int(iw * 0.03), int(ih * 0.125),
                     int(iw * 0.56), int(ih * 0.86)))
    fig.thumbnail((760, 1050), Image.LANCZOS)
    img.paste(fig, ((W - fig.width) // 2, 230))
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rectangle([0, H - 700, W, H], fill=(0, 0, 0, 150))
    img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
    d = ImageDraw.Draw(img)
    y = H - 670
    y = text_center(d, y, "See you tomorrow!", font(FONT_EN, 72), "white", 2)
    y = text_center(d, y + 6, "明天见！", font(FONT_ZH_BOLD, 58), "#FFD54F", 2)
    y += 22
    for ln in wrap_tokens(tip_zh, font(FONT_ZH, 44), W - 120, d)[:3]:
        y = text_center(d, y, ln, font(FONT_ZH, 44), "white")
    img.save(out)


def make_word_card(word_en, word_zh, pipo_path, color, out):
    img = Image.new("RGB", (W, H), color)
    d = ImageDraw.Draw(img)
    # white flashcard frame with Pipo at bottom
    # Crop ONLY the main figure from the design sheet (same region as the
    # outro card). cover_crop took the sheet's centre band, which dragged
    # in the header, side panels and the tiny DESIGN DETAILS / PERSONALITY
    # footer text at the bottom of every word card.
    pipo = Image.open(pipo_path).convert("RGB")
    iw, ih = pipo.size
    fig = pipo.crop((int(iw * 0.03), int(ih * 0.125),
                     int(iw * 0.56), int(ih * 0.86)))
    fig.thumbnail((620, 620), Image.LANCZOS)
    img.paste(fig, ((W - fig.width) // 2,
                    (H - 700) + (620 - fig.height) // 2))
    d.rectangle([ (W - 620) // 2, H - 700, (W + 620) // 2, H - 80],
                outline="white", width=10)
    y = 380
    y = text_center(d, y, word_en, fit_font(FONT_EN, word_en, 190, W - 80, d),
                    "white", 3, DARK)
    text_center(d, y + 30, word_zh, fit_font(FONT_ZH_BOLD, word_zh, 110, W - 80, d),
                DARK)
    img.save(out)


# ---------------- SRT ----------------
def fmt_srt(t):
    ms = int(round(t * 1000))
    h, m = divmod(ms // 1000, 3600)
    m, s = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms % 1000:03d}"


def write_srt(entries, path):
    with open(path, "w", encoding="utf-8") as f:
        for i, (s, e, en, zh) in enumerate(entries, 1):
            f.write(f"{i}\n{fmt_srt(s)} --> {fmt_srt(e)}\n{en}\n{zh}\n\n")


def fmt_ass(t):
    ms = int(round(t * 1000))
    h, m = divmod(ms // 1000, 3600)
    m, s = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}.{ms % 1000 // 10:02d}"


ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Noto Sans CJK SC,70,&H00FFFFFF,&H000000FF,&H80000000,&H00000000,0,0,0,0,100,100,0,0,1,3.5,0,2,40,40,300,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def highlight_keywords(text, keywords):
    """Wrap keyword occurrences in brand-yellow + bold ASS tags.
    Latin words match whole-word, case-insensitive; CJK words match as
    substrings. Longest keywords first so e.g. 'treehouse' wins over 'tree'."""
    import re
    for kw in sorted(keywords, key=len, reverse=True):
        if not kw:
            continue
        if re.search(r"[A-Za-z]", kw):
            pat = re.compile(r"\b(" + re.escape(kw) + r")\b", re.IGNORECASE)
        else:
            pat = re.compile("(" + re.escape(kw) + ")")
        text = pat.sub(lambda m: r"{\c&H004FD5FF&\b1}" + m.group(1) + r"{\r}", text)
    return text


def write_ass(entries, path, keywords=()):
    with open(path, "w", encoding="utf-8") as f:
        f.write(ASS_HEADER)
        for s, e, en, zh in entries:
            text = highlight_keywords(en, keywords)
            if zh:
                text += r"\N" + highlight_keywords(zh, keywords)
            f.write(f"Dialogue: 0,{fmt_ass(s)},{fmt_ass(e)},Default,,0,0,0,,{text}\n")


# ---------------- build ----------------
def build(script_path):
    spec = json.loads(Path(script_path).read_text(encoding="utf-8"))
    vid = spec["video_id"]
    ep = EPISODES / vid
    (ep / "audio").mkdir(parents=True, exist_ok=True)
    (ep / "cards").mkdir(parents=True, exist_ok=True)
    VIDEOS.mkdir(parents=True, exist_ok=True)
    aud = ep / "audio"
    cards = ep / "cards"

    # ---- locate media (clips are optional: a missing clip falls back
    # to a Ken Burns push on the episode still, so an unattended run
    # still produces a complete video) ----
    def find_clip(pat):
        fs = sorted(ep.glob(pat))
        return fs[0] if fs else None
    clip1 = find_clip("*clip1*.mp4")
    clip2 = find_clip("*clip2*.mp4")
    still = list(ep.glob("media-generation-*-still-*.webp")) or list(ep.glob("media-generation-v0*-*.webp"))
    still = still[0] if still else None
    # Ken Burns still: prefer the episode still, else the treehouse hero
    kb_still = still or (ROOT / "images" / "pipo-treehouse.webp")
    treehouse = ROOT / "images" / "pipo-treehouse.webp"
    front = ROOT / "images" / "pipo-front.webp"

    # ---- narration segments: (shot_id, start_planned, wav, en, zh) ----
    segments = []   # dicts with start (filled later), dur, en, zh, wav
    srt_entries = []
    shots = spec["shots"]
    # TTS per shot
    for sh in shots:
        sid = sh["id"]
        if sh["type"] in ("intro_card",):
            continue
        if sh["type"] == "word_cards":
            words = [w.strip() for w in sh["english_line"].split(".") if w.strip()]
            # words are "Forest", "Treehouse", "Home", "Hello! I'm Pipo!"
            zh_words = [w["zh"] for w in
                        [{"zh": "森林"}, {"zh": "树屋"}, {"zh": "家"}, {"zh": "你好！我是 Pipo！"}]]
            # derive zh per segment from the shot's chinese field instead
            zh_parts = [p.strip() for p in sh["chinese"].split("。") if p.strip()]
            for i, w in enumerate(words):
                wav = aud / f"{sid}_w{i}.wav"
                dur = piper_tts(w, wav)
                zh = zh_parts[i] if i < len(zh_parts) else ""
                segments.append({"shot": sid, "wav": wav, "dur": dur,
                                 "en": w, "zh": zh, "kind": "word"})
            continue
        if sh.get("english_line"):
            wav = aud / f"{sid}.wav"
            dur = piper_tts(sh["english_line"], wav)
            segments.append({"shot": sid, "wav": wav, "dur": dur,
                             "en": sh["english_line"], "zh": sh["chinese"], "kind": "line"})
    # Chinese tip (outro): text ONLY on the outro card, NO voiceover
    # (spoken tip removed per Chen's feedback 2026-11-25; the card still
    # shows it for parents to read, and no tip subtitle is generated).
    tip_zh = spec["voiceover_text"]["zh_tip"]

    def word_slot(s):
        # on-screen time per review card: spoken word + pause, with a
        # minimum hold so young kids can absorb the card (2.2s per word,
        # 3.0s for the core sentence)
        min_hold = 3.0 if " " in s["en"].strip() else 2.2
        return max(s["dur"] + 0.35, min_hold)

    # ---- timeline ----
    starts, durs = {}, {}
    t = 0.0
    for sh in shots:
        sid, typ, planned = sh["id"], sh["type"], sh["duration"]
        if typ == "intro_card":
            d = 3.0
        elif typ in ("ai_clip",):
            d = 10.0
        elif typ == "kenburns_still":
            a = sum(s["dur"] for s in segments if s["shot"] == sid)
            d = max(planned, a + 0.6)
        elif typ == "word_cards":
            a = sum(word_slot(s) for s in segments if s["shot"] == sid)
            d = max(planned, a)
        elif typ == "outro_card":
            a = sum(s["dur"] for s in segments if s["shot"] == sid)
            d = max(planned, a + 0.8)
        else:
            d = planned
        starts[sid], durs[sid] = t, d
        t += d
    total = t

    # assign segment start times
    for s in segments:
        sid = s["shot"]
        if s["kind"] == "word":
            idx = [x for x in segments if x["shot"] == sid].index(s)
            off = sum(word_slot(x) for x in segments
                      if x["shot"] == sid and
                      [y for y in segments if y["shot"] == sid].index(x) < idx)
            s["start"] = starts[sid] + off
        elif s["kind"] == "tip":
            en_dur = sum(x["dur"] for x in segments if x["shot"] == "S5" and x["kind"] == "line")
            s["start"] = starts["S5"] + en_dur + 0.4
        else:
            s["start"] = starts[sid] + 0.3
        s["end"] = s["start"] + s["dur"]
        if s["kind"] == "word":
            # keep the word subtitle visible for the whole card hold
            s["end"] = s["start"] + word_slot(s)
        if s["en"] or s["zh"]:
            zh = s["zh"]
            if s["shot"] == "S5" and s["kind"] == "line":
                # keep the outro subtitle short; the parent tip is on the card
                zh = zh.split("家长提示")[0].strip()
            srt_entries.append((s["start"], min(s["end"], total),
                                s["en"] or s["zh"], zh if s["en"] else ""))

    # ---- cards ----
    make_intro_card(treehouse, spec["theme"]["en"], spec["theme"]["zh"],
                    cards / "intro.png")
    make_outro_card(front, tip_zh, cards / "outro.png")
    word_segs = [s for s in segments if s["kind"] == "word"]
    for i, s in enumerate(word_segs):
        make_word_card(s["en"], s["zh"] or s["en"], front,
                       CARD_COLORS[i % len(CARD_COLORS)], cards / f"word{i}.png")

    # ---- BGM + SFX ----
    bgm = synth_bgm(total + 1.0)
    bgm_wav = aud / "bgm.wav"
    write_wav(bgm_wav, bgm)
    sfx_files = []  # (time, wav)
    for i, s in enumerate(word_segs):
        p = aud / f"sfx_ding{i}.wav"
        write_wav(p, synth_ding())
        sfx_files.append((s["start"], p))
    if vid == "v02_red_balloon":
        p = aud / "sfx_pop.wav"
        write_wav(p, synth_pop())
        sfx_files.append((starts["S3"] + 0.5, p))
    if vid == "v03_red_apple":
        p = aud / "sfx_crunch.wav"
        write_wav(p, synth_crunch())
        sfx_files.append((starts["S1"] + 2.0, p))

    # ---- SRT + ASS (ASS has explicit PlayRes so fonts render at true size) ----
    srt_path = ep / f"{vid}.srt"
    ass_path = ep / f"{vid}.ass"
    write_srt(sorted(srt_entries), srt_path)
    keywords = [s["en"] for s in word_segs] + [s["zh"] for s in word_segs]
    write_ass(sorted(srt_entries), ass_path, keywords)

    # ---- FFmpeg assembly ----
    # video inputs: 0 intro, 1 clip1, 2 kb still, 3 clip2, 4.. word cards, last outro
    # Loop ONLY the static cards (intro/words/outro), which are held with
    # trim. NEVER loop the Ken Burns source: zoompan emits d frames per
    # input frame, so a looped input makes that segment infinite and the
    # concat never reaches the later shots (the first rebuilds lost clip2
    # + word cards + outro this way).
    vinputs, vfilters = [], []
    def v_in(path, loop=False):
        vinputs.append((str(path), loop))
        return len(vinputs) - 1
    i_intro = v_in(cards / "intro.png", loop=True)
    # clip slots: real clip if present, else the KB still again (own input)
    i_c1 = v_in(clip1) if clip1 else v_in(kb_still)
    i_kb = v_in(kb_still)
    i_c2 = v_in(clip2) if clip2 else v_in(kb_still)
    i_words = [v_in(cards / f"word{i}.png", loop=True) for i in range(len(word_segs))]
    i_out = v_in(cards / "outro.png", loop=True)

    def seg(idx, dur, vf):
        return f"[{idx}:v]{vf},fps={FPS},format=yuv420p,trim=0:{dur:.3f},setpts=PTS-STARTPTS[v{idx}];"
    fc = ""
    fc += seg(i_intro, durs["S0"], f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}")
    if clip1:
        fc += seg(i_c1, durs["S1"], f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}")
    else:
        n1 = int(round(durs["S1"] * FPS))
        fc += (f"[{i_c1}:v]scale=2160:3840,zoompan=z='1+0.12*on/{n1}':"
               f"d={n1}:s={W}x{H}:fps={FPS},format=yuv420p,setpts=PTS-STARTPTS[v{i_c1}];")
    kb_frames = int(round(durs["S2"] * FPS))
    fc += (f"[{i_kb}:v]scale=2160:3840,zoompan=z='1+0.12*on/{kb_frames}':"
           f"d={kb_frames}:s={W}x{H}:fps={FPS},format=yuv420p,setpts=PTS-STARTPTS[v{i_kb}];")
    if clip2:
        fc += seg(i_c2, durs["S3"], f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}")
    else:
        n3 = int(round(durs["S3"] * FPS))
        fc += (f"[{i_c2}:v]scale=2160:3840,zoompan=z='1.12-0.12*on/{n3}':"
               f"d={n3}:s={W}x{H}:fps={FPS},format=yuv420p,setpts=PTS-STARTPTS[v{i_c2}];")
    # word cards: sequential slices of the S4 window
    wstarts = []
    acc = starts["S4"]
    for j, s in enumerate(word_segs):
        wstarts.append(acc)
        acc += word_slot(s)
    for j, idx in enumerate(i_words):
        d = (wstarts[j + 1] - wstarts[j]) if j + 1 < len(i_words) else (starts["S4"] + durs["S4"] - wstarts[j])
        fc += seg(idx, max(d, 0.5), f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}")
    fc += seg(i_out, durs["S5"], f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}")

    n_v = 5 + len(i_words)
    vlabels = "".join(f"[v{i}]" for i in [i_intro, i_c1, i_kb, i_c2] + i_words + [i_out])
    fc += (f"{vlabels}concat=n={n_v}:v=1:a=0[vcat];"
           f"[vcat]subtitles='{ass_path}',"
           f"drawtext=fontfile={FONT_EN_REG}:text='Pipo’s English Forest':"
           f"fontsize=26:fontcolor=white@0.65:x=w-tw-28:y=h-th-28[vout];")

    # audio inputs
    ainputs = []
    for s in segments:
        ainputs.append(str(s["wav"]))
    ainputs.append(str(bgm_wav))
    for _, p in sfx_files:
        ainputs.append(str(p))
    base = len(vinputs)
    af = ""
    mix_ins = []
    for k, s in enumerate(segments):
        ms = int(round(s["start"] * 1000))
        af += f"[{base + k}:a]adelay={ms}:all=1,apad=whole_dur={total:.3f}[a{k}];"
        mix_ins.append(f"[a{k}]")
    bgm_idx = base + len(segments)
    af += (f"[{bgm_idx}:a]volume=0.22,atrim=0:{total:.3f},apad=whole_dur={total:.3f}[bgm];")
    for j, (tm, _) in enumerate(sfx_files):
        idx = bgm_idx + 1 + j
        ms = int(round(tm * 1000))
        af += f"[{idx}:a]adelay={ms}:all=1,apad=whole_dur={total:.3f}[sfx{j}];"
        mix_ins.append(f"[sfx{j}]")
    n_mix = len(mix_ins) + 1
    af += (f"{''.join(mix_ins)}[bgm]amix=inputs={n_mix}:normalize=0,"
           f"afade=t=out:st={total - 1:.3f}:d=1,aresample=44100[aout]")

    out_mp4 = VIDEOS / f"{vid}.mp4"
    cmd = ["ffmpeg", "-y"]
    for p, loop in vinputs:
        if loop:
            cmd += ["-loop", "1", "-framerate", str(FPS)]
        cmd += ["-i", p]
    for p in ainputs:
        cmd += ["-i", p]
    cmd += ["-filter_complex", fc + af,
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-crf", "20", "-preset", "medium",
            "-c:a", "aac", "-b:a", "128k", "-t", f"{total:.3f}",
            "-movflags", "+faststart", str(out_mp4)]
    run(cmd)

    # ---- QC: video-STREAM duration, not container duration (a long audio
    # track can hide a truncated video track) ----
    dur = probe_duration(out_mp4)
    info = json.loads(run(["ffprobe", "-v", "error", "-show_entries",
                           "stream=codec_type,width,height",
                           "-show_entries", "format=duration", "-of", "json",
                           str(out_mp4)]).stdout)
    streams = info.get("streams", [])
    has_v = any(s.get("codec_type") == "video" for s in streams)
    has_a = any(s.get("codec_type") == "audio" for s in streams)
    vw = next((s.get("width") for s in streams if s.get("codec_type") == "video"), None)
    vh = next((s.get("height") for s in streams if s.get("codec_type") == "video"), None)
    vinfo = json.loads(run(["ffprobe", "-v", "error", "-count_frames",
                            "-select_streams", "v:0",
                            "-show_entries", "stream=nb_read_frames,duration",
                            "-of", "json", str(out_mp4)]).stdout)
    vst = vinfo["streams"][0]
    dur_v = float(vst.get("duration", 0))
    nb_frames = int(vst.get("nb_read_frames", 0))
    video_dur_ok = abs(dur_v - total) < 0.5
    srt_ok = all(e[1] <= dur + 0.05 for e in srt_entries)
    qc = {"video_id": vid, "duration": round(dur, 2), "planned_total": round(total, 2),
          "video_stream_duration": round(dur_v, 2), "nb_video_frames": nb_frames,
          "resolution": [vw, vh], "has_video": has_v, "has_audio": has_a,
          "srt_entries": len(srt_entries), "srt_within_duration": srt_ok,
          "segments": len(segments),
          "clip1_fallback_kenburns": clip1 is None,
          "clip2_fallback_kenburns": clip2 is None,
          "checks": {"resolution_1080x1920": (vw, vh) == (1080, 1920),
                     "duration_30_60s": 30 <= dur <= 60,
                     "video_stream_duration_matches": video_dur_ok,
                     "has_video": has_v, "has_audio": has_a,
                     "srt_ok": srt_ok}}
    qc_path = ep / "qc_report.json"
    qc_path.write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")
    if not video_dur_ok:
        raise RuntimeError(f"video stream is {dur_v}s but planned {total}s — "
                           f"a segment collapsed (check still-image looping)")
    # extract 3 frames for visual QC (output seeking: reliable frame grab)
    for frac, name in [(0.25, "frame25"), (0.5, "frame50"), (0.75, "frame75")]:
        fp = ep / f"{name}.png"
        run(["ffmpeg", "-y", "-v", "error",
             "-i", str(out_mp4), "-ss", str(round(dur * frac, 2)),
             "-frames:v", "1", str(fp)])
        # ffmpeg exits 0 even when it writes nothing — verify the file
        if not fp.exists() or fp.stat().st_size == 0:
            raise RuntimeError(f"frame extraction produced no file: {fp}")
    print(json.dumps(qc, ensure_ascii=False, indent=2))
    return out_mp4


if __name__ == "__main__":
    build(sys.argv[1])
