#!/usr/bin/env python3
"""One-off: build pipeline/queue.json from the month-1 topic library.

Parses topics/06-30天选题库（60条）.md, keeps 小故事 (story) topics only
(the v1 pipeline template is built for stories; songs/phonics need their
own templates later). Marks the 3 test videos (#01, #03, #31) as done.
"""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOPICS = ROOT / "topics" / "06-30天选题库（60条）.md"
OUT = Path(__file__).resolve().parent / "queue.json"

DONE = {1: "v01_hello_forest", 3: "v02_red_balloon", 31: "v03_red_apple"}

rows = []
for line in TOPICS.read_text(encoding="utf-8").splitlines():
    if not line.startswith("| D"):
        continue
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if len(cells) < 6:
        continue
    try:
        num = int(cells[1])
    except ValueError:
        continue
    col, title, words_raw, sentence = cells[2], cells[3], cells[4], cells[5]
    if col != "小故事":
        continue
    words = [w.strip() for w in re.split(r"[,，、]", words_raw) if w.strip()][:3]
    en_title = sentence.rstrip("!。").strip()
    vid = DONE.get(num, f"ep{num:02d}")
    rows.append({
        "num": num, "video_id": vid, "theme_zh": title, "theme_en": en_title,
        "words": words, "sentence": sentence,
        "status": "done" if num in DONE else "pending",
    })

rows.sort(key=lambda r: r["num"])
OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"wrote {OUT}: {len(rows)} story topics, "
      f"{sum(r['status']=='done' for r in rows)} done, "
      f"{sum(r['status']=='pending' for r in rows)} pending")
