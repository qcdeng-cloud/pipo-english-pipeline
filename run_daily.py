#!/usr/bin/env python3
"""Daily driver for the Pipo video pipeline.

Two modes (the cron agent runs them in order):
  1. --prepare : pick the next 2 pending story topics from queue.json,
     write their script JSONs (same 6-shot structure as the test videos),
     print the exact media-generation tasks (stills + AI clips) for the
     agent to execute with the media tools (max 4 clips per run).
  2. --build   : run build_video.py for the 2 prepared videos, verify the
     QC reports, mark queue entries done/failed, print a summary.

Usage (run from pipeline/):
    .venv/bin/python run_daily.py --prepare
    # ... agent generates stills + clips per the printed tasks ...
    .venv/bin/python run_daily.py --build
"""
import json, subprocess, sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
QUEUE = BASE / "queue.json"
SCRIPTS = BASE / "scripts"
CHAR_BLOCK = ("Pipo, an adorable baby red panda cub, 3D Pixar-style render, "
              "chubby round body with a big round head, warm rusty-orange fluffy fur, "
              "cream-white cheeks, belly and inner ears, dark chocolate-brown ear tips "
              "and teardrop markings around the eyes, big round amber eyes with highlights, "
              "tiny black nose, small smile, rosy cheeks, large fluffy tail with alternating "
              "rusty-orange and cream rings (4 rings, cream tip), wearing light-blue denim "
              "overalls over a cream-white T-shirt, red sneakers, and a small yellow star "
              "badge on the chest.")


def load_queue():
    return json.loads(QUEUE.read_text(encoding="utf-8"))


def save_queue(q):
    QUEUE.write_text(json.dumps(q, ensure_ascii=False, indent=2), encoding="utf-8")


WORD_ZH = {
    # colors
    "red": "红色", "yellow": "黄色", "blue": "蓝色", "green": "绿色",
    "pink": "粉色", "purple": "紫色", "orange": "橙色", "black": "黑色",
    "white": "白色", "brown": "棕色",
    # animals
    "cat": "小猫", "dog": "小狗", "bird": "小鸟", "duck": "小鸭子",
    "elephant": "大象", "frog": "青蛙", "rabbit": "小兔子", "lion": "狮子",
    "monkey": "猴子", "panda": "熊猫", "butterfly": "蝴蝶",
    "caterpillar": "毛毛虫", "pig": "小猪", "sheep": "绵羊", "horse": "马",
    "cow": "奶牛", "bear": "熊", "fish": "小鱼",
    # food
    "apple": "苹果", "banana": "香蕉", "bread": "面包", "egg": "鸡蛋",
    "milk": "牛奶", "cake": "蛋糕", "ice cream": "冰淇淋", "rice": "米饭",
    "noodles": "面条", "soup": "汤", "tomato": "番茄", "carrot": "胡萝卜",
    "potato": "土豆", "corn": "玉米", "strawberry": "草莓", "grape": "葡萄",
    "sandwich": "三明治", "salad": "沙拉", "breakfast": "早餐",
    # body & family
    "hand": "小手", "foot": "小脚", "eye": "眼睛", "ear": "耳朵",
    "nose": "鼻子", "mouth": "嘴巴", "tooth": "牙齿", "head": "头",
    "mom": "妈妈", "dad": "爸爸", "grandma": "奶奶", "grandpa": "爷爷",
    "sister": "姐姐", "brother": "哥哥", "family": "家人",
    # nature & things
    "forest": "森林", "treehouse": "树屋", "home": "家", "balloon": "气球",
    "rain": "雨", "umbrella": "雨伞", "sky": "天空", "river": "小河",
    "sun": "太阳", "rainbow": "彩虹", "star": "星星", "flower": "花",
    "tree": "大树", "water": "水", "pond": "池塘", "farm": "农场", "boat": "小船",
    "music": "音乐", "drum": "鼓", "book": "书", "bed": "床",
    "shoes": "鞋子", "shirt": "衬衫", "hat": "帽子", "bag": "书包",
    "bone": "骨头",
    # verbs & misc
    "fly": "飞", "swim": "游泳", "run": "跑", "jump": "跳",
    "wing": "翅膀",
    "sing": "唱歌", "dance": "跳舞", "sleep": "睡觉", "eat": "吃",
    "bake": "烤", "flour": "面粉",
    "play": "玩", "sweet": "甜的", "big": "大的", "cold": "冷的",
    "happy": "开心的", "clean": "干净的", "meow": "喵喵", "friend": "朋友",
}


# SCENES[video_id] = (establishing scene, S3 continuation action).
# LESSON (2026-11-26): the old prompts only named the FIRST word (always a
# color, e.g. "discovering yellow"), so the generated picture showed a sunny
# forest + a yellow flower and NEVER the story: no duckling, no river for
# ep05; no rain for ep07. Every scene sentence below must name ALL THREE
# taught words' referents AND the story action, so the still and both AI
# clips actually show what the lines are about. S1 = establishing shot of
# the scene; S2 = close-up still of the SAME scene; S3 = the SAME scene with
# a different action. New QC rule: spot-check frames for the story's key
# elements (duck + river, rain, ...) before calling a video done.
SCENES = {
    "v01_hello_forest": (
        "Pipo waving hello in front of his cozy treehouse in the sunny green forest, his home",
        "Pipo pointing at the wooden 'English Forest' sign beside the treehouse door and smiling"),
    "v02_red_balloon": (
        "Pipo holding a big red balloon in a flower meadow, the balloon tugging upward as if ready to fly",
        "Pipo letting go of the red balloon and watching it fly up into the sky, jumping and waving"),
    "ep05": (
        "a cute little yellow duckling swimming across a clear blue river while Pipo stands on the grassy riverbank watching it",
        "the yellow duckling reaching the far bank of the river as Pipo cheers and waves happily, the river flowing in front of them"),
    "ep07": (
        "gentle rain falling from a blue sky over a green forest clearing, visible raindrops and wet leaves, Pipo looking up at the rain",
        "Pipo playing happily in the rain under the blue sky, holding a small yellow umbrella and splashing in a puddle, rain clearly falling"),
    "ep09": (
        "a small green caterpillar crawling on a leaf while a colorful butterfly flutters above, Pipo watching in wonder in a sunny garden",
        "the butterfly landing gently on Pipo's outstretched hand as the green caterpillar watches from the leaf, Pipo smiling in amazement"),
    "ep11": (
        "a bright rainbow with red and orange bands arcing across the sky after rain, Pipo standing in a sunny meadow pointing up at it",
        "Pipo jumping joyfully under the rainbow, pointing at the red and orange bands in the sky"),
    "ep13": (
        "Pipo at a colorful dress-up party, wearing a pink hat and purple scarf and holding an orange balloon, surrounded by pink, purple and orange decorations",
        "Pipo dancing happily at the color party, twirling in his pink hat and purple scarf with orange balloons floating around"),
    "ep16": (
        "Pipo sitting in a sunny garden with a cute little kitten, the kitten meowing while Pipo gently holds out a hand to make friends",
        "Pipo and the kitten playing together in the garden, the kitten meowing happily as Pipo laughs"),
    "ep18": (
        "a little brown dog running across a sunny meadow searching for its lost bone, Pipo helping to look behind the bushes",
        "Pipo finding the bone under a bush and the little dog running over joyfully to get it, tail wagging"),
    "ep20": (
        "a big friendly grey elephant with a very long nose standing beside Pipo in a sunny clearing, the elephant's trunk reaching up to a tree",
        "the big elephant using its long nose to pick a leaf and gently offer it to Pipo, Pipo laughing"),
    "ep22": (
        "a small blue bird named Lulu spreading her wings on a branch, about to fly, Pipo watching from below in a sunny forest",
        "Lulu the little bird flying in a circle above Pipo, flapping her wings, while Pipo jumps and cheers below"),
    "ep24": (
        "a green frog jumping high beside a small pond full of lily pads, Pipo watching and clapping at the pond's edge",
        "the green frog jumping from lily pad to lily pad across the pond while Pipo jumps along the bank, both laughing"),
    "ep26": (
        "a white rabbit hopping in a vegetable garden holding a big orange carrot, Pipo kneeling beside the carrot patch",
        "the rabbit munching the orange carrot while hopping happily around Pipo in the garden"),
    "ep28": (
        "forest animals holding a music concert in a sunny clearing, Pipo singing into a microphone while a rabbit dances and a frog plays a small drum",
        "Pipo singing and dancing with the forest animals at the concert, the frog drumming along, everyone cheering"),
    "v03_red_apple": (
        "Pipo in a wooden kitchen holding a big shiny red apple, a basket of red apples behind him, about to take a bite",
        "Pipo taking a big bite of the red apple and smiling sweetly, holding the apple up to the camera"),
    "ep33": (
        "Pipo sitting in a little yellow banana-shaped boat drifting down a wide river, holding a banana and waving, riverbanks with green trees on both sides",
        "the banana boat gently floating down the river as Pipo paddles and waves, the river sparkling in the sun"),
    "ep35": (
        "Pipo at a breakfast table in a cozy kitchen with bread, a boiled egg and a glass of milk laid out on a checkered tablecloth",
        "Pipo happily eating breakfast, spreading jam on the bread and sipping the milk, the egg in its cup beside him"),
    "ep37": (
        "little chef Pipo in a kitchen baking a cake, flour dust on his cheeks, a mixing bowl and a pink cake on the counter",
        "Pipo stirring the cake batter in the bowl, flour puffing up playfully, then proudly showing the finished cake"),
    "ep39": (
        "Pipo having a picnic on a checkered blanket in a sunny meadow, a wicker picnic basket open beside him, a sandwich on a plate",
        "Pipo looking inside the picnic basket and finding the missing sandwich, holding it up triumphantly with a big smile"),
    "ep41": (
        "Pipo holding a big ice cream cone on a hot sunny day, the ice cream starting to melt and drip, Pipo licking it quickly",
        "Pipo laughing as the ice cream melts down the cone, catching the drips and taking a happy lick"),
    "ep43": (
        "Pipo at a fruit salad party in a sunny garden, mixing a big bowl of salad with red strawberries and colorful fruits on the table",
        "Pipo tossing the fruit salad in the bowl and offering a strawberry to his friends, everyone laughing at the party"),
    "ep46": (
        "Pipo in a sunny room wiggling his little hands and feet, counting his fingers one by one with a curious smile",
        "Pipo clapping his hands and stomping his feet in a happy rhythm, wiggling his fingers as he counts"),
    "ep48": (
        "Pipo in a sunny garden pointing to his big eyes, then his ears, then his little nose, looking curious and playful",
        "Pipo playing a pointing game, touching his eyes, ears and nose in turn while smiling at the camera"),
    "ep50": (
        "Pipo's family standing together in front of the treehouse: mom, dad and grandma smiling warmly, Pipo in the middle waving",
        "Pipo hugging mom, dad and grandma in turn in front of the treehouse, the whole family laughing together"),
    "ep52": (
        "Pipo in a bright bathroom brushing his teeth with a toothbrush, a cup of water and toothpaste on the sink",
        "Pipo brushing his teeth up and down, then rinsing with water and showing his clean white teeth with a big smile"),
    "ep54": (
        "Pipo's cozy bedroom at night, a warm lamp glowing beside the bed, Pipo in star pajamas holding a storybook under the covers",
        "Pipo reading the storybook under the lamp, then yawning sleepily and snuggling down into the bed"),
    "ep56": (
        "Pipo in his bedroom getting dressed, a blue shirt, brown pants and red shoes laid out on the bed beside him",
        "Pipo hopping as he pulls on his red shoes, then proudly showing his shirt and pants with a spin"),
    "ep58": (
        "Pipo lying in bed with a thermometer and a blanket, a kind doctor in a white coat checking him with a stethoscope, medicine bottle on the nightstand",
        "the doctor giving Pipo a spoonful of medicine, Pipo making a brave face and then smiling, feeling better"),
}


def zh(w):
    return WORD_ZH.get(w.lower(), w)


def make_script(topic):
    """Build the 6-shot script JSON for one story topic."""
    vid = topic["video_id"]
    w = (topic["words"] + ["", "", ""])[:3]
    w0, w1, w2 = w
    z0, z1, z2 = zh(w0), zh(w1), zh(w2)
    sent = topic["sentence"]
    zh_title = topic["theme_zh"]
    en_title = topic["theme_en"]
    s1_en = f"Look! {sent}" if not sent.lower().startswith("look") else sent
    # Full story scene (all 3 words' referents + action); fallback keeps the
    # old color-only wording for any topic not in SCENES.
    scene, scene3 = SCENES.get(
        vid, (f"Pipo discovering {w0} in a sunny forest clearing",
              f"Pipo playing happily with {w0}"))
    return {
        "video_id": vid,
        "theme": {"zh": zh_title, "en": en_title},
        "target_age": "3-6岁",
        "learning_objectives": {"words": [f"{w0} {z0}", f"{w1} {z1}", f"{w2} {z2}"],
                                "sentence": sent, "skill": f"用句型 {sent} 表达"},
        "voiceover_text": {
            "en": [s1_en, f"{w0}! {w1}! {w2}!", sent,
                   f"{w0}. {w1}. {w2}. {sent}", "See you tomorrow! Bye-bye!"],
            "zh_tip": "今天可以跟孩子说：" + sent},
        "subtitle_text": "双语 SRT：英文在上、中文在下；时间轴按实测配音生成",
        "shots": [
            {"id": "S0", "type": "intro_card", "start": 0, "duration": 3,
             "description": f"片头卡：{zh_title}", "english_line": "",
             "chinese": "", "image_prompt": "PIL 卡片：底图 pipo-treehouse.webp，叠加标题文字",
             "music_sfx": "BGM 起，轻快八音盒前奏"},
            {"id": "S1", "type": "ai_clip", "start": 3, "duration": 10,
             "description": f"场景建立镜头：{zh_title}",
             "english_line": s1_en,
             "chinese": f"看！{sent}",
             "image_prompt": f"{CHAR_BLOCK} {scene}, "
                             f"camera slow push-in, keep the full character in frame, "
                             f"never zoom to a face close-up, "
                             f"3D Pixar style, vertical 9:16",
             "music_sfx": "BGM 持续"},
            {"id": "S2", "type": "kenburns_still", "start": 13, "duration": 5,
             "description": "静帧推镜：同一场景的特写",
             "english_line": f"{w0}! {w1}! {w2}!",
             "chinese": f"{z0}！{z1}！{z2}！",
             "image_prompt": f"{CHAR_BLOCK} close-up of Pipo in the same scene: {scene}, 3D Pixar style",
             "music_sfx": "BGM 持续"},
            {"id": "S3", "type": "ai_clip", "start": 18, "duration": 10,
             "description": f"同一场景的延续动作：{zh_title}",
             "english_line": f"{sent}",
             "chinese": f"{sent}",
             "image_prompt": f"{CHAR_BLOCK} {scene3}, "
                             f"camera moves slowly, keep the full character in frame, "
                             f"never zoom to a face close-up, "
                             f"3D Pixar style, vertical 9:16",
             "music_sfx": "BGM 持续"},
            {"id": "S4", "type": "word_cards", "start": 28, "duration": 5,
             "description": "单词卡轮播 + 核心句跟读",
             "english_line": f"{w0}. {w1}. {w2}. {sent}",
             "chinese": f"{z0}。{z1}。{z2}。{sent}",
             "image_prompt": "PIL 单词卡：大字英文 + 中文 + Pipo 小图",
             "music_sfx": "每词一张卡配一声轻“叮”"},
            {"id": "S5", "type": "outro_card", "start": 33, "duration": 5,
             "description": "片尾卡：Pipo 飞吻再见 + 家长提示文字",
             "english_line": "See you tomorrow! Bye-bye!",
             "chinese": "明天见！拜拜！家长提示：今天可以跟孩子说 " + sent,
             "image_prompt": "PIL 片尾卡：底图 pipo-front.webp，叠加 See you tomorrow! + 家长提示",
             "music_sfx": "BGM 渐弱收尾",
             "voiceover_tip_zh": "今天可以跟孩子说：" + sent},
        ],
        "total_duration_planned": 38,
    }


def cmd_prepare():
    q = load_queue()
    prepared = [r for r in q if r["status"] == "prepared"]
    need = 2 - len(prepared)
    if need <= 0:
        print(f"ALREADY PREPARED ({len(prepared)} videos waiting for media):")
        pending = prepared
    else:
        pending = [r for r in q if r["status"] == "pending"][:need]
        if not pending and not prepared:
            print("QUEUE EMPTY: no pending story topics.")
            return
        for topic in pending:
            spec = make_script(topic)
            out = SCRIPTS / f"{topic['video_id']}.json"
            out.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
            topic["status"] = "prepared"
            print(f"PREPARED {topic['video_id']}: {topic['theme_zh']} "
                  f"({topic['theme_en']}) -> {out}")
        save_queue(q)
        pending = prepared + pending
    print("\nMEDIA TASKS FOR THE AGENT (do these next, then run --build):")
    for topic in pending:
        vid = topic["video_id"]
        print(f"\n[{vid}] still (1 image, ref pipo-front.webp): "
              f"{make_script(topic)['shots'][1]['image_prompt'][:220]}...")
        print(f"[{vid}] clip1 = animate the still, gentle motion, keep full "
              f"character in frame, slow push-in only.")
        print(f"[{vid}] clip2 = animate the same still with a different motion "
              f"(play/jump/wave), keep full character in frame.")
    print("\nLimits: max 4 video clips this run (2 per video); "
          "max 4 images. Then run: .venv/bin/python run_daily.py --build")


def cmd_build():
    q = load_queue()
    prepared = [r for r in q if r["status"] == "prepared"]
    if not prepared:
        print("NOTHING PREPARED: run --prepare first.")
        return
    for topic in prepared:
        vid = topic["video_id"]
        r = subprocess.run([str(BASE / ".venv" / "bin" / "python"),
                            str(BASE / "build_video.py"),
                            str(SCRIPTS / f"{vid}.json")],
                           capture_output=True, text=True)
        print(r.stdout[-1500:])
        if r.returncode != 0:
            print(r.stderr[-1000:])
            topic["status"] = "failed"
            print(f"FAILED {vid}")
            continue
        qc = json.loads((BASE / "episodes" / vid / "qc_report.json").read_text())
        ok = all(qc["checks"].values())
        topic["status"] = "done" if ok else "failed"
        print(f"{'DONE' if ok else 'QC FAILED'} {vid}: "
              f"{qc['duration']}s {qc['resolution']} checks={qc['checks']}")
    save_queue(q)


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        cmd_prepare()
    elif "--build" in sys.argv:
        cmd_build()
    else:
        print("usage: run_daily.py --prepare | --build")
