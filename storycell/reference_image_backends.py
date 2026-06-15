from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import re
import shutil

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps, ImageStat

from .models import Character, Shot, StoryPlan


REFERENCE_IMAGE_STYLES = {"cinematic", "anime"}
REFERENCE_IMAGE_BACKENDS = {"prompt-only", "diffusers", "composite-img2img"}


@dataclass(frozen=True)
class ReferenceImageConfig:
    backend: str
    style: str
    model_id: str | None = None
    model_file: Path | None = None
    config_dir: Path | None = None
    output_dir: Path = Path("reference_concepts")
    width: int = 848
    height: int = 480
    steps: int = 28
    guidance_scale: float = 5.5
    seed: int = 42
    device: str = "cuda:0"
    torch_dtype: str = "bfloat16"
    cpu_offload: bool = True
    max_shots: int | None = None
    img2img_strength: float = 0.26
    reuse_reference_dir: Path | None = None


def prepare_reference_images(plan: StoryPlan, config: ReferenceImageConfig) -> dict:
    if config.backend not in REFERENCE_IMAGE_BACKENDS:
        raise ValueError(f"Unsupported reference image backend: {config.backend}")
    if config.style not in REFERENCE_IMAGE_STYLES:
        raise ValueError(f"Unsupported reference image style: {config.style}")
    if not 0.0 <= config.img2img_strength <= 1.0:
        raise ValueError("--img2img-strength must be between 0 and 1")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    prompts = _reference_prompts(plan, config)
    (config.output_dir / "reference_prompts.json").write_text(
        json.dumps(prompts, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if config.backend == "prompt-only":
        manifest = _write_prompt_only_manifest(config, prompts)
    elif config.backend == "diffusers":
        manifest = _generate_with_diffusers(config, prompts)
    else:
        manifest = _generate_with_composite_img2img(plan, config, prompts)
    (config.output_dir / "reference_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def _reference_prompts(plan: StoryPlan, config: ReferenceImageConfig) -> dict:
    shots = plan.shots[: config.max_shots] if config.max_shots is not None else plan.shots
    scenes_by_location: dict[str, list[Shot]] = {}
    for shot in shots:
        scenes_by_location.setdefault(shot.location or "unspecified location", []).append(shot)

    return {
        "title": plan.title,
        "style": config.style,
        "width": config.width,
        "height": config.height,
        "characters": [
            {
                "name": character.name,
                "path": f"characters/{_asset_slug(character.name)}.png",
                "prompt": _character_prompt(character, plan, config.style),
                "negative_prompt": _character_negative_prompt(config.style),
            }
            for character in plan.characters
        ],
        "scenes": [
            {
                "location": location,
                "path": f"scenes/{_asset_slug(location)}.png",
                "prompt": _scene_prompt(location, location_shots[0], plan, config.style),
                "negative_prompt": _reference_negative_prompt(config.style),
                "shot_ids": [shot.id for shot in location_shots],
            }
            for location, location_shots in scenes_by_location.items()
        ],
        "shot_references": [
            {
                "shot_id": shot.id,
                "title": shot.title,
                "location": shot.location,
                "characters": shot.characters,
                "path": f"shot_references/{shot.id}.png",
                "prompt": _shot_prompt(shot, plan, config.style),
                "negative_prompt": _reference_negative_prompt(config.style, shot=shot),
            }
            for shot in shots
        ],
    }


def _character_prompt(character: Character, plan: StoryPlan, style: str) -> str:
    identity = _english_character_identity(character)
    if style == "anime":
        gender_tag = "1girl" if "female" in identity else "1boy"
        return _compact_prompt(
            [
                "masterpiece, best quality",
                gender_tag,
                "solo, one person only, full body character reference, head-to-toe, standing, centered, generous padding",
                "pure white seamless plain background, no text, no extra person",
                _anime_character_tags(character),
            ],
            max_chars=360,
        )
    return _compact_prompt(
        [
            "photorealistic Chinese TV drama full body casting reference",
            identity,
            "solo actor, head-to-toe standing pose, visible face, neutral front three-quarter view",
            "generous padding around the whole body, pure white seamless plain studio background",
            "no room, no corridor, no doors, no floor, no wall texture, no text, no extra person",
        ],
        max_chars=360,
    )


def _scene_prompt(location: str, shot: Shot, plan: StoryPlan, style: str) -> str:
    style_text = _style_positive(style)
    requirements = _reference_scene_requirements(shot)
    if style == "anime":
        return _compact_prompt(
            [
                "anime background art, no humans",
                _anime_scene_tags(shot),
                requirements,
                "detailed interior lighting",
            ],
            max_chars=300,
        )
    return _compact_prompt(
        [
            "photorealistic empty livestream room set" if _has_livestream_context(
                " ".join([shot.location, shot.action, shot.dialogue, shot.continuity, shot.prompt]).lower()
            ) else style_text,
            requirements,
            "clear set geography, no people, cinematic practical lighting, no text",
        ],
        max_chars=320,
    )


def _shot_prompt(shot: Shot, plan: StoryPlan, style: str) -> str:
    style_text = _style_positive(style)
    character_context = _shot_character_context(plan, shot)
    requirements = _reference_scene_requirements(shot)
    cast_count = len(shot.characters)
    cast_lock = _shot_people_policy(shot, cast_count)
    if _has_livestream_context(" ".join([shot.location, shot.action, shot.dialogue, shot.continuity, shot.prompt]).lower()):
        if style == "anime":
            return _compact_prompt(
                [
                    style_text,
                    "1girl, visible face, upper body" if cast_count <= 1 else "2girls, visible faces, upper body",
                    "young female streamer sitting at desk in front of viewer",
                    "ring light behind her, microphone on desk, laptop, colored rounded UI bars and dots only, no letters, no numbers, modern livestream room",
                    "surprised expression, medium shot, cinematic composition",
                ],
                max_chars=360,
            )
        action_summary = _livestream_action_summary(shot)
        return _compact_prompt(
            [
                action_summary,
                cast_lock,
                requirements,
                character_context,
                style_text,
                "finished keyframe, medium shot, no TV broadcast studio",
            ],
            max_chars=360,
        )
    else:
        action_summary = _generic_action_summary(shot)
    return _compact_prompt(
        [
            style_text,
            "finished keyframe reference for image to video",
            "medium-wide cinematic staging, background and key props remain visible, no close-up portrait, no giant face, no character poster, no readable text or signage",
            requirements,
            cast_lock,
            action_summary,
            character_context,
            "clear readable silhouettes, coherent hands and faces",
            "not a storyboard",
        ]
    )


def _shot_people_policy(shot: Shot, cast_count: int) -> str:
    if cast_count <= 0:
        return "no visible people"
    if _is_atmospheric_reference_shot(shot):
        return "no close-up actors; if any person appears, only one tiny distant seated student silhouette, environment fills the frame"
    return (
        f"exactly {cast_count} visible actor{'s' if cast_count != 1 else ''}, "
        "medium or wide shot, characters occupy less than 45 percent of frame height"
    )


def _shot_character_context(plan: StoryPlan, shot: Shot) -> str:
    by_name = {character.name: character for character in plan.characters}
    fragments = []
    for name in shot.characters:
        character = by_name.get(name)
        if character is None:
            continue
        fragments.append(_english_character_identity(character))
    if not fragments:
        return ""
    return "Character identity: " + "; ".join(fragments) + "."


def _style_positive(style: str) -> str:
    if style == "anime":
        return (
            "masterpiece, best quality, anime screencap, Japanese anime style, polished linework, detailed background"
        )
    return (
        "photorealistic modern Chinese TV drama still, realistic actors, live-action set, real camera optics, cinematic lighting"
    )


def _reference_scene_requirements(shot: Shot) -> str:
    text = " ".join([shot.location, shot.action, shot.dialogue, shot.continuity, shot.prompt]).lower()
    requirements = []
    if _has_livestream_context(text):
        return (
            "small influencer livestream room, streaming desk close-up, vertical smartphone on tripod, bright ring light, "
            "desktop microphone, laptop, LED comment screen with colored rounded bars and dots only, no letters, no numbers, modern apartment streaming setup"
        )
    if any(key in text for key in ["病床", "hospital", "sickbed"]):
        requirements.append("Must show hospital bed, pillow, blanket, monitor or medical set dressing")
    if any(key in text for key in ["法院", "法庭", "courtroom"]):
        requirements.append("Must show courtroom bench, witness/defendant area, formal courtroom architecture")
    if any(key in text for key in ["车祸", "出租车", "traffic accident", "crash"]):
        requirements.append("Must show road/intersection accident cues, vehicle, wet asphalt or emergency context if mentioned")
    if any(key in text for key in ["木门", "door", "当铺", "pawnshop"]):
        requirements.append("Must show old wooden door/storefront or pawnshop geometry if mentioned")
    if _has_school_classroom_context(text):
        requirements.append("Must show modern Chinese high-school classroom, rows of desks, blackboard, homework papers, rainy window, humid late-afternoon mood")
    if any(key in text for key in ["走廊", "门口", "corridor", "doorway", "背影", "年级第一"]):
        requirements.append("Must show high-school classroom doorway or corridor, rainy daylight, a tall passing student silhouette if the shot mentions the top student")
    if any(key in text for key in ["笔记", "答案", "题型", "资料", "homework", "notes"]):
        requirements.append("Must show notebooks, answer sheets, chemistry homework papers, pens and a classroom desk clearly")
    if any(key in text for key in ["奶茶", "公交", "商城", "杂货店", "甜品", "milk tea", "bus", "mall"]):
        requirements.append("Must show after-school city outing cues: milk tea cups, bus window or mall shop shelves as mentioned")
    if any(key in text for key in ["网吧", "耳机", "steam", "电脑", "internet cafe", "headphones"]):
        requirements.append("Must show internet cafe computers, headphones, dark monitor glow, dessert/snack props")
    if any(key in text for key in ["巷子", "小巷", "迷路", "近路", "alley"]):
        requirements.append("Must show rainy winding alley, wet pavement, narrow walls, two schoolbags if the girls are visible")
    if any(key in text for key in ["冰柜", "货架", "扫码", "小店", "freezer", "shelf"]):
        requirements.append("Must show small street shop interior, freezer cabinet, shelves, plastic bags or phone payment if mentioned")
    if not requirements:
        requirements.append("Must show the main physical story action and all key props clearly")
    return " ".join(requirement + "." for requirement in requirements)


def _compact_prompt(parts: list[str], *, max_chars: int = 520) -> str:
    prompt = ". ".join(part.strip(" .") for part in parts if part and part.strip())
    prompt = re.sub(r"\s+", " ", prompt).strip()
    if len(prompt) <= max_chars:
        return prompt
    return prompt[:max_chars].rsplit(" ", 1)[0]


def _english_character_identity(character: Character) -> str:
    text = " ".join([character.name, character.age, character.appearance, character.wardrobe, character.behavior]).lower()
    if any(key in text for key in ["江知寒", "男生", "少年", "father", "父亲", "爸爸", "male"]):
        gender = "male"
    elif any(key in text for key in ["女", "女生", "girl", "woman", "female", "主播", "网红", "林晚", "许晴", "洛欢", "谷雨", "蒋音美", "阿姨", "妈妈"]):
        gender = "female"
    else:
        gender = "male"
    if any(key in text for key in ["teenage", "high-school", "高中", "高一", "student", "校服", "校裤"]):
        age = "teenage high-school"
    elif any(key in text for key in ["年轻", "young"]):
        age = "young adult"
    else:
        age = "middle aged"
    if any(key in text for key in ["老人", "old", "elder"]):
        age = "older adult"
    if any(key in text for key in ["校服", "校裤", "school", "student"]):
        wardrobe = "modern Chinese high-school uniform or simple schoolwear, schoolbag"
    elif any(key in text for key in ["白衬衫", "white shirt"]):
        wardrobe = "white shirt and dark school trousers"
    else:
        wardrobe = "dark low saturation casual coat" if any(key in text for key in ["深色", "dark"]) else "light contemporary casual jacket"
    expression = "restrained tense expression" if any(key in text for key in ["压抑", "克制", "restrained"]) else "direct emotional expression"
    return f"{age} {gender} Chinese actor, {wardrobe}, {expression}"


def _livestream_action_summary(shot: Shot) -> str:
    if len(shot.characters) >= 2:
        return "two young Chinese female livestreamers visible at a streaming desk, arguing, vertical phone tripod and ring light in foreground"
    return "one young Chinese female streamer visible at a streaming desk, vertical phone tripod in front, ring light beside her"


def _generic_action_summary(shot: Shot) -> str:
    text = " ".join([shot.action, shot.dialogue, shot.location]).lower()
    if any(key in text for key in ["病床", "hospital", "sickbed"]):
        return "patient hospital bed scene, emotional reaction, visible medical props"
    if any(key in text for key in ["法院", "courtroom"]):
        return "courtroom confrontation, formal bench and witness area"
    if any(key in text for key in ["车祸", "crash", "traffic"]):
        return "traffic accident scene, damaged car, road emergency mood"
    if _has_school_classroom_context(text):
        return "rainy high-school self-study scene, desks full of homework, teen girls reacting and joking"
    if any(key in text for key in ["走廊", "门口", "背影", "年级第一"]):
        return "high-school doorway moment, tall student silhouette passing, sleepy girl reacting from desk"
    if any(key in text for key in ["奶茶", "公交", "商城", "杂货店"]):
        return "after-school outing montage with milk tea, bus window, mall shop shelves"
    if any(key in text for key in ["网吧", "耳机", "steam", "电脑"]):
        return "internet cafe hangout, teen girls at computers with headphones and snacks"
    if any(key in text for key in ["巷子", "小巷", "迷路", "近路"]):
        return "rainy alley lost moment, two schoolgirls with bags in narrow wet lanes"
    if any(key in text for key in ["冰柜", "货架", "扫码", "小店", "江知寒"]):
        return "small street shop scene, freezer cabinet, shelves, payment phone, quiet tall schoolboy"
    return "dramatic confrontation from the source scene, visible key props and location"


def _reference_negative_prompt(style: str, *, shot: Shot | None = None) -> str:
    negatives = [
        "low quality",
        "rough sketch",
        "storyboard",
        "simple cartoon",
        "flat vector art",
        "children drawing",
        "deformed hands",
        "deformed face",
        "extra fingers",
        "missing fingers",
        "duplicate person",
        "extra person",
        "multiple people",
        "multiple poses",
        "multiple views",
        "character sheet",
        "turnaround sheet",
        "headshot",
        "bust portrait",
        "upper body only",
        "cropped body",
        "large face close-up",
        "portrait poster",
        "giant head",
        "cropped face",
        "side view",
        "back view",
        "unrelated bystander",
        "crowd",
        "text",
        "readable text",
        "letters",
        "numbers",
        "Chinese text",
        "English text",
        "fake UI text",
        "fake text",
        "signboard text",
        "subtitles",
        "caption",
        "watermark",
        "logo",
        "news studio",
        "TV broadcast studio",
        "television presenter",
        "man on monitor",
        "person displayed on screen",
        "large cinema screen",
        "outdoor street",
        "phone screen view",
        "giant phone frame",
        "first person camera view",
        "ancient costume",
        "period drama",
        "robe",
        "kimono",
        "bad anatomy",
        "blur",
        "overexposed",
        "underexposed",
    ]
    if style == "cinematic":
        negatives.extend(["anime", "manga", "comic", "illustration", "CG render", "plastic skin"])
    else:
        negatives.extend(
            [
                "photorealistic",
                "live action",
                "3d render",
                "western comic style",
                "lowres",
                "bad hands",
                "bad fingers",
                "extra arms",
                "extra legs",
                "worst quality",
            ]
        )
    if shot is not None and _has_livestream_context(" ".join([shot.location, shot.action, shot.dialogue, shot.continuity, shot.prompt]).lower()):
        negatives.extend(
            [
                "bedroom",
                "hotel room",
                "hallway",
                "wooden door close-up",
                "generic living room",
                "plain wall",
                "missing ring light",
                "missing camera tripod",
                "missing comment screen",
                "news studio",
                "broadcast television set",
                "person on monitor",
                "male presenter on screen",
            ]
        )
    if shot is not None and _is_atmospheric_reference_shot(shot):
        negatives.extend(["foreground actor", "close-up actor", "large character", "center portrait"])
    return ", ".join(dict.fromkeys(negatives))


def _character_negative_prompt(style: str) -> str:
    additions = [
        "two people",
        "second person",
        "duplicate character",
        "extra character",
        "background scene",
        "detailed background",
        "classroom",
        "corridor",
        "door",
        "window",
        "wall",
        "floor",
        "desk",
        "chair",
        "street",
        "shop",
        "room",
        "environment",
        "cast shadow on floor",
        "contact shadow",
    ]
    base = [part.strip() for part in _reference_negative_prompt(style).split(",") if part.strip()]
    return ", ".join(dict.fromkeys([*additions, *base]))


def _anime_character_tags(character: Character) -> str:
    identity = _english_character_identity(character)
    if "female" in identity:
        hair = "black student bob haircut or long black hair"
        if "high-school" in identity or "schoolwear" in identity:
            outfit = "teenage Chinese schoolgirl, white school blouse, navy pleated skirt or dark school trousers, schoolbag"
        else:
            outfit = "light sweater, casual jacket"
    else:
        hair = "short black hair"
        if "high-school" in identity or "schoolwear" in identity or "white shirt" in identity:
            outfit = "tall slim teenage Chinese schoolboy, white school shirt, dark school trousers, schoolbag"
        else:
            outfit = "dark casual jacket"
    if "high-school" in identity or "schoolwear" in identity:
        pass
    elif "white shirt" in identity:
        outfit = "white shirt, dark school trousers"
    expression = "serious expression" if "restrained" in identity else "emotional expression"
    return f"{hair}, {outfit}, {expression}, modern Chinese drama character"


def _anime_scene_tags(shot: Shot) -> str:
    text = " ".join([shot.location, shot.action, shot.dialogue, shot.continuity, shot.prompt]).lower()
    if _has_livestream_context(text):
        return "anime livestream room, streamer desk, ring light, vertical smartphone tripod, desktop microphone, laptop, colored rounded UI bars and dots only, no text"
    if any(key in text for key in ["病床", "hospital", "sickbed"]):
        return "anime hospital room, hospital bed, medical monitor"
    if any(key in text for key in ["法院", "courtroom"]):
        return "anime courtroom, judge bench, formal interior"
    if _has_school_classroom_context(text):
        return "anime modern Chinese high school classroom, rainy window, desks, blackboard, homework papers"
    if any(key in text for key in ["走廊", "门口", "背影", "年级第一"]):
        return "anime high school corridor doorway, rainy afternoon light, tall student back silhouette"
    if any(key in text for key in ["商城", "杂货店", "奶茶", "公交"]):
        return "anime after-school city mall, milk tea shop, bus window, Japanese goods shop shelves"
    if any(key in text for key in ["网吧", "耳机", "电脑", "steam"]):
        return "anime internet cafe, rows of computers, headphones, monitor glow, snacks"
    if any(key in text for key in ["巷子", "小巷", "迷路", "近路"]):
        return "anime rainy winding alley, wet pavement, narrow walls, moody city rain"
    if any(key in text for key in ["冰柜", "货架", "扫码", "小店"]):
        return "anime small street shop interior, freezer cabinet, shelves, rainy storefront"
    return "anime modern drama interior, key props, detailed background"


def _reference_text(shot: Shot) -> str:
    return " ".join([shot.title, shot.location, shot.action, shot.dialogue, shot.continuity, shot.prompt]).lower()


def _is_atmospheric_reference_shot(shot: Shot) -> bool:
    text = _reference_text(shot)
    if any(key in text for key in ["化学答案", "开口说话", "手机信息", "江知寒", "冰柜", "网吧", "迷路", "扫码"]):
        return False
    if "八月末的午后" in text and ("镜头1" in shot.title or "source beat: 八月末的午后" in text):
        return True
    if "镜头建立" in text and any(key in text for key in ["雨声", "闷热", "教室空间", "课桌试卷", "环境氛围"]):
        return True
    return False


def _is_classroom_reference_shot(shot: Shot) -> bool:
    text = _reference_text(shot)
    return _has_school_classroom_context(text) or any(key in text for key in ["教室", "自习", "课桌", "作业", "化学"])


def _is_alley_reference_shot(shot: Shot) -> bool:
    text = _reference_text(shot)
    return any(key in text for key in ["巷子", "小巷", "近路", "迷路", "alley"])


def _is_shop_reference_shot(shot: Shot) -> bool:
    text = _reference_text(shot)
    return any(key in text for key in ["小店", "冰柜", "货架", "扫码", "江知寒", "freezer", "shelf"])


def _has_school_classroom_context(text: str) -> bool:
    return any(key in text for key in ["教室", "自习", "课桌", "黑板", "作业", "化学", "答案", "classroom", "homework"])


def _has_livestream_context(text: str) -> bool:
    return any(
        key in text
        for key in [
            "直播间", "公开视频", "直播桌", "补光灯", "手机支架", "主播", "网红", "弹幕",
            "评论区", "热搜", "录屏", "后台数据", "麦克风", "摄像头", "营销号",
            "livestream", "live stream", "streaming studio", "ring light", "comment feed",
            "viewer comments", "hot search", "recording screen",
        ]
    )


def _write_prompt_only_manifest(config: ReferenceImageConfig, prompts: dict) -> dict:
    _write_prompt_placeholder_manifests(config.output_dir, prompts)
    return {
        "backend": config.backend,
        "style": config.style,
        "model_id": config.model_id,
        "output_dir": str(config.output_dir),
        "status": "prompts_written",
        "character_count": len(prompts["characters"]),
        "scene_count": len(prompts["scenes"]),
        "shot_reference_count": len(prompts["shot_references"]),
        "characters": prompts["characters"],
        "scene_references": prompts["scenes"],
        "shot_references": prompts["shot_references"],
    }


def _write_prompt_placeholder_manifests(output_dir: Path, prompts: dict) -> None:
    (output_dir / "characters").mkdir(parents=True, exist_ok=True)
    (output_dir / "scenes").mkdir(parents=True, exist_ok=True)
    (output_dir / "shot_references").mkdir(parents=True, exist_ok=True)
    _write_character_manifest(output_dir / "characters", prompts["characters"])
    _write_scene_manifest(output_dir / "scenes", prompts["scenes"])
    _write_shot_manifest(output_dir / "shot_references", prompts["shot_references"])


def _generate_with_diffusers(config: ReferenceImageConfig, prompts: dict) -> dict:
    if not config.model_id and config.model_file is None:
        raise ValueError("--reference-model-id or --reference-model-file is required for --reference-backend diffusers")
    pipe = _load_diffusers_text_to_image_pipeline(config)
    items = []
    for group_name, prompt_items in [
        ("characters", prompts["characters"]),
        ("scenes", prompts["scenes"]),
        ("shot_references", prompts["shot_references"]),
    ]:
        group_dir = config.output_dir / group_name
        group_dir.mkdir(parents=True, exist_ok=True)
        for index, item in enumerate(prompt_items):
            output_path = config.output_dir / item["path"]
            output_path.parent.mkdir(parents=True, exist_ok=True)
            image = _generate_diffusers_image(pipe, config, item["prompt"], item["negative_prompt"], index)
            image.convert("RGB").save(output_path)
            if output_path.stat().st_size <= 0:
                raise RuntimeError(f"Generated empty reference image: {output_path}")
            result_item = dict(item)
            result_item["source"] = "diffusers"
            items.append((group_name, result_item))

    characters = [item for group, item in items if group == "characters"]
    scenes = [item for group, item in items if group == "scenes"]
    shots = [item for group, item in items if group == "shot_references"]
    _write_character_manifest(config.output_dir / "characters", characters)
    _write_scene_manifest(config.output_dir / "scenes", scenes)
    _write_shot_manifest(config.output_dir / "shot_references", shots)
    return {
        "backend": config.backend,
        "style": config.style,
        "model_id": config.model_id,
        "model_file": str(config.model_file) if config.model_file is not None else None,
        "config_dir": str(config.config_dir) if config.config_dir is not None else None,
        "output_dir": str(config.output_dir),
        "status": "images_generated",
        "character_count": len(characters),
        "scene_count": len(scenes),
        "shot_reference_count": len(shots),
        "characters": characters,
        "scene_references": scenes,
        "shot_references": shots,
    }


def _generate_with_composite_img2img(plan: StoryPlan, config: ReferenceImageConfig, prompts: dict) -> dict:
    reusable = _load_reusable_reference_assets(config.reuse_reference_dir)
    pipe = None
    items = []
    text_index = 0
    for group_name, prompt_items in [
        ("characters", prompts["characters"]),
        ("scenes", prompts["scenes"]),
    ]:
        group_dir = config.output_dir / group_name
        group_dir.mkdir(parents=True, exist_ok=True)
        for item in prompt_items:
            output_path = config.output_dir / item["path"]
            output_path.parent.mkdir(parents=True, exist_ok=True)
            reusable_path = _match_reusable_reference(group_name, item, reusable)
            if reusable_path is not None:
                _copy_reference_image(reusable_path, output_path)
                source = "reused"
                external_path = str(reusable_path)
            else:
                if not config.model_id and config.model_file is None:
                    raise ValueError(
                        "--reference-model-id or --reference-model-file is required for composite-img2img "
                        "when character or scene references are not fully reusable"
                    )
                if pipe is None:
                    pipe = _load_diffusers_text_to_image_pipeline(config)
                image = _generate_diffusers_image(pipe, config, item["prompt"], item["negative_prompt"], text_index)
                image.convert("RGB").save(output_path)
                source = "diffusers"
                external_path = ""
                text_index += 1
            if output_path.stat().st_size <= 0:
                raise RuntimeError(f"Generated empty reference image: {output_path}")
            result_item = dict(item)
            result_item["source"] = source
            if external_path:
                result_item["external_path"] = external_path
            items.append((group_name, result_item))

    characters = [item for group, item in items if group == "characters"]
    scenes = [item for group, item in items if group == "scenes"]
    character_paths = {item["name"]: config.output_dir / item["path"] for item in characters}
    scene_paths = {item["location"]: config.output_dir / item["path"] for item in scenes}
    shot_lookup = {shot.id: shot for shot in plan.shots}
    layout_dir = config.output_dir / "composite_layouts"
    shot_dir = config.output_dir / "shot_references"
    layout_dir.mkdir(parents=True, exist_ok=True)
    shot_dir.mkdir(parents=True, exist_ok=True)

    if config.img2img_strength > 0:
        if not config.model_id and config.model_file is None:
            raise ValueError("--reference-model-id or --reference-model-file is required when --img2img-strength is greater than 0")
        if pipe is None:
            pipe = _load_diffusers_text_to_image_pipeline(config)
        img2img_pipe = _load_diffusers_image_to_image_pipeline(config, pipe)
    else:
        img2img_pipe = None
    shots = []
    for index, item in enumerate(prompts["shot_references"]):
        shot = shot_lookup[item["shot_id"]]
        composite = _compose_shot_reference_image(
            plan=plan,
            shot=shot,
            config=config,
            character_paths=character_paths,
            scene_paths=scene_paths,
        )
        layout_path = layout_dir / f"{shot.id}.png"
        composite.save(layout_path)
        output_path = config.output_dir / item["path"]
        if img2img_pipe is None:
            final_image = composite
            source = "composite"
        else:
            final_image = _generate_diffusers_img2img(
                img2img_pipe,
                config,
                _img2img_shot_prompt(item["prompt"], config.style),
                _img2img_negative_prompt(item["negative_prompt"]),
                composite,
                index,
            )
            source = "composite-img2img"
        final_image.convert("RGB").save(output_path)
        if output_path.stat().st_size <= 0:
            raise RuntimeError(f"Generated empty reference image: {output_path}")
        result_item = dict(item)
        result_item.update(
            {
                "source": source,
                "composite_layout_path": str(layout_path.relative_to(config.output_dir)),
                "scene_reference_path": _relative_reference_path(config.output_dir, _scene_path_for_shot(shot, scene_paths)),
                "character_reference_paths": [
                    _relative_reference_path(config.output_dir, character_paths[name])
                    for name in shot.characters
                    if name in character_paths
                ],
                "uses_generated_character_composites": True,
                "img2img_strength": config.img2img_strength if img2img_pipe is not None else 0.0,
            }
        )
        shots.append(result_item)

    _write_character_manifest(config.output_dir / "characters", characters)
    _write_scene_manifest(config.output_dir / "scenes", scenes)
    _write_shot_manifest(config.output_dir / "shot_references", shots)
    return {
        "backend": config.backend,
        "style": config.style,
        "model_id": config.model_id,
        "model_file": str(config.model_file) if config.model_file is not None else None,
        "config_dir": str(config.config_dir) if config.config_dir is not None else None,
        "output_dir": str(config.output_dir),
        "status": "images_generated",
        "reference_method": "generated_character_and_scene_references_composited_then_img2img_refined",
        "img2img_strength": config.img2img_strength,
        "reuse_reference_dir": str(config.reuse_reference_dir) if config.reuse_reference_dir is not None else None,
        "character_count": len(characters),
        "reused_character_count": sum(1 for item in characters if item.get("source") == "reused"),
        "scene_count": len(scenes),
        "reused_scene_count": sum(1 for item in scenes if item.get("source") == "reused"),
        "shot_reference_count": len(shots),
        "characters": characters,
        "scene_references": scenes,
        "shot_references": shots,
    }


def _load_diffusers_text_to_image_pipeline(config: ReferenceImageConfig):
    import torch
    from diffusers import AutoPipelineForText2Image, StableDiffusionXLPipeline

    dtype = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }.get(config.torch_dtype.lower())
    if dtype is None:
        raise ValueError(f"Unsupported torch dtype: {config.torch_dtype}")

    if config.model_file is not None:
        if not config.model_file.exists():
            raise FileNotFoundError(f"Reference image model file does not exist: {config.model_file}")
        kwargs = {"torch_dtype": dtype, "local_files_only": True}
        if config.config_dir is not None:
            if not config.config_dir.exists():
                raise FileNotFoundError(f"Reference image config directory does not exist: {config.config_dir}")
            kwargs["config"] = str(config.config_dir)
        pipe = StableDiffusionXLPipeline.from_single_file(str(config.model_file), **kwargs)
    else:
        if config.model_id is None:
            raise ValueError("model_id is required when model_file is not provided")
        pipe = AutoPipelineForText2Image.from_pretrained(config.model_id, torch_dtype=dtype)
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    if config.cpu_offload and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(config.device)
    return pipe


def _load_reusable_reference_assets(reference_dir: Path | None) -> dict[str, dict[str, Path]]:
    if reference_dir is None:
        return {"characters": {}, "scenes": {}}
    reference_dir = Path(reference_dir)
    if not reference_dir.exists():
        raise FileNotFoundError(f"Reusable reference directory does not exist: {reference_dir}")
    if not reference_dir.is_dir():
        raise NotADirectoryError(f"Reusable reference path is not a directory: {reference_dir}")

    references = {
        "characters": _load_reusable_named_images(reference_dir, "characters", "character_manifest.json", "characters", "name"),
        "scenes": _load_reusable_named_images(reference_dir, "scenes", "scene_manifest.json", "scene_references", "location"),
    }
    generic_manifest = reference_dir / "reference_manifest.json"
    if generic_manifest.exists():
        data = json.loads(generic_manifest.read_text(encoding="utf-8"))
        for item in data.get("characters", []):
            _add_reusable_manifest_item(references["characters"], generic_manifest, item, item.get("name"))
        for item in data.get("scene_references", []):
            _add_reusable_manifest_item(references["scenes"], generic_manifest, item, item.get("location"))
    return references


def _load_reusable_named_images(
    reference_dir: Path,
    subdir: str,
    manifest_name: str,
    item_key: str,
    name_key: str,
) -> dict[str, Path]:
    directory = reference_dir / subdir
    references: dict[str, Path] = {}
    manifest_path = directory / manifest_name
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in data.get(item_key, []):
            _add_reusable_manifest_item(references, manifest_path, item, item.get(name_key) or item.get("name") or item.get("location"))
    if directory.exists():
        for path in sorted(directory.glob("**/*")):
            if path.is_file() and _is_supported_image(path):
                references.setdefault(_reference_key(path.stem), path)
    return references


def _add_reusable_manifest_item(references: dict[str, Path], manifest_path: Path, item: dict, name: object) -> None:
    name_value = str(name or "").strip()
    path_value = item.get("path")
    if not name_value or not path_value:
        return
    path = _resolve_reference_manifest_path(manifest_path, str(path_value))
    if path.exists() and _is_supported_image(path):
        references[_reference_key(name_value)] = path


def _match_reusable_reference(group_name: str, item: dict, reusable: dict[str, dict[str, Path]]) -> Path | None:
    if group_name == "characters":
        key = _reference_key(item.get("name", ""))
        references = reusable.get("characters", {})
    elif group_name == "scenes":
        key = _reference_key(item.get("location", ""))
        references = reusable.get("scenes", {})
    else:
        return None
    if not key or not references:
        return None
    if key in references:
        return references[key]
    for reference_key, path in references.items():
        if key in reference_key or reference_key in key:
            return path
    return None


def _copy_reference_image(source_path: Path, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        image = Image.open(source_path).convert("RGB")
    except OSError as exc:
        raise RuntimeError(f"Could not open reusable reference image: {source_path}") from exc
    image.save(target_path)


def _resolve_reference_manifest_path(manifest_path: Path, path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    parent_candidate = manifest_path.parent / path
    if parent_candidate.exists():
        return parent_candidate
    if path.parts and path.parts[0] == manifest_path.parent.name:
        sibling_candidate = manifest_path.parent.parent / path
        if sibling_candidate.exists():
            return sibling_candidate
    return parent_candidate


def _reference_key(value: object) -> str:
    return re.sub(r"[\W_]+", "", str(value or ""), flags=re.UNICODE).lower()


def _is_supported_image(path: Path) -> bool:
    return path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}


def _load_diffusers_image_to_image_pipeline(config: ReferenceImageConfig, text_pipe):
    from diffusers import AutoPipelineForImage2Image, StableDiffusionXLImg2ImgPipeline

    if hasattr(AutoPipelineForImage2Image, "from_pipe"):
        pipe = AutoPipelineForImage2Image.from_pipe(text_pipe)
    elif hasattr(StableDiffusionXLImg2ImgPipeline, "from_pipe"):
        pipe = StableDiffusionXLImg2ImgPipeline.from_pipe(text_pipe)
    elif config.model_file is not None:
        pipe = StableDiffusionXLImg2ImgPipeline.from_single_file(
            str(config.model_file),
            torch_dtype=getattr(text_pipe, "dtype", None),
            local_files_only=True,
            config=str(config.config_dir) if config.config_dir is not None else None,
        )
    elif config.model_id is not None:
        pipe = AutoPipelineForImage2Image.from_pretrained(config.model_id, torch_dtype=getattr(text_pipe, "dtype", None))
    else:
        raise ValueError("Could not construct image-to-image pipeline")

    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    if config.cpu_offload and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(config.device)
    return pipe


def _generate_diffusers_image(pipe, config: ReferenceImageConfig, prompt: str, negative_prompt: str, index: int):
    import torch

    generator_device = config.device if str(config.device).startswith("cuda") and torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=generator_device).manual_seed(config.seed + index * 9973)
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=config.width,
        height=config.height,
        num_inference_steps=config.steps,
        guidance_scale=config.guidance_scale,
        generator=generator,
    )
    return result.images[0]


def _generate_diffusers_img2img(
    pipe,
    config: ReferenceImageConfig,
    prompt: str,
    negative_prompt: str,
    image: Image.Image,
    index: int,
):
    import torch

    generator_device = config.device if str(config.device).startswith("cuda") and torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=generator_device).manual_seed(config.seed + 100000 + index * 9973)
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=image.convert("RGB"),
        strength=config.img2img_strength,
        width=config.width,
        height=config.height,
        num_inference_steps=config.steps,
        guidance_scale=config.guidance_scale,
        generator=generator,
    )
    return result.images[0]


def _img2img_shot_prompt(prompt: str, style: str) -> str:
    continuity_lock = (
        "Preserve supplied faces, wardrobe, cast count, props, and medium-wide layout; "
        "keep characters small enough for the setting and blend into one finished keyframe."
    )
    if style == "anime":
        return _compact_prompt(
            [
                "Japanese anime screencap, polished TV anime finish",
                prompt,
                continuity_lock,
            ],
            max_chars=380,
        )
    return _compact_prompt(
        [
            "photorealistic Chinese TV drama still",
            prompt,
            continuity_lock,
        ],
        max_chars=380,
    )


def _img2img_negative_prompt(negative_prompt: str) -> str:
    additions = [
        "different face",
        "changed identity",
        "changed outfit",
        "new hair color",
        "replaced actor",
        "wrong number of people",
        "floating cutout",
        "collage look",
        "paper doll",
        "visible pasted edge",
        "readable letters",
        "readable numbers",
        "fake text",
        "UI text",
    ]
    return ", ".join(dict.fromkeys([part.strip() for part in negative_prompt.split(",") if part.strip()] + additions))


def _compose_shot_reference_image(
    *,
    plan: StoryPlan,
    shot: Shot,
    config: ReferenceImageConfig,
    character_paths: dict[str, Path],
    scene_paths: dict[str, Path],
) -> Image.Image:
    scene_path = _scene_path_for_shot(shot, scene_paths)
    if scene_path is not None and scene_path.exists():
        canvas = _resize_cover(Image.open(scene_path), config.width, config.height).convert("RGBA")
    else:
        canvas = _fallback_scene_canvas(config, shot).convert("RGBA")

    text = " ".join([shot.location, shot.action, shot.dialogue, shot.continuity, shot.prompt]).lower()
    is_livestream = _has_livestream_context(text)
    if is_livestream:
        _draw_livestream_background(canvas, config.style)

    characters = [] if _is_atmospheric_reference_shot(shot) else _characters_for_shot(plan, shot)
    layout_boxes = (
        _livestream_character_layout_boxes(len(characters), config.width, config.height)
        if is_livestream
        else _character_layout_boxes(len(characters), config.width, config.height, shot=shot)
    )
    for index, character in enumerate(characters):
        path = character_paths.get(character.name)
        if path is None or not path.exists():
            continue
        subject = _extract_character_subject(Image.open(path), config.style)
        target_box = layout_boxes[index]
        fitted = _fit_subject_to_box(subject, target_box)
        x = target_box[0] + (target_box[2] - target_box[0] - fitted.width) // 2
        y = target_box[3] - fitted.height
        _paste_subject_with_shadow(canvas, fitted, x, y)

    if is_livestream:
        _draw_livestream_foreground(canvas, config.style, cast_count=len(characters))
    else:
        _draw_generic_foreground(canvas, config.style)
    return canvas.convert("RGB")


def _scene_path_for_shot(shot: Shot, scene_paths: dict[str, Path]) -> Path | None:
    if shot.location in scene_paths:
        return scene_paths[shot.location]
    key = _asset_slug(shot.location)
    for location, path in scene_paths.items():
        if _asset_slug(location) == key:
            return path
    return next(iter(scene_paths.values()), None)


def _relative_reference_path(output_dir: Path, path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return str(path.relative_to(output_dir))
    except ValueError:
        return str(path)


def _characters_for_shot(plan: StoryPlan, shot: Shot) -> list[Character]:
    by_name = {character.name: character for character in plan.characters}
    return [by_name[name] for name in shot.characters if name in by_name]


def _resize_cover(image: Image.Image, width: int, height: int) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.fit(image, (width, height), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))


def _fallback_scene_canvas(config: ReferenceImageConfig, shot: Shot) -> Image.Image:
    image = Image.new("RGB", (config.width, config.height), (36, 39, 42) if config.style == "cinematic" else (215, 224, 235))
    draw = ImageDraw.Draw(image, "RGBA")
    w, h = image.size
    for y in range(h):
        ratio = y / max(1, h - 1)
        if config.style == "anime":
            color = (205 - int(ratio * 25), 218 - int(ratio * 32), 232 - int(ratio * 36), 255)
        else:
            color = (28 + int(ratio * 18), 31 + int(ratio * 18), 34 + int(ratio * 16), 255)
        draw.line([(0, y), (w, y)], fill=color)
    text = " ".join([shot.location, shot.action, shot.prompt]).lower()
    if _has_livestream_context(text):
        _draw_livestream_background(image.convert("RGBA"), config.style)
    return image


def _extract_character_subject(image: Image.Image, style: str) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGB")
    background = _average_corner_color(image)
    bg = Image.new("RGB", image.size, background)
    diff = ImageChops.difference(image, bg)
    mask = diff.convert("L").filter(ImageFilter.GaussianBlur(1.0))
    threshold = 9 if style == "anime" else 12
    mask = mask.point(lambda value: 255 if value > threshold else 0)
    mask = mask.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(1.2))
    bbox = mask.getbbox()
    image_area = image.width * image.height
    if bbox is None or _bbox_area(bbox) < image_area * 0.04 or _bbox_area(bbox) > image_area * 0.86:
        grabcut_mask = _grabcut_character_mask(image)
        if grabcut_mask is not None:
            mask = grabcut_mask
            bbox = mask.getbbox()
    if bbox is None or _bbox_area(bbox) < image_area * 0.04:
        mask = Image.new("L", image.size, 255)
        bbox = image.getbbox() or (0, 0, image.width, image.height)

    bbox = _select_primary_subject_bbox(mask, bbox, image.size)
    bbox = _pad_bbox(bbox, image.size, 12)
    rgba = image.convert("RGBA")
    rgba.putalpha(mask)
    return rgba.crop(bbox)


def _grabcut_character_mask(image: Image.Image) -> Image.Image | None:
    try:
        import cv2
        import numpy as np
    except Exception:
        return None

    rgb = np.array(image.convert("RGB"))
    height, width = rgb.shape[:2]
    rect_margin_x = max(4, int(width * 0.08))
    rect_margin_y = max(4, int(height * 0.03))
    rect = (
        rect_margin_x,
        rect_margin_y,
        max(1, width - rect_margin_x * 2),
        max(1, height - rect_margin_y * 2),
    )
    mask = np.zeros((height, width), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(rgb, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
    except Exception:
        return None
    foreground = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype("uint8")
    kernel = np.ones((5, 5), np.uint8)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel)
    pil_mask = Image.fromarray(foreground, mode="L").filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(1.0))
    bbox = pil_mask.getbbox()
    if bbox is None:
        return None
    area = _bbox_area(bbox)
    image_area = width * height
    if area < image_area * 0.04 or area > image_area * 0.82:
        return None
    return pil_mask


def _average_corner_color(image: Image.Image) -> tuple[int, int, int]:
    width, height = image.size
    crop_w = max(8, width // 12)
    crop_h = max(8, height // 12)
    corners = [
        image.crop((0, 0, crop_w, crop_h)),
        image.crop((width - crop_w, 0, width, crop_h)),
        image.crop((0, height - crop_h, crop_w, height)),
        image.crop((width - crop_w, height - crop_h, width, height)),
    ]
    samples = []
    for corner in corners:
        mean = ImageStat.Stat(corner).mean[:3]
        samples.append(tuple(int(value) for value in mean))
    return tuple(sum(sample[channel] for sample in samples) // len(samples) for channel in range(3))


def _bbox_area(bbox: tuple[int, int, int, int]) -> int:
    return max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])


def _pad_bbox(bbox: tuple[int, int, int, int], image_size: tuple[int, int], padding: int) -> tuple[int, int, int, int]:
    width, height = image_size
    return (
        max(0, bbox[0] - padding),
        max(0, bbox[1] - padding),
        min(width, bbox[2] + padding),
        min(height, bbox[3] + padding),
    )


def _select_primary_subject_bbox(
    mask: Image.Image,
    bbox: tuple[int, int, int, int],
    image_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    width, height = image_size
    if bbox[2] - bbox[0] <= int(width * 0.58):
        return bbox
    columns = mask.resize((width, 1), Image.Resampling.BOX)
    values = [columns.getpixel((x, 0)) for x in range(width)]
    threshold = 12
    runs: list[tuple[int, int, int]] = []
    start: int | None = None
    for x, value in enumerate(values):
        if value > threshold and start is None:
            start = x
        elif value <= threshold and start is not None:
            if x - start > width * 0.05:
                runs.append((start, x, sum(values[start:x])))
            start = None
    if start is not None and width - start > width * 0.05:
        runs.append((start, width, sum(values[start:width])))
    if not runs:
        return bbox

    center = width / 2
    best_run = max(runs, key=lambda run: (run[2] - abs(((run[0] + run[1]) / 2) - center) * 255))
    crop_x0 = max(0, best_run[0] - int(width * 0.03))
    crop_x1 = min(width, best_run[1] + int(width * 0.03))
    subject_mask = mask.crop((crop_x0, 0, crop_x1, height))
    subject_bbox = subject_mask.getbbox()
    if subject_bbox is None:
        return bbox
    return (crop_x0 + subject_bbox[0], subject_bbox[1], crop_x0 + subject_bbox[2], subject_bbox[3])


def _character_layout_boxes(count: int, width: int, height: int, *, shot: Shot | None = None) -> list[tuple[int, int, int, int]]:
    if count <= 0:
        return []
    bottom = int(height * (0.96 if width >= height else 0.91))
    top = int(height * (0.18 if width >= height else 0.44))
    if shot is not None and _is_shop_reference_shot(shot):
        top = int(height * (0.22 if width >= height else 0.39))
        bottom = int(height * (0.97 if width >= height else 0.93))
    elif shot is not None and _is_alley_reference_shot(shot):
        top = int(height * (0.28 if width >= height else 0.50))
        bottom = int(height * (0.98 if width >= height else 0.94))
    elif shot is not None and _is_classroom_reference_shot(shot):
        top = int(height * (0.28 if width >= height else 0.48))
        bottom = int(height * (0.93 if width >= height else 0.88))
    if count == 1:
        centers = [0.52]
        box_width = 0.34 if width >= height else 0.34
    elif count == 2:
        centers = [0.40, 0.62] if width >= height else [0.38, 0.63]
        box_width = 0.26 if width >= height else 0.27
    elif count == 3:
        centers = [0.30, 0.50, 0.70]
        box_width = 0.22 if width >= height else 0.22
    else:
        step = 0.72 / max(1, count - 1)
        centers = [0.14 + step * index for index in range(count)]
        box_width = min(0.18, 0.66 / count)
    boxes = []
    for center in centers:
        half = int(width * box_width / 2)
        x = int(width * center)
        boxes.append((max(0, x - half), top, min(width, x + half), bottom))
    return boxes


def _livestream_character_layout_boxes(count: int, width: int, height: int) -> list[tuple[int, int, int, int]]:
    if count <= 0:
        return []
    if height > width:
        desk_top = int(height * 0.77)
        top = int(height * 0.33)
        bottom = int(desk_top + height * 0.01)
        if count == 1:
            centers = [0.42]
            box_width = 0.42
        elif count == 2:
            centers = [0.34, 0.58]
            box_width = 0.30
        elif count == 3:
            centers = [0.25, 0.45, 0.65]
            box_width = 0.24
        else:
            step = 0.58 / max(1, count - 1)
            centers = [0.20 + step * index for index in range(count)]
            box_width = min(0.22, 0.68 / count)
        boxes = []
        for center in centers:
            half = int(width * box_width / 2)
            x = int(width * center)
            boxes.append((max(0, x - half), top, min(width, x + half), bottom))
        return boxes
    desk_top = int(height * 0.74)
    top = int(height * (0.20 if width >= height else 0.24))
    bottom = int(desk_top + height * 0.02)
    if count == 1:
        centers = [0.48]
        box_width = 0.34 if width >= height else 0.52
    elif count == 2:
        centers = [0.40, 0.60]
        box_width = 0.27 if width >= height else 0.36
    elif count == 3:
        centers = [0.32, 0.50, 0.68]
        box_width = 0.22 if width >= height else 0.30
    else:
        step = 0.60 / max(1, count - 1)
        centers = [0.20 + step * index for index in range(count)]
        box_width = min(0.20, 0.66 / count)
    boxes = []
    for center in centers:
        half = int(width * box_width / 2)
        x = int(width * center)
        boxes.append((max(0, x - half), top, min(width, x + half), bottom))
    return boxes


def _fit_subject_to_box(subject: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    max_width = max(1, box[2] - box[0])
    max_height = max(1, box[3] - box[1])
    scale = min(max_width / max(1, subject.width), max_height / max(1, subject.height))
    width = max(1, int(subject.width * scale))
    height = max(1, int(subject.height * scale))
    return subject.resize((width, height), Image.Resampling.LANCZOS)


def _paste_subject_with_shadow(canvas: Image.Image, subject: Image.Image, x: int, y: int) -> None:
    alpha = subject.getchannel("A")
    shadow = Image.new("RGBA", subject.size, (0, 0, 0, 0))
    shadow.putalpha(alpha.filter(ImageFilter.GaussianBlur(8)).point(lambda value: int(value * 0.28)))
    canvas.alpha_composite(shadow, (x + max(2, subject.width // 80), y + max(4, subject.height // 60)))
    canvas.alpha_composite(subject, (x, y))


def _draw_livestream_background(canvas: Image.Image, style: str) -> None:
    draw = ImageDraw.Draw(canvas, "RGBA")
    width, height = canvas.size
    line = (30, 35, 40, 190) if style == "cinematic" else (82, 98, 122, 175)
    glow = (245, 238, 215, 72) if style == "cinematic" else (255, 246, 214, 92)
    panel = (18, 24, 30, 150) if style == "cinematic" else (238, 245, 255, 170)
    if height > width:
        panel_box = (int(width * 0.58), int(height * 0.16), int(width * 0.92), int(height * 0.58))
        ui_box = (int(width * 0.62), int(height * 0.20), int(width * 0.88), int(height * 0.54))
        cx, cy, radius = int(width * 0.24), int(height * 0.20), int(min(width, height) * 0.12)
    else:
        panel_box = (int(width * 0.66), int(height * 0.12), int(width * 0.94), int(height * 0.64))
        ui_box = (int(width * 0.69), int(height * 0.17), int(width * 0.91), int(height * 0.58))
        cx, cy, radius = int(width * 0.23), int(height * 0.30), int(min(width, height) * 0.13)
    draw.rectangle(panel_box, fill=panel, outline=line, width=2)
    _draw_abstract_ui_blocks(draw, ui_box, style)
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), outline=glow, width=max(5, width // 130))
    inner = int(radius * 0.62)
    draw.ellipse((cx - inner, cy - inner, cx + inner, cy + inner), outline=(255, 255, 255, 80), width=max(2, width // 300))
    draw.line((cx, cy + radius, cx, int(height * 0.88)), fill=line, width=max(3, width // 260))
    draw.rectangle((0, int(height * 0.78), width, height), fill=(0, 0, 0, 46) if style == "cinematic" else (255, 255, 255, 54))


def _draw_livestream_foreground(canvas: Image.Image, style: str, *, cast_count: int) -> None:
    draw = ImageDraw.Draw(canvas, "RGBA")
    width, height = canvas.size
    is_vertical = height > width
    desk_top = int(height * (0.77 if is_vertical else 0.74))
    desk_fill = (44, 33, 28, 225) if style == "cinematic" else (125, 154, 188, 225)
    desk_edge = (116, 87, 63, 230) if style == "cinematic" else (74, 94, 128, 230)
    draw.rounded_rectangle((int(width * 0.04), desk_top, int(width * 0.96), height + 20), radius=max(4, width // 100), fill=desk_fill, outline=desk_edge, width=2)
    if is_vertical:
        phone_x = int(width * 0.82)
        phone_y = int(height * 0.48)
        phone_w = max(18, int(width * 0.045))
        phone_h = max(50, int(height * 0.13))
        mic_x = int(width * 0.14)
        mic_y = int(height * 0.60)
        laptop_x0, laptop_y0 = int(width * 0.58), int(height * 0.66)
        laptop_x1, laptop_y1 = int(width * 0.82), int(height * 0.78)
    else:
        phone_x = int(width * (0.60 if cast_count <= 1 else 0.50))
        phone_y = int(height * 0.45)
        phone_w = max(18, int(width * 0.035))
        phone_h = max(44, int(height * 0.18))
        mic_x = int(width * (0.34 if cast_count <= 1 else 0.30))
        mic_y = int(height * 0.60)
        laptop_x0, laptop_y0 = int(width * 0.58), int(height * 0.66)
        laptop_x1, laptop_y1 = int(width * 0.76), int(height * 0.78)
    dark = (8, 11, 14, 240) if style == "cinematic" else (44, 52, 66, 245)
    draw.rounded_rectangle((phone_x - phone_w // 2, phone_y, phone_x + phone_w // 2, phone_y + phone_h), radius=5, fill=dark, outline=(210, 214, 218, 185), width=2)
    draw.line((phone_x, phone_y + phone_h, phone_x, desk_top + int(height * 0.08)), fill=dark, width=max(3, width // 260))
    draw.line((phone_x, desk_top + int(height * 0.08), phone_x - int(width * 0.04), desk_top + int(height * 0.17)), fill=dark, width=2)
    draw.line((phone_x, desk_top + int(height * 0.08), phone_x + int(width * 0.04), desk_top + int(height * 0.17)), fill=dark, width=2)
    draw.rounded_rectangle((mic_x - int(width * 0.025), mic_y, mic_x + int(width * 0.025), desk_top + int(height * 0.04)), radius=8, fill=dark)
    draw.line((mic_x, desk_top + int(height * 0.04), mic_x - int(width * 0.05), desk_top + int(height * 0.13)), fill=dark, width=3)
    draw.polygon([(laptop_x0, laptop_y1), (laptop_x1, laptop_y1), (laptop_x1 - int(width * 0.02), laptop_y0), (laptop_x0 + int(width * 0.02), laptop_y0)], fill=(28, 32, 38, 220), outline=(160, 165, 170, 150))


def _draw_generic_foreground(canvas: Image.Image, style: str) -> None:
    draw = ImageDraw.Draw(canvas, "RGBA")
    width, height = canvas.size
    fill = (0, 0, 0, 42) if style == "cinematic" else (70, 86, 105, 38)
    draw.ellipse((int(width * 0.14), int(height * 0.86), int(width * 0.86), int(height * 1.03)), fill=fill)


def _draw_abstract_ui_blocks(draw: ImageDraw.ImageDraw, bbox: tuple[int, int, int, int], style: str) -> None:
    x0, y0, x1, y1 = bbox
    width = x1 - x0
    height = y1 - y0
    palette = [
        (100, 180, 255, 82),
        (255, 200, 110, 76),
        (130, 225, 190, 72),
        (230, 120, 150, 70),
    ]
    if style == "anime":
        palette = [
            (88, 154, 236, 110),
            (255, 174, 118, 104),
            (116, 214, 178, 100),
            (224, 124, 180, 96),
        ]
    row_h = max(8, height // 9)
    for index in range(7):
        y = y0 + index * int(row_h * 1.15)
        line_w = int(width * (0.44 + (index % 3) * 0.17))
        draw.rounded_rectangle((x0, y, x0 + line_w, y + row_h), radius=max(3, row_h // 3), fill=palette[index % len(palette)])
        dot = row_h // 2
        draw.ellipse((x0 + line_w + dot, y + dot // 2, x0 + line_w + dot * 2, y + dot // 2 + dot), fill=palette[(index + 1) % len(palette)])


def _write_character_manifest(character_dir: Path, characters: list[dict]) -> None:
    character_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for index, item in enumerate(characters, start=1):
        items.append(
            {
                "character_id": f"character_{index:03d}",
                "name": item["name"],
                "path": Path(item["path"]).name,
                "source": item.get("source", "prompt-only"),
            }
        )
    (character_dir / "character_manifest.json").write_text(
        json.dumps({"characters": items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_scene_manifest(scene_dir: Path, scenes: list[dict]) -> None:
    scene_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for index, item in enumerate(scenes, start=1):
        items.append(
            {
                "scene_reference_id": f"scene_reference_{index:03d}",
                "location": item["location"],
                "path": Path(item["path"]).name,
                "source": item.get("source", "prompt-only"),
                "shot_ids": item.get("shot_ids", []),
            }
        )
    (scene_dir / "scene_manifest.json").write_text(
        json.dumps({"scene_references": items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_shot_manifest(shot_dir: Path, shots: list[dict]) -> None:
    shot_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for item in shots:
        items.append(
            {
                "shot_id": item["shot_id"],
                "title": item["title"],
                "path": Path(item["path"]).name,
                "source": item.get("source", "prompt-only"),
                "location": item.get("location", ""),
                "characters": item.get("characters", []),
            }
        )
    (shot_dir / "shot_reference_manifest.json").write_text(
        json.dumps({"shot_references": items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _asset_slug(value: str) -> str:
    normalized = re.sub(r"\s+", "_", value.strip())
    normalized = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", normalized).strip("_")
    return normalized or "asset"
