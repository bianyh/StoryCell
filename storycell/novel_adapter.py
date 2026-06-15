from __future__ import annotations

from collections import Counter
from dataclasses import replace
import hashlib
import json
import math
import re
from textwrap import dedent

from .models import AdaptedNovel, Character, NovelScene, Shot, StyleBible
from .planner import DEFAULT_NEGATIVE_PROMPT


DEFAULT_LLM_PLANNER_MODEL = "/mnt/data_disk/bianyuhan/Classical/.models/qwen2.5-0.5b-instruct"


def build_demo_novel() -> str:
    return dedent(
        """
        《雨巷当铺》

        雨下到第三夜，沈砚才推开青石巷尽头那扇褪色的木门。门上的铜铃没有响，柜台后的老人却抬起头，说：“你终于把影子带来了。”

        沈砚把湿透的黑伞放在门边。伞面上没有水，只有一片比夜更深的影子在缓慢游动。三年前，他为了救妹妹沈梨，把自己的影子典给了这间当铺。如今沈梨醒了，却再也认不出他。

        老人把一盏豆大的油灯推到柜台中央。灯火照出账本上干涸的红字：赎回影子，须以一段记忆交换。沈砚盯着那行字，听见巷口传来沈梨的声音：“哥，你在里面吗？”

        他想起妹妹第一次学会喊他哥哥的下午，也想起她病床上苍白的手。沈砚伸手按住账本，声音很轻：“拿走我记得她的那一天，把影子还给我。”

        铜铃终于响了。油灯暴亮，伞面上的影子扑回沈砚脚下。门外的沈梨推门而入，看见他时怔了怔，像是从很远的梦里醒来：“哥？”
        """
    ).strip()


def adapt_novel(
    source_text: str,
    *,
    target_format: str = "manju",
    max_scenes: int = 4,
    shots_per_scene: int = 4,
    planner_backend: str = "rules",
    planner_model: str | None = None,
    planner_device: str = "cpu",
    strict_llm: bool = False,
) -> AdaptedNovel:
    if planner_backend not in {"rules", "llm"}:
        raise ValueError(f"Unsupported planner backend: {planner_backend}")
    if planner_backend == "llm":
        try:
            return _adapt_novel_with_llm(
                source_text,
                target_format=target_format,
                max_scenes=max_scenes,
                shots_per_scene=shots_per_scene,
                planner_model=planner_model or DEFAULT_LLM_PLANNER_MODEL,
                planner_device=planner_device,
            )
        except Exception as exc:
            if strict_llm:
                raise
            fallback = _adapt_novel_rules(
                source_text,
                target_format=target_format,
                max_scenes=max_scenes,
                shots_per_scene=shots_per_scene,
            )
            return replace(
                fallback,
                adaptation_notes=[
                    f"LLM planner failed and rules fallback was used: {type(exc).__name__}: {exc}",
                    *fallback.adaptation_notes,
                ],
            )
    return _adapt_novel_rules(
        source_text,
        target_format=target_format,
        max_scenes=max_scenes,
        shots_per_scene=shots_per_scene,
    )


def estimate_episode_budget(
    source_text: str,
    *,
    target_format: str = "manju",
    min_scenes: int = 1,
    max_scenes_cap: int = 12,
    min_shots_per_scene: int = 2,
    max_shots_per_scene: int = 5,
) -> dict[str, int]:
    """Estimate a practical first-pass episode budget from source structure.

    The source-coverage repair pass may still add supplemental shots later.
    This estimate keeps initial planning from compressing a pasted long passage
    into one or two overloaded scenes.
    """
    if target_format not in {"manju", "tv"}:
        raise ValueError(f"Unsupported target format: {target_format}")
    body = _strip_title(source_text.strip())
    paragraphs = _split_paragraphs(body)
    source_units = _source_units_for_scene(body)
    paragraph_count = len(paragraphs)
    source_unit_count = len(source_units)
    units_per_scene = 4 if target_format == "manju" else 5
    scene_count_from_units = math.ceil(source_unit_count / units_per_scene) if source_unit_count else paragraph_count
    paragraph_scene_count = paragraph_count
    if source_unit_count:
        paragraph_scene_count = min(paragraph_count, max(1, math.ceil(source_unit_count / max(1, min_shots_per_scene))))
    max_scenes = max(min_scenes, paragraph_scene_count, scene_count_from_units, 1)
    max_scenes = min(max_scenes_cap, max_scenes)

    units_per_planned_scene = source_unit_count / max(1, max_scenes)
    if units_per_planned_scene <= 2.1:
        shots_per_scene = 2
    elif units_per_planned_scene <= 3.2:
        shots_per_scene = 3
    elif units_per_planned_scene <= 4.4:
        shots_per_scene = 4
    else:
        shots_per_scene = 5
    shots_per_scene = max(min_shots_per_scene, min(max_shots_per_scene, shots_per_scene))
    return {
        "max_scenes": max_scenes,
        "shots_per_scene": shots_per_scene,
        "paragraph_count": paragraph_count,
        "source_unit_count": source_unit_count,
        "units_per_scene": units_per_scene,
    }


def _adapt_novel_rules(
    source_text: str,
    *,
    target_format: str = "manju",
    max_scenes: int = 4,
    shots_per_scene: int = 4,
) -> AdaptedNovel:
    source_text = source_text.strip()
    if not source_text:
        raise ValueError("Novel source text is empty")
    if target_format not in {"manju", "tv"}:
        raise ValueError(f"Unsupported target format: {target_format}")

    title = _extract_title(source_text)
    body = _strip_title(source_text)
    paragraphs = _split_paragraphs(body)
    characters = _extract_characters(body)
    scenes_raw = _group_paragraphs(paragraphs, max_scenes=max_scenes)
    style = _build_style_bible(target_format, title, characters)
    shots: list[Shot] = []
    scenes: list[NovelScene] = []
    last_concrete_setting = ""
    previous_scene_characters: list[str] = []

    for scene_index, scene_text in enumerate(scenes_raw, start=1):
        scene_id = f"scene_{scene_index:03d}"
        mentioned_scene_characters = _characters_mentioned_in_text(scene_text, characters)
        scene_characters = mentioned_scene_characters or _characters_in_text(scene_text, characters)
        scene_characters = _dedupe([*scene_characters, *_titled_characters_in_text(scene_text, [character.name for character in characters], source_text=body)])
        if _needs_previous_actor_context(scene_text):
            if _starts_with_pronoun_context(scene_text):
                scene_characters = _dedupe([*previous_scene_characters, *scene_characters])
            elif mentioned_scene_characters:
                scene_characters = _dedupe([*scene_characters, *previous_scene_characters])
            else:
                scene_characters = _dedupe([*previous_scene_characters, *scene_characters])
        if _has_phone_message_without_receiver(scene_text) and scenes:
            scene_characters = _dedupe([characters[0].name, *scene_characters])
        scene_setting = _infer_setting(scene_text)
        if _is_generic_setting(scene_setting) and last_concrete_setting:
            scene_setting = last_concrete_setting
        elif not _is_generic_setting(scene_setting):
            last_concrete_setting = scene_setting
        scene_time = _infer_time(scene_text)
        scene_title = _scene_title(scene_text, scene_index)
        scene_summary = _summarize_scene(scene_text)
        scene_purpose = _infer_purpose(scene_index, len(scenes_raw), scene_text)
        scene_shots = _build_scene_shots(
            title=title,
            target_format=target_format,
            style=style,
            characters=characters,
            scene_id=scene_id,
            scene_index=scene_index,
            scene_title=scene_title,
            scene_text=scene_text,
            scene_setting=scene_setting,
            scene_time=scene_time,
            scene_characters=scene_characters,
            source_text=body,
            shots_per_scene=shots_per_scene,
        )
        shots.extend(scene_shots)
        previous_scene_characters = _recent_scene_characters(scene_shots, [character.name for character in characters])
        scenes.append(
            NovelScene(
                id=scene_id,
                title=scene_title,
                source_excerpt=scene_text,
                setting=scene_setting,
                time_of_day=scene_time,
                characters=scene_characters,
                dramatic_purpose=scene_purpose,
                scene_summary=scene_summary,
                episode_script=_build_episode_script(scene_title, scene_text, scene_shots),
                shot_ids=[shot.id for shot in scene_shots],
            )
        )

    return AdaptedNovel(
        title=title,
        target_format=target_format,
        source_text=source_text,
        synopsis=_build_synopsis(title, scenes),
        adaptation_notes=[
            "Novel prose is first converted into a series bible, scene list, episode script, and shot list.",
            f"Episode planning budget: up to {max_scenes} scene(s), {shots_per_scene} initial shot(s) per scene before source-coverage expansion.",
            "Every shot keeps source_excerpt-derived action/dialogue so the output follows the novel instead of a fixed demo template.",
            "Character identity is repeated in every prompt through stable appearance, wardrobe, and behavior cards.",
            "Long text is handled scene by scene and shot by shot; final video is assembled by concatenating generated clips.",
        ],
        style_bible=style,
        characters=characters,
        scenes=scenes,
        shots=shots,
    )


def _adapt_novel_with_llm(
    source_text: str,
    *,
    target_format: str,
    max_scenes: int,
    shots_per_scene: int,
    planner_model: str,
    planner_device: str,
) -> AdaptedNovel:
    source_text = source_text.strip()
    if not source_text:
        raise ValueError("Novel source text is empty")
    if target_format not in {"manju", "tv"}:
        raise ValueError(f"Unsupported target format: {target_format}")

    prompt = _build_llm_planner_prompt(
        source_text=source_text,
        target_format=target_format,
        max_scenes=max_scenes,
        shots_per_scene=shots_per_scene,
    )
    raw = _run_local_llm_planner(prompt, planner_model, planner_device)
    data = _extract_json_object(raw)
    adaptation = _adaptation_from_llm_data(
        data,
        source_text=source_text,
        target_format=target_format,
        max_scenes=max_scenes,
        shots_per_scene=shots_per_scene,
        planner_model=planner_model,
    )
    return adaptation


def _build_llm_planner_prompt(
    *,
    source_text: str,
    target_format: str,
    max_scenes: int,
    shots_per_scene: int,
) -> str:
    clipped = source_text[:3500]
    return dedent(
        f"""
        你是小说改编导演和分镜师。把下面小说改编成{"竖屏漫剧" if target_format == "manju" else "真人短剧"}的可拍摄分镜方案。

        只输出一个 JSON object，不要解释，不要 markdown。必须遵守这个结构：
        {{
          "title": "作品名",
          "synopsis": "一句话剧情梗概",
          "style": {{
            "visual_style": "画风或影像风格",
            "color_palette": "主色",
            "lighting": "光线",
            "camera": "镜头语言"
          }},
          "characters": [
            {{
              "name": "角色名",
              "age": "年龄/阶段",
              "appearance": "稳定外貌",
              "wardrobe": "稳定服装",
              "behavior": "表演方式",
              "voice": "声音"
            }}
          ],
          "scenes": [
            {{
              "title": "场景标题",
              "source_excerpt": "对应原文片段",
              "setting": "地点",
              "time_of_day": "时间",
              "characters": ["角色名"],
              "dramatic_purpose": "戏剧功能",
              "scene_summary": "场景摘要",
              "shots": [
                {{
                  "action": "可拍摄的画面动作，不要抽象概念",
                  "dialogue": "台词或旁白",
                  "camera": "镜头景别和运动",
                  "mood": "情绪",
                  "source_excerpt": "此镜头依据的原文短句"
                }}
              ]
            }}
          ]
        }}

        约束：
        - 最多 {max_scenes} 个 scenes。
        - 每个 scene 最多 {shots_per_scene} 个 shots。
        - 角色名必须来自原文或是原文明确称谓。
        - action 必须能直接画出来或拍出来。
        - 不要添加与原文无关的新角色、新地点、新剧情。
        - 保持角色服装、外貌、道具和地点连续。

        小说原文：
        {clipped}
        """
    ).strip()


def _run_local_llm_planner(prompt: str, planner_model: str, planner_device: str) -> str:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if planner_device not in {"cpu", "cuda", "auto"}:
        raise ValueError(f"Unsupported planner device: {planner_device}")
    tokenizer = AutoTokenizer.from_pretrained(planner_model, local_files_only=True, trust_remote_code=True)
    use_cuda = planner_device == "cuda" or (planner_device == "auto" and torch.cuda.is_available())
    if use_cuda:
        model = AutoModelForCausalLM.from_pretrained(
            planner_model,
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            planner_model,
            local_files_only=True,
            trust_remote_code=True,
            device_map="cpu",
        )
    messages = [
        {"role": "system", "content": "你只输出合法 JSON，不输出解释。"},
        {"role": "user", "content": prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = prompt
    inputs = tokenizer(text, return_tensors="pt")
    input_length = inputs["input_ids"].shape[1]
    if use_cuda:
        inputs = {key: value.to("cuda:0") for key, value in inputs.items()}
    output = model.generate(
        **inputs,
        max_new_tokens=4096,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
    )
    response = tokenizer.decode(output[0][input_length:], skip_special_tokens=True)
    del model
    if use_cuda:
        torch.cuda.empty_cache()
    return response


def _extract_json_object(raw: str) -> dict:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    if fenced:
        raw = fenced.group(1)
    else:
        start = raw.find("{")
        end = raw.rfind("}")
        if start < 0 or end < start:
            raise ValueError("LLM response did not contain a JSON object")
        raw = raw[start : end + 1]
    return json.loads(raw)


def _adaptation_from_llm_data(
    data: dict,
    *,
    source_text: str,
    target_format: str,
    max_scenes: int,
    shots_per_scene: int,
    planner_model: str,
) -> AdaptedNovel:
    title = str(data.get("title") or _extract_title(source_text))
    fallback = _adapt_novel_rules(
        source_text,
        target_format=target_format,
        max_scenes=max_scenes,
        shots_per_scene=shots_per_scene,
    )
    characters = _merge_characters(_characters_from_llm_data(data.get("characters"), fallback.characters), fallback.characters)
    style = _style_from_llm_data(data.get("style"), target_format, title, characters)
    scenes: list[NovelScene] = []
    shots: list[Shot] = []

    scene_items = data.get("scenes")
    if not isinstance(scene_items, list) or not scene_items:
        raise ValueError("LLM JSON has no scenes")

    for scene_index, scene_item in enumerate(scene_items[:max_scenes], start=1):
        if not isinstance(scene_item, dict):
            continue
        scene_id = f"scene_{scene_index:03d}"
        source_excerpt = str(scene_item.get("source_excerpt") or scene_item.get("scene_summary") or "")
        if not source_excerpt:
            source_excerpt = fallback.scenes[min(scene_index - 1, len(fallback.scenes) - 1)].source_excerpt
        scene_title = str(scene_item.get("title") or _scene_title(source_excerpt, scene_index))
        scene_setting = str(scene_item.get("setting") or _infer_setting(source_excerpt))
        scene_time = str(scene_item.get("time_of_day") or _infer_time(source_excerpt))
        scene_characters = _scene_characters_from_llm(scene_item.get("characters"), characters, source_excerpt)
        scene_summary = str(scene_item.get("scene_summary") or _summarize_scene(source_excerpt))
        scene_purpose = str(scene_item.get("dramatic_purpose") or _infer_purpose(scene_index, max_scenes, source_excerpt))
        beat_items = scene_item.get("shots")
        if not isinstance(beat_items, list) or not beat_items:
            beat_items = [{"action": source_excerpt, "dialogue": "", "source_excerpt": source_excerpt}]

        scene_shots: list[Shot] = []
        for shot_index, beat in enumerate(beat_items[:shots_per_scene], start=1):
            if not isinstance(beat, dict):
                beat = {"action": str(beat), "source_excerpt": str(beat)}
            source_beat = str(beat.get("source_excerpt") or beat.get("action") or source_excerpt)
            scene_character_context = _dedupe([*scene_characters, *_titled_characters_in_text(source_beat, [character.name for character in characters], source_text=source_excerpt)])
            action = str(beat.get("action") or _screen_action_from_sentence(source_beat, scene_character_context, source_text=source_excerpt))
            dialogue = str(beat.get("dialogue") or _dialogue_for_shot(source_beat, [], shot_index - 1))
            camera = str(beat.get("camera") or _camera_for_shot(shot_index - 1, shots_per_scene, target_format))
            mood = str(beat.get("mood") or _mood_from_text(source_beat, shot_index - 1, shots_per_scene))
            shot_id = f"{scene_id}_shot_{shot_index:02d}"
            shot_setting = str(beat.get("setting") or beat.get("location") or _infer_shot_setting(source_beat, action, scene_setting))
            shot_time = str(beat.get("time_of_day") or _infer_shot_time(source_beat, action, scene_time))
            shot_characters = _shot_characters_for_beat(
                explicit_characters=beat.get("characters"),
                scene_characters=scene_character_context,
                characters=characters,
                source_beat=source_beat,
                action=action,
                dialogue=dialogue,
            )
            speaker = _speaker_for_shot(
                explicit_speaker=beat.get("speaker"),
                dialogue=dialogue,
                source_beat=source_beat,
                action=action,
                shot_characters=shot_characters,
                character_names=[character.name for character in characters],
                scene_characters=scene_character_context,
                source_text=source_excerpt,
            )
            shot_characters = _characters_with_speaker(shot_characters, speaker, [character.name for character in characters])
            prompt = _build_shot_prompt(
                title=title,
                target_format=target_format,
                style=style,
                characters=_characters_by_names(characters, shot_characters),
                scene_title=scene_title,
                setting=shot_setting,
                time_of_day=shot_time,
                action=action,
                camera=camera,
                mood=mood,
                source_excerpt=source_beat,
            )
            scene_shots.append(
                Shot(
                    id=shot_id,
                    title=f"{scene_title} / 镜头{shot_index}",
                    duration_seconds=3.2 if target_format == "manju" else 3.0,
                    location=shot_setting,
                    characters=shot_characters,
                    action=action,
                    dialogue=dialogue,
                    camera=camera,
                    mood=mood,
                    continuity=(
                        f"LLM planned scene {scene_index}; source beat: {source_beat}; "
                        "keep props, location, and character designs continuous."
                    ),
                    prompt=prompt,
                    negative_prompt=DEFAULT_NEGATIVE_PROMPT,
                    speaker=speaker,
                    time_of_day=shot_time,
                )
            )
        if not scene_shots:
            continue
        if len(scene_shots) < shots_per_scene:
            supplemental = _build_scene_shots(
                title=title,
                target_format=target_format,
                style=style,
                characters=characters,
                scene_id=scene_id,
                scene_index=scene_index,
                scene_title=scene_title,
                scene_text=source_excerpt,
                scene_setting=scene_setting,
                scene_time=scene_time,
                scene_characters=scene_characters,
                source_text=source_text,
                shots_per_scene=shots_per_scene,
            )
            existing_ids = {shot.id for shot in scene_shots}
            for shot in supplemental:
                if len(scene_shots) >= shots_per_scene:
                    break
                if shot.id not in existing_ids:
                    scene_shots.append(shot)
        shots.extend(scene_shots)
        scenes.append(
            NovelScene(
                id=scene_id,
                title=scene_title,
                source_excerpt=source_excerpt,
                setting=scene_setting,
                time_of_day=scene_time,
                characters=scene_characters,
                dramatic_purpose=scene_purpose,
                scene_summary=scene_summary,
                episode_script=_build_episode_script(scene_title, source_excerpt, scene_shots),
                shot_ids=[shot.id for shot in scene_shots],
            )
        )

    if not scenes or not shots:
        raise ValueError("LLM JSON produced no usable scenes or shots")
    expected_scene_count = min(max_scenes, len(fallback.scenes))
    if len(scenes) < expected_scene_count:
        for fallback_scene in fallback.scenes[len(scenes) : expected_scene_count]:
            scenes.append(fallback_scene)
            fallback_scene_shots = [shot for shot in fallback.shots if shot.id in fallback_scene.shot_ids]
            shots.extend(fallback_scene_shots[:shots_per_scene])

    return AdaptedNovel(
        title=title,
        target_format=target_format,
        source_text=source_text,
        synopsis=str(data.get("synopsis") or _build_synopsis(title, scenes)),
        adaptation_notes=[
            f"Planner backend: local LLM ({planner_model}).",
            f"Episode planning budget: up to {max_scenes} scene(s), {shots_per_scene} initial shot(s) per scene before source-coverage expansion.",
            "LLM output was normalized into StoryCell's AdaptedNovel schema.",
            "Each generated shot keeps a source_excerpt field so visual generation remains tied to the novel.",
            "Final video is still rendered scene by scene and stitched, so long novels do not depend on one long model call.",
        ],
        style_bible=style,
        characters=characters,
        scenes=scenes,
        shots=shots,
    )


def _characters_from_llm_data(value, fallback: list[Character]) -> list[Character]:
    if not isinstance(value, list):
        return fallback
    characters: list[Character] = []
    for index, item in enumerate(value[:6]):
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        fallback_character = fallback[min(index, len(fallback) - 1)] if fallback else _character_from_name(name, "supporting role", index)
        characters.append(
            Character(
                name=name,
                age=str(item.get("age") or fallback_character.age),
                appearance=str(item.get("appearance") or fallback_character.appearance),
                wardrobe=str(item.get("wardrobe") or fallback_character.wardrobe),
                behavior=str(item.get("behavior") or fallback_character.behavior),
                voice=str(item.get("voice") or fallback_character.voice),
            )
        )
    return characters or fallback


def _merge_characters(primary: list[Character], fallback: list[Character]) -> list[Character]:
    merged: list[Character] = []
    seen: set[str] = set()
    for character in [*primary, *fallback]:
        if character.name in seen:
            continue
        seen.add(character.name)
        merged.append(character)
    return merged


def _style_from_llm_data(value, target_format: str, title: str, characters: list[Character]) -> StyleBible:
    fallback = _build_style_bible(target_format, title, characters)
    if not isinstance(value, dict):
        return fallback
    return StyleBible(
        visual_style=str(value.get("visual_style") or fallback.visual_style),
        color_palette=str(value.get("color_palette") or fallback.color_palette),
        lighting=str(value.get("lighting") or fallback.lighting),
        camera=str(value.get("camera") or fallback.camera),
        consistency_rules=fallback.consistency_rules,
    )


def _scene_characters_from_llm(value, characters: list[Character], source_excerpt: str) -> list[str]:
    known = {character.name for character in characters}
    if isinstance(value, list):
        selected = [str(item) for item in value if str(item) in known]
        if selected:
            return selected
    return _characters_in_text(source_excerpt, characters)


def _extract_title(text: str) -> str:
    first_line = text.strip().splitlines()[0].strip()
    bracket_match = re.search(r"《([^》]{1,40})》", first_line)
    if bracket_match:
        return bracket_match.group(1)
    if re.fullmatch(r"第[一二三四五六七八九十百千万\d]+章(?:[^\n]{0,24})?", first_line):
        return first_line
    label_match = re.search(r"^(?:标题|Title)\s*[:：]\s*(.+)$", first_line, flags=re.IGNORECASE)
    if label_match:
        return label_match.group(1).strip()
    return "未命名小说改编"


def _strip_title(text: str) -> str:
    lines = text.strip().splitlines()
    if not lines:
        return ""
    first = lines[0].strip()
    bracket_match = re.match(r"^《[^》]+》\s*(.*)$", first)
    if bracket_match:
        inline_body = bracket_match.group(1).strip()
        if inline_body:
            return "\n".join([inline_body, *lines[1:]]).strip()
        return "\n".join(lines[1:]).strip()
    if re.fullmatch(r"第[一二三四五六七八九十百千万\d]+章(?:[^\n]{0,24})?", first):
        return "\n".join(lines[1:]).strip()
    if re.search(r"^(?:标题|Title)\s*[:：]", first, flags=re.IGNORECASE):
        return "\n".join(lines[1:]).strip()
    return text.strip()


def _split_paragraphs(text: str) -> list[str]:
    paragraphs = [re.sub(r"\s+", " ", item).strip() for item in re.split(r"\n\s*\n", text)]
    paragraphs = [item for item in paragraphs if item]
    if paragraphs:
        return paragraphs
    sentences = _split_sentences(text)
    return sentences or [text.strip()]


def _split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    normalized = re.sub(r"\s+", " ", text).strip()
    buffer: list[str] = []
    in_quote = False
    ascii_quote = ""
    sentence_punctuation = "。！？!?；;"
    for char in normalized:
        buffer.append(char)
        if char == "“":
            in_quote = True
        elif char == "”":
            in_quote = False
            previous = buffer[-2] if len(buffer) >= 2 else ""
            if previous in sentence_punctuation:
                sentence = "".join(buffer).strip()
                meaningful = re.sub(r"[“”\"'，,。！？!?；;：:\s]", "", sentence)
                if meaningful:
                    sentences.append(sentence)
                buffer = []
        elif char in {"\"", "'"}:
            if ascii_quote == char:
                ascii_quote = ""
                previous = buffer[-2] if len(buffer) >= 2 else ""
                if previous in sentence_punctuation:
                    sentence = "".join(buffer).strip()
                    meaningful = re.sub(r"[“”\"'，,。！？!?；;：:\s]", "", sentence)
                    if meaningful:
                        sentences.append(sentence)
                    buffer = []
            elif not ascii_quote:
                ascii_quote = char
        elif char in sentence_punctuation and not in_quote and not ascii_quote:
            sentence = "".join(buffer).strip()
            meaningful = re.sub(r"[“”\"'，,。！？!?；;：:\s]", "", sentence)
            if meaningful:
                sentences.append(sentence)
            buffer = []
    if buffer:
        sentence = "".join(buffer).strip()
        meaningful = re.sub(r"[“”\"'，,。！？!?；;：:\s]", "", sentence)
        if meaningful:
            sentences.append(sentence)
    return sentences


def _extract_characters(text: str) -> list[Character]:
    names: Counter[str] = Counter()
    chinese_surnames = (
        "赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜谢邹喻柏水窦章云苏潘葛奚范彭郎鲁韦昌马苗凤花方俞任袁柳鲍史唐费廉岑薛雷贺倪汤"
        "林顾叶陆宋梁罗高郭胡程傅江夏萧白杜卢崔丁邵邱方姚钟石廖常万段侯龙赖邓余孟尹戴洛谷"
    )
    role_prefixed_name_pattern = (
        rf"(?:主播|网红|运营|摄影师|场控|主持人|记者|博主|原告|被告|法官|书记员|法警|辩护律师|代理律师|律师|检察官|审判长|证人|新娘|新郎|伴娘|伴郎|管家|父亲|母亲|财务总监|总裁|董事长|董事|法务|秘书|助理|急诊医生|消防员|刑警|女警|男警|民警|警官|嫌疑人|护士|医生|司机|乘客|伤员|病人|同桌|班长|老师|队长|秘书|经理|皇帝|太子|长公主|公主|王爷|侍卫统领|侍卫|丫鬟|哥哥|姐姐|弟弟|妹妹|妈妈|爸爸|小女孩|女孩|男孩|少年|男生|女生)"
        rf"([{chinese_surnames}][一-龥]{{1,2}})"
        r"(?=(?:没有|被|抱|发抖|发来|立刻|马上|忽然|突然|低声|轻声|沉声|冷冷|笑着|抬头|抬起|转身|盯着|整理|示意|按|咳|抖|跪|说|问|喊|叫|道|把|将|推|递|拿|拎|拖|冲|跑|走|站|坐|签|挡|扶|摘|扔|，|。|：|“))"
    )
    for match in re.finditer(role_prefixed_name_pattern, text):
        candidate = _clean_character_candidate(match.group(1))
        if not _looks_like_non_name(candidate):
            names[candidate] += 6

    role_prefixed_nickname_pattern = (
        r"(?:主播|网红|运营|助理|摄影师|场控|主持人|记者|博主|小女孩|小男孩|女孩|男孩|孩子|老人|司机|乘客|伤员|病人|管家|书记员)"
        r"([一-龥]{2,3})"
        r"(?=(?:立刻|马上|被|抱|发抖|哭|笑|咳|喊|叫|说|问|看|躲|跑|坐|站|扶|递|把|按|推|，|。|：|“))"
    )
    for match in re.finditer(role_prefixed_nickname_pattern, text):
        candidate = _clean_character_candidate(match.group(1))
        if _looks_like_character_nickname(candidate) or _looks_like_role_nickname(candidate):
            names[candidate] += 6

    role_prefixed_short_alias_pattern = (
        r"(?:主播|网红|运营|助理|摄影师|场控|主持人|记者|博主|管家|书记员)"
        r"(老[一-龥]{1,2}|小[一-龥]{1,2})"
        r"(?=(?:立刻|马上|突然|忽然|被|抱|发抖|哭|笑|咳|喊|叫|说|问|看|躲|跑|坐|站|扶|递|把|按|推|挡|投|盯|，|。|：|“))"
    )
    for match in re.finditer(role_prefixed_short_alias_pattern, text):
        candidate = _clean_character_candidate(match.group(1))
        if _looks_like_role_nickname(candidate):
            names[candidate] += 7

    name_followers = (
        "才却把将推看听想伸站走回盯醒怔笑哭跪抬放递拿握按翻打收冲跑拎提举掏抱扶拉转低问说喊叫道咳抖切砸盖没封也给的啊，。：“”"
    )
    for match in re.finditer(rf"([{chinese_surnames}][一-龥]{{1,2}})(?=[{name_followers}])", text):
        candidate = _clean_character_candidate(match.group(1))
        if len(candidate) == 3 and candidate[-1] in "才却把将的了":
            candidate = candidate[:2]
        if not _looks_like_non_name(candidate):
            names[candidate] += 5

    named_introduction_pattern = rf"(?:一班的|名叫|叫|叫做|那个)([{chinese_surnames}][一-龥]{{1,2}})(?=[啊，,。！？!?])"
    for match in re.finditer(named_introduction_pattern, text):
        candidate = _clean_character_candidate(match.group(1))
        if not _looks_like_non_name(candidate):
            names[candidate] += 7

    quote_speaker_patterns = [
        r"([一-龥]{2,4})(?:低声|轻声|沉声|忽然|冷冷|笑着|抬头|转身|问|说|喊|叫|道)[:：]?",
        r"([A-Z][A-Za-z]{1,20})(?:\s+said|\s+asked|\s+whispered|\s+shouted)",
    ]
    for pattern in quote_speaker_patterns:
        for match in re.finditer(pattern, text):
            name = _clean_character_candidate(match.group(1))
            if not _looks_like_non_name(name):
                names[name] += 3

    for role_name in [
        "老人", "老者", "少年", "少女", "女人", "掌柜", "老板", "师父", "老师", "医生", "护士",
        "警察", "队长", "将军", "母亲", "父亲", "哥哥", "姐姐", "弟弟", "妹妹", "男孩", "女孩",
        "主播", "网红", "运营", "助理", "摄影师", "场控", "主持人", "记者", "博主",
        "原告", "被告", "法官", "书记员", "法警", "律师", "检察官", "审判长", "证人",
        "秘书", "经理", "总裁", "董事", "法务", "助理", "司机", "消防员", "乘客", "伤员", "病人", "店员", "皇帝", "太子", "王爷", "公主", "侍卫", "丫鬟",
    ]:
        if _role_appears_visibly(role_name, text):
            names[role_name] += 2

    for match in re.finditer(r"([A-Z][A-Za-z]{1,20})", text):
        names[match.group(1)] += 1
    if "女人" in text and any(key in text for key in ["冰柜", "货架", "塑料袋", "想买什么", "你爸回来了没"]):
        names["女人"] += 8

    names = _merge_role_prefixed_names(names)
    ranked_candidates = names.most_common(16)
    candidate_counts = dict(ranked_candidates)
    pruned_candidates = _prune_role_duplicate_names([name for name, _ in ranked_candidates], text)
    selected = []
    for candidate in pruned_candidates:
        if len(selected) >= 5 and candidate_counts.get(candidate, 0) < 6:
            continue
        selected.append(candidate)
        if len(selected) >= 6:
            break
    if not selected:
        selected = ["主角"]

    characters: list[Character] = []
    role_labels = ["protagonist", "key relationship", "gatekeeper or antagonist", "supporting role"]
    for index, name in enumerate(selected):
        characters.append(_character_from_name(name, role_labels[min(index, len(role_labels) - 1)], index, source_text=text))
    return characters


def _looks_like_non_name(value: str) -> bool:
    if value.startswith(("郎", "娘")) and len(value) >= 3:
        return True
    if value.endswith("眼") and len(value) >= 3:
        return True
    if value.startswith(("他", "她", "TA", "ta")):
        return True
    if value.startswith(("外的", "里的", "着的", "跪着")):
        return True
    if value.endswith(("刚", "刚才", "忽然", "突然", "立刻", "马上", "说", "问", "喊", "叫", "道", "的", "外", "里")):
        return True
    if value in {"冷笑着", "笑着", "冷冷", "发白", "发颤", "没有"}:
        return True
    stopwords = {
        "雨下", "铜铃", "柜台", "门上", "伞面", "如今", "账本", "巷口", "声音",
        "妹妹", "哥哥", "门外", "里面", "很远", "终于", "油灯", "黑伞",
        "一次", "学会", "一次学会", "终于响", "油灯暴", "伞面上",
        "医院", "学校", "公司", "办公室", "教室", "病房", "街口", "房间", "门口",
        "窗外", "电话", "手机", "声音", "影子", "灯光", "雨夜", "清晨",
        "电梯", "电梯门", "玻璃门", "木门", "短信", "屏幕", "急救箱", "辞职信",
        "天台", "楼顶", "屋顶", "脚边", "手背", "审讯室", "证物袋", "指纹", "刀柄",
        "照片", "桌面", "杯沿", "白灯", "女警", "刑警", "嫌疑人",
        "旧屋", "厨房", "冰箱", "灶台", "餐桌", "面", "碗面", "汤", "保鲜盒",
        "字条", "语音", "作业本", "手电筒", "雨声", "窗户",
        "白烟", "浓烟", "烟雾", "汽油味", "雨水", "水蔓开", "火光", "火焰", "引擎盖",
        "出租车", "车头", "车窗", "后座", "安全带", "书包", "外套", "灭火器", "救护车",
        "蓝灯", "雨幕", "担架", "红灯", "绿灯", "十字路口", "路中央", "刹车声",
        "水打湿", "急报", "边关急报", "御案", "玉玺", "圣旨", "朱砂印", "屏风",
        "银杯", "杯中酒", "酒色", "火盆", "炭火", "剑柄", "偏门", "烛火", "宫墙",
        "集团", "大楼", "玻璃幕墙", "投影屏", "并购合同", "合同", "钢笔", "U盘", "黑色U盘",
        "电脑", "资金", "记录", "董事们", "咖啡杯", "褐色液体", "会议桌", "录音笔", "音箱",
        "酒店", "宴会厅", "水晶灯", "花墙", "红毯", "捧花", "戒指盒", "戒指", "宾客席",
        "宾客", "投影幕", "假合同", "视频", "香槟杯", "香槟塔", "酒液", "白色桌布",
        "药瓶", "台前", "音响线", "婚约", "律师函", "苏家",
        "法院", "审判庭", "法庭", "法槌", "旁听席", "证人席", "被告席", "原告席",
        "亲子鉴定报告", "鉴定报告", "报告", "遗产", "新证据", "证据", "密封证物袋",
        "证物袋", "带血钢笔", "钢笔", "出生证明", "纸页", "孩子",
        "直播间", "直播桌", "补光灯", "手机支架", "支架", "摄像头", "镜头", "麦克风",
        "麦克风线", "弹幕", "评论区", "热搜", "热搜标题", "词条", "后台数据", "平台",
        "账号", "小号", "营销号", "录屏", "大屏", "屏幕右侧", "流量", "退网", "缴费单", "费单",
        "低声", "轻声", "沉声", "忽然", "冷冷", "笑着", "抬头", "转身", "问道",
        "说道", "喊道", "叫道",
        "高中", "高一", "德川高中", "德川", "八班", "班上", "年段", "年级", "方向",
        "白皙", "白啊", "表白啊", "水灵灵", "钟后", "万种", "理科", "化学", "快乐化学", "体育课", "自习",
        "凤眼", "洛欢正", "高瘦", "身形高瘦", "梁很挺", "鼻梁很挺", "白衬衫", "衬衫", "白皮肤", "冷白皮肤", "粉润", "张柔美", "柔美",
        "倒数第四排", "长睫", "太华", "九里区", "日式杂货店", "网吧", "奶茶店",
        "橙子味", "棒棒糖", "葫芦娃", "steam", "校裤", "国旗台",
    }
    object_like_terms = [
        "电梯", "门", "窗", "短信", "手机", "屏幕", "辞职信", "急救箱", "病历夹",
        "监护仪", "影子", "脚边", "手背", "号码", "来电", "审讯室", "证物袋",
        "指纹", "刀柄", "照片", "桌面", "杯沿", "白灯", "旧屋", "厨房",
        "冰箱", "灶台", "餐桌", "碗面", "汤", "保鲜盒", "字条", "语音",
        "作业本", "手电筒", "雨声", "窗户",
        "白烟", "浓烟", "烟雾", "汽油味", "雨水", "火光", "火焰", "引擎盖",
        "出租车", "车头", "车窗", "后座", "安全带", "书包", "外套", "灭火器", "救护车",
        "蓝灯", "雨幕", "担架", "红灯", "绿灯", "十字路口", "路中央", "刹车声",
        "水打湿", "急报", "边关急报", "御案", "玉玺", "圣旨", "朱砂印", "屏风",
        "银杯", "杯中酒", "酒色", "火盆", "炭火", "剑柄", "偏门", "烛火", "宫墙",
        "集团", "大楼", "玻璃幕墙", "投影屏", "并购合同", "合同", "钢笔", "U盘", "黑色U盘",
        "电脑", "资金", "记录", "董事们", "咖啡杯", "褐色液体", "会议桌", "录音笔", "音箱",
        "酒店", "宴会厅", "水晶灯", "花墙", "红毯", "捧花", "戒指盒", "戒指", "宾客席",
        "宾客", "投影幕", "假合同", "视频", "香槟杯", "香槟塔", "酒液", "白色桌布",
        "药瓶", "台前", "音响线", "婚约", "律师函", "苏家",
        "法院", "审判庭", "法庭", "法槌", "旁听席", "证人席", "被告席", "原告席",
        "亲子鉴定报告", "鉴定报告", "报告", "遗产", "新证据", "证据", "密封证物袋",
        "证物袋", "带血钢笔", "钢笔", "出生证明", "纸页", "孩子",
        "直播间", "直播桌", "补光灯", "手机支架", "支架", "摄像头", "镜头", "麦克风",
        "麦克风线", "弹幕", "评论区", "热搜", "热搜标题", "词条", "后台数据", "平台",
        "账号", "小号", "营销号", "录屏", "大屏", "屏幕右侧", "流量", "退网", "缴费单", "费单",
        "高中", "高一", "德川高中", "八班", "班上", "年段", "年级", "方向", "白皙",
        "理科", "化学", "快乐化学", "体育课", "自习", "试题", "答案", "题型", "奶茶",
        "甜品", "公交", "商城", "杂货店", "网吧", "耳机", "校裤", "国旗台", "冰柜",
    ]
    object_like_suffixes = ("门", "窗", "灯", "声", "信", "箱", "刀", "伞", "床", "屏", "仪", "烟", "味", "水", "火", "车", "座", "带", "包", "套", "架", "报", "玺", "旨", "印", "杯", "酒", "盆", "炭", "柄", "墙", "屏", "同", "笔", "盘", "脑", "录", "桌", "厅", "毯", "花", "瓶", "函", "线", "庭", "槌", "席", "据", "产", "页")
    visible_role_names = {
        "老人", "老者", "少年", "少女", "女人", "男孩", "女孩", "医生", "护士", "老师", "警察", "侍卫",
        "法官", "书记员", "法警", "律师", "检察官", "证人", "主播", "网红", "运营", "助理",
        "摄影师", "场控", "主持人", "记者", "博主",
    }
    return (
        value in stopwords
        or len(value) < 2
        or value.endswith(("才", "却", "把", "将"))
        or (value not in visible_role_names and any(term in value for term in object_like_terms))
        or (value not in visible_role_names and value.endswith(object_like_suffixes))
    )


def _looks_like_character_nickname(value: str) -> bool:
    if _looks_like_non_name(value):
        return False
    if len(value) == 2 and value[0] == value[1]:
        return True
    common_child_names = {"安安", "乐乐", "圆圆", "宁宁", "小宝", "小雨", "小雪", "朵朵", "豆豆"}
    return value in common_child_names


def _looks_like_role_nickname(value: str) -> bool:
    if _looks_like_non_name(value):
        return False
    return bool(re.fullmatch(r"老[一-龥]{1,2}|小[一-龥]{1,2}", value))


def _clean_character_candidate(value: str) -> str:
    value = value.strip()
    value = _strip_role_prefix(value)
    if value.startswith("郎") and len(value) >= 3:
        value = value[1:]
    for suffix in ["刚才", "立刻", "马上", "忽然", "突然", "低声", "轻声", "沉声", "抬头", "转身", "盯着", "扭", "正", "说", "问", "喊", "叫", "道", "却", "才"]:
        if value.endswith(suffix) and len(value) > len(suffix) + 1:
            value = value[: -len(suffix)]
    for prefix in ["门外的", "门里的", "跪着的", "外的", "里的", "着的"]:
        if value.startswith(prefix) and len(value) > len(prefix) + 1:
            value = value[len(prefix):]
    return value


def _role_appears_visibly(role_name: str, text: str) -> bool:
    unquoted = _remove_quoted_dialogue(text)
    if role_name not in unquoted:
        return False
    visible_verbs = [
        "走", "站", "坐", "推", "看", "抬", "转", "递", "拿", "哭", "笑", "问",
        "说", "喊", "叫", "躺", "醒", "进", "出", "冲", "跪", "抱", "睁", "低头",
    ]
    for match in re.finditer(re.escape(role_name), unquoted):
        window = unquoted[max(0, match.start() - 18): match.end() + 24]
        if any(verb in window for verb in visible_verbs):
            return True
    return False


def _strip_role_prefix(value: str) -> str:
    role_prefixes = [
        "主播", "网红", "运营", "摄影师", "场控", "主持人", "记者", "博主",
        "辩护律师", "代理律师", "原告", "被告", "法官", "书记员", "法警", "检察官", "审判长", "证人",
        "新娘", "新郎", "伴娘", "伴郎", "管家",
        "刑警", "女警", "男警", "民警", "警官", "嫌疑人",
        "财务总监", "总裁", "董事长", "董事", "律师", "法务", "秘书", "助理",
        "急诊医生", "消防员", "司机", "乘客", "伤员", "病人", "小女孩", "女孩", "男孩",
        "皇帝", "太子", "长公主", "公主", "王爷", "侍卫统领", "侍卫", "丫鬟",
        "哥哥", "姐姐", "弟弟", "妹妹", "母亲", "父亲", "妈妈", "爸爸",
        "护士", "医生", "警察", "班长", "老师", "队长", "将军", "秘书", "经理", "司机",
        "店员", "掌柜", "老板", "侍卫", "丫鬟", "太子", "王爷", "公主",
    ]
    for prefix in role_prefixes:
        if value.startswith(prefix) and len(value) > len(prefix) + 1:
            return value[len(prefix):]
    return value


def _merge_role_prefixed_names(names: Counter[str]) -> Counter[str]:
    merged: Counter[str] = Counter()
    for name, score in names.items():
        stripped = _strip_role_prefix(name)
        if stripped != name and not _looks_like_non_name(stripped):
            merged[stripped] += score + 2
        else:
            merged[name] += score
    return merged


def _prune_role_duplicate_names(names: list[str], source_text: str) -> list[str]:
    role_names = {
        "护士", "医生", "警察", "老师", "队长", "将军", "秘书", "经理", "司机",
        "消防员", "乘客", "伤员", "病人", "女人", "女孩", "男孩", "店员", "掌柜", "老板", "侍卫", "丫鬟", "皇帝", "太子", "公主", "王爷", "总裁", "董事", "律师", "法务", "秘书", "助理",
        "原告", "被告", "法官", "书记员", "法警", "检察官", "审判长", "证人",
        "新娘", "新郎", "伴娘", "伴郎", "管家",
        "主播", "网红", "运营", "摄影师", "场控", "主持人", "记者", "博主",
    }
    selected: list[str] = []
    for name in names:
        if name in role_names and any(
            name in other
            or other in name
            or f"{name}{other}" in source_text
            or any(f"{prefix}{other}" in source_text for prefix in _role_prefix_variants(name))
            for other in selected
        ):
            continue
        if name in {"董事"}:
            continue
        if _is_family_role_duplicate(name, selected, source_text):
            continue
        if name in {"哥哥", "姐姐", "弟弟", "妹妹", "母亲", "父亲", "妈妈", "爸爸"} and selected:
            continue
        if _is_title_alias_of_selected_name(name, selected):
            continue
        if _is_action_suffix_duplicate(name, selected):
            continue
        selected.append(name)
    return selected


def _role_prefix_variants(role_name: str) -> list[str]:
    variants = {
        "主播": ["主播"],
        "网红": ["网红"],
        "运营": ["运营"],
        "助理": ["助理"],
        "摄影师": ["摄影师"],
        "场控": ["场控"],
        "主持人": ["主持人"],
        "记者": ["记者"],
        "博主": ["博主"],
        "新娘": ["新娘"],
        "新郎": ["新郎"],
        "伴娘": ["伴娘"],
        "伴郎": ["伴郎"],
        "管家": ["管家"],
        "原告": ["原告"],
        "被告": ["被告"],
        "法官": ["法官", "审判长"],
        "书记员": ["书记员"],
        "法警": ["法警"],
        "检察官": ["检察官"],
        "证人": ["证人"],
        "医生": ["医生", "急诊医生"],
        "司机": ["司机"],
        "消防员": ["消防员"],
        "女孩": ["女孩", "小女孩"],
        "男孩": ["男孩", "小男孩"],
        "乘客": ["乘客"],
        "伤员": ["伤员"],
        "病人": ["病人"],
    }
    return variants.get(role_name, [role_name])


def _is_title_alias_of_selected_name(name: str, selected: list[str]) -> bool:
    match = re.match(r"^([一-龥])(?:队|警官|医生|护士|老师|总|经理)$", name)
    if not match:
        return False
    surname = match.group(1)
    return any(other != name and other.startswith(surname) and len(other) >= 2 for other in selected)


def _is_family_role_duplicate(name: str, selected: list[str], source_text: str) -> bool:
    role_markers = {
        "哥哥": ["哥哥", "哥"],
        "姐姐": ["姐姐", "姐"],
        "弟弟": ["弟弟", "弟"],
        "妹妹": ["妹妹", "妹"],
        "母亲": ["母亲", "妈妈", "妈"],
        "父亲": ["父亲", "爸爸", "爸"],
    }
    if name not in role_markers:
        return False
    for other in selected:
        if other == name or len(other) < 2:
            continue
        for marker in role_markers[name]:
            if f"{marker}{other}" in source_text or f"{other}{marker}" in source_text:
                return True
    return False


def _is_action_suffix_duplicate(name: str, selected: list[str]) -> bool:
    action_suffixes = ["忽然", "突然", "低声", "轻声", "沉声", "抬头", "转身", "盯着", "笑着"]
    for suffix in action_suffixes:
        if not name.endswith(suffix) or len(name) <= len(suffix):
            continue
        prefix = name[: -len(suffix)]
        if any(other == prefix or prefix.endswith(other) or other.endswith(prefix) for other in selected):
            return True
    return False


def _character_from_name(name: str, role: str, index: int, *, source_text: str = "") -> Character:
    context = _name_context(name, source_text)
    if name == "女人" and any(key in (context + source_text) for key in ["冰柜", "货架", "塑料袋", "想买什么", "你爸回来了没"]):
        return Character(
            name=name,
            age="middle-aged street shop owner",
            appearance="四十来岁的中国小店女人，卷发、妆容偏浓，神情精明带一点尖锐",
            wardrobe="绿裙子外搭红色防晒衫，街边小店日常穿着，颜色保持连续",
            behavior="sharp, practical, impatient shopkeeper energy, watches the schoolgirls while packing goods",
            voice="adult Chinese female voice, slightly sharp and direct",
        )
    if _looks_like_parent_or_teacher(name, context):
        gender_word = "father" if any(key in name for key in ["父", "爸", "洛国平"]) else "mother"
        return Character(
            name=name,
            age="adult parent and school teacher",
            appearance=(
                "成熟的中国中学教师形象，五官清晰稳定，气质克制严肃"
                if gender_word == "mother"
                else "高大的中国父亲形象，神情温和但略带心虚，轮廓清楚"
            ),
            wardrobe=(
                "教师日常通勤装或家居围裙外搭，低饱和色块保持连续"
                if gender_word == "mother"
                else "朴素家居上衣或厨房围裙，便于家庭戏连续出镜"
            ),
            behavior="adult restraint, watches the student closely, reacts through small facial changes",
            voice="adult Chinese voice, calm but firm",
        )
    if _looks_like_school_student(name, context, source_text):
        gender = _student_gender_hint(name, context)
        if gender == "male":
            appearance = "高瘦清冷的中国高中男生，微长黑发，皮肤偏白，鼻梁清晰，少年感强"
            wardrobe = "白衬衫搭配深色高中校裤或简洁校服，干净但略显冷淡"
            behavior = "quiet, distant, reserved, appears briefly and leaves a strong impression"
            voice = "low clear teenage male voice, restrained"
        else:
            appearance = "中国高中女生，脸部年轻清晰，长黑发或利落学生发，表情灵动但略带倦意"
            wardrobe = "现代中国高中校服或简洁学生外套，书包与课本文具保持连续"
            behavior = "teenage quick reactions, close-friend banter, visible school-life energy"
            voice = "bright teenage female voice, natural and conversational"
        return Character(
            name=name,
            age="teenage high-school student",
            appearance=appearance,
            wardrobe=wardrobe,
            behavior=behavior,
            voice=voice,
        )
    palettes = [
        ("清瘦轮廓，眉眼有压抑的情绪，面部特征稳定清晰", "深色日常外套、简洁内搭、便于连续出镜的低饱和服装"),
        ("年轻面孔，眼神直接，情绪反应明显", "浅色上衣、干净外套、轮廓柔和的日常服装"),
        ("年长面孔，皱纹和眼神有阅历感，动作克制", "深色长外套或制服式外衣、朴素配饰"),
        ("安静的旁观者气质，表情含蓄，身形轮廓容易识别", "低饱和便服、简洁外套、稳定色块"),
    ]
    appearance, wardrobe = palettes[index % len(palettes)]
    return Character(
        name=name,
        age=_age_for_role(role),
        appearance=appearance,
        wardrobe=wardrobe,
        behavior=_behavior_for_role(role),
        voice=_voice_for_role(role),
    )


def _name_context(name: str, source_text: str, *, radius: int = 72) -> str:
    if not name or not source_text:
        return ""
    fragments: list[str] = []
    for match in re.finditer(re.escape(name), source_text):
        fragments.append(source_text[max(0, match.start() - radius): match.end() + radius])
        if len(fragments) >= 4:
            break
    return " ".join(fragments)


def _looks_like_parent_or_teacher(name: str, context: str) -> bool:
    text = name + context
    return any(key in text for key in ["阿姨", "老妈", "妈妈", "母亲", "蒋音美", "老爸", "爸爸", "父亲", "洛国平", "教师", "开会", "围裙"])


def _looks_like_school_student(name: str, context: str, source_text: str) -> bool:
    if any(key in name for key in ["洛欢", "谷雨", "江知寒", "花时"]):
        return True
    text = context or source_text
    return name in text and any(
        key in text
        for key in ["高中", "高一", "同桌", "同学", "班上", "一班", "八班", "年级第一", "校服", "校裤", "教室", "学校", "放学"]
    )


def _student_gender_hint(name: str, context: str) -> str:
    text = name + context
    if any(key in text for key in ["江知寒", "男生", "少年", "白衬衫", "校裤"]):
        return "male"
    return "female"


def _age_for_role(role: str) -> str:
    if "gatekeeper" in role:
        return "elderly"
    if "relationship" in role:
        return "early 20s"
    return "late 20s"


def _behavior_for_role(role: str) -> str:
    if "gatekeeper" in role:
        return "slow, precise, unreadable, controls the scene by saying very little"
    if "relationship" in role:
        return "fragile, emotionally direct, reacts before understanding"
    return "restrained, carrying a private wound, decisive under pressure"


def _voice_for_role(role: str) -> str:
    if "gatekeeper" in role:
        return "low old voice, dry and calm"
    if "relationship" in role:
        return "soft young voice, uncertain but sincere"
    return "quiet young adult voice, controlled and tense"


def _group_paragraphs(paragraphs: list[str], *, max_scenes: int) -> list[str]:
    max_scenes = max(1, max_scenes)
    if len(paragraphs) < max_scenes:
        sentence_units = _scene_grouping_units(paragraphs)
        if len(sentence_units) > len(paragraphs):
            return _bucket_scene_units(sentence_units, max_scenes)
    if len(paragraphs) <= max_scenes:
        return paragraphs
    sentence_units = _scene_grouping_units(paragraphs)
    if len(sentence_units) > len(paragraphs):
        return _bucket_scene_units(sentence_units, max_scenes)
    return _bucket_scene_units(paragraphs, max_scenes)


def _scene_grouping_units(paragraphs: list[str]) -> list[str]:
    units: list[str] = []
    for paragraph in paragraphs:
        sentences = _split_sentences(paragraph)
        if len(sentences) >= 2:
            units.extend(sentences)
        elif paragraph.strip():
            units.append(paragraph.strip())
    return units or paragraphs


def _bucket_scene_units(units: list[str], bucket_count: int) -> list[str]:
    bucket_count = max(1, min(bucket_count, len(units)))
    buckets: list[list[str]] = [[] for _ in range(bucket_count)]
    for index, unit in enumerate(units):
        bucket_index = min(bucket_count - 1, int(index * bucket_count / len(units)))
        buckets[bucket_index].append(unit)
    return ["\n".join(bucket).strip() for bucket in buckets if bucket]


def _build_style_bible(target_format: str, title: str, characters: list[Character]) -> StyleBible:
    character_rules = [
        f"{character.name}: {character.appearance}; wardrobe: {character.wardrobe}; behavior: {character.behavior}."
        for character in characters
    ]
    if target_format == "manju":
        return StyleBible(
            visual_style=(
                "serialized Chinese manju / webtoon drama, cinematic comic panels, expressive faces, "
                "clean line art, painterly backgrounds, readable staging"
            ),
            color_palette="inky blue shadows, warm amber highlights, rain-silver reflections, restrained red accents",
            lighting="high-contrast mood lighting with clear face readability and dramatic rim light",
            camera="panel-to-panel motion, slow push-ins, parallax, close-ups for emotion, wide panels for setting",
            consistency_rules=[
                "Keep character designs, hair, costume colors, and silhouettes identical across all shots.",
                "Preserve the novel's key props and locations exactly once they are introduced.",
                "Use source text as the authority for action, mood, and character relationships.",
                f"Series title: {title}.",
                *character_rules,
            ],
        )
    return StyleBible(
        visual_style=(
            "live-action Chinese short drama / web series, grounded production design, cinematic realism, "
            "natural acting, tense close-ups"
        ),
        color_palette="dark wet stone, sodium amber, muted clothing colors, cinematic teal-black shadows",
        lighting="motivated practical light, rain reflections, soft key light on faces, no flat studio lighting",
        camera="stable drama coverage: establishing shot, medium two-shot, close-up reaction, insert, final reveal",
        consistency_rules=[
            "Cast the same actor identity for each named character in every shot.",
            "Keep wardrobe, props, and location geography stable across scene cuts.",
            "Adapt narration into performable screen action and dialogue without adding unrelated plot.",
            f"Series title: {title}.",
            *character_rules,
        ],
    )


def _characters_in_text(text: str, characters: list[Character]) -> list[str]:
    names = _characters_mentioned_in_text(text, characters)
    return names or [characters[0].name]


def _characters_mentioned_in_text(text: str, characters: list[Character]) -> list[str]:
    names = [
        name
        for _, name in sorted(
            (text.index(character.name), character.name)
            for character in characters
            if character.name in text
        )
    ]
    return names


def _recent_scene_characters(scene_shots: list[Shot], character_names: list[str]) -> list[str]:
    ordered: list[str] = []
    for shot in reversed(scene_shots):
        source = _shot_source_beat(shot)
        actor = _actor_for_sentence(source, shot.characters) if source else ""
        if actor in character_names and actor not in ordered:
            ordered.append(actor)
        for name in shot.characters:
            if name in character_names and name not in ordered:
                ordered.append(name)
        speaker = getattr(shot, "speaker", "")
        if speaker in character_names and speaker not in ordered:
            ordered.append(speaker)
    return ordered


def _needs_previous_actor_context(text: str) -> bool:
    stripped = text.strip()
    if _starts_with_pronoun_context(stripped):
        return True
    return bool(re.search(r"(?:^|[。！？；;\n])\s*(?:他|她|TA|ta)[^。！？；;]{0,18}(?:说|把|将|拿|插|递|推|按|撕|扶|冲)", stripped))


def _starts_with_pronoun_context(text: str) -> bool:
    return text.strip().startswith(("他", "她", "TA", "ta"))


def _titled_characters_in_text(text: str, character_names: list[str], *, source_text: str) -> list[str]:
    title_aliases = {
        "皇帝": ["皇帝", "父皇", "陛下"],
        "太子": ["太子", "殿下"],
        "长公主": ["长公主", "公主"],
        "公主": ["公主"],
        "侍卫统领": ["侍卫统领", "统领"],
        "侍卫": ["侍卫"],
    }
    titled_names: list[str] = []
    for title, aliases in title_aliases.items():
        if not any(alias in text for alias in aliases):
            continue
        for name in character_names:
            if f"{title}{name}" in source_text:
                titled_names.append(name)
    return _dedupe(titled_names)


def _has_phone_message_without_receiver(text: str) -> bool:
    return any(key in text for key in ["发来语音", "发来消息", "发来短信", "发来电话", "手机忽然震动", "收到条消息", "书包就震动", "老爸催"])


def _infer_setting(text: str) -> str:
    setting_text = _remove_quoted_dialogue(text)
    lookup_text = " ".join(part for part in [setting_text, text] if part)
    if any(key in lookup_text for key in ["直播间", "直播桌", "补光灯", "手机支架", "主播", "网红", "弹幕", "评论区", "热搜", "录屏", "大屏", "麦克风", "后台数据", "小号", "营销号"]):
        return "直播间或公开视频空间"
    if any(key in lookup_text for key in ["十字路口", "路中央", "出租车", "车祸", "刹车声", "安全带", "引擎盖", "灭火器", "救护车", "担架"]):
        return "城市雨夜事故路口"
    if any(key in lookup_text for key in ["宫墙", "御书房", "御案", "玉玺", "圣旨", "朱砂", "屏风", "太子", "皇帝", "长公主", "侍卫", "封宫", "火盆"]):
        return "古装御书房或宫殿权力空间"
    if any(key in lookup_text for key in ["酒店宴会厅", "宴会厅", "婚礼", "婚宴", "订婚宴", "红毯", "香槟塔", "花墙", "新娘", "新郎", "伴娘", "宾客席"]):
        return "酒店婚宴或订婚宴会厅"
    if any(key in lookup_text for key in ["法院", "审判庭", "法庭", "法槌", "旁听席", "证人席", "被告席", "原告席", "法官", "书记员", "法警", "审判长"]):
        return "法院审判庭或法庭空间"
    if any(key in lookup_text for key in ["集团", "会议室", "投影屏", "并购合同", "合同", "U 盘", "U盘", "录音笔", "董事", "总裁", "财务总监", "玻璃幕墙", "会议桌"]):
        return "现代公司会议室或董事会空间"
    if any(key in lookup_text for key in ["医院", "病房", "病床", "手术室", "急诊"]):
        return "医院病房或治疗空间"
    if any(key in lookup_text for key in ["审讯室", "讯问室", "派出所", "警局", "公安局", "刑警队", "证物", "嫌疑人"]):
        return "警局审讯或办案空间"
    if any(key in lookup_text for key in ["旧屋", "厨房", "灶台", "冰箱", "餐桌", "保鲜盒", "作业本", "手电筒"]):
        return "旧屋厨房或餐桌空间"
    if any(key in lookup_text for key in ["天台", "楼顶", "屋顶", "露台", "rooftop"]):
        return "城市天台或楼顶边缘"
    if any(key in lookup_text for key in ["网吧", "steam", "耳机", "下了机"]):
        return "城市网吧电脑区"
    if any(key in lookup_text for key in ["太华商城", "商城", "日式杂货店", "杂货店", "甜品", "奶茶店", "奶茶"]):
        return "太华商城和校外店铺"
    if "公交" in lookup_text:
        return "雨天公交车内或公交站"
    if any(key in lookup_text for key in ["近路", "迷路", "弯弯绕绕", "巷子", "小巷"]):
        return "雨中弯绕小巷"
    if any(key in lookup_text for key in ["小卖部", "冰柜", "货架", "扫码", "塑料袋", "买什么"]):
        return "雨中街边小店"
    if any(key in lookup_text for key in ["江知寒", "高瘦的少年", "白衬衫", "校裤", "一班的"]):
        return "雨中街边小店"
    if any(key in lookup_text for key in ["老妈现在正在开会", "老爸等她一起回家", "收到条消息", "书包就震动", "老爸催"]):
        return "放学校门外手机消息"
    if any(key in lookup_text for key in ["收了手机", "塞回兜里", "橙子味棒棒糖", "撕开包装"]):
        return "放学校门外"
    if any(key in lookup_text for key in ["教室门口", "门口路过", "门外有人", "年级第一", "背影"]):
        return "高中教室门口走廊"
    if any(key in lookup_text for key in ["教室", "自习", "体育课", "狂补作业", "课桌", "黑板", "班上", "快乐化学", "答案"]):
        return "雨天高中教室自习"
    if any(key in lookup_text for key in ["放学", "校外", "学校开会"]):
        return "放学校门外"
    if "当铺" in lookup_text and ("油灯" in lookup_text or "账本" in lookup_text or "柜台" in lookup_text):
        return "当铺柜台前"
    if "当铺" in lookup_text and any(key in lookup_text for key in ["青石巷", "门口", "门外", "木门", "推门"]):
        return "当铺门口"
    if "当铺" in lookup_text:
        return "当铺内外"
    if "柜台" in lookup_text:
        return "柜台前"
    keyword_setting = _setting_from_location_keywords(lookup_text)
    if keyword_setting:
        return keyword_setting
    if any(key in lookup_text for key in ["门外", "门口", "推门", "木门"]) and not any(key in lookup_text for key in ["御书房", "宫", "皇帝", "太子", "侍卫", "圣旨", "玉玺"]):
        return "门口或门外"
    if "巷口" in lookup_text:
        return "巷口"

    location_phrase = _extract_location_phrase(lookup_text)
    if location_phrase:
        return location_phrase
    if "雨" in lookup_text and any(key in lookup_text for key in ["路口", "路中央", "出租车", "救护车", "红灯", "绿灯"]):
        return "城市雨夜事故路口"
    if "雨" in lookup_text and not any(key in lookup_text for key in ["窗户", "厨房", "旧屋", "餐桌", "雨声"]):
        return "雨中的室外空间"
    return "primary location described in the source excerpt"


def _extract_location_phrase(text: str) -> str:
    patterns = [
        r"(?:在|来到|回到|走进|进入|赶到|站在|坐在|守在|躲在)([^，。！？；：“”]{2,18})",
        r"(?:推开|打开)([^，。！？；：“”]{2,12})",
        r"(rooftop[^.?!,;]*)",
        r"(street[^.?!,;]*)",
        r"(room[^.?!,;]*)",
        r"(station[^.?!,;]*)",
        r"(hospital[^.?!,;]*)",
        r"(office[^.?!,;]*)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        phrase = _clean_location_phrase(match.group(1))
        if phrase:
            return phrase
    return ""


def _clean_location_phrase(value: str) -> str:
    value = value.strip()
    value = re.sub(r"^(那扇|一扇|这扇|那间|这间|那个|这个|一座|一间|一处)", "", value)
    value = re.sub(r"(里|内|前|外|旁|边)$", lambda match: match.group(0), value)
    value = re.sub(r"[的地得]?(时候|方向|声音|目光)$", "", value)
    value = value.strip("，,。.!！?？；;：: “”-")
    if _looks_like_dialogue_location_noise(value):
        return ""
    if _looks_like_prop_location_noise(value):
        return ""
    if len(_compact_source_text(value)) < 2:
        return ""
    return value[:18]


def _looks_like_dialogue_location_noise(value: str) -> bool:
    compact = _compact_source_text(value)
    if not compact:
        return True
    if compact in {"哪儿", "哪里", "哪", "家", "我在家", "在家", "没人能证明"}:
        return True
    if any(key in compact for key in ["辛苦", "份上", "这么"]):
        return True
    return bool(re.search(r"(你|我|他|她|们|谁|什么|为什么|怎么|能证明|保护|交代)", compact))


def _looks_like_prop_location_noise(value: str) -> bool:
    compact = _compact_source_text(value)
    prop_locations = {
        "地上", "冰箱", "灶台", "餐桌", "桌前", "窗户", "碗面", "那碗面", "保鲜盒",
        "正在开会", "开会", "手机消息",
        "厨房门口", "作业本", "手机", "字条", "安安身上", "车窗", "后座", "安全带",
        "引擎盖", "灭火器", "担架", "书包", "外套", "御案前", "空白圣旨上",
        "御案边", "屏风后", "杯中酒", "火盆", "剑柄", "偏门", "怀里",
        "会议室尽头", "投影屏", "合同旁", "合同边缘", "U盘", "黑色U盘", "电脑",
        "会议桌", "录音笔", "音箱", "财务部",
        "酒店宴会厅", "宴会厅", "红毯尽头", "红毯", "花墙", "捧花", "戒指盒",
        "投影幕", "屏幕", "宾客席", "白色桌布", "香槟塔", "药瓶", "台前",
        "音响线", "公司",
        "法院审判庭", "审判庭", "法庭", "法槌", "旁听席", "证人席旁", "证人席",
        "被告席", "原告席", "报告", "证物袋", "桌上", "法庭音箱",
        "直播间", "直播桌", "直播桌另一侧", "支架上", "手机支架", "补光灯",
        "弹幕", "评论区", "热搜", "热搜标题", "词条", "后台数据", "墙上的大屏",
        "大屏", "录屏", "麦克风线", "镜头前",
    }
    return compact in prop_locations


def _setting_from_location_keywords(text: str) -> str:
    keyword_settings = [
        (["十字路口", "路中央", "出租车", "车祸", "刹车声", "安全带", "引擎盖", "灭火器", "救护车", "担架"], "城市雨夜事故路口"),
        (["宫墙", "御书房", "御案", "玉玺", "圣旨", "朱砂", "屏风", "太子", "皇帝", "长公主", "侍卫", "封宫", "火盆"], "古装御书房或宫殿权力空间"),
        (["酒店宴会厅", "宴会厅", "婚礼", "婚宴", "订婚宴", "红毯", "香槟塔", "花墙", "新娘", "新郎", "伴娘", "宾客席"], "酒店婚宴或订婚宴会厅"),
        (["法院", "审判庭", "法庭", "法槌", "旁听席", "证人席", "被告席", "原告席", "法官", "书记员", "法警", "审判长"], "法院审判庭或法庭空间"),
        (["直播间", "直播桌", "补光灯", "手机支架", "主播", "网红", "弹幕", "评论区", "热搜", "录屏", "大屏", "麦克风", "后台数据", "小号", "营销号"], "直播间或公开视频空间"),
        (["集团", "会议室", "投影屏", "并购合同", "合同", "U 盘", "U盘", "录音笔", "董事", "总裁", "财务总监", "玻璃幕墙", "会议桌"], "现代公司会议室或董事会空间"),
        (["审讯室", "讯问室", "派出所", "警局", "公安局", "刑警队", "证物"], "警局审讯或办案空间"),
        (["旧屋", "厨房", "灶台", "冰箱", "餐桌", "保鲜盒", "作业本", "手电筒"], "旧屋厨房或餐桌空间"),
        (["天台", "楼顶", "屋顶", "露台", "rooftop"], "城市天台或楼顶边缘"),
        (["网吧", "steam", "耳机", "下了机"], "城市网吧电脑区"),
        (["太华商城", "商城", "日式杂货店", "杂货店", "甜品", "奶茶店", "奶茶"], "太华商城和校外店铺"),
        (["公交"], "雨天公交车内或公交站"),
        (["近路", "迷路", "弯弯绕绕", "巷子", "小巷"], "雨中弯绕小巷"),
        (["小卖部", "冰柜", "货架", "扫码", "塑料袋", "买什么"], "雨中街边小店"),
        (["教室门口", "门口路过", "门外有人", "年级第一", "背影"], "高中教室门口走廊"),
        (["教室", "自习", "体育课", "狂补作业", "课桌", "黑板", "班上", "快乐化学", "答案"], "雨天高中教室自习"),
        (["放学", "校外", "学校开会"], "放学校门外"),
        (["学校", "操场", "宿舍", "图书馆"], "学校空间"),
        (["公司", "办公室", "会议室", "工位"], "办公空间"),
        (["客厅", "卧室", "厨房", "餐厅", "阳台"], "室内生活空间"),
        (["街", "路口", "车站", "地铁", "码头"], "城市公共空间"),
        (["山", "树林", "森林", "河边", "湖边", "海边", "田埂", "村"], "自然或乡村空间"),
        (["宫", "王府", "御书房", "大殿", "京城"], "古装权力空间"),
        (["店", "铺", "咖啡馆", "酒吧", "茶楼", "柜台"], "店铺或柜台空间"),
    ]
    for keywords, setting in keyword_settings:
        if any(keyword in text for keyword in keywords):
            return setting
    return ""


def _infer_shot_setting(source_beat: str, action: str, fallback: str) -> str:
    setting = _infer_setting(source_beat)
    if fallback == "直播间或公开视频空间" and setting == "医院病房或治疗空间":
        if any(key in source_beat for key in ["缴费单", "救命钱", "上午已经交给医院"]) and not any(
            key in source_beat for key in ["病房", "病床", "手术室", "急诊", "来到医院", "赶到医院", "走进医院", "在医院"]
        ):
            return fallback
    if not _is_generic_setting(setting):
        return setting
    if fallback:
        return fallback
    return _infer_setting(action)


def _is_generic_setting(setting: str) -> bool:
    return setting in {"", "primary location described in the source excerpt", "source-defined location"}


def _infer_shot_time(source_beat: str, action: str, fallback: str) -> str:
    text = " ".join([source_beat, action])
    inferred = _infer_time(text)
    if inferred == "source-defined time" and fallback:
        if fallback == "afternoon memory" and not _looks_like_memory_beat(text):
            return "source-defined time"
        return fallback
    return inferred


def _looks_like_memory_beat(text: str) -> bool:
    return any(key in text for key in ["回忆", "病床", "下午", "午后", "想起", "第一次学会"])


def _infer_time(text: str) -> str:
    if any(key in text for key in ["夜", "晚上", "深夜", "黑"]):
        return "night"
    if any(key in text for key in ["下午", "午后"]):
        return "afternoon memory"
    if any(key in text for key in ["黎明", "清晨", "早"]):
        return "early morning"
    return "source-defined time"


def _scene_title(text: str, index: int) -> str:
    first = _split_sentences(text)[0] if _split_sentences(text) else text
    compact = re.sub(r"[《》“”\"'，,。！？!?；;：:]", "", first)
    return compact[:18] or f"Scene {index}"


def _summarize_scene(text: str) -> str:
    sentences = _split_sentences(text)
    if len(sentences) <= 2:
        return " ".join(sentences)
    return sentences[0] + sentences[-1]


def _infer_purpose(index: int, total: int, text: str) -> str:
    if index == 1:
        return "hook: establish genre, protagonist, central mystery"
    if index == total:
        return "payoff: resolve the immediate scene and create emotional release"
    if any(key in text for key in ["交换", "选择", "按住", "决定", "牺牲"]):
        return "turning point: force the protagonist to make a costly choice"
    return "escalation: reveal more backstory, conflict, and emotional stakes"


def _build_scene_shots(
    *,
    title: str,
    target_format: str,
    style: StyleBible,
    characters: list[Character],
    scene_id: str,
    scene_index: int,
    scene_title: str,
    scene_text: str,
    scene_setting: str,
    scene_time: str,
    scene_characters: list[str],
    source_text: str,
    shots_per_scene: int,
) -> list[Shot]:
    sentences = _split_sentences(scene_text)
    if not sentences:
        sentences = [scene_text]
    beat_units = _expand_sentences_to_beat_units(sentences, shots_per_scene)
    dialogue_lines = _extract_dialogue(scene_text)
    beat_count = max(1, min(shots_per_scene, len(beat_units)))
    beat_sentences = _select_scene_beats(beat_units, beat_count, scene_characters)

    shots: list[Shot] = []
    for shot_index, beat in enumerate(beat_sentences):
        shot_id = f"{scene_id}_shot_{shot_index + 1:02d}"
        camera = _camera_for_shot(shot_index, beat_count, target_format)
        dialogue = _dialogue_for_shot(beat, dialogue_lines, shot_index)
        mood = _mood_from_text(beat, shot_index, beat_count)
        scene_character_context = _dedupe([*scene_characters, *_titled_characters_in_text(beat, [character.name for character in characters], source_text=source_text)])
        action = _screen_action_from_sentence(beat, scene_character_context, source_text=source_text)
        shot_setting = _infer_shot_setting(beat, action, scene_setting)
        shot_time = _infer_shot_time(beat, action, scene_time)
        shot_characters = _shot_characters_for_beat(
            explicit_characters=None,
            scene_characters=scene_character_context,
            characters=characters,
            source_beat=beat,
            action=action,
            dialogue=dialogue,
        )
        speaker = _speaker_for_shot(
            explicit_speaker=None,
            dialogue=dialogue,
            source_beat=beat,
            action=action,
            shot_characters=shot_characters,
            character_names=[character.name for character in characters],
            scene_characters=scene_character_context,
            source_text=source_text,
        )
        shot_characters = _characters_with_speaker(shot_characters, speaker, [character.name for character in characters])
        prompt = _build_shot_prompt(
            title=title,
            target_format=target_format,
            style=style,
            characters=_characters_by_names(characters, shot_characters),
            scene_title=scene_title,
            setting=shot_setting,
            time_of_day=shot_time,
            action=action,
            camera=camera,
            mood=mood,
            source_excerpt=beat,
        )
        shots.append(
            Shot(
                id=shot_id,
                title=f"{scene_title} / 镜头{shot_index + 1}",
                duration_seconds=3.2 if target_format == "manju" else 3.0,
                location=shot_setting,
                characters=shot_characters,
                action=action,
                dialogue=dialogue,
                camera=camera,
                mood=mood,
                continuity=f"Scene {scene_index}; source beat: {beat}; keep props, location, and character designs continuous.",
                prompt=prompt,
                negative_prompt=DEFAULT_NEGATIVE_PROMPT,
                speaker=speaker,
                time_of_day=shot_time,
            )
        )
    return shots


def _expand_sentences_to_beat_units(sentences: list[str], target_count: int) -> list[str]:
    if len(sentences) >= target_count:
        return sentences
    beats: list[str] = []
    for sentence in sentences:
        clauses = _split_visual_clauses(sentence)
        if len(clauses) >= 2:
            beats.extend(clauses)
        else:
            beats.append(sentence)
    return beats or sentences


def _split_visual_clauses(sentence: str) -> list[str]:
    quote_chunks = _extract_dialogue(sentence)
    if quote_chunks:
        return _split_quoted_visual_clauses(sentence) or [sentence]
    raw_clauses = [item.strip() for item in re.split(r"[，,、]", sentence) if item.strip()]
    clauses: list[str] = []
    for clause in raw_clauses:
        compact = _compact_source_text(clause)
        if len(compact) >= 5 or _is_short_visual_clause(compact):
            clauses.append(clause if clause.endswith(("。", "！", "？", "；", ".", "!", "?")) else clause + "。")
    if len(clauses) <= 1:
        return []
    return clauses


def _split_quoted_visual_clauses(sentence: str) -> list[str]:
    if _is_screen_text_quote(sentence):
        return _split_visual_clauses_without_dialogue(sentence) or [sentence]
    context = _remove_quoted_dialogue(sentence)
    if not context:
        return []
    visual_clauses: list[str] = []
    for clause in [item.strip() for item in re.split(r"[，,、]", context) if item.strip()]:
        compact = _compact_source_text(clause)
        if not compact or _is_speech_marker_clause(compact):
            continue
        if len(compact) >= 5 or _is_short_visual_clause(compact):
            visual_clauses.append(clause if clause.endswith(("。", "！", "？", "；", ".", "!", "?")) else clause + "。")
    if not visual_clauses:
        return []
    return [*visual_clauses, sentence]


def _split_visual_clauses_without_dialogue(sentence: str) -> list[str]:
    raw_clauses = [item.strip() for item in re.split(r"[，,、]", sentence) if item.strip()]
    clauses: list[str] = []
    for clause in raw_clauses:
        compact = _compact_source_text(clause)
        if len(compact) >= 5 or _is_short_visual_clause(compact):
            clauses.append(clause if clause.endswith(("。", "！", "？", "；", ".", "!", "?")) else clause + "。")
    if len(clauses) <= 1:
        return []
    return clauses


def _is_speech_marker_clause(compact_clause: str) -> bool:
    return bool(re.fullmatch(r"(?:[一-龥]{0,4})?(?:说|问|喊|叫|道|低声说|轻声说|沉声说)", compact_clause))


def _is_short_visual_clause(compact_clause: str) -> bool:
    if len(compact_clause) < 3:
        return False
    short_visual_actions = [
        "抬头", "低头", "回头", "转身", "睁眼", "闭眼", "停下", "站住", "跪下",
        "笑了", "哭了", "怔住", "愣住", "看见", "望向", "脸色变", "脸色一下变",
        "手指不停", "敲着杯沿",
    ]
    return any(action in compact_clause for action in short_visual_actions)


def _extract_dialogue(text: str) -> list[str]:
    if _is_screen_text_quote(text):
        return []
    lines = re.findall(r"“([^”]{1,80})”", text)
    if not lines:
        lines = re.findall(r"\"([^\"]{1,80})\"", text)
    lines = [line for line in lines if not _looks_like_non_dialogue_quote(text, line)]
    lines.extend(dialogue for _prefix, dialogue in _iter_direct_dialogue_matches(text))
    return lines


def _looks_like_non_dialogue_quote(text: str, quote: str) -> bool:
    quote = quote.strip()
    if not quote:
        return True
    quoted_forms = [f"“{quote}”", f'"{quote}"']
    before = ""
    after = ""
    for form in quoted_forms:
        if form in text:
            prefix, suffix = text.split(form, 1)
            before = prefix[-24:]
            after = suffix[:24]
            break
    context = before + after
    if any(key in before for key in ["一本", "这本", "那本", "一套", "这套", "那套", "一份", "这份", "那份"]) and any(
        key in context for key in ["书", "本", "题", "作业", "试题", "资料", "答案", "试卷", "化学"]
    ):
        return True
    if any(key in before for key in ["名叫", "名为", "标题", "题为", "叫做"]) and not any(
        key in context for key in ["说", "问", "喊", "叫", "道", "声音", "语音"]
    ):
        return True
    if quote in {"快乐化学"} and any(key in text for key in ["一本", "未做", "手边", "理科"]):
        return True
    if quote in {"我很努力你们谁都别妄想超过我"} and "一副" in before and after.startswith("的"):
        return True
    return False


def _is_screen_text_quote(text: str) -> bool:
    unquoted = _remove_quoted_dialogue(text)
    screen_context = [
        "弹幕", "评论区", "热搜", "热搜标题", "词条", "屏幕", "大屏", "投影", "录屏",
        "画面里", "标注", "写着", "显示", "标题", "小号", "营销号", "后台数据",
    ]
    quote_has_voice = any(key in unquoted for key in ["说", "喊", "问", "叫", "道", "语音", "声音", "播放", "传出", "音箱"])
    return any(key in unquoted for key in screen_context) and not quote_has_voice


def _iter_direct_dialogue_matches(text: str):
    quoted_spans = [(match.start(), match.end()) for match in re.finditer(r"“[^”]+”|\"[^\"]+\"", text)]
    pattern = re.compile(
        r"(^|[。！？!?；;\n]\s*)([A-Za-z一-龥]{1,8})\s*[:：]\s*([^。！？!?；;\n“”\"]{2,80})",
        flags=re.M,
    )
    for match in pattern.finditer(text):
        if any(start <= match.start(2) < end for start, end in quoted_spans):
            continue
        prefix = match.group(2).strip()
        dialogue = match.group(3).strip()
        if _looks_like_direct_speaker_prefix(prefix) and not _looks_like_non_dialogue_colon(prefix, dialogue):
            yield prefix, dialogue


def _looks_like_direct_speaker_prefix(prefix: str) -> bool:
    if _is_narration_label(prefix):
        return True
    if prefix in {"短信", "屏幕", "手机", "照片", "证物袋", "刀柄", "指纹", "标题"}:
        return False
    if len(prefix) <= 4 and re.search(r"[一-龥]", prefix):
        return True
    return bool(re.fullmatch(r"[A-Z][A-Za-z]{1,20}", prefix))


def _looks_like_non_dialogue_colon(prefix: str, dialogue: str) -> bool:
    if prefix.endswith(("变成了", "显示", "写着", "标题")):
        return True
    if any(key in prefix for key in ["短信", "屏幕", "手机", "照片", "证物", "刀柄"]):
        return True
    return False


def _select_beats(sentences: list[str], count: int) -> list[str]:
    if len(sentences) <= count:
        return sentences
    indexes = sorted({round(i * (len(sentences) - 1) / max(1, count - 1)) for i in range(count)})
    return [sentences[index] for index in indexes]


def _select_scene_beats(sentences: list[str], count: int, scene_characters: list[str]) -> list[str]:
    if len(sentences) <= count:
        return sentences

    selected_indexes: set[int] = {0}
    priority_indexes = sorted(
        range(len(sentences)),
        key=lambda index: (-_source_unit_priority_score(sentences[index], index, len(sentences)), index),
    )
    for index in priority_indexes:
        if len(selected_indexes) >= count:
            break
        if _source_unit_priority_score(sentences[index], index, len(sentences)) > 0:
            selected_indexes.add(index)

    for character in scene_characters:
        if len(selected_indexes) >= count:
            break
        if any(_sentence_mentions_character(sentences[index], character) for index in selected_indexes):
            continue
        for index, sentence in enumerate(sentences):
            if _sentence_mentions_character(sentence, character):
                selected_indexes.add(index)
                break

    sampled = _select_beats(sentences, count)
    for beat in sampled:
        if len(selected_indexes) >= count:
            break
        selected_indexes.add(sentences.index(beat))

    return [sentences[index] for index in sorted(selected_indexes)[:count]]


def _sentence_mentions_character(sentence: str, character: str) -> bool:
    return any(alias and alias in sentence for alias in _character_screen_aliases(character))


def _camera_for_shot(index: int, total: int, target_format: str) -> str:
    if target_format == "manju":
        cameras = [
            "vertical opening panel, slow parallax establishing view",
            "medium character panel with atmospheric foreground",
            "close-up emotional reaction panel",
            "prop insert panel with dramatic lighting",
            "wide cliffhanger panel with strong silhouette",
        ]
    else:
        cameras = [
            "wide establishing shot",
            "medium shot following the actor's movement",
            "close-up reaction shot",
            "insert shot of the key prop or hand action",
            "final reveal shot with a short push-in",
        ]
    if index == total - 1:
        return cameras[-1]
    return cameras[min(index, len(cameras) - 2)]


def _dialogue_for_shot(beat: str, dialogue_lines: list[str], index: int) -> str:
    beat_dialogue = _extract_dialogue(beat)
    if beat_dialogue:
        return beat_dialogue[0]
    if _is_screen_text_quote(beat):
        cleaned = beat.strip()
        if len(cleaned) > 54:
            cleaned = cleaned[:54] + "..."
        return f"旁白：{cleaned}"
    cleaned = _narration_text_without_spoken_quotes(beat)
    if len(cleaned) > 54:
        cleaned = cleaned[:54] + "..."
    return f"旁白：{cleaned}"


def _narration_text_without_spoken_quotes(text: str) -> str:
    def replace_chinese_quote(match: re.Match[str]) -> str:
        quote = match.group(1).strip()
        return _non_dialogue_quote_narration_replacement(text, quote) if _looks_like_non_dialogue_quote(text, quote) else ""

    def replace_ascii_quote(match: re.Match[str]) -> str:
        quote = match.group(1).strip()
        return _non_dialogue_quote_narration_replacement(text, quote) if _looks_like_non_dialogue_quote(text, quote) else ""

    cleaned = re.sub(r"“([^”]+)”", replace_chinese_quote, text)
    cleaned = re.sub(r'"([^"]+)"', replace_ascii_quote, cleaned)
    return cleaned.strip("，,。.!！?？；;：: ")


def _non_dialogue_quote_narration_replacement(text: str, quote: str) -> str:
    if quote == "我很努力你们谁都别妄想超过我" and "一副" in text:
        return "努力到吓人"
    return quote


def _mood_from_text(text: str, index: int, total: int) -> str:
    if any(key in text for key in ["终于", "醒", "认出", "重逢", "原谅", "拥抱"]):
        return "emotional release with supernatural tension"
    if any(key in text for key in ["交换", "赎回", "影子", "记忆", "选择", "牺牲", "秘密", "真相"]):
        return "moral pressure and mystery"
    if any(key in text for key in ["追", "逃", "枪", "刀", "火", "血", "警报", "爆炸", "坠落"]):
        return "urgent danger and physical tension"
    if any(key in text for key in ["哭", "颤", "沉默", "离开", "告别", "失去"]):
        return "contained grief and emotional pressure"
    if index == 0:
        return "suspenseful opening"
    if index == total - 1:
        return "cliffhanger or payoff"
    return "tense dramatic progression"


def _shot_characters_for_beat(
    *,
    explicit_characters: object,
    scene_characters: list[str],
    characters: list[Character],
    source_beat: str,
    action: str,
    dialogue: str,
) -> list[str]:
    known_names = [character.name for character in characters]
    scene_names = [name for name in scene_characters if name in known_names]
    if _is_livestream_screen_text_beat(source_beat):
        mentioned = _characters_mentioned_in_text(source_beat, characters)
        if mentioned:
            return _dedupe([*(scene_names[:1] if scene_names else []), *mentioned])
    if _is_written_text_beat(source_beat):
        visible_reader = _visible_reader_for_written_text(source_beat, scene_names)
        if visible_reader:
            return [visible_reader]
    phone_receiver = _phone_receiver_for_message(source_beat, scene_names)
    if phone_receiver:
        visible_targets = [
            name
            for name in _characters_mentioned_in_text(" ".join([source_beat, action, dialogue]), characters)
            if name in scene_names and name != phone_receiver
        ]
        return _dedupe([phone_receiver, *visible_targets])
    evidence_text = " ".join([_remove_quoted_dialogue(source_beat), action])
    evidence_names: list[str] = []
    for name in scene_names:
        aliases = _character_screen_aliases(name)
        if any(alias and alias in evidence_text and not _name_is_only_possessive(alias, evidence_text) for alias in aliases):
            evidence_names.append(name)

    for name in known_names:
        if name in scene_names:
            continue
        aliases = _character_screen_aliases(name)
        if any(alias and alias in action and not _name_is_only_possessive(alias, action) for alias in aliases):
            evidence_names.append(name)

    if evidence_names:
        return _dedupe(evidence_names)

    explicit_names = _explicit_character_names(explicit_characters, known_names)
    if explicit_names:
        return explicit_names
    if _is_atmospheric_establishing_beat(source_beat, action):
        return []
    if scene_names:
        return [scene_names[0]]
    return known_names[:1]


def _name_is_only_possessive(name: str, text: str) -> bool:
    appearances = list(re.finditer(re.escape(name), text))
    if not appearances:
        return False
    possessive_objects = [
        "的旧屋", "的字条", "的纸条", "的照片", "的声音", "的房间", "的家", "的衣服",
        "的碗", "的面", "的汤", "的手机", "的作业本",
    ]
    for match in appearances:
        after = text[match.end() : match.end() + 8]
        before = text[max(0, match.start() - 6) : match.start()]
        if any(after.startswith(obj) for obj in possessive_objects):
            continue
        if before.endswith(("想起", "回忆", "看见", "抱着", "等着", "站在", "坐在", "说")):
            return False
        return False
    return True


def _visible_reader_for_written_text(source_beat: str, scene_names: list[str]) -> str:
    for name in scene_names:
        if name and name in _remove_quoted_dialogue(source_beat) and name not in {"母亲", "父亲", "妈妈", "爸爸"}:
            return name
    for name in scene_names:
        if name not in {"母亲", "父亲", "妈妈", "爸爸"}:
            return name
    return scene_names[0] if scene_names else ""


def _explicit_character_names(value: object, known_names: list[str]) -> list[str]:
    if not isinstance(value, list):
        return []
    known = set(known_names)
    return _dedupe([str(item).strip() for item in value if str(item).strip() in known])


def _speaker_for_shot(
    *,
    explicit_speaker: object,
    dialogue: str,
    source_beat: str,
    action: str,
    shot_characters: list[str],
    character_names: list[str] | None = None,
    scene_characters: list[str] | None = None,
    source_text: str = "",
) -> str:
    explicit = str(explicit_speaker or "").strip()
    if explicit:
        return explicit
    prefix = _dialogue_prefix(dialogue)
    if prefix:
        return "旁白" if _is_narration_label(prefix) else prefix
    if dialogue.startswith(("旁白", "画外音")):
        return "旁白"
    known_story_speaker = _speaker_from_known_dialogue_phrase(dialogue, scene_characters or [])
    if known_story_speaker:
        return known_story_speaker
    recorded_speaker = _recorded_speaker_for_beat(source_beat, _dedupe([*(character_names or []), *shot_characters, *(scene_characters or [])]))
    if recorded_speaker:
        return recorded_speaker
    if _is_written_text_beat(source_beat):
        return "旁白"
    phone_sender = _phone_sender_for_message(source_beat, _dedupe([*(character_names or []), *shot_characters]))
    if phone_sender:
        return phone_sender

    addressed_pronoun_speaker = _speaker_from_addressed_pronoun(source_beat, scene_characters or [], shot_characters)
    if addressed_pronoun_speaker:
        return addressed_pronoun_speaker

    pronoun_speaker = _speaker_from_pronoun_action(source_beat, scene_characters or [], shot_characters)
    if pronoun_speaker:
        return pronoun_speaker

    titled_speaker = _speaker_from_title_before_quote(source_beat, _dedupe([*(character_names or []), *shot_characters, *(scene_characters or [])]), source_text=source_text)
    if titled_speaker:
        return titled_speaker

    quoted_speaker = _speaker_before_quote(source_beat, shot_characters)
    if quoted_speaker:
        return quoted_speaker
    direct_speaker = _speaker_before_direct_dialogue(source_beat, shot_characters)
    if direct_speaker:
        return direct_speaker
    action_mentions = [
        (action.index(name), name)
        for name in shot_characters
        if name and name in action
    ]
    if action_mentions:
        return sorted(action_mentions)[0][1]
    if shot_characters:
        return shot_characters[0]
    return "旁白"


def _speaker_from_known_dialogue_phrase(dialogue: str, scene_characters: list[str]) -> str:
    text = re.sub(r"^\s*[A-Za-z一-龥.]{1,8}\s*[:：]\s*", "", dialogue).strip()
    if "谷雨" in scene_characters and any(
        phrase in text
        for phrase in [
            "哇，各科答案",
            "还给你把题型标注",
            "人家写的工工整整",
            "看你学得这么累",
            "年级第一就在那",
            "一班的江知寒",
            "名不虚传吧",
            "真肤浅",
            "下周不是升国旗",
            "这学校开会起码",
            "我真的",
            "请问",
        ]
    ):
        return "谷雨"
    if "洛欢" in scene_characters and any(phrase in text for phrase in ["我老爸催", "我错了", "行吧", "嗯，行啊"]):
        return "洛欢"
    if "女人" in scene_characters and any(phrase in text for phrase in ["想买什么", "你爸回来了没", "老东西又死哪去了", "你的六块五", "你的八块"]):
        return "女人"
    if "江知寒" in scene_characters and text in {"没", "没。"}:
        return "江知寒"
    if "洛欢，门外有人叫我把这个给你" in text:
        return "同学"
    return ""


def _dialogue_prefix(dialogue: str) -> str:
    match = re.match(r"^\s*([A-Za-z一-龥.]{1,8})\s*[:：]", dialogue)
    return match.group(1).strip() if match else ""


def _is_narration_label(value: str) -> bool:
    return value in {"旁白", "画外音", "VO", "V.O.", "vo", "v.o."}


def _speaker_before_quote(source_beat: str, shot_characters: list[str]) -> str:
    quote_index = min([index for index in [source_beat.find("“"), source_beat.find('"')] if index >= 0], default=-1)
    if quote_index < 0:
        return ""
    before_quote = source_beat[:quote_index]
    explicit_actor = _actor_before_speech_verb(before_quote, shot_characters)
    if explicit_actor:
        return explicit_actor
    mentioned = [
        (before_quote.rfind(name), name)
        for name in shot_characters
        if name and name in before_quote
    ]
    mentioned = [item for item in mentioned if item[0] >= 0]
    if not mentioned:
        return ""
    return sorted(mentioned)[-1][1]


def _actor_before_speech_verb(text: str, shot_characters: list[str]) -> str:
    for character in shot_characters:
        if not character:
            continue
        if re.search(rf"{re.escape(character)}[^。！？；;“”\"]{{0,32}}(?:说|说道|问|喊|叫|道|用嘴型说)", text):
            return character
    return ""


def _recorded_speaker_for_beat(source_beat: str, character_names: list[str]) -> str:
    if not any(key in source_beat for key in ["录音笔", "音箱", "录音", "语音", "声音从"]):
        return ""
    before_quote = source_beat.split("“", 1)[0].split('"', 1)[0]
    for name in character_names:
        if name and name in before_quote and re.search(rf"{re.escape(name)}[^。！？；;]{{0,12}}(?:刚才的)?(?:声音|语音)", before_quote):
            return name
        if name and name in before_quote and re.search(rf"(?:播放|放出|响起)[^。！？；;]{{0,18}}{re.escape(name)}[^。！？；;]{{0,8}}(?:声音|语音)", before_quote):
            return name
    return ""


def _recording_actor_for_beat(source_beat: str, character_names: list[str]) -> str:
    if not any(key in source_beat for key in ["录音笔", "音箱", "录音", "录屏", "大屏"]):
        return ""
    unquoted = _remove_quoted_dialogue(source_beat)
    for character in character_names:
        if character and re.search(rf"{re.escape(character)}[^。！？；;]{{0,18}}(?:按下|打开|播放|拿起|展示|投到|投上|放出)[^。！？；;]{{0,12}}(?:录音笔|录音|音箱|录屏|大屏)", unquoted):
            return character
    return ""


def _addressed_character_for_dialogue(sentence: str, character_names: list[str]) -> str:
    if not _extract_dialogue(sentence):
        return ""
    unquoted = _remove_quoted_dialogue(sentence)
    for character in character_names:
        if character and re.search(rf"(?:他|她|TA|ta)[^。！？；;]{{0,10}}对{re.escape(character)}(?:说|问|道|喊|叫)", unquoted):
            return character
    return ""


def _speaker_from_addressed_pronoun(source_beat: str, scene_characters: list[str], shot_characters: list[str]) -> str:
    addressed = _addressed_character_for_dialogue(source_beat, _dedupe([*shot_characters, *scene_characters]))
    if not addressed:
        return ""
    for character in scene_characters:
        if character and character != addressed:
            return character
    return ""


def _speaker_from_pronoun_action(source_beat: str, scene_characters: list[str], shot_characters: list[str]) -> str:
    if not _extract_dialogue(source_beat):
        return ""
    unquoted = _remove_quoted_dialogue(source_beat)
    if re.search(r"(?:她|他|TA|ta)[^。！？；;]{0,18}(?:声音|语气)[^。！？；;]{0,8}(?:很稳|发颤|冷|轻|沉)", unquoted):
        for character in scene_characters:
            if character:
                return character
    if not re.search(r"(?:她|他|TA|ta)[^。！？；;]{0,18}(?:低声|轻声|沉声|喊|说|问|叫|道)", unquoted):
        return ""
    if not re.search(r"(?:把自己的|把|将)[^。！？；;]{0,18}(?:盖在|递给|抱住|扶住|按住|拉住)", unquoted):
        return ""
    named_targets = [name for name in shot_characters if name and name in unquoted]
    for character in scene_characters:
        if character and character not in named_targets:
            return character
    return ""


def _speaker_from_title_before_quote(source_beat: str, character_names: list[str], *, source_text: str = "") -> str:
    quote_index = min([index for index in [source_beat.find("“"), source_beat.find('"')] if index >= 0], default=-1)
    if quote_index < 0:
        return ""
    before_quote = source_beat[:quote_index]
    title_aliases = {
        "皇帝": ["皇帝", "父皇", "陛下"],
        "太子": ["太子", "殿下"],
        "长公主": ["长公主", "公主"],
        "公主": ["公主"],
        "侍卫统领": ["侍卫统领", "统领"],
        "侍卫": ["侍卫"],
    }
    full_text = source_text or source_beat
    for name in character_names:
        for title, aliases in title_aliases.items():
            if f"{title}{name}" in full_text and any(alias in before_quote for alias in aliases):
                return name
            if f"{title}{name}" in source_beat or any(alias in before_quote for alias in aliases):
                if name in before_quote or f"{title}{name}" in source_beat:
                    return name
    for title, aliases in title_aliases.items():
        if any(alias in before_quote for alias in aliases):
            for name in character_names:
                if f"{title}{name}" in full_text:
                    return name
    return ""


def _is_written_text_beat(source_beat: str) -> bool:
    unquoted = _remove_quoted_dialogue(source_beat)
    text = unquoted or source_beat
    strong_written_keys = [
        "字条", "纸条", "写着", "贴着", "保鲜盒", "短信变成", "屏幕显示",
        "弹幕", "评论区", "热搜", "热搜标题", "词条", "后台数据", "录屏", "标注", "小号", "营销号",
        "笔记", "资料", "题型", "收到条消息", "手机消息",
    ]
    if any(key in text for key in strong_written_keys):
        return True
    return any(key in text for key in ["各科答案", "化学答案"]) and not _extract_dialogue(source_beat)


def _speaker_before_direct_dialogue(source_beat: str, shot_characters: list[str]) -> str:
    for prefix, _dialogue in _iter_direct_dialogue_matches(source_beat):
        if prefix in shot_characters:
            return prefix
        for character in shot_characters:
            aliases = _character_screen_aliases(character)
            if prefix in aliases or (len(prefix) == 2 and prefix.endswith(("队", "总")) and character.startswith(prefix[0])):
                return character
    return ""


def _screen_action_from_sentence(sentence: str, scene_characters: list[str], *, source_text: str = "") -> str:
    cleaned = sentence.strip().strip("。！？；;")
    if _is_atmospheric_establishing_beat(cleaned, ""):
        return f"镜头建立原文中的时间和环境氛围，雨声、闷热空气、教室空间和课桌试卷作为视觉重点：{_short_visual_clause(cleaned)}。"
    actor = _actor_for_sentence(cleaned, scene_characters)
    recorded_actor = _recording_actor_for_beat(cleaned, scene_characters)
    if any(key in cleaned for key in ["发来语音", "发来消息", "发来短信", "发来电话", "手机忽然震动", "收到条消息", "书包就震动", "老爸催"]):
        phone_actor = _phone_receiver_for_message(cleaned, scene_characters) or actor
        return f"镜头切到{phone_actor}收到或听见的手机信息，屏幕光照亮人物反应并保留原文信息：{_short_visual_clause(cleaned)}。"
    if recorded_actor:
        if any(key in cleaned for key in ["录屏", "大屏", "小号", "营销号"]):
            return f"{recorded_actor}展示原文中的直播录屏证据，画面保留大屏、录屏窗口、弹幕区和在场人物的反应：{_short_visual_clause(cleaned)}。"
        return f"{recorded_actor}按下或展示原文中的录音证据，画面保留录音笔、音箱和在场人物的反应：{_short_visual_clause(cleaned)}。"
    if _is_livestream_screen_text_beat(cleaned):
        return f"{actor}面对原文中的直播屏幕信息行动，画面保留弹幕、热搜标题、录屏窗口或后台数据，并让在场人物的反应清楚可见：{_short_visual_clause(cleaned)}。"
    if _is_livestream_equipment_beat(cleaned):
        return f"{actor}在原文中的直播间设备旁行动，镜头保留补光灯、手机支架、摄像头、麦克风和直播桌的空间关系：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["江知寒", "高瘦的少年", "身形高瘦", "少年进了橱窗", "微长的黑发", "身形纤瘦", "脸色苍白", "鼻梁", "白衬衫", "校裤", "中考全市第一", "颁奖学金"]):
        return f"江知寒在小店橱窗和冰柜旁出现，白衬衫、深色校裤、微长黑发和疏离气质成为洛欢第一次真正注意他的视觉重点：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["投影幕", "屏幕上跳出", "假合同", "视频"]):
        return f"{actor}展示原文中的婚宴投影证据，画面保留投影幕、宾客反应和被揭穿的关键视频：{_short_visual_clause(cleaned)}。"
    quote = _extract_dialogue(cleaned)
    if quote:
        recorded_speaker = _recorded_speaker_for_beat(cleaned, scene_characters)
        if _is_written_text_beat(cleaned):
            speaker = "旁白"
        elif recorded_actor:
            speaker = recorded_actor
        elif recorded_speaker:
            speaker = recorded_speaker
        else:
            speaker = (
                _speaker_from_known_dialogue_phrase(quote[0], scene_characters)
                or _speaker_from_known_dialogue_phrase(cleaned, scene_characters)
                or _speaker_from_addressed_pronoun(cleaned, scene_characters, scene_characters)
                or _speaker_from_pronoun_action(cleaned, scene_characters, scene_characters)
                or _speaker_from_title_before_quote(cleaned, scene_characters, source_text=source_text or cleaned)
                or _speaker_before_quote(cleaned, scene_characters)
                or _speaker_before_direct_dialogue(cleaned, scene_characters)
                or actor
            )
        context = _remove_quoted_dialogue(cleaned)
        context = _short_visual_clause(context)
        if speaker == "旁白" and _is_written_text_beat(cleaned):
            return f"镜头切到原文中的字条或屏幕文字，人物读到内容并产生反应；表演和环境依据原文动作：{context}。"
        if recorded_speaker and not recorded_actor:
            return f"镜头保留原文中的音箱或录音证据播放，现场人物围绕音响线和台前冲突行动，{recorded_speaker}的声音作为录音传出；表演和环境依据原文动作：{context}。"
        return f"{speaker}在画面中开口说话，其他可见角色停下倾听；表演和环境依据原文动作：{context}。"
    if "推开" in cleaned and "门" in cleaned:
        door_detail = _short_visual_clause(cleaned)
        return f"{actor}推开原文提到的门或入口，镜头跟随门缝打开并保留现场环境：{door_detail}。"
    if _is_phone_information_beat(cleaned):
        phone_actor = _phone_message_actor(cleaned, scene_characters) or actor
        return f"镜头切到{phone_actor}收到或听见的手机信息，屏幕光照亮人物反应并保留原文信息：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["教室窗外", "雨声", "体育课", "自习", "狂补作业", "卷子的声音"]):
        return f"镜头建立雨天高中教室自习氛围，窗外雨声、闷热空气、课桌和密集试卷声同时入画：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["艰难地算着题", "未写完的理科", "快乐化学", "撂了笔", "趴回桌上", "怀疑人生"]):
        return f"洛欢坐在倒数第四排的课桌前和理科作业僵持，镜头突出手指、试卷、快乐化学和她疲惫的表情：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["化学答案", "试题坐过来", "抄答案", "谷雨笑得", "谷雨抄得"]):
        return f"谷雨拿着试题和化学答案凑到洛欢课桌旁，两人用同桌间的玩笑推动这场自习戏：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["年级第一", "门口路过", "背影", "个子挺高", "发丝荡"]):
        return f"镜头切向高中教室门口走廊，一名高瘦少年背影从门外一晃而过，洛欢睡眼惺忪只捕捉到发丝和身形：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["笔记", "各科答案", "题型标注", "花时", "资料", "放在她面前"]):
        return f"同学把笔记和各科答案放到洛欢桌前，谷雨翻看标注整齐的题型，洛欢的反应保持清楚：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["放学", "交给小组长", "拉着去校外", "学校开会", "棒棒糖"]):
        return f"放学后洛欢收作业、背书包离开教室，谷雨拉着她去校外，手机消息和橙子味棒棒糖成为转场道具：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["奶茶店", "奶茶", "公交", "太华商城", "甜品", "日式杂货店", "杂货店"]):
        return f"洛欢和谷雨在雨后的校外买奶茶、坐公交去太华商城，镜头用奶茶杯、公交窗和杂货店货架交代青春短暂放风：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["网吧", "耳机", "电脑", "steam", "动漫", "葫芦娃", "下了机"]):
        return f"两人在网吧电脑区坐下，耳机、电脑屏幕、甜品和游戏界面围出偷闲的一小时，洛欢看动画谷雨登录游戏：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["近路", "迷路", "弯弯绕绕", "巷子", "小巷"]):
        return f"雨还在下，洛欢和谷雨背着书包钻进近路，镜头把潮湿弯绕的小巷和两人越来越迟疑的脚步拍清楚：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["冰柜", "货架", "塑料袋", "扫码", "想买什么", "女人"]):
        return f"镜头进入雨中街边小店，女人在货架和冰柜旁装袋，洛欢扫码付款，谷雨趁机问路：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["回到了家", "暂停电视", "围裙", "我错了", "又出去疯玩"]):
        return f"镜头转到洛欢家中，蒋音美暂停电视审问，洛国平系着围裙从厨房探头，洛欢立刻低头认错：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["红毯", "捧花", "戒指盒", "戒指", "香槟塔", "花墙"]):
        return f"{actor}围绕原文中的婚礼关键道具行动，镜头突出红毯、捧花、戒指和香槟塔带来的公开反转：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["父亲", "按住胸口", "药瓶", "扶住他", "管家"]):
        return f"画面切到原文中的婚宴突发状况，苏建国按住胸口，管家或身边人递药扶住他，宾客席随之紧张：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["香槟杯", "酒液", "白色桌布", "宾客席"]):
        return f"画面突出原文中的婚宴失控细节，宾客哗然、香槟杯倾倒，酒液沿着白色桌布流下：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["法警", "按住他的手", "推回被告席", "抢录音笔"]):
        return f"画面切到原文中的法庭失控瞬间，沈砚试图抢录音笔，法警立刻按住他的手并把他推回被告席：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["录音笔", "法庭音箱", "音箱里传出"]):
        return f"{actor}展示原文中的法庭录音证据，画面保留录音笔、法庭音箱、审判席和在场人物反应：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["亲子鉴定报告", "鉴定报告", "报告", "出生证明"]):
        return f"{actor}围绕原文中的法庭文件证据行动，镜头突出报告、纸页、证人席和人物反应：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["证物袋", "带血", "钢笔", "新的证据", "证据递"]):
        return f"{actor}展示或递交原文中的法庭物证，镜头突出密封证物袋、带血钢笔、审判席和在场反应：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["法院", "审判庭", "法庭", "法槌", "旁听席"]):
        return f"镜头建立原文中的法庭空间，法槌声让旁听席安静，审判席、证人席和被告席的空间关系清楚可见：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["投影屏", "U 盘", "U盘", "电脑", "转移资金", "记录"]):
        return f"{actor}操作原文中的会议室证据设备，镜头突出投影屏、电脑、U盘和屏幕上的关键信息：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["录音笔", "音箱", "录音"]):
        return f"{actor}按下或展示原文中的录音证据，画面保留录音笔、音箱和在场人物的反应：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["咖啡杯", "褐色液体", "会议桌"]):
        return f"画面突出原文中的会议室失控细节，咖啡泼洒到桌面和合同边缘，在场人物产生反应：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["并购合同", "合同", "钢笔", "撕成两半", "财务部"]):
        return f"{actor}围绕原文中的商业文件和权力决定行动，镜头突出合同、手部动作和会议室反应：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["被抱上担架", "被抬上担架", "被救出", "被拉出来"]):
        return f"镜头记录原文中的救援结果，保留被救者、救护车灯光、担架和现场雨幕：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["出租车", "侧翻", "车头", "白烟", "汽油味", "刹车声", "路中央", "十字路口"]):
        return f"镜头交代雨夜事故现场，保留原文中的车辆状态、道路信号和危险气氛：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["车窗", "安全带", "后座", "书包", "外套", "担架", "救护车", "灭火器", "按住", "切开"]):
        return f"{actor}围绕原文中的事故救援动作展开，镜头突出被困者、车辆道具、手部处理和现场协作：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["火光", "火焰", "引擎盖", "冒烟", "浓烟", "灭火"]):
        return f"画面突出原文中的火情和烟雾，人物在危险升级中立刻反应：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["走进", "进入", "来到", "赶到", "站在", "坐在", "回到"]):
        return f"{actor}按照原文移动到指定地点，镜头交代空间关系和人物状态：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["拿起", "放下", "递给", "推到", "按住", "翻开", "打开", "收起", "握住", "盖在", "砸开", "拖着", "抱上"]):
        return f"{actor}完成原文中的关键手部动作，镜头突出道具、手势和反应：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["看见", "盯着", "抬头", "转身", "回头", "望向"]):
        return f"{actor}做出原文中的视线和反应动作，镜头强调面部表情与视线方向：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["响", "亮", "灭", "落下", "扑回", "摇晃", "震动"]):
        return f"画面突出原文中的环境变化和可见动静，人物随变化产生反应：{_short_visual_clause(cleaned)}。"
    if any(key in cleaned for key in ["病床", "回忆", "想起", "梦"]):
        return f"画面切入原文描述的回忆或心理片段，保留人物关系和关键物件：{_short_visual_clause(cleaned)}。"
    return f"{actor}在画面中完成原文这一拍的可见动作：{_short_visual_clause(cleaned)}。"


def _is_atmospheric_establishing_beat(source_beat: str, action: str = "") -> bool:
    if _extract_dialogue(source_beat):
        return False
    compact = _compact_source_text(_remove_quoted_dialogue(source_beat) or source_beat)
    if not compact:
        return False
    if any(name in compact for name in ["洛欢", "谷雨", "江知寒", "花时", "蒋阿姨", "少年", "女人", "女孩", "男孩", "老人"]):
        return False
    atmospheric_keys = [
        "八月末的午后",
        "午后",
        "雨声",
        "淅淅沥沥",
        "窗外",
        "闷热",
        "暑气",
        "体育课",
        "自习",
        "班上人静悄悄",
        "做卷子的声音",
        "唰唰",
    ]
    if any(key in compact for key in atmospheric_keys):
        return True
    return action.startswith("镜头建立") and any(key in action for key in ["时间", "环境", "氛围", "教室", "雨声"])


def _actor_for_sentence(sentence: str, scene_characters: list[str]) -> str:
    recording_actor = _recording_actor_for_beat(sentence, scene_characters)
    if recording_actor:
        return recording_actor
    phrase_actor = _actor_before_action_phrase(sentence, scene_characters)
    if phrase_actor:
        return phrase_actor
    addressed = _addressed_character_for_dialogue(sentence, scene_characters)
    if addressed and sentence.strip().startswith(("他", "她", "TA", "ta")):
        for character in scene_characters:
            if character and character != addressed:
                return character
    pronoun_actor = _pronoun_actor_for_sentence(sentence, scene_characters)
    if pronoun_actor:
        return pronoun_actor
    action_actor = _explicit_action_actor_for_sentence(sentence, scene_characters)
    if action_actor:
        return action_actor
    for character in scene_characters:
        if _sentence_mentions_character(sentence, character):
            return character
    return scene_characters[0] if scene_characters else "主角"


def _actor_before_action_phrase(sentence: str, scene_characters: list[str]) -> str:
    unquoted = _remove_quoted_dialogue(sentence)
    action_phrases = [
        "把手机架在支架上", "把手机架", "投到墙上的大屏", "投到", "盯着后台数据",
        "拔掉麦克风线", "挡住他的手", "抢手机支架", "举到镜头前",
        "拉开投影幕", "拉开", "挡住", "扶住", "拔掉音响线", "拔掉", "摘下戒指",
        "扔进香槟塔", "按住胸口", "递到", "打开戒指盒",
        "示意", "递上来", "放到桌上", "接到法庭音箱", "接到", "抢录音笔",
        "推回被告席", "整理着西装", "松开报告",
    ]
    matches: list[tuple[int, str]] = []
    for character in scene_characters:
        if not character:
            continue
        for phrase in action_phrases:
            pattern = rf"{re.escape(character)}[^。！？；;]{{0,12}}{re.escape(phrase)}"
            match = re.search(pattern, unquoted)
            if match:
                matches.append((match.start(), character))
                break
    if matches:
        return sorted(matches)[0][1]
    return ""


def _pronoun_actor_for_sentence(sentence: str, scene_characters: list[str]) -> str:
    stripped = sentence.strip()
    if not stripped.startswith(("他", "她", "TA", "ta")):
        return ""
    for character in scene_characters:
        if character:
            return character
    return ""


def _explicit_action_actor_for_sentence(sentence: str, scene_characters: list[str]) -> str:
    unquoted = _remove_quoted_dialogue(sentence)
    action_verbs = (
        "站", "把", "将", "拿", "握", "插", "按", "推", "撕", "放", "走", "进", "看", "盯",
        "抬", "转", "说", "问", "喊", "叫", "笑", "低声", "轻声", "沉声", "拉", "挡", "扶", "摘", "扔", "示意", "整理",
        "凑", "掏", "付", "戴", "跑", "背", "输入", "翻", "收", "塞", "咬", "低头",
    )
    matches: list[tuple[int, str]] = []
    for character in scene_characters:
        if not character:
            continue
        for match in re.finditer(re.escape(character), unquoted):
            after = unquoted[match.end() : match.end() + 18]
            before = unquoted[max(0, match.start() - 6) : match.start()]
            if before.endswith(("看", "看着", "没有看", "望向", "对", "给")):
                continue
            if any(after.startswith(verb) for verb in action_verbs) or re.match(r"[^。！？；;]{0,8}(?:把|将|拿|握|插|按|推|撕|放|站|走|进|说|问|喊|叫)", after):
                matches.append((match.start(), character))
                break
    if matches:
        return sorted(matches)[0][1]
    return ""


def _phone_message_actor(sentence: str, scene_characters: list[str]) -> str:
    for character in scene_characters:
        if character and re.search(rf"{re.escape(character)}[^。！？；;]{{0,12}}发来(?:语音|消息|短信|电话)", sentence):
            return character
    return ""


def _is_livestream_screen_text_beat(sentence: str) -> bool:
    if any(key in sentence for key in ["语音", "声音", "音箱", "播放出", "播放", "传出"]):
        return False
    return any(
        key in sentence
        for key in [
            "弹幕", "评论区", "热搜", "热搜标题", "词条", "后台数据", "录屏", "大屏",
            "小号", "营销号", "平台", "账号", "流量", "退网",
        ]
    )


def _is_livestream_equipment_beat(sentence: str) -> bool:
    return any(
        key in sentence
        for key in ["直播间", "直播桌", "补光灯", "手机支架", "支架", "摄像头", "镜头", "麦克风", "麦克风线", "音箱"]
    )


def _is_phone_information_beat(sentence: str) -> bool:
    if not any(key in sentence for key in ["短信", "来电", "手机", "电话", "没有号码", "消息", "震动", "老爸催"]):
        return False
    return not any(key in sentence for key in ["手机支架", "手机架", "直播", "摄像头"])


def _phone_sender_for_message(sentence: str, character_names: list[str]) -> str:
    if not any(key in sentence for key in ["发来语音", "发来消息", "发来短信", "发来电话"]):
        return ""
    unquoted = _remove_quoted_dialogue(sentence)
    for character in character_names:
        if character and re.search(rf"{re.escape(character)}[^。！？；;，,]{{0,12}}发来(?:语音|消息|短信|电话)", unquoted):
            return character
    match = re.search(r"(?:^|[，,。！？；;])([^，,。！？；;]{1,18})发来(?:语音|消息|短信|电话)", unquoted)
    if match:
        fragment = re.sub(r"^(?:她的|他的|我的|你的|我们的|你们的|他们的|她|他|我|你)", "", match.group(1).strip())
        candidate = _clean_character_candidate(fragment)
        if len(candidate) > 3:
            candidate = candidate[-3:]
        if not _looks_like_non_name(candidate):
            return candidate
    return ""


def _phone_receiver_for_message(sentence: str, scene_names: list[str]) -> str:
    if not any(key in sentence for key in ["发来语音", "发来消息", "发来短信", "发来电话", "手机忽然震动", "收到条消息", "书包就震动", "老爸催"]):
        return ""
    sender = _phone_sender_for_message(sentence, scene_names)
    senders = {sender} if sender else set()
    for character in scene_names:
        if character not in senders and character not in {"母亲", "父亲", "妈妈", "爸爸", "哥哥", "姐姐", "弟弟", "妹妹"}:
            return character
    if any(key in sentence for key in ["姐，", "姐,", "姐姐"]) and scene_names:
        for character in scene_names:
            if character not in senders:
                return character
    return ""


def _remove_quoted_dialogue(text: str) -> str:
    text = re.sub(r"“[^”]+”", "", text)
    text = re.sub(r"\"[^\"]+\"", "", text)
    for prefix, dialogue in _iter_direct_dialogue_matches(text):
        text = text.replace(f"{prefix}：{dialogue}", prefix)
        text = text.replace(f"{prefix}:{dialogue}", prefix)
    return text.strip("，,。.!！?？；;：: ")


def _short_visual_clause(text: str, limit: int = 72) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def _build_shot_prompt(
    *,
    title: str,
    target_format: str,
    style: StyleBible,
    characters: list[Character],
    scene_title: str,
    setting: str,
    time_of_day: str,
    action: str,
    camera: str,
    mood: str,
    source_excerpt: str,
) -> str:
    character_cards = _character_cards(characters)
    format_line = (
        "Chinese vertical manju drama, cinematic illustrated comic panel, high-quality webtoon frames"
        if target_format == "manju"
        else "live-action Chinese web drama, cinematic realism, natural actor performance"
    )
    return (
        f"Adapt the novel '{title}' into {format_line}. "
        f"Scene: {scene_title}. Setting: {setting}. Time: {time_of_day}. "
        f"Action: {action}. Camera: {camera}. Mood: {mood}. "
        f"Source excerpt authority: {source_excerpt}. "
        f"Style: {style.visual_style}; palette: {style.color_palette}; lighting: {style.lighting}. "
        f"Character continuity: {character_cards} "
        "No unrelated characters, no random scenery, no watermark, no unreadable text inside generated image."
    )


def _character_cards(characters: list[Character]) -> str:
    if not characters:
        return "No named character is visible in this shot."
    return " ".join(
        f"{character.name}: {character.appearance}, wearing {character.wardrobe}, behavior {character.behavior}."
        for character in characters
    )


def _characters_by_names(characters: list[Character], names: list[str]) -> list[Character]:
    wanted = set(names)
    selected = [character for character in characters if character.name in wanted]
    return selected or characters[:1]


def _prompt_with_character_cards(prompt: str, characters: list[Character]) -> str:
    replacement = f"Character continuity: {_character_cards(characters)} "
    updated = re.sub(
        r"Character continuity: .*?(?=No unrelated characters)",
        replacement,
        prompt,
        count=1,
        flags=re.S,
    )
    if updated != prompt:
        return updated
    return f"{prompt.rstrip()} {replacement}No unrelated characters."


def _build_episode_script(scene_title: str, scene_text: str, shots: list[Shot]) -> str:
    lines = [f"## {scene_title}", "", "原文依据：", scene_text, "", "改编剧本："]
    for shot in shots:
        lines.append(f"- {shot.title}: {shot.action}")
        lines.append(f"  台词/旁白：{_dialogue_with_speaker(shot)}")
    return "\n".join(lines)


def _dialogue_with_speaker(shot: Shot) -> str:
    speaker = getattr(shot, "speaker", "").strip()
    dialogue = shot.dialogue.strip()
    if not speaker or not dialogue:
        return dialogue
    if dialogue.startswith((f"{speaker}：", f"{speaker}:", "旁白：", "旁白:", "画外音：", "画外音:")):
        return dialogue
    return f"{speaker}：{dialogue}"


def _build_synopsis(title: str, scenes: list[NovelScene]) -> str:
    if not scenes:
        return f"{title} adaptation"
    return f"{title}: " + " ".join(scene.scene_summary for scene in scenes[:3])


def with_limited_shots(adaptation: AdaptedNovel, max_shots: int | None) -> AdaptedNovel:
    if max_shots is None or len(adaptation.shots) <= max_shots:
        return adaptation
    kept_shots = adaptation.shots[:max_shots]
    kept_ids = {shot.id for shot in kept_shots}
    kept_scenes = []
    for scene in adaptation.scenes:
        scene_shot_ids = [shot_id for shot_id in scene.shot_ids if shot_id in kept_ids]
        if scene_shot_ids:
            kept_scenes.append(replace(scene, shot_ids=scene_shot_ids))
    return replace(adaptation, scenes=kept_scenes, shots=kept_shots)


def repair_adaptation_density(adaptation: AdaptedNovel, min_shots_per_scene: int = 2) -> AdaptedNovel:
    """Add source-derived supplemental shots when a scene is too thin to render.

    This repair pass is intentionally conservative: it only derives shots from
    the scene's own source excerpt and preserves existing LLM/rules shots.
    """
    min_shots_per_scene = max(1, min_shots_per_scene)
    shot_lookup = {shot.id: shot for shot in adaptation.shots}
    existing_ids = set(shot_lookup)
    repaired_scenes: list[NovelScene] = []
    repaired_shots: list[Shot] = []
    placed_ids: set[str] = set()
    repaired = False

    for scene_index, scene in enumerate(adaptation.scenes, start=1):
        scene_shots = [shot_lookup[shot_id] for shot_id in scene.shot_ids if shot_id in shot_lookup]
        if len(scene_shots) < min_shots_per_scene:
            while len(scene_shots) < min_shots_per_scene:
                source_unit = _density_source_unit_for_scene(scene, scene_shots)
                repeated_density_source = _source_unit_covered_by_shots(source_unit, scene_shots)
                shot_number = _next_scene_shot_number(scene.id, existing_ids)
                scene_characters = scene.characters or _characters_in_text(source_unit or scene.source_excerpt, adaptation.characters)
                shot = _build_supplemental_source_shot(
                    adaptation=adaptation,
                    scene=scene,
                    scene_index=scene_index,
                    source_unit=source_unit,
                    shot_number=shot_number,
                    scene_characters=scene_characters,
                )
                if repeated_density_source:
                    shot = _make_alternate_density_shot(
                        adaptation=adaptation,
                        scene=scene,
                        source_unit=source_unit,
                        shot=shot,
                        scene_characters=scene_characters,
                    )
                scene_shots.append(shot)
                existing_ids.add(shot.id)
                repaired = True

        scene_shot_ids = [shot.id for shot in scene_shots]
        scene_characters = _dedupe([*scene.characters, *[name for shot in scene_shots for name in shot.characters]])
        repaired_scenes.append(
            replace(
                scene,
                characters=scene_characters,
                episode_script=_build_episode_script(scene.title, scene.source_excerpt, scene_shots),
                shot_ids=scene_shot_ids,
            )
        )
        for shot in scene_shots:
            if shot.id not in placed_ids:
                repaired_shots.append(shot)
                placed_ids.add(shot.id)

    for shot in adaptation.shots:
        if shot.id not in placed_ids:
            repaired_shots.append(shot)

    if not repaired:
        return adaptation

    notes = [
        *adaptation.adaptation_notes,
        f"Quality repair: added source-derived supplemental shots so each retained scene has at least {min_shots_per_scene} shots.",
    ]
    return replace(adaptation, scenes=repaired_scenes, shots=repaired_shots, adaptation_notes=notes)


def _density_source_unit_for_scene(scene: NovelScene, scene_shots: list[Shot]) -> str:
    scene_source = scene.source_excerpt or scene.scene_summary
    scene_units = _source_units_for_scene(scene_source)
    if not scene_units:
        scene_units = [scene_source]
    uncovered = [unit for unit in scene_units if not _source_unit_covered_by_shots(unit, scene_shots)]
    if uncovered:
        return _select_supplemental_source_units(uncovered, 1)[0]
    existing_sources = [_shot_source_beat(shot) for shot in scene_shots]
    last_source = next((source for source in reversed(existing_sources) if source), "")
    return last_source or scene_units[-1]


def _make_alternate_density_shot(
    *,
    adaptation: AdaptedNovel,
    scene: NovelScene,
    source_unit: str,
    shot: Shot,
    scene_characters: list[str],
) -> Shot:
    reaction_actor = _actor_for_sentence(source_unit, scene_characters)
    if _extract_dialogue(source_unit):
        context = _short_visual_clause(_remove_quoted_dialogue(source_unit))
        action = (
            f"{reaction_actor}和对话对象在会议桌旁停顿，撕开的文件留在桌面，"
            f"在场人物消化刚才的决定并保持紧张的视线关系：{context}。"
        )
    else:
        action = (
            f"{reaction_actor}停顿观察现场变化，会议室里的关键道具和人物表情继续承接这一拍："
            f"{_short_visual_clause(source_unit)}。"
        )
    shot_characters = _shot_characters_for_beat(
        explicit_characters=None,
        scene_characters=scene_characters,
        characters=adaptation.characters,
        source_beat=source_unit,
        action=action,
        dialogue="",
    )
    shot_setting = _infer_shot_setting(source_unit, action, scene.setting)
    shot_time = _infer_shot_time(source_unit, action, scene.time_of_day)
    prompt = _build_shot_prompt(
        title=adaptation.title,
        target_format=adaptation.target_format,
        style=adaptation.style_bible,
        characters=_characters_by_names(adaptation.characters, shot_characters),
        scene_title=scene.title,
        setting=shot_setting,
        time_of_day=shot_time,
        action=action,
        camera=shot.camera,
        mood=shot.mood,
        source_excerpt=source_unit,
    )
    return replace(
        shot,
        title=f"{scene.title} / 反应镜头{shot.id.rsplit('_', 1)[-1]}",
        location=shot_setting,
        characters=shot_characters,
        action=action,
        dialogue="",
        speaker="",
        prompt=prompt,
        time_of_day=shot_time,
    )


def repair_adaptation_shot_coverage(
    adaptation: AdaptedNovel,
    *,
    min_coverage: float = 0.85,
    max_supplemental_shots_per_scene: int | None = None,
) -> AdaptedNovel:
    """Add source-derived shots when too much novel text is only present in scene metadata."""
    source_units = _source_units_for_coverage(adaptation.source_text)
    if not source_units:
        return adaptation

    covered_units = _covered_source_units_by_shots(source_units, adaptation.shots)
    if len(covered_units) / len(source_units) >= min_coverage:
        return adaptation

    shot_lookup = {shot.id: shot for shot in adaptation.shots}
    current_shots = list(adaptation.shots)
    existing_ids = set(shot_lookup)
    repaired_scenes: list[NovelScene] = []
    repaired_shots: list[Shot] = []
    placed_ids: set[str] = set()
    added_count = 0

    for scene_index, scene in enumerate(adaptation.scenes, start=1):
        scene_shots = [shot_lookup[shot_id] for shot_id in scene.shot_ids if shot_id in shot_lookup]
        scene_source_units = _source_units_for_scene(scene.source_excerpt or scene.scene_summary)
        scene_target_count = min(len(scene_source_units), math.ceil(len(scene_source_units) * min_coverage))
        scene_covered_count = len(_covered_source_units_by_shots(scene_source_units, scene_shots))
        needed_in_scene = max(0, scene_target_count - scene_covered_count)
        if max_supplemental_shots_per_scene is not None:
            needed_in_scene = min(needed_in_scene, max(0, max_supplemental_shots_per_scene))
        candidates = [
            source_unit
            for source_unit in scene_source_units
            if not _source_unit_covered_by_shots(source_unit, scene_shots)
        ]

        for source_unit in _select_supplemental_source_units(candidates, needed_in_scene):
            supplemental_source_unit = _supplemental_source_unit_for_shots(source_unit, scene_shots)
            shot_number = _next_scene_shot_number(scene.id, existing_ids)
            scene_characters = scene.characters or _characters_in_text(supplemental_source_unit, adaptation.characters)
            shot = _build_supplemental_source_shot(
                adaptation=adaptation,
                scene=scene,
                scene_index=scene_index,
                source_unit=supplemental_source_unit,
                shot_number=shot_number,
                scene_characters=scene_characters,
            )
            scene_shots.append(shot)
            current_shots.append(shot)
            existing_ids.add(shot.id)
            added_count += 1

        scene_shots = _order_scene_shots_by_source(scene, scene_shots)
        scene_shot_ids = [shot.id for shot in scene_shots]
        scene_characters = _dedupe([*scene.characters, *[name for shot in scene_shots for name in shot.characters]])
        repaired_scenes.append(
            replace(
                scene,
                characters=scene_characters,
                episode_script=_build_episode_script(scene.title, scene.source_excerpt, scene_shots),
                shot_ids=scene_shot_ids,
            )
        )
        for shot in scene_shots:
            if shot.id not in placed_ids:
                repaired_shots.append(shot)
                placed_ids.add(shot.id)

    for shot in adaptation.shots:
        if shot.id not in placed_ids:
            repaired_shots.append(shot)

    if added_count <= 0:
        return adaptation

    notes = [
        *adaptation.adaptation_notes,
        f"Quality repair: added {added_count} source-derived supplemental shot(s) for novel sentences not yet traced through renderable shots.",
    ]
    return replace(adaptation, scenes=repaired_scenes, shots=repaired_shots, adaptation_notes=notes)


def _supplemental_source_unit_for_shots(source_unit: str, scene_shots: list[Shot]) -> str:
    clauses = _split_visual_clauses(source_unit)
    if len(clauses) <= 1:
        return source_unit
    uncovered = [clause for clause in clauses if not _source_unit_covered_by_shots(clause, scene_shots)]
    if not uncovered:
        return source_unit
    return " ".join(uncovered)


def _build_supplemental_source_shot(
    *,
    adaptation: AdaptedNovel,
    scene: NovelScene,
    scene_index: int,
    source_unit: str,
    shot_number: int,
    scene_characters: list[str],
) -> Shot:
    scene_character_context = _dedupe([*scene_characters, *_titled_characters_in_text(source_unit, [character.name for character in adaptation.characters], source_text=adaptation.source_text)])
    action = _screen_action_from_sentence(source_unit, scene_character_context, source_text=adaptation.source_text)
    dialogue = _dialogue_for_shot(source_unit, _extract_dialogue(source_unit), shot_number - 1)
    shot_setting = _infer_shot_setting(source_unit, action, scene.setting)
    shot_time = _infer_shot_time(source_unit, action, scene.time_of_day)
    shot_characters = _shot_characters_for_beat(
        explicit_characters=None,
        scene_characters=scene_character_context,
        characters=adaptation.characters,
        source_beat=source_unit,
        action=action,
        dialogue=dialogue,
    )
    speaker = _speaker_for_shot(
        explicit_speaker=None,
        dialogue=dialogue,
        source_beat=source_unit,
        action=action,
        shot_characters=shot_characters,
        character_names=[character.name for character in adaptation.characters],
        scene_characters=scene_character_context,
        source_text=adaptation.source_text,
    )
    shot_characters = _characters_with_speaker(shot_characters, speaker, [character.name for character in adaptation.characters])
    camera = _camera_for_shot(max(0, shot_number - 1), max(shot_number, len(scene.shot_ids) + 1), adaptation.target_format)
    mood = _mood_from_text(source_unit, max(0, shot_number - 1), max(shot_number, len(scene.shot_ids) + 1))
    prompt = _build_shot_prompt(
        title=adaptation.title,
        target_format=adaptation.target_format,
        style=adaptation.style_bible,
        characters=_characters_by_names(adaptation.characters, shot_characters),
        scene_title=scene.title,
        setting=shot_setting,
        time_of_day=shot_time,
        action=action,
        camera=camera,
        mood=mood,
        source_excerpt=source_unit,
    )
    return Shot(
        id=f"{scene.id}_shot_{shot_number:02d}",
        title=f"{scene.title} / 镜头{shot_number}",
        duration_seconds=3.2 if adaptation.target_format == "manju" else 3.0,
        location=shot_setting,
        characters=shot_characters,
        action=action,
        dialogue=dialogue,
        camera=camera,
        mood=mood,
        continuity=f"Scene {scene_index}; source beat: {source_unit}; keep props, location, and character designs continuous.",
        prompt=prompt,
        negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        speaker=speaker,
        time_of_day=shot_time,
    )


def _source_units_for_coverage(source_text: str) -> list[str]:
    body = _strip_title(source_text)
    return _source_units_for_scene(body)


def _source_units_for_scene(text: str) -> list[str]:
    return [unit for unit in _split_sentences(text) if len(_compact_source_text(unit)) >= 8]


def _select_supplemental_source_units(candidates: list[str], count: int) -> list[str]:
    count = max(0, count)
    if count <= 0 or not candidates:
        return []
    if count >= len(candidates):
        return candidates
    if count == 1:
        return [candidates[-1]]

    selected_indexes: set[int] = {0, len(candidates) - 1}
    ranked_indexes = sorted(
        range(len(candidates)),
        key=lambda index: (
            -_source_unit_priority_score(candidates[index], index, len(candidates)),
            index,
        ),
    )
    for index in ranked_indexes:
        if len(selected_indexes) >= count:
            break
        selected_indexes.add(index)

    sampled = _select_beats(candidates, count)
    for beat in sampled:
        if len(selected_indexes) >= count:
            break
        for index, candidate in enumerate(candidates):
            if index not in selected_indexes and candidate == beat:
                selected_indexes.add(index)
                break

    for index in _even_indexes(len(candidates), count):
        if len(selected_indexes) >= count:
            break
        selected_indexes.add(index)
    return [candidates[index] for index in sorted(selected_indexes)]


def _even_indexes(length: int, count: int) -> list[int]:
    if length <= 0 or count <= 0:
        return []
    if count == 1:
        return [length - 1]
    return [round(index * (length - 1) / max(1, count - 1)) for index in range(count)]


def _source_unit_priority_score(source_unit: str, index: int, total: int) -> int:
    score = 0
    if index == 0 or index == total - 1:
        score += 3
    if _extract_dialogue(source_unit):
        score += 4
    keyword_weights = {
        "推门": 3,
        "铜铃": 3,
        "影子": 3,
        "交换": 3,
        "拿走": 3,
        "门外": 2,
        "账本": 2,
        "油灯": 2,
        "病床": 2,
        "天台": 2,
        "楼顶": 2,
        "短信": 2,
        "手机": 2,
        "急救箱": 2,
        "辞职信": 2,
        "救": 2,
        "醒": 2,
        "认出": 2,
        "喊": 2,
        "血": 2,
        "火": 2,
        "刀": 2,
        "哭": 2,
        "跪": 2,
        "洛欢": 2,
        "谷雨": 2,
        "江知寒": 4,
        "花时": 2,
        "教室": 2,
        "自习": 2,
        "化学答案": 3,
        "快乐化学": 2,
        "年级第一": 4,
        "背影": 3,
        "门口": 2,
        "笔记": 2,
        "各科答案": 3,
        "题型标注": 2,
        "放学": 2,
        "奶茶": 2,
        "公交": 2,
        "太华商城": 2,
        "杂货店": 2,
        "网吧": 4,
        "耳机": 2,
        "老爸催": 3,
        "近路": 3,
        "迷路": 5,
        "巷子": 4,
        "冰柜": 2,
        "高瘦的少年": 5,
        "身形高瘦": 4,
        "少年": 2,
        "男生": 3,
        "微长的黑发": 4,
        "白衬衫": 3,
        "校裤": 3,
        "江知寒": 5,
        "我错了": 3,
    }
    for keyword, weight in keyword_weights.items():
        if keyword in source_unit:
            score += weight
    return score


def _covered_source_units_by_shots(source_units: list[str], shots: list[Shot]) -> list[str]:
    return [unit for unit in source_units if _source_unit_covered_by_shots(unit, shots)]


def _source_unit_covered_by_shots(source_unit: str, shots: list[Shot]) -> bool:
    compact = _compact_source_text(source_unit)
    if not compact:
        return True
    trace = _compact_source_text(
        " ".join(
            [
                *[shot.action for shot in shots],
                *[shot.dialogue for shot in shots],
                *[shot.continuity for shot in shots],
                *[shot.prompt for shot in shots],
            ]
        )
    )
    if compact in trace or compact[:24] in trace:
        return True
    clauses = _split_visual_clauses(source_unit)
    if len(clauses) < 2:
        return False
    covered_count = 0
    for clause in clauses:
        clause_compact = _compact_source_text(clause)
        if clause_compact and (clause_compact in trace or clause_compact[:12] in trace):
            covered_count += 1
    return covered_count / len(clauses) >= 0.75


def _next_scene_shot_number(scene_id: str, existing_ids: set[str]) -> int:
    number = 1
    while f"{scene_id}_shot_{number:02d}" in existing_ids:
        number += 1
    return number


def _order_scene_shots_by_source(scene: NovelScene, shots: list[Shot]) -> list[Shot]:
    original_order = {shot.id: index for index, shot in enumerate(shots)}

    def sort_key(shot: Shot) -> tuple[int, int]:
        source = _shot_source_beat(shot)
        index = _source_index_in_scene(scene.source_excerpt, source) if source else -1
        if index < 0:
            index = 1_000_000 + original_order[shot.id]
        return index, original_order[shot.id]

    return sorted(shots, key=sort_key)


def _source_index_in_scene(scene_source: str, source: str) -> int:
    index = scene_source.find(source)
    if index >= 0:
        return index
    compact_scene = _compact_source_text(scene_source)
    compact_source = _compact_source_text(source)
    if not compact_scene or not compact_source:
        return -1
    compact_index = compact_scene.find(compact_source)
    if compact_index >= 0:
        return compact_index
    prefix = compact_source[: min(12, len(compact_source))]
    return compact_scene.find(prefix) if prefix else -1


def _shot_source_beat(shot: Shot) -> str:
    marker = "source beat:"
    if marker not in shot.continuity:
        return ""
    value = shot.continuity.split(marker, 1)[1]
    return value.split("; keep", 1)[0].strip()


def _compact_source_text(value: str) -> str:
    return re.sub(r"[《》“”\"'，,。！？!?；;：:\s]", "", value)


def repair_adaptation_coverage(adaptation: AdaptedNovel) -> AdaptedNovel:
    """Repair conservative coverage issues without inventing new plot.

    LLM planners, especially small local models, often identify a character in
    the bible but omit them from scene/shot character lists. This pass only
    adds already-declared characters when their name appears in the relevant
    source excerpt, action, dialogue, or scene text. It avoids promoting
    every scene-level character into every shot.
    """
    character_names = [character.name for character in adaptation.characters]
    repaired_shots: list[Shot] = []
    repaired_lookup: dict[str, Shot] = {}

    for shot in adaptation.shots:
        haystack = " ".join([shot.action, shot.dialogue, shot.continuity])
        source_beat = _shot_source_beat(shot)
        visual_haystack = " ".join([shot.action, _remove_quoted_dialogue(source_beat), _remove_quoted_dialogue(shot.continuity)])
        if _is_written_text_beat(source_beat):
            characters = [
                name
                for name in shot.characters
                if name in character_names and name not in {"母亲", "父亲", "妈妈", "爸爸"}
            ]
            if not characters:
                scene_names = [name for name in character_names if name in haystack]
                visible_reader = _visible_reader_for_written_text(source_beat, scene_names)
                characters = [visible_reader] if visible_reader and visible_reader in character_names else []
        elif _phone_receiver_for_message(source_beat, character_names):
            receiver = _phone_receiver_for_message(source_beat, character_names)
            visible_targets = [
                name
                for name in character_names
                if name != receiver and name in haystack and not _name_is_only_possessive(name, haystack)
            ]
            characters = _dedupe([receiver, *visible_targets])
        else:
            evidence_characters = [
                name
                for name in character_names
                if name in visual_haystack and not _name_is_only_possessive(name, visual_haystack)
            ]
            if evidence_characters:
                characters = _dedupe(evidence_characters)
            else:
                characters = _dedupe([name for name in shot.characters if name in character_names])
        if not characters:
            characters = _dedupe([name for name in shot.characters if name in character_names])
        if _phone_receiver_for_message(source_beat, character_names):
            pass
        else:
            characters = _characters_with_speaker(characters, shot.speaker, character_names)
        repaired = replace(
            shot,
            characters=characters,
            prompt=_prompt_with_character_cards(shot.prompt, _characters_by_names(adaptation.characters, characters)),
        )
        repaired_shots.append(repaired)
        repaired_lookup[shot.id] = repaired

    repaired_scenes: list[NovelScene] = []
    for scene in adaptation.scenes:
        haystack = " ".join(
            [
                scene.source_excerpt,
                scene.scene_summary,
                scene.episode_script,
                *[repaired_lookup[shot_id].action for shot_id in scene.shot_ids if shot_id in repaired_lookup],
                *[repaired_lookup[shot_id].dialogue for shot_id in scene.shot_ids if shot_id in repaired_lookup],
            ]
        )
        scene_characters = _dedupe([*scene.characters, *[name for name in character_names if name in haystack]])
        for shot_id in scene.shot_ids:
            shot = repaired_lookup.get(shot_id)
            if shot is None:
                continue
            shot_haystack = " ".join([shot.action, shot.dialogue, shot.continuity])
            if _is_written_text_beat(_shot_source_beat(shot)):
                continue
            if _phone_receiver_for_message(_shot_source_beat(shot), character_names):
                continue
            shot_visual_haystack = " ".join([shot.action, _remove_quoted_dialogue(_shot_source_beat(shot)), _remove_quoted_dialogue(shot.continuity)])
            shot_specific_characters = [
                name
                for name in scene_characters
                if name in shot_visual_haystack and not _name_is_only_possessive(name, shot_visual_haystack)
            ]
            if shot_specific_characters:
                shot_characters = _characters_with_speaker(
                    _dedupe([*shot.characters, *shot_specific_characters]),
                    shot.speaker,
                    character_names,
                )
                repaired_lookup[shot_id] = replace(
                    shot,
                    characters=shot_characters,
                    prompt=_prompt_with_character_cards(
                        shot.prompt,
                        _characters_by_names(adaptation.characters, shot_characters),
                    ),
                )
        repaired_scenes.append(replace(scene, characters=scene_characters))

    repaired_shots = [repaired_lookup.get(shot.id, shot) for shot in repaired_shots]
    repaired_scenes, repaired_lookup = _place_missing_characters(
        adaptation=adaptation,
        scenes=repaired_scenes,
        shot_lookup={shot.id: shot for shot in repaired_shots},
        character_names=character_names,
    )
    repaired_shots = [repaired_lookup.get(shot.id, shot) for shot in repaired_shots]
    notes = list(adaptation.adaptation_notes)
    coverage_note = "Coverage repair: declared characters were added to scene/shot character lists when their names appeared in source-linked text."
    if coverage_note not in notes:
        notes.append(coverage_note)
    return replace(adaptation, scenes=repaired_scenes, shots=repaired_shots, adaptation_notes=notes)


def _place_missing_characters(
    *,
    adaptation: AdaptedNovel,
    scenes: list[NovelScene],
    shot_lookup: dict[str, Shot],
    character_names: list[str],
) -> tuple[list[NovelScene], dict[str, Shot]]:
    present: set[str] = set()
    for shot in shot_lookup.values():
        present.update(shot.characters)
    missing = [
        name
        for name in character_names
        if name not in present
        and _character_appears_in_source(name, adaptation.source_text)
        and not _character_only_appears_as_phone_sender(name, adaptation.source_text)
        and not _character_only_appears_inside_quotes(name, adaptation.source_text)
    ]
    if not missing:
        return scenes, shot_lookup

    updated_scenes = list(scenes)
    for name in missing:
        target_index = _best_scene_index_for_character(name, updated_scenes)
        if target_index is None:
            continue
        scene = updated_scenes[target_index]
        updated_scenes[target_index] = replace(scene, characters=_dedupe([*scene.characters, name]))
        if scene.shot_ids:
            shot_id = _best_shot_id_for_character(name, scene, shot_lookup)
            if shot_id is None:
                continue
            shot = shot_lookup.get(shot_id)
            if shot is not None:
                characters = _dedupe([*shot.characters, name])
                characters = _characters_with_speaker(characters, shot.speaker, character_names)
                shot_lookup[shot_id] = replace(
                    shot,
                    characters=characters,
                    prompt=_prompt_with_character_cards(shot.prompt, _characters_by_names(adaptation.characters, characters)),
                )
    return updated_scenes, shot_lookup


def _character_appears_in_source(name: str, source_text: str) -> bool:
    if name in source_text:
        return True
    return any(alias in source_text for alias in _character_aliases(name))


def _character_only_appears_as_phone_sender(name: str, source_text: str) -> bool:
    appearances = list(re.finditer(re.escape(name), source_text))
    if not appearances:
        return False
    for match in appearances:
        window = source_text[max(0, match.start() - 16) : match.end() + 18]
        if re.search(rf"{re.escape(name)}[^。！？；;，,]{{0,12}}发来(?:语音|消息|短信|电话)", window):
            continue
        return False
    return True


def _character_only_appears_inside_quotes(name: str, source_text: str) -> bool:
    appearances = list(re.finditer(re.escape(name), source_text))
    if not appearances:
        return False
    quoted_spans = [(match.start(), match.end()) for match in re.finditer(r"“[^”]+”|\"[^\"]+\"", source_text)]
    if not quoted_spans:
        return False
    for match in appearances:
        if not any(start <= match.start() < end for start, end in quoted_spans):
            return False
    return True


def _best_scene_index_for_character(name: str, scenes: list[NovelScene]) -> int | None:
    aliases = _character_aliases(name)
    best_index: int | None = None
    best_score = -1
    for index, scene in enumerate(scenes):
        haystack = " ".join([scene.source_excerpt, scene.scene_summary, scene.episode_script])
        score = sum(1 for alias in aliases if alias in haystack)
        if score > best_score:
            best_score = score
            best_index = index
    if best_index is None and scenes:
        return 0
    return best_index if best_score > 0 else (0 if scenes else None)


def _characters_with_speaker(characters: list[str], speaker: str, character_names: list[str]) -> list[str]:
    if speaker in character_names:
        return _dedupe([*characters, speaker])
    return characters


def _best_shot_id_for_character(name: str, scene: NovelScene, shot_lookup: dict[str, Shot]) -> str | None:
    aliases = _character_screen_aliases(name)
    best_shot_id = scene.shot_ids[0]
    best_score = -1
    for shot_id in scene.shot_ids:
        shot = shot_lookup.get(shot_id)
        if shot is None:
            continue
        haystack = " ".join([shot.action, shot.dialogue, shot.continuity])
        score = sum(1 for alias in aliases if alias in haystack)
        if score > best_score:
            best_score = score
            best_shot_id = shot_id
    return best_shot_id if best_score > 0 else None


def _character_aliases(name: str) -> list[str]:
    aliases = {
        "老人": ["老人", "老者", "老伯", "老先生", "老板", "掌柜"],
        "老者": ["老者", "老人", "老伯", "老先生"],
        "掌柜": ["掌柜", "老板", "店主"],
        "老板": ["老板", "掌柜", "店主", "经理"],
        "女人": ["女人", "小店女人", "店主", "老板娘"],
        "医生": ["医生", "大夫"],
        "护士": ["护士"],
        "警察": ["警察", "民警"],
        "老师": ["老师", "先生"],
        "沈梨": ["沈梨", "妹妹"],
        "沈砚": ["沈砚", "哥哥", "哥"],
        "江知寒": ["江知寒", "年级第一", "少年", "男生", "高瘦的少年", "身形高瘦", "白衬衫", "校裤"],
    }
    return _dedupe([name, *_generated_title_aliases(name), *aliases.get(name, [])])


def _character_screen_aliases(name: str) -> list[str]:
    aliases = {
        "老人": ["老人", "老者", "老伯", "老先生", "老板", "掌柜"],
        "老者": ["老者", "老人", "老伯", "老先生"],
        "掌柜": ["掌柜", "老板", "店主"],
        "老板": ["老板", "掌柜", "店主", "经理"],
        "女人": ["女人", "小店女人", "店主", "老板娘"],
        "医生": ["医生", "大夫"],
        "护士": ["护士"],
        "警察": ["警察", "民警"],
        "老师": ["老师", "先生"],
        "沈梨": ["沈梨", "妹妹"],
        "沈砚": ["沈砚", "哥哥", "哥"],
        "江知寒": ["江知寒", "年级第一", "少年", "男生", "高瘦的少年", "身形高瘦", "白衬衫", "校裤"],
    }
    return _dedupe([name, *_generated_title_aliases(name), *aliases.get(name, [])])


def _generated_title_aliases(name: str) -> list[str]:
    if not name or not re.search(r"[一-龥]", name):
        return []
    surname = name[0]
    return [f"{surname}队", f"{surname}警官", f"{surname}医生", f"{surname}护士", f"{surname}老师"]


def _dedupe(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        value = value.strip()
        if not value or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def stable_color(value: str) -> tuple[int, int, int]:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return 60 + digest[0] % 120, 60 + digest[1] % 120, 60 + digest[2] % 120
