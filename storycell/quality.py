from __future__ import annotations

from collections import Counter
import re

from .models import AdaptedNovel


def evaluate_adaptation(adaptation: AdaptedNovel) -> dict:
    shot_character_counts: Counter[str] = Counter()
    for shot in adaptation.shots:
        shot_character_counts.update(shot.characters)

    declared_names = [character.name for character in adaptation.characters]
    screen_required_names = _screen_required_character_names(adaptation, declared_names, shot_character_counts)
    offscreen_speakers = {
        getattr(shot, "speaker", "")
        for shot in adaptation.shots
        if getattr(shot, "speaker", "") in declared_names and _allows_offscreen_speaker(shot)
    }
    missing_on_screen = [
        name
        for name in declared_names
        if name in screen_required_names and shot_character_counts[name] == 0 and name not in offscreen_speakers
    ]
    scenes_without_shots = [scene.id for scene in adaptation.scenes if not scene.shot_ids]
    shots_without_source = [
        shot.id
        for shot in adaptation.shots
        if "source beat:" not in shot.continuity and "source_excerpt" not in shot.prompt
    ]
    suspicious_actions = [
        shot.id
        for shot in adaptation.shots
        if _looks_suspicious_action(shot.action)
    ]
    dialogue_shots = [shot.id for shot in adaptation.shots if shot.dialogue.strip()]
    dialogue_without_speaker = [
        shot.id
        for shot in adaptation.shots
        if shot.dialogue.strip() and not getattr(shot, "speaker", "").strip()
    ]
    speaker_not_in_characters = [
        shot.id
        for shot in adaptation.shots
        if getattr(shot, "speaker", "") in declared_names
        and getattr(shot, "speaker", "") not in shot.characters
        and not _allows_offscreen_speaker(shot)
    ]
    source_units = _source_units(adaptation.source_text)
    covered_source_units, uncovered_source_units = _source_coverage(source_units, adaptation)
    shot_covered_source_units, shot_uncovered_source_units = _shot_source_coverage(source_units, adaptation)
    source_coverage_ratio = (
        len(covered_source_units) / len(source_units)
        if source_units
        else 1.0
    )
    shot_source_coverage_ratio = (
        len(shot_covered_source_units) / len(source_units)
        if source_units
        else 1.0
    )

    issues: list[dict[str, str]] = []
    if missing_on_screen:
        issues.append(
            {
                "severity": "warning",
                "type": "missing_character_screen_time",
                "message": "Declared characters never appear in shot character lists: " + ", ".join(missing_on_screen),
            }
        )
    if scenes_without_shots:
        issues.append(
            {
                "severity": "error",
                "type": "scene_without_shots",
                "message": "Scenes without shots: " + ", ".join(scenes_without_shots),
            }
        )
    if shots_without_source:
        issues.append(
            {
                "severity": "warning",
                "type": "shot_without_source_trace",
                "message": "Shots without source trace: " + ", ".join(shots_without_source),
            }
        )
    if suspicious_actions:
        issues.append(
            {
                "severity": "warning",
                "type": "suspicious_action_text",
                "message": "Shots with placeholder-like or malformed action text: " + ", ".join(suspicious_actions),
            }
        )
    if dialogue_without_speaker:
        issues.append(
            {
                "severity": "warning",
                "type": "dialogue_without_speaker",
                "message": "Dialogue shots without explicit speaker: " + ", ".join(dialogue_without_speaker),
            }
        )
    if speaker_not_in_characters:
        issues.append(
            {
                "severity": "warning",
                "type": "speaker_not_in_shot_characters",
                "message": "Shots where named speaker is absent from shot characters: " + ", ".join(speaker_not_in_characters),
            }
        )
    if len(adaptation.shots) < max(1, len(adaptation.scenes) * 2):
        issues.append(
            {
                "severity": "warning",
                "type": "low_shot_density",
                "message": f"Only {len(adaptation.shots)} shots for {len(adaptation.scenes)} scenes.",
            }
        )
    if source_units and source_coverage_ratio < 0.70:
        issues.append(
            {
                "severity": "warning",
                "type": "source_coverage_gap",
                "message": (
                    f"Only {len(covered_source_units)}/{len(source_units)} source units are traced "
                    "through retained scenes or shots."
                ),
            }
        )
    if source_units and shot_source_coverage_ratio < 0.70:
        issues.append(
            {
                "severity": "warning",
                "type": "shot_source_coverage_gap",
                "message": (
                    f"Only {len(shot_covered_source_units)}/{len(source_units)} source units are traced "
                    "through renderable shot action, dialogue, prompts, or continuity."
                ),
            }
        )

    return {
        "title": adaptation.title,
        "target_format": adaptation.target_format,
        "scene_count": len(adaptation.scenes),
        "shot_count": len(adaptation.shots),
        "character_count": len(adaptation.characters),
        "declared_characters": declared_names,
        "screen_required_characters": [name for name in declared_names if name in screen_required_names],
        "shot_character_counts": dict(shot_character_counts),
        "missing_on_screen_characters": missing_on_screen,
        "dialogue_shot_count": len(dialogue_shots),
        "dialogue_without_speaker_count": len(dialogue_without_speaker),
        "source_unit_count": len(source_units),
        "covered_source_unit_count": len(covered_source_units),
        "source_coverage_ratio": round(source_coverage_ratio, 3),
        "uncovered_source_units": uncovered_source_units[:5],
        "shot_covered_source_unit_count": len(shot_covered_source_units),
        "shot_source_coverage_ratio": round(shot_source_coverage_ratio, 3),
        "shot_uncovered_source_units": shot_uncovered_source_units[:8],
        "issues": issues,
        "pass": not any(issue["severity"] == "error" for issue in issues),
    }


def _looks_suspicious_action(action: str) -> bool:
    if not action.strip():
        return True
    if re.search(r"\bis staged\b|source beat|TODO|placeholder", action, flags=re.IGNORECASE):
        return True
    compact = re.sub(r"[“”\"'，,。！？!?；;：:\s]", "", action)
    return len(compact) < 4


def _screen_required_character_names(
    adaptation: AdaptedNovel,
    declared_names: list[str],
    shot_character_counts: Counter[str],
) -> set[str]:
    source_visual_text = _remove_quoted_text(adaptation.source_text)
    shot_visual_text = " ".join(
        [
            *[scene.source_excerpt for scene in adaptation.scenes],
            *[scene.scene_summary for scene in adaptation.scenes],
            *[shot.title for shot in adaptation.shots],
            *[shot.location for shot in adaptation.shots],
            *[shot.action for shot in adaptation.shots],
            *[shot.continuity for shot in adaptation.shots],
        ]
    )
    combined_visual_text = source_visual_text + " " + _remove_quoted_text(shot_visual_text)
    return {
        name
        for name in declared_names
        if shot_character_counts[name] > 0 or name in combined_visual_text
    }


def _remove_quoted_text(text: str) -> str:
    text = re.sub(r"“[^”]+”", "", text)
    text = re.sub(r'"[^"]+"', "", text)
    text = re.sub(r"'[^']+'", "", text)
    return text


def _allows_offscreen_speaker(shot) -> bool:
    text = " ".join([shot.action, shot.dialogue, shot.continuity, shot.prompt])
    return any(key in text for key in ["发来语音", "发来消息", "发来短信", "手机忽然震动", "电话", "画外", "录音笔", "音箱", "录音"])


def _source_units(source_text: str) -> list[str]:
    lines = source_text.strip().splitlines()
    if lines:
        first = lines[0].strip()
        bracket_match = re.match(r"^《[^》]+》\s*(.*)$", first)
        if bracket_match:
            inline_body = bracket_match.group(1).strip()
            if inline_body:
                source_text = "\n".join([inline_body, *lines[1:]])
            else:
                source_text = "\n".join(lines[1:])
    text = re.sub(r"\s+", " ", source_text).strip()
    if not text:
        return []

    units: list[str] = []
    for match in re.finditer(r"[^。！？!?；;]+[。！？!?；;]?[”\"']?", text):
        unit = match.group(0).strip()
        compact = _compact_text(unit)
        if len(compact) >= 8:
            units.append(unit)
    return units


def _source_coverage(source_units: list[str], adaptation: AdaptedNovel) -> tuple[list[str], list[str]]:
    trace_text = " ".join(
        [
            *[scene.source_excerpt for scene in adaptation.scenes],
            *[scene.scene_summary for scene in adaptation.scenes],
            *[shot.action for shot in adaptation.shots],
            *[shot.dialogue for shot in adaptation.shots],
            *[shot.continuity for shot in adaptation.shots],
        ]
    )
    compact_trace = _compact_text(trace_text)
    covered: list[str] = []
    uncovered: list[str] = []
    for unit in source_units:
        compact = _compact_text(unit)
        if _source_unit_covered_by_trace(unit, compact_trace):
            covered.append(unit)
        else:
            uncovered.append(unit)
    return covered, uncovered


def _shot_source_coverage(source_units: list[str], adaptation: AdaptedNovel) -> tuple[list[str], list[str]]:
    trace_text = " ".join(
        [
            *[shot.action for shot in adaptation.shots],
            *[shot.dialogue for shot in adaptation.shots],
            *[shot.continuity for shot in adaptation.shots],
            *[shot.prompt for shot in adaptation.shots],
        ]
    )
    compact_trace = _compact_text(trace_text)
    covered: list[str] = []
    uncovered: list[str] = []
    for unit in source_units:
        compact = _compact_text(unit)
        if _source_unit_covered_by_trace(unit, compact_trace):
            covered.append(unit)
        else:
            uncovered.append(unit)
    return covered, uncovered


def _source_unit_covered_by_trace(unit: str, compact_trace: str) -> bool:
    compact = _compact_text(unit)
    if not compact:
        return True
    if compact in compact_trace or compact[:24] in compact_trace:
        return True
    clauses = _split_visual_clauses(unit)
    if len(clauses) < 2:
        return False
    covered_count = 0
    for clause in clauses:
        clause_compact = _compact_text(clause)
        if clause_compact and (clause_compact in compact_trace or clause_compact[:12] in compact_trace):
            covered_count += 1
    return covered_count / len(clauses) >= 0.75


def _split_visual_clauses(unit: str) -> list[str]:
    clauses: list[str] = []
    unit = re.sub(r"“[^”]+”", "", unit)
    unit = re.sub(r"\"[^\"]+\"", "", unit)
    for clause in re.split(r"[，,、]", unit):
        clause = clause.strip()
        compact = _compact_text(clause)
        if _is_speech_marker_clause(compact):
            continue
        if len(compact) >= 5 or _is_short_visual_clause(compact):
            clauses.append(clause)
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


def _compact_text(value: str) -> str:
    return re.sub(r"[《》“”\"'，,。！？!?；;：:\s]", "", value)
