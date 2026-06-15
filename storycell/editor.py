from __future__ import annotations

from pathlib import Path
import json
import re
import shlex
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .models import ShotArtifact, StoryPlan
from .shot_context import shot_sequence_context, shot_sequence_prompt, source_beat


def mux_video_audio(
    video_path: Path,
    audio_path: Path,
    output_path: Path,
    duration_seconds: float,
    *,
    source_video_duration_seconds: float | None = None,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pad_seconds = 0.0
    if source_video_duration_seconds is not None:
        pad_seconds = max(0.0, duration_seconds - source_video_duration_seconds)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(video_path), "-i", str(audio_path)]
    if pad_seconds > 0.04:
        cmd.extend(
            [
                "-filter_complex",
                f"[0:v]tpad=stop_mode=clone:stop_duration={pad_seconds:.3f}[v]",
                "-map",
                "[v]",
                "-map",
                "1:a",
            ]
        )
    cmd.extend(
        [
            "-t",
            f"{duration_seconds:.3f}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-af",
            "apad",
            "-c:a",
            "aac",
            str(output_path),
        ]
    )
    subprocess.run(cmd, check=True)
    _assert_nonempty(output_path)
    return output_path


def concatenate_clips(clip_paths: list[Path], output_path: Path, fps: int = 24) -> Path:
    if not clip_paths:
        raise ValueError("No clips to concatenate")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    concat_file = output_path.parent / "concat_list.txt"
    concat_file.write_text(
        "".join(f"file '{_escape_concat_path(path)}'\n" for path in clip_paths),
        encoding="utf-8",
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)
    _assert_nonempty(output_path)
    return output_path


def burn_subtitles(video_path: Path, subtitle_path: Path, output_path: Path) -> Path:
    if not subtitle_path.exists():
        raise FileNotFoundError(f"Missing subtitle file for burn-in: {subtitle_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    filter_arg = (
        f"subtitles='{_escape_filter_path(subtitle_path.resolve())}':"
        "force_style='FontName=Noto Sans CJK SC,FontSize=24,Outline=2,Shadow=0,Alignment=2,MarginV=28'"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        filter_arg,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)
    _assert_nonempty(output_path)
    return output_path


def write_artifact_table(path: Path, artifacts: list[ShotArtifact]) -> None:
    lines = ["shot_id,video_path,audio_path,audio_metadata_path,subtitle_path,muxed_path,duration_seconds"]
    for artifact in artifacts:
        lines.append(
            (
                f"{artifact.shot_id},{artifact.video_path},{artifact.audio_path},"
                f"{artifact.audio_metadata_path},{artifact.subtitle_path},{artifact.muxed_path},"
                f"{artifact.duration_seconds:.3f}"
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_review_assets(output_dir: Path, plan: StoryPlan, artifacts: list[ShotArtifact]) -> tuple[Path, Path, Path, Path, Path, Path]:
    review_dir = output_dir / "review"
    thumbnail_dir = review_dir / "thumbnails"
    continuity_frame_dir = review_dir / "continuity_frames"
    review_dir.mkdir(parents=True, exist_ok=True)
    thumbnail_dir.mkdir(parents=True, exist_ok=True)
    continuity_frame_dir.mkdir(parents=True, exist_ok=True)
    shot_lookup = {shot.id: shot for shot in plan.shots}
    items: list[dict] = []

    for index, artifact in enumerate(artifacts, start=1):
        shot = shot_lookup[artifact.shot_id]
        thumbnail_path = thumbnail_dir / f"{index:02d}_{artifact.shot_id}.jpg"
        first_frame_path = continuity_frame_dir / f"{index:02d}_{artifact.shot_id}_first.jpg"
        last_frame_path = continuity_frame_dir / f"{index:02d}_{artifact.shot_id}_last.jpg"
        _extract_thumbnail(Path(artifact.muxed_path), thumbnail_path)
        _extract_frame(Path(artifact.muxed_path), first_frame_path, "first")
        _extract_frame(Path(artifact.muxed_path), last_frame_path, "last")
        sequence_context = shot_sequence_context(plan, shot)
        items.append(
            {
                "index": index,
                "shot_id": artifact.shot_id,
                "title": shot.title,
                "thumbnail_path": str(thumbnail_path),
                "video_path": artifact.video_path,
                "muxed_path": artifact.muxed_path,
                "audio_path": artifact.audio_path,
                "audio_metadata_path": artifact.audio_metadata_path,
                "subtitle_path": artifact.subtitle_path,
                "first_frame_path": str(first_frame_path),
                "last_frame_path": str(last_frame_path),
                "previous_last_frame_path": None,
                "next_first_frame_path": None,
                "duration_seconds": round(artifact.duration_seconds, 3),
                "location": shot.location,
                "time_of_day": getattr(shot, "time_of_day", ""),
                "characters": shot.characters,
                "speaker": getattr(shot, "speaker", ""),
                "action": shot.action,
                "dialogue": shot.dialogue,
                "camera": shot.camera,
                "mood": shot.mood,
                "source_beat": source_beat(shot.continuity),
                "previous_shot": sequence_context["previous_shot"],
                "next_shot": sequence_context["next_shot"],
                "sequence_prompt": shot_sequence_prompt(plan, shot),
            }
        )

    for index, item in enumerate(items):
        if index > 0:
            item["previous_last_frame_path"] = items[index - 1]["last_frame_path"]
        if index < len(items) - 1:
            item["next_first_frame_path"] = items[index + 1]["first_frame_path"]

    transitions = _continuity_transitions(items)
    source_fidelity_report = _source_fidelity_report(output_dir, plan, items)
    visual_fidelity_report = _visual_fidelity_report(output_dir, plan, items)
    continuity_manifest = {
        "title": plan.title,
        "shot_count": len(items),
        "transition_count": max(0, len(items) - 1),
        "transition_status_counts": _transition_status_counts(transitions),
        "transitions_requiring_review": [
            {
                "from_shot_id": transition["from_shot_id"],
                "to_shot_id": transition["to_shot_id"],
                "status": transition["continuity_status"],
                "recommended_action": transition["recommended_action"],
            }
            for transition in transitions
            if transition["continuity_status"] in {"review", "warning"}
        ],
        "transitions": transitions,
    }
    regeneration_plan = _regeneration_plan(output_dir, plan.title, transitions, source_fidelity_report, visual_fidelity_report)
    review_manifest = {
        "title": plan.title,
        "shot_count": len(items),
        "items": items,
    }
    manifest_path = review_dir / "shot_review.json"
    contact_sheet_path = review_dir / "contact_sheet.jpg"
    continuity_manifest_path = review_dir / "continuity_manifest.json"
    regeneration_plan_path = review_dir / "regeneration_plan.json"
    source_fidelity_report_path = review_dir / "source_fidelity_report.json"
    visual_fidelity_report_path = review_dir / "visual_fidelity_report.json"
    manifest_path.write_text(json.dumps(review_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    continuity_manifest_path.write_text(json.dumps(continuity_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    regeneration_plan_path.write_text(json.dumps(regeneration_plan, ensure_ascii=False, indent=2), encoding="utf-8")
    source_fidelity_report_path.write_text(json.dumps(source_fidelity_report, ensure_ascii=False, indent=2), encoding="utf-8")
    visual_fidelity_report_path.write_text(json.dumps(visual_fidelity_report, ensure_ascii=False, indent=2), encoding="utf-8")
    _draw_contact_sheet(contact_sheet_path, review_manifest)
    return (
        manifest_path,
        contact_sheet_path,
        continuity_manifest_path,
        regeneration_plan_path,
        source_fidelity_report_path,
        visual_fidelity_report_path,
    )


def write_srt(path: Path, entries: list[tuple[float, float, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for index, (start, end, text) in enumerate(entries, start=1):
        cleaned = _clean_subtitle_text(text)
        if not cleaned:
            continue
        lines.extend(
            [
                str(index),
                f"{_srt_timestamp(start)} --> {_srt_timestamp(end)}",
                cleaned,
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _extract_thumbnail(video_path: Path, output_path: Path) -> Path:
    return _extract_frame(video_path, output_path, "middle")


def _extract_frame(video_path: Path, output_path: Path, position: str) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_index = _frame_index(frame_count, position)
        if frame_count > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok and position == "last" and frame_count > 1:
            capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_count - 2))
            ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        raise RuntimeError(f"Could not read {position} frame from {video_path}")
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    image.save(output_path, quality=88)
    return output_path


def _frame_index(frame_count: int, position: str) -> int:
    if frame_count <= 0:
        return 0
    if position == "first":
        return 0
    if position == "last":
        return max(0, frame_count - 1)
    if position == "middle":
        return max(0, frame_count // 2)
    raise ValueError(f"Unknown frame extraction position: {position}")


def _source_fidelity_report(output_dir: Path, plan: StoryPlan, items: list[dict]) -> dict:
    character_names = [character.name for character in plan.characters]
    shot_reports = [_shot_source_fidelity(output_dir, item, character_names) for item in items]
    status_counts = _status_counts(shot_reports, "source_fidelity_status")
    actions = [
        {
            "shot_id": report["shot_id"],
            "status": report["source_fidelity_status"],
            "recommended_action": report["recommended_action"],
            "command": report["command"],
            "reasons": report["reasons"],
        }
        for report in shot_reports
        if report["source_fidelity_status"] in {"review", "warning"}
    ]
    return {
        "title": plan.title,
        "run_dir": str(output_dir),
        "shot_count": len(shot_reports),
        "source_fidelity_status_counts": status_counts,
        "shots_requiring_review": actions,
        "shot_reports": shot_reports,
    }


def _shot_source_fidelity(output_dir: Path, item: dict, character_names: list[str]) -> dict:
    source = item.get("source_beat", "")
    action = item.get("action", "")
    dialogue = item.get("dialogue", "")
    speaker = item.get("speaker", "")
    location = item.get("location", "")
    characters = item.get("characters", [])
    plan_text = " ".join([action, dialogue, location, " ".join(characters), speaker])
    source_overlap = _text_overlap(source, plan_text)
    source_quotes = _quoted_segments(source)
    dialogue_text = _strip_speaker_prefix(dialogue, speaker)
    matched_quote = _matched_source_quote(source_quotes, dialogue_text)
    visual_character_text = " ".join([
        _remove_quoted_speech(source),
        _remove_quoted_speech(action),
    ])
    mentioned_characters = _mentioned_characters(visual_character_text, character_names)
    if _is_written_text_source(source):
        mentioned_characters = [
            name for name in mentioned_characters if name not in {"母亲", "父亲", "妈妈", "爸爸"}
        ]
    if _is_phone_message_source(source):
        mentioned_characters = [
            name for name in mentioned_characters if not _is_phone_message_sender(name, source)
        ]
    offscreen_characters = _offscreen_characters(" ".join([action, item.get("sequence_prompt", "")]), character_names)
    missing_characters = [
        name
        for name in mentioned_characters
        if name not in characters and speaker != name and name not in offscreen_characters
    ]
    location_keywords = _location_keywords(location)
    location_grounded = not location_keywords or any(
        keyword in " ".join([source, action, dialogue, location])
        for keyword in location_keywords
    )
    subtitle_text = _read_artifact_text(Path(item["subtitle_path"]))
    subtitle_matches = _subtitle_matches_dialogue(subtitle_text, dialogue, speaker)
    audio_check = _audio_source_check(Path(item["audio_metadata_path"]), speaker)

    reasons: list[str] = []
    severity = "pass"
    plan_defect = False
    artifact_defect = False

    if source_overlap < 0.24:
        severity = "warning"
        plan_defect = True
        reasons.append("Shot action/dialogue weakly overlaps the source beat.")
    if missing_characters:
        severity = "warning"
        plan_defect = True
        reasons.append("Source-linked character(s) missing from shot character list: " + ", ".join(missing_characters))
    if source_quotes and dialogue_text and not matched_quote:
        severity = "warning"
        plan_defect = True
        reasons.append("Shot dialogue does not match any quoted line in the source beat.")
    if not location_grounded:
        severity = _stronger_status(severity, "review")
        plan_defect = True
        reasons.append("Shot location is weakly grounded in the source beat/action text.")
    if dialogue and not subtitle_matches:
        severity = _stronger_status(severity, "review")
        artifact_defect = True
        reasons.append("Per-shot subtitle does not preserve the planned dialogue.")
    if audio_check["status"] == "review":
        severity = _stronger_status(severity, "review")
        artifact_defect = True
        reasons.extend(audio_check["reasons"])
    if not reasons:
        reasons.append("Source beat, planned action/dialogue, subtitles, and available audio metadata are aligned.")

    if severity == "pass":
        recommended_action = "accept"
        command = ""
    elif plan_defect:
        recommended_action = "repair_shot_plan_before_rerender"
        command = _rerender_command(output_dir, shot_ids=[item["shot_id"]], reuse_audio=True)
    elif artifact_defect:
        recommended_action = "rerender_selected_shot"
        command = _rerender_command(output_dir, shot_ids=[item["shot_id"]], reuse_audio=True)
    else:
        recommended_action = "inspect_source_fidelity"
        command = _rerender_command(output_dir, shot_ids=[item["shot_id"]], reuse_audio=True)

    return {
        "shot_id": item["shot_id"],
        "title": item["title"],
        "source_fidelity_status": severity,
        "source_fidelity_score": round(source_overlap, 4),
        "recommended_action": recommended_action,
        "command": command,
        "reasons": reasons,
        "source_beat": source,
        "action": action,
        "dialogue": dialogue,
        "speaker": speaker,
        "location": location,
        "characters": characters,
        "checks": {
            "source_to_screen_overlap": round(source_overlap, 4),
            "source_quotes": source_quotes,
            "matched_source_quote": matched_quote,
            "mentioned_characters": mentioned_characters,
            "visual_character_text": visual_character_text,
            "offscreen_characters": offscreen_characters,
            "missing_characters": missing_characters,
            "location_keywords": location_keywords,
            "location_grounded": location_grounded,
            "subtitle_path": item["subtitle_path"],
            "subtitle_matches_dialogue": subtitle_matches,
            "audio_metadata_path": item["audio_metadata_path"],
            "audio": audio_check,
        },
        "review_paths": {
            "thumbnail_path": item["thumbnail_path"],
            "first_frame_path": item["first_frame_path"],
            "last_frame_path": item["last_frame_path"],
        },
    }


def _visual_fidelity_report(output_dir: Path, plan: StoryPlan, items: list[dict]) -> dict:
    reference_manifest = _load_reference_manifest(output_dir)
    shot_references = {
        item["shot_id"]: item
        for item in reference_manifest.get("shot_references", [])
    }
    shot_reports = [_shot_visual_fidelity(output_dir, item, shot_references.get(item["shot_id"], {})) for item in items]
    status_counts = _status_counts(shot_reports, "visual_fidelity_status")
    actions = [
        {
            "shot_id": report["shot_id"],
            "status": report["visual_fidelity_status"],
            "recommended_action": report["recommended_action"],
            "command": report["command"],
            "reasons": report["reasons"],
        }
        for report in shot_reports
        if report["visual_fidelity_status"] in {"review", "warning"}
    ]
    return {
        "title": plan.title,
        "run_dir": str(output_dir),
        "shot_count": len(shot_reports),
        "visual_fidelity_status_counts": status_counts,
        "shots_requiring_review": actions,
        "shot_reports": shot_reports,
    }


def _shot_visual_fidelity(output_dir: Path, item: dict, shot_reference: dict) -> dict:
    reference_path_value = shot_reference.get("path") or str(output_dir / "assets" / "shot_references" / f"{item['shot_id']}.png")
    reference_path = Path(reference_path_value)
    if not reference_path.exists():
        return _missing_visual_reference_report(output_dir, item, reference_path)

    frame_paths = {
        "first": Path(item["first_frame_path"]),
        "middle": Path(item["thumbnail_path"]),
        "last": Path(item["last_frame_path"]),
    }
    missing_frame_paths = [str(path) for path in frame_paths.values() if not path.exists()]
    if missing_frame_paths:
        return _missing_visual_frame_report(output_dir, item, reference_path, missing_frame_paths)

    frame_similarity = {
        label: _continuity_frame_similarity(reference_path, path)
        for label, path in frame_paths.items()
    }
    composite_scores = [metrics["composite"] for metrics in frame_similarity.values()]
    best_score = max(composite_scores)
    mean_score = sum(composite_scores) / len(composite_scores)
    last_score = frame_similarity["last"]["composite"]
    best_luminance_score = max(metrics["luminance"] for metrics in frame_similarity.values())
    best_color_score = max(metrics["color"] for metrics in frame_similarity.values())
    status, reasons, recommended_action = _visual_fidelity_assessment(
        best_score,
        mean_score,
        last_score,
        best_luminance_score,
        best_color_score,
    )
    command = "" if status == "pass" else _rerender_command(output_dir, shot_ids=[item["shot_id"]], reuse_audio=True)
    return {
        "shot_id": item["shot_id"],
        "title": item["title"],
        "visual_fidelity_status": status,
        "visual_fidelity_score": round(mean_score, 4),
        "best_frame_score": round(best_score, 4),
        "last_frame_score": round(last_score, 4),
        "best_luminance_score": round(best_luminance_score, 4),
        "best_color_score": round(best_color_score, 4),
        "recommended_action": recommended_action,
        "command": command,
        "reasons": reasons,
        "reference": {
            "shot_reference_path": str(reference_path),
            "scene_reference_path": shot_reference.get("scene_reference_path"),
            "character_reference_paths": shot_reference.get("character_reference_paths", []),
            "uses_external_character_composites": shot_reference.get("uses_external_character_composites", False),
            "location": shot_reference.get("location") or item.get("location", ""),
            "characters": shot_reference.get("characters") or item.get("characters", []),
        },
        "frame_similarity": frame_similarity,
        "frame_paths": {
            "first_frame_path": item["first_frame_path"],
            "thumbnail_path": item["thumbnail_path"],
            "last_frame_path": item["last_frame_path"],
        },
        "source_beat": item["source_beat"],
        "action": item["action"],
    }


def _visual_fidelity_assessment(
    best_score: float,
    mean_score: float,
    last_score: float,
    best_luminance_score: float,
    best_color_score: float,
) -> tuple[str, list[str], str]:
    reasons: list[str] = []
    if best_luminance_score < 0.62 or best_color_score < 0.62:
        return (
            "warning",
            ["Rendered frames differ sharply from the shot reference in luminance or average color."],
            "rerender_selected_shot",
        )
    if best_score < 0.36:
        return (
            "warning",
            ["No sampled rendered frame resembles the prepared shot reference closely enough."],
            "rerender_selected_shot",
        )
    if mean_score < 0.46:
        return (
            "review",
            ["Rendered frames have weak average alignment to the prepared shot reference."],
            "inspect_visual_alignment_before_accepting",
        )
    if last_score < 0.34:
        return (
            "review",
            ["Shot starts close to the reference but drifts visually by the last frame."],
            "inspect_visual_drift_before_accepting",
        )
    reasons.append("Rendered frames remain aligned with the prepared shot reference.")
    return "pass", reasons, "accept"


def _missing_visual_reference_report(output_dir: Path, item: dict, reference_path: Path) -> dict:
    return {
        "shot_id": item["shot_id"],
        "title": item["title"],
        "visual_fidelity_status": "warning",
        "visual_fidelity_score": 0.0,
        "best_frame_score": 0.0,
        "last_frame_score": 0.0,
        "recommended_action": "restore_reference_assets_before_rerender",
        "command": _rerender_command(output_dir, shot_ids=[item["shot_id"]], reuse_audio=True),
        "reasons": [f"Missing shot reference image: {reference_path}"],
        "reference": {"shot_reference_path": str(reference_path)},
        "frame_similarity": {},
        "frame_paths": {
            "first_frame_path": item["first_frame_path"],
            "thumbnail_path": item["thumbnail_path"],
            "last_frame_path": item["last_frame_path"],
        },
        "source_beat": item["source_beat"],
        "action": item["action"],
    }


def _missing_visual_frame_report(output_dir: Path, item: dict, reference_path: Path, missing_frame_paths: list[str]) -> dict:
    return {
        "shot_id": item["shot_id"],
        "title": item["title"],
        "visual_fidelity_status": "warning",
        "visual_fidelity_score": 0.0,
        "best_frame_score": 0.0,
        "last_frame_score": 0.0,
        "recommended_action": "restore_review_frames_before_rerender",
        "command": _rerender_command(output_dir, shot_ids=[item["shot_id"]], reuse_audio=True),
        "reasons": ["Missing rendered review frame(s): " + ", ".join(missing_frame_paths)],
        "reference": {"shot_reference_path": str(reference_path)},
        "frame_similarity": {},
        "frame_paths": {
            "first_frame_path": item["first_frame_path"],
            "thumbnail_path": item["thumbnail_path"],
            "last_frame_path": item["last_frame_path"],
        },
        "source_beat": item["source_beat"],
        "action": item["action"],
    }


def _load_reference_manifest(output_dir: Path) -> dict:
    path = output_dir / "assets" / "reference_manifest.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _text_overlap(source: str, target: str) -> float:
    source_tokens = _content_tokens(source)
    if not source_tokens:
        return 1.0
    target_tokens = _content_tokens(target)
    if not target_tokens:
        return 0.0
    return len(source_tokens & target_tokens) / len(source_tokens)


def _content_tokens(text: str) -> set[str]:
    normalized = _normalized_text(text)
    cjk_chars = [char for char in normalized if "\u4e00" <= char <= "\u9fff"]
    tokens: set[str] = set()
    if cjk_chars:
        if len(cjk_chars) <= 2:
            tokens.update(cjk_chars)
        else:
            tokens.update("".join(cjk_chars[index:index + 2]) for index in range(len(cjk_chars) - 1))
            tokens.update(char for char in cjk_chars if char not in {"的", "了", "他", "她", "在", "是", "和", "也", "却"})
    tokens.update(word for word in re.findall(r"[a-z0-9]{3,}", normalized))
    return tokens


def _quoted_segments(text: str) -> list[str]:
    return [
        segment.strip()
        for segment in re.findall(r"[“\"']([^”\"']+)[”\"']", text)
        if segment.strip() and not _looks_like_non_dialogue_quote(text, segment)
    ]


def _remove_quoted_speech(text: str) -> str:
    text = re.sub(r"“[^”]+”", "", text)
    text = re.sub(r'"[^"]+"', "", text)
    text = re.sub(r"'[^']+'", "", text)
    return text


def _looks_like_non_dialogue_quote(text: str, quote: str) -> bool:
    quote = quote.strip()
    if not quote:
        return True
    quoted_forms = [f"“{quote}”", f'"{quote}"', f"'{quote}'"]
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
    if quote in {"快乐化学"} and any(key in text for key in ["一本", "未做", "手边", "理科"]):
        return True
    if quote in {"我很努力你们谁都别妄想超过我"} and "一副" in before and after.startswith("的"):
        return True
    return False


def _matched_source_quote(source_quotes: list[str], dialogue: str) -> str:
    if not source_quotes or not dialogue:
        return ""
    normalized_dialogue = _normalized_text(dialogue)
    for quote in source_quotes:
        normalized_quote = _normalized_text(quote)
        if normalized_quote and (normalized_quote in normalized_dialogue or normalized_dialogue in normalized_quote):
            return quote
        if _text_overlap(quote, dialogue) >= 0.55:
            return quote
    return ""


def _mentioned_characters(text: str, character_names: list[str]) -> list[str]:
    return [
        name
        for name in character_names
        if name and name in text and not _name_is_only_possessive(name, text)
    ]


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


def _is_written_text_source(source: str) -> bool:
    return any(key in source for key in ["字条", "纸条", "写着", "贴着", "保鲜盒", "短信变成", "屏幕显示"])


def _is_phone_message_source(source: str) -> bool:
    return any(key in source for key in ["发来语音", "发来消息", "发来短信", "发来电话", "手机忽然震动"])


def _is_phone_message_sender(name: str, source: str) -> bool:
    return bool(name and re.search(rf"{re.escape(name)}[^。！？；;]{{0,12}}发来(?:语音|消息|短信|电话)", source))


def _offscreen_characters(text: str, character_names: list[str]) -> list[str]:
    found: set[str] = set()
    lower_text = text.lower()
    for match in re.finditer(r"offscreen character(?:\(s\))?:\s*([^.;。；]+)", text, flags=re.IGNORECASE):
        segment = match.group(1)
        for name in character_names:
            if name and name in segment:
                found.add(name)
    for name in character_names:
        if not name or name not in text:
            continue
        name_index = text.find(name)
        window = text[max(0, name_index - 80): name_index + len(name) + 120].lower()
        if "must be implied" in window and "not shown" in window:
            found.add(name)
        if any(marker in text for marker in [f"{name}不出镜", f"{name}画外", f"{name}不显示", f"{name}不可见"]):
            found.add(name)
        if "offscreen" in window and name in text:
            found.add(name)
        if "offscreen" in lower_text and f"{name} must be implied" in text:
            found.add(name)
    return [name for name in character_names if name in found]


def _location_keywords(location: str) -> list[str]:
    raw_tokens = re.split(r"[，,、\s/]+", location)
    tokens: set[str] = set()
    for token in raw_tokens:
        cleaned = token.strip()
        if len(cleaned) >= 2:
            tokens.add(cleaned)
        for marker in ["当铺", "柜台", "门口", "门外", "青石巷", "病床", "回忆", "巷", "雨"]:
            if marker in location:
                tokens.add(marker)
    return sorted(tokens)


def _subtitle_matches_dialogue(subtitle_text: str, dialogue: str, speaker: str) -> bool:
    if not dialogue:
        return True
    clean_dialogue = _strip_speaker_prefix(dialogue, speaker)
    clean_subtitle = _strip_speaker_prefix(subtitle_text, speaker)
    if not clean_dialogue:
        return True
    normalized_dialogue = _normalized_text(clean_dialogue)
    normalized_subtitle = _normalized_text(clean_subtitle)
    return (
        normalized_dialogue in normalized_subtitle
        or normalized_subtitle in normalized_dialogue
        or _text_overlap(clean_dialogue, clean_subtitle) >= 0.72
    )


def _audio_source_check(metadata_path: Path, speaker: str) -> dict:
    if not metadata_path.exists():
        return {
            "status": "review",
            "speaker": "",
            "backend": "",
            "reasons": [f"Missing audio metadata: {metadata_path}"],
        }
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    backend = metadata.get("backend", "")
    audio_speaker = metadata.get("speaker", "")
    if backend == "tone":
        return {
            "status": "not_applicable",
            "speaker": audio_speaker,
            "backend": backend,
            "reasons": ["Tone backend does not synthesize character speech."],
        }
    if _speaker_matches(audio_speaker, speaker):
        return {
            "status": "pass",
            "speaker": audio_speaker,
            "backend": backend,
            "reasons": [],
        }
    return {
        "status": "review",
        "speaker": audio_speaker,
        "backend": backend,
        "reasons": [f"Audio speaker '{audio_speaker}' does not match planned speaker '{speaker}'."],
    }


def _speaker_matches(audio_speaker: str, planned_speaker: str) -> bool:
    if not planned_speaker:
        return True
    if audio_speaker == planned_speaker:
        return True
    narrator_aliases = {"旁白", "画外音", "VO", "V.O.", "narrator"}
    return audio_speaker in narrator_aliases and planned_speaker in narrator_aliases


def _read_artifact_text(path: Path) -> str:
    if not path.exists():
        return ""
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.isdigit() or "-->" in stripped:
            continue
        lines.append(stripped)
    return " ".join(lines)


def _strip_speaker_prefix(text: str, speaker: str) -> str:
    value = _clean_subtitle_text(text)
    prefixes = [speaker, "旁白", "画外音", "VO", "V.O."] if speaker else ["旁白", "画外音", "VO", "V.O."]
    for prefix in prefixes:
        if not prefix:
            continue
        value = re.sub(rf"^\s*{re.escape(prefix)}\s*[:：]\s*", "", value, flags=re.IGNORECASE)
    return value.strip()


def _normalized_text(text: str) -> str:
    return re.sub(r"[\W_]+", "", text, flags=re.UNICODE).lower()


def _stronger_status(current: str, candidate: str) -> str:
    order = {"pass": 0, "review": 1, "warning": 2}
    return candidate if order[candidate] > order[current] else current


def _status_counts(items: list[dict], key: str) -> dict[str, int]:
    counts = {"pass": 0, "review": 0, "warning": 0}
    for item in items:
        status = item.get(key, "review")
        counts[status] = counts.get(status, 0) + 1
    return counts


def _continuity_transitions(items: list[dict]) -> list[dict]:
    transitions: list[dict] = []
    for from_item, to_item in zip(items, items[1:]):
        shared_characters = sorted(set(from_item["characters"]) & set(to_item["characters"]))
        frame_similarity = _continuity_frame_similarity(
            Path(from_item["last_frame_path"]),
            Path(to_item["first_frame_path"]),
        )
        assessment = _continuity_assessment(from_item, to_item, shared_characters, frame_similarity)
        transitions.append(
            {
                "from_shot_id": from_item["shot_id"],
                "to_shot_id": to_item["shot_id"],
                "from_last_frame_path": from_item["last_frame_path"],
                "to_first_frame_path": to_item["first_frame_path"],
                "from_location": from_item["location"],
                "to_location": to_item["location"],
                "from_time_of_day": from_item.get("time_of_day", ""),
                "to_time_of_day": to_item.get("time_of_day", ""),
                "shared_characters": shared_characters,
                "from_source_beat": from_item["source_beat"],
                "to_source_beat": to_item["source_beat"],
                "continuity_focus": _continuity_focus(from_item, to_item, shared_characters),
                "frame_similarity": frame_similarity,
                "continuity_expectation": assessment["expectation"],
                "continuity_status": assessment["status"],
                "continuity_reasons": assessment["reasons"],
                "recommended_action": assessment["recommended_action"],
            }
        )
    return transitions


def _continuity_frame_similarity(from_frame_path: Path, to_frame_path: Path) -> dict:
    from_frame = cv2.imread(str(from_frame_path), cv2.IMREAD_COLOR)
    to_frame = cv2.imread(str(to_frame_path), cv2.IMREAD_COLOR)
    if from_frame is None or to_frame is None:
        missing = [str(path) for path, frame in [(from_frame_path, from_frame), (to_frame_path, to_frame)] if frame is None]
        raise RuntimeError("Could not read continuity frame(s): " + ", ".join(missing))

    size = (160, 90)
    from_small = cv2.resize(from_frame, size, interpolation=cv2.INTER_AREA)
    to_small = cv2.resize(to_frame, size, interpolation=cv2.INTER_AREA)
    from_gray = cv2.cvtColor(from_small, cv2.COLOR_BGR2GRAY)
    to_gray = cv2.cvtColor(to_small, cv2.COLOR_BGR2GRAY)
    mean_absdiff = float(np.mean(np.abs(from_gray.astype(np.float32) - to_gray.astype(np.float32))) / 255.0)
    luminance_similarity = max(0.0, min(1.0, 1.0 - mean_absdiff))

    from_hsv = cv2.cvtColor(from_small, cv2.COLOR_BGR2HSV)
    to_hsv = cv2.cvtColor(to_small, cv2.COLOR_BGR2HSV)
    from_hist = cv2.calcHist([from_hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    to_hist = cv2.calcHist([to_hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(from_hist, from_hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    cv2.normalize(to_hist, to_hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    histogram_correlation = float(cv2.compareHist(from_hist, to_hist, cv2.HISTCMP_CORREL))
    histogram_similarity = max(0.0, min(1.0, (histogram_correlation + 1.0) / 2.0))

    from_edges = cv2.Canny(from_gray, 80, 160) > 0
    to_edges = cv2.Canny(to_gray, 80, 160) > 0
    edge_union = np.logical_or(from_edges, to_edges).sum()
    edge_similarity = 1.0 if edge_union == 0 else float(np.logical_and(from_edges, to_edges).sum() / edge_union)

    from_mean = np.mean(from_small.astype(np.float32), axis=(0, 1))
    to_mean = np.mean(to_small.astype(np.float32), axis=(0, 1))
    color_delta = float(np.linalg.norm(from_mean - to_mean) / np.linalg.norm(np.array([255.0, 255.0, 255.0])))
    color_similarity = max(0.0, min(1.0, 1.0 - color_delta))

    composite = (
        histogram_similarity * 0.35
        + luminance_similarity * 0.30
        + color_similarity * 0.20
        + edge_similarity * 0.15
    )
    return {
        "composite": round(composite, 4),
        "histogram": round(histogram_similarity, 4),
        "luminance": round(luminance_similarity, 4),
        "color": round(color_similarity, 4),
        "edge": round(edge_similarity, 4),
        "mean_absdiff": round(mean_absdiff, 4),
    }


def _continuity_assessment(
    from_item: dict,
    to_item: dict,
    shared_characters: list[str],
    frame_similarity: dict,
) -> dict:
    same_location = from_item["location"] == to_item["location"]
    same_time = (from_item.get("time_of_day") or "") == (to_item.get("time_of_day") or "")
    score = frame_similarity["composite"]
    reasons: list[str] = []

    if same_location and same_time:
        expectation = "preserve_same_place_and_time"
        if score < 0.38:
            status = "warning"
            reasons.append("Adjacent shots claim the same location/time but rendered frames changed sharply.")
        elif score < 0.52:
            status = "review"
            reasons.append("Adjacent shots keep the same location/time with moderate visual drift.")
        else:
            status = "pass"
            reasons.append("Rendered frame similarity is acceptable for the same location/time.")
    elif shared_characters:
        expectation = "preserve_shared_character_identity"
        if score < 0.34:
            status = "review"
            reasons.append("Shared characters cross a location/time change; inspect face, wardrobe, and scale manually.")
        else:
            status = "pass"
            reasons.append("Shared-character transition has enough visual continuity for a first-pass check.")
    else:
        expectation = "planned_transition"
        status = "pass"
        reasons.append("No shared characters or same-location continuity requirement was detected.")

    if same_location:
        reasons.append(f"Same location: {from_item['location']}.")
    if shared_characters:
        reasons.append("Shared characters: " + ", ".join(shared_characters) + ".")

    return {
        "expectation": expectation,
        "status": status,
        "reasons": reasons,
        "recommended_action": _continuity_recommended_action(status, expectation),
    }


def _continuity_recommended_action(status: str, expectation: str) -> str:
    if status == "warning":
        return "regenerate_or_recut_transition"
    if status == "review" and expectation == "preserve_shared_character_identity":
        return "inspect_shared_character_identity_before_accepting"
    if status == "review":
        return "inspect_transition_before_accepting"
    return "accept"


def _transition_status_counts(transitions: list[dict]) -> dict[str, int]:
    counts = {"pass": 0, "review": 0, "warning": 0}
    for transition in transitions:
        status = transition.get("continuity_status", "review")
        counts[status] = counts.get(status, 0) + 1
    return counts


def _regeneration_plan(
    output_dir: Path,
    title: str,
    transitions: list[dict],
    source_fidelity_report: dict,
    visual_fidelity_report: dict,
) -> dict:
    actions = [
        *[_regeneration_action(output_dir, transition) for transition in transitions if _needs_regeneration_action(transition)],
        *_source_regeneration_actions(output_dir, source_fidelity_report),
        *_visual_regeneration_actions(output_dir, visual_fidelity_report),
    ]
    direct_rerender_actions = [action for action in actions if action.get("can_rerender_directly", True)]
    plan_repair_actions = [action for action in actions if action.get("requires_plan_repair", False)]
    return {
        "title": title,
        "run_dir": str(output_dir),
        "status": _regeneration_plan_status(actions),
        "action_count": len(actions),
        "direct_rerender_action_count": len(direct_rerender_actions),
        "plan_repair_action_count": len(plan_repair_actions),
        "action_type_counts": _regeneration_action_type_counts(actions),
        "action_status_counts": _regeneration_action_status_counts(actions),
        "selected_shot_ids": _unique_action_shot_ids(direct_rerender_actions),
        "plan_repair_shot_ids": _unique_action_shot_ids(plan_repair_actions),
        "default_review_command": _rerender_command(
            output_dir,
            from_continuity_review=True,
            transition_scope="to-shot",
            reuse_audio=True,
        ),
        "default_review_command_both_sides": _rerender_command(
            output_dir,
            from_continuity_review=True,
            transition_scope="both",
            reuse_audio=True,
        ),
        "default_all_reports_command": _rerender_command(
            output_dir,
            from_all_reports=True,
            reuse_audio=True,
        ),
        "default_all_reports_command_including_plan_repairs": _rerender_command(
            output_dir,
            from_all_reports=True,
            include_plan_repair_shots=True,
            reuse_audio=True,
        ),
        "actions": actions,
    }


def _needs_regeneration_action(transition: dict) -> bool:
    return transition.get("continuity_status") in {"review", "warning"}


def _regeneration_action(output_dir: Path, transition: dict) -> dict:
    target_scope = "both" if transition.get("continuity_status") == "warning" else "to-shot"
    target_shot_ids = _transition_target_shot_ids(transition, target_scope)
    both_shot_ids = _transition_target_shot_ids(transition, "both")
    return {
        "issue_type": "continuity_transition",
        "issue_id": f"continuity::{transition['from_shot_id']}__to__{transition['to_shot_id']}",
        "transition_id": f"{transition['from_shot_id']}__to__{transition['to_shot_id']}",
        "status": transition["continuity_status"],
        "recommended_action": transition["recommended_action"],
        "recommended_scope": target_scope,
        "can_rerender_directly": True,
        "requires_plan_repair": False,
        "target_shot_ids": target_shot_ids,
        "both_side_shot_ids": both_shot_ids,
        "command": _rerender_command(output_dir, shot_ids=target_shot_ids, reuse_audio=True),
        "command_both_sides": _rerender_command(output_dir, shot_ids=both_shot_ids, reuse_audio=True),
        "from_shot_id": transition["from_shot_id"],
        "to_shot_id": transition["to_shot_id"],
        "frame_paths": {
            "from_last_frame_path": transition["from_last_frame_path"],
            "to_first_frame_path": transition["to_first_frame_path"],
        },
        "source_beats": {
            "from_source_beat": transition["from_source_beat"],
            "to_source_beat": transition["to_source_beat"],
        },
        "continuity_expectation": transition["continuity_expectation"],
        "continuity_reasons": transition["continuity_reasons"],
        "continuity_focus": transition["continuity_focus"],
        "frame_similarity": transition["frame_similarity"],
    }


def _transition_target_shot_ids(transition: dict, scope: str) -> list[str]:
    if scope == "both":
        return [transition["from_shot_id"], transition["to_shot_id"]]
    return [transition["to_shot_id"]]


def _source_regeneration_actions(output_dir: Path, source_fidelity_report: dict) -> list[dict]:
    actions: list[dict] = []
    for report in source_fidelity_report.get("shot_reports", []):
        status = report.get("source_fidelity_status")
        if status not in {"review", "warning"}:
            continue
        shot_id = report["shot_id"]
        recommended_action = report.get("recommended_action", "inspect_source_fidelity")
        requires_plan_repair = recommended_action == "repair_shot_plan_before_rerender"
        rerender_command = _rerender_command(output_dir, shot_ids=[shot_id], reuse_audio=True)
        action = {
            "issue_type": "source_fidelity",
            "issue_id": f"source_fidelity::{shot_id}",
            "shot_id": shot_id,
            "status": status,
            "recommended_action": recommended_action,
            "can_rerender_directly": not requires_plan_repair,
            "requires_plan_repair": requires_plan_repair,
            "target_shot_ids": [shot_id],
            "command": "" if requires_plan_repair else rerender_command,
            "rerender_command_after_plan_repair": rerender_command,
            "reasons": report.get("reasons", []),
            "source_fidelity_score": report.get("source_fidelity_score", 0.0),
            "source_beat": report.get("source_beat", ""),
            "action": report.get("action", ""),
            "dialogue": report.get("dialogue", ""),
            "speaker": report.get("speaker", ""),
            "location": report.get("location", ""),
            "characters": report.get("characters", []),
            "review_paths": report.get("review_paths", {}),
        }
        if requires_plan_repair:
            action["plan_repair_note"] = (
                "The planned shot no longer matches the source beat. Repair adaptation.json/plan.json "
                "or regenerate the adaptation before rerendering this shot."
            )
        actions.append(action)
    return actions


def _visual_regeneration_actions(output_dir: Path, visual_fidelity_report: dict) -> list[dict]:
    actions: list[dict] = []
    for report in visual_fidelity_report.get("shot_reports", []):
        status = report.get("visual_fidelity_status")
        if status not in {"review", "warning"}:
            continue
        shot_id = report["shot_id"]
        actions.append(
            {
                "issue_type": "visual_fidelity",
                "issue_id": f"visual_fidelity::{shot_id}",
                "shot_id": shot_id,
                "status": status,
                "recommended_action": report.get("recommended_action", "rerender_selected_shot"),
                "can_rerender_directly": True,
                "requires_plan_repair": False,
                "target_shot_ids": [shot_id],
                "command": _rerender_command(output_dir, shot_ids=[shot_id], reuse_audio=True),
                "reasons": report.get("reasons", []),
                "visual_fidelity_score": report.get("visual_fidelity_score", 0.0),
                "best_frame_score": report.get("best_frame_score", 0.0),
                "last_frame_score": report.get("last_frame_score", 0.0),
                "reference": report.get("reference", {}),
                "frame_paths": report.get("frame_paths", {}),
                "source_beat": report.get("source_beat", ""),
                "action": report.get("action", ""),
            }
        )
    return actions


def _regeneration_plan_status(actions: list[dict]) -> str:
    if not actions:
        return "no_action_needed"
    has_direct_rerender = any(action.get("can_rerender_directly", True) for action in actions)
    has_plan_repair = any(action.get("requires_plan_repair", False) for action in actions)
    if has_direct_rerender and has_plan_repair:
        return "needs_regeneration_and_plan_repair"
    if has_plan_repair:
        return "needs_plan_repair"
    return "needs_regeneration"


def _regeneration_action_type_counts(actions: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for action in actions:
        issue_type = action.get("issue_type", "unknown")
        counts[issue_type] = counts.get(issue_type, 0) + 1
    return counts


def _regeneration_action_status_counts(actions: list[dict]) -> dict[str, int]:
    counts = {"review": 0, "warning": 0}
    for action in actions:
        status = action.get("status", "review")
        counts[status] = counts.get(status, 0) + 1
    return counts


def _unique_action_shot_ids(actions: list[dict]) -> list[str]:
    shot_ids: set[str] = set()
    for action in actions:
        shot_ids.update(shot_id for shot_id in action.get("target_shot_ids", []) if shot_id)
        if action.get("shot_id"):
            shot_ids.add(action["shot_id"])
    return sorted(shot_ids)


def _rerender_command(
    output_dir: Path,
    *,
    shot_ids: list[str] | None = None,
    from_continuity_review: bool = False,
    from_all_reports: bool = False,
    include_plan_repair_shots: bool = False,
    transition_scope: str = "to-shot",
    reuse_audio: bool = True,
) -> str:
    parts = ["python", "-m", "storycell.cli", "rerender-shots", "--run-dir", str(output_dir)]
    if from_continuity_review:
        parts.extend(["--from-continuity-review", "--transition-scope", transition_scope])
    if from_all_reports:
        parts.append("--from-all-reports")
        if include_plan_repair_shots:
            parts.append("--include-plan-repair-shots")
    for shot_id in shot_ids or []:
        parts.extend(["--shot-id", shot_id])
    if reuse_audio:
        parts.append("--reuse-audio")
    return " ".join(shlex.quote(part) for part in parts)


def _continuity_focus(from_item: dict, to_item: dict, shared_characters: list[str]) -> list[str]:
    focus: list[str] = []
    if shared_characters:
        focus.append("Match shared character face, wardrobe, body scale, and screen direction: " + ", ".join(shared_characters))
    if from_item["location"] == to_item["location"]:
        focus.append(f"Preserve geography and prop positions inside {from_item['location']}.")
    else:
        focus.append(f"Bridge location change from {from_item['location']} to {to_item['location']} without losing story continuity.")
    if from_item.get("time_of_day") != to_item.get("time_of_day"):
        focus.append(
            f"Carry the intended time transition from {from_item.get('time_of_day') or 'source-defined'} "
            f"to {to_item.get('time_of_day') or 'source-defined'}."
        )
    if from_item.get("speaker") or to_item.get("speaker"):
        focus.append(f"Dialogue handoff: {from_item.get('speaker') or 'none'} to {to_item.get('speaker') or 'none'}.")
    return focus


def _draw_contact_sheet(path: Path, review_manifest: dict) -> Path:
    items = review_manifest["items"]
    columns = 2
    card_w = 760
    card_h = 360
    margin = 28
    gap = 22
    title_h = 74
    rows = max(1, (len(items) + columns - 1) // columns)
    width = margin * 2 + columns * card_w + (columns - 1) * gap
    height = margin * 2 + title_h + rows * card_h + (rows - 1) * gap
    image = Image.new("RGB", (width, height), (18, 20, 24))
    draw = ImageDraw.Draw(image)
    title_font = _load_font(32)
    header_font = _load_font(24)
    body_font = _load_font(20)
    small_font = _load_font(17)

    draw.text((margin, margin), f"{review_manifest['title']} shot review", fill=(242, 237, 224), font=title_font)
    draw.text((margin, margin + 42), f"{len(items)} shots generated from the source novel", fill=(165, 179, 184), font=small_font)

    for item_index, item in enumerate(items):
        row = item_index // columns
        col = item_index % columns
        x = margin + col * (card_w + gap)
        y = margin + title_h + row * (card_h + gap)
        _draw_review_card(image, draw, item, x, y, card_w, card_h, header_font, body_font, small_font)

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=90)
    return path


def _draw_review_card(
    image: Image.Image,
    draw: ImageDraw.ImageDraw,
    item: dict,
    x: int,
    y: int,
    width: int,
    height: int,
    header_font: ImageFont.ImageFont,
    body_font: ImageFont.ImageFont,
    small_font: ImageFont.ImageFont,
) -> None:
    draw.rectangle([x, y, x + width, y + height], fill=(31, 34, 39), outline=(70, 76, 84), width=1)
    thumb = Image.open(item["thumbnail_path"]).convert("RGB")
    thumb_w = 320
    thumb_h = 180
    thumb.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
    thumb_canvas = Image.new("RGB", (thumb_w, thumb_h), (8, 10, 13))
    thumb_canvas.paste(thumb, ((thumb_w - thumb.width) // 2, (thumb_h - thumb.height) // 2))
    image.paste(thumb_canvas, (x + 18, y + 58))

    header = f"{item['index']:02d}. {item['shot_id']}"
    draw.text((x + 18, y + 18), header, fill=(239, 232, 215), font=header_font)
    draw.text((x + 356, y + 60), f"Location: {item['location']}", fill=(183, 203, 207), font=small_font)
    draw.text((x + 356, y + 86), f"Time: {item.get('time_of_day') or 'source-defined'}", fill=(164, 178, 185), font=small_font)
    characters = ", ".join(item["characters"]) or "none"
    draw.text((x + 356, y + 112), f"Characters: {characters}", fill=(216, 202, 170), font=small_font)
    draw.text((x + 356, y + 138), f"Speaker: {item.get('speaker') or 'none'}", fill=(224, 212, 176), font=small_font)
    draw.text((x + 356, y + 164), f"Camera: {item['camera']}", fill=(164, 178, 185), font=small_font)
    draw.text((x + 356, y + 190), f"Duration: {item['duration_seconds']:.2f}s", fill=(164, 178, 185), font=small_font)
    sequence = _sequence_label(item)
    for line in _wrap_text(f"Sequence: {sequence}", small_font, width - 374)[:1]:
        draw.text((x + 356, y + 216), line, fill=(151, 188, 176), font=small_font)

    text_y = y + 252
    for label, value, color in [
        ("Action", item["action"], (236, 231, 219)),
        ("Dialogue", item["dialogue"], (224, 212, 176)),
        ("Source", item["source_beat"], (164, 178, 185)),
    ]:
        lines = _wrap_text(f"{label}: {value}", body_font if label != "Source" else small_font, width - 42)
        for line in lines[:2 if label != "Source" else 1]:
            draw.text((x + 18, text_y), line, fill=color, font=body_font if label != "Source" else small_font)
            text_y += 25 if label != "Source" else 22
        text_y += 4


def _escape_concat_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "'\\''")


def _escape_filter_path(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace("'", "\\'")


def _srt_timestamp(seconds: float) -> str:
    milliseconds = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _clean_subtitle_text(text: str) -> str:
    return " ".join(line.strip() for line in text.strip().splitlines() if line.strip())


def _wrap_text(text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    if not text:
        return [""]
    words = text.split() if " " in text else list(text)
    lines: list[str] = []
    current = ""
    scratch = Image.new("RGB", (1, 1))
    draw = ImageDraw.Draw(scratch)
    for word in words:
        separator = " " if " " in text and current else ""
        candidate = f"{current}{separator}{word}".strip()
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [text]


def _sequence_label(item: dict) -> str:
    previous_id = _compact_shot_id(item.get("previous_shot", {}).get("shot_id") if item.get("previous_shot") else "START")
    current_id = _compact_shot_id(item["shot_id"])
    next_id = _compact_shot_id(item.get("next_shot", {}).get("shot_id") if item.get("next_shot") else "END")
    return f"{previous_id} > {current_id} > {next_id}"


def _compact_shot_id(shot_id: str) -> str:
    return shot_id.replace("scene_", "s").replace("_shot_", "_sh")


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_name in [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _assert_nonempty(path: Path) -> None:
    if not path.exists() or path.stat().st_size <= 0:
        raise RuntimeError(f"Expected non-empty output file: {path}")
