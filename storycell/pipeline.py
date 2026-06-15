from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json
import re
import shutil

from .audio_backends import AudioBackend
from .editor import (
    burn_subtitles,
    concatenate_clips,
    mux_video_audio,
    write_artifact_table,
    write_review_assets,
    write_srt,
)
from .models import (
    AdaptedNovel,
    RunManifest,
    Shot,
    ShotArtifact,
    StoryPlan,
    adapted_novel_from_dict,
    read_story_plan,
    run_manifest_from_dict,
    write_json,
)
from .novel_adapter import (
    adapt_novel,
    repair_adaptation_coverage,
    repair_adaptation_density,
    repair_adaptation_shot_coverage,
    with_limited_shots,
)
from .planner import plan_story
from .quality import evaluate_adaptation
from .video_backends import VideoBackend, probe_video_duration


def run_pipeline(
    *,
    output_dir: Path,
    video_backend: VideoBackend,
    audio_backend: AudioBackend,
    script_or_direction: str | None = None,
    max_shots: int | None = None,
) -> RunManifest:
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = plan_story(script_or_direction)
    if max_shots is not None:
        plan = StoryPlan(
            title=plan.title,
            logline=plan.logline,
            script=plan.script,
            style_bible=plan.style_bible,
            characters=plan.characters,
            shots=plan.shots[:max_shots],
        )

    script_path = output_dir / "script.txt"
    script_path.write_text(plan.script + "\n", encoding="utf-8")
    return _render_story_plan(
        output_dir=output_dir,
        plan=plan,
        script_path=script_path,
        video_backend=video_backend,
        audio_backend=audio_backend,
    )


def run_novel_pipeline(
    *,
    output_dir: Path,
    video_backend: VideoBackend,
    audio_backend: AudioBackend,
    novel_text: str,
    target_format: str,
    max_scenes: int,
    shots_per_scene: int,
    planner_backend: str = "rules",
    planner_model: str | None = None,
    planner_device: str = "cpu",
    strict_llm: bool = False,
    max_shots: int | None = None,
    quality_policy: str = "auto",
) -> RunManifest:
    if quality_policy not in {"warn", "auto", "fail"}:
        raise ValueError(f"Unsupported quality policy: {quality_policy}")

    output_dir.mkdir(parents=True, exist_ok=True)
    adaptation = adapt_novel(
        novel_text,
        target_format=target_format,
        max_scenes=max_scenes,
        shots_per_scene=shots_per_scene,
        planner_backend=planner_backend,
        planner_model=planner_model,
        planner_device=planner_device,
        strict_llm=strict_llm,
    )
    adaptation = with_limited_shots(adaptation, max_shots)
    adaptation = repair_adaptation_coverage(adaptation)
    if quality_policy in {"auto", "fail"} and max_shots is None:
        adaptation = _repair_quality_issues(adaptation)
    adaptation = _prepare_adaptation_for_readable_timing(adaptation)
    plan = _prepare_plan_for_video_backend(adaptation.to_story_plan(), video_backend)

    source_path = output_dir / "source_novel.txt"
    script_path = output_dir / "episode_script.md"
    source_path.write_text(adaptation.source_text + "\n", encoding="utf-8")
    script_path.write_text(plan.script + "\n", encoding="utf-8")
    write_json(output_dir / "adaptation.json", adaptation)
    quality_report = _quality_report_with_policy(adaptation, quality_policy)
    (output_dir / "quality_report.json").write_text(
        json.dumps(quality_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _enforce_quality_policy(quality_report, quality_policy)

    manifest = _render_story_plan(
        output_dir=output_dir,
        plan=plan,
        script_path=script_path,
        video_backend=video_backend,
        audio_backend=audio_backend,
    )
    _append_reference_asset_report(
        quality_report_path=output_dir / "quality_report.json",
        reference_manifest_path=output_dir / "assets" / "reference_manifest.json",
    )
    _append_rendered_continuity_report(
        quality_report_path=output_dir / "quality_report.json",
        continuity_manifest_path=manifest.review_continuity_manifest_path,
    )
    _append_source_fidelity_report(
        quality_report_path=output_dir / "quality_report.json",
        source_fidelity_report_path=manifest.review_source_fidelity_report_path,
    )
    _append_visual_fidelity_report(
        quality_report_path=output_dir / "quality_report.json",
        visual_fidelity_report_path=manifest.review_visual_fidelity_report_path,
    )
    _append_regeneration_plan_report(
        quality_report_path=output_dir / "quality_report.json",
        regeneration_plan_path=manifest.review_regeneration_plan_path,
    )
    _append_audio_delivery_report(
        quality_report_path=output_dir / "quality_report.json",
        manifest=manifest,
    )
    append_episode_delivery_report(
        quality_report_path=output_dir / "quality_report.json",
        manifest=manifest,
    )
    return manifest


def rerender_shots(
    *,
    output_dir: Path,
    video_backend: VideoBackend,
    audio_backend: AudioBackend,
    shot_ids: set[str] | None = None,
    from_continuity_review: bool = False,
    from_all_reports: bool = False,
    include_plan_repair_shots: bool = False,
    transition_scope: str = "to-shot",
    rerender_audio: bool = True,
) -> RunManifest:
    if transition_scope not in {"to-shot", "both"}:
        raise ValueError(f"Unsupported transition scope: {transition_scope}")

    manifest_path = output_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing run manifest: {manifest_path}")
    run_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    plan_path = _resolve_run_path(output_dir, run_manifest.get("plan_path"), output_dir / "plan.json")
    script_path = _resolve_run_path(output_dir, run_manifest.get("script_path"), output_dir / "episode_script.md")
    if not plan_path.exists():
        raise FileNotFoundError(f"Missing plan for rerender: {plan_path}")
    if not script_path.exists():
        raise FileNotFoundError(f"Missing script for rerender: {script_path}")

    plan = read_story_plan(plan_path)
    selected_shot_ids = set(shot_ids or set())
    if from_continuity_review:
        continuity_manifest_path = _resolve_run_path(
            output_dir,
            run_manifest.get("review_continuity_manifest_path"),
            output_dir / "review" / "continuity_manifest.json",
        )
        selected_shot_ids.update(_shot_ids_from_continuity_review(continuity_manifest_path, transition_scope))
    if from_all_reports:
        regeneration_plan_path = _resolve_run_path(
            output_dir,
            run_manifest.get("review_regeneration_plan_path"),
            output_dir / "review" / "regeneration_plan.json",
        )
        selected_shot_ids.update(
            _shot_ids_from_regeneration_plan(
                regeneration_plan_path,
                include_plan_repair_shots=include_plan_repair_shots,
            )
        )

    if not selected_shot_ids:
        if from_continuity_review or from_all_reports:
            print("[storycell] no directly rerenderable review/warning shots found; rerender skipped", flush=True)
            return run_manifest_from_dict(run_manifest)
        raise ValueError("No shots selected for rerender. Pass --shot-id, --from-continuity-review, or --from-all-reports.")
    known_shot_ids = {shot.id for shot in plan.shots}
    unknown_shot_ids = sorted(selected_shot_ids - known_shot_ids)
    if unknown_shot_ids:
        raise ValueError("Unknown shot id(s) for this run: " + ", ".join(unknown_shot_ids))

    print("[storycell] rerendering selected shots: " + ", ".join(sorted(selected_shot_ids)), flush=True)
    manifest = _render_story_plan(
        output_dir=output_dir,
        plan=plan,
        script_path=script_path,
        video_backend=video_backend,
        audio_backend=audio_backend,
        selected_shot_ids=selected_shot_ids,
        rerender_audio=rerender_audio,
    )
    _append_reference_asset_report(
        quality_report_path=output_dir / "quality_report.json",
        reference_manifest_path=output_dir / "assets" / "reference_manifest.json",
    )
    _append_rendered_continuity_report(
        quality_report_path=output_dir / "quality_report.json",
        continuity_manifest_path=manifest.review_continuity_manifest_path,
    )
    _append_source_fidelity_report(
        quality_report_path=output_dir / "quality_report.json",
        source_fidelity_report_path=manifest.review_source_fidelity_report_path,
    )
    _append_visual_fidelity_report(
        quality_report_path=output_dir / "quality_report.json",
        visual_fidelity_report_path=manifest.review_visual_fidelity_report_path,
    )
    _append_regeneration_plan_report(
        quality_report_path=output_dir / "quality_report.json",
        regeneration_plan_path=manifest.review_regeneration_plan_path,
    )
    _mark_semantic_fidelity_stale(
        quality_report_path=output_dir / "quality_report.json",
        rerendered_shot_ids=selected_shot_ids,
    )
    _mark_semantic_plan_repair_rerendered(
        quality_report_path=output_dir / "quality_report.json",
        rerendered_shot_ids=selected_shot_ids,
    )
    _append_audio_delivery_report(
        quality_report_path=output_dir / "quality_report.json",
        manifest=manifest,
    )
    append_episode_delivery_report(
        quality_report_path=output_dir / "quality_report.json",
        manifest=manifest,
    )
    return manifest


def rebuild_audio(
    *,
    output_dir: Path,
    audio_backend: AudioBackend,
    shot_ids: set[str] | None = None,
) -> RunManifest:
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing run manifest: {manifest_path}")
    run_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    plan_path = _resolve_run_path(output_dir, run_manifest.get("plan_path"), output_dir / "plan.json")
    script_path = _resolve_run_path(output_dir, run_manifest.get("script_path"), output_dir / "episode_script.md")
    if not plan_path.exists():
        raise FileNotFoundError(f"Missing plan for audio rebuild: {plan_path}")
    if not script_path.exists():
        raise FileNotFoundError(f"Missing script for audio rebuild: {script_path}")

    plan = read_story_plan(plan_path)
    selected_audio_shot_ids = set(shot_ids or {shot.id for shot in plan.shots})
    known_shot_ids = {shot.id for shot in plan.shots}
    unknown_shot_ids = sorted(selected_audio_shot_ids - known_shot_ids)
    if unknown_shot_ids:
        raise ValueError("Unknown shot id(s) for this run: " + ", ".join(unknown_shot_ids))
    if not selected_audio_shot_ids:
        raise ValueError("No shots selected for audio rebuild.")

    print("[storycell] rebuilding audio for shots: " + ", ".join(sorted(selected_audio_shot_ids)), flush=True)
    video_backend = _ReuseExistingVideoBackend(
        name=run_manifest.get("backend", "reused-video"),
        renders_dialogue_text=run_manifest.get("backend") in {"manju", "tv-animatic", "storyboard"},
    )
    manifest = _render_story_plan(
        output_dir=output_dir,
        plan=plan,
        script_path=script_path,
        video_backend=video_backend,
        audio_backend=audio_backend,
        selected_shot_ids=set(),
        selected_audio_shot_ids=selected_audio_shot_ids,
        rerender_audio=True,
    )
    _refresh_adaptation_quality_report(output_dir / "quality_report.json", output_dir / "adaptation.json")
    _append_reference_asset_report(
        quality_report_path=output_dir / "quality_report.json",
        reference_manifest_path=output_dir / "assets" / "reference_manifest.json",
    )
    _append_rendered_continuity_report(
        quality_report_path=output_dir / "quality_report.json",
        continuity_manifest_path=manifest.review_continuity_manifest_path,
    )
    _append_source_fidelity_report(
        quality_report_path=output_dir / "quality_report.json",
        source_fidelity_report_path=manifest.review_source_fidelity_report_path,
    )
    _append_visual_fidelity_report(
        quality_report_path=output_dir / "quality_report.json",
        visual_fidelity_report_path=manifest.review_visual_fidelity_report_path,
    )
    _append_regeneration_plan_report(
        quality_report_path=output_dir / "quality_report.json",
        regeneration_plan_path=manifest.review_regeneration_plan_path,
    )
    _append_audio_delivery_report(
        quality_report_path=output_dir / "quality_report.json",
        manifest=manifest,
    )
    append_episode_delivery_report(
        quality_report_path=output_dir / "quality_report.json",
        manifest=manifest,
    )
    return manifest


class _ReuseExistingVideoBackend(VideoBackend):
    def __init__(self, *, name: str, renders_dialogue_text: bool) -> None:
        self.name = name
        self.renders_dialogue_text = renders_dialogue_text

    def prepare_run(self, plan: StoryPlan, output_dir: Path) -> None:
        return None

    def generate(self, plan: StoryPlan, shot: Shot, output_path: Path) -> Path:
        raise RuntimeError("rebuild-audio reuses existing video clips and must not render video")


def _repair_quality_issues(adaptation: AdaptedNovel) -> AdaptedNovel:
    report = evaluate_adaptation(adaptation)
    issue_types = {issue["type"] for issue in report["issues"]}
    if "scene_without_shots" in issue_types or "low_shot_density" in issue_types:
        adaptation = repair_adaptation_density(adaptation, min_shots_per_scene=2)
        adaptation = repair_adaptation_coverage(adaptation)
        report = evaluate_adaptation(adaptation)
        issue_types = {issue["type"] for issue in report["issues"]}
    if "shot_source_coverage_gap" in issue_types:
        adaptation = repair_adaptation_shot_coverage(adaptation)
        adaptation = repair_adaptation_coverage(adaptation)
    return adaptation


def _prepare_adaptation_for_readable_timing(adaptation: AdaptedNovel) -> AdaptedNovel:
    shots = [_shot_with_readable_duration(shot, target_format=adaptation.target_format) for shot in adaptation.shots]
    if all(new_shot is old_shot for new_shot, old_shot in zip(shots, adaptation.shots)):
        return adaptation
    notes = list(adaptation.adaptation_notes)
    if not any("readable shot durations" in note for note in notes):
        notes.append(
            "Pipeline adjusted readable shot durations from dialogue/narration length so subtitles and voice have enough screen time."
        )
    return replace(adaptation, shots=shots, adaptation_notes=notes)


def _shot_with_readable_duration(shot: Shot, *, target_format: str) -> Shot:
    readable_duration = _estimate_readable_duration_seconds(shot, target_format=target_format)
    if readable_duration <= shot.duration_seconds + 0.05:
        return shot
    return replace(shot, duration_seconds=readable_duration)


def _estimate_readable_duration_seconds(shot: Shot, *, target_format: str) -> float:
    base_min = 3.2 if target_format == "manju" else 3.0
    max_single_shot = 8.0 if target_format == "manju" else 7.0
    timing_text = _duration_timing_text(shot)
    if not timing_text:
        return base_min

    cjk_count = len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", timing_text))
    ascii_words = len(re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", timing_text))
    punctuation_count = len(re.findall(r"[，,。.!！?？；;：:、]", timing_text))
    readable_seconds = (cjk_count / 7.2) + (ascii_words / 2.6)
    pause_seconds = min(1.2, punctuation_count * 0.12)
    estimated = max(base_min, readable_seconds + pause_seconds + 0.7)
    return round(min(max_single_shot, estimated), 1)


def _duration_timing_text(shot: Shot) -> str:
    subtitle_text = _subtitle_text(shot).strip()
    if subtitle_text:
        return subtitle_text
    return (shot.dialogue or shot.action or shot.title).strip()


def _prepare_plan_for_video_backend(plan: StoryPlan, video_backend: VideoBackend) -> StoryPlan:
    if video_backend.name != "hunyuan-i2v":
        return plan
    shots = [_stabilize_hunyuan_i2v_shot(shot) for shot in plan.shots]
    if all(new_shot is old_shot for new_shot, old_shot in zip(shots, plan.shots)):
        return plan
    return StoryPlan(
        title=plan.title,
        logline=plan.logline,
        script=plan.script,
        style_bible=plan.style_bible,
        characters=plan.characters,
        shots=shots,
    )


def _stabilize_hunyuan_i2v_shot(shot):
    if len(shot.characters) <= 1:
        return shot
    text = " ".join([shot.action, shot.dialogue, shot.location, shot.continuity, shot.prompt]).lower()
    has_door_reveal = any(term in text for term in ["推门", "门外", "门口", "door", "entrance", "enter"])
    has_extra_sensitive_reveal = any(term in text for term in ["沈梨", "妹妹", "sister", "哥？", "哥?"])
    if not (has_door_reveal and has_extra_sensitive_reveal):
        return shot
    primary = shot.speaker if shot.speaker in shot.characters else ""
    if not primary:
        for name in shot.characters:
            if name in shot.action or name in shot.dialogue:
                primary = name
                break
    if not primary:
        return shot
    offscreen = [name for name in shot.characters if name != primary]
    if not offscreen:
        return shot
    repair_targets = [
        f"visible cast repair: show only {primary} in this shot",
        f"{', '.join(offscreen)} must be implied only by eyeline or dialogue, not shown",
        "all other named characters are offscreen eyeline targets, not visible bodies",
        "no extra people, no child, no shopkeeper, no third person",
        "offscreen character(s): " + ", ".join(offscreen),
        "visible character identity and wardrobe: " + primary,
    ]
    repair_note = " Visual repair requirement: clearly show " + "; ".join(repair_targets) + "."
    return replace(
        shot,
        characters=[primary],
        action=_replace_or_append_visual_repair(shot.action, repair_note),
        prompt=_replace_or_append_semantic_note(
            shot.prompt,
            "Semantic repair note for next render: Hunyuan-I2V cast-stability staging for this doorway reveal. "
            "Next render must clearly show, in the image content and not only in subtitles: "
            + "; ".join(repair_targets)
            + ". End semantic repair note.",
        ),
        continuity=_replace_or_append_semantic_note(
            shot.continuity,
            "Semantic repair note for next render: Hunyuan-I2V cast-stability staging for this doorway reveal. "
            "Next render must clearly show, in the image content and not only in subtitles: "
            + "; ".join(repair_targets)
            + ". End semantic repair note.",
        ),
    )


def _replace_or_append_visual_repair(text: str, note: str) -> str:
    marker = "Visual repair requirement:"
    base = text.split(marker, 1)[0].rstrip()
    return base + note


def _replace_or_append_semantic_note(text: str, note: str) -> str:
    marker = "Semantic repair note for next render:"
    if marker not in text:
        return (text.rstrip() + " " + note).strip()
    base = text.split(marker, 1)[0].rstrip()
    return (base + " " + note).strip()


def _quality_report_with_policy(adaptation: AdaptedNovel, quality_policy: str) -> dict:
    report = evaluate_adaptation(adaptation)
    blocking_issues = _blocking_quality_issues(report, quality_policy)
    report["quality_policy"] = quality_policy
    report["policy_pass"] = not blocking_issues
    report["blocking_issue_count"] = len(blocking_issues)
    report["blocking_issues"] = blocking_issues
    return report


def _blocking_quality_issues(report: dict, quality_policy: str) -> list[dict]:
    if quality_policy == "warn":
        return []
    if quality_policy == "auto":
        return [issue for issue in report["issues"] if issue["severity"] == "error"]
    return list(report["issues"])


def _enforce_quality_policy(report: dict, quality_policy: str) -> None:
    blocking_issues = report.get("blocking_issues", [])
    if not blocking_issues:
        return
    issue_list = "; ".join(f"{issue['type']}: {issue['message']}" for issue in blocking_issues)
    raise RuntimeError(f"Novel adaptation quality policy '{quality_policy}' blocked rendering: {issue_list}")


def _append_reference_asset_report(*, quality_report_path: Path, reference_manifest_path: Path) -> None:
    if not quality_report_path.exists() or not reference_manifest_path.exists():
        return

    report = json.loads(quality_report_path.read_text(encoding="utf-8"))
    reference_manifest = json.loads(reference_manifest_path.read_text(encoding="utf-8"))
    referenced_paths = _reference_manifest_paths(reference_manifest)
    missing_paths = [path for path in referenced_paths if not Path(path).exists()]
    shot_references = reference_manifest.get("shot_references", [])
    unsigned_shot_reference_ids = [
        item.get("shot_id", "")
        for item in shot_references
        if not item.get("reference_signature")
    ]
    report["reference_assets"] = {
        "manifest_path": str(reference_manifest_path),
        "reference_signature_version": reference_manifest.get("reference_signature_version"),
        "character_reference_count": reference_manifest.get("character_reference_count", 0),
        "external_character_reference_count": reference_manifest.get("external_character_reference_count", 0),
        "scene_reference_count": reference_manifest.get("scene_reference_count", 0),
        "external_scene_reference_count": reference_manifest.get("external_scene_reference_count", 0),
        "shot_reference_count": reference_manifest.get("shot_reference_count", 0),
        "external_shot_reference_count": reference_manifest.get("external_shot_reference_count", 0),
        "signed_shot_reference_count": len(shot_references) - len(unsigned_shot_reference_ids),
        "unsigned_shot_reference_ids": [shot_id for shot_id in unsigned_shot_reference_ids if shot_id],
        "shot_references_using_external_characters": sum(
            1
            for item in shot_references
            if item.get("uses_external_character_composites")
        ),
        "missing_reference_paths": missing_paths,
        "signature_ready": not unsigned_shot_reference_ids,
        "ready": not missing_paths and not unsigned_shot_reference_ids,
    }
    quality_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def _append_rendered_continuity_report(*, quality_report_path: Path, continuity_manifest_path: Path | str) -> None:
    continuity_manifest_path = Path(continuity_manifest_path)
    if not quality_report_path.exists() or not continuity_manifest_path.exists():
        return

    report = json.loads(quality_report_path.read_text(encoding="utf-8"))
    continuity_manifest = json.loads(continuity_manifest_path.read_text(encoding="utf-8"))
    frame_paths = _continuity_frame_paths(continuity_manifest)
    missing_paths = [path for path in frame_paths if not Path(path).exists()]
    status_counts = continuity_manifest.get("transition_status_counts", {})
    regeneration_plan_path = continuity_manifest_path.parent / "regeneration_plan.json"
    regeneration_plan = _read_optional_json(regeneration_plan_path)
    report["rendered_continuity"] = {
        "manifest_path": str(continuity_manifest_path),
        "transition_count": continuity_manifest.get("transition_count", 0),
        "transition_status_counts": status_counts,
        "review_transition_count": status_counts.get("review", 0),
        "warning_transition_count": status_counts.get("warning", 0),
        "transitions_requiring_review": continuity_manifest.get("transitions_requiring_review", []),
        "regeneration_plan_path": str(regeneration_plan_path) if regeneration_plan else "",
        "regeneration_status": regeneration_plan.get("status", "") if regeneration_plan else "",
        "regeneration_action_count": regeneration_plan.get("action_count", 0) if regeneration_plan else 0,
        "missing_frame_paths": missing_paths,
        "ready": not missing_paths,
    }
    quality_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_optional_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _append_source_fidelity_report(*, quality_report_path: Path, source_fidelity_report_path: Path | str) -> None:
    source_fidelity_report_path = Path(source_fidelity_report_path)
    if not quality_report_path.exists() or not source_fidelity_report_path.exists():
        return
    report = json.loads(quality_report_path.read_text(encoding="utf-8"))
    source_fidelity_report = json.loads(source_fidelity_report_path.read_text(encoding="utf-8"))
    status_counts = source_fidelity_report.get("source_fidelity_status_counts", {})
    report["source_fidelity"] = {
        "manifest_path": str(source_fidelity_report_path),
        "shot_count": source_fidelity_report.get("shot_count", 0),
        "source_fidelity_status_counts": status_counts,
        "review_shot_count": status_counts.get("review", 0),
        "warning_shot_count": status_counts.get("warning", 0),
        "shots_requiring_review": source_fidelity_report.get("shots_requiring_review", []),
        "ready": status_counts.get("review", 0) == 0 and status_counts.get("warning", 0) == 0,
    }
    quality_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def _append_visual_fidelity_report(*, quality_report_path: Path, visual_fidelity_report_path: Path | str) -> None:
    visual_fidelity_report_path = Path(visual_fidelity_report_path)
    if not quality_report_path.exists() or not visual_fidelity_report_path.exists():
        return
    report = json.loads(quality_report_path.read_text(encoding="utf-8"))
    visual_fidelity_report = json.loads(visual_fidelity_report_path.read_text(encoding="utf-8"))
    status_counts = visual_fidelity_report.get("visual_fidelity_status_counts", {})
    report["visual_fidelity"] = {
        "manifest_path": str(visual_fidelity_report_path),
        "shot_count": visual_fidelity_report.get("shot_count", 0),
        "visual_fidelity_status_counts": status_counts,
        "review_shot_count": status_counts.get("review", 0),
        "warning_shot_count": status_counts.get("warning", 0),
        "shots_requiring_review": visual_fidelity_report.get("shots_requiring_review", []),
        "ready": status_counts.get("review", 0) == 0 and status_counts.get("warning", 0) == 0,
    }
    quality_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def _append_regeneration_plan_report(*, quality_report_path: Path, regeneration_plan_path: Path | str) -> None:
    regeneration_plan_path = Path(regeneration_plan_path)
    if not quality_report_path.exists() or not regeneration_plan_path.exists():
        return
    report = json.loads(quality_report_path.read_text(encoding="utf-8"))
    regeneration_plan = json.loads(regeneration_plan_path.read_text(encoding="utf-8"))
    report["regeneration_plan"] = {
        "manifest_path": str(regeneration_plan_path),
        "status": regeneration_plan.get("status", ""),
        "action_count": regeneration_plan.get("action_count", 0),
        "direct_rerender_action_count": regeneration_plan.get("direct_rerender_action_count", 0),
        "plan_repair_action_count": regeneration_plan.get("plan_repair_action_count", 0),
        "action_type_counts": regeneration_plan.get("action_type_counts", {}),
        "action_status_counts": regeneration_plan.get("action_status_counts", {}),
        "selected_shot_ids": regeneration_plan.get("selected_shot_ids", []),
        "plan_repair_shot_ids": regeneration_plan.get("plan_repair_shot_ids", []),
        "default_all_reports_command": regeneration_plan.get("default_all_reports_command", ""),
        "ready": regeneration_plan.get("status") == "no_action_needed",
    }
    quality_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def _append_audio_delivery_report(*, quality_report_path: Path, manifest: RunManifest) -> None:
    if not quality_report_path.exists():
        return
    run_dir = Path(manifest.output_dir)
    audio_manifest_path = _resolve_run_path(run_dir, manifest.audio_manifest_path, run_dir / "audio_manifest.json")
    plan_path = _resolve_run_path(run_dir, manifest.plan_path, run_dir / "plan.json")
    if not audio_manifest_path.exists() or not plan_path.exists():
        return

    report = json.loads(quality_report_path.read_text(encoding="utf-8"))
    audio_manifest = json.loads(audio_manifest_path.read_text(encoding="utf-8"))
    plan = read_story_plan(plan_path)
    planned_speakers = {shot.id: getattr(shot, "speaker", "") for shot in plan.shots}
    items = audio_manifest.get("items", [])
    item_reports = [_audio_delivery_item_report(run_dir, item, planned_speakers) for item in items]
    status_counts = _audio_delivery_status_counts(item_reports)
    missing_shot_ids = sorted(set(planned_speakers) - {item.get("shot_id", "") for item in items})
    if missing_shot_ids:
        status_counts["review"] = status_counts.get("review", 0) + len(missing_shot_ids)
    tone_item_count = sum(1 for item in items if item.get("backend") == "tone")
    spoken_item_count = sum(1 for item in items if item.get("backend") not in {"", "tone"})
    report["audio_delivery"] = {
        "manifest_path": str(audio_manifest_path),
        "backend": manifest.audio_backend,
        "shot_count": len(planned_speakers),
        "audio_item_count": len(items),
        "spoken_item_count": spoken_item_count,
        "tone_item_count": tone_item_count,
        "missing_shot_ids": missing_shot_ids,
        "status_counts": status_counts,
        "items_requiring_review": [
            {
                "shot_id": item["shot_id"],
                "status": item["status"],
                "reasons": item["reasons"],
                "audio_path": item["audio_path"],
            }
            for item in item_reports
            if item["status"] in {"review", "warning"}
        ],
        "ready": (
            not missing_shot_ids
            and status_counts.get("review", 0) == 0
            and status_counts.get("warning", 0) == 0
            and spoken_item_count == len(planned_speakers)
        ),
    }
    quality_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def append_episode_delivery_report(
    *,
    quality_report_path: Path,
    manifest: RunManifest,
    require_semantic_review: bool | None = None,
) -> dict:
    if not quality_report_path.exists():
        return {}
    run_dir = Path(manifest.output_dir)
    report = json.loads(quality_report_path.read_text(encoding="utf-8"))
    require_semantic = (
        manifest.backend in {"hunyuan", "hunyuan-i2v"}
        if require_semantic_review is None
        else require_semantic_review
    )
    requirements = [
        _final_artifacts_requirement(run_dir, manifest),
        _adaptation_quality_requirement(report),
        _shot_source_coverage_requirement(report),
        _report_ready_requirement(report, "reference_assets", "visual reference assets"),
        _report_ready_requirement(report, "rendered_continuity", "rendered continuity"),
        _report_ready_requirement(report, "source_fidelity", "source fidelity"),
        _report_ready_requirement(report, "visual_fidelity", "visual fidelity"),
        _report_ready_requirement(report, "regeneration_plan", "regeneration plan"),
        _report_ready_requirement(report, "audio_delivery", "spoken audio delivery"),
    ]
    semantic_requirement = _semantic_delivery_requirement(report, require_semantic=require_semantic)
    if semantic_requirement:
        requirements.append(semantic_requirement)

    blocking = [requirement for requirement in requirements if not requirement["ready"]]
    delivery_report = {
        "ready": not blocking,
        "status": "ready" if not blocking else "needs_work",
        "backend": manifest.backend,
        "audio_backend": manifest.audio_backend,
        "requires_semantic_review": require_semantic,
        "final_video_path": manifest.final_video_path,
        "final_subtitled_video_path": manifest.final_subtitled_video_path,
        "requirements": requirements,
        "blocking_requirement_count": len(blocking),
        "blocking_reasons": [
            f"{requirement['name']}: " + "; ".join(requirement["reasons"])
            for requirement in blocking
        ],
    }
    report["episode_delivery"] = delivery_report
    quality_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return delivery_report


def enforce_episode_delivery_policy(delivery_report: dict, policy: str) -> None:
    if policy not in {"warn", "fail"}:
        raise ValueError(f"Unsupported delivery policy: {policy}")
    if policy != "fail" or delivery_report.get("ready", False):
        return
    reasons = "; ".join(delivery_report.get("blocking_reasons", []))
    raise RuntimeError(f"Episode delivery policy blocked output: {reasons}")


def _final_artifacts_requirement(run_dir: Path, manifest: RunManifest) -> dict:
    paths = {
        "final_video_path": _resolve_run_path(run_dir, manifest.final_video_path, run_dir / "final" / "final_video.mp4"),
        "final_subtitled_video_path": _resolve_run_path(
            run_dir,
            manifest.final_subtitled_video_path,
            run_dir / "final" / "final_video_subtitled.mp4",
        ),
        "plan_path": _resolve_run_path(run_dir, manifest.plan_path, run_dir / "plan.json"),
        "audio_manifest_path": _resolve_run_path(run_dir, manifest.audio_manifest_path, run_dir / "audio_manifest.json"),
        "subtitle_path": _resolve_run_path(run_dir, manifest.subtitle_path, run_dir / "subtitles" / "final.srt"),
    }
    missing = [f"{name}: {path}" for name, path in paths.items() if not path.exists() or path.stat().st_size <= 0]
    return {
        "name": "final artifacts",
        "ready": not missing,
        "status": "pass" if not missing else "review",
        "reasons": ["Final video, subtitles, plan, and audio manifest exist."] if not missing else ["Missing or empty artifact(s): " + "; ".join(missing)],
        "evidence": {name: str(path) for name, path in paths.items()},
    }


def _adaptation_quality_requirement(report: dict) -> dict:
    issues = report.get("issues", [])
    blocking_issues = [
        issue
        for issue in issues
        if issue.get("severity") == "error" or issue.get("type") in {"shot_source_coverage_gap", "source_coverage_gap"}
    ]
    ready = bool(report.get("pass", False)) and not blocking_issues
    return {
        "name": "adaptation quality",
        "ready": ready,
        "status": "pass" if ready else "review",
        "reasons": (
            ["Adaptation quality checks passed without blocking source coverage issues."]
            if ready
            else [
                "Blocking adaptation issue(s): "
                + "; ".join(f"{issue.get('type')}: {issue.get('message')}" for issue in blocking_issues or issues)
            ]
        ),
        "evidence": {
            "pass": report.get("pass", False),
            "policy_pass": report.get("policy_pass", False),
            "issue_count": len(issues),
        },
    }


def _shot_source_coverage_requirement(report: dict, minimum: float = 0.85) -> dict:
    ratio = report.get("shot_source_coverage_ratio")
    if ratio is None:
        return {
            "name": "shot-level source coverage",
            "ready": False,
            "status": "review",
            "reasons": ["Missing shot_source_coverage_ratio in quality_report.json."],
            "evidence": {},
        }
    ready = float(ratio) >= minimum
    return {
        "name": "shot-level source coverage",
        "ready": ready,
        "status": "pass" if ready else "review",
        "reasons": (
            [f"Shot-level source coverage {ratio:.3f} meets minimum {minimum:.2f}."]
            if ready
            else [f"Shot-level source coverage {ratio:.3f} is below minimum {minimum:.2f}."]
        ),
        "evidence": {
            "shot_source_coverage_ratio": ratio,
            "minimum": minimum,
            "shot_covered_source_unit_count": report.get("shot_covered_source_unit_count", 0),
            "source_unit_count": report.get("source_unit_count", 0),
            "shot_uncovered_source_units": report.get("shot_uncovered_source_units", []),
        },
    }


def _report_ready_requirement(report: dict, key: str, name: str) -> dict:
    section = report.get(key)
    if not section:
        return {
            "name": name,
            "ready": False,
            "status": "review",
            "reasons": [f"Missing {key} section in quality_report.json."],
            "evidence": {},
        }
    ready = bool(section.get("ready", False)) and not _section_has_open_findings(section)
    return {
        "name": name,
        "ready": ready,
        "status": "pass" if ready else "review",
        "reasons": [f"{name} ready."] if ready else _section_not_ready_reasons(section, key),
        "evidence": {
            key: {
                field: section.get(field)
                for field in [
                    "ready",
                    "status",
                    "source_fidelity_status_counts",
                    "visual_fidelity_status_counts",
                    "transition_status_counts",
                    "status_counts",
                    "action_status_counts",
                ]
                if field in section
            }
        },
    }


def _semantic_delivery_requirement(report: dict, *, require_semantic: bool) -> dict | None:
    semantic_loop = report.get("semantic_quality_loop")
    semantic_fidelity = report.get("semantic_fidelity")
    if not require_semantic and not semantic_loop and not semantic_fidelity:
        return None
    if semantic_loop:
        ready = bool(semantic_loop.get("ready", False))
        return {
            "name": "semantic frame review",
            "ready": ready,
            "status": "pass" if ready else "review",
            "reasons": ["Semantic quality loop ready."] if ready else _section_not_ready_reasons(semantic_loop, "semantic_quality_loop"),
            "evidence": {"semantic_quality_loop": semantic_loop},
        }
    if semantic_fidelity:
        ready = bool(semantic_fidelity.get("ready", False))
        return {
            "name": "semantic frame review",
            "ready": ready,
            "status": "pass" if ready else "review",
            "reasons": ["Semantic fidelity ready."] if ready else _section_not_ready_reasons(semantic_fidelity, "semantic_fidelity"),
            "evidence": {"semantic_fidelity": semantic_fidelity},
        }
    return {
        "name": "semantic frame review",
        "ready": False,
        "status": "review",
        "reasons": ["Semantic review is required for this backend but has not been run."],
        "evidence": {},
    }


def _section_not_ready_reasons(section: dict, key: str) -> list[str]:
    reasons = [f"{key} is not ready."]
    for count_key in [
        "source_fidelity_status_counts",
        "visual_fidelity_status_counts",
        "transition_status_counts",
        "semantic_fidelity_status_counts",
        "final_semantic_fidelity_status_counts",
        "status_counts",
        "action_status_counts",
    ]:
        if count_key in section:
            reasons.append(f"{count_key}: {section[count_key]}")
    if section.get("shots_requiring_review"):
        reasons.append(f"shots_requiring_review: {len(section['shots_requiring_review'])}")
    if section.get("transitions_requiring_review"):
        reasons.append(f"transitions_requiring_review: {len(section['transitions_requiring_review'])}")
    if section.get("blocking_reasons"):
        reasons.extend(section["blocking_reasons"])
    return reasons


def _section_has_open_findings(section: dict) -> bool:
    for count_key in [
        "source_fidelity_status_counts",
        "visual_fidelity_status_counts",
        "transition_status_counts",
        "semantic_fidelity_status_counts",
        "final_semantic_fidelity_status_counts",
        "status_counts",
        "action_status_counts",
    ]:
        counts = section.get(count_key)
        if not isinstance(counts, dict):
            continue
        if any(counts.get(status, 0) for status in ["review", "warning", "error", "not_configured"]):
            return True
    return False


def _audio_delivery_item_report(run_dir: Path, item: dict, planned_speakers: dict[str, str]) -> dict:
    shot_id = item.get("shot_id", "")
    backend = item.get("backend", "")
    speaker = item.get("speaker", "")
    planned_speaker = planned_speakers.get(shot_id, "")
    audio_path = _resolve_run_path(run_dir, item.get("audio_path"), run_dir / "audio" / f"{shot_id}.wav")
    reasons: list[str] = []
    status = "pass"
    if shot_id not in planned_speakers:
        status = "review"
        reasons.append("Audio item does not match any planned shot.")
    if not audio_path.exists() or audio_path.stat().st_size <= 0:
        status = "review"
        reasons.append(f"Missing or empty audio file: {audio_path}")
    if backend == "tone":
        status = _stronger_audio_status(status, "warning")
        reasons.append("Tone backend is a placeholder bed and does not synthesize spoken dialogue or narration.")
    elif not backend:
        status = _stronger_audio_status(status, "review")
        reasons.append("Audio metadata is missing backend information.")
    if backend != "tone" and not _audio_speaker_matches(speaker, planned_speaker):
        status = _stronger_audio_status(status, "review")
        reasons.append(f"Audio speaker '{speaker}' does not match planned speaker '{planned_speaker}'.")
    if backend != "tone" and not item.get("text", "").strip():
        status = _stronger_audio_status(status, "review")
        reasons.append("Audio metadata is missing spoken text.")
    if not reasons:
        reasons.append("Spoken audio metadata, speaker, and file are ready.")
    return {
        "shot_id": shot_id,
        "status": status,
        "backend": backend,
        "speaker": speaker,
        "planned_speaker": planned_speaker,
        "voice": item.get("voice", ""),
        "text": item.get("text", ""),
        "duration_seconds": item.get("duration_seconds", 0),
        "planned_duration_seconds": item.get("planned_duration_seconds", ""),
        "raw_speech_duration_seconds": item.get("raw_speech_duration_seconds", ""),
        "recommended_duration_seconds": item.get("recommended_duration_seconds", ""),
        "duration_adjusted_for_speech": item.get("duration_adjusted_for_speech", False),
        "audio_path": str(audio_path),
        "reasons": reasons,
    }


def _audio_delivery_status_counts(items: list[dict]) -> dict[str, int]:
    counts = {"pass": 0, "review": 0, "warning": 0}
    for item in items:
        status = item.get("status", "review")
        counts[status] = counts.get(status, 0) + 1
    return counts


def _stronger_audio_status(current: str, candidate: str) -> str:
    order = {"pass": 0, "warning": 1, "review": 2}
    return candidate if order.get(candidate, 0) > order.get(current, 0) else current


def _audio_speaker_matches(audio_speaker: str, planned_speaker: str) -> bool:
    if not planned_speaker:
        return True
    if audio_speaker == planned_speaker:
        return True
    narrator_aliases = {"旁白", "画外音", "VO", "V.O.", "narrator"}
    return audio_speaker in narrator_aliases and planned_speaker in narrator_aliases


def _mark_semantic_fidelity_stale(*, quality_report_path: Path, rerendered_shot_ids: set[str]) -> None:
    if not quality_report_path.exists():
        return
    report = json.loads(quality_report_path.read_text(encoding="utf-8"))
    semantic_fidelity = report.get("semantic_fidelity")
    if not semantic_fidelity:
        return
    semantic_fidelity["ready"] = False
    semantic_fidelity["stale"] = True
    semantic_fidelity["stale_shot_ids"] = sorted(rerendered_shot_ids)
    semantic_fidelity["stale_reason"] = (
        "Rendered shot media changed after semantic review. Rerun semantic-review before treating semantic fidelity as accepted."
    )
    run_dir = Path(report.get("regeneration_plan", {}).get("manifest_path", quality_report_path)).parent.parent
    if not run_dir.exists():
        run_dir = quality_report_path.parent
    semantic_fidelity["rerun_command"] = (
        "python -m storycell.cli semantic-review "
        f"--run-dir {run_dir} --backend qwen-vl"
    )
    report["semantic_fidelity"] = semantic_fidelity
    quality_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def _mark_semantic_plan_repair_rerendered(*, quality_report_path: Path, rerendered_shot_ids: set[str]) -> None:
    if not quality_report_path.exists():
        return
    report = json.loads(quality_report_path.read_text(encoding="utf-8"))
    semantic_plan_repair = report.get("semantic_plan_repair")
    if not semantic_plan_repair:
        return
    repaired_shot_ids = set(semantic_plan_repair.get("repaired_shot_ids", []))
    if not repaired_shot_ids:
        return
    rerendered_repaired_ids = sorted(repaired_shot_ids & rerendered_shot_ids)
    if not rerendered_repaired_ids:
        return
    pending_shot_ids = sorted(repaired_shot_ids - rerendered_shot_ids)
    semantic_plan_repair["rerendered_shot_ids"] = sorted(
        set(semantic_plan_repair.get("rerendered_shot_ids", [])) | set(rerendered_repaired_ids)
    )
    semantic_plan_repair["pending_rerender_shot_ids"] = pending_shot_ids
    semantic_plan_repair["needs_rerender"] = bool(pending_shot_ids)
    semantic_plan_repair["status"] = "rerendered_after_plan_repair" if not pending_shot_ids else "partially_rerendered_after_plan_repair"
    semantic_plan_repair["next_command"] = ""
    if pending_shot_ids:
        parts = ["python", "-m", "storycell.cli", "rerender-shots", "--run-dir", str(quality_report_path.parent)]
        for shot_id in pending_shot_ids:
            parts.extend(["--shot-id", shot_id])
        parts.append("--reuse-audio")
        semantic_plan_repair["next_command"] = " ".join(parts)
    report["semantic_plan_repair"] = semantic_plan_repair
    quality_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def _continuity_frame_paths(continuity_manifest: dict) -> list[str]:
    paths: list[str] = []
    for transition in continuity_manifest.get("transitions", []):
        for key in ["from_last_frame_path", "to_first_frame_path"]:
            if transition.get(key):
                paths.append(transition[key])
    return sorted(set(paths))


def _resolve_run_path(output_dir: Path, value: str | None, fallback: Path) -> Path:
    if not value:
        return fallback
    path = Path(value)
    if path.is_absolute() or path.exists():
        return path
    candidate = output_dir / path
    if candidate.exists():
        return candidate
    return path


def _shot_ids_from_continuity_review(continuity_manifest_path: Path, transition_scope: str) -> set[str]:
    if not continuity_manifest_path.exists():
        raise FileNotFoundError(f"Missing continuity manifest for rerender selection: {continuity_manifest_path}")
    continuity_manifest = json.loads(continuity_manifest_path.read_text(encoding="utf-8"))
    selected: set[str] = set()
    for transition in continuity_manifest.get("transitions", []):
        if transition.get("continuity_status") not in {"review", "warning"}:
            continue
        to_shot_id = transition.get("to_shot_id")
        from_shot_id = transition.get("from_shot_id")
        if to_shot_id:
            selected.add(to_shot_id)
        if transition_scope == "both" and from_shot_id:
            selected.add(from_shot_id)
    return selected


def _shot_ids_from_regeneration_plan(
    regeneration_plan_path: Path,
    *,
    include_plan_repair_shots: bool = False,
) -> set[str]:
    if not regeneration_plan_path.exists():
        raise FileNotFoundError(f"Missing regeneration plan for rerender selection: {regeneration_plan_path}")
    regeneration_plan = json.loads(regeneration_plan_path.read_text(encoding="utf-8"))
    selected: set[str] = set()
    for action in regeneration_plan.get("actions", []):
        if action.get("status") not in {"review", "warning"}:
            continue
        requires_plan_repair = action.get("requires_plan_repair", False)
        can_rerender_directly = action.get("can_rerender_directly", True)
        if requires_plan_repair and not include_plan_repair_shots:
            continue
        if not can_rerender_directly and not include_plan_repair_shots:
            continue
        target_shot_ids = action.get("target_shot_ids") or []
        if not target_shot_ids and action.get("shot_id"):
            target_shot_ids = [action["shot_id"]]
        selected.update(shot_id for shot_id in target_shot_ids if shot_id)
    return selected


def _reference_manifest_paths(reference_manifest: dict) -> list[str]:
    paths: list[str] = []
    for item in reference_manifest.get("character_references", []):
        if item.get("path"):
            paths.append(item["path"])
    for item in reference_manifest.get("scene_references", []):
        if item.get("path"):
            paths.append(item["path"])
    for item in reference_manifest.get("shot_references", []):
        if item.get("path"):
            paths.append(item["path"])
        paths.extend(item.get("character_reference_paths", []))
        scene_reference_path = item.get("scene_reference_path")
        if scene_reference_path:
            paths.append(scene_reference_path)
    return sorted(set(paths))


def _render_story_plan(
    *,
    output_dir: Path,
    plan: StoryPlan,
    script_path: Path,
    video_backend: VideoBackend,
    audio_backend: AudioBackend,
    selected_shot_ids: set[str] | None = None,
    selected_audio_shot_ids: set[str] | None = None,
    rerender_audio: bool = True,
) -> RunManifest:
    shots_dir = output_dir / "shots"
    audio_dir = output_dir / "audio"
    muxed_dir = output_dir / "muxed"
    subtitles_dir = output_dir / "subtitles"
    final_dir = output_dir / "final"

    plan_path = output_dir / "plan.json"
    write_json(plan_path, plan)
    video_backend.prepare_run(plan, output_dir)

    artifacts: list[ShotArtifact] = []
    muxed_paths: list[Path] = []
    subtitle_entries: list[tuple[float, float, str]] = []
    audio_manifest_items: list[dict] = []
    timeline_cursor = 0.0
    for index, shot in enumerate(plan.shots, start=1):
        video_path = shots_dir / f"{index:02d}_{shot.id}.mp4"
        audio_path = audio_dir / f"{index:02d}_{shot.id}.wav"
        audio_metadata_path = audio_path.with_suffix(".json")
        subtitle_path = subtitles_dir / f"{index:02d}_{shot.id}.srt"
        muxed_path = muxed_dir / f"{index:02d}_{shot.id}.mp4"

        should_render = selected_shot_ids is None or shot.id in selected_shot_ids
        if should_render:
            print(f"[storycell] generating video {shot.id}: {shot.title}", flush=True)
            video_backend.generate(plan, shot, video_path)
        else:
            print(f"[storycell] reusing video {shot.id}", flush=True)
            _assert_existing(video_path, label=f"video for {shot.id}")
        actual_duration = probe_video_duration(video_path)

        should_generate_audio = _should_generate_audio(
            shot,
            should_render=should_render,
            audio_path=audio_path,
            selected_audio_shot_ids=selected_audio_shot_ids,
            rerender_audio=rerender_audio,
        )
        if should_generate_audio:
            print(f"[storycell] generating audio {shot.id}", flush=True)
            audio_backend.generate(shot, audio_path)
        else:
            print(f"[storycell] reusing audio {shot.id}", flush=True)
            _assert_existing(audio_path, label=f"audio for {shot.id}")
        audio_manifest_item = _audio_manifest_item(audio_metadata_path, shot, audio_path, audio_backend.name)
        audio_manifest_items.append(audio_manifest_item)

        clip_duration = _clip_duration_with_audio(shot, audio_manifest_item)
        subtitle_text = _subtitle_text(shot)
        write_srt(subtitle_path, [(0.0, clip_duration, subtitle_text)])
        subtitle_entries.append((timeline_cursor, timeline_cursor + clip_duration, subtitle_text))
        timeline_cursor += clip_duration
        if should_render or should_generate_audio or not muxed_path.exists():
            print(f"[storycell] muxing {shot.id}", flush=True)
            mux_video_audio(
                video_path,
                audio_path,
                muxed_path,
                clip_duration,
                source_video_duration_seconds=actual_duration,
            )
        else:
            print(f"[storycell] reusing muxed clip {shot.id}", flush=True)
            _assert_existing(muxed_path, label=f"muxed clip for {shot.id}")
        muxed_paths.append(muxed_path)
        artifacts.append(
            ShotArtifact(
                shot_id=shot.id,
                video_path=str(video_path),
                audio_path=str(audio_path),
                audio_metadata_path=str(audio_metadata_path),
                subtitle_path=str(subtitle_path),
                muxed_path=str(muxed_path),
                duration_seconds=clip_duration,
                prompt=shot.prompt,
            )
        )

    final_video_path = final_dir / "final_video.mp4"
    final_subtitled_video_path = final_dir / "final_video_subtitled.mp4"
    audio_manifest_path = output_dir / "audio_manifest.json"
    final_subtitle_path = subtitles_dir / "final.srt"
    print("[storycell] concatenating final video", flush=True)
    concatenate_clips(muxed_paths, final_video_path)
    audio_manifest_path.write_text(json.dumps({"items": audio_manifest_items}, ensure_ascii=False, indent=2), encoding="utf-8")
    write_srt(final_subtitle_path, subtitle_entries)
    if video_backend.renders_dialogue_text:
        print("[storycell] preserving renderer subtitles in final video copy", flush=True)
        shutil.copyfile(final_video_path, final_subtitled_video_path)
    else:
        print("[storycell] burning subtitles into final video", flush=True)
        burn_subtitles(final_video_path, final_subtitle_path, final_subtitled_video_path)
    print("[storycell] writing review assets", flush=True)
    (
        review_manifest_path,
        review_contact_sheet_path,
        review_continuity_manifest_path,
        review_regeneration_plan_path,
        review_source_fidelity_report_path,
        review_visual_fidelity_report_path,
    ) = write_review_assets(output_dir, plan, artifacts)
    write_artifact_table(output_dir / "artifacts.csv", artifacts)

    manifest = RunManifest(
        title=plan.title,
        backend=video_backend.name,
        audio_backend=audio_backend.name,
        output_dir=str(output_dir),
        plan_path=str(plan_path),
        script_path=str(script_path),
        audio_manifest_path=str(audio_manifest_path),
        subtitle_path=str(final_subtitle_path),
        final_video_path=str(final_video_path),
        final_subtitled_video_path=str(final_subtitled_video_path),
        review_manifest_path=str(review_manifest_path),
        review_contact_sheet_path=str(review_contact_sheet_path),
        review_continuity_manifest_path=str(review_continuity_manifest_path),
        review_regeneration_plan_path=str(review_regeneration_plan_path),
        review_source_fidelity_report_path=str(review_source_fidelity_report_path),
        review_visual_fidelity_report_path=str(review_visual_fidelity_report_path),
        shot_artifacts=artifacts,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _assert_existing(path: Path, *, label: str) -> None:
    if not path.exists() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"Missing existing {label}: {path}")


def _should_generate_audio(
    shot: Shot,
    *,
    should_render: bool,
    audio_path: Path,
    selected_audio_shot_ids: set[str] | None,
    rerender_audio: bool,
) -> bool:
    if selected_audio_shot_ids is not None:
        return shot.id in selected_audio_shot_ids and (rerender_audio or not audio_path.exists())
    return should_render and (rerender_audio or not audio_path.exists())


def _refresh_adaptation_quality_report(quality_report_path: Path, adaptation_path: Path) -> None:
    if not quality_report_path.exists() or not adaptation_path.exists():
        return
    existing_report = json.loads(quality_report_path.read_text(encoding="utf-8"))
    adaptation = adapted_novel_from_dict(json.loads(adaptation_path.read_text(encoding="utf-8")))
    refreshed = evaluate_adaptation(adaptation)
    for key, value in refreshed.items():
        existing_report[key] = value
    existing_report["quality_policy"] = existing_report.get("quality_policy", "auto")
    existing_report["blocking_issues"] = existing_report.get("blocking_issues", [])
    existing_report["blocking_issue_count"] = existing_report.get("blocking_issue_count", 0)
    existing_report["policy_pass"] = not existing_report["blocking_issues"]
    quality_report_path.write_text(json.dumps(existing_report, ensure_ascii=False, indent=2), encoding="utf-8")


def _audio_manifest_item(metadata_path: Path, shot: Shot, audio_path: Path, backend_name: str) -> dict:
    planned_duration = max(0.2, shot.duration_seconds)
    if metadata_path.exists():
        item = json.loads(metadata_path.read_text(encoding="utf-8"))
        item["shot_id"] = shot.id
        item["dialogue"] = shot.dialogue
        item["planned_duration_seconds"] = round(planned_duration, 3)
        item["duration_seconds"] = round(_duration_from_audio_metadata(item, planned_duration), 3)
        item["audio_path"] = str(audio_path)
        return item
    return {
        "backend": backend_name,
        "shot_id": shot.id,
        "speaker": "",
        "voice": "",
        "text": shot.dialogue or shot.action or shot.title,
        "dialogue": shot.dialogue,
        "planned_duration_seconds": round(planned_duration, 3),
        "duration_seconds": round(planned_duration, 3),
        "audio_path": str(audio_path),
    }


def _clip_duration_with_audio(shot: Shot, audio_manifest_item: dict) -> float:
    planned_duration = max(0.2, shot.duration_seconds)
    return max(planned_duration, _duration_from_audio_metadata(audio_manifest_item, planned_duration))


def _duration_from_audio_metadata(item: dict, planned_duration: float) -> float:
    candidates = [planned_duration]
    for key in ["recommended_duration_seconds", "duration_seconds"]:
        try:
            candidates.append(float(item.get(key, 0) or 0))
        except (TypeError, ValueError):
            pass
    return max(candidates)


def _subtitle_text(shot: Shot) -> str:
    dialogue = shot.dialogue.strip()
    speaker = getattr(shot, "speaker", "").strip()
    if not speaker or not dialogue:
        return dialogue
    if dialogue.startswith((f"{speaker}：", f"{speaker}:", "旁白：", "旁白:", "画外音：", "画外音:")):
        return dialogue
    return f"{speaker}：{dialogue}"
