from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import json


@dataclass(frozen=True)
class Character:
    name: str
    age: str
    appearance: str
    wardrobe: str
    behavior: str
    voice: str


@dataclass(frozen=True)
class StyleBible:
    visual_style: str
    color_palette: str
    lighting: str
    camera: str
    consistency_rules: list[str]


@dataclass(frozen=True)
class Shot:
    id: str
    title: str
    duration_seconds: float
    location: str
    characters: list[str]
    action: str
    dialogue: str
    camera: str
    mood: str
    continuity: str
    prompt: str
    negative_prompt: str
    speaker: str = ""
    time_of_day: str = ""


@dataclass(frozen=True)
class StoryPlan:
    title: str
    logline: str
    script: str
    style_bible: StyleBible
    characters: list[Character]
    shots: list[Shot]


@dataclass(frozen=True)
class NovelScene:
    id: str
    title: str
    source_excerpt: str
    setting: str
    time_of_day: str
    characters: list[str]
    dramatic_purpose: str
    scene_summary: str
    episode_script: str
    shot_ids: list[str]


@dataclass(frozen=True)
class AdaptedNovel:
    title: str
    target_format: str
    source_text: str
    synopsis: str
    adaptation_notes: list[str]
    style_bible: StyleBible
    characters: list[Character]
    scenes: list[NovelScene]
    shots: list[Shot]

    def to_story_plan(self) -> StoryPlan:
        return StoryPlan(
            title=self.title,
            logline=self.synopsis,
            script="\n\n".join(scene.episode_script for scene in self.scenes),
            style_bible=self.style_bible,
            characters=self.characters,
            shots=self.shots,
        )


@dataclass(frozen=True)
class ShotArtifact:
    shot_id: str
    video_path: str
    audio_path: str
    audio_metadata_path: str
    subtitle_path: str
    muxed_path: str
    duration_seconds: float
    prompt: str


@dataclass(frozen=True)
class RunManifest:
    title: str
    backend: str
    audio_backend: str
    output_dir: str
    plan_path: str
    script_path: str
    audio_manifest_path: str
    subtitle_path: str
    final_video_path: str
    final_subtitled_video_path: str
    review_manifest_path: str
    review_contact_sheet_path: str
    review_continuity_manifest_path: str
    review_regeneration_plan_path: str
    review_source_fidelity_report_path: str
    review_visual_fidelity_report_path: str
    shot_artifacts: list[ShotArtifact]
    review_semantic_fidelity_report_path: str = ""


def to_dict(value: Any) -> dict[str, Any]:
    return asdict(value)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(to_dict(value), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def read_story_plan(path: Path) -> StoryPlan:
    data = json.loads(path.read_text(encoding="utf-8"))
    return story_plan_from_dict(data)


def story_plan_from_dict(data: dict[str, Any]) -> StoryPlan:
    return StoryPlan(
        title=data["title"],
        logline=data["logline"],
        script=data["script"],
        style_bible=StyleBible(**data["style_bible"]),
        characters=[Character(**item) for item in data["characters"]],
        shots=[Shot(**item) for item in data["shots"]],
    )


def adapted_novel_from_dict(data: dict[str, Any]) -> AdaptedNovel:
    return AdaptedNovel(
        title=data["title"],
        target_format=data["target_format"],
        source_text=data["source_text"],
        synopsis=data["synopsis"],
        adaptation_notes=list(data.get("adaptation_notes", [])),
        style_bible=StyleBible(**data["style_bible"]),
        characters=[Character(**item) for item in data["characters"]],
        scenes=[NovelScene(**item) for item in data["scenes"]],
        shots=[Shot(**item) for item in data["shots"]],
    )


def run_manifest_from_dict(data: dict[str, Any]) -> RunManifest:
    return RunManifest(
        title=data["title"],
        backend=data["backend"],
        audio_backend=data["audio_backend"],
        output_dir=data["output_dir"],
        plan_path=data["plan_path"],
        script_path=data["script_path"],
        audio_manifest_path=data["audio_manifest_path"],
        subtitle_path=data["subtitle_path"],
        final_video_path=data["final_video_path"],
        final_subtitled_video_path=data.get("final_subtitled_video_path", data["final_video_path"]),
        review_manifest_path=data.get("review_manifest_path", ""),
        review_contact_sheet_path=data.get("review_contact_sheet_path", ""),
        review_continuity_manifest_path=data.get("review_continuity_manifest_path", ""),
        review_regeneration_plan_path=data.get("review_regeneration_plan_path", ""),
        review_source_fidelity_report_path=data.get("review_source_fidelity_report_path", ""),
        review_visual_fidelity_report_path=data.get("review_visual_fidelity_report_path", ""),
        shot_artifacts=[ShotArtifact(**item) for item in data.get("shot_artifacts", [])],
        review_semantic_fidelity_report_path=data.get("review_semantic_fidelity_report_path", ""),
    )
