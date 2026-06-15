from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import subprocess

from .models import read_story_plan


@dataclass(frozen=True)
class TimelineShot:
    index: int
    shot_id: str
    start: float
    end: float
    duration: float
    title: str
    location: str
    action: str
    dialogue: str
    mood: str

    @property
    def text(self) -> str:
        return " ".join([self.title, self.location, self.action, self.dialogue, self.mood])


def make_short_form_cut(
    *,
    run_dir: Path,
    output_path: Path | None = None,
    source_video_path: Path | None = None,
    max_duration_seconds: float = 145.0,
    profile: str = "reveal-hook",
) -> dict:
    if profile != "reveal-hook":
        raise ValueError(f"Unsupported short-form profile: {profile}")
    run_dir = Path(run_dir)
    manifest_path = run_dir / "manifest.json"
    plan_path = run_dir / "plan.json"
    audio_manifest_path = run_dir / "audio_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing run manifest: {manifest_path}")
    if not plan_path.exists():
        raise FileNotFoundError(f"Missing story plan: {plan_path}")
    if not audio_manifest_path.exists():
        raise FileNotFoundError(f"Missing audio manifest: {audio_manifest_path}")

    source_video_path = _resolve_source_video(run_dir, source_video_path)
    if output_path is None:
        output_path = run_dir / "review" / "short_reveal_hook_rich_audio.mp4"
    output_path = _resolve_output_path(run_dir, output_path)

    timeline = _load_timeline(plan_path, audio_manifest_path)
    selected = _select_reveal_hook_shots(timeline, max_duration_seconds)
    if not selected:
        raise RuntimeError("Could not select any shots for the short-form cut")

    spans = _selected_spans(selected)
    temp_dir = run_dir / "review" / "short_form_segments"
    temp_dir.mkdir(parents=True, exist_ok=True)
    segment_paths = []
    for index, span in enumerate(spans, start=1):
        segment_path = temp_dir / f"{index:02d}_{span['label']}.mp4"
        _extract_segment(
            input_video=source_video_path,
            output_path=segment_path,
            start=span["start"],
            duration=span["duration"],
        )
        segment_paths.append(segment_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _concat_segments(segment_paths, output_path)

    result = {
        "run_dir": str(run_dir),
        "profile": profile,
        "source_video_path": str(source_video_path),
        "output_video_path": str(output_path),
        "max_duration_seconds": max_duration_seconds,
        "duration_seconds": round(sum(span["duration"] for span in spans), 3),
        "shot_count": len(selected),
        "span_count": len(spans),
        "selected_shots": [
            {
                "index": shot.index,
                "shot_id": shot.shot_id,
                "start": round(shot.start, 3),
                "end": round(shot.end, 3),
                "duration": round(shot.duration, 3),
                "dialogue": shot.dialogue,
                "tags": _shot_tags(shot),
            }
            for shot in selected
        ],
        "spans": [
            {
                "label": span["label"],
                "start": round(span["start"], 3),
                "end": round(span["end"], 3),
                "duration": round(span["duration"], 3),
                "shot_ids": span["shot_ids"],
            }
            for span in spans
        ],
    }
    manifest_out = output_path.with_suffix(".json")
    manifest_out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["manifest_path"] = str(manifest_out)
    return result


def _load_timeline(plan_path: Path, audio_manifest_path: Path) -> list[TimelineShot]:
    plan = read_story_plan(plan_path)
    shot_by_id = {shot.id: shot for shot in plan.shots}
    audio_manifest = json.loads(audio_manifest_path.read_text(encoding="utf-8"))
    items = audio_manifest.get("items", [])
    timeline: list[TimelineShot] = []
    cursor = 0.0
    for index, item in enumerate(items, start=1):
        shot_id = str(item.get("shot_id") or "")
        shot = shot_by_id.get(shot_id)
        duration = float(item.get("duration_seconds") or 0.0)
        if shot is None or duration <= 0:
            continue
        start = cursor
        end = start + duration
        timeline.append(
            TimelineShot(
                index=index,
                shot_id=shot.id,
                start=start,
                end=end,
                duration=duration,
                title=shot.title,
                location=shot.location,
                action=shot.action,
                dialogue=shot.dialogue,
                mood=shot.mood,
            )
        )
        cursor = end
    return timeline


def _select_reveal_hook_shots(timeline: list[TimelineShot], max_duration_seconds: float) -> list[TimelineShot]:
    group_specs = [
        ("hook", 26.0, ["年级第一", "恋爱", "表白", "背影"]),
        ("turn", 22.0, ["迷路", "小巷", "问问路", "店铺里似乎有人", "救命稻草"]),
        ("shop", 34.0, ["小店", "女人", "冰柜", "买什么", "六块五", "扫码", "问路", "你爸回来了没", "眼神示意"]),
        ("reveal", 52.0, ["江知寒", "白衬衫", "身形高瘦", "微长的黑发", "校裤", "老东西", "认识", "全市第一", "挺帅"]),
        ("button", 24.0, ["回去后", "回到了家", "蒋音美", "洛国平", "厨房", "我错了", "低了头"]),
    ]
    selected: list[TimelineShot] = []
    selected_ids: set[str] = set()
    remaining_budget = max(12.0, float(max_duration_seconds))
    for group_name, group_cap, keywords in group_specs:
        group_budget = min(group_cap, remaining_budget)
        group_shots = _select_group_shots(timeline, keywords, group_budget, group_name)
        for shot in group_shots:
            if shot.shot_id in selected_ids:
                continue
            selected.append(shot)
            selected_ids.add(shot.shot_id)
            remaining_budget -= shot.duration
            if remaining_budget <= 0:
                break
        if remaining_budget <= 0:
            break

    selected.sort(key=lambda shot: shot.start)
    while sum(shot.duration for shot in selected) > max_duration_seconds and len(selected) > 1:
        removable = min(
            (shot for shot in selected if "hook" not in _shot_tags(shot) and "reveal" not in _shot_tags(shot)),
            key=lambda shot: (_importance_score(shot), -shot.duration),
            default=min(selected, key=lambda shot: (_importance_score(shot), -shot.duration)),
        )
        selected.remove(removable)
    return selected


def _select_group_shots(
    timeline: list[TimelineShot],
    keywords: list[str],
    group_budget: float,
    group_name: str,
) -> list[TimelineShot]:
    matches = [
        shot
        for shot in timeline
        if any(keyword in shot.text for keyword in keywords)
    ]
    if not matches:
        return []

    if group_name == "hook":
        preferred = [
            shot
            for shot in matches
            if any(keyword in shot.dialogue for keyword in ["年级第一", "表白", "恋爱"]) or "背影" in shot.text
        ]
    elif group_name == "button":
        preferred = [
            shot
            for shot in matches
            if any(
                keyword in " ".join([shot.action, shot.dialogue])
                for keyword in ["回去后", "回到了家", "蒋音美", "洛国平", "厨房", "我错了", "低了头"]
            )
        ]
    else:
        preferred = sorted(matches, key=lambda shot: (-_importance_score(shot), shot.start))

    ordered = preferred or matches
    if group_name in {"hook", "button"}:
        ordered = sorted(ordered, key=lambda shot: shot.start)
    else:
        ordered = sorted(ordered, key=lambda shot: shot.start)

    selected: list[TimelineShot] = []
    total = 0.0
    for shot in ordered:
        if total + shot.duration > group_budget and selected:
            continue
        if total + shot.duration > group_budget * 1.18:
            continue
        selected.append(shot)
        total += shot.duration
        if total >= group_budget:
            break
    return selected


def _selected_spans(selected: list[TimelineShot]) -> list[dict]:
    spans: list[dict] = []
    for shot in sorted(selected, key=lambda item: item.start):
        if spans and shot.start <= spans[-1]["end"] + 0.075:
            spans[-1]["end"] = max(spans[-1]["end"], shot.end)
            spans[-1]["duration"] = spans[-1]["end"] - spans[-1]["start"]
            spans[-1]["shot_ids"].append(shot.shot_id)
            continue
        spans.append(
            {
                "label": f"{shot.index:03d}_{_safe_label(shot.shot_id)}",
                "start": shot.start,
                "end": shot.end,
                "duration": shot.duration,
                "shot_ids": [shot.shot_id],
            }
        )
    return spans


def _importance_score(shot: TimelineShot) -> float:
    text = shot.text
    score = 0.0
    high_value = ["江知寒", "年级第一", "表白", "白衬衫", "身形高瘦", "全市第一", "挺帅", "我错了", "回到了家"]
    medium_value = ["迷路", "小店", "女人", "问路", "你爸回来了没", "老东西", "校裤", "认识", "洛国平", "蒋音美"]
    score += sum(5.0 for keyword in high_value if keyword in text)
    score += sum(2.5 for keyword in medium_value if keyword in text)
    if shot.dialogue and not shot.dialogue.startswith("旁白"):
        score += 3.0
    if shot.duration > 8.0 and "江知寒" not in text:
        score -= 1.8
    return score


def _shot_tags(shot: TimelineShot) -> list[str]:
    tags: list[str] = []
    text = shot.text
    tag_keywords = {
        "hook": ["年级第一", "恋爱", "表白"],
        "turn": ["迷路", "小巷", "问问路"],
        "shop": ["小店", "女人", "冰柜", "扫码", "问路", "你爸回来了没"],
        "reveal": ["江知寒", "白衬衫", "身形高瘦", "微长的黑发", "全市第一", "挺帅"],
        "button": ["回去后", "回到了家", "蒋音美", "洛国平", "厨房", "我错了", "低了头"],
    }
    for tag, keywords in tag_keywords.items():
        if any(keyword in text for keyword in keywords):
            tags.append(tag)
    return tags


def _extract_segment(*, input_video: Path, output_path: Path, start: float, duration: float) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(input_video),
        "-t",
        f"{duration:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)
    _assert_nonempty(output_path)


def _concat_segments(segment_paths: list[Path], output_path: Path) -> None:
    concat_file = output_path.parent / "short_form_concat_list.txt"
    concat_file.write_text(
        "".join(f"file '{_escape_concat_path(path.resolve())}'\n" for path in segment_paths),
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
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)
    _assert_nonempty(output_path)


def _resolve_source_video(run_dir: Path, source_video_path: Path | None) -> Path:
    if source_video_path is not None:
        path = Path(source_video_path)
        if not path.is_absolute():
            path = run_dir / path
        if not path.exists():
            raise FileNotFoundError(f"Missing source video: {path}")
        return path
    rich_audio_path = run_dir / "final" / "final_video_rich_audio.mp4"
    if rich_audio_path.exists():
        return rich_audio_path
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    final_video = Path(manifest.get("final_video_path") or run_dir / "final" / "final_video.mp4")
    if not final_video.is_absolute() and not final_video.exists():
        final_video = run_dir / final_video
    if not final_video.exists():
        raise FileNotFoundError(f"Missing final video: {final_video}")
    return final_video


def _resolve_output_path(run_dir: Path, output_path: Path) -> Path:
    path = Path(output_path)
    if path.is_absolute():
        return path
    try:
        path.relative_to(run_dir)
        return path
    except ValueError:
        return run_dir / path


def _safe_label(value: str) -> str:
    safe = "".join(char if char.isalnum() or char in {"_", "-"} else "_" for char in value)
    return safe[:80] or "segment"


def _escape_concat_path(path: Path) -> str:
    return str(path).replace("'", "'\\''")


def _assert_nonempty(path: Path) -> None:
    if not path.exists() or path.stat().st_size <= 0:
        raise RuntimeError(f"Expected non-empty video file: {path}")
