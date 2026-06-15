from __future__ import annotations

from typing import Any

from .models import Shot, StoryPlan


def source_beat(continuity: str) -> str:
    marker = "source beat:"
    if marker not in continuity:
        return continuity
    value = continuity.split(marker, 1)[1]
    return value.split("; keep", 1)[0].strip()


def shot_sequence_context(plan: StoryPlan, shot: Shot) -> dict[str, Any]:
    """Return adjacent shot context for continuity prompts and review manifests."""
    shots = list(plan.shots)
    index = next((item_index for item_index, item in enumerate(shots) if item.id == shot.id), -1)
    previous_shot = shots[index - 1] if index > 0 else None
    next_shot = shots[index + 1] if 0 <= index < len(shots) - 1 else None
    return {
        "previous_shot": _shot_summary(previous_shot),
        "next_shot": _shot_summary(next_shot),
    }


def shot_sequence_prompt(plan: StoryPlan, shot: Shot) -> str:
    context = shot_sequence_context(plan, shot)
    previous_line = _prompt_line("Previous shot", context["previous_shot"])
    next_line = _prompt_line("Next shot", context["next_shot"])
    if not previous_line and not next_line:
        return "Sequence context: this is the only shot in the current plan."
    return "Sequence context: " + " ".join(line for line in [previous_line, next_line] if line)


def _shot_summary(shot: Shot | None) -> dict[str, Any] | None:
    if shot is None:
        return None
    return {
        "shot_id": shot.id,
        "title": shot.title,
        "location": shot.location,
        "time_of_day": getattr(shot, "time_of_day", ""),
        "characters": shot.characters,
        "speaker": getattr(shot, "speaker", ""),
        "action": shot.action,
        "dialogue": shot.dialogue,
        "camera": shot.camera,
        "mood": shot.mood,
        "source_beat": source_beat(shot.continuity),
    }


def _prompt_line(label: str, summary: dict[str, Any] | None) -> str:
    if not summary:
        return ""
    dialogue = _compact(summary.get("dialogue", ""))
    speaker = summary.get("speaker") or "none"
    characters = ", ".join(summary.get("characters", [])) or "none"
    parts = [
        f"{summary['shot_id']} {summary['title']}",
        f"location {summary.get('location') or 'unspecified'}",
        f"characters {characters}",
        f"speaker {speaker}",
        f"action {_compact(summary.get('action', ''))}",
    ]
    if dialogue:
        parts.append(f"dialogue {dialogue}")
    return f"{label}: " + "; ".join(parts) + "."


def _compact(value: str, limit: int = 180) -> str:
    cleaned = " ".join(str(value).split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."
