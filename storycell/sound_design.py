from __future__ import annotations

from pathlib import Path
import json
import math
import subprocess

import numpy as np
import soundfile as sf

from .models import read_story_plan


def enhance_story_audio(
    *,
    run_dir: Path,
    output_path: Path | None = None,
    bed_volume: float = 0.72,
    voice_volume: float = 1.0,
    sample_rate: int = 24000,
) -> dict:
    """Add a conservative short-drama sound bed to an existing rendered story.

    The original video/audio remains untouched. This writes a procedural ambience
    WAV plus a new MP4 with the original voice track mixed over rain, light music,
    and a few story-cue effects. The bed is deliberately quiet so TTS remains
    intelligible.
    """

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

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    final_video_path = _resolve_run_path(run_dir, manifest.get("final_video_path"), run_dir / "final" / "final_video.mp4")
    if not final_video_path.exists():
        raise FileNotFoundError(f"Missing final video: {final_video_path}")
    output_path = _resolve_output_path(run_dir, output_path)

    duration = _ffprobe_duration(final_video_path)
    plan = read_story_plan(plan_path)
    audio_manifest = json.loads(audio_manifest_path.read_text(encoding="utf-8"))
    audio_items = audio_manifest.get("items", [])
    shot_segments = _shot_segments(plan, audio_items, duration)

    sound_dir = run_dir / "sound_design"
    sound_dir.mkdir(parents=True, exist_ok=True)
    bed_path = sound_dir / "atmosphere_music_bed.wav"
    bed_summary = _write_sound_bed(
        bed_path=bed_path,
        duration_seconds=duration,
        sample_rate=sample_rate,
        shot_segments=shot_segments,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _mux_rich_audio(
        input_video=final_video_path,
        bed_path=bed_path,
        output_path=output_path,
        bed_volume=bed_volume,
        voice_volume=voice_volume,
    )
    result = {
        "run_dir": str(run_dir),
        "input_video_path": str(final_video_path),
        "output_video_path": str(output_path),
        "bed_path": str(bed_path),
        "duration_seconds": round(duration, 3),
        "sample_rate": sample_rate,
        "bed_volume": bed_volume,
        "voice_volume": voice_volume,
        "shot_count": len(shot_segments),
        "sound_bed": bed_summary,
    }
    manifest_out = sound_dir / "sound_design_manifest.json"
    manifest_out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["manifest_path"] = str(manifest_out)
    return result


def _shot_segments(plan, audio_items: list[dict], duration_seconds: float) -> list[dict]:
    shots = list(plan.shots)
    item_by_id = {str(item.get("shot_id")): item for item in audio_items}
    segments: list[dict] = []
    cursor = 0.0
    for shot in shots:
        item = item_by_id.get(shot.id, {})
        shot_duration = float(item.get("duration_seconds") or shot.duration_seconds or 0.0)
        if shot_duration <= 0:
            continue
        start = cursor
        end = min(duration_seconds, start + shot_duration)
        if end <= start:
            break
        text = " ".join([shot.location, shot.action, shot.dialogue, shot.mood, getattr(shot, "time_of_day", "")])
        segments.append(
            {
                "shot_id": shot.id,
                "start": start,
                "end": end,
                "duration": end - start,
                "location": shot.location,
                "text": text,
                "speaker": getattr(shot, "speaker", ""),
            }
        )
        cursor += shot_duration
        if cursor >= duration_seconds:
            break
    if segments and segments[-1]["end"] < duration_seconds:
        segments[-1]["end"] = duration_seconds
        segments[-1]["duration"] = segments[-1]["end"] - segments[-1]["start"]
    return segments


def _write_sound_bed(
    *,
    bed_path: Path,
    duration_seconds: float,
    sample_rate: int,
    shot_segments: list[dict],
) -> dict:
    total_samples = max(1, int(round(duration_seconds * sample_rate)))
    rng = np.random.default_rng(20260612)
    bed = np.zeros(total_samples, dtype=np.float32)

    rain_env = np.zeros(total_samples, dtype=np.float32)
    music_env = np.ones(total_samples, dtype=np.float32) * 0.40
    cue_events: list[dict] = []

    for segment in shot_segments:
        start = max(0, int(round(segment["start"] * sample_rate)))
        end = min(total_samples, int(round(segment["end"] * sample_rate)))
        if end <= start:
            continue
        text = segment["text"]
        rain_level = _rain_level(text)
        music_level = _music_level(text)
        rain_env[start:end] = np.maximum(rain_env[start:end], rain_level)
        music_env[start:end] = np.maximum(music_env[start:end], music_level)
        for cue_name in _cue_names(text):
            cue_time = segment["start"] + min(0.72, max(0.18, segment["duration"] * 0.28))
            _add_cue(bed, sample_rate, cue_time, cue_name)
            cue_events.append({"shot_id": segment["shot_id"], "time": round(cue_time, 3), "cue": cue_name})

    rain_env = _smooth_envelope(rain_env, sample_rate, 0.35)
    music_env = _smooth_envelope(music_env, sample_rate, 1.20)
    bed += _rain_noise(total_samples, sample_rate, rng) * rain_env
    bed += _music_pad(total_samples, sample_rate) * music_env

    # Gentle intro and outro fades prevent clicks under hard-cut video joins.
    fade_len = min(total_samples // 3, int(sample_rate * 2.2))
    if fade_len > 0:
        fade = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        bed[:fade_len] *= fade
        bed[-fade_len:] *= fade[::-1]

    if not np.isfinite(bed).all():
        bed = np.nan_to_num(bed, nan=0.0, posinf=0.32, neginf=-0.32).astype(np.float32)

    peak = float(np.max(np.abs(bed))) if len(bed) else 0.0
    if peak > 0.32:
        bed = bed * (0.32 / peak)
        peak = 0.32
    bed = np.clip(bed, -0.32, 0.32).astype(np.float32)
    sf.write(bed_path, bed.astype(np.float32), sample_rate)
    return {
        "peak": round(peak, 4),
        "rain_average": round(float(np.mean(rain_env)), 4),
        "music_average": round(float(np.mean(music_env)), 4),
        "cue_events": cue_events,
    }


def _rain_level(text: str) -> float:
    if any(key in text for key in ["雨中", "巷", "街边小店", "雨幕", "淅淅沥沥", "下着雨", "窗外"]):
        return 0.24
    if any(key in text for key in ["雨天", "教室", "学校", "校外", "公交"]):
        return 0.14
    if any(key in text for key in ["厨房", "餐桌", "旧屋", "家中"]):
        return 0.055
    return 0.08


def _music_level(text: str) -> float:
    if any(key in text for key in ["江知寒", "年级第一", "微长的黑发", "挺帅", "我错了", "cliffhanger", "payoff"]):
        return 0.72
    if any(key in text for key in ["迷路", "巷", "尖锐", "老东西", "赌"]):
        return 0.64
    if any(key in text for key in ["奶茶", "甜品", "网吧", "steam", "葫芦娃"]):
        return 0.46
    return 0.40


def _cue_names(text: str) -> list[str]:
    cues: list[str] = []
    if any(key in text for key in ["手机", "老爸催", "消息", "震动"]):
        cues.append("phone_buzz")
    if any(key in text for key in ["江知寒", "年级第一", "白衬衫", "微长的黑发", "身形纤瘦"]):
        cues.append("soft_reveal")
    if any(key in text for key in ["下课铃", "放学"]):
        cues.append("school_bell")
    if any(key in text for key in ["进了橱窗", "走了进来", "小店"]):
        cues.append("door_chime")
    return cues[:2]


def _rain_noise(total_samples: int, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.normal(0.0, 1.0, total_samples).astype(np.float32)
    fine_kernel = np.ones(max(1, int(sample_rate * 0.002)), dtype=np.float32)
    fine_kernel /= fine_kernel.sum()
    soft = np.convolve(white, fine_kernel, mode="same").astype(np.float32)

    rumble_kernel = np.ones(max(1, int(sample_rate * 0.055)), dtype=np.float32)
    rumble_kernel /= rumble_kernel.sum()
    rumble = np.convolve(white, rumble_kernel, mode="same").astype(np.float32)

    drops = np.zeros(total_samples, dtype=np.float32)
    drop_count = max(40, int(total_samples / sample_rate * 5.5))
    indexes = rng.integers(0, total_samples, size=drop_count)
    for index in indexes:
        length = min(total_samples - index, int(sample_rate * rng.uniform(0.012, 0.045)))
        if length <= 2:
            continue
        envelope = np.exp(-np.linspace(0.0, 6.0, length, dtype=np.float32))
        drops[index:index + length] += envelope * rng.uniform(0.012, 0.032)

    rain = soft * 0.030 + rumble * 0.045 + drops
    return rain.astype(np.float32)


def _music_pad(total_samples: int, sample_rate: int) -> np.ndarray:
    t = np.arange(total_samples, dtype=np.float32) / sample_rate
    chord_seconds = 10.5
    chords = [
        (146.83, 220.00, 293.66),
        (130.81, 196.00, 261.63),
        (164.81, 246.94, 329.63),
        (110.00, 174.61, 261.63),
    ]
    music = np.zeros(total_samples, dtype=np.float32)
    for index, freqs in enumerate(chords):
        start = int(index * chord_seconds * sample_rate)
        while start < total_samples:
            end = min(total_samples, start + int(chord_seconds * sample_rate))
            local_t = t[start:end]
            local = np.zeros(end - start, dtype=np.float32)
            for voice_index, freq in enumerate(freqs):
                detune = 1.0 + (voice_index - 1) * 0.002
                local += np.sin(2 * math.pi * freq * detune * local_t + voice_index * 0.9) * (0.010 / (voice_index + 1))
                local += np.sin(2 * math.pi * freq * 2.0 * local_t + voice_index * 0.3) * (0.0025 / (voice_index + 1))
            music[start:end] += local
            start += int(chord_seconds * sample_rate * len(chords))

    pulse = np.sin(2 * math.pi * 1.25 * t)
    pulse = np.maximum(0.0, pulse) ** 2
    music += pulse.astype(np.float32) * np.sin(2 * math.pi * 73.42 * t).astype(np.float32) * 0.004
    return music.astype(np.float32)


def _add_cue(bed: np.ndarray, sample_rate: int, time_seconds: float, cue_name: str) -> None:
    start = max(0, min(len(bed) - 1, int(round(time_seconds * sample_rate))))
    if cue_name == "phone_buzz":
        _add_buzz(bed, sample_rate, start)
    elif cue_name == "soft_reveal":
        _add_chime(bed, sample_rate, start, freqs=(659.25, 880.00, 1174.66), gain=0.030, seconds=1.15)
    elif cue_name == "school_bell":
        _add_chime(bed, sample_rate, start, freqs=(880.00, 1318.51), gain=0.026, seconds=0.82)
    elif cue_name == "door_chime":
        _add_chime(bed, sample_rate, start, freqs=(1046.50, 1567.98), gain=0.020, seconds=0.52)


def _add_buzz(bed: np.ndarray, sample_rate: int, start: int) -> None:
    for offset in [0.0, 0.22]:
        local_start = start + int(offset * sample_rate)
        length = min(len(bed) - local_start, int(0.16 * sample_rate))
        if length <= 0:
            continue
        t = np.arange(length, dtype=np.float32) / sample_rate
        envelope = np.sin(np.linspace(0.0, math.pi, length, dtype=np.float32))
        envelope = np.maximum(0.0, envelope) ** 0.5
        buzz = np.sin(2 * math.pi * 78.0 * t) * envelope * 0.035
        bed[local_start:local_start + length] += buzz.astype(np.float32)


def _add_chime(
    bed: np.ndarray,
    sample_rate: int,
    start: int,
    *,
    freqs: tuple[float, ...],
    gain: float,
    seconds: float,
) -> None:
    length = min(len(bed) - start, int(seconds * sample_rate))
    if length <= 0:
        return
    t = np.arange(length, dtype=np.float32) / sample_rate
    envelope = np.exp(-t * 3.1).astype(np.float32)
    tone = np.zeros(length, dtype=np.float32)
    for index, freq in enumerate(freqs):
        tone += np.sin(2 * math.pi * freq * t + index * 0.4).astype(np.float32) * (gain / (index + 1))
    bed[start:start + length] += tone * envelope


def _smooth_envelope(envelope: np.ndarray, sample_rate: int, seconds: float) -> np.ndarray:
    kernel_size = max(1, int(sample_rate * seconds))
    if kernel_size <= 1:
        return envelope
    kernel = np.ones(kernel_size, dtype=np.float32) / kernel_size
    smoothed = np.convolve(envelope, kernel, mode="same").astype(np.float32)
    return np.maximum(envelope * 0.45, smoothed)


def _mux_rich_audio(
    *,
    input_video: Path,
    bed_path: Path,
    output_path: Path,
    bed_volume: float,
    voice_volume: float,
) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_video),
        "-i",
        str(bed_path),
        "-filter_complex",
        (
            f"[0:a]volume={voice_volume:.3f}[voice];"
            f"[1:a]volume={bed_volume:.3f}[bed];"
            "[voice][bed]amix=inputs=2:duration=first:dropout_transition=0,"
            "alimiter=limit=0.94[aout]"
        ),
        "-map",
        "0:v:0",
        "-map",
        "[aout]",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def _ffprobe_duration(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


def _resolve_run_path(run_dir: Path, value: str | None, fallback: Path) -> Path:
    if not value:
        return fallback
    path = Path(value)
    if path.is_absolute():
        return path
    if path.exists():
        return path
    return run_dir / path


def _resolve_output_path(run_dir: Path, value: Path | None) -> Path:
    if value is None:
        return run_dir / "final" / "final_video_rich_audio.mp4"
    path = Path(value)
    if path.is_absolute():
        return path
    try:
        path.relative_to(run_dir)
        return path
    except ValueError:
        pass
    if path.parent != Path(".") and path.parent.exists():
        return path
    return run_dir / path
