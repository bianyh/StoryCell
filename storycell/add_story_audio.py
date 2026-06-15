from __future__ import annotations

import argparse
import asyncio
import json
import math
import subprocess
from pathlib import Path

import edge_tts
import numpy as np
import soundfile as sf


DEFAULT_STYLES = ("japanese", "guofeng", "cyberpunk", "realistic")
DEFAULT_VOICE = "zh-CN-XiaoxiaoNeural"
SAMPLE_RATE = 24000


def main() -> None:
    parser = argparse.ArgumentParser(description="Add narration and sound design to rendered story videos.")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--voice", default=DEFAULT_VOICE)
    parser.add_argument("--rate", default="+8%")
    parser.add_argument("--styles", nargs="+", default=list(DEFAULT_STYLES))
    parser.add_argument("--slug", default=None)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--num-frames", type=int, default=49)
    parser.add_argument("--bed-volume", type=float, default=0.62)
    parser.add_argument("--voice-volume", type=float, default=1.0)
    args = parser.parse_args()

    result = asyncio.run(
        add_story_audio(
            plan_path=args.plan,
            run_dir=args.run_dir,
            voice=args.voice,
            rate=args.rate,
            styles=args.styles,
            slug=args.slug,
            fps=args.fps,
            num_frames=args.num_frames,
            bed_volume=args.bed_volume,
            voice_volume=args.voice_volume,
        )
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


async def add_story_audio(
    *,
    plan_path: Path,
    run_dir: Path,
    voice: str,
    rate: str,
    styles: list[str],
    slug: str | None,
    fps: float,
    num_frames: int,
    bed_volume: float,
    voice_volume: float,
) -> dict:
    run_dir = run_dir.resolve()
    plan_path = plan_path.resolve()
    shots = _read_shots(plan_path)
    plan_slug = _read_slug(plan_path, fallback=slug or "school_rainy_afternoon")
    if not shots:
        raise ValueError(f"No shots found in {plan_path}")

    final_dir = run_dir / "final"
    first_video = final_dir / f"{plan_slug}_{styles[0]}.mp4"
    duration = _ffprobe_duration(first_video)
    shot_duration = duration / len(shots)
    expected_shot_duration = num_frames / fps
    if abs(shot_duration - expected_shot_duration) > 0.08:
        print(
            f"warning: video-derived shot duration {shot_duration:.3f}s differs "
            f"from frame setting {expected_shot_duration:.3f}s; using video duration"
        )

    audio_dir = run_dir / "audio"
    segment_dir = audio_dir / "tts_segments"
    audio_dir.mkdir(parents=True, exist_ok=True)
    segment_dir.mkdir(parents=True, exist_ok=True)

    segments = _make_segments(shots, shot_duration)
    narration_path = audio_dir / "narration.wav"
    bed_path = audio_dir / "sound_bed.wav"
    mix_path = audio_dir / "final_mix.wav"
    manifest_path = audio_dir / "audio_manifest.json"

    await _write_narration(
        segments=segments,
        segment_dir=segment_dir,
        output_path=narration_path,
        total_duration=duration,
        voice=voice,
        rate=rate,
    )
    bed_summary = _write_sound_bed(
        output_path=bed_path,
        total_duration=duration,
        segments=segments,
    )
    _mix_tracks(
        narration_path=narration_path,
        bed_path=bed_path,
        output_path=mix_path,
        voice_volume=voice_volume,
        bed_volume=bed_volume,
    )

    output_dir = run_dir / "final_with_audio"
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for style in styles:
        input_video = final_dir / f"{plan_slug}_{style}.mp4"
        output_video = output_dir / f"{plan_slug}_{style}_audio.mp4"
        _mux_audio(input_video=input_video, audio_path=mix_path, output_video=output_video)
        outputs.append(
            {
                "style": style,
                "input_video": str(input_video),
                "output_video": str(output_video),
                "streams": _ffprobe_streams(output_video),
                "duration": round(_ffprobe_duration(output_video), 3),
            }
        )

    manifest = {
        "plan_path": str(plan_path),
        "slug": plan_slug,
        "run_dir": str(run_dir),
        "voice": voice,
        "rate": rate,
        "sample_rate": SAMPLE_RATE,
        "duration": round(duration, 3),
        "shot_duration": round(shot_duration, 6),
        "narration_path": str(narration_path),
        "sound_bed_path": str(bed_path),
        "final_mix_path": str(mix_path),
        "bed_summary": bed_summary,
        "segments": segments,
        "outputs": outputs,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def _read_shots(plan_path: Path) -> list[dict]:
    data = json.loads(plan_path.read_text(encoding="utf-8"))
    return list(data.get("shots", []))


def _read_slug(plan_path: Path, fallback: str) -> str:
    data = json.loads(plan_path.read_text(encoding="utf-8"))
    return str((data.get("meta") or {}).get("slug") or fallback)


def _make_segments(shots: list[dict], shot_duration: float) -> list[dict]:
    segments = []
    for index, shot in enumerate(shots):
        start = index * shot_duration
        end = start + shot_duration
        segments.append(
            {
                "index": index,
                "shot_id": str(shot["id"]),
                "title": str(shot.get("title", "")),
                "subtitle": str(shot.get("subtitle", "")),
                "start": round(start, 6),
                "end": round(end, 6),
                "duration": round(shot_duration, 6),
            }
        )
    return segments


async def _write_narration(
    *,
    segments: list[dict],
    segment_dir: Path,
    output_path: Path,
    total_duration: float,
    voice: str,
    rate: str,
) -> None:
    timeline = np.zeros(int(math.ceil(total_duration * SAMPLE_RATE)), dtype=np.float32)
    for segment in segments:
        text = segment["subtitle"]
        stem = f"{segment['index'] + 1:02d}_{segment['shot_id']}"
        mp3_path = segment_dir / f"{stem}.mp3"
        raw_wav_path = segment_dir / f"{stem}_raw.wav"
        fit_wav_path = segment_dir / f"{stem}_fit.wav"
        if not mp3_path.exists():
            await edge_tts.Communicate(text, voice, rate=rate).save(str(mp3_path))

        _convert_to_wav(mp3_path, raw_wav_path)
        raw_duration = _ffprobe_duration(raw_wav_path)
        target_duration = max(0.85, float(segment["duration"]) - 0.22)
        if raw_duration > target_duration:
            speed = min(2.8, raw_duration / target_duration)
            _convert_to_wav(mp3_path, fit_wav_path, atempo=speed)
        else:
            fit_wav_path = raw_wav_path

        wav, sr = sf.read(fit_wav_path, dtype="float32")
        if sr != SAMPLE_RATE:
            raise ValueError(f"Unexpected sample rate for {fit_wav_path}: {sr}")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)

        max_len = int(max(1, (float(segment["duration"]) - 0.08) * SAMPLE_RATE))
        wav = wav[:max_len]
        wav = _fade(wav, fade_seconds=0.025)
        offset = int((float(segment["start"]) + 0.08) * SAMPLE_RATE)
        end = min(len(timeline), offset + len(wav))
        if end > offset:
            timeline[offset:end] += wav[: end - offset] * 0.92

        segment["tts_raw_duration"] = round(raw_duration, 3)
        segment["tts_fitted_duration"] = round(len(wav) / SAMPLE_RATE, 3)

    timeline = _limit(timeline, peak=0.88)
    sf.write(output_path, timeline, SAMPLE_RATE)


def _convert_to_wav(input_path: Path, output_path: Path, atempo: float | None = None) -> None:
    filters = ["aresample=24000", "aformat=sample_fmts=fltp:channel_layouts=mono"]
    if atempo is not None and abs(atempo - 1.0) > 0.01:
        filters.insert(0, _atempo_filter(atempo))
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-af",
        ",".join(filters),
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        "1",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def _atempo_filter(speed: float) -> str:
    speed = max(0.5, min(4.0, speed))
    parts = []
    while speed > 2.0:
        parts.append("atempo=2.0")
        speed /= 2.0
    parts.append(f"atempo={speed:.4f}")
    return ",".join(parts)


def _write_sound_bed(
    *,
    output_path: Path,
    total_duration: float,
    segments: list[dict],
) -> dict:
    total_samples = int(math.ceil(total_duration * SAMPLE_RATE))
    rng = np.random.default_rng(20260613)
    bed = np.zeros(total_samples, dtype=np.float32)
    rain_env = np.full(total_samples, 0.13, dtype=np.float32)
    music_env = np.full(total_samples, 0.38, dtype=np.float32)
    cue_events: list[dict] = []

    for segment in segments:
        start = int(float(segment["start"]) * SAMPLE_RATE)
        end = min(total_samples, int(float(segment["end"]) * SAMPLE_RATE))
        text = segment["subtitle"] + " " + segment["title"]
        rain_level = _rain_level(text)
        music_level = _music_level(text)
        rain_env[start:end] = np.maximum(rain_env[start:end], rain_level)
        music_env[start:end] = np.maximum(music_env[start:end], music_level)
        for cue_name, cue_offset in _cue_events(text):
            cue_time = float(segment["start"]) + min(float(segment["duration"]) - 0.2, cue_offset)
            _add_cue(bed, cue_time, cue_name)
            cue_events.append({"shot_id": segment["shot_id"], "time": round(cue_time, 3), "cue": cue_name})

    bed += _rain_noise(total_samples, rng) * _smooth(rain_env, 0.45)
    bed += _room_tone(total_samples, rng) * 0.12
    bed += _music_pad(total_samples) * _smooth(music_env, 1.1)

    fade_len = int(1.0 * SAMPLE_RATE)
    if fade_len > 0:
        fade = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        bed[:fade_len] *= fade
        bed[-fade_len:] *= fade[::-1]

    bed = _limit(bed, peak=0.42)
    sf.write(output_path, bed, SAMPLE_RATE)
    return {
        "peak": round(float(np.max(np.abs(bed))), 4),
        "rain_average": round(float(np.mean(rain_env)), 4),
        "music_average": round(float(np.mean(music_env)), 4),
        "cue_events": cue_events,
    }


def _rain_level(text: str) -> float:
    if any(key in text for key in ["医院", "产房", "病房", "护士", "检查室", "缴费", "抱起孩子"]):
        return 0.045
    if any(key in text for key in ["雨幕", "小巷", "巷", "出校门", "公交", "mall", "shortcut", "lost", "look_back"]):
        return 0.28
    if any(key in text for key in ["傍晚", "校", "电话", "号码"]):
        return 0.16
    if any(key in text for key in ["教室", "classroom", "school", "放学"]):
        return 0.18
    if any(key in text for key in ["杂货铺", "冰柜", "shop", "freezer"]):
        return 0.16
    return 0.13


def _music_level(text: str) -> float:
    if any(key in text for key in ["责任", "傅嘉儿", "新生活", "接受", "抱起孩子"]):
        return 0.72
    if any(key in text for key in ["产房", "签", "生", "孩子", "双胞胎"]):
        return 0.64
    if any(key in text for key in ["少年", "江知寒", "挺帅", "pale_boy", "name_revealed"]):
        return 0.74
    if any(key in text for key in ["迷失", "女人", "尖声", "lost", "shop_woman", "jiang_enters"]):
        return 0.60
    if any(key in text for key in ["奶茶", "网吧", "mall", "internet"]):
        return 0.45
    return 0.38


def _cue_events(text: str) -> list[tuple[str, float]]:
    cues: list[tuple[str, float]] = []
    if any(key in text for key in ["陌生号码", "电话", "拨给", "手机"]):
        cues.append(("phone_buzz", 0.30))
    if any(key in text for key in ["医院", "产房", "护士", "病房", "检查室"]):
        cues.append(("hospital_beep", 0.48))
    if any(key in text for key in ["签下", "签字"]):
        cues.append(("pen_scratch", 0.62))
    if any(key in text for key in ["孩子", "双胞胎", "龙凤胎", "婴儿", "新生儿", "抱起孩子"]):
        cues.append(("baby_coo", 0.70))
    if any(key in text for key in ["体育课改成了自习", "放学"]):
        cues.append(("school_bell", 0.32))
    if any(key in text for key in ["妈妈开会", "爸爸催回家", "手机"]):
        cues.append(("phone_buzz", 0.45))
    if any(key in text for key in ["杂货铺", "进店", "有人进店", "shop"]):
        cues.append(("door_chime", 0.28))
    if any(key in text for key in ["少年", "江知寒", "挺帅", "高瘦背影"]):
        cues.append(("soft_reveal", 0.55))
    if any(key in text for key in ["冰柜", "freezer"]):
        cues.append(("freezer_close", 0.62))
    return cues[:2]


def _rain_noise(total_samples: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.normal(0.0, 1.0, total_samples).astype(np.float32)
    fine = _moving_average(white, int(0.002 * SAMPLE_RATE)) * 0.032
    low = _moving_average(white, int(0.060 * SAMPLE_RATE)) * 0.050
    drops = np.zeros(total_samples, dtype=np.float32)
    for index in rng.integers(0, total_samples, max(80, int(total_samples / SAMPLE_RATE * 6))):
        length = min(total_samples - index, int(SAMPLE_RATE * rng.uniform(0.010, 0.044)))
        if length <= 2:
            continue
        drops[index:index + length] += np.exp(-np.linspace(0.0, 6.0, length, dtype=np.float32)) * rng.uniform(0.014, 0.040)
    return (fine + low + drops).astype(np.float32)


def _room_tone(total_samples: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(total_samples, dtype=np.float32) / SAMPLE_RATE
    hum = np.sin(2 * math.pi * 50.0 * t).astype(np.float32) * 0.012
    air = _moving_average(rng.normal(0.0, 1.0, total_samples).astype(np.float32), int(0.018 * SAMPLE_RATE)) * 0.020
    return hum + air


def _music_pad(total_samples: int) -> np.ndarray:
    t = np.arange(total_samples, dtype=np.float32) / SAMPLE_RATE
    chords = [
        (146.83, 220.00, 293.66),
        (130.81, 196.00, 261.63),
        (164.81, 246.94, 329.63),
        (110.00, 174.61, 261.63),
    ]
    music = np.zeros(total_samples, dtype=np.float32)
    chord_len = int(8.7 * SAMPLE_RATE)
    for idx, freqs in enumerate(chords):
        start = idx * chord_len
        while start < total_samples:
            end = min(total_samples, start + chord_len)
            local_t = t[start:end]
            local = np.zeros(end - start, dtype=np.float32)
            for voice_idx, freq in enumerate(freqs):
                local += np.sin(2 * math.pi * freq * (1.0 + voice_idx * 0.0015) * local_t + voice_idx * 0.7) * (0.011 / (voice_idx + 1))
                local += np.sin(2 * math.pi * freq * 2.0 * local_t + voice_idx * 0.2) * (0.002 / (voice_idx + 1))
            envelope = np.clip(np.sin(np.linspace(0.0, math.pi, end - start, dtype=np.float32)), 0.0, 1.0) ** 0.5
            music[start:end] += local * envelope
            start += chord_len * len(chords)
    pulse = np.maximum(0.0, np.sin(2 * math.pi * 1.18 * t)) ** 2
    music += pulse.astype(np.float32) * np.sin(2 * math.pi * 73.42 * t).astype(np.float32) * 0.004
    return music.astype(np.float32)


def _add_cue(bed: np.ndarray, time_seconds: float, cue_name: str) -> None:
    start = max(0, min(len(bed) - 1, int(time_seconds * SAMPLE_RATE)))
    if cue_name == "phone_buzz":
        for offset in (0.0, 0.22):
            _add_tone(bed, start + int(offset * SAMPLE_RATE), 0.16, (78.0,), 0.038, decay=0.0)
    elif cue_name == "school_bell":
        _add_tone(bed, start, 0.85, (880.0, 1318.5), 0.028, decay=3.0)
    elif cue_name == "door_chime":
        _add_tone(bed, start, 0.52, (1046.5, 1568.0), 0.024, decay=4.0)
    elif cue_name == "soft_reveal":
        _add_tone(bed, start, 1.15, (659.25, 880.0, 1174.66), 0.032, decay=2.4)
    elif cue_name == "freezer_close":
        _add_tone(bed, start, 0.28, (96.0, 144.0), 0.030, decay=5.0)
    elif cue_name == "hospital_beep":
        _add_tone(bed, start, 0.42, (980.0,), 0.018, decay=3.8)
    elif cue_name == "baby_coo":
        _add_tone(bed, start, 0.62, (440.0, 523.25), 0.014, decay=2.2)
    elif cue_name == "pen_scratch":
        _add_tone(bed, start, 0.22, (1800.0, 2300.0), 0.010, decay=8.0)


def _add_tone(bed: np.ndarray, start: int, seconds: float, freqs: tuple[float, ...], gain: float, decay: float) -> None:
    length = min(len(bed) - start, int(seconds * SAMPLE_RATE))
    if length <= 0:
        return
    t = np.arange(length, dtype=np.float32) / SAMPLE_RATE
    envelope = np.clip(np.sin(np.linspace(0.0, math.pi, length, dtype=np.float32)), 0.0, 1.0) ** 0.45
    if decay > 0:
        envelope *= np.exp(-t * decay).astype(np.float32)
    tone = np.zeros(length, dtype=np.float32)
    for idx, freq in enumerate(freqs):
        tone += np.sin(2 * math.pi * freq * t + idx * 0.35).astype(np.float32) * (gain / (idx + 1))
    bed[start:start + length] += tone * envelope


def _mix_tracks(
    *,
    narration_path: Path,
    bed_path: Path,
    output_path: Path,
    voice_volume: float,
    bed_volume: float,
) -> None:
    voice, sr = sf.read(narration_path, dtype="float32")
    bed, bed_sr = sf.read(bed_path, dtype="float32")
    if sr != SAMPLE_RATE or bed_sr != SAMPLE_RATE:
        raise ValueError("Unexpected sample rate while mixing")
    if voice.ndim > 1:
        voice = voice.mean(axis=1)
    if bed.ndim > 1:
        bed = bed.mean(axis=1)
    length = max(len(voice), len(bed))
    voice = np.pad(voice, (0, length - len(voice)))
    bed = np.pad(bed, (0, length - len(bed)))
    # Duck the sound bed under narration so speech remains intelligible.
    voice_env = _smooth(np.minimum(1.0, np.abs(voice) * 9.0).astype(np.float32), 0.12)
    duck = 1.0 - np.clip(voice_env * 0.58, 0.0, 0.58)
    mix = voice * voice_volume + bed * bed_volume * duck
    mix = _limit(mix.astype(np.float32), peak=0.92)
    sf.write(output_path, mix, SAMPLE_RATE)


def _mux_audio(*, input_video: Path, audio_path: Path, output_video: Path) -> None:
    if not input_video.exists():
        raise FileNotFoundError(input_video)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_video),
            "-i",
            str(audio_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(output_video),
        ],
        check=True,
    )


def _moving_average(values: np.ndarray, size: int) -> np.ndarray:
    size = max(1, size)
    kernel = np.ones(size, dtype=np.float32) / size
    return np.convolve(values, kernel, mode="same").astype(np.float32)


def _smooth(envelope: np.ndarray, seconds: float) -> np.ndarray:
    return np.maximum(envelope * 0.35, _moving_average(envelope, int(seconds * SAMPLE_RATE)))


def _fade(wav: np.ndarray, fade_seconds: float) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32).copy()
    length = min(len(wav) // 3, int(fade_seconds * SAMPLE_RATE))
    if length <= 0:
        return wav
    fade = np.linspace(0.0, 1.0, length, dtype=np.float32)
    wav[:length] *= fade
    wav[-length:] *= fade[::-1]
    return wav


def _limit(values: np.ndarray, peak: float) -> np.ndarray:
    values = np.nan_to_num(values, nan=0.0, posinf=peak, neginf=-peak).astype(np.float32)
    max_abs = float(np.max(np.abs(values))) if len(values) else 0.0
    if max_abs > peak:
        values = values * (peak / max_abs)
    return np.clip(values, -peak, peak).astype(np.float32)


def _ffprobe_duration(path: Path) -> float:
    if not path.exists():
        raise FileNotFoundError(path)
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
    return float(json.loads(result.stdout)["format"]["duration"])


def _ffprobe_streams(path: Path) -> list[dict]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=index,codec_type,codec_name,width,height,sample_rate,channels",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return list(json.loads(result.stdout).get("streams", []))


if __name__ == "__main__":
    main()
