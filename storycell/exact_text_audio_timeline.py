from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import subprocess
from pathlib import Path

import edge_tts
import numpy as np
import soundfile as sf


SAMPLE_RATE = 24000
DEFAULT_VOICE = "zh-CN-XiaoxiaoNeural"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build an audio-first timeline from rights-cleared source text. "
            "The source text is spoken verbatim; segments are only split for timing."
        )
    )
    parser.add_argument("--text-file", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--voice", default=DEFAULT_VOICE)
    parser.add_argument("--rate", default="+0%")
    parser.add_argument("--volume", default="+0%")
    parser.add_argument("--pitch", default="+0Hz")
    parser.add_argument("--max-segment-chars", type=int, default=120)
    parser.add_argument("--gap-seconds", type=float, default=0.16)
    parser.add_argument("--bed-volume", type=float, default=0.36)
    parser.add_argument("--voice-volume", type=float, default=1.0)
    args = parser.parse_args()

    result = asyncio.run(
        build_exact_text_audio_timeline(
            text_file=args.text_file,
            run_dir=args.run_dir,
            slug=args.slug,
            voice=args.voice,
            rate=args.rate,
            volume=args.volume,
            pitch=args.pitch,
            max_segment_chars=args.max_segment_chars,
            gap_seconds=args.gap_seconds,
            bed_volume=args.bed_volume,
            voice_volume=args.voice_volume,
        )
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


async def build_exact_text_audio_timeline(
    *,
    text_file: Path,
    run_dir: Path,
    slug: str,
    voice: str,
    rate: str,
    volume: str,
    pitch: str,
    max_segment_chars: int,
    gap_seconds: float,
    bed_volume: float,
    voice_volume: float,
) -> dict:
    text_file = text_file.resolve()
    run_dir = run_dir.resolve()
    if not text_file.exists():
        raise FileNotFoundError(text_file)

    source_text = text_file.read_text(encoding="utf-8")
    segments = split_exact_text(source_text, max_chars=max_segment_chars)
    if not segments:
        raise ValueError(f"No speakable text found in {text_file}")

    audio_dir = run_dir / "exact_text_audio"
    segment_dir = audio_dir / "tts_segments"
    audio_dir.mkdir(parents=True, exist_ok=True)
    segment_dir.mkdir(parents=True, exist_ok=True)

    timeline: list[dict] = []
    chunks: list[np.ndarray] = []
    cursor = 0.0
    gap = np.zeros(max(0, int(round(gap_seconds * SAMPLE_RATE))), dtype=np.float32)

    for index, text in enumerate(segments, start=1):
        stem = f"{index:04d}"
        mp3_path = segment_dir / f"{stem}.mp3"
        wav_path = segment_dir / f"{stem}.wav"
        if not mp3_path.exists():
            await edge_tts.Communicate(text, voice, rate=rate, volume=volume, pitch=pitch).save(str(mp3_path))
        _convert_to_wav(mp3_path, wav_path)
        wav, sr = sf.read(wav_path, dtype="float32")
        if sr != SAMPLE_RATE:
            raise ValueError(f"Unexpected sample rate for {wav_path}: {sr}")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = _fade(wav, 0.018)
        start = cursor
        end = cursor + len(wav) / SAMPLE_RATE
        timeline.append(
            {
                "index": index,
                "text": text,
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(end - start, 3),
                "char_count": len(text),
                "tts_mp3": str(mp3_path),
                "tts_wav": str(wav_path),
            }
        )
        chunks.append(wav)
        if gap_seconds > 0 and index != len(segments):
            chunks.append(gap)
            cursor = end + gap_seconds
        else:
            cursor = end

    narration = np.concatenate(chunks).astype(np.float32)
    narration = _limit(narration * voice_volume, peak=0.90)
    narration_path = audio_dir / f"{slug}_exact_narration.wav"
    bed_path = audio_dir / f"{slug}_audio_bed.wav"
    mix_path = audio_dir / f"{slug}_final_mix.wav"
    ass_path = audio_dir / f"{slug}_exact_subtitles.ass"
    timeline_path = audio_dir / f"{slug}_audio_timeline.json"

    sf.write(narration_path, narration, SAMPLE_RATE)
    bed = build_context_bed(timeline, total_samples=len(narration))
    sf.write(bed_path, bed, SAMPLE_RATE)
    voice_env = _smooth(np.minimum(1.0, np.abs(narration) * 10.0), 0.10)
    duck = 1.0 - np.clip(voice_env * 0.62, 0.0, 0.62)
    mix = _limit(narration + bed * bed_volume * duck, peak=0.92)
    sf.write(mix_path, mix, SAMPLE_RATE)
    write_ass_subtitles(ass_path, timeline, play_res_x=816, play_res_y=480)

    result = {
        "text_file": str(text_file),
        "run_dir": str(run_dir),
        "slug": slug,
        "voice": voice,
        "rate": rate,
        "sample_rate": SAMPLE_RATE,
        "segment_count": len(timeline),
        "total_chars": sum(item["char_count"] for item in timeline),
        "duration_seconds": round(len(narration) / SAMPLE_RATE, 3),
        "narration_path": str(narration_path),
        "sound_bed_path": str(bed_path),
        "final_mix_path": str(mix_path),
        "subtitle_path": str(ass_path),
        "timeline": timeline,
    }
    timeline_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["timeline_path"] = str(timeline_path)
    return result


def split_exact_text(text: str, *, max_chars: int) -> list[str]:
    """Split text without rewriting or dropping speakable characters."""

    text = text.replace("\ufeff", "")
    paragraphs = [part.strip() for part in re.split(r"\n{1,}", text) if part.strip()]
    segments: list[str] = []
    for paragraph in paragraphs:
        segments.extend(_split_long_unit(paragraph, max_chars=max_chars))
    return _merge_short_segments(segments, max_chars=max_chars)


def _split_long_unit(text: str, *, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    current = ""
    for part in re.split(r"(?<=[。！？!?；;])", text):
        if not part:
            continue
        if current and len(current) + len(part) > max_chars:
            pieces.append(current)
            current = part
        else:
            current += part
        while len(current) > max_chars:
            pieces.append(current[:max_chars])
            current = current[max_chars:]
    if current:
        pieces.append(current)
    return pieces


def _merge_short_segments(segments: list[str], *, max_chars: int) -> list[str]:
    merged: list[str] = []
    current = ""
    for segment in segments:
        if not current:
            current = segment
            continue
        if len(current) + len(segment) <= max_chars:
            current += "\n" + segment
        else:
            merged.append(current)
            current = segment
    if current:
        merged.append(current)
    return merged


def build_context_bed(timeline: list[dict], *, total_samples: int) -> np.ndarray:
    rng = np.random.default_rng(20260613)
    bed = np.zeros(total_samples, dtype=np.float32)
    rain_env = np.zeros(total_samples, dtype=np.float32)
    hospital_env = np.zeros(total_samples, dtype=np.float32)
    music_env = np.full(total_samples, 0.36, dtype=np.float32)

    for item in timeline:
        start = int(float(item["start"]) * SAMPLE_RATE)
        end = min(total_samples, int(float(item["end"]) * SAMPLE_RATE))
        if end <= start:
            continue
        text = str(item["text"])
        if any(key in text for key in ["雨", "校", "校园", "分手", "电话", "出租", "车"]):
            rain_env[start:end] = np.maximum(rain_env[start:end], 0.16)
        if any(key in text for key in ["医院", "产房", "病房", "医生", "护士", "孩子", "婴儿", "缴费", "检查"]):
            hospital_env[start:end] = np.maximum(hospital_env[start:end], 0.26)
            music_env[start:end] = np.maximum(music_env[start:end], 0.58)
        if any(key in text for key in ["责任", "父亲", "留下", "出生", "龙凤胎", "母亲"]):
            music_env[start:end] = np.maximum(music_env[start:end], 0.72)
        cue_time = float(item["start"]) + min(0.65, max(0.18, float(item["duration"]) * 0.25))
        if any(key in text for key in ["电话", "手机", "号码", "打来"]):
            _add_tone(bed, cue_time, 0.16, (78.0,), 0.025, decay=0.0)
        if any(key in text for key in ["医院", "产房", "病房", "护士", "医生"]):
            _add_tone(bed, cue_time, 0.32, (980.0,), 0.012, decay=4.0)
        if any(key in text for key in ["孩子", "婴儿", "龙凤胎", "双胞胎"]):
            _add_tone(bed, cue_time + 0.18, 0.52, (440.0, 523.25), 0.010, decay=2.3)

    bed += _rain_noise(total_samples, rng) * _smooth(rain_env, 0.55)
    bed += _hospital_tone(total_samples, rng) * _smooth(hospital_env, 0.45)
    bed += _music_pad(total_samples) * _smooth(music_env, 1.0)
    fade_len = min(total_samples // 4, int(1.4 * SAMPLE_RATE))
    if fade_len > 0:
        fade = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        bed[:fade_len] *= fade
        bed[-fade_len:] *= fade[::-1]
    return _limit(bed, peak=0.40)


def write_ass_subtitles(path: Path, timeline: list[dict], *, play_res_x: int, play_res_y: int) -> None:
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {play_res_x}",
        f"PlayResY: {play_res_y}",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Default,Noto Sans CJK SC,22,&H00FFFFFF,&H000000FF,&HCC000000,&H7A000000,0,0,0,0,100,100,0,0,1,2,0,2,34,34,28,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for event in _subtitle_events(timeline):
        text = _ass_text(event["text"])
        lines.append(f"Dialogue: 0,{_ass_time(event['start'])},{_ass_time(event['end'])},Default,,0,0,0,,{text}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _subtitle_events(timeline: list[dict], *, max_chars: int = 34) -> list[dict]:
    events: list[dict] = []
    for item in timeline:
        chunks = _split_subtitle_text(str(item["text"]), max_chars=max_chars)
        if not chunks:
            continue
        start = float(item["start"])
        end = float(item["end"])
        duration = max(0.01, end - start)
        weights = [max(1, len(re.sub(r"\s+", "", chunk))) for chunk in chunks]
        total_weight = sum(weights)
        cursor = start
        for index, (chunk, weight) in enumerate(zip(chunks, weights)):
            if index == len(chunks) - 1:
                chunk_end = end
            else:
                chunk_end = start + duration * (sum(weights[: index + 1]) / total_weight)
            if chunk_end - cursor >= 0.05:
                events.append({"start": cursor, "end": chunk_end, "text": chunk})
            cursor = chunk_end
    return events


def _split_subtitle_text(text: str, *, max_chars: int) -> list[str]:
    units: list[str] = []
    for paragraph in [part.strip() for part in text.splitlines() if part.strip()]:
        parts = [part for part in re.split(r"(?<=[。！？!?；;，,、：:】）)])", paragraph) if part]
        current = ""
        for part in parts:
            if current and len(current) + len(part) > max_chars:
                units.extend(_hard_wrap_subtitle(current, max_chars=max_chars))
                current = part
            else:
                current += part
        if current:
            units.extend(_hard_wrap_subtitle(current, max_chars=max_chars))
    return units


def _hard_wrap_subtitle(text: str, *, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    return [text[index:index + max_chars] for index in range(0, len(text), max_chars)]


def _convert_to_wav(input_path: Path, output_path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_path),
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            str(output_path),
        ],
        check=True,
    )


def _rain_noise(total_samples: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.normal(0.0, 1.0, total_samples).astype(np.float32)
    fine = _moving_average(white, int(0.002 * SAMPLE_RATE)) * 0.030
    low = _moving_average(white, int(0.060 * SAMPLE_RATE)) * 0.045
    return (fine + low).astype(np.float32)


def _hospital_tone(total_samples: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(total_samples, dtype=np.float32) / SAMPLE_RATE
    hum = np.sin(2 * math.pi * 50.0 * t).astype(np.float32) * 0.010
    air = _moving_average(rng.normal(0.0, 1.0, total_samples).astype(np.float32), int(0.020 * SAMPLE_RATE)) * 0.024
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
    chord_len = int(9.5 * SAMPLE_RATE)
    for idx, freqs in enumerate(chords):
        start = idx * chord_len
        while start < total_samples:
            end = min(total_samples, start + chord_len)
            local_t = t[start:end]
            local = np.zeros(end - start, dtype=np.float32)
            for voice_idx, freq in enumerate(freqs):
                local += np.sin(2 * math.pi * freq * local_t + voice_idx * 0.6) * (0.009 / (voice_idx + 1))
            envelope = np.clip(np.sin(np.linspace(0.0, math.pi, end - start, dtype=np.float32)), 0.0, 1.0) ** 0.5
            music[start:end] += local.astype(np.float32) * envelope
            start += chord_len * len(chords)
    return music.astype(np.float32)


def _add_tone(bed: np.ndarray, time_seconds: float, seconds: float, freqs: tuple[float, ...], gain: float, *, decay: float) -> None:
    start = max(0, min(len(bed) - 1, int(round(time_seconds * SAMPLE_RATE))))
    length = min(len(bed) - start, int(seconds * SAMPLE_RATE))
    if length <= 0:
        return
    t = np.arange(length, dtype=np.float32) / SAMPLE_RATE
    envelope = np.clip(np.sin(np.linspace(0.0, math.pi, length, dtype=np.float32)), 0.0, 1.0) ** 0.45
    if decay > 0:
        envelope *= np.exp(-t * decay).astype(np.float32)
    tone = np.zeros(length, dtype=np.float32)
    for idx, freq in enumerate(freqs):
        tone += np.sin(2 * math.pi * freq * t + idx * 0.3).astype(np.float32) * (gain / (idx + 1))
    bed[start:start + length] += tone * envelope


def _moving_average(values: np.ndarray, size: int) -> np.ndarray:
    size = max(1, size)
    kernel = np.ones(size, dtype=np.float32) / size
    return np.convolve(values, kernel, mode="same").astype(np.float32)


def _smooth(values: np.ndarray, seconds: float) -> np.ndarray:
    return np.maximum(values * 0.35, _moving_average(values, int(seconds * SAMPLE_RATE)))


def _fade(wav: np.ndarray, seconds: float) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32).copy()
    length = min(len(wav) // 3, int(seconds * SAMPLE_RATE))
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


def _ass_text(text: str) -> str:
    text = text.replace("{", "｛").replace("}", "｝")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.replace("\n", "\\N")


def _ass_time(seconds: float) -> str:
    centiseconds = int(round(seconds * 100))
    hours, rem = divmod(centiseconds, 360000)
    minutes, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


if __name__ == "__main__":
    main()
