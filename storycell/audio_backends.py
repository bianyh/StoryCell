from __future__ import annotations

import asyncio
from pathlib import Path
import json
import math
import re
import shutil
import subprocess
import wave

import numpy as np
import soundfile as sf

from .models import Shot


class AudioBackend:
    name = "base"

    def generate(self, shot: Shot, output_path: Path) -> Path:
        raise NotImplementedError


class FfmpegNarrationBackend(AudioBackend):
    """Generate local narration with FFmpeg flite, falling back to a tone bed."""

    name = "ffmpeg-flite"

    def __init__(self, voice: str = "slt") -> None:
        self.voice = voice

    def generate(self, shot: Shot, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        text = _clean_for_flite(shot.dialogue or shot.title)
        if shutil.which("ffmpeg") and _ffmpeg_has_flite():
            text_path = output_path.with_suffix(".txt")
            text_path.write_text(text, encoding="utf-8")
            cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"flite=textfile='{text_path}':voice={self.voice}",
                "-ar",
                "24000",
                "-ac",
                "1",
                str(output_path),
            ]
            try:
                subprocess.run(cmd, check=True)
                path = _pad_or_trim_wav(output_path, shot.duration_seconds)
                _write_audio_metadata(
                    output_path,
                    backend=self.name,
                    shot=shot,
                    speaker="narrator",
                    voice=self.voice,
                    text=text,
                    duration_seconds=shot.duration_seconds,
                )
                return path
            except subprocess.CalledProcessError:
                pass

        return ToneAudioBackend().generate(shot, output_path)


class ToneAudioBackend(AudioBackend):
    name = "tone"

    def generate(self, shot: Shot, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sample_rate = 24000
        duration = max(0.2, shot.duration_seconds)
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
        base_freq = 164.81 + (sum(ord(ch) for ch in shot.id) % 7) * 18.0
        tone = 0.05 * np.sin(2 * math.pi * base_freq * t)
        overtone = 0.018 * np.sin(2 * math.pi * base_freq * 1.5 * t)
        envelope = np.minimum(1.0, np.linspace(0, 8, len(t))) * np.minimum(1.0, np.linspace(8, 0, len(t)))
        audio = (tone + overtone) * envelope
        sf.write(output_path, audio.astype(np.float32), sample_rate)
        _write_audio_metadata(
            output_path,
            backend=self.name,
            shot=shot,
            speaker="tone-bed",
            voice="deterministic-tone",
            text=shot.dialogue or shot.action or shot.title,
            duration_seconds=duration,
        )
        return output_path


class EdgeTTSBackend(AudioBackend):
    """Generate Chinese dialogue with the optional edge-tts package."""

    name = "edge-tts"

    def __init__(
        self,
        voice: str = "zh-CN-XiaoxiaoNeural",
        rate: str = "+0%",
        volume: str = "+0%",
        pitch: str = "+0Hz",
    ) -> None:
        self.voice = voice
        self.rate = rate
        self.volume = volume
        self.pitch = pitch

    def generate(self, shot: Shot, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not shutil.which("ffmpeg"):
            raise RuntimeError("edge-tts audio generation needs ffmpeg to convert MP3 output to WAV")

        speech = _speech_plan(shot, default_voice=self.voice)
        if _is_nonverbal_speech_text(speech["text"]):
            duration = max(0.4, shot.duration_seconds)
            _write_silence_wav(output_path, duration)
            _write_audio_metadata(
                output_path,
                backend=self.name,
                shot=shot,
                speaker=speech["speaker"],
                voice=speech["voice"],
                text="（沉默）",
                duration_seconds=duration,
                extra={
                    **{key: value for key, value in speech.items() if key not in {"speaker", "voice", "text"}},
                    "planned_duration_seconds": round(shot.duration_seconds, 3),
                    "raw_speech_duration_seconds": 0.0,
                    "recommended_duration_seconds": round(duration, 3),
                    "duration_adjusted_for_speech": False,
                    "silent_nonverbal_dialogue": True,
                },
            )
            return output_path

        mp3_path = output_path.with_suffix(".edge.mp3")
        try:
            asyncio.run(self._save_mp3(speech["text"], speech["voice"], mp3_path))
        except ImportError as exc:
            raise RuntimeError("Install edge-tts to use --audio-backend edge-tts") from exc
        except Exception as exc:
            if speech["voice"] == self.voice:
                raise RuntimeError(f"edge-tts failed for {shot.id}: {exc}") from exc
            speech["voice_fallback_from"] = speech["voice"]
            speech["voice"] = self.voice
            try:
                asyncio.run(self._save_mp3(speech["text"], speech["voice"], mp3_path))
            except Exception as fallback_exc:
                raise RuntimeError(f"edge-tts failed for {shot.id}: {fallback_exc}") from fallback_exc

        _convert_audio_to_wav(mp3_path, output_path)
        try:
            mp3_path.unlink()
        except OSError:
            pass
        raw_duration = _wav_duration_seconds(output_path)
        recommended_duration = max(shot.duration_seconds, raw_duration + 0.18)
        path = _pad_or_trim_wav(output_path, recommended_duration)
        _write_audio_metadata(
            output_path,
            backend=self.name,
            shot=shot,
            speaker=speech["speaker"],
            voice=speech["voice"],
            text=speech["text"],
            duration_seconds=recommended_duration,
            extra={
                **{key: value for key, value in speech.items() if key not in {"speaker", "voice", "text"}},
                "planned_duration_seconds": round(shot.duration_seconds, 3),
                "raw_speech_duration_seconds": round(raw_duration, 3),
                "recommended_duration_seconds": round(recommended_duration, 3),
                "duration_adjusted_for_speech": recommended_duration > shot.duration_seconds + 0.05,
            },
        )
        return path

    async def _save_mp3(self, text: str, voice: str, output_path: Path) -> None:
        import edge_tts

        communicate = edge_tts.Communicate(
            text,
            voice,
            rate=self.rate,
            volume=self.volume,
            pitch=self.pitch,
        )
        await communicate.save(str(output_path))


def make_audio_backend(
    name: str,
    *,
    tts_voice: str | None = None,
    tts_rate: str = "+0%",
    tts_volume: str = "+0%",
    tts_pitch: str = "+0Hz",
) -> AudioBackend:
    if name == "ffmpeg-flite":
        return FfmpegNarrationBackend(voice=tts_voice or "slt")
    if name == "edge-tts":
        return EdgeTTSBackend(
            voice=tts_voice or "zh-CN-XiaoxiaoNeural",
            rate=tts_rate,
            volume=tts_volume,
            pitch=tts_pitch,
        )
    if name == "tone":
        return ToneAudioBackend()
    raise ValueError(f"Unknown audio backend: {name}")


def _ffmpeg_has_flite() -> bool:
    try:
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-filters"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False
    return " flite " in result.stdout or " flite " in result.stderr


def _clean_for_flite(text: str) -> str:
    replacements = {
        "Lin": "Lynn",
        "Power's": "Power is",
        "Let's": "Let us",
        "You're": "You are",
        "I'm": "I am",
        "I see you.": "I see you.",
    }
    cleaned = text
    for old, new in replacements.items():
        cleaned = cleaned.replace(old, new)
    return "".join(ch if ord(ch) < 128 else " " for ch in cleaned)


def _speech_text(shot: Shot) -> str:
    text = (shot.dialogue or shot.action or shot.title).strip()
    text = re.sub(r"^(?:旁白|画外音|VO|V\.O\.)\s*[:：]\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^[A-Za-z一-龥]{1,8}\s*[:：]\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text or shot.title


def _is_nonverbal_speech_text(text: str) -> bool:
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return True
    return not re.search(r"[A-Za-z0-9一-龥]", compact)


def _speech_plan(shot: Shot, *, default_voice: str) -> dict[str, str]:
    raw_text = (shot.dialogue or shot.action or shot.title).strip()
    speaker = getattr(shot, "speaker", "").strip() or _explicit_speaker(raw_text)
    speaker_kind = "dialogue"
    if speaker in {"旁白", "画外音", "VO", "V.O.", "vo", "v.o."}:
        speaker = "旁白"
        speaker_kind = "narration"
    elif not speaker:
        speaker, speaker_kind = _infer_speaker(shot)

    text = _speech_text(shot)
    voice = _voice_for_speaker(speaker, speaker_kind, default_voice)
    return {
        "speaker": speaker,
        "speaker_kind": speaker_kind,
        "voice": voice,
        "text": text,
    }


def _explicit_speaker(text: str) -> str:
    match = re.match(r"^\s*([A-Za-z一-龥.]{1,8})\s*[:：]", text)
    return match.group(1).strip() if match else ""


def _infer_speaker(shot: Shot) -> tuple[str, str]:
    if shot.dialogue.startswith(("旁白", "画外音")):
        return "旁白", "narration"
    if len(shot.characters) == 1:
        return shot.characters[0], "dialogue"
    if "哥" in shot.dialogue:
        for name in shot.characters:
            if any(token in name for token in ["梨", "妹", "女", "姐"]):
                return name, "dialogue"
    mentioned = [
        (shot.action.index(name), name)
        for name in shot.characters
        if name and name in shot.action
    ]
    if mentioned:
        return sorted(mentioned)[0][1], "dialogue"
    if shot.characters:
        return shot.characters[0], "dialogue"
    return "旁白", "narration"


def _voice_for_speaker(speaker: str, speaker_kind: str, default_voice: str) -> str:
    if speaker_kind == "narration" or speaker == "旁白":
        return default_voice
    if speaker in {"洛欢", "谷雨", "花时", "蒋阿姨", "蒋音美", "妈妈", "母亲", "女人", "少女", "女孩"}:
        return "zh-CN-XiaoyiNeural"
    if speaker in {"江知寒", "洛国平", "爸爸", "父亲", "男生", "少年"}:
        return "zh-CN-YunxiNeural"
    if any(token in speaker for token in ["老", "爷", "父", "伯", "掌柜", "老板"]):
        return "zh-CN-YunyangNeural"
    if any(token in speaker for token in ["欢", "雨", "时", "梨", "妹", "女", "母", "少女", "妻", "姐", "姨"]):
        return "zh-CN-XiaoyiNeural"
    return "zh-CN-YunxiNeural"


def _write_audio_metadata(
    audio_path: Path,
    *,
    backend: str,
    shot: Shot,
    speaker: str,
    voice: str,
    text: str,
    duration_seconds: float,
    extra: dict[str, str] | None = None,
) -> Path:
    metadata = {
        "backend": backend,
        "shot_id": shot.id,
        "speaker": speaker,
        "voice": voice,
        "text": text,
        "dialogue": shot.dialogue,
        "duration_seconds": round(duration_seconds, 3),
        "audio_path": str(audio_path),
    }
    if extra:
        metadata.update(extra)
    metadata_path = audio_path.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata_path


def _convert_audio_to_wav(input_path: Path, output_path: Path) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-ar",
        "24000",
        "-ac",
        "1",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)
    _assert_wav_has_duration(output_path)
    return output_path


def _write_silence_wav(output_path: Path, duration_seconds: float, sample_rate: int = 24000) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    samples = max(1, int(sample_rate * duration_seconds))
    sf.write(output_path, np.zeros(samples, dtype=np.float32), sample_rate)
    _assert_wav_has_duration(output_path)
    return output_path


def _pad_or_trim_wav(path: Path, duration_seconds: float) -> Path:
    data, sample_rate = sf.read(path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    target_samples = max(1, int(sample_rate * duration_seconds))
    if len(data) > target_samples:
        data = data[:target_samples]
    elif len(data) < target_samples:
        pad = np.zeros(target_samples - len(data), dtype=np.float32)
        data = np.concatenate([data.astype(np.float32), pad])
    sf.write(path, data, sample_rate)
    _assert_wav_has_duration(path)
    return path


def _assert_wav_has_duration(path: Path) -> None:
    with wave.open(str(path), "rb") as wav:
        if wav.getnframes() <= 0:
            raise RuntimeError(f"Generated empty audio file: {path}")


def _wav_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as wav:
        frame_rate = wav.getframerate()
        if frame_rate <= 0:
            return 0.0
        return wav.getnframes() / frame_rate
