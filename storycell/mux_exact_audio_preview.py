from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Mux an exact-text audio slice with rendered visual shots.")
    parser.add_argument("--visual-plan", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--style", default="realistic")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--subtitle", type=Path, required=True)
    parser.add_argument("--audio-start", type=float, default=None)
    parser.add_argument("--audio-end", type=float, default=None)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--num-frames", type=int, default=121)
    args = parser.parse_args()

    result = mux_preview(
        visual_plan=args.visual_plan,
        run_dir=args.run_dir,
        style=args.style,
        audio=args.audio,
        subtitle=args.subtitle,
        audio_start=args.audio_start,
        audio_end=args.audio_end,
        fps=args.fps,
        num_frames=args.num_frames,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def mux_preview(
    *,
    visual_plan: Path,
    run_dir: Path,
    style: str,
    audio: Path,
    subtitle: Path,
    audio_start: float | None,
    audio_end: float | None,
    fps: int,
    num_frames: int,
) -> dict:
    data = json.loads(visual_plan.read_text(encoding="utf-8"))
    meta = data.get("meta") or {}
    slug = str(meta.get("slug") or visual_plan.stem)
    shots = list(data["shots"])
    if audio_start is None:
        audio_start = float(meta.get("audio_start", 0.0))
    if audio_end is None:
        audio_end = float(meta.get("audio_end"))
    duration = audio_end - audio_start
    if duration <= 0:
        raise ValueError("audio_end must be greater than audio_start")

    run_dir = run_dir.resolve()
    final_dir = run_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    list_path = final_dir / f"{style}_concat_list.txt"
    video_paths = []
    for shot in shots:
        path = run_dir / "videos" / f"{style}_{shot['id']}_{shot['title']}.mp4"
        if not path.exists():
            raise FileNotFoundError(path)
        video_paths.append(path.resolve())
    list_path.write_text("\n".join(f"file '{path}'" for path in video_paths) + "\n", encoding="utf-8")

    raw_path = final_dir / f"{slug}_{style}_raw.mp4"
    silent_subtitled_path = final_dir / f"{slug}_{style}.mp4"
    audio_slice = final_dir / f"{slug}_audio_slice.wav"
    output_path = run_dir / "final_with_audio" / f"{slug}_{style}_audio.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    _run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(list_path), "-c", "copy", str(raw_path)])
    _run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(raw_path),
            "-t",
            f"{duration:.3f}",
            "-vf",
            f"ass={subtitle}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            str(silent_subtitled_path),
        ]
    )
    _run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{audio_start:.3f}",
            "-i",
            str(audio),
            "-t",
            f"{duration:.3f}",
            "-ar",
            "24000",
            "-ac",
            "1",
            str(audio_slice),
        ]
    )
    _run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(silent_subtitled_path),
            "-i",
            str(audio_slice),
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
            str(output_path),
        ]
    )
    return {
        "slug": slug,
        "style": style,
        "shot_count": len(shots),
        "shot_duration": num_frames / fps,
        "visual_duration": len(shots) * num_frames / fps,
        "audio_start": audio_start,
        "audio_end": audio_end,
        "duration": duration,
        "raw_video": str(raw_path),
        "silent_subtitled_video": str(silent_subtitled_path),
        "audio_slice": str(audio_slice),
        "output_video": str(output_path),
    }


def _run(command: list[str]) -> None:
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
