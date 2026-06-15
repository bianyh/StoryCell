from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps


STYLE_SPECS: dict[str, dict[str, str]] = {
    "japanese": {
        "label": "日系动漫",
        "still_prefix": (
            "high-end Japanese anime television drama keyframe, premium 2D anime film still, "
            "delicate clean line art, elegant cel shading, cinematic classroom and campus lighting, expressive but restrained faces"
        ),
        "video_prefix": (
            "high-end Japanese anime television drama video shot, premium 2D anime film quality, "
            "cinematic classroom and campus lighting, subtle natural character animation"
        ),
        "negative": (
            "photorealistic, live action, 3d render, plastic doll, chibi, childish proportions, "
            "extra fingers, missing fingers, deformed hands, distorted face, duplicate person, watermark, logo, "
            "readable text, Chinese characters, English words, subtitles, speech bubbles"
        ),
    },
    "guofeng": {
        "label": "中国国风",
        "still_prefix": (
            "Chinese guofeng modern youth television drama keyframe, modern school life blended with Chinese aesthetics, "
            "Jiangnan rain, white walls and black roof tiles, bamboo shadows, ink-wash atmosphere, restrained elegant color harmony"
        ),
        "video_prefix": (
            "Chinese guofeng modern youth television drama video shot, Jiangnan rain, bamboo shadows, "
            "ink-wash atmosphere, restrained elegant performance"
        ),
        "negative": (
            "Japanese kimono, Korean hanbok, cyberpunk neon, sci-fi armor, fantasy armor, chibi, "
            "extra fingers, missing fingers, deformed hands, distorted face, duplicate person, watermark, logo, "
            "readable text, Chinese characters, English words, subtitles, speech bubbles"
        ),
    },
    "cyberpunk": {
        "label": "赛博",
        "still_prefix": (
            "cinematic cyberpunk Chinese youth television drama keyframe, neon blue and magenta rainy reflections, "
            "wet streets, transparent umbrellas, holographic city glow, realistic live-action actor, grounded daily-life drama"
        ),
        "video_prefix": (
            "cinematic cyberpunk Chinese youth television drama video shot, neon rain, wet reflective streets, "
            "blue and magenta glow, grounded daily-life performance"
        ),
        "negative": (
            "anime, manga, cartoon, ancient costume, guofeng costume, fantasy armor, robot body, combat pose, "
            "extra fingers, missing fingers, deformed hands, distorted face, duplicate person, watermark, logo, "
            "readable text, Chinese characters, English words, subtitles, speech bubbles"
        ),
    },
    "realistic": {
        "label": "写实",
        "still_prefix": (
            "photorealistic modern Chinese youth television drama keyframe, premium episodic TV still, "
            "natural skin texture, real camera optics, rainy humid atmosphere, restrained performance"
        ),
        "video_prefix": (
            "photorealistic modern Chinese youth television drama video shot, premium episodic TV quality, "
            "natural skin texture, real camera optics, rainy humid atmosphere, restrained performance"
        ),
        "negative": (
            "anime, manga, cartoon, illustration, 3d render, plastic skin, doll face, over-smoothed face, "
            "extra fingers, missing fingers, deformed hands, distorted face, duplicate person, watermark, logo, "
            "readable text, Chinese characters, English words, subtitles, speech bubbles"
        ),
    },
}


CAST_DESCRIPTIONS = {
    "luohuan": (
        "Luo Huan: teenage Chinese high-school girl with long slightly damp black hair, fair clean youthful face, "
        "white school blouse, dark school trousers, black schoolbag, occasional orange lollipop, restrained but witty expression"
    ),
    "guyu": (
        "Gu Yu: Luo Huan's cheerful teenage Chinese female classmate, friendly round face, dark hair tied back, "
        "school uniform, lively mischievous expression"
    ),
    "jiang": (
        "Jiang Zhihan: tall slim teenage Chinese boy, pale skin, slightly long black hair partly covering his eyes, "
        "white shirt with loosened collar, dark school trousers, quiet distant expression"
    ),
    "woman": (
        "Shop woman: around forty, curvy, long curled hair, heavy makeup, green dress and bright red sun-protection jacket, sharp appraising eyes"
    ),
}

ACTIVE_CAST_DESCRIPTIONS = CAST_DESCRIPTIONS.copy()
ACTIVE_OUTPUT_SLUG = "school_rainy_afternoon"
ACTIVE_HAS_CUSTOM_CAST = False

COMMON_STILL_SUFFIX = (
    "Composition must clearly show the described story action. No title card, no captions, no speech bubbles, no readable text in the image."
)

COMMON_VIDEO_SUFFIX = (
    "Preserve the exact characters, faces, outfits, location geometry, props, and lighting from the first frame. "
    "Use subtle natural movement only, no jump cuts, no new characters, no dialogue text, no subtitles."
)


@dataclass(frozen=True)
class Shot:
    id: str
    title: str
    subtitle: str
    still: str
    motion: str
    cast: list[str]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render a four-style StoryCell television-drama sequence")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--styles", nargs="+", choices=sorted(STYLE_SPECS), default=["japanese", "guofeng", "cyberpunk", "realistic"])
    parser.add_argument("--phase", choices=["all", "stills", "videos", "concat", "preview"], default="all")
    parser.add_argument("--image-model", choices=["qwen-image", "z-image"], default="qwen-image")
    parser.add_argument("--image-model-dir", type=Path, default=Path("models/image/Qwen-Image-2512"))
    parser.add_argument("--video-model-id", type=Path, default=Path("/mnt/data_disk/bianyuhan/video_gen/models/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled"))
    parser.add_argument("--still-width", type=int, default=1024)
    parser.add_argument("--still-height", type=int, default=576)
    parser.add_argument("--video-width", type=int, default=832)
    parser.add_argument("--video-height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--num-frames", type=int, default=49)
    parser.add_argument("--image-steps", type=int, default=16)
    parser.add_argument("--video-steps", type=int, default=6)
    parser.add_argument("--true-cfg-scale", type=float, default=4.5)
    parser.add_argument("--guidance-scale", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20260618)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--torch-dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--sequential-cpu-offload", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    plan = _load_plan(args.plan)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "stills").mkdir(exist_ok=True)
    (args.output_dir / "videos").mkdir(exist_ok=True)
    (args.output_dir / "prepared_first_frames").mkdir(exist_ok=True)
    (args.output_dir / "final").mkdir(exist_ok=True)
    (args.output_dir / "preview_frames").mkdir(exist_ok=True)

    if args.phase in {"all", "stills"}:
        _generate_stills(args, plan)
    if args.phase in {"all", "videos"}:
        _render_videos(args, plan)
    if args.phase in {"all", "concat"}:
        _concat_videos(args, plan)
    if args.phase in {"all", "preview"}:
        _make_previews(args, plan)
    _write_manifest(args, plan)


def _load_plan(path: Path) -> list[Shot]:
    global ACTIVE_CAST_DESCRIPTIONS, ACTIVE_OUTPUT_SLUG, ACTIVE_HAS_CUSTOM_CAST
    data = json.loads(path.read_text(encoding="utf-8"))
    custom_characters = data.get("characters") or {}
    ACTIVE_CAST_DESCRIPTIONS = {**CAST_DESCRIPTIONS, **custom_characters}
    ACTIVE_HAS_CUSTOM_CAST = bool(custom_characters)
    ACTIVE_OUTPUT_SLUG = str((data.get("meta") or {}).get("slug") or "school_rainy_afternoon")
    return [
        Shot(
            id=item["id"],
            title=item["title"],
            subtitle=item["subtitle"],
            still=item["still"],
            motion=item["motion"],
            cast=item.get("cast", []),
        )
        for item in data["shots"]
    ]


def _generate_stills(args: argparse.Namespace, shots: list[Shot]) -> None:
    import torch

    dtype = _torch_dtype(torch, args.torch_dtype)
    if args.image_model == "qwen-image":
        from diffusers import QwenImagePipeline

        pipe = QwenImagePipeline.from_pretrained(str(args.image_model_dir), torch_dtype=dtype)
    else:
        from diffusers import ZImagePipeline

        pipe = ZImagePipeline.from_pretrained(str(args.image_model_dir), torch_dtype=dtype)

    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    if hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda" if torch.cuda.is_available() else "cpu")

    for style_index, style in enumerate(args.styles):
        spec = STYLE_SPECS[style]
        for shot_index, shot in enumerate(shots):
            output_path = _still_path(args.output_dir, style, shot)
            if output_path.exists() and not args.overwrite:
                print(f"skip still {output_path}", flush=True)
                continue
            seed = args.seed + style_index * 100000 + shot_index * 9973
            prompt = _build_still_prompt(spec, shot)
            generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)
            kwargs: dict[str, Any] = {
                "prompt": prompt,
                "negative_prompt": _negative_prompt(spec, shot),
                "width": args.still_width,
                "height": args.still_height,
                "num_inference_steps": args.image_steps,
                "generator": generator,
            }
            if args.image_model == "qwen-image":
                kwargs["true_cfg_scale"] = args.true_cfg_scale
            else:
                kwargs["guidance_scale"] = args.guidance_scale
            image = pipe(**kwargs).images[0]
            image.convert("RGB").save(output_path)
            _write_json(
                output_path.with_suffix(".json"),
                {
                    "style": style,
                    "shot_id": shot.id,
                    "title": shot.title,
                    "subtitle": shot.subtitle,
                    "seed": seed,
                    "prompt": prompt,
                "negative_prompt": _negative_prompt(spec, shot),
                    "model": args.image_model,
                    "model_dir": str(args.image_model_dir),
                    "width": args.still_width,
                    "height": args.still_height,
                    "steps": args.image_steps,
                },
            )
            print(output_path, flush=True)


def _render_videos(args: argparse.Namespace, shots: list[Shot]) -> None:
    import torch
    from diffusers import HunyuanVideo15ImageToVideoPipeline
    from diffusers.utils import export_to_video, load_image

    dtype = torch.bfloat16 if args.torch_dtype == "bfloat16" else torch.float16
    pipe = HunyuanVideo15ImageToVideoPipeline.from_pretrained(str(args.video_model_id), torch_dtype=dtype)
    pipe.vae.enable_tiling()
    if args.sequential_cpu_offload:
        pipe.enable_sequential_cpu_offload()
        offload = "sequential_cpu"
    else:
        pipe.enable_model_cpu_offload()
        offload = "model_cpu"

    for style_index, style in enumerate(args.styles):
        spec = STYLE_SPECS[style]
        for shot_index, shot in enumerate(shots):
            still_path = _still_path(args.output_dir, style, shot)
            if not still_path.exists():
                raise FileNotFoundError(still_path)
            video_path = _video_path(args.output_dir, style, shot)
            if video_path.exists() and not args.overwrite:
                print(f"skip video {video_path}", flush=True)
                continue
            prepared_path = args.output_dir / "prepared_first_frames" / f"{style}_{shot.id}_first_frame.png"
            _prepare_image(still_path, prepared_path, width=args.video_width, height=args.video_height)
            seed = args.seed + style_index * 100000 + shot_index * 9973 + 17
            prompt = _build_video_prompt(spec, shot)
            generator = torch.Generator(device=args.device).manual_seed(seed)
            result = pipe(
                image=load_image(str(prepared_path)),
                prompt=prompt,
                negative_prompt=_negative_prompt(spec, shot),
                num_frames=args.num_frames,
                num_inference_steps=args.video_steps,
                generator=generator,
            )
            export_to_video(result.frames[0], str(video_path), fps=args.fps)
            _write_json(
                video_path.with_suffix(".json"),
                {
                    "style": style,
                    "shot_id": shot.id,
                    "title": shot.title,
                    "subtitle": shot.subtitle,
                    "seed": seed,
                    "source_image": str(still_path),
                    "prepared_image": str(prepared_path),
                    "prompt": prompt,
                    "negative_prompt": _negative_prompt(spec, shot),
                    "model_id": str(args.video_model_id),
                    "fps": args.fps,
                    "num_frames": args.num_frames,
                    "steps": args.video_steps,
                    "offload": offload,
                },
            )
            print(video_path, flush=True)


def _concat_videos(args: argparse.Namespace, shots: list[Shot]) -> None:
    for style in args.styles:
        list_path = args.output_dir / "final" / f"{style}_concat_list.txt"
        lines = []
        for shot in shots:
            path = _video_path(args.output_dir, style, shot).resolve()
            if not path.exists():
                raise FileNotFoundError(path)
            lines.append(f"file '{path}'")
        list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        raw_path = args.output_dir / "final" / f"{ACTIVE_OUTPUT_SLUG}_{style}_raw.mp4"
        _run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(list_path), "-c", "copy", str(raw_path)])
        subtitle_path = args.output_dir / "final" / f"{ACTIVE_OUTPUT_SLUG}_{style}.ass"
        _write_subtitles(subtitle_path, shots, fps=args.fps, num_frames=args.num_frames)
        final_path = args.output_dir / "final" / f"{ACTIVE_OUTPUT_SLUG}_{style}.mp4"
        _run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(raw_path),
                "-vf",
                f"ass={subtitle_path}",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                "-preset",
                "veryfast",
                str(final_path),
            ]
        )
        print(final_path, flush=True)


def _make_previews(args: argparse.Namespace, shots: list[Shot]) -> None:
    preview_dir = args.output_dir / "preview_frames"
    selected = [shots[0], shots[len(shots) // 3], shots[(len(shots) * 2) // 3], shots[-1]]
    for style in args.styles:
        for shot in selected:
            video_path = _video_path(args.output_dir, style, shot)
            frame_path = preview_dir / f"{style}_{shot.id}_mid.jpg"
            _run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(video_path), "-vf", "select=eq(n\\,24)", "-frames:v", "1", str(frame_path)])
    for shot in selected:
        inputs: list[str] = []
        for style in args.styles:
            inputs.extend(["-i", str(preview_dir / f"{style}_{shot.id}_mid.jpg")])
        filter_parts = []
        labels = []
        for i, style in enumerate(args.styles):
            label = STYLE_SPECS[style]["label"]
            out = chr(ord("a") + i)
            filter_parts.append(
                f"[{i}:v]scale=408:240,drawtext=text='{label}':x=12:y=12:fontsize=20:"
                f"fontcolor=white:box=1:boxcolor=black@0.45[{out}]"
            )
            labels.append(f"[{out}]")
        filter_parts.append("".join(labels) + "xstack=inputs=4:layout=0_0|408_0|816_0|1224_0[out]")
        output = args.output_dir / f"preview_{shot.id}_{shot.title}.jpg"
        _run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *inputs, "-filter_complex", ";".join(filter_parts), "-map", "[out]", str(output)])
        print(output, flush=True)


def _write_manifest(args: argparse.Namespace, shots: list[Shot]) -> None:
    _write_json(
        args.output_dir / "manifest.json",
        {
            "plan": str(args.plan),
            "slug": ACTIVE_OUTPUT_SLUG,
            "styles": args.styles,
            "shot_count": len(shots),
            "per_shot_seconds": args.num_frames / args.fps,
            "estimated_duration_seconds": len(shots) * args.num_frames / args.fps,
            "image_model": args.image_model,
            "image_model_dir": str(args.image_model_dir),
            "video_model_id": str(args.video_model_id),
            "shots": [shot.__dict__ for shot in shots],
        },
    )


def _build_still_prompt(spec: dict[str, str], shot: Shot) -> str:
    cast_lock = _cast_lock(shot)
    return f"{spec['still_prefix']}. {cast_lock}. Story beat: {shot.still}. {COMMON_STILL_SUFFIX}"


def _build_video_prompt(spec: dict[str, str], shot: Shot) -> str:
    cast_lock = _cast_lock(shot)
    return f"{spec['video_prefix']}. {cast_lock}. Story beat: {shot.motion}. {COMMON_VIDEO_SUFFIX}"


def _cast_lock(shot: Shot) -> str:
    descriptions = [ACTIVE_CAST_DESCRIPTIONS[name] for name in shot.cast if name in ACTIVE_CAST_DESCRIPTIONS]
    if not descriptions:
        return "No named main character should dominate the frame; use only anonymous background figures if the scene requires them"
    names = ", ".join(shot.cast)
    return (
        f"Visible named cast for this shot only: {names}. "
        + " ".join(descriptions)
        + " Do not show any other named main characters in this shot unless the story beat explicitly says they are present."
    )


def _negative_prompt(spec: dict[str, str], shot: Shot) -> str:
    if ACTIVE_HAS_CUSTOM_CAST:
        return spec["negative"]
    exclusions = []
    if "woman" not in shot.cast:
        exclusions.extend(["shop woman", "adult woman in red jacket", "green dress woman", "heavy makeup woman"])
    if "jiang" not in shot.cast:
        exclusions.extend(["tall pale teenage boy", "male student in white shirt", "Jiang Zhihan"])
    if "guyu" not in shot.cast:
        exclusions.extend(["second schoolgirl", "female friend beside her", "extra girl"])
    return ", ".join([spec["negative"], *exclusions])


def _write_subtitles(path: Path, shots: list[Shot], *, fps: int, num_frames: int) -> None:
    shot_seconds = num_frames / fps
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 816",
        "PlayResY: 480",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Default,Noto Sans CJK SC,24,&H00FFFFFF,&H000000FF,&HCC000000,&H7A000000,0,0,0,0,100,100,0,0,1,2,0,2,36,36,30,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for index, shot in enumerate(shots):
        start = index * shot_seconds
        end = start + shot_seconds - 0.08
        text = shot.subtitle.replace(",", "，").replace("\n", "\\N")
        lines.append(f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},Default,,0,0,0,,{text}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _ass_time(seconds: float) -> str:
    centiseconds = int(round(seconds * 100))
    hours, rem = divmod(centiseconds, 360000)
    minutes, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def _prepare_image(source_path: Path, output_path: Path, *, width: int, height: int) -> None:
    image = Image.open(source_path).convert("RGB")
    image = ImageOps.fit(image, (width, height), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    image.save(output_path)


def _still_path(output_dir: Path, style: str, shot: Shot) -> Path:
    return output_dir / "stills" / f"{style}_{shot.id}_{shot.title}.png"


def _video_path(output_dir: Path, style: str, shot: Shot) -> Path:
    return output_dir / "videos" / f"{style}_{shot.id}_{shot.title}.mp4"


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def _torch_dtype(torch: Any, dtype_name: str) -> Any:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype_name]


if __name__ == "__main__":
    main()
