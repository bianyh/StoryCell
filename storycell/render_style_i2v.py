from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps


STYLE_PROMPTS = {
    "japanese": (
        "high-end Japanese anime short drama shot of Luo Huan in rainy school afternoon, "
        "subtle breathing, wet hair gently moving, lollipop near lips, delicate blinking, "
        "soft rain streaks, cinematic anime lighting, preserve the exact character design and face"
    ),
    "guofeng": (
        "Chinese guofeng youth drama short shot of Luo Huan in Jiangnan rain, white walls and black tiles, bamboo shadows, "
        "jade hairpin and red tassel gently moving, subtle breathing and blinking, elegant restrained Chinese atmosphere, "
        "preserve the exact character identity and outfit"
    ),
    "cyberpunk": (
        "cinematic cyberpunk school drama short shot of Luo Huan under neon rain, transparent umbrella shimmering, "
        "blue and magenta reflections ripple on wet street, subtle breathing and blinking, slight hair movement, "
        "preserve the exact face, uniform, umbrella, and lollipop"
    ),
    "realistic": (
        "photorealistic modern Chinese youth TV drama short shot of Luo Huan standing in the rain, "
        "subtle breathing, natural blink, wet hair moving slightly, lollipop held near her chest, "
        "real camera optics, restrained performance, preserve the exact actor face and school uniform"
    ),
}

NEGATIVE_PROMPTS = {
    "japanese": (
        "live action, photorealistic, 3d render, plastic, extra person, duplicate character, face change, outfit change, "
        "deformed hands, extra fingers, text, watermark, subtitles, camera UI, jump cut, heavy motion blur"
    ),
    "guofeng": (
        "Japanese kimono, Korean hanbok, cyberpunk neon, sci-fi armor, extra person, duplicate character, face change, outfit change, "
        "deformed hands, extra fingers, text, watermark, subtitles, camera UI, jump cut, heavy motion blur"
    ),
    "cyberpunk": (
        "anime, cartoon, guofeng costume, ancient costume, extra person, duplicate character, face change, outfit change, "
        "deformed hands, extra fingers, text, watermark, subtitles, camera UI, jump cut, heavy motion blur"
    ),
    "realistic": (
        "anime, manga, cartoon, illustration, 3d render, plastic skin, extra person, duplicate character, face change, outfit change, "
        "deformed hands, extra fingers, text, watermark, subtitles, camera UI, jump cut, heavy motion blur"
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render short Hunyuan I2V clips from generated character stills")
    parser.add_argument("--model-id", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image", action="append", nargs=2, metavar=("STYLE", "PATH"), required=True)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--num-frames", type=int, default=17)
    parser.add_argument("--num-inference-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260613)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--torch-dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--sequential-cpu-offload", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prepared_dir = args.output_dir / "prepared_first_frames"
    clips_dir = args.output_dir / "clips"
    prepared_dir.mkdir(parents=True, exist_ok=True)
    clips_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from diffusers import HunyuanVideo15ImageToVideoPipeline
    from diffusers.utils import export_to_video, load_image

    dtype = torch.bfloat16 if args.torch_dtype == "bfloat16" else torch.float16
    pipe = HunyuanVideo15ImageToVideoPipeline.from_pretrained(str(args.model_id), torch_dtype=dtype)
    pipe.vae.enable_tiling()
    if args.sequential_cpu_offload:
        pipe.enable_sequential_cpu_offload()
        offload = "sequential_cpu"
    else:
        pipe.enable_model_cpu_offload()
        offload = "model_cpu"

    manifest = {
        "model_id": str(args.model_id),
        "output_dir": str(args.output_dir),
        "offload": offload,
        "width": args.width,
        "height": args.height,
        "fps": args.fps,
        "num_frames": args.num_frames,
        "num_inference_steps": args.num_inference_steps,
        "items": [],
    }
    for index, (style, image_path_value) in enumerate(args.image):
        if style not in STYLE_PROMPTS:
            raise ValueError(f"Unknown style: {style}")
        source_path = Path(image_path_value)
        if not source_path.exists():
            raise FileNotFoundError(source_path)
        prepared_path = prepared_dir / f"luohuan_{style}_first_frame.png"
        _prepare_image(source_path, prepared_path, width=args.width, height=args.height)
        prompt = STYLE_PROMPTS[style]
        negative_prompt = NEGATIVE_PROMPTS[style]
        generator = torch.Generator(device=args.device).manual_seed(args.seed + index * 9973)
        result = pipe(
            image=load_image(str(prepared_path)),
            prompt=prompt,
            negative_prompt=negative_prompt,
            generator=generator,
            num_frames=args.num_frames,
            num_inference_steps=args.num_inference_steps,
        )
        output_path = clips_dir / f"luohuan_hunyuan_{style}.mp4"
        export_to_video(result.frames[0], str(output_path), fps=args.fps)
        print(output_path, flush=True)
        manifest["items"].append(
            {
                "style": style,
                "source_image": str(source_path),
                "prepared_image": str(prepared_path),
                "video_path": str(output_path),
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "seed": args.seed + index * 9973,
            }
        )

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(manifest_path, flush=True)


def _prepare_image(source_path: Path, output_path: Path, *, width: int, height: int) -> None:
    image = Image.open(source_path).convert("RGB")
    image = ImageOps.fit(image, (width, height), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    image.save(output_path)


if __name__ == "__main__":
    main()
