from __future__ import annotations

import argparse
import json
from pathlib import Path


LUOHUAN_BASE = (
    "洛欢, teenage Chinese high-school girl, fair skin, clean youthful face, "
    "long dark hair slightly damp from rain, bright but tired eyes, slim build, "
    "white school blouse, dark school trousers, schoolbag, subtle orange lollipop prop, "
    "restrained youth drama expression, elegant casting reference"
)


STYLE_PROMPTS = {
    "japanese": (
        "high-end Japanese anime character design, premium 2D anime key visual, delicate clean line art, "
        "large expressive but restrained anime eyes, soft rainy school afternoon atmosphere, "
        "Japanese animation studio quality, elegant cel shading, detailed hair strands, cinematic anime lighting"
    ),
    "cyberpunk": (
        "cinematic cyberpunk school drama reinterpretation, neon blue and magenta rainy city reflections, transparent umbrella, "
        "subtle futuristic school uniform details, holographic city glow, realistic live-action actor, premium sci-fi drama mood"
    ),
    "guofeng": (
        "Chinese guofeng character design, modern schoolgirl blended with traditional Chinese aesthetics, "
        "white walls and black roof tiles, misty Jiangnan rain, ink-wash landscape atmosphere, bamboo shadows, "
        "subtle hanfu-inspired collar, embroidered cloud patterns on schoolwear, jade hairpin, red tassel detail, "
        "elegant restrained Chinese costume-drama color harmony"
    ),
    "realistic": (
        "photorealistic modern Chinese youth TV drama casting reference, natural skin texture, real camera optics, "
        "rainy school afternoon mood, believable teenage actor, no stylization"
    ),
}


NEGATIVE_PROMPT = (
    "anime, manga, cartoon, illustration, 3d render, plastic skin, doll, over-smoothed face, "
    "low quality, blurry, distorted face, deformed hands, extra fingers, missing fingers, "
    "extra person, duplicate person, adult woman, childlike toddler, heavy makeup, watermark, text, logo, subtitles"
)

STYLE_NEGATIVE_PROMPTS = {
    "japanese": (
        "photorealistic, live action, real actor, 3d render, plastic skin, doll, low quality, blurry, "
        "distorted face, deformed hands, extra fingers, missing fingers, extra person, duplicate person, "
        "adult woman, toddler, heavy makeup, watermark, text, logo, subtitles"
    ),
    "guofeng": (
        "Japanese kimono, Korean hanbok, western fantasy, cyberpunk neon, sci-fi armor, modern office, "
        "anime chibi, low quality, blurry, distorted face, deformed hands, extra fingers, missing fingers, "
        "extra person, duplicate person, heavy makeup, watermark, text, logo, subtitles"
    ),
}

STYLE_OUTPUT_TYPES = {
    "japanese": "clean production-quality Japanese anime character concept artwork",
    "guofeng": "clean production-quality Chinese guofeng character concept artwork",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate StoryCell character concept images with open image models")
    parser.add_argument("--model", choices=["z-image", "qwen-image"], required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--styles", nargs="+", choices=sorted(STYLE_PROMPTS), default=sorted(STYLE_PROMPTS))
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--guidance-scale", type=float, default=0.0)
    parser.add_argument("--true-cfg-scale", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=20260612)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import torch

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.torch_dtype]

    if args.model == "z-image":
        from diffusers import ZImagePipeline

        pipe = ZImagePipeline.from_pretrained(str(args.model_dir), torch_dtype=dtype)
    else:
        from diffusers import QwenImagePipeline

        pipe = QwenImagePipeline.from_pretrained(str(args.model_dir), torch_dtype=dtype)

    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    if hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(args.device)

    manifest = {
        "model": args.model,
        "model_dir": str(args.model_dir),
        "character": "洛欢",
        "outputs": [],
    }
    for index, style in enumerate(args.styles):
        prompt = (
            f"{LUOHUAN_BASE}. {STYLE_PROMPTS[style]}. "
            "Single character only, three-quarter full-body portrait, standing pose, face clearly visible, "
            f"{STYLE_OUTPUT_TYPES.get(style, 'clean production-quality character concept photo')}, neutral simple background, no text."
        )
        generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(args.seed + index * 9973)
        kwargs = {
            "prompt": prompt,
            "negative_prompt": STYLE_NEGATIVE_PROMPTS.get(style, NEGATIVE_PROMPT),
            "width": args.width,
            "height": args.height,
            "num_inference_steps": args.steps,
            "generator": generator,
        }
        if args.model == "qwen-image":
            kwargs["true_cfg_scale"] = args.true_cfg_scale
        elif args.guidance_scale is not None:
            kwargs["guidance_scale"] = args.guidance_scale
        result = pipe(**kwargs)
        image = result.images[0]
        output_path = args.output_dir / f"luohuan_{args.model}_{style}.png"
        image.save(output_path)
        manifest["outputs"].append(
            {
                "style": style,
                "path": str(output_path),
                "prompt": prompt,
                "negative_prompt": STYLE_NEGATIVE_PROMPTS.get(style, NEGATIVE_PROMPT),
                "seed": args.seed + index * 9973,
                "width": args.width,
                "height": args.height,
                "steps": args.steps,
                "guidance_scale": args.guidance_scale,
                "true_cfg_scale": args.true_cfg_scale if args.model == "qwen-image" else None,
            }
        )
        print(output_path, flush=True)

    manifest_path = args.output_dir / f"luohuan_{args.model}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(manifest_path, flush=True)


if __name__ == "__main__":
    main()
