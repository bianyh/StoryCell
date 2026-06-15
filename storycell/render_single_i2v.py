from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render one Hunyuan I2V clip from a still image and prompt")
    parser.add_argument("--model-id", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--num-frames", type=int, default=49)
    parser.add_argument("--num-inference-steps", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260612)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--torch-dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--sequential-cpu-offload", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prepared_path = args.output.with_name(f"{args.output.stem}_first_frame.png")
    _prepare_image(args.image, prepared_path, width=args.width, height=args.height)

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

    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    result = pipe(
        image=load_image(str(prepared_path)),
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        num_frames=args.num_frames,
        num_inference_steps=args.num_inference_steps,
        generator=generator,
    )
    export_to_video(result.frames[0], str(args.output), fps=args.fps)

    manifest_path = args.output.with_suffix(".json")
    manifest_path.write_text(
        json.dumps(
            {
                "model_id": str(args.model_id),
                "source_image": str(args.image),
                "prepared_image": str(prepared_path),
                "output": str(args.output),
                "prompt": args.prompt,
                "negative_prompt": args.negative_prompt,
                "width": args.width,
                "height": args.height,
                "fps": args.fps,
                "num_frames": args.num_frames,
                "num_inference_steps": args.num_inference_steps,
                "seed": args.seed,
                "offload": offload,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(args.output, flush=True)
    print(manifest_path, flush=True)


def _prepare_image(source_path: Path, output_path: Path, *, width: int, height: int) -> None:
    image = Image.open(source_path).convert("RGB")
    image = ImageOps.fit(image, (width, height), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    image.save(output_path)


if __name__ == "__main__":
    main()
