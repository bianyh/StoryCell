from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a single StoryCell scene still with a local image model")
    parser.add_argument("--model", choices=["qwen-image", "z-image"], required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=576)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance-scale", type=float, default=0.0)
    parser.add_argument("--true-cfg-scale", type=float, default=4.5)
    parser.add_argument("--seed", type=int, default=20260612)
    parser.add_argument("--torch-dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    import torch

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.torch_dtype]

    if args.model == "qwen-image":
        from diffusers import QwenImagePipeline

        pipe = QwenImagePipeline.from_pretrained(str(args.model_dir), torch_dtype=dtype)
    else:
        from diffusers import ZImagePipeline

        pipe = ZImagePipeline.from_pretrained(str(args.model_dir), torch_dtype=dtype)

    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    if hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda" if torch.cuda.is_available() else "cpu")

    generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(args.seed)
    kwargs = {
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "width": args.width,
        "height": args.height,
        "num_inference_steps": args.steps,
        "generator": generator,
    }
    if args.model == "qwen-image":
        kwargs["true_cfg_scale"] = args.true_cfg_scale
    else:
        kwargs["guidance_scale"] = args.guidance_scale

    result = pipe(**kwargs)
    image = result.images[0]
    image.convert("RGB").save(args.output)

    manifest_path = args.output.with_suffix(".json")
    manifest_path.write_text(
        json.dumps(
            {
                "model": args.model,
                "model_dir": str(args.model_dir),
                "output": str(args.output),
                "prompt": args.prompt,
                "negative_prompt": args.negative_prompt,
                "width": args.width,
                "height": args.height,
                "steps": args.steps,
                "seed": args.seed,
                "true_cfg_scale": args.true_cfg_scale if args.model == "qwen-image" else None,
                "guidance_scale": args.guidance_scale if args.model == "z-image" else None,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(args.output, flush=True)
    print(manifest_path, flush=True)


if __name__ == "__main__":
    main()
