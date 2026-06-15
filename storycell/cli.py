from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .audio_backends import make_audio_backend
from .models import StoryPlan, read_story_plan, run_manifest_from_dict, write_json
from .novel_adapter import (
    DEFAULT_LLM_PLANNER_MODEL,
    adapt_novel,
    build_demo_novel,
    estimate_episode_budget,
    repair_adaptation_coverage,
    repair_adaptation_density,
    repair_adaptation_shot_coverage,
    with_limited_shots,
)
from .pipeline import (
    append_episode_delivery_report,
    enforce_episode_delivery_policy,
    rebuild_audio,
    rerender_shots,
    run_novel_pipeline,
    run_pipeline,
    _render_story_plan,
)
from .short_form import make_short_form_cut
from .sound_design import enhance_story_audio
from .reference_image_backends import ReferenceImageConfig, prepare_reference_images
from .semantic_review import DEFAULT_QWEN_VL_MODEL, repair_plan_from_semantic_review, run_semantic_review
from .video_backends import make_video_backend


DEFAULT_HUNYUAN_MODEL = "/mnt/data_disk/bianyuhan/video_gen/models/HunyuanVideo-1.5-Diffusers-480p_t2v_distilled"
DEFAULT_HUNYUAN_I2V_MODEL = "/mnt/data_disk/bianyuhan/video_gen/models/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled"
ADAPT_NOVEL_PROFILE_DEFAULTS: dict[str, dict[str, object]] = {
    "smoke-tv": {
        "output_dir": Path("runs/novel_tv_smoke"),
        "target_format": "tv",
        "video_backend": "tv-animatic",
        "audio_backend": "tone",
        "width": 848,
        "height": 480,
        "episode_budget": "auto",
        "quality_policy": "auto",
        "delivery_policy": "warn",
    },
    "smoke-manju": {
        "output_dir": Path("runs/novel_manju_smoke"),
        "target_format": "manju",
        "video_backend": "manju",
        "audio_backend": "tone",
        "width": 720,
        "height": 1280,
        "episode_budget": "auto",
        "quality_policy": "auto",
        "delivery_policy": "warn",
    },
    "delivery-tv": {
        "output_dir": Path("runs/novel_tv_delivery"),
        "target_format": "tv",
        "video_backend": "tv-animatic",
        "audio_backend": "edge-tts",
        "width": 848,
        "height": 480,
        "episode_budget": "auto",
        "quality_policy": "auto",
        "delivery_policy": "fail",
    },
    "delivery-manju": {
        "output_dir": Path("runs/novel_manju_delivery"),
        "target_format": "manju",
        "video_backend": "manju",
        "audio_backend": "edge-tts",
        "width": 720,
        "height": 1280,
        "episode_budget": "auto",
        "quality_policy": "auto",
        "delivery_policy": "fail",
    },
}
ADAPT_NOVEL_PROFILE_FLAGS = {
    "output_dir": "--output-dir",
    "target_format": "--target-format",
    "video_backend": "--video-backend",
    "audio_backend": "--audio-backend",
    "width": "--width",
    "height": "--height",
    "episode_budget": "--episode-budget",
    "quality_policy": "--quality-policy",
    "delivery_policy": "--delivery-policy",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="StoryCell AI short drama generation pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_demo = subparsers.add_parser("run-demo", help="Generate the built-in demo short drama")
    run_demo.add_argument("--output-dir", type=Path, default=Path("runs/demo_storyboard"))
    run_demo.add_argument("--video-backend", choices=["storyboard", "hunyuan", "hunyuan-i2v"], default="storyboard")
    run_demo.add_argument("--audio-backend", choices=["ffmpeg-flite", "edge-tts", "tone"], default="ffmpeg-flite")
    _add_tts_args(run_demo)
    run_demo.add_argument("--model-id", default=DEFAULT_HUNYUAN_MODEL)
    run_demo.add_argument("--fps", type=int, default=24)
    run_demo.add_argument("--width", type=int, default=854)
    run_demo.add_argument("--height", type=int, default=480)
    run_demo.add_argument("--num-frames", type=int, default=49)
    run_demo.add_argument("--num-inference-steps", type=int, default=8)
    run_demo.add_argument("--seed", type=int, default=42)
    run_demo.add_argument("--device", default="cuda:0")
    run_demo.add_argument("--attention-backend", default=None)
    run_demo.add_argument("--sequential-cpu-offload", action="store_true")
    run_demo.add_argument(
        "--i2v-reference-style",
        choices=["auto", "cinematic", "anime", "layout"],
        default="auto",
        help="For hunyuan-i2v, choose whether reference images steer realistic TV footage, anime/manju footage, or only layout.",
    )
    run_demo.add_argument("--max-shots", type=int, default=None)
    run_demo.add_argument(
        "--direction",
        default=None,
        help="Optional user direction/script text. The current prototype records it and uses the fixed demo shot schema.",
    )

    adapt_novel = subparsers.add_parser("adapt-novel", help="Adapt novel text into a TV drama or manju episode")
    adapt_novel.add_argument("--input-file", type=Path, default=None, help="Novel text file to adapt")
    adapt_novel.add_argument("--text", default=None, help="Novel text to adapt")
    adapt_novel.add_argument(
        "--profile",
        choices=["custom", "smoke-tv", "smoke-manju", "delivery-tv", "delivery-manju"],
        default="custom",
        help=(
            "Convenience profile for common workflows. delivery-* selects spoken audio and strict "
            "episode_delivery gating; explicit CLI flags override profile defaults."
        ),
    )
    adapt_novel.add_argument("--output-dir", type=Path, default=Path("runs/novel_manju"))
    adapt_novel.add_argument("--target-format", choices=["manju", "tv"], default="manju")
    adapt_novel.add_argument("--video-backend", choices=["manju", "tv-animatic", "hunyuan", "hunyuan-i2v", "storyboard"], default="manju")
    adapt_novel.add_argument("--audio-backend", choices=["ffmpeg-flite", "edge-tts", "tone"], default="tone")
    _add_tts_args(adapt_novel)
    adapt_novel.add_argument(
        "--model-id",
        default=None,
        help="Model path for hunyuan/hunyuan-i2v. Defaults to the matching local HunyuanVideo model.",
    )
    adapt_novel.add_argument("--fps", type=int, default=24)
    adapt_novel.add_argument("--width", type=int, default=720)
    adapt_novel.add_argument("--height", type=int, default=1280)
    adapt_novel.add_argument("--num-frames", type=int, default=49)
    adapt_novel.add_argument("--num-inference-steps", type=int, default=8)
    adapt_novel.add_argument("--seed", type=int, default=42)
    adapt_novel.add_argument("--device", default="cuda:0")
    adapt_novel.add_argument("--attention-backend", default=None)
    adapt_novel.add_argument("--sequential-cpu-offload", action="store_true")
    adapt_novel.add_argument(
        "--i2v-reference-style",
        choices=["auto", "cinematic", "anime", "layout"],
        default="auto",
        help="For hunyuan-i2v, auto uses cinematic for TV and anime for manju; layout keeps the older composition-only control.",
    )
    adapt_novel.add_argument(
        "--concept-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory with external character concept images. "
            "Image filenames or character_manifest.json entries are matched to character names."
        ),
    )
    adapt_novel.add_argument("--max-scenes", type=int, default=4)
    adapt_novel.add_argument("--shots-per-scene", type=int, default=4)
    adapt_novel.add_argument(
        "--episode-budget",
        choices=["manual", "auto"],
        default="manual",
        help=(
            "manual uses --max-scenes/--shots-per-scene directly. auto estimates them from "
            "paragraph and sentence count, while explicit numeric flags still override the estimate."
        ),
    )
    adapt_novel.add_argument("--max-shots", type=int, default=None)
    adapt_novel.add_argument("--planner-backend", choices=["rules", "llm"], default="rules")
    adapt_novel.add_argument("--planner-model", default=DEFAULT_LLM_PLANNER_MODEL)
    adapt_novel.add_argument("--planner-device", choices=["cpu", "cuda", "auto"], default="cpu")
    adapt_novel.add_argument(
        "--quality-policy",
        choices=["warn", "auto", "fail"],
        default="auto",
        help=(
            "Novel adaptation quality behavior before rendering: warn writes the report only, "
            "auto repairs conservative issues and blocks remaining errors, fail also blocks warnings."
        ),
    )
    adapt_novel.add_argument(
        "--strict-llm",
        action="store_true",
        help="Fail instead of falling back to the rules planner when the LLM planner output cannot be parsed.",
    )
    adapt_novel.add_argument(
        "--semantic-quality-loop",
        choices=["off", "qwen-vl"],
        default="off",
        help=(
            "After rendering, run VLM semantic review against the novel-derived shot plan and automatically "
            "repair/rerender selected shots until the run is ready or the iteration limit is reached."
        ),
    )
    adapt_novel.add_argument(
        "--semantic-max-iterations",
        type=int,
        default=2,
        help="Maximum semantic repair/rerender iterations for --semantic-quality-loop qwen-vl.",
    )
    adapt_novel.add_argument(
        "--semantic-loop-policy",
        choices=["warn", "fail"],
        default="warn",
        help="When the semantic quality loop finishes unready, warn by default or fail the command.",
    )
    adapt_novel.add_argument("--semantic-model-id", default=DEFAULT_QWEN_VL_MODEL, help="Local Qwen2.5-VL model path")
    adapt_novel.add_argument("--semantic-device-map", default="auto", help="Transformers device_map for semantic Qwen-VL review")
    adapt_novel.add_argument("--semantic-attention-backend", default=None, help="Optional semantic Qwen-VL attention implementation")
    adapt_novel.add_argument(
        "--semantic-max-pixels",
        type=int,
        default=604800,
        help="Max pixels per reviewed semantic frame for Qwen-VL.",
    )
    adapt_novel.add_argument(
        "--semantic-max-new-tokens",
        type=int,
        default=512,
        help="Maximum Qwen-VL response tokens per shot during the semantic quality loop.",
    )
    adapt_novel.add_argument(
        "--semantic-rerender-audio",
        action="store_true",
        help="Regenerate audio during semantic-loop rerenders. By default existing per-shot audio is reused.",
    )
    adapt_novel.add_argument(
        "--delivery-policy",
        choices=["warn", "fail"],
        default="warn",
        help=(
            "After rendering and optional semantic review, write quality_report.json.episode_delivery. "
            "Use fail to exit non-zero when the episode is not ready for delivery."
        ),
    )

    prepare_refs = subparsers.add_parser(
        "prepare-references",
        help="Generate prompt-only or diffusers image references for a novel/run before Hunyuan-I2V",
    )
    prepare_refs.add_argument("--run-dir", type=Path, default=None, help="Existing StoryCell run directory with plan.json")
    prepare_refs.add_argument("--input-file", type=Path, default=None, help="Novel text file to adapt when --run-dir is not used")
    prepare_refs.add_argument("--text", default=None, help="Novel text to adapt when --run-dir is not used")
    prepare_refs.add_argument("--output-dir", type=Path, default=Path("runs/reference_concepts"))
    prepare_refs.add_argument("--target-format", choices=["manju", "tv"], default="tv")
    prepare_refs.add_argument("--style", choices=["cinematic", "anime"], default="cinematic")
    prepare_refs.add_argument("--reference-backend", choices=["prompt-only", "diffusers", "composite-img2img"], default="prompt-only")
    prepare_refs.add_argument(
        "--reference-model-id",
        default=None,
        help="Local diffusers text-to-image model directory or repo id.",
    )
    prepare_refs.add_argument(
        "--reference-model-file",
        type=Path,
        default=None,
        help="Local single-file SDXL checkpoint such as a .safetensors file.",
    )
    prepare_refs.add_argument(
        "--reference-config-dir",
        type=Path,
        default=None,
        help="Local diffusers config directory for single-file SDXL checkpoints.",
    )
    prepare_refs.add_argument(
        "--reuse-reference-dir",
        type=Path,
        default=None,
        help=(
            "For composite-img2img, reuse matching characters/ and scenes/ images from an existing reference directory "
            "and only regenerate missing assets plus shot references."
        ),
    )
    prepare_refs.add_argument("--width", type=int, default=None)
    prepare_refs.add_argument("--height", type=int, default=None)
    prepare_refs.add_argument("--steps", type=int, default=28)
    prepare_refs.add_argument("--guidance-scale", type=float, default=5.5)
    prepare_refs.add_argument(
        "--img2img-strength",
        type=float,
        default=0.26,
        help=(
            "For --reference-backend composite-img2img, how strongly SDXL refines the composited shot layout. "
            "Lower values preserve generated character references; higher values blend the image more aggressively."
        ),
    )
    prepare_refs.add_argument("--seed", type=int, default=42)
    prepare_refs.add_argument("--device", default="cuda:0")
    prepare_refs.add_argument("--torch-dtype", choices=["float16", "fp16", "bfloat16", "bf16", "float32", "fp32"], default="bfloat16")
    prepare_refs.add_argument("--no-cpu-offload", action="store_true")
    prepare_refs.add_argument("--max-scenes", type=int, default=4)
    prepare_refs.add_argument("--shots-per-scene", type=int, default=4)
    prepare_refs.add_argument(
        "--episode-budget",
        choices=["manual", "auto"],
        default="manual",
        help="When adapting text, auto estimates scene/shot budget from source length.",
    )
    prepare_refs.add_argument("--max-shots", type=int, default=None)
    prepare_refs.add_argument("--planner-backend", choices=["rules", "llm"], default="rules")
    prepare_refs.add_argument("--planner-model", default=DEFAULT_LLM_PLANNER_MODEL)
    prepare_refs.add_argument("--planner-device", choices=["cpu", "cuda", "auto"], default="cpu")
    prepare_refs.add_argument("--strict-llm", action="store_true")

    render_plan = subparsers.add_parser(
        "render-plan",
        help="Render an explicit StoryPlan JSON without running novel adaptation",
    )
    render_plan.add_argument("--plan-file", type=Path, required=True, help="StoryPlan JSON to render")
    render_plan.add_argument("--output-dir", type=Path, required=True, help="Output run directory")
    render_plan.add_argument(
        "--shot-id",
        action="append",
        default=[],
        help="Optional shot id to render from the plan. Can be repeated; plan order is preserved.",
    )
    render_plan.add_argument("--video-backend", choices=["manju", "tv-animatic", "hunyuan", "hunyuan-i2v", "storyboard"], default="hunyuan")
    render_plan.add_argument("--audio-backend", choices=["ffmpeg-flite", "edge-tts", "tone"], default="tone")
    _add_tts_args(render_plan)
    render_plan.add_argument(
        "--model-id",
        default=None,
        help="Model path for hunyuan/hunyuan-i2v. Defaults to the matching local HunyuanVideo model.",
    )
    render_plan.add_argument("--fps", type=int, default=24)
    render_plan.add_argument("--width", type=int, default=848)
    render_plan.add_argument("--height", type=int, default=480)
    render_plan.add_argument("--num-frames", type=int, default=49)
    render_plan.add_argument("--num-inference-steps", type=int, default=8)
    render_plan.add_argument("--seed", type=int, default=42)
    render_plan.add_argument("--device", default="cuda:0")
    render_plan.add_argument("--attention-backend", default=None)
    render_plan.add_argument("--sequential-cpu-offload", action="store_true")
    render_plan.add_argument(
        "--i2v-reference-style",
        choices=["auto", "cinematic", "anime", "layout"],
        default="cinematic",
        help="For hunyuan-i2v, choose cinematic/anime/layout reference guidance.",
    )
    render_plan.add_argument("--concept-dir", type=Path, default=None)

    rerender = subparsers.add_parser(
        "rerender-shots",
        help="Rerender selected shots from an existing run and rebuild final/review artifacts",
    )
    rerender.add_argument("--run-dir", type=Path, required=True, help="Existing StoryCell run directory")
    rerender.add_argument("--shot-id", action="append", default=[], help="Shot id to rerender. Can be repeated.")
    rerender.add_argument(
        "--from-continuity-review",
        action="store_true",
        help="Rerender shots implicated by review/warning transitions in review/continuity_manifest.json.",
    )
    rerender.add_argument(
        "--from-all-reports",
        action="store_true",
        help=(
            "Rerender directly repairable shots from review/regeneration_plan.json, including continuity, "
            "source-artifact, visual-fidelity, and semantic-fidelity issues."
        ),
    )
    rerender.add_argument(
        "--include-plan-repair-shots",
        action="store_true",
        help=(
            "When using --from-all-reports, also rerender shots marked as needing shot-plan repair first. "
            "By default those are reported but skipped because rerendering the same plan is unlikely to fix them."
        ),
    )
    rerender.add_argument(
        "--transition-scope",
        choices=["to-shot", "both"],
        default="to-shot",
        help="When using --from-continuity-review, rerender only the incoming shot or both shots in the transition.",
    )
    rerender.add_argument(
        "--video-backend",
        choices=["manju", "tv-animatic", "hunyuan", "hunyuan-i2v", "storyboard"],
        default=None,
        help="Defaults to the backend recorded in the existing run manifest.",
    )
    rerender.add_argument(
        "--audio-backend",
        choices=["ffmpeg-flite", "edge-tts", "tone"],
        default=None,
        help="Defaults to the audio backend recorded in the existing run manifest.",
    )
    _add_tts_args(rerender)
    rerender.add_argument("--model-id", default=None)
    rerender.add_argument("--fps", type=int, default=None)
    rerender.add_argument("--width", type=int, default=None)
    rerender.add_argument("--height", type=int, default=None)
    rerender.add_argument("--num-frames", type=int, default=49)
    rerender.add_argument("--num-inference-steps", type=int, default=8)
    rerender.add_argument("--seed", type=int, default=42)
    rerender.add_argument("--device", default="cuda:0")
    rerender.add_argument("--attention-backend", default=None)
    rerender.add_argument("--sequential-cpu-offload", action="store_true")
    rerender.add_argument(
        "--i2v-reference-style",
        choices=["auto", "cinematic", "anime", "layout"],
        default="auto",
        help="For hunyuan-i2v rerenders, choose cinematic/anime/layout reference guidance.",
    )
    rerender.add_argument("--concept-dir", type=Path, default=None)
    rerender.add_argument(
        "--reuse-audio",
        action="store_true",
        help="Reuse existing per-shot WAV files for rerendered shots and only remux video.",
    )

    rebuild_audio_parser = subparsers.add_parser(
        "rebuild-audio",
        help="Regenerate per-shot audio for an existing run, reuse videos, and rebuild final/review artifacts",
    )
    rebuild_audio_parser.add_argument("--run-dir", type=Path, required=True, help="Existing StoryCell run directory")
    rebuild_audio_parser.add_argument("--shot-id", action="append", default=[], help="Shot id to regenerate audio for. Can be repeated. Defaults to all shots.")
    rebuild_audio_parser.add_argument(
        "--audio-backend",
        choices=["ffmpeg-flite", "edge-tts", "tone"],
        default=None,
        help="Defaults to the audio backend recorded in the existing run manifest.",
    )
    _add_tts_args(rebuild_audio_parser)
    rebuild_audio_parser.add_argument(
        "--delivery-policy",
        choices=["warn", "fail"],
        default="warn",
        help="After rebuilding audio, fail if quality_report.json.episode_delivery is not ready.",
    )

    enhance_audio = subparsers.add_parser(
        "enhance-audio",
        help="Mix a quiet short-drama ambience/music bed under an existing final video",
    )
    enhance_audio.add_argument("--run-dir", type=Path, required=True, help="Existing StoryCell run directory")
    enhance_audio.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Output MP4 path. Defaults to final/final_video_rich_audio.mp4 inside the run directory.",
    )
    enhance_audio.add_argument("--bed-volume", type=float, default=0.72, help="Volume multiplier for generated ambience/music bed")
    enhance_audio.add_argument("--voice-volume", type=float, default=1.0, help="Volume multiplier for original voice track")

    make_short = subparsers.add_parser(
        "make-short",
        help="Create a retention-focused short-form cut from an existing rendered story",
    )
    make_short.add_argument("--run-dir", type=Path, required=True, help="Existing StoryCell run directory")
    make_short.add_argument(
        "--source-video-path",
        type=Path,
        default=None,
        help="Source MP4 to cut. Defaults to final/final_video_rich_audio.mp4, then final_video.mp4.",
    )
    make_short.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Output MP4 path. Defaults to review/short_reveal_hook_rich_audio.mp4 inside the run directory.",
    )
    make_short.add_argument(
        "--max-duration-seconds",
        type=float,
        default=145.0,
        help="Approximate maximum duration for the short-form cut.",
    )
    make_short.add_argument(
        "--profile",
        choices=["reveal-hook"],
        default="reveal-hook",
        help="Selection profile for the short-form cut.",
    )

    semantic_review = subparsers.add_parser(
        "semantic-review",
        help="Review rendered shot frames against the novel-derived shot plan and merge semantic findings into the repair plan",
    )
    semantic_review.add_argument("--run-dir", type=Path, required=True, help="Existing StoryCell run directory")
    semantic_review.add_argument(
        "--backend",
        choices=["metadata", "qwen-vl"],
        default="metadata",
        help=(
            "metadata writes expected semantic targets without model inference; "
            "qwen-vl loads a local Qwen2.5-VL model and reviews first/middle/last frames."
        ),
    )
    semantic_review.add_argument("--model-id", default=DEFAULT_QWEN_VL_MODEL, help="Local Qwen2.5-VL model path")
    semantic_review.add_argument(
        "--device-map",
        default="auto",
        help="Transformers device_map for qwen-vl. Use CUDA_VISIBLE_DEVICES to target a specific GPU.",
    )
    semantic_review.add_argument("--attention-backend", default=None, help="Optional attention implementation, e.g. flash_attention_2")
    semantic_review.add_argument("--max-pixels", type=int, default=604800, help="Max pixels per reviewed frame for qwen-vl")
    semantic_review.add_argument("--max-new-tokens", type=int, default=512, help="Maximum Qwen-VL response tokens per shot")
    semantic_review.add_argument("--shot-id", action="append", default=[], help="Shot id to review. Can be repeated.")
    semantic_review.add_argument("--max-shots", type=int, default=None, help="Limit reviewed shots after --shot-id filtering")
    semantic_review.add_argument(
        "--no-merge-regeneration-plan",
        action="store_true",
        help="Write semantic_fidelity_report.json without merging semantic findings into regeneration_plan.json.",
    )

    semantic_repair = subparsers.add_parser(
        "semantic-repair-plan",
        help="Apply VLM semantic-review findings to plan.json so the next rerender explicitly prompts missing story elements",
    )
    semantic_repair.add_argument("--run-dir", type=Path, required=True, help="Existing StoryCell run directory")
    semantic_repair.add_argument(
        "--semantic-report",
        type=Path,
        default=None,
        help="Semantic report to use. Defaults to review/semantic_fidelity_report.json in the run directory.",
    )
    semantic_repair.add_argument("--shot-id", action="append", default=[], help="Shot id to repair. Can be repeated.")
    semantic_repair.add_argument("--max-repairs", type=int, default=None, help="Limit repaired shots after --shot-id filtering")
    semantic_repair.add_argument(
        "--dry-run",
        action="store_true",
        help="Write review/semantic_plan_repair_report.json without modifying plan.json.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    parsed_argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(parsed_argv)

    if args.command == "run-demo":
        video_backend = make_video_backend(
            args.video_backend,
            model_id=_default_model_for_backend(args.video_backend, args.model_id),
            fps=args.fps,
            num_frames=args.num_frames,
            num_inference_steps=args.num_inference_steps,
            seed=args.seed,
            width=args.width,
            height=args.height,
            device=args.device,
            attention_backend=args.attention_backend,
            sequential_cpu_offload=args.sequential_cpu_offload,
            i2v_reference_style=args.i2v_reference_style,
        )
        audio_backend = make_audio_backend(
            args.audio_backend,
            tts_voice=args.tts_voice,
            tts_rate=args.tts_rate,
            tts_volume=args.tts_volume,
            tts_pitch=args.tts_pitch,
        )
        manifest = run_pipeline(
            output_dir=args.output_dir,
            video_backend=video_backend,
            audio_backend=audio_backend,
            script_or_direction=args.direction,
            max_shots=args.max_shots,
        )
        print(f"[storycell] final video: {manifest.final_video_path}")
    elif args.command == "rerender-shots":
        run_manifest = _read_run_manifest(args.run_dir)
        video_backend_name = args.video_backend or run_manifest.get("backend")
        audio_backend_name = args.audio_backend or run_manifest.get("audio_backend")
        if not video_backend_name:
            raise ValueError("Could not infer video backend; pass --video-backend")
        if not audio_backend_name:
            raise ValueError("Could not infer audio backend; pass --audio-backend")
        width, height, fps = _infer_render_geometry(
            args.run_dir,
            run_manifest,
            backend_name=video_backend_name,
            width=args.width,
            height=args.height,
            fps=args.fps,
        )
        concept_dir = args.concept_dir or _infer_concept_dir(args.run_dir)
        video_backend = make_video_backend(
            video_backend_name,
            model_id=_default_model_for_backend(video_backend_name, args.model_id),
            fps=fps,
            num_frames=args.num_frames,
            num_inference_steps=args.num_inference_steps,
            seed=args.seed,
            width=width,
            height=height,
            device=args.device,
            attention_backend=args.attention_backend,
            sequential_cpu_offload=args.sequential_cpu_offload,
            concept_dir=concept_dir,
            i2v_reference_style=args.i2v_reference_style,
        )
        audio_backend = make_audio_backend(
            audio_backend_name,
            tts_voice=args.tts_voice,
            tts_rate=args.tts_rate,
            tts_volume=args.tts_volume,
            tts_pitch=args.tts_pitch,
        )
        manifest = rerender_shots(
            output_dir=args.run_dir,
            video_backend=video_backend,
            audio_backend=audio_backend,
            shot_ids=set(args.shot_id),
            from_continuity_review=args.from_continuity_review,
            from_all_reports=args.from_all_reports,
            include_plan_repair_shots=args.include_plan_repair_shots,
            transition_scope=args.transition_scope,
            rerender_audio=not args.reuse_audio,
        )
        print(f"[storycell] final video: {manifest.final_video_path}")
    elif args.command == "rebuild-audio":
        run_manifest = _read_run_manifest(args.run_dir)
        audio_backend_name = args.audio_backend or run_manifest.get("audio_backend")
        if not audio_backend_name:
            raise ValueError("Could not infer audio backend; pass --audio-backend")
        audio_backend = make_audio_backend(
            audio_backend_name,
            tts_voice=args.tts_voice,
            tts_rate=args.tts_rate,
            tts_volume=args.tts_volume,
            tts_pitch=args.tts_pitch,
        )
        manifest = rebuild_audio(
            output_dir=args.run_dir,
            audio_backend=audio_backend,
            shot_ids=set(args.shot_id) if args.shot_id else None,
        )
        delivery_report = append_episode_delivery_report(
            quality_report_path=args.run_dir / "quality_report.json",
            manifest=manifest,
        )
        if delivery_report:
            print(f"[storycell] episode delivery status: {delivery_report['status']}", flush=True)
            if not delivery_report.get("ready", False):
                print(
                    "[storycell] episode delivery blocking reasons: "
                    + json.dumps(delivery_report.get("blocking_reasons", []), ensure_ascii=False),
                    flush=True,
                )
        print(f"[storycell] final video: {manifest.final_video_path}")
        enforce_episode_delivery_policy(delivery_report, args.delivery_policy)
    elif args.command == "enhance-audio":
        result = enhance_story_audio(
            run_dir=args.run_dir,
            output_path=args.output_path,
            bed_volume=args.bed_volume,
            voice_volume=args.voice_volume,
        )
        print(f"[storycell] rich audio video: {result['output_video_path']}")
        print(f"[storycell] sound design manifest: {result['manifest_path']}")
    elif args.command == "make-short":
        result = make_short_form_cut(
            run_dir=args.run_dir,
            output_path=args.output_path,
            source_video_path=args.source_video_path,
            max_duration_seconds=args.max_duration_seconds,
            profile=args.profile,
        )
        print(f"[storycell] short-form video: {result['output_video_path']}")
        print(f"[storycell] short-form manifest: {result['manifest_path']}")
        print(f"[storycell] short-form duration: {result['duration_seconds']:.3f}s")
    elif args.command == "semantic-review":
        report = run_semantic_review(
            run_dir=args.run_dir,
            backend=args.backend,
            model_id=args.model_id,
            device_map=args.device_map,
            attn_implementation=args.attention_backend,
            max_pixels=args.max_pixels,
            max_new_tokens=args.max_new_tokens,
            shot_ids=set(args.shot_id) if args.shot_id else None,
            max_shots=args.max_shots,
            merge_regeneration_plan=not args.no_merge_regeneration_plan,
        )
        report_path = args.run_dir / "review" / "semantic_fidelity_report.json"
        print(f"[storycell] semantic review: {report_path}")
        print(f"[storycell] semantic status counts: {json.dumps(report['semantic_fidelity_status_counts'], ensure_ascii=False)}")
    elif args.command == "semantic-repair-plan":
        report = repair_plan_from_semantic_review(
            run_dir=args.run_dir,
            semantic_report_path=args.semantic_report,
            shot_ids=set(args.shot_id) if args.shot_id else None,
            max_repairs=args.max_repairs,
            dry_run=args.dry_run,
        )
        report_path = args.run_dir / "review" / "semantic_plan_repair_report.json"
        print(f"[storycell] semantic plan repair: {report_path}")
        print(f"[storycell] semantic plan repair status: {report['status']}")
        if report.get("next_command"):
            print(f"[storycell] next rerender: {report['next_command']}")
    elif args.command == "prepare-references":
        plan = _prepare_reference_plan(args, parsed_argv)
        width, height = _reference_geometry(args)
        config = ReferenceImageConfig(
            backend=args.reference_backend,
            style=args.style,
            model_id=args.reference_model_id,
            model_file=args.reference_model_file,
            config_dir=args.reference_config_dir,
            output_dir=args.output_dir,
            width=width,
            height=height,
            steps=args.steps,
            guidance_scale=args.guidance_scale,
            seed=args.seed,
            device=args.device,
            torch_dtype=args.torch_dtype,
            cpu_offload=not args.no_cpu_offload,
            max_shots=args.max_shots,
            img2img_strength=args.img2img_strength,
            reuse_reference_dir=args.reuse_reference_dir,
        )
        manifest = prepare_reference_images(plan, config)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.output_dir / "plan.json", plan)
        print(f"[storycell] reference prompts: {args.output_dir / 'reference_prompts.json'}")
        print(f"[storycell] reference manifest: {args.output_dir / 'reference_manifest.json'}")
        print(f"[storycell] reference status: {manifest['status']}")
        print(
            "[storycell] use with I2V: "
            f"--video-backend hunyuan-i2v --concept-dir {args.output_dir}",
            flush=True,
        )
    elif args.command == "render-plan":
        plan = read_story_plan(args.plan_file)
        if args.shot_id:
            selected_ids = set(args.shot_id)
            selected_shots = [shot for shot in plan.shots if shot.id in selected_ids]
            missing_ids = sorted(selected_ids - {shot.id for shot in selected_shots})
            if missing_ids:
                raise ValueError("Unknown shot id(s) for plan: " + ", ".join(missing_ids))
            plan = StoryPlan(
                title=plan.title,
                logline=plan.logline,
                script=plan.script,
                style_bible=plan.style_bible,
                characters=plan.characters,
                shots=selected_shots,
            )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        script_path = args.output_dir / "episode_script.md"
        script_path.write_text(plan.script + "\n", encoding="utf-8")
        video_backend = make_video_backend(
            args.video_backend,
            model_id=_default_model_for_backend(args.video_backend, args.model_id),
            fps=args.fps,
            num_frames=args.num_frames,
            num_inference_steps=args.num_inference_steps,
            seed=args.seed,
            width=args.width,
            height=args.height,
            device=args.device,
            attention_backend=args.attention_backend,
            sequential_cpu_offload=args.sequential_cpu_offload,
            concept_dir=args.concept_dir,
            i2v_reference_style=args.i2v_reference_style,
        )
        audio_backend = make_audio_backend(
            args.audio_backend,
            tts_voice=args.tts_voice,
            tts_rate=args.tts_rate,
            tts_volume=args.tts_volume,
            tts_pitch=args.tts_pitch,
        )
        manifest = _render_story_plan(
            output_dir=args.output_dir,
            plan=plan,
            script_path=script_path,
            video_backend=video_backend,
            audio_backend=audio_backend,
        )
        print(f"[storycell] final video: {manifest.final_video_path}")
    elif args.command == "adapt-novel":
        _apply_adapt_novel_profile(args, parsed_argv)
        novel_text = _read_novel_text(args.input_file, args.text)
        _apply_episode_budget(args, parsed_argv, novel_text)
        video_backend = make_video_backend(
            args.video_backend,
            model_id=_default_model_for_backend(args.video_backend, args.model_id),
            fps=args.fps,
            num_frames=args.num_frames,
            num_inference_steps=args.num_inference_steps,
            seed=args.seed,
            width=args.width,
            height=args.height,
            device=args.device,
            attention_backend=args.attention_backend,
            sequential_cpu_offload=args.sequential_cpu_offload,
            concept_dir=args.concept_dir,
            i2v_reference_style=args.i2v_reference_style,
        )
        audio_backend = make_audio_backend(
            args.audio_backend,
            tts_voice=args.tts_voice,
            tts_rate=args.tts_rate,
            tts_volume=args.tts_volume,
            tts_pitch=args.tts_pitch,
        )
        manifest = run_novel_pipeline(
            output_dir=args.output_dir,
            video_backend=video_backend,
            audio_backend=audio_backend,
            novel_text=novel_text,
            target_format=args.target_format,
            max_scenes=args.max_scenes,
            shots_per_scene=args.shots_per_scene,
            planner_backend=args.planner_backend,
            planner_model=args.planner_model,
            planner_device=args.planner_device,
            strict_llm=args.strict_llm,
            max_shots=args.max_shots,
            quality_policy=args.quality_policy,
        )
        if args.semantic_quality_loop != "off":
            manifest = _run_semantic_quality_loop(
                run_dir=args.output_dir,
                video_backend=video_backend,
                audio_backend=audio_backend,
                backend=args.semantic_quality_loop,
                model_id=args.semantic_model_id,
                device_map=args.semantic_device_map,
                attention_backend=args.semantic_attention_backend,
                max_pixels=args.semantic_max_pixels,
                max_new_tokens=args.semantic_max_new_tokens,
                max_iterations=args.semantic_max_iterations,
                rerender_audio=args.semantic_rerender_audio,
                policy=args.semantic_loop_policy,
        )
        delivery_report = append_episode_delivery_report(
            quality_report_path=args.output_dir / "quality_report.json",
            manifest=manifest,
            require_semantic_review=args.semantic_quality_loop != "off" or args.video_backend in {"hunyuan", "hunyuan-i2v"},
        )
        if delivery_report:
            print(f"[storycell] episode delivery status: {delivery_report['status']}", flush=True)
            if not delivery_report.get("ready", False):
                print(
                    "[storycell] episode delivery blocking reasons: "
                    + json.dumps(delivery_report.get("blocking_reasons", []), ensure_ascii=False),
                    flush=True,
                )
        print(f"[storycell] final video: {manifest.final_video_path}")
        enforce_episode_delivery_policy(delivery_report, args.delivery_policy)


def _apply_adapt_novel_profile(args: argparse.Namespace, argv: list[str]) -> None:
    profile = getattr(args, "profile", "custom")
    if profile == "custom":
        return
    profile_defaults = ADAPT_NOVEL_PROFILE_DEFAULTS[profile]
    for dest, value in profile_defaults.items():
        flag = ADAPT_NOVEL_PROFILE_FLAGS[dest]
        if _cli_option_was_provided(argv, flag):
            continue
        setattr(args, dest, value)


def _cli_option_was_provided(argv: list[str], flag: str) -> bool:
    flag_with_value = f"{flag}="
    return any(token == flag or token.startswith(flag_with_value) for token in argv)


def _apply_episode_budget(args: argparse.Namespace, argv: list[str], novel_text: str) -> None:
    if getattr(args, "episode_budget", "manual") != "auto":
        return
    budget = estimate_episode_budget(novel_text, target_format=args.target_format)
    if not _cli_option_was_provided(argv, "--max-scenes"):
        args.max_scenes = budget["max_scenes"]
    if not _cli_option_was_provided(argv, "--shots-per-scene"):
        args.shots_per_scene = budget["shots_per_scene"]
    print(
        "[storycell] episode budget: "
        f"{args.max_scenes} scene(s), {args.shots_per_scene} initial shot(s)/scene "
        f"(source_units={budget['source_unit_count']}, paragraphs={budget['paragraph_count']})",
        flush=True,
    )


def _prepare_reference_plan(args: argparse.Namespace, argv: list[str]):
    if args.run_dir is not None:
        plan_path = args.run_dir / "plan.json"
        if not plan_path.exists():
            raise FileNotFoundError(f"Missing plan for reference preparation: {plan_path}")
        return read_story_plan(plan_path)

    novel_text = _read_novel_text(args.input_file, args.text)
    _apply_episode_budget(args, argv, novel_text)
    adaptation = adapt_novel(
        novel_text,
        target_format=args.target_format,
        max_scenes=args.max_scenes,
        shots_per_scene=args.shots_per_scene,
        planner_backend=args.planner_backend,
        planner_model=args.planner_model,
        planner_device=args.planner_device,
        strict_llm=args.strict_llm,
    )
    adaptation = with_limited_shots(adaptation, args.max_shots)
    adaptation = repair_adaptation_coverage(adaptation)
    adaptation = repair_adaptation_density(adaptation, min_shots_per_scene=2)
    adaptation = repair_adaptation_shot_coverage(adaptation)
    adaptation = repair_adaptation_coverage(adaptation)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "adaptation.json", adaptation)
    (args.output_dir / "source_novel.txt").write_text(adaptation.source_text + "\n", encoding="utf-8")
    return adaptation.to_story_plan()


def _reference_geometry(args: argparse.Namespace) -> tuple[int, int]:
    if args.width is not None and args.height is not None:
        return args.width, args.height
    if args.width is not None:
        return args.width, 1280 if args.style == "anime" else 480
    if args.height is not None:
        return 720 if args.style == "anime" else 848, args.height
    if args.style == "anime" or getattr(args, "target_format", "tv") == "manju":
        return 720, 1280
    return 848, 480


def _run_semantic_quality_loop(
    *,
    run_dir: Path,
    video_backend,
    audio_backend,
    backend: str,
    model_id: str,
    device_map: str,
    attention_backend: str | None,
    max_pixels: int,
    max_new_tokens: int,
    max_iterations: int,
    rerender_audio: bool,
    policy: str,
):
    if backend != "qwen-vl":
        raise ValueError(f"Unsupported semantic quality loop backend: {backend}")
    if max_iterations < 0:
        raise ValueError("--semantic-max-iterations must be >= 0")

    print("[storycell] semantic quality loop: initial review", flush=True)
    _release_video_backend_resources(video_backend)
    report = run_semantic_review(
        run_dir=run_dir,
        backend=backend,
        model_id=model_id,
        device_map=device_map,
        attn_implementation=attention_backend,
        max_pixels=max_pixels,
        max_new_tokens=max_new_tokens,
    )
    _release_accelerator_cache()
    manifest = run_manifest_from_dict(_read_run_manifest(run_dir))
    iterations: list[dict] = []
    total_repaired_shot_ids: set[str] = set()
    total_rerendered_shot_ids: set[str] = set()

    for iteration in range(1, max_iterations + 1):
        if report.get("ready"):
            break
        problem_reports = [
            shot_report
            for shot_report in report.get("shot_reports", [])
            if shot_report.get("semantic_fidelity_status") in {"review", "warning"}
        ]
        if not problem_reports:
            iterations.append(
                {
                    "iteration": iteration,
                    "status": "stopped_no_review_or_warning_shots",
                    "semantic_fidelity_status_counts": report.get("semantic_fidelity_status_counts", {}),
                }
            )
            break

        print(
            "[storycell] semantic quality loop: repair/rerender iteration "
            f"{iteration} for {', '.join(report['shot_id'] for report in problem_reports)}",
            flush=True,
        )
        repair_report = repair_plan_from_semantic_review(run_dir=run_dir)
        repaired_shot_ids = set(repair_report.get("repaired_shot_ids", []))
        direct_shot_ids = {
            shot_report["shot_id"]
            for shot_report in problem_reports
            if shot_report.get("shot_id") and shot_report.get("can_rerender_directly", True)
        }
        rerender_shot_ids = repaired_shot_ids or direct_shot_ids
        iteration_summary = {
            "iteration": iteration,
            "input_status_counts": report.get("semantic_fidelity_status_counts", {}),
            "review_or_warning_shot_ids": [shot_report["shot_id"] for shot_report in problem_reports],
            "plan_repair_status": repair_report.get("status", ""),
            "repaired_shot_ids": sorted(repaired_shot_ids),
            "rerendered_shot_ids": sorted(rerender_shot_ids),
        }
        if not rerender_shot_ids:
            iteration_summary["status"] = "stopped_no_rerenderable_shots"
            iterations.append(iteration_summary)
            break

        manifest = rerender_shots(
            output_dir=run_dir,
            video_backend=video_backend,
            audio_backend=audio_backend,
            shot_ids=rerender_shot_ids,
            rerender_audio=rerender_audio,
        )
        total_repaired_shot_ids.update(repaired_shot_ids)
        total_rerendered_shot_ids.update(rerender_shot_ids)
        _release_video_backend_resources(video_backend)
        report = run_semantic_review(
            run_dir=run_dir,
            backend=backend,
            model_id=model_id,
            device_map=device_map,
            attn_implementation=attention_backend,
            max_pixels=max_pixels,
            max_new_tokens=max_new_tokens,
        )
        _release_accelerator_cache()
        iteration_summary["status"] = "ready" if report.get("ready") else "needs_more_work"
        iteration_summary["output_status_counts"] = report.get("semantic_fidelity_status_counts", {})
        iterations.append(iteration_summary)

    loop_report = _write_semantic_quality_loop_report(
        run_dir=run_dir,
        backend=backend,
        model_id=model_id,
        max_iterations=max_iterations,
        iterations=iterations,
        final_semantic_report=report,
        repaired_shot_ids=total_repaired_shot_ids,
        rerendered_shot_ids=total_rerendered_shot_ids,
        final_video_path=manifest.final_video_path,
    )
    counts = loop_report["final_semantic_fidelity_status_counts"]
    print(f"[storycell] semantic quality loop status: {loop_report['status']}", flush=True)
    print(f"[storycell] semantic quality loop final counts: {json.dumps(counts, ensure_ascii=False)}", flush=True)
    if not loop_report["ready"] and policy == "fail":
        raise RuntimeError(
            "Semantic quality loop finished unready: "
            f"{json.dumps(counts, ensure_ascii=False)}. "
            f"See {loop_report['manifest_path']}"
        )
    return manifest


def _write_semantic_quality_loop_report(
    *,
    run_dir: Path,
    backend: str,
    model_id: str,
    max_iterations: int,
    iterations: list[dict],
    final_semantic_report: dict,
    repaired_shot_ids: set[str],
    rerendered_shot_ids: set[str],
    final_video_path: str,
) -> dict:
    report_path = run_dir / "review" / "semantic_quality_loop_report.json"
    report = {
        "run_dir": str(run_dir),
        "manifest_path": str(report_path),
        "backend": backend,
        "model_id": model_id,
        "max_iterations": max_iterations,
        "iteration_count": len(iterations),
        "iterations": iterations,
        "ready": bool(final_semantic_report.get("ready")),
        "status": "ready" if final_semantic_report.get("ready") else "needs_manual_review",
        "complete_run_review": bool(final_semantic_report.get("complete_run_review")),
        "final_semantic_fidelity_report_path": str(run_dir / "review" / "semantic_fidelity_report.json"),
        "final_semantic_fidelity_status_counts": final_semantic_report.get("semantic_fidelity_status_counts", {}),
        "final_reviewed_shot_ids": final_semantic_report.get("reviewed_shot_ids", []),
        "repaired_shot_ids": sorted(repaired_shot_ids),
        "rerendered_shot_ids": sorted(rerendered_shot_ids),
        "final_video_path": final_video_path,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _append_semantic_quality_loop_summary(run_dir / "quality_report.json", report)
    return report


def _append_semantic_quality_loop_summary(quality_report_path: Path, loop_report: dict) -> None:
    if not quality_report_path.exists():
        return
    quality_report = json.loads(quality_report_path.read_text(encoding="utf-8"))
    quality_report["semantic_quality_loop"] = {
        "manifest_path": loop_report["manifest_path"],
        "backend": loop_report["backend"],
        "model_id": loop_report["model_id"],
        "status": loop_report["status"],
        "ready": loop_report["ready"],
        "complete_run_review": loop_report["complete_run_review"],
        "iteration_count": loop_report["iteration_count"],
        "repaired_shot_ids": loop_report["repaired_shot_ids"],
        "rerendered_shot_ids": loop_report["rerendered_shot_ids"],
        "final_semantic_fidelity_status_counts": loop_report["final_semantic_fidelity_status_counts"],
        "final_semantic_fidelity_report_path": loop_report["final_semantic_fidelity_report_path"],
    }
    quality_report_path.write_text(json.dumps(quality_report, ensure_ascii=False, indent=2), encoding="utf-8")


def _release_video_backend_resources(video_backend) -> None:
    release = getattr(video_backend, "release_resources", None)
    if callable(release):
        release()


def _release_accelerator_cache() -> None:
    import gc

    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    try:
        torch.cuda.ipc_collect()
    except RuntimeError:
        pass


def _read_novel_text(input_file: Path | None, inline_text: str | None) -> str:
    if input_file is not None:
        return input_file.read_text(encoding="utf-8")
    if inline_text:
        return inline_text
    return build_demo_novel()


def _add_tts_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tts-voice",
        default=None,
        help=(
            "Voice name for --audio-backend edge-tts, or flite voice for ffmpeg-flite. "
            "Default edge-tts voice: zh-CN-XiaoxiaoNeural."
        ),
    )
    parser.add_argument("--tts-rate", default="+0%", help="edge-tts speaking rate, e.g. +8%% or -10%%.")
    parser.add_argument("--tts-volume", default="+0%", help="edge-tts volume adjustment, e.g. +0%% or -20%%.")
    parser.add_argument("--tts-pitch", default="+0Hz", help="edge-tts pitch adjustment, e.g. +0Hz or -5Hz.")


def _default_model_for_backend(video_backend: str, model_id: str | None) -> str:
    if model_id:
        return model_id
    if video_backend == "hunyuan-i2v":
        return DEFAULT_HUNYUAN_I2V_MODEL
    return DEFAULT_HUNYUAN_MODEL


def _read_run_manifest(run_dir: Path) -> dict:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing run manifest: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _infer_render_geometry(
    run_dir: Path,
    run_manifest: dict,
    *,
    backend_name: str,
    width: int | None,
    height: int | None,
    fps: int | None,
) -> tuple[int, int, int]:
    probed = _probe_first_artifact_video(run_dir, run_manifest)
    default_width, default_height = _default_geometry_for_backend(backend_name)
    return (
        width or probed.get("width") or default_width,
        height or probed.get("height") or default_height,
        fps or probed.get("fps") or 24,
    )


def _probe_first_artifact_video(run_dir: Path, run_manifest: dict) -> dict[str, int]:
    artifacts = run_manifest.get("shot_artifacts") or []
    if not artifacts:
        return {}
    video_path_value = artifacts[0].get("video_path")
    if not video_path_value:
        return {}
    video_path = _resolve_cli_path(run_dir, video_path_value)
    if not video_path.exists():
        return {}
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate",
                "-of",
                "json",
                str(video_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {}
    streams = json.loads(result.stdout or "{}").get("streams", [])
    if not streams:
        return {}
    stream = streams[0]
    return {
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "fps": _parse_frame_rate(stream.get("avg_frame_rate") or ""),
    }


def _parse_frame_rate(value: str) -> int:
    if "/" not in value:
        try:
            return int(round(float(value)))
        except ValueError:
            return 0
    numerator, denominator = value.split("/", 1)
    try:
        denominator_value = float(denominator)
        if denominator_value == 0:
            return 0
        return int(round(float(numerator) / denominator_value))
    except ValueError:
        return 0


def _default_geometry_for_backend(backend_name: str) -> tuple[int, int]:
    if backend_name == "manju":
        return 720, 1280
    return 854, 480


def _infer_concept_dir(run_dir: Path) -> Path | None:
    manifest_path = run_dir / "assets" / "characters" / "character_manifest.json"
    if not manifest_path.exists():
        return None
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    parent_dirs: set[Path] = set()
    for item in data.get("characters", []):
        external_path_value = item.get("external_path")
        if not external_path_value:
            continue
        external_path = _resolve_cli_path(run_dir, external_path_value)
        if external_path.exists():
            parent_dirs.add(external_path.parent)
    if len(parent_dirs) == 1:
        return next(iter(parent_dirs))
    return None


def _resolve_cli_path(run_dir: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or path.exists():
        return path
    candidate = run_dir / path
    if candidate.exists():
        return candidate
    return path


if __name__ == "__main__":
    main()
