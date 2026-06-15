from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import re
import shlex
import shutil

from PIL import Image


DEFAULT_QWEN_VL_MODEL = "/mnt/data_disk/shiwen/qwen25vl_project/models/Qwen2.5-VL-7B-Instruct"
SEMANTIC_STATUS_KEYS = ["pass", "review", "warning", "not_configured", "error"]
ACTION_REPAIR_MARKER = "Visual repair requirement:"
PROMPT_REPAIR_MARKER = "Semantic repair note for next render:"
REPAIR_END_MARKER = "End semantic repair note."


def run_semantic_review(
    *,
    run_dir: Path,
    backend: str = "metadata",
    model_id: str | None = None,
    device_map: str = "auto",
    attn_implementation: str | None = None,
    max_pixels: int = 360 * 420,
    max_new_tokens: int = 512,
    shot_ids: set[str] | None = None,
    max_shots: int | None = None,
    merge_regeneration_plan: bool = True,
) -> dict:
    if backend not in {"metadata", "qwen-vl"}:
        raise ValueError(f"Unsupported semantic review backend: {backend}")

    review_manifest_path = run_dir / "review" / "shot_review.json"
    if not review_manifest_path.exists():
        raise FileNotFoundError(f"Missing shot review manifest: {review_manifest_path}")
    review_manifest = json.loads(review_manifest_path.read_text(encoding="utf-8"))
    all_items = review_manifest.get("items", [])
    selected_items = _selected_review_items(all_items, shot_ids, max_shots)
    complete_run_review = shot_ids is None and max_shots is None and len(selected_items) == len(all_items)

    reviewer = _make_reviewer(
        backend=backend,
        model_id=model_id,
        device_map=device_map,
        attn_implementation=attn_implementation,
        max_pixels=max_pixels,
        max_new_tokens=max_new_tokens,
    )
    shot_reports = [reviewer.review(run_dir, item) for item in selected_items]
    status_counts = _semantic_status_counts(shot_reports)
    actions = [
        _semantic_action_summary(report, run_dir)
        for report in shot_reports
        if report.get("semantic_fidelity_status") in {"review", "warning"}
    ]
    no_semantic_issues = status_counts.get("review", 0) == 0 and status_counts.get("warning", 0) == 0
    no_runtime_gaps = status_counts.get("error", 0) == 0 and status_counts.get("not_configured", 0) == 0
    report = {
        "title": review_manifest.get("title", ""),
        "run_dir": str(run_dir),
        "backend": backend,
        "model_id": (model_id or DEFAULT_QWEN_VL_MODEL) if backend == "qwen-vl" else "",
        "shot_count": len(shot_reports),
        "total_run_shot_count": len(all_items),
        "complete_run_review": complete_run_review,
        "reviewed_shot_ids": [report["shot_id"] for report in shot_reports],
        "semantic_fidelity_status_counts": status_counts,
        "shots_requiring_review": actions,
        "ready": complete_run_review and no_semantic_issues and no_runtime_gaps,
        "shot_reports": shot_reports,
    }

    report_path = run_dir / "review" / "semantic_fidelity_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _append_semantic_fidelity_report(run_dir / "quality_report.json", report_path, report)
    _update_run_manifest(run_dir, report_path)
    if merge_regeneration_plan:
        regeneration_plan_path = run_dir / "review" / "regeneration_plan.json"
        if regeneration_plan_path.exists():
            regeneration_plan = merge_semantic_actions_into_regeneration_plan(
                regeneration_plan_path=regeneration_plan_path,
                semantic_report=report,
                run_dir=run_dir,
            )
            _append_regeneration_plan_report(run_dir / "quality_report.json", regeneration_plan_path, regeneration_plan)
    return report


def repair_plan_from_semantic_review(
    *,
    run_dir: Path,
    semantic_report_path: Path | None = None,
    shot_ids: set[str] | None = None,
    max_repairs: int | None = None,
    dry_run: bool = False,
) -> dict:
    semantic_report_path = semantic_report_path or run_dir / "review" / "semantic_fidelity_report.json"
    if not semantic_report_path.exists():
        raise FileNotFoundError(f"Missing semantic fidelity report: {semantic_report_path}")
    plan_path = _plan_path_from_manifest(run_dir)
    if not plan_path.exists():
        raise FileNotFoundError(f"Missing story plan for semantic repair: {plan_path}")

    semantic_report = json.loads(semantic_report_path.read_text(encoding="utf-8"))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    shot_lookup = {shot["id"]: shot for shot in plan.get("shots", [])}
    candidate_reports = [
        report
        for report in semantic_report.get("shot_reports", [])
        if report.get("semantic_fidelity_status") in {"review", "warning"}
        and (not shot_ids or report.get("shot_id") in shot_ids)
    ]
    if max_repairs is not None:
        candidate_reports = candidate_reports[:max_repairs]

    repairs: list[dict] = []
    for report in candidate_reports:
        shot_id = report.get("shot_id", "")
        shot = shot_lookup.get(shot_id)
        if not shot:
            continue
        repair = _semantic_plan_repair(shot, report)
        if not repair["changed"]:
            continue
        repairs.append(repair)
        if not dry_run:
            shot["characters"] = repair["new_characters"]
            shot["action"] = repair["new_action"]
            shot["prompt"] = repair["new_prompt"]
            shot["continuity"] = repair["new_continuity"]
            shot["negative_prompt"] = repair["new_negative_prompt"]

    selected_unknown = sorted((shot_ids or set()) - set(shot_lookup))
    if selected_unknown:
        raise ValueError("Unknown shot id(s) for semantic plan repair: " + ", ".join(selected_unknown))

    backup_path = run_dir / "review" / "plan_before_semantic_repair.json"
    if repairs and not dry_run:
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        if not backup_path.exists():
            shutil.copyfile(plan_path, backup_path)
        plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "run_dir": str(run_dir),
        "semantic_report_path": str(semantic_report_path),
        "plan_path": str(plan_path),
        "backup_plan_path": str(backup_path) if repairs and not dry_run else "",
        "status": "dry_run" if dry_run else ("plan_repaired" if repairs else "no_action_needed"),
        "repair_count": len(repairs),
        "repaired_shot_ids": [repair["shot_id"] for repair in repairs],
        "next_command": _rerender_command(run_dir, shot_ids=[repair["shot_id"] for repair in repairs], reuse_audio=True)
        if repairs
        else "",
        "next_all_reports_command": _rerender_all_reports_command(run_dir) if repairs else "",
        "repairs": repairs,
    }
    report_path = run_dir / "review" / "semantic_plan_repair_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _append_semantic_plan_repair_report(run_dir / "quality_report.json", report_path, report)
    if repairs and not dry_run:
        _mark_semantic_actions_plan_repaired(run_dir / "review" / "regeneration_plan.json", repairs, run_dir)
    return report


class _MetadataSemanticReviewer:
    backend = "metadata"

    def review(self, run_dir: Path, item: dict) -> dict:
        expected = _expected_semantic_targets(item)
        return {
            "shot_id": item["shot_id"],
            "title": item.get("title", ""),
            "semantic_fidelity_status": "not_configured",
            "semantic_fidelity_score": 0.0,
            "recommended_action": "run_semantic_review_with_vlm",
            "can_rerender_directly": False,
            "requires_plan_repair": False,
            "reasons": [
                "Semantic frame review was not run with a vision-language model; this report records the expected targets only."
            ],
            "expected": expected,
            "frame_paths": {key: str(path) for key, path in _semantic_frame_paths(run_dir, item).items()},
            "model_response": {},
        }


class _QwenVLSemanticReviewer:
    backend = "qwen-vl"

    def __init__(
        self,
        *,
        model_id: str,
        device_map: str,
        attn_implementation: str | None,
        max_pixels: int,
        max_new_tokens: int,
    ) -> None:
        self.model_id = model_id
        self.device_map = device_map
        self.attn_implementation = attn_implementation
        self.max_pixels = max_pixels
        self.max_new_tokens = max_new_tokens
        self.model = None
        self.processor = None

    def review(self, run_dir: Path, item: dict) -> dict:
        expected = _expected_semantic_targets(item)
        frame_paths = _semantic_frame_paths(run_dir, item)
        missing_frames = [str(path) for path in frame_paths.values() if not path.exists()]
        if missing_frames:
            return _semantic_error_report(item, expected, frame_paths, "Missing semantic review frame(s): " + ", ".join(missing_frames))
        review_frame_paths = _prepare_semantic_review_frames(run_dir, item, frame_paths)

        try:
            raw_response = self._generate(review_frame_paths, expected)
            parsed = _extract_json_object(raw_response)
            _attach_heuristic_visual_cues(parsed, review_frame_paths)
            status, score, reasons, recommended_action = _assess_semantic_response(parsed, expected)
            return {
                "shot_id": item["shot_id"],
                "title": item.get("title", ""),
                "semantic_fidelity_status": status,
                "semantic_fidelity_score": round(score, 4),
                "recommended_action": recommended_action,
                "can_rerender_directly": status in {"review", "warning"},
                "requires_plan_repair": False,
                "reasons": reasons,
                "expected": expected,
                "frame_paths": {key: str(path) for key, path in frame_paths.items()},
                "review_frame_paths": {key: str(path) for key, path in review_frame_paths.items()},
                "model_response": {
                    "raw": raw_response,
                    "parsed": parsed,
                },
            }
        except Exception as exc:  # noqa: BLE001 - report model failures as review artifacts.
            return _semantic_error_report(item, expected, frame_paths, f"{type(exc).__name__}: {exc}")

    def _generate(self, frame_paths: dict[str, Path], expected: dict) -> str:
        self._load_model()
        import torch

        content = [
            {"type": "image", "image": str(frame_paths["first"]), "max_pixels": self.max_pixels},
            {"type": "image", "image": str(frame_paths["middle"]), "max_pixels": self.max_pixels},
            {"type": "image", "image": str(frame_paths["last"]), "max_pixels": self.max_pixels},
            {"type": "text", "text": _semantic_prompt(expected)},
        ]
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = _qwen_vision_inputs(messages, frame_paths)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)
        tokenizer = self.processor.tokenizer
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        return self.processor.batch_decode(
            generated_ids[:, inputs.input_ids.shape[1] :],
            skip_special_tokens=True,
        )[0].strip()

    def _load_model(self) -> None:
        if self.model is not None and self.processor is not None:
            return
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        import torch

        kwargs: dict[str, Any] = {
            "torch_dtype": torch.bfloat16,
            "device_map": self.device_map,
            "trust_remote_code": True,
        }
        if self.attn_implementation:
            kwargs["attn_implementation"] = self.attn_implementation
        try:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(self.model_id, **kwargs)
        except ImportError:
            kwargs.pop("attn_implementation", None)
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(self.model_id, **kwargs)
        self.processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)


def _qwen_vision_inputs(messages: list[dict], frame_paths: dict[str, Path]) -> tuple[list[Image.Image], None] | tuple[Any, Any]:
    try:
        from qwen_vl_utils import process_vision_info
    except ImportError:
        return [Image.open(frame_paths[label]).convert("RGB") for label in ["first", "middle", "last"]], None
    return process_vision_info(messages)


def merge_semantic_actions_into_regeneration_plan(
    *,
    regeneration_plan_path: Path,
    semantic_report: dict,
    run_dir: Path,
) -> dict:
    regeneration_plan = json.loads(regeneration_plan_path.read_text(encoding="utf-8"))
    retained_actions = [
        action
        for action in regeneration_plan.get("actions", [])
        if action.get("issue_type") != "semantic_fidelity"
    ]
    semantic_actions = [
        _semantic_regeneration_action(report, run_dir)
        for report in semantic_report.get("shot_reports", [])
        if report.get("semantic_fidelity_status") in {"review", "warning"}
    ]
    actions = [*retained_actions, *semantic_actions]
    regeneration_plan["actions"] = actions
    regeneration_plan["action_count"] = len(actions)
    regeneration_plan["direct_rerender_action_count"] = len(
        [action for action in actions if action.get("can_rerender_directly", True)]
    )
    regeneration_plan["plan_repair_action_count"] = len(
        [action for action in actions if action.get("requires_plan_repair", False)]
    )
    regeneration_plan["action_type_counts"] = _action_type_counts(actions)
    regeneration_plan["action_status_counts"] = _action_status_counts(actions)
    regeneration_plan["selected_shot_ids"] = _unique_action_shot_ids(
        [action for action in actions if action.get("can_rerender_directly", True)]
    )
    regeneration_plan["plan_repair_shot_ids"] = _unique_action_shot_ids(
        [action for action in actions if action.get("requires_plan_repair", False)]
    )
    regeneration_plan["status"] = _regeneration_status(actions)
    regeneration_plan["semantic_fidelity_report_path"] = str(run_dir / "review" / "semantic_fidelity_report.json")
    regeneration_plan_path.write_text(json.dumps(regeneration_plan, ensure_ascii=False, indent=2), encoding="utf-8")
    return regeneration_plan


def _make_reviewer(
    *,
    backend: str,
    model_id: str | None,
    device_map: str,
    attn_implementation: str | None,
    max_pixels: int,
    max_new_tokens: int,
) -> _MetadataSemanticReviewer | _QwenVLSemanticReviewer:
    if backend == "metadata":
        return _MetadataSemanticReviewer()
    resolved_model_id = model_id or DEFAULT_QWEN_VL_MODEL
    if not Path(resolved_model_id).exists():
        raise FileNotFoundError(f"Missing Qwen-VL model path: {resolved_model_id}")
    return _QwenVLSemanticReviewer(
        model_id=resolved_model_id,
        device_map=device_map,
        attn_implementation=attn_implementation,
        max_pixels=max_pixels,
        max_new_tokens=max_new_tokens,
    )


def _selected_review_items(items: list[dict], shot_ids: set[str] | None, max_shots: int | None) -> list[dict]:
    selected = [item for item in items if not shot_ids or item.get("shot_id") in shot_ids]
    if max_shots is not None:
        selected = selected[:max_shots]
    if shot_ids:
        known = {item.get("shot_id") for item in items}
        unknown = sorted(shot_ids - known)
        if unknown:
            raise ValueError("Unknown shot id(s) for semantic review: " + ", ".join(unknown))
    return selected


def _expected_semantic_targets(item: dict) -> dict:
    text = " ".join(
        [
            item.get("source_beat", ""),
            item.get("action", ""),
            item.get("dialogue", ""),
            item.get("location", ""),
            item.get("mood", ""),
        ]
    )
    return {
        "shot_id": item.get("shot_id", ""),
        "title": item.get("title", ""),
        "source_beat": _truncate(item.get("source_beat", ""), 420),
        "planned_action": _truncate(item.get("action", ""), 420),
        "planned_dialogue": _truncate(item.get("dialogue", ""), 220),
        "location": item.get("location", ""),
        "time_of_day": item.get("time_of_day", ""),
        "characters": item.get("characters", []),
        "speaker": item.get("speaker", ""),
        "camera": item.get("camera", ""),
        "mood": item.get("mood", ""),
        "visual_cues": _expected_visual_cues(text),
    }


def _expected_visual_cues(text: str) -> list[str]:
    cues: list[str] = []
    cue_map = [
        ("雨", "rain or wet ground"),
        ("伞", "umbrella"),
        ("青石巷", "stone alley"),
        ("巷", "alley or narrow street"),
        ("当铺", "pawnshop"),
        ("木门", "old wooden door"),
        ("门", "door or entrance"),
        ("柜台", "counter"),
        ("账本", "ledger or book"),
        ("昏黄", "warm amber light"),
        ("暖光", "warm amber light"),
        ("灯", "lamp or warm light"),
        ("影子", "shadow"),
        ("病床", "sickbed"),
        ("病房", "sickroom"),
        ("老人", "old person"),
        ("女孩", "girl or young woman"),
        ("夜", "night lighting"),
    ]
    lower = text.lower()
    for keyword, cue in cue_map:
        if keyword in text or keyword in lower:
            cues.append(cue)
    return _dedupe_preserve_order(cues)


def _semantic_frame_paths(run_dir: Path, item: dict) -> dict[str, Path]:
    return {
        "first": _resolve_run_path(run_dir, item.get("first_frame_path", "")),
        "middle": _resolve_run_path(run_dir, item.get("thumbnail_path", "")),
        "last": _resolve_run_path(run_dir, item.get("last_frame_path", "")),
    }


def _prepare_semantic_review_frames(run_dir: Path, item: dict, frame_paths: dict[str, Path]) -> dict[str, Path]:
    output_dir = run_dir / "review" / "semantic_frames"
    output_dir.mkdir(parents=True, exist_ok=True)
    shot_id = item.get("shot_id", "shot")
    crop_ui = _semantic_review_should_crop_ui(run_dir)
    prepared: dict[str, Path] = {}
    for label, path in frame_paths.items():
        output_path = output_dir / f"{shot_id}_{label}.jpg"
        _write_semantic_frame_crop(path, output_path, crop_ui=crop_ui)
        prepared[label] = output_path
    return prepared


def _semantic_review_should_crop_ui(run_dir: Path) -> bool:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        return True
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return True
    return manifest.get("backend") not in {"hunyuan", "hunyuan-i2v"}


def _write_semantic_frame_crop(input_path: Path, output_path: Path, *, crop_ui: bool = True) -> None:
    image = Image.open(input_path).convert("RGB")
    if not crop_ui:
        image.save(output_path, quality=92)
        return
    width, height = image.size
    top = max(18, int(height * 0.105))
    if height <= 360:
        bottom = height - max(42, int(height * 0.22))
    else:
        bottom = height - max(110, int(height * 0.18))
    if bottom <= top + 40:
        top = 0
        bottom = height
    crop = image.crop((0, top, width, bottom))
    long_edge = max(crop.size)
    if long_edge < 672:
        scale = 672 / max(1, long_edge)
        crop = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))), Image.Resampling.LANCZOS)
    crop.save(output_path, quality=92)


def _attach_heuristic_visual_cues(parsed: dict, frame_paths: dict[str, Path]) -> None:
    categories: set[str] = set()
    evidence: list[str] = []
    for path in frame_paths.values():
        image = Image.open(path).convert("RGB")
        frame_categories, frame_evidence = _heuristic_visual_cues_for_image(image)
        categories.update(frame_categories)
        evidence.extend(frame_evidence)
    if not categories:
        return
    parsed["_heuristic_visible_cue_categories"] = sorted(categories)
    parsed["_heuristic_visible_cue_evidence"] = _dedupe_preserve_order(evidence)


def _heuristic_visual_cues_for_image(image: Image.Image) -> tuple[set[str], list[str]]:
    import numpy as np

    arr = np.asarray(image)
    categories: set[str] = set()
    evidence: list[str] = []
    if _has_warm_light_pixels(arr):
        categories.add("warm_light")
        evidence.append("warm amber/yellow light pixels occupy a visible region")
    if _has_rain_streaks(arr):
        categories.add("rain")
        evidence.append("diagonal bright rain streaks are visible")
    if _has_stone_paving_lines(arr):
        categories.update({"stone", "alley"})
        evidence.append("bottom frame contains repeated stone paving/grid lines")
    if _has_dark_shadow_region(arr):
        categories.add("shadow")
        evidence.append("large dark low-saturation puddle-like region is visible on the lower floor")
    return categories, evidence


def _has_warm_light_pixels(arr: Any) -> bool:
    import numpy as np

    rgb = arr.astype(np.int16)
    red = rgb[:, :, 0]
    green = rgb[:, :, 1]
    blue = rgb[:, :, 2]
    warm = (red > 175) & (green > 105) & (blue < 125) & (red >= green) & (green > blue + 25)
    return float(np.count_nonzero(warm)) / max(1, warm.size) >= 0.012


def _has_rain_streaks(arr: Any) -> bool:
    try:
        import cv2
        import numpy as np
    except ImportError:
        return False

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 55, 145)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=16, minLineLength=9, maxLineGap=6)
    if lines is None:
        return False
    height, width = gray.shape
    diagonal_count = 0
    for line in lines[:, 0]:
        x1, y1, x2, y2 = [int(value) for value in line]
        if max(y1, y2) > height * 0.42 and min(y1, y2) < height * 0.72:
            continue
        length = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        if length < 9:
            continue
        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        angle = min(angle, 180 - angle)
        if 38 <= angle <= 78:
            diagonal_count += 1
    if diagonal_count >= 6:
        return True
    return _has_bright_edge_rain_streaks(gray)


def _has_bright_edge_rain_streaks(gray: Any) -> bool:
    try:
        import cv2
        import numpy as np
    except ImportError:
        return False

    height, width = gray.shape
    bright = gray > 150
    edge_mask = np.zeros_like(bright, dtype=np.uint8)
    edge_mask[: int(height * 0.28), :] = 1
    edge_mask[:, : int(width * 0.10)] = 1
    edge_mask[:, int(width * 0.90) :] = 1
    mask = (bright & (edge_mask > 0)).astype("uint8") * 255
    lines = cv2.HoughLinesP(mask, 1, np.pi / 180, threshold=7, minLineLength=7, maxLineGap=4)
    if lines is None:
        return False
    diagonal_count = 0
    for line in lines[:, 0]:
        x1, y1, x2, y2 = [int(value) for value in line]
        length = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        if length < 7:
            continue
        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        angle = min(angle, 180 - angle)
        if 35 <= angle <= 80:
            diagonal_count += 1
    return diagonal_count >= 5


def _has_stone_paving_lines(arr: Any) -> bool:
    try:
        import cv2
        import numpy as np
    except ImportError:
        return False

    height, _width = arr.shape[:2]
    roi = arr[int(height * 0.58) :, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 55, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=28, minLineLength=26, maxLineGap=8)
    if lines is None:
        return False
    horizontal_or_vertical = 0
    for line in lines[:, 0]:
        x1, y1, x2, y2 = [int(value) for value in line]
        length = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        if length < 26:
            continue
        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        angle = min(angle, 180 - angle)
        if angle <= 12 or 78 <= angle <= 90:
            horizontal_or_vertical += 1
    return horizontal_or_vertical >= 6


def _has_dark_shadow_region(arr: Any) -> bool:
    try:
        import cv2
        import numpy as np
    except ImportError:
        return False

    height, width = arr.shape[:2]
    y0 = int(height * 0.45)
    y1 = int(height * 0.86)
    x0 = int(width * 0.10)
    x1 = int(width * 0.90)
    roi = arr[y0:y1, x0:x1].astype(np.int16)
    if roi.size == 0:
        return False
    max_channel = roi.max(axis=2)
    min_channel = roi.min(axis=2)
    mean_channel = roi.mean(axis=2)
    dark_low_sat = (mean_channel < 42) & ((max_channel - min_channel) < 32)
    mask = dark_low_sat.astype("uint8") * 255
    kernel = np.ones((5, 9), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    roi_area = max(1, mask.shape[0] * mask.shape[1])
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area / roi_area < 0.035:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < width * 0.14 or h < height * 0.035:
            continue
        if y + h < mask.shape[0] * 0.35:
            continue
        return True
    return False


def _semantic_prompt(expected: dict) -> str:
    expected_json = json.dumps(expected, ensure_ascii=False, indent=2)
    return (
        "You are reviewing three frames from one generated TV-drama/manju shot. "
        "Review frames may be cropped to remove title/subtitle UI and preserve the visible picture area. "
        "Check whether the visible frame content matches the expected novel adaptation. "
        "Do not judge the subtitles alone; use the image content first. "
        "Count every visible human-like figure, including partial heads, torsos, faces, mannequins, reflections, or cropped bodies at frame edges and in the lower foreground. "
        "If expected.characters contains one character and any second human-like figure appears, set matches_characters=false, include the extra figure in visible_characters, and list it in missing_or_wrong. "
        "For every entry in expected.visual_cues, explicitly decide whether that cue is visible in any of the three frames. "
        "Treat an old wooden door as visible if you can see a brown wooden door, gate-like wooden door, door leaf, doorframe, or plank/grid door. "
        "Treat warm light as visible if you can see a yellow/amber lamp, glowing doorway, warm illuminated entrance, or warm spill on the ground. "
        "The warm light does not have to be physically inside the building; a visible lamp, door crack glow, threshold glow, or warm ground reflection near the entrance counts. "
        "Treat rain or wet ground as visible if you can see slanted rain streaks, puddles, wet reflective paving, splash marks, or wet-looking ground in any frame. "
        "Keep the JSON internally consistent: if evidence or visible_action says a cue is visible, the matching visual_cue_checks entry must be visible=true and missing_or_wrong must not contradict it. "
        "Only put a cue in missing_or_wrong when it is absent or visually wrong after checking all three frames. "
        "Do not fail a shot solely because abstract time or mental-state cues such as memory, flashback, dream, realization, "
        "or recollection cannot be proven from still frames; if the visible setting, characters, props, and physical action "
        "match the remembered or imagined event, mark the visible location/action as matching and note any abstract cue only as minor context. "
        "Return only strict JSON with this schema: "
        '{"matches_location": true, "matches_characters": true, "matches_action": true, '
        '"visible_location": "short description", "visible_characters": ["names or descriptions"], '
        '"visible_action": "short description", "missing_or_wrong": ["specific missing or wrong items"], '
        '"visual_cue_checks": [{"cue": "old wooden door", "visible": true, "evidence": "short evidence"}], '
        '"evidence": "short visual evidence", "confidence": 1}. '
        "Use confidence from 1 to 10. Expected shot data:\n"
        f"{expected_json}"
    )


def _assess_semantic_response(parsed: dict, expected: dict | None = None) -> tuple[str, float, list[str], str]:
    if not parsed:
        return (
            "review",
            0.0,
            ["Vision-language model response could not be parsed as JSON."],
            "inspect_semantic_review_output",
        )
    matches_location = _coerce_match_bool(parsed.get("matches_location"), expected_terms=[expected.get("location", "")] if expected else [])
    matches_characters = _coerce_character_match(parsed.get("matches_characters"), expected or {})
    matches_action = _coerce_action_match(parsed.get("matches_action"), expected or {})
    confidence = max(0.0, min(10.0, _coerce_float(parsed.get("confidence"), 0.0)))
    match_count = sum([matches_location, matches_characters, matches_action])
    score = (match_count / 3.0) * 0.75 + (confidence / 10.0) * 0.25
    missing = parsed.get("missing_or_wrong") or parsed.get("missing") or []
    if isinstance(missing, str):
        missing = [missing]
    missing, suppressed_missing = _filter_contradicted_missing_items(missing, parsed, expected or {})
    missing, identity_suppressed_missing = _filter_unprovable_identity_missing_items(missing, matches_characters)
    suppressed_missing.extend(identity_suppressed_missing)
    missing, minor_staging_suppressed_missing = _filter_minor_memory_staging_missing_items(missing, parsed, expected or {})
    suppressed_missing.extend(minor_staging_suppressed_missing)
    if not matches_characters and _expected_characters_visible(parsed, expected or {}):
        matches_characters = True
        match_count = sum([matches_location, matches_characters, matches_action])
        score = (match_count / 3.0) * 0.75 + (confidence / 10.0) * 0.25
    if not matches_characters and matches_location and matches_action and _expected_character_count_matches(parsed, expected or {}):
        matches_characters = True
        match_count = sum([matches_location, matches_characters, matches_action])
        score = (match_count / 3.0) * 0.75 + (confidence / 10.0) * 0.25
    negative_expected_cues = _negative_expected_visual_cues(parsed, expected or {})
    blocking_missing = _has_blocking_missing_visual_items(missing) or bool(negative_expected_cues)
    unexpected_characters = _has_unexpected_visible_characters(parsed, expected or {})
    reasons: list[str] = []
    if parsed.get("evidence"):
        reasons.append("VLM evidence: " + str(parsed["evidence"]))
    if parsed.get("_heuristic_visible_cue_evidence"):
        reasons.append("Visual heuristic evidence: " + "; ".join(_string_list(parsed["_heuristic_visible_cue_evidence"])))
    if missing:
        reasons.append("Missing/wrong visual item(s): " + "; ".join(str(item) for item in missing))
    if suppressed_missing:
        reasons.append(
            "Ignored contradictory missing item(s) because visual cue checks or evidence marked them visible: "
            + "; ".join(str(item) for item in suppressed_missing)
        )
    if negative_expected_cues:
        reasons.append("Expected visual cue(s) marked not visible by VLM: " + "; ".join(negative_expected_cues))
    if unexpected_characters:
        reasons.append("Unexpected visible character(s) beyond the planned shot cast.")
    failed = []
    if not matches_location:
        failed.append("location")
    if not matches_characters:
        failed.append("characters")
    if not matches_action:
        failed.append("action")
    if failed:
        reasons.append("Semantic mismatch: " + ", ".join(failed) + ".")
    if blocking_missing and not failed:
        reasons.append("Concrete planned visual element is missing despite positive VLM match flags.")
    if confidence < 4:
        reasons.append(f"Low VLM confidence: {confidence:g}/10.")
    if not reasons:
        reasons.append("VLM judged location, characters, and action aligned with the expected shot.")

    if unexpected_characters:
        return "warning", max(0.0, score - 0.25), reasons, "rerender_selected_shot"
    if blocking_missing and not failed:
        return "review", max(0.0, score - 0.2), reasons, "inspect_semantic_alignment_before_accepting"
    if not failed and confidence >= 5:
        return "pass", score, reasons, "accept"
    if "characters" in failed or "action" in failed:
        return "warning", score, reasons, "rerender_selected_shot"
    return "review", score, reasons, "inspect_semantic_alignment_before_accepting"


def _filter_contradicted_missing_items(missing: list, parsed: dict, expected: dict | None = None) -> tuple[list, list]:
    visible_categories = _visible_visual_categories(parsed)
    visible_text = _visible_character_text(parsed)
    kept = []
    suppressed = []
    for item in missing:
        item_text = str(item)
        categories = _visual_categories_for_text(item_text)
        if categories and categories.issubset(visible_categories):
            suppressed.append(item)
        elif _missing_character_contradicted_by_visible_text(item_text, visible_text, expected or {}):
            suppressed.append(item)
        elif _extra_character_missing_contradicted_by_visible_count(item_text, parsed, expected or {}):
            suppressed.append(item)
        else:
            kept.append(item)
    return kept, suppressed


def _visible_character_text(parsed: dict) -> str:
    visible = parsed.get("visible_characters") or []
    if isinstance(visible, str):
        visible = [visible]
    return " ".join(
        [
            *[str(item) for item in visible],
            str(parsed.get("visible_action", "")),
            str(parsed.get("evidence", "")),
        ]
    )


def _expected_characters_visible(parsed: dict, expected: dict) -> bool:
    expected_names = _string_list(expected.get("characters", []))
    if not expected_names:
        return False
    visible_text = _visible_character_text(parsed)
    return bool(visible_text.strip()) and all(_character_name_visible_in_text(name, visible_text) for name in expected_names)


def _missing_character_contradicted_by_visible_text(item_text: str, visible_text: str, expected: dict) -> bool:
    lower = item_text.lower()
    missing_markers = ["missing", "not present", "not visible", "absent", "缺失", "不在", "没有", "未见"]
    if not any(marker in lower or marker in item_text for marker in missing_markers):
        return False
    for name in _string_list(expected.get("characters", [])):
        if _character_name_visible_in_text(name, item_text) and _character_name_visible_in_text(name, visible_text):
            return True
    return False


def _extra_character_missing_contradicted_by_visible_count(item_text: str, parsed: dict, expected: dict) -> bool:
    lower = item_text.lower()
    extra_markers = [
        "second human",
        "second figure",
        "second person",
        "extra",
        "additional",
        "unlisted",
        "third person",
        "额外",
        "第二",
    ]
    if not any(marker in lower or marker in item_text for marker in extra_markers):
        return False
    expected_count = len(_string_list(expected.get("characters", [])))
    if expected_count <= 0:
        return False
    visible = parsed.get("visible_characters") or []
    if isinstance(visible, str):
        visible = [visible]
    visible_items = [str(item).strip() for item in visible if str(item).strip()]
    return len(visible_items) <= expected_count


def _character_name_visible_in_text(name: str, text: str) -> bool:
    if not name or not text:
        return False
    if name in text:
        return True
    lower = text.lower()
    for alias in _character_aliases(name):
        if alias == "sunny":
            if re.search(r"\bsunny\b(?!'s\s+brother)", lower):
                return True
            continue
        if alias in lower:
            return True
    return False


def _character_aliases(name: str) -> list[str]:
    aliases = {
        "沈砚": ["shen yan", "shenyan", "schen yan", "scyan", "sunny's brother", "brother (shen yan)", "brother"],
        "沈梨": ["shen li", "shenli", "sculin", "scily", "sunny", "sister"],
        "老人": ["old person", "old man", "elderly person", "elderly man", "old shopkeeper", "shopkeeper"],
    }
    return aliases.get(name, [])


def _filter_unprovable_identity_missing_items(missing: list, matches_characters: bool) -> tuple[list, list]:
    if not matches_characters:
        return missing, []
    kept = []
    suppressed = []
    for item in missing:
        text = str(item)
        lower = text.lower()
        identity_or_wardrobe = any(
            marker in lower
            for marker in [
                "identity",
                "name",
                "specific wardrobe",
                "wardrobe details",
                "character's",
                "cannot be identified",
                "not provided",
            ]
        )
        wrong_or_extra = any(marker in lower for marker in ["wrong", "extra", "different", "unrelated", "another", "second"])
        if identity_or_wardrobe and not wrong_or_extra:
            suppressed.append(item)
        else:
            kept.append(item)
    return kept, suppressed


def _filter_minor_memory_staging_missing_items(missing: list, parsed: dict, expected: dict) -> tuple[list, list]:
    expected_text = " ".join(
        _string_list(
            [
                expected.get("planned_action", ""),
                expected.get("source_beat", ""),
                expected.get("location", ""),
            ]
        )
    )
    if not any(marker in expected_text.lower() or marker in expected_text for marker in ["memory", "flashback", "回忆", "病床", "sickbed"]):
        return missing, []
    visible_categories = _visible_visual_categories(parsed)
    if "sickbed" not in visible_categories:
        return missing, []
    kept = []
    suppressed = []
    for item in missing:
        text = str(item)
        lower = text.lower()
        is_abstract_memory = any(marker in lower or marker in text for marker in ["memory", "afternoon", "current scene", "回忆", "下午"])
        is_hand_prominence = "hand" in lower and any(marker in lower for marker in ["not prominently", "not prominent", "focus"])
        if is_abstract_memory or is_hand_prominence:
            suppressed.append(item)
        else:
            kept.append(item)
    return kept, suppressed


def _visible_visual_categories(parsed: dict) -> set[str]:
    categories: set[str] = set()
    positive_text = " ".join(
        str(parsed.get(key, ""))
        for key in ["visible_location", "visible_action", "evidence"]
        if parsed.get(key)
    )
    categories.update(_positive_visual_categories_for_text(positive_text))
    checks = parsed.get("visual_cue_checks") or parsed.get("visual_cues") or []
    if isinstance(checks, dict):
        checks = [{"cue": key, "visible": value} for key, value in checks.items()]
    if not isinstance(checks, list):
        return categories
    for check in checks:
        if not isinstance(check, dict):
            continue
        if not _coerce_bool(check.get("visible")):
            continue
        cue_text = " ".join(str(check.get(key, "")) for key in ["cue", "evidence", "description"] if check.get(key))
        categories.update(_visual_categories_for_text(cue_text))
    heuristic_categories = set(_string_list(parsed.get("_heuristic_visible_cue_categories", [])))
    return (categories - _negative_visual_cue_categories(parsed)) | heuristic_categories


def _expected_character_count_matches(parsed: dict, expected: dict) -> bool:
    expected_count = len(_string_list(expected.get("characters", [])))
    if expected_count <= 0:
        return False
    visible = parsed.get("visible_characters") or []
    if isinstance(visible, str):
        visible = [visible]
    visible_items = [str(item).strip() for item in visible if str(item).strip()]
    if len(visible_items) != expected_count:
        return False
    joined = " ".join(visible_items).lower()
    extra_markers = ["extra", "additional", "unlisted", "third", "another unrelated", "额外", "无关"]
    return not any(marker in joined for marker in extra_markers)


def _negative_expected_visual_cues(parsed: dict, expected: dict) -> list[str]:
    expected_categories = set()
    for cue in _string_list(expected.get("visual_cues", [])):
        expected_categories.update(_visual_categories_for_text(cue))
    if not expected_categories:
        return []
    results = []
    checks = parsed.get("visual_cue_checks") or []
    if isinstance(checks, dict):
        checks = [{"cue": key, "visible": value} for key, value in checks.items()]
    if not isinstance(checks, list):
        return []
    for check in checks:
        if not isinstance(check, dict) or _coerce_bool(check.get("visible")):
            continue
        cue = str(check.get("cue", "")).strip()
        categories = _visual_categories_for_text(cue + " " + str(check.get("evidence", "")))
        heuristic_categories = set(_string_list(parsed.get("_heuristic_visible_cue_categories", [])))
        if (categories & expected_categories) and not (categories & heuristic_categories):
            results.append(cue or str(check.get("evidence", "")).strip() or "unnamed visual cue")
    return _dedupe_preserve_order(results)


def _negative_visual_cue_categories(parsed: dict) -> set[str]:
    categories: set[str] = set()
    checks = parsed.get("visual_cue_checks") or []
    if isinstance(checks, dict):
        checks = [{"cue": key, "visible": value} for key, value in checks.items()]
    if not isinstance(checks, list):
        return categories
    for check in checks:
        if not isinstance(check, dict) or _coerce_bool(check.get("visible")):
            continue
        cue_text = " ".join(str(check.get(key, "")) for key in ["cue", "evidence", "description"] if check.get(key))
        categories.update(_visual_categories_for_text(cue_text))
    return categories


def _positive_visual_categories_for_text(text: str) -> set[str]:
    lower = text.lower()
    categories: set[str] = set()
    if _contains_visual_term(
        text,
        lower,
        ["warm light", "warm lighting", "amber light", "yellow light", "glowing", "glow", "illuminated", "lamp", "昏黄", "暖光", "灯"],
    ) and not _has_negated_visual_category(text, "warm_light"):
        categories.add("warm_light")
    if _contains_visual_term(
        text,
        lower,
        ["old wooden door", "wooden door", "doorframe", "door frame", "door leaf", "plank door", "grid door", "wooden gate", "木门"],
    ) and not _has_negated_visual_category(text, "door"):
        categories.add("door")
    if _contains_visual_term(text, lower, ["rain", "wet ground", "wet pavement", "雨", "潮湿"]) and not _has_negated_visual_category(text, "rain"):
        categories.add("rain")
    if _contains_visual_term(text, lower, ["stone alley", "stone pavement", "stone slab", "石板", "青石"]) and not _has_negated_visual_category(text, "stone"):
        categories.add("stone")
    if _contains_visual_term(text, lower, ["pawnshop", "当铺"]) and not _has_negated_visual_category(text, "pawnshop"):
        categories.add("pawnshop")
    if _contains_visual_term(text, lower, ["shadow", "影子"]) and not _has_negated_visual_category(text, "shadow"):
        categories.add("shadow")
    return categories


def _contains_visual_term(text: str, lower: str, terms: list[str]) -> bool:
    return any(term in lower or term in text for term in terms)


def _has_negated_visual_category(text: str, category: str) -> bool:
    lower = text.lower()
    category_terms = {
        "warm_light": ["warm light", "warm lighting", "amber light", "yellow light", "lamp", "glow", "glowing", "illuminated", "light"],
        "door": ["old wooden door", "wooden door", "doorframe", "door frame", "door leaf", "plank door", "grid door", "wooden gate", "door"],
        "rain": ["rain", "wet ground", "wet pavement"],
        "stone": ["stone alley", "stone pavement", "stone slab"],
        "pawnshop": ["pawnshop"],
        "shadow": ["shadow"],
    }
    terms = category_terms.get(category, [])
    for term in terms:
        escaped = re.escape(term)
        patterns = [
            rf"\b(?:no|without)\s+(?:visible\s+)?(?:\w+\s+){{0,3}}{escaped}\b",
            rf"\b(?:lacks?|missing|absent)\b[^.、;；,，]{{0,48}}\b{escaped}\b",
            rf"\b{escaped}\b[^.、;；,，]{{0,48}}\b(?:not visible|absent|missing|not present)\b",
            rf"\bno\b[^.、;；,，]{{0,36}}\b{escaped}\b",
        ]
        if any(re.search(pattern, lower) for pattern in patterns):
            return True
    chinese_negative_markers = {
        "warm_light": ["没有暖光", "没有灯", "未见暖光", "未见灯", "看不到暖光", "看不到灯"],
        "door": ["没有木门", "未见木门", "看不到木门", "没有门"],
        "rain": ["没有雨", "未见雨", "没有湿地"],
        "stone": ["没有青石", "未见石板", "没有石板"],
        "pawnshop": ["没有当铺", "未见当铺"],
        "shadow": ["没有影子", "未见影子", "看不到影子"],
    }
    return any(marker in text for marker in chinese_negative_markers.get(category, []))


def _visual_categories_for_text(text: str) -> set[str]:
    lower = text.lower()
    categories: set[str] = set()
    category_terms = {
        "door": ["old wooden door", "wooden door", "door or entrance", "doorframe", "door frame", "door leaf", "plank door", "grid door", "wooden gate", "entrance panel", "door", "木门", "门"],
        "warm_light": ["warm amber light", "lamp or warm light", "warm light", "warm lighting", "amber light", "yellow light", "glowing doorway", "glow", "lamp", "light", "昏黄", "暖光", "灯"],
        "rain": ["rain or wet ground", "rain", "wet ground", "wet pavement", "雨", "潮湿"],
        "stone": ["stone alley", "stone paving", "stone pavement", "stone slab", "石板", "青石"],
        "alley": ["alley or narrow street", "alley", "narrow street", "巷", "小巷"],
        "pawnshop": ["pawnshop", "当铺"],
        "counter": ["counter", "柜台"],
        "ledger": ["ledger", "book", "账本"],
        "umbrella": ["umbrella", "伞"],
        "shadow": ["shadow", "影子"],
        "sickbed": ["sickbed", "sickroom", "hospital bed", "hospital", "病床", "病房"],
        "character": ["character", "person", "沈砚", "沈梨", "老人"],
    }
    for category, terms in category_terms.items():
        if any(term in lower or term in text for term in terms):
            categories.add(category)
    return categories


def _has_blocking_missing_visual_items(missing: list) -> bool:
    concrete_terms = [
        "door",
        "wooden",
        "lamp",
        "light",
        "warm",
        "rain",
        "wet",
        "stone",
        "alley",
        "pawnshop",
        "counter",
        "ledger",
        "book",
        "umbrella",
        "shadow",
        "sickbed",
        "hospital",
        "bed",
        "character",
        "person",
        "visible",
        "木门",
        "门",
        "灯",
        "暖光",
        "雨",
        "潮湿",
        "青石",
        "石板",
        "巷",
        "当铺",
        "柜台",
        "账本",
        "伞",
        "影子",
        "病床",
        "病房",
        "沈砚",
        "沈梨",
        "老人",
    ]
    abstract_only_terms = ["memory", "flashback", "dream", "recollection", "afternoon", "past event", "回忆", "梦", "下午"]
    for item in missing:
        text = str(item).strip()
        if not text:
            continue
        lower = text.lower()
        if any(term in lower or term in text for term in concrete_terms):
            return True
        if any(term in lower or term in text for term in abstract_only_terms):
            continue
        return True
    return False


def _has_unexpected_visible_characters(parsed: dict, expected: dict) -> bool:
    expected_characters = [str(name).strip() for name in expected.get("characters", []) if str(name).strip()]
    if not expected_characters:
        return False
    visible = parsed.get("visible_characters") or []
    if isinstance(visible, str):
        visible = [visible]
    visible_texts = [str(item).strip() for item in visible if str(item).strip()]
    if len(visible_texts) <= len(expected_characters):
        return False
    expected_text = " ".join(expected_characters)
    visible_joined = " ".join(visible_texts).lower()
    extra_markers = [
        "another",
        "second",
        "third",
        "extra",
        "unrelated",
        "other person",
        "person wearing",
        "masked person",
        "另一个",
        "第二",
        "额外",
        "无关",
        "其他人",
        "戴",
    ]
    if any(marker in visible_joined for marker in extra_markers):
        return True
    visible_text = " ".join(visible_texts)
    named_visible_count = sum(1 for name in expected_characters if _character_name_visible_in_text(name, visible_text))
    if named_visible_count == len(expected_characters):
        return len(visible_texts) > len(expected_characters)
    if len(expected_characters) == 1 and not _character_name_visible_in_text(expected_characters[0], visible_text):
        return len(visible_texts) > 1 and expected_text not in visible_joined
    return False


def _semantic_error_report(item: dict, expected: dict, frame_paths: dict[str, Path], reason: str) -> dict:
    return {
        "shot_id": item["shot_id"],
        "title": item.get("title", ""),
        "semantic_fidelity_status": "error",
        "semantic_fidelity_score": 0.0,
        "recommended_action": "rerun_semantic_review",
        "can_rerender_directly": False,
        "requires_plan_repair": False,
        "reasons": [reason],
        "expected": expected,
        "frame_paths": {key: str(path) for key, path in frame_paths.items()},
        "model_response": {},
    }


def _semantic_action_summary(report: dict, run_dir: Path) -> dict:
    shot_id = report["shot_id"]
    return {
        "shot_id": shot_id,
        "status": report["semantic_fidelity_status"],
        "recommended_action": report["recommended_action"],
        "command": _rerender_command(run_dir, shot_ids=[shot_id], reuse_audio=True)
        if report.get("can_rerender_directly")
        else "",
        "reasons": report.get("reasons", []),
    }


def _semantic_regeneration_action(report: dict, run_dir: Path) -> dict:
    shot_id = report["shot_id"]
    return {
        "issue_type": "semantic_fidelity",
        "issue_id": f"semantic_fidelity::{shot_id}",
        "shot_id": shot_id,
        "status": report["semantic_fidelity_status"],
        "recommended_action": report.get("recommended_action", "inspect_semantic_alignment_before_accepting"),
        "can_rerender_directly": report.get("can_rerender_directly", True),
        "requires_plan_repair": report.get("requires_plan_repair", False),
        "target_shot_ids": [shot_id],
        "command": _rerender_command(run_dir, shot_ids=[shot_id], reuse_audio=True)
        if report.get("can_rerender_directly", True)
        else "",
        "reasons": report.get("reasons", []),
        "semantic_fidelity_score": report.get("semantic_fidelity_score", 0.0),
        "expected": report.get("expected", {}),
        "frame_paths": report.get("frame_paths", {}),
        "model_response": report.get("model_response", {}),
    }


def _semantic_plan_repair(shot: dict, report: dict) -> dict:
    parsed = report.get("model_response", {}).get("parsed", {})
    expected = report.get("expected", {})
    missing_or_wrong = _string_list(parsed.get("missing_or_wrong") or parsed.get("missing") or [])
    failed_axes = _failed_semantic_axes(parsed)
    visual_cues = _string_list(expected.get("visual_cues", []))
    visible_action = str(parsed.get("visible_action", "")).strip()
    evidence = str(parsed.get("evidence", "")).strip()
    old_action = shot.get("action", "")
    old_prompt = shot.get("prompt", "")
    old_continuity = shot.get("continuity", "")
    old_negative_prompt = shot.get("negative_prompt", "")
    old_characters = _string_list(shot.get("characters", []))
    new_characters, character_repair_targets = _character_visibility_repair_targets(shot, report, missing_or_wrong, failed_axes)
    repair_targets = _repair_targets(expected, missing_or_wrong, failed_axes, visible_characters=new_characters)
    if character_repair_targets:
        repair_targets = _dedupe_preserve_order([*character_repair_targets, *repair_targets])
    note = _repair_note(
        missing_or_wrong=missing_or_wrong,
        failed_axes=failed_axes,
        repair_targets=repair_targets,
        visible_action=visible_action,
        evidence=evidence,
    )
    action_note = _action_repair_note(repair_targets)
    new_action = _replace_or_append_sentence(old_action, ACTION_REPAIR_MARKER, action_note)
    new_prompt = _replace_or_append_semantic_block(old_prompt, note)
    new_continuity = _replace_or_append_semantic_block(old_continuity, note)
    new_negative_prompt = _append_missing_terms(
        old_negative_prompt,
        [
            "missing key story prop",
            "ambiguous location",
            "action not visible",
            "character not visible",
            "scene does not match source beat",
            "extra people",
            "unlisted character",
            "wrong cast count",
        ],
    )
    return {
        "shot_id": shot.get("id", ""),
        "status": report.get("semantic_fidelity_status", ""),
        "semantic_fidelity_score": report.get("semantic_fidelity_score", 0.0),
        "changed": (
            new_action != old_action
            or new_characters != old_characters
            or new_prompt != old_prompt
            or new_continuity != old_continuity
            or new_negative_prompt != old_negative_prompt
        ),
        "old_characters": old_characters,
        "new_characters": new_characters,
        "failed_axes": failed_axes,
        "missing_or_wrong": missing_or_wrong,
        "repair_targets": repair_targets,
        "visual_cues": visual_cues,
        "vlm_evidence": evidence,
        "visible_action": visible_action,
        "old_action": old_action,
        "new_action": new_action,
        "old_prompt_excerpt": _truncate(old_prompt, 420),
        "new_prompt_excerpt": _truncate(new_prompt, 700),
        "new_prompt": new_prompt,
        "new_continuity": new_continuity,
        "new_negative_prompt": new_negative_prompt,
        "source_beat": expected.get("source_beat", ""),
        "expected": expected,
    }


def _character_visibility_repair_targets(
    shot: dict,
    report: dict,
    missing_or_wrong: list[str],
    failed_axes: list[str],
) -> tuple[list[str], list[str]]:
    old_characters = _string_list(shot.get("characters", []))
    if "characters" not in failed_axes:
        return old_characters, []
    reasons_text = " ".join(str(item) for item in report.get("reasons", []))
    missing_text = " ".join(missing_or_wrong)
    text = " ".join([reasons_text, missing_text, shot.get("action", ""), shot.get("dialogue", ""), shot.get("speaker", "")])
    has_extra_character_issue = any(
        marker in text.lower()
        for marker in [
            "unexpected visible character",
            "additional",
            "additional figure",
            "additional person",
            "extra",
            "unlisted",
            "wrong cast",
            "third person",
            "额外人物",
            "额外",
            "小孩不在预期角色列表中",
            "不在预期角色列表",
        ]
    )
    if not has_extra_character_issue:
        return old_characters, []
    expected_characters = _string_list(report.get("expected", {}).get("characters", []))
    if len(old_characters) <= 1:
        offscreen = [name for name in expected_characters if name not in old_characters]
        if not old_characters:
            return old_characters, []
        if offscreen:
            return old_characters, _cast_reduction_targets(old_characters[0], offscreen)
        return old_characters, _single_cast_extra_targets(old_characters[0])
    speaker = str(shot.get("speaker", "")).strip()
    primary = speaker if speaker in old_characters else ""
    if not primary:
        for name in old_characters:
            if name and name in shot.get("action", ""):
                primary = name
                break
    if not primary:
        return old_characters, []
    offscreen = [name for name in old_characters if name != primary]
    if not offscreen:
        return old_characters, []
    return [primary], _cast_reduction_targets(primary, offscreen)


def _cast_reduction_targets(primary: str, offscreen: list[str]) -> list[str]:
    targets = [
        f"visible cast repair: show only {primary} in this shot",
        f"{', '.join(offscreen)} must be implied only by eyeline or dialogue, not shown",
        "all other named characters are offscreen eyeline targets, not visible bodies",
        "no extra people, no child, no shopkeeper, no third person",
    ]
    if offscreen:
        targets.append("offscreen character(s): " + ", ".join(offscreen))
    return targets


def _single_cast_extra_targets(primary: str) -> list[str]:
    return [
        f"visible cast repair: show only {primary} in this shot",
        "any visitor, dialogue partner, or eyeline target must remain outside the frame",
        "no extra people, no child, no additional shopkeeper, no third person",
    ]


def _repair_targets(
    expected: dict,
    missing_or_wrong: list[str],
    failed_axes: list[str],
    *,
    visible_characters: list[str] | None = None,
) -> list[str]:
    targets: list[str] = []
    location = expected.get("location", "")
    characters = _string_list(visible_characters if visible_characters is not None else expected.get("characters", []))
    action = expected.get("planned_action", "")
    visual_cues = _string_list(expected.get("visual_cues", []))
    if "location" in failed_axes and location:
        targets.append(f"location must read as {location}")
    if "characters" in failed_axes and characters:
        targets.append("visible character identity and wardrobe: " + ", ".join(characters))
    if "action" in failed_axes and action:
        targets.append("main action must be visibly staged: " + action)
    targets.extend("visible cue: " + cue for cue in visual_cues)
    targets.extend("fix missing/wrong item: " + item for item in missing_or_wrong)
    if not targets and action:
        targets.append("main action must be visibly staged: " + action)
    return _dedupe_preserve_order([_truncate(target, 220) for target in targets if target])


def _repair_note(
    *,
    missing_or_wrong: list[str],
    failed_axes: list[str],
    repair_targets: list[str],
    visible_action: str,
    evidence: str,
) -> str:
    parts = [
        "Previous semantic frame review found the rendered frames did not fully match the novel-derived shot.",
    ]
    if failed_axes:
        parts.append("Failed semantic axis: " + ", ".join(failed_axes) + ".")
    if missing_or_wrong:
        parts.append("Missing or wrong visible item(s): " + "; ".join(missing_or_wrong) + ".")
    if visible_action:
        parts.append("VLM saw: " + visible_action + ".")
    if evidence:
        parts.append("VLM evidence: " + evidence + ".")
    if repair_targets:
        parts.append("Next render must clearly show, in the image content and not only in subtitles: " + "; ".join(repair_targets) + ".")
    parts.append("Keep character continuity and source-beat fidelity while making these missing story elements visually explicit.")
    return " ".join(parts)


def _action_repair_note(repair_targets: list[str]) -> str:
    if not repair_targets:
        return f"{ACTION_REPAIR_MARKER} make the planned story beat visually explicit."
    return f"{ACTION_REPAIR_MARKER} clearly show " + "; ".join(repair_targets[:8]) + "."


def _failed_semantic_axes(parsed: dict) -> list[str]:
    failed: list[str] = []
    if parsed and not _coerce_bool(parsed.get("matches_location")):
        failed.append("location")
    if parsed and not _coerce_bool(parsed.get("matches_characters")):
        failed.append("characters")
    if parsed and not _coerce_bool(parsed.get("matches_action")):
        failed.append("action")
    return failed


def _replace_or_append_sentence(text: str, marker: str, sentence: str) -> str:
    cleaned = re.sub(rf"\s*{re.escape(marker)}[^。.!?]*[。.!?]?", "", text).strip()
    separator = " " if cleaned else ""
    return f"{cleaned}{separator}{sentence}".strip()


def _replace_or_append_semantic_block(text: str, note: str) -> str:
    block = f"{PROMPT_REPAIR_MARKER} {note} {REPAIR_END_MARKER}"
    cleaned = re.sub(
        rf"\s*{re.escape(PROMPT_REPAIR_MARKER)}.*?{re.escape(REPAIR_END_MARKER)}",
        "",
        text,
        flags=re.DOTALL,
    ).strip()
    separator = " " if cleaned else ""
    return f"{cleaned}{separator}{block}".strip()


def _append_missing_terms(text: str, terms: list[str]) -> str:
    existing = [part.strip() for part in text.split(",") if part.strip()]
    lower_existing = {part.lower() for part in existing}
    for term in terms:
        if term.lower() not in lower_existing:
            existing.append(term)
    return ", ".join(existing)


def _mark_semantic_actions_plan_repaired(regeneration_plan_path: Path, repairs: list[dict], run_dir: Path) -> None:
    if not regeneration_plan_path.exists():
        return
    repaired_ids = {repair["shot_id"] for repair in repairs}
    regeneration_plan = json.loads(regeneration_plan_path.read_text(encoding="utf-8"))
    for action in regeneration_plan.get("actions", []):
        if action.get("issue_type") != "semantic_fidelity" or action.get("shot_id") not in repaired_ids:
            continue
        action["plan_repaired"] = True
        action["recommended_action"] = "rerender_selected_shot_after_semantic_plan_repair"
        action["command"] = _rerender_command(run_dir, shot_ids=[action["shot_id"]], reuse_audio=True)
        action["plan_repair_report_path"] = str(run_dir / "review" / "semantic_plan_repair_report.json")
    regeneration_plan_path.write_text(json.dumps(regeneration_plan, ensure_ascii=False, indent=2), encoding="utf-8")


def _append_semantic_fidelity_report(quality_report_path: Path, report_path: Path, semantic_report: dict) -> None:
    if not quality_report_path.exists():
        return
    report = json.loads(quality_report_path.read_text(encoding="utf-8"))
    status_counts = semantic_report.get("semantic_fidelity_status_counts", {})
    report["semantic_fidelity"] = {
        "manifest_path": str(report_path),
        "backend": semantic_report.get("backend", ""),
        "model_id": semantic_report.get("model_id", ""),
        "shot_count": semantic_report.get("shot_count", 0),
        "total_run_shot_count": semantic_report.get("total_run_shot_count", semantic_report.get("shot_count", 0)),
        "complete_run_review": semantic_report.get("complete_run_review", False),
        "reviewed_shot_ids": semantic_report.get("reviewed_shot_ids", []),
        "semantic_fidelity_status_counts": status_counts,
        "review_shot_count": status_counts.get("review", 0),
        "warning_shot_count": status_counts.get("warning", 0),
        "error_shot_count": status_counts.get("error", 0),
        "not_configured_shot_count": status_counts.get("not_configured", 0),
        "shots_requiring_review": semantic_report.get("shots_requiring_review", []),
        "ready": semantic_report.get("ready", False),
    }
    if "semantic_quality_loop" in report:
        semantic_quality_loop = report["semantic_quality_loop"]
        semantic_quality_loop["ready"] = False
        semantic_quality_loop["status"] = "stale_after_semantic_review"
        semantic_quality_loop["stale"] = True
        semantic_quality_loop["stale_reason"] = (
            "A newer semantic-review report was written after the semantic quality loop summary. "
            "Use semantic_fidelity as the latest review result, or rerun adapt-novel with --semantic-quality-loop."
        )
        semantic_quality_loop["latest_semantic_fidelity_ready"] = semantic_report.get("ready", False)
        semantic_quality_loop["latest_semantic_fidelity_status_counts"] = status_counts
        semantic_quality_loop["latest_semantic_fidelity_report_path"] = str(report_path)
        report["semantic_quality_loop"] = semantic_quality_loop
    quality_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def _append_semantic_plan_repair_report(quality_report_path: Path, report_path: Path, repair_report: dict) -> None:
    if not quality_report_path.exists():
        return
    report = json.loads(quality_report_path.read_text(encoding="utf-8"))
    report["semantic_plan_repair"] = {
        "manifest_path": str(report_path),
        "status": repair_report.get("status", ""),
        "repair_count": repair_report.get("repair_count", 0),
        "repaired_shot_ids": repair_report.get("repaired_shot_ids", []),
        "plan_path": repair_report.get("plan_path", ""),
        "backup_plan_path": repair_report.get("backup_plan_path", ""),
        "next_command": repair_report.get("next_command", ""),
        "next_all_reports_command": repair_report.get("next_all_reports_command", ""),
        "needs_rerender": repair_report.get("repair_count", 0) > 0 and repair_report.get("status") != "dry_run",
    }
    quality_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def _append_regeneration_plan_report(quality_report_path: Path, regeneration_plan_path: Path, regeneration_plan: dict) -> None:
    if not quality_report_path.exists():
        return
    report = json.loads(quality_report_path.read_text(encoding="utf-8"))
    report["regeneration_plan"] = {
        "manifest_path": str(regeneration_plan_path),
        "status": regeneration_plan.get("status", ""),
        "action_count": regeneration_plan.get("action_count", 0),
        "direct_rerender_action_count": regeneration_plan.get("direct_rerender_action_count", 0),
        "plan_repair_action_count": regeneration_plan.get("plan_repair_action_count", 0),
        "action_type_counts": regeneration_plan.get("action_type_counts", {}),
        "action_status_counts": regeneration_plan.get("action_status_counts", {}),
        "selected_shot_ids": regeneration_plan.get("selected_shot_ids", []),
        "plan_repair_shot_ids": regeneration_plan.get("plan_repair_shot_ids", []),
        "default_all_reports_command": regeneration_plan.get("default_all_reports_command", ""),
        "ready": regeneration_plan.get("status") == "no_action_needed",
    }
    quality_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def _update_run_manifest(run_dir: Path, report_path: Path) -> None:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["review_semantic_fidelity_report_path"] = str(report_path)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _semantic_status_counts(shot_reports: list[dict]) -> dict[str, int]:
    counts = {key: 0 for key in SEMANTIC_STATUS_KEYS}
    for report in shot_reports:
        status = report.get("semantic_fidelity_status", "review")
        counts[status] = counts.get(status, 0) + 1
    return counts


def _action_type_counts(actions: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for action in actions:
        issue_type = action.get("issue_type", "unknown")
        counts[issue_type] = counts.get(issue_type, 0) + 1
    return counts


def _action_status_counts(actions: list[dict]) -> dict[str, int]:
    counts = {"review": 0, "warning": 0}
    for action in actions:
        status = action.get("status", "review")
        counts[status] = counts.get(status, 0) + 1
    return counts


def _unique_action_shot_ids(actions: list[dict]) -> list[str]:
    shot_ids: set[str] = set()
    for action in actions:
        shot_ids.update(shot_id for shot_id in action.get("target_shot_ids", []) if shot_id)
        if action.get("shot_id"):
            shot_ids.add(action["shot_id"])
    return sorted(shot_ids)


def _regeneration_status(actions: list[dict]) -> str:
    if not actions:
        return "no_action_needed"
    has_direct_rerender = any(action.get("can_rerender_directly", True) for action in actions)
    has_plan_repair = any(action.get("requires_plan_repair", False) for action in actions)
    if has_direct_rerender and has_plan_repair:
        return "needs_regeneration_and_plan_repair"
    if has_plan_repair:
        return "needs_plan_repair"
    return "needs_regeneration"


def _rerender_command(run_dir: Path, *, shot_ids: list[str], reuse_audio: bool = True) -> str:
    parts = ["python", "-m", "storycell.cli", "rerender-shots", "--run-dir", str(run_dir)]
    for shot_id in shot_ids:
        parts.extend(["--shot-id", shot_id])
    if reuse_audio:
        parts.append("--reuse-audio")
    return " ".join(shlex.quote(part) for part in parts)


def _rerender_all_reports_command(run_dir: Path) -> str:
    parts = [
        "python",
        "-m",
        "storycell.cli",
        "rerender-shots",
        "--run-dir",
        str(run_dir),
        "--from-all-reports",
        "--reuse-audio",
    ]
    return " ".join(shlex.quote(part) for part in parts)


def _plan_path_from_manifest(run_dir: Path) -> Path:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        return run_dir / "plan.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return _resolve_run_path(run_dir, manifest.get("plan_path") or "plan.json")


def _resolve_run_path(run_dir: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    if path.exists():
        return path.resolve()
    candidate = run_dir / path
    if candidate.exists():
        return candidate.resolve()
    return candidate


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, tuple):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        if not value.strip():
            return []
        return [part.strip() for part in re.split(r"[;；\n]+", value) if part.strip()]
    return [str(value).strip()] if str(value).strip() else []


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _extract_json_object(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            value, _end = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return {}


def _coerce_character_match(value: Any, expected: dict) -> bool:
    expected_names = _string_list(expected.get("characters", []))
    if isinstance(value, bool):
        return value
    if isinstance(value, list):
        visible_text = " ".join(str(item) for item in value)
        if expected_names:
            return all(_character_name_visible_in_text(name, visible_text) for name in expected_names)
        return bool(value)
    return _coerce_match_bool(value, expected_terms=expected_names)


def _coerce_action_match(value: Any, expected: dict) -> bool:
    action_terms = [
        expected.get("planned_action", ""),
        expected.get("source_beat", ""),
    ]
    return _coerce_match_bool(value, expected_terms=action_terms)


def _coerce_match_bool(value: Any, expected_terms: list[str] | None = None) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, list):
        return any(_coerce_match_bool(item, expected_terms=expected_terms) for item in value)
    if not isinstance(value, str):
        return False
    text = value.strip()
    if not text:
        return False
    lower = text.lower()
    explicit_true = {"true", "yes", "1", "pass", "match", "matched", "matches", "aligned", "visible"}
    explicit_false = {"false", "no", "0", "fail", "failed", "mismatch", "not matched", "not visible", "absent"}
    if lower in explicit_true:
        return True
    if lower in explicit_false:
        return False
    negative_markers = ["does not match", "do not match", "not match", "not visible", "not present", "missing", "absent", "wrong"]
    if any(marker in lower for marker in negative_markers):
        return False
    expected_terms = [term for term in (expected_terms or []) if term]
    if not expected_terms:
        return True
    for term in expected_terms:
        if _has_shared_semantic_terms(text, term):
            return True
    return False


def _has_shared_semantic_terms(value: str, expected: str) -> bool:
    if not value or not expected:
        return False
    if expected in value or value in expected:
        return True
    value_terms = set(_semantic_terms(value))
    expected_terms = set(_semantic_terms(expected))
    if not value_terms or not expected_terms:
        return False
    return len(value_terms & expected_terms) >= min(2, len(expected_terms))


def _semantic_terms(text: str) -> list[str]:
    terms = re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}|[\u4e00-\u9fff]{2,}", text)
    stopwords = {"the", "and", "with", "visible", "scene", "frame", "frames", "action", "location"}
    return [term.lower() for term in terms if term.lower() not in stopwords]


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1", "pass", "match", "matched"}
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def _coerce_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _truncate(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "..."
