from __future__ import annotations

from pathlib import Path
import hashlib
import json
import re
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .models import Character, Shot, StoryPlan
from .shot_context import shot_sequence_context, shot_sequence_prompt


SHOT_REFERENCE_SIGNATURE_VERSION = 16
I2V_REFERENCE_STYLES = {"auto", "cinematic", "anime", "layout"}
SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


class VideoBackend:
    name = "base"
    renders_dialogue_text = False

    def prepare_run(self, plan: StoryPlan, output_dir: Path) -> None:
        return None

    def generate(self, plan: StoryPlan, shot: Shot, output_path: Path) -> Path:
        raise NotImplementedError

    def release_resources(self) -> None:
        return None


class StoryboardVideoBackend(VideoBackend):
    """Fast deterministic video backend that validates orchestration without model inference."""

    name = "storyboard"
    renders_dialogue_text = True

    def __init__(self, width: int = 854, height: int = 480, fps: int = 24) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.font = _load_font(24)
        self.small_font = _load_font(18)
        self.title_font = _load_font(30)

    def generate(self, plan: StoryPlan, shot: Shot, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frame_count = max(1, int(round(shot.duration_seconds * self.fps)))
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (self.width, self.height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not open video writer for {output_path}")

        palette = _shot_palette(shot.id)
        for frame_index in range(frame_count):
            progress = frame_index / max(1, frame_count - 1)
            frame = self._draw_frame(plan, shot, progress, palette)
            writer.write(cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR))
        writer.release()
        if output_path.stat().st_size <= 0:
            raise RuntimeError(f"Generated empty video file: {output_path}")
        return output_path

    def _draw_frame(self, plan: StoryPlan, shot: Shot, progress: float, palette: tuple[tuple[int, int, int], ...]) -> Image.Image:
        image = Image.new("RGB", (self.width, self.height), palette[0])
        draw = ImageDraw.Draw(image)

        self._draw_city_and_greenhouse(draw, progress, palette)
        self._draw_lin(draw, shot, progress)
        self._draw_beacon(draw, shot, progress)
        self._draw_signal(draw, shot, progress)
        self._draw_overlay(draw, plan, shot)
        return image

    def _draw_city_and_greenhouse(self, draw: ImageDraw.ImageDraw, progress: float, palette: tuple[tuple[int, int, int], ...]) -> None:
        width, height = self.width, self.height
        top = _lerp_color(palette[0], (20, 25, 34), progress * 0.4)
        bottom = _lerp_color((23, 33, 31), palette[1], 0.25)
        for y in range(height):
            ratio = y / max(1, height - 1)
            color = _lerp_color(top, bottom, ratio)
            draw.line([(0, y), (width, y)], fill=color)

        for x in range(40, width, 120):
            building_height = 120 + (x % 5) * 28
            draw.rectangle([x, height - building_height, x + 82, height], fill=(17, 21, 28))
            for wy in range(height - building_height + 18, height - 20, 28):
                for wx in range(x + 12, x + 70, 24):
                    lit = (wx + wy + int(progress * 10)) % 7 == 0
                    fill = (126, 166, 184) if lit else (31, 38, 48)
                    draw.rectangle([wx, wy, wx + 9, wy + 12], fill=fill)

        draw.rectangle([18, 70, width - 18, height - 42], outline=(83, 105, 99), width=3)
        for x in range(28, width - 18, 72):
            draw.line([x, 70, x + 30, height - 42], fill=(62, 80, 76), width=1)
        for y in range(110, height - 42, 62):
            draw.line([18, y, width - 18, y], fill=(62, 80, 76), width=1)
        draw.rectangle([0, height - 72, width, height], fill=(22, 31, 28))

        for x in range(70, width - 70, 90):
            sway = int(np.sin(progress * np.pi * 2 + x) * 4)
            draw.line([x, height - 70, x + sway, height - 128], fill=(68, 110, 80), width=3)
            draw.ellipse([x + sway - 16, height - 146, x + sway + 16, height - 118], fill=(58, 124, 82))

    def _draw_lin(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float) -> None:
        cx = int(self.width * (0.34 if shot.id in {"shot_001", "shot_005"} else 0.46))
        if shot.id == "shot_001":
            cx = int(120 + progress * 85)
        cy = int(self.height * 0.67)
        bob = int(np.sin(progress * np.pi * 2) * 3)

        draw.ellipse([cx - 34, cy - 154 + bob, cx + 34, cy - 86 + bob], fill=(178, 139, 111), outline=(62, 45, 40), width=2)
        draw.pieslice([cx - 42, cy - 164 + bob, cx + 42, cy - 88 + bob], 180, 360, fill=(24, 24, 24))
        draw.line([cx - 14, cy - 121 + bob, cx - 2, cy - 119 + bob], fill=(34, 32, 32), width=2)
        draw.line([cx + 8, cy - 119 + bob, cx + 20, cy - 121 + bob], fill=(34, 32, 32), width=2)
        mouth_y = cy - 102 + bob
        if shot.id == "shot_005":
            draw.arc([cx - 13, mouth_y - 7, cx + 13, mouth_y + 7], 10, 170, fill=(80, 40, 45), width=2)
        else:
            draw.line([cx - 12, mouth_y, cx + 12, mouth_y], fill=(80, 40, 45), width=2)

        draw.polygon(
            [
                (cx - 56, cy - 82 + bob),
                (cx + 56, cy - 82 + bob),
                (cx + 76, cy + 58 + bob),
                (cx - 74, cy + 58 + bob),
            ],
            fill=(70, 88, 56),
            outline=(31, 42, 33),
        )
        draw.polygon(
            [
                (cx - 30, cy - 76 + bob),
                (cx + 28, cy - 76 + bob),
                (cx + 46, cy + 55 + bob),
                (cx - 44, cy + 55 + bob),
            ],
            fill=(78, 82, 84),
        )
        draw.ellipse([cx - 7, cy - 24 + bob, cx + 7, cy - 10 + bob], fill=(174, 130, 65))

        if shot.id in {"shot_002", "shot_004"}:
            draw.line([cx - 58, cy - 20 + bob, cx - 128, cy + 18], fill=(148, 118, 79), width=8)
            draw.line([cx + 58, cy - 18 + bob, cx + 132, cy + 18], fill=(148, 118, 79), width=8)

    def _draw_beacon(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float) -> None:
        bx = int(self.width * 0.73)
        by = int(self.height * 0.38)
        pulse = 0.45 + 0.55 * np.sin(progress * np.pi * 4) ** 2
        if shot.id == "shot_004":
            pulse = min(1.0, 0.25 + progress)
        if shot.id == "shot_005":
            pulse = 0.8 + 0.2 * np.sin(progress * np.pi * 8) ** 2

        radius = int(34 + pulse * 28)
        glow = (230, int(151 + pulse * 60), 66)
        draw.ellipse([bx - radius, by - radius, bx + radius, by + radius], fill=(76, 54, 35))
        draw.ellipse([bx - 24, by - 24, bx + 24, by + 24], fill=glow, outline=(255, 214, 137), width=2)
        draw.rectangle([bx - 34, by + 26, bx + 34, by + 58], fill=(48, 54, 50), outline=(111, 126, 113))

    def _draw_signal(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float) -> None:
        if shot.id not in {"shot_003", "shot_005"}:
            return
        start = (int(self.width * 0.72), int(self.height * 0.38))
        end = (int(self.width * 0.88), int(self.height * 0.23))
        if shot.id == "shot_003":
            alpha = 0.3 + 0.7 * np.sin(progress * np.pi * 6) ** 2
            color = (int(140 + alpha * 80), int(180 + alpha * 45), int(200 + alpha * 40))
            draw.line([end[0] - 28, end[1], end[0] + 28, end[1]], fill=color, width=3)
            draw.line([end[0], end[1] - 22, end[0], end[1] + 22], fill=color, width=3)
        else:
            for i in range(6):
                r = int(24 + i * 22 + progress * 28)
                color = (190, 145, 73) if i % 2 == 0 else (105, 150, 170)
                draw.arc([start[0] - r, start[1] - r, start[0] + r, start[1] + r], 310, 355, fill=color, width=2)
            for i in range(7):
                x = int(self.width * (0.58 + i * 0.055))
                y = int(self.height * (0.18 + (i % 3) * 0.06))
                if progress > i * 0.09:
                    draw.rectangle([x, y, x + 18, y + 22], fill=(132, 174, 192))

    def _draw_overlay(self, draw: ImageDraw.ImageDraw, plan: StoryPlan, shot: Shot) -> None:
        draw.rectangle([0, 0, self.width, 58], fill=(12, 16, 20))
        draw.text((18, 12), f"{plan.title} / {shot.id}: {shot.title}", fill=(232, 224, 207), font=self.title_font)

        lower_top = self.height - 118
        draw.rectangle([0, lower_top, self.width, self.height], fill=(10, 13, 15))
        dialogue = _display_dialogue(shot).replace("Lin:", "LIN:")
        lines = _wrap_text(dialogue, self.font, self.width - 52)
        for i, line in enumerate(lines[:2]):
            draw.text((24, lower_top + 18 + i * 30), line, fill=(238, 232, 216), font=self.font)
        meta = f"{shot.camera} | {shot.mood}"
        meta_lines = _wrap_text(meta, self.small_font, self.width - 52)
        draw.text((24, lower_top + 82), meta_lines[0], fill=(155, 173, 172), font=self.small_font)


class NovelAnimaticVideoBackend(VideoBackend):
    """Render novel-derived shots as a readable TV/manju animatic."""

    renders_dialogue_text = True

    def __init__(
        self,
        mode: str,
        width: int = 854,
        height: int = 480,
        fps: int = 24,
        concept_dir: Path | None = None,
        reference_profile: str = "normal",
    ) -> None:
        if mode not in {"manju", "tv-animatic"}:
            raise ValueError(f"Unsupported novel animatic mode: {mode}")
        self.name = mode
        self.mode = mode
        self.width = width
        self.height = height
        self.fps = fps
        self.concept_dir = concept_dir
        self.reference_profile = reference_profile
        self.character_reference_images: dict[str, Path] = {}
        ui_scale = max(0.48, min(width / 854, height / 480))
        self.font = _load_font(max(14, min(25, int(25 * ui_scale))))
        self.small_font = _load_font(max(11, min(18, int(18 * ui_scale))))
        self.title_font = _load_font(max(16, min(30, int(30 * ui_scale))))
        self.caption_font = _load_font(max(13, min(22, int(22 * ui_scale))))

    def render_still(self, plan: StoryPlan, shot: Shot, progress: float = 0.5, include_text: bool = True) -> Image.Image:
        characters = _characters_for_shot(plan.characters, shot)
        palette = _novel_palette(shot.location + shot.mood + shot.id)
        return self._draw_frame(plan, shot, characters, progress, palette, include_text=include_text)

    def render_character_reference(self, character: Character, include_text: bool = False) -> Image.Image:
        if self.reference_profile.startswith("i2v-") and self.reference_profile != "i2v-layout":
            return self._render_concept_character_reference(character, include_text=include_text)
        palette = _novel_palette(character.name + character.appearance + character.wardrobe)
        image = Image.new("RGB", (self.width, self.height), palette[0])
        draw = ImageDraw.Draw(image)
        for y in range(self.height):
            ratio = y / max(1, self.height - 1)
            draw.line([(0, y), (self.width, y)], fill=_lerp_color(palette[0], palette[1], ratio))

        floor_y = int(self.height * 0.84)
        draw.rectangle([0, floor_y, self.width, self.height], fill=_lerp_color(palette[1], (5, 7, 10), 0.45))
        for x in range(40, self.width, 90):
            draw.line([x, floor_y, x + 32, self.height], fill=_lerp_color(palette[2], (15, 18, 22), 0.55), width=1)

        coat, skin, hair, _line = _character_palette(character, self.mode)
        swatch_y = max(18, int(self.height * 0.06))
        swatch_size = max(18, min(34, self.width // 18))
        for index, color in enumerate([coat, skin, hair]):
            x0 = int(self.width * 0.08) + index * int(swatch_size * 1.45)
            draw.rectangle([x0, swatch_y, x0 + swatch_size, swatch_y + swatch_size], fill=color, outline=(224, 216, 198))

        if self.height > self.width:
            poses = [
                (self.width // 2, int(self.height * 0.37), 1.0),
                (int(self.width * 0.34), int(self.height * 0.78), 0.78),
                (int(self.width * 0.66), int(self.height * 0.78), 0.78),
            ]
        else:
            poses = [
                (int(self.width * 0.26), int(self.height * 0.82), 0.78),
                (int(self.width * 0.50), int(self.height * 0.82), 1.0),
                (int(self.width * 0.74), int(self.height * 0.82), 0.78),
            ]
        for cx, ground, scale in poses:
            _draw_character_card(draw, character, cx, ground, scale, self.mode, show_label=False)

        if include_text:
            self._draw_reference_text(draw, character.name)
        return image

    def render_scene_reference(self, shot: Shot, progress: float = 0.5, include_text: bool = False) -> Image.Image:
        if self.reference_profile.startswith("i2v-") and self.reference_profile != "i2v-layout":
            return self._render_concept_scene_reference(shot, progress=progress, include_text=include_text)
        palette = _novel_palette("scene-reference:" + shot.location + shot.mood)
        image = Image.new("RGB", (self.width, self.height), palette[0])
        draw = ImageDraw.Draw(image)
        self._draw_background(draw, shot, progress, palette)
        self._draw_key_prop(draw, shot, progress, palette)
        if self.mode == "manju":
            self._draw_manju_frame(draw, shot, progress)
        else:
            self._draw_tv_frame(draw, shot, progress)
        if include_text:
            self._draw_reference_text(draw, shot.location)
        return image

    def _render_concept_character_reference(self, character: Character, include_text: bool = False) -> Image.Image:
        style = "anime" if self.reference_profile == "i2v-anime" else "cinematic"
        palette = _novel_palette("concept-character:" + style + character.name + character.appearance + character.wardrobe)
        image = Image.new("RGB", (self.width, self.height), palette[0])
        draw = ImageDraw.Draw(image)
        if style == "anime":
            top = _lerp_color(palette[0], (42, 48, 68), 0.35)
            bottom = _lerp_color(palette[1], (92, 88, 118), 0.38)
            rim = (235, 216, 255)
            paper = (236, 232, 224)
        else:
            top = _lerp_color(palette[0], (18, 22, 27), 0.58)
            bottom = _lerp_color(palette[1], (56, 49, 44), 0.48)
            rim = (232, 206, 157)
            paper = (222, 218, 205)
        for y in range(self.height):
            ratio = y / max(1, self.height - 1)
            draw.line([(0, y), (self.width, y)], fill=_lerp_color(top, bottom, ratio))
        floor_y = int(self.height * 0.82)
        draw.rectangle([0, floor_y, self.width, self.height], fill=_lerp_color(bottom, (6, 8, 12), 0.35))
        for x in range(-40, self.width + 40, max(56, self.width // 9)):
            draw.line([x, floor_y, x + int(self.width * 0.10), self.height], fill=_lerp_color(rim, (18, 18, 20), 0.62), width=1)
        for r in range(max(self.width, self.height) // 5, max(self.width, self.height), max(34, self.width // 18)):
            draw.ellipse(
                [self.width // 2 - r, int(self.height * 0.34) - r, self.width // 2 + r, int(self.height * 0.34) + r],
                outline=_lerp_color(rim, top, min(0.92, r / max(self.width, self.height))),
                width=1,
            )

        coat, skin, hair, line = _character_palette(character, self.mode)
        if style == "anime":
            coat = _lerp_color(coat, (82, 74, 156), 0.28)
            skin = _lerp_color(skin, (244, 208, 188), 0.35)
            hair = _lerp_color(hair, (32, 24, 46), 0.25)
            line = (22, 21, 36)
        else:
            coat = _lerp_color(coat, (44, 54, 63), 0.35)
            skin = _lerp_color(skin, (218, 174, 138), 0.18)
            hair = _lerp_color(hair, (16, 15, 14), 0.22)
            line = (24, 23, 22)

        center_x = self.width // 2
        ground = int(self.height * 0.86)
        scale = max(0.86, min(1.45, min(self.width / 720, self.height / 760) * 1.22))
        self._draw_concept_actor(draw, character, center_x, ground, scale, coat, skin, hair, line, style)

        side_x = int(self.width * 0.08)
        side_y = int(self.height * 0.10)
        swatch = max(16, min(36, self.width // 22))
        for index, color in enumerate([coat, skin, hair, rim]):
            x0 = side_x
            y0 = side_y + index * int(swatch * 1.35)
            draw.rectangle([x0, y0, x0 + swatch, y0 + swatch], fill=color, outline=paper, width=2)
        for i in range(5):
            yy = int(self.height * (0.16 + i * 0.055))
            draw.line([int(self.width * 0.78), yy, int(self.width * 0.92), yy], fill=_lerp_color(paper, bottom, 0.32), width=2)
        if include_text:
            self._draw_reference_text(draw, character.name)
        return image

    def _draw_concept_actor(
        self,
        draw: ImageDraw.ImageDraw,
        character: Character,
        cx: int,
        ground: int,
        scale: float,
        coat: tuple[int, int, int],
        skin: tuple[int, int, int],
        hair: tuple[int, int, int],
        line: tuple[int, int, int],
        style: str,
    ) -> None:
        shadow_w = int(88 * scale)
        draw.ellipse([cx - shadow_w, ground - int(16 * scale), cx + shadow_w, ground + int(18 * scale)], fill=(6, 7, 10))
        body_h = int(210 * scale)
        shoulder_w = int(92 * scale)
        waist_w = int(52 * scale)
        neck_y = ground - body_h
        head_r = int(38 * scale)
        head_cy = neck_y - head_r + int(12 * scale)
        trouser = _lerp_color(coat, (18, 22, 28), 0.58)
        accent = _lerp_color(coat, (232, 214, 160), 0.25 if style == "cinematic" else 0.42)

        coat_poly = [
            (cx - shoulder_w, neck_y + int(28 * scale)),
            (cx + shoulder_w, neck_y + int(28 * scale)),
            (cx + int(shoulder_w * 0.72), ground - int(54 * scale)),
            (cx + waist_w, ground - int(14 * scale)),
            (cx - waist_w, ground - int(14 * scale)),
            (cx - int(shoulder_w * 0.72), ground - int(54 * scale)),
        ]
        draw.polygon(coat_poly, fill=coat, outline=line)
        inner = _lerp_color(coat, (232, 230, 220), 0.50)
        draw.polygon(
            [
                (cx - int(34 * scale), neck_y + int(44 * scale)),
                (cx + int(34 * scale), neck_y + int(44 * scale)),
                (cx + int(24 * scale), ground - int(70 * scale)),
                (cx - int(24 * scale), ground - int(70 * scale)),
            ],
            fill=inner,
            outline=_lerp_color(line, inner, 0.35),
        )
        lapel_y = neck_y + int(34 * scale)
        draw.polygon([(cx - int(12 * scale), lapel_y), (cx - int(56 * scale), lapel_y + int(24 * scale)), (cx - int(20 * scale), ground - int(68 * scale))], fill=_lerp_color(coat, (255, 255, 255), 0.18), outline=line)
        draw.polygon([(cx + int(12 * scale), lapel_y), (cx + int(56 * scale), lapel_y + int(24 * scale)), (cx + int(20 * scale), ground - int(68 * scale))], fill=_lerp_color(coat, (255, 255, 255), 0.18), outline=line)

        arm_w = max(6, int(12 * scale))
        left_hand = (cx - int(106 * scale), ground - int(82 * scale))
        right_hand = (cx + int(106 * scale), ground - int(82 * scale))
        draw.line([(cx - shoulder_w + int(8 * scale), neck_y + int(42 * scale)), (cx - int(96 * scale), ground - int(118 * scale)), left_hand], fill=coat, width=arm_w, joint="curve")
        draw.line([(cx + shoulder_w - int(8 * scale), neck_y + int(42 * scale)), (cx + int(96 * scale), ground - int(118 * scale)), right_hand], fill=coat, width=arm_w, joint="curve")
        hand_r = max(5, int(9 * scale))
        draw.ellipse([left_hand[0] - hand_r, left_hand[1] - hand_r, left_hand[0] + hand_r, left_hand[1] + hand_r], fill=skin, outline=line, width=2)
        draw.ellipse([right_hand[0] - hand_r, right_hand[1] - hand_r, right_hand[0] + hand_r, right_hand[1] + hand_r], fill=skin, outline=line, width=2)
        draw.line([cx - int(20 * scale), ground - int(14 * scale), cx - int(28 * scale), ground + int(2 * scale)], fill=trouser, width=max(7, int(13 * scale)))
        draw.line([cx + int(20 * scale), ground - int(14 * scale), cx + int(28 * scale), ground + int(2 * scale)], fill=trouser, width=max(7, int(13 * scale)))
        draw.line([cx - int(46 * scale), ground + int(1 * scale), cx - int(12 * scale), ground + int(1 * scale)], fill=line, width=max(3, int(5 * scale)))
        draw.line([cx + int(12 * scale), ground + int(1 * scale), cx + int(46 * scale), ground + int(1 * scale)], fill=line, width=max(3, int(5 * scale)))

        draw.ellipse([cx - head_r, head_cy - head_r, cx + head_r, head_cy + head_r], fill=skin, outline=line, width=max(2, int(3 * scale)))
        hair_box = [cx - head_r - int(10 * scale), head_cy - head_r - int(10 * scale), cx + head_r + int(10 * scale), head_cy + int(10 * scale)]
        draw.pieslice(hair_box, 178, 360, fill=hair, outline=line)
        for i in range(5 if style == "anime" else 3):
            strand_x = cx - int(26 * scale) + i * int(13 * scale)
            draw.polygon(
                [(strand_x, head_cy - head_r + int(2 * scale)), (strand_x + int(14 * scale), head_cy - head_r + int(6 * scale)), (strand_x + int(4 * scale), head_cy - int(2 * scale))],
                fill=hair,
            )
        eye_y = head_cy - int(4 * scale)
        if style == "anime":
            eye_w = int(10 * scale)
            draw.ellipse([cx - int(18 * scale) - eye_w, eye_y - int(5 * scale), cx - int(18 * scale) + eye_w, eye_y + int(7 * scale)], fill=line)
            draw.ellipse([cx + int(18 * scale) - eye_w, eye_y - int(5 * scale), cx + int(18 * scale) + eye_w, eye_y + int(7 * scale)], fill=line)
            draw.ellipse([cx - int(15 * scale), eye_y - int(4 * scale), cx - int(10 * scale), eye_y + int(1 * scale)], fill=(240, 244, 255))
            draw.ellipse([cx + int(21 * scale), eye_y - int(4 * scale), cx + int(26 * scale), eye_y + int(1 * scale)], fill=(240, 244, 255))
        else:
            draw.line([cx - int(28 * scale), eye_y, cx - int(10 * scale), eye_y + int(2 * scale)], fill=line, width=max(2, int(3 * scale)))
            draw.line([cx + int(10 * scale), eye_y + int(2 * scale), cx + int(28 * scale), eye_y], fill=line, width=max(2, int(3 * scale)))
        draw.arc([cx - int(18 * scale), head_cy + int(14 * scale), cx + int(18 * scale), head_cy + int(30 * scale)], 18, 162, fill=(112, 47, 54), width=max(2, int(3 * scale)))
        draw.line([cx - int(42 * scale), neck_y + int(52 * scale), cx + int(42 * scale), neck_y + int(52 * scale)], fill=accent, width=max(2, int(4 * scale)))

    def _render_concept_scene_reference(self, shot: Shot, progress: float = 0.5, include_text: bool = False) -> Image.Image:
        style = "anime" if self.reference_profile == "i2v-anime" else "cinematic"
        palette = _novel_palette("concept-scene:" + style + shot.location + shot.mood)
        image = Image.new("RGB", (self.width, self.height), palette[0])
        draw = ImageDraw.Draw(image)
        self._draw_background(draw, shot, progress, palette)
        self._draw_key_prop(draw, shot, progress, palette)
        overlay = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        if style == "anime":
            odraw.rectangle([0, 0, self.width, self.height], fill=(42, 38, 92, 34))
            for i in range(9):
                x = int(self.width * (0.08 + i * 0.11))
                odraw.line([x, 0, x - int(self.width * 0.15), self.height], fill=(255, 232, 185, 26), width=2)
        else:
            odraw.rectangle([0, 0, self.width, self.height], fill=(10, 12, 16, 38))
            odraw.ellipse([int(self.width * 0.08), int(self.height * 0.05), int(self.width * 0.92), int(self.height * 1.04)], outline=(230, 200, 150, 34), width=max(8, self.width // 42))
        image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
        draw = ImageDraw.Draw(image)
        if style == "anime":
            self._draw_anime_finish_lines(draw)
        else:
            self._draw_cinematic_finish(draw)
        if include_text:
            self._draw_reference_text(draw, shot.location)
        return image

    def _draw_anime_finish_lines(self, draw: ImageDraw.ImageDraw) -> None:
        for i in range(12):
            y = int(self.height * (0.10 + i * 0.065))
            draw.line([int(self.width * 0.04), y, int(self.width * 0.22), y - 8], fill=(245, 239, 226), width=1)
            draw.line([int(self.width * 0.78), y + 6, int(self.width * 0.96), y - 3], fill=(245, 239, 226), width=1)

    def _draw_cinematic_finish(self, draw: ImageDraw.ImageDraw) -> None:
        for i in range(7):
            x = int(self.width * (0.14 + i * 0.12))
            draw.ellipse([x - 3, int(self.height * 0.11), x + 3, int(self.height * 0.12)], fill=(232, 202, 142))
        draw.rectangle([0, 0, self.width, max(2, int(self.height * 0.015))], fill=(8, 10, 13))
        draw.rectangle([0, self.height - max(2, int(self.height * 0.015)), self.width, self.height], fill=(8, 10, 13))

    def prepare_run(self, plan: StoryPlan, output_dir: Path) -> None:
        _write_visual_reference_assets(plan, output_dir, self, concept_dir=self.concept_dir)

    def generate(self, plan: StoryPlan, shot: Shot, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frame_count = max(1, int(round(shot.duration_seconds * self.fps)))
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (self.width, self.height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not open video writer for {output_path}")

        characters = _characters_for_shot(plan.characters, shot)
        palette = _novel_palette(shot.location + shot.mood + shot.id)
        for frame_index in range(frame_count):
            progress = frame_index / max(1, frame_count - 1)
            frame = self._draw_frame(plan, shot, characters, progress, palette, include_text=True)
            writer.write(cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR))
        writer.release()
        if output_path.stat().st_size <= 0:
            raise RuntimeError(f"Generated empty video file: {output_path}")
        return output_path

    def _draw_frame(
        self,
        plan: StoryPlan,
        shot: Shot,
        characters: list[Character],
        progress: float,
        palette: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]],
        include_text: bool,
    ) -> Image.Image:
        image = Image.new("RGB", (self.width, self.height), palette[0])
        draw = ImageDraw.Draw(image)
        self._draw_background(draw, shot, progress, palette)
        self._draw_key_prop(draw, shot, progress, palette)
        if not self._omit_i2v_character_placeholders(shot, characters):
            self._draw_characters(image, draw, characters, shot, progress, show_labels=False)
        image = self._apply_animatic_camera_move(image, shot, progress)
        draw = ImageDraw.Draw(image)
        if self.mode == "manju":
            self._draw_manju_frame(draw, shot, progress)
        else:
            self._draw_tv_frame(draw, shot, progress)
        if include_text:
            self._draw_text_layers(draw, plan, shot)
        return image

    def _apply_animatic_camera_move(self, image: Image.Image, shot: Shot, progress: float) -> Image.Image:
        if self.reference_profile.startswith("i2v-"):
            return image
        camera_text = " ".join([shot.camera, shot.action, shot.location]).lower()
        if "wide" in camera_text or "establishing" in camera_text or "建立" in camera_text:
            zoom_start, zoom_end = 1.015, 1.045
        elif "close" in camera_text or "特写" in camera_text or "reaction" in camera_text:
            zoom_start, zoom_end = 1.04, 1.095
        else:
            zoom_start, zoom_end = 1.025, 1.07
        zoom = zoom_start + (zoom_end - zoom_start) * progress
        enlarged_w = max(self.width + 2, int(round(self.width * zoom)))
        enlarged_h = max(self.height + 2, int(round(self.height * zoom)))
        enlarged = image.resize((enlarged_w, enlarged_h), Image.Resampling.BICUBIC)
        max_dx = max(0, enlarged_w - self.width)
        max_dy = max(0, enlarged_h - self.height)
        drift_seed = _stable_int(shot.id + shot.location)
        direction = -1 if drift_seed % 2 else 1
        start_x = max_dx // 2 - direction * min(max_dx // 3, int(self.width * 0.018))
        end_x = max_dx // 2 + direction * min(max_dx // 3, int(self.width * 0.018))
        start_y = max_dy // 2 + min(max_dy // 4, int(self.height * 0.010))
        end_y = max_dy // 2 - min(max_dy // 4, int(self.height * 0.014))
        left = int(round(start_x + (end_x - start_x) * progress))
        top = int(round(start_y + (end_y - start_y) * progress))
        left = max(0, min(max_dx, left))
        top = max(0, min(max_dy, top))
        return enlarged.crop((left, top, left + self.width, top + self.height))

    def _omit_i2v_character_placeholders(self, shot: Shot, characters: list[Character]) -> bool:
        return self.reference_profile == "i2v-control" and len(characters) >= 2 and self._has_shenli_door_reveal(shot)

    def _is_single_visible_shenli_door_reveal(self, shot: Shot) -> bool:
        return self.reference_profile == "i2v-control" and len(shot.characters) == 1 and "沈梨" in shot.characters and self._has_shenli_door_reveal(shot)

    def _draw_reference_text(self, draw: ImageDraw.ImageDraw, text: str) -> None:
        draw.rectangle([0, 0, self.width, 52], fill=(7, 9, 12))
        for i, line in enumerate(_wrap_text(text, self.title_font, self.width - 36)[:1]):
            draw.text((18, 10 + i * 30), line, fill=(238, 231, 215), font=self.title_font)

    def _draw_background(
        self,
        draw: ImageDraw.ImageDraw,
        shot: Shot,
        progress: float,
        palette: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]],
    ) -> None:
        top, mid, accent = palette
        for y in range(self.height):
            ratio = y / max(1, self.height - 1)
            color = _lerp_color(top, mid, ratio)
            draw.line([(0, y), (self.width, y)], fill=color)

        location = shot.location.lower()
        context = " ".join([shot.location, shot.action, shot.prompt]).lower()
        time_of_day = getattr(shot, "time_of_day", "")
        pawnshop_context = "当铺" in context or "pawnshop" in context or "青石巷" in context
        doorway_context = any(key in context for key in ["门外", "门口", "入口", "推门", "木门", "door", "entrance"])
        if self._has_livestream_space(shot):
            self._draw_livestream_space(draw, shot, progress, accent)
        elif self._has_hospital_space(shot):
            self._draw_hospital_treatment_space(draw, shot, progress, accent)
        elif self._has_courtroom_space(shot):
            self._draw_courtroom_space(draw, shot, progress, accent)
        elif self._has_police_interrogation_space(shot):
            self._draw_police_interrogation_space(draw, shot, progress, accent)
        elif self._has_internet_cafe_space(shot):
            self._draw_internet_cafe_space(draw, shot, progress, accent)
        elif self._has_bus_space(shot):
            self._draw_bus_space(draw, shot, progress, accent)
        elif self._has_mall_shop_space(shot):
            self._draw_mall_shop_space(draw, shot, progress, accent)
        elif self._has_rain_alley_space(shot):
            self._draw_winding_rain_alley(draw, progress, accent)
        elif self._has_home_space(shot):
            self._draw_home_space(draw, shot, progress, accent)
        elif self._has_school_space(shot):
            self._draw_school_space(draw, shot, progress, accent)
        elif self._has_rooftop_space(shot):
            self._draw_rooftop_space(draw, shot, progress, accent)
        elif self._has_traffic_accident_space(shot):
            self._draw_traffic_accident_space(draw, shot, progress, accent)
        elif self._has_wedding_banquet_space(shot):
            self._draw_wedding_banquet_space(draw, shot, progress, accent)
        elif self._has_office_space(shot):
            self._draw_office_space(draw, shot, progress, accent)
        elif self._has_palace_space(shot):
            self._draw_palace_space(draw, shot, progress, accent)
        elif self._has_nature_space(shot):
            self._draw_nature_space(draw, shot, progress, accent)
        elif pawnshop_context and "门外" in shot.location:
            self._draw_pawnshop_exterior(draw, progress, accent)
        elif pawnshop_context and ("门口" in shot.location or "青石巷" in shot.location):
            self._draw_pawnshop_alley_entrance(draw, progress, accent)
        elif doorway_context:
            self._draw_generic_drama_space(draw, progress, accent)
        elif any(key in location for key in ["柜台", "counter"]):
            self._draw_old_shop(draw, progress, accent)
        elif any(key in location for key in ["巷", "street", "rain"]):
            self._draw_rain_street(draw, progress, accent)
        elif any(key in location for key in ["当铺", "店铺", "shop"]):
            self._draw_old_shop(draw, progress, accent)
        else:
            self._draw_generic_drama_space(draw, progress, accent)

        if "night" in shot.continuity.lower() or "夜" in shot.action or "雨" in shot.action:
            for i in range(70):
                x = (i * 37 + int(progress * 80)) % self.width
                y = (i * 19 + int(progress * 120)) % self.height
                draw.line([x, y, x - 14, y + 24], fill=(116, 135, 153), width=1)

    def _draw_pawnshop_alley_entrance(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        horizon = int(self.height * 0.53)
        draw.rectangle([0, horizon, self.width, self.height], fill=(17, 20, 26))
        shop_x0 = int(self.width * 0.11)
        shop_x1 = int(self.width * 0.58)
        shop_w = max(1, shop_x1 - shop_x0)
        draw.rectangle([shop_x0, 74, shop_x1, horizon + 18], fill=(28, 24, 22), outline=(87, 68, 49), width=3)
        left_panel_x0 = shop_x0 + int(shop_w * 0.08)
        left_panel_x1 = shop_x0 + int(shop_w * 0.42)
        draw.rectangle([left_panel_x0, 100, left_panel_x1, horizon + 16], fill=(20, 19, 19), outline=(122, 95, 61), width=3)
        door_gap = 12 + int(np.sin(progress * np.pi) * 6)
        door_hinge_x = left_panel_x1
        door_x1 = shop_x0 + int(shop_w * 0.72)
        draw.polygon(
            [
                (door_hinge_x, 100),
                (door_x1 + door_gap, 112),
                (door_x1 - 6 + door_gap, horizon + 4),
                (door_hinge_x, horizon + 16),
            ],
            fill=(58, 39, 28),
            outline=(136, 96, 57),
        )
        right_panel_x0 = min(door_x1 + int(shop_w * 0.04), shop_x1 - 30)
        right_panel_x1 = shop_x1 - int(shop_w * 0.08)
        if right_panel_x1 > right_panel_x0:
            draw.rectangle([right_panel_x0, 100, right_panel_x1, horizon + 16], fill=(47, 31, 23), outline=(113, 78, 49), width=2)
        sign_w = int((shop_x1 - shop_x0) * 0.48)
        draw.rectangle([shop_x0 + 48, 52, shop_x0 + 48 + sign_w, 84], fill=(46, 30, 20), outline=(126, 91, 55), width=2)
        lamp_x = int(self.width * 0.72)
        lamp_y = 86
        draw.line([lamp_x, lamp_y, lamp_x, horizon + 18], fill=(62, 54, 43), width=4)
        draw.ellipse([lamp_x - 24, lamp_y - 20, lamp_x + 24, lamp_y + 28], fill=(76, 52, 31))
        draw.ellipse([lamp_x - 11, lamp_y - 8, lamp_x + 11, lamp_y + 14], fill=(223, 157, 70))
        for r in range(36, 132, 24):
            draw.ellipse([lamp_x - r, lamp_y + 2 - r, lamp_x + r, lamp_y + 2 + r], outline=_lerp_color(accent, (31, 26, 22), r / 132), width=1)
        for i in range(4):
            y = horizon + 34 + i * 35
            draw.line([0, y, self.width, y + int(np.sin(progress * np.pi * 2 + i) * 4)], fill=(48, 52, 58), width=2)

    def _draw_rain_street(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        horizon = int(self.height * 0.56)
        draw.rectangle([0, horizon, self.width, self.height], fill=(19, 22, 28))
        for x in range(20, self.width, 130):
            draw.polygon([(x, horizon), (x + 88, horizon), (x + 120, self.height), (x - 30, self.height)], fill=(13, 15, 20))
            draw.rectangle([x + 12, horizon - 96, x + 88, horizon], fill=(24, 27, 33), outline=(64, 58, 51))
        for i in range(4):
            y = horizon + 35 + i * 34
            draw.line([0, y, self.width, y + int(np.sin(progress * np.pi * 2 + i) * 5)], fill=(48, 52, 58), width=2)
        lamp_x = int(self.width * 0.78)
        draw.line([lamp_x, 70, lamp_x, horizon], fill=(62, 54, 43), width=4)
        draw.ellipse([lamp_x - 26, 62, lamp_x + 26, 114], fill=(88, 61, 33))
        draw.ellipse([lamp_x - 12, 75, lamp_x + 12, 99], fill=(224, 159, 72))
        for r in range(38, 120, 22):
            draw.ellipse([lamp_x - r, 88 - r, lamp_x + r, 88 + r], outline=_lerp_color(accent, (30, 25, 20), r / 120), width=1)

    def _draw_pawnshop_exterior(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        horizon = int(self.height * 0.58)
        draw.rectangle([0, horizon, self.width, self.height], fill=(18, 20, 25))
        facade_x0 = int(self.width * 0.18)
        facade_x1 = int(self.width * 0.82)
        draw.rectangle([facade_x0, 68, facade_x1, horizon + 30], fill=(31, 25, 22), outline=(90, 70, 50), width=4)
        door_w = int((facade_x1 - facade_x0) * 0.34)
        door_x = int((self.width - door_w) / 2)
        glow = (118, 77, 38)
        draw.rectangle([door_x, 104, door_x + door_w, horizon + 28], fill=glow, outline=(151, 105, 58), width=3)
        open_shift = int(24 + 12 * np.sin(progress * np.pi))
        draw.polygon(
            [
                (door_x, 104),
                (door_x - open_shift, 112),
                (door_x - open_shift + 18, horizon + 12),
                (door_x, horizon + 28),
            ],
            fill=(58, 38, 28),
            outline=(137, 95, 56),
        )
        draw.polygon(
            [
                (door_x + door_w, 104),
                (door_x + door_w + open_shift, 112),
                (door_x + door_w + open_shift - 18, horizon + 12),
                (door_x + door_w, horizon + 28),
            ],
            fill=(58, 38, 28),
            outline=(137, 95, 56),
        )
        threshold = horizon + 28
        draw.polygon([(door_x - 44, threshold), (door_x + door_w + 44, threshold), (door_x + door_w + 90, self.height), (door_x - 90, self.height)], fill=(27, 29, 35))
        draw.line([facade_x0 + 24, horizon + 30, facade_x1 - 24, horizon + 30], fill=(138, 101, 58), width=3)
        for x in range(24, self.width, 90):
            draw.line([x, horizon + 46, x - 42, self.height], fill=(47, 52, 59), width=1)

    def _draw_old_shop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        draw.rectangle([38, 72, self.width - 38, self.height - 86], fill=(35, 25, 22), outline=(91, 70, 50), width=4)
        draw.rectangle([80, 122, self.width - 80, 205], fill=(45, 31, 24), outline=(112, 84, 56), width=3)
        for x in range(105, self.width - 95, 86):
            draw.rectangle([x, 132, x + 42, 192], fill=(25, 20, 18), outline=(76, 59, 45))
        counter_y = int(self.height * 0.67)
        draw.rectangle([0, counter_y, self.width, self.height], fill=(42, 28, 21))
        draw.rectangle([70, counter_y - 18, self.width - 70, counter_y + 20], fill=(74, 48, 31))
        lamp_x = int(self.width * 0.54)
        lamp_y = counter_y - 58
        pulse = 0.55 + 0.45 * np.sin(progress * np.pi * 4) ** 2
        draw.ellipse([lamp_x - 52, lamp_y - 52, lamp_x + 52, lamp_y + 52], fill=(80, 52, 28))
        draw.ellipse([lamp_x - 20, lamp_y - 28, lamp_x + 20, lamp_y + 28], fill=(int(190 + 40 * pulse), int(120 + 50 * pulse), 49))
        draw.rectangle([lamp_x - 28, lamp_y + 30, lamp_x + 28, lamp_y + 46], fill=(63, 44, 31))
        draw.line([lamp_x, lamp_y - 30, lamp_x, lamp_y - 70], fill=accent, width=2)

    def _draw_memory_sickroom(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        self._draw_hospital_treatment_space(draw, None, progress, accent, force_bed=True)

    def _draw_hospital_treatment_space(
        self,
        draw: ImageDraw.ImageDraw,
        shot: Shot | None,
        progress: float,
        accent: tuple[int, int, int],
        *,
        force_bed: bool = False,
    ) -> None:
        text = "" if shot is None else " ".join([shot.action, shot.dialogue, shot.location, shot.prompt])
        wall_top = (44, 49, 54)
        wall_bottom = (82, 70, 62)
        for y in range(self.height):
            ratio = y / max(1, self.height - 1)
            draw.line([(0, y), (self.width, y)], fill=_lerp_color(wall_top, wall_bottom, ratio))
        floor_y = int(self.height * 0.72)
        draw.rectangle([0, floor_y, self.width, self.height], fill=(42, 37, 36))
        cross_x = int(self.width * 0.10)
        cross_y = int(self.height * 0.25)
        cross_w = int(self.width * 0.16)
        cross_h = int(self.height * 0.16)
        draw.rectangle([cross_x, cross_y, cross_x + cross_w, cross_y + cross_h], fill=(226, 230, 224), outline=(112, 122, 126), width=3)
        red = (184, 54, 58)
        draw.rectangle([cross_x + int(cross_w * 0.42), cross_y + 8, cross_x + int(cross_w * 0.58), cross_y + cross_h - 8], fill=red)
        draw.rectangle([cross_x + 8, cross_y + int(cross_h * 0.42), cross_x + cross_w - 8, cross_y + int(cross_h * 0.58)], fill=red)
        if any(key in text for key in ["急诊", "玻璃门", "推开", "门"]) or "emergency" in text.lower():
            door_x0 = int(self.width * 0.34)
            door_y0 = int(self.height * 0.14)
            door_x1 = int(self.width * 0.58)
            door_y1 = int(self.height * 0.70)
            draw.rectangle([door_x0, door_y0, door_x1, door_y1], fill=(74, 90, 98), outline=(201, 220, 224), width=4)
            draw.line([(door_x0 + door_x1) // 2, door_y0, (door_x0 + door_x1) // 2, door_y1], fill=(201, 220, 224), width=2)
            shine = int(10 * np.sin(progress * np.pi))
            draw.line([door_x0 + 18 + shine, door_y0 + 22, door_x1 - 28 + shine, door_y1 - 36], fill=(174, 207, 217), width=3)
            draw.rectangle([door_x0 + 10, door_y1 - 54, door_x1 - 10, door_y1 - 18], fill=(102, 121, 128), outline=(198, 216, 220), width=2)
        window_x = int(self.width * 0.68)
        window_y = 70
        window_w = int(self.width * 0.2)
        window_h = int(self.height * 0.28)
        draw.rectangle([window_x, window_y, window_x + window_w, window_y + window_h], fill=(156, 126, 82), outline=(222, 192, 135), width=3)
        draw.line([window_x + window_w // 2, window_y, window_x + window_w // 2, window_y + window_h], fill=(92, 75, 57), width=2)
        draw.line([window_x, window_y + window_h // 2, window_x + window_w, window_y + window_h // 2], fill=(92, 75, 57), width=2)
        beam_shift = int(np.sin(progress * np.pi) * 10)
        draw.polygon(
            [
                (window_x, window_y + window_h),
                (window_x + window_w, window_y + window_h),
                (int(self.width * 0.48) + beam_shift, floor_y),
                (int(self.width * 0.18) + beam_shift, floor_y),
            ],
            fill=(92, 76, 48),
        )
        draw.rectangle([int(self.width * 0.06), int(self.height * 0.62), int(self.width * 0.35), int(self.height * 0.80)], fill=(61, 68, 74), outline=(176, 184, 185), width=3)
        draw.rectangle([int(self.width * 0.08), int(self.height * 0.57), int(self.width * 0.30), int(self.height * 0.64)], fill=(208, 215, 213), outline=(134, 146, 148), width=2)
        draw.rectangle([int(self.width * 0.12), int(self.height * 0.80), int(self.width * 0.32), int(self.height * 0.84)], fill=(44, 49, 53))
        if force_bed or (shot is not None and self._has_sickbed_patient_shot(shot)):
            self._draw_empty_sickbed(draw)
        monitor_x = int(self.width * 0.78)
        monitor_y = int(self.height * 0.47)
        draw.rectangle([monitor_x, monitor_y, monitor_x + 58, monitor_y + 38], fill=(12, 18, 20), outline=(148, 162, 154), width=3)
        points = []
        for i in range(7):
            x = monitor_x + 8 + i * 7
            y = monitor_y + 20 + ([-2, -2, -14, 9, -1, -1, -7][i])
            points.append((x, y))
        draw.line(points, fill=(86, 220, 128), width=2)

    def _draw_empty_sickbed(self, draw: ImageDraw.ImageDraw) -> None:
        bed_x0 = int(self.width * 0.12)
        bed_y0 = int(self.height * 0.48)
        bed_x1 = int(self.width * 0.62)
        bed_y1 = int(self.height * 0.72)
        draw.rectangle([bed_x0, bed_y0, bed_x1, bed_y1], fill=(55, 58, 67), outline=(151, 138, 116), width=3)
        for rail_x in range(bed_x0 + 20, bed_x1 - 12, 36):
            draw.line([rail_x, bed_y0 + 6, rail_x, bed_y1 - 8], fill=(201, 206, 202), width=2)
        draw.line([bed_x0 + 10, bed_y0 + 18, bed_x1 - 10, bed_y0 + 18], fill=(201, 206, 202), width=3)
        draw.rectangle([bed_x0 + 12, bed_y0 + 14, bed_x0 + 96, bed_y0 + 58], fill=(216, 202, 178), outline=(116, 105, 92), width=2)
        draw.polygon(
            [
                (bed_x0 + 88, bed_y0 + 46),
                (bed_x1 - 18, bed_y0 + 28),
                (bed_x1 + 12, bed_y1),
                (bed_x0 + 54, bed_y1),
            ],
            fill=(107, 123, 142),
            outline=(72, 83, 98),
        )
        stand_x = bed_x1 + 18
        draw.line([stand_x, bed_y0 - 54, stand_x, bed_y1 + 22], fill=(204, 204, 196), width=4)
        draw.line([stand_x - 24, bed_y0 - 54, stand_x + 24, bed_y0 - 54], fill=(204, 204, 196), width=3)
        draw.rectangle([stand_x + 10, bed_y0 - 48, stand_x + 34, bed_y0 - 8], fill=(190, 224, 222), outline=(84, 112, 112), width=2)
        draw.line([stand_x + 22, bed_y0 - 8, bed_x0 + 150, bed_y0 + 62], fill=(181, 213, 210), width=2)

    def _draw_school_space(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float, accent: tuple[int, int, int]) -> None:
        draw.rectangle([0, int(self.height * 0.58), self.width, self.height], fill=(47, 43, 37))
        board_x0 = int(self.width * 0.13)
        board_y0 = int(self.height * 0.16)
        board_x1 = int(self.width * 0.67)
        board_y1 = int(self.height * 0.48)
        draw.rectangle([board_x0, board_y0, board_x1, board_y1], fill=(35, 74, 61), outline=(169, 132, 74), width=5)
        for i in range(4):
            x = int(self.width * (0.08 + i * 0.23))
            y = int(self.height * (0.66 + (i % 2) * 0.09))
            draw.rectangle([x, y, x + int(self.width * 0.16), y + int(self.height * 0.07)], fill=(118, 83, 50), outline=(63, 45, 32), width=2)
            draw.line([x + 10, y + int(self.height * 0.07), x + 4, y + int(self.height * 0.15)], fill=(62, 52, 44), width=3)
            draw.line([x + int(self.width * 0.14), y + int(self.height * 0.07), x + int(self.width * 0.15), y + int(self.height * 0.15)], fill=(62, 52, 44), width=3)
        window_x = int(self.width * 0.72)
        window_y = int(self.height * 0.16)
        window_w = int(self.width * 0.20)
        window_h = int(self.height * 0.32)
        draw.rectangle([window_x, window_y, window_x + window_w, window_y + window_h], fill=(78, 93, 111), outline=(199, 207, 214), width=4)
        draw.line([window_x + window_w // 2, window_y, window_x + window_w // 2, window_y + window_h], fill=(199, 207, 214), width=2)
        draw.line([window_x, window_y + window_h // 2, window_x + window_w, window_y + window_h // 2], fill=(199, 207, 214), width=2)
        if any(key in " ".join([shot.action, shot.location, shot.prompt]) for key in ["操场", "放学", "灯"]):
            for i in range(4):
                px = window_x + 18 + i * 26
                py = window_y + window_h - 20 - i * 4
                draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(235, 199, 108))

    def _draw_bus_space(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float, accent: tuple[int, int, int]) -> None:
        wall_top = (34, 48, 58)
        wall_bottom = (58, 70, 78)
        for y in range(self.height):
            ratio = y / max(1, self.height - 1)
            draw.line([(0, y), (self.width, y)], fill=_lerp_color(wall_top, wall_bottom, ratio))
        floor_y = int(self.height * 0.70)
        draw.rectangle([0, floor_y, self.width, self.height], fill=(42, 45, 48))
        for i in range(3):
            x0 = int(self.width * (0.08 + i * 0.29))
            y0 = int(self.height * 0.16)
            x1 = x0 + int(self.width * 0.23)
            y1 = int(self.height * 0.46)
            draw.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=(86, 105, 124), outline=(196, 207, 214), width=3)
            for streak in range(5):
                sx = x0 + 16 + streak * 18 + int(progress * 18) % 20
                draw.line([sx, y0 + 12, sx - 18, y1 - 8], fill=(146, 169, 187), width=2)
        seat_y = int(self.height * 0.58)
        for x in range(24, self.width, max(96, self.width // 5)):
            draw.rounded_rectangle([x, seat_y, x + int(self.width * 0.14), floor_y + 48], radius=10, fill=(92, 55, 48), outline=(145, 100, 82), width=2)
        draw.line([int(self.width * 0.08), int(self.height * 0.08), int(self.width * 0.92), int(self.height * 0.08)], fill=accent, width=5)
        for x in range(int(self.width * 0.14), int(self.width * 0.90), max(70, self.width // 8)):
            draw.line([x, int(self.height * 0.08), x, int(self.height * 0.28)], fill=(196, 198, 190), width=3)
            draw.ellipse([x - 12, int(self.height * 0.27), x + 12, int(self.height * 0.31)], outline=(220, 210, 166), width=3)

    def _draw_mall_shop_space(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float, accent: tuple[int, int, int]) -> None:
        wall_top = (70, 62, 70)
        wall_bottom = (112, 96, 86)
        for y in range(self.height):
            ratio = y / max(1, self.height - 1)
            draw.line([(0, y), (self.width, y)], fill=_lerp_color(wall_top, wall_bottom, ratio))
        floor_y = int(self.height * 0.68)
        draw.rectangle([0, floor_y, self.width, self.height], fill=(58, 52, 50))
        shelf_x0 = int(self.width * 0.07)
        shelf_x1 = int(self.width * 0.42)
        draw.rectangle([shelf_x0, int(self.height * 0.16), shelf_x1, floor_y + 10], fill=(73, 54, 45), outline=(152, 119, 80), width=3)
        for row in range(4):
            y = int(self.height * 0.22) + row * int(self.height * 0.10)
            draw.line([shelf_x0 + 12, y, shelf_x1 - 12, y], fill=(183, 145, 92), width=3)
            for col in range(4):
                x = shelf_x0 + 24 + col * max(30, (shelf_x1 - shelf_x0 - 54) // 4)
                draw.rounded_rectangle([x, y - 28, x + 24, y - 4], radius=4, fill=_lerp_color(accent, (210, 160, 112), (row + col) / 8), outline=(86, 70, 58))
        counter_y = int(self.height * 0.70)
        draw.polygon([(int(self.width * 0.46), counter_y), (int(self.width * 0.90), counter_y - 18), (self.width, self.height), (int(self.width * 0.34), self.height)], fill=(96, 70, 50), outline=(170, 128, 80))
        freezer_x0 = int(self.width * 0.52)
        freezer_y0 = int(self.height * 0.28)
        freezer_x1 = int(self.width * 0.84)
        freezer_y1 = int(self.height * 0.58)
        draw.rounded_rectangle([freezer_x0, freezer_y0, freezer_x1, freezer_y1], radius=10, fill=(188, 216, 224), outline=(112, 136, 148), width=3)
        shine = int(10 * np.sin(progress * np.pi * 2))
        draw.line([freezer_x0 + 18 + shine, freezer_y0 + 18, freezer_x1 - 18 + shine, freezer_y1 - 22], fill=(236, 250, 255), width=4)
        self._draw_milk_tea_prop(draw, accent)

    def _draw_internet_cafe_space(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float, accent: tuple[int, int, int]) -> None:
        wall_top = (18, 22, 31)
        wall_bottom = (35, 34, 43)
        for y in range(self.height):
            ratio = y / max(1, self.height - 1)
            draw.line([(0, y), (self.width, y)], fill=_lerp_color(wall_top, wall_bottom, ratio))
        desk_y = int(self.height * 0.66)
        draw.rectangle([0, desk_y, self.width, self.height], fill=(32, 28, 29))
        for i in range(4):
            x0 = int(self.width * (0.06 + i * 0.24))
            y0 = int(self.height * (0.22 + (i % 2) * 0.03))
            x1 = x0 + int(self.width * 0.17)
            y1 = y0 + int(self.height * 0.17)
            glow = 0.35 + 0.65 * np.sin(progress * np.pi * 2 + i) ** 2
            draw.rectangle([x0, y0, x1, y1], fill=(20, 33, 45), outline=(92, 145, 180), width=3)
            draw.rectangle([x0 + 10, y0 + 10, x1 - 10, y1 - 10], fill=(int(40 + 40 * glow), int(80 + 60 * glow), int(112 + 70 * glow)))
            stand_x = (x0 + x1) // 2
            draw.line([stand_x, y1, stand_x, desk_y], fill=(42, 48, 54), width=4)
            draw.arc([x0 - 18, y1 + 28, x0 + 24, y1 + 78], 80, 280, fill=accent, width=5)
        draw.line([0, desk_y + 18, self.width, desk_y], fill=(92, 69, 52), width=4)

    def _draw_winding_rain_alley(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        sky_top = (28, 34, 46)
        sky_bottom = (45, 48, 56)
        for y in range(self.height):
            ratio = y / max(1, self.height - 1)
            draw.line([(0, y), (self.width, y)], fill=_lerp_color(sky_top, sky_bottom, ratio))
        horizon = int(self.height * 0.46)
        draw.polygon([(0, horizon), (int(self.width * 0.38), horizon - 35), (int(self.width * 0.26), self.height), (0, self.height)], fill=(24, 27, 33), outline=(68, 70, 78))
        draw.polygon([(self.width, horizon - 20), (int(self.width * 0.60), horizon - 50), (int(self.width * 0.74), self.height), (self.width, self.height)], fill=(22, 24, 30), outline=(66, 68, 76))
        path = [
            (int(self.width * 0.42), horizon),
            (int(self.width * 0.58), horizon + int(self.height * 0.10)),
            (int(self.width * 0.38), horizon + int(self.height * 0.23)),
            (int(self.width * 0.54), self.height),
            (int(self.width * 0.15), self.height),
            (int(self.width * 0.28), horizon + int(self.height * 0.22)),
            (int(self.width * 0.16), horizon + int(self.height * 0.08)),
            (int(self.width * 0.28), horizon),
        ]
        draw.polygon(path, fill=(30, 33, 39), outline=(78, 84, 92))
        for i in range(9):
            y = horizon + 24 + i * max(18, self.height // 18)
            offset = int(np.sin(i + progress * np.pi * 2) * 18)
            draw.line([int(self.width * 0.18) + offset, y, int(self.width * 0.78) - offset, y + 8], fill=(58, 64, 72), width=2)
        lamp_x = int(self.width * 0.78)
        lamp_y = int(self.height * 0.18)
        draw.line([lamp_x, lamp_y, lamp_x, int(self.height * 0.56)], fill=(66, 58, 48), width=4)
        draw.ellipse([lamp_x - 24, lamp_y - 10, lamp_x + 24, lamp_y + 38], fill=(88, 66, 38))
        draw.ellipse([lamp_x - 10, lamp_y + 3, lamp_x + 10, lamp_y + 23], fill=(228, 168, 86))

    def _draw_rooftop_space(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float, accent: tuple[int, int, int]) -> None:
        sky_top = (13, 19, 34)
        sky_bottom = (54, 56, 68)
        for y in range(self.height):
            ratio = y / max(1, self.height - 1)
            draw.line([(0, y), (self.width, y)], fill=_lerp_color(sky_top, sky_bottom, ratio))
        horizon = int(self.height * 0.48)
        for i in range(8):
            x = int(self.width * (0.02 + i * 0.14))
            building_w = int(self.width * (0.08 + (i % 3) * 0.02))
            building_h = int(self.height * (0.20 + (i % 4) * 0.05))
            draw.rectangle([x, horizon - building_h, x + building_w, horizon + 24], fill=(22, 27, 36), outline=(61, 66, 74))
            for wy in range(horizon - building_h + 14, horizon, 24):
                for wx in range(x + 10, x + building_w - 8, 20):
                    lit = (wx + wy + int(progress * 6)) % 5 == 0
                    draw.rectangle([wx, wy, wx + 8, wy + 10], fill=(205, 164, 91) if lit else (41, 47, 58))
        floor_y = int(self.height * 0.60)
        draw.polygon([(0, floor_y), (self.width, floor_y - 26), (self.width, self.height), (0, self.height)], fill=(42, 47, 53))
        edge_y = int(self.height * 0.56)
        draw.rectangle([0, edge_y, self.width, edge_y + 26], fill=(84, 87, 91), outline=(154, 154, 146), width=2)
        for x in range(0, self.width, max(40, self.width // 12)):
            draw.line([x, edge_y, x + 22, floor_y + 50], fill=(26, 30, 36), width=2)
        if any(key in " ".join([shot.action, shot.location, shot.prompt]) for key in ["边缘", "坠落", "天台边", "楼顶边", "edge"]):
            danger_x = int(self.width * 0.12)
            danger_y = edge_y - 8
            draw.line([danger_x, danger_y, danger_x + int(self.width * 0.22), danger_y - 12], fill=(220, 170, 75), width=4)
            draw.line([danger_x + 18, danger_y + 18, danger_x + int(self.width * 0.24), danger_y + 8], fill=(34, 37, 42), width=3)

    def _draw_police_interrogation_space(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float, accent: tuple[int, int, int]) -> None:
        wall_top = (26, 31, 38)
        wall_bottom = (54, 58, 64)
        for y in range(self.height):
            ratio = y / max(1, self.height - 1)
            draw.line([(0, y), (self.width, y)], fill=_lerp_color(wall_top, wall_bottom, ratio))
        floor_y = int(self.height * 0.70)
        draw.rectangle([0, floor_y, self.width, self.height], fill=(35, 38, 42))
        mirror_x0 = int(self.width * 0.58)
        mirror_y0 = int(self.height * 0.15)
        mirror_x1 = int(self.width * 0.90)
        mirror_y1 = int(self.height * 0.46)
        draw.rectangle([mirror_x0, mirror_y0, mirror_x1, mirror_y1], fill=(20, 25, 31), outline=(125, 138, 150), width=4)
        shine = int(np.sin(progress * np.pi) * 8)
        draw.line([mirror_x0 + 20 + shine, mirror_y0 + 20, mirror_x1 - 34 + shine, mirror_y1 - 24], fill=(87, 105, 122), width=3)
        door_x0 = int(self.width * 0.08)
        door_y0 = int(self.height * 0.17)
        door_x1 = int(self.width * 0.27)
        door_y1 = floor_y + 8
        draw.rectangle([door_x0, door_y0, door_x1, door_y1], fill=(43, 48, 55), outline=(99, 108, 116), width=3)
        draw.rectangle([door_x1 - 22, door_y0 + 8, door_x1 - 12, door_y1 - 8], fill=(21, 25, 30))
        lamp_x = int(self.width * 0.48)
        lamp_y = int(self.height * 0.16)
        pulse = 0.6 + 0.4 * np.sin(progress * np.pi * 2) ** 2
        draw.line([lamp_x, 0, lamp_x, lamp_y], fill=(135, 139, 140), width=3)
        draw.ellipse([lamp_x - 62, lamp_y - 22, lamp_x + 62, lamp_y + 28], fill=(214, 221, 218), outline=(94, 102, 108), width=3)
        draw.ellipse([lamp_x - 38, lamp_y - 8, lamp_x + 38, lamp_y + 18], fill=(int(215 + 35 * pulse), int(221 + 26 * pulse), int(218 + 20 * pulse)))
        table_y = int(self.height * 0.66)
        draw.polygon(
            [
                (int(self.width * 0.18), table_y),
                (int(self.width * 0.78), table_y - 10),
                (int(self.width * 0.92), self.height),
                (int(self.width * 0.06), self.height),
            ],
            fill=(65, 56, 48),
            outline=(134, 118, 94),
        )
        draw.line([int(self.width * 0.20), table_y + 10, int(self.width * 0.80), table_y], fill=(163, 145, 112), width=3)

    def _draw_courtroom_space(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float, accent: tuple[int, int, int]) -> None:
        wall_top = (54, 46, 42)
        wall_bottom = (89, 73, 59)
        for y in range(self.height):
            ratio = y / max(1, self.height - 1)
            draw.line([(0, y), (self.width, y)], fill=_lerp_color(wall_top, wall_bottom, ratio))
        floor_y = int(self.height * 0.64)
        draw.rectangle([0, floor_y, self.width, self.height], fill=(68, 50, 39))
        bench_x0 = int(self.width * 0.24)
        bench_y0 = int(self.height * 0.18)
        bench_x1 = int(self.width * 0.76)
        bench_y1 = int(self.height * 0.43)
        draw.rectangle([bench_x0, bench_y0, bench_x1, bench_y1], fill=(74, 47, 35), outline=(178, 135, 81), width=4)
        draw.rectangle([bench_x0 + 22, bench_y0 - 30, bench_x1 - 22, bench_y0 + 18], fill=(91, 58, 40), outline=(178, 135, 81), width=3)
        draw.rectangle([bench_x0 + 42, bench_y1 - 34, bench_x1 - 42, bench_y1 - 14], fill=(125, 78, 48), outline=(210, 157, 88), width=2)
        crest_x = (bench_x0 + bench_x1) // 2
        crest_y = bench_y0 + 28
        draw.ellipse([crest_x - 24, crest_y - 24, crest_x + 24, crest_y + 24], fill=(172, 123, 55), outline=(236, 195, 113), width=3)
        draw.line([crest_x - 32, crest_y + 34, crest_x + 32, crest_y + 34], fill=accent, width=3)
        witness_x = int(self.width * 0.12)
        witness_y = int(self.height * 0.52)
        stand_w = int(self.width * 0.18)
        draw.rectangle([witness_x, witness_y, witness_x + stand_w, witness_y + 86], fill=(83, 55, 42), outline=(176, 134, 84), width=3)
        draw.rectangle([witness_x + 18, witness_y - 22, witness_x + stand_w - 18, witness_y + 8], fill=(96, 63, 45), outline=(176, 134, 84), width=2)
        defendant_x = int(self.width * 0.70)
        defendant_y = int(self.height * 0.52)
        draw.rectangle([defendant_x, defendant_y, defendant_x + stand_w, defendant_y + 86], fill=(74, 50, 42), outline=(176, 134, 84), width=3)
        draw.rectangle([defendant_x + 18, defendant_y - 22, defendant_x + stand_w - 18, defendant_y + 8], fill=(96, 63, 45), outline=(176, 134, 84), width=2)
        for row in range(2):
            y = int(self.height * (0.76 + row * 0.07))
            draw.rectangle([int(self.width * 0.20), y, int(self.width * 0.80), y + 22], fill=(58, 43, 34), outline=(112, 86, 62), width=2)
            for i in range(8):
                head_x = int(self.width * (0.23 + i * 0.07))
                draw.ellipse([head_x - 7, y - 18, head_x + 7, y - 4], fill=(97, 81, 68), outline=(52, 43, 36))

    def _draw_livestream_space(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float, accent: tuple[int, int, int]) -> None:
        wall_top = (28, 35, 43)
        wall_bottom = (64, 70, 75)
        for y in range(self.height):
            ratio = y / max(1, self.height - 1)
            draw.line([(0, y), (self.width, y)], fill=_lerp_color(wall_top, wall_bottom, ratio))
        floor_y = int(self.height * 0.67)
        draw.rectangle([0, floor_y, self.width, self.height], fill=(40, 43, 47))
        for x in range(0, self.width, max(44, self.width // 12)):
            draw.line([x, floor_y, x + 42, self.height], fill=(58, 61, 65), width=1)

        backdrop_x0 = int(self.width * 0.08)
        backdrop_y0 = int(self.height * 0.10)
        backdrop_x1 = int(self.width * 0.92)
        backdrop_y1 = int(self.height * 0.62)
        draw.rectangle([backdrop_x0, backdrop_y0, backdrop_x1, backdrop_y1], fill=(31, 37, 45), outline=(88, 99, 108), width=3)
        for i in range(5):
            x = backdrop_x0 + 24 + i * max(40, (backdrop_x1 - backdrop_x0 - 48) // 5)
            draw.rectangle([x, backdrop_y0 + 18, x + 42, backdrop_y1 - 24], fill=(39, 48, 58), outline=(70, 82, 92))

        table_y = int(self.height * 0.69)
        draw.polygon(
            [(int(self.width * 0.18), table_y), (int(self.width * 0.82), table_y - 12), (int(self.width * 0.94), self.height), (int(self.width * 0.06), self.height)],
            fill=(62, 50, 45),
            outline=(136, 112, 88),
        )
        draw.line([int(self.width * 0.22), table_y + 12, int(self.width * 0.80), table_y], fill=(151, 127, 98), width=3)

        ring_x = int(self.width * 0.20)
        ring_y = int(self.height * 0.36)
        ring_r = max(34, int(self.width * 0.07))
        glow = int(30 * np.sin(progress * np.pi * 2) ** 2)
        draw.ellipse([ring_x - ring_r, ring_y - ring_r, ring_x + ring_r, ring_y + ring_r], outline=(236, 224 + glow, 188), width=max(8, int(ring_r * 0.16)))
        draw.ellipse([ring_x - int(ring_r * 0.46), ring_y - int(ring_r * 0.46), ring_x + int(ring_r * 0.46), ring_y + int(ring_r * 0.46)], outline=(54, 57, 61), width=3)
        draw.line([ring_x, ring_y + ring_r, ring_x, table_y + 52], fill=(33, 36, 40), width=5)
        draw.line([ring_x, table_y + 52, ring_x - 46, self.height], fill=(33, 36, 40), width=4)
        draw.line([ring_x, table_y + 52, ring_x + 46, self.height], fill=(33, 36, 40), width=4)

        phone_x = int(self.width * 0.50)
        phone_y = int(self.height * 0.40)
        phone_w = max(38, int(self.width * 0.07))
        phone_h = max(70, int(self.height * 0.18))
        draw.rounded_rectangle([phone_x - phone_w // 2, phone_y - phone_h // 2, phone_x + phone_w // 2, phone_y + phone_h // 2], radius=8, fill=(12, 15, 19), outline=(142, 154, 160), width=3)
        draw.rectangle([phone_x - phone_w // 2 + 8, phone_y - phone_h // 2 + 12, phone_x + phone_w // 2 - 8, phone_y + phone_h // 2 - 14], fill=(42, 72, 88), outline=(94, 130, 150), width=1)
        draw.line([phone_x, phone_y + phone_h // 2, phone_x, table_y + 46], fill=(31, 34, 38), width=5)
        draw.line([phone_x, table_y + 46, phone_x - 48, self.height], fill=(31, 34, 38), width=4)
        draw.line([phone_x, table_y + 46, phone_x + 48, self.height], fill=(31, 34, 38), width=4)

        speaker_x = int(self.width * 0.82)
        speaker_y = int(self.height * 0.43)
        draw.rectangle([speaker_x, speaker_y, speaker_x + 62, speaker_y + 118], fill=(24, 27, 33), outline=(128, 137, 144), width=3)
        draw.ellipse([speaker_x + 13, speaker_y + 18, speaker_x + 49, speaker_y + 54], fill=(11, 13, 16), outline=(85, 94, 100), width=2)
        draw.ellipse([speaker_x + 18, speaker_y + 72, speaker_x + 44, speaker_y + 98], fill=(13, 16, 20), outline=(85, 94, 100), width=2)

    def _draw_office_space(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float, accent: tuple[int, int, int]) -> None:
        draw.rectangle([0, int(self.height * 0.60), self.width, self.height], fill=(37, 41, 48))
        for i in range(5):
            x = int(self.width * (0.08 + i * 0.18))
            draw.rectangle([x, int(self.height * 0.14), x + int(self.width * 0.11), int(self.height * 0.45)], fill=(45, 63, 82), outline=(106, 130, 147), width=2)
            draw.line([x + int(self.width * 0.055), int(self.height * 0.14), x + int(self.width * 0.055), int(self.height * 0.45)], fill=(106, 130, 147), width=1)
        screen_x0 = int(self.width * 0.34)
        screen_y0 = int(self.height * 0.17)
        screen_x1 = int(self.width * 0.72)
        screen_y1 = int(self.height * 0.43)
        draw.rectangle([screen_x0, screen_y0, screen_x1, screen_y1], fill=(14, 20, 27), outline=(158, 176, 188), width=3)
        for i in range(4):
            yy = screen_y0 + 28 + i * max(14, (screen_y1 - screen_y0 - 50) // 4)
            draw.line([screen_x0 + 28, yy, screen_x1 - 34, yy], fill=(54, 113, 132), width=2)
        graph_base = screen_y1 - 34
        points = []
        for i in range(7):
            x = screen_x0 + 30 + i * max(1, (screen_x1 - screen_x0 - 60) // 6)
            y = graph_base - [8, 28, 18, 52, 38, 74, 58][i]
            points.append((x, y))
        draw.line(points, fill=(230, 83, 76), width=3)
        table_y = int(self.height * 0.68)
        draw.polygon(
            [(int(self.width * 0.18), table_y), (int(self.width * 0.82), table_y), (int(self.width * 0.94), self.height), (int(self.width * 0.08), self.height)],
            fill=(70, 54, 42),
            outline=(135, 105, 72),
        )
        draw.line([int(self.width * 0.22), table_y + 12, int(self.width * 0.80), table_y + 12], fill=(154, 121, 84), width=3)
        for i in range(3):
            mx = int(self.width * (0.32 + i * 0.18))
            my = table_y - 48
            draw.rectangle([mx, my, mx + 70, my + 40], fill=(16, 22, 28), outline=(120, 137, 148), width=2)
            draw.rectangle([mx + 26, my + 42, mx + 44, my + 58], fill=(120, 137, 148))
        for i in range(5):
            chair_x = int(self.width * (0.12 + i * 0.18))
            chair_y = table_y + 24 + (i % 2) * 8
            draw.rectangle([chair_x, chair_y, chair_x + 42, chair_y + 64], fill=(47, 53, 60), outline=(116, 126, 132), width=2)

    def _draw_wedding_banquet_space(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float, accent: tuple[int, int, int]) -> None:
        wall_top = (38, 34, 42)
        wall_bottom = (82, 65, 70)
        for y in range(self.height):
            ratio = y / max(1, self.height - 1)
            draw.line([(0, y), (self.width, y)], fill=_lerp_color(wall_top, wall_bottom, ratio))
        floor_y = int(self.height * 0.66)
        draw.rectangle([0, floor_y, self.width, self.height], fill=(74, 54, 58))
        aisle_x0 = int(self.width * 0.38)
        aisle_x1 = int(self.width * 0.62)
        draw.polygon(
            [(aisle_x0, floor_y), (aisle_x1, floor_y), (int(self.width * 0.76), self.height), (int(self.width * 0.24), self.height)],
            fill=(142, 42, 58),
            outline=(216, 164, 128),
        )
        flower_x0 = int(self.width * 0.10)
        flower_y0 = int(self.height * 0.15)
        flower_x1 = int(self.width * 0.90)
        flower_y1 = int(self.height * 0.43)
        draw.rectangle([flower_x0, flower_y0, flower_x1, flower_y1], fill=(174, 147, 133), outline=(232, 205, 178), width=4)
        for i in range(36):
            x = flower_x0 + 18 + (i * 53) % max(1, flower_x1 - flower_x0 - 36)
            y = flower_y0 + 16 + (i * 29) % max(1, flower_y1 - flower_y0 - 32)
            r = 7 + (i % 3) * 2
            fill = [(235, 213, 205), (221, 176, 181), (244, 228, 205)][i % 3]
            draw.ellipse([x - r, y - r, x + r, y + r], fill=fill, outline=(154, 104, 112))
        chandelier_x = int(self.width * 0.50)
        chandelier_y = int(self.height * 0.08)
        pulse = 0.5 + 0.5 * np.sin(progress * np.pi * 2) ** 2
        draw.line([chandelier_x, 0, chandelier_x, chandelier_y], fill=(196, 176, 132), width=3)
        for i in range(7):
            angle = -3 + i
            x = chandelier_x + angle * int(self.width * 0.035)
            y = chandelier_y + abs(angle) * 8
            glow = int(28 * pulse)
            draw.ellipse([x - 12, y - 10, x + 12, y + 14], fill=(238, 207 + glow, 134 + glow), outline=(151, 117, 74))
        for side in [0.16, 0.76]:
            table_x = int(self.width * side)
            table_y = int(self.height * 0.66)
            draw.ellipse([table_x, table_y, table_x + int(self.width * 0.18), table_y + 42], fill=(224, 215, 202), outline=(116, 94, 82), width=3)
            for j in range(3):
                gx = table_x + 26 + j * 30
                draw.line([gx, table_y - 8, gx, table_y + 22], fill=(213, 201, 180), width=2)
                draw.polygon([(gx - 8, table_y - 8), (gx + 8, table_y - 8), (gx + 4, table_y + 8), (gx - 4, table_y + 8)], fill=(237, 194, 92), outline=(136, 108, 58))

    def _draw_home_space(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float, accent: tuple[int, int, int]) -> None:
        text = " ".join([shot.location, shot.action, shot.dialogue, shot.prompt])
        if any(key in text for key in ["厨房", "旧屋", "灶台", "冰箱", "餐桌", "面", "汤", "保鲜盒", "字条"]):
            self._draw_kitchen_home_space(draw, shot, progress, accent)
            return
        draw.rectangle([0, int(self.height * 0.64), self.width, self.height], fill=(70, 55, 45))
        sofa_x0 = int(self.width * 0.14)
        sofa_y0 = int(self.height * 0.50)
        sofa_x1 = int(self.width * 0.66)
        sofa_y1 = int(self.height * 0.76)
        draw.rectangle([sofa_x0, sofa_y0, sofa_x1, sofa_y1], fill=(92, 84, 78), outline=(44, 39, 36), width=3)
        draw.rectangle([sofa_x0 + 18, sofa_y0 - 34, sofa_x1 - 18, sofa_y0 + 16], fill=(105, 96, 88), outline=(44, 39, 36), width=3)
        lamp_x = int(self.width * 0.78)
        lamp_y = int(self.height * 0.35)
        draw.line([lamp_x, lamp_y, lamp_x, int(self.height * 0.75)], fill=(97, 80, 61), width=4)
        draw.polygon([(lamp_x - 44, lamp_y), (lamp_x + 44, lamp_y), (lamp_x + 28, lamp_y + 56), (lamp_x - 28, lamp_y + 56)], fill=(198, 153, 91), outline=(96, 72, 47))
        draw.ellipse([lamp_x - 74, lamp_y + 28, lamp_x + 74, lamp_y + 86], outline=(189, 138, 72), width=2)

    def _draw_kitchen_home_space(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float, accent: tuple[int, int, int]) -> None:
        wall_top = (62, 58, 54)
        wall_bottom = (96, 78, 64)
        for y in range(self.height):
            ratio = y / max(1, self.height - 1)
            draw.line([(0, y), (self.width, y)], fill=_lerp_color(wall_top, wall_bottom, ratio))
        floor_y = int(self.height * 0.70)
        draw.rectangle([0, floor_y, self.width, self.height], fill=(74, 57, 45))
        window_x = int(self.width * 0.08)
        window_y = int(self.height * 0.15)
        window_w = int(self.width * 0.24)
        window_h = int(self.height * 0.28)
        draw.rectangle([window_x, window_y, window_x + window_w, window_y + window_h], fill=(30, 42, 55), outline=(176, 180, 172), width=4)
        draw.line([window_x + window_w // 2, window_y, window_x + window_w // 2, window_y + window_h], fill=(176, 180, 172), width=2)
        draw.line([window_x, window_y + window_h // 2, window_x + window_w, window_y + window_h // 2], fill=(176, 180, 172), width=2)
        for i in range(18):
            x = window_x + 10 + (i * 13 + int(progress * 18)) % max(1, window_w - 18)
            draw.line([x, window_y + 4, x - 8, window_y + window_h - 4], fill=(118, 145, 164), width=1)
        fridge_x = int(self.width * 0.36)
        fridge_y = int(self.height * 0.18)
        fridge_w = int(self.width * 0.16)
        fridge_h = int(self.height * 0.42)
        draw.rectangle([fridge_x, fridge_y, fridge_x + fridge_w, fridge_y + fridge_h], fill=(183, 191, 190), outline=(79, 86, 88), width=3)
        draw.line([fridge_x, fridge_y + int(fridge_h * 0.42), fridge_x + fridge_w, fridge_y + int(fridge_h * 0.42)], fill=(102, 110, 112), width=2)
        draw.rectangle([fridge_x + fridge_w - 16, fridge_y + 24, fridge_x + fridge_w - 8, fridge_y + 80], fill=(96, 105, 107))
        stove_x = int(self.width * 0.60)
        stove_y = int(self.height * 0.46)
        stove_w = int(self.width * 0.25)
        stove_h = int(self.height * 0.13)
        draw.rectangle([stove_x, stove_y, stove_x + stove_w, stove_y + stove_h], fill=(84, 70, 58), outline=(137, 117, 90), width=3)
        for i in range(2):
            bx = stove_x + 42 + i * 74
            draw.ellipse([bx - 22, stove_y + 20, bx + 22, stove_y + 48], fill=(29, 31, 34), outline=(155, 142, 116), width=2)
        table_y = int(self.height * 0.73)
        draw.polygon(
            [(int(self.width * 0.20), table_y), (int(self.width * 0.78), table_y - 12), (int(self.width * 0.92), self.height), (int(self.width * 0.08), self.height)],
            fill=(103, 77, 52),
            outline=(156, 122, 79),
        )
        lamp_x = int(self.width * 0.69)
        lamp_y = int(self.height * 0.20)
        draw.line([lamp_x, 0, lamp_x, lamp_y], fill=(118, 104, 82), width=3)
        draw.ellipse([lamp_x - 40, lamp_y - 14, lamp_x + 40, lamp_y + 24], fill=(225, 184, 103), outline=(98, 78, 47), width=2)

    def _draw_palace_space(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float, accent: tuple[int, int, int]) -> None:
        draw.rectangle([0, int(self.height * 0.62), self.width, self.height], fill=(57, 32, 34))
        for x in [int(self.width * 0.16), int(self.width * 0.80)]:
            draw.rectangle([x - 28, int(self.height * 0.13), x + 28, int(self.height * 0.76)], fill=(122, 35, 36), outline=(207, 151, 73), width=4)
            draw.rectangle([x - 42, int(self.height * 0.10), x + 42, int(self.height * 0.15)], fill=(207, 151, 73))
        draw.polygon([(int(self.width * 0.30), int(self.height * 0.26)), (int(self.width * 0.70), int(self.height * 0.26)), (int(self.width * 0.86), int(self.height * 0.62)), (int(self.width * 0.14), int(self.height * 0.62))], fill=(91, 52, 54), outline=(197, 140, 63))
        draw.rectangle([int(self.width * 0.38), int(self.height * 0.22), int(self.width * 0.62), int(self.height * 0.34)], fill=(152, 98, 38), outline=(222, 172, 85), width=3)
        desk_y = int(self.height * 0.68)
        draw.polygon(
            [(int(self.width * 0.22), desk_y), (int(self.width * 0.78), desk_y - 16), (int(self.width * 0.92), self.height), (int(self.width * 0.08), self.height)],
            fill=(92, 52, 31),
            outline=(188, 134, 70),
        )
        for x in [int(self.width * 0.30), int(self.width * 0.70)]:
            candle_y = int(self.height * 0.42)
            draw.rectangle([x - 5, candle_y, x + 5, candle_y + 44], fill=(230, 214, 167), outline=(95, 73, 43))
            flame_h = int(18 + 4 * np.sin(progress * np.pi * 2 + x))
            draw.polygon([(x, candle_y - flame_h), (x + 10, candle_y + 2), (x, candle_y + 10), (x - 10, candle_y + 2)], fill=(244, 171, 55), outline=(146, 74, 31))

    def _draw_nature_space(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float, accent: tuple[int, int, int]) -> None:
        horizon = int(self.height * 0.55)
        draw.rectangle([0, horizon, self.width, self.height], fill=(38, 72, 54))
        for i in range(5):
            x0 = int(self.width * (0.05 + i * 0.20))
            peak = horizon - 92 - (i % 2) * 24
            draw.polygon([(x0 - 80, horizon), (x0 + 40, peak), (x0 + 170, horizon)], fill=(40, 64, 74), outline=(76, 93, 94))
        river_y = int(self.height * 0.72)
        draw.polygon([(0, river_y), (self.width, river_y - 24), (self.width, self.height), (0, self.height)], fill=(45, 93, 109))
        for i in range(8):
            y = river_y + i * 18
            draw.line([0, y, self.width, y - 18], fill=(98, 145, 157), width=1)

    def _draw_traffic_accident_space(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float, accent: tuple[int, int, int]) -> None:
        horizon = int(self.height * 0.48)
        draw.rectangle([0, horizon, self.width, self.height], fill=(20, 24, 29))
        for x in range(-40, self.width + 80, 140):
            draw.polygon([(x, horizon), (x + 82, horizon - 90), (x + 122, horizon)], fill=(24, 29, 36), outline=(49, 57, 66))
        road_top = int(self.height * 0.54)
        draw.polygon(
            [(int(self.width * 0.18), road_top), (int(self.width * 0.82), road_top), (self.width, self.height), (0, self.height)],
            fill=(27, 29, 32),
            outline=(56, 60, 64),
        )
        center_x = self.width // 2
        for i in range(6):
            y = road_top + i * int(self.height * 0.075) + int(progress * 16) % 18
            draw.line([center_x - 12, y, center_x + 14, y + 34], fill=(214, 188, 94), width=3)
        cross_y = int(self.height * 0.68)
        draw.rectangle([0, cross_y, self.width, cross_y + 14], fill=(42, 45, 47))
        for i in range(12):
            x0 = i * int(self.width * 0.09) + int(progress * 12) % 18
            draw.rectangle([x0, cross_y + 2, x0 + int(self.width * 0.045), cross_y + 11], fill=(188, 193, 187))
        pole_x = int(self.width * 0.12)
        pole_y = int(self.height * 0.18)
        draw.line([pole_x, pole_y, pole_x, int(self.height * 0.70)], fill=(83, 88, 91), width=5)
        light_w = int(self.width * 0.07)
        draw.rounded_rectangle([pole_x - 18, pole_y, pole_x + light_w, pole_y + 88], radius=8, fill=(18, 20, 22), outline=(101, 105, 105), width=2)
        signal_text = " ".join([shot.action, shot.dialogue, shot.continuity])
        red_on = "红灯" in signal_text
        green_on = "绿灯" in signal_text
        draw.ellipse([pole_x - 4, pole_y + 10, pole_x + 28, pole_y + 42], fill=(189, 32, 42) if red_on or not green_on else (72, 30, 34))
        draw.ellipse([pole_x - 4, pole_y + 50, pole_x + 28, pole_y + 82], fill=(48, 166, 96) if green_on else (30, 70, 52))
        for i in range(10):
            x = int(self.width * (0.06 + i * 0.10))
            y = cross_y + 24 + (i % 2) * 8
            draw.line([x, y, x + 78, y - 18], fill=(61, 72, 80), width=1)

    def _draw_generic_drama_space(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        for x in range(-60, self.width + 60, 120):
            offset = int(progress * 18)
            draw.polygon([(x + offset, 100), (x + 80 + offset, 86), (x + 40 + offset, self.height - 80)], fill=(26, 31, 39))
        draw.rectangle([0, int(self.height * 0.68), self.width, self.height], fill=(23, 26, 31))
        for i in range(8):
            x = 40 + i * 110
            draw.ellipse([x - 8, 108, x + 8, 124], fill=accent)

    def _draw_key_prop(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float, palette: tuple[tuple[int, int, int], ...]) -> None:
        text = " ".join([shot.action, shot.dialogue, shot.location, shot.continuity, _semantic_repair_note_text(shot.prompt)])
        lower_text = text.lower()
        accent = palette[2]
        single_shenli_door_reveal = self._is_single_visible_shenli_door_reveal(shot)
        if "雨" in text or "wet ground" in lower_text or "rain" in lower_text:
            self._draw_repaired_rain_and_reflections(draw, progress, accent)
        if any(key in text for key in ["监护仪", "报警", "心电", "7号床"]) or any(key in lower_text for key in ["monitor", "alarm", "ecg"]):
            self._draw_monitor_alert_prop(draw, progress, accent)
        if any(key in text for key in ["病历夹", "病历", "夹板"]) or any(key in lower_text for key in ["clipboard", "medical chart"]):
            self._draw_clipboard_prop(draw, accent)
        if any(key in text for key in ["信封", "旧信", "信纸", "信件", "一封信"]) or any(key in lower_text for key in ["letter", "envelope"]):
            self._draw_letter_prop(draw, accent)
        if any(key in text for key in ["课桌", "教室", "黑板", "学校", "操场"]):
            self._draw_classroom_prop_overlay(draw, accent)
        if any(key in text for key in ["试卷", "作业", "化学答案", "各科答案", "笔记", "题型", "快乐化学"]):
            self._draw_homework_answer_prop(draw, progress, accent)
        if any(key in text for key in ["奶茶", "甜品", "棒棒糖"]):
            self._draw_milk_tea_prop(draw, accent)
        if any(key in text for key in ["网吧", "耳机", "steam", "电脑", "动漫", "葫芦娃"]):
            self._draw_computer_headphone_prop(draw, progress, accent)
        if any(key in text for key in ["书包", "校裤", "校服"]):
            self._draw_schoolbag_prop(draw, accent)
        if any(key in text for key in ["冰柜", "货架", "塑料袋", "扫码"]):
            self._draw_shop_freezer_prop(draw, progress, accent)
        if self._has_livestream_space(shot) or any(key in text for key in ["直播间", "直播桌", "补光灯", "手机支架", "摄像头", "麦克风", "弹幕", "热搜", "录屏", "后台数据"]):
            self._draw_livestream_overlay_prop(draw, progress, accent)
        elif any(key in text for key in ["手机", "电话", "屏幕"]) or any(key in lower_text for key in ["phone", "screen"]):
            self._draw_phone_prop(draw, accent)
        if any(key in text for key in ["法槌", "审判庭", "法庭空间", "旁听席", "证人席", "被告席"]):
            self._draw_courtroom_gavel_prop(draw, progress, accent)
        if any(key in text for key in ["亲子鉴定报告", "鉴定报告", "报告", "出生证明", "纸页"]):
            self._draw_court_report_prop(draw, progress, accent)
        if any(key in text for key in ["证物袋", "带血", "钢笔", "法庭物证"]):
            self._draw_court_evidence_prop(draw, progress, accent)
        if any(key in text for key in ["法庭音箱", "录音笔", "法庭录音", "音箱里传出"]):
            self._draw_court_audio_prop(draw, progress, accent)
        if any(key in text for key in ["法警", "推回被告席", "抢录音笔", "按住他的手"]):
            self._draw_bailiff_restraint_prop(draw, progress, accent)
        if any(key in text for key in ["红毯", "捧花", "戒指盒", "戒指", "香槟塔", "花墙", "婚约"]):
            self._draw_wedding_ring_champagne_prop(draw, progress, accent)
        if any(key in text for key in ["投影幕", "假合同", "视频", "被揭穿"]):
            self._draw_wedding_projection_prop(draw, progress, accent)
        if any(key in text for key in ["香槟杯", "酒液", "白色桌布", "宾客席"]):
            self._draw_banquet_spill_prop(draw, progress, accent)
        if any(key in text for key in ["药瓶", "按住胸口", "扶住他", "管家"]):
            self._draw_medicine_bottle_prop(draw, progress, accent)
        if any(key in text for key in ["音响线", "音箱", "拔掉音响"]):
            self._draw_audio_cable_prop(draw, progress, accent)
        if any(key in text for key in ["投影屏", "转移资金", "资金", "U 盘", "U盘", "电脑", "记录"]):
            self._draw_projection_evidence_prop(draw, progress, accent)
        if any(key in text for key in ["U 盘", "U盘", "黑色 U 盘", "黑色U盘"]):
            self._draw_usb_drive_prop(draw, progress, accent)
        if any(key in text for key in ["并购合同", "合同", "钢笔", "撕成两半", "财务部"]):
            self._draw_contract_prop(draw, progress, accent)
        if any(key in text for key in ["录音笔", "音箱", "录音"]):
            self._draw_recording_pen_prop(draw, progress, accent)
        if any(key in text for key in ["咖啡杯", "褐色液体", "咖啡泼洒", "合同边缘"]):
            self._draw_coffee_spill_prop(draw, progress, accent)
        if any(key in text for key in ["碗面", "那碗面", "面重新热好", "凉透的面", "一碗", "汤热", "汤"]):
            self._draw_bowl_noodles_prop(draw, progress, accent)
        if any(key in text for key in ["字条", "纸条", "保鲜盒"]):
            self._draw_note_on_container_prop(draw, accent)
        if any(key in text for key in ["手电筒", "作业本", "停电"]):
            self._draw_flashlight_homework_prop(draw, progress, accent)
        if any(key in text for key in ["出租车", "侧翻", "车头", "车窗", "安全带", "后座", "刹车声"]):
            self._draw_crashed_taxi_prop(draw, progress, accent)
        if any(key in text for key in ["白烟", "浓烟", "烟雾", "汽油味", "引擎盖", "火光", "火焰"]):
            self._draw_engine_smoke_fire_prop(draw, progress, accent)
        if any(key in text for key in ["灭火器", "消防员", "灭火"]):
            self._draw_fire_extinguisher_prop(draw, progress, accent)
        if any(key in text for key in ["救护车", "蓝灯", "担架"]):
            self._draw_ambulance_stretcher_prop(draw, progress, accent)
        if any(key in text for key in ["玉玺", "圣旨", "朱砂印", "急报", "边关急报"]):
            self._draw_imperial_edict_prop(draw, progress, accent)
        if any(key in text for key in ["银杯", "毒酒", "酒色发黑", "杯中酒"]):
            self._draw_poison_cup_prop(draw, progress, accent)
        if any(key in text for key in ["火盆", "炭", "炸响"]):
            self._draw_brazier_prop(draw, progress, accent)
        if any(key in text for key in ["拔剑", "剑柄", "按住剑", "侍卫"]):
            self._draw_palace_sword_prop(draw, progress, accent)
        if "屏风" in text:
            self._draw_folding_screen_prop(draw, accent)
        if any(key in text for key in ["照片", "相片", "桌面"]):
            self._draw_photo_evidence_prop(draw, accent)
        if any(key in text for key in ["杯沿", "水杯", "杯子"]):
            self._draw_cup_prop(draw, progress, accent)
        if any(key in text for key in ["证物袋", "证物", "指纹", "刀柄"]) or any(key in lower_text for key in ["evidence bag", "fingerprint"]):
            self._draw_evidence_bag_prop(draw, accent)
        if any(key in text for key in ["电梯门", "电梯", "梯门"]) or any(key in lower_text for key in ["elevator", "lift door"]):
            self._draw_elevator_door_prop(draw, progress, accent)
        if any(key in text for key in ["急救箱", "急救包", "医药箱"]) or "first aid" in lower_text:
            self._draw_first_aid_kit_prop(draw, accent)
        if any(key in text for key in ["辞职信", "离职信", "辞呈"]):
            self._draw_resignation_letter_prop(draw, progress, accent)
        if "刀" in text or any(key in lower_text for key in ["knife", "blade"]):
            self._draw_knife_prop(draw, progress, accent)
        if "血" in text or "blood" in lower_text:
            self._draw_blood_trace_prop(draw, progress, accent)
        old_door_context = (
            any(key in text for key in ["旧木门", "褪色", "木门"])
            or "old and faded" in lower_text
            or "door is not clearly" in lower_text
            or ("推门" in text and ("门外" in text or "当铺" in text))
        )
        if old_door_context and not self._has_police_interrogation_space(shot):
            if single_shenli_door_reveal:
                self._draw_single_shenli_door_stage(draw, progress, accent)
            else:
                self._draw_repaired_old_door(draw, progress, accent)
        if "当铺" in text or "pawnshop" in lower_text:
            self._draw_repaired_pawnshop_symbol(draw, accent)
        if ("灯" in text or "warm light" in lower_text or "lamp" in lower_text) and not single_shenli_door_reveal:
            self._draw_repaired_warm_lamp(draw, progress, accent)
        if "伞" in text or "umbrella" in text.lower():
            x = int(self.width * 0.26)
            y = int(self.height * 0.34)
            draw.arc([x - 76, y - 46, x + 76, y + 72], 180, 360, fill=(25, 25, 30), width=18)
            draw.line([x, y, x, y + 155], fill=(116, 105, 87), width=5)
            draw.ellipse([x - 20, y + 118, x + 20, y + 158], outline=accent, width=3)
        if "账本" in text or "book" in text.lower():
            x = int(self.width * 0.56)
            y = int(self.height * 0.62)
            draw.polygon([(x - 80, y - 38), (x + 92, y - 28), (x + 70, y + 56), (x - 96, y + 46)], fill=(102, 61, 45), outline=(168, 116, 75))
            draw.line([x - 10, y - 34, x - 22, y + 50], fill=(62, 37, 31), width=2)
            draw.line([x + 8, y - 8, x + 60, y - 3], fill=(147, 41, 40), width=3)
        if "影子" in text or "shadow" in text.lower():
            self._draw_repaired_shadow_prop(draw, progress, accent)
            if any(key in text for key in ["身后", "举起刀", "先一步举起刀"]) or "behind" in lower_text:
                self._draw_shadow_attacker_prop(draw, progress, accent)

    def _draw_monitor_alert_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x0 = int(self.width * 0.66)
        y0 = int(self.height * 0.20)
        x1 = x0 + int(self.width * 0.20)
        y1 = y0 + int(self.height * 0.18)
        draw.rectangle([x0, y0, x1, y1], fill=(8, 13, 16), outline=(178, 190, 188), width=4)
        mid_y = (y0 + y1) // 2
        points = []
        steps = 9
        for i in range(steps):
            x = x0 + 14 + i * max(1, (x1 - x0 - 28) // (steps - 1))
            offset = [0, 0, -26, 22, -6, -6, -20, 10, 0][i]
            points.append((x, mid_y + offset))
        draw.line(points, fill=(82, 234, 133), width=3)
        pulse = 0.4 + 0.6 * np.sin(progress * np.pi * 4) ** 2
        red = (int(170 + 70 * pulse), 36, 42)
        draw.ellipse([x1 - 28, y0 + 8, x1 - 8, y0 + 28], fill=red)

    def _draw_clipboard_prop(self, draw: ImageDraw.ImageDraw, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.54)
        y = int(self.height * 0.58)
        w = int(self.width * 0.16)
        h = int(self.height * 0.23)
        draw.rectangle([x, y, x + w, y + h], fill=(218, 216, 201), outline=(84, 74, 62), width=3)
        draw.rectangle([x + w // 3, y - 10, x + 2 * w // 3, y + 18], fill=(112, 118, 119), outline=(60, 64, 66), width=2)
        for i in range(5):
            yy = y + 34 + i * 18
            draw.line([x + 16, yy, x + w - 16, yy], fill=(94, 101, 103), width=2)
        draw.line([x + 18, y + h - 28, x + w - 24, y + h - 42], fill=accent, width=3)

    def _draw_letter_prop(self, draw: ImageDraw.ImageDraw, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.52)
        y = int(self.height * 0.60)
        w = int(self.width * 0.20)
        h = int(self.height * 0.13)
        draw.rectangle([x, y, x + w, y + h], fill=(223, 211, 181), outline=(96, 79, 52), width=3)
        draw.line([x, y, x + w // 2, y + h // 2], fill=(130, 102, 66), width=2)
        draw.line([x + w, y, x + w // 2, y + h // 2], fill=(130, 102, 66), width=2)
        draw.line([x + 16, y + h - 22, x + w - 18, y + h - 22], fill=accent, width=2)

    def _draw_classroom_prop_overlay(self, draw: ImageDraw.ImageDraw, accent: tuple[int, int, int]) -> None:
        desk_x = int(self.width * 0.38)
        desk_y = int(self.height * 0.67)
        desk_w = int(self.width * 0.24)
        desk_h = int(self.height * 0.08)
        draw.rectangle([desk_x, desk_y, desk_x + desk_w, desk_y + desk_h], fill=(127, 86, 49), outline=(62, 44, 31), width=3)
        draw.line([desk_x + 18, desk_y + desk_h, desk_x + 4, desk_y + desk_h + 60], fill=(58, 48, 39), width=4)
        draw.line([desk_x + desk_w - 18, desk_y + desk_h, desk_x + desk_w - 4, desk_y + desk_h + 60], fill=(58, 48, 39), width=4)
        draw.rectangle([desk_x + 34, desk_y - 20, desk_x + desk_w - 42, desk_y - 6], fill=(226, 216, 180), outline=(98, 82, 51), width=2)
        draw.line([desk_x + 44, desk_y - 13, desk_x + desk_w - 50, desk_y - 13], fill=accent, width=2)

    def _draw_homework_answer_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        base_x = int(self.width * 0.46)
        base_y = int(self.height * 0.60)
        sheet_w = int(self.width * 0.18)
        sheet_h = int(self.height * 0.15)
        for i in range(3):
            x = base_x + i * int(sheet_w * 0.16)
            y = base_y - i * int(sheet_h * 0.12)
            draw.polygon(
                [(x, y), (x + sheet_w, y + 8), (x + sheet_w - 10, y + sheet_h), (x - 8, y + sheet_h - 6)],
                fill=(232, 226, 202),
                outline=(98, 86, 62),
            )
            for row in range(4):
                yy = y + 22 + row * max(10, sheet_h // 7)
                draw.line([x + 16, yy, x + sheet_w - 18, yy + int(np.sin(progress * np.pi + row) * 2)], fill=(83, 94, 108), width=2)
        pen_x = base_x + int(sheet_w * 0.82)
        pen_y = base_y + int(sheet_h * 0.78)
        draw.line([pen_x, pen_y, pen_x + int(self.width * 0.10), pen_y - int(self.height * 0.03)], fill=accent, width=5)
        draw.line([pen_x + int(self.width * 0.10), pen_y - int(self.height * 0.03), pen_x + int(self.width * 0.12), pen_y - int(self.height * 0.04)], fill=(42, 42, 42), width=3)

    def _draw_milk_tea_prop(self, draw: ImageDraw.ImageDraw, accent: tuple[int, int, int]) -> None:
        for i, x in enumerate([int(self.width * 0.58), int(self.width * 0.68)]):
            y = int(self.height * (0.60 + i * 0.03))
            cup_w = int(self.width * 0.055)
            cup_h = int(self.height * 0.14)
            draw.rounded_rectangle([x, y, x + cup_w, y + cup_h], radius=8, fill=(202, 154, 96), outline=(92, 66, 48), width=2)
            draw.rectangle([x - 4, y - 8, x + cup_w + 4, y + 6], fill=(232, 226, 205), outline=(118, 104, 82), width=1)
            draw.line([x + cup_w // 2, y - 40, x + cup_w // 2 + 18, y + 8], fill=accent, width=3)
            for pearl in range(4):
                px = x + 10 + pearl * max(4, cup_w // 5)
                draw.ellipse([px - 3, y + cup_h - 18, px + 3, y + cup_h - 12], fill=(58, 35, 28))

    def _draw_computer_headphone_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x0 = int(self.width * 0.50)
        y0 = int(self.height * 0.42)
        x1 = int(self.width * 0.82)
        y1 = int(self.height * 0.62)
        pulse = 0.4 + 0.6 * np.sin(progress * np.pi * 2) ** 2
        draw.rectangle([x0, y0, x1, y1], fill=(14, 22, 32), outline=(94, 142, 178), width=4)
        draw.rectangle([x0 + 16, y0 + 14, x1 - 16, y1 - 16], fill=(int(40 + pulse * 60), int(75 + pulse * 80), int(110 + pulse * 80)))
        draw.line([(x0 + x1) // 2, y1, (x0 + x1) // 2, y1 + 42], fill=(46, 50, 54), width=5)
        draw.arc([x0 - 58, y0 + 62, x0 + 8, y0 + 144], 80, 280, fill=accent, width=6)
        draw.rounded_rectangle([x0 - 66, y0 + 96, x0 - 40, y0 + 138], radius=8, fill=(28, 30, 36))
        draw.rounded_rectangle([x0 - 10, y0 + 96, x0 + 16, y0 + 138], radius=8, fill=(28, 30, 36))

    def _draw_schoolbag_prop(self, draw: ImageDraw.ImageDraw, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.22)
        y = int(self.height * 0.68)
        w = int(self.width * 0.12)
        h = int(self.height * 0.16)
        draw.rounded_rectangle([x, y, x + w, y + h], radius=12, fill=(45, 56, 76), outline=(118, 132, 150), width=3)
        draw.arc([x + 12, y - 22, x + w - 12, y + 40], 200, 340, fill=accent, width=5)
        draw.rectangle([x + 16, y + int(h * 0.52), x + w - 16, y + int(h * 0.82)], fill=(64, 77, 98), outline=(125, 138, 154), width=2)

    def _draw_shop_freezer_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x0 = int(self.width * 0.56)
        y0 = int(self.height * 0.38)
        x1 = int(self.width * 0.88)
        y1 = int(self.height * 0.62)
        draw.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=(188, 216, 224), outline=(112, 136, 148), width=3)
        shine = int(np.sin(progress * np.pi * 2) * 10)
        draw.line([x0 + 18 + shine, y0 + 18, x1 - 20 + shine, y1 - 18], fill=(240, 252, 255), width=4)
        bag_x = int(self.width * 0.48)
        bag_y = int(self.height * 0.66)
        draw.polygon([(bag_x, bag_y), (bag_x + 70, bag_y - 12), (bag_x + 86, bag_y + 78), (bag_x - 12, bag_y + 68)], fill=(224, 224, 214), outline=(120, 116, 104))
        draw.arc([bag_x + 18, bag_y - 34, bag_x + 58, bag_y + 18], 210, 330, fill=accent, width=3)

    def _draw_phone_prop(self, draw: ImageDraw.ImageDraw, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.60)
        y = int(self.height * 0.56)
        w = int(self.width * 0.07)
        h = int(self.height * 0.18)
        draw.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=(14, 18, 22), outline=(118, 126, 132), width=3)
        draw.rectangle([x + 8, y + 14, x + w - 8, y + h - 18], fill=(57, 91, 112), outline=(121, 157, 178), width=1)
        draw.ellipse([x + w // 2 - 4, y + h - 13, x + w // 2 + 4, y + h - 5], fill=accent)

    def _draw_courtroom_gavel_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.52)
        y = int(self.height * 0.58)
        swing = int(np.sin(progress * np.pi) * 8)
        draw.rectangle([x - 34, y + 42, x + 82, y + 62], fill=(91, 55, 34), outline=(184, 128, 72), width=3)
        draw.ellipse([x - 46, y + 32, x + 92, y + 72], outline=(205, 151, 83), width=3)
        draw.line([x - 82, y - 10 + swing, x + 24, y + 36], fill=(79, 45, 30), width=12)
        draw.rectangle([x + 16, y + 24, x + 74, y + 54], fill=(112, 65, 38), outline=(203, 148, 82), width=3)
        draw.rectangle([x + 6, y + 20, x + 22, y + 58], fill=(86, 51, 34), outline=(203, 148, 82), width=2)

    def _draw_court_report_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.32)
        y = int(self.height * 0.63)
        w = int(self.width * 0.20)
        h = int(self.height * 0.17)
        draw.polygon([(x, y + 8), (x + w, y), (x + w + 8, y + h), (x - 8, y + h + 10)], fill=(224, 220, 201), outline=(86, 78, 62))
        for i in range(5):
            yy = y + 22 + i * max(10, h // 7)
            draw.line([x + 20, yy, x + w - 22, yy - 4], fill=(104, 96, 80), width=2)
        draw.rectangle([x + w - 56, y + h - 42, x + w - 16, y + h - 14], fill=(158, 37, 42), outline=(95, 24, 27), width=2)
        if int(progress * 5) % 2 == 0:
            draw.line([x + 18, y + h + 18, x + w - 14, y + h + 5], fill=accent, width=2)

    def _draw_court_evidence_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.54)
        y = int(self.height * 0.58)
        w = int(self.width * 0.18)
        h = int(self.height * 0.20)
        draw.rectangle([x, y, x + w, y + h], fill=(210, 220, 216), outline=(74, 86, 84), width=3)
        draw.rectangle([x + 12, y + 12, x + w - 12, y + 40], fill=(235, 225, 164), outline=(112, 103, 63), width=2)
        pen_x = x + int(w * 0.48)
        pen_y = y + int(h * 0.62)
        draw.line([pen_x - 48, pen_y + 14, pen_x + 62, pen_y - 20], fill=(42, 34, 34), width=7)
        draw.line([pen_x + 42, pen_y - 14, pen_x + 72, pen_y - 24], fill=(183, 190, 190), width=4)
        for i in range(4):
            drop_x = pen_x - 16 + i * 16
            drop_y = pen_y + int(6 * np.sin(progress * np.pi * 2 + i))
            draw.ellipse([drop_x - 5, drop_y - 4, drop_x + 6, drop_y + 7], fill=(137, 22, 32), outline=(79, 14, 20))

    def _draw_court_audio_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.34)
        y = int(self.height * 0.67)
        draw.rounded_rectangle([x, y, x + 120, y + 34], radius=8, fill=(27, 30, 35), outline=(139, 146, 150), width=3)
        draw.rectangle([x + 18, y + 8, x + 74, y + 26], fill=(54, 61, 66), outline=(116, 126, 130), width=1)
        pulse = int(progress * 8) % 2 == 0
        draw.ellipse([x + 90, y + 8, x + 112, y + 28], fill=(220, 45, 50) if pulse else (86, 30, 34), outline=accent, width=2)
        speaker_x = int(self.width * 0.74)
        speaker_y = int(self.height * 0.50)
        draw.rectangle([speaker_x, speaker_y, speaker_x + 72, speaker_y + 118], fill=(28, 32, 38), outline=(130, 138, 144), width=3)
        draw.ellipse([speaker_x + 14, speaker_y + 18, speaker_x + 58, speaker_y + 62], fill=(13, 16, 19), outline=(88, 96, 102), width=2)
        for i in range(3):
            radius = 18 + i * 16 + int(4 * np.sin(progress * np.pi * 2))
            draw.arc([speaker_x - radius, speaker_y + 38 - radius, speaker_x + radius, speaker_y + 38 + radius], 300, 58, fill=accent, width=2)

    def _draw_bailiff_restraint_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        base_x = int(self.width * 0.57)
        base_y = int(self.height * 0.66)
        sway = int(np.sin(progress * np.pi * 2) * 5)
        draw.line([base_x - 112, base_y + sway, base_x - 28, base_y - 28 + sway], fill=(41, 47, 54), width=12)
        draw.line([base_x - 28, base_y - 28 + sway, base_x + 64, base_y + 2], fill=(41, 47, 54), width=12)
        draw.ellipse([base_x + 48, base_y - 8, base_x + 82, base_y + 24], fill=(184, 139, 104), outline=(72, 55, 44), width=2)
        draw.line([base_x - 90, base_y + 36, base_x + 92, base_y + 36], fill=(118, 77, 49), width=6)
        draw.rectangle([base_x - 42, base_y + 14, base_x + 76, base_y + 58], fill=(80, 52, 40), outline=(178, 135, 81), width=2)
        draw.line([base_x - 20, base_y - 44, base_x + 12, base_y - 6], fill=accent, width=3)

    def _draw_livestream_overlay_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        panel_x0 = int(self.width * 0.70)
        panel_y0 = int(self.height * 0.16)
        panel_x1 = int(self.width * 0.94)
        panel_y1 = int(self.height * 0.58)
        draw.rounded_rectangle([panel_x0, panel_y0, panel_x1, panel_y1], radius=10, fill=(13, 18, 24), outline=(112, 142, 158), width=3)
        for i in range(8):
            yy = panel_y0 + 22 + i * max(16, (panel_y1 - panel_y0 - 44) // 8) + int(progress * 18) % 12
            color = (86, 167, 190) if i % 3 == 0 else (214, 216, 206)
            width = int((panel_x1 - panel_x0) * (0.42 + 0.10 * (i % 4)))
            draw.rounded_rectangle([panel_x0 + 18, yy, panel_x0 + 18 + width, yy + 8], radius=4, fill=color)

        hot_x = int(self.width * 0.08)
        hot_y = int(self.height * 0.18)
        hot_w = int(self.width * 0.23)
        hot_h = int(self.height * 0.15)
        draw.rounded_rectangle([hot_x, hot_y, hot_x + hot_w, hot_y + hot_h], radius=8, fill=(235, 226, 202), outline=(165, 61, 58), width=3)
        draw.rectangle([hot_x + 12, hot_y + 12, hot_x + hot_w - 12, hot_y + 32], fill=(174, 42, 48), outline=(105, 28, 34))
        for i in range(3):
            yy = hot_y + 48 + i * 18
            draw.line([hot_x + 18, yy, hot_x + hot_w - 18, yy], fill=(91, 80, 69), width=2)
        arrow_y = hot_y + hot_h - 18
        draw.line([hot_x + 28, arrow_y, hot_x + hot_w - 32, arrow_y - int(20 * np.sin(progress * np.pi) ** 2)], fill=(208, 62, 67), width=4)

        screen_x0 = int(self.width * 0.35)
        screen_y0 = int(self.height * 0.16)
        screen_x1 = int(self.width * 0.67)
        screen_y1 = int(self.height * 0.42)
        draw.rectangle([screen_x0, screen_y0, screen_x1, screen_y1], fill=(15, 22, 30), outline=(156, 177, 188), width=3)
        video_x0 = screen_x0 + 18
        video_y0 = screen_y0 + 24
        video_x1 = screen_x1 - 18
        video_y1 = screen_y1 - 30
        draw.rectangle([video_x0, video_y0, video_x1, video_y1], fill=(48, 61, 72), outline=(111, 134, 146), width=2)
        play_x = video_x0 + int((video_x1 - video_x0) * 0.20)
        play_y = video_y0 + int((video_y1 - video_y0) * 0.50)
        draw.polygon([(play_x, play_y - 22), (play_x, play_y + 22), (play_x + 38, play_y)], fill=(222, 77, 72))
        for i in range(3):
            yy = video_y0 + 20 + i * max(14, (video_y1 - video_y0 - 32) // 3)
            draw.line([video_x0 + 70, yy, video_x1 - 18, yy], fill=(221, 218, 190), width=3)

        mic_x = int(self.width * 0.52)
        mic_y = int(self.height * 0.58)
        draw.line([mic_x, mic_y + 48, mic_x, mic_y + 120], fill=(26, 30, 34), width=5)
        draw.ellipse([mic_x - 18, mic_y, mic_x + 18, mic_y + 48], fill=(32, 36, 42), outline=(151, 160, 164), width=3)
        for i in range(3):
            radius = 24 + i * 15 + int(3 * np.sin(progress * np.pi * 2))
            draw.arc([mic_x - radius, mic_y + 20 - radius, mic_x + radius, mic_y + 20 + radius], 300, 58, fill=accent, width=2)

    def _draw_wedding_ring_champagne_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        tower_x = int(self.width * 0.70)
        tower_y = int(self.height * 0.54)
        for row in range(4):
            count = 4 - row
            for col in range(count):
                gx = tower_x + (col - count / 2) * 28 + row * 14
                gy = tower_y + row * 34
                draw.polygon([(gx - 10, gy), (gx + 10, gy), (gx + 6, gy + 24), (gx - 6, gy + 24)], fill=(231, 216, 186), outline=(135, 119, 86))
                draw.polygon([(gx - 7, gy + 10), (gx + 7, gy + 10), (gx + 5, gy + 21), (gx - 5, gy + 21)], fill=(224, 166, 75))
        ring_x = int(tower_x - 70 + 12 * np.sin(progress * np.pi))
        ring_y = int(tower_y + 92 - 10 * np.sin(progress * np.pi))
        draw.ellipse([ring_x - 20, ring_y - 12, ring_x + 20, ring_y + 28], outline=(234, 193, 87), width=7)
        draw.ellipse([ring_x - 9, ring_y + 1, ring_x + 9, ring_y + 18], outline=(77, 63, 44), width=2)
        box_x = int(self.width * 0.38)
        box_y = int(self.height * 0.64)
        draw.rectangle([box_x, box_y + 20, box_x + 92, box_y + 68], fill=(42, 31, 38), outline=(172, 129, 84), width=3)
        draw.polygon([(box_x, box_y + 20), (box_x + 46, box_y), (box_x + 92, box_y + 20)], fill=(76, 46, 56), outline=(172, 129, 84))
        bouquet_x = int(self.width * 0.23)
        bouquet_y = int(self.height * 0.62)
        for i in range(8):
            x = bouquet_x + (i % 4) * 12 - 18
            y = bouquet_y + (i // 4) * 14
            draw.ellipse([x - 10, y - 10, x + 10, y + 10], fill=(235, 209, 213), outline=(151, 101, 112))
        draw.line([bouquet_x, bouquet_y + 20, bouquet_x + 34, bouquet_y + 94], fill=(68, 112, 76), width=4)
        draw.line([bouquet_x + 16, bouquet_y + 20, bouquet_x + 18, bouquet_y + 94], fill=(68, 112, 76), width=4)

    def _draw_wedding_projection_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x0 = int(self.width * 0.28)
        y0 = int(self.height * 0.17)
        x1 = int(self.width * 0.72)
        y1 = int(self.height * 0.42)
        draw.rectangle([x0, y0, x1, y1], fill=(14, 18, 24), outline=(216, 199, 178), width=4)
        video_x0 = x0 + 28
        video_y0 = y0 + 28
        video_x1 = x1 - 28
        video_y1 = y1 - 34
        draw.rectangle([video_x0, video_y0, video_x1, video_y1], fill=(44, 55, 65), outline=(132, 149, 158), width=2)
        draw.polygon(
            [(video_x0 + 28, video_y0 + 22), (video_x0 + 28, video_y1 - 22), (video_x0 + 84, (video_y0 + video_y1) // 2)],
            fill=(230, 77, 72),
        )
        for i in range(3):
            yy = video_y0 + 20 + i * 24
            draw.line([video_x0 + 112, yy, video_x1 - 20, yy], fill=(225, 214, 177), width=3)
        draw.rectangle([video_x1 - 78, video_y1 - 30, video_x1 - 18, video_y1 - 10], fill=(110, 37, 42), outline=accent, width=2)

    def _draw_banquet_spill_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.42)
        y = int(self.height * 0.70)
        table_w = int(self.width * 0.34)
        draw.ellipse([x, y - 20, x + table_w, y + 42], fill=(226, 217, 204), outline=(130, 111, 92), width=3)
        spill_w = int(self.width * (0.18 + 0.04 * np.sin(progress * np.pi) ** 2))
        draw.ellipse([x + 72, y + 2, x + 72 + spill_w, y + 32], fill=(187, 127, 53), outline=(226, 180, 93), width=2)
        cup_x = x + 42
        cup_y = y - 52
        draw.polygon([(cup_x, cup_y + 6), (cup_x + 42, cup_y), (cup_x + 54, cup_y + 32), (cup_x + 10, cup_y + 44)], fill=(229, 220, 196), outline=(123, 103, 78))
        draw.polygon([(cup_x + 8, cup_y + 17), (cup_x + 42, cup_y + 12), (cup_x + 47, cup_y + 27), (cup_x + 14, cup_y + 34)], fill=(220, 161, 70))
        for i in range(3):
            drop_x = x + 72 + spill_w - 6 + i * 18
            draw.ellipse([drop_x, y + 14 + i * 4, drop_x + 12, y + 22 + i * 4], fill=(185, 122, 50))

    def _draw_medicine_bottle_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.56)
        y = int(self.height * 0.66)
        draw.rounded_rectangle([x, y, x + 52, y + 90], radius=8, fill=(222, 228, 214), outline=(80, 91, 78), width=3)
        draw.rectangle([x + 12, y + 30, x + 40, y + 58], fill=(201, 75, 72), outline=(112, 50, 48), width=2)
        draw.rectangle([x + 14, y - 20, x + 38, y + 4], fill=(62, 72, 78), outline=(138, 148, 152), width=2)
        for i in range(4):
            pill_x = x - 56 + i * 26
            pill_y = y + 56 + int(4 * np.sin(progress * np.pi * 2 + i))
            draw.ellipse([pill_x, pill_y, pill_x + 18, pill_y + 10], fill=(236, 226, 188), outline=(128, 111, 78))

    def _draw_audio_cable_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        speaker_x = int(self.width * 0.78)
        speaker_y = int(self.height * 0.50)
        draw.rectangle([speaker_x, speaker_y, speaker_x + 76, speaker_y + 126], fill=(25, 28, 34), outline=(130, 139, 144), width=3)
        draw.ellipse([speaker_x + 14, speaker_y + 18, speaker_x + 62, speaker_y + 66], fill=(11, 14, 18), outline=(88, 94, 99), width=2)
        draw.ellipse([speaker_x + 22, speaker_y + 78, speaker_x + 54, speaker_y + 110], fill=(14, 17, 20), outline=(88, 94, 99), width=2)
        cable = []
        for i in range(7):
            x = speaker_x - i * 52
            y = speaker_y + 116 + int(np.sin(progress * np.pi * 2 + i) * 9)
            cable.append((x, y))
        draw.line(cable, fill=(14, 16, 18), width=7)
        draw.line(cable, fill=accent, width=2)
        plug_x, plug_y = cable[-1]
        draw.rectangle([plug_x - 30, plug_y - 10, plug_x, plug_y + 10], fill=(60, 64, 68), outline=(148, 154, 156), width=2)

    def _draw_projection_evidence_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x0 = int(self.width * 0.38)
        y0 = int(self.height * 0.18)
        x1 = int(self.width * 0.78)
        y1 = int(self.height * 0.44)
        glow = int(18 * np.sin(progress * np.pi) ** 2)
        draw.rectangle([x0, y0, x1, y1], fill=(10, 18, 24), outline=(171, 193, 203), width=4)
        for i in range(5):
            yy = y0 + 28 + i * max(12, (y1 - y0 - 58) // 5)
            draw.line([x0 + 26, yy, x1 - 26, yy], fill=(60, 105 + glow, 128 + glow), width=2)
        chart = []
        for i, offset in enumerate([52, 36, 68, 30, 84, 48, 92, 26]):
            x = x0 + 28 + i * max(1, (x1 - x0 - 56) // 7)
            chart.append((x, y1 - offset))
        draw.line(chart, fill=(232, 79, 76), width=4)
        for x, y in chart:
            draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(244, 198, 92))
        draw.rectangle([x0 + 30, y1 - 36, x0 + 112, y1 - 18], fill=(34, 47, 55), outline=accent, width=2)

    def _draw_usb_drive_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.42 + 12 * np.sin(progress * np.pi))
        y = int(self.height * 0.68)
        w = int(self.width * 0.12)
        h = int(self.height * 0.045)
        draw.rounded_rectangle([x, y, x + w, y + h], radius=7, fill=(16, 19, 23), outline=(146, 153, 158), width=3)
        draw.rectangle([x + w - 8, y + 6, x + w + 34, y + h - 6], fill=(179, 185, 186), outline=(82, 88, 90), width=2)
        draw.rectangle([x + 18, y + 8, x + 54, y + h - 8], fill=(33, 42, 50), outline=accent, width=2)
        draw.line([x + 22, y + h + 10, x + w + 26, y + h + 2], fill=(88, 97, 103), width=3)

    def _draw_contract_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.52)
        y = int(self.height * 0.66)
        w = int(self.width * 0.20)
        h = int(self.height * 0.16)
        if progress > 0.45:
            left = [(x, y + 8), (x + w // 2 - 10, y), (x + w // 2 - 4, y + h), (x - 8, y + h - 6)]
            right = [(x + w // 2 + 14, y + 4), (x + w, y - 2), (x + w + 8, y + h - 8), (x + w // 2 + 4, y + h)]
            draw.polygon(left, fill=(224, 220, 202), outline=(88, 78, 58))
            draw.polygon(right, fill=(232, 226, 204), outline=(88, 78, 58))
            draw.line([x + w // 2 + 2, y + 8, x + w // 2 - 2, y + h - 8], fill=(158, 54, 48), width=3)
        else:
            draw.polygon([(x, y + 10), (x + w, y), (x + w + 10, y + h), (x - 8, y + h + 8)], fill=(226, 222, 204), outline=(88, 78, 58))
        for i in range(5):
            yy = y + 22 + i * max(9, h // 7)
            draw.line([x + 24, yy, x + w - 22, yy - 4], fill=(106, 98, 82), width=2)
        pen_x = x - int(self.width * 0.08)
        pen_y = y + int(self.height * 0.03)
        draw.line([pen_x, pen_y, pen_x + 88, pen_y - 14], fill=(23, 31, 40), width=7)
        draw.line([pen_x + 70, pen_y - 11, pen_x + 100, pen_y - 16], fill=accent, width=3)

    def _draw_recording_pen_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.34)
        y = int(self.height * 0.66)
        w = int(self.width * 0.16)
        h = int(self.height * 0.055)
        draw.rounded_rectangle([x, y, x + w, y + h], radius=10, fill=(28, 31, 35), outline=(142, 148, 151), width=3)
        draw.rectangle([x + 18, y + 8, x + w - 44, y + h - 8], fill=(54, 61, 66), outline=(116, 126, 130), width=1)
        pulse = int(progress * 8) % 2 == 0
        draw.ellipse([x + w - 34, y + 11, x + w - 14, y + h - 11], fill=(220, 45, 50) if pulse else (86, 30, 34), outline=accent, width=2)
        speaker_x = int(self.width * 0.72)
        speaker_y = int(self.height * 0.56)
        draw.rectangle([speaker_x, speaker_y, speaker_x + 70, speaker_y + 110], fill=(28, 32, 38), outline=(130, 138, 144), width=3)
        draw.ellipse([speaker_x + 15, speaker_y + 18, speaker_x + 55, speaker_y + 58], fill=(13, 16, 19), outline=(88, 96, 102), width=2)
        draw.ellipse([speaker_x + 22, speaker_y + 72, speaker_x + 48, speaker_y + 98], fill=(15, 18, 22), outline=(88, 96, 102), width=2)
        for i in range(3):
            radius = 18 + i * 16 + int(4 * np.sin(progress * np.pi * 2))
            draw.arc([speaker_x - radius, speaker_y + 22 - radius, speaker_x + radius, speaker_y + 22 + radius], 300, 58, fill=accent, width=2)

    def _draw_coffee_spill_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.46)
        y = int(self.height * 0.72)
        spill_w = int(self.width * (0.20 + 0.04 * np.sin(progress * np.pi) ** 2))
        draw.ellipse([x, y, x + spill_w, y + 42], fill=(101, 61, 34), outline=(159, 104, 58), width=3)
        draw.ellipse([x + 30, y + 8, x + spill_w - 28, y + 28], outline=(205, 144, 79), width=2)
        cup_x = x - 54
        cup_y = y - 24
        draw.polygon([(cup_x, cup_y + 28), (cup_x + 76, cup_y + 4), (cup_x + 88, cup_y + 42), (cup_x + 14, cup_y + 66)], fill=(205, 212, 210), outline=(78, 84, 86))
        draw.ellipse([cup_x + 2, cup_y, cup_x + 78, cup_y + 34], fill=(226, 230, 226), outline=(78, 84, 86), width=2)
        draw.ellipse([cup_x + 15, cup_y + 8, cup_x + 66, cup_y + 27], fill=(92, 55, 31), outline=(136, 83, 45), width=1)
        for i in range(4):
            drop_x = x + spill_w - 8 + i * 18
            drop_y = y + 18 + int(np.sin(progress * np.pi * 2 + i) * 4)
            draw.ellipse([drop_x, drop_y, drop_x + 12, drop_y + 7], fill=(103, 62, 34))

    def _draw_bowl_noodles_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.52)
        y = int(self.height * 0.66)
        w = int(self.width * 0.18)
        h = int(self.height * 0.10)
        draw.ellipse([x, y, x + w, y + h], fill=(224, 218, 200), outline=(82, 71, 58), width=3)
        draw.rectangle([x + 10, y + h // 2, x + w - 10, y + h], fill=(190, 177, 152), outline=(82, 71, 58), width=2)
        for i in range(5):
            yy = y + 18 + i * 5
            draw.arc([x + 18, yy - 12, x + w - 18, yy + 12], 10, 170, fill=(207, 169, 89), width=2)
        for i in range(4):
            steam_x = x + 34 + i * 24
            offset = int(np.sin(progress * np.pi * 2 + i) * 4)
            draw.arc([steam_x + offset, y - 42, steam_x + 24 + offset, y - 8], 105, 260, fill=_lerp_color(accent, (230, 222, 202), 0.55), width=2)

    def _draw_note_on_container_prop(self, draw: ImageDraw.ImageDraw, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.32)
        y = int(self.height * 0.58)
        w = int(self.width * 0.18)
        h = int(self.height * 0.12)
        draw.rectangle([x, y, x + w, y + h], fill=(178, 218, 214), outline=(70, 91, 92), width=3)
        note_x = x + int(w * 0.18)
        note_y = y - int(h * 0.30)
        note_w = int(w * 0.72)
        note_h = int(h * 0.58)
        draw.rectangle([note_x, note_y, note_x + note_w, note_y + note_h], fill=(236, 224, 174), outline=(107, 91, 52), width=2)
        for i in range(3):
            yy = note_y + 10 + i * 10
            draw.line([note_x + 10, yy, note_x + note_w - 10, yy], fill=(104, 89, 58), width=1)
        draw.line([note_x + 12, note_y + note_h - 8, note_x + note_w - 12, note_y + note_h - 8], fill=accent, width=2)

    def _draw_flashlight_homework_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.46)
        y = int(self.height * 0.64)
        w = int(self.width * 0.20)
        h = int(self.height * 0.12)
        draw.rectangle([x, y, x + w, y + h], fill=(226, 220, 202), outline=(84, 74, 62), width=3)
        for i in range(4):
            yy = y + 18 + i * 14
            draw.line([x + 14, yy, x + w - 14, yy], fill=(121, 111, 92), width=1)
        light_x = x - 28
        light_y = y + 8
        draw.rectangle([light_x - 34, light_y, light_x, light_y + 18], fill=(47, 51, 55), outline=(137, 142, 145), width=2)
        draw.polygon(
            [(light_x, light_y - 10), (x + w + 42, y - 24), (x + w + 22, y + h + 34), (light_x, light_y + 30)],
            fill=(142, 121, 60),
        )
        draw.ellipse([light_x - 6, light_y - 3, light_x + 10, light_y + 25], fill=(235, 205, 108), outline=accent, width=2)

    def _draw_crashed_taxi_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        cx = int(self.width * 0.54)
        cy = int(self.height * 0.61)
        w = int(self.width * 0.28)
        h = int(self.height * 0.15)
        tilt = int(np.sin(progress * np.pi * 2) * 3)
        body = [
            (cx - w // 2, cy + h // 2 + tilt),
            (cx + w // 2, cy + h // 2 - 18 + tilt),
            (cx + w // 2 - 22, cy - h // 2 + tilt),
            (cx - w // 2 - 18, cy - h // 2 + 16 + tilt),
        ]
        draw.polygon(body, fill=(202, 156, 52), outline=(66, 54, 34))
        draw.rectangle([cx - int(w * 0.18), cy - int(h * 0.70), cx + int(w * 0.20), cy - int(h * 0.42)], fill=(35, 43, 49), outline=(218, 195, 112), width=2)
        draw.rectangle([cx - 18, cy - int(h * 0.90), cx + 42, cy - int(h * 0.72)], fill=(235, 214, 92), outline=(75, 64, 34), width=2)
        for wx in [cx - int(w * 0.32), cx + int(w * 0.31)]:
            draw.ellipse([wx - 22, cy + 22, wx + 22, cy + 66], fill=(16, 18, 20), outline=(104, 111, 114), width=3)
            draw.ellipse([wx - 9, cy + 35, wx + 9, cy + 53], fill=(74, 82, 87))
        draw.line([cx - w // 2 - 18, cy + h // 2 + 6, cx + w // 2 + 4, cy - h // 2 - 14], fill=(251, 224, 120), width=2)
        belt_x = cx + int(w * 0.07)
        draw.line([belt_x - 28, cy - 4, belt_x + 26, cy + 42], fill=(34, 37, 41), width=4)

    def _draw_engine_smoke_fire_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        base_x = int(self.width * 0.67)
        base_y = int(self.height * 0.54)
        for i in range(6):
            radius = 18 + i * 7
            x = base_x + int(np.sin(progress * np.pi * 2 + i) * 10) + i * 12
            y = base_y - i * 13 - int(progress * 20) % 12
            shade = 175 - i * 12
            draw.ellipse([x - radius, y - radius // 2, x + radius, y + radius // 2], fill=(shade, shade, shade), outline=(92, 96, 98))
        for i in range(3):
            x = base_x - 16 + i * 20
            flame_h = int(self.height * (0.08 + 0.02 * np.sin(progress * np.pi * 2 + i)))
            draw.polygon([(x, base_y + 28), (x + 12, base_y - flame_h), (x + 28, base_y + 30)], fill=(226, 84, 32), outline=(108, 38, 24))
            draw.polygon([(x + 8, base_y + 24), (x + 16, base_y - flame_h // 2), (x + 23, base_y + 25)], fill=(250, 190, 68))

    def _draw_fire_extinguisher_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.72)
        y = int(self.height * 0.66)
        h = int(self.height * 0.18)
        draw.rounded_rectangle([x, y, x + 34, y + h], radius=10, fill=(190, 35, 38), outline=(82, 22, 24), width=3)
        draw.rectangle([x + 8, y + 22, x + 27, y + 44], fill=(235, 220, 180), outline=(90, 76, 50), width=1)
        draw.rectangle([x + 9, y - 12, x + 27, y + 8], fill=(58, 62, 66), outline=(135, 139, 142), width=2)
        draw.line([x + 27, y - 2, x + 84, y - 26], fill=(64, 70, 74), width=3)
        spray_x = x + 86
        for i in range(5):
            offset = int(progress * 18) + i * 9
            draw.line([spray_x + offset, y - 18 - i * 4, spray_x + 54 + offset, y - 30 - i * 7], fill=(215, 222, 220), width=2)

    def _draw_ambulance_stretcher_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        van_x = int(self.width * 0.08)
        van_y = int(self.height * 0.50)
        van_w = int(self.width * 0.24)
        van_h = int(self.height * 0.16)
        draw.rectangle([van_x, van_y, van_x + van_w, van_y + van_h], fill=(225, 230, 226), outline=(70, 78, 84), width=3)
        draw.rectangle([van_x + 18, van_y + 20, van_x + 70, van_y + 58], fill=(48, 82, 112), outline=(129, 163, 186), width=2)
        draw.rectangle([van_x + van_w - 74, van_y + 18, van_x + van_w - 18, van_y + 60], fill=(48, 82, 112), outline=(129, 163, 186), width=2)
        cross_x = van_x + van_w // 2
        cross_y = van_y + van_h // 2
        draw.rectangle([cross_x - 18, cross_y - 5, cross_x + 18, cross_y + 5], fill=(199, 38, 48))
        draw.rectangle([cross_x - 5, cross_y - 18, cross_x + 5, cross_y + 18], fill=(199, 38, 48))
        for wx in [van_x + 44, van_x + van_w - 44]:
            draw.ellipse([wx - 14, van_y + van_h - 10, wx + 14, van_y + van_h + 18], fill=(16, 18, 20), outline=(94, 101, 105), width=2)
        blink = int(progress * 6) % 2 == 0
        light_color = (45, 137, 220) if blink else (34, 68, 102)
        draw.ellipse([cross_x - 18, van_y - 26, cross_x + 18, van_y + 8], fill=light_color, outline=(125, 174, 218), width=2)
        bed_x = int(self.width * 0.46)
        bed_y = int(self.height * 0.73)
        bed_w = int(self.width * 0.28)
        draw.rectangle([bed_x, bed_y, bed_x + bed_w, bed_y + 22], fill=(217, 222, 218), outline=(83, 91, 94), width=3)
        draw.line([bed_x + 22, bed_y + 22, bed_x - 2, bed_y + 62], fill=(91, 98, 101), width=3)
        draw.line([bed_x + bed_w - 22, bed_y + 22, bed_x + bed_w + 2, bed_y + 62], fill=(91, 98, 101), width=3)
        for wx in [bed_x + 24, bed_x + bed_w - 24]:
            draw.ellipse([wx - 7, bed_y + 56, wx + 7, bed_y + 70], fill=(22, 24, 26))
        draw.rectangle([bed_x + 20, bed_y - 18, bed_x + bed_w - 20, bed_y + 6], fill=(150, 176, 202), outline=(75, 93, 110), width=2)

    def _draw_imperial_edict_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.42)
        y = int(self.height * 0.62)
        w = int(self.width * 0.28)
        h = int(self.height * 0.13)
        draw.rectangle([x, y, x + w, y + h], fill=(226, 200, 124), outline=(105, 75, 36), width=3)
        for i in range(4):
            yy = y + 16 + i * 12
            draw.line([x + 24, yy, x + w - 28, yy], fill=(109, 74, 43), width=1)
        seal_x = x + w - 58
        seal_y = y + h - 44
        draw.rectangle([seal_x, seal_y, seal_x + 42, seal_y + 34], fill=(165, 38, 34), outline=(92, 20, 22), width=2)
        stamp_x = x - int(self.width * 0.08)
        stamp_y = y - int(self.height * 0.04)
        draw.rounded_rectangle([stamp_x, stamp_y, stamp_x + 62, stamp_y + 46], radius=6, fill=(122, 72, 30), outline=(218, 166, 74), width=3)
        draw.rectangle([stamp_x + 18, stamp_y - 22, stamp_x + 44, stamp_y], fill=(92, 55, 30), outline=(218, 166, 74), width=2)
        if int(progress * 4) % 2 == 0:
            draw.line([stamp_x + 6, stamp_y + 47, seal_x + 22, seal_y + 34], fill=(155, 36, 34), width=2)

    def _draw_poison_cup_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.64)
        y = int(self.height * 0.60)
        cup_w = int(self.width * 0.08)
        cup_h = int(self.height * 0.14)
        draw.ellipse([x, y, x + cup_w, y + 28], fill=(193, 194, 184), outline=(79, 83, 82), width=3)
        draw.rectangle([x + 8, y + 12, x + cup_w - 8, y + cup_h], fill=(177, 181, 176), outline=(79, 83, 82), width=3)
        draw.ellipse([x + 9, y + 8, x + cup_w - 9, y + 25], fill=(28, 20, 27), outline=(71, 36, 50), width=2)
        for i in range(3):
            steam_x = x + 16 + i * 12 + int(np.sin(progress * np.pi * 2 + i) * 3)
            draw.arc([steam_x, y - 32, steam_x + 18, y - 4], 120, 260, fill=(91, 78, 90), width=2)
        draw.line([x + cup_w // 2, y + cup_h, x + cup_w // 2, y + cup_h + 24], fill=(126, 126, 118), width=4)
        draw.ellipse([x + 10, y + cup_h + 20, x + cup_w - 10, y + cup_h + 34], fill=(154, 154, 145), outline=(82, 82, 76))

    def _draw_brazier_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.20)
        y = int(self.height * 0.66)
        w = int(self.width * 0.14)
        h = int(self.height * 0.10)
        draw.ellipse([x, y, x + w, y + h], fill=(66, 49, 39), outline=(187, 126, 62), width=3)
        draw.rectangle([x + 16, y + h // 2, x + w - 16, y + h + 34], fill=(58, 42, 36), outline=(158, 101, 52), width=3)
        for i in range(4):
            flame_x = x + 24 + i * int(w * 0.18)
            flame_h = int(self.height * (0.07 + 0.015 * np.sin(progress * np.pi * 2 + i)))
            draw.polygon([(flame_x, y + 22), (flame_x + 10, y - flame_h), (flame_x + 22, y + 24)], fill=(229, 91, 32), outline=(103, 42, 25))
            draw.polygon([(flame_x + 7, y + 18), (flame_x + 12, y - flame_h // 2), (flame_x + 18, y + 19)], fill=(248, 188, 67))
        for i in range(5):
            sx = x + 12 + i * 20 + int(progress * 14) % 8
            draw.line([sx, y - 4 - i * 4, sx + 16, y - 18 - i * 6], fill=(202, 132, 58), width=1)

    def _draw_palace_sword_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.78)
        y = int(self.height * 0.56)
        blade = [(x, y), (x + int(self.width * 0.13), y - int(self.height * 0.20)), (x + int(self.width * 0.05), y + 6)]
        draw.polygon(blade, fill=(214, 220, 218), outline=(82, 90, 95))
        draw.line([x + 8, y - 2, x + int(self.width * 0.12), y - int(self.height * 0.18)], fill=(248, 248, 236), width=2)
        draw.rectangle([x - 32, y + 3, x + 10, y + 20], fill=(74, 38, 28), outline=(213, 156, 65), width=2)
        draw.ellipse([x - 46, y - 2, x - 22, y + 24], outline=(213, 156, 65), width=3)
        if int(progress * 5) % 2 == 0:
            draw.line([x + 18, y - 14, x + 54, y - 52], fill=accent, width=1)

    def _draw_folding_screen_prop(self, draw: ImageDraw.ImageDraw, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.12)
        y = int(self.height * 0.32)
        panel_w = int(self.width * 0.08)
        panel_h = int(self.height * 0.34)
        for i in range(4):
            px = x + i * panel_w
            fill = (92, 64, 54) if i % 2 == 0 else (104, 72, 58)
            draw.rectangle([px, y, px + panel_w, y + panel_h], fill=fill, outline=(196, 139, 68), width=3)
            draw.line([px + panel_w // 2, y + 14, px + panel_w // 2, y + panel_h - 14], fill=(158, 112, 65), width=1)
            draw.ellipse([px + 18, y + 38, px + panel_w - 18, y + 78], outline=accent, width=1)

    def _draw_photo_evidence_prop(self, draw: ImageDraw.ImageDraw, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.46)
        y = int(self.height * 0.64)
        w = int(self.width * 0.18)
        h = int(self.height * 0.13)
        draw.rectangle([x, y, x + w, y + h], fill=(219, 213, 198), outline=(82, 75, 66), width=3)
        draw.rectangle([x + 14, y + 12, x + w - 14, y + int(h * 0.62)], fill=(46, 52, 61), outline=(122, 130, 137), width=2)
        draw.ellipse([x + int(w * 0.36), y + 22, x + int(w * 0.54), y + 42], fill=(142, 118, 92))
        draw.polygon([(x + 18, y + int(h * 0.58)), (x + w - 18, y + int(h * 0.58)), (x + w - 36, y + h - 12), (x + 34, y + h - 10)], fill=(95, 105, 112))
        draw.line([x + 20, y + h - 16, x + w - 24, y + h - 18], fill=accent, width=2)

    def _draw_cup_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.33)
        y = int(self.height * 0.63)
        w = int(self.width * 0.07)
        h = int(self.height * 0.13)
        shake = int(np.sin(progress * np.pi * 8) * 2)
        draw.ellipse([x + shake, y, x + w + shake, y + 14], fill=(198, 205, 204), outline=(72, 80, 82), width=2)
        draw.rectangle([x + 4 + shake, y + 7, x + w - 4 + shake, y + h], fill=(142, 154, 160), outline=(72, 80, 82), width=2)
        draw.ellipse([x + 4 + shake, y + h - 10, x + w - 4 + shake, y + h + 8], fill=(103, 113, 120), outline=(72, 80, 82), width=2)
        draw.arc([x + w - 2 + shake, y + 28, x + w + 26 + shake, y + 58], 280, 80, fill=accent, width=3)

    def _draw_evidence_bag_prop(self, draw: ImageDraw.ImageDraw, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.54)
        y = int(self.height * 0.50)
        w = int(self.width * 0.20)
        h = int(self.height * 0.25)
        draw.rectangle([x, y, x + w, y + h], fill=(207, 218, 215), outline=(71, 84, 86), width=3)
        draw.rectangle([x + 10, y + 12, x + w - 10, y + 38], fill=(236, 226, 161), outline=(115, 106, 63), width=2)
        for i in range(4):
            yy = y + 52 + i * 16
            draw.line([x + 18, yy, x + w - 18, yy], fill=(92, 105, 105), width=2)
        handle_x = x + int(w * 0.52)
        handle_y = y + int(h * 0.62)
        draw.rectangle([handle_x - 28, handle_y - 8, handle_x + 30, handle_y + 10], fill=(58, 43, 35), outline=(118, 95, 72), width=2)
        draw.polygon(
            [(handle_x + 8, handle_y - 8), (handle_x + 64, handle_y - 28), (handle_x + 62, handle_y - 14), (handle_x + 16, handle_y + 10)],
            fill=(194, 199, 196),
            outline=(79, 87, 88),
        )
        draw.line([handle_x + 22, handle_y - 2, handle_x + 58, handle_y - 18], fill=accent, width=2)

    def _draw_elevator_door_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x0 = int(self.width * 0.08)
        y0 = int(self.height * 0.14)
        x1 = int(self.width * 0.30)
        y1 = int(self.height * 0.68)
        draw.rectangle([x0 - 10, y0 - 12, x1 + 10, y1 + 10], fill=(48, 54, 61), outline=(166, 174, 180), width=3)
        gap = max(4, int(12 + 16 * np.sin(progress * np.pi) ** 2))
        mid = (x0 + x1) // 2
        draw.rectangle([x0, y0, mid - gap, y1], fill=(78, 87, 95), outline=(151, 160, 168), width=2)
        draw.rectangle([mid + gap, y0, x1, y1], fill=(74, 82, 91), outline=(151, 160, 168), width=2)
        draw.rectangle([mid - gap, y0, mid + gap, y1], fill=(226, 177, 86))
        draw.rectangle([x0 + 18, y0 - 34, x1 - 18, y0 - 12], fill=(32, 37, 43), outline=accent, width=2)
        draw.ellipse([x1 + 14, y0 + 84, x1 + 28, y0 + 98], fill=accent, outline=(230, 224, 202), width=1)

    def _draw_first_aid_kit_prop(self, draw: ImageDraw.ImageDraw, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.40)
        y = int(self.height * 0.66)
        w = int(self.width * 0.14)
        h = int(self.height * 0.10)
        draw.rectangle([x, y, x + w, y + h], fill=(226, 229, 222), outline=(72, 78, 84), width=3)
        draw.rectangle([x + w // 2 - 8, y + 14, x + w // 2 + 8, y + h - 14], fill=(184, 44, 48))
        draw.rectangle([x + 18, y + h // 2 - 8, x + w - 18, y + h // 2 + 8], fill=(184, 44, 48))
        draw.arc([x + w // 3, y - 20, x + 2 * w // 3, y + 20], 180, 360, fill=accent, width=4)

    def _draw_resignation_letter_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.16 + np.sin(progress * np.pi) * 18)
        y = int(self.height * 0.72)
        w = int(self.width * 0.18)
        h = int(self.height * 0.12)
        draw.polygon(
            [(x, y + 12), (x + w, y), (x + w + 12, y + h), (x - 10, y + h + 10)],
            fill=(223, 218, 199),
            outline=(90, 80, 62),
        )
        for i in range(4):
            yy = y + 20 + i * max(8, h // 5)
            draw.line([x + 20, yy, x + w - 18, yy - 4], fill=(112, 105, 89), width=2)
        draw.line([x + 22, y + h - 14, x + w - 22, y + h - 20], fill=accent, width=3)

    def _draw_knife_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        x = int(self.width * 0.77)
        y = int(self.height * (0.30 + 0.03 * np.sin(progress * np.pi * 2)))
        blade = [(x, y), (x + int(self.width * 0.12), y - int(self.height * 0.10)), (x + int(self.width * 0.05), y + 6)]
        draw.polygon(blade, fill=(214, 220, 218), outline=(83, 93, 98))
        draw.line([x + 4, y + 2, x + int(self.width * 0.11), y - int(self.height * 0.09)], fill=(246, 248, 238), width=2)
        draw.rectangle([x - 36, y + 2, x + 8, y + 18], fill=(49, 31, 26), outline=accent, width=2)

    def _draw_blood_trace_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        red = (142, 24, 32)
        base_x = int(self.width * 0.66)
        base_y = int(self.height * 0.70)
        for i in range(5):
            x = base_x + i * int(self.width * 0.025)
            y = base_y + int(np.sin(progress * np.pi * 2 + i) * 4)
            draw.ellipse([x - 7, y - 4, x + 8, y + 6], fill=red, outline=(83, 16, 22))
        draw.line([base_x - 12, base_y - 8, base_x + int(self.width * 0.16), base_y + 10], fill=red, width=3)

    def _draw_repaired_old_door(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        door_w = int(self.width * 0.34)
        door_h = int(self.height * 0.56)
        x0 = int(self.width * 0.47)
        y0 = int(self.height * 0.15)
        x1 = x0 + door_w
        y1 = y0 + door_h
        inner_x0 = x0 + int(door_w * 0.10)
        inner_x1 = x1 - int(door_w * 0.08)
        inner_y0 = y0 + int(door_h * 0.06)
        inner_y1 = y1
        glow = (236, 168, 75)

        draw.polygon([(0, int(self.height * 0.18)), (x0 - 18, y0 - 14), (x0 - 18, y1 + 18), (0, int(self.height * 0.82))], fill=(17, 21, 27), outline=(61, 68, 76))
        draw.polygon([(x1 + 18, y0 - 14), (self.width, int(self.height * 0.16)), (self.width, int(self.height * 0.86)), (x1 + 18, y1 + 18)], fill=(15, 19, 25), outline=(58, 65, 72))
        draw.polygon(
            [
                (x0 - int(door_w * 0.18), y1),
                (x1 + int(door_w * 0.08), y1),
                (int(self.width * 0.94), self.height),
                (int(self.width * 0.12), self.height),
            ],
            fill=(52, 58, 64),
            outline=(134, 141, 144),
        )
        for i in range(7):
            y = y1 + 4 + i * max(8, int(door_h * 0.075))
            draw.line([x0 - 46, y, x1 + 92, y + 10], fill=(112, 119, 124), width=2)
        for i in range(6):
            x = x0 - 42 + i * int(door_w * 0.22)
            draw.line([x, y1, x - 68, self.height], fill=(82, 90, 96), width=1)

        draw.rectangle([x0 - 16, y0 - 18, x1 + 16, y1 + 16], fill=(25, 20, 17), outline=(181, 119, 57), width=6)
        glow_x0 = inner_x0 + int(door_w * 0.34)
        glow_x1 = inner_x1 - 6
        glow_y0 = inner_y0 + int(door_h * 0.08)
        glow_y1 = inner_y1 - 4
        draw.rectangle([inner_x0, inner_y0, inner_x1, inner_y1], fill=(64, 35, 22), outline=(231, 161, 74), width=4)
        draw.rectangle([glow_x0, glow_y0, glow_x1, glow_y1], fill=(211, 125, 42), outline=(255, 190, 82), width=3)
        draw.rectangle([glow_x0 + 10, glow_y0 + 12, glow_x1 - 10, glow_y1 - 16], fill=(245, 159, 56), outline=(255, 210, 118), width=2)
        seam_x0 = inner_x0 + int(door_w * 0.22)
        seam_x1 = seam_x0 + max(18, int(door_w * 0.10))
        draw.rectangle([seam_x0, inner_y0 + 10, seam_x1, inner_y1 - 4], fill=(255, 196, 82), outline=(255, 226, 143), width=3)
        draw.rectangle([seam_x0 + 6, inner_y0 + 20, seam_x1 - 6, inner_y1 - 24], fill=(255, 225, 128))
        draw.polygon(
            [
                (seam_x0, inner_y1 - 12),
                (glow_x1, inner_y1 - 12),
                (x1 + int(door_w * 0.58), y1 + 66),
                (x0 - int(door_w * 0.46), y1 + 62),
            ],
            fill=(156, 105, 45),
        )
        draw.rectangle([inner_x0 + 6, inner_y0 + 7, glow_x0 - 4, inner_y0 + int(door_h * 0.36)], fill=(42, 27, 20), outline=(138, 86, 45), width=2)

        wall_lamp_x0 = glow_x0 + int((glow_x1 - glow_x0) * 0.24)
        wall_lamp_y0 = inner_y0 + int(door_h * 0.12)
        wall_lamp_w = max(22, int(door_w * 0.11))
        wall_lamp_h = max(34, int(door_h * 0.17))
        draw.rectangle(
            [wall_lamp_x0 - 12, wall_lamp_y0 - 12, wall_lamp_x0 + wall_lamp_w + 12, wall_lamp_y0 + wall_lamp_h + 12],
            fill=(146, 91, 36),
        )
        draw.rectangle(
            [wall_lamp_x0, wall_lamp_y0, wall_lamp_x0 + wall_lamp_w, wall_lamp_y0 + wall_lamp_h],
            fill=(255, 209, 92),
            outline=(255, 236, 156),
            width=3,
        )
        floor_top = inner_y0 + int(door_h * 0.58)
        draw.polygon(
            [(inner_x0 + 8, floor_top), (inner_x1 - 8, floor_top), (inner_x1 + 6, inner_y1), (inner_x0 - 8, inner_y1)],
            fill=(58, 61, 63),
            outline=(179, 130, 70),
        )
        for i in range(4):
            y = floor_top + i * max(10, int(door_h * 0.08))
            draw.line([inner_x0 + 2, y, inner_x1 + 4, y + 3], fill=(105, 107, 109), width=2)
        for i in range(3):
            x = inner_x0 + 12 + i * max(12, int((inner_x1 - inner_x0) / 3))
            draw.line([x, floor_top, x - 10, inner_y1], fill=(90, 93, 96), width=1)
        for i in range(3):
            ripple_y = floor_top + 12 + i * 18
            draw.ellipse([inner_x0 + 14, ripple_y - 4, inner_x1 - 14, ripple_y + 7], outline=(151, 137, 105), width=1)

        leaf_x0 = x0 - int(door_w * 0.26)
        leaf_x1 = x0 + int(door_w * 0.14)
        draw.rectangle([leaf_x0, y0 + 4, leaf_x1, y1 + 10], fill=(97, 58, 33), outline=(190, 121, 61), width=5)
        plank_count = 5
        plank_w = max(8, int((leaf_x1 - leaf_x0) / plank_count))
        for i in range(plank_count + 1):
            x = leaf_x0 + i * plank_w
            draw.line([x, y0 + 10, x, y1 + 6], fill=(42, 28, 21), width=3)
        for y in range(y0 + 32, y1 - 10, max(24, int(door_h * 0.16))):
            draw.line([leaf_x0 + 8, y, leaf_x1 - 8, y + int(np.sin(progress * np.pi + y) * 2)], fill=(151, 91, 48), width=3)
        for i in range(plank_count):
            grain_x = leaf_x0 + 8 + i * plank_w
            draw.arc([grain_x, y0 + 34, grain_x + plank_w, y0 + 118], 82, 260, fill=(128, 77, 43), width=2)
        handle_x = leaf_x0 + int((leaf_x1 - leaf_x0) * 0.68)
        handle_y = y0 + int(door_h * 0.54)
        draw.ellipse([handle_x - 10, handle_y - 10, handle_x + 10, handle_y + 10], fill=accent, outline=(28, 22, 18), width=3)

        draw.polygon(
            [
                (x1 - int(door_w * 0.14), y0),
                (x1 + int(door_w * 0.13), y0 + 12),
                (x1 + int(door_w * 0.10), y1 + 4),
                (x1 - int(door_w * 0.14), y1),
            ],
            fill=(72, 44, 31),
            outline=(143, 92, 58),
        )
        draw.line([x0, y0, x0, y1], fill=glow, width=4)
        draw.line([x1, y0, x1, y1], fill=glow, width=3)
        draw.line([x0, y0, x1, y0], fill=glow, width=3)
        draw.polygon(
            [
                (inner_x0, floor_top),
                (inner_x1, floor_top),
                (x1 + int(door_w * 0.85), y1 + 28),
                (x0 - int(door_w * 0.65), y1 + 28),
            ],
            fill=(74, 67, 56),
        )
        for i in range(4):
            y = floor_top + i * 18
            draw.line([x0 - 58, y, x1 + 92, y + 8], fill=(142, 124, 86), width=2)

    def _draw_single_shenli_door_stage(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        door_w = int(self.width * 0.36)
        door_h = int(self.height * 0.55)
        x0 = int(self.width * 0.50)
        y0 = int(self.height * 0.15)
        x1 = x0 + door_w
        y1 = y0 + door_h
        threshold = y1 + 8

        draw.rectangle([x0 - 18, y0 - 18, x1 + 18, y1 + 18], fill=(25, 20, 17), outline=(181, 119, 57), width=6)
        draw.rectangle([x0, y0, x1, y1], fill=(69, 40, 24), outline=(230, 158, 72), width=4)
        for i in range(5):
            px = x0 + 18 + i * max(20, int(door_w * 0.16))
            draw.line([px, y0 + 12, px, y1 - 12], fill=(43, 27, 19), width=3)
        for y in range(y0 + 34, y1 - 18, max(28, int(door_h * 0.16))):
            draw.line([x0 + 12, y, x1 - 12, y + int(np.sin(progress * np.pi + y) * 2)], fill=(142, 85, 45), width=3)

        glow_x0 = x0 + int(door_w * 0.48)
        glow_x1 = x1 - 18
        glow_y0 = y0 + int(door_h * 0.12)
        glow_y1 = y0 + int(door_h * 0.48)
        draw.rectangle([glow_x0, glow_y0, glow_x1, glow_y1], fill=(207, 126, 44), outline=(255, 197, 94), width=3)
        draw.rectangle([glow_x0 + 14, glow_y0 + 12, glow_x1 - 14, glow_y1 - 12], fill=(255, 206, 89), outline=(255, 235, 156), width=2)
        draw.polygon(
            [
                (glow_x0 - 6, y1 - int(door_h * 0.20)),
                (glow_x1 + 6, y1 - int(door_h * 0.20)),
                (x1 + int(door_w * 0.26), threshold + 72),
                (x0 - int(door_w * 0.44), threshold + 64),
            ],
            fill=(135, 92, 42),
        )

        leaf_x0 = x0 - int(door_w * 0.30)
        leaf_x1 = x0 + int(door_w * 0.02)
        draw.rectangle([leaf_x0, y0 + 8, leaf_x1, y1 + 10], fill=(95, 57, 33), outline=(190, 121, 61), width=5)
        for i in range(4):
            px = leaf_x0 + 10 + i * max(18, int((leaf_x1 - leaf_x0) * 0.22))
            draw.line([px, y0 + 16, px, y1 + 4], fill=(42, 28, 21), width=3)
        handle_x = leaf_x0 + int((leaf_x1 - leaf_x0) * 0.70)
        handle_y = y0 + int(door_h * 0.54)
        draw.ellipse([handle_x - 10, handle_y - 10, handle_x + 10, handle_y + 10], fill=accent, outline=(28, 22, 18), width=3)

        draw.polygon(
            [
                (x0 - int(door_w * 0.42), threshold),
                (x1 + int(door_w * 0.26), threshold),
                (int(self.width * 0.92), self.height),
                (int(self.width * 0.14), self.height),
            ],
            fill=(55, 60, 64),
        )
        for i in range(6):
            y = threshold + i * max(16, int(door_h * 0.08))
            draw.line([x0 - 72, y, x1 + 92, y + 8], fill=(119, 125, 126), width=2)

    def _draw_repaired_warm_lamp(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        lamp_x = int(self.width * 0.66)
        lamp_y = int(self.height * 0.25)
        spill_y0 = int(self.height * 0.55)
        draw.polygon(
            [
                (lamp_x - 48, lamp_y + 74),
                (lamp_x + 44, lamp_y + 74),
                (int(self.width * 0.72), spill_y0 + 92),
                (int(self.width * 0.34), spill_y0 + 92),
            ],
            fill=(126, 87, 43),
        )
        for i in range(4):
            y = spill_y0 + i * 22
            draw.ellipse([lamp_x - 96 - i * 18, y - 5, lamp_x + 98 + i * 20, y + 8], outline=(230, 164, 75), width=2)
        glow_w = int(self.width * 0.16)
        glow_h = int(self.height * 0.26)
        draw.rectangle(
            [lamp_x - glow_w // 2, lamp_y - glow_h // 2, lamp_x + glow_w // 2, lamp_y + glow_h // 2],
            fill=(180, 112, 39),
        )
        draw.rectangle(
            [lamp_x - glow_w // 3, lamp_y - glow_h // 3, lamp_x + glow_w // 3, lamp_y + glow_h // 3],
            fill=(255, 200, 78),
            outline=(255, 232, 146),
            width=4,
        )

    def _draw_repaired_pawnshop_symbol(self, draw: ImageDraw.ImageDraw, accent: tuple[int, int, int]) -> None:
        signs = [
            (int(self.width * 0.15), int(self.height * 0.16), int(self.width * 0.18), int(self.height * 0.12)),
            (int(self.width * 0.53), int(self.height * 0.08), int(self.width * 0.24), int(self.height * 0.12)),
        ]
        for x, y, w, h in signs:
            draw.rectangle([x, y, x + w, y + h], fill=(50, 34, 24), outline=(172, 119, 62), width=4)
            cx = x + w // 2
            cy = y + h // 2
            coin_r = max(9, min(w, h) // 4)
            for offset in [-coin_r, 0, coin_r]:
                draw.ellipse(
                    [cx + offset - coin_r, cy - coin_r, cx + offset + coin_r, cy + coin_r],
                    outline=(220, 166, 80),
                    width=3,
                )
            if w > 82:
                draw.text((x + max(8, w // 18), y + max(2, h // 8)), "当铺", fill=(236, 190, 97), font=self.title_font)
            draw.line([cx - coin_r * 2, cy + coin_r + 8, cx + coin_r * 2, cy + coin_r + 8], fill=accent, width=3)

    def _draw_repaired_rain_and_reflections(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        floor_y = int(self.height * 0.63)
        draw.polygon(
            [(int(self.width * 0.52), floor_y), (int(self.width * 0.76), floor_y), (int(self.width * 0.88), self.height), (int(self.width * 0.40), self.height)],
            fill=(48, 54, 62),
        )
        for i in range(125):
            x = (i * 31 + int(progress * 120)) % self.width
            y = (i * 17 + int(progress * 160)) % self.height
            draw.line([x, y, x - 19, y + 32], fill=(160, 184, 205), width=2)
        for i in range(10):
            cx = int(self.width * (0.12 + i * 0.09))
            cy = floor_y + 9 + i * 9
            draw.ellipse([cx - 48, cy - 7, cx + 48, cy + 8], outline=_lerp_color(accent, (102, 132, 152), 0.30), width=2)
            draw.line([cx - 32, cy + 1, cx + 32, cy + 1], fill=(148, 174, 190), width=1)

    def _draw_repaired_shadow_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        base_x = int(self.width * 0.48)
        base_y = int(self.height * 0.78)
        spread = 118 + int(24 * np.sin(progress * np.pi) ** 2)
        draw.ellipse([base_x - spread, base_y - 24, base_x + spread, base_y + 36], fill=(2, 4, 8), outline=(42, 47, 57), width=3)
        for i in range(5):
            ripple_w = spread - i * 18
            ripple_y = base_y - 16 + i * 10
            draw.ellipse(
                [base_x - ripple_w, ripple_y - 7, base_x + ripple_w, ripple_y + 8],
                outline=_lerp_color(accent, (28, 32, 42), 0.82),
                width=2,
            )
        for offset in [-80, -34, 18, 68]:
            y = base_y - 6 + int(np.sin(progress * np.pi + offset) * 5)
            draw.line([base_x + offset, y, base_x + offset + 52, y + 11], fill=(0, 0, 0), width=9)

    def _draw_shadow_attacker_prop(self, draw: ImageDraw.ImageDraw, progress: float, accent: tuple[int, int, int]) -> None:
        cx = int(self.width * 0.74)
        ground = int(self.height * 0.72)
        sway = int(np.sin(progress * np.pi * 2) * 6)
        shadow = (3, 5, 10)
        edge = _lerp_color(accent, (12, 14, 20), 0.68)
        draw.ellipse([cx - 28 + sway, ground - 178, cx + 28 + sway, ground - 124], fill=shadow, outline=edge, width=2)
        draw.polygon(
            [
                (cx - 46 + sway, ground - 122),
                (cx + 42 + sway, ground - 122),
                (cx + 66 + sway, ground),
                (cx - 72 + sway, ground),
            ],
            fill=shadow,
            outline=edge,
        )
        arm_start = (cx + 28 + sway, ground - 112)
        arm_mid = (cx + 72 + sway, ground - 160)
        hand = (cx + 96 + sway, ground - 192)
        draw.line([arm_start, arm_mid, hand], fill=shadow, width=14, joint="curve")
        draw.line([arm_start, arm_mid, hand], fill=edge, width=2)
        blade = [
            (hand[0] + 4, hand[1] + 2),
            (hand[0] + int(self.width * 0.12), hand[1] - int(self.height * 0.08)),
            (hand[0] + 24, hand[1] + 18),
        ]
        draw.polygon(blade, fill=(219, 225, 222), outline=(74, 84, 90))
        for i in range(4):
            draw.arc(
                [cx - 48 - i * 18 + sway, ground - 176 - i * 16, cx + 92 + i * 20 + sway, ground + 20 + i * 22],
                250,
                324,
                fill=_lerp_color(edge, (0, 0, 0), i * 0.18),
                width=2,
            )

    def _draw_characters(
        self,
        image: Image.Image,
        draw: ImageDraw.ImageDraw,
        characters: list[Character],
        shot: Shot,
        progress: float,
        show_labels: bool,
    ) -> None:
        if self._has_memory_sickbed(shot):
            self._draw_memory_sickbed_characters(draw, characters, show_labels=show_labels)
            return
        if self._has_shenli_door_reveal(shot):
            self._draw_shenli_door_reveal_characters(draw, characters, shot, progress, show_labels=show_labels)
            return

        count = max(1, len(characters))
        positions = _character_positions(count, self.width, self.height)
        door_interaction = self._has_door_interaction(shot)
        if count == 1 and door_interaction:
            positions = [(int(self.width * 0.32), int(self.height * 0.82))]
        for index, character in enumerate(characters):
            cx, ground = positions[index]
            portrait_manju_boost = 1.34 if self.mode == "manju" and self.height > self.width else 1.0
            if "close-up" in shot.camera or "特写" in shot.camera or "reaction" in shot.camera:
                scale = 1.72 if index == 0 else 1.22
            else:
                scale = 1.16
            scale *= portrait_manju_boost
            if "final" in shot.camera or "wide" in shot.camera:
                scale *= 0.86
            if count >= 3:
                scale *= 0.88
            if any(key in shot.location for key in ["病床", "回忆", "门外"]):
                scale *= 0.78
            if door_interaction:
                scale *= 0.82
            bob = int(np.sin(progress * np.pi * 2 + index) * 3)
            reference_path = self.character_reference_images.get(character.name)
            if self.reference_profile == "i2v-control" and count == 1:
                _draw_single_visible_actor_card(draw, character, cx, ground + bob, scale, self.mode, show_label=show_labels)
            elif reference_path is not None and reference_path.exists():
                _draw_external_character_card(
                    image,
                    draw,
                    reference_path,
                    cx,
                    ground + bob,
                    scale,
                    self.mode,
                    show_label=show_labels,
                    label=character.name,
                )
            else:
                _draw_character_card(draw, character, cx, ground + bob, scale, self.mode, show_label=show_labels)
            if index == 0 and door_interaction:
                self._draw_door_interaction_gesture(draw, character, cx, ground + bob, scale)

    def _has_memory_sickbed(self, shot: Shot) -> bool:
        text = " ".join([shot.action, shot.location, shot.prompt, shot.continuity, getattr(shot, "time_of_day", "")]).lower()
        return self._has_sickbed_patient_shot(shot) or (
            "memory" in text and any(key in text for key in ["沈梨", "妹妹", "sister"])
        )

    def _has_sickbed_patient_shot(self, shot: Shot) -> bool:
        text = " ".join([shot.action, shot.dialogue, shot.prompt, shot.continuity]).lower()
        return any(key in text for key in ["病床上的", "床上的", "躺在病床", "躺在床", "sickbed", "hospital bed", "patient bed"])

    def _has_hospital_space(self, shot: Shot) -> bool:
        text = " ".join([shot.location, shot.action, shot.prompt]).lower()
        return any(key in text for key in ["医院", "病房", "病床", "急诊", "手术室", "监护仪", "hospital", "clinic", "emergency", "ward"])

    def _has_courtroom_space(self, shot: Shot) -> bool:
        text = " ".join([shot.location, shot.action, shot.prompt]).lower()
        return any(key in text for key in ["法院", "审判庭", "法庭", "法槌", "旁听席", "证人席", "被告席", "原告席", "法官", "书记员", "法警", "courtroom", "court"])

    def _has_livestream_space(self, shot: Shot) -> bool:
        text = " ".join([shot.location, shot.action, shot.prompt]).lower()
        return any(
            key in text
            for key in [
                "直播间", "公开视频", "直播桌", "补光灯", "手机支架", "主播", "网红", "弹幕",
                "评论区", "热搜", "录屏", "后台数据", "麦克风", "摄像头", "营销号",
                "livestream", "live stream", "streaming studio", "ring light", "comment feed",
            ]
        )

    def _has_police_interrogation_space(self, shot: Shot) -> bool:
        text = " ".join([shot.location, shot.action, shot.prompt]).lower()
        return any(key in text for key in ["审讯室", "讯问室", "派出所", "警局", "公安局", "刑警队", "证物", "嫌疑人", "interrogation", "police station", "evidence"])

    def _has_school_space(self, shot: Shot) -> bool:
        location_action = " ".join([shot.location, shot.action, shot.dialogue]).lower()
        if any(key in location_action for key in ["客厅", "卧室", "厨房", "餐厅", "家中", "旧屋", "灶台", "冰箱", "餐桌", "sofa", "bedroom", "kitchen", "home"]):
            return False
        text = location_action
        return any(key in text for key in ["学校空间", "高中", "教室", "操场", "课桌", "黑板", "自习", "classroom", "school", "campus"])

    def _has_bus_space(self, shot: Shot) -> bool:
        text = " ".join([shot.location, shot.action, shot.prompt]).lower()
        return any(key in text for key in ["公交", "公交站", "bus"])

    def _has_mall_shop_space(self, shot: Shot) -> bool:
        text = " ".join([shot.location, shot.action, shot.prompt]).lower()
        return any(key in text for key in ["商城", "杂货店", "奶茶", "甜品", "小店", "冰柜", "货架", "扫码", "mall", "shop", "milk tea", "freezer"])

    def _has_internet_cafe_space(self, shot: Shot) -> bool:
        text = " ".join([shot.location, shot.action, shot.prompt]).lower()
        return any(key in text for key in ["网吧", "耳机", "steam", "电脑区", "internet cafe", "headphones"])

    def _has_rain_alley_space(self, shot: Shot) -> bool:
        text = " ".join([shot.location, shot.action, shot.prompt]).lower()
        return any(key in text for key in ["弯绕小巷", "巷子", "小巷", "迷路", "近路", "alley"])

    def _has_rooftop_space(self, shot: Shot) -> bool:
        text = " ".join([shot.location, shot.action, shot.prompt]).lower()
        return any(key in text for key in ["天台", "楼顶", "屋顶", "露台", "rooftop", "roof edge"])

    def _has_traffic_accident_space(self, shot: Shot) -> bool:
        text = " ".join([shot.location, shot.action, shot.prompt]).lower()
        return any(key in text for key in ["事故路口", "十字路口", "路中央", "出租车", "车祸", "刹车声", "救护车", "traffic accident", "crash", "taxi"])

    def _has_wedding_banquet_space(self, shot: Shot) -> bool:
        text = " ".join([shot.location, shot.action, shot.prompt]).lower()
        return any(key in text for key in ["婚宴", "订婚宴", "宴会厅", "酒店", "红毯", "新娘", "新郎", "伴娘", "香槟塔", "花墙", "wedding", "banquet"])

    def _has_office_space(self, shot: Shot) -> bool:
        text = " ".join([shot.location, shot.action, shot.prompt]).lower()
        return any(key in text for key in ["办公室", "会议室", "公司", "工位", "电脑", "office", "conference"])

    def _has_home_space(self, shot: Shot) -> bool:
        text = " ".join([shot.location, shot.action, shot.dialogue]).lower()
        return any(key in text for key in ["客厅", "卧室", "厨房", "餐厅", "家中", "房间", "旧屋", "灶台", "冰箱", "餐桌", "sofa", "bedroom", "kitchen", "home"])

    def _has_palace_space(self, shot: Shot) -> bool:
        text = " ".join([shot.location, shot.action, shot.prompt]).lower()
        return any(key in text for key in ["宫", "王府", "大殿", "御书房", "太子", "皇帝", "palace", "throne"])

    def _has_nature_space(self, shot: Shot) -> bool:
        text = " ".join([shot.location, shot.action, shot.prompt]).lower()
        return any(key in text for key in ["山", "林", "河边", "湖边", "海边", "田埂", "村", "森林", "mountain", "forest", "river", "village"])

    def _has_shenli_door_reveal(self, shot: Shot) -> bool:
        text = " ".join([shot.action, shot.dialogue, shot.prompt, shot.location, shot.continuity]).lower()
        has_shenli = "沈梨" in text or "妹妹" in text or "sister" in text
        has_reveal = any(key in text for key in ["推门", "门外", "哥？", "哥?", "push", "enter", "door"])
        return has_shenli and has_reveal and not self._has_memory_sickbed(shot)

    def _draw_memory_sickbed_characters(
        self,
        draw: ImageDraw.ImageDraw,
        characters: list[Character],
        *,
        show_labels: bool,
    ) -> None:
        shenli = _find_character(characters, "沈梨") or (characters[-1] if characters else None)
        visitors = [character for character in characters if character is not shenli]
        if shenli is not None:
            self._draw_sickbed_patient(draw, shenli, show_label=show_labels)
        for index, character in enumerate(visitors[:1]):
            cx = int(self.width * 0.74)
            ground = int(self.height * 0.78)
            scale = 0.72
            _draw_single_visible_actor_card(draw, character, cx, ground, scale, self.mode, show_label=show_labels)

    def _draw_sickbed_patient(self, draw: ImageDraw.ImageDraw, character: Character, *, show_label: bool) -> None:
        coat, skin, hair, line = _character_palette(character, self.mode)
        bed_x0 = int(self.width * 0.10)
        bed_y0 = int(self.height * 0.50)
        bed_x1 = int(self.width * 0.68)
        bed_y1 = int(self.height * 0.73)
        draw.rectangle([bed_x0, bed_y0, bed_x1, bed_y1], fill=(62, 66, 76), outline=(224, 211, 184), width=4)
        for leg_x in [bed_x0 + 22, bed_x1 - 22]:
            draw.line([leg_x, bed_y1, leg_x, bed_y1 + 18], fill=(210, 214, 210), width=3)
            draw.ellipse([leg_x - 6, bed_y1 + 15, leg_x + 6, bed_y1 + 27], fill=(42, 45, 48), outline=(210, 214, 210))
        draw.line([bed_x0 + 6, bed_y1 + 8, bed_x1 - 6, bed_y1 + 8], fill=(160, 166, 168), width=2)
        draw.rectangle([bed_x0 - 8, bed_y0 - 8, bed_x0 + 12, bed_y1 + 4], fill=(210, 214, 210), outline=(96, 104, 108), width=2)
        draw.rectangle([bed_x1 - 12, bed_y0 - 4, bed_x1 + 10, bed_y1 + 4], fill=(210, 214, 210), outline=(96, 104, 108), width=2)
        draw.rectangle([bed_x0 + 12, bed_y0 + 10, bed_x0 + 92, bed_y0 + 54], fill=(230, 221, 202), outline=(140, 128, 112), width=2)
        head_cx = bed_x0 + 72
        head_cy = bed_y0 + 34
        head_r = max(14, int(self.height * 0.065))
        draw.ellipse([head_cx - head_r, head_cy - head_r, head_cx + head_r, head_cy + head_r], fill=skin, outline=line, width=2)
        draw.pieslice([head_cx - head_r - 4, head_cy - head_r - 5, head_cx + head_r + 4, head_cy + head_r], 180, 360, fill=hair)
        draw.line([head_cx - 10, head_cy, head_cx - 3, head_cy + 1], fill=line, width=2)
        draw.line([head_cx + 3, head_cy + 1, head_cx + 10, head_cy], fill=line, width=2)
        blanket = _lerp_color(coat, (218, 224, 225), 0.42)
        draw.polygon(
            [
                (bed_x0 + 88, bed_y0 + 44),
                (bed_x1 - 12, bed_y0 + 28),
                (bed_x1 + 6, bed_y1),
                (bed_x0 + 54, bed_y1),
            ],
            fill=blanket,
            outline=(84, 92, 104),
        )
        hand_x = bed_x0 + int((bed_x1 - bed_x0) * 0.56)
        hand_y = bed_y0 + int((bed_y1 - bed_y0) * 0.60)
        pale_hand = _lerp_color(skin, (242, 238, 226), 0.55)
        draw.ellipse([hand_x - 18, hand_y - 6, hand_x + 26, hand_y + 8], fill=pale_hand, outline=line, width=2)
        draw.line([hand_x - 44, hand_y + 2, hand_x - 10, hand_y + 2], fill=pale_hand, width=6)

    def _draw_shenli_door_reveal_characters(
        self,
        draw: ImageDraw.ImageDraw,
        characters: list[Character],
        shot: Shot,
        progress: float,
        *,
        show_labels: bool,
    ) -> None:
        shenli = _find_character(characters, "沈梨") or (characters[-1] if characters else None)
        others = [character for character in characters if character is not shenli]
        for index, character in enumerate(others[:2]):
            cx = int(self.width * (0.58 + index * 0.09))
            ground = int(self.height * 0.84)
            scale = 0.92 if index == 0 else 0.84
            _draw_character_card(draw, character, cx, ground + int(np.sin(progress * np.pi * 2 + index) * 2), scale, self.mode, show_label=show_labels)
        if shenli is not None:
            single_control = self._is_single_visible_shenli_door_reveal(shot)
            cx = int(self.width * (0.30 if single_control else 0.47))
            ground = int(self.height * 0.84)
            scale = 0.98 if single_control else 0.92
            if single_control:
                _draw_single_visible_actor_card(draw, shenli, cx, ground, scale, self.mode, show_label=show_labels)
            else:
                _draw_character_card(draw, shenli, cx, ground, scale, self.mode, show_label=show_labels)
            if not single_control:
                self._draw_door_interaction_gesture(draw, shenli, cx, ground, scale)

    def _has_door_interaction(self, shot: Shot) -> bool:
        text = " ".join([shot.action, shot.dialogue, shot.location]).lower()
        has_door = any(key in text for key in ["门", "door", "entrance"])
        has_opening_action = any(key in text for key in ["推开", "开门", "打开", "push open", "open the door", "opens the door"])
        return has_door and has_opening_action

    def _draw_door_interaction_gesture(
        self,
        draw: ImageDraw.ImageDraw,
        character: Character,
        cx: int,
        ground: int,
        scale: float,
    ) -> None:
        _coat, skin, _hair, line = _character_palette(character, self.mode)
        shoulder = (cx + int(38 * scale), ground - int(104 * scale))
        elbow = (cx + int(66 * scale), ground - int(108 * scale))
        hand = (int(self.width * 0.51), int(self.height * 0.45))
        width = max(3, int(8 * scale))
        draw.line([shoulder, elbow, hand], fill=line, width=width + 2, joint="curve")
        draw.line([shoulder, elbow, hand], fill=skin, width=width, joint="curve")
        hand_r = max(4, int(7 * scale))
        draw.rectangle([hand[0] - hand_r, hand[1] - hand_r // 2, hand[0] + hand_r, hand[1] + hand_r // 2], fill=skin, outline=line, width=2)

    def _draw_manju_frame(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float) -> None:
        margin = 18
        draw.rectangle([margin, margin, self.width - margin, self.height - margin], outline=(240, 232, 215), width=4)
        draw.rectangle([margin + 8, margin + 8, self.width - margin - 8, self.height - margin - 8], outline=(44, 47, 54), width=2)
        if "暴亮" in shot.action or "finally" in shot.mood:
            for r in range(80, 420, 45):
                draw.arc([self.width // 2 - r, self.height // 2 - r, self.width // 2 + r, self.height // 2 + r], 0, 360, fill=(208, 155, 79), width=2)

    def _draw_tv_frame(self, draw: ImageDraw.ImageDraw, shot: Shot, progress: float) -> None:
        bar = max(14, min(34, int(self.height * 0.07)))
        draw.rectangle([0, 0, self.width, bar], fill=(5, 7, 10))
        draw.rectangle([0, self.height - bar, self.width, self.height], fill=(5, 7, 10))
        margin = max(16, int(self.width * 0.04))
        corner_y = bar + max(10, int(self.height * 0.05))
        corner_w = max(45, int(self.width * 0.11))
        corner_h = max(34, int(self.height * 0.13))
        line_w = max(1, int(self.height * 0.004))
        draw.line([margin, corner_y, margin + corner_w, corner_y], fill=(222, 214, 196), width=line_w)
        draw.line([margin, corner_y, margin, corner_y + corner_h], fill=(222, 214, 196), width=line_w)
        draw.line([self.width - margin, self.height - corner_y, self.width - margin - corner_w, self.height - corner_y], fill=(222, 214, 196), width=line_w)
        draw.line([self.width - margin, self.height - corner_y, self.width - margin, self.height - corner_y - corner_h], fill=(222, 214, 196), width=line_w)

    def _draw_text_layers(self, draw: ImageDraw.ImageDraw, plan: StoryPlan, shot: Shot) -> None:
        if self.mode == "manju":
            self._draw_speech_bubble(draw, shot)
            return

        title = f"{plan.title}  {shot.title}"
        title_h = max(24, min(54, int(self.height * 0.11)))
        pad_x = max(10, int(self.width * 0.025))
        draw.rectangle([0, 0, self.width, title_h], fill=(8, 10, 14))
        for i, line in enumerate(_wrap_text(title, self.title_font, self.width - pad_x * 2)[:1]):
            draw.text((pad_x, max(4, int(title_h * 0.22)) + i * max(16, int(title_h * 0.58))), line, fill=(238, 231, 215), font=self.title_font)

        lower_h = max(48, min(120, int(self.height * 0.24)))
        lower_top = self.height - lower_h
        draw.rectangle([0, lower_top, self.width, self.height], fill=(7, 9, 12))
        line_step = max(15, int(lower_h * 0.30))
        text_y = lower_top + max(5, int(lower_h * 0.10))
        lines = _wrap_text(_display_dialogue(shot), self.caption_font, self.width - pad_x * 2)
        max_dialogue_lines = 1 if lower_h < 56 else 2
        for i, line in enumerate(lines[:max_dialogue_lines]):
            draw.text((pad_x, text_y + i * line_step), line, fill=(240, 235, 222), font=self.caption_font)
        meta = f"{shot.location} | {shot.mood}"
        meta_lines = _wrap_text(meta, self.small_font, self.width - pad_x * 2)
        draw.text((pad_x, self.height - max(16, int(lower_h * 0.28))), meta_lines[0], fill=(154, 177, 185), font=self.small_font)

    def _draw_speech_bubble(self, draw: ImageDraw.ImageDraw, shot: Shot) -> None:
        bubble_w = int(self.width * 0.76)
        bubble_h = 94
        x0 = int((self.width - bubble_w) / 2)
        y0 = self.height - bubble_h - 24
        draw.rounded_rectangle([x0, y0, x0 + bubble_w, y0 + bubble_h], radius=18, fill=(246, 242, 230), outline=(26, 28, 34), width=3)
        draw.polygon([(x0 + 78, y0 + bubble_h - 2), (x0 + 108, y0 + bubble_h + 22), (x0 + 126, y0 + bubble_h - 2)], fill=(246, 242, 230), outline=(26, 28, 34))
        lines = _wrap_text(_display_dialogue(shot), self.caption_font, bubble_w - 36)
        for i, line in enumerate(lines[:2]):
            draw.text((x0 + 20, y0 + 18 + i * 30), line, fill=(20, 22, 27), font=self.caption_font)


class HunyuanVideoI2VBackend(VideoBackend):
    name = "hunyuan-i2v"

    def __init__(
        self,
        model_id: str,
        fps: int = 24,
        num_frames: int = 49,
        num_inference_steps: int = 8,
        seed: int = 42,
        device: str = "cuda:0",
        attention_backend: str | None = None,
        sequential_cpu_offload: bool = False,
        reference_mode: str = "tv-animatic",
        reference_width: int = 848,
        reference_height: int = 480,
        concept_dir: Path | None = None,
        reference_style: str = "auto",
    ) -> None:
        self.model_id = model_id
        self.fps = fps
        self.num_frames = num_frames
        self.num_inference_steps = num_inference_steps
        self.seed = seed
        self.device = device
        self.attention_backend = attention_backend
        self.sequential_cpu_offload = sequential_cpu_offload
        self.reference_mode = reference_mode
        self.reference_width = reference_width
        self.reference_height = reference_height
        self.concept_dir = concept_dir
        if reference_style not in I2V_REFERENCE_STYLES:
            raise ValueError(f"Unsupported I2V reference style: {reference_style}")
        self.reference_style = _resolve_i2v_reference_style(reference_style, reference_mode)
        self.reference_dir: Path | None = None
        self._pipe = None

    def prepare_run(self, plan: StoryPlan, output_dir: Path) -> None:
        renderer = NovelAnimaticVideoBackend(
            mode=self.reference_mode,
            width=self.reference_width,
            height=self.reference_height,
            fps=self.fps,
            concept_dir=self.concept_dir,
            reference_profile=f"i2v-{self.reference_style}",
        )
        self.reference_dir = _write_visual_reference_assets(plan, output_dir, renderer, concept_dir=self.concept_dir)

    def generate(self, plan: StoryPlan, shot: Shot, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pipe = self._load_pipe()

        import torch
        from diffusers.utils import export_to_video, load_image

        reference_path = self._reference_path(shot)
        if not reference_path.exists():
            raise FileNotFoundError(f"Missing I2V reference image for {shot.id}: {reference_path}")
        prompt = _compose_hunyuan_prompt(plan, shot, reference_style=self.reference_style)
        reference_image = load_image(str(reference_path))
        generator = torch.Generator(device=self.device).manual_seed(self.seed + _stable_int(shot.id))
        kwargs = {
            "image": reference_image,
            "prompt": prompt,
            "negative_prompt": _compose_hunyuan_negative_prompt(shot),
            "generator": generator,
            "num_frames": self.num_frames,
            "num_inference_steps": self.num_inference_steps,
        }

        print(
            f"[storycell:hunyuan-i2v] inference {shot.id}: reference={reference_path}, frames={self.num_frames}, steps={self.num_inference_steps}",
            flush=True,
        )
        if self.attention_backend:
            from diffusers import attention_backend

            with attention_backend(self.attention_backend):
                result = pipe(**kwargs)
        else:
            result = pipe(**kwargs)
        export_to_video(result.frames[0], str(output_path), fps=self.fps)
        return output_path

    def _load_pipe(self):
        if self._pipe is not None:
            return self._pipe
        import torch
        from diffusers import HunyuanVideo15ImageToVideoPipeline

        print(f"[storycell:hunyuan-i2v] loading model: {self.model_id}", flush=True)
        pipe = HunyuanVideo15ImageToVideoPipeline.from_pretrained(self.model_id, torch_dtype=torch.bfloat16)
        pipe.vae.enable_tiling()
        if self.sequential_cpu_offload:
            pipe.enable_sequential_cpu_offload()
            offload = "sequential CPU offload"
        else:
            pipe.enable_model_cpu_offload()
            offload = "model CPU offload"
        print(f"[storycell:hunyuan-i2v] model loaded with {offload} and VAE tiling", flush=True)
        self._pipe = pipe
        return pipe

    def release_resources(self) -> None:
        if self._pipe is None:
            return
        self._pipe = None
        _release_torch_cuda_cache()

    def _reference_path(self, shot: Shot) -> Path:
        if self.reference_dir is None:
            raise RuntimeError("I2V backend was not prepared; call prepare_run first")
        return self.reference_dir / f"{shot.id}.png"


class HunyuanVideoBackend(VideoBackend):
    name = "hunyuan"

    def __init__(
        self,
        model_id: str,
        fps: int = 24,
        num_frames: int = 49,
        num_inference_steps: int = 8,
        seed: int = 42,
        width: int = 848,
        height: int = 480,
        device: str = "cuda:0",
        attention_backend: str | None = None,
        sequential_cpu_offload: bool = False,
    ) -> None:
        self.model_id = model_id
        self.fps = fps
        self.num_frames = num_frames
        self.num_inference_steps = num_inference_steps
        self.seed = seed
        self.width = width
        self.height = height
        self.device = device
        self.attention_backend = attention_backend
        self.sequential_cpu_offload = sequential_cpu_offload
        self._pipe = None

    def generate(self, plan: StoryPlan, shot: Shot, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pipe = self._load_pipe()

        import torch
        from diffusers.utils import export_to_video

        prompt = _compose_hunyuan_prompt(plan, shot, reference_style="cinematic", use_reference=False)
        generator = torch.Generator(device=self.device).manual_seed(self.seed + _stable_int(shot.id))
        kwargs = {
            "prompt": prompt,
            "negative_prompt": _compose_hunyuan_negative_prompt(shot),
            "generator": generator,
            "height": self.height,
            "width": self.width,
            "num_frames": self.num_frames,
            "num_inference_steps": self.num_inference_steps,
        }

        print(
            f"[storycell:hunyuan] inference {shot.id}: frames={self.num_frames}, steps={self.num_inference_steps}",
            flush=True,
        )
        if self.attention_backend:
            from diffusers import attention_backend

            with attention_backend(self.attention_backend):
                result = pipe(**kwargs)
        else:
            result = pipe(**kwargs)
        export_to_video(result.frames[0], str(output_path), fps=self.fps)
        return output_path

    def _load_pipe(self):
        if self._pipe is not None:
            return self._pipe
        import torch
        from diffusers import HunyuanVideo15Pipeline

        print(f"[storycell:hunyuan] loading model: {self.model_id}", flush=True)
        pipe = HunyuanVideo15Pipeline.from_pretrained(self.model_id, torch_dtype=torch.bfloat16)
        pipe.vae.enable_tiling()
        if self.sequential_cpu_offload:
            pipe.enable_sequential_cpu_offload()
            offload = "sequential CPU offload"
        else:
            pipe.enable_model_cpu_offload()
            offload = "model CPU offload"
        print(f"[storycell:hunyuan] model loaded with {offload} and VAE tiling", flush=True)
        self._pipe = pipe
        return pipe

    def release_resources(self) -> None:
        if self._pipe is None:
            return
        self._pipe = None
        _release_torch_cuda_cache()


def make_video_backend(
    name: str,
    *,
    model_id: str,
    fps: int,
    num_frames: int,
    num_inference_steps: int,
    seed: int,
    width: int,
    height: int,
    device: str,
    attention_backend: str | None,
    sequential_cpu_offload: bool = False,
    concept_dir: Path | None = None,
    i2v_reference_style: str = "auto",
) -> VideoBackend:
    if name == "storyboard":
        return StoryboardVideoBackend(width=width, height=height, fps=fps)
    if name in {"manju", "tv-animatic"}:
        return NovelAnimaticVideoBackend(mode=name, width=width, height=height, fps=fps, concept_dir=concept_dir)
    if name == "hunyuan-i2v":
        reference_mode = "manju" if height > width else "tv-animatic"
        return HunyuanVideoI2VBackend(
            model_id=model_id,
            fps=fps,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            seed=seed,
            device=device,
            attention_backend=attention_backend,
            sequential_cpu_offload=sequential_cpu_offload,
            reference_mode=reference_mode,
            reference_width=width,
            reference_height=height,
            concept_dir=concept_dir,
            reference_style=i2v_reference_style,
        )
    if name == "hunyuan":
        return HunyuanVideoBackend(
            model_id=model_id,
            fps=fps,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            seed=seed,
            width=width,
            height=height,
            device=device,
            attention_backend=attention_backend,
            sequential_cpu_offload=sequential_cpu_offload,
        )
    raise ValueError(f"Unknown video backend: {name}")


def _compose_hunyuan_prompt(
    plan: StoryPlan,
    shot: Shot,
    *,
    reference_style: str = "layout",
    use_reference: bool = True,
) -> str:
    shot_characters = _characters_for_shot(plan.characters, shot)
    rules = _hunyuan_cast_filtered_text(" ".join(plan.style_bible.consistency_rules), plan.characters, shot_characters)
    shot_prompt = _hunyuan_visual_only_text(_hunyuan_cast_filtered_text(shot.prompt, plan.characters, shot_characters))
    shot_continuity = _hunyuan_visual_only_text(_hunyuan_cast_filtered_text(shot.continuity, plan.characters, shot_characters))
    sequence_prompt = _hunyuan_visual_only_text(_hunyuan_cast_filtered_text(shot_sequence_prompt(plan, shot), plan.characters, shot_characters))
    character_sheet_rules = " ".join(
        f"{character.name} must match the prepared character reference sheet: {character.appearance}, wardrobe {character.wardrobe}."
        for character in shot_characters
    )
    cast_lock = _hunyuan_cast_lock(shot_characters)
    visual_requirements = _hunyuan_visual_requirements(shot)
    key_prop_layout = _hunyuan_key_prop_layout_lock(shot)
    reference_style_lock = _hunyuan_reference_style_lock(reference_style)
    reference_guidance = (
        "Use the generated shot reference image as the primary visual guide. "
        "The reference image is a layout control image: preserve its cast count, main prop positions, entrance/door geometry, light source placement, ground texture, and screen direction. "
        "If the reference image contains simplified cartoon people, they are actor placeholders for the listed cast; transform those placeholders into the listed actors and do not keep them plus add new actors. "
        if use_reference
        else "No reference image is provided; generate the shot as original live-action drama footage from the shot plan, cast lock, location, props, and continuity notes. "
    )
    return (
        f"{cast_lock} "
        f"{reference_style_lock} "
        f"{visual_requirements} "
        f"{key_prop_layout} "
        f"{shot_prompt} "
        "Dialogue is audio-only and subtitle-only; never draw spoken words, speech bubbles, captions, title cards, manga lettering, or Chinese characters inside the generated image. "
        f"{reference_style_lock} "
        f"{reference_guidance}"
        "Every visible human figure must correspond one-to-one with the listed cast, including figures at frame edges, reflections, shadows, signs, and foreground shapes. "
        "Preserve the prepared character reference sheets and scene geography sheets exactly; do not redesign faces, wardrobe, props, or set layout. "
        f"Character reference discipline: {character_sheet_rules} "
        f"Scene reference discipline: match the prepared scene sheet for location '{shot.location}'. "
        f"Global visual style: {plan.style_bible.visual_style}. "
        f"Palette: {plan.style_bible.color_palette}. "
        f"Lighting: {plan.style_bible.lighting}. "
        f"Camera rule: {plan.style_bible.camera}. "
        f"Continuity rules: {rules}. "
        f"Shot continuity: {shot_continuity}. "
        f"{sequence_prompt} "
        "Maintain exact character identity, wardrobe, prop positions, screen direction, and location geometry across adjacent shots."
    )


def _hunyuan_visual_only_text(text: str) -> str:
    if not text:
        return ""
    sanitized = text
    sanitized = re.sub(
        r"Source excerpt authority:\s*.*?(?=\s*Style:|\s*Character continuity:|\s*No unrelated characters|$)",
        "Source excerpt authority: use the source only for physical action and mood; spoken lines stay out of the image.",
        sanitized,
        flags=re.DOTALL,
    )
    sanitized = re.sub(
        r"source beat:\s*.*?(?=;\s*keep|;\s*source|$)",
        "source beat: physical action and mood only",
        sanitized,
        flags=re.IGNORECASE | re.DOTALL,
    )
    sanitized = re.sub(r"“[^”]{1,160}”", "", sanitized)
    sanitized = re.sub(r"\"[^\"]{1,160}\"", "", sanitized)
    sanitized = re.sub(r"Dialogue\s*[:：]\s*[^.。]*(?:[.。]|$)", "", sanitized, flags=re.IGNORECASE)
    sanitized = re.sub(r"台词/旁白\s*[:：]\s*[^.。]*(?:[.。]|$)", "", sanitized)
    sanitized = re.sub(r"\s+", " ", sanitized).strip()
    return sanitized


def _hunyuan_cast_filtered_text(text: str, all_characters: list[Character], visible_characters: list[Character]) -> str:
    if not text:
        return ""
    visible_names = {character.name for character in visible_characters}
    hidden_names = [character.name for character in all_characters if character.name and character.name not in visible_names]
    if not hidden_names:
        return text
    all_names_pattern = "|".join(re.escape(character.name) for character in all_characters if character.name)
    sanitized = text
    for name in hidden_names:
        if all_names_pattern:
            card_pattern = rf"\s*{re.escape(name)}:\s.*?(?=\s*(?:{all_names_pattern}):|\s*No unrelated characters|\s*Semantic repair note|$)"
            sanitized = re.sub(card_pattern, " ", sanitized, flags=re.DOTALL)
        sanitized = sanitized.replace(name, "empty offscreen space")
    sanitized = sanitized.replace("unseen offscreen character", "empty offscreen space")
    sanitized = sanitized.replace("dialogue partner", "empty offscreen space")
    sanitized = sanitized.replace("visitor", "empty offscreen space")
    sanitized = sanitized.replace("来人", "画外空处")
    sanitized = sanitized.replace("final reveal shot with a short push-in", "static medium shot")
    sanitized = sanitized.replace("short push-in", "static medium shot")
    sanitized = sanitized.replace("push-in", "static shot")
    sanitized = sanitized.replace("all other named characters are offscreen eyeline targets, not visible bodies", "all eyeline targets remain outside the frame; no visible bodies")
    sanitized = sanitized.replace("offscreen character(s): empty offscreen space", "the offscreen eyeline target is empty space")
    sanitized = re.sub(r"Character continuity:\s*(?=No unrelated characters)", "", sanitized)
    return re.sub(r"\s+", " ", sanitized).strip()


def _resolve_i2v_reference_style(reference_style: str, reference_mode: str) -> str:
    if reference_style != "auto":
        return reference_style
    return "anime" if reference_mode == "manju" else "cinematic"


def _hunyuan_reference_style_lock(reference_style: str) -> str:
    if reference_style == "anime":
        return (
            "I2V art direction: transform the layout reference into premium Japanese anime / high-end manju footage, "
            "clean expressive character animation, polished linework, rich color grading, detailed backgrounds, "
            "cinematic anime lighting, no crude storyboard look. "
        )
    if reference_style == "cinematic":
        return (
            "Premium Chinese episodic TV drama art direction: realistic live-action footage, believable young Chinese actors, "
            "natural skin texture, real camera optics, shallow but controlled depth of field, practical rain and shop lighting, "
            "production-designed modern school and street-shop environments, emotionally restrained performance, "
            "no cartoon storyboard look, no manga look, no flat vector shapes, no plastic CG render. "
        )
    return (
        "I2V layout lock: preserve the reference image as a composition and cast-count control sheet. "
        "Use it for positions, props, screen direction, and set geography; improve visual fidelity without adding unrelated elements. "
    )


def _compose_hunyuan_negative_prompt(shot: Shot) -> str:
    negatives = [
        shot.negative_prompt,
        "extra people",
        "additional person",
        "second person",
        "third person",
        "second man",
        "second male",
        "two men",
        "extra man",
        "child",
        "kid",
        "small child",
        "small extra person",
        "duplicate actor",
        "duplicate person",
        "extra cartoon figure",
        "cartoon placeholder left in scene",
        "anime",
        "manga",
        "comic",
        "illustration",
        "flat vector",
        "cartoon",
        "3d render",
        "plastic skin",
        "crowd",
        "bystander",
        "doctor",
        "nurse",
        "medical staff",
        "extra patient",
        "extra hospital visitor",
        "masked person",
        "person wearing a mask",
        "person wearing glasses",
        "unrelated character",
        "partial person",
        "cropped person",
        "partial face",
        "edge face",
        "face at frame edge",
        "background face",
        "background person",
        "person in background doorway",
        "unlisted person in doorway",
        "person behind door",
        "face behind door",
        "head behind door",
        "peeking face",
        "peeking person",
        "face in door gap",
        "person inside doorway",
        "hidden face in doorway",
        "person at left edge",
        "person at right edge",
        "realistic extra actor",
        "foreground person",
        "human-shaped artifact",
        "headless body",
        "floating head",
        "extra head",
        "extra body",
        "partial torso",
        "torso",
        "mannequin",
        "face-like object",
        "human reflection",
        "photobomb",
        "shadow person",
        "human-shaped shadow",
        "dark extra person",
        "wrong cast count",
        "missing wooden door",
        "missing warm light",
        "tiny hidden door",
        "door hidden behind actor",
        "lamp hidden behind actor",
        "dark doorway with no visible glow",
        "abstract wall panel instead of wooden door",
        "missing stone alley",
        "missing key prop",
        "ambiguous entrance",
        "closed generic wall",
        "paved plaza instead of stone alley",
        "readable text",
        "on-screen text",
        "text overlay",
        "big text overlay",
        "white outlined text",
        "stylized Chinese characters",
        "dialogue text",
        "spoken words drawn on screen",
        "speech bubble",
        "word balloon",
        "manga lettering",
        "comic text",
        "title card",
        "Chinese text",
        "English text",
        "letters",
        "numbers",
        "subtitles",
        "captions",
        "fake UI text",
        "fake chat text",
    ]
    if _hunyuan_has_livestream_context(shot):
        negatives.extend(
            [
                "bedroom",
                "hotel room",
                "hallway",
                "empty corridor",
                "wooden door close-up",
                "doorway close-up",
                "generic living room",
                "sofa living room",
                "apartment room",
                "kitchen",
                "hospital",
                "courtroom",
                "classroom",
                "office boardroom",
                "restaurant",
                "street",
                "outdoor plaza",
                "no livestream equipment",
                "missing ring light",
                "missing phone tripod",
                "missing live comment screen",
                "missing streaming desk",
                "blank wall",
                "plain wall with no screens",
                "single wooden door background",
                "warm hotel lamp scene",
                "generic warm interior",
            ]
        )
    if "老人" not in shot.characters:
        negatives.append("shopkeeper visible")
    if len(shot.characters) == 1:
        negatives.extend(["two people", "multiple people", "dialogue partner"])
        if "老人" not in shot.characters:
            negatives.append("shopkeeper visible")
    return ", ".join(_dedupe_preserve_order([item for item in negatives if item]))


def _hunyuan_cast_lock(characters: list[Character]) -> str:
    if not characters:
        return "Cast lock: no visible people unless explicitly required by the shot plan."
    names = ", ".join(character.name for character in characters)
    if len(characters) == 1:
        character = characters[0]
        return (
            f"Cast lock: exactly one visible person, {character.name}, and no other people, no masked person, no passerby, "
            f"no shopkeeper, no extra face, no extra head, no partial torso, no human-shaped foreground artifact. "
            f"Keep every other foreground and background area free of human-like shapes. "
            f"{character.name} appearance: {character.appearance}; wardrobe: {character.wardrobe}."
        )
    return (
        f"Cast lock: exactly {len(characters)} visible people and only these characters: {names}. "
        "No extra people, no background bystanders, no children unless listed in the cast, no partial heads or torsos."
    )


def _hunyuan_visual_requirements(shot: Shot) -> str:
    text = " ".join([shot.action, shot.location, shot.continuity, _semantic_repair_note_text(shot.prompt)])
    lower = text.lower()
    requirements = []
    if _hunyuan_has_livestream_context(shot):
        requirements.extend(
            [
                "show a recognizable livestream studio or public streaming set, not a bedroom, hallway, hotel room, doorway, or generic living room",
                "show a bright ring light, phone or camera on a tripod, microphone, streaming desk, and visible camera-facing setup",
                "show a live comment/data screen as colored rounded bars and dots only, with no readable letters, numbers, subtitles, or captions",
                "frame the listed主播/网红/characters as livestream participants facing or reacting to the camera and screens",
            ]
        )
    cue_map = [
        (
            ["教室", "classroom", "自习"],
            "show a modern Chinese high-school classroom with desks, blackboard, homework papers, and rainy window",
        ),
        (
            ["课桌", "作业", "化学", "答案", "笔记", "homework", "notes"],
            "show homework papers, answer sheets, notebooks, pens, and a school desk clearly",
        ),
        (
            ["走廊", "门口", "背影", "年级第一", "corridor"],
            "show the high-school classroom doorway or corridor and the passing tall student silhouette when mentioned",
        ),
        (
            ["奶茶", "公交", "商城", "杂货店", "milk tea", "bus", "mall"],
            "show after-school city outing props such as milk tea cups, bus windows, mall or shop shelves as mentioned",
        ),
        (
            ["网吧", "耳机", "steam", "电脑", "internet cafe", "headphones"],
            "show an internet cafe computer desk with headphones, monitor glow, and snack or dessert props",
        ),
        (
            ["巷子", "小巷", "迷路", "近路", "alley"],
            "show rainy winding narrow alleys with wet pavement and the schoolgirls visibly unsure of the route",
        ),
        (
            ["冰柜", "货架", "扫码", "小店", "freezer", "shelf"],
            "show a small street shop interior with freezer cabinet, shelves, plastic bags, or phone payment as mentioned",
        ),
        (
            ["木门", "door"],
            "show a large unmistakable old wooden door made of vertical brown planks, with visible frame and handle",
        ),
        (
            ["灯", "warm light", "lamp"],
            "show bright warm amber light as a visible lamp or glowing doorway next to the door, large enough to be recognized",
        ),
        (["青石", "石板", "stone alley"], "show stone alley paving with visible stone slab lines"),
        (["雨", "rain", "wet"], "show rain and wet ground reflections"),
        (["当铺", "pawnshop"], "show pawnshop storefront identity without adding extra people"),
        (["柜台", "counter"], "show the pawnshop counter if this is an interior counter shot"),
        (["账本", "ledger", "book"], "show the ledger/book as a visible story prop"),
        (["病床", "sickbed", "hospital"], "show a hospital sickbed and medical cues"),
        (["伞", "umbrella"], "show the umbrella prop if mentioned"),
        (
            ["影子", "shadow"],
            "show the supernatural shadow as a dark liquid-like shadow puddle or umbrella shadow on the floor, clearly not an extra person",
        ),
    ]
    for keys, requirement in cue_map:
        if any(key in text or key in lower for key in keys):
            requirements.append(requirement)
    if not requirements:
        requirements.append("make the main physical action visible in the frame")
    return "Must-show visual requirements: " + "; ".join(_dedupe_preserve_order(requirements)) + "."


def _hunyuan_key_prop_layout_lock(shot: Shot) -> str:
    text = " ".join([shot.action, shot.location, shot.continuity, _semantic_repair_note_text(shot.prompt)]).lower()
    if _hunyuan_has_livestream_context(shot):
        cast_count = len(shot.characters)
        cast_names = ", ".join(shot.characters)
        cast_sentence = (
            f"show exactly {cast_count} visible listed livestream participant(s): {cast_names}. "
            if cast_count
            else "show no visible people unless the shot explicitly lists livestream participants. "
        )
        return (
            "Livestream layout lock: keep a professional streaming set visible across the frame, with a ring light on one side, "
            "a phone/camera on tripod near center, a microphone and streaming desk in the foreground, and a monitor or wall screen showing colored rounded UI bars and dots only. "
            f"{cast_sentence}"
            "The livestream equipment must remain recognizable and must not be replaced by a bedroom, hallway, wooden door, hotel lamp, or generic warm room. "
            "Do not add unlisted audience members, bystanders, staff, or background faces; screen graphics must contain no readable letters or numbers."
        )
    if "病床" in text or "sickbed" in text or "hospital" in text:
        if len(shot.characters) == 2:
            names = ", ".join(shot.characters)
            return (
                f"Sickbed memory cast layout lock: show exactly two visible people and only these characters: {names}. "
                "沈梨 is the patient lying horizontally in the hospital sickbed; 沈砚 is the single bedside visitor standing close to the bed and looking at her pale hand. "
                "Show the pale hand prominently on top of the blanket near the center of the frame. "
                "Do not add doctors, nurses, extra patients, background children, small extra figures, floating heads, or a third person. "
                "Keep the hospital bed, pillow, blanket, bedside equipment, and monitor visible without turning medical equipment into human shapes. "
            )
        return (
            "Sickbed memory layout lock: show the patient in the hospital sickbed with the pale hand prominently visible. "
            "Do not add doctors, nurses, visitors, background children, small extra figures, floating heads, or extra people. "
        )
    if len(shot.characters) == 1 and "老人" in shot.characters and ("柜台" in text or "counter" in text):
        return (
            "Counter cast layout lock: show exactly one visible old adult only, 老人, behind or at the pawnshop counter. "
            "The only visible face must be attached to this one old person; do not add a second portrait, edge face, customer, visitor, or floating head. "
            "Keep the counter, pawnshop sign, warm lamp, and dark liquid-like shadow on the floor visible. "
            "All frame edges and foreground corners must contain no other human face or body. "
        )
    if _hunyuan_is_shenli_door_reveal(shot):
        if len(shot.characters) == 1 and "沈梨" in shot.characters:
            return (
                "Door-reveal cast layout lock: show exactly one adult actor only, 沈梨, in the left foreground near the pawnshop door. "
                "沈梨 is the adult woman in pale clothing/scarf entering or stopping in surprise and looking toward empty offscreen space. "
                "Do not add any visible body, reflection, shadow, partial face, or doorway figure for that eyeline target. "
                "The door, door gap, doorway interior, and warm light area must be empty flat wood or light only, with no face or body behind the door. "
                "There must be exactly one adult woman and no man, no shopkeeper, no second person, no child, and no third person. "
                "The doorway, background, left edge, right edge, and foreground must contain no other people, no extra face, no partial body, and no background doorway figure. "
                "Keep pawnshop sign, old wooden door, and warm doorway light visible behind her. "
            )
        return (
            "Door-reveal cast layout lock: show exactly two adult actors only, 沈梨 and 沈砚, standing together in the center foreground near the open pawnshop door. "
            "沈梨 is the adult woman in pale clothing/scarf entering or stopping in surprise; 沈砚 is the adult man in a dark coat beside or facing her. "
            "There must be exactly one adult woman and exactly one adult man, no second man, no shopkeeper, and no third person. "
            "The doorway, background, left edge, right edge, and foreground must contain no other people, no child, no extra face, no partial body, and no background doorway figure. "
            "Keep pawnshop sign, old wooden door, and warm doorway light visible behind them. "
        )
    has_door = "木门" in text or "door" in text
    has_light = "灯" in text or "warm light" in text or "lamp" in text
    if not (has_door or has_light):
        return ""
    actor_rule = ""
    if len(shot.characters) == 1:
        actor_rule = "Place the only actor in the lower-left or foreground side, reaching toward the entrance, without covering these props. "
        actor_rule += "Keep the lower-center and lower-right foreground empty except for stone ground, rain, and light reflections. "
    return (
        "Key prop layout lock: the old wooden door, doorframe, and amber lamp/glowing doorway are primary visible subjects "
        "occupying the center-right of the frame; keep them unobscured and recognizable in every frame. "
        f"{actor_rule}"
    )


def _hunyuan_has_livestream_context(shot: Shot) -> bool:
    text = " ".join([shot.action, shot.dialogue, shot.location, shot.continuity, shot.prompt]).lower()
    return any(
        key in text
        for key in [
            "直播间", "公开视频", "直播桌", "补光灯", "手机支架", "主播", "网红", "弹幕",
            "评论区", "热搜", "录屏", "后台数据", "麦克风", "摄像头", "营销号",
            "livestream", "live stream", "streaming studio", "ring light", "comment feed",
            "viewer comments", "hot search", "recording screen",
        ]
    )


def _hunyuan_is_shenli_door_reveal(shot: Shot) -> bool:
    text = " ".join([shot.action, shot.dialogue, shot.location, shot.continuity, _semantic_repair_note_text(shot.prompt)]).lower()
    has_shenli = "沈梨" in text or "妹妹" in text or "sister" in text
    has_door = any(key in text for key in ["推门", "门外", "哥？", "哥?", "enter", "door", "entrance"])
    return has_shenli and has_door and "病床" not in text and "sickbed" not in text


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_name in [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _wrap_text(text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    if not text:
        return [""]
    if " " in text:
        words = text.split()
    else:
        words = list(text)
    lines: list[str] = []
    current = ""
    scratch = Image.new("RGB", (1, 1))
    draw = ImageDraw.Draw(scratch)
    for word in words:
        separator = " " if " " in text and current else ""
        candidate = f"{current}{separator}{word}".strip()
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [text]


def _shot_palette(shot_id: str) -> tuple[tuple[int, int, int], ...]:
    digest = hashlib.sha256(shot_id.encode("utf-8")).digest()
    base = (12 + digest[0] % 12, 16 + digest[1] % 12, 21 + digest[2] % 12)
    accent = (30 + digest[3] % 20, 46 + digest[4] % 20, 42 + digest[5] % 18)
    return (base, accent)


def _novel_palette(value: str) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    top = (8 + digest[0] % 18, 12 + digest[1] % 20, 22 + digest[2] % 24)
    mid = (28 + digest[3] % 42, 30 + digest[4] % 36, 36 + digest[5] % 34)
    accent = (165 + digest[6] % 55, 105 + digest[7] % 55, 48 + digest[8] % 40)
    return top, mid, accent


def _characters_for_shot(characters: list[Character], shot: Shot) -> list[Character]:
    selected = [character for character in characters if character.name in shot.characters]
    if not selected and shot.characters and characters:
        selected = [characters[0]]
    return selected[:3]


def _find_character(characters: list[Character], name: str) -> Character | None:
    for character in characters:
        if character.name == name:
            return character
    return None


def _semantic_repair_note_text(prompt: str) -> str:
    marker = "Semantic repair note for next render:"
    start = prompt.find(marker)
    if start < 0:
        return ""
    end_marker = "End semantic repair note."
    end = prompt.find(end_marker, start)
    if end < 0:
        return prompt[start:]
    return prompt[start : end + len(end_marker)]


def _display_dialogue(shot: Shot) -> str:
    dialogue = shot.dialogue.strip()
    speaker = getattr(shot, "speaker", "").strip()
    if not speaker or not dialogue:
        return dialogue
    if dialogue.startswith((f"{speaker}：", f"{speaker}:", "旁白：", "旁白:", "画外音：", "画外音:")):
        return dialogue
    return f"{speaker}：{dialogue}"


def _character_positions(count: int, width: int, height: int) -> list[tuple[int, int]]:
    if count == 1:
        return [(width // 2, int(height * 0.82))]
    if count == 2:
        return [(int(width * 0.36), int(height * 0.83)), (int(width * 0.66), int(height * 0.82))]
    return [(int(width * 0.25), int(height * 0.84)), (int(width * 0.5), int(height * 0.82)), (int(width * 0.74), int(height * 0.84))]


def _draw_character_card(
    draw: ImageDraw.ImageDraw,
    character: Character,
    cx: int,
    ground: int,
    scale: float,
    mode: str,
    show_label: bool = True,
) -> None:
    coat, skin, hair, line = _character_palette(character, mode)

    style = _character_visual_style(character, coat)
    outer = style["outer"]
    inner = style["inner"]
    bottom = style["bottom"]
    accent = style["accent"]
    silhouette = style["silhouette"]

    body_h = int((168 if silhouette == "male_student" else 154) * scale)
    shoulder_w = int((66 if silhouette == "male_student" else 72) * scale)
    waist_w = int((44 if silhouette == "male_student" else 48) * scale)
    head_r = int((27 if silhouette == "shop_woman" else 25) * scale)
    neck_y = ground - body_h
    head_cy = neck_y - head_r + int(2 * scale)
    hand_r = max(3, int(5 * scale))
    arm_w = max(3, int(7 * scale))
    leg_w = max(4, int(7 * scale))

    shadow_w = int((74 if silhouette == "shop_woman" else 62) * scale)
    draw.ellipse([cx - shadow_w, ground - int(16 * scale), cx + shadow_w, ground + int(17 * scale)], fill=(4, 6, 9))

    left_shoulder = (cx - shoulder_w // 2, neck_y + int(18 * scale))
    right_shoulder = (cx + shoulder_w // 2, neck_y + int(18 * scale))
    waist_y = ground - int(70 * scale)
    hem_y = ground - int(28 * scale)

    if silhouette == "shop_woman":
        dress_top_y = neck_y + int(32 * scale)
        draw.polygon(
            [
                (cx - int(34 * scale), dress_top_y),
                (cx + int(34 * scale), dress_top_y),
                (cx + int(46 * scale), hem_y),
                (cx - int(46 * scale), hem_y),
            ],
            fill=inner,
            outline=line,
        )
        draw.line([cx - int(18 * scale), hem_y, cx - int(20 * scale), ground - int(4 * scale)], fill=(45, 39, 35), width=leg_w)
        draw.line([cx + int(18 * scale), hem_y, cx + int(20 * scale), ground - int(4 * scale)], fill=(45, 39, 35), width=leg_w)
        draw.polygon(
            [
                left_shoulder,
                (cx - int(8 * scale), neck_y + int(30 * scale)),
                (cx - int(28 * scale), hem_y),
                (cx - int(52 * scale), hem_y - int(6 * scale)),
            ],
            fill=outer,
            outline=line,
        )
        draw.polygon(
            [
                right_shoulder,
                (cx + int(8 * scale), neck_y + int(30 * scale)),
                (cx + int(28 * scale), hem_y),
                (cx + int(52 * scale), hem_y - int(6 * scale)),
            ],
            fill=outer,
            outline=line,
        )
    elif silhouette == "male_student":
        shirt_y = neck_y + int(22 * scale)
        draw.polygon([left_shoulder, right_shoulder, (cx + waist_w // 2, waist_y), (cx - waist_w // 2, waist_y)], fill=inner, outline=line)
        draw.line([cx, shirt_y + int(4 * scale), cx - int(4 * scale), waist_y], fill=(183, 185, 183), width=max(1, int(2 * scale)))
        draw.polygon([(cx - waist_w // 2, waist_y), (cx + waist_w // 2, waist_y), (cx + int(28 * scale), hem_y), (cx - int(28 * scale), hem_y)], fill=bottom, outline=line)
        draw.line([cx - int(15 * scale), hem_y, cx - int(21 * scale), ground - int(4 * scale)], fill=bottom, width=leg_w)
        draw.line([cx + int(15 * scale), hem_y, cx + int(21 * scale), ground - int(4 * scale)], fill=bottom, width=leg_w)
    else:
        jacket_y = neck_y + int(22 * scale)
        skirt_y = ground - int(58 * scale)
        draw.polygon([left_shoulder, right_shoulder, (cx + waist_w // 2, skirt_y), (cx - waist_w // 2, skirt_y)], fill=outer, outline=line)
        draw.polygon(
            [
                (cx - int(19 * scale), jacket_y + int(8 * scale)),
                (cx + int(19 * scale), jacket_y + int(8 * scale)),
                (cx + int(17 * scale), skirt_y - int(2 * scale)),
                (cx - int(17 * scale), skirt_y - int(2 * scale)),
            ],
            fill=inner,
            outline=_lerp_color(line, inner, 0.35),
        )
        draw.polygon(
            [
                (cx - int(32 * scale), skirt_y),
                (cx + int(32 * scale), skirt_y),
                (cx + int(42 * scale), hem_y),
                (cx - int(42 * scale), hem_y),
            ],
            fill=bottom,
            outline=line,
        )
        draw.line([cx - int(14 * scale), hem_y, cx - int(17 * scale), ground - int(4 * scale)], fill=(36, 38, 43), width=leg_w)
        draw.line([cx + int(14 * scale), hem_y, cx + int(17 * scale), ground - int(4 * scale)], fill=(36, 38, 43), width=leg_w)
        draw.line([cx - int(20 * scale), jacket_y + int(14 * scale), cx + int(20 * scale), jacket_y + int(14 * scale)], fill=accent, width=max(2, int(3 * scale)))

    left_hand = (cx - int(48 * scale), ground - int(70 * scale))
    right_hand = (cx + int(48 * scale), ground - int(70 * scale))
    draw.line([left_shoulder, left_hand], fill=outer, width=arm_w)
    draw.line([right_shoulder, right_hand], fill=outer, width=arm_w)
    draw.ellipse([left_hand[0] - hand_r, left_hand[1] - hand_r, left_hand[0] + hand_r, left_hand[1] + hand_r], fill=skin, outline=line)
    draw.ellipse([right_hand[0] - hand_r, right_hand[1] - hand_r, right_hand[0] + hand_r, right_hand[1] + hand_r], fill=skin, outline=line)
    draw.line([cx - int(24 * scale), ground - int(3 * scale), cx - int(5 * scale), ground - int(3 * scale)], fill=line, width=max(2, int(3 * scale)))
    draw.line([cx + int(5 * scale), ground - int(3 * scale), cx + int(24 * scale), ground - int(3 * scale)], fill=line, width=max(2, int(3 * scale)))

    if silhouette in {"female_student", "shop_woman"}:
        hair_back_h = int((62 if silhouette == "shop_woman" else 52) * scale)
        draw.rounded_rectangle(
            [cx - head_r - int(9 * scale), head_cy - head_r - int(3 * scale), cx + head_r + int(9 * scale), head_cy + hair_back_h],
            radius=max(8, int(14 * scale)),
            fill=hair,
            outline=line,
            width=max(1, int(2 * scale)),
        )
        if silhouette == "shop_woman":
            for offset in [-26, -14, 18, 30]:
                curl_x = cx + int(offset * scale)
                draw.ellipse([curl_x - int(9 * scale), head_cy + int(20 * scale), curl_x + int(9 * scale), head_cy + int(42 * scale)], fill=hair, outline=line)

    draw.ellipse([cx - head_r, head_cy - head_r, cx + head_r, head_cy + head_r], fill=skin, outline=line, width=max(1, int(2 * scale)))
    if silhouette == "male_student":
        draw.pieslice([cx - head_r - int(8 * scale), head_cy - head_r - int(8 * scale), cx + head_r + int(8 * scale), head_cy + int(8 * scale)], 178, 358, fill=hair)
        draw.polygon(
            [
                (cx - int(26 * scale), head_cy - int(18 * scale)),
                (cx - int(2 * scale), head_cy - int(28 * scale)),
                (cx + int(18 * scale), head_cy - int(6 * scale)),
                (cx + int(3 * scale), head_cy - int(3 * scale)),
            ],
            fill=hair,
        )
    else:
        draw.pieslice([cx - head_r - int(7 * scale), head_cy - head_r - int(8 * scale), cx + head_r + int(7 * scale), head_cy + int(8 * scale)], 180, 360, fill=hair)
        draw.polygon(
            [
                (cx - int(21 * scale), head_cy - int(16 * scale)),
                (cx - int(5 * scale), head_cy - int(27 * scale)),
                (cx + int(10 * scale), head_cy - int(12 * scale)),
                (cx - int(2 * scale), head_cy - int(7 * scale)),
            ],
            fill=hair,
        )

    eye_y = head_cy - int(2 * scale)
    eye_r = max(2, int(3 * scale))
    if silhouette == "shop_woman":
        draw.line([cx - int(17 * scale), eye_y, cx - int(7 * scale), eye_y - int(3 * scale)], fill=line, width=max(1, int(2 * scale)))
        draw.line([cx + int(7 * scale), eye_y - int(3 * scale), cx + int(17 * scale), eye_y], fill=line, width=max(1, int(2 * scale)))
        draw.ellipse([cx - int(11 * scale) - eye_r, eye_y - eye_r, cx - int(11 * scale) + eye_r, eye_y + eye_r], fill=line)
        draw.ellipse([cx + int(11 * scale) - eye_r, eye_y - eye_r, cx + int(11 * scale) + eye_r, eye_y + eye_r], fill=line)
    else:
        draw.ellipse([cx - int(12 * scale) - eye_r, eye_y - eye_r, cx - int(12 * scale) + eye_r, eye_y + eye_r], fill=line)
        draw.ellipse([cx + int(12 * scale) - eye_r, eye_y - eye_r, cx + int(12 * scale) + eye_r, eye_y + eye_r], fill=line)
    draw.line([cx, eye_y + int(5 * scale), cx - int(3 * scale), eye_y + int(13 * scale)], fill=_lerp_color(line, skin, 0.35), width=max(1, int(2 * scale)))
    mouth_y = head_cy + int(16 * scale)
    if silhouette == "male_student":
        draw.line([cx - int(9 * scale), mouth_y, cx + int(9 * scale), mouth_y - int(1 * scale)], fill=(92, 45, 50), width=max(1, int(2 * scale)))
    else:
        draw.arc([cx - int(12 * scale), mouth_y - int(7 * scale), cx + int(12 * scale), mouth_y + int(6 * scale)], 10, 170, fill=(92, 45, 50), width=max(1, int(2 * scale)))
    if show_label:
        name_lines = _wrap_text(character.name, _load_font(int(15 * scale)), int(110 * scale))
        draw.rectangle([cx - int(58 * scale), ground + 8, cx + int(58 * scale), ground + int(34 * scale)], fill=(7, 9, 12))
        draw.text((cx - int(50 * scale), ground + 11), name_lines[0], fill=(235, 229, 214), font=_load_font(int(15 * scale)))


def _draw_single_visible_actor_card(
    draw: ImageDraw.ImageDraw,
    character: Character,
    cx: int,
    ground: int,
    scale: float,
    mode: str,
    show_label: bool = True,
) -> None:
    coat, skin, hair, line = _character_palette(character, mode)
    scarf = (235, 226, 206)
    if character.name == "老人":
        coat = (86, 65, 50)
        skin = (205, 170, 138)
        hair = (215, 210, 198)
        scarf = (111, 88, 66)
    inner = _lerp_color(coat, (229, 224, 212), 0.55)
    body_h = int(126 * scale)
    shoulder_w = int(68 * scale)
    waist_w = int(42 * scale)
    head_r = int(26 * scale)
    neck_y = ground - body_h
    head_cy = neck_y - head_r + int(2 * scale)

    shadow_w = int(54 * scale)
    draw.ellipse([cx - shadow_w, ground - int(16 * scale), cx + shadow_w, ground + int(16 * scale)], fill=(5, 7, 10))
    left_shoulder = (cx - shoulder_w // 2, neck_y + int(12 * scale))
    right_shoulder = (cx + shoulder_w // 2, neck_y + int(12 * scale))
    left_hem = (cx - waist_w // 2, ground - int(34 * scale))
    right_hem = (cx + waist_w // 2, ground - int(34 * scale))
    draw.polygon([left_shoulder, right_shoulder, right_hem, left_hem], fill=coat, outline=line)
    draw.polygon(
        [
            (cx - int(18 * scale), neck_y + int(25 * scale)),
            (cx + int(18 * scale), neck_y + int(25 * scale)),
            (cx + int(15 * scale), ground - int(42 * scale)),
            (cx - int(15 * scale), ground - int(42 * scale)),
        ],
        fill=inner,
        outline=_lerp_color(line, inner, 0.35),
    )
    draw.rounded_rectangle(
        [cx - int(36 * scale), neck_y + int(4 * scale), cx + int(36 * scale), neck_y + int(30 * scale)],
        radius=max(4, int(8 * scale)),
        fill=scarf,
        outline=(145, 132, 116),
        width=max(1, int(2 * scale)),
    )
    arm_w = max(4, int(7 * scale))
    hand_r = max(3, int(5 * scale))
    left_hand = (cx - int(44 * scale), ground - int(50 * scale))
    right_hand = (cx + int(44 * scale), ground - int(50 * scale))
    draw.line([left_shoulder, left_hand], fill=coat, width=arm_w)
    draw.line([right_shoulder, right_hand], fill=coat, width=arm_w)
    draw.ellipse([left_hand[0] - hand_r, left_hand[1] - hand_r, left_hand[0] + hand_r, left_hand[1] + hand_r], fill=skin, outline=line)
    draw.ellipse([right_hand[0] - hand_r, right_hand[1] - hand_r, right_hand[0] + hand_r, right_hand[1] + hand_r], fill=skin, outline=line)
    leg_w = max(5, int(8 * scale))
    draw.line([cx - int(12 * scale), ground - int(34 * scale), cx - int(14 * scale), ground - int(4 * scale)], fill=(26, 26, 30), width=leg_w)
    draw.line([cx + int(12 * scale), ground - int(34 * scale), cx + int(14 * scale), ground - int(4 * scale)], fill=(26, 26, 30), width=leg_w)
    draw.line([cx - int(22 * scale), ground - int(3 * scale), cx - int(5 * scale), ground - int(3 * scale)], fill=line, width=max(2, int(3 * scale)))
    draw.line([cx + int(5 * scale), ground - int(3 * scale), cx + int(22 * scale), ground - int(3 * scale)], fill=line, width=max(2, int(3 * scale)))

    draw.ellipse([cx - head_r, head_cy - head_r, cx + head_r, head_cy + head_r], fill=skin, outline=line, width=max(1, int(2 * scale)))
    draw.pieslice([cx - head_r - int(7 * scale), head_cy - head_r - int(8 * scale), cx + head_r + int(7 * scale), head_cy + head_r], 180, 360, fill=hair)
    eye_y = head_cy - int(3 * scale)
    eye_r = max(2, int(3 * scale))
    draw.ellipse([cx - int(13 * scale) - eye_r, eye_y - eye_r, cx - int(13 * scale) + eye_r, eye_y + eye_r], fill=line)
    draw.ellipse([cx + int(13 * scale) - eye_r, eye_y - eye_r, cx + int(13 * scale) + eye_r, eye_y + eye_r], fill=line)
    if character.name == "老人":
        for offset in [-10, 0, 10]:
            draw.arc([cx - int(18 * scale), head_cy + offset, cx + int(18 * scale), head_cy + int(14 * scale) + offset], 195, 345, fill=(112, 86, 70), width=max(1, int(1 * scale)))
        draw.line([cx, eye_y + int(4 * scale), cx - int(4 * scale), head_cy + int(12 * scale)], fill=(112, 86, 70), width=max(1, int(2 * scale)))
    draw.arc([cx - int(14 * scale), head_cy + int(9 * scale), cx + int(14 * scale), head_cy + int(24 * scale)], 15, 165, fill=(92, 45, 50), width=max(1, int(2 * scale)))
    if show_label:
        name_lines = _wrap_text(character.name, _load_font(int(15 * scale)), int(110 * scale))
        draw.rectangle([cx - int(58 * scale), ground + 8, cx + int(58 * scale), ground + int(34 * scale)], fill=(7, 9, 12))
        draw.text((cx - int(50 * scale), ground + 11), name_lines[0], fill=(235, 229, 214), font=_load_font(int(15 * scale)))


def _draw_external_character_card(
    image: Image.Image,
    draw: ImageDraw.ImageDraw,
    reference_path: Path,
    cx: int,
    ground: int,
    scale: float,
    mode: str,
    show_label: bool = True,
    label: str = "",
) -> None:
    try:
        source = Image.open(reference_path).convert("RGBA")
    except OSError:
        return

    body_w = int(92 * scale)
    body_h = int(158 * scale)
    max_w = max(1, body_w * 2)
    max_h = max(1, body_h)
    source = _crop_to_subject(source)
    ratio = min(max_w / max(1, source.width), max_h / max(1, source.height))
    size = (max(1, int(source.width * ratio)), max(1, int(source.height * ratio)))
    portrait = source.resize(size, Image.Resampling.LANCZOS)

    x0 = int(cx - portrait.width / 2)
    y0 = int(ground - portrait.height)
    shadow_w = int(max(92 * scale, portrait.width * 0.55))
    draw.ellipse([cx - shadow_w, ground - 18, cx + shadow_w, ground + 18], fill=(5, 7, 10))
    image.paste(portrait, (x0, y0), portrait)

    if show_label and label:
        font = _load_font(int(15 * scale))
        name_lines = _wrap_text(label, font, int(110 * scale))
        draw.rectangle([cx - int(58 * scale), ground + 8, cx + int(58 * scale), ground + int(34 * scale)], fill=(7, 9, 12))
        draw.text((cx - int(50 * scale), ground + 11), name_lines[0], fill=(235, 229, 214), font=font)


def _crop_to_subject(image: Image.Image) -> Image.Image:
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    alpha = image.getchannel("A")
    alpha_bbox = alpha.getbbox()
    if alpha.getextrema()[0] < 255 and alpha_bbox:
        return image.crop(alpha_bbox)
    rgb = image.convert("RGB")
    bg = rgb.getpixel((0, 0))
    diff = Image.new("L", rgb.size)
    diff_pixels = diff.load()
    pixels = rgb.load()
    for y in range(rgb.height):
        for x in range(rgb.width):
            pixel = pixels[x, y]
            distance = sum(abs(pixel[i] - bg[i]) for i in range(3))
            diff_pixels[x, y] = 255 if distance > 18 else 0
    bbox = diff.getbbox()
    if not bbox:
        return image
    mask = diff.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(1))
    subject = image.copy()
    subject.putalpha(mask)
    return subject.crop(bbox)


def _character_visual_style(character: Character, fallback_outer: tuple[int, int, int]) -> dict[str, tuple[int, int, int] | str]:
    name = character.name
    if name == "江知寒":
        return {
            "silhouette": "male_student",
            "outer": (232, 234, 229),
            "inner": (244, 244, 238),
            "bottom": (35, 43, 54),
            "accent": (116, 132, 150),
        }
    if name == "女人":
        return {
            "silhouette": "shop_woman",
            "outer": (178, 48, 44),
            "inner": (54, 126, 75),
            "bottom": (42, 43, 45),
            "accent": (230, 174, 82),
        }
    if name == "谷雨":
        return {
            "silhouette": "female_student",
            "outer": (82, 143, 95),
            "inner": (225, 232, 216),
            "bottom": (46, 56, 67),
            "accent": (235, 191, 87),
        }
    if name == "洛欢":
        return {
            "silhouette": "female_student",
            "outer": (54, 116, 130),
            "inner": (227, 234, 232),
            "bottom": (48, 55, 72),
            "accent": (236, 149, 72),
        }
    if name == "花时":
        return {
            "silhouette": "female_student",
            "outer": (126, 104, 151),
            "inner": (232, 225, 236),
            "bottom": (55, 52, 73),
            "accent": (202, 152, 205),
        }
    return {
        "silhouette": "female_student",
        "outer": fallback_outer,
        "inner": _lerp_color(fallback_outer, (230, 228, 218), 0.48),
        "bottom": _lerp_color(fallback_outer, (32, 38, 48), 0.55),
        "accent": (222, 168, 82),
    }


def _character_palette(character: Character, mode: str) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]:
    if character.name == "江知寒":
        return (232, 234, 229), (215, 183, 162), (20, 23, 29), (18, 20, 25)
    if character.name == "女人":
        return (178, 48, 44), (205, 156, 126), (72, 42, 34), (18, 20, 25)
    if character.name == "谷雨":
        return (82, 143, 95), (211, 164, 132), (32, 27, 28), (18, 20, 25)
    if character.name == "洛欢":
        return (54, 116, 130), (218, 174, 143), (24, 24, 29), (18, 20, 25)
    if character.name == "花时":
        return (126, 104, 151), (216, 174, 144), (30, 27, 34), (18, 20, 25)
    digest = hashlib.sha256(character.name.encode("utf-8")).digest()
    coat = (60 + digest[0] % 90, 55 + digest[1] % 80, 58 + digest[2] % 80)
    skin = (185 + digest[3] % 35, 146 + digest[4] % 38, 116 + digest[5] % 28)
    hair = (18 + digest[6] % 35, 16 + digest[7] % 30, 16 + digest[8] % 28)
    line = (18, 20, 25) if mode == "manju" else (35, 31, 28)
    return coat, skin, hair, line


def _lerp_color(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _stable_int(value: str) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:8], 16) % 100_000


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _write_visual_reference_assets(
    plan: StoryPlan,
    output_dir: Path,
    renderer: NovelAnimaticVideoBackend,
    concept_dir: Path | None = None,
) -> Path:
    assets_dir = output_dir / "assets"
    reference_dir = assets_dir / "shot_references"
    reference_dir.mkdir(parents=True, exist_ok=True)
    external_character_refs = _load_external_character_references(concept_dir)
    external_shot_refs = _load_external_shot_references(concept_dir)
    character_items = _write_character_reference_assets(
        plan,
        assets_dir / "characters",
        renderer,
        external_character_refs=external_character_refs,
    )
    renderer.character_reference_images = {
        item["name"]: Path(item["path"])
        for item in character_items
        if item.get("source") == "external"
    }
    scene_items = _write_scene_reference_assets(plan, assets_dir / "scenes", renderer, concept_dir=concept_dir)
    previous_signatures = _existing_shot_reference_signatures(reference_dir)
    shot_reference_signatures: dict[str, str] = {}
    shot_reference_sources: dict[str, str] = {}
    external_shot_reference_paths: dict[str, str] = {}
    for shot in plan.shots:
        external_path = _match_external_shot_reference(shot, external_shot_refs)
        reference_path = reference_dir / f"{shot.id}.png"
        signature = _shot_reference_signature(plan, shot, renderer, character_items)
        shot_reference_signatures[shot.id] = signature
        if external_path is not None:
            _copy_reference_image(external_path, reference_path)
            shot_reference_sources[shot.id] = "external"
            external_shot_reference_paths[shot.id] = str(external_path)
            continue
        shot_reference_sources[shot.id] = "generated"
        is_current = (
            reference_path.exists()
            and reference_path.stat().st_size > 0
            and previous_signatures.get(shot.id) == signature
        )
        if is_current:
            continue
        renderer.render_still(plan, shot, progress=0.52, include_text=False).save(reference_path)
    _write_reference_manifest(
        plan,
        reference_dir,
        character_items=character_items,
        scene_items=scene_items,
        shot_reference_signatures=shot_reference_signatures,
        shot_reference_sources=shot_reference_sources,
        external_shot_reference_paths=external_shot_reference_paths,
    )
    return reference_dir


def _write_character_reference_assets(
    plan: StoryPlan,
    character_dir: Path,
    renderer: NovelAnimaticVideoBackend,
    *,
    external_character_refs: dict[str, Path] | None = None,
) -> list[dict]:
    character_dir.mkdir(parents=True, exist_ok=True)
    external_character_refs = external_character_refs or {}
    items = []
    for index, character in enumerate(plan.characters, start=1):
        external_path = _match_external_character_reference(character, external_character_refs)
        if external_path is not None:
            extension = external_path.suffix.lower() if external_path.suffix else ".png"
            path = character_dir / f"character_{index:03d}_{_asset_slug(character.name)}{extension}"
            shutil.copyfile(external_path, path)
            source = "external"
        else:
            path = character_dir / f"character_{index:03d}_{_asset_slug(character.name)}.png"
            renderer.render_character_reference(character, include_text=False).save(path)
            source = "generated"
        if path.stat().st_size <= 0:
            raise RuntimeError(f"Generated empty character reference asset: {path}")
        items.append(
            {
                "character_id": f"character_{index:03d}",
                "name": character.name,
                "path": str(path),
                "source": source,
                "external_path": str(external_path) if external_path is not None else None,
                "age": character.age,
                "appearance": character.appearance,
                "wardrobe": character.wardrobe,
                "behavior": character.behavior,
                "voice": character.voice,
            }
        )
    (character_dir / "character_manifest.json").write_text(
        json.dumps({"characters": items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return items


def _write_scene_reference_assets(
    plan: StoryPlan,
    scene_dir: Path,
    renderer: NovelAnimaticVideoBackend,
    *,
    concept_dir: Path | None = None,
) -> list[dict]:
    scene_dir.mkdir(parents=True, exist_ok=True)
    external_scene_refs = _load_external_scene_references(concept_dir)
    grouped: dict[str, list[Shot]] = {}
    for shot in plan.shots:
        grouped.setdefault(shot.location or "unspecified location", []).append(shot)

    items = []
    for index, (location, shots) in enumerate(grouped.items(), start=1):
        external_path = _match_external_scene_reference(location, external_scene_refs)
        path = scene_dir / f"scene_{index:03d}_{_asset_slug(location)}.png"
        source = "generated"
        if external_path is not None:
            _copy_reference_image(external_path, path)
            source = "external"
        elif not path.exists() or path.stat().st_size <= 0:
            renderer.render_scene_reference(shots[0], include_text=False).save(path)
        items.append(
            {
                "scene_reference_id": f"scene_reference_{index:03d}",
                "location": location,
                "path": str(path),
                "source": source,
                "external_path": str(external_path) if external_path is not None else None,
                "shot_ids": [shot.id for shot in shots],
                "sample_action": shots[0].action,
                "sample_source_beat": shots[0].continuity,
            }
        )
    (scene_dir / "scene_manifest.json").write_text(
        json.dumps({"scene_references": items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return items


def _write_reference_manifest(
    plan: StoryPlan,
    reference_dir: Path,
    *,
    character_items: list[dict] | None = None,
    scene_items: list[dict] | None = None,
    shot_reference_signatures: dict[str, str] | None = None,
    shot_reference_sources: dict[str, str] | None = None,
    external_shot_reference_paths: dict[str, str] | None = None,
) -> None:
    character_items = character_items or []
    scene_items = scene_items or []
    shot_reference_signatures = shot_reference_signatures or {}
    shot_reference_sources = shot_reference_sources or {}
    external_shot_reference_paths = external_shot_reference_paths or {}
    character_paths = {item["name"]: item["path"] for item in character_items}
    character_sources = {item["name"]: item.get("source") for item in character_items}
    scene_paths = {item["location"]: item["path"] for item in scene_items}

    items = []
    for shot in plan.shots:
        source = shot_reference_sources.get(shot.id, "generated")
        external_path = external_shot_reference_paths.get(shot.id)
        path = reference_dir / f"{shot.id}.png"
        sequence_context = shot_sequence_context(plan, shot)
        items.append(
            {
                "shot_id": shot.id,
                "title": shot.title,
                "path": str(path),
                "source": source,
                "external_path": external_path,
                "reference_signature": shot_reference_signatures.get(shot.id, ""),
                "reference_signature_version": SHOT_REFERENCE_SIGNATURE_VERSION,
                "prompt": shot.prompt,
                "characters": shot.characters,
                "character_reference_paths": [
                    character_paths[name]
                    for name in shot.characters
                    if name in character_paths
                ],
                "composited_external_character_paths": [
                    character_paths[name]
                    for name in shot.characters
                    if name in character_paths and character_sources.get(name) == "external"
                ],
                "uses_external_character_composites": any(
                    name in character_paths and character_sources.get(name) == "external"
                    for name in shot.characters
                ),
                "location": shot.location,
                "scene_reference_path": scene_paths.get(shot.location),
                "scene_reference_source": next(
                    (item.get("source") for item in scene_items if item.get("location") == shot.location),
                    None,
                ),
                "source_beat": shot.continuity,
                "previous_shot": sequence_context["previous_shot"],
                "next_shot": sequence_context["next_shot"],
                "sequence_prompt": shot_sequence_prompt(plan, shot),
            }
        )
    (reference_dir.parent / "reference_manifest.json").write_text(
        json.dumps(
            {
                "title": plan.title,
                "reference_signature_version": SHOT_REFERENCE_SIGNATURE_VERSION,
                "character_reference_count": len(character_items),
                "external_character_reference_count": sum(1 for item in character_items if item.get("source") == "external"),
                "scene_reference_count": len(scene_items),
                "external_scene_reference_count": sum(1 for item in scene_items if item.get("source") == "external"),
                "shot_reference_count": len(items),
                "external_shot_reference_count": sum(1 for item in items if item.get("source") == "external"),
                "character_references": character_items,
                "scene_references": scene_items,
                "shot_references": items,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _existing_shot_reference_signatures(reference_dir: Path) -> dict[str, str]:
    manifest_path = reference_dir.parent / "reference_manifest.json"
    if not manifest_path.exists():
        return {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    signatures: dict[str, str] = {}
    for item in manifest.get("shot_references", []):
        shot_id = item.get("shot_id")
        signature = item.get("reference_signature")
        if shot_id and signature:
            signatures[str(shot_id)] = str(signature)
    return signatures


def _shot_reference_signature(
    plan: StoryPlan,
    shot: Shot,
    renderer: NovelAnimaticVideoBackend,
    character_items: list[dict],
) -> str:
    character_lookup = {character.name: character for character in plan.characters}
    character_item_lookup = {item["name"]: item for item in character_items}
    selected_characters = []
    for name in shot.characters:
        character = character_lookup.get(name)
        if character is None:
            continue
        character_item = character_item_lookup.get(name, {})
        selected_characters.append(
            {
                "name": character.name,
                "age": character.age,
                "appearance": character.appearance,
                "wardrobe": character.wardrobe,
                "behavior": character.behavior,
                "source": character_item.get("source"),
                "external_path": character_item.get("external_path"),
            }
        )
    payload = {
        "version": SHOT_REFERENCE_SIGNATURE_VERSION,
        "renderer": {
            "mode": renderer.mode,
            "width": renderer.width,
            "height": renderer.height,
            "reference_profile": renderer.reference_profile,
        },
        "shot": {
            "id": shot.id,
            "title": shot.title,
            "location": shot.location,
            "characters": shot.characters,
            "action": shot.action,
            "dialogue": shot.dialogue,
            "camera": shot.camera,
            "mood": shot.mood,
            "continuity": shot.continuity,
            "prompt": shot.prompt,
            "negative_prompt": shot.negative_prompt,
            "speaker": shot.speaker,
            "time_of_day": shot.time_of_day,
        },
        "characters": selected_characters,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _asset_slug(value: str) -> str:
    normalized = re.sub(r"\s+", "_", value.strip())
    normalized = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", normalized).strip("_")
    if len(normalized) > 36:
        normalized = normalized[:36].strip("_")
    suffix = hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]
    return f"{normalized or 'asset'}_{suffix}"


def _release_torch_cuda_cache() -> None:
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


def _load_external_character_references(concept_dir: Path | None) -> dict[str, Path]:
    if concept_dir is None:
        return {}
    concept_dir = Path(concept_dir)
    if not concept_dir.exists():
        raise FileNotFoundError(f"Concept directory does not exist: {concept_dir}")
    if not concept_dir.is_dir():
        raise NotADirectoryError(f"Concept path is not a directory: {concept_dir}")

    references: dict[str, Path] = {}
    manifest_path = concept_dir / "character_manifest.json"
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in data.get("characters", []):
            name = str(item.get("name") or "").strip()
            path_value = item.get("path")
            if not name or not path_value:
                continue
            path = _resolve_reference_manifest_path(manifest_path, str(path_value))
            if path.exists() and _is_supported_image(path):
                references[_concept_key(name)] = path

    for path in sorted(concept_dir.glob("**/*")):
        if not path.is_file() or not _is_supported_image(path):
            continue
        references.setdefault(_concept_key(path.stem), path)
    return references


def _load_external_scene_references(concept_dir: Path | None) -> dict[str, Path]:
    if concept_dir is None:
        return {}
    concept_dir = Path(concept_dir)
    scene_dir = concept_dir / "scenes"
    if not scene_dir.exists():
        return {}
    return _load_named_image_references(scene_dir, manifest_name="scene_manifest.json", item_key="scene_references", name_key="location")


def _load_external_shot_references(concept_dir: Path | None) -> dict[str, Path]:
    if concept_dir is None:
        return {}
    concept_dir = Path(concept_dir)
    shot_dir = concept_dir / "shot_references"
    if not shot_dir.exists():
        return {}
    references = _load_named_image_references(
        shot_dir,
        manifest_name="shot_reference_manifest.json",
        item_key="shot_references",
        name_key="shot_id",
    )
    generic_manifest = concept_dir / "reference_manifest.json"
    if generic_manifest.exists():
        data = json.loads(generic_manifest.read_text(encoding="utf-8"))
        for item in data.get("shot_references", []):
            shot_id = str(item.get("shot_id") or "").strip()
            path_value = item.get("path")
            if not shot_id or not path_value:
                continue
            path = _resolve_reference_manifest_path(generic_manifest, str(path_value))
            if path.exists() and _is_supported_image(path):
                references[_concept_key(shot_id)] = path
    return references


def _load_named_image_references(
    directory: Path,
    *,
    manifest_name: str,
    item_key: str,
    name_key: str,
) -> dict[str, Path]:
    if not directory.exists():
        return {}
    if not directory.is_dir():
        raise NotADirectoryError(f"Reference path is not a directory: {directory}")

    references: dict[str, Path] = {}
    manifest_path = directory / manifest_name
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in data.get(item_key, []):
            name = str(item.get(name_key) or item.get("name") or item.get("location") or item.get("shot_id") or "").strip()
            path_value = item.get("path")
            if not name or not path_value:
                continue
            path = _resolve_reference_manifest_path(manifest_path, str(path_value))
            if path.exists() and _is_supported_image(path):
                references[_concept_key(name)] = path

    for path in sorted(directory.glob("**/*")):
        if not path.is_file() or not _is_supported_image(path):
            continue
        references.setdefault(_concept_key(path.stem), path)
    return references


def _resolve_reference_manifest_path(manifest_path: Path, path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    parent_candidate = manifest_path.parent / path
    if parent_candidate.exists():
        return parent_candidate
    if path.parts and path.parts[0] == manifest_path.parent.name:
        sibling_candidate = manifest_path.parent.parent / path
        if sibling_candidate.exists():
            return sibling_candidate
    return parent_candidate


def _match_external_character_reference(character: Character, references: dict[str, Path]) -> Path | None:
    if not references:
        return None
    candidate_keys = [_concept_key(character.name), *[_concept_key(alias) for alias in _reference_name_aliases(character.name)]]
    for key in candidate_keys:
        if key in references:
            return references[key]
    for key in candidate_keys:
        for reference_key, path in references.items():
            if key and (key in reference_key or reference_key in key):
                return path
    return None


def _match_external_scene_reference(location: str, references: dict[str, Path]) -> Path | None:
    if not references:
        return None
    key = _concept_key(location)
    if key in references:
        return references[key]
    for reference_key, path in references.items():
        if key and (key in reference_key or reference_key in key):
            return path
    return None


def _match_external_shot_reference(shot: Shot, references: dict[str, Path]) -> Path | None:
    if not references:
        return None
    candidate_keys = [_concept_key(shot.id), _concept_key(shot.title)]
    for key in candidate_keys:
        if key in references:
            return references[key]
    for key in candidate_keys:
        for reference_key, path in references.items():
            if key and (key in reference_key or reference_key in key):
                return path
    return None


def _copy_reference_image(source_path: Path, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        image = Image.open(source_path).convert("RGB")
    except OSError as exc:
        raise RuntimeError(f"Could not open reference image: {source_path}") from exc
    image.save(target_path)
    if target_path.stat().st_size <= 0:
        raise RuntimeError(f"Generated empty copied reference image: {target_path}")


def _reference_name_aliases(name: str) -> list[str]:
    aliases = {
        "老人": ["当铺老板", "老板", "掌柜"],
        "沈梨": ["妹妹"],
        "沈砚": ["哥哥"],
    }
    return aliases.get(name, [])


def _concept_key(value: str) -> str:
    return re.sub(r"[\W_]+", "", value, flags=re.UNICODE).lower()


def _is_supported_image(path: Path) -> bool:
    return path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}


def probe_video_duration(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nw=1:nk=1",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(result.stdout.strip())
