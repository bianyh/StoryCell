# StoryCell

StoryCell is a local-first prototype for adapting novel text into a short TV-drama animatic or vertical manju episode.

The current implementation is organized around the novel-adaptation path:

1. Read a novel text file or inline novel text.
2. Extract a title, character cards, settings, scene beats, source excerpts, and adaptation notes.
3. Convert prose into an episode script and detailed shot list.
4. Generate character, scene, and shot reference assets, then render one clip per shot as a manju animatic, TV animatic, or Hunyuan prompt-driven clip.
5. Generate narration/audio per shot, including an optional Chinese `edge-tts` backend.
6. Write per-shot and final SRT subtitles.
7. Stitch clips and audio into a final MP4.

It supports these video backends:

- `manju`: fast vertical illustrated manju animatic renderer for novel adaptation. It uses source-derived characters, locations, props, dialogue bubbles, panel motion, and writes visual reference assets.
- `tv-animatic`: fast horizontal TV-drama previsualization renderer with cinematic framing and subtitles. It also writes character sheets, scene sheets, and text-free shot references for downstream I2V.
- `hunyuan`: real local text-to-video generation using `/mnt/data_disk/bianyuhan/video_gen/models/HunyuanVideo-1.5-Diffusers-480p_t2v_distilled` by default. This requires the existing `hunyuan15` conda environment and a sufficiently free A100-class GPU.
- `hunyuan-i2v`: real local image-to-video generation using `/mnt/data_disk/bianyuhan/video_gen/models/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled`. It first creates character references under `assets/characters/`, scene geography references under `assets/scenes/`, and text-free shot references under `assets/shot_references/`, then animates the shot references. This is the current best path for keeping novel-derived scenes and characters consistent.
- `storyboard`: old smoke-test renderer for the fixed demo story.

## Novel To Manju

Run the verified novel-adaptation pipeline with the built-in demo novel:

```bash
python -m storycell.cli adapt-novel \
  --output-dir runs/novel_manju_vertical \
  --target-format manju \
  --video-backend manju \
  --audio-backend tone \
  --max-scenes 4 \
  --shots-per-scene 3
```

Verified final output:

```text
runs/novel_manju_vertical/final/final_video.mp4
```

This run adapts the demo novel `《雨巷当铺》` into 4 scenes and 12 shots. The verified output is 720x1280, H.264 video, AAC audio, 24 fps, and about 38.44 seconds.

The pipeline writes:

- `source_novel.txt`: the source novel text.
- `adaptation.json`: title, target format, source text, synopsis, adaptation notes, style bible, character cards, scene list, and shot list.
- `quality_report.json`: automatic checks for missing character screen time, scenes without shots, source-trace gaps, scene-level source coverage, shot-level source coverage, low shot density, and malformed action text. After a successful render, it also records visual reference asset counts, missing asset paths, rendered continuity status counts, source/visual fidelity summaries, audio-delivery readiness, optional semantic-fidelity summaries, regeneration-plan status, and an aggregate `episode_delivery` readiness gate. The default `--quality-policy auto` applies conservative repairs before rendering, including source-derived supplemental shots when too much novel text has not reached renderable shot action/dialogue/prompt fields, and blocks remaining hard errors.
- `episode_script.md`: prose-to-screen episode script.
- `plan.json`: StoryPlan used by the renderer.
- `shots/*.mp4`: per-shot video clips.
- `audio/*.wav`: per-shot generated audio.
- `audio/*.json`: per-shot audio metadata with inferred speaker, selected voice, spoken text, and WAV path.
- `audio_manifest.json`: run-level summary of all generated speech clips.
- `subtitles/*.srt`: per-shot subtitles plus `subtitles/final.srt`.
- `assets/characters/*.png`: text-free character reference sheets with stable silhouettes and color swatches.
- `assets/scenes/*.png`: text-free scene geography references for locations used by the shot list.
- `assets/shot_references/*.png`: text-free per-shot reference frames used by I2V and for visual inspection.
- `assets/reference_manifest.json`: links each shot to its character and scene reference assets. Shot references include content signatures, so semantic plan repairs or shot-plan edits refresh the affected I2V reference images instead of silently reusing stale references.
- `manifest.json`: machine-readable run summary.
- `final/final_video.mp4`: final edited video with audio.
- `final/final_video_subtitled.mp4`: final edited video ready for direct playback with visible subtitles. Animatic renderers already draw dialogue text, so this file is a copy of the rendered final video for those backends; Hunyuan/Hunyuan-I2V videos get `subtitles/final.srt` burned in with FFmpeg.
- `review/shot_review.json`: one review entry per shot, including thumbnail path, first/last rendered frame paths, adjacent shot context, source beat, action, dialogue, characters, camera, and media paths.
- `review/contact_sheet.jpg`: visual contact sheet for checking shot order, source coverage, character lists, and dialogue at a glance.
- `review/continuity_frames/*.jpg`: extracted first and last frames for every muxed shot clip.
- `review/continuity_manifest.json`: one transition entry per adjacent shot pair, linking the previous shot's last frame to the next shot's first frame and listing shared characters, location/time changes, source beats, continuity checks, rendered frame-similarity scores, review status, and recommended action before accepting or regenerating a shot.
- `review/regeneration_plan.json`: concrete repair actions generated from continuity, source-fidelity, visual-fidelity, and optional semantic-fidelity review/warning findings. It includes target shot IDs, issue types, source beats, continuity reasons, reference frame paths, direct-rerender eligibility, plan-repair flags, and ready-to-run `rerender-shots` commands.
- `review/source_fidelity_report.json`: one source-trace check per shot, comparing the novel source beat with the planned action, dialogue, characters, location, subtitle text, and available audio metadata.
- `review/visual_fidelity_report.json`: one visual-reference check per shot, comparing rendered first/middle/last frames against the prepared text-free shot reference image under `assets/shot_references/`.
- `review/semantic_fidelity_report.json`: optional post-render semantic review. With `--backend qwen-vl`, it asks a local Qwen2.5-VL model to inspect each shot's first/middle/last rendered frames and judge whether the visible location, characters, and action match the novel-derived shot plan.
- `review/semantic_quality_loop_report.json`: optional one-command semantic repair loop summary from `adapt-novel --semantic-quality-loop qwen-vl`, including iteration status, repaired/rerendered shot IDs, final semantic counts, and readiness.

Use a custom novel file:

```bash
python -m storycell.cli adapt-novel \
  --input-file path/to/novel.txt \
  --output-dir runs/my_novel_manju \
  --target-format manju \
  --video-backend manju
```

Use inline text:

```bash
python -m storycell.cli adapt-novel \
  --text "这里放一段小说原文。" \
  --output-dir runs/my_inline_novel \
  --target-format manju \
  --video-backend manju
```

Use a convenience profile when you want the common TV/manju settings without repeating every backend, audio, geometry, delivery, and episode-budget flag:

```bash
python -m storycell.cli adapt-novel \
  --profile delivery-tv \
  --input-file path/to/novel.txt \
  --output-dir runs/my_delivery_tv
```

Profiles set `--episode-budget auto`, so StoryCell estimates the first-pass scene count and initial shots per scene from the pasted novel's paragraph and sentence count. A short two-sentence passage may become one scene with two shots, while a longer single-paragraph passage is split into multiple source-ordered scenes before rendering. The later source-coverage repair pass can still add supplemental shots when the first-pass plan misses novel sentences.

Available profiles:

- `smoke-tv`: fast horizontal `tv-animatic`, placeholder `tone` audio, auto episode budget, 848x480, `--delivery-policy warn`.
- `smoke-manju`: fast vertical `manju`, placeholder `tone` audio, auto episode budget, 720x1280, `--delivery-policy warn`.
- `delivery-tv`: horizontal `tv-animatic`, spoken `edge-tts` audio, auto episode budget, 848x480, `--quality-policy auto`, `--delivery-policy fail`.
- `delivery-manju`: vertical `manju`, spoken `edge-tts` audio, auto episode budget, 720x1280, `--quality-policy auto`, `--delivery-policy fail`.

Explicit CLI flags override profile defaults, so you can start from `--profile delivery-tv` and still pass `--audio-backend tone`, `--width`, `--height`, `--max-scenes`, `--shots-per-scene`, `--episode-budget manual`, or any other supported option for a specific experiment. If `--output-dir` is omitted, profiles choose a matching default under `runs/`.

Use `--episode-budget auto` directly with custom backend choices when you do not want a profile:

```bash
python -m storycell.cli adapt-novel \
  --input-file path/to/novel.txt \
  --output-dir runs/my_auto_budget_test \
  --target-format tv \
  --video-backend tv-animatic \
  --audio-backend tone \
  --episode-budget auto
```

Use a non-demo topic smoke test when you want to verify that the rules adapter is following the supplied novel instead of drifting back to the built-in pawnshop story:

```bash
python -m storycell.cli adapt-novel \
  --profile smoke-tv \
  --input-file examples/generic_hospital_emergency.txt \
  --output-dir runs/generic_hospital_adapter_smoke
```

The expected adaptation keeps the declared characters as `林舟`, `陈岚`, and `男孩`, keeps shot locations in the hospital treatment space, and should not introduce `当铺`, `沈砚`, `沈梨`, `黑伞`, `账本`, or `青石巷` unless those terms are present in the input novel.

Additional non-demo smoke tests cover common short-drama/web-novel settings beyond the original pawnshop demo:

```bash
python -m storycell.cli adapt-novel \
  --profile smoke-tv \
  --input-file examples/generic_school_secret.txt \
  --output-dir runs/generic_school_adapter_smoke

python -m storycell.cli adapt-novel \
  --profile smoke-tv \
  --input-file examples/generic_rooftop_suspense.txt \
  --output-dir runs/generic_rooftop_suspense_smoke

python -m storycell.cli adapt-novel \
  --profile smoke-tv \
  --input-file examples/generic_interrogation_dialogue.txt \
  --output-dir runs/generic_interrogation_dialogue_smoke

python -m storycell.cli adapt-novel \
  --profile smoke-tv \
  --input-file examples/generic_kitchen_family_memory.txt \
  --output-dir runs/generic_kitchen_family_memory_smoke

python -m storycell.cli adapt-novel \
  --profile smoke-tv \
  --input-file examples/generic_car_crash_rescue.txt \
  --output-dir runs/generic_car_crash_rescue_smoke

python -m storycell.cli adapt-novel \
  --profile smoke-tv \
  --input-file examples/generic_palace_betrayal.txt \
  --output-dir runs/generic_palace_betrayal_smoke

python -m storycell.cli adapt-novel \
  --profile smoke-tv \
  --input-file examples/generic_boardroom_betrayal.txt \
  --output-dir runs/generic_boardroom_betrayal_smoke

python -m storycell.cli adapt-novel \
  --profile smoke-tv \
  --input-file examples/generic_wedding_reversal.txt \
  --output-dir runs/generic_wedding_reversal_smoke

python -m storycell.cli adapt-novel \
  --profile smoke-tv \
  --input-file examples/generic_courtroom_reversal.txt \
  --output-dir runs/generic_courtroom_reversal_smoke
```

The current fast animatic renderer has explicit layouts for hospital/emergency rooms, police interrogation rooms, courtrooms/court trial spaces, classrooms/school spaces, offices, modern company conference rooms and boardroom spaces, hotel wedding/engagement banquet halls, old-apartment kitchens and dining spaces, homes, city rooftops, city accident intersections, city public spaces, shops/counters, palace/imperial study spaces, and nature/village scenes. It also draws common source-mentioned props such as monitors, medical charts, envelopes, desks, phones, phone-message inserts, elevator doors, first-aid kits, resignation letters, courtroom benches, gavels, witness stands, defendant stands, paternity reports, sealed evidence bags, blood-marked pens, court audio speakers, bailiff restraint action, projection screens, business contracts, pens, USB drives, fund-transfer evidence charts, recording pens, speakers, audio cables, wedding flower walls, red carpets, bouquets, ring boxes, champagne towers, banquet-table spills, medicine bottles, coffee spills, refrigerators, stoves, noodle bowls, soup, food containers, handwritten notes, flashlights, homework notebooks, crashed taxis, traffic lights, engine smoke/fire, fire extinguishers, ambulances, stretchers, imperial edicts, jade seals, poisoned silver cups, palace braziers, swords, folding screens, evidence photos, cups, evidence bags, fingerprints, knives, blood traces, and shadow attackers when those elements are present in the novel-derived shot plan.

Run the generation with automatic VLM semantic review and local repair/rerender passes. This keeps the normal `adapt-novel` flow, then reviews rendered frames with Qwen2.5-VL, writes missing visible story elements back into `plan.json`, rerenders affected shots, and reviews again until the run is ready or the iteration limit is reached:

```bash
CUDA_VISIBLE_DEVICES=2 python -m storycell.cli adapt-novel \
  --input-file examples/rain_alley_pawnshop.txt \
  --output-dir runs/my_novel_semantic_loop \
  --target-format tv \
  --video-backend tv-animatic \
  --audio-backend tone \
  --max-scenes 2 \
  --shots-per-scene 2 \
  --width 424 \
  --height 240 \
  --semantic-quality-loop qwen-vl \
  --semantic-model-id /mnt/data_disk/shiwen/qwen25vl_project/models/Qwen2.5-VL-7B-Instruct \
  --semantic-max-iterations 2
```

When the loop succeeds, `review/semantic_fidelity_report.json.ready` is `true`, `review/regeneration_plan.json.status` is `no_action_needed`, and `quality_report.json.semantic_quality_loop.ready` is `true`. Use `--semantic-loop-policy fail` when you want the command to exit non-zero if any semantic warning remains.

Rerender only the shots that need another pass instead of regenerating the whole episode. The command reads the existing run's `manifest.json`, reuses all unselected per-shot clips, rebuilds the final edit, rewrites review assets, and refreshes rendered-continuity scores:

```bash
python -m storycell.cli rerender-shots \
  --run-dir runs/my_novel_manju \
  --shot-id scene_002_shot_03 \
  --reuse-audio
```

You can also let StoryCell select shots from `review/continuity_manifest.json`. It rerenders the incoming shot for every transition marked `review` or `warning`; use `--transition-scope both` when you want both sides of each bad transition regenerated:

```bash
python -m storycell.cli rerender-shots \
  --run-dir runs/my_novel_manju \
  --from-continuity-review \
  --transition-scope to-shot
```

The same suggestions are written to `review/regeneration_plan.json`, so an automated repair loop can read the plan and execute the provided command instead of parsing the full continuity manifest.

To select directly repairable shots from the combined continuity/source/visual/semantic repair plan, use `--from-all-reports`. This reads `review/regeneration_plan.json`, deduplicates target shot IDs, skips findings marked as requiring shot-plan repair, and rebuilds the final edit after rerendering the selected shots:

```bash
python -m storycell.cli rerender-shots \
  --run-dir runs/my_novel_manju \
  --from-all-reports \
  --reuse-audio
```

When you have already repaired `adaptation.json` or `plan.json` for source-fidelity findings and intentionally want to include those shots in the rerender pass, add `--include-plan-repair-shots`.

For source fidelity, inspect `review/source_fidelity_report.json` and the `quality_report.json.source_fidelity` summary. A shot marked `warning` usually means the shot plan lost source content, quoted dialogue, or a source-mentioned character and should be repaired before rerendering. A shot marked `review` usually means a generated artifact such as subtitles or audio metadata drifted from the plan.

For adaptation coverage before rendering, inspect `quality_report.json.shot_source_coverage_ratio` and `quality_report.json.shot_uncovered_source_units`. This stricter ratio only counts novel sentences that are traced through renderable shot action, dialogue, continuity, or prompts, not sentences that merely appear in scene metadata. In `--quality-policy auto` mode, StoryCell expands under-covered scenes with supplemental source-derived shots, prioritizing quoted dialogue, visible turning points, and key actions such as doors, bells, shadows, ledgers, lamps, sickbeds, exchanges, and final reveals.

For visual fidelity, inspect `review/visual_fidelity_report.json` and `quality_report.json.visual_fidelity`. This report compares generated frames to the text-free shot reference and flags shots that visually drift from the prepared scene/character composition.

For final delivery readiness, inspect `quality_report.json.episode_delivery`. This aggregate gate verifies final artifacts, adaptation quality, shot-level source coverage, reference assets, rendered continuity, source fidelity, visual fidelity, regeneration plan status, spoken-audio delivery, and semantic review when required. Add `--delivery-policy fail` to `adapt-novel` when a command should exit non-zero if the rendered MP4 is only a smoke output, such as a `tone` run without real spoken dialogue.

Run semantic frame review after a render when you want the system to check whether the generated frames actually show the planned story beat, not just whether they resemble a reference image. The metadata backend is a no-inference dry run that writes expected semantic targets and marks the report as not configured:

```bash
python -m storycell.cli semantic-review \
  --run-dir runs/my_novel_manju \
  --backend metadata
```

Use the local Qwen2.5-VL backend for real frame semantics. It reviews first/middle/last frames for each selected shot, writes `review/semantic_fidelity_report.json`, appends `quality_report.json.semantic_fidelity`, and merges semantic `review`/`warning` findings into `review/regeneration_plan.json` so `rerender-shots --from-all-reports` can pick them up:

```bash
python -m storycell.cli semantic-review \
  --run-dir runs/my_novel_manju \
  --backend qwen-vl \
  --model-id /mnt/data_disk/shiwen/qwen25vl_project/models/Qwen2.5-VL-7B-Instruct \
  --device-map auto \
  --max-shots 2
```

Semantic review is intentionally stricter than the raw VLM booleans. If Qwen-VL marks `matches_action: true` but also reports concrete missing story elements such as a wooden door, warm light, a named character, a sickbed, rain, or a pawnshop counter, StoryCell downgrades the shot to `review`. If the expected cast is small but Qwen-VL describes extra visible people, StoryCell downgrades the shot to `warning`. Abstract state cues such as "memory" or "dream" are not enough by themselves to fail a shot when the visible event is otherwise correct.

When the semantic report identifies missing visible story elements, first write those findings back into `plan.json` as explicit per-shot render instructions:

```bash
python -m storycell.cli semantic-repair-plan \
  --run-dir runs/my_novel_manju
```

This writes `review/semantic_plan_repair_report.json`, backs up the original plan to `review/plan_before_semantic_repair.json`, appends a `Semantic repair note for next render` to the affected shot prompts, and records `quality_report.json.semantic_plan_repair`. Use `--dry-run` to inspect the planned edits without modifying `plan.json`.

Then rerender the repaired shots:

```bash
python -m storycell.cli rerender-shots \
  --run-dir runs/my_novel_manju \
  --from-all-reports \
  --reuse-audio
```

Upgrade an existing run from placeholder tone beds to spoken dialogue without rerendering video. This is useful after an expensive Hunyuan/Hunyuan-I2V run: keep the generated clips, regenerate per-shot audio, remux every affected clip, rebuild the final video, refresh review assets, and rewrite `quality_report.json.audio_delivery` plus `quality_report.json.episode_delivery`:

```bash
python -m storycell.cli rebuild-audio \
  --run-dir runs/my_novel_hunyuan_i2v \
  --audio-backend edge-tts \
  --delivery-policy fail
```

Use `--shot-id` one or more times to regenerate only selected shot audio. If no `--shot-id` is provided, StoryCell rebuilds audio for every shot in the run. Video files under `shots/` are reused; when audio changes, the corresponding muxed clips and final video are rebuilt.

Use external concept art when you already have actor photos, AI concept art, generated set designs, or finished keyframes. StoryCell matches character filenames to character names, matches scene filenames to locations, and matches shot-reference filenames to shot ids. Matched assets are copied into the run's `assets/` directory and recorded as `source: external` in `assets/reference_manifest.json`:

```bash
python -m storycell.cli adapt-novel \
  --input-file examples/rain_alley_pawnshop.txt \
  --output-dir runs/my_novel_with_concepts \
  --target-format tv \
  --video-backend tv-animatic \
  --concept-dir path/to/character_concepts \
  --width 854 \
  --height 480
```

Supported image extensions are `.png`, `.jpg`, `.jpeg`, and `.webp`. The simplest layout is:

```text
path/to/concepts/
  沈砚.png
  沈梨.png
  老人.png
  scenes/
    青石巷雨夜当铺门口.png
  shot_references/
    scene_001_shot_01.png
    scene_001_shot_02.png
```

You can also provide `character_manifest.json`, `scenes/scene_manifest.json`, and `shot_references/shot_reference_manifest.json` when filenames cannot match names directly:

```json
{
  "characters": [
    {"name": "沈砚", "path": "shenyan_actor.png"},
    {"name": "沈梨", "path": "shenli_concept.webp"}
  ]
}
```

Characters, scenes, and shots without an external match still get deterministic generated reference sheets, so the pipeline remains runnable. After rendering, `quality_report.json` records `reference_assets.external_character_reference_count`, `reference_assets.external_scene_reference_count`, `reference_assets.external_shot_reference_count`, and `reference_assets.shot_references_using_external_characters` so you can verify whether a run actually used external concepts.

Generate reference prompts, or generate reference images with a local diffusers text-to-image model, before Hunyuan-I2V:

```bash
python -m storycell.cli prepare-references \
  --input-file examples/generic_livestream_reversal.txt \
  --output-dir runs/generic_livestream_refs \
  --target-format tv \
  --style cinematic \
  --reference-backend prompt-only \
  --max-scenes 1 \
  --shots-per-scene 2 \
  --max-shots 2
```

`prompt-only` writes `reference_prompts.json` plus manifest scaffolding. `diffusers` generates characters, scenes, and shot references independently from text prompts. `composite-img2img` is the better default for multi-shot continuity: it generates character and scene references first, composites the same character images into every shot layout, then lightly refines that layout with SDXL img2img. After preparing a reference directory, feed it into I2V with `--concept-dir`.

For faster iteration after the first reference set, reuse the generated character and scene images and only rebuild shot layouts. This keeps the same cast identity while you tune layout, aspect ratio, or `--img2img-strength`:

```bash
python -m storycell.cli prepare-references \
  --input-file examples/generic_livestream_reversal.txt \
  --output-dir runs/generic_livestream_animagine_layout_check \
  --target-format manju \
  --style anime \
  --reference-backend composite-img2img \
  --reuse-reference-dir runs/generic_livestream_animagine_refs \
  --max-scenes 1 \
  --shots-per-scene 2 \
  --max-shots 2 \
  --width 720 \
  --height 1280 \
  --img2img-strength 0
```

With `--img2img-strength 0`, the command does not need to load the SDXL model when every character and scene can be reused. It writes layout-only shot references that are useful for checking composition while GPUs are busy. Raise `--img2img-strength` later, with a model path, to blend the layout into a more finished keyframe.

For a local photoreal SDXL checkpoint, download through the Hugging Face China mirror into the project directory:

```bash
mkdir -p models/image/RealVisXL_V5.0
HF_ENDPOINT=https://hf-mirror.com conda run -n hunyuan15 huggingface-cli download \
  SG161222/RealVisXL_V5.0 RealVisXL_V5.0_fp16.safetensors \
  --local-dir models/image/RealVisXL_V5.0 \
  --local-dir-use-symlinks False
```

Single-file SDXL checkpoints also need a local diffusers config directory. Download the small SDXL base config files through the mirror:

```bash
mkdir -p models/image/sdxl-base-config
HF_ENDPOINT=https://hf-mirror.com conda run -n hunyuan15 huggingface-cli download \
  stabilityai/stable-diffusion-xl-base-1.0 \
  --local-dir models/image/sdxl-base-config \
  --local-dir-use-symlinks False \
  --include model_index.json scheduler/* tokenizer/* tokenizer_2/* \
    text_encoder/config.json text_encoder_2/config.json unet/config.json vae/config.json
```

Then generate a small reference-image smoke set. Use `composite-img2img` for two or more shots so the same generated actor references are carried across shot references:

```bash
CUDA_VISIBLE_DEVICES=2 conda run -n hunyuan15 python -m storycell.cli prepare-references \
  --input-file examples/generic_livestream_reversal.txt \
  --output-dir runs/generic_livestream_realvis_refs \
  --target-format tv \
  --style cinematic \
  --reference-backend composite-img2img \
  --reference-model-file models/image/RealVisXL_V5.0/RealVisXL_V5.0_fp16.safetensors \
  --reference-config-dir models/image/sdxl-base-config \
  --max-scenes 1 \
  --shots-per-scene 2 \
  --max-shots 2 \
  --width 848 \
  --height 480 \
  --steps 12 \
  --img2img-strength 0.24
```

For anime/manju reference frames, download an SDXL anime checkpoint through the same mirror:

```bash
mkdir -p models/image/AnimagineXL-4.0
HF_ENDPOINT=https://hf-mirror.com conda run -n hunyuan15 huggingface-cli download \
  cagliostrolab/animagine-xl-4.0 animagine-xl-4.0-opt.safetensors \
  --local-dir models/image/AnimagineXL-4.0 \
  --local-dir-use-symlinks False
```

Then use `--style anime`:

```bash
CUDA_VISIBLE_DEVICES=2 conda run -n hunyuan15 python -m storycell.cli prepare-references \
  --input-file examples/generic_livestream_reversal.txt \
  --output-dir runs/generic_livestream_animagine_refs \
  --target-format manju \
  --style anime \
  --reference-backend composite-img2img \
  --reference-model-file models/image/AnimagineXL-4.0/animagine-xl-4.0-opt.safetensors \
  --reference-config-dir models/image/sdxl-base-config \
  --max-scenes 1 \
  --shots-per-scene 2 \
  --max-shots 2 \
  --width 720 \
  --height 1280 \
  --steps 18 \
  --img2img-strength 0.24
```

```bash
CUDA_VISIBLE_DEVICES=2 conda run -n hunyuan15 python -m storycell.cli adapt-novel \
  --input-file examples/generic_livestream_reversal.txt \
  --output-dir runs/generic_livestream_hunyuan_i2v_refs \
  --target-format tv \
  --video-backend hunyuan-i2v \
  --i2v-reference-style cinematic \
  --concept-dir runs/generic_livestream_realvis_refs \
  --audio-backend tone \
  --max-scenes 1 \
  --shots-per-scene 2 \
  --max-shots 2 \
  --width 848 \
  --height 480 \
  --num-frames 17 \
  --num-inference-steps 4
```

Use Chinese dialogue audio when `edge-tts` is installed:

```bash
python -m pip install edge-tts

python -m storycell.cli adapt-novel \
  --input-file examples/rain_alley_pawnshop.txt \
  --output-dir runs/novel_tv_edge_tts \
  --target-format tv \
  --video-backend tv-animatic \
  --audio-backend edge-tts \
  --tts-voice zh-CN-XiaoxiaoNeural \
  --tts-rate +5% \
  --max-scenes 1 \
  --shots-per-scene 2 \
  --width 854 \
  --height 480
```

The `edge-tts` backend writes 24 kHz mono WAV files under `audio/`, then the editor muxes them into the final MP4. It requires network access to the Edge TTS service. If synthesized speech is longer than the planned shot duration, StoryCell records the raw speech duration, extends the per-shot audio/video/subtitle duration for that clip, and avoids trimming the spoken line. The run also writes `subtitles/final.srt`, creates `final/final_video_subtitled.mp4`, and records the audio backend, audio manifest path, subtitle path, and subtitled video path in `manifest.json`.

For a more drama-like result, `edge-tts` automatically assigns different voices to narration and character dialogue:

- Narration such as `旁白：...` uses the selected/default narrator voice.
- Elderly or shopkeeper roles such as `老人` use `zh-CN-YunyangNeural`.
- Young female roles such as `沈梨` use `zh-CN-XiaoyiNeural`.
- Other named character dialogue defaults to `zh-CN-YunxiNeural`.

Each WAV has a sidecar JSON file, and the run writes `audio_manifest.json`, so you can verify the inferred speaker, selected voice, raw speech duration, recommended clip duration, and duration-adjustment flag for every shot. After rendering, `quality_report.json.audio_delivery` summarizes whether the run has real spoken audio. `tone` runs are marked not ready because they only contain placeholder tone beds; `edge-tts` runs are ready when every planned shot has matching spoken audio metadata and an existing WAV file.

Shot plans include an explicit `speaker` field. The adapter fills it from quoted dialogue and source context, then the renderer, SRT writer, TTS backend, audio metadata, episode script, and review assets all use the same field. This avoids guessing whether a line belongs to narration, the shopkeeper, the protagonist, or another character. Phone-message and voice-message beats can keep the receiver on screen while treating the sender as an offscreen speaker.

Shot plans also carry source-derived `location` and `time_of_day` values. These are inferred at the individual shot/beat level, so a flashback can use a memory-space scene reference while the next shot returns to the pawnshop door instead of inheriting one broad scene location.

The fast `manju` and `tv-animatic` renderers use those shot-level fields to draw distinct visual staging cues for recurring novel locations such as rainy pawnshop entrances, pawnshop counters, exterior doorways, old-apartment kitchens, phone-message reaction inserts, kitchen-table prop inserts, accident intersections, crashed-car rescues, imperial-study betrayals, and sickbed or family-memory spaces. These staging cues also become the text-free shot references used by `hunyuan-i2v`.

## Novel To TV Animatic

Run a horizontal TV-drama previsualization:

```bash
python -m storycell.cli adapt-novel \
  --output-dir runs/novel_tv_animatic_smoke \
  --target-format tv \
  --video-backend tv-animatic \
  --audio-backend tone \
  --max-scenes 2 \
  --shots-per-scene 2 \
  --width 854 \
  --height 480
```

Use the optional local LLM planner instead of the rules planner:

```bash
python -m storycell.cli adapt-novel \
  --input-file examples/rain_alley_pawnshop.txt \
  --output-dir runs/novel_llm_quality_smoke \
  --target-format tv \
  --planner-backend llm \
  --planner-model /mnt/data_disk/bianyuhan/Classical/.models/qwen2.5-0.5b-instruct \
  --video-backend tv-animatic \
  --audio-backend tone \
  --max-scenes 2 \
  --shots-per-scene 2 \
  --width 854 \
  --height 480
```

The 0.5B planner is useful as a cheap smoke test, but it misses plot and character details. For the current best local planner quality, use the tested Qwen2.5-7B model on an available GPU:

```bash
CUDA_VISIBLE_DEVICES=1 python -m storycell.cli adapt-novel \
  --input-file examples/rain_alley_pawnshop.txt \
  --output-dir runs/novel_qwen7b_tv_animatic \
  --target-format tv \
  --planner-backend llm \
  --planner-model /mnt/data_disk/bianyuhan/CCL/Qwen2.5-7B \
  --planner-device cuda \
  --video-backend tv-animatic \
  --audio-backend tone \
  --max-scenes 4 \
  --shots-per-scene 3 \
  --width 854 \
  --height 480
```

The LLM output is normalized into StoryCell's schema, then completed with rules if it omits characters or underspecifies shots. The run writes `quality_report.json`; for example, the 0.5B smoke test correctly flags when a declared character is missing from the generated shot character lists. Use `--strict-llm` when you want malformed LLM output to fail instead of falling back to rules.

Quality policy options:

- `--quality-policy auto`: default. Apply conservative coverage/density repairs before rendering, then block remaining error-level issues.
- `--quality-policy warn`: write the quality report but never block rendering.
- `--quality-policy fail`: block rendering if any quality issue remains, including warnings such as low shot density.

## Real Hunyuan Smoke Run

The novel adaptation plan can be sent to local HunyuanVideo. For consistency, prefer I2V first because it uses a generated reference image for each shot.

Verified I2V smoke command:

```bash
CUDA_VISIBLE_DEVICES=1 conda run -n hunyuan15 python -m storycell.cli adapt-novel \
  --input-file examples/rain_alley_pawnshop.txt \
  --output-dir runs/novel_hunyuan_i2v_smoke \
  --target-format tv \
  --video-backend hunyuan-i2v \
  --audio-backend tone \
  --max-scenes 1 \
  --shots-per-scene 1 \
  --max-shots 1 \
  --width 848 \
  --height 480 \
  --num-frames 17 \
  --num-inference-steps 4 \
  --fps 24
```

Verified output:

```text
runs/novel_hunyuan_i2v_smoke/final/final_video.mp4
```

It contains H.264 video, AAC audio, 848x480 resolution, 24 fps, and one Hunyuan I2V clip. The run also writes:

```text
runs/novel_hunyuan_i2v_smoke/assets/characters/*.png
runs/novel_hunyuan_i2v_smoke/assets/scenes/*.png
runs/novel_hunyuan_i2v_smoke/assets/shot_references/scene_001_shot_01.png
runs/novel_hunyuan_i2v_smoke/assets/reference_manifest.json
```

Verified Qwen2.5-7B planner plus Hunyuan I2V integrated smoke command:

```bash
CUDA_VISIBLE_DEVICES=1 conda run -n hunyuan15 python -m storycell.cli adapt-novel \
  --input-file examples/rain_alley_pawnshop.txt \
  --output-dir runs/novel_qwen7b_hunyuan_i2v_smoke \
  --target-format tv \
  --planner-backend llm \
  --planner-model /mnt/data_disk/bianyuhan/CCL/Qwen2.5-7B \
  --planner-device cuda \
  --video-backend hunyuan-i2v \
  --audio-backend tone \
  --max-scenes 1 \
  --shots-per-scene 1 \
  --max-shots 1 \
  --width 848 \
  --height 480 \
  --num-frames 17 \
  --num-inference-steps 4 \
  --fps 24
```

Verified output:

```text
runs/novel_qwen7b_hunyuan_i2v_smoke/final/final_video.mp4
```

This integrated run produced an H.264/AAC MP4 at 848x480, 24 fps, 17 frames, about 0.77 seconds. It also writes clean text-free character, scene, and shot references under `assets/`. Because this smoke run intentionally uses `--max-shots 1`, its quality report may retain a low-shot-density warning; remove `--max-shots 1` for a fuller adaptation.

I2V shot references are content-aware. `assets/reference_manifest.json` records a `reference_signature` for each `assets/shot_references/*.png`; when `plan.json` changes after semantic repair or manual shot-plan edits, only references whose shot content changed are regenerated during the next render/rerender. `quality_report.json.reference_assets.signature_ready` should be `true` before treating I2V references as current.

When `--semantic-quality-loop qwen-vl` is used with `hunyuan` or `hunyuan-i2v`, StoryCell releases the loaded Hunyuan pipeline before loading Qwen-VL for semantic review, then reloads the video backend only if a later repair iteration needs rerendering. This avoids keeping the video generator and VLM resident on the same GPU at the same time.

Verified Hunyuan-I2V plus semantic-review smoke:

```bash
CUDA_VISIBLE_DEVICES=2 conda run -n hunyuan15 python -m storycell.cli adapt-novel \
  --input-file examples/rain_alley_pawnshop.txt \
  --output-dir runs/hunyuan_i2v_semantic_loop_smoke \
  --target-format tv \
  --video-backend hunyuan-i2v \
  --audio-backend tone \
  --max-scenes 1 \
  --shots-per-scene 1 \
  --max-shots 1 \
  --width 848 \
  --height 480 \
  --num-frames 17 \
  --num-inference-steps 4 \
  --fps 24 \
  --semantic-quality-loop qwen-vl \
  --semantic-max-iterations 0 \
  --semantic-loop-policy warn
```

This produced a real Hunyuan-I2V MP4 at 848x480, 24 fps, about 0.71 seconds, and successfully loaded Qwen-VL inside the same `hunyuan15` runtime. The strict semantic review later marked the shot as `warning` because the real generated frame kept the pawnshop/rain but missed the wooden door, warm light, and stone alley, and introduced extra visible people. That is expected evidence that the real-video path is not production-ready yet; it also proves the semantic gate now catches this drift instead of incorrectly accepting it.

If a longer I2V clip hits GPU memory pressure, add:

```bash
--sequential-cpu-offload
```

The old T2V path is still available. Keep the first run short:

```bash
CUDA_VISIBLE_DEVICES=2 conda run -n hunyuan15 python -m storycell.cli adapt-novel \
  --output-dir runs/novel_hunyuan_smoke \
  --target-format tv \
  --video-backend hunyuan \
  --max-shots 1 \
  --num-frames 49 \
  --num-inference-steps 8 \
  --fps 24
```

This keeps the first smoke run short. Existing local evidence under `/mnt/data_disk/bianyuhan/video_gen/outputs` shows a 49-frame distilled HunyuanVideo run took about 86-112 seconds per shot on an A100 with CPU offload.

For longer outputs, remove `--max-shots 1`. The pipeline generates clips shot by shot and concatenates them, which is how it avoids relying on one long video generation call.

## Why Shot-by-Shot

Most local video generation models cannot reliably generate long coherent drama videos in one pass. StoryCell therefore keeps consistency at the planning layer:

- A global `style_bible` is injected into every prompt.
- A global `character_bible` repeats stable identity, costume, and behavior details.
- Character reference sheets, scene geography sheets, and shot reference frames are written under `assets/` and linked in `assets/reference_manifest.json`.
- Each shot prompt includes previous/next continuity notes where relevant.
- After rendering, first/last frames for every shot are written under `review/continuity_frames/`; adjacent shot transitions are scored in `review/continuity_manifest.json`, and the summarized status counts are appended to `quality_report.json`.
- Source, visual, and transition review findings are combined into `review/regeneration_plan.json`; `rerender-shots --from-all-reports` can execute the directly rerenderable part of that plan without regenerating the whole episode.
- Optional `semantic-review --backend qwen-vl` adds a vision-language check over rendered frames and merges semantic shot mismatches into the same regeneration plan.
- The final editor concatenates clips after trimming/padding audio to match shot durations.

For stronger character consistency in real generated footage, the next step is replacing the deterministic programmatic character sheets with generated or photographed concept-art sheets and feeding those references into a stronger I2V/control pipeline.

## Audio

The current runnable audio backends are:

- `flite` narration when available in FFmpeg.
- `edge-tts` Chinese/English neural TTS when the optional `edge-tts` package and network service are available.
- A deterministic tone fallback when narration synthesis is unavailable.

`edge-tts` is useful for getting real spoken Chinese dialogue into smoke runs quickly. For production-quality local Chinese/English dialogue, the recommended local model family is CosyVoice/CosyVoice2 from FunAudioLLM. It is a practical choice because it is designed for local inference, supports Chinese and English, and offers zero-shot/cross-lingual voice cloning workflows. ChatTTS is useful for conversational Chinese speech experiments but is less suitable as the default project backend because of more restrictive licensing and weaker production deployment fit. Kokoro is lightweight and fast, but the local Chinese voice/control story is less compelling than CosyVoice for this project.

Sources used for the audio recommendation:

- CosyVoice GitHub README: https://github.com/FunAudioLLM/CosyVoice
- ChatTTS GitHub README/license: https://github.com/2noise/ChatTTS
- Kokoro-82M ONNX model card: https://huggingface.co/onnx-community/Kokoro-82M-ONNX

## Project Layout

```text
storycell/
  cli.py              Command line entry point.
  pipeline.py         End-to-end orchestration.
  novel_adapter.py    Novel extraction and prose-to-screen adaptation.
  planner.py          Script and shot planning.
  video_backends.py   Manju, TV animatic, storyboard, and Hunyuan video generation.
  audio_backends.py   FFmpeg/flite, optional edge-tts, and tone audio backends.
  editor.py           Clip concatenation, audio muxing, and SRT subtitle writing.
  shot_context.py     Previous/next shot context shared by prompts and review manifests.
  models.py           Dataclasses and JSON helpers.
```

## Development Checks

```bash
python -m compileall storycell
python -m storycell.cli adapt-novel --output-dir runs/novel_manju_vertical --video-backend manju
```
