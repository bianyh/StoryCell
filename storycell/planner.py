from __future__ import annotations

import re
from textwrap import dedent

from .models import Character, Shot, StoryPlan, StyleBible


DEFAULT_NEGATIVE_PROMPT = (
    "low quality, inconsistent character identity, changing wardrobe, extra people, "
    "text watermark, logo, subtitles burned into image, distorted face, deformed hands, "
    "shaky camera, abrupt scene change, harsh flicker, overexposed, underexposed"
)


def build_demo_script() -> str:
    """Return a compact original short drama script for pipeline validation."""
    return dedent(
        """
        Title: The Last Warm Light

        A young repair engineer, Lin, returns to a small rooftop greenhouse after a citywide blackout.
        Her late mentor's tiny solar beacon is still mounted above the plants, but its battery is failing.
        Lin records one last diagnostic message, then notices a child in the opposite building using a mirror
        to send a weak signal through the dark. Lin chooses to reroute the beacon's last charge outward instead
        of preserving the greenhouse. The beacon answers the child with a warm pulse. The plants fall into shadow,
        but windows across the block begin to blink back one by one.
        """
    ).strip()


def plan_story(script_or_direction: str | None = None) -> StoryPlan:
    script = (script_or_direction or build_demo_script()).strip()

    style = StyleBible(
        visual_style=(
            "near-future intimate realism, quiet short-drama tone, grounded production design, "
            "slightly cinematic but not glossy"
        ),
        color_palette=(
            "deep charcoal city shadows, soft amber practical light, muted green plants, "
            "occasional cool blue reflections from distant windows"
        ),
        lighting=(
            "low-key blackout ambience with one warm solar beacon as the hero light; "
            "faces remain readable and natural"
        ),
        camera=(
            "locked-off or very slow push-in shots, stable tripod feel, shallow depth of field, "
            "no frantic movement"
        ),
        consistency_rules=[
            "Lin always wears the same faded olive work jacket, gray hoodie, and small brass voltmeter pendant.",
            "The rooftop greenhouse always contains fogged glass panels, basil trays, hanging wires, and one amber beacon.",
            "Keep the same realistic near-future visual style across every shot.",
            "No extra named characters appear on camera; the child is only seen as a distant silhouette or reflected signal.",
        ],
    )

    characters = [
        Character(
            name="Lin",
            age="late 20s",
            appearance=(
                "East Asian woman with a calm oval face, short black hair tucked behind one ear, "
                "tired attentive eyes, no heavy makeup"
            ),
            wardrobe="faded olive work jacket over a gray hoodie, dark utility trousers, small brass voltmeter pendant",
            behavior="precise, restrained, emotionally guarded until the final decision",
            voice="warm low female voice, quiet and close to the microphone",
        ),
        Character(
            name="Opposite child",
            age="about 8",
            appearance="only a small distant silhouette in an apartment window, never shown in close-up",
            wardrobe="indistinct pajama outline in the dark window",
            behavior="patiently flashes a mirror signal toward the rooftop",
            voice="no direct dialogue",
        ),
    ]

    prompt_prefix = (
        "Near-future intimate realist short drama. Same character identity and wardrobe every time: "
        "Lin is an East Asian woman in her late 20s with short black hair, wearing a faded olive work jacket, "
        "gray hoodie, dark utility trousers, and a small brass voltmeter pendant. Rooftop greenhouse during a city blackout, "
        "fogged glass, basil trays, hanging wires, one small amber solar beacon. Cinematic but grounded, stable camera, "
        "soft amber practical light, muted green plants, deep charcoal city shadows. "
    )

    demo_shots = [
        Shot(
            id="shot_001",
            title="Return to the Greenhouse",
            duration_seconds=3.0,
            location="rooftop greenhouse entrance at night",
            characters=["Lin"],
            action=(
                "Lin slides open the greenhouse door and steps into the dark, holding a small repair lamp low. "
                "Dust and plant mist catch the amber light."
            ),
            dialogue="Lin whispers: Power's gone everywhere. Let's see what you saved.",
            camera="wide locked-off shot from inside the greenhouse, Lin enters from frame left, slow push-in feeling",
            mood="quiet tension and responsibility",
            continuity="Introduces the greenhouse, Lin's outfit, and the amber beacon as the only warm light.",
            prompt=(
                prompt_prefix
                +
                "Wide shot from inside the greenhouse as Lin opens the door and enters with a low repair lamp. "
                "The amber lamp reveals fogged glass, basil trays, and hanging wires. Her expression is focused and tired. "
                "No text, no subtitles, no camera shake."
            ),
            negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        ),
        Shot(
            id="shot_002",
            title="Failing Beacon",
            duration_seconds=3.0,
            location="workbench below the solar beacon",
            characters=["Lin"],
            action=(
                "Lin kneels beside the beacon battery, clips two leads to a corroded terminal, and watches the meter drop."
            ),
            dialogue="Lin: Battery at two percent. You waited longer than I did.",
            camera="medium close-up over Lin's shoulder, meter and amber beacon visible in the same frame",
            mood="intimate grief, technical concentration",
            continuity="The brass pendant, meter leads, and beacon glow reinforce the same prop language.",
            prompt=(
                prompt_prefix
                +
                "Medium close-up over Lin's shoulder as she clips test leads onto a small failing solar beacon battery. "
                "A tiny voltmeter drops near zero. Her brass pendant catches the same amber light. "
                "She remains still and concentrated, realistic hands, no speaking mouth exaggeration."
            ),
            negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        ),
        Shot(
            id="shot_003",
            title="Signal Across the Dark",
            duration_seconds=3.0,
            location="greenhouse window facing opposite apartment block",
            characters=["Lin", "Opposite child"],
            action=(
                "A weak mirror flash appears from a dark window across the block. Lin looks up, surprised but contained."
            ),
            dialogue="Lin: Someone's answering.",
            camera="close-up on Lin's face, rack focus to the distant blinking window behind her reflection",
            mood="discovery and fragile hope",
            continuity="The city remains blacked out; the child's presence is only a small reflected pulse.",
            prompt=(
                prompt_prefix
                +
                "Close-up of Lin's face reflected in greenhouse glass. Behind the reflection, a distant apartment window sends "
                "a tiny mirror flash through the blackout. Lin's eyes lift with restrained surprise. "
                "Keep the child only as a distant silhouette and light pulse, no new close-up character."
            ),
            negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        ),
        Shot(
            id="shot_004",
            title="Reroute",
            duration_seconds=3.0,
            location="greenhouse workbench and beacon control box",
            characters=["Lin"],
            action=(
                "Lin hesitates, then moves the final cable from the greenhouse battery bus to the beacon transmitter."
            ),
            dialogue="Lin: Not for the plants. For the windows.",
            camera="tight insert on Lin's hands and control box, then tilt just enough to catch her determined face",
            mood="choice, sacrifice, resolve",
            continuity="The same olive sleeve, gray cuff, brass pendant, and amber beacon remain visible.",
            prompt=(
                prompt_prefix
                +
                "Tight insert of Lin's hands moving one final cable inside a compact beacon control box. "
                "The greenhouse lights dim while the amber transmitter warms. Tilt slightly to reveal her determined face, "
                "same outfit and pendant, controlled emotion."
            ),
            negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        ),
        Shot(
            id="shot_005",
            title="The Block Answers",
            duration_seconds=4.0,
            location="rooftop greenhouse looking over the apartment block",
            characters=["Lin", "Opposite child"],
            action=(
                "The beacon pulses outward. The greenhouse plants fall into shadow, but windows across the block blink back."
            ),
            dialogue="Lin, almost smiling: I see you.",
            camera="wide exterior-facing shot from behind Lin, beacon foreground, apartment windows lighting one by one",
            mood="earned hope, quiet release",
            continuity="Final shot keeps Lin silhouetted in the same jacket while the amber signal spreads to cool blue windows.",
            prompt=(
                prompt_prefix
                +
                "Wide shot from behind Lin as the small amber beacon pulses from the rooftop greenhouse toward the dark apartment block. "
                "The plants inside fall into shadow, but windows across the building blink back one by one in cool blue-white points. "
                "Lin is a steady silhouette in the same olive jacket, quiet hopeful ending, no text."
            ),
            negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        ),
    ]

    shots = demo_shots if script == build_demo_script() else _plan_custom_shots(script, prompt_prefix)

    return StoryPlan(
        title="The Last Warm Light",
        logline=(
            "During a blackout, a repair engineer sacrifices her mentor's greenhouse beacon "
            "to answer a child's signal across the dark."
        ),
        script=script,
        style_bible=style,
        characters=characters,
        shots=shots,
    )


def _plan_custom_shots(script: str, prompt_prefix: str) -> list[Shot]:
    """Rule-based fallback planner for user directions/scripts.

    This is intentionally conservative: it creates usable shot prompts without
    inventing a full LLM dependency. A future planner can replace this with a
    local LLM while preserving the StoryPlan schema.
    """
    sentences = _split_script_units(script)
    if not sentences:
        sentences = ["Lin returns to the rooftop greenhouse during a blackout."]
    selected = _compress_to_shot_units(sentences, max_shots=5)
    if len(selected) < 3:
        selected = selected + [
            "Lin notices a fragile signal across the dark city.",
            "Lin makes a quiet decision that changes where the final light goes.",
            "The city answers with small lights in distant windows.",
        ][: 3 - len(selected)]

    cameras = [
        "wide establishing shot with stable tripod framing",
        "medium close-up focused on hands, props, and face",
        "close-up through greenhouse glass with a distant city reflection",
        "tight insert on the decisive action, then a subtle reveal of Lin's face",
        "wide ending shot from behind Lin toward the apartment block",
    ]
    moods = [
        "setup and atmosphere",
        "technical focus and private grief",
        "discovery and fragile hope",
        "choice and resolve",
        "quiet release",
    ]
    titles = [
        "Arrival",
        "Diagnosis",
        "Signal",
        "Decision",
        "Answer",
    ]

    shots: list[Shot] = []
    for index, unit in enumerate(selected, start=1):
        duration = 4.0 if index == len(selected) else 3.0
        dialogue = _dialogue_for_unit(unit, index, len(selected))
        action = _sentence_to_action(unit)
        prompt = (
            prompt_prefix
            + f"{cameras[index - 1]}. {action} Lin remains the same character in the same outfit. "
            "Use the same rooftop greenhouse, amber beacon, plants, wires, and blackout city continuity. "
            "No text, no watermark, no sudden character changes."
        )
        shots.append(
            Shot(
                id=f"shot_{index:03d}",
                title=titles[index - 1],
                duration_seconds=duration,
                location="rooftop greenhouse during a city blackout",
                characters=["Lin"] if index < len(selected) else ["Lin", "Opposite child"],
                action=action,
                dialogue=dialogue,
                camera=cameras[index - 1],
                mood=moods[index - 1],
                continuity="Preserve Lin's identity, wardrobe, greenhouse layout, amber beacon, and blackout city palette.",
                prompt=prompt,
                negative_prompt=DEFAULT_NEGATIVE_PROMPT,
            )
        )
    return shots


def _split_script_units(script: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", script).strip()
    normalized = re.sub(r"^title\s*:\s*[^.。!?！？]+", "", normalized, flags=re.IGNORECASE).strip()
    parts = re.split(r"(?<=[.!?。！？])\s*", normalized)
    return [part.strip(" -") for part in parts if len(part.strip(" -")) >= 8]


def _compress_to_shot_units(sentences: list[str], max_shots: int) -> list[str]:
    if len(sentences) <= max_shots:
        return sentences
    keep_indexes = sorted(
        {
            0,
            len(sentences) // 4,
            len(sentences) // 2,
            (len(sentences) * 3) // 4,
            len(sentences) - 1,
        }
    )
    return [sentences[index] for index in keep_indexes[:max_shots]]


def _sentence_to_action(sentence: str) -> str:
    cleaned = sentence.strip()
    if cleaned.endswith((".", "!", "?", "。", "！", "？")):
        cleaned = cleaned[:-1]
    return f"Visualize this beat clearly: {cleaned}."


def _dialogue_for_unit(unit: str, index: int, total: int) -> str:
    if index == 1:
        return "Lin whispers: We still have one light."
    if index == total:
        return "Lin, almost smiling: I see you."
    keywords = unit.lower()
    if "signal" in keywords or "mirror" in keywords or "answer" in keywords:
        return "Lin: Someone's answering."
    if "battery" in keywords or "power" in keywords or "charge" in keywords:
        return "Lin: Battery is almost gone."
    return "Lin: Hold steady."
