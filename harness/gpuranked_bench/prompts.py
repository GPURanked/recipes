"""Versioned natural-language workloads shared by the public speed and retrieval tests."""

from functools import lru_cache
import random


DECODE_PROMPTS = {
    "prose": (
        "Write a field guide for a new greenhouse caretaker on a cold coast. Explain how "
        "condensation, irrigation and airflow interact overnight. Give concrete observations "
        "and specific adjustments for three different mornings. Aim for 400 words of prose."
    ),
    "code": (
        "Write a standalone Python module that merges several iterators of timestamped weather "
        "observations into chronological order, keeping memory proportional to the number of "
        "iterators. Include type annotations, a docstring and three executable test examples."
    ),
    "structured_json": (
        'Design a seven-day meal plan for a hiking party. Return one JSON object with a "days" '
        "array. For each day give a breakfast, lunch, dinner, ingredient quantities, cooking "
        "time, and a short explanation of how to pack the food. Vary the ingredients each day."
    ),
    "reasoning": (
        "Two coastal villages share a ferry. The west dock dries at low tide, the east dock "
        "has a narrow turning basin, and a clinic needs dependable access every morning. "
        "Reason through how to select a timetable, how to test it with a month of tide records, "
        "and how the conclusion changes if freight loading takes twice as long. Explain each step."
    ),
}

_SITES = ("north quay", "orchard path", "cedar ridge", "west terrace", "upper mill",
          "river bend", "salt meadow", "old boatyard", "stone pier", "south inlet")
_ITEMS = ("canvas shelter", "survey marker", "spare lantern", "water gauge", "sample crate",
          "weather screen", "timber gate", "drain cover", "signal lamp", "field notebook")
_CREWS = ("night watch", "survey party", "dock crew", "field team", "relief shift", "garden staff")
_WEATHER = ("low cloud", "clearing skies", "heavy mist", "a rising tide", "light rain", "a warm wind")
_SENTENCES = (
    "At the {site}, the {crew} inspected the {item} before {weather} changed the schedule.",
    "With {weather} forecast, the {crew} moved the {item} away from the {site}.",
    "The report from the {site} mentioned {weather}. The {crew} kept the {item} in service.",
    "During {weather}, the {crew} visited the {site} to record the condition of the {item}.",
    "A note beside the {item} sent the {crew} to the {site} after the first sign of {weather}.",
)


@lru_cache(maxsize=12)
def filler_text(chars: int) -> str:
    """A deterministic field journal. Character count is a sizing input, never a token count."""
    rng = random.Random(6172026)
    parts = []
    length = 0
    while length < chars:
        line = rng.choice(_SENTENCES).format(
            site=rng.choice(_SITES), item=rng.choice(_ITEMS),
            crew=rng.choice(_CREWS), weather=rng.choice(_WEATHER),
        ) + "\n"
        parts.append(line)
        length += len(line)
    return "".join(parts)[:chars]


def prefill_prompt(chars: int) -> str:
    return "Read this field journal.\n" + filler_text(chars) + "\nAnswer with the single word Yes."
