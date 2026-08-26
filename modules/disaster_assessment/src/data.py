"""Versioned label identities for disaster assessment."""

HAZARD_TAXONOMY_ID = "starvision-disaster-hazards-v1"
DAMAGE_LABEL_MAP_ID = "xbd-building-damage-5class-v1"

HAZARD_LABELS = (
    "flood",
    "wildfire",
    "earthquake",
    "storm",
    "volcanic_eruption",
    "tsunami",
    "no_material_disaster_change",
    "other_or_unknown",
)

DAMAGE_LABELS = (
    "background",
    "no_visible_damage",
    "minor_damage",
    "major_damage",
    "destroyed",
)

__all__ = [
    "DAMAGE_LABEL_MAP_ID",
    "DAMAGE_LABELS",
    "HAZARD_LABELS",
    "HAZARD_TAXONOMY_ID",
]
