"""Validation rules for laptop storage configurations."""

from __future__ import annotations

import math

STORAGE_TYPE_SSD = "SSD/Flash"
STORAGE_TYPE_HDD = "HDD/Hybrid"
STORAGE_TYPE_HYBRID = "SSD + HDD"
STORAGE_TYPES = (STORAGE_TYPE_HDD, STORAGE_TYPE_HYBRID, STORAGE_TYPE_SSD)


def validate_storage_configuration(
    storage_type: str,
    storage_capacity_gb: float,
    ssd_capacity_gb: float,
    hdd_capacity_gb: float,
) -> None:
    """Validate storage type, component capacities, and total capacity."""
    if storage_type not in STORAGE_TYPES:
        raise ValueError(f"Unbekannter Speichertyp: {storage_type!r}")

    capacities = {
        "storage_capacity_gb": storage_capacity_gb,
        "ssd_capacity_gb": ssd_capacity_gb,
        "hdd_capacity_gb": hdd_capacity_gb,
    }
    negative = [name for name, value in capacities.items() if value < 0]
    if negative:
        raise ValueError(f"Kapazitäten dürfen nicht negativ sein: {', '.join(negative)}")

    has_ssd = ssd_capacity_gb > 0
    has_hdd = hdd_capacity_gb > 0
    expected_presence = {
        STORAGE_TYPE_SSD: (True, False),
        STORAGE_TYPE_HDD: (False, True),
        STORAGE_TYPE_HYBRID: (True, True),
    }[storage_type]
    if (has_ssd, has_hdd) != expected_presence:
        raise ValueError(f"Speichertyp {storage_type!r} passt nicht zu den SSD/HDD-Kapazitäten.")

    if not math.isclose(
        storage_capacity_gb,
        ssd_capacity_gb + hdd_capacity_gb,
        rel_tol=1e-9,
        abs_tol=1e-6,
    ):
        raise ValueError(
            "storage_capacity_gb muss der Summe aus SSD- und HDD-Kapazität entsprechen."
        )
