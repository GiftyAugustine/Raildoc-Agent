"""Deterministic railway-engineering calculators exposed to the agent as tools.

LLMs are unreliable at arithmetic, so the agent must never compute these
values itself. It retrieves the *limits* from the documents and passes them to
these functions. This "retrieve, then calculate" chain is the core of a
domain-specific agent.

Physics (standard gauge 1435 mm): the cant that exactly balances centrifugal
acceleration at speed V [km/h] on radius R [m] is

    E_eq = 11.8 * V^2 / R     [mm]

where 11.8 ≈ 1500 mm / (3.6^2 * 9.81) and 1500 mm is the distance between the
rail centres. Cant deficiency is the part of E_eq that is not provided by the
applied cant: I = E_eq - E_applied.
"""

from __future__ import annotations

import math

C_STANDARD_GAUGE = 11.8


def _positive(**values: float) -> None:
    for name, v in values.items():
        if v is None or v <= 0:
            raise ValueError(f"{name} must be a positive number, got {v!r}")


def equilibrium_cant(speed_kmh: float, radius_m: float) -> float:
    """Equilibrium cant in mm for a speed (km/h) and curve radius (m)."""
    _positive(speed_kmh=speed_kmh, radius_m=radius_m)
    return C_STANDARD_GAUGE * speed_kmh**2 / radius_m


def cant_deficiency(speed_kmh: float, radius_m: float, applied_cant_mm: float) -> float:
    """Cant deficiency in mm (positive = train runs faster than equilibrium)."""
    return equilibrium_cant(speed_kmh, radius_m) - applied_cant_mm


def min_curve_radius(speed_kmh: float, max_cant_mm: float, max_deficiency_mm: float) -> float:
    """Smallest radius (m) that keeps cant + deficiency within their limits."""
    _positive(speed_kmh=speed_kmh, max_cant_mm=max_cant_mm, max_deficiency_mm=max_deficiency_mm)
    return C_STANDARD_GAUGE * speed_kmh**2 / (max_cant_mm + max_deficiency_mm)


def max_speed(radius_m: float, applied_cant_mm: float, max_deficiency_mm: float) -> float:
    """Highest permissible speed (km/h) on a curve, limited by cant deficiency."""
    _positive(radius_m=radius_m, max_deficiency_mm=max_deficiency_mm)
    return math.sqrt((applied_cant_mm + max_deficiency_mm) * radius_m / C_STANDARD_GAUGE)


def check_curve(
    speed_kmh: float, radius_m: float, applied_cant_mm: float, max_cant_mm: float, max_deficiency_mm: float
) -> dict:
    """Check a curve design against cant and cant-deficiency limits."""
    e_eq = equilibrium_cant(speed_kmh, radius_m)
    deficiency = e_eq - applied_cant_mm
    cant_ok = applied_cant_mm <= max_cant_mm
    deficiency_ok = deficiency <= max_deficiency_mm
    return {
        "equilibrium_cant_mm": round(e_eq, 1),
        "cant_deficiency_mm": round(deficiency, 1),
        "applied_cant_ok": cant_ok,
        "cant_deficiency_ok": deficiency_ok,
        "passes": cant_ok and deficiency_ok,
        "max_speed_for_this_curve_kmh": round(max_speed(radius_m, applied_cant_mm, max_deficiency_mm), 1),
        "min_radius_for_this_speed_m": round(min_curve_radius(speed_kmh, max_cant_mm, max_deficiency_mm), 1),
    }


def gradient_check(rise_m: float, length_m: float, max_gradient_permille: float) -> dict:
    """Gradient in per mille (‰) of a section and whether it is within the limit."""
    _positive(length_m=length_m, max_gradient_permille=max_gradient_permille)
    g = abs(rise_m) / length_m * 1000
    return {"gradient_permille": round(g, 2), "limit_permille": max_gradient_permille, "passes": g <= max_gradient_permille}
