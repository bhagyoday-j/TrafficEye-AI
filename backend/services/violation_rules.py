"""Stage 4 - Violation rule engine.

Input contract
    tracker data ``{"track_id": 17}`` + helmet data ``{"helmet": false}``

Output contract
    ``{"violation": "NO_HELMET", "track_id": 17}``

Rules are registered as small pure functions so new violations (signal jump,
wrong side, triple riding, ...) can be added without touching the pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from config import Settings, settings as default_settings
from services.contracts import HelmetResult, TrackedVehicle, ViolationEvent

TWO_WHEELERS = ("motorcycle", "bicycle")

NO_HELMET = "NO_HELMET"
TRIPLE_RIDING = "TRIPLE_RIDING"


@dataclass(frozen=True)
class Rule:
    """A named predicate over a tracked vehicle + its helmet result."""

    name: str
    applies: Callable[[TrackedVehicle, HelmetResult], bool]
    confidence: Callable[[TrackedVehicle, HelmetResult], float]
    detail: Callable[[TrackedVehicle, HelmetResult], str] = lambda vehicle, helmet: ""


def _no_helmet_applies(vehicle: TrackedVehicle, helmet: HelmetResult) -> bool:
    return vehicle.cls in TWO_WHEELERS and not helmet.wearing


def _triple_riding_applies(vehicle: TrackedVehicle, helmet: HelmetResult) -> bool:
    return vehicle.cls in TWO_WHEELERS and helmet.rider_count >= 3


DEFAULT_RULES: tuple[Rule, ...] = (
    Rule(
        name=NO_HELMET,
        applies=_no_helmet_applies,
        confidence=lambda vehicle, helmet: min(vehicle.confidence, helmet.confidence),
        detail=lambda vehicle, helmet: f"rider on {vehicle.cls} without helmet (method={helmet.method})",
    ),
    Rule(
        name=TRIPLE_RIDING,
        applies=_triple_riding_applies,
        confidence=lambda vehicle, helmet: vehicle.confidence,
        detail=lambda vehicle, helmet: f"{helmet.rider_count} riders on a single {vehicle.cls}",
    ),
)


class ViolationRuleEngine:
    """Evaluate the rule set for a tracked vehicle."""

    def __init__(
        self,
        rules: tuple[Rule, ...] | None = None,
        min_helmet_conf: float | None = None,
        cfg: Settings | None = None,
    ) -> None:
        self.cfg = cfg or default_settings
        self.rules = rules if rules is not None else DEFAULT_RULES
        # Gate on the *detector's* own confidence floor, not the verification
        # threshold: the rule engine's job is to name the violation, and the
        # verification engine's job is to decide whether it is provable. Using
        # the stricter verification bar here silently dropped real violations
        # instead of showing them as rejected-with-reason.
        self.min_helmet_conf = self.cfg.helmet_conf if min_helmet_conf is None else min_helmet_conf

    def evaluate(self, vehicle: TrackedVehicle, helmet: HelmetResult) -> list[ViolationEvent]:
        """Return every violation triggered by this vehicle/helmet pair."""
        events: list[ViolationEvent] = []
        for rule in self.rules:
            if not rule.applies(vehicle, helmet):
                continue
            confidence = float(rule.confidence(vehicle, helmet))
            if confidence < self.min_helmet_conf:
                continue  # too uncertain to raise a challan
            events.append(
                ViolationEvent(
                    violation=rule.name,
                    track_id=vehicle.track_id,
                    vehicle_type=vehicle.cls,
                    confidence=confidence,
                    detail=rule.detail(vehicle, helmet),
                )
            )
        return events
