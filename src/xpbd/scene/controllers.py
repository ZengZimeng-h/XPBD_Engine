"""Lightweight controllers for XPBD scene assembly."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from xpbd.scene.specs import BoxColliderState


class SceneController(Protocol):
    """Generic per-substep scene controller interface."""

    def update(self, time_seconds: float, dt: float) -> None:
        """Advance controlled state to the current substep."""


@dataclass
class LinearKinematicBoxController:
    """Move an axis-aligned collider by its transform's linear velocity."""

    collider: BoxColliderState

    def update(self, time_seconds: float, dt: float) -> None:
        self.collider.transform.advance(dt)
