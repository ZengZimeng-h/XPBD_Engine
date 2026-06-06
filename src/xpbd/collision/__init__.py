"""Collision detection and neighbor search."""

from xpbd.collision.pair_contact import ParticlePairContactGenerator
from xpbd.collision.primitive import BoxBoundary, BoxContactGenerator
from xpbd.collision.spatial_hash import SpatialHash3D

__all__ = [
    "BoxBoundary",
    "BoxContactGenerator",
    "ParticlePairContactGenerator",
    "SpatialHash3D",
]
