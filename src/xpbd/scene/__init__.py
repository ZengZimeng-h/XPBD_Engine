"""Lightweight XPBD-only scene API."""

import os

if os.environ.get("XPBD_BACKEND", "").lower() == "warp":
    from warp_xpbd.scene.controllers import (
        KinematicAssetController,
        LinearKinematicBoxController,
        SoftBodyFrameController,
    )
    from warp_xpbd.scene.scene import Scene
    from warp_xpbd.scene.simulation import Controller as SceneController
    from warp_xpbd.scene.simulation import XPBDSimulation
else:
    from xpbd.scene.controllers import (
        KinematicAssetController,
        LinearKinematicBoxController,
        SceneController,
        SoftBodyFrameController,
    )
    from xpbd.scene.scene import Scene
    from xpbd.scene.simulation import XPBDSimulation
from xpbd.scene.specs import (
    AssetTransform,
    BoxColliderState,
    CantileverBeamSpec,
    ColliderHandle,
    DistanceConstraintSpec,
    ElasticBoxSpec,
    EntityHandle,
    FluidBlockSpec,
    FluidDensitySupportSpec,
    FluidParams,
    KinematicBoxColliderSpec,
    KinematicTransform,
    ParticleLatticeSpec,
    ParticlePairContactSpec,
    ParticleRange,
    SceneConfig,
    ShapeMatchingAssetSpec,
    ShapeMatchingConstraintSpec,
    StaticBoxColliderSpec,
    TetrahedralCantileverBeamSpec,
    TetrahedralFemCup3DSpec,
    TetrahedralShellAssetSpec,
    TetrahedralStrainConstraintSpec,
    TriangularShellAssetSpec,
    TriangularFemCup2DSpec,
    TriangleStrainConstraintSpec,
)

__all__ = [
    "AssetTransform",
    "BoxColliderState",
    "CantileverBeamSpec",
    "ColliderHandle",
    "DistanceConstraintSpec",
    "ElasticBoxSpec",
    "EntityHandle",
    "FluidBlockSpec",
    "FluidDensitySupportSpec",
    "FluidParams",
    "KinematicAssetController",
    "KinematicBoxColliderSpec",
    "KinematicTransform",
    "LinearKinematicBoxController",
    "ParticleLatticeSpec",
    "ParticlePairContactSpec",
    "ParticleRange",
    "Scene",
    "SceneConfig",
    "SceneController",
    "ShapeMatchingAssetSpec",
    "ShapeMatchingConstraintSpec",
    "SoftBodyFrameController",
    "StaticBoxColliderSpec",
    "TetrahedralCantileverBeamSpec",
    "TetrahedralFemCup3DSpec",
    "TetrahedralShellAssetSpec",
    "TetrahedralStrainConstraintSpec",
    "TriangularShellAssetSpec",
    "TriangularFemCup2DSpec",
    "TriangleStrainConstraintSpec",
    "XPBDSimulation",
]
