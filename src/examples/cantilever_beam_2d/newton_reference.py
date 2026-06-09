"""CPU Newton reference for the triangular FEM cantilever example.

This helper is intentionally scoped to the example. It solves the static
equilibrium of the same triangular StVK discretization used by the CUDA XPBD
example, giving a closer reference than the continuous Euler-Bernoulli formula.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class NewtonReferenceResult:
    success: bool
    iterations: int
    energy: float
    gradient_norm: float
    tip_deflection: float
    fixed_edge_max_displacement: float
    message: str


@dataclass(frozen=True)
class TriangleElement:
    indices: tuple[int, int, int]
    gradients: np.ndarray
    area: float


def solve_static_cantilever_reference(
    *,
    origin: tuple[float, float, float],
    length: float,
    height: float,
    segments_x: int,
    segments_y: int,
    thickness: float,
    density: float,
    youngs_modulus: float,
    poisson_ratio: float,
    gravity_y: float,
    max_iterations: int,
) -> NewtonReferenceResult:
    positions, elements, masses = _build_mesh(
        origin=origin,
        length=length,
        height=height,
        segments_x=segments_x,
        segments_y=segments_y,
        thickness=thickness,
        density=density,
    )
    stiffness = _material_stiffness(youngs_modulus, poisson_ratio)
    free_mask = ~np.isclose(positions[:, 0], origin[0])
    fixed_mask = ~free_mask
    q0 = positions[free_mask].reshape(-1)

    def unpack(q: np.ndarray) -> np.ndarray:
        current = positions.copy()
        current[free_mask] = q.reshape((-1, 2))
        return current

    def objective(q: np.ndarray) -> float:
        current = unpack(q)
        energy, _ = _energy_and_gradient(
            current,
            elements,
            masses,
            stiffness,
            thickness,
            gravity_y,
        )
        return energy

    def gradient(q: np.ndarray) -> np.ndarray:
        current = unpack(q)
        _, grad = _energy_and_gradient(
            current,
            elements,
            masses,
            stiffness,
            thickness,
            gravity_y,
        )
        return grad[free_mask].reshape(-1)

    def hessp(q: np.ndarray, direction: np.ndarray) -> np.ndarray:
        direction_norm = np.linalg.norm(direction)
        if direction_norm == 0.0:
            return np.zeros_like(direction)
        step = 1.0e-5 * max(1.0, np.linalg.norm(q)) / direction_norm
        return (gradient(q + step * direction) - gradient(q - step * direction)) / (
            2.0 * step
        )

    result = minimize(
        objective,
        q0,
        jac=gradient,
        hessp=hessp,
        method="Newton-CG",
        options={
            "maxiter": max_iterations,
            "xtol": 1.0e-8,
            "disp": False,
        },
    )
    current = unpack(result.x)
    final_energy, final_gradient = _energy_and_gradient(
        current,
        elements,
        masses,
        stiffness,
        thickness,
        gravity_y,
    )
    gradient_norm = float(np.linalg.norm(final_gradient[free_mask].reshape(-1)))
    right_mask = np.isclose(positions[:, 0], origin[0] + length)
    tip_deflection = float(np.mean(positions[right_mask, 1] - current[right_mask, 1]))
    fixed_delta = current[fixed_mask] - positions[fixed_mask]
    fixed_edge_max_displacement = float(
        np.sqrt((fixed_delta * fixed_delta).sum(axis=1)).max()
    )
    return NewtonReferenceResult(
        success=bool(result.success),
        iterations=int(result.nit),
        energy=float(final_energy),
        gradient_norm=gradient_norm,
        tip_deflection=tip_deflection,
        fixed_edge_max_displacement=fixed_edge_max_displacement,
        message=str(result.message),
    )


def _energy_and_gradient(
    positions: np.ndarray,
    elements: tuple[TriangleElement, ...],
    masses: np.ndarray,
    stiffness: np.ndarray,
    thickness: float,
    gravity_y: float,
) -> tuple[float, np.ndarray]:
    energy = 0.0
    gradient = np.zeros_like(positions)
    for element in elements:
        a, b, c = element.indices
        ga, gb, gc = element.gradients
        pa = positions[a]
        pb = positions[b]
        pc = positions[c]
        f0 = pa * ga[0] + pb * gb[0] + pc * gc[0]
        f1 = pa * ga[1] + pb * gb[1] + pc * gc[1]
        strain = np.array(
            [
                0.5 * (np.dot(f0, f0) - 1.0),
                0.5 * (np.dot(f1, f1) - 1.0),
                0.5 * np.dot(f0, f1),
            ],
            dtype=np.float64,
        )
        stress = stiffness @ strain
        weight = element.area * thickness
        energy += 0.5 * float(np.dot(strain, stress)) * weight

        for particle, grad_n in ((a, ga), (b, gb), (c, gc)):
            grad_x = f0 * grad_n[0]
            grad_y = f1 * grad_n[1]
            grad_xy = 0.5 * (f1 * grad_n[0] + f0 * grad_n[1])
            gradient[particle] += (
                stress[0] * grad_x + stress[1] * grad_y + stress[2] * grad_xy
            ) * weight

    energy -= float(np.sum(masses * gravity_y * positions[:, 1]))
    gradient[:, 1] += -masses * gravity_y
    return energy, gradient


def _build_mesh(
    *,
    origin: tuple[float, float, float],
    length: float,
    height: float,
    segments_x: int,
    segments_y: int,
    thickness: float,
    density: float,
) -> tuple[np.ndarray, tuple[TriangleElement, ...], np.ndarray]:
    nx = segments_x + 1
    ny = segments_y + 1
    dx = length / float(segments_x)
    dy = height / float(segments_y)
    positions = np.zeros((nx * ny, 2), dtype=np.float64)
    masses = np.zeros(nx * ny, dtype=np.float64)

    def local_index(ix: int, iy: int) -> int:
        return iy * nx + ix

    for iy in range(ny):
        for ix in range(nx):
            positions[local_index(ix, iy)] = (
                origin[0] + dx * ix,
                origin[1] + dy * iy,
            )

    elements: list[TriangleElement] = []
    for iy in range(segments_y):
        for ix in range(segments_x):
            p00 = local_index(ix, iy)
            p10 = local_index(ix + 1, iy)
            p01 = local_index(ix, iy + 1)
            p11 = local_index(ix + 1, iy + 1)
            for triangle in ((p00, p10, p11), (p00, p11, p01)):
                area, gradients = _triangle_area_and_rest_gradients(positions, triangle)
                triangle_mass = density * area * thickness
                for particle in triangle:
                    masses[particle] += triangle_mass / 3.0
                elements.append(TriangleElement(triangle, gradients, area))
    return positions, tuple(elements), masses


def _triangle_area_and_rest_gradients(
    positions: np.ndarray,
    triangle: tuple[int, int, int],
) -> tuple[float, np.ndarray]:
    a, b, c = triangle
    pa = positions[a]
    pb = positions[b]
    pc = positions[c]
    rest_edges = np.array(
        [
            [pb[0] - pa[0], pc[0] - pa[0]],
            [pb[1] - pa[1], pc[1] - pa[1]],
        ],
        dtype=np.float64,
    )
    area = 0.5 * float(np.linalg.det(rest_edges))
    inverse_edges = np.linalg.inv(rest_edges)
    grad_b = inverse_edges[0]
    grad_c = inverse_edges[1]
    grad_a = -grad_b - grad_c
    return area, np.vstack((grad_a, grad_b, grad_c))


def _material_stiffness(youngs_modulus: float, poisson_ratio: float) -> np.ndarray:
    lame_mu = youngs_modulus / (2.0 * (1.0 + poisson_ratio))
    lame_lambda = (
        youngs_modulus
        * poisson_ratio
        / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio))
    )
    return np.array(
        [
            [lame_lambda + 2.0 * lame_mu, lame_lambda, 0.0],
            [lame_lambda, lame_lambda + 2.0 * lame_mu, 0.0],
            [0.0, 0.0, 2.0 * lame_mu],
        ],
        dtype=np.float64,
    )
