# Copyright 2026 Moore Threads
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compute mass and inertia for solid shapes and closed triangle meshes."""

from __future__ import annotations

import math

import ektro as ek
import numpy as np


def compute_inertia_sphere(density: float, radius: float) -> tuple[float, ek.vec3, ek.mat33]:
    """Compute the mass, center of mass, and inertia tensor of a solid sphere.

    Args:
        density: Uniform material density [kg/m^3].
        radius: Sphere radius [m].

    Returns:
        Tuple ``(mass, com, inertia)`` about the center of mass in ``[kg]``, ``[m]``, and ``[kg*m^2]``.
    """
    v = 4.0 / 3.0 * math.pi * radius * radius * radius
    m = density * v
    Ia = 2.0 / 5.0 * m * radius * radius
    I = ek.mat33([[Ia, 0.0, 0.0], [0.0, Ia, 0.0], [0.0, 0.0, Ia]])
    return (m, ek.vec3(), I)


def compute_inertia_capsule(density: float, radius: float, half_height: float) -> tuple[float, ek.vec3, ek.mat33]:
    """Compute the mass, center of mass, and inertia tensor of a solid Z-aligned capsule.

    Args:
        density: Uniform material density [kg/m^3].
        radius: Capsule radius [m].
        half_height: Half-length of the cylindrical midsection excluding hemispherical caps [m].

    Returns:
        Tuple ``(mass, com, inertia)`` about the center of mass in ``[kg]``, ``[m]``, and ``[kg*m^2]``.
    """
    h = 2.0 * half_height
    ms = density * (4.0 / 3.0) * math.pi * radius * radius * radius
    mc = density * math.pi * radius * radius * h
    m = ms + mc

    Ia = mc * (0.25 * radius * radius + (1.0 / 12.0) * h * h) + ms * (
        0.4 * radius * radius + 0.375 * radius * h + 0.25 * h * h
    )
    Ib = (mc * 0.5 + ms * 0.4) * radius * radius
    I = ek.mat33([[Ia, 0.0, 0.0], [0.0, Ia, 0.0], [0.0, 0.0, Ib]])
    return (m, ek.vec3(), I)


def compute_inertia_cylinder(density: float, radius: float, half_height: float) -> tuple[float, ek.vec3, ek.mat33]:
    """Compute the mass, center of mass, and inertia tensor of a solid Z-aligned cylinder.

    Args:
        density: Uniform material density [kg/m^3].
        radius: Cylinder radius [m].
        half_height: Half-height along the local Z axis [m].

    Returns:
        Tuple ``(mass, com, inertia)`` about the center of mass in ``[kg]``, ``[m]``, and ``[kg*m^2]``.
    """
    h = 2.0 * half_height
    m = density * math.pi * radius * radius * h
    Ia = 1 / 12 * m * (3 * radius * radius + h * h)
    Ib = 1 / 2 * m * radius * radius
    I = ek.mat33([[Ia, 0.0, 0.0], [0.0, Ia, 0.0], [0.0, 0.0, Ib]])
    return (m, ek.vec3(), I)


def compute_inertia_cone(density: float, radius: float, half_height: float) -> tuple[float, ek.vec3, ek.mat33]:
    """Compute the mass, center of mass, and inertia tensor of a solid Z-aligned cone.

    Args:
        density: Uniform material density [kg/m^3].
        radius: Base radius [m].
        half_height: Half-distance from base ``-h/2`` to apex ``+h/2`` [m].

    Returns:
        Tuple ``(mass, com, inertia)`` about the center of mass in ``[kg]``, ``[m]``, and ``[kg*m^2]``.
    """
    h = 2.0 * half_height
    m = density * math.pi * radius * radius * h / 3.0
    com = ek.vec3(0.0, 0.0, -h / 4.0)
    Ia = 3 / 20 * m * radius * radius + 3 / 80 * m * h * h
    Ib = 3 / 10 * m * radius * radius
    I = ek.mat33([[Ia, 0.0, 0.0], [0.0, Ia, 0.0], [0.0, 0.0, Ib]])
    return (m, com, I)


def compute_inertia_ellipsoid(density: float, rx: float, ry: float, rz: float) -> tuple[float, ek.vec3, ek.mat33]:
    """Compute the mass, center of mass, and inertia tensor of a solid ellipsoid.

    Args:
        density: Uniform material density [kg/m^3].
        rx: Semi-axis along X [m].
        ry: Semi-axis along Y [m].
        rz: Semi-axis along Z [m].

    Returns:
        Tuple ``(mass, com, inertia)`` about the center of mass in ``[kg]``, ``[m]``, and ``[kg*m^2]``.
    """
    v = (4.0 / 3.0) * math.pi * rx * ry * rz
    m = density * v
    Ixx = (1.0 / 5.0) * m * (ry * ry + rz * rz)
    Iyy = (1.0 / 5.0) * m * (rx * rx + rz * rz)
    Izz = (1.0 / 5.0) * m * (rx * rx + ry * ry)
    I = ek.mat33([[Ixx, 0.0, 0.0], [0.0, Iyy, 0.0], [0.0, Izz]])
    return (m, ek.vec3(), I)


def compute_inertia_box_from_mass(mass: float, hx: float, hy: float, hz: float) -> ek.mat33:
    """Compute the 3x3 inertia matrix of a solid box from its mass and half-extents.

    Args:
        mass: Box mass [kg].
        hx: Half-extent along X [m].
        hy: Half-extent along Y [m].
        hz: Half-extent along Z [m].

    Returns:
        Inertia tensor about the center of mass in ``[kg*m^2]``.
    """
    Ia = 1.0 / 3.0 * mass * (hy * hy + hz * hz)
    Ib = 1.0 / 3.0 * mass * (hx * hx + hz * hz)
    Ic = 1.0 / 3.0 * mass * (hx * hx + hy * hy)
    return ek.mat33([[Ia, 0.0, 0.0], [0.0, Ib, 0.0], [0.0, 0.0, Ic]])


def compute_inertia_box(density: float, hx: float, hy: float, hz: float) -> tuple[float, ek.vec3, ek.mat33]:
    """Compute the mass, center of mass, and inertia tensor of a solid box.

    Args:
        density: Uniform material density [kg/m^3].
        hx: Half-extent along X [m].
        hy: Half-extent along Y [m].
        hz: Half-extent along Z [m].

    Returns:
        Tuple ``(mass, com, inertia)`` about the center of mass in ``[kg]``, ``[m]``, and ``[kg*m^2]``.
    """
    v = 8.0 * hx * hy * hz
    m = density * v
    I = compute_inertia_box_from_mass(m, hx, hy, hz)
    return (m, ek.vec3(), I)


@ek.func
def triangle_volume(
    v0: ek.vec3,
    v1: ek.vec3,
    v2: ek.vec3,
) -> ek.float32:
    """Compute signed tetrahedral volume [m^3] from the origin and one mesh face."""
    return ek.math.dot(v0, ek.math.cross(v1, v2)) / 6.0


@ek.func
def triangle_first_moment(
    v0: ek.vec3,
    v1: ek.vec3,
    v2: ek.vec3,
    volume: ek.float32,
) -> ek.vec3:
    """Compute the signed first moment [m^4] of a triangle tetrahedron."""
    return volume * (v0 + v1 + v2) / 4.0


@ek.func
def triangle_second_moment(
    v0: ek.vec3,
    v1: ek.vec3,
    v2: ek.vec3,
    volume: ek.float32,
) -> ek.mat33:
    """Compute the signed second moment [m^5] of a triangle tetrahedron."""
    o00 = ek.math.outer(v0, v0)
    o11 = ek.math.outer(v1, v1)
    o22 = ek.math.outer(v2, v2)
    o01 = ek.math.outer(v0, v1)
    o02 = ek.math.outer(v0, v2)
    o12 = ek.math.outer(v1, v2)
    o01t = ek.math.transpose(o01)
    o02t = ek.math.transpose(o02)
    o12t = ek.math.transpose(o12)

    second = (volume / 10.0) * (o00 + o11 + o22)
    second += (volume / 20.0) * (o01 + o01t + o02 + o02t + o12 + o12t)
    return second


def compute_inertia_mesh(
    density: float,
    vertices: list[np.ndarray] | np.ndarray,
    indices: list[int] | np.ndarray,
    is_solid: bool = True,
    thickness: list[float] | float = 0.001,
) -> tuple[float, ek.vec3, ek.mat33, float]:
    """
    Compute the mass, center of mass, inertia, and volume of a triangular mesh.

    Args:
        density: The density of the mesh material.
        vertices: A list of vertex positions (3D coordinates).
        indices: A list of triangle indices (each triangle is defined by 3 vertex indices).
        is_solid: If True, compute inertia for a solid mesh; if False, for a hollow mesh using the given thickness.
        thickness: Thickness of the mesh if it is hollow. Can be a single value or a list of values for each vertex.

    Returns:
        A tuple containing:
            - mass: The mass of the mesh.
            - com: The center of mass (3D coordinates).
            - I: The inertia tensor (3x3 matrix).
            - volume: The signed volume of the mesh.
    """

    if density <= 0 or not is_solid:
        raise ValueError("solid collision mesh with positive density required")
    points = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    origin = points.mean(axis=0)
    tri = points[faces] - origin
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    volumes = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    volume = volumes.sum()
    if abs(volume) < 1e-18:
        raise ValueError("closed collision mesh has zero signed volume")
    volumes = volumes * np.sign(volume)
    volume = abs(volume)
    summed = tri.sum(axis=1)
    center = (volumes[:, None] * summed).sum(axis=0) / (4 * volume)
    second = (np.einsum("i,ij,ik->jk", volumes, summed, summed) + np.einsum("i,ifj,ifk->jk", volumes, tri, tri)) / 20
    mass = volume * density
    inertia = density * (np.trace(second) * np.eye(3) - second) - mass * (
        (center @ center) * np.eye(3) - np.outer(center, center)
    )
    return float(mass), ek.vec3(*(center + origin)), ek.mat33(*inertia), float(volume)


@ek.func
def transform_inertia(mass: float, inertia: ek.mat33, offset: ek.vec3, quat: ek.quat) -> ek.mat33:
    """
    Compute a rigid body's inertia tensor expressed in a new coordinate frame.

    The transformation applies (1) a rotation by quaternion ``quat`` and
    (2) a parallel-axis shift by vector ``offset`` (Steiner's theorem).
    Let ``R`` be the rotation matrix corresponding to ``quat``. The returned
    inertia tensor :math:`\\mathbf{I}'` is

    .. math::

        \\mathbf{I}' \\,=\\, \\mathbf{R}\\,\\mathbf{I}\\,\\mathbf{R}^\\top
        \\, + \\, m\\big(\\lVert\\mathbf{p}\\rVert^2\\,\\mathbf{I}_3
        \\, - \\, \\mathbf{p}\\,\\mathbf{p}^\\top\\big),

    where :math:`\\mathbf{I}_3` is the :math:`3\\times3` identity matrix.

    Args:
        mass (float): Mass of the rigid body.
        inertia (ek.mat33): Inertia tensor expressed in the body's local frame, relative
            to its center of mass.
        offset (ek.vec3): Position vector from the new frame's origin to the body's
            center of mass.
        quat (ek.quat): Orientation of the body relative to the new frame, expressed
            as a quaternion.

    Returns:
        ek.mat33: The transformed inertia tensor expressed in the new frame.
    """

    R = ek.math.quat_to_matrix(quat)

    # Steiner's theorem
    return R @ inertia @ ek.math.transpose(R) + mass * (
        ek.math.dot(offset, offset) * ek.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        - ek.math.outer(offset, offset)
    )
