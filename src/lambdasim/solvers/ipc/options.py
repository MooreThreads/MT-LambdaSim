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

"""Configure the cloth-only IPC solver and its rigid collision proxies."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal


def _finite(value: Any, *, name: str, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0.0):
        qualifier = "positive and finite" if positive else "finite"
        raise ValueError(f"{name} must be {qualifier}")
    return result


def _paths(values: Any, *, name: str, nonempty: bool) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a sequence of path strings")
    result = tuple(values)
    if nonempty and not result:
        raise ValueError(f"{name} must not be empty")
    if any(not isinstance(value, str) or not value for value in result):
        raise ValueError(f"{name} must contain non-empty strings")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicates")
    return result


@dataclass(frozen=True, slots=True)
class IPCNativeOptions:
    """Numerical options mapped to :class:`solid_dynamics.ipc.IPCSolverConfig`."""

    hessian_mode: int = 1
    # AlphaCore Hessian mode identifier.
    newton_dx_tol: float = 1.0e-3
    # Newton step-norm tolerance.
    newton_energy_tol: float = 1.0e-6
    # Newton energy tolerance.
    cg_tol: float = 1.0e-3
    # Conjugate-gradient residual tolerance.
    max_newton_iters: int = 20
    # Maximum Newton iterations.
    max_cg_iters: int = 200
    # Maximum CG iterations.
    cg_check_every: int = 8
    # CG convergence check interval.
    collect_cg_stats: bool = True
    # Whether AlphaCore collects CG statistics.
    collect_solver_stats: bool = True
    # Whether AlphaCore collects solver statistics.
    contact_pair_diagnostics: Literal["off", "auto", "full"] = "auto"
    # Contact-pair diagnostic detail.
    collect_stage_timings: bool = False
    # Whether AlphaCore records per-stage timing.
    contact_energy_enabled: bool = True
    # Whether contact energy is included.
    ccd_line_search_enabled: bool = True
    # Whether CCD line search is enabled.
    friction_enabled: bool = True
    # Whether friction is included.
    contact_dhat: float = 1.0e-3
    # Contact barrier activation distance [m].
    friction_eps_velocity: float = 0.01
    # Friction smoothing velocity [m/s].
    contact_barrier_model: str = "gipc"
    # Contact barrier model name.
    contact_kappa: float = 0.0
    # Contact barrier stiffness parameter.
    contact_kappa_min: float = 100.0
    # Minimum adaptive contact stiffness.
    contact_kappa_init: float = 1000.0
    # Initial adaptive contact stiffness.
    contact_kappa_max: float = 10000.0
    # Maximum adaptive contact stiffness.
    ccd_slackness: float = 0.8
    # CCD target slack ratio.
    accd_pair_capacity_scale: float = 1.0
    # ACCD candidate-pair capacity multiplier.
    collect_accd_source_pair_stats: bool = False
    # Whether source-pair ACCD statistics are collected.
    accd_safety_ratio: float = 0.1
    # ACCD conservative advancement safety ratio.
    accd_max_iterations: int = 1000
    # Maximum ACCD iterations.
    contact_hessian_capacity: int = 65536
    # Contact Hessian workspace capacity.

    def __post_init__(self) -> None:
        for name in (
            "newton_dx_tol",
            "newton_energy_tol",
            "cg_tol",
            "contact_dhat",
            "friction_eps_velocity",
            "contact_kappa",
            "contact_kappa_min",
            "contact_kappa_init",
            "contact_kappa_max",
            "ccd_slackness",
            "accd_pair_capacity_scale",
            "accd_safety_ratio",
        ):
            value = getattr(self, name)
            if _finite(value, name=name) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        for name in (
            "hessian_mode",
            "max_newton_iters",
            "max_cg_iters",
            "cg_check_every",
            "accd_max_iterations",
            "contact_hessian_capacity",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.contact_pair_diagnostics not in {"off", "auto", "full"}:
            raise ValueError("contact_pair_diagnostics must be 'off', 'auto', or 'full'")
        if not isinstance(self.contact_barrier_model, str) or not self.contact_barrier_model:
            raise ValueError("contact_barrier_model must be a non-empty string")
        for name in (
            "collect_cg_stats",
            "collect_solver_stats",
            "collect_stage_timings",
            "contact_energy_enabled",
            "ccd_line_search_enabled",
            "friction_enabled",
            "collect_accd_source_pair_stats",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a bool")


@dataclass(frozen=True, slots=True)
class IPCContact:
    """Contact defaults and source-pair policy for one IPC problem."""

    default_friction: float
    # Default Coulomb friction coefficient.
    collision_policy: Literal["explicit", "all"] = "explicit"
    # Collision pair policy.
    enabled_group_pairs: tuple[tuple[str, str], ...] = ()
    # Explicitly enabled collision group pairs.
    disabled_group_pairs: tuple[tuple[str, str], ...] = ()
    # Collision group pairs disabled from the all policy.

    def __post_init__(self) -> None:
        friction = _finite(self.default_friction, name="default_friction")
        if friction < 0.0:
            raise ValueError("default_friction must be non-negative")
        object.__setattr__(self, "default_friction", friction)
        if self.collision_policy not in {"explicit", "all"}:
            raise ValueError("collision_policy must be 'explicit' or 'all'")
        for field_name, pairs in (
            ("enabled_group_pairs", self.enabled_group_pairs),
            ("disabled_group_pairs", self.disabled_group_pairs),
        ):
            normalized: list[tuple[str, str]] = []
            for pair in pairs:
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise ValueError(f"{field_name} entries must be group-name pairs")
                left, right = pair
                if not isinstance(left, str) or not left or not isinstance(right, str) or not right:
                    raise ValueError(f"{field_name} entries must contain non-empty strings")
                normalized.append((left, right))
            object.__setattr__(self, field_name, tuple(normalized))
        if self.collision_policy == "explicit" and self.disabled_group_pairs:
            raise ValueError("disabled_group_pairs applies only to collision_policy='all'")
        if self.collision_policy == "all" and self.enabled_group_pairs:
            raise ValueError("enabled_group_pairs applies only to collision_policy='explicit'")


@dataclass(frozen=True, slots=True)
class IPCTriangleFEM:
    """Describe one cloth TriangleFEM domain."""

    contact_material: str
    # AlphaCore contact material name.
    collision_group: str
    # AlphaCore collision group name.
    rest_positions_from: Literal["P"] = "P"
    # GeoDomain point attribute used for rest positions.
    contact_thickness_from: str | None = None
    # Optional point-attribute mapping for contact thickness.
    pin_indices: tuple[int, ...] = ()
    # Static cloth vertex indices constrained to their initial positions.

    def __post_init__(self) -> None:
        for name in ("contact_material", "collision_group"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        if self.rest_positions_from != "P":
            raise NotImplementedError("only rest_positions_from='P' is supported")
        if self.contact_thickness_from not in {None, "contact_thickness", "pscale"}:
            raise NotImplementedError("unsupported contact_thickness_from mapping")
        pins = tuple(self.pin_indices)
        if any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in pins):
            raise ValueError("pin_indices must be non-negative integers")
        if len(set(pins)) != len(pins):
            raise ValueError("pin_indices must not contain duplicates")
        object.__setattr__(self, "pin_indices", pins)


@dataclass(frozen=True, slots=True)
class IPCCollisionProxy:
    """Describe one AlphaCore proxy built from the Scene rigid collision geometry."""

    contact_material: str
    # AlphaCore contact material name.
    collision_group: str
    # AlphaCore collision group name.
    body_paths: tuple[str, ...] = ()
    # Body paths from the Scene's unique rigid solver whose colliders form this proxy.
    world_geom_paths: tuple[str, ...] = ()
    # Static world collision geometry paths forming this proxy.
    shape_stiffness: float = 1.0e4
    # Dynamic affine shape stiffness.
    translation_strength: float = 1.0e4
    # Soft-transform translation strength.
    rotation_strength: float = 1.0e4
    # Soft-transform rotation strength.

    def __post_init__(self) -> None:
        for name in ("contact_material", "collision_group"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        bodies = _paths(self.body_paths, name="body_paths", nonempty=False)
        geoms = _paths(self.world_geom_paths, name="world_geom_paths", nonempty=False)
        if bool(bodies) == bool(geoms):
            raise ValueError("exactly one of body_paths or world_geom_paths must be non-empty")
        object.__setattr__(self, "body_paths", bodies)
        object.__setattr__(self, "world_geom_paths", geoms)
        for name in ("shape_stiffness", "translation_strength", "rotation_strength"):
            object.__setattr__(self, name, _finite(getattr(self, name), name=name, positive=True))


@dataclass(frozen=True, slots=True)
class IPCConfig:
    """Configure a single-environment cloth-only IPC solver."""

    cloths: Mapping[str, IPCTriangleFEM]
    # Cloth configurations keyed by SoftEntity path.
    collision_proxies: Mapping[str, IPCCollisionProxy]
    # Collision proxy configurations keyed by logical proxy name.
    contact: IPCContact
    # Contact defaults and pair policy.
    src_paths: tuple[str, ...] = ()
    # Canonical rigid paths selected for collision proxies.
    src_tags: tuple[str, ...] = ()
    # Rigid body and articulation tags selected for collision proxies.
    substep_count: int = 1
    # Native IPC substeps per Scene step.
    native_options: IPCNativeOptions = IPCNativeOptions()
    # AlphaCore numerical options.

    def __post_init__(self) -> None:
        cloths = dict(self.cloths)
        if not cloths:
            raise ValueError("cloths must not be empty")
        if any(not isinstance(path, str) or not path for path in cloths):
            raise ValueError("cloths keys must be non-empty Entity paths")
        if any(not isinstance(config, IPCTriangleFEM) for config in cloths.values()):
            raise TypeError("cloths values must be IPCTriangleFEM")
        proxies = dict(self.collision_proxies)
        if any(not isinstance(name, str) or not name for name in proxies):
            raise ValueError("collision_proxies keys must be non-empty names")
        if any(not isinstance(config, IPCCollisionProxy) for config in proxies.values()):
            raise TypeError("collision_proxies values must be IPCCollisionProxy")
        if not isinstance(self.contact, IPCContact):
            raise TypeError("contact must be IPCContact")
        contact_groups = {config.collision_group for config in (*cloths.values(), *proxies.values())}
        configured_pairs = (
            *self.contact.enabled_group_pairs,
            *self.contact.disabled_group_pairs,
        )
        unknown_groups = sorted({group for pair in configured_pairs for group in pair if group not in contact_groups})
        if unknown_groups:
            raise ValueError(f"contact pairs reference unknown collision groups: {unknown_groups}")
        paths = _paths(self.src_paths, name="src_paths", nonempty=False)
        tags = _paths(self.src_tags, name="src_tags", nonempty=False)
        if any(not path.startswith("/") for path in paths):
            raise ValueError("src_paths entries must be absolute paths")
        if isinstance(self.substep_count, bool) or not isinstance(self.substep_count, int) or self.substep_count <= 0:
            raise ValueError("substep_count must be a positive integer")
        if not isinstance(self.native_options, IPCNativeOptions):
            raise TypeError("native_options must be IPCNativeOptions")
        object.__setattr__(self, "cloths", MappingProxyType(cloths))
        object.__setattr__(self, "collision_proxies", MappingProxyType(proxies))
        object.__setattr__(self, "src_paths", paths)
        object.__setattr__(self, "src_tags", tags)


__all__ = [
    "IPCCollisionProxy",
    "IPCConfig",
    "IPCContact",
    "IPCNativeOptions",
    "IPCTriangleFEM",
]
