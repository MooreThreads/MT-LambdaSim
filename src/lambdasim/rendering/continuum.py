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

"""Continuum particle/surface rendering slot adapter for ``LambdaRender``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from math import isfinite, pi
from typing import Any, Protocol, runtime_checkable

import ektro as ek
import numpy as np

from lambdasim.assets.continuum.boundary import box_primitive_mesh
from lambdasim.entities.particle import ParticleEntity
from lambdasim.geometry.particle_surface import ParticleSurface
from lambdasim.rendering.config import RenderConfig
from lambdasim.rendering.template import RenderStaticCache, RenderTemplate
from lambdasim.rendering.types import (
    DomeLight,
    GeoFlag,
    PBRMaterial,
    RenderGeometry,
    RenderRigidBodyGeometry,
    RenderScene,
)

__all__ = [
    "SECONDARY_BUBBLE",
    "SECONDARY_FOAM_CARRIER",
    "SECONDARY_SPRAY",
    "SECONDARY_WET_FOAM",
    "ContinuumRenderSlot",
    "FoamSurfaceLayer",
    "SecondaryDisplay",
    "SecondaryParticleLayer",
    "bind_secondary_displays",
    "build_particle_only_render_scene",
    "build_particle_render_geometries",
    "create_continuum_render_slot",
]


SECONDARY_WET_FOAM, SECONDARY_SPRAY, SECONDARY_BUBBLE, SECONDARY_FOAM_CARRIER = range(4)
_ALL_KINDS = (SECONDARY_WET_FOAM, SECONDARY_SPRAY, SECONDARY_BUBBLE, SECONDARY_FOAM_CARRIER)


def _validate_layer(material, radius_scale):
    if not isinstance(material, PBRMaterial):
        raise TypeError("secondary layer material must be a PBRMaterial")
    if not isfinite(radius_scale) or radius_scale <= 0:
        raise ValueError("radius_scale must be positive and finite")


@dataclass(frozen=True, kw_only=True)
class SecondaryParticleLayer:
    """Draw selected secondary kinds at scaled physical radii."""

    kinds: tuple[int, ...] = _ALL_KINDS
    """Distinct solver kind IDs to draw, including carriers when selected."""
    radius_scale: float = 1.0
    """Multiplier on observed particle radii; physics is unchanged."""
    material: PBRMaterial = field(
        default_factory=lambda: PBRMaterial(albedo=(0.98, 0.96, 0.89), roughness=0.32, ior=1.33)
    )
    """Particle mesh material; defaults to off-white foam."""

    def __post_init__(self):
        kinds = tuple(self.kinds)
        if not kinds or any(type(k) is not int or k not in _ALL_KINDS for k in kinds) or len(set(kinds)) != len(kinds):
            raise ValueError("secondary kinds must be distinct IDs from 0 to 3")
        object.__setattr__(self, "kinds", kinds)
        _validate_layer(self.material, self.radius_scale)


@dataclass(frozen=True, kw_only=True)
class FoamSurfaceLayer:
    """Reconstruct carrier volumes using scaled sphere radii and raw sparse MC faces."""

    surface: ParticleSurface
    """Single sparse extractor with field-gradient normals and no mesh smoothing."""
    material: PBRMaterial
    """Material assigned to the indexed carrier boundary."""
    radius_scale: float = 1.25
    """Multiplier on each observed carrier radius before computing its sphere volume."""

    def __post_init__(self):
        if not isinstance(self.surface, ParticleSurface):
            raise TypeError("foam surface must be a ParticleSurface")
        _validate_layer(self.material, self.radius_scale)


@dataclass(frozen=True, kw_only=True)
class SecondaryDisplay:
    """Select independent surface and discrete layers; omitted layers are hidden."""

    surface: FoamSurfaceLayer | None = None
    """Optional reconstructed carrier boundary."""
    discrete: SecondaryParticleLayer | None = None
    """Optional mesh of individually displayed particles."""

    def __post_init__(self):
        if self.surface is not None and not isinstance(self.surface, FoamSurfaceLayer):
            raise TypeError("surface must be a FoamSurfaceLayer")
        if self.discrete is not None and not isinstance(self.discrete, SecondaryParticleLayer):
            raise TypeError("discrete must be a SecondaryParticleLayer")

    @classmethod
    def with_foam(cls, *, surface: ParticleSurface, material: PBRMaterial) -> SecondaryDisplay:
        """Reconstruct foam carriers and draw wet foam, spray and bubbles as individual particles."""
        return cls(
            surface=FoamSurfaceLayer(surface=surface, material=material),
            discrete=SecondaryParticleLayer(kinds=(SECONDARY_WET_FOAM, SECONDARY_SPRAY, SECONDARY_BUBBLE)),
        )


@runtime_checkable
class _SecondarySource(Protocol):
    @property
    def secondary_enabled(self) -> bool:
        ...

    def get_secondary_particles(self, *, env_id: int) -> Any:
        ...


def _unit_octahedron() -> tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ],
        dtype=np.int32,
    )
    return verts, faces


def _particles_to_mesh(positions: np.ndarray, radius: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
    n = pts.shape[0]
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    uv, uf = _unit_octahedron()
    verts = pts[:, None, :] + (uv[None, :, :] * np.asarray(radius, dtype=np.float32).reshape(-1, 1, 1))
    offsets = (np.arange(n, dtype=np.int32) * uv.shape[0])[:, None, None]
    faces = uf[None, :, :] + offsets
    return verts.reshape(-1, 3), faces.reshape(-1, 3)


@ek.kernel
def _vec3_to_f32_2d(src: ek.array[ek.vec3], dst: ek.array[ek.float32, 2]):
    i = ek.tid()
    v = src[i]
    dst[i, 0] = v[0]
    dst[i, 1] = v[1]
    dst[i, 2] = v[2]


@ek.kernel
def _vec3i_to_i32_2d(src: ek.array[ek.vec3i], dst: ek.array[ek.int32, 2]):
    i = ek.tid()
    v = src[i]
    dst[i, 0] = v[0]
    dst[i, 1] = v[1]
    dst[i, 2] = v[2]


@ek.kernel
def _fill_identity_poses(dst: ek.array[ek.float32, 2], start: ek.int32):
    i = ek.tid()
    row = start + i
    dst[row, 0] = 0.0
    dst[row, 1] = 0.0
    dst[row, 2] = 0.0
    dst[row, 3] = 0.0
    dst[row, 4] = 0.0
    dst[row, 5] = 0.0
    dst[row, 6] = 1.0


@ek.kernel
def _copy_pose_rows(src: ek.array[ek.float32, 2], dst: ek.array[ek.float32, 2]):
    i = ek.tid()
    for k in range(7):
        dst[i, k] = src[i, k]


def _surface_geometry(mesh, material_id: int, device: str) -> RenderGeometry | None:
    if mesh.indices.size == 0:
        return None

    def convert(source, dtype, kernel):
        output = ek.empty((source.size, 3), dtype=dtype, device=device)
        ek.launch(kernel, dim=source.size, device=device, args=[source, output])
        return output

    return RenderGeometry(
        positions=convert(mesh.vertices, ek.float32, _vec3_to_f32_2d),
        indices=convert(mesh.indices, ek.int32, _vec3i_to_i32_2d),
        normals=None if mesh.normals is None else convert(mesh.normals, ek.float32, _vec3_to_f32_2d),
        material_id=material_id,
        geo_flag=GeoFlag.VISIBLE,
    )


def _secondary_geometries(sample, style: SecondaryDisplay, *, device, offset):
    geoms, mats = [], []
    radii, positions = sample.radii, sample.positions
    if (surface := style.surface) is not None:
        head = sample.kind == SECONDARY_FOAM_CARRIER
        if head.any():
            volumes = (4 * pi / 3) * (surface.radius_scale * radii[head]) ** 3
            mesh = surface.surface.extract(
                ek.array(positions[head], dtype=ek.vec3, device=device),
                ek.array(volumes, dtype=ek.float32, device=device),
                preserve_topology=True,
            )
            volume = _surface_geometry(mesh, offset, device)
            if volume is not None:
                geoms.append(volume)
                mats.append(surface.material)
    if (layer := style.discrete) is None:
        return geoms, mats
    selected = np.isin(sample.kind, layer.kinds)
    positions, radii = positions[selected], layer.radius_scale * radii[selected]
    if radii.size:
        vertices, faces = _particles_to_mesh(positions, radii)
        normals = np.tile(_unit_octahedron()[0], (len(radii), 1))
        geoms.append(
            RenderGeometry(
                positions=ek.array(vertices, dtype=ek.float32, device=device),
                indices=ek.array(faces, dtype=ek.int32, device=device),
                normals=ek.array(normals, dtype=ek.float32, device=device),
                material_id=offset + len(mats),
                geo_flag=GeoFlag.VISIBLE,
            )
        )
        mats.append(layer.material)
    return geoms, mats


def bind_secondary_displays(particle_entities):
    """Resolve at most one style for each visible, initialized gas pool."""
    owners: dict[_SecondarySource, SecondaryDisplay | None] = {}
    for entity in particle_entities:
        display = getattr(entity, "_display", None) or {}
        style = display.get("secondary_display")
        if (
            isinstance(entity, ParticleEntity)
            and isinstance(entity.solver, _SecondarySource)
            and entity.solver.secondary_enabled
        ):
            owners.setdefault(entity.solver, None)
        if style is not None:
            if entity.solver not in owners:
                raise ValueError(f"{entity.path}: secondary_display requires a secondary-enabled solver")
            if owners[entity.solver] is not None:
                raise ValueError(f"{entity.path}: secondary_display requires a unique owner per solver")
            owners[entity.solver] = style
    return tuple(
        (solver, style or SecondaryDisplay(discrete=SecondaryParticleLayer())) for solver, style in owners.items()
    )


def build_particle_render_geometries(
    particle_entities: tuple[Any, ...],
    *,
    env_id: int,
    device: str,
    material_offset: int,
) -> tuple[list[RenderGeometry], list[PBRMaterial]]:
    """Extract geometry and materials for one observed environment."""
    return _build_geometries(
        particle_entities, bind_secondary_displays(particle_entities), env_id, device, material_offset
    )


def _build_geometries(particle_entities, owners, env_id, device, material_offset):
    geoms: list[RenderGeometry] = []
    mats: list[PBRMaterial] = []
    for entity in particle_entities:
        display = getattr(entity, "_display", None) or {}
        mode = display.get("render_mode", "particles")
        surface = display.get("surface")
        material = display.get("material") or PBRMaterial()
        radius = float(display.get("particle_radius", 0.005))

        mat_id = material_offset + len(mats)
        mats.append(material)

        if mode == "surface" and surface is not None:
            mesh = entity.extract_surface(surface, env_ids=(env_id,))
            geometry = _surface_geometry(mesh, mat_id, device)
            if geometry is not None:
                geoms.append(geometry)
            continue
        else:
            pos = entity.get_positions(env_ids=(env_id,)).array.to_numpy().reshape(-1, 3)
            act = entity.get_active(env_ids=(env_id,)).array.to_numpy().reshape(-1)
            pts = pos[act != 0]
            if pts.shape[0] == 0:
                continue
            verts_np, faces_np = _particles_to_mesh(pts, radius)
            if verts_np.shape[0] == 0:
                continue
            pos_arr = ek.array(verts_np, dtype=ek.float32, device=device)
            idx_arr = ek.array(faces_np.reshape(-1, 3), dtype=ek.int32, device=device)
            nrm_arr = None

        geoms.append(
            RenderGeometry(
                positions=pos_arr,
                indices=idx_arr,
                normals=nrm_arr,
                material_id=mat_id,
                geo_flag=GeoFlag.VISIBLE,
            )
        )
    # Secondary pools cover all sources owned by one solver, including disjoint entity spans.
    for solver, style in owners:
        if style.surface is None and style.discrete is None:
            continue
        extra_geoms, extra_mats = _secondary_geometries(
            solver.get_secondary_particles(env_id=env_id), style, device=device, offset=material_offset + len(mats)
        )
        geoms.extend(extra_geoms)
        mats.extend(extra_mats)
    return geoms, mats


def build_particle_only_render_scene(
    cameras_fn: Callable[[int], Sequence[Any]],
    *,
    env_ids: tuple[int, ...],
    names: tuple[str, ...],
    device: str,
) -> RenderScene:
    """Build a minimal ``RenderScene`` (DomeLight + floor + cameras) for particle-only scenes."""
    floor_v, floor_f = box_primitive_mesh((4.0, 4.0, 0.01))
    floor_v = (floor_v + np.array([[0.0, 0.0, -0.01]], dtype=np.float32)).astype(np.float32)
    floor_geom = RenderGeometry(
        positions=ek.array(floor_v, dtype=ek.float32, device=device),
        indices=ek.array(floor_f.reshape(-1, 3), dtype=ek.int32, device=device),
        material_id=0,
        geo_flag=GeoFlag.VISIBLE,
    )
    identity_pose = np.zeros((1, 1, 7), dtype=np.float32)
    identity_pose[:, :, 6] = 1.0
    rigid_transforms = ek.array(identity_pose, dtype=ek.float32, device=device)
    rigid_geoms = [
        RenderRigidBodyGeometry(
            geoms_id=ek.array([0], dtype=ek.uint32, device=device),
            transforms=ek.array(identity_pose[0], dtype=ek.float32, device=device),
        )
    ]
    light_trans = ek.array(identity_pose, dtype=ek.float32, device=device)
    sensor_cams = [cam for env_id in env_ids for cam in cameras_fn(env_id)]
    rs = RenderScene(
        materials=[PBRMaterial(albedo=(0.82, 0.84, 0.88), roughness=0.65, metalness=0.0)],
        cameras_free=[sensor_cams[0]],
        cameras_sensor=sensor_cams,
        lights=[DomeLight(enable=True, intensity=1.2, color=(0.95, 0.97, 1.0))],
        light_trans=light_trans,
        base_geoms=[floor_geom],
        rigid_geoms=rigid_geoms,
        rigid_transforms=rigid_transforms,
    )
    rs.device = str(device)
    rs.camera_names = tuple(names)
    return rs


class ContinuumRenderSlot:
    """``RenderSlot``-compatible adapter for particle-only and hybrid rigid+particle scenes."""

    def __init__(
        self,
        render_scene: Any,
        config: RenderConfig,
        *,
        env_ids: tuple[int, ...],
        particle_entities: tuple[Any, ...],
        secondary_displays=None,
        body_poses: Any = None,
        revision: Any = lambda: 0,
        backend_factory: Any = None,
    ) -> None:
        """Initialize a render slot that injects dynamic particle/surface meshes alongside rigid geometry."""
        self.render_scene = render_scene
        self.config = config
        self.env_ids = tuple(env_ids)
        self.particle_entities = tuple(particle_entities)
        self._secondary_displays = (
            bind_secondary_displays(self.particle_entities) if secondary_displays is None else secondary_displays
        )
        self.body_poses = body_poses
        self.revision = revision
        self.backend_factory = backend_factory
        self._last_sync: tuple | None = None
        self.camera_names: tuple = ()
        self._backend: Any = None
        self._camera_indices: dict = {}
        self._static_base_geoms: tuple = ()
        self._static_materials: tuple = ()
        self._static_rigid_transforms: Any = None

    def _sync_particle_geometries(self, env_id: int) -> None:
        device = str(self.render_scene.device)
        dyn_geoms, dyn_mats = _build_geometries(
            self.particle_entities, self._secondary_displays, env_id, device, len(self._static_materials)
        )
        all_geoms = list(self._static_base_geoms) + dyn_geoms
        self.render_scene.base_geoms = all_geoms
        self.render_scene.materials = list(self._static_materials) + dyn_mats
        n_static = len(self._static_base_geoms)
        n_dyn = len(dyn_geoms)
        n_total = n_static + n_dyn
        if n_total == 0:
            return
        combined_tf = ek.empty((n_total, 7), dtype=ek.float32, device=device)
        if n_static > 0 and self._static_rigid_transforms is not None:
            ek.launch(_copy_pose_rows, dim=n_static, device=device, args=[self._static_rigid_transforms, combined_tf])
        elif n_static > 0:
            ek.launch(_fill_identity_poses, dim=n_static, device=device, args=[combined_tf, 0])
        if n_dyn > 0:
            ek.launch(_fill_identity_poses, dim=n_dyn, device=device, args=[combined_tf, n_static])
        self.render_scene.rigid_transforms = combined_tf
        self.render_scene.rigid_geoms = [
            RenderRigidBodyGeometry(
                geoms_id=ek.array(list(range(n_total)), dtype=ek.uint32, device=device),
                transforms=combined_tf,
            )
        ]

    def prepare(self, *, config: Any = None) -> None:
        """Prepare the underlying render backend and snapshot static scene geometry."""
        from lambdasim.rendering.backend import EktroRenderBackend

        self._last_sync = None
        self.config = config or self.config
        self.camera_names = tuple(self.render_scene.camera_names)
        self._static_base_geoms = tuple(getattr(self.render_scene, "base_geoms", ()))
        self._static_materials = tuple(getattr(self.render_scene, "materials", ()))
        rt = getattr(self.render_scene, "rigid_transforms", None)
        if rt is not None and rt.ndim == 2:
            self._static_rigid_transforms = rt
        self._sync_particle_geometries(self.env_ids[0])
        self._backend = self.backend_factory() if self.backend_factory is not None else EktroRenderBackend()
        self._backend.prepare(self.render_scene, config=self.config, device=str(self.render_scene.device))
        self._camera_indices = {
            (env, name): idx
            for idx, (env, name) in enumerate((env, name) for env in self.env_ids for name in self.camera_names)
        }

    def _render(self, env_id: int, camera: str, *, update: bool) -> dict[str, Any]:
        key = (env_id, self.revision())
        changed = False
        if update and self._last_sync != key:
            if self.body_poses is not None and hasattr(self.render_scene, "sync_rigid_poses"):
                self.render_scene.base_geoms = list(self._static_base_geoms)
                if self._static_rigid_transforms is not None:
                    self.render_scene.rigid_transforms = self._static_rigid_transforms
                self.render_scene.sync_rigid_poses(env_id, self.body_poses)
            self._sync_particle_geometries(env_id)
            ek.synchronize(str(self.render_scene.device))
            self._backend.prepare(self.render_scene, config=self.config, device=str(self.render_scene.device))
            self._last_sync = key
            changed = True
        return self._backend.render(camera_index=self._camera_indices[env_id, camera], scene_changed=changed)

    def warmup(self, count: int | None = None) -> None:
        """Render warmup frames for every bound environment and camera."""
        n = self.config.warmup_frames if count is None else int(count)
        for env_id in self.env_ids:
            for camera in self.camera_names:
                for frame in range(n):
                    self._render(env_id, camera, update=frame == 0)

    def capture_outputs(self, *, env_id: int | None = None, camera: str | None = None) -> dict[str, Any]:
        """Synchronize latest rigid/particle state and render all requested output buffers."""
        env_id = self.env_ids[0] if env_id is None else env_id
        camera = self.camera_names[0] if camera is None else camera
        return self._render(env_id, camera, update=True)

    def capture(self, *, env_id: int | None = None, camera: str | None = None) -> Any:
        """Render and return the color image buffer for the requested environment and camera."""
        return self.capture_outputs(env_id=env_id, camera=camera)["color"]

    def close(self) -> None:
        """Release the underlying render backend."""
        if self._backend is not None:
            self._backend.close()
            self._backend = None


def create_continuum_render_slot(
    scene: Any,
    desc: Any,
    cameras_fn: Callable[[int], Sequence[Any]],
    *,
    config: RenderConfig,
    device: str,
    env_ids: tuple[int, ...],
    names: tuple[str, ...],
    static_cache: RenderStaticCache,
    sources: Sequence[Any],
    particle_entities: tuple[Any, ...],
    secondary_displays=None,
    body_poses: Any,
    revision: Callable[[], Any],
    backend_factory: Callable[[], Any],
) -> ContinuumRenderSlot:
    """Create a ``ContinuumRenderSlot`` for particle-only or hybrid rigid+particle scenes."""
    if desc is None and not sources:
        template: Any = build_particle_only_render_scene(
            cameras_fn,
            env_ids=env_ids,
            names=names,
            device=device,
        )
    else:
        template = RenderTemplate.from_scene(
            scene,
            desc,
            cameras_fn,
            device=device,
            env_ids=env_ids,
            names=names,
            static_cache=static_cache,
            sources=sources,
        )
    return ContinuumRenderSlot(
        template,
        config,
        env_ids=env_ids,
        particle_entities=particle_entities,
        secondary_displays=secondary_displays,
        body_poses=body_poses,
        revision=revision,
        backend_factory=backend_factory,
    )
