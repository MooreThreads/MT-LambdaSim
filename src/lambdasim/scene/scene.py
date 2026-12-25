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

"""Declare and run simulation batches with a common solver and camera schedule."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar, overload

if TYPE_CHECKING:
    from typing_extensions import Self

import ektro as ek
import numpy as np
from scipy.spatial.transform import Rotation

from lambdasim import procedural_content as _procedural_content
from lambdasim.assets.deformable.binding import find_soft_render_binding
from lambdasim.assets.registry import Asset, AssetLoader
from lambdasim.assets.rigid.kinematics import body_owners_by_entity, joint_si_limits
from lambdasim.assets.rigid.primitives import CompiledEntity, PrimitiveSpec, RigidImporter
from lambdasim.assets.usd.material_schema import material_description_from_sdr
from lambdasim.components import ops as _component_ops
from lambdasim.components.base import Component, ComponentEventCallback, ComponentKey
from lambdasim.core.group import PhysicsGroup
from lambdasim.core.selection import AssetFilter
from lambdasim.core.simdata import SimData
from lambdasim.core.types import StepContext
from lambdasim.entities.base import Entity, _EntitySpec
from lambdasim.entities.deformable import SoftEntity
from lambdasim.entities.particle import FluidEntity, ParticleEntity
from lambdasim.entities.rigid import RigidEntity
from lambdasim.gaussian.data import (
    CoordinateConvention,
    GaussianDisplayConfig,
    GaussianSplatBuffer,
    GaussianSplatData,
    coordinate_convention_mat44,
)
from lambdasim.kinematics.ik_solver import KinematicModel
from lambdasim.kinematics.kernels import (
    fk_batch_kernel,
    kinematic_reset_rows_kernel,
    kinematic_zero_rows_kernel,
)
from lambdasim.rendering.continuum import SecondaryDisplay
from lambdasim.rendering.source import CameraSpec, HeadlessSensorSet, RenderSource
from lambdasim.profiling import profile_phase
from lambdasim.rendering.types import (
    DirectionalLight,
    DiskLight,
    DomeLight,
    PointLight,
    RectLight,
    SphereLight,
    SupportedLight,
    ViewportCameraInfo,
    ViewportCameraPose,
)
from lambdasim.scene import material_ops as _material_ops
from lambdasim.scene.material_asset import MaterialAsset, clone_material_description
from lambdasim.scene.observation import ObservationRequest
from lambdasim.scene.plan import SceneReady
from lambdasim.scene.usd_io import (
    clone_geo_domain_shallow,
    load_scene_usd,
    resolve_entity_paths as _resolve_entity_paths,
    save_scene_usd,
)

_TComponent = TypeVar("_TComponent", bound=Component)


def _normalize_initial_transform(
    value: Any,
) -> tuple[float, float, float, float, float, float, float] | None:
    """Normalize an optional mount transform to ``(px, py, pz, qx, qy, qz, qw)``."""
    if value is None:
        return None
    if hasattr(value, "p") and hasattr(value, "q"):
        p = value.p
        q = value.q
        values = (
            float(p[0]),
            float(p[1]),
            float(p[2]),
            float(q[0]),
            float(q[1]),
            float(q[2]),
            float(q[3]),
        )
    else:
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape == (4, 4):
            rot_mat = arr[:3, :3].copy()
            norms = np.linalg.norm(rot_mat, axis=0)
            if np.any(norms <= 1e-12):
                raise ValueError("initial_transform matrix has degenerate basis columns")
            rot_mat /= norms
            quat = Rotation.from_matrix(rot_mat).as_quat()
            values = (
                float(arr[0, 3]),
                float(arr[1, 3]),
                float(arr[2, 3]),
                float(quat[0]),
                float(quat[1]),
                float(quat[2]),
                float(quat[3]),
            )
        elif arr.shape == (7,):
            values = tuple(float(v) for v in arr.tolist())
        else:
            raise ValueError(
                "initial_transform must be a 7-tuple (px, py, pz, qx, qy, qz, qw), 4x4 matrix, or transform"
            )
    if not all(math.isfinite(v) for v in values):
        raise ValueError("initial_transform values must be finite")
    q_norm = math.sqrt(sum(v * v for v in values[3:]))
    if q_norm <= 1e-12:
        raise ValueError("initial_transform quaternion must have non-zero norm")
    return (
        values[0],
        values[1],
        values[2],
        values[3] / q_norm,
        values[4] / q_norm,
        values[5] / q_norm,
        values[6] / q_norm,
    )


def _resolve_mount_transform(
    *,
    initial_transform: Any = None,
    pos: Sequence[float] | None = None,
    quat: Sequence[float] | None = None,
) -> tuple[float, float, float, float, float, float, float] | None:
    """Resolve mutually exclusive ``initial_transform`` or ``pos``/``quat`` into a 7-tuple."""
    if initial_transform is not None and (pos is not None or quat is not None):
        raise ValueError("pass either initial_transform or pos/quat, not both")
    if initial_transform is not None:
        return _normalize_initial_transform(initial_transform)
    if pos is None and quat is None:
        return None
    resolved_pos = (0.0, 0.0, 0.0) if pos is None else tuple(pos)
    resolved_quat = (0.0, 0.0, 0.0, 1.0) if quat is None else tuple(quat)
    if len(resolved_pos) != 3:
        raise ValueError("pos must contain three values")
    if len(resolved_quat) != 4:
        raise ValueError("quat must contain four XYZW values")
    return _normalize_initial_transform((*resolved_pos, *resolved_quat))


def _reject_physics_only_args(
    kind: str,
    *,
    static: bool | None = None,
    mass: float | None = None,
    density: float | None = None,
    friction: Sequence[float] = (),
) -> None:
    """Raise ``ValueError`` when physics-only arguments are supplied with ``physics=False``."""
    provided: list[str] = []
    if static is not None:
        provided.append("static")
    if mass is not None:
        provided.append("mass")
    if density is not None:
        provided.append("density")
    if friction:
        provided.append("friction")
    if provided:
        joined = ", ".join(provided)
        raise ValueError(f"add_{kind}(..., physics=False) does not accept physics parameters: {joined}")


def _build_primitive_visual_domain(
    spec: PrimitiveSpec,
    *,
    color: tuple[float, float, float],
    res_x: int = 2,
    res_y: int = 2,
    segments: int = 32,
    rings: int = 16,
) -> ek.GeoDomain:
    """Derive the visual ``ek.GeoDomain`` from a single ``PrimitiveSpec`` source of truth."""
    if spec.kind == "plane":
        return _procedural_content.create_plane(
            width=2.0 * float(spec.size[0]),
            length=2.0 * float(spec.size[1]),
            res_x=res_x,
            res_y=res_y,
            path="/Plane",
            color=color,
            device="cpu",
        )
    if spec.kind == "box":
        return _procedural_content.create_box(
            spec.size,
            path="/Box",
            color=color,
            device="cpu",
        )
    if spec.kind == "sphere":
        return _procedural_content.create_sphere(
            radius=float(spec.size[0]),
            segments=segments,
            rings=rings,
            path="/Sphere",
            color=color,
            device="cpu",
        )
    if spec.kind == "cylinder":
        return _procedural_content.create_cylinder(
            radius=float(spec.size[0]),
            height=2.0 * float(spec.size[1]),
            axis="Z",
            segments=segments,
            path="/Cylinder",
            color=color,
            device="cpu",
        )
    raise ValueError(f"unsupported primitive kind: {spec.kind!r}")


def _camera_display_name(path: str) -> str:
    """Return the trailing segment of a scene camera path for UI labels."""
    stripped = path.rstrip("/")
    if "/" in stripped:
        return stripped.rsplit("/", 1)[-1]
    return stripped


class _KinematicRigidRuntime:
    """Internal pure-Ektro FK runtime backing kinematic=True rigid entities without a dynamics solver."""

    def __init__(
        self,
        scene: Scene,
        sim_data: SimData,
        compiled_rigid_by_env: tuple[CompiledEntity, ...],
        *,
        device: str,
    ) -> None:
        if not compiled_rigid_by_env:
            raise ValueError("_KinematicRigidRuntime requires compiled rigid descriptions")
        description = compiled_rigid_by_env[0].description
        self._device = device
        self._num_envs = scene.num_envs
        self._model = KinematicModel.from_rigid_description(description, device=device)

        nq = self._model.nq
        nv = self._model.nv
        nbody = len(self._model.link_paths)
        nu = len(self._model.actuated_joint_paths)

        self._initial_qpos = (
            ek.array(self._model.initial_qpos, dtype=ek.float32, device=device)
            if nq > 0
            else ek.zeros((0,), dtype=ek.float32, device=device)
        )
        self._qpos = ek.zeros((self._num_envs, nq), dtype=ek.float32, device=device)
        self._qvel = ek.zeros((self._num_envs, nv), dtype=ek.float32, device=device)
        self._body_world = ek.zeros((self._num_envs, nbody), dtype=ek.mat44, device=device)
        self._body_q = ek.zeros((self._num_envs, nbody, 7), dtype=ek.float32, device=device)
        self._body_qd = ek.zeros((self._num_envs, nbody, 6), dtype=ek.float32, device=device)
        self._joint_target_pos = ek.zeros((self._num_envs, nu), dtype=ek.float32, device=device)
        self._joint_target_vel = ek.zeros((self._num_envs, nu), dtype=ek.float32, device=device)
        self._env_mask = ek.zeros((self._num_envs,), dtype=ek.int32, device=device)

        owners = body_owners_by_entity(description, tuple(scene._entities))
        joints = {joint.path: joint for joint in description.joints}
        acts = {act.path: act for act in description.actuators}
        actuated_set = set(self._model.actuated_joint_paths)

        q_starts: dict[str, int] = {}
        v_starts: dict[str, int] = {}
        act_starts: dict[str, int] = {}
        q_cursor = 0
        v_cursor = 0
        act_cursor = 0
        for jp in self._model.joint_paths:
            joint = joints[jp]
            nq_j, nv_j = {"free": (7, 6), "ball": (4, 3)}.get(joint.joint_type, (1, 1))
            q_starts[jp] = q_cursor
            v_starts[jp] = v_cursor
            if jp in actuated_set:
                act_starts[jp] = act_cursor
                act_cursor += nq_j
            q_cursor += nq_j
            v_cursor += nv_j

        for entity in scene.entities:
            if entity.kind != "rigid":
                continue
            path = entity.path
            bodies = [idx for idx, bp in enumerate(self._model.link_paths) if owners.get(bp) == path]
            qs: list[int] = []
            vs: list[int] = []
            pt: list[int] = []
            vt: list[int] = []
            entity_joint_paths: list[str] = []
            entity_actuated_joint_paths: list[str] = []
            entity_dof_limits: list[tuple[float, float]] = []
            entity_actuated_dof_limits: list[tuple[float, float]] = []

            for jp in self._model.joint_paths:
                joint = joints[jp]
                if owners.get(joint.child_body_path) != path:
                    continue
                nq_j, nv_j = {"free": (7, 6), "ball": (4, 3)}.get(joint.joint_type, (1, 1))
                qs.extend(range(q_starts[jp], q_starts[jp] + nq_j))
                vs.extend(range(v_starts[jp], v_starts[jp] + nv_j))
                entity_joint_paths.append(jp)
                limits_si = joint_si_limits(joint)
                entity_dof_limits.extend(limits_si)
                if jp in actuated_set:
                    pt.extend(range(act_starts[jp], act_starts[jp] + nq_j))
                    vt.extend(range(act_starts[jp], act_starts[jp] + nq_j))
                    entity_actuated_joint_paths.append(jp)
                    entity_actuated_dof_limits.extend(limits_si)

            entity_actuator_paths = tuple(
                ap
                for ap in self._model.actuator_paths
                if ap in acts and owners.get(joints[acts[ap].joint_path].child_body_path) == path
            )
            entity._bind_topology_metadata(
                link_paths=tuple(self._model.link_paths[idx] for idx in bodies),
                joint_paths=tuple(entity_joint_paths),
                actuated_joint_paths=tuple(entity_actuated_joint_paths),
                actuator_paths=entity_actuator_paths,
                dof_limits=tuple(entity_dof_limits),
                actuated_dof_limits=tuple(entity_actuated_dof_limits),
            )
            for field, array, cols in (
                ("qpos", self._qpos, qs),
                ("qvel", self._qvel, vs),
                ("body_q", self._body_q, bodies),
                ("body_qd", self._body_qd, bodies),
                ("joint_target_pos", self._joint_target_pos, pt),
                ("joint_target_vel", self._joint_target_vel, vt),
            ):
                sim_data.bind_group(path, entity._spec.group_id, field, array, cols, owner="kinematic")

        self.reset(env_ids=tuple(range(self._num_envs)))

    def _upload_mask(
        self,
        env_ids: tuple[int, ...],
    ) -> None:
        selected = set(env_ids)
        mask = [1 if idx in selected else 0 for idx in range(self._num_envs)]
        self._env_mask.assign(ek.array(mask, dtype=ek.int32, device=self._device))

    def reset(
        self,
        *,
        env_ids: tuple[int, ...],
    ) -> None:
        if not env_ids:
            return
        self._upload_mask(env_ids)
        if self._model.nq > 0:
            ek.launch(
                kinematic_reset_rows_kernel,
                dim=(self._num_envs, self._model.nq),
                args=[self._initial_qpos, self._env_mask, self._qpos],
                device=self._device,
            )
        if self._model.nv > 0:
            ek.launch(
                kinematic_zero_rows_kernel,
                dim=(self._num_envs, self._model.nv),
                args=[self._env_mask, self._qvel],
                device=self._device,
            )
        self.forward(env_ids=env_ids)

    def forward(
        self,
        *,
        env_ids: tuple[int, ...],
    ) -> None:
        if not env_ids or not self._model.link_paths:
            return
        self._upload_mask(env_ids)
        ek.launch(
            fk_batch_kernel,
            dim=self._num_envs,
            args=[
                self._model.device_data,
                self._qpos,
                self._env_mask,
                self._body_world,
                self._body_q,
            ],
            device=self._device,
        )

    def close(self) -> None:
        self._qpos = None
        self._qvel = None
        self._body_world = None
        self._body_q = None
        self._body_qd = None
        self._joint_target_pos = None
        self._joint_target_vel = None
        self._env_mask = None
        self._initial_qpos = None


class Scene:
    """Orchestrate entities, physics solvers, device fields, and camera groups across parallel environments.

    A ``Scene`` is the central container of a simulation batch. Every logical actor in the world
    (for example a dual-arm robot, a tabletop, or a grasped object) is declared once as an ``Entity``
    and backed by an immutable ``Asset``, regardless of whether the scene runs ``1`` or ``4096``
    parallel environments. No Python actor objects are duplicated per environment.

    Lifecycle phases:
        1. **Configuring** (before ``finalize``): ``add_rigid``, ``add_box``, ``add_sphere``,
           ``add_table``, ``add_soft``, ``add_fluid``, ``add_visual``, ``add_camera``, and
           ``add_solver`` record lightweight host declarations without allocating solver or
           renderer GPU memory.
        2. **Ready** (after ``finalize``): ``finalize`` resolves per-environment asset variants, compiles
           topology-compatible batches into ``PhysicsGroup`` runtimes, publishes non-owning per-entity
           slices in ``SimData``, and locks the scene structure. ``reset``, ``set_control``, ``step``,
           ``forward``, and ``observe`` then operate in bulk or on selected ``env_ids``.
        3. **Closed** (after ``close``): captured execution graphs and solver buffers are released in
           reverse dependency order, and outstanding ``FieldView`` handles and external consumers expire.

    Physics and rendering stay decoupled: ``step`` advances numerical state without rendering frames,
    and external ``SceneSampler`` consumers (such as ``LambdaRender``) read committed ``SimData`` state.
    """

    def __init__(
        self,
        num_envs: int = 1,
        *,
        gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
    ) -> None:
        """Initialize an empty scene in the ``configuring`` state.

        LambdaSim uses a right-handed Z-up world coordinate system (``+Z`` up). ``Scene.gravity``
        is the single source of truth for world gravity shared across all registered solvers.

        Args:
            num_envs: Number of parallel environments ``W`` managed by this scene (default ``1``).
            gravity: World-frame gravity vector in ``[m/s^2]`` under the right-handed Z-up
                convention. Defaults to ``(0.0, 0.0, -9.81)``.

        Raises:
            ValueError: If ``num_envs`` is not a positive integer or ``gravity`` is not a finite 3-vector.
        """
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs <= 0:
            raise ValueError("num_envs must be a positive integer")

        self._entities: dict[str, Entity] = {}
        self._solvers_by_group: dict[str, Any] = {}
        self._solvers_by_group_all: dict[str, tuple[Any, ...]] = {}
        self._solvers: list[Any] = []
        self._kinematic_rigid_runtime: _KinematicRigidRuntime | None = None
        self._physics_groups: dict[str, PhysicsGroup] = {}
        self._lights: list[Any] = []
        self._light_revision: int = 0
        self._camera_specs: dict[str, CameraSpec] = {}
        self._render_sources: dict[str, RenderSource] = {}
        self._render_sources_by_group: dict[str, dict[str, RenderSource]] = {}
        self._pre_step_callbacks: list[Callable[[StepContext], None]] = []
        self._step_completed_callbacks: list[Callable[[StepContext], None]] = []
        self._sim_data: SimData | None = None
        self._num_envs: int = num_envs
        self._device: str | None = None
        self._ready = None
        self._state = "configuring"
        self._sealed_error: BaseException | None = None
        self._step_index = 0
        self._primitive_specs: list[PrimitiveSpec] = []
        self._asset_loader = AssetLoader()
        # World coordinate convention: right-handed Z-up (+Z is up, default gravity is -9.81 along Z).
        self.gravity = gravity

        # ======== engine interface member ========
        self._material_library_domain: ek.GeoDomain = ek.GeoDomain()
        self._material_assets: dict[int, MaterialAsset] = {}

        # ======== component interface member ========
        self._components: dict[ComponentKey, list[Component]] = {}
        self._unknown_components: dict[ComponentKey, dict[str, Any]] = {}
        self._component_callbacks: list[ComponentEventCallback] = []

    # ------------------------------------------------------------------------------------
    # ----------------------------------- properties -------------------------------------
    # ------------------------------------------------------------------------------------

    @property
    def sim_data(self) -> SimData:
        """Return canonical runtime storage after successful finalize."""
        if self._sim_data is None:
            raise RuntimeError("Scene is not finalized")
        return self._sim_data

    @property
    def num_envs(self) -> int:
        """Return the number of parallel environments declared for this scene."""
        return self._num_envs

    @property
    def finalized(self) -> bool:
        """Report whether the scene has live solver resources."""
        return self._state == "ready"

    @property
    def entities(self) -> tuple[Entity, ...]:
        """Return the logical entities in declaration order."""
        return tuple(self._entities.values())

    @property
    def physics_groups(self) -> tuple[PhysicsGroup, ...]:
        """Return the batches compiled for physics."""
        return tuple(self._physics_groups.values())

    @property
    def gravity(self) -> tuple[float, float, float]:
        """Return the world-frame gravity vector in ``[m/s^2]``."""
        return self._gravity

    @gravity.setter
    def gravity(
        self,
        value: tuple[float, float, float],
    ) -> None:
        """Update world gravity [m/s^2] while the scene is still configuring."""
        if self._state != "configuring":
            raise RuntimeError("Scene.gravity can only be changed before finalize()")
        values = tuple(float(v) for v in value)
        if len(values) != 3 or not all(math.isfinite(v) for v in values):
            raise ValueError(f"gravity must be a finite 3-vector in [m/s^2], got {value!r}")
        self._gravity = (values[0], values[1], values[2])

    def get_entity(
        self,
        name: str,
    ) -> Entity:
        """Return one declared entity handle by its unique logical scene name.

        Args:
            name: Logical entity identifier supplied or auto-generated at declaration time.

        Returns:
            The matching ``Entity`` (or subclass such as ``RigidEntity``) handle.

        Raises:
            ValueError: If ``name`` is not a non-empty string.
            KeyError: If no entity with ``name`` exists in this scene.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("entity name must be a non-empty string")
        try:
            return self._entities[name]
        except KeyError as exc:
            raise KeyError(f"unknown entity name: {name!r}") from exc

    def entities_by_tag(
        self,
        tag: str,
    ) -> tuple[Entity, ...]:
        """Return all declared entities carrying ``tag`` in declaration order.

        Args:
            tag: Non-empty logical tag string attached via ``add_*`` ``tags=...``.

        Returns:
            Tuple of matching ``Entity`` handles in scene declaration order.

        Raises:
            TypeError: If ``tag`` is not a string.
            ValueError: If ``tag`` is empty or whitespace-only.
        """
        if not isinstance(tag, str):
            raise TypeError("tag must be a string")
        if not tag.strip():
            raise ValueError("tag must be a non-empty string")
        return tuple(entity for entity in self._entities.values() if tag in entity.tags)

    # ------------------------------------------------------------------------------------
    # --------------------------- entity & asset declarations ----------------------------
    # ------------------------------------------------------------------------------------

    def _add_entity(
        self,
        entity: Entity,
        *,
        restore_components: bool = True,
    ) -> Entity:
        if self._state != "configuring":
            raise RuntimeError("entities can only be added before finalize")
        if entity.name in self._entities:
            raise ValueError(f"duplicate entity name: {entity.name!r}")
        self._entities[entity.name] = entity
        if restore_components:
            try:
                _component_ops.restore_entity_domain_components(self, entity)
            except BaseException:
                self._entities.pop(entity.name, None)
                raise
        return entity

    def _auto_name(self, prefix: str, source: Any = None, variants: Any = None) -> str:
        base = prefix
        candidate = source
        if candidate is None and isinstance(variants, Sequence) and not isinstance(variants, (str, bytes, Path)):
            candidate = variants[0] if variants else None
        if isinstance(candidate, (str, Path)):
            stem = Path(candidate).stem
            if stem:
                base = stem
        if base not in self._entities:
            return base
        index = 1
        while f"{base}_{index}" in self._entities:
            index += 1
        return f"{base}_{index}"

    def _load_one_source(
        self,
        source: Any,
        *,
        allow_geo_domain: bool = False,
        load_cameras: bool = True,
    ) -> Asset:
        if isinstance(source, Asset):
            return source
        if isinstance(source, ek.GeoDomain):
            if not allow_geo_domain:
                raise TypeError(
                    "add_rigid does not accept a bare GeoDomain without physics metadata; "
                    "use add_plane/add_box/add_sphere/add_cylinder or a USD/Asset source"
                )
            source_format = str(getattr(source, "source_format", "") or "geo_domain")
            return Asset.from_geo_domain(
                source,
                source_uri=f"geo_domain://{id(source)}",
                source_format=source_format,
            )
        if isinstance(source, (str, Path)):
            if Path(source).suffix.lower() == ".urdf":
                return self._asset_loader.from_urdf(source)
            return self._asset_loader.from_usd(source, load_cameras=load_cameras)
        expected = "a file path, Asset, or GeoDomain" if allow_geo_domain else "a file path or Asset"
        raise TypeError(f"expected {expected}, got {type(source).__name__}")

    def _resolve_source(
        self,
        source: str | Path | Asset | ek.GeoDomain | None = None,
        *,
        variants: Sequence[str | Path | Asset | ek.GeoDomain] | None = None,
        variant_ids: Sequence[int] | None = None,
        allow_geo_domain: bool = False,
        load_cameras: bool = True,
    ) -> tuple[Asset, tuple[Asset, ...] | None]:
        """Validate, load, and expand ``source`` / ``variants`` / ``variant_ids`` for one entity.

        Shared input normalizer for ``add_rigid``, ``add_soft``, and ``add_visual``. Validates
        mutual exclusivity and length against ``self._num_envs``, loads each unique source into an
        immutable ``Asset`` (reusing cached loads across repeated ``variant_ids``), and folds
        homogeneous variant lists back to the shared-asset path.

        Args:
            source: Single asset path, ``Asset``, or ``GeoDomain`` (visual only) shared by all ENVs.
                Mutually exclusive with ``variants``.
            variants: Optional sequence of per-ENV asset sources.
            variant_ids: Optional length-``num_envs`` index sequence mapping each ENV to an entry
                in ``variants``. Requires ``variants``; when omitted, ``len(variants)`` must equal
                ``num_envs`` for direct 1-to-1 mapping.
            allow_geo_domain: When ``True``, accept bare ``ek.GeoDomain`` sources.
            load_cameras: Forwarded to ``AssetLoader.from_usd`` when loading USD file paths.

        Returns:
            A ``(representative_asset, per_env_assets)`` pair:
                - ``representative_asset``: Canonical ``Asset`` stored on ``_EntitySpec`` (the
                  shared asset for homogeneous entities, or ENV 0's asset for heterogeneous ones).
                - ``per_env_assets``: Length-``num_envs`` tuple of resolved ``Asset`` instances when
                  at least two ENVs use distinct assets, or ``None`` when all ENVs share the same
                  asset.
        """
        if source is not None and variants is not None:
            raise ValueError("pass either source or variants, not both")
        if source is None and variants is None:
            raise ValueError("either source or variants is required")

        if source is not None:
            if variant_ids is not None:
                raise ValueError("variant_ids requires variants=")
            if isinstance(source, Sequence) and not isinstance(source, (str, bytes, bytearray, Path)):
                raise TypeError(
                    "source expects a single asset path; use variants=... for per-ENV heterogeneous variants, "
                    "or call add_* separately for multiple entities"
                )
            return self._load_one_source(
                source,
                allow_geo_domain=allow_geo_domain,
                load_cameras=load_cameras,
            ), None

        if isinstance(variants, (str, bytes, bytearray, Path, Asset, ek.GeoDomain)) or not isinstance(
            variants,
            Sequence,
        ):
            raise TypeError("variants must be a sequence of asset paths")
        items = tuple(variants)
        if not items:
            raise ValueError("variants must not be empty")

        if variant_ids is None:
            if len(items) != self._num_envs:
                raise ValueError(
                    f"expected {self._num_envs} variants to match Scene(num_envs={self._num_envs}), "
                    f"got {len(items)}; pass variant_ids of length {self._num_envs} to map variants across ENVs"
                )
            per_env = tuple(
                self._load_one_source(
                    item,
                    allow_geo_domain=allow_geo_domain,
                    load_cameras=load_cameras,
                )
                for item in items
            )
        else:
            ids = tuple(variant_ids)
            if len(ids) != self._num_envs:
                raise ValueError(f"variant_ids length {len(ids)} does not match Scene(num_envs={self._num_envs})")
            if any(isinstance(idx, bool) or not isinstance(idx, int) or idx < 0 or idx >= len(items) for idx in ids):
                raise ValueError(f"variant_ids entries must be integers in [0, {len(items)})")
            loaded_cache: dict[int, Asset] = {}
            per_env_list: list[Asset] = []
            for idx in ids:
                if idx not in loaded_cache:
                    loaded_cache[idx] = self._load_one_source(
                        items[idx],
                        allow_geo_domain=allow_geo_domain,
                        load_cameras=load_cameras,
                    )
                per_env_list.append(loaded_cache[idx])
            per_env = tuple(per_env_list)

        if len({item.key for item in per_env}) == 1:
            return per_env[0], None
        return per_env[0], per_env

    def _resolve_mesh_path(self, asset: Asset, path: str) -> str:
        """Return one exact Mesh view path or fail without guessing."""

        if not isinstance(path, str) or not path:
            raise ValueError("mesh path must be a non-empty string")
        domain = asset.geo_domain
        if domain is None:
            raise ValueError(f"{asset.source_uri}: mesh selection requires a GeoDomain")
        matches = [
            view.path
            for view in (domain.get_view(index) for index in range(domain.num_geo_views()))
            if view.path == path and view.attributes.get("usd_geometry_type") == "Mesh"
        ]
        if len(matches) != 1:
            raise ValueError(f"{asset.source_uri}: expected one Mesh view at {path!r}, found {len(matches)}")
        return matches[0]

    def add_rigid(
        self,
        source: str | Path | Asset | None = None,
        *,
        variants: Sequence[str | Path | Asset] | None = None,
        variant_ids: Sequence[int] | None = None,
        name: str | None = None,
        filter: AssetFilter | None = None,
        visual_filter: AssetFilter | None = None,
        static: bool = False,
        kinematic: bool = False,
        visible: bool = True,
        load_cameras: bool = True,
        initial_transform: Any = None,
        pos: tuple[float, float, float] | None = None,
        quat: tuple[float, float, float, float] | None = None,
        tags: Sequence[str] = (),
    ) -> RigidEntity:
        """Declare one logical rigid body or articulated entity across all environments of this scene.

        Each call registers a single logical actor slot (for example a robot, a target bottle, or one
        clutter slot). Multiple distinct objects inside the same environment (such as a bottle and a mug
        on the same table) must be added with separate ``add_rigid`` calls. Use ``variants`` (and
        optionally ``variant_ids``) when the same logical slot uses different assets across parallel
        environments (heterogeneous per-world batching).

        Grouping behavior:
            - **PhysicsGroup**: All variants of one logical entity must share a compatible kinematic
              tree (same bodies/joints/DOFs), while collision mesh counts, shapes, masses, and inertias
              may differ. Compatible variants compile into a single ``PhysicsGroup`` with aligned
              collision slots masked by ``geom_active[W, ngeom]``.
            - **RenderGroup**: Environments whose combined per-entity asset keys are identical share
              one ``RenderGroup`` and resident native renderer template. Passing the same
              ``variant_ids`` to multiple heterogeneous entities keeps the render-group count bounded.

        Args:
            source: Single USD file path shared identically by all ``Scene.num_envs`` environments
                (shared-world mode). Mutually exclusive with ``variants``; passing a sequence to
                ``source`` raises ``TypeError``.
            variants: Sequence of candidate USD file paths for heterogeneous per-world variants of
                this logical entity slot (mutually exclusive with ``source``). When ``variant_ids`` is
                omitted, ``len(variants)`` must equal ``Scene.num_envs`` and ENV ``i`` uses
                ``variants[i]``. Duplicate paths are automatically deduplicated in the asset cache.
            variant_ids: Optional sequence of ``Scene.num_envs`` integer indices in
                ``[0, len(variants))`` mapping each environment ``i`` to ``variants[variant_ids[i]]``.
                Use this when ``K`` unique assets are shared across ``N`` environments (for example,
                64 environments grouped into 16 render groups of 4 environments each). Requires
                ``variants``.
            name: Optional unique logical entity name within this scene (auto-generated if omitted).
                This is purely a scene-level handle identifier and is independent of internal USD prim
                paths.
            filter: Optional ``AssetFilter`` selecting an internal USD subtree for rigid physics.
            visual_filter: Optional override ``AssetFilter`` for visual geometry. When ``None``,
                physics colliders are excluded automatically whenever dedicated visual meshes exist.
            static: When ``True``, fix all bodies of this entity to the world frame.
            visible: When ``False``, exclude this entity from rendering.
            load_cameras: When ``True``, import cameras authored in USD sources.
            initial_transform: Optional root mount transform with position ``[m]`` and XYZW quaternion,
                or one such transform per environment.
            tags: Optional sequence of logical tags attached to this entity for ``entities_by_tag()``.

        Returns:
            Handle for reading and writing this entity's slices across all environments.

        Examples:
            1. Shared-world (all 64 ENVs share one robot and one bottle -> 1 PhysicsGroup, 1 RenderGroup)::

                scene = Scene(num_envs=64)
                robot = scene.add_rigid("aloha-agilex.usda", name="robot")
                bottle = scene.add_rigid("001_bottle_0.usda", name="bottle")
                scene.finalize(device="musa:0")

            2. Per-world 1-to-1 variants (4 ENVs, each with its own bottle and clutter object ->
               1 PhysicsGroup, up to 4 RenderGroups)::

                scene = Scene(num_envs=4)
                bottle = scene.add_rigid(
                    variants=["bottle_0.usda", "bottle_1.usda", "bottle_2.usda", "bottle_3.usda"],
                    name="bottle",
                )
                clutter_0 = scene.add_rigid(
                    variants=["apple.usda", "stapler.usda", "box.usda", "teapot.usda"],
                    name="clutter_0",
                )
                scene.finalize(device="musa:0")

            3. Per-world grouped reuse (64 ENVs sharing K=16 unique assets in groups of 4 ->
               1 PhysicsGroup, exactly 16 RenderGroups)::

                scene = Scene(num_envs=64)
                group_of_env = [env_id // 4 for env_id in range(64)]
                bottle = scene.add_rigid(
                    variants=unique_16_bottles,
                    variant_ids=group_of_env,
                    name="bottle",
                )
                clutter_0 = scene.add_rigid(
                    variants=unique_16_clutters,
                    variant_ids=group_of_env,
                    name="clutter_0",
                )
                scene.finalize(device="musa:0")
        """
        transforms_by_env = None
        if initial_transform is not None and (pos is not None or quat is not None):
            raise ValueError("pass either initial_transform or pos/quat, not both")
        if isinstance(initial_transform, (list, tuple, np.ndarray)) and np.shape(initial_transform)[1:] in (
            (7,),
            (4, 4),
        ):
            if len(initial_transform) != self.num_envs:
                raise ValueError("Per-environment initial_transform requires one transform per environment")
            transforms = tuple(_normalize_initial_transform(value) for value in initial_transform)
            normalized_transform = transforms[0]
            if any(value != normalized_transform for value in transforms):
                transforms_by_env = transforms
        else:
            normalized_transform = _resolve_mount_transform(
                initial_transform=initial_transform,
                pos=pos,
                quat=quat,
            )
        if filter is not None and not isinstance(filter, AssetFilter):
            raise TypeError("filter must be an AssetFilter or None")
        if visual_filter is not None and not isinstance(visual_filter, AssetFilter):
            raise TypeError("visual_filter must be an AssetFilter or None")
        if type(kinematic) is not bool:
            raise TypeError("kinematic must be a bool")
        if static and kinematic:
            raise ValueError("add_rigid: static=True and kinematic=True are mutually exclusive")

        entity_name = self._auto_name("rigid", source, variants) if name is None else name
        asset, per_env_assets = self._resolve_source(
            source,
            variants=variants,
            variant_ids=variant_ids,
            load_cameras=load_cameras,
        )
        spec = _EntitySpec(
            name=entity_name,
            kind="rigid",
            asset=asset,
            assets_by_env=per_env_assets,
            filter=filter,
            visual_filter=visual_filter,
            visible=visible,
            static=static,
            kinematic=kinematic,
            initial_transform=normalized_transform,
            initial_transforms_by_env=transforms_by_env,
            group_id="physics",
            tags=tuple(tags) if isinstance(tags, Sequence) and not isinstance(tags, (str, bytes, bytearray)) else tags,
        )
        entity = self._add_entity(RigidEntity(self, spec))
        if visible:
            self.add_render_source(RenderSource(entity_name, asset, visual_filter or filter))
        return entity  # type: ignore[return-value]

    def add_soft(
        self,
        source: str | Path | Asset | None = None,
        *,
        variants: Sequence[str | Path | Asset] | None = None,
        variant_ids: Sequence[int] | None = None,
        name: str | None = None,
        constraints: str | Path | Asset,
        simulation_mesh: str,
        render_mesh: str | Sequence[str] | None = None,
        solver: Any = None,
        material: Any = None,
        visible: bool = True,
        initial_transform: Any = None,
        tags: Sequence[str] = (),
    ) -> SoftEntity:
        """Declare a deformable surface, volume, or cable entity.

        Args:
            source: Single USD file path shared across all environments. Mutually exclusive with ``variants``.
            variants: Optional sequence of per-world deformable asset paths.
            variant_ids: Optional length-``num_envs`` index sequence mapping each environment to ``variants``.
            name: Optional unique logical entity name within this scene (auto-generated if omitted).
            constraints: Required constraint asset containing the deformable solver's curves or edges.
                It is associated with this SoftEntity and is never registered for rendering.
            simulation_mesh: Exact Mesh view path used for deformable physics.
            render_mesh: Optional exact Mesh view path or ordered high-resolution Mesh paths.
                ``None`` uses the embedded binding's ``highResMeshes`` when present, otherwise
                ``simulation_mesh``.
            solver: Optional deformable solver instance (such as XPBD, IPC, or future VBD).
            material: Optional constitutive material configuration for deformable simulation.
            visible: When ``False``, exclude this entity from rendering.
            initial_transform: Optional mount transform with position ``[m]`` and XYZW quaternion.

        Returns:
            Handle exposing packed vertex ``positions`` ``[m]`` and ``velocities`` ``[m/s]``.
        """
        entity_name = self._auto_name("soft", source, variants) if name is None else name
        asset, per_env_assets = self._resolve_source(source, variants=variants, variant_ids=variant_ids)
        constraint_asset = self._load_one_source(constraints, load_cameras=False)
        simulation_mesh_path = self._resolve_mesh_path(asset, simulation_mesh)
        binding = find_soft_render_binding(asset, simulation_mesh_path=simulation_mesh_path)
        render_mesh_paths = self._resolve_soft_render_meshes(
            asset,
            simulation_mesh_path=simulation_mesh_path,
            binding=binding,
            render_mesh=render_mesh,
        )
        render_binding_path = (
            binding.path if binding is not None and render_mesh_paths != (simulation_mesh_path,) else None
        )
        if per_env_assets is not None:
            self._validate_soft_render_variants(
                entity_name,
                per_env_assets=per_env_assets,
                simulation_mesh_path=simulation_mesh_path,
                render_mesh_paths=render_mesh_paths,
                render_binding_path=render_binding_path,
            )
        spec = _EntitySpec(
            name=entity_name,
            kind="soft",
            asset=asset,
            assets_by_env=per_env_assets,
            filter=AssetFilter(simulation_mesh_path),
            visible=visible,
            initial_transform=initial_transform,
            solver=solver,
            material=material,
            group_id="physics",
            tags=tags,  # type: ignore[arg-type]
        )
        entity = self._add_entity(
            SoftEntity(
                self,
                spec,
                constraint_asset=constraint_asset,
                simulation_mesh_path=simulation_mesh_path,
                render_mesh_paths=render_mesh_paths,
                render_binding_path=render_binding_path,
            )
        )
        if visible:
            self.add_render_source(
                RenderSource(
                    entity_name,
                    asset,
                    AssetFilter(root="/", include=render_mesh_paths),
                )
            )
        return entity  # type: ignore[return-value]

    def _validate_soft_render_variants(
        self,
        entity_name: str,
        *,
        per_env_assets: Sequence[Asset],
        simulation_mesh_path: str,
        render_mesh_paths: tuple[str, ...],
        render_binding_path: str | None,
    ) -> None:
        """Validate per-ENV render meshes against the selected automatic or explicit mode."""

        for env_id, env_asset in enumerate(per_env_assets, start=1):
            env_simulation = self._resolve_mesh_path(env_asset, simulation_mesh_path)
            if render_binding_path is None:
                if render_mesh_paths != (simulation_mesh_path,):
                    raise ValueError(f"{entity_name}: ENV {env_id} has an explicit RenderMesh without a binding")
                continue
            env_binding = find_soft_render_binding(env_asset, simulation_mesh_path=env_simulation)
            env_paths = tuple(self._resolve_mesh_path(env_asset, path) for path in render_mesh_paths)
            if (
                env_binding is None
                or env_binding.path != render_binding_path
                or env_binding.high_mesh_paths != env_paths
            ):
                raise ValueError(f"{entity_name}: ENV {env_id} has incompatible render binding or high meshes")

    def _resolve_soft_render_meshes(
        self,
        asset: Asset,
        *,
        simulation_mesh_path: str,
        binding,
        render_mesh: str | Sequence[str] | None,
    ) -> tuple[str, ...]:
        """Resolve one ordered RenderMesh tuple against the optional embedded binding."""

        if render_mesh is None:
            if binding is None:
                return (simulation_mesh_path,)
            return tuple(self._resolve_mesh_path(asset, path) for path in binding.high_mesh_paths)
        if isinstance(render_mesh, str):
            requested = (render_mesh,)
        elif isinstance(render_mesh, Sequence):
            requested = tuple(render_mesh)
        else:
            raise TypeError("render_mesh must be a path, a sequence of paths, or None")
        if not requested or any(not isinstance(path, str) or not path for path in requested):
            raise ValueError("render_mesh must contain non-empty Mesh paths")
        resolved = tuple(self._resolve_mesh_path(asset, path) for path in requested)
        if resolved == (simulation_mesh_path,):
            return resolved
        if binding is not None and resolved != binding.high_mesh_paths:
            raise ValueError(
                f"render_mesh must list the binding's complete highResMeshes in order; "
                f"expected {binding.high_mesh_paths}, got {resolved}"
            )
        if binding is None and len(resolved) != 1:
            raise ValueError("multiple render meshes require an embedded affine-local-offset-v2 binding")
        return resolved

    def add_fluid(
        self,
        source: str | Path | Asset | None = None,
        *,
        name: str | None = None,
        filter: AssetFilter | None = None,
        material: Any = None,
        tags: Sequence[str] = (),
    ) -> FluidEntity:
        """Declare a Lagrangian fluid particle source or boundary entity.

        Args:
            source: Optional source file path defining sampling interior or boundary meshes.
            name: Optional unique logical entity name within this scene (auto-generated if omitted).
            filter: Optional ``AssetFilter`` selecting sampling or boundary subtrees.
            material: Optional fluid material recipe (such as density and kinematic viscosity).

        Returns:
            Handle exposing packed particle ``positions`` ``[m]`` and ``velocities`` ``[m/s]``.
        """
        if filter is not None and not isinstance(filter, AssetFilter):
            raise TypeError("filter must be an AssetFilter or None")
        entity_name = self._auto_name("fluid", source) if name is None else name
        asset = None if source is None else self._load_one_source(source)
        spec = _EntitySpec(
            name=entity_name,
            kind="fluid",
            asset=asset,
            filter=filter,
            material=material,
            group_id="physics",
            tags=tags,  # type: ignore[arg-type]
        )
        return self._add_entity(FluidEntity(self, spec))  # type: ignore[return-value]

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _resolve_gaussian_mount_xform(
        self,
        *,
        initial_transform: Any = None,
        pos: Sequence[float] | None = None,
        quat: Sequence[float] | None = None,
        scale: float | Sequence[float] | None = None,
        coordinate_convention: CoordinateConvention = "none",
    ) -> ek.mat44 | None:
        base_7 = _resolve_mount_transform(
            initial_transform=initial_transform,
            pos=pos,
            quat=quat,
        )
        coord_mat = coordinate_convention_mat44(coordinate_convention)
        if scale is None:
            sx = sy = sz = 1.0
        elif isinstance(scale, (int, float)) and not isinstance(scale, bool):
            sv = float(scale)
            if not math.isfinite(sv) or sv <= 0.0:
                raise ValueError(f"scale must be positive and finite, got {scale!r}")
            sx = sy = sz = sv
        else:
            vals = tuple(float(v) for v in scale)  # type: ignore[arg-type]
            if len(vals) != 3 or not all(math.isfinite(v) and v > 0.0 for v in vals):
                raise ValueError(f"scale must be a positive scalar or 3-tuple, got {scale!r}")
            sx, sy, sz = vals

        has_non_identity_scale = (sx, sy, sz) != (1.0, 1.0, 1.0)
        has_coord = coordinate_convention != "none"
        if base_7 is None and not has_non_identity_scale and not has_coord:
            return None

        if base_7 is None:
            user_mat = ek.math.identity(ek.mat44)
        else:
            px, py, pz, qx, qy, qz, qw = base_7
            user_mat = ek.math.transform_compose(
                ek.vec3(px, py, pz),
                ek.quat(qx, qy, qz, qw),
                ek.vec3(1.0, 1.0, 1.0),
            )
        scale_mat = ek.mat44(
            [
                [sx, 0.0, 0.0, 0.0],
                [0.0, sy, 0.0, 0.0],
                [0.0, 0.0, sz, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        return user_mat @ scale_mat @ coord_mat

    def _resolve_gaussian_asset(
        self,
        source: Any,
        *,
        max_sh_degree: int | None = None,
        min_opacity: float = 0.0,
        drop_non_finite: bool = True,
    ) -> Asset:
        if isinstance(source, Asset):
            if source.gaussian_splat is None:
                raise ValueError("Asset passed to render_mode='gaussian' does not contain gaussian_splat data")
            return source
        if isinstance(source, GaussianSplatData):
            return Asset.from_gaussian_splat(
                source,
                source_uri=str(source.metadata.get("source_path") or f"gaussian://{id(source)}"),
            )
        if isinstance(source, (str, Path)):
            return self._asset_loader.from_gaussian_ply(
                source,
                max_sh_degree=max_sh_degree,
                min_opacity=min_opacity,
                drop_non_finite=drop_non_finite,
            )
        raise TypeError(
            "render_mode='gaussian' expects a .ply file path, GaussianSplatData, or Asset; "
            f"got {type(source).__name__}"
        )

    def add_particles(
        self,
        source: Any = None,
        *,
        solver: Any = None,
        name: str | None = None,
        render_mode: str = "particles",
        surface: Any = None,
        material: Any = None,
        particle_radius: float = 0.005,
        secondary_display: SecondaryDisplay | None = None,
        visible: bool = True,
        tags: Sequence[str] = (),
        initial_transform: Any = None,
        pos: Sequence[float] | None = None,
        quat: Sequence[float] | None = None,
        scale: float | Sequence[float] | None = None,
        coordinate_convention: CoordinateConvention = "none",
        max_sh_degree: int | None = None,
        min_opacity: float = 0.0,
        drop_non_finite: bool = True,
        gaussian_display: GaussianDisplayConfig | None = None,
        capacity: int | None = None,
        sh_degree: int | None = None,
    ) -> ParticleEntity:
        """Declare a Lagrangian particle entity (continuum solver-driven or static/dynamic 3DGS).

        When ``render_mode="gaussian"``, ``solver`` may be omitted (``None``) to declare a static
        3DGS cloud backed by immutable ``GaussianSplatData`` or a pre-allocated dynamic 3DGS buffer
        (passing ``capacity=...`` and/or ``source=None``) editable via ``edit_particles()`` and
        ``update_particles()``. For non-gaussian continuum particles, ``solver`` is required.
        """
        if secondary_display is not None:
            if not isinstance(secondary_display, SecondaryDisplay):
                raise TypeError("secondary_display must be a SecondaryDisplay")
            if not visible:
                raise ValueError("secondary_display requires a visible particle entity")

        mode = str(render_mode)
        if mode != "gaussian" and solver is None:
            raise ValueError("add_particles requires solver unless render_mode == 'gaussian'")

        resolved_asset: Asset | None = None
        gaussian_buffer: GaussianSplatBuffer | None = None
        mount_transform: Any = None
        if mode == "gaussian":
            if source is None:
                gaussian_buffer = GaussianSplatBuffer(
                    capacity=0 if capacity is None else capacity,
                    sh_degree=0 if sh_degree is None else sh_degree,
                )
            elif isinstance(source, GaussianSplatBuffer):
                if capacity is not None or sh_degree is not None:
                    source.reserve(
                        0 if capacity is None else capacity,
                        sh_degree=sh_degree,
                    )
                gaussian_buffer = source
            else:
                resolved_asset = self._resolve_gaussian_asset(
                    source,
                    max_sh_degree=max_sh_degree,
                    min_opacity=min_opacity,
                    drop_non_finite=drop_non_finite,
                )
                if capacity is not None or sh_degree is not None:
                    gaussian_buffer = GaussianSplatBuffer(
                        capacity=0 if capacity is None else capacity,
                        sh_degree=sh_degree,
                        initial_data=resolved_asset.gaussian_splat,
                    )
            mount_transform = self._resolve_gaussian_mount_xform(
                initial_transform=initial_transform,
                pos=pos,
                quat=quat,
                scale=scale,
                coordinate_convention=coordinate_convention,
            )
            entity_name = (
                self._auto_name("gaussian", source if isinstance(source, (str, Path)) else None)
                if name is None
                else name
            )
        else:
            if any(
                val is not None
                for val in (initial_transform, pos, quat, scale, max_sh_degree, gaussian_display, capacity, sh_degree)
            ) or coordinate_convention != "none" or min_opacity != 0.0:
                raise ValueError(
                    "gaussian-only options (pos/quat/scale/coordinate_convention/max_sh_degree/"
                    "min_opacity/gaussian_display/capacity/sh_degree) require render_mode='gaussian'"
                )
            if source is None:
                raise ValueError("add_particles requires a particle source unless render_mode == 'gaussian'")
            entity_name = self._auto_name("particles", None) if name is None else name

        spec = _EntitySpec(
            name=entity_name,
            kind="particle",
            asset=resolved_asset,
            visible=bool(visible),
            static=(solver is None),
            initial_transform=mount_transform,
            solver=solver,
            material=source if (resolved_asset is None and gaussian_buffer is None) else None,
            group_id="visual" if solver is None else "physics",
            tags=tags,  # type: ignore[arg-type]
        )
        entity = ParticleEntity(
            self,
            spec,
            solver=solver,
            gaussian_display=gaussian_display,
            gaussian_buffer=gaussian_buffer,
        )
        entity._display = {
            "render_mode": mode,
            "surface": surface,
            "material": material,
            "particle_radius": float(particle_radius),
            "secondary_display": secondary_display,
        }
        return self._add_entity(entity)

    def add_gaussian(
        self,
        source: str | Path | Asset | GaussianSplatData | GaussianSplatBuffer | None = None,
        *,
        name: str | None = None,
        pos: Sequence[float] | None = None,
        quat: Sequence[float] | None = None,
        initial_transform: Any = None,
        scale: float | Sequence[float] | None = None,
        coordinate_convention: CoordinateConvention = "none",
        max_sh_degree: int | None = None,
        min_opacity: float = 0.0,
        drop_non_finite: bool = True,
        display: GaussianDisplayConfig | None = None,
        capacity: int | None = None,
        sh_degree: int | None = None,
        visible: bool = True,
        tags: Sequence[str] = (),
    ) -> ParticleEntity:
        """Convenience wrapper declaring a static or dynamic 3DGS ``ParticleEntity``."""
        return self.add_particles(
            source,
            solver=None,
            name=name,
            render_mode="gaussian",
            visible=visible,
            tags=tags,
            initial_transform=initial_transform,
            pos=pos,
            quat=quat,
            scale=scale,
            coordinate_convention=coordinate_convention,
            max_sh_degree=max_sh_degree,
            min_opacity=min_opacity,
            drop_non_finite=drop_non_finite,
            gaussian_display=display,
            capacity=capacity,
            sh_degree=sh_degree,
        )

    def _add_primitive(
        self,
        spec: PrimitiveSpec,
        *,
        pos: tuple[float, float, float],
        quat: tuple[float, float, float, float],
        color: tuple[float, float, float] | None = None,
        res_x: int = 2,
        res_y: int = 2,
        segments: int = 32,
        rings: int = 16,
        visible: bool = True,
        tags: Sequence[str] = (),
    ) -> RigidEntity:
        if any(item.path == spec.path for item in self._primitive_specs):
            raise ValueError(f"duplicate primitive name: {spec.path!r}")
        resolved_color = (0.8, 0.8, 0.8) if color is None else color
        geo_domain = _build_primitive_visual_domain(
            spec,
            color=resolved_color,
            res_x=res_x,
            res_y=res_y,
            segments=segments,
            rings=rings,
        )
        asset = Asset.from_geo_domain(
            geo_domain,
            source_uri=f"primitive://{spec.path}",
            source_format=str(geo_domain.source_format or "procedural:primitive"),
            import_options={"primitive": spec, "color": resolved_color},
        )
        entity = self.add_rigid(
            asset,
            name=spec.path,
            static=spec.static,
            visible=visible,
            pos=pos,
            quat=quat,
            tags=tags,
        )
        self._primitive_specs.append(spec)
        return entity

    @overload
    def add_plane(
        self,
        name: str | None = None,
        *,
        width: float = 10.0,
        length: float = 10.0,
        res_x: int = 2,
        res_y: int = 2,
        pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        friction: tuple[float, ...] = (),
        color: tuple[float, float, float] | None = None,
        physics: Literal[True] = True,
        visible: bool = True,
        tags: Sequence[str] = (),
    ) -> RigidEntity:
        """Declare a static physical plane backed by an analytic plane collider and visual mesh."""

    @overload
    def add_plane(
        self,
        name: str | None = None,
        *,
        width: float = 10.0,
        length: float = 10.0,
        res_x: int = 2,
        res_y: int = 2,
        pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        friction: tuple[float, ...] = (),
        color: tuple[float, float, float] | None = None,
        physics: Literal[False],
        visible: bool = True,
        tags: Sequence[str] = (),
    ) -> Entity:
        """Declare a visual-only procedural plane without rigid physics."""

    def add_plane(
        self,
        name: str | None = None,
        *,
        width: float = 10.0,
        length: float = 10.0,
        res_x: int = 2,
        res_y: int = 2,
        pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        friction: tuple[float, ...] = (),
        color: tuple[float, float, float] | None = None,
        physics: bool = True,
        visible: bool = True,
        tags: Sequence[str] = (),
    ) -> RigidEntity | Entity:
        """Declare a procedural XY plane for static rigid physics or pure visual rendering."""
        if type(physics) is not bool:
            raise TypeError("physics must be a bool")
        entity_name = self._auto_name("plane") if name is None else name
        resolved_color = (0.8, 0.8, 0.8) if color is None else color
        if not physics:
            _reject_physics_only_args("plane", friction=friction)
            domain = _procedural_content.create_plane(
                width=width,
                length=length,
                res_x=res_x,
                res_y=res_y,
                path="/Plane",
                color=resolved_color,
                device="cpu",
            )
            return self.add_visual(
                domain,
                name=entity_name,
                visible=visible,
                pos=pos,
                quat=quat,
                tags=tags,
            )
        if isinstance(width, bool) or not isinstance(width, (int, float)):
            raise TypeError("width must be a finite positive number")
        if isinstance(length, bool) or not isinstance(length, (int, float)):
            raise TypeError("length must be a finite positive number")
        spec = PrimitiveSpec(
            path=entity_name,
            kind="plane",
            position=(0.0, 0.0, 0.0),
            quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
            size=(0.5 * float(width), 0.5 * float(length), 1.0),
            static=True,
            friction=tuple(friction),
        )
        return self._add_primitive(
            spec,
            pos=tuple(pos),
            quat=tuple(quat),
            color=resolved_color,
            res_x=res_x,
            res_y=res_y,
            visible=visible,
            tags=tags,
        )

    @overload
    def add_box(
        self,
        name: str | None = None,
        *,
        pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        half_extents: tuple[float, float, float] = (0.5, 0.5, 0.5),
        static: bool | None = None,
        mass: float | None = None,
        density: float | None = None,
        friction: tuple[float, ...] = (),
        color: tuple[float, float, float] | None = None,
        physics: Literal[True] = True,
        visible: bool = True,
        tags: Sequence[str] = (),
    ) -> RigidEntity:
        """Declare a physical procedural box backed by an analytic box collider and visual mesh."""

    @overload
    def add_box(
        self,
        name: str | None = None,
        *,
        pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        half_extents: tuple[float, float, float] = (0.5, 0.5, 0.5),
        static: bool | None = None,
        mass: float | None = None,
        density: float | None = None,
        friction: tuple[float, ...] = (),
        color: tuple[float, float, float] | None = None,
        physics: Literal[False],
        visible: bool = True,
        tags: Sequence[str] = (),
    ) -> Entity:
        """Declare a visual-only procedural box without rigid physics."""

    def add_box(
        self,
        name: str | None = None,
        *,
        pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        half_extents: tuple[float, float, float] = (0.5, 0.5, 0.5),
        static: bool | None = None,
        mass: float | None = None,
        density: float | None = None,
        friction: tuple[float, ...] = (),
        color: tuple[float, float, float] | None = None,
        physics: bool = True,
        visible: bool = True,
        tags: Sequence[str] = (),
    ) -> RigidEntity | Entity:
        """Declare a procedural box for rigid physics or pure visual rendering."""
        if type(physics) is not bool:
            raise TypeError("physics must be a bool")
        entity_name = self._auto_name("box") if name is None else name
        resolved_color = (0.8, 0.8, 0.8) if color is None else color
        if not physics:
            _reject_physics_only_args("box", static=static, mass=mass, density=density, friction=friction)
            domain = _procedural_content.create_box(
                half_extents,
                path="/Box",
                color=resolved_color,
                device="cpu",
            )
            return self.add_visual(
                domain,
                name=entity_name,
                visible=visible,
                pos=pos,
                quat=quat,
                tags=tags,
            )
        spec = PrimitiveSpec(
            path=entity_name,
            kind="box",
            position=(0.0, 0.0, 0.0),
            quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
            size=tuple(half_extents),
            static=False if static is None else static,
            mass=mass,
            density=1000.0 if density is None else density,
            friction=tuple(friction),
        )
        return self._add_primitive(
            spec,
            pos=tuple(pos),
            quat=tuple(quat),
            color=resolved_color,
            visible=visible,
            tags=tags,
        )

    @overload
    def add_sphere(
        self,
        name: str | None = None,
        *,
        pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        radius: float = 0.5,
        segments: int = 32,
        rings: int = 16,
        static: bool | None = None,
        mass: float | None = None,
        density: float | None = None,
        friction: tuple[float, ...] = (),
        color: tuple[float, float, float] | None = None,
        physics: Literal[True] = True,
        visible: bool = True,
        tags: Sequence[str] = (),
    ) -> RigidEntity:
        """Declare a physical procedural sphere backed by an analytic sphere collider and visual mesh."""

    @overload
    def add_sphere(
        self,
        name: str | None = None,
        *,
        pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        radius: float = 0.5,
        segments: int = 32,
        rings: int = 16,
        static: bool | None = None,
        mass: float | None = None,
        density: float | None = None,
        friction: tuple[float, ...] = (),
        color: tuple[float, float, float] | None = None,
        physics: Literal[False],
        visible: bool = True,
        tags: Sequence[str] = (),
    ) -> Entity:
        """Declare a visual-only procedural sphere without rigid physics."""

    def add_sphere(
        self,
        name: str | None = None,
        *,
        pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        radius: float = 0.5,
        segments: int = 32,
        rings: int = 16,
        static: bool | None = None,
        mass: float | None = None,
        density: float | None = None,
        friction: tuple[float, ...] = (),
        color: tuple[float, float, float] | None = None,
        physics: bool = True,
        visible: bool = True,
        tags: Sequence[str] = (),
    ) -> RigidEntity | Entity:
        """Declare a procedural sphere for rigid physics or pure visual rendering."""
        if type(physics) is not bool:
            raise TypeError("physics must be a bool")
        entity_name = self._auto_name("sphere") if name is None else name
        resolved_color = (0.8, 0.8, 0.8) if color is None else color
        if not physics:
            _reject_physics_only_args("sphere", static=static, mass=mass, density=density, friction=friction)
            domain = _procedural_content.create_sphere(
                radius=radius,
                segments=segments,
                rings=rings,
                path="/Sphere",
                color=resolved_color,
                device="cpu",
            )
            return self.add_visual(
                domain,
                name=entity_name,
                visible=visible,
                pos=pos,
                quat=quat,
                tags=tags,
            )
        if isinstance(radius, bool) or not isinstance(radius, (int, float)):
            raise TypeError("radius must be a finite positive number")
        spec = PrimitiveSpec(
            path=entity_name,
            kind="sphere",
            position=(0.0, 0.0, 0.0),
            quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
            size=(float(radius),),
            static=False if static is None else static,
            mass=mass,
            density=1000.0 if density is None else density,
            friction=tuple(friction),
        )
        return self._add_primitive(
            spec,
            pos=tuple(pos),
            quat=tuple(quat),
            color=resolved_color,
            segments=segments,
            rings=rings,
            visible=visible,
            tags=tags,
        )

    @overload
    def add_cylinder(
        self,
        name: str | None = None,
        *,
        pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        radius: float = 0.5,
        height: float = 1.0,
        segments: int = 32,
        static: bool | None = None,
        mass: float | None = None,
        density: float | None = None,
        friction: tuple[float, ...] = (),
        color: tuple[float, float, float] | None = None,
        physics: Literal[True] = True,
        visible: bool = True,
        tags: Sequence[str] = (),
    ) -> RigidEntity:
        """Declare a physical Z-aligned cylinder backed by an analytic cylinder collider and visual mesh."""

    @overload
    def add_cylinder(
        self,
        name: str | None = None,
        *,
        pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        radius: float = 0.5,
        height: float = 1.0,
        segments: int = 32,
        static: bool | None = None,
        mass: float | None = None,
        density: float | None = None,
        friction: tuple[float, ...] = (),
        color: tuple[float, float, float] | None = None,
        physics: Literal[False],
        visible: bool = True,
        tags: Sequence[str] = (),
    ) -> Entity:
        """Declare a visual-only Z-aligned procedural cylinder without rigid physics."""

    def add_cylinder(
        self,
        name: str | None = None,
        *,
        pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        radius: float = 0.5,
        height: float = 1.0,
        segments: int = 32,
        static: bool | None = None,
        mass: float | None = None,
        density: float | None = None,
        friction: tuple[float, ...] = (),
        color: tuple[float, float, float] | None = None,
        physics: bool = True,
        visible: bool = True,
        tags: Sequence[str] = (),
    ) -> RigidEntity | Entity:
        """Declare a procedural Z-aligned cylinder for rigid physics or pure visual rendering."""
        if type(physics) is not bool:
            raise TypeError("physics must be a bool")
        entity_name = self._auto_name("cylinder") if name is None else name
        resolved_color = (0.8, 0.8, 0.8) if color is None else color
        if not physics:
            _reject_physics_only_args("cylinder", static=static, mass=mass, density=density, friction=friction)
            domain = _procedural_content.create_cylinder(
                radius=radius,
                height=height,
                axis="Z",
                segments=segments,
                path="/Cylinder",
                color=resolved_color,
                device="cpu",
            )
            return self.add_visual(
                domain,
                name=entity_name,
                visible=visible,
                pos=pos,
                quat=quat,
                tags=tags,
            )
        if isinstance(radius, bool) or not isinstance(radius, (int, float)):
            raise TypeError("radius must be a finite positive number")
        if isinstance(height, bool) or not isinstance(height, (int, float)):
            raise TypeError("height must be a finite positive number")
        spec = PrimitiveSpec(
            path=entity_name,
            kind="cylinder",
            position=(0.0, 0.0, 0.0),
            quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
            size=(float(radius), 0.5 * float(height)),
            static=False if static is None else static,
            mass=mass,
            density=1000.0 if density is None else density,
            friction=tuple(friction),
        )
        return self._add_primitive(
            spec,
            pos=tuple(pos),
            quat=tuple(quat),
            color=resolved_color,
            segments=segments,
            visible=visible,
            tags=tags,
        )

    def add_table(
        self,
        name: str = "table",
        *,
        pos: tuple[float, float, float] = (0.0, 0.0, 0.74),
        quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        length: float = 1.2,
        width: float = 0.7,
        height: float = 0.74,
        thickness: float = 0.05,
        leg_spacing: float = 0.1,
        color: tuple[float, float, float] = (1.0, 1.0, 1.0),
        texture_path: str | None = None,
        visible: bool = True,
        tags: Sequence[str] = (),
    ) -> RigidEntity:
        """Create a procedural table with five world-fixed box colliders.

        Args:
            name: Logical entity name for the table and its parts.
            pos: World position of the center of the **upper face**, in meters.
            quat: XYZW orientation of the complete table about that center.
            length: Tabletop size along local X, in meters.
            width: Tabletop size along local Y, in meters.
            height: Distance from the top face to the feet, in meters.
            thickness: Top thickness and square leg width, in meters.
            leg_spacing: Twice the inset from the edges to the leg axes, in meters.
            color: RGB base color of the top and all four legs.
            texture_path: Optional visual texture for the top only.
            visible: When ``False``, exclude the table from rendering.

        Returns:
            One static entity. The table contributes no joints or dynamic bodies.
        """
        for param_name, value in (
            ("length", length),
            ("width", width),
            ("height", height),
            ("thickness", thickness),
            ("leg_spacing", leg_spacing),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name}: table {param_name} must be positive and finite, got {value}")
        if height <= 0.004:
            raise ValueError(f"{name}: height must exceed the 0.004 m leg clearance")
        if len(pos) != 3 or not all(math.isfinite(v) for v in pos):
            raise ValueError(f"{name}: expected a finite XYZ table position, got {pos}")
        rotation = Rotation.from_quat(quat)
        orientation = tuple(rotation.as_quat())

        def box(part_name, center, half_extents):
            world_center = tuple(rotation.apply(center) + pos)
            return PrimitiveSpec(
                path=f"{name}/{part_name}",
                kind="box",
                position=world_center,
                quaternion_xyzw=orientation,
                size=half_extents,
                static=True,
            )

        top = box("Top", (0.0, 0.0, -thickness / 2), (length / 2, width / 2, thickness / 2))
        # The legs stop 4 mm below the upper face and end exactly at -height.
        x_offset = (length - leg_spacing) / 2
        y_offset = (width - leg_spacing) / 2
        leg_half_extents = (thickness / 2, thickness / 2, height / 2 - 0.002)
        parts = [top]
        for x in (-x_offset, x_offset):
            for y in (-y_offset, y_offset):
                parts.append(box(f"Leg{len(parts) - 1}", (x, y, -height / 2 - 0.002), leg_half_extents))

        existing = {spec.path for spec in self._primitive_specs} | self._entities.keys()
        if any(part.path in existing for part in parts):
            raise ValueError(f"{name}: duplicate table part name")

        asset = Asset.from_geo_domain(
            None,
            source_uri=f"primitive://{name}",
            import_options={"table_parts": tuple(parts), "color": color, "top_texture_path": texture_path},
        )
        entity = self.add_rigid(asset, name=name, static=True, visible=visible, tags=tags)
        self._primitive_specs.extend(parts)
        return entity

    # ------------------------------------------------------------------------------------
    # ------------------------------ sensors & rendering ---------------------------------
    # ------------------------------------------------------------------------------------

    def add_camera(self, spec: CameraSpec) -> CameraSpec:
        """Declare a named camera specification on this scene."""
        if not isinstance(spec, CameraSpec):
            raise TypeError("camera must be a CameraSpec")
        if self._state == "closed" or spec.name in self._camera_specs:
            raise ValueError(f"cannot add camera {spec.name!r}")
        self._camera_specs[spec.name] = spec
        return spec

    @property
    def sensors(self) -> HeadlessSensorSet:
        """Return the registered cameras in declaration order."""
        return HeadlessSensorSet(tuple(self._camera_specs.values()))

    def _usd_cameras_for_env(self, env_id: int) -> tuple[tuple[str, Any, Any, Any], ...]:
        """Collect authored USD cameras across entities for one environment."""
        records: list[tuple[str, Any, Any, Any]] = []
        seen: set[str] = set()
        for entity in self._entities.values():
            asset = entity.asset_for(env_id)
            if asset is None:
                continue
            domain = getattr(asset, "geo_domain", None)
            if domain is None or not hasattr(domain, "cameras"):
                continue
            for description in domain.cameras():
                raw_path = description.path
                canonical = raw_path if raw_path not in seen else f"/{entity.name}{raw_path}"
                if canonical in seen:
                    raise ValueError(f"duplicate viewport camera path: {canonical!r}")
                seen.add(canonical)
                records.append((canonical, entity, domain, description))
        return tuple(records)

    def _camera_sensor_mount_path(
        self,
        entity: Entity | None,
        xform_node_id: int | None,
        entity_paths: dict[str, str],
    ) -> str:
        if entity is None:
            return "/root"
        entity_path = entity_paths[entity.name]
        if xform_node_id is None:
            return entity_path
        raw_node_path = str(entity.geo_domain.xform_nodes[xform_node_id].path or "")
        cleaned = raw_node_path.lstrip("/")
        return entity_path if not cleaned else f"{entity_path}/{cleaned}"

    def _camera_sensor_records(self) -> tuple[tuple[str, str, Any], ...]:
        """Collect enabled CameraSensorComponent instances with deterministic camera paths."""
        from lambdasim.components.camera_sensor import CameraSensorComponent

        sensors = self.find_components(CameraSensorComponent)
        if not sensors:
            return ()
        entity_paths = self.resolve_entity_paths()
        mount_ordinals: dict[tuple[Entity | None, int | None], int] = {}
        seen_paths: set[str] = set()
        records: list[tuple[str, str, Any]] = []
        for sensor in sensors:
            if not sensor.enabled:
                continue
            key = (sensor.entity, sensor.xform_node_id)
            ordinal = mount_ordinals.get(key, 0) + 1
            mount_ordinals[key] = ordinal
            mount_path = self._camera_sensor_mount_path(
                sensor.entity,
                sensor.xform_node_id,
                entity_paths,
            )
            leaf = sensor.name or f"CameraSensor_{ordinal}"
            base_path = f"{mount_path}/{leaf}"
            candidate = base_path
            suffix = 2
            while candidate in seen_paths:
                candidate = f"{base_path}_{suffix}"
                suffix += 1
            seen_paths.add(candidate)
            records.append((candidate, _camera_display_name(candidate), sensor))
        return tuple(records)

    def viewport_camera_path_for(
        self,
        component: Component,
    ) -> str | None:
        """Return the canonical viewport camera path for an enabled CameraSensorComponent, or None."""
        for camera_path, _display_name, sensor in self._camera_sensor_records():
            if sensor is component:
                return camera_path
        return None

    def list_viewport_cameras(self) -> tuple[ViewportCameraInfo, ...]:
        """List declared cameras, imported USD cameras, and enabled CameraSensorComponents."""
        infos: list[ViewportCameraInfo] = []
        seen: set[str] = set()
        for name in self._camera_specs:
            seen.add(name)
            infos.append(ViewportCameraInfo(camera_path=name, display_name=_camera_display_name(name)))
        for path, _, _, _ in self._usd_cameras_for_env(0):
            if path in seen:
                raise ValueError(f"duplicate viewport camera path: {path!r}")
            seen.add(path)
            infos.append(ViewportCameraInfo(camera_path=path, display_name=_camera_display_name(path)))
        for path, display_name, _sensor in self._camera_sensor_records():
            if path in seen:
                raise ValueError(f"duplicate viewport camera path: {path!r}")
            seen.add(path)
            infos.append(ViewportCameraInfo(camera_path=path, display_name=display_name))
        return tuple(infos)

    def get_viewport_camera(
        self,
        camera_path: str,
        *,
        env_index: int = 0,
    ) -> ViewportCameraPose:
        """Resolve one declared, USD, or CameraSensorComponent camera into a world-space snapshot."""
        if not isinstance(camera_path, str) or not camera_path:
            raise ValueError("camera_path must be a non-empty string")
        if isinstance(env_index, bool) or not isinstance(env_index, int):
            raise TypeError("env_index must be an int")
        if not 0 <= env_index < self.num_envs:
            raise IndexError(f"env_index {env_index} is outside [0, {self.num_envs})")

        if camera_path in self._camera_specs:
            cam = self._camera_specs[camera_path].for_env(env_index)
            return ViewportCameraPose(
                camera_path=camera_path,
                display_name=_camera_display_name(camera_path),
                position=(float(cam.pos[0]), float(cam.pos[1]), float(cam.pos[2])),
                target=(float(cam.lookat[0]), float(cam.lookat[1]), float(cam.lookat[2])),
                up=(float(cam.up[0]), float(cam.up[1]), float(cam.up[2])),
                fov_y_degrees=float(cam.vfov),
                near=float(cam.near),
                far=float(cam.far),
            )

        for path, entity, domain, description in self._usd_cameras_for_env(env_index):
            if path != camera_path:
                continue
            spec = entity._spec
            if spec.initial_transforms_by_env is not None and env_index != 0:
                world = np.asarray(domain.get_world_transform(description.xform_node_id).to_list(), dtype=np.float64)
                world = world.reshape(4, 4)
                mount = spec.initial_transforms_by_env[env_index]
                if mount is not None:
                    mount_mat = np.eye(4, dtype=np.float64)
                    mount_mat[:3, :3] = Rotation.from_quat(mount[3:]).as_matrix()
                    mount_mat[:3, 3] = mount[:3]
                    world = mount_mat @ world
            else:
                world_mat = entity.get_world_xform(xform_node_id=description.xform_node_id)
                world = np.asarray(world_mat.to_list(), dtype=np.float64).reshape(4, 4)
            pos = world[:3, 3]
            forward = -world[:3, 2]
            forward_norm = float(np.linalg.norm(forward))
            if forward_norm > 1e-12:
                forward = forward / forward_norm
            up = world[:3, 1]
            up_norm = float(np.linalg.norm(up))
            if up_norm > 1e-12:
                up = up / up_norm
            target = pos + forward
            focal = float(getattr(description, "focal_length", 35.0))
            v_ap = float(getattr(description, "vertical_aperture", 24.0))
            fov_y = math.degrees(2.0 * math.atan(v_ap / (2.0 * max(focal, 1e-6))))
            clip = getattr(description, "clipping_range", (0.1, 1000.0))
            return ViewportCameraPose(
                camera_path=path,
                display_name=_camera_display_name(path),
                position=(float(pos[0]), float(pos[1]), float(pos[2])),
                target=(float(target[0]), float(target[1]), float(target[2])),
                up=(float(up[0]), float(up[1]), float(up[2])),
                fov_y_degrees=float(fov_y),
                near=float(clip[0]),
                far=float(clip[1]),
            )

        for path, display_name, sensor in self._camera_sensor_records():
            if path != camera_path:
                continue
            from lambdasim.components.camera_sensor import _camera_pose_vectors_from_mat44

            world = sensor.resolve_sensor_world_xform()
            pos_t, target_t, up_t = _camera_pose_vectors_from_mat44(world)
            return ViewportCameraPose(
                camera_path=path,
                display_name=display_name,
                position=pos_t,
                target=target_t,
                up=up_t,
                fov_y_degrees=float(sensor.fov_y),
                near=float(sensor.near),
                far=float(sensor.far),
            )
        raise KeyError(f"viewport camera not found: {camera_path!r}")

    def add_render_source(self, source: RenderSource, *, group_id: str = "visual") -> RenderSource:
        """Register a visual source without allocating a native renderer."""
        if self._state != "configuring":
            raise RuntimeError("render sources can only be added before finalize")
        if not isinstance(source, RenderSource):
            raise TypeError("source must be a RenderSource")
        if source.path in self._render_sources:
            raise ValueError(f"duplicate render source path: {source.path}")
        self._render_sources[source.path] = source
        self._render_sources_by_group.setdefault(group_id, {})[source.path] = source
        return source

    @property
    def render_sources(self) -> tuple[RenderSource, ...]:
        """Return the visual mounts in declaration order."""
        return tuple(self._render_sources.values())

    def render_sources_for(
        self,
        group_id: str = "visual",
        *,
        env_id: int | None = None,
    ) -> tuple[RenderSource, ...]:
        """Return visual mounts in declaration order, optionally resolved for one ENV."""

        sources = tuple(self._render_sources_by_group.get(group_id, {}).values())
        if env_id is None:
            return sources
        if isinstance(env_id, bool) or not isinstance(env_id, int) or env_id < 0 or env_id >= self.num_envs:
            raise ValueError(f"env_id must be within [0, {self.num_envs})")
        resolved: list[RenderSource] = []
        for source in sources:
            entity = self._entities.get(source.path)
            if entity is not None and entity.has_per_env_assets:
                resolved.append(replace(source, asset=entity.asset_for(env_id)))
            else:
                resolved.append(source)
        return tuple(resolved)

    def solver_for(self, group_id: str, *, kind: str | None = None):
        """Resolve the solver that owns a compiled physics group.

        When a group participates in multiphysics with several solvers, pass ``kind``
        (such as ``"rigid"``, ``"soft"``, or ``"fluid"``) to disambiguate.
        """
        if not self.finalized:
            raise RuntimeError("finalize before accessing runtime fields")
        if kind is None:
            if group_id in self._solvers_by_group:
                return self._solvers_by_group[group_id]
            candidates = self._solvers_by_group_all.get(group_id, ())
            if len(candidates) > 1:
                names = tuple(getattr(item, "name", type(item).__name__) for item in candidates)
                raise ValueError(f"group {group_id!r} has multiple solvers {names}; specify kind= to disambiguate")
            raise KeyError(f"no solver bound to physics group {group_id!r}")
        candidates = [
            solver
            for solver in self._solvers_by_group_all.get(group_id, ())
            if kind in getattr(solver, "entity_kinds", frozenset())
        ]
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            raise ValueError(f"group {group_id!r} has multiple solvers for kind {kind!r}")
        raise KeyError(f"no solver for kind {kind!r} in physics group {group_id!r}")

    def solvers_for(self, group_id: str) -> tuple[Any, ...]:
        """Return all solvers bound to a compiled physics group in execution order."""
        if not self.finalized:
            raise RuntimeError("finalize before accessing runtime fields")
        return self._solvers_by_group_all.get(group_id, ())

    def add_sensor(self, spec):
        """Register a named camera before compiling the scene."""
        if not isinstance(spec, CameraSpec):
            raise TypeError("only CameraSpec is supported by the current headless renderer")
        return self.add_camera(spec)

    def add_light(
        self,
        light: DomeLight | PointLight | DirectionalLight | RectLight | DiskLight | SphereLight,
        *,
        name: str | None = None,
        tags: Sequence[str] = (),
    ):
        """Declare a light source for camera rendering."""
        if not isinstance(light, SupportedLight):
            names = ", ".join(cls.__name__ for cls in SupportedLight)
            raise TypeError(f"unsupported light type {type(light).__name__}; expected one of: {names}")
        entity_name = self._auto_name("light") if name is None else name
        spec = _EntitySpec(
            name=entity_name,
            kind="light",
            asset=None,
            group_id="visual",
            tags=tags,  # type: ignore[arg-type]
        )
        entity = self._add_entity(Entity(self, spec))
        self._lights.append(light)
        self._light_revision += 1
        return entity

    @property
    def lights(self) -> tuple[Any, ...]:
        """Return declared light sources in registration order."""
        return tuple(self._lights)

    @property
    def light_revision(self) -> int:
        """Return the monotonically increasing revision counter for light updates."""
        return self._light_revision

    def update_light(
        self,
        index: int,
        light: DomeLight | PointLight | DirectionalLight | RectLight | DiskLight | SphereLight,
    ) -> None:
        """Replace one declared light in place and advance ``light_revision``."""
        if self._state == "closed":
            raise RuntimeError("cannot update lights on a closed Scene")
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("light index must be an int")
        if not 0 <= index < len(self._lights):
            raise IndexError(f"light index {index} out of range for {len(self._lights)} lights")
        if not isinstance(light, SupportedLight):
            names = ", ".join(cls.__name__ for cls in SupportedLight)
            raise TypeError(f"unsupported light type {type(light).__name__}; expected one of: {names}")
        self._lights[index] = light
        self._light_revision += 1

    def add_visual(
        self,
        source: str | Path | Asset | ek.GeoDomain | None = None,
        *,
        variants: Sequence[str | Path | Asset | ek.GeoDomain] | None = None,
        variant_ids: Sequence[int] | None = None,
        name: str | None = None,
        filter: AssetFilter | None = None,
        visible: bool = True,
        load_cameras: bool = True,
        initial_transform: Any = None,
        pos: tuple[float, float, float] | None = None,
        quat: tuple[float, float, float, float] | None = None,
        tags: Sequence[str] = (),
    ) -> Entity:
        """Declare one logical visual-only mesh, camera, light, or auxiliary constraint entity.

        Follows the same ``source`` / ``variants`` / ``variant_ids`` contract as ``add_rigid``,
        and additionally accepts procedural ``ek.GeoDomain`` instances directly.

        Args:
            source: Single USD path, ``Asset``, or ``ek.GeoDomain`` shared across all environments.
                Mutually exclusive with ``variants``.
            variants: Optional sequence of per-world visual sources for this visual slot.
            variant_ids: Optional length-``num_envs`` index sequence mapping each ENV to ``variants``.
            name: Optional unique logical entity name within this scene (auto-generated if omitted).
            filter: Optional ``AssetFilter`` selecting an internal USD subtree.
            visible: When ``False``, register the asset without submitting render geometry (for example
                auxiliary constraint curves or fluid sampling regions).
            load_cameras: When ``True``, import cameras authored in USD sources.
            initial_transform: Optional mount transform; mutually exclusive with ``pos`` / ``quat``.
            pos: Optional world translation ``[m]``; mutually exclusive with ``initial_transform``.
            quat: Optional world XYZW quaternion; mutually exclusive with ``initial_transform``.
            tags: Optional sequence of logical tags attached to this entity.

        Returns:
            Logical ``Entity`` handle for the visual mount.
        """
        if filter is not None and not isinstance(filter, AssetFilter):
            raise TypeError("filter must be an AssetFilter or None")
        normalized_transform = _resolve_mount_transform(
            initial_transform=initial_transform,
            pos=pos,
            quat=quat,
        )
        entity_name = self._auto_name("visual", source, variants) if name is None else name
        asset, per_env_assets = self._resolve_source(
            source,
            variants=variants,
            variant_ids=variant_ids,
            allow_geo_domain=True,
            load_cameras=load_cameras,
        )
        spec = _EntitySpec(
            name=entity_name,
            kind="visual",
            asset=asset,
            assets_by_env=per_env_assets,
            filter=filter,
            visible=visible,
            static=True,
            initial_transform=normalized_transform,
            group_id="visual",
            tags=tags,  # type: ignore[arg-type]
        )
        entity = self._add_entity(Entity(self, spec))
        if visible:
            self.add_render_source(RenderSource(entity_name, asset, filter))
        return entity

    # ------------------------------------------------------------------------------------
    # ------------------------ solver scheduling & compilation ---------------------------
    # ------------------------------------------------------------------------------------

    def add_solver(self, solver: Any) -> Any:
        """Register a solver implementing the scene lifecycle before allocating device fields."""
        if self._state != "configuring":
            raise RuntimeError("solvers can only be added before finalize")
        required = ("finalize", "reset", "upload_control", "step", "close")
        missing = tuple(name for name in required if not callable(getattr(solver, name, None)))
        if missing:
            raise TypeError(f"solver does not implement lifecycle: missing {missing}")
        if any(item is solver for item in self._solvers):
            raise ValueError("solver instance already registered")
        solver_name = getattr(solver, "name", None)
        if solver_name is not None and any(getattr(item, "name", None) == solver_name for item in self._solvers):
            raise ValueError(f"duplicate solver name: {solver_name!r}")
        if hasattr(solver, "attach"):
            solver.attach(self)
        self._solvers.append(solver)
        return solver

    def rigid_mounts(self, env_id: int = 0) -> tuple[_EntitySpec, ...]:
        """Return this row's immutable declarations, with shared mounts left unchanged."""
        mounts = []
        for entity in self.entities:
            if entity.kind != "rigid":
                continue
            spec = entity._spec
            transforms = spec.initial_transforms_by_env
            if entity.has_per_env_assets or transforms is not None:
                spec = replace(
                    spec,
                    asset=entity.asset_for(env_id),
                    initial_transform=spec.initial_transform if transforms is None else transforms[env_id],
                )
            mounts.append(spec)
        return tuple(mounts)

    def _compile_rigid_by_env(self) -> tuple[CompiledEntity, ...]:
        """Compile one immutable rigid composition per external ENV row."""
        rigid_entities = tuple(entity for entity in self.entities if entity.kind == "rigid")
        if not rigid_entities:
            return ()

        importer = RigidImporter()
        cache: dict[tuple[Any, ...], CompiledEntity] = {}
        compiled_rows = []
        for env_id in range(self.num_envs):
            mounts = {spec.name: spec for spec in self.rigid_mounts(env_id)}
            key = tuple(
                (
                    entity.name,
                    None if mounts[entity.name].asset is None else mounts[entity.name].asset.key,
                    mounts[entity.name].filter,
                    mounts[entity.name].static,
                    mounts[entity.name].initial_transform,
                    entity._overrides_for_env(env_id),
                    entity._collapse_fixed_joints,
                    entity._locked_joints,
                )
                for entity in rigid_entities
            )
            if key not in cache:
                cache[key] = self.compile_rigid(compiler=importer, env_id=env_id)
            compiled_rows.append(cache[key])
        return tuple(compiled_rows)

    def compile_rigid(self, *, compiler: Any | None = None, env_id: int = 0) -> Any:
        """Compile declared rigid assets and primitives into one immutable description."""
        return (compiler or RigidImporter()).compile_scene(self, env_id=env_id)

    @property
    def ready(self):
        """Return the immutable report of compiled groups and fields."""
        if self._ready is None:
            raise RuntimeError("finalize the scene before inspecting its compiled layout")
        return self._ready

    def finalize(
        self,
        *,
        device: str,
    ) -> SceneReady:
        """Compile all declared entities and solvers into device-resident multi-ENV batches.

        Rigid assets are resolved once per unique environment composition before any solver
        allocates device resources.

        Solver execution follows the exact ``add_solver()`` registration order. If any solver
        fails during compilation, already-constructed solvers are closed in reverse order and
        the scene remains unfinalized.

        Args:
            device: Target compute device identifier, such as ``"cpu"`` or ``"musa:0"``.

        Returns:
            Immutable ``SceneReady`` report summarizing compiled groups, solver order, and fields.
        """
        num_envs = self._validate_finalize_inputs(device)
        constructed: list[Any] = []
        try:
            compiled_rigid_by_env = self._compile_rigid_by_env()
            sim_data, solvers, physics_groups = self._build_scene_skeleton(
                device=device,
                num_envs=num_envs,
                compiled_rigid_by_env=compiled_rigid_by_env,
            )
            solvers_by_group, solvers_by_group_all = self._match_group_solvers(
                physics_groups=physics_groups,
                solvers=solvers,
            )
            kinematic_runtime = self._build_kinematic_rigid_runtime(
                sim_data=sim_data,
                compiled_rigid_by_env=compiled_rigid_by_env,
                device=device,
                constructed=constructed,
            )
            self._finalize_solvers(
                sim_data=sim_data,
                solvers=solvers,
                compiled_rigid_by_env=compiled_rigid_by_env,
                constructed=constructed,
            )
            return self._publish_ready(
                device=device,
                sim_data=sim_data,
                solvers=solvers,
                kinematic_runtime=kinematic_runtime,
                physics_groups=physics_groups,
                solvers_by_group=solvers_by_group,
                solvers_by_group_all=solvers_by_group_all,
            )
        except BaseException:
            self._rollback_finalize(constructed)
            raise

    def _validate_finalize_inputs(self, device: str) -> int:
        """Validate lifecycle state, device string, and solver batch constraints."""
        if self._state != "configuring":
            raise RuntimeError("Scene.finalize() is only valid once from configuring state")
        if not isinstance(device, str) or not device:
            raise ValueError("device must be a non-empty string")
        num_envs = self._num_envs

        for solver in self._solvers:
            if not getattr(solver, "supports_batch", True) and num_envs != 1:
                raise NotImplementedError(
                    f"{getattr(solver, 'name', type(solver).__name__)} supports num_envs=1, got {num_envs}"
                )
        return num_envs

    def _build_scene_skeleton(
        self,
        *,
        device: str,
        num_envs: int,
        compiled_rigid_by_env: tuple[CompiledEntity, ...],
    ) -> tuple[SimData, list[Any], dict[str, PhysicsGroup]]:
        """Build finalize-local runtime containers without publishing Scene state."""
        sim_data = SimData(device=device, num_envs=num_envs)
        solvers = list(self._solvers)
        env_ids = tuple(range(num_envs))
        physics_group_ids = tuple(
            dict.fromkeys(
                entity._spec.group_id
                for entity in self._entities.values()
                if entity.kind in {"rigid", "soft", "fluid", "particle"}
                and not (
                    entity.kind == "particle"
                    and entity._spec.solver is None
                    and entity._spec.group_id == "visual"
                )
            )
        ) or ("physics",)
        compositions = tuple(item.description for item in compiled_rigid_by_env)
        physics_groups = {
            group_id: PhysicsGroup(group_id, env_ids, compositions=compositions) for group_id in physics_group_ids
        }
        return sim_data, solvers, physics_groups

    def _match_group_solvers(
        self,
        *,
        physics_groups: dict[str, PhysicsGroup],
        solvers: list[Any],
    ) -> tuple[dict[str, Any], dict[str, tuple[Any, ...]]]:
        """Resolve solver ownership for every physics group before compiling device state."""
        solvers_by_group: dict[str, Any] = {}
        solvers_by_group_all: dict[str, tuple[Any, ...]] = {}
        for group in physics_groups.values():
            group_entities = [
                entity
                for entity in self.entities
                if entity._spec.group_id == group.group_id
                and entity.kind in {"rigid", "soft", "fluid", "particle"}
                and not (
                    entity.kind == "particle"
                    and entity._spec.solver is None
                    and entity._spec.group_id == "visual"
                )
            ]
            rigid_entities = [entity for entity in group_entities if entity.kind == "rigid"]
            kinematic_rigids = [entity for entity in rigid_entities if entity._spec.kinematic]
            dynamic_rigids = [entity for entity in rigid_entities if not entity._spec.kinematic]
            rigid_solvers = [solver for solver in solvers if "rigid" in getattr(solver, "entity_kinds", frozenset())]
            has_untyped_sole_solver = len(solvers) == 1 and not getattr(solvers[0], "entity_kinds", frozenset())
            if kinematic_rigids and (rigid_solvers or has_untyped_sole_solver):
                raise NotImplementedError(
                    f"physics group {group.group_id!r} cannot mix kinematic=True rigid entities "
                    "with a rigid dynamics solver"
                )
            physics_kinds = {entity.kind for entity in group_entities}
            if kinematic_rigids and not dynamic_rigids:
                physics_kinds.discard("rigid")
            candidates = [solver for solver in solvers if physics_kinds & getattr(solver, "entity_kinds", frozenset())]
            # Allow custom/test solvers that do not declare entity_kinds when there is a sole solver.
            if physics_kinds and not candidates and has_untyped_sole_solver:
                candidates = [solvers[0]]
            if physics_kinds and not candidates:
                raise RuntimeError(
                    f"physics group {group.group_id!r} with entity kinds {sorted(physics_kinds)} has no matching solver"
                )
            solvers_by_group_all[group.group_id] = tuple(candidates)
            if len(candidates) == 1:
                solvers_by_group[group.group_id] = candidates[0]
        return solvers_by_group, solvers_by_group_all

    def _build_kinematic_rigid_runtime(
        self,
        *,
        sim_data: SimData,
        compiled_rigid_by_env: tuple[CompiledEntity, ...],
        device: str,
        constructed: list[Any],
    ) -> _KinematicRigidRuntime | None:
        """Instantiate the internal kinematic FK runtime when all rigid entities are kinematic=True."""
        rigid_entities = [entity for entity in self.entities if entity.kind == "rigid"]
        if not rigid_entities or not all(entity._spec.kinematic for entity in rigid_entities):
            return None
        runtime = _KinematicRigidRuntime(
            self,
            sim_data,
            compiled_rigid_by_env,
            device=device,
        )
        constructed.append(runtime)
        return runtime

    def _finalize_solvers(
        self,
        *,
        sim_data: SimData,
        solvers: list[Any],
        compiled_rigid_by_env: tuple[CompiledEntity, ...],
        constructed: list[Any],
    ) -> None:
        """Declare and finalize each solver in registration order."""
        for solver in solvers:
            constructed.append(solver)
            solver.finalize(self, sim_data, compiled_rigid_by_env)

    def _publish_ready(
        self,
        *,
        device: str,
        sim_data: SimData,
        solvers: list[Any],
        kinematic_runtime: _KinematicRigidRuntime | None,
        physics_groups: dict[str, PhysicsGroup],
        solvers_by_group: dict[str, Any],
        solvers_by_group_all: dict[str, tuple[Any, ...]],
    ) -> SceneReady:
        """Publish compiled runtime state and return the immutable SceneReady report."""
        self._sim_data = sim_data
        self._device = device
        self._solvers = solvers
        self._kinematic_rigid_runtime = kinematic_runtime
        self._physics_groups = physics_groups
        self._solvers_by_group = solvers_by_group
        self._solvers_by_group_all = solvers_by_group_all
        ready = SceneReady.from_scene(self, sim_data)
        self._ready = ready
        self._state = "ready"
        self._sealed_error = None
        self._step_index = 0
        return ready

    def _rollback_finalize(self, constructed: list[Any]) -> None:
        """Close partially finalized solvers and clear transient finalize state."""
        for solver in reversed(constructed):
            solver.close()
        self._kinematic_rigid_runtime = None
        self._physics_groups.clear()
        self._solvers_by_group.clear()
        self._solvers_by_group_all.clear()
        self._sim_data = None
        self._device = None
        self._ready = None

    # ------------------------------------------------------------------------------------
    # ------------------------------ simulation lifecycle --------------------------------
    # ------------------------------------------------------------------------------------

    def reset(
        self,
        *,
        env_ids: Iterable[int] | None = None,
        initial: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        """Reset selected ENV rows through every registered solver.

        Args:
            env_ids: External ENV IDs to reset. ``None`` resets all environments.
            initial: Optional per-entity field overrides applied after solver reset,
                structured as ``{entity_path: {field_name: values}}``. When any rigid
                state field (such as ``qpos`` or ``qvel``) is overridden, rigid kinematics
                are refreshed automatically.
        """
        self._require_ready()
        selected = self._normalize_env_ids(env_ids)
        if not selected:
            return
        all_rows = tuple(range(self.num_envs))
        if self._sealed_error is not None and selected != all_rows:
            raise RuntimeError(
                f"Scene is sealed after a failed step ({self._sealed_error}); call full reset() or close() to recover"
            )
        for solver in self._solvers:
            if not getattr(solver, "supports_selected_reset", True) and selected != all_rows:
                raise NotImplementedError(f"{solver.name} reset requires all ENV rows in order")
        self.sim_data.wait_consumers()
        if self._kinematic_rigid_runtime is not None:
            self._kinematic_rigid_runtime.reset(env_ids=selected)
        for solver in self._solvers:
            solver.reset(env_ids=selected)
        if selected == all_rows:
            self._sealed_error = None
        self.sim_data.revision += 1
        if initial:
            needs_rigid_forward = False
            for path, field_values in initial.items():
                if path not in self._entities:
                    raise KeyError(f"unknown entity path in reset initial overrides: {path!r}")
                entity = self._entities[path]
                for field_name, values in field_values.items():
                    entity.write(field_name, values, env_ids=selected)
                    if entity.kind == "rigid" and field_name in {"qpos", "qvel"}:
                        needs_rigid_forward = True
            if needs_rigid_forward:
                self.forward(env_ids=selected)
                for solver in self._solvers:
                    on_rigid_reset = getattr(solver, "on_rigid_reset_synced", None)
                    if callable(on_rigid_reset):
                        on_rigid_reset(env_ids=selected)
        self._step_index = 0 if len(selected) == self.num_envs else self._step_index

    def apply_actions(self, *, env_ids: Iterable[int] | None = None) -> None:
        """Upload canonical control fields without advancing physics."""
        self._require_ready()
        selected = self._normalize_env_ids(env_ids)
        if not selected:
            return
        for solver in self._solvers:
            solver.upload_control(env_ids=selected)

    def step(self, *, dt: float, env_ids: Iterable[int] | None = None) -> None:
        """Advance all registered solvers by one outer timestep.

        Args:
            dt: Time advanced by the scene [s].
            env_ids: External IDs to advance. ``None`` advances the whole batch in row order.

        Raises:
            NotImplementedError: A registered solver requires a full ordered batch.
        """
        self._require_ready()
        if self._sealed_error is not None:
            raise RuntimeError(
                f"Scene is sealed after a failed step ({self._sealed_error}); call full reset() or close() to recover"
            )
        if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isfinite(float(dt)) or float(dt) <= 0.0:
            raise ValueError("dt must be a positive finite number")
        selected = self._normalize_env_ids(env_ids)
        if not selected:
            return
        all_rows = tuple(range(self.num_envs))
        for solver in self._solvers:
            if not getattr(solver, "supports_selected_step", True) and selected != all_rows:
                raise NotImplementedError(f"{solver.name} step requires all ENV rows in order")
        self.sim_data.wait_consumers()
        step_ctx = StepContext(
            float(dt),
            selected,
            step_index=self._step_index + 1,
            time=(self._step_index + 1) * dt,
        )
        for callback in tuple(self._pre_step_callbacks):
            callback(step_ctx)
        with profile_phase("sim.upload_control"):
            for solver in self._solvers:
                solver.upload_control(env_ids=selected)
        try:
            for solver in self._solvers:
                with profile_phase(f"sim.solver.{solver.name}"):
                    solver.step(step_ctx)
        except BaseException as exc:
            self._sealed_error = exc
            raise
        self.sim_data.revision += 1
        self._step_index += 1
        for callback in tuple(self._step_completed_callbacks):
            callback(step_ctx)

    def subscribe_pre_step(
        self,
        callback: Callable[[StepContext], None],
    ) -> Callable[[StepContext], None]:
        """Register a callback invoked before control upload on each ``step()``."""
        if not callable(callback):
            raise TypeError("callback must be callable")
        if callback not in self._pre_step_callbacks:
            self._pre_step_callbacks.append(callback)
        return callback

    def unsubscribe_pre_step(
        self,
        callback: Callable[[StepContext], None],
    ) -> None:
        """Remove a previously registered pre-step callback if present."""
        try:
            self._pre_step_callbacks.remove(callback)
        except ValueError:
            pass

    def subscribe_step_completed(
        self,
        callback: Callable[[StepContext], None],
    ) -> Callable[[StepContext], None]:
        """Register a read-only observer invoked after each ``step()`` commits ``SimData``."""
        if not callable(callback):
            raise TypeError("callback must be callable")
        if callback not in self._step_completed_callbacks:
            self._step_completed_callbacks.append(callback)
        return callback

    def unsubscribe_step_completed(
        self,
        callback: Callable[[StepContext], None],
    ) -> None:
        """Remove a previously registered step-completion observer if present."""
        try:
            self._step_completed_callbacks.remove(callback)
        except ValueError:
            pass

    def forward(
        self,
        *,
        env_ids: Iterable[int] | None = None,
    ) -> None:
        """Refresh rigid kinematics at the current configuration without advancing time."""
        self._require_ready()
        selected = self._normalize_env_ids(env_ids)
        if not selected:
            return
        ran_forward = False
        with profile_phase("sim.forward"):
            if self._kinematic_rigid_runtime is not None:
                self._kinematic_rigid_runtime.forward(env_ids=selected)
                ran_forward = True
            for solver in self._solvers:
                if "rigid" in getattr(solver, "entity_kinds", ()):
                    solver.forward(env_ids=selected)
                    ran_forward = True
        if ran_forward:
            self.sim_data.revision += 1

    def set_control(self, values_by_entity, *, env_ids=None):
        """Set actuator inputs indexed by entity path and external environment ID."""
        self._require_ready()
        for path, values in values_by_entity.items():
            self._entities[path].set_control(values, env_ids=env_ids)

    def observe(
        self,
        request: ObservationRequest | None = None,
        *,
        env_ids: Iterable[int] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Return requested fields as borrowed views; rendering is separate."""
        self._require_ready()
        selected = None if env_ids is None else self._normalize_env_ids(env_ids)
        fields = None if request is None else request.fields
        result: dict[str, dict[str, Any]] = {}
        for path in self._entities:
            names = tuple(name for (entity_path, name) in self._sim_data._bindings if entity_path == path)
            if fields is not None:
                names = tuple(fields.get(path, ()))
            result[path] = {name: self._sim_data.view(path, name, env_ids=selected) for name in names}
        return result

    def invalidate(self) -> None:
        """Invalidate field views after an explicit runtime rebind."""
        self._require_ready()
        self._sim_data.invalidate()

    def close(self) -> None:
        """Close solver runtimes and invalidate the Scene."""
        if self._state == "closed":
            return
        self._step_completed_callbacks.clear()
        for solver in reversed(self._solvers):
            solver.close()
        if self._kinematic_rigid_runtime is not None:
            self._kinematic_rigid_runtime.close()
            self._kinematic_rigid_runtime = None
        if self._sim_data is not None:
            self._sim_data.wait_consumers()
            self._sim_data.invalidate()
        _component_ops.clear_scene_components(self)
        self._sealed_error = None
        self._state = "closed"
        self._ready = None

    def _require_ready(self) -> None:
        if self._state != "ready" or self._sim_data is None:
            raise RuntimeError(f"Scene is {self._state}; call finalize() first")

    def _normalize_env_ids(self, env_ids: Iterable[int] | None) -> tuple[int, ...]:
        values = tuple(range(self.num_envs)) if env_ids is None else tuple(env_ids)
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 or v >= self.num_envs for v in values):
            raise ValueError(f"env_ids must be within [0, {self.num_envs})")
        if len(set(values)) != len(values):
            raise ValueError("env_ids must not contain duplicates")
        return values

    # ======== engine interface method ========

    @classmethod
    def load_usd(
        cls,
        path: str | Path,
        *,
        device: str = "cpu",
    ) -> "Scene":
        """Load a canonical ``/root/obj`` USD stage into a configuring Scene."""
        return load_scene_usd(cls, path, device=device)

    def clone_entity(
        self,
        entity: Entity,
        *,
        name: str,
    ) -> Entity:
        """Clone an existing entity in this Scene, preserving root transform and pose."""
        if not isinstance(entity, Entity):
            raise TypeError("entity must be an Entity")
        if self._entities.get(entity.name) is not entity:
            raise ValueError("entity must belong to this Scene")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("clone name must be a non-empty string")
        if self._state != "configuring":
            raise RuntimeError("entities can only be cloned before finalize")

        cloned_spec = replace(
            entity._spec,
            name=name,
            initial_transforms_by_env=None,
        )
        if type(entity) is Entity:
            cloned = Entity(self, cloned_spec)
        elif isinstance(entity, RigidEntity):
            cloned = RigidEntity(self, cloned_spec)
        else:
            cloned = Entity(self, cloned_spec)
        self._add_entity(cloned, restore_components=False)
        cloned.visualization = entity.visualization
        cloned._set_root_xform_direct(entity.root_xform)
        if entity._owned_geo_domain is not None:
            cloned._owned_geo_domain = clone_geo_domain_shallow(
                entity._owned_geo_domain,
                clone_materials=False,
            )
            if entity._geo_pose is not None:
                local_list = [
                    ek.mat44(entity._geo_pose.local_xforms[i].to_list())
                    for i in range(len(cloned._owned_geo_domain.xform_nodes))
                ]
                pose = cloned.geo_pose
                pose.local_xforms = ek.array(local_list, dtype=ek.mat44, device="cpu")
                cloned._refresh_geo_pose()
        if cloned_spec.visible and cloned_spec.asset is not None:
            self.add_render_source(RenderSource(name, cloned_spec.asset, cloned_spec.filter))
        _component_ops.clone_entity_components(self, entity, cloned)
        return cloned

    def save_usd(
        self,
        path: str | Path,
        *,
        overwrite: bool = False,
    ) -> Path:
        """Save this Scene to a canonical ``/root/obj`` USD file."""
        return save_scene_usd(self, path, overwrite=overwrite)

    def resolve_entity_paths(self) -> Mapping[str, str]:
        """Resolve and validate canonical ``/root/obj/...`` USD paths for all entities."""
        return _resolve_entity_paths(self)

    @staticmethod
    def _entity_geo_domain_or_none(
        entity: Entity,
    ) -> ek.GeoDomain | None:
        if entity._owned_geo_domain is not None:
            return entity._owned_geo_domain
        asset = entity.asset_for(0)
        if asset is None or not isinstance(asset.geo_domain, ek.GeoDomain):
            return None
        return asset.geo_domain

    # ======== material interface ========

    @property
    def material_assets(self) -> tuple[MaterialAsset, ...]:
        """Return stable editable material assets across all entities and the scene library."""
        discovered: dict[int, MaterialAsset] = {}
        ordered_assets: list[MaterialAsset] = []
        domains: list[ek.GeoDomain] = []
        for entity in self._entities.values():
            domain = self._entity_geo_domain_or_none(entity)
            if domain is not None:
                domains.append(domain)
        domains.append(self._material_library_domain)

        for domain in domains:
            for material_id, description in enumerate(domain.materials()):
                description_key = id(description)
                asset = self._material_assets.get(description_key)
                if asset is None:
                    asset = next(
                        (
                            candidate
                            for candidate in self._material_assets.values()
                            if (domain, material_id) in candidate.bindings
                        ),
                        None,
                    )
                    if asset is not None and len(asset.bindings) == 1:
                        old_key = id(asset.description)
                        asset._replace_source_description(domain, material_id, description)
                        self._material_assets.pop(old_key, None)
                if asset is None or asset.description is not description:
                    asset = MaterialAsset(domain, material_id, owner=self)
                    self._material_assets[description_key] = asset
                asset._register_binding(domain, material_id)
                if description_key not in discovered:
                    discovered[description_key] = asset
                    ordered_assets.append(asset)

        usage_map = _material_ops.collect_scene_material_usages(self, ordered_assets)
        for asset in ordered_assets:
            asset._set_usages(tuple(usage_map[id(asset.description)]))

        self._material_assets = discovered
        return tuple(ordered_assets)

    def create_material(
        self,
        description: ek.MaterialDescription | None = None,
        *,
        model_id: str = "UsdPreviewSurface",
        name: str | None = None,
    ) -> MaterialAsset:
        """Create and register an unbound MaterialAsset in the scene material library."""
        if description is None:
            resolved = material_description_from_sdr(model_id)
        else:
            if not isinstance(description, ek.MaterialDescription):
                raise TypeError("description must be an ektro.MaterialDescription or None")
            resolved = description
        if name is not None:
            if not isinstance(name, str):
                raise TypeError("name must be a string or None")
            if not name.strip():
                raise ValueError("name must not be empty or whitespace")
            self._validate_material_asset_name(None, name)
            resolved.metadata["lambda_asset_name"] = name
        material_id = self._material_library_domain.add_material(resolved)
        asset = MaterialAsset(self._material_library_domain, material_id, owner=self)
        self._material_assets[id(resolved)] = asset
        return asset

    def duplicate_material(
        self,
        source: MaterialAsset,
        *,
        name: str | None = None,
    ) -> MaterialAsset:
        """Create an independent unbound copy of an existing MaterialAsset in this Scene."""
        if not isinstance(source, MaterialAsset):
            raise TypeError("source must be a MaterialAsset")
        if not any(candidate is source for candidate in self.material_assets):
            raise ValueError("source material asset must belong to this Scene")
        if name is None:
            base_name = f"{source.name}_copy"
            candidate_name = base_name
            suffix = 2
            existing_names = {item.name for item in self.material_assets}
            while candidate_name in existing_names:
                candidate_name = f"{base_name}_{suffix}"
                suffix += 1
            name = candidate_name
        cloned = clone_material_description(source.description)
        return self.create_material(cloned, name=name)

    def assign_material(
        self,
        asset: MaterialAsset,
        entity: Entity,
        view_id: int,
        *,
        subset_name: str | None = None,
    ) -> None:
        """Assign an existing scene MaterialAsset to one GeoView or GeomSubset on ``entity``."""
        _material_ops.assign_material(
            self,
            asset,
            entity,
            view_id,
            subset_name=subset_name,
        )

    def unbind_material(
        self,
        entity: Entity,
        view_id: int,
        *,
        subset_name: str | None = None,
    ) -> None:
        """Clear the material binding on one GeoView or GeomSubset without deleting shared assets."""
        _material_ops.unbind_material(
            self,
            entity,
            view_id,
            subset_name=subset_name,
        )

    def _validate_material_asset_name(
        self,
        asset: MaterialAsset | None,
        name: str,
    ) -> None:
        if not isinstance(name, str):
            raise TypeError("name must be a string")
        if not name.strip():
            raise ValueError("name must not be empty or whitespace")
        for candidate in self.material_assets:
            if candidate is asset:
                continue
            if candidate.name == name:
                raise ValueError(f"duplicate material asset name: {name!r}")

    def _ensure_writable_material(
        self,
        asset: MaterialAsset,
    ) -> None:
        old_desc = asset.description
        shared_immutable_entities: list[Entity] = []
        for entity in self._entities.values():
            if entity._owned_geo_domain is not None:
                continue
            source_asset = entity.asset_for(0)
            if source_asset is None or not isinstance(source_asset.geo_domain, ek.GeoDomain):
                continue
            if any(desc is old_desc for desc in source_asset.geo_domain.materials()):
                shared_immutable_entities.append(entity)
        if not shared_immutable_entities:
            return

        new_desc = clone_material_description(old_desc)
        old_key = id(old_desc)
        new_bindings: list[tuple[ek.GeoDomain, int]] = []
        for entity in shared_immutable_entities:
            owned = entity._ensure_owned_geo_domain(clone_materials=False)
            for mid, desc in enumerate(owned.materials()):
                if desc is old_desc:
                    owned.set_material(mid, new_desc)
                    new_bindings.append((owned, mid))
        for entity in self._entities.values():
            owned = entity._owned_geo_domain
            if owned is None or entity in shared_immutable_entities:
                continue
            for mid, desc in enumerate(owned.materials()):
                if desc is old_desc:
                    owned.set_material(mid, new_desc)
                    new_bindings.append((owned, mid))
        for mid, desc in enumerate(self._material_library_domain.materials()):
            if desc is old_desc:
                self._material_library_domain.set_material(mid, new_desc)
                new_bindings.append((self._material_library_domain, mid))

        if new_bindings:
            primary_domain, primary_mid = new_bindings[0]
            asset._replace_source_description(primary_domain, primary_mid, new_desc)
            for domain, mid in new_bindings[1:]:
                asset._register_binding(domain, mid)
            self._material_assets.pop(old_key, None)
            self._material_assets[id(new_desc)] = asset

    # ======== component interface method ========

    def add_component(
        self,
        component: Component,
        *,
        entity: Entity | None = None,
        xform_node_id: int | None = None,
    ) -> Component:
        """Attach a registered Component to the scene root, an entity root, or one node."""
        return _component_ops.add_component(
            self,
            component,
            entity=entity,
            xform_node_id=xform_node_id,
        )

    def remove_component(
        self,
        component: Component,
    ) -> None:
        """Detach and remove a Component attached to this Scene."""
        _component_ops.remove_component(self, component)

    def get_components(
        self,
        *,
        entity: Entity | None = None,
        xform_node_id: int | None = None,
        component_type: type[_TComponent] | None = None,
        include_nodes: bool = False,
    ) -> tuple[Component, ...]:
        """Return attached components on one mount key or across all nodes of an Entity."""
        return _component_ops.get_components(
            self,
            entity=entity,
            xform_node_id=xform_node_id,
            component_type=component_type,
            include_nodes=include_nodes,
        )

    def get_component(
        self,
        component_type: type[_TComponent],
        *,
        entity: Entity | None = None,
        xform_node_id: int | None = None,
    ) -> _TComponent | None:
        """Return the unique matching Component on one mount key, or None when absent."""
        return _component_ops.get_component(
            self,
            component_type,
            entity=entity,
            xform_node_id=xform_node_id,
        )

    def find_components(
        self,
        component_type: type[_TComponent] | None = None,
    ) -> tuple[Component, ...]:
        """Return all attached components across this Scene, optionally filtered by class."""
        return _component_ops.find_components(self, component_type)

    def subscribe_component_changed(
        self,
        callback: ComponentEventCallback,
    ) -> None:
        """Subscribe to scene-wide component added, removed, and changed events."""
        _component_ops.subscribe_component_changed(self, callback)

    def unsubscribe_component_changed(
        self,
        callback: ComponentEventCallback,
    ) -> None:
        """Unsubscribe a previously registered scene-wide component event listener."""
        _component_ops.unsubscribe_component_changed(self, callback)
