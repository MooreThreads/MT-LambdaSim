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

"""Read and control the rigid bodies and joints of an entity."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import ektro as ek

from lambdasim.assets.rigid.overrides import (
    ActuatorPropertyOverride,
    BodyPropertyOverride,
    ContactPropertyOverride,
    JointPropertyOverride,
)
from lambdasim.core.simdata import FieldView
from lambdasim.entities.base import Entity


class RigidEntity(Entity):
    """Semantic handle for a rigid body or multi-joint articulation across all environments.

    In a multi-entity rigid scene (for example a robot arm interacting with several tabletop
    objects), the rigid solver stores one contiguous batch buffer per ``PhysicsGroup`` (such as
    ``qpos [W, total_nq]`` and ``body_q [W, total_nbody, 7]``). ``RigidEntity`` slices out only
    the columns belonging to this specific actor via ``FieldBinding(mode="row_slice")``, so
    ``robot.set_joint_targets(...)`` and ``box.get_link_poses(...)`` operate on each actor's own
    degrees of freedom and links independently. All public rotations use ``(x, y, z, w)`` order.
    """

    kind = "rigid"

    def __init__(
        self,
        scene: Any,
        spec: Any,
    ) -> None:
        """Initialize the rigid entity handle prior to ``Scene.finalize`` compilation.

        Args:
            scene: Owning ``Scene`` instance.
            spec: Internal mount specification for a rigid entity.
        """
        super().__init__(scene, spec)
        self._link_paths: tuple[str, ...] = ()
        self._joint_paths: tuple[str, ...] = ()
        self._actuated_joint_paths: tuple[str, ...] = ()
        self._actuator_paths: tuple[str, ...] = ()
        self._body_target_paths: tuple[str, ...] = ()
        self._dof_limits: tuple[tuple[float, float], ...] = ()
        self._actuated_dof_limits: tuple[tuple[float, float], ...] = ()
        self._property_overrides: list[tuple[tuple[int, ...] | None, Any]] = []
        self._collapse_fixed_joints: bool = False
        self._locked_joints: tuple[str, ...] = ()

    # ------------------------------------------------------------------------------------
    # ----------------------------------- properties -------------------------------------
    # ------------------------------------------------------------------------------------

    def export_collision_mesh(self, path: str | Path, *, env_id: int = 0) -> Path:
        """Write this entity's active mesh colliders to a world-space OBJ (Z-up, meters).

        Call after finalize, between simulation steps. Each named object is one
        convex geom. Analytic primitives and contact margins are excluded.
        This diagnostic read synchronizes device buffers.
        """
        self._scene._normalize_env_ids((env_id,))
        solver = self._scene.solver_for(self._spec.group_id, kind="rigid")
        return solver.export_collision_mesh(self, Path(path), env_id=env_id)

    @property
    def link_paths(self) -> tuple[str, ...]:
        """Ordered link paths matching axis 1 of ``get_link_poses()``."""
        self._scene._require_ready()
        return self._link_paths

    @property
    def joint_paths(self) -> tuple[str, ...]:
        """Ordered non-fixed joint paths owned by this entity."""
        self._scene._require_ready()
        return self._joint_paths

    @property
    def actuated_joint_paths(self) -> tuple[str, ...]:
        """Ordered joint paths driven by actuators, matching ``joint_target_pos`` columns."""
        self._scene._require_ready()
        return self._actuated_joint_paths

    @property
    def actuator_paths(self) -> tuple[str, ...]:
        """Ordered actuator paths matching ``ctrl`` columns."""
        self._scene._require_ready()
        return self._actuator_paths

    @property
    def body_target_paths(self) -> tuple[str, ...]:
        """Ordered pose-target-driven link paths matching axis 1 of ``get_body_targets()``."""
        self._scene._require_ready()
        return self._body_target_paths

    # ------------------------------------------------------------------------------------
    # ---------------------------- compile-time properties -------------------------------
    # ------------------------------------------------------------------------------------

    def _record_property_override(
        self,
        override: Any,
        *,
        env_ids: Iterable[int] | None,
    ) -> None:
        if self._scene._state != "configuring":
            raise RuntimeError("rigid physical properties can only be configured before finalize()")
        if env_ids is None:
            selected = None
        else:
            selected = self._scene._normalize_env_ids(env_ids)
            if not selected:
                raise ValueError("env_ids must not be empty")
        self._property_overrides.append((selected, override))

    def _has_per_env_overrides(self) -> bool:
        return any(
            env_ids is not None and len(env_ids) != self._scene.num_envs for env_ids, _ in self._property_overrides
        )

    def _overrides_for_env(self, env_id: int) -> tuple[Any, ...]:
        return tuple(override for env_ids, override in self._property_overrides if env_ids is None or env_id in env_ids)

    def set_body_properties(
        self,
        *,
        links: str | Sequence[str] | None = None,
        mass: float | None = None,
        center_of_mass: Any = None,
        inertia: Any = None,
        gravcomp: float | None = None,
        starts_asleep: bool | None = None,
        env_ids: Iterable[int] | None = None,
    ) -> None:
        """Configure inertial or gravity-compensation properties before ``Scene.finalize``.

        Args:
            links: Optional link path(s) within this entity; ``None`` applies to all links.
            mass: Body mass [kg].
            center_of_mass: Link-local center of mass ``(x, y, z)`` [m].
            inertia: Symmetric positive-definite 3x3 inertia tensor about COM [kg*m^2].
            gravcomp: Gravity compensation fraction in ``[0, 1]``.
            starts_asleep: Initial sleeping policy when supported by the solver.
            env_ids: Optional external ENV IDs; ``None`` applies to all environments.
        """
        override = BodyPropertyOverride(
            links=links,  # type: ignore[arg-type]
            mass=mass,
            center_of_mass=center_of_mass,
            inertia=inertia,
            gravcomp=gravcomp,
            starts_asleep=starts_asleep,
        )
        self._record_property_override(override, env_ids=env_ids)

    def set_contact_properties(
        self,
        *,
        links: str | Sequence[str] | None = None,
        geoms: str | Sequence[str] | None = None,
        sliding_friction: float | None = None,
        torsional_friction: float | None = None,
        rolling_friction: float | None = None,
        collision_enabled: bool | None = None,
        collision_group: int | None = None,
        margin: float | None = None,
        gap: float | None = None,
        env_ids: Iterable[int] | None = None,
    ) -> None:
        """Configure collider friction, margins, and collision masks before ``Scene.finalize``.

        Args:
            links: Optional link path(s) whose colliders are updated; exclusive with ``geoms``.
            geoms: Optional collider path(s) within this entity; exclusive with ``links``.
            sliding_friction: Unitless sliding friction coefficient.
            torsional_friction: Torsional friction coefficient [m].
            rolling_friction: Rolling friction coefficient [m].
            collision_enabled: Enable or disable contact generation on matching colliders.
            collision_group: Non-negative collision group index in ``[0, 31]``.
            margin: Contact detection margin [m].
            gap: Inactive buffer region inside the contact margin [m].
            env_ids: Optional external ENV IDs; ``None`` applies to all environments.
        """
        override = ContactPropertyOverride(
            links=links,  # type: ignore[arg-type]
            geoms=geoms,  # type: ignore[arg-type]
            sliding_friction=sliding_friction,
            torsional_friction=torsional_friction,
            rolling_friction=rolling_friction,
            collision_enabled=collision_enabled,
            collision_group=collision_group,
            margin=margin,
            gap=gap,
        )
        self._record_property_override(override, env_ids=env_ids)

    def set_joint_properties(
        self,
        *,
        joints: str | Sequence[str] | None = None,
        limit_lower: float | None = None,
        limit_upper: float | None = None,
        velocity_limit: float | None = None,
        passive_damping: float | None = None,
        friction: float | None = None,
        armature: float | None = None,
        initial_position: float | None = None,
        initial_velocity: float | None = None,
        env_ids: Iterable[int] | None = None,
    ) -> None:
        """Configure scalar hinge or slide joint parameters before ``Scene.finalize``.

        Args:
            joints: Optional joint path(s) within this entity; ``None`` updates all hinge/slide joints.
            limit_lower: Lower position limit [rad] or [m].
            limit_upper: Upper position limit [rad] or [m].
            velocity_limit: Maximum commanded speed [rad/s] or [m/s].
            passive_damping: Passive joint damping [N*m*s/rad] or [N*s/m].
            friction: Dry joint friction loss [N*m] or [N].
            armature: Added rotor inertia [kg*m^2] or [kg].
            initial_position: Initial joint coordinate [rad] or [m].
            initial_velocity: Initial joint velocity [rad/s] or [m/s].
            env_ids: Optional external ENV IDs; ``None`` applies to all environments.
        """
        override = JointPropertyOverride(
            joints=joints,  # type: ignore[arg-type]
            limit_lower=limit_lower,
            limit_upper=limit_upper,
            velocity_limit=velocity_limit,
            passive_damping=passive_damping,
            friction=friction,
            armature=armature,
            initial_position=initial_position,
            initial_velocity=initial_velocity,
        )
        self._record_property_override(override, env_ids=env_ids)

    def set_actuator_properties(
        self,
        *,
        joints: str | Sequence[str] | None = None,
        mode: str | None = None,
        stiffness: float | None = None,
        damping: float | None = None,
        target_position: float | None = None,
        target_velocity: float | None = None,
        effort_limit: float | None = None,
        env_ids: Iterable[int] | None = None,
    ) -> None:
        """Configure joint actuator drives before ``Scene.finalize``.

        Args:
            joints: Optional joint path(s) within this entity; ``None`` targets existing drives
                or all hinge/slide joints when creating drives with ``mode``.
            mode: Drive mode (``"position"``, ``"velocity"``, or ``"force"``).
            stiffness: Position proportional gain [N*m/rad] or [N/m].
            damping: Velocity derivative gain [N*m*s/rad] or [N*s/m].
            target_position: Initial position setpoint [rad] or [m].
            target_velocity: Initial velocity setpoint [rad/s] or [m/s].
            effort_limit: Symmetric maximum drive effort [N*m] or [N].
            env_ids: Optional external ENV IDs; ``None`` applies to all environments.
        """
        override = ActuatorPropertyOverride(
            joints=joints,  # type: ignore[arg-type]
            mode=mode,
            stiffness=stiffness,
            damping=damping,
            target_position=target_position,
            target_velocity=target_velocity,
            effort_limit=effort_limit,
        )
        self._record_property_override(override, env_ids=env_ids)

    def lock_joints(self, joints: Sequence[str]) -> None:
        """Convert named joints of this rigid entity into fixed joints before ``Scene.finalize``.

        Locked joints drop their authored drives and degrees of freedom at compile time.
        Combine with :meth:`collapse_fixed_joints` to merge locked sub-chains into retained
        parent bodies or the static world frame.

        Args:
            joints: Sequence of joint names or full USD joint paths to lock. Pass an empty
                sequence to clear previously recorded locked joints.
        """
        if self._scene._state != "configuring":
            raise RuntimeError("locked joints can only be configured before finalize()")
        if isinstance(joints, (str, bytes, bytearray)) or not isinstance(joints, Sequence):
            raise TypeError("joints must be a sequence of joint name strings")
        normalized: list[str] = []
        for item in joints:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("locked joint entries must be non-empty strings")
            normalized.append(item)
        self._locked_joints = tuple(dict.fromkeys(normalized))

    def collapse_fixed_joints(self, enabled: bool = True) -> None:
        """Collapse fixed-joint chains of this rigid entity before ``Scene.finalize``.

        Args:
            enabled: When ``True``, merge fixed-joint links (including any joints locked via
                :meth:`lock_joints`) into their nearest retained parent body or world frame.
        """
        if self._scene._state != "configuring":
            raise RuntimeError("collapse_fixed_joints can only be configured before finalize()")
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be a bool")
        self._collapse_fixed_joints = enabled

    # ------------------------------------------------------------------------------------
    # --------------------------------- state & control ----------------------------------
    # ------------------------------------------------------------------------------------

    def _bind_topology_metadata(
        self,
        *,
        link_paths: tuple[str, ...],
        joint_paths: tuple[str, ...],
        actuated_joint_paths: tuple[str, ...],
        actuator_paths: tuple[str, ...],
        dof_limits: tuple[tuple[float, float], ...],
        actuated_dof_limits: tuple[tuple[float, float], ...],
        body_target_paths: tuple[str, ...] = (),
    ) -> None:
        self._link_paths = link_paths
        self._joint_paths = joint_paths
        self._actuated_joint_paths = actuated_joint_paths
        self._actuator_paths = actuator_paths
        self._body_target_paths = body_target_paths
        self._dof_limits = dof_limits
        self._actuated_dof_limits = actuated_dof_limits

    def get_dof_limits(self, *, actuated_only: bool = False) -> tuple[tuple[float, float], ...]:
        """Return ``(lower, upper)`` joint limits in ``[rad]`` or ``[m]``.

        Unbounded degrees of freedom report ``(-inf, inf)``.

        Args:
            actuated_only: When ``True``, return limits only for columns of ``joint_target_pos``.

        Returns:
            One ``(lower, upper)`` pair per degree of freedom in entity order.
        """
        self._scene._require_ready()
        return self._actuated_dof_limits if actuated_only else self._dof_limits

    @property
    def kinematic(self) -> bool:
        """Return whether this rigid entity is driven purely by kinematics without dynamics integration."""
        return self._spec.kinematic

    def set_qpos(
        self,
        values: Any,
        *,
        env_ids: Iterable[int] | None = None,
        defer_forward: bool = False,
    ) -> None:
        """Write generalized joint coordinates and optionally refresh derived link poses.

        Args:
            values: Generalized joint coordinates in [rad] or [m], shaped ``(selected_envs, entity_nq)``
                or ``(entity_nq,)`` when targeting a single environment.
            env_ids: External ENV IDs in input row order. ``None`` updates all environments.
            defer_forward: When ``True``, skip immediate kinematics refresh so multiple entities
                can be updated before one batched ``Scene.forward()`` call.
        """
        device = str(self._scene.sim_data.device)
        payload = values.refresh() if hasattr(values, "refresh") else values
        if isinstance(payload, ek.EkArray):
            if len(payload.shape) == 1:
                payload = ek.array([payload.to_list()], dtype=ek.float32, device=device)
        elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes, bytearray)):
            items = tuple(payload)
            if items and isinstance(items[0], Sequence) and not isinstance(items[0], (str, bytes, bytearray)):
                payload = ek.array(items, dtype=ek.float32, device=device)
            else:
                payload = ek.array([items], dtype=ek.float32, device=device)
        elif hasattr(payload, "shape") and len(payload.shape) == 1:
            payload = ek.array([list(payload)], dtype=ek.float32, device=device)
        self.write("qpos", payload, env_ids=env_ids)
        if not defer_forward:
            self._scene.forward(env_ids=env_ids)

    def set_root_pose(
        self,
        poses: Any,
        *,
        env_ids: Iterable[int] | None = None,
        defer_forward: bool = False,
    ) -> None:
        """Move the free root and optionally refresh derived link poses immediately.

        Args:
            poses: World positions [m] and XYZW quaternions, shaped ``(selected_envs, 7)``.
            env_ids: External ENV IDs in input row order. ``None`` updates all environments.
            defer_forward: When ``True``, skip immediate kinematics writeback so multiple
                entities can be positioned before one batched ``Scene.forward()`` call.
        """
        self.write("qpos", poses, env_ids=env_ids)
        if not defer_forward:
            self._scene.forward(env_ids=env_ids)

    def get_qpos(self, *, env_ids: Iterable[int] | None = None) -> FieldView:
        """Read this entity's generalized joint coordinates.

        Args:
            env_ids: External ENV IDs to read. ``None`` reads every environment.

        Returns:
            Device field shaped ``(selected_envs, entity_nq)``. Hinge coordinates use [rad]
            and slide coordinates use [m]. Free joints store world position [m] followed
            by XYZW orientation; ball joints store only the XYZW orientation.
        """
        return self.read("qpos", env_ids=env_ids)

    def get_qvel(self, *, env_ids: Iterable[int] | None = None) -> FieldView:
        """Read this entity's generalized joint velocities.

        Args:
            env_ids: External ENV IDs to read. ``None`` reads every environment.

        Returns:
            Device field shaped ``(selected_envs, entity_nv)`` with linear speeds [m/s]
            and angular speeds [rad/s] in the generalized coordinates of each joint.
        """
        return self.read("qvel", env_ids=env_ids)

    def get_link_poses(self, *, env_ids: Iterable[int] | None = None) -> FieldView:
        """Read the world poses of this entity's links.

        Args:
            env_ids: External ENV IDs to read. ``None`` reads every environment.

        Returns:
            Device field shaped ``(selected_envs, links, 7)`` containing XYZ positions [m]
            followed by XYZW quaternions.
        """
        return self.read("body_q", env_ids=env_ids)

    def get_link_velocities(
        self,
        *,
        env_ids: Iterable[int] | None = None,
    ) -> FieldView:
        """Read world linear and angular velocities of this entity's links.

        Args:
            env_ids: External ENV IDs to read. ``None`` reads every environment.

        Returns:
            Device field shaped ``(selected_envs, links, 6)`` with linear velocities [m/s]
            followed by angular velocities [rad/s] in world coordinates.
        """
        return self.read("body_qd", env_ids=env_ids)

    def get_body_targets(
        self,
        *,
        env_ids: Iterable[int] | None = None,
    ) -> FieldView:
        """Read world pose targets for externally guided links of this entity.

        Args:
            env_ids: External ENV IDs to read. ``None`` reads every environment.

        Returns:
            Device field shaped ``(selected_envs, target_links, 7)`` containing world XYZ
            positions [m] followed by ``(x, y, z, w)`` quaternions.
        """
        return self.read("body_target_pose_xyzw", env_ids=env_ids)

    def set_body_targets(
        self,
        poses: Any,
        *,
        env_ids: Iterable[int] | None = None,
    ) -> None:
        """Write world pose targets for externally guided links of this entity.

        Args:
            poses: Target poses shaped ``(selected_envs, target_links, 7)`` or
                ``(selected_envs, 7)`` when this entity owns a single guided link.
                Each row stores world XYZ position [m] followed by an ``(x, y, z, w)`` quaternion.
            env_ids: External ENV IDs in input row order. ``None`` updates all environments.
        """
        device = str(self._scene.sim_data.device)
        payload = poses.refresh() if isinstance(poses, FieldView) else poses
        if isinstance(payload, ek.EkArray) and len(payload.shape) == 2 and len(self._body_target_paths) == 1:
            payload = ek.array([[row] for row in payload.to_list()], dtype=ek.float32, device=device)
        elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes, bytearray)):
            items = tuple(payload)
            if (
                len(self._body_target_paths) == 1
                and items
                and isinstance(items[0], Sequence)
                and not isinstance(items[0], (str, bytes, bytearray))
                and len(items[0]) == 7
                and isinstance(items[0][0], (int, float))
            ):
                payload = ek.array([[row] for row in items], dtype=ek.float32, device=device)
            else:
                payload = ek.array(items, dtype=ek.float32, device=device)
        self.write("body_target_pose_xyzw", payload, env_ids=env_ids)

    def set_joint_targets(self, values: Any, *, env_ids: Iterable[int] | None = None) -> None:
        """Set target positions for the entity's driven joints.

        Args:
            values: One row of target positions for each selected ENV, in [rad] or [m].
            env_ids: External ENV IDs in input row order. ``None`` updates all environments.
        """
        self.write("joint_target_pos", values, env_ids=env_ids)

    def set_control(self, values: Any, *, env_ids: Iterable[int] | None = None, target: str = "ctrl") -> None:
        """Set one type of actuator command for this entity.

        Args:
            values: Command rows in actuator order for ``ctrl`` or driven-joint order for targets.
            env_ids: External ENV IDs in input row order. ``None`` updates all environments.
            target: Direct actuator input, joint positions [m] or [rad], or velocities [m/s] or [rad/s].

        Raises:
            ValueError: The command type or input dimensions do not match the declared controls.
        """
        if target not in {"ctrl", "joint_target_pos", "joint_target_vel"}:
            raise ValueError(f"unsupported rigid control target: {target!r}")
        self.write(target, values, env_ids=env_ids)
