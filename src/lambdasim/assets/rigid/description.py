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

"""Backend-neutral rigid entity descriptions shared by dynamics consumers."""

from __future__ import annotations

import math
from dataclasses import dataclass

Pose = tuple[tuple[float, float, float], tuple[float, float, float, float]]
Matrix3 = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]
PathValues = tuple[tuple[str, tuple[float, ...]], ...]


@dataclass(frozen=True, slots=True)
class Actuator:
    """Actuator record preserved by the backend-neutral rigid entity description."""

    path: str
    """Source path of the drive."""
    joint_path: str
    """Path of the driven joint."""
    mode: str
    """Drive law, such as position, velocity or force."""
    stiffness: float = 0.0
    """Position gain [N/m] for slide joints or [N*m/rad] for hinge joints."""
    damping: float = 0.0
    """Velocity gain [N*s/m] for slide joints or [N*m*s/rad] for hinge joints."""
    target_position: tuple[float, ...] = ()
    """Authored target displacement [m] or angle [rad]."""
    target_velocity: tuple[float, ...] = ()
    """Authored target rate [m/s] or [rad/s]."""
    effort_limit: tuple[float, ...] = ()
    """Maximum drive effort [N] or [N*m]; empty uses the solver default."""
    control_range: tuple[float, float] | None = None
    """Lower and upper command bounds in the units of the drive mode."""
    force_range: tuple[float, float] | None = None
    """Lower and upper drive effort bounds [N] or [N*m]."""


@dataclass(frozen=True, slots=True)
class Articulation:
    """Robot or other multi-joint articulation ownership record."""

    path: str
    """Source path declaring the articulated assembly."""
    root_body_path: str
    """Path of the root link in the body records."""
    body_paths: tuple[str, ...]
    """Links belonging to this articulation."""
    joint_paths: tuple[str, ...]
    """Joints connecting its links."""
    tags: tuple[str, ...] = ()
    """Source labels used to select the articulation."""


@dataclass(frozen=True, slots=True)
class CollisionGeom:
    """Normalized collision-only geometry used by the rigid entity description.

    Visual mesh, material and UV data stay in GeoDomain/RenderScene and are not
    duplicated here. Mesh vertices/faces on this record are collision mesh data.
    """

    path: str
    """Source path of the collider."""
    body_path: str | None
    """Parent link path, or None for world geometry."""
    geom_type: str
    """Collision shape interpreted by the solver compiler."""
    size: tuple[float, ...]
    """Shape dimensions [m]: box half-extents, or radius and optional half-length."""
    local_pose: Pose
    """Collider pose relative to its body, with position [m] and XYZW quaternion."""
    collision_enabled: bool = True
    """Whether this geometry can generate contacts."""
    collision_group: int = 0
    """Authored group used by configured collision filtering."""
    margin: float = 0.0
    """Contact detection margin [m]."""
    gap: float = 0.0
    """Inactive region inside the contact margin [m]."""
    friction: tuple[float, ...] = ()
    """Sliding (unitless), torsional [m] and rolling [m] friction coefficients."""
    restitution: float = 0.0
    """Unitless coefficient of restitution."""
    condim: int | None = None
    """Contact constraint dimension; None uses the configured default."""
    solref: tuple[float, ...] = ()
    """MuJoCo contact response parameters; empty uses the configured defaults."""
    solimp: tuple[float, ...] = ()
    """MuJoCo contact impedance parameters; empty uses the configured defaults."""
    mesh_path: str | None = None
    """Source mesh path; None for procedural shapes."""
    mesh_vertices: tuple[float, ...] = ()
    """Flat XYZ coordinates of collision vertices in mesh-local space [m]."""
    mesh_faces: tuple[int, ...] = ()
    """Flat triangle indices into the collision vertex array."""


DEFAULT_GRAVITY_MAGNITUDE = 9.81


def default_gravity(up_axis: str) -> tuple[float, float, float]:
    """Return the default downward gravity vector for a stage up axis."""

    axis = str(up_axis).upper()
    if axis == "X":
        return (-DEFAULT_GRAVITY_MAGNITUDE, 0.0, 0.0)
    if axis == "Y":
        return (0.0, -DEFAULT_GRAVITY_MAGNITUDE, 0.0)
    if axis == "Z":
        return (0.0, 0.0, -DEFAULT_GRAVITY_MAGNITUDE)
    raise ValueError(f"unsupported up_axis: {up_axis!r}")


@dataclass(frozen=True, slots=True)
class RigidSceneConfig:
    """Backend-neutral scene configuration for rigid dynamics."""

    gravity: tuple[float, float, float]
    """World gravity vector [m/s^2]."""
    up_axis: str
    """Up axis of the source stage (X, Y or Z)."""
    meters_per_unit: float
    """Scale from source lengths to meters."""
    timestep: float = 1.0 / 60.0
    """Authored integration timestep [s]."""

    def __post_init__(self) -> None:
        gravity = tuple(float(value) for value in self.gravity)
        if len(gravity) != 3 or not all(math.isfinite(value) for value in gravity):
            raise ValueError("gravity must be a finite 3-vector")
        up_axis = str(self.up_axis).upper()
        if up_axis not in {"X", "Y", "Z"}:
            raise ValueError(f"unsupported up_axis: {self.up_axis!r}")
        meters = float(self.meters_per_unit)
        timestep = float(self.timestep)
        if not math.isfinite(meters) or meters <= 0.0:
            raise ValueError("meters_per_unit must be positive and finite")
        if not math.isfinite(timestep) or timestep <= 0.0:
            raise ValueError("timestep must be positive and finite")
        object.__setattr__(self, "gravity", gravity)
        object.__setattr__(self, "up_axis", up_axis)
        object.__setattr__(self, "meters_per_unit", meters)
        object.__setattr__(self, "timestep", timestep)


@dataclass(frozen=True, slots=True)
class RigidInitialState:
    """Path-keyed initial state for a static rigid entity description."""

    joint_positions: PathValues = ()
    """Joint coordinates by path [m] or [rad], with XYZW rotations."""
    joint_velocities: PathValues = ()
    """Generalized joint rates by path [m/s] or [rad/s]."""
    actuator_state: PathValues = ()
    """Initial drive activation values indexed by path."""
    control: PathValues = ()
    """Initial commands by drive path, in the units of each drive mode."""


@dataclass(frozen=True, slots=True)
class RigidBody:
    """Rigid body record used by the rigid entity description."""

    path: str
    """Source path identifying this link."""
    parent_path: str | None
    """Parent link path; None marks a root."""
    pose: Pose
    """Authored world pose with position [m] and quaternion (x, y, z, w)."""
    mass: float | None
    """Body mass [kg]; None leaves mass unspecified."""
    center_of_mass: tuple[float, float, float] | None
    """Link-local center of mass [m], when authored."""
    inertia: Matrix3 | None
    """Symmetric body inertia tensor at its center of mass [kg*m^2]."""
    gravcomp: float
    """Fraction of body gravity compensated by the solver."""
    armature: float
    """Added generalized inertia for synthesized DOFs [kg] or [kg*m^2]."""
    dynamic: bool
    """Whether the solver integrates this body."""
    tags: tuple[str, ...] = ()
    """Source labels used by selection."""
    principal_axes: tuple[float, float, float, float] | None = None
    """Inertial frame orientation relative to the body in XYZW order."""
    starts_asleep: bool = False
    """Authored initial sleeping state."""


@dataclass(frozen=True, slots=True)
class RigidJoint:
    """Joint record used by the rigid entity description."""

    path: str
    """Source or generated path identifying this joint."""
    authored: bool
    """True when the source defines the joint rather than the compiler."""
    parent_body_path: str | None
    """Parent link path; None anchors the joint to world."""
    child_body_path: str
    """Child link path."""
    joint_type: str
    """Joint type that determines its degrees of freedom."""
    parent_pose: Pose
    """Parent-local anchor with position [m] and XYZW orientation."""
    child_pose: Pose
    """Child-local anchor with position [m] and XYZW orientation."""
    axis: tuple[float, float, float]
    """Rotation or translation axis in the joint frame."""
    limit_lower: tuple[float, ...] = ()
    """Lower position limits [m] or [rad]; empty means unbounded."""
    limit_upper: tuple[float, ...] = ()
    """Upper position limits [m] or [rad]; empty means unbounded."""
    friction: tuple[float, ...] = ()
    """Dry friction by degree of freedom [N] or [N*m]."""
    passive_damping: tuple[float, ...] = ()
    """Passive damping by degree of freedom [N*s/m] or [N*m*s/rad]."""
    armature: tuple[float, ...] = ()
    """Added inertia by degree of freedom [kg] or [kg*m^2]."""
    initial_position: tuple[float, ...] = ()
    """Initial joint configuration [m], [rad] or XYZW quaternion."""
    initial_velocity: tuple[float, ...] = ()
    """Initial joint rates [m/s] or [rad/s]."""
    enabled: bool = True
    """Whether the authored joint participates in the compiled constraint graph."""
    velocity_limit: float | None = None
    """Maximum target rate [m/s] or [rad/s]; None means no rate limit."""
    friction_solimp: tuple[float, ...] = ()
    """MuJoCo friction constraint impedance; empty uses solver defaults."""
    limit_solref: tuple[float, ...] = ()
    """MuJoCo limit response for bounded hinge/slide joints."""
    limit_solimp: tuple[float, ...] = ()
    """MuJoCo limit impedance for bounded hinge/slide joints."""


@dataclass(frozen=True, slots=True)
class RigidEntityDesc:
    """Immutable host-side rigid entity description without visual ownership.

    ``geoms`` contains collision geometry only. Visual views are built from the
    GeoDomain by the RenderScene provider.
    """

    scene: RigidSceneConfig
    """Stage units, up axis, gravity and timestep."""
    articulations: tuple[Articulation, ...]
    """Articulation membership and roots."""
    bodies: tuple[RigidBody, ...]
    """Bodies in compilation order."""
    joints: tuple[RigidJoint, ...]
    """Joints connecting bodies or anchoring them to world."""
    geoms: tuple[CollisionGeom, ...]
    """Collision shapes referenced by the rigid solver."""
    actuators: tuple[Actuator, ...]
    """Joint drive descriptions."""
    initial_state: RigidInitialState
    """Authored state and control by path."""
    body_path_aliases: tuple[tuple[str, str | None], ...] = ()
    """Removed fixed-child paths mapped to retained bodies or None for world."""
    body_alias_relative_poses: tuple[tuple[str, str | None, Pose], ...] = ()
    """Collapsed body paths mapped to (retained_body_or_None, pose_in_retained_or_world_frame)."""
    body_canonical_paths: tuple[tuple[str, str | None], ...] = ()
    """Source body paths paired with their canonical scene paths."""
