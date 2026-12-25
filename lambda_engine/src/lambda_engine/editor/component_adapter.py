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

"""Component editor adapter registry and GripperSlot editor integration."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from math import isfinite
from typing import TYPE_CHECKING, Literal, Protocol

import ektro as ek
from lambdasim.components.base import Component
from lambdasim.components.gripper_slot import GripperSlotComponent
from lambdasim.entities.base import Entity
from lambdasim.robotics.gripper_slot import GripperSlot
from lambdasim.scene.scene import Scene

from ..ui.parameter import Parameter, StringParameter
from ..ui.parameter_editor import StringEditor
from ..ui.parameter_panel import ParameterGroup
from ..ui.parameter_schema import ParameterSchema, ParameterSchemaBinding
from ..ui.viewport_renderer import GizmoMode, GizmoSpace
from .guide import GuideDrawRecord, GuidePickResult, PolyLineGuide, TriangleGuide, Vec3Tuple

if TYPE_CHECKING:
    from .outliner import PrimSelection

_RIGID_TOL = 1.0e-4
_ORTHO_EPS = 1.0e-6
_ANGLE_FAN_SEGMENTS = 32
_VALID_SLOT_GUIDE_PARTS = frozenset(
    {"surface", "outline", "forward", "range", "angle_surface", "angle_outline"},
)
_SLOT_BOX_TRIANGLES: tuple[tuple[int, int, int], ...] = (
    (0, 1, 3),
    (0, 3, 2),
    (4, 6, 7),
    (4, 7, 5),
    (1, 5, 7),
    (1, 7, 3),
)
_SLOT_BOX_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 3),
    (3, 2),
    (2, 0),
    (4, 5),
    (5, 7),
    (7, 6),
    (6, 4),
    (1, 5),
    (3, 7),
)
_SLOT_FORWARD_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (1, 3),
)
_SLOT_RANGE_EDGES: tuple[tuple[int, int], ...] = ((0, 1),)
_SLOT_ANGLE_TRIANGLES: tuple[tuple[int, int, int], ...] = tuple(
    (0, index + 1, index + 2) for index in range(_ANGLE_FAN_SEGMENTS)
)
_SLOT_ANGLE_EDGES: tuple[tuple[int, int], ...] = (
    tuple((index + 1, index + 2) for index in range(_ANGLE_FAN_SEGMENTS))
    + ((0, 1), (0, _ANGLE_FAN_SEGMENTS + 1))
)

_ADAPTERS_BY_TYPE: dict[type[Component], ComponentEditorAdapter] = {}


@dataclass(frozen=True, slots=True)
class ComponentGroupSession:
    """Active parameter panel session owning editors and callbacks for one Component."""

    component: Component
    """Bound attached Component instance."""

    group: ParameterGroup
    """Rendered ParameterGroup including component editors and Remove Component action."""

    commit: Callable[[Parameter, object], None]
    """Commit handler writing one edited parameter value back to the component."""

    sync: Callable[[], None]
    """In-place value synchronization callback invoked after external mutations."""

    close: Callable[[], None]
    """Teardown callback releasing any underlying schema binding or nested editors."""


class ComponentGizmoTarget(Protocol):
    """Sub-element target driving the shared component Gizmo in a viewport."""

    @property
    def component(self) -> Component:
        ...

    @property
    def highlight_token(self) -> object:
        ...

    @property
    def gizmo_mode(self) -> GizmoMode:
        ...

    @property
    def gizmo_space(self) -> GizmoSpace:
        ...

    @property
    def gizmo_size_world(self) -> float | None:
        ...

    def sync(
        self,
        scene: Scene | None,
        selection: PrimSelection | None,
        *,
        dragging: bool,
    ) -> bool:
        ...

    def gizmo_world_xform(self) -> ek.mat44:
        ...

    def begin_drag(self) -> None:
        ...

    def apply_drag(
        self,
        world_xform: ek.mat44,
        *,
        operation: Literal["translate", "rotate"],
    ) -> bool:
        ...

    def end_drag(self) -> None:
        ...


class ComponentEditorAdapter(Protocol):
    """Presentation adapter mapping a headless Component class to editor UI and Visual Guides."""

    component_type: type[Component]
    display_name: str

    def add_reason(
        self,
        scene: Scene,
        entity: Entity | None,
        xform_node_id: int | None,
    ) -> str | None:
        ...

    def create_component(
        self,
        scene: Scene,
        entity: Entity | None,
        xform_node_id: int | None,
    ) -> Component:
        ...

    def create_session(
        self,
        component: Component,
        *,
        group_name: str,
        on_remove: Callable[[], None],
    ) -> ComponentGroupSession:
        ...

    def build_guides(
        self,
        component: Component,
        *,
        active_token: object = None,
    ) -> tuple[GuideDrawRecord, ...]:
        ...

    def create_gizmo_target(
        self,
        pick: GuidePickResult,
    ) -> ComponentGizmoTarget | None:
        ...


@dataclass
class _GripperSlotRow:
    center: ek.vec3 = field(metadata={"ui": "float3", "label": "Center"})
    euler: ek.vec3 = field(metadata={"ui": "float3", "label": "Rotation"})
    up_range: float = field(metadata={"ui": "float", "label": "Up Range"})
    slot_input_angle: float = field(metadata={"ui": "float", "label": "Input Angle"})
    LR: int = field(metadata={"ui": "int", "minimum": 0, "maximum": 1})
    GroupName: str = field(default="", metadata={"ui": "string", "label": "GroupName"})


def _new_gripper_slot_row() -> _GripperSlotRow:
    return _GripperSlotRow(
        center=ek.vec3(0.0, 0.0, 0.0),
        euler=ek.vec3(0.0, 0.0, 0.0),
        up_range=0.2,
        slot_input_angle=0.0,
        LR=0,
        GroupName="",
    )


def _vec3_to_tuple(vec: ek.vec3) -> Vec3Tuple:
    return (float(vec[0]), float(vec[1]), float(vec[2]))


def _transform_point_tuple(
    world_xform: ek.mat44,
    local_point: Vec3Tuple,
) -> Vec3Tuple:
    world_vec = ek.math.transform_point(
        world_xform,
        ek.vec3(local_point[0], local_point[1], local_point[2]),
    )
    return _vec3_to_tuple(world_vec)


def _euler_from_rotation_mat44(xform: ek.mat44) -> ek.vec3:
    r00 = float(xform[0, 0])
    r01 = float(xform[0, 1])
    r10 = float(xform[1, 0])
    r11 = float(xform[1, 1])
    r20 = float(xform[2, 0])
    r21 = float(xform[2, 1])
    r22 = float(xform[2, 2])
    pitch_sine = max(-1.0, min(1.0, -r20))
    pitch = ek.math.asin(pitch_sine)
    if abs(ek.math.cos(pitch)) > 1.0e-7:
        roll = ek.math.atan2(r21, r22)
        yaw = ek.math.atan2(r10, r00)
    else:
        roll = 0.0
        yaw = ek.math.atan2(-r01, r11)
    return ek.vec3(
        ek.math.degrees(roll),
        ek.math.degrees(pitch),
        ek.math.degrees(yaw),
    )


def _orthonormalize_axes(
    forward: ek.vec3,
    span_axis: ek.vec3,
) -> tuple[ek.vec3, ek.vec3]:
    fwd_len = float(ek.math.length(forward))
    if not isfinite(fwd_len) or fwd_len <= _ORTHO_EPS:
        raise ValueError("forward vector must be finite and non-zero")
    fwd = forward / fwd_len
    projected = span_axis - fwd * float(ek.math.dot(span_axis, fwd))
    span_len = float(ek.math.length(projected))
    if not isfinite(span_len) or span_len <= _ORTHO_EPS:
        raise ValueError("forward and span_axis must be linearly independent")
    span = projected / span_len
    return fwd, span


def _slot_from_row(
    row: _GripperSlotRow,
    previous: GripperSlot | None,
) -> GripperSlot:
    if not isinstance(row, _GripperSlotRow):
        raise TypeError("slot row must be a _GripperSlotRow instance")
    center = ek.vec3(float(row.center[0]), float(row.center[1]), float(row.center[2]))
    euler = ek.vec3(float(row.euler[0]), float(row.euler[1]), float(row.euler[2]))
    if not all(isfinite(float(euler[axis])) for axis in range(3)):
        raise ValueError("Rotation must contain finite coordinates")

    preserve_axes = (
        previous is not None
        and tuple(euler) == tuple(_euler_from_rotation_mat44(previous.eval_local_xform()))
    )
    if preserve_axes:
        assert previous is not None
        forward = previous.forward
        span_axis = previous.span_axis
    else:
        rotation = ek.math.transform_from_euler(ek.vec3(0.0, 0.0, 0.0), euler)
        require_rigid_world_xform(rotation, label="gripper slot rotation")
        raw_span = ek.math.transform_vector(rotation, ek.vec3(1.0, 0.0, 0.0))
        raw_fwd = ek.math.transform_vector(rotation, ek.vec3(0.0, 0.0, 1.0))
        forward, span_axis = _orthonormalize_axes(raw_fwd, raw_span)

    return GripperSlot(
        center=center,
        forward=forward,
        span_axis=span_axis,
        up_range=float(row.up_range),
        slot_input_angle=float(row.slot_input_angle),
        LR=row.LR,
        GroupName=row.GroupName,
    )


@dataclass
class _GripperSlotSchemaProxy:
    component: GripperSlotComponent

    def on_parameter_build(
        self,
        schema: ParameterSchema,
    ) -> None:
        schema.add_field(
            name="slots",
            dtype=list[_GripperSlotRow],
            metadata={
                "ui": "list",
                "label": "Slots",
                "item_metadata": {"ui": "struct"},
                "new_item_factory": _new_gripper_slot_row,
            },
            get_value=self.slot_rows,
            set_value=self.set_slot_rows,
        )

    def slot_rows(self) -> list[_GripperSlotRow]:
        rows: list[_GripperSlotRow] = []
        for slot in self.component.slots:
            euler = _euler_from_rotation_mat44(slot.eval_local_xform())
            rows.append(
                _GripperSlotRow(
                    center=slot.center,
                    euler=euler,
                    up_range=slot.up_range,
                    slot_input_angle=slot.slot_input_angle,
                    LR=slot.LR,
                    GroupName=slot.GroupName,
                ),
            )
        return rows

    def set_slot_rows(
        self,
        values: list[_GripperSlotRow],
    ) -> None:
        previous = self.component.slots
        next_slots = [
            _slot_from_row(row, previous[index] if index < len(previous) else None)
            for index, row in enumerate(values)
        ]
        if tuple(next_slots) == previous:
            return
        self.component.set_slots(next_slots)


def register_component_editor_adapter(
    adapter: ComponentEditorAdapter,
) -> ComponentEditorAdapter:
    """Register one ComponentEditorAdapter for its declared Component subclass."""
    component_type = adapter.component_type
    if (
        not isinstance(component_type, type)
        or not issubclass(component_type, Component)
        or component_type is Component
    ):
        raise TypeError("adapter.component_type must be a concrete Component subclass")
    display_name = adapter.display_name
    if not isinstance(display_name, str) or not display_name or display_name != display_name.strip():
        raise ValueError("adapter.display_name must be a non-empty trimmed string")
    for method_name in (
        "add_reason",
        "create_component",
        "create_session",
        "build_guides",
        "create_gizmo_target",
    ):
        if not callable(getattr(adapter, method_name, None)):
            raise TypeError(f"adapter.{method_name} must be callable")
    if component_type in _ADAPTERS_BY_TYPE:
        raise ValueError(f"editor adapter is already registered for {component_type.__name__}")
    _ADAPTERS_BY_TYPE[component_type] = adapter
    return adapter


def get_component_editor_adapter(
    component_type: type[Component],
) -> ComponentEditorAdapter | None:
    """Return the registered ComponentEditorAdapter for component_type, or None."""
    if not isinstance(component_type, type) or not issubclass(component_type, Component):
        raise TypeError("component_type must be a Component subclass")
    return _ADAPTERS_BY_TYPE.get(component_type)


def list_component_editor_adapters() -> tuple[ComponentEditorAdapter, ...]:
    """Return all registered ComponentEditorAdapter instances in registration order."""
    return tuple(_ADAPTERS_BY_TYPE.values())


def component_display_name(
    component_type: type[Component],
) -> str:
    """Resolve the human-readable UI label for a registered Component subclass."""
    if not isinstance(component_type, type) or not issubclass(component_type, Component):
        raise TypeError("component_type must be a Component subclass")
    adapter = _ADAPTERS_BY_TYPE.get(component_type)
    if adapter is not None:
        return adapter.display_name
    stripped = component_type.__name__.removesuffix("Component")
    return stripped or component_type.__name__


def build_fallback_component_session(
    component: Component,
    *,
    group_name: str,
    on_remove: Callable[[], None],
) -> ComponentGroupSession:
    """Build a read-only Type ID and Remove Component card for components without a dedicated adapter."""
    if not isinstance(component, Component):
        raise TypeError("component must be a Component instance")
    if not callable(on_remove):
        raise TypeError("on_remove must be callable")

    type_editor = StringEditor(
        StringParameter(
            name=f"{group_name}.type_id",
            label="Type ID",
            value=component.type_id,
            editable=False,
        ),
    )
    group = ParameterGroup(
        name=group_name,
        label=component_display_name(type(component)),
        editors=(type_editor,),
        actions=(("Remove Component", on_remove),),
    )

    def commit(parameter: Parameter, _value: object) -> None:
        raise PermissionError(f"component field is read-only: {parameter.name!r}")

    def sync() -> None:
        type_editor.set_value(component.type_id, notify=False)

    def close() -> None:
        return None

    return ComponentGroupSession(
        component=component,
        group=group,
        commit=commit,
        sync=sync,
        close=close,
    )


def require_rigid_world_xform(
    xform: ek.mat44,
    *,
    label: str,
) -> ek.mat44:
    """Validate that an ek.mat44 is a right-handed rigid transform without scale or shear."""
    if not isinstance(xform, ek.mat44):
        raise TypeError(f"{label} must be an ek.mat44")
    rows = xform.to_list()
    for row in rows:
        for item in row:
            if not isfinite(float(item)):
                raise ValueError(f"{label} must contain finite values")
    for col in range(4):
        expected = 1.0 if col == 3 else 0.0
        if abs(float(rows[3][col]) - expected) > _RIGID_TOL:
            raise ValueError(f"{label} must have homogeneous last row [0, 0, 0, 1]")

    columns = [
        ek.vec3(float(rows[0][col]), float(rows[1][col]), float(rows[2][col]))
        for col in range(3)
    ]
    for column in columns:
        if abs(float(ek.math.length(column)) - 1.0) > _RIGID_TOL:
            raise ValueError(f"{label} must be a rigid transform without scaling")
    for first, second in ((0, 1), (0, 2), (1, 2)):
        if abs(float(ek.math.dot(columns[first], columns[second]))) > _RIGID_TOL:
            raise ValueError(f"{label} must have orthogonal rotation columns")

    rotation = ek.mat33([[float(rows[row][col]) for col in range(3)] for row in range(3)])
    det = float(ek.math.determinant(rotation))
    if not isfinite(det) or abs(det - 1.0) > _RIGID_TOL:
        raise ValueError(f"{label} must be a right-handed rigid transform with det == +1")
    return ek.mat44(rows)


def apply_gripper_slot_gizmo_world_xform(
    component: GripperSlotComponent,
    slot_index: int,
    world_xform: ek.mat44,
    *,
    operation: Literal["translate", "rotate"],
    expected_revision: int,
) -> bool:
    """Apply a local RT Gizmo world transform to one GripperSlot in component.

    Returns ``True`` when the slot changed and was written back via ``component.set_slot``,
    or ``False`` when the resulting ``GripperSlot`` is identical to the existing value.
    """
    if not isinstance(component, GripperSlotComponent):
        raise TypeError("component must be a GripperSlotComponent")
    if not component.attached:
        raise RuntimeError("GripperSlotComponent must be attached to a Scene")
    if expected_revision != component.revision:
        raise RuntimeError("gripper slot revision is stale")
    if operation not in ("translate", "rotate"):
        raise ValueError(f"unsupported gripper slot gizmo operation: {operation!r}")

    rigid_world = require_rigid_world_xform(world_xform, label="gripper slot gizmo")
    parent = require_rigid_world_xform(component.resolve_world_xform(), label="gripper slot parent")
    local = require_rigid_world_xform(ek.math.inverse(parent) @ rigid_world, label="gripper slot local")

    slot = component.get_slot(slot_index)
    if operation == "translate":
        local_center = ek.vec3(float(local[0, 3]), float(local[1, 3]), float(local[2, 3]))
        updated = slot.replace(center=local_center)
    else:
        raw_span = ek.vec3(float(local[0, 0]), float(local[1, 0]), float(local[2, 0]))
        raw_fwd = ek.vec3(float(local[0, 2]), float(local[1, 2]), float(local[2, 2]))
        forward, span_axis = _orthonormalize_axes(raw_fwd, raw_span)
        updated = slot.with_pose(center=slot.center, forward=forward, span_axis=span_axis)

    if updated == slot:
        return False
    component.set_slot(slot_index, updated)
    return True


def _build_slot_angle_guides(
    *,
    entity: Entity,
    xform_node_id: int | None,
    component: GripperSlotComponent,
    parent_world: ek.mat44,
    prefix: str,
    slot: GripperSlot,
    active: bool,
) -> tuple[GuideDrawRecord, GuideDrawRecord]:
    factor_scale = min(1.0, 360.0 / abs(slot.slot_input_angle))
    fan_origin = slot.center - slot.forward * 0.05
    local_points: list[Vec3Tuple] = [_vec3_to_tuple(fan_origin)]
    for sample in range(_ANGLE_FAN_SEGMENTS + 1):
        factor = (2.0 * sample / float(_ANGLE_FAN_SEGMENTS) - 1.0) * factor_scale
        _up, direction, _span = slot.eval_world_grasp_frame(input_angle_factor=factor)
        local_points.append(_vec3_to_tuple(fan_origin + direction * 0.10))

    point_tuple = tuple(local_points)
    world_points = tuple(_transform_point_tuple(parent_world, point) for point in point_tuple)
    surface_guide = TriangleGuide(
        name=f"{prefix}/angle_surface",
        points=point_tuple,
        triangles=_SLOT_ANGLE_TRIANGLES,
        color=(0.2, 0.65, 1.0),
        opacity=0.08,
    )
    outline_guide = PolyLineGuide(
        name=f"{prefix}/angle_outline",
        points=point_tuple,
        edges=_SLOT_ANGLE_EDGES,
    )
    return (
        GuideDrawRecord(
            entity=entity,
            xform_node_id=xform_node_id,
            component=component,
            guide=surface_guide,
            world_points=world_points,
            selected=active,
            color_override=(0.2, 0.65, 1.0),
            opacity=0.16 if active else 0.08,
        ),
        GuideDrawRecord(
            entity=entity,
            xform_node_id=xform_node_id,
            component=component,
            guide=outline_guide,
            world_points=world_points,
            selected=active,
            color_override=(0.3, 0.7, 1.0),
            opacity=0.9 if active else 0.6,
        ),
    )


def _build_single_slot_guides(
    *,
    entity: Entity,
    xform_node_id: int | None,
    component: GripperSlotComponent,
    parent_world: ek.mat44,
    slot_index: int,
    slot: GripperSlot,
    active: bool,
) -> list[GuideDrawRecord]:
    prefix = f"gripper_slots/{component.revision}/{slot_index}"
    up = slot.up_axis
    half_range = slot.up_range * 0.5

    # Keep the back face at center and the open end facing +forward.
    box_local = tuple(
        _vec3_to_tuple(slot.center + slot.span_axis * x + up * y + slot.forward * z)
        for x in (-0.02, 0.02)
        for y in (-half_range, half_range)
        for z in (0.08, 0.0)
    )
    box_world = tuple(_transform_point_tuple(parent_world, point) for point in box_local)

    forward_local = (
        _vec3_to_tuple(slot.center - slot.forward * 0.08),
        _vec3_to_tuple(slot.center + slot.forward * 0.04),
        _vec3_to_tuple(slot.center + slot.forward * 0.025 + slot.span_axis * 0.008),
        _vec3_to_tuple(slot.center + slot.forward * 0.025 - slot.span_axis * 0.008),
    )
    forward_world = tuple(_transform_point_tuple(parent_world, point) for point in forward_local)

    range_local = (
        _vec3_to_tuple(slot.center - up * half_range),
        _vec3_to_tuple(slot.center + up * half_range),
    )
    range_world = tuple(_transform_point_tuple(parent_world, point) for point in range_local)

    records: list[GuideDrawRecord] = [
        GuideDrawRecord(
            entity=entity,
            xform_node_id=xform_node_id,
            component=component,
            guide=TriangleGuide(
                name=f"{prefix}/surface",
                points=box_local,
                triangles=_SLOT_BOX_TRIANGLES,
                color=(0.65, 0.65, 0.65),
                opacity=0.18,
            ),
            world_points=box_world,
            selected=active,
            color_override=(0.9, 0.65, 0.2) if active else (0.65, 0.65, 0.65),
            opacity=0.30 if active else 0.18,
        ),
        GuideDrawRecord(
            entity=entity,
            xform_node_id=xform_node_id,
            component=component,
            guide=PolyLineGuide(
                name=f"{prefix}/outline",
                points=box_local,
                edges=_SLOT_BOX_EDGES,
            ),
            world_points=box_world,
            selected=active,
            color_override=None,
            opacity=1.0,
        ),
        GuideDrawRecord(
            entity=entity,
            xform_node_id=xform_node_id,
            component=component,
            guide=PolyLineGuide(
                name=f"{prefix}/forward",
                points=forward_local,
                edges=_SLOT_FORWARD_EDGES,
            ),
            world_points=forward_world,
            selected=active,
            color_override=(0.2, 0.5, 1.0),
            opacity=1.0,
        ),
        GuideDrawRecord(
            entity=entity,
            xform_node_id=xform_node_id,
            component=component,
            guide=PolyLineGuide(
                name=f"{prefix}/range",
                points=range_local,
                edges=_SLOT_RANGE_EDGES,
            ),
            world_points=range_world,
            selected=active,
            color_override=(0.2, 0.9, 0.35),
            opacity=1.0,
        ),
    ]
    if slot.slot_input_angle != 0.0:
        records.extend(
            _build_slot_angle_guides(
                entity=entity,
                xform_node_id=xform_node_id,
                component=component,
                parent_world=parent_world,
                prefix=prefix,
                slot=slot,
                active=active,
            ),
        )
    return records


def _mat44_flat_tuple(
    xform: ek.mat44,
) -> tuple[float, ...]:
    rows = xform.to_list()
    return tuple(float(value) for row in rows for value in row)


def _parse_gripper_slot_guide_name(
    guide_name: str,
) -> tuple[int, int]:
    parts = guide_name.split("/")
    if len(parts) != 4:
        raise RuntimeError(f"invalid gripper slot guide name: {guide_name!r}")
    kind, revision_text, index_text, part = parts
    if kind != "gripper_slots" or part not in _VALID_SLOT_GUIDE_PARTS:
        raise RuntimeError(f"invalid gripper slot guide name: {guide_name!r}")
    try:
        revision = int(revision_text)
        index = int(index_text)
    except ValueError as exc:
        raise RuntimeError(f"invalid gripper slot guide name: {guide_name!r}") from exc
    return revision, index


class GripperSlotGizmoTarget:
    """ComponentGizmoTarget implementation for editing one GripperSlot via local RT Gizmo."""

    def __init__(
        self,
        component: GripperSlotComponent,
        slot_index: int,
    ) -> None:
        """Bind a local RT Gizmo target to one slot index on component."""
        if not isinstance(component, GripperSlotComponent):
            raise TypeError("component must be a GripperSlotComponent")
        if isinstance(slot_index, bool) or not isinstance(slot_index, int):
            raise TypeError("slot_index must be an integer")
        if not 0 <= slot_index < len(component):
            raise IndexError(f"slot_index out of range: {slot_index}")
        self._component = component
        self._slot_index = slot_index
        self._revision = component.revision
        self._slot_count = len(component)
        self._drag_parent: tuple[float, ...] | None = None
        self._drag_revision: int | None = None

    @property
    def component(self) -> GripperSlotComponent:
        """Return the owning GripperSlotComponent."""
        return self._component

    @property
    def slot_index(self) -> int:
        """Return the zero-based slot index edited by this target."""
        return self._slot_index

    @property
    def highlight_token(self) -> int:
        """Return the slot index token passed to build_guides()."""
        return self._slot_index

    @property
    def gizmo_mode(self) -> GizmoMode:
        """Return the RT Gizmo mode supporting translation and rotation."""
        return "rt"

    @property
    def gizmo_space(self) -> GizmoSpace:
        """Return the local Gizmo axis space."""
        return "local"

    @property
    def gizmo_size_world(self) -> float | None:
        """Return the world-space Gizmo radius in meters."""
        return 0.05

    def sync(
        self,
        scene: Scene | None,
        selection: PrimSelection | None,
        *,
        dragging: bool,
    ) -> bool:
        """Validate attachment, selection, slot count, and drag snapshots; refresh revision when live."""
        comp = self._component
        live = (
            comp.scene is scene
            and comp.entity is not None
            and len(comp) == self._slot_count
            and 0 <= self._slot_index < len(comp)
            and selection is not None
            and selection.entity is comp.entity
            and selection.xform_node_id == comp.xform_node_id
        )
        if not live:
            return False
        if dragging:
            parent_tuple = _mat44_flat_tuple(comp.resolve_world_xform())
            parent_drifted = self._drag_parent is not None and parent_tuple != self._drag_parent
            revision_drifted = (
                self._drag_revision is not None and comp.revision != self._drag_revision
            )
            if parent_drifted or revision_drifted:
                return False
        self._revision = comp.revision
        return True

    def gizmo_world_xform(self) -> ek.mat44:
        """Return the current world-space rigid matrix of the selected slot."""
        return self._component.eval_slot_world_xform(self._slot_index)

    def begin_drag(self) -> None:
        """Validate slot freshness and capture parent and revision snapshots for a drag."""
        comp = self._component
        if not comp.attached or self._revision != comp.revision or len(comp) != self._slot_count:
            raise RuntimeError("gripper slot selection is stale")
        comp.eval_slot_world_xform(self._slot_index)
        self._drag_parent = _mat44_flat_tuple(comp.resolve_world_xform())
        self._drag_revision = self._revision

    def apply_drag(
        self,
        world_xform: ek.mat44,
        *,
        operation: Literal["translate", "rotate"],
    ) -> bool:
        """Validate drag invariants and write the updated slot back to the component."""
        comp = self._component
        if not comp.attached or comp.entity is None:
            raise RuntimeError("gripper slot component is no longer attached")
        parent_tuple = _mat44_flat_tuple(comp.resolve_world_xform())
        parent_drifted = self._drag_parent is not None and parent_tuple != self._drag_parent
        revision_drifted = (
            self._revision != comp.revision
            or (self._drag_revision is not None and self._revision != self._drag_revision)
        )
        if parent_drifted or revision_drifted:
            raise RuntimeError("gripper slot drag reference changed")
        changed = apply_gripper_slot_gizmo_world_xform(
            comp,
            self._slot_index,
            world_xform,
            operation=operation,
            expected_revision=self._revision,
        )
        self._revision = comp.revision
        self._slot_count = len(comp)
        if self._drag_revision is not None:
            self._drag_revision = comp.revision
        return changed

    def end_drag(self) -> None:
        """Clear drag snapshots after a Gizmo drag finishes or is cancelled."""
        self._drag_parent = None
        self._drag_revision = None


class GripperSlotEditorAdapter:
    """Editor adapter binding GripperSlotComponent to ParameterPanel and 3D Visual Guides."""

    component_type = GripperSlotComponent
    display_name = "GripperSlot"

    def add_reason(
        self,
        scene: Scene,
        entity: Entity | None,
        xform_node_id: int | None,
    ) -> str | None:
        """Validate that the target mount node has a right-handed rigid world transform."""
        del scene
        if entity is None:
            return "GripperSlot requires an Entity or XformNode"
        try:
            world = entity.get_world_xform(xform_node_id=xform_node_id)
            require_rigid_world_xform(world, label="gripper slot parent")
        except (TypeError, ValueError) as exc:
            return str(exc)
        return None

    def create_component(
        self,
        scene: Scene,
        entity: Entity | None,
        xform_node_id: int | None,
    ) -> GripperSlotComponent:
        """Create an empty GripperSlotComponent ready to attach to the selected node."""
        del scene, entity, xform_node_id
        return GripperSlotComponent()

    def create_session(
        self,
        component: Component,
        *,
        group_name: str,
        on_remove: Callable[[], None],
    ) -> ComponentGroupSession:
        """Build the Slots list ParameterGroup and Remove Component action for component."""
        if not isinstance(component, GripperSlotComponent):
            raise TypeError("GripperSlotEditorAdapter requires a GripperSlotComponent")
        if not callable(on_remove):
            raise TypeError("on_remove must be callable")

        proxy = _GripperSlotSchemaProxy(component)
        binding = ParameterSchemaBinding(proxy)
        raw_group = binding.build(name=group_name, label=self.display_name)
        group = replace(raw_group, actions=(("Remove Component", on_remove),))

        def commit(parameter: Parameter, value: object) -> None:
            binding.commit(parameter, value)

        return ComponentGroupSession(
            component=component,
            group=group,
            commit=commit,
            sync=binding.sync,
            close=binding.close,
        )

    def build_guides(
        self,
        component: Component,
        *,
        active_token: object = None,
    ) -> tuple[GuideDrawRecord, ...]:
        """Build world-space Visual Guide records for every slot in component."""
        if not isinstance(component, GripperSlotComponent):
            raise TypeError("GripperSlotEditorAdapter requires a GripperSlotComponent")
        if not component.attached or component.entity is None:
            raise RuntimeError("GripperSlotComponent must be attached to an Entity")
        if not component.slots:
            return ()

        selected_slot_index = (
            active_token
            if isinstance(active_token, int) and not isinstance(active_token, bool)
            else None
        )
        parent_world = require_rigid_world_xform(
            component.resolve_world_xform(),
            label="gripper slot parent",
        )
        records: list[GuideDrawRecord] = []
        for slot_index, slot in enumerate(component.slots):
            active = selected_slot_index is not None and selected_slot_index == slot_index
            records.extend(
                _build_single_slot_guides(
                    entity=component.entity,
                    xform_node_id=component.xform_node_id,
                    component=component,
                    parent_world=parent_world,
                    slot_index=slot_index,
                    slot=slot,
                    active=active,
                ),
            )
        return tuple(records)

    def create_gizmo_target(
        self,
        pick: GuidePickResult,
    ) -> GripperSlotGizmoTarget:
        """Resolve a picked GripperSlot Guide into a local RT Gizmo target."""
        if not isinstance(pick, GuidePickResult):
            raise TypeError("pick must be a GuidePickResult")
        if not isinstance(pick.component, GripperSlotComponent):
            raise TypeError("GripperSlotEditorAdapter requires a GripperSlotComponent pick")
        comp = pick.component
        revision, slot_index = _parse_gripper_slot_guide_name(pick.guide_name)
        if revision != comp.revision or not 0 <= slot_index < len(comp):
            raise RuntimeError("gripper slot guide pick is stale")
        return GripperSlotGizmoTarget(comp, slot_index)


register_component_editor_adapter(GripperSlotEditorAdapter())


def _register_builtin_adapters() -> None:
    from .camera_sensor_adapter import CameraSensorEditorAdapter

    register_component_editor_adapter(CameraSensorEditorAdapter())


_register_builtin_adapters()


__all__ = [
    "ComponentEditorAdapter",
    "ComponentGizmoTarget",
    "ComponentGroupSession",
    "GripperSlotEditorAdapter",
    "GripperSlotGizmoTarget",
    "apply_gripper_slot_gizmo_world_xform",
    "build_fallback_component_session",
    "component_display_name",
    "get_component_editor_adapter",
    "list_component_editor_adapters",
    "register_component_editor_adapter",
    "require_rigid_world_xform",
]
