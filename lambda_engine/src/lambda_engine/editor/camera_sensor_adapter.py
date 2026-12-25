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

"""Editor adapter, Visual Guide builder, and RT Gizmo target for CameraSensorComponent."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import ektro as ek
from lambdasim.components import CameraSensorComponent, Component
from lambdasim.entities.base import Entity
from lambdasim.scene.scene import Scene

from ..ui.parameter import (
    BoolParameter,
    EnumOption,
    EnumParameter,
    Float3Parameter,
    FloatParameter,
    IntParameter,
    Parameter,
    StringParameter,
)
from ..ui.parameter_editor import (
    BoolEditor,
    EnumEditor,
    Float3Editor,
    FloatEditor,
    IntEditor,
    ParameterEditor,
    StringEditor,
)
from ..ui.parameter_panel import ParameterGroup
from ..ui.viewport_renderer import GizmoMode, GizmoSpace
from .component_adapter import (
    ComponentGroupSession,
    _euler_from_rotation_mat44,
    _mat44_flat_tuple,
    _transform_point_tuple,
    require_rigid_world_xform,
)
from .guide import GuideDrawRecord, GuidePickResult, PolyLineGuide, Vec3Tuple
from .outliner import PrimSelection

_FRUSTUM_DEPTH = 0.20
_MIN_HALF_EXTENT = 0.04
_MAX_HALF_HEIGHT = 0.35
_MAX_HALF_WIDTH = 0.45
_DEFAULT_GUIDE_COLOR: Vec3Tuple = (0.62, 0.78, 0.96)
_FRUSTUM_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 1),
    (4, 5),
    (3, 5),
)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _vec3_tuple(vec: ek.vec3) -> tuple[float, float, float]:
    return (float(vec[0]), float(vec[1]), float(vec[2]))


def _parse_camera_sensor_guide_name(guide_name: str) -> int:
    parts = guide_name.split("/")
    if len(parts) != 3 or parts[0] != "camera_sensor" or parts[2] != "frustum":
        raise RuntimeError(f"invalid camera sensor guide name: {guide_name!r}")
    try:
        return int(parts[1])
    except ValueError as exc:
        raise RuntimeError(f"invalid camera sensor guide name: {guide_name!r}") from exc


def _build_frustum_local_points(component: CameraSensorComponent) -> tuple[Vec3Tuple, ...]:
    half_rad = ek.math.radians(component.fov_y) * 0.5
    raw_half_h = _FRUSTUM_DEPTH * float(ek.math.tan(half_rad))
    half_h = _clamp(raw_half_h, _MIN_HALF_EXTENT, _MAX_HALF_HEIGHT)
    aspect = float(component.width) / float(component.height)
    half_w = _clamp(half_h * aspect, _MIN_HALF_EXTENT, _MAX_HALF_WIDTH)
    z = -_FRUSTUM_DEPTH
    up_tip_y = half_h * 1.35
    return (
        (0.0, 0.0, 0.0),
        (-half_w, -half_h, z),
        (half_w, -half_h, z),
        (half_w, half_h, z),
        (-half_w, half_h, z),
        (0.0, up_tip_y, z),
    )


class CameraSensorGizmoTarget:
    """ComponentGizmoTarget binding a local RT Gizmo to a CameraSensorComponent mount pose."""

    def __init__(self, component: CameraSensorComponent) -> None:
        if not isinstance(component, CameraSensorComponent):
            raise TypeError("component must be a CameraSensorComponent")
        self._component = component
        self._revision = component.revision
        self._drag_parent: tuple[float, ...] | None = None
        self._drag_revision: int | None = None

    @property
    def component(self) -> CameraSensorComponent:
        """Return the owning CameraSensorComponent."""
        return self._component

    @property
    def highlight_token(self) -> str:
        """Return the frustum highlight token passed to build_guides()."""
        return "frustum"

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
        return 0.12

    def sync(
        self,
        scene: Scene | None,
        selection: PrimSelection | None,
        *,
        dragging: bool,
    ) -> bool:
        """Validate attachment, selection, enabled state, and drag snapshots."""
        comp = self._component
        live = (
            comp.scene is scene
            and comp.enabled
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
        """Return the sensor's current world-space rigid transform."""
        return require_rigid_world_xform(
            self._component.resolve_sensor_world_xform(),
            label="camera sensor gizmo",
        )

    def begin_drag(self) -> None:
        """Validate freshness and capture parent and revision snapshots for a drag."""
        comp = self._component
        if not comp.attached or not comp.enabled or self._revision != comp.revision:
            raise RuntimeError("camera sensor selection is stale")
        self.gizmo_world_xform()
        self._drag_parent = _mat44_flat_tuple(comp.resolve_world_xform())
        self._drag_revision = self._revision

    def apply_drag(
        self,
        world_xform: ek.mat44,
        *,
        operation: Literal["translate", "rotate"],
    ) -> bool:
        """Apply a local RT Gizmo world transform to local_position or local_rotation."""
        comp = self._component
        if not comp.attached or not comp.enabled:
            raise RuntimeError("camera sensor component is no longer active")
        parent_mat = comp.resolve_world_xform()
        parent_tuple = _mat44_flat_tuple(parent_mat)
        parent_drifted = self._drag_parent is not None and parent_tuple != self._drag_parent
        revision_drifted = (
            self._revision != comp.revision
            or (self._drag_revision is not None and self._revision != self._drag_revision)
        )
        if parent_drifted or revision_drifted:
            raise RuntimeError("camera sensor drag reference changed")
        if operation not in ("translate", "rotate"):
            raise ValueError(f"unsupported camera sensor gizmo operation: {operation!r}")

        rigid_world = require_rigid_world_xform(world_xform, label="camera sensor gizmo")
        rigid_parent = require_rigid_world_xform(parent_mat, label="camera sensor parent")
        local = require_rigid_world_xform(
            ek.math.inverse(rigid_parent) @ rigid_world,
            label="camera sensor local",
        )
        before_rev = comp.revision
        if operation == "translate":
            comp.set_local_position(
                ek.vec3(float(local[0, 3]), float(local[1, 3]), float(local[2, 3])),
            )
        else:
            comp.set_local_rotation(_euler_from_rotation_mat44(local))
        self._revision = comp.revision
        if self._drag_revision is not None:
            self._drag_revision = comp.revision
        return comp.revision != before_rev

    def end_drag(self) -> None:
        """Clear drag snapshots after a Gizmo drag ends or is cancelled."""
        self._drag_parent = None
        self._drag_revision = None


class CameraSensorEditorAdapter:
    """Editor adapter binding CameraSensorComponent to ParameterPanel, Guides, and RT Gizmo."""

    component_type = CameraSensorComponent
    display_name = "CameraSensor"
    always_show_guides = True

    def add_reason(
        self,
        scene: Scene,
        entity: Entity | None,
        xform_node_id: int | None,
    ) -> str | None:
        del scene, entity, xform_node_id
        return None

    def create_component(
        self,
        scene: Scene,
        entity: Entity | None,
        xform_node_id: int | None,
    ) -> CameraSensorComponent:
        del scene, entity, xform_node_id
        return CameraSensorComponent()

    def create_session(
        self,
        component: Component,
        *,
        group_name: str,
        on_remove: Callable[[], None],
    ) -> ComponentGroupSession:
        """Build ParameterPanel editors for all CameraSensorComponent fields."""
        if not isinstance(component, CameraSensorComponent):
            raise TypeError("CameraSensorEditorAdapter requires a CameraSensorComponent")
        mode_state = ["fov"]

        name_editor = StringEditor(
            StringParameter(name=f"{group_name}.name", label="Name", value=component.name),
        )
        enabled_editor = BoolEditor(
            BoolParameter(name=f"{group_name}.enabled", label="Enabled", value=component.enabled),
        )
        rate_editor = FloatEditor(
            FloatParameter(
                name=f"{group_name}.update_rate_hz",
                label="Update Rate (Hz)",
                value=component.update_rate_hz,
                minimum=0.0,
            ),
        )
        pos_editor = Float3Editor(
            Float3Parameter(
                name=f"{group_name}.local_position",
                label="Local Position",
                value=_vec3_tuple(component.local_position),
            ),
        )
        rot_editor = Float3Editor(
            Float3Parameter(
                name=f"{group_name}.local_rotation",
                label="Local Rotation",
                value=_vec3_tuple(component.local_rotation),
            ),
        )
        mode_editor = EnumEditor(
            EnumParameter(
                name=f"{group_name}.adjustment_mode",
                label="Adjustment Mode",
                value=mode_state[0],
                options=(
                    EnumOption("fov", "FOV"),
                    EnumOption("focal_length", "Focal Length"),
                ),
            ),
        )
        fov_editor = FloatEditor(
            FloatParameter(
                name=f"{group_name}.fov_y",
                label="FOV",
                value=component.fov_y,
                editable=True,
            ),
        )
        focal_editor = FloatEditor(
            FloatParameter(
                name=f"{group_name}.focal_length",
                label="Focal Length",
                value=component.focal_length_mm(),
                editable=False,
            ),
        )
        near_editor = FloatEditor(
            FloatParameter(name=f"{group_name}.near", label="Near", value=component.near),
        )
        far_editor = FloatEditor(
            FloatParameter(name=f"{group_name}.far", label="Far", value=component.far),
        )
        width_editor = IntEditor(
            IntParameter(
                name=f"{group_name}.width",
                label="Width",
                value=component.width,
                minimum=1,
            ),
        )
        height_editor = IntEditor(
            IntParameter(
                name=f"{group_name}.height",
                label="Height",
                value=component.height,
                minimum=1,
            ),
        )
        rgb_editor = BoolEditor(
            BoolParameter(name=f"{group_name}.enable_rgb", label="RGB", value=component.enable_rgb),
        )
        depth_editor = BoolEditor(
            BoolParameter(
                name=f"{group_name}.enable_depth",
                label="Depth",
                value=component.enable_depth,
            ),
        )
        seg_editor = BoolEditor(
            BoolParameter(
                name=f"{group_name}.enable_segmentation",
                label="Segmentation",
                value=component.enable_segmentation,
            ),
        )

        editors: tuple[ParameterEditor, ...] = (
            name_editor,
            enabled_editor,
            rate_editor,
            pos_editor,
            rot_editor,
            mode_editor,
            fov_editor,
            focal_editor,
            near_editor,
            far_editor,
            width_editor,
            height_editor,
            rgb_editor,
            depth_editor,
            seg_editor,
        )

        def sync() -> None:
            name_editor.set_value(component.name, notify=False)
            enabled_editor.set_value(component.enabled, notify=False)
            rate_editor.set_value(component.update_rate_hz, notify=False)
            pos_editor.set_value(_vec3_tuple(component.local_position), notify=False)
            rot_editor.set_value(_vec3_tuple(component.local_rotation), notify=False)
            mode_editor.set_value(mode_state[0], notify=False)
            fov_editor.set_editable(mode_state[0] == "fov")
            focal_editor.set_editable(mode_state[0] == "focal_length")
            fov_editor.set_value(component.fov_y, notify=False)
            focal_editor.set_value(component.focal_length_mm(), notify=False)
            near_editor.set_value(component.near, notify=False)
            far_editor.set_value(component.far, notify=False)
            width_editor.set_value(component.width, notify=False)
            height_editor.set_value(component.height, notify=False)
            rgb_editor.set_value(component.enable_rgb, notify=False)
            depth_editor.set_value(component.enable_depth, notify=False)
            seg_editor.set_value(component.enable_segmentation, notify=False)

        def commit(parameter: Parameter, value: object) -> None:
            suffix = parameter.name[len(group_name) + 1 :]
            normalized = parameter._normalize_value(value)
            if suffix == "adjustment_mode":
                mode_state[0] = str(normalized)
                sync()
                return
            if suffix == "fov_y":
                if mode_state[0] != "fov":
                    raise PermissionError("FOV is read-only in Focal Length adjustment mode")
                component.set_fov_y(float(normalized))  # type: ignore[arg-type]
                sync()
                return
            if suffix == "focal_length":
                if mode_state[0] != "focal_length":
                    raise PermissionError("Focal Length is read-only in FOV adjustment mode")
                component.set_focal_length_mm(float(normalized))  # type: ignore[arg-type]
                sync()
                return
            _apply_camera_field_commit(component, suffix, normalized)
            sync()

        group = ParameterGroup(
            name=group_name,
            label=self.display_name,
            editors=editors,
            actions=(("Remove Component", on_remove),),
        )
        return ComponentGroupSession(
            component=component,
            group=group,
            commit=commit,
            sync=sync,
            close=lambda: None,
        )

    def build_guides(
        self,
        component: Component,
        *,
        active_token: object = None,
    ) -> tuple[GuideDrawRecord, ...]:
        """Build a world-space frustum wireframe Guide for an enabled CameraSensorComponent."""
        if not isinstance(component, CameraSensorComponent):
            raise TypeError("CameraSensorEditorAdapter requires a CameraSensorComponent")
        if not component.attached:
            raise RuntimeError("CameraSensorComponent must be attached to a Scene")
        if not component.enabled:
            return ()

        world = component.resolve_sensor_world_xform()
        local_points = _build_frustum_local_points(component)
        world_points = tuple(_transform_point_tuple(world, point) for point in local_points)
        selected = active_token == "frustum"
        return (
            GuideDrawRecord(
                entity=component.entity,
                xform_node_id=component.xform_node_id,
                component=component,
                guide=PolyLineGuide(
                    name=f"camera_sensor/{component.revision}/frustum",
                    points=local_points,
                    edges=_FRUSTUM_EDGES,
                ),
                world_points=world_points,
                selected=selected,
                color_override=None if selected else _DEFAULT_GUIDE_COLOR,
                opacity=1.0,
            ),
        )

    def create_gizmo_target(
        self,
        pick: GuidePickResult,
    ) -> CameraSensorGizmoTarget:
        """Resolve a picked camera frustum Guide into a local RT Gizmo target."""
        if not isinstance(pick, GuidePickResult):
            raise TypeError("pick must be a GuidePickResult")
        if not isinstance(pick.component, CameraSensorComponent):
            raise TypeError("CameraSensorEditorAdapter requires a CameraSensorComponent pick")
        comp = pick.component
        revision = _parse_camera_sensor_guide_name(pick.guide_name)
        if revision != comp.revision or not comp.enabled:
            raise RuntimeError("camera sensor guide pick is stale")
        return CameraSensorGizmoTarget(comp)


def _apply_camera_field_commit(
    component: CameraSensorComponent,
    suffix: str,
    normalized: object,
) -> None:
    setters: dict[str, Callable[[object], None]] = {
        "name": lambda val: component.set_name(str(val)),
        "enabled": lambda val: component.set_enabled(bool(val)),
        "update_rate_hz": lambda val: component.set_update_rate_hz(float(val)),  # type: ignore[arg-type]
        "local_position": lambda val: component.set_local_position(val),  # type: ignore[arg-type]
        "local_rotation": lambda val: component.set_local_rotation(val),  # type: ignore[arg-type]
        "near": lambda val: component.set_near(float(val)),  # type: ignore[arg-type]
        "far": lambda val: component.set_far(float(val)),  # type: ignore[arg-type]
        "width": lambda val: component.set_width(int(val)),  # type: ignore[arg-type]
        "height": lambda val: component.set_height(int(val)),  # type: ignore[arg-type]
        "enable_rgb": lambda val: component.set_enable_rgb(bool(val)),
        "enable_depth": lambda val: component.set_enable_depth(bool(val)),
        "enable_segmentation": lambda val: component.set_enable_segmentation(bool(val)),
    }
    setter = setters.get(suffix)
    if setter is None:
        raise KeyError(f"unsupported camera sensor parameter: {suffix!r}")
    setter(normalized)


__all__ = [
    "CameraSensorEditorAdapter",
    "CameraSensorGizmoTarget",
]
