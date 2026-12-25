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

"""LambdaEngine Gizmo 的 Qt 无关对象模型。"""

from __future__ import annotations

import math
from collections.abc import Callable

from .viewport_renderer import (
    GizmoHandle,
    GizmoMode,
    GizmoSpace,
    Mat44Tuple,
    ViewportGizmoRecord,
    gizmo_handles_for_mode,
    _validate_gizmo_world_xform,
)


class Gizmo:
    """保存一个 generic Gizmo 的 UI 状态和显式变换回调。"""

    def __init__(
        self,
        name: str,
        *,
        world_xform: Mat44Tuple,
        mode: GizmoMode = "rt",
        space: GizmoSpace = "world",
        size_pixels: float = 96.0,
        visible: bool = True,
        on_change: Callable[[Mat44Tuple], None] | None = None,
        size_world: float | None = None,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Gizmo.name 不能为空")
        if mode not in {"translate", "rotate", "rt"}:
            raise ValueError(f"不支持的 Gizmo 模式: {mode!r}")
        if space not in {"world", "local"}:
            raise ValueError(f"不支持的 Gizmo 空间: {space!r}")
        if not isinstance(visible, bool):
            raise TypeError("Gizmo.visible 必须是 bool")
        if on_change is not None and not callable(on_change):
            raise TypeError("Gizmo.on_change 必须是可调用对象或 None")

        self._name = name
        self._world_xform = _validate_gizmo_world_xform(
            world_xform,
            "Gizmo.world_xform",
        )
        self._mode = mode
        self._space = space
        self._size_pixels = self._validate_size_pixels(size_pixels)
        self._size_world = None if size_world is None else self._validate_size_pixels(size_world)
        self._visible = visible
        self._hovered_handle: GizmoHandle | None = None
        self._active_handle: GizmoHandle | None = None
        self._dragging = False
        self._on_change = on_change
        self._valid = True

    @property
    def name(self) -> str:
        """返回 Gizmo 的稳定名称。"""

        self._require_valid()
        return self._name

    @property
    def world_xform(self) -> Mat44Tuple:
        """返回当前 world transform 快照。"""

        self._require_valid()
        return self._world_xform

    @property
    def mode(self) -> GizmoMode:
        """返回当前 Gizmo 模式。"""

        self._require_valid()
        return self._mode

    @property
    def space(self) -> GizmoSpace:
        """返回当前坐标空间。"""

        self._require_valid()
        return self._space

    @property
    def size_pixels(self) -> float:
        """返回 Gizmo 的屏幕空间名义外半径。"""

        self._require_valid()
        return self._size_pixels

    @property
    def size_world(self) -> float | None:
        self._require_valid()
        return self._size_world

    def set_size_world(
        self,
        size_world: float | None,
    ) -> None:
        self._require_valid()
        if self._dragging:
            raise RuntimeError("cannot change Gizmo size during a drag")
        self._size_world = None if size_world is None else self._validate_size_pixels(size_world)

    @property
    def visible(self) -> bool:
        """返回 Gizmo 是否可见。"""

        self._require_valid()
        return self._visible

    @property
    def hovered_handle(self) -> GizmoHandle | None:
        """返回当前悬停操作柄。"""

        self._require_valid()
        return self._hovered_handle

    @property
    def active_handle(self) -> GizmoHandle | None:
        """返回当前拖拽操作柄。"""

        self._require_valid()
        return self._active_handle

    @property
    def dragging(self) -> bool:
        """返回 Gizmo 是否处于拖拽状态。"""

        self._require_valid()
        return self._dragging

    def set_world_xform(self, world_xform: Mat44Tuple) -> None:
        """更新 UI 变换，但不调用 on_change。"""

        self._require_valid()
        self._world_xform = _validate_gizmo_world_xform(
            world_xform,
            "Gizmo.world_xform",
        )

    def set_mode(self, mode: GizmoMode) -> None:
        """更新 mode，并清理该 mode 中不可见的操作柄。"""

        self._require_valid()
        if mode not in {"translate", "rotate", "rt"}:
            raise ValueError(f"不支持的 Gizmo 模式: {mode!r}")
        if self._dragging:
            raise RuntimeError("拖拽期间不能切换 Gizmo 模式")
        self._mode = mode
        handles = gizmo_handles_for_mode(mode)
        if self._hovered_handle not in handles:
            self._hovered_handle = None
        self._active_handle = None

    def set_space(self, space: GizmoSpace) -> None:
        """切换 world/local 坐标空间，但不修改 world transform。"""

        self._require_valid()
        if self._dragging:
            raise RuntimeError("拖拽期间不能切换 Gizmo 坐标空间")
        if space not in {"world", "local"}:
            raise ValueError(f"不支持的 Gizmo 空间: {space!r}")
        self._space = space

    def set_size_pixels(self, size_pixels: float) -> None:
        """设置为有限正数的屏幕空间名义外半径。"""

        self._require_valid()
        if self._dragging:
            raise RuntimeError("cannot change Gizmo size during a drag")
        self._size_pixels = self._validate_size_pixels(size_pixels)

    def set_visible(self, visible: bool) -> None:
        """修改可见性，但不修改变换。"""

        self._require_valid()
        if not isinstance(visible, bool):
            raise TypeError("Gizmo.visible 必须是 bool")
        self._visible = visible

    def set_hovered_handle(self, handle: GizmoHandle | None) -> None:
        """更新悬停状态。"""

        self._require_valid()
        self._validate_handle(handle)
        self._hovered_handle = handle

    def begin_drag(self, handle: GizmoHandle) -> None:
        """原子地设置 active_handle，并将 dragging 设置为 True。"""

        self._require_valid()
        if self._dragging:
            raise RuntimeError("Gizmo 已经处于拖拽状态")
        self._validate_handle(handle)
        self._active_handle = handle
        self._dragging = True

    def end_drag(self) -> None:
        """原子地清除 active_handle，并将 dragging 设置为 False。"""

        self._require_valid()
        self._active_handle = None
        self._dragging = False

    def clear_interaction_state(self) -> None:
        """将 hovered_handle 和 active_handle 设置为 None，并将 dragging 设置为 False。"""

        self._require_valid()
        self._hovered_handle = None
        self._active_handle = None
        self._dragging = False

    def set_on_change(
        self,
        callback: Callable[[Mat44Tuple], None] | None,
    ) -> None:
        """替换显式的变换修改回调。"""

        self._require_valid()
        if callback is not None and not callable(callback):
            raise TypeError("Gizmo.on_change 必须是可调用对象或 None")
        self._on_change = callback

    def notify_change(self) -> None:
        """如果已配置回调，则使用当前 world_xform 调用一次 on_change。"""

        self._require_valid()
        if self._on_change is not None:
            self._on_change(self._world_xform)

    def to_render_record(self) -> ViewportGizmoRecord:
        """构造不可变的渲染器记录。"""

        self._require_valid()
        return ViewportGizmoRecord(
            name=self._name,
            world_xform=self._world_xform,
            mode=self._mode,
            space=self._space,
            size_pixels=self._size_pixels,
            size_world=self._size_world,
            visible=self._visible,
            hovered_handle=self._hovered_handle,
            active_handle=self._active_handle,
            dragging=self._dragging,
        )

    def _invalidate(self) -> None:
        """使 Gizmo 失效，供 SceneViewport 生命周期管理使用。"""

        if not self._valid:
            return
        self._valid = False
        self._on_change = None
        self._hovered_handle = None
        self._active_handle = None
        self._dragging = False

    def _validate_handle(self, handle: GizmoHandle | None) -> None:
        if handle is None:
            return
        if handle not in gizmo_handles_for_mode(self._mode):
            raise ValueError(
                f"操作柄 {handle!r} 不属于当前 Gizmo 模式 {self._mode!r}",
            )

    @staticmethod
    def _validate_size_pixels(size_pixels: float) -> float:
        if isinstance(size_pixels, bool):
            raise TypeError("Gizmo.size_pixels 必须是有限正数")
        try:
            result = float(size_pixels)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError("Gizmo.size_pixels 必须是有限正数") from exc
        if not math.isfinite(result) or result <= 0.0:
            raise ValueError("Gizmo.size_pixels 必须是有限正数")
        return result

    def _require_valid(self) -> None:
        if not self._valid:
            raise RuntimeError("Gizmo 已失效")
