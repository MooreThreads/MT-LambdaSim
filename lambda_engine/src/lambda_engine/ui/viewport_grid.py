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

"""Camera-clipped ground lines and integer sprites in one sparse draw."""

from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QImage, QMatrix4x4, QOpenGLContext, QPainter, QVector2D, QVector3D, QVector4D
from PySide6.QtOpenGL import QOpenGLTexture, QOpenGLVertexArrayObject

from .ogl_shader_library import OpenGLShaderLibrary
from .viewport_renderer import ViewportCamera


def _plane_bounds(
    position: tuple[float, float, float],
    rays: tuple[tuple[float, float, float], ...],
    near: float,
    far: float,
) -> tuple[float, float, float, float] | None:
    """Intersect the twelve frustum edges with Z=0; no target or moving window."""
    if far <= near:
        return None
    corners = [tuple(position[k] + depth * ray[k] for k in range(3))
               for depth in (near, far) for ray in rays]
    points = []
    for first, second in ((0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6),
                          (5, 7), (6, 7), (0, 4), (1, 5), (2, 6), (3, 7)):
        a, b = corners[first], corners[second]
        if a[2] == b[2]:
            if a[2] == 0:
                points.extend((a[:2], b[:2]))
            continue
        t = -a[2] / (b[2] - a[2])
        if 0 <= t <= 1:
            points.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    if not points:
        return None
    return (min(p[0] for p in points), min(p[1] for p in points),
            max(p[0] for p in points), max(p[1] for p in points))


def _integer_range(
    bounds: tuple[float, float, float, float] | None,
    spacing: float,
    padding: int,
) -> QVector4D:
    if bounds is None:
        return QVector4D()
    first_x, first_y = (math.floor(bounds[k] / spacing) - padding for k in (0, 1))
    last_x, last_y = (math.ceil(bounds[k] / spacing) + padding for k in (2, 3))
    if max(abs(first_x), abs(first_y), abs(last_x), abs(last_y)) >= 2 ** 24:
        raise ValueError("grid indices exceed float32 integer precision")
    return QVector4D(first_x, first_y,
                     max(0, last_x - first_x + 1) if bounds[0] <= bounds[2] else 0,
                     max(0, last_y - first_y + 1) if bounds[1] <= bounds[3] else 0)


def _density_range(
    minimum: float,
    maximum: float,
    origin: float,
    spacing: float,
    determinant: float,
    ray_bound: float,
    normal: tuple[float, float],
    slope: tuple[float, float],
) -> tuple[float, float]:
    """Bound lines whose perpendicular spacing can exceed one logical pixel.

    Coordinates are relative to the camera's ground projection. The necessary
    condition is abs(t) * length(normal + t*slope) < spacing*determinant*ray_bound.
    A reversed interval denotes no ordinary lines; axes are handled separately.
    """
    numerator = spacing * determinant * ray_bound
    length = math.hypot(*slope)
    if length == 0:
        radius = numerator / math.hypot(*normal)
        return max(minimum, origin - radius), min(maximum, origin + radius)
    center = -(normal[0] * slope[0] + normal[1] * slope[1]) / (2 * length * length)
    radius = math.hypot(center, math.sqrt(numerator / length))
    lower, upper = center - radius, center + radius
    perpendicular = abs(normal[0] * slope[1] - normal[1] * slope[0]) / length
    if perpendicular > 0:
        limit = numerator / perpendicular
        lower, upper = max(lower, -limit), min(upper, limit)
    return max(minimum, origin + lower), min(maximum, origin + upper)


class QtViewportGrid:
    """Resources belong to one renderer/context; geometry stays in world coordinates."""

    def __init__(self) -> None:
        self.visible = True
        self.opacity = 0.35
        self._functions = None
        self._programs = ()
        self._uniform_locations = ()
        self._uniform_values = None
        self._buffers = []
        self._arrays = []
        self._texture = None
        self._layout_key = None
        self._has_plane = False
        self._line_ranges = (QVector4D(), QVector4D())
        self._label_ranges = (QVector4D(), QVector4D())
        self._levels = QVector4D()
        self._extra_axes = (0, 0)
        self._fade_range = QVector2D()
        self._counts = (0, 0, 0, 0)
        self._vertex_count = 0
        self._mvp = QMatrix4x4()
        self._bounds = QVector4D()
        self._surface = QVector4D()

    def initialize(self, shader_library: OpenGLShaderLibrary) -> None:
        if self._functions is not None:
            return
        context = QOpenGLContext.currentContext()
        if context is None:
            raise RuntimeError("grid initialization requires its current OpenGL context")
        self._functions = context.extraFunctions()
        root = Path(__file__).resolve().parent.parent / "engine_asset/ogl/shader"
        shader_library.register_program(
            "viewport_grid", vertex_shader=root / "viewport_grid.vert.glsl",
            fragment_shader=root / "viewport_grid.frag.glsl", attribute_locations=(),
        )
        program = shader_library.get_program("viewport_grid")
        self._programs = (program,)
        self._uniform_locations = tuple(program.uniformLocation(name) for name in (
            "mvp", "camera_position", "surface", "levels", "bounds",
            "line_range0", "line_range1", "label_range0", "label_range1",
            "counts", "pixel_ratio", "opacity", "extra_axes", "fade_range",
        ))
        vertex_array = QOpenGLVertexArrayObject()
        if not vertex_array.create():
            raise RuntimeError("cannot create reference grid vertex array")
        self._arrays.append(vertex_array)
        image = QImage(1024, 2048, QImage.Format.Format_RGBA8888)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setPen(QColor("white"))
        font = QFont("DejaVu Sans")
        font.setPixelSize(32)
        font.setBold(True)
        painter.setFont(font)
        for tile in range(200):
            value = tile % 100
            label = f"{value:02d}" if tile < 100 else f"-{value}"
            tile_x, tile_y = (tile % 10) * 96, (tile // 10) * 64
            for slot, character in enumerate(label):
                painter.drawText(QRect(tile_x + slot * 32 + 3, tile_y + 2, 26, 44),
                                 Qt.AlignmentFlag.AlignCenter, character)
        painter.end()
        alpha = image.convertToFormat(QImage.Format.Format_Alpha8)
        self._texture = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
        self._texture.setFormat(QOpenGLTexture.TextureFormat.R8_UNorm)
        self._texture.setSize(image.width(), image.height())
        self._texture.setMipLevels(self._texture.maximumMipLevels())
        self._texture.allocateStorage(QOpenGLTexture.PixelFormat.Red, QOpenGLTexture.PixelType.UInt8)
        self._texture.setData(QOpenGLTexture.PixelFormat.Red, QOpenGLTexture.PixelType.UInt8, alpha.constBits())
        self._texture.generateMipMaps()
        self._texture.setMinificationFilter(QOpenGLTexture.Filter.LinearMipMapLinear)
        self._texture.setMagnificationFilter(QOpenGLTexture.Filter.Linear)
        self._texture.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
        program.bind()
        self._functions.glUniform1i(program.uniformLocation("glyph_atlas"), 0)
        program.release()

    def _update_layout(
        self,
        camera: ViewportCamera,
        projection: QMatrix4x4,
        view: QMatrix4x4,
        framebuffer_size: tuple[int, int],
        logical_size: tuple[int, int],
    ) -> bool:
        key = (tuple(projection.data()), tuple(view.data()), camera.position,
               camera.near, camera.far, framebuffer_size, logical_size)
        if key == self._layout_key:
            return self._has_plane
        self._layout_key = key
        self._has_plane = False
        if camera.position[2] == 0:
            return False
        height = abs(camera.position[2])
        fade_start, fade_end = 5. * height, 20. * height
        self._fade_range = QVector2D(1. / (fade_end * fade_end - fade_start * fade_start),
                                    fade_end * fade_end)
        p, v = key[0], key[1]
        rays = tuple(tuple(v[k] * x / p[0] + v[k + 1] * y / p[5] - v[k + 2]
                           for k in (0, 4, 8)) for y in (-1, 1) for x in (-1, 1))
        bounds = _plane_bounds(camera.position, rays, camera.near, min(camera.far, fade_end))
        if bounds is None:
            return False
        radius = math.sqrt(fade_end * fade_end - height * height)
        bounds = (max(bounds[0], camera.position[0] - radius), max(bounds[1], camera.position[1] - radius),
                  min(bounds[2], camera.position[0] + radius), min(bounds[3], camera.position[1] + radius))
        if bounds[0] > bounds[2] or bounds[1] > bounds[3]:
            return False
        self._mvp = projection * view
        self._bounds = QVector4D(*bounds)
        pixel_scale = logical_size[1] * p[5] / 2.
        depth = camera.position[2] / v[10] if v[10] != 0 else -1.
        if not camera.near <= depth <= camera.far:
            depth = min(-camera.position[2] / ray[2] for ray in rays
                        if ray[2] != 0 and -camera.position[2] / ray[2] > 0)
        u = max(.04, depth * 80. / pixel_scale)
        low = 5. ** math.floor(math.log(u, 5))
        t = max(0., min(1., (math.log(u / low, 5) - .35) / .4))
        blend = t * t * (3 - 2 * t)
        text_low = 5. ** math.floor(math.log(max(1., depth * 160. / pixel_scale), 5))
        self._levels = QVector4D(low, low * 5, 1 - blend, text_low)
        self._surface = QVector4D(*framebuffer_size, pixel_scale, camera.near)

        # Plane homography about the camera's ground projection, in logical pixels.
        # Its line normals are affine in the corresponding world coordinate.
        fx, fy = logical_size[0] * p[0] / 2, pixel_scale
        height = camera.position[2]
        a, b = (fx * v[0], fy * v[1], -v[2]), (fx * v[4], fy * v[5], -v[6])
        ground = (-height * fx * v[8], -height * fy * v[9], height * v[10])
        normal_x = (b[1] * ground[2] - b[2] * ground[1], b[2] * ground[0] - b[0] * ground[2])
        normal_y = (a[1] * ground[2] - a[2] * ground[1], a[2] * ground[0] - a[0] * ground[2])
        slope_x = (b[1] * a[2] - b[2] * a[1], b[2] * a[0] - b[0] * a[2])
        slope_y = (-slope_x[0], -slope_x[1])
        determinant = abs(height * fx * fy)
        # Include the physical half-line-width outside the viewport boundary.
        rx, ry = (1 + 1.4 / framebuffer_size[0]) / p[0], (1 + 1.4 / framebuffer_size[1]) / p[5]
        ray_x = abs(v[2]) + abs(v[0]) * rx + abs(v[1]) * ry
        ray_y = abs(v[6]) + abs(v[4]) * rx + abs(v[5]) * ry

        line_ranges, label_ranges, counts = [], [], []
        for layer in (0, 1):
            spacing = low * (5 ** layer)
            text_spacing = text_low * (5 ** layer)
            x0, x1 = _density_range(bounds[0], bounds[2], camera.position[0], spacing,
                                   determinant, ray_x, normal_x, slope_x)
            y0, y1 = _density_range(bounds[1], bounds[3], camera.position[1], spacing,
                                   determinant, ray_y, normal_y, slope_y)
            lines = _integer_range((x0, y0, x1, y1), spacing, 0)
            if layer == 0 and self._levels.z() == 0:
                lines = QVector4D()
            label_far = min(camera.far, fade_end, .14 * text_spacing * pixel_scale / 18)
            label_bounds = _plane_bounds(camera.position, rays, camera.near, label_far)
            if label_bounds is not None:
                label_bounds = (max(label_bounds[0], bounds[0]), max(label_bounds[1], bounds[1]),
                                min(label_bounds[2], bounds[2]), min(label_bounds[3], bounds[3]))
            labels = _integer_range(label_bounds, text_spacing, 1)
            magnitude = max(abs(labels.x()), abs(labels.y()), abs(labels.x() + labels.z() - 1),
                            abs(labels.y() + labels.w() - 1)) * text_spacing
            digits = max(1, math.floor(math.log10(max(1., magnitude))) + 1)
            groups = (digits + 1) // 2
            line_ranges.append(lines)
            label_ranges.append(labels)
            counts.append((6 * int(lines.z() + lines.w()),
                           12 * int(labels.z() * labels.w()) * groups))
        coarse = line_ranges[1]
        self._extra_axes = tuple(
            int(math.floor(bounds[i] / (low * 5)) <= 0 <= math.ceil(bounds[i + 2] / (low * 5))
                and not start <= 0 < start + count)
            for i, start, count in ((0, coarse.x(), coarse.z()), (1, coarse.y(), coarse.w()))
        )
        self._line_ranges, self._label_ranges = tuple(line_ranges), tuple(label_ranges)
        self._counts = (counts[0][0], counts[1][0] + 6 * sum(self._extra_axes), counts[0][1], counts[1][1])
        self._vertex_count = sum(self._counts)
        if self._vertex_count > 2 ** 31 - 1:
            raise ValueError("grid draw count exceeds GLsizei")
        self._has_plane = True
        return True

    def draw(
        self,
        camera: ViewportCamera,
        projection: QMatrix4x4,
        view: QMatrix4x4,
        framebuffer_size: tuple[int, int],
        logical_size: tuple[int, int],
    ) -> None:
        if not self.visible or self.opacity == 0.0 or camera.position[2] == 0.0:
            return
        if not self._update_layout(camera, projection, view, framebuffer_size, logical_size):
            return
        f = self._functions
        previous_program = f.glGetIntegerv(0x8B8D)
        previous_array = f.glGetIntegerv(0x85B5)
        previous_texture_unit = f.glGetIntegerv(0x84E0)
        f.glActiveTexture(0x84C0)
        previous_texture = f.glGetIntegerv(0x8069)
        f.glDisable(0x0B71)
        f.glDepthMask(False)
        f.glBlendFuncSeparate(0x0302, 0x0303, 1, 0x0303)
        program = self._programs[0]
        program.bind()
        values = (self._mvp, QVector3D(*camera.position), self._surface, self._levels, self._bounds,
                  *self._line_ranges, *self._label_ranges, self._counts,
                  framebuffer_size[1] / logical_size[1], self.opacity, self._extra_axes, self._fade_range)
        for index, (location, value) in enumerate(zip(self._uniform_locations, values)):
            if self._uniform_values is not None and value == self._uniform_values[index]:
                continue
            if index == 9:
                f.glUniform4i(location, *value)
            elif index == 12:
                f.glUniform2i(location, *value)
            elif index in (10, 11):
                f.glUniform1f(location, float(value))
            else:
                program.setUniformValue(location, value)
        self._uniform_values = (QMatrix4x4(self._mvp), *values[1:])
        self._draw_lines()
        f.glBindTexture(0x0DE1, previous_texture)
        f.glActiveTexture(previous_texture_unit)
        f.glBindVertexArray(previous_array)
        f.glUseProgram(previous_program)
        f.glDepthMask(True)
        f.glEnable(0x0B71)
        f.glBlendFuncSeparate(1, 0, 1, 0)

    def _draw_lines(self) -> None:
        self._arrays[0].bind()
        self._texture.bind()
        self._functions.glDrawArrays(0x0004, 0, self._vertex_count)

    def release(self) -> None:
        for vertex_array in self._arrays:
            vertex_array.destroy()
        if self._texture is not None:
            self._texture.destroy()
        self._arrays.clear()
        self._texture = None
        self._programs = ()
        self._functions = None
        self._uniform_values = None
        self._layout_key = None
