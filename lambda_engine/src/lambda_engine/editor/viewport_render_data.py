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

"""Read-only render data source descriptions and bindings for v0.7 viewports."""

from __future__ import annotations

import re
from typing import Literal

import ektro as ek
from lambdasim.scene.scene import Scene

RenderDataKind = Literal["scene", "geo_domain", "custom"]
RenderShareMode = Literal["shared", "isolated"]

_SOURCE_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")


class ViewportRenderDataSource:
    """Stable identity wrapper around an external render payload without owning it."""

    def __init__(
        self,
        source_id: str,
        source_kind: RenderDataKind,
        payload: object,
        source_revision: int,
    ) -> None:
        if not isinstance(source_id, str) or not _SOURCE_ID_PATTERN.fullmatch(source_id):
            raise ValueError("source_id must be a non-empty snake_case identifier")
        if source_kind not in {"scene", "geo_domain", "custom"}:
            raise ValueError(f"unsupported source_kind: {source_kind!r}")
        if payload is None:
            raise ValueError("payload cannot be None")
        if (
            isinstance(source_revision, bool)
            or not isinstance(source_revision, int)
            or source_revision < 0
        ):
            raise ValueError("source_revision must be a non-negative integer")
        self._source_id = source_id
        self._source_kind = source_kind
        self._payload = payload
        self._source_revision = source_revision

    @classmethod
    def from_scene(
        cls,
        source_id: str,
        scene: Scene,
        *,
        source_revision: int,
    ) -> "ViewportRenderDataSource":
        if not isinstance(scene, Scene):
            raise TypeError("scene must be a lambdasim Scene")
        return cls(source_id, "scene", scene, source_revision)

    @classmethod
    def from_geo_domain(
        cls,
        source_id: str,
        geo_domain: ek.GeoDomain,
        *,
        source_revision: int,
    ) -> "ViewportRenderDataSource":
        if not isinstance(geo_domain, ek.GeoDomain):
            raise TypeError("geo_domain must be an ektro.GeoDomain")
        return cls(source_id, "geo_domain", geo_domain, source_revision)

    @property
    def source_id(self) -> str:
        return self._source_id

    @property
    def source_kind(self) -> RenderDataKind:
        return self._source_kind

    @property
    def payload(self) -> object:
        return self._payload

    @property
    def source_revision(self) -> int:
        return self._source_revision


class ViewportRenderDataBinding:
    """Viewport sharing policy attached to one ViewportRenderDataSource."""

    def __init__(
        self,
        source: ViewportRenderDataSource,
        *,
        share_mode: RenderShareMode = "shared",
    ) -> None:
        if not isinstance(source, ViewportRenderDataSource):
            raise TypeError("source must be a ViewportRenderDataSource")
        if share_mode not in {"shared", "isolated"}:
            raise ValueError(f"unsupported share_mode: {share_mode!r}")
        self._source = source
        self._share_mode = share_mode

    @property
    def source(self) -> ViewportRenderDataSource:
        return self._source

    @property
    def share_mode(self) -> RenderShareMode:
        return self._share_mode


__all__ = [
    "RenderDataKind",
    "RenderShareMode",
    "ViewportRenderDataBinding",
    "ViewportRenderDataSource",
]
