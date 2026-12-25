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

"""Render session keys, leases, and reference-counted registry for v0.7 viewports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .viewport_render_data import RenderShareMode, ViewportRenderDataBinding

ViewportRenderMode = Literal["opengl", "lambda_render"]


@dataclass(frozen=True, slots=True)
class RenderSessionKey:
    source_id: str
    source_revision: int
    backend: ViewportRenderMode
    backend_resource_scope: str
    share_mode: RenderShareMode
    viewport_id: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.source_id, str) or not self.source_id:
            raise ValueError("source_id must not be empty")
        if self.backend not in {"opengl", "lambda_render"}:
            raise ValueError(f"unsupported backend: {self.backend!r}")
        if not isinstance(self.backend_resource_scope, str) or not self.backend_resource_scope:
            raise ValueError("backend_resource_scope must not be empty")
        if self.share_mode == "shared" and self.viewport_id is not None:
            raise ValueError("shared session must have viewport_id=None")
        if self.share_mode == "isolated" and not self.viewport_id:
            raise ValueError("isolated session requires viewport_id")


@dataclass(slots=True)
class _SessionRecord:
    key: RenderSessionKey
    payload: object
    reference_count: int = 0


class RenderSessionLease:
    """Single-release lease referencing one active session record."""

    def __init__(
        self,
        registry: "RenderSessionRegistry",
        record: _SessionRecord,
    ) -> None:
        self._registry: RenderSessionRegistry | None = registry
        self._record = record

    @property
    def key(self) -> RenderSessionKey:
        return self._record.key

    @property
    def session(self) -> object:
        return self._record

    @property
    def released(self) -> bool:
        return self._registry is None

    def release(self) -> None:
        registry = self._registry
        if registry is None:
            return
        registry.release(self)


class RenderSessionRegistry:
    """Reference-counted logical render session registry."""

    def __init__(self) -> None:
        self._sessions: dict[RenderSessionKey, _SessionRecord] = {}
        self._source_payloads: dict[str, object] = {}
        self._invalidated: set[tuple[str, int]] = set()

    def acquire(
        self,
        binding: ViewportRenderDataBinding,
        *,
        backend: ViewportRenderMode,
        viewport_id: str,
        backend_resource_scope: str,
    ) -> RenderSessionLease:
        if not isinstance(binding, ViewportRenderDataBinding):
            raise TypeError("binding must be a ViewportRenderDataBinding")
        if not isinstance(viewport_id, str) or not viewport_id:
            raise ValueError("viewport_id must not be empty")
        source = binding.source
        if (source.source_id, source.source_revision) in self._invalidated:
            raise RuntimeError("cannot acquire session for invalidated source revision")
        known_payload = self._source_payloads.get(source.source_id)
        if known_payload is not None and known_payload is not source.payload:
            raise ValueError(f"source_id {source.source_id!r} cannot bind a different payload")
        self._source_payloads[source.source_id] = source.payload
        key = RenderSessionKey(
            source_id=source.source_id,
            source_revision=source.source_revision,
            backend=backend,
            backend_resource_scope=backend_resource_scope,
            share_mode=binding.share_mode,
            viewport_id=None if binding.share_mode == "shared" else viewport_id,
        )
        record = self._sessions.get(key)
        if record is None:
            record = _SessionRecord(key=key, payload=source.payload)
            self._sessions[key] = record
        record.reference_count += 1
        return RenderSessionLease(self, record)

    def release(self, lease: RenderSessionLease) -> None:
        if not isinstance(lease, RenderSessionLease):
            raise TypeError("lease must be a RenderSessionLease")
        if lease._registry is not self:
            raise ValueError("lease does not belong to this registry or was released")
        record = self._sessions.get(lease.key)
        if record is None or record is not lease._record:
            raise ValueError("lease does not belong to this registry")
        if record.reference_count <= 0:
            raise RuntimeError("session reference_count is already zero")
        lease._registry = None
        record.reference_count -= 1
        if record.reference_count == 0:
            del self._sessions[record.key]

    def invalidate_source(self, source_id: str, source_revision: int) -> None:
        if not isinstance(source_id, str) or not source_id:
            raise ValueError("source_id must not be empty")
        if (
            isinstance(source_revision, bool)
            or not isinstance(source_revision, int)
            or source_revision < 0
        ):
            raise ValueError("source_revision must be a non-negative integer")
        self._invalidated.add((source_id, source_revision))

    @property
    def session_count(self) -> int:
        return len(self._sessions)


__all__ = [
    "RenderSessionKey",
    "RenderSessionLease",
    "RenderSessionRegistry",
    "ViewportRenderMode",
]
