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

"""Qt-independent contracts for Asset Manager interactions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@runtime_checkable
class AssetRenameable(Protocol):
    """Minimum contract required by an Asset Manager item."""

    @property
    def name(self) -> str:
        ...

    def rename(
        self,
        name: str,
    ) -> None:
        ...


@dataclass(frozen=True, slots=True)
class AssetDropRequest:
    """One asset drag/drop request at a Qt Viewport screen position."""

    asset: object
    viewport_position: tuple[float, float]


@runtime_checkable
class AssetDropHandler(Protocol):
    """One editor operation for one family of dragged assets."""

    @property
    def handler_id(self) -> str:
        ...

    def accepts(self, request: AssetDropRequest) -> bool:
        ...

    def resolve_target(self, request: AssetDropRequest) -> object | None:
        ...

    def handle(
        self,
        request: AssetDropRequest,
        target: object,
    ) -> bool:
        ...


class AssetDropRouter:
    """Dispatch preflighted viewport drops to registered asset operations."""

    def __init__(self) -> None:
        self._handlers: dict[str, AssetDropHandler] = {}

    @property
    def handlers(self) -> tuple[AssetDropHandler, ...]:
        return tuple(self._handlers.values())

    def register(self, handler: AssetDropHandler) -> None:
        if not isinstance(handler, AssetDropHandler):
            raise TypeError("handler must implement AssetDropHandler")
        handler_id = handler.handler_id
        if not isinstance(handler_id, str) or not handler_id.strip():
            raise TypeError("handler.handler_id must be a non-empty string")
        if handler_id in self._handlers:
            raise ValueError(
                f"an asset drop handler is already registered for {handler_id!r}",
            )
        self._handlers[handler_id] = handler

    def unregister(self, handler_id: str) -> None:
        if not isinstance(handler_id, str) or not handler_id.strip():
            raise TypeError("handler_id must be a non-empty string")
        try:
            del self._handlers[handler_id]
        except KeyError as exc:
            raise KeyError(
                f"no asset drop handler is registered for {handler_id!r}",
            ) from exc

    def _matching_handlers(
        self,
        request: AssetDropRequest,
    ) -> tuple[AssetDropHandler, ...]:
        if not isinstance(request, AssetDropRequest):
            raise TypeError("request must be an AssetDropRequest")
        return tuple(
            handler
            for handler in self._handlers.values()
            if handler.accepts(request)
        )

    def _resolve_handler_target(
        self,
        request: AssetDropRequest,
    ) -> tuple[AssetDropHandler, object] | None:
        matching = self._matching_handlers(request)
        if not matching:
            return None
        if len(matching) != 1:
            raise TypeError(
                "multiple asset drop handlers match the request",
            )
        handler = matching[0]
        target = handler.resolve_target(request)
        if target is None:
            return None
        return handler, target

    def can_dispatch(self, request: AssetDropRequest) -> bool:
        """Return whether one handler resolves a usable target."""

        return self._resolve_handler_target(request) is not None

    def dispatch(self, request: AssetDropRequest) -> bool:
        """Run the one handler accepted by the final drop request."""

        resolved = self._resolve_handler_target(request)
        if resolved is None:
            return False
        handler, target = resolved
        return bool(handler.handle(request, target))


__all__ = [
    "AssetDropHandler",
    "AssetDropRequest",
    "AssetDropRouter",
    "AssetRenameable",
]
