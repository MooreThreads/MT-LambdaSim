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

"""Shared lifecycle base for read-only Scene consumers and samplers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from typing_extensions import Self

__all__ = ["SceneSampler"]


def _has_scene_sim_data_attr(scene: Any) -> bool:
    """Check whether ``scene`` declares ``sim_data`` without invoking a ``@property`` getter."""
    if scene is None:
        return False
    return hasattr(type(scene), "sim_data") or "sim_data" in getattr(scene, "__dict__", ())


class SceneSampler(ABC):
    """Borrow a Scene and device without taking ownership of the Scene.

    Subclasses read static declarations from ``scene`` and live device state from
    ``scene.sim_data`` once finalized, own their own GPU/native buffers, and
    automatically detect scene invalidation through ``sim_data.generation``.
    """

    def __init__(
        self,
        *,
        scene: Any,
        device: str,
    ) -> None:
        """Bind a Scene and explicit target device without mutating the Scene."""
        if not _has_scene_sim_data_attr(scene):
            raise TypeError("scene must be a Scene")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string")
        self._scene = scene
        self._device = device
        self._state = "new"
        self._busy = False
        self._generation: int | None = None

    @property
    def scene(self) -> Any:
        """Return the borrowed Scene handle."""
        return self._scene

    @property
    def device(self) -> str:
        """Return the explicit device string owned by this consumer."""
        return self._device

    @property
    def state(self) -> str:
        """Return the current lifecycle state (new, ready, failed or closed)."""
        return self._state

    @property
    def closed(self) -> bool:
        """Return whether this consumer has been closed."""
        return self._state == "closed"

    def close(self) -> None:
        """Release owned resources; repeated close calls are harmless."""
        if self.closed:
            return
        if self._busy:
            raise RuntimeError("scene sampler is busy")
        self._busy = True
        try:
            self._release_resources()
        finally:
            self._state = "closed"
            self._busy = False

    def __enter__(self) -> Self:
        """Enter a managed context while validating that the sampler is still usable."""
        self._require_usable()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the sampler when leaving a ``with`` block."""
        self.close()

    def _bind_generation(self) -> int:
        """Record the active SimData generation when the consumer prepares resources."""
        generation = int(self._scene.sim_data.generation)
        self._generation = generation
        return generation

    def _require_usable(self) -> None:
        """Reject operations on failed, closed, or generation-invalidated samplers."""
        if self._state in ("failed", "closed"):
            raise RuntimeError(f"scene sampler is {self._state}")
        if self._generation is not None:
            current = getattr(getattr(self._scene, "_sim_data", None), "generation", None)
            if current is None or int(current) != self._generation:
                raise RuntimeError("scene sim_data generation changed; prepare a new consumer")

    def _mark_ready(self) -> None:
        """Transition the consumer to the ready state after successful preparation."""
        self._state = "ready"

    def _mark_failed(self) -> None:
        """Release owned resources and permanently mark this consumer as failed."""
        try:
            self._release_resources()
        finally:
            self._state = "failed"

    def _begin_operation(self) -> None:
        """Guard a non-reentrant operation against concurrent or invalid invocation."""
        self._require_usable()
        if self._busy:
            raise RuntimeError("scene sampler is busy")
        self._busy = True

    def _end_operation(self) -> None:
        """Release the non-reentrant operation guard."""
        self._busy = False

    @abstractmethod
    def _release_resources(self) -> None:
        """Release owned buffers and backend handles, including partial initialization."""
