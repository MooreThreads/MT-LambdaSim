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

"""Editor AssetManager state binding local USD folders and v0.7 MaterialAssets."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from lambdasim.scene.material_asset import MaterialAsset

from .asset_library import AssetDesc, AssetLibrary, FavouriteRoot

AssetCategory = Literal["assets", "materials"]
AssetManagerChanged = Callable[["AssetManager"], None]


class AssetManager:
    """Coordinate local Favourite directories and active scene material assets."""

    def __init__(
        self,
        asset_library: AssetLibrary | None = None,
    ) -> None:
        library = AssetLibrary() if asset_library is None else asset_library
        if not isinstance(library, AssetLibrary):
            raise TypeError("asset_library must be an AssetLibrary")
        self._asset_library = library
        self._active_category: AssetCategory = "assets"
        self._material_assets: tuple[MaterialAsset, ...] = ()
        self._selected_item: AssetDesc | MaterialAsset | None = None
        self._callbacks: list[AssetManagerChanged] = []
        self._asset_library.subscribe(self._on_library_changed)

    @property
    def active_category(self) -> AssetCategory:
        return self._active_category

    @property
    def asset_library(self) -> AssetLibrary:
        return self._asset_library

    @property
    def material_assets(self) -> tuple[MaterialAsset, ...]:
        return self._material_assets

    @property
    def selected_item(self) -> AssetDesc | MaterialAsset | None:
        return self._selected_item

    def set_category(self, category: AssetCategory) -> None:
        if category not in ("assets", "materials"):
            raise ValueError(f"unsupported asset category: {category!r}")
        if self._active_category == category:
            return
        self._active_category = category
        self._notify()

    def set_material_assets(
        self,
        assets: Sequence[MaterialAsset],
    ) -> None:
        items = tuple(assets)
        if any(not isinstance(item, MaterialAsset) for item in items):
            raise TypeError("material_assets must contain MaterialAsset instances")
        self._material_assets = items
        if (
            isinstance(self._selected_item, MaterialAsset)
            and self._selected_item not in items
        ):
            self._selected_item = None
        self._notify()

    def select_item(
        self,
        item: AssetDesc | MaterialAsset | None,
    ) -> None:
        if item is not None and not isinstance(item, (AssetDesc, MaterialAsset)):
            raise TypeError("selected_item must be AssetDesc, MaterialAsset, or None")
        if self._selected_item is item:
            return
        self._selected_item = item
        self._notify()

    def add_favourite_asset_path(
        self,
        path: str | Path,
        *,
        name: str | None = None,
    ) -> FavouriteRoot:
        return self._asset_library.register_favourite(path, name=name)

    def subscribe(self, callback: AssetManagerChanged) -> None:
        if not callable(callback):
            raise TypeError("callback must be callable")
        if callback in self._callbacks:
            raise ValueError("callback is already subscribed")
        self._callbacks.append(callback)

    def unsubscribe(self, callback: AssetManagerChanged) -> None:
        try:
            self._callbacks.remove(callback)
        except ValueError as exc:
            raise ValueError("callback is not subscribed") from exc

    def _on_library_changed(self, _library: AssetLibrary) -> None:
        self._notify()

    def _notify(self) -> None:
        for callback in tuple(self._callbacks):
            callback(self)


__all__ = [
    "AssetCategory",
    "AssetManager",
    "AssetManagerChanged",
]
