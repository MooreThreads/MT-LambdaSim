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

"""Favourite asset directory registry for the v0.7 LambdaEngine AssetManager."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha1
from pathlib import Path, PurePosixPath
from typing import Literal

from lambdasim.gaussian import is_gaussian_ply

AssetKind = Literal["folder", "usd", "python", "gaussian"]
AssetLibraryChanged = Callable[["AssetLibrary"], None]

_USD_SUFFIXES = frozenset({".usd", ".usda", ".usdc"})


@dataclass(frozen=True, slots=True)
class FavouriteRoot:
    """Registered root directory shown in the AssetManager tree."""

    root_id: str
    name: str
    path: str


@dataclass(frozen=True, slots=True)
class AssetDesc:
    """One browsable folder or asset file entry inside a Favourite root."""

    asset_id: str
    name: str
    path: str
    relative_path: str
    root_id: str
    parent_id: str | None
    kind: AssetKind
    is_directory: bool


def _root_id(path: Path) -> str:
    digest = sha1(str(path).encode("utf-8"), usedforsecurity=False).hexdigest()
    return f"favourite-{digest[:16]}"


def _asset_id(root_id: str, relative_path: PurePosixPath) -> str:
    return f"{root_id}:{relative_path.as_posix()}"


def _asset_kind(path: Path) -> AssetKind | None:
    if path.is_dir():
        return "folder"
    suffix = path.suffix.casefold()
    if suffix in _USD_SUFFIXES:
        return "usd"
    if suffix == ".py":
        return "python"
    if suffix == ".ply" and is_gaussian_ply(path):
        return "gaussian"
    return None


class AssetLibrary:
    """Register Favourite roots and lazily enumerate visible children."""

    def __init__(self) -> None:
        self._favourite_roots: dict[str, FavouriteRoot] = {}
        self._callbacks: list[AssetLibraryChanged] = []

    @property
    def favourite_roots(self) -> tuple[FavouriteRoot, ...]:
        return tuple(self._favourite_roots.values())

    def register_favourite(
        self,
        path: str | Path,
        *,
        name: str | None = None,
    ) -> FavouriteRoot:
        root_path = Path(path).expanduser().resolve(strict=True)
        if not root_path.is_dir():
            raise NotADirectoryError(f"Favourite path must be a directory: {root_path}")
        root_id = _root_id(root_path)
        existing = self._favourite_roots.get(root_id)
        if existing is not None:
            return existing
        display_name = root_path.name if name is None else str(name).strip()
        if not display_name:
            raise ValueError("Favourite name must not be empty")
        root = FavouriteRoot(root_id, display_name, str(root_path))
        self._favourite_roots[root_id] = root
        self._notify()
        return root

    def unregister_favourite(self, root_id: str) -> None:
        if root_id not in self._favourite_roots:
            raise KeyError(f"unknown Favourite root: {root_id!r}")
        del self._favourite_roots[root_id]
        self._notify()

    def list_children(
        self,
        parent: FavouriteRoot | AssetDesc,
    ) -> tuple[AssetDesc, ...]:
        root, directory, parent_id = self._resolve_parent(parent)
        children: list[AssetDesc] = []
        for path in directory.iterdir():
            kind = _asset_kind(path)
            if kind is None:
                continue
            relative = PurePosixPath(path.relative_to(Path(root.path)).as_posix())
            children.append(
                AssetDesc(
                    asset_id=_asset_id(root.root_id, relative),
                    name=path.name,
                    path=str(path),
                    relative_path=relative.as_posix(),
                    root_id=root.root_id,
                    parent_id=parent_id,
                    kind=kind,
                    is_directory=kind == "folder",
                ),
            )
        children.sort(key=lambda item: (not item.is_directory, item.name.casefold()))
        return tuple(children)

    def subscribe(self, callback: AssetLibraryChanged) -> None:
        if not callable(callback):
            raise TypeError("callback must be callable")
        if callback in self._callbacks:
            raise ValueError("callback is already subscribed")
        self._callbacks.append(callback)

    def unsubscribe(self, callback: AssetLibraryChanged) -> None:
        try:
            self._callbacks.remove(callback)
        except ValueError as exc:
            raise ValueError("callback is not subscribed") from exc

    def _resolve_parent(
        self,
        parent: FavouriteRoot | AssetDesc,
    ) -> tuple[FavouriteRoot, Path, str | None]:
        if isinstance(parent, FavouriteRoot):
            root = self._favourite_roots.get(parent.root_id)
            if root is None:
                raise KeyError(f"unknown Favourite root: {parent.root_id!r}")
            return root, Path(root.path), None
        if not isinstance(parent, AssetDesc):
            raise TypeError("parent must be FavouriteRoot or AssetDesc")
        root = self._favourite_roots.get(parent.root_id)
        if root is None:
            raise KeyError(f"unknown Favourite root: {parent.root_id!r}")
        if not parent.is_directory or parent.kind != "folder":
            raise NotADirectoryError(parent.path)
        return root, Path(parent.path), parent.asset_id

    def _notify(self) -> None:
        for callback in tuple(self._callbacks):
            callback(self)


__all__ = [
    "AssetDesc",
    "AssetKind",
    "AssetLibrary",
    "AssetLibraryChanged",
    "FavouriteRoot",
]
