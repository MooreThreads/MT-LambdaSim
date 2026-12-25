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

"""Filter source records within an asset by USD prim paths and glob patterns."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase


@dataclass(frozen=True, slots=True)
class AssetFilter:
    """Filter which USD or GeoDomain internal paths to include from an asset."""

    root: str = "/"
    """Absolute USD source path of the selected subtree."""
    include: tuple[str, ...] = ()
    """Optional USD subtrees to retain within ``root``; empty retains all descendants."""
    exclude: tuple[str, ...] = ()
    """Optional USD subtrees to exclude from the selection."""
    patterns: tuple[str, ...] = ()
    """Optional fnmatch glob patterns applied to candidate USD paths."""

    def __post_init__(self) -> None:
        if not isinstance(self.root, str) or not self.root.startswith("/"):
            raise ValueError("root must be an absolute USD path")
        object.__setattr__(self, "root", self.root.rstrip("/") or "/")
        for field_name in ("include", "exclude", "patterns"):
            raw = getattr(self, field_name)
            values = (raw,) if isinstance(raw, str) else tuple(raw)
            if any(not isinstance(item, str) or not item.startswith("/") for item in values):
                raise ValueError(f"{field_name} entries must be absolute USD paths")
            if field_name in ("include", "exclude"):
                values = tuple(item.rstrip("/") or "/" for item in values)
            object.__setattr__(self, field_name, values)

    def matches(self, path: str) -> bool:
        """Return whether one USD source path belongs to this filter."""
        if not isinstance(path, str) or not path.startswith("/"):
            raise ValueError("path must be an absolute USD path")
        in_root = self.root == "/" or path == self.root or path.startswith(self.root + "/")
        if not in_root:
            return False
        if self.include and not any(path == item or path.startswith(item + "/") for item in self.include):
            return False
        if any(path == item or path.startswith(item + "/") for item in self.exclude):
            return False
        return not self.patterns or any(fnmatchcase(path, item) for item in self.patterns)

    def resolve(self, paths: Iterable[str]) -> tuple[str, ...]:
        """Return matching paths in input order without duplicates."""
        result: list[str] = []
        seen: set[str] = set()
        for path in paths:
            if self.matches(path) and path not in seen:
                result.append(path)
                seen.add(path)
        return tuple(result)
