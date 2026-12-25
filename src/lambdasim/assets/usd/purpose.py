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

"""Resolve uniform USD display purposes from imported GeoDomain metadata without a Stage."""

from __future__ import annotations

from typing import Any

__all__ = [
    "USD_DISPLAY_PURPOSES",
    "effective_view_purposes",
    "normalize_display_purposes",
]

USD_DISPLAY_PURPOSES: tuple[str, ...] = ("default", "render", "proxy", "guide")


def normalize_display_purposes(
    purposes: tuple[str, ...],
) -> tuple[str, ...]:
    """Validate and canonically order a tuple of USD display purpose tokens."""
    if not isinstance(purposes, tuple):
        raise TypeError("display_purposes must be a tuple of USD purpose tokens")
    if any(not isinstance(value, str) for value in purposes):
        raise TypeError("display_purposes must contain strings")
    if len(set(purposes)) != len(purposes):
        raise ValueError("display_purposes contains duplicate tokens")
    if any(value not in USD_DISPLAY_PURPOSES for value in purposes):
        raise ValueError(f"unknown USD display purpose: {purposes!r}")
    return tuple(value for value in USD_DISPLAY_PURPOSES if value == "default" or value in purposes)


def _purpose_for_path(
    domain: Any,
    path: str,
    resolved: dict[str, str],
) -> str:
    """Resolve inherited uniform USD purpose for one prim path."""
    prims = domain.metadata["scene_properties"]["prims"]
    properties = domain.metadata["usd_import"]["properties"]
    chain: list[str] = []
    pending: set[str] = set()
    current: str | None = path
    while current not in resolved:
        if current is None:
            raise ValueError(f"broken USD purpose parent chain for {path!r}")
        if current in pending:
            raise ValueError(f"cyclic USD purpose parent chain at {current!r}")
        pending.add(current)
        row = prims[current]
        chain.append(current)
        current = row["parent"]
    purpose = resolved[current]
    for item in reversed(chain):
        row = prims[item]
        if not row["imageable"] or f"{item}.purpose" not in properties:
            resolved[item] = purpose
            continue
        record = domain.metadata["usd_physics"]["prims"][item]["attributes"]["purpose"]
        if record["host_codec_version"] != 2 or record["type_name"] != "token":
            raise ValueError(f"invalid USD purpose source record at {item!r}")
        if record["time_samples"]:
            raise ValueError(f"USD purpose must be uniform at {item!r}")
        state = record["default_state"]
        if state not in {"authored", "fallback", "absent", "blocked"}:
            raise ValueError(f"invalid USD purpose opinion state at {item!r}: {state!r}")
        if state == "authored":
            value = record["default"]
            if value not in USD_DISPLAY_PURPOSES:
                raise ValueError(f"unknown USD purpose at {item!r}: {value!r}")
            purpose = value
        resolved[item] = purpose
    return resolved[path]


def effective_view_purposes(
    domain: Any,
) -> tuple[str, ...]:
    """Return the effective USD display purpose for every GeoView in ``domain``."""
    count = int(domain.num_geo_views())
    if getattr(domain, "source_format", None) != "usd":
        return ("default",) * count
    metadata = getattr(domain, "metadata", None) or {}
    if "scene_properties" not in metadata or "usd_import" not in metadata or "usd_physics" not in metadata:
        return tuple(str(domain.get_view(view_id).attributes.get("purpose", "default")) for view_id in range(count))
    if metadata["scene_properties"]["version"] != 1 or metadata["usd_import"]["version"] != 1:
        raise ValueError("unsupported USD purpose metadata version")
    prims = metadata["scene_properties"]["prims"]
    if prims["/"]["parent"] is not None:
        raise ValueError("USD pseudo-root must have no parent")
    resolved = {"/": "default"}
    return tuple(_purpose_for_path(domain, domain.get_view(view_id).path, resolved) for view_id in range(count))
