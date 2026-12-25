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

"""Cache source assets by file, import parameters and dependency revision."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from threading import RLock
from typing import Any

import ektro as ek

from lambdasim.assets.rigid.reader import _read_urdf_lambda_sim_properties
from lambdasim.assets.usd.urdf_normalization import (
    convert_urdf_material_to_usd_preview_surface,
    convert_urdf_xform_to_usd,
)


@dataclass(frozen=True, slots=True)
class AssetKey:
    """Complete cache identity for one imported source asset."""

    source_uri: str
    """Canonical identifier of the source file or in-memory asset."""
    source_format: str
    """Source format used to choose the importer."""
    dependency_revision: str = "unknown"
    """Revision of the composed source and its dependencies."""
    # TODO: Compute dependency_revision from the resolved USD layer stack (file mtimes or
    # content hashes across sublayers/references) to support editor hot-reload invalidation.
    import_options_hash: str = "default"
    """Hash of the options that affect the imported data."""

    def __post_init__(self) -> None:
        if not self.source_uri:
            raise ValueError("source_uri must not be empty")
        if not self.source_format:
            raise ValueError("source_format must not be empty")


@dataclass(frozen=True, slots=True)
class Asset:
    """Immutable source-asset handle shared safely across multiple mounts and environments.

    An ``Asset`` holds only static source data (such as a CPU ``GeoDomain`` parsed from USD)
    and never stores per-environment state, solver ``Model``/``Data`` arrays, or renderer
    contexts. Thousands of environments or multiple entities can reference the same ``Asset``
    without duplicating raw geometry or mutating ``__ektro_origin_P``.
    """

    key: AssetKey
    """Registry key shared by mounts of the same source."""
    geo_domain: Any
    """Read-only source geometry, attributes and transforms; procedural assets use metadata."""
    metadata: Mapping[str, Any] = field(default_factory=dict)
    """Import options and source declarations consumed during compilation."""
    gaussian_splat: Any = None
    """Optional immutable ``GaussianSplatData`` payload for 3DGS assets."""

    @classmethod
    def from_geo_domain(
        cls,
        geo_domain: Any,
        *,
        source_uri: str = "<memory>",
        source_format: str = "geo_domain",
        dependency_revision: str = "unknown",
        import_options: Mapping[str, Any] | None = None,
    ) -> Asset:
        """Create an asset handle without copying the GeoDomain buffers."""
        options = repr(sorted((import_options or {}).items())).encode("utf-8")
        return cls(
            AssetKey(source_uri, source_format, dependency_revision, sha256(options).hexdigest()[:16]),
            geo_domain,
            dict(import_options or {}),
        )

    @classmethod
    def from_gaussian_splat(
        cls,
        splat_data: Any,
        *,
        source_uri: str = "<memory>",
        source_format: str = "gaussian_ply",
        dependency_revision: str = "unknown",
        import_options: Mapping[str, Any] | None = None,
    ) -> Asset:
        """Create an immutable asset handle wrapping a ``GaussianSplatData`` SOA container."""
        from lambdasim.gaussian.data import GaussianSplatData

        if not isinstance(splat_data, GaussianSplatData):
            raise TypeError(f"splat_data must be a GaussianSplatData, got {type(splat_data).__name__}")
        options = repr(sorted((import_options or {}).items())).encode("utf-8")
        return cls(
            AssetKey(source_uri, source_format, dependency_revision, sha256(options).hexdigest()[:16]),
            None,
            dict(import_options or {}),
            gaussian_splat=splat_data,
        )

    @property
    def source_uri(self) -> str:
        """Original source URI used by the asset registry."""
        return self.key.source_uri

    @property
    def source_format(self) -> str:
        """Source serialization format."""
        return self.key.source_format


class AssetRegistry:
    """Thread-safe cache of immutable ``Asset`` instances keyed by ``AssetKey``."""

    def __init__(self) -> None:
        """Initialize an empty thread-safe asset cache."""
        self._assets: dict[AssetKey, Asset] = {}
        self._lock = RLock()

    def get(self, key: AssetKey) -> Asset | None:
        """Look up an imported asset without reading the source file."""
        with self._lock:
            return self._assets.get(key)

    def register(self, asset: Asset) -> Asset:
        """Publish a source asset and return the shared handle."""
        if not isinstance(asset, Asset):
            raise TypeError("asset must be an Asset")
        with self._lock:
            existing = self._assets.get(asset.key)
            if existing is not None:
                if existing.geo_domain is not asset.geo_domain or existing.gaussian_splat is not asset.gaussian_splat:
                    raise ValueError(f"asset key already registered with different data: {asset.key}")
                return existing
            self._assets[asset.key] = asset
            return asset

    def get_or_import(self, key: AssetKey, importer: Callable[[AssetKey], Asset]) -> Asset:
        """Return a cached asset, or import outside the lock and publish once."""
        if not isinstance(key, AssetKey) or not callable(importer):
            raise TypeError("key must be AssetKey and importer must be callable")
        # Fast path: check the cache under lock without triggering disk I/O.
        cached = self.get(key)
        if cached is not None:
            return cached
        # Slow path: run the importer outside the lock so loading one USD does not block
        # other threads from reading cached assets or importing different files in parallel.
        imported = importer(key)
        if not isinstance(imported, Asset) or imported.key != key:
            raise ValueError("importer must return an Asset with the requested key")
        # Concurrency boundary: if two threads miss the cache for the same key at the same
        # time, keep the first published Asset under lock and discard the duplicate instead
        # of raising a conflict in register().
        with self._lock:
            existing = self._assets.get(key)
            if existing is not None:
                return existing
            self._assets[key] = imported
            return imported


class AssetLoader:
    """Import USD, URDF, or in-memory ``GeoDomain`` sources and deduplicate them in an ``AssetRegistry``."""

    def __init__(self, registry: AssetRegistry | None = None) -> None:
        """Bind the loader to an existing ``AssetRegistry`` or create a fresh cache.

        Args:
            registry: Shared ``AssetRegistry`` used to deduplicate imports. If ``None``, a new
                registry is created for this loader.
        """
        self.registry = registry or AssetRegistry()

    def from_geo_domain(self, geo_domain: Any, **kwargs: Any) -> Asset:
        """Register an already imported GeoDomain."""
        return self.registry.register(Asset.from_geo_domain(geo_domain, **kwargs))

    def from_usd(
        self,
        path: str | Path,
        *,
        load_cameras: bool = True,
        dependency_revision: str = "unknown",
        importer: Callable[..., Any] | None = None,
    ) -> Asset:
        """Import the full source domain once per source, revision and import options."""
        source = str(Path(path).expanduser().resolve())
        options = {"load_cameras": load_cameras}
        options_hash = sha256(repr(sorted(options.items())).encode()).hexdigest()[:16]
        # TODO: Derive dependency_revision automatically from the USD layer stack when
        # editor hot-reload is implemented; callers currently rely on the default sentinel.
        key = AssetKey(source, "usd", dependency_revision, options_hash)
        read = _load_usd_geo_domain if importer is None else importer

        def load(requested: AssetKey) -> Asset:
            return Asset(requested, read(source, **options), options)

        return self.registry.get_or_import(key, load)

    def from_urdf(
        self,
        path: str | Path,
        *,
        dependency_revision: str = "unknown",
        importer: Callable[..., Any] | None = None,
    ) -> Asset:
        """Import a URDF file once per resolved path and dependency revision into a CPU GeoDomain."""
        source = str(Path(path).expanduser().resolve())
        options: dict[str, Any] = {}
        options_hash = sha256(repr(sorted(options.items())).encode()).hexdigest()[:16]
        key = AssetKey(source, "urdf", dependency_revision, options_hash)
        read = _load_urdf_geo_domain if importer is None else importer

        def load(requested: AssetKey) -> Asset:
            return Asset(requested, read(source), options)

        return self.registry.get_or_import(key, load)

    def from_gaussian_ply(
        self,
        path: str | Path,
        *,
        max_sh_degree: int | None = None,
        min_opacity: float = 0.0,
        drop_non_finite: bool = True,
        dependency_revision: str = "unknown",
        importer: Callable[..., Any] | None = None,
    ) -> Asset:
        """Import a 3DGS ``.ply`` file once per resolved path, revision, and import options."""
        from lambdasim.gaussian.ply_io import load_ply

        source = str(Path(path).expanduser().resolve())
        options: dict[str, Any] = {
            "max_sh_degree": max_sh_degree,
            "min_opacity": float(min_opacity),
            "drop_non_finite": bool(drop_non_finite),
        }
        options_hash = sha256(repr(sorted(options.items())).encode()).hexdigest()[:16]
        key = AssetKey(source, "gaussian_ply", dependency_revision, options_hash)
        read = load_ply if importer is None else importer

        def load(requested: AssetKey) -> Asset:
            splat = read(source, **options)
            return Asset(requested, None, options, gaussian_splat=splat)

        return self.registry.get_or_import(key, load)


def _load_usd_geo_domain(path: str, *, load_cameras: bool = True) -> Any:
    """Read geometry, physics and materials into the same immutable CPU source domain."""
    return ek.usd.load_geo_domain(path, device="cpu", load_cameras=load_cameras)


def _load_urdf_geo_domain(path: str) -> Any:
    """Read URDF visual geometry, collision shapes, joints, extensions, and normalized USD metadata."""
    domain = ek.urdf.load_geo_domain(path, device="cpu", mesh_roles=("visual", "collision"))
    _read_urdf_lambda_sim_properties(domain)
    domain = convert_urdf_material_to_usd_preview_surface(domain)
    return convert_urdf_xform_to_usd(domain)


_ASSETS_ROOT = Path(__file__).resolve().parents[3] / "assets"


def resolve_asset_path(relative_path: str | Path) -> Path:
    """Resolve a relative path inside the repository ``assets/`` directory.

    Args:
        relative_path: Asset path relative to ``assets/``, such as
            ``"robots/aloha-agilex/aloha-agilex.usda"`` or ``"objects/001_bottle"``.

    Returns:
        Resolved absolute ``Path`` to the requested asset file or directory.

    Raises:
        FileNotFoundError: If the resolved path does not exist under ``assets/``.
    """
    rel = Path(relative_path)
    if rel.is_absolute():
        raise ValueError(f"relative_path must be relative to assets/, got {relative_path!r}")
    candidate = (_ASSETS_ROOT / rel).resolve()
    if not candidate.exists():
        raise FileNotFoundError(f"asset not found under {_ASSETS_ROOT}: {relative_path}")
    return candidate
