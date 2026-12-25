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

"""Unit tests for AssetKey, AssetRegistry caching, and concurrent first-load handling."""

from __future__ import annotations

from threading import Barrier, Thread

import pytest

from lambdasim.assets.registry import Asset, AssetKey, AssetRegistry


def test_asset_registry_caches_by_key_and_rejects_conflicting_register():
    registry = AssetRegistry()
    key = AssetKey("memory://bottle.usda", "usd")
    calls = 0

    def load(requested: AssetKey) -> Asset:
        nonlocal calls
        calls += 1
        return Asset(requested, object(), {"load_cameras": True})

    first = registry.get_or_import(key, load)
    second = registry.get_or_import(key, load)
    assert first is second
    assert calls == 1

    with pytest.raises(ValueError, match="already registered"):
        registry.register(Asset(key, object(), {"load_cameras": True}))


def test_asset_registry_concurrent_get_or_import_returns_single_shared_asset():
    registry = AssetRegistry()
    key = AssetKey("memory://shared.usda", "usd")
    barrier = Barrier(4)
    results: list[Asset] = []
    errors: list[BaseException] = []

    def load(requested: AssetKey) -> Asset:
        # Synchronize all threads inside the lock-free importer so they race into publication.
        barrier.wait(timeout=5.0)
        return Asset(requested, object(), {"load_cameras": True})

    def worker() -> None:
        try:
            results.append(registry.get_or_import(key, load))
        except BaseException as exc:  # noqa: BLE001  # pragma: no cover - asserted empty below
            errors.append(exc)

    threads = [Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5.0)

    assert not errors
    assert len(results) == 4
    assert all(item is results[0] for item in results)
    assert registry.get(key) is results[0]
