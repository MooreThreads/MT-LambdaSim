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

"""Verify v07 applies the USD texture-row convention at the render boundary."""

import numpy as np

from lambdasim import AssetFilter, Scene, resolve_asset_path
from lambdasim.assets.registry import AssetLoader
from lambdasim.rendering.template import RenderStaticCache, RenderTemplate


def test_render_template_converts_usd_uv_origin_without_mutating_geodomain():
    asset = AssetLoader().from_usd(resolve_asset_path("objects/001_bottle/1/001_bottle_1.usda"))
    authored_uv = asset.geo_domain.get_view_handle(0).geometry.vertex_attribs["st"].numpy().copy()
    scene = Scene()
    scene.add_rigid(
        asset,
        visual_filter=AssetFilter(patterns=("/*/Geometry/Visuals/*",)),
    )
    description = scene.compile_rigid().description
    template = RenderTemplate.from_scene(
        scene,
        description,
        lambda env_id: (),
        device="cpu",
        env_ids=(0,),
        names=(),
        static_cache=RenderStaticCache(device="cpu"),
    )

    current_uv = asset.geo_domain.get_view_handle(0).geometry.vertex_attribs["st"].numpy()
    np.testing.assert_array_equal(current_uv, authored_uv)

    material = template.materials[0]
    for sampler in (
        material.albedo_sampler,
        material.roughness_sampler,
        material.metalness_sampler,
        material.normal_sampler,
    ):
        assert sampler.uv_row0 == (1.0, 0.0)
        assert sampler.uv_row1 == (0.0, -1.0)
        assert sampler.uv_offset == (0.0, 1.0)
        assert sampler.wrapS == "repeat"
        assert sampler.wrapT == "repeat"

    sample_u = authored_uv @ np.asarray(sampler.uv_row0, dtype=np.float32) + sampler.uv_offset[0]
    sample_v = authored_uv @ np.asarray(sampler.uv_row1, dtype=np.float32) + sampler.uv_offset[1]
    np.testing.assert_allclose(sample_u, authored_uv[:, 0])
    np.testing.assert_allclose(sample_v, 1.0 - authored_uv[:, 1])
