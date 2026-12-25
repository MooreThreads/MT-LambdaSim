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

"""Check UsdUVTexture channel selection at the render boundary."""

import numpy as np
import pytest
from PIL import Image

from lambdasim.assets.usd.visual_schema import _load_texture_to_ek_array
from lambdasim.rendering.template import RenderStaticCache


@pytest.mark.parametrize(
    ("mode", "pixels", "expected_alpha"),
    [
        ("L", [[0, 136, 255]], [255, 255, 255]),
        ("LA", [[[136, 0], [136, 73], [136, 255]]], [0, 73, 255]),
        ("RGB", [[[136, 32, 64]]], [255]),
        ("RGBA", [[[136, 32, 64, 73]]], [73]),
    ],
)
def test_usd_texture_alpha_matches_color_alpha(tmp_path, mode, pixels, expected_alpha):
    path = tmp_path / "texture.png"
    image = Image.fromarray(np.asarray(pixels, dtype=np.uint8))
    assert image.mode == mode
    image.save(path)

    cache = RenderStaticCache(device="cpu")
    color = cache.load_texture(str(path), single_channel=False, color_space="linear", channel=None).numpy()
    alpha = cache.load_texture(str(path), single_channel=True, color_space="linear", channel=3).numpy()

    np.testing.assert_array_equal(alpha, color[..., 3:4])
    np.testing.assert_array_equal(alpha[0, :, 0], expected_alpha)
    if mode == "L":
        red = cache.load_texture(str(path), single_channel=True, color_space="linear", channel=0).numpy()
        np.testing.assert_array_equal(red[..., 0], pixels)


def test_preselected_alpha_plane_preserves_opacity():
    opacity = np.array([[[0], [136], [255]]], dtype=np.uint8)
    alpha = _load_texture_to_ek_array(opacity, "cpu", single_channel=True, channel=3)
    np.testing.assert_array_equal(alpha.numpy(), opacity)
