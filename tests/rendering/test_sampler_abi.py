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

"""Exercise independent native material and texture ABI negotiation through prepare."""

import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

from lambdasim import EktroRenderBackend, FoamMaterial, PBRMaterial, RenderConfig
from lambdasim.rendering.types import RenderScene

FOAM_ASSET = Path(__file__).resolve().parents[2] / "assets/fluid/beer_foam.usda"


def test_ektro_validates_config_and_materials_before_submitting(monkeypatch):
    module = ModuleType("lambdarenderer")
    module.Renderer = Mock()
    module.RenderConfig = dict
    module.RenderOutput = Mock(COLOR=1, DEPTH=2, SEGMENTATION=4)
    monkeypatch.setitem(sys.modules, module.__name__, module)

    scene = RenderScene(materials=[PBRMaterial()])
    foam_scene = replace(scene, materials=[FoamMaterial.from_usd(FOAM_ASSET)])
    backend = EktroRenderBackend()
    config = RenderConfig(enable_depth=True, enable_segmentation=True)
    volume = replace(config, max_volume_bounces=0)
    with pytest.raises(NotImplementedError, match="FoamMaterial"):
        backend.prepare(foam_scene, config=config, device="cpu")
    with pytest.raises(NotImplementedError, match="max_volume_bounces"):
        backend.prepare(scene, config=volume, device="cpu")
    module.Renderer.assert_not_called()
    backend.prepare(scene, config=config, device="cpu")
    settings = module.Renderer.call_args.kwargs["config"]
    assert settings == config.to_ektro() and settings["output_mask"] == 7
    renderer = module.Renderer.return_value
    with pytest.raises(NotImplementedError, match="max_volume_bounces"):
        backend.set_config(volume)
    renderer.set_render_config.assert_not_called()
    with pytest.raises(NotImplementedError, match="FoamMaterial"):
        backend.update_scene(foam_scene)
    renderer.update_scene.assert_not_called()
    backend.update_scene()
    renderer.update_scene.assert_called_once_with(scene)
    backend.close()
