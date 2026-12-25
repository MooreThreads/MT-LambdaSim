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

import importlib
from pathlib import Path

from lambdasim import resolve_asset_path

EXAMPLES_ROOT = Path(__file__).resolve().parents[2] / "examples"

# Simulation entry points; optional tools (e.g. the matplotlib OBJ viewer) are not simulations.
SIMULATIONS = (
    "rigid.aloha_grasp_box",
    "flexible.ipc_cloth_fall",
    "flexible.ipc_cloth_robot",
    "flexible.ipc_sweater_sphere",
    "rigid.multi_env_bottle_settle",
    "flexible.xpbd_sweater_sphere",
    "flexible.xpbd_tshirt_sphere",
)


def test_v07_examples_directory_layout_and_style():
    assert (EXAMPLES_ROOT / "engine" / "render_collision_mesh.py").is_file()
    for name in (f"{module.replace('.', '/')}.py" for module in SIMULATIONS):
        text = (EXAMPLES_ROOT / name).read_text(encoding="utf-8")
        assert all(ord(ch) < 128 for ch in text), f"{name} contains non-ASCII characters"
        assert "/workspace/RoboEvolve" not in text, f"{name} leaks external workspace path"
        for lineno, line in enumerate(text.splitlines(), 1):
            assert len(line) <= 120, f"{name}:{lineno} exceeds 120 chars ({len(line)})"


def test_v07_examples_import_and_packaged_assets_exist():
    for name in SIMULATIONS:
        assert importlib.import_module(f"examples.{name}")

    aloha_usd = resolve_asset_path("robots/aloha-agilex/aloha-agilex.usda")
    bottle_dir = resolve_asset_path("objects/001_bottle")
    assert aloha_usd.is_file()
    usda_files = sorted(bottle_dir.glob("*/*.usda"), key=lambda p: int(p.parent.name))
    assert len(usda_files) >= 8
    for usda in usda_files:
        idx = usda.parent.name
        assert usda.name == f"001_bottle_{idx}.usda"
        content = usda.read_text(encoding="utf-8")
        assert f'def Xform "_001_bottle_{idx}"' in content
        assert f"</World/Objects/_001_bottle_{idx}/Looks/" in content
