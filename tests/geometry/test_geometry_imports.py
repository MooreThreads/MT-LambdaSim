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

"""Keep reconstruction code independent of the inherited v07 import graph."""

import ast
from pathlib import Path

import pytest

GEOMETRY = Path(__file__).resolve().parents[2] / "src" / "lambdasim" / "geometry"


@pytest.mark.parametrize("module", ["marching_cubes", "sparse_marching_cubes", "particle_surface"])
def test_reconstruction_only_imports_ektro_and_local_geometry(module):
    tree = ast.parse((GEOMETRY / f"{module}.py").read_text(encoding="utf-8"))
    allowed = {"dataclasses", "ektro", "itertools", "math", "struct", "typing"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name in allowed for alias in node.names), ast.unparse(node)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                assert node.module in allowed, ast.unparse(node)
            else:
                assert (
                    (module, node.level, node.module)
                    in {
                        ("particle_surface", 1, "marching_cubes"),
                        ("particle_surface", 1, "sparse_marching_cubes"),
                        ("sparse_marching_cubes", 1, "marching_cubes"),
                    }
                ), ast.unparse(node)
