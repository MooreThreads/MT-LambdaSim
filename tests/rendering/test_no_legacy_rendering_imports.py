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

"""Keep the new production path independent of legacy, editor and solver internals."""

import ast
from importlib.util import resolve_name
from pathlib import Path

import lambdasim


def _imports(source, module):
    parent = module if source.name == "__init__.py" else module.rpartition(".")[0]
    tree = ast.parse(source.read_text())
    for block in ast.walk(tree):
        if isinstance(block, ast.If) and isinstance(block.test, ast.Name) and block.test.id == "TYPE_CHECKING":
            block.body = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            name = resolve_name("." * node.level + (node.module or ""), parent)
            yield name
            yield from (name + "." + alias.name for alias in node.names)


def test_render_dependency_boundary():
    root = Path(lambdasim.__file__).parent
    modules = {}
    for path in root.rglob("*.py"):
        name = ".".join(("lambdasim", *path.relative_to(root).with_suffix("").parts))
        key = name.removesuffix(".__init__")
        if key == "lambdasim":
            continue
        modules[key] = path
    pending = ["lambdasim.rendering.render"]
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        for dependency in _imports(modules[name], name):
            assert not dependency.startswith(("PySide", "PyQt", "lambda_engine")), (name, dependency)
            assert not dependency.startswith("lambdasim.solvers"), (name, dependency)
            if name.endswith(".backend"):
                assert not dependency.startswith(
                    ("lambdasim.scene", "lambdasim.core", "lambdasim.rendering.provider")
                ), dependency
            if dependency in modules:
                pending.append(dependency)
