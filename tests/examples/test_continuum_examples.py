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

"""Fast structural and CLI checks; full physical trajectories live in the solver test suites."""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODULES = (
    "examples.fluid.aloha_sph_beer_pour",
    "examples.fluid.aloha_sph_beaker_stir",
    "examples.fluid.sph_dam_break",
    "examples.mpm.aloha_mpm_slice_block",
    "examples.mpm.mpm_lambda_letters",
    "examples.mpm.aloha_mpm_stamp_recovery",
    "examples.mpm.aloha_mpm_sand_sweep",
    "examples.mpm.aloha_mpm_foam_spread",
    "examples.mpm.aloha_mpm_powder_scoop",
)


def _allowed_import(name, example_modules):
    parts = name.split(".")
    return parts[:2] == ["examples", "_common"] or parts[0] not in example_modules


@pytest.mark.parametrize("module", MODULES)
def test_script_structure(module):
    source = ROOT.joinpath(*module.split(".")).with_suffix(".py")
    tree = ast.parse(source.read_text(encoding="utf-8"))
    assert not (ROOT / "examples/v07" / source.name).exists()
    guard = tree.body[-1]
    assert isinstance(guard, ast.If) and ast.unparse(guard.test) == "__name__ == '__main__'"
    assert not guard.orelse
    first_import = 1 if ast.get_docstring(tree) is not None else 0
    assert all(isinstance(n, (ast.Import, ast.ImportFrom)) for n in tree.body[first_import:-1])
    nodes = list(ast.walk(tree))
    forbidden = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.comprehension, ast.AsyncFor)
    assert not any(isinstance(n, forbidden) for n in nodes)
    (loop,) = [n for n in nodes if isinstance(n, (ast.For, ast.While))]
    assert loop in ast.walk(guard)
    assert any(isinstance(n, ast.Call) and ast.unparse(n.func) == "scene.step" for n in ast.walk(loop))
    example_paths = tuple((ROOT / "examples").rglob("*.py"))
    # Also reject bare sibling imports that work only when launched by filename.
    example_modules = {p.stem for p in example_paths} | {"examples", "_common", "v07", "fluid", "fluids", "mpm"}
    options = []
    for n in nodes:
        if isinstance(n, ast.Import):
            assert all(_allowed_import(alias.name, example_modules) for alias in n.names)
        if isinstance(n, ast.ImportFrom):
            assert not n.level and _allowed_import(n.module, example_modules)
        if isinstance(n, ast.Call):
            call = ast.unparse(n.func)
            assert call.split(".")[-1] not in {"map", "filter", "__import__", "import_module"}
            if call.endswith(".add_argument"):
                options.extend(ast.literal_eval(arg) for arg in n.args)
    assert sorted(options) == ["--device", "--frames", "--output"]


@pytest.mark.parametrize("module", MODULES)
def test_import_and_help(module, tmp_path):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(ROOT), os.environ.get("PYTHONPATH", "")))}
    # Bad argv catches import-time parsing; a fresh interpreter catches native runtime initialization.
    probe = (
        "import sys, importlib; importlib.import_module(sys.argv[1]); "
        "assert not {'lambdasim', 'ektro', 'path_tracer'} & sys.modules.keys()"
    )
    run = subprocess.run(
        [sys.executable, "-c", probe, module, "--invalid"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        check=True,
        timeout=20,
    )
    assert not run.stdout and not run.stderr
    help_text = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    ).stdout
    assert all(option in help_text for option in ("--device", "--frames", "--output"))
    assert not list(tmp_path.iterdir())
