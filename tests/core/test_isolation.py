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

"""Enforce runtime package boundaries and the readability rules on actual Python syntax."""

import ast
import importlib.util
import io
import re
import tokenize
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "src/lambdasim"
PROSE = re.compile(
    r"\bv07\b|\blegacy\b|SceneObject|finalize__ektro|\bmigration\b|\bF[0-5]\b|\bharness\b|\brefactor\b"
    r"|\b(?:LambdaSim|version)\s+0\.[567]\b|\bphase\s+[1-5]\b",
    re.IGNORECASE,
)
IMPORT = (ast.Import, ast.ImportFrom)
FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)
ENTITY_API = {"Entity", "RigidEntity", "SoftEntity", "FluidEntity"}


def _header_imports(tree):
    # Type-only dependencies can live at the end of the header to avoid cycles at runtime.
    statements = tree.body[1:] if ast.get_docstring(tree) else tree.body
    code_started = False
    for statement in statements:
        if isinstance(statement, IMPORT):
            if code_started:
                yield statement.lineno, "import after module code"
        elif (
            isinstance(statement, ast.If)
            and isinstance(statement.test, ast.Name)
            and statement.test.id == "TYPE_CHECKING"
            and not statement.orelse
            and all(isinstance(item, IMPORT) for item in statement.body)
        ):
            if code_started:
                yield statement.lineno, "type-only imports after module code"
        else:
            code_started = True


def _api_docs(tree, relative, lines):
    for cls in (node for node in tree.body if isinstance(node, ast.ClassDef) and not node.name.startswith("_")):
        is_dataclass = False
        for decorator in cls.decorator_list:
            function = decorator.func if isinstance(decorator, ast.Call) else decorator
            if getattr(function, "id", None) == "dataclass" or getattr(function, "attr", None) == "dataclass":
                is_dataclass = True
                break
        if not is_dataclass:
            for node in cls.body:
                if not isinstance(node, FUNCTION):
                    continue
                is_public = not node.name.startswith("_")
                n_params = len(node.args.posonlyargs) + len(node.args.args) + len(node.args.kwonlyargs)
                is_init_with_params = node.name == "__init__" and (
                    n_params > 1 or node.args.vararg is not None or node.args.kwarg is not None
                )
                if (is_public or is_init_with_params) and not ast.get_docstring(node):
                    yield node.lineno, f"{cls.name}.{node.name} needs an API docstring"
            continue
        for index, field in enumerate(cls.body):
            if not isinstance(field, ast.AnnAssign) or not isinstance(field.target, ast.Name):
                continue
            if field.target.id.startswith("_"):
                continue
            next_node = cls.body[index + 1] if index + 1 < len(cls.body) else None
            attribute_doc = (
                isinstance(next_node, ast.Expr)
                and isinstance(next_node.value, ast.Constant)
                and isinstance(next_node.value.value, str)
                and next_node.value.value.strip()
            )
            # Field descriptions follow the declaration, as in the package's attribute docstrings.
            comment = lines[field.end_lineno].strip() if field.end_lineno < len(lines) else ""
            if not attribute_doc and not (comment.startswith("#") and comment[1:].strip()):
                yield field.lineno, f"{cls.name}.{field.target.id} needs a field description"


def violations(text, relative):
    tree = ast.parse(text)
    lines = text.splitlines()
    problems = [*_header_imports(tree), *_api_docs(tree, relative, lines)]
    package = ".".join(("lambdasim", *relative.parts[:-1]))
    statements = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt):
            statements[node.lineno] += 1
        if isinstance(node, ast.Call):
            callee = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if callee in {"_EntitySpec", "PrimitiveSpec"} and len(node.args) > 2:
                problems.append((node.lineno, f"{callee} requires keyword arguments after name/path"))
        if isinstance(node, IMPORT):
            if isinstance(node, ast.ImportFrom):
                start = "." * node.level + (node.module or "")
                name = importlib.util.resolve_name(start, package) if node.level else start
                names = [name]
                if name == "lambdasim":
                    names = [f"{name}.{alias.name}" for alias in node.names]
            else:
                names = [alias.name for alias in node.names]
            for name in names:
                if relative.parts[0] != "ui" and (
                    name.startswith(("PySide", "PyQt"))
                    or any(name == key or name.startswith(key + ".") for key in ("lambdasim.ui", "lambda_engine"))
                ):
                    problems.append((node.lineno, "UI import"))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
            args.extend(a for a in (node.args.vararg, node.args.kwarg) if a is not None)
            if (
                args
                and max(arg.lineno for arg in args) > node.lineno
                and max(Counter(arg.lineno for arg in args).values()) > 1
            ):
                problems.append((node.lineno, "multiple parameters on a multiline signature line"))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and PROSE.search(
            ast.get_docstring(node) or ""
        ):
            problems.append((getattr(node, "lineno", 1), "version terminology in docstring"))
        if isinstance(node, ast.Raise) and any(
            isinstance(c, ast.Constant) and isinstance(c.value, str) and PROSE.search(c.value) for c in ast.walk(node)
        ):
            problems.append((node.lineno, "version terminology in exception"))
        if isinstance(node, (ast.ClassDef, ast.Module)):
            for left, right in zip(node.body, node.body[1:]):
                if not isinstance(right, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                top = isinstance(node, ast.Module)
                if not top and not isinstance(left, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                first = min([right.lineno, *[d.lineno for d in right.decorator_list]])
                if sum(not line.strip() for line in lines[left.end_lineno : first - 1]) < (2 if top else 1):
                    problems.append((right.lineno, "definition spacing"))
    problems.extend((i, "line width") for i, line in enumerate(lines, 1) if len(line) > 120)
    problems.extend((i, "non-ASCII character") for i, line in enumerate(lines, 1) if any(ord(ch) > 127 for ch in line))
    problems.extend((i, "multiple statements") for i, count in statements.items() if count > 1)
    problems.extend(
        (tok.start[0], "version terminology in comment")
        for tok in tokenize.generate_tokens(io.StringIO(text).readline)
        if tok.type == tokenize.COMMENT and PROSE.search(tok.string)
    )
    return problems


def test_runtime_isolation_and_readability():
    failures = [
        f"{p.relative_to(ROOT)}:{i}: {why}"
        for p in sorted(ROOT.rglob("*.py"))
        for i, why in violations(p.read_text(), p.relative_to(ROOT))
    ]
    assert not failures, "\n" + "\n".join(failures)


def test_suite_filenames_match_modules_not_process_artifacts():
    tests_root = Path(__file__).resolve().parents[1]
    forbidden = re.compile(r"(?:^|_)(?:review|round\d*|fix\d*|tmp|temp)(?:_|$)", re.IGNORECASE)
    bad_files = [
        str(p.relative_to(tests_root)) for p in sorted(tests_root.rglob("test_*.py")) if forbidden.search(p.stem)
    ]
    assert not bad_files, f"test files must be named by module/behavior, not process artifacts: {bad_files}"


@pytest.mark.parametrize(
    "fragment,expected",
    [
        ("from ..ui import view", "UI import"),
        ("from lambdasim import ui", "UI import"),
        ("X = 1\nimport math", "import after module code"),
        ("X = 1\nif TYPE_CHECKING:\n    import math", "type-only imports after module code"),
        ("class Entity:\n    def read(self):\n        pass", "Entity.read needs an API docstring"),
        ('"""Core for LambdaSim 0.7."""', "version terminology"),
        ("if x: raise ValueError()", "multiple statements"),
        ("def f(\n    a,b,\n):\n    pass", "multiple parameters"),
        ("def a():\n    pass\ndef b():\n    pass", "definition spacing"),
        ("# legacy", "version terminology"),
        ('raise ValueError("F2")', "version terminology"),
        ('x="' + "x" * 120 + '"', "line width"),
    ],
)
def test_gate_rejects_violations(fragment, expected):
    assert any(expected in why for _, why in violations(fragment, Path("scene/example.py")))


@pytest.mark.parametrize("documentation", ["", '    """   """\n'])
def test_gate_requires_core_dataclass_field_description(documentation):
    fragment = "from dataclasses import dataclass\n\n\n@dataclass\nclass Spec:\n    index: int\n" + documentation
    assert (6, "Spec.index needs a field description") in violations(fragment, Path("core/spec.py"))


def test_gate_accepts_documentation_and_type_checking_imports():
    fragment = """from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


@dataclass
class Spec:
    index: int
    \"\"\"Device row index.\"\"\"
"""
    assert not violations(fragment, Path("core/spec.py"))
