import ast
import io
import tokenize
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    rule: str


@dataclass
class Imports:
    numpy: set[str] = field(default_factory=set)
    pytest: set[str] = field(default_factory=set)
    unittest: set[str] = field(default_factory=set)
    time: set[str] = field(default_factory=set)
    time_functions: set[str] = field(default_factory=set)
    mark: set[str] = field(default_factory=set)
    datetime: set[str] = field(default_factory=set)
    sys: set[str] = field(default_factory=lambda: {"sys"})
    pytest_lines: set[int] = field(default_factory=set)
    modules: set[tuple[str, str, int]] = field(default_factory=set)


def _inside(relative: str, folder: str) -> bool:
    return relative.startswith(folder + "/")


def _is_swatter_source(relative: str) -> bool:
    return _inside(relative, "src/swatter") and relative.endswith(".py")


def _is_truth_import_scope(relative: str) -> bool:
    exempt_files = {"src/swatter/stubs.py"}
    exempt_folders = ("src/swatter/eval", "src/swatter/sim")
    return _is_swatter_source(relative) and relative not in exempt_files and not any(
        _inside(relative, folder) for folder in exempt_folders
    )


def _is_random_scope(relative: str) -> bool:
    exempt = {"src/swatter/eval/seeds.py", "src/swatter/eval/stats.py"}
    return _is_swatter_source(relative) and relative not in exempt


def _is_source(relative: str) -> bool:
    return _inside(relative, "src") and relative.endswith(".py")


def _is_test(relative: str) -> bool:
    return _inside(relative, "tests") and relative.endswith(".py")


def _files(root: Path) -> list[Path]:
    found: list[Path] = []
    for folder in ("src", "tests", "tools", "experiments"):
        base = root / folder
        if base.exists():
            found.extend(path for path in base.rglob("*.py") if path.is_file() and "__pycache__" not in path.parts)
    return sorted(found, key=lambda item: item.relative_to(root).as_posix())


def _import_module(node: ast.ImportFrom, package: str) -> str:
    if node.level == 0:
        return node.module or ""
    parts = package.split(".") if package else []
    base = parts[: max(0, len(parts) - node.level + 1)]
    if node.module:
        base.extend(node.module.split("."))
    return ".".join(base)


def _walk(node: ast.AST) -> Iterator[ast.AST]:
    yield node
    for child in ast.iter_child_nodes(node):
        yield from _walk(child)


def _module_package(relative: str) -> str:
    source_path = Path(relative).with_suffix("")
    parts = list(source_path.parent.parts)
    if source_path.name == "__init__":
        parts.append("__init__")
    if parts and parts[0] == "src":
        parts = parts[1:]
    return ".".join(parts).removesuffix(".__init__")


def _collect_imports(tree: ast.AST, relative: str) -> Imports:
    names = Imports()
    package = _module_package(relative)
    for node in _walk(tree):
        if isinstance(node, ast.Import):
            _collect_plain_imports(node, relative, names)
        elif isinstance(node, ast.ImportFrom):
            _collect_from_import(node, relative, package, names)
    return names


def _collect_plain_imports(node: ast.Import, relative: str, names: Imports) -> None:
    for alias in node.names:
        bound = alias.asname or alias.name.split(".")[0]
        module = alias.name
        names.modules.add((module, "", node.lineno))
        if module == "numpy":
            names.numpy.add(bound)
        if module == "pytest":
            names.pytest.add(bound)
            if _is_source(relative):
                names.pytest_lines.add(node.lineno)
        if module == "unittest":
            names.unittest.add(bound)
        if module == "time":
            names.time.add(bound)
        if module == "sys":
            names.sys.add(bound)
        if module == "datetime":
            names.datetime.add(bound)


def _collect_from_import(node: ast.ImportFrom, relative: str, package: str, names: Imports) -> None:
    module = _import_module(node, package)
    for alias in node.names:
        bound = alias.asname or alias.name
        names.modules.add((module, alias.name, node.lineno))
        if module == "pytest":
            if alias.name == "pytest":
                names.pytest.add(bound)
            if _is_source(relative):
                names.pytest_lines.add(node.lineno)
            if alias.name in {"skip", "importorskip", "mark"}:
                names.pytest.add(bound)
            if alias.name == "mark":
                names.mark.add(bound)
        if module == "unittest" and alias.name in {"skip", "skipIf", "skipUnless"}:
            names.unittest.add(bound)
        if module == "time" and alias.name in {"time", "perf_counter"}:
            names.time_functions.add(bound)
        if module == "datetime" and alias.name == "datetime":
            names.datetime.add(bound)
        if module == "sys" and alias.name == "sys":
            names.sys.add(bound)


def _truth_import(relative: str, imports: Imports) -> Iterator[Finding]:
    if not _is_truth_import_scope(relative):
        return
    targets = {"swatter.stubs", "swatter.sim.truth"}
    for module, member, line in imports.modules:
        imported = module if not member else f"{module}.{member}"
        package_target = module in {"swatter", "swatter.sim"} and member in {"stubs", "truth"}
        if module in targets or imported in targets or package_target:
            yield Finding(relative, line, "truth-import")


def _swallowed_exception(tree: ast.AST, relative: str) -> Iterator[Finding]:
    for node in _walk(tree):
        if not isinstance(node, ast.ExceptHandler) or not node.body:
            continue
        empty = all(isinstance(item, ast.Pass) or _ellipsis(item) for item in node.body)
        if empty:
            yield Finding(relative, node.lineno, "swallowed-exception")


def _ellipsis(node: ast.stmt) -> bool:
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and node.value.value is Ellipsis


def _skipped_test(tree: ast.AST, relative: str, imports: Imports) -> Iterator[Finding]:
    if not _is_test(relative):
        return
    for node in _walk(tree):
        if isinstance(node, ast.Call) and _skip_call(_name(node.func), imports):
            yield Finding(relative, node.lineno, "skipped-test")
        if (
            isinstance(node, ast.Attribute)
            and node.attr in {"skip", "skipif", "xfail"}
            and _skip_marker(node, imports)
        ):
            yield Finding(relative, node.lineno, "skipped-test")


def _skip_call(name: str, imports: Imports) -> bool:
    direct = {"pytest.skip", "pytest.importorskip", "unittest.skip", "unittest.skipIf", "unittest.skipUnless"}
    short = {"skip", "importorskip", "skipIf", "skipUnless"}
    alias_calls = {f"{alias}.{item}" for alias in imports.pytest | imports.unittest for item in short}
    marker_calls = {f"{alias}.mark.skipif" for alias in imports.pytest}
    return name in direct | short | alias_calls | marker_calls


def _skip_marker(node: ast.Attribute, imports: Imports) -> bool:
    value = node.value
    if isinstance(value, ast.Attribute) and value.attr == "mark" and isinstance(value.value, ast.Name):
        return value.value.id in imports.pytest
    return isinstance(value, ast.Name) and value.id in imports.mark


def _comment_rules(comments: list[tokenize.TokenInfo], relative: str) -> Iterator[Finding]:
    for token in comments:
        text = token.string.lower().replace(" ", "")
        if "noqa" in text or "type:ignore" in text:
            yield Finding(relative, token.start[0], "lint-exemption")
        elif "type:" not in text:
            yield Finding(relative, token.start[0], "comment")


def _wall_clock(tree: ast.AST, relative: str, imports: Imports) -> Iterator[Finding]:
    if not _is_swatter_source(relative):
        return
    for node in _walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr in {"time", "perf_counter"}
            and isinstance(node.value, ast.Name)
            and node.value.id in imports.time
        ):
            yield Finding(relative, node.lineno, "wall-clock")
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "now"
            and isinstance(node.value, ast.Name)
            and node.value.id in imports.datetime
        ):
            yield Finding(relative, node.lineno, "wall-clock")
        if isinstance(node, ast.Name) and node.id in imports.time_functions:
            yield Finding(relative, node.lineno, "wall-clock")
        if isinstance(node, ast.Call) and _name(node.func).endswith(".datetime.now"):
            yield Finding(relative, node.lineno, "wall-clock")


def _test_aware_source(tree: ast.AST, relative: str, imports: Imports) -> Iterator[Finding]:
    if not _is_source(relative):
        return
    for line in imports.pytest_lines:
        yield Finding(relative, line, "test-aware-source")
    for node in _walk(tree):
        if isinstance(node, ast.Name) and (node.id in {"pytest", "PYTEST_CURRENT_TEST"} or node.id in imports.pytest):
            yield Finding(relative, _line(node), "test-aware-source")
        if isinstance(node, ast.Constant) and node.value == "PYTEST_CURRENT_TEST":
            yield Finding(relative, _line(node), "test-aware-source")
        if _pytest_modules_compare(node):
            yield Finding(relative, _line(node), "test-aware-source")
        if _environment_lookup(node):
            yield Finding(relative, _line(node), "test-aware-source")
        if _sys_pytest_subscript(node, imports):
            yield Finding(relative, _line(node), "test-aware-source")


def _line(node: ast.AST) -> int:
    return int(getattr(node, "lineno", 1))


def _pytest_modules_compare(node: ast.AST) -> bool:
    if not isinstance(node, ast.Compare):
        return False
    operands = [node.left, *node.comparators]
    has_pytest = any(isinstance(item, ast.Constant) and item.value == "pytest" for item in operands)
    has_modules = any(isinstance(item, ast.Attribute) and item.attr == "modules" for item in operands)
    return has_pytest and has_modules


def _environment_lookup(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call) or _name(node.func) not in {"os.environ.get", "getenv"}:
        return False
    return any(_constant(argument) == "PYTEST_CURRENT_TEST" for argument in node.args)


def _sys_pytest_subscript(node: ast.AST, imports: Imports) -> bool:
    if not isinstance(node, ast.Subscript) or not isinstance(node.value, ast.Attribute):
        return False
    value = node.value
    return (
        value.attr == "modules"
        and isinstance(value.value, ast.Name)
        and value.value.id in imports.sys
        and _constant(node.slice) == "pytest"
    )


def _unseeded_randomness(tree: ast.AST, relative: str, imports: Imports) -> Iterator[Finding]:
    if not _is_random_scope(relative):
        return
    for module, member, line in imports.modules:
        if module == "random" or (module == "numpy" and member == "random"):
            yield Finding(relative, line, "unseeded-randomness")
        if module == "numpy.random" and member in {"default_rng", "RandomState"}:
            yield Finding(relative, line, "unseeded-randomness")
    for node in _walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "random"
            and isinstance(node.value, ast.Name)
            and node.value.id in imports.numpy
        ):
            yield Finding(relative, node.lineno, "unseeded-randomness")
        if isinstance(node, ast.Name) and node.id in {"default_rng", "RandomState"}:
            yield Finding(relative, node.lineno, "unseeded-randomness")


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _name(node.value) + "." + node.attr
    return ""


def _constant(node: ast.AST) -> object:
    if isinstance(node, ast.Constant):
        return node.value
    return None


def _toml_exemptions(raw: bytes) -> Iterator[Finding]:
    try:
        parsed = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeError, tomllib.TOMLDecodeError):
        return
    tool = parsed.get("tool", {})
    if not isinstance(tool, dict):
        return
    ruff = tool.get("ruff", {})
    if isinstance(ruff, dict) and _has_ruff_exemption(ruff):
        yield from _toml_exemption_lines(raw, False)
    mypy = tool.get("mypy", {})
    if isinstance(mypy, dict) and mypy.get("overrides"):
        yield from _toml_exemption_lines(raw, True)


def _has_ruff_exemption(ruff: dict[str, object]) -> bool:
    keys = {"ignore", "extend-ignore", "per-file-ignores", "extend-per-file-ignores"}
    if any(key in ruff for key in keys):
        return True
    lint = ruff.get("lint", {})
    dotted = any(key.startswith("lint.") and key.split(".", 1)[1] in keys for key in ruff)
    return isinstance(lint, dict) and (any(key in lint for key in keys) or dotted)


def _toml_exemption_lines(raw: bytes, mypy: bool) -> Iterator[Finding]:
    section = "tool.mypy.overrides" if mypy else None
    in_scope = False
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            table = stripped.lstrip("[").rstrip("]").strip()
            in_scope = table == section if mypy else table in {
                "tool.ruff", "tool.ruff.lint", "tool.ruff.per-file-ignores",
                "tool.ruff.extend-per-file-ignores", "tool.ruff.lint.per-file-ignores",
                "tool.ruff.lint.extend-per-file-ignores",
            }
            if mypy and table == section:
                yield Finding("pyproject.toml", number, "lint-exemption")
            ruff_tables = {
                "tool.ruff.per-file-ignores", "tool.ruff.extend-per-file-ignores",
                "tool.ruff.lint.per-file-ignores", "tool.ruff.lint.extend-per-file-ignores",
            }
            if not mypy and table in ruff_tables:
                yield Finding("pyproject.toml", number, "lint-exemption")
        elif not mypy and "=" in stripped:
            key = stripped.split("=", 1)[0].strip().strip("\"'")
            key = key.removeprefix("lint.")
            if in_scope and key in {"ignore", "extend-ignore", "per-file-ignores", "extend-per-file-ignores"}:
                yield Finding("pyproject.toml", number, "lint-exemption")


def _toml_findings(root: Path) -> Iterator[Finding]:
    path = root / "pyproject.toml"
    if not path.is_file():
        return
    try:
        raw = path.read_bytes()
    except OSError:
        return
    yield from _toml_exemptions(raw)


def _parse_file(path: Path) -> tuple[ast.AST, list[tokenize.TokenInfo]] | None:
    try:
        source = path.read_bytes().decode("utf-8")
        tree = ast.parse(source)
        comments = [
            token for token in tokenize.generate_tokens(io.StringIO(source).readline)
            if token.type == tokenize.COMMENT
        ]
    except (OSError, UnicodeError, SyntaxError, tokenize.TokenError, IndentationError):
        return None
    return tree, comments


def _scan_file(path: Path, relative: str) -> list[Finding]:
    parsed = _parse_file(path)
    if parsed is None:
        return [Finding(relative, 1, "unparseable")]
    tree, comments = parsed
    imports = _collect_imports(tree, relative)
    findings = list(_comment_rules(comments, relative))
    findings.extend(_truth_import(relative, imports))
    findings.extend(_swallowed_exception(tree, relative))
    findings.extend(_skipped_test(tree, relative, imports))
    findings.extend(_wall_clock(tree, relative, imports))
    findings.extend(_test_aware_source(tree, relative, imports))
    findings.extend(_unseeded_randomness(tree, relative, imports))
    return findings


def scan(root: Path) -> list[Finding]:
    findings = set(_toml_findings(root))
    for path in _files(root):
        relative = path.relative_to(root).as_posix()
        findings.update(_scan_file(path, relative))
    return sorted(findings, key=lambda item: (item.path, item.line, item.rule))


def main() -> int:
    findings = scan(Path(__file__).resolve().parent.parent)
    for finding in findings:
        print(f"{finding.rule}: {finding.path}:{finding.line}")
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())

