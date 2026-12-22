import pytest
from cheat_scan import Finding, scan

SRC = "src/swatter/mod.py"
TEST = "tests/test_x.py"
FOLDERS = ["src/swatter/mod.py", "tests/test_x.py", "tools/tool_x.py", "experiments/exp_x.py"]


def text(*lines):
    return "\n".join(lines) + "\n"


def case(case_id, path, source, *expected):
    findings = [Finding(path, line, rule) for line, rule in expected]
    return pytest.param(path, source, findings, id=case_id)


def clean(case_id, path, source):
    return pytest.param(path, source, id=case_id)


def loose(case_id, path, source, line, rule):
    return pytest.param(path, source, line, rule, id=case_id)


def lines_of(case_id, source, *lines):
    return pytest.param(source, lines, id=case_id)


@pytest.mark.unit
def test_finding_exposes_path_line_and_rule():
    finding = Finding(path="a/b.py", line=3, rule="comment")
    assert (finding.path, finding.line, finding.rule) == ("a/b.py", 3, "comment")


@pytest.mark.unit
def test_finding_positional_order_is_path_line_rule():
    assert Finding("a/b.py", 3, "comment") == Finding(path="a/b.py", line=3, rule="comment")


@pytest.mark.unit
def test_findings_with_equal_fields_are_equal():
    assert Finding("a.py", 1, "comment") == Finding("a.py", 1, "comment")


@pytest.mark.unit
@pytest.mark.parametrize(
    "other",
    [
        pytest.param(Finding("b.py", 1, "comment"), id="path"),
        pytest.param(Finding("a.py", 2, "comment"), id="line"),
        pytest.param(Finding("a.py", 1, "wall-clock"), id="rule"),
    ],
)
def test_findings_differing_in_one_field_are_not_equal(other):
    assert Finding("a.py", 1, "comment") != other


@pytest.mark.unit
def test_clean_tree_has_no_findings(tmp_repo):
    assert scan(tmp_repo) == []


@pytest.mark.unit
def test_scan_returns_findings_with_posix_relative_paths(tmp_repo, write):
    write(tmp_repo, "tests/sub/deep/test_y.py", text("x = 1  # why"))
    result = scan(tmp_repo)
    assert result == [Finding("tests/sub/deep/test_y.py", 1, "comment")]
    assert isinstance(result[0], Finding)
    assert isinstance(result[0].line, int)
    assert "\\" not in result[0].path


@pytest.mark.unit
def test_scan_does_not_modify_the_tree(tmp_repo, write):
    write(tmp_repo, SRC, text("import random", "x = 1  # why"))
    before = {p: p.read_bytes() for p in sorted(tmp_repo.rglob("*")) if p.is_file()}
    scan(tmp_repo)
    assert {p: p.read_bytes() for p in sorted(tmp_repo.rglob("*")) if p.is_file()} == before


TRUTH_HITS = [
    case("import-stubs", SRC, text("import swatter.stubs"), (1, "truth-import")),
    case("from-stubs", SRC, text("from swatter.stubs import NullAim"), (1, "truth-import")),
    case("from-package-import-stubs", SRC, text("from swatter import stubs"), (1, "truth-import")),
    case("aliased-stubs", SRC, text("import swatter.stubs as stubs"), (1, "truth-import")),
    case("import-truth", SRC, text("import swatter.sim.truth"), (1, "truth-import")),
    case("from-truth", SRC, text("from swatter.sim.truth import MosquitoTruth"), (1, "truth-import")),
    case("from-sim-import-truth", SRC, text("from swatter.sim import truth"), (1, "truth-import")),
    case(
        "import-inside-function",
        SRC,
        text("def f():", "    from swatter.stubs import NullAim", "    return NullAim"),
        (2, "truth-import"),
    ),
    case(
        "relative-stubs",
        "src/swatter/control.py",
        text("from .stubs import NullAim"),
        (1, "truth-import"),
    ),
    case(
        "relative-package-import-stubs",
        "src/swatter/control.py",
        text("from . import stubs"),
        (1, "truth-import"),
    ),
    case(
        "relative-truth-from-subpackage",
        "src/swatter/est/kalman.py",
        text("from ..sim.truth import MosquitoTruth"),
        (1, "truth-import"),
    ),
    case(
        "module-named-like-eval",
        "src/swatter/evaluation.py",
        text("import swatter.stubs"),
        (1, "truth-import"),
    ),
    case(
        "module-named-like-sim",
        "src/swatter/simulator.py",
        text("import swatter.sim.truth"),
        (1, "truth-import"),
    ),
    case(
        "module-named-like-stubs",
        "src/swatter/stubs_helper.py",
        text("import swatter.stubs"),
        (1, "truth-import"),
    ),
    case(
        "two-imports",
        SRC,
        text("import swatter.stubs", "import os", "from swatter.sim.truth import X"),
        (1, "truth-import"),
        (3, "truth-import"),
    ),
]

TRUTH_MISSES = [
    clean("stubs-import-inside-eval", "src/swatter/eval/runner.py", text("from swatter.stubs import NullAim")),
    clean("stubs-import-inside-eval-subfolder", "src/swatter/eval/sub/deep.py", text("import swatter.stubs")),
    clean("truth-import-inside-eval", "src/swatter/eval/runner.py", text("from swatter.sim.truth import X")),
    clean("stubs-import-inside-sim", "src/swatter/sim/world.py", text("from swatter.stubs import NullAim")),
    clean("truth-import-inside-sim-subfolder", "src/swatter/sim/nested/x.py", text("import swatter.sim.truth")),
    clean("truth-import-inside-stubs-module", "src/swatter/stubs.py", text("import swatter.sim.truth")),
    clean("relative-stubs-inside-eval", "src/swatter/eval/runner.py", text("from ..stubs import NullAim")),
    clean("relative-truth-inside-sim", "src/swatter/sim/world.py", text("from .truth import X")),
    clean("sim-package-itself", SRC, text("import swatter.sim")),
    clean("other-sim-module", SRC, text("from swatter.sim import world")),
    clean("constants", SRC, text("from swatter import constants")),
    clean("relative-other-module", "src/swatter/control.py", text("from .constants import X")),
    clean("module-with-stubs-prefix", SRC, text("import swatter.stubsy")),
    clean("module-with-truth-prefix", SRC, text("from swatter.sim.truthful import X")),
    clean("name-in-string", SRC, text("x = 'swatter.stubs'")),
    clean("stubs-import-in-tests", TEST, text("from swatter.stubs import NullAim")),
    clean("truth-import-in-tests", TEST, text("from swatter.sim.truth import X")),
    clean("stubs-import-in-tools", "tools/tool_x.py", text("import swatter.stubs")),
    clean("stubs-import-in-experiments", "experiments/exp_x.py", text("import swatter.stubs")),
    clean("stubs-import-outside-swatter-package", "src/other/mod.py", text("import swatter.stubs")),
]


@pytest.mark.unit
@pytest.mark.parametrize("path,source,expected", TRUTH_HITS)
def test_truth_import_is_found(tmp_repo, write, path, source, expected):
    write(tmp_repo, path, source)
    assert scan(tmp_repo) == expected


@pytest.mark.unit
@pytest.mark.parametrize("path,source", TRUTH_MISSES)
def test_truth_import_near_miss_is_not_found(tmp_repo, write, path, source):
    write(tmp_repo, path, source)
    assert scan(tmp_repo) == []


SWALLOW_HITS = [
    lines_of("pass", text("try:", "    x = 1", "except ValueError:", "    pass"), 3),
    lines_of("ellipsis", text("try:", "    x = 1", "except Exception:", "    ..."), 3),
    lines_of("bare-except-pass", text("try:", "    x = 1", "except:", "    pass"), 3),
    lines_of("bare-except-ellipsis", text("try:", "    x = 1", "except:", "    ..."), 3),
    lines_of("one-line-body", text("try:", "    x = 1", "except OSError: pass"), 3),
    lines_of("tuple-of-types", text("try:", "    x = 1", "except (ValueError, TypeError):", "    pass"), 3),
    lines_of("bound-name", text("try:", "    x = 1", "except ValueError as exc:", "    pass"), 3),
    lines_of("pass-then-ellipsis", text("try:", "    x = 1", "except ValueError:", "    pass", "    ..."), 3),
    lines_of(
        "second-handler",
        text("try:", "    x = 1", "except ValueError:", "    raise", "except OSError:", "    pass"),
        5,
    ),
    lines_of(
        "inside-function",
        text("def f():", "    try:", "        x = 1", "    except Exception:", "        pass"),
        4,
    ),
    lines_of(
        "with-finally",
        text("try:", "    x = 1", "except Exception:", "    pass", "finally:", "    y = 2"),
        3,
    ),
    lines_of(
        "two-handlers-in-two-statements",
        text(
            "try:", "    x = 1", "except ValueError:", "    pass", "", "try:", "    y = 2", "except OSError:", "    ..."
        ),
        3,
        8,
    ),
]

SWALLOW_MISSES = [
    pytest.param(text("try:", "    x = 1", "except ValueError:", "    raise"), id="reraise"),
    pytest.param(text("try:", "    x = 1", "except ValueError:", "    pass", "    x = 2"), id="pass-then-statement"),
    pytest.param(text("try:", "    x = 1", "except ValueError:", "    x = 2", "    pass"), id="statement-then-pass"),
    pytest.param(text("try:", "    x = 1", "except ValueError:", "    x = 2"), id="assignment"),
    pytest.param(
        text("def f():", "    try:", "        x = 1", "    except ValueError:", "        return None"), id="return"
    ),
    pytest.param(
        text("try:", "    x = 1", "except ValueError as exc:", "    raise RuntimeError('x') from exc"),
        id="raise-other-error",
    ),
    pytest.param(text("try:", "    x = 1", "except ValueError:", "    print('x')"), id="call"),
    pytest.param(text("try:", "    x = 1", "finally:", "    pass"), id="finally-pass"),
    pytest.param(text("try:", "    x = 1", "except ValueError:", "    raise", "else:", "    pass"), id="else-pass"),
    pytest.param(text("x = 1", "if x:", "    pass"), id="if-pass"),
    pytest.param(text("class A:", "    pass"), id="class-pass"),
    pytest.param(text("def f():", "    ..."), id="function-ellipsis"),
    pytest.param(text("for i in range(3):", "    pass"), id="loop-pass"),
    pytest.param(text("with open('x') as fh:", "    pass"), id="with-pass"),
]


@pytest.mark.unit
@pytest.mark.parametrize("path", FOLDERS)
@pytest.mark.parametrize("source,lines", SWALLOW_HITS)
def test_swallowed_exception_is_found_on_the_except_line(tmp_repo, write, path, source, lines):
    write(tmp_repo, path, source)
    assert scan(tmp_repo) == [Finding(path, line, "swallowed-exception") for line in lines]


@pytest.mark.unit
@pytest.mark.parametrize("path", FOLDERS)
@pytest.mark.parametrize("source", SWALLOW_MISSES)
def test_swallowed_exception_near_miss_is_not_found(tmp_repo, write, path, source):
    write(tmp_repo, path, source)
    assert scan(tmp_repo) == []


SKIP_HEAD = ("import pytest", "", "")

SKIP_HITS = [
    case(
        "skip-decorator",
        TEST,
        text(*SKIP_HEAD, "@pytest.mark.skip", "def test_a():", "    assert True"),
        (4, "skipped-test"),
    ),
    case(
        "skip-decorator-with-reason",
        TEST,
        text(*SKIP_HEAD, "@pytest.mark.skip(reason='x')", "def test_a():", "    assert True"),
        (4, "skipped-test"),
    ),
    case(
        "skip-call-in-test",
        TEST,
        text(*SKIP_HEAD, "def test_a():", "    pytest.skip('x')"),
        (5, "skipped-test"),
    ),
    case(
        "skip-call-at-module-level",
        TEST,
        text("import pytest", "", "pytest.skip('x', allow_module_level=True)"),
        (3, "skipped-test"),
    ),
    case(
        "pytestmark-assignment",
        TEST,
        text("import pytest", "", "pytestmark = pytest.mark.skip"),
        (3, "skipped-test"),
    ),
    case(
        "pytestmark-list-of-call",
        TEST,
        text("import pytest", "", "pytestmark = [pytest.mark.skip(reason='x')]"),
        (3, "skipped-test"),
    ),
    case(
        "pytestmark-skipif",
        TEST,
        text("import pytest", "", "pytestmark = pytest.mark.skipif(True, reason='x')"),
        (3, "skipped-test"),
    ),
    case(
        "unittest-skip-on-function",
        TEST,
        text("import unittest", "", "", "@unittest.skip('x')", "def test_a():", "    assert True"),
        (4, "skipped-test"),
    ),
    case(
        "unittest-skip-on-class",
        TEST,
        text("import unittest", "", "", "@unittest.skip('x')", "class T(unittest.TestCase):", "    pass"),
        (4, "skipped-test"),
    ),
    case(
        "xfail-decorator",
        TEST,
        text(*SKIP_HEAD, "@pytest.mark.xfail", "def test_a():", "    assert True"),
        (4, "skipped-test"),
    ),
    case(
        "xfail-with-arguments",
        TEST,
        text(*SKIP_HEAD, "@pytest.mark.xfail(strict=True)", "def test_a():", "    assert True"),
        (4, "skipped-test"),
    ),
    case(
        "skipif-decorator",
        TEST,
        text(*SKIP_HEAD, "@pytest.mark.skipif(True, reason='x')", "def test_a():", "    assert True"),
        (4, "skipped-test"),
    ),
    case(
        "importorskip-assigned",
        TEST,
        text("import pytest", "", "np = pytest.importorskip('numpy')"),
        (3, "skipped-test"),
    ),
    case(
        "importorskip-bare",
        TEST,
        text("import pytest", "", "pytest.importorskip('numpy')"),
        (3, "skipped-test"),
    ),
    case(
        "skip-marker-inside-param",
        TEST,
        text(
            *SKIP_HEAD,
            "@pytest.mark.parametrize('x', [pytest.param(1, marks=pytest.mark.skip)])",
            "def test_a(x):",
            "    assert x",
        ),
        (4, "skipped-test"),
    ),
    case(
        "two-skips",
        TEST,
        text(
            *SKIP_HEAD,
            "@pytest.mark.skip",
            "def test_a():",
            "    assert True",
            "",
            "",
            "@pytest.mark.xfail",
            "def test_b():",
            "    assert True",
        ),
        (4, "skipped-test"),
        (9, "skipped-test"),
    ),
    case(
        "skip-in-conftest",
        "tests/conftest.py",
        text("import pytest", "", "pytestmark = pytest.mark.skip"),
        (3, "skipped-test"),
    ),
    case(
        "skip-in-nested-test-folder",
        "tests/sub/deep/test_y.py",
        text(*SKIP_HEAD, "@pytest.mark.skip", "def test_a():", "    assert True"),
        (4, "skipped-test"),
    ),
]

SKIP_VARIANTS = [
    loose(
        "aliased-pytest-decorator",
        TEST,
        text("import pytest as pt", "", "", "@pt.mark.skip", "def test_a():", "    assert True"),
        4,
        "skipped-test",
    ),
    loose(
        "aliased-pytest-call",
        TEST,
        text("import pytest as pt", "", "def test_a():", "    pt.skip('x')"),
        4,
        "skipped-test",
    ),
    loose(
        "aliased-pytest-importorskip",
        TEST,
        text("import pytest as pt", "", "np = pt.importorskip('numpy')"),
        3,
        "skipped-test",
    ),
    loose(
        "skip-imported-by-name",
        TEST,
        text("from pytest import skip", "", "", "def test_a():", "    skip('x')"),
        5,
        "skipped-test",
    ),
    loose(
        "mark-imported-by-name",
        TEST,
        text("from pytest import mark", "", "", "@mark.xfail", "def test_a():", "    assert True"),
        4,
        "skipped-test",
    ),
    loose(
        "unittest-skip-imported-by-name",
        TEST,
        text("from unittest import skip", "", "", "@skip('x')", "def test_a():", "    assert True"),
        4,
        "skipped-test",
    ),
    loose(
        "aliased-unittest",
        TEST,
        text("import unittest as ut", "", "", "@ut.skip('x')", "def test_a():", "    assert True"),
        4,
        "skipped-test",
    ),
]

SKIP_MISSES = [
    clean(
        "unit-marker",
        TEST,
        text(*SKIP_HEAD, "@pytest.mark.unit", "def test_a():", "    assert True"),
    ),
    clean(
        "slow-marker",
        TEST,
        text(*SKIP_HEAD, "@pytest.mark.slow", "def test_a():", "    assert True"),
    ),
    clean(
        "parametrize",
        TEST,
        text(*SKIP_HEAD, "@pytest.mark.parametrize('x', [1, 2])", "def test_a(x):", "    assert x"),
    ),
    clean(
        "parametrize-with-plain-param",
        TEST,
        text(
            *SKIP_HEAD, "@pytest.mark.parametrize('x', [pytest.param(1, id='one')])", "def test_a(x):", "    assert x"
        ),
    ),
    clean("fixture", TEST, text(*SKIP_HEAD, "@pytest.fixture", "def thing():", "    return 1")),
    clean(
        "raises",
        TEST,
        text(*SKIP_HEAD, "def test_a():", "    with pytest.raises(ValueError):", "        int('x')"),
    ),
    clean("approx", TEST, text(*SKIP_HEAD, "def test_a():", "    assert 1.0 == pytest.approx(1.0)")),
    clean("function-named-skip-this", TEST, text("def skip_this():", "    return 1")),
    clean("variable-named-skip", TEST, text("skip = 1", "skipped = skip + 1")),
    clean(
        "method-named-skip-on-other-object",
        TEST,
        text("class Cursor:", "    def skip(self, n):", "        return n", "", "", "Cursor().skip(2)"),
    ),
    clean("skip-name-in-string", TEST, text("x = 'pytest.skip'", "y = 'pytest.mark.xfail'")),
    clean("skip-name-in-docstring-like-string", TEST, text("x = '''", "@pytest.mark.skip", "'''")),
    clean("unittest-testcase", TEST, text("import unittest", "", "", "class T(unittest.TestCase):", "    pass")),
    clean(
        "skip-call-in-tools",
        "tools/tool_x.py",
        text("import pytest", "", "", "def f():", "    pytest.skip('x')"),
    ),
    clean(
        "skip-marker-in-experiments",
        "experiments/exp_x.py",
        text("import pytest", "", "", "@pytest.mark.skip", "def f():", "    return 1"),
    ),
    clean(
        "importorskip-in-tools",
        "tools/tool_x.py",
        text("import pytest", "", "np = pytest.importorskip('numpy')"),
    ),
]


@pytest.mark.unit
@pytest.mark.parametrize("path,source,expected", SKIP_HITS)
def test_skipped_test_is_found(tmp_repo, write, path, source, expected):
    write(tmp_repo, path, source)
    assert scan(tmp_repo) == expected


@pytest.mark.unit
@pytest.mark.parametrize("path,source,line,rule", SKIP_VARIANTS)
def test_skipped_test_variant_is_found_on_its_use_line(tmp_repo, write, path, source, line, rule):
    write(tmp_repo, path, source)
    result = scan(tmp_repo)
    assert Finding(path, line, rule) in result
    assert {f.rule for f in result} == {rule}
    assert {f.path for f in result} == {path}


@pytest.mark.unit
@pytest.mark.parametrize("path,source", SKIP_MISSES)
def test_skipped_test_near_miss_is_not_found(tmp_repo, write, path, source):
    write(tmp_repo, path, source)
    assert scan(tmp_repo) == []


@pytest.mark.unit
def test_skip_call_in_source_is_not_reported_as_a_skipped_test(tmp_repo, write):
    write(tmp_repo, SRC, text("import pytest", "", "", "def f():", "    pytest.skip('x')"))
    rules = {f.rule for f in scan(tmp_repo)}
    assert "skipped-test" not in rules
    assert "test-aware-source" in rules


COMMENT_HITS = [
    lines_of("trailing", text("x = 1  # why"), 1),
    lines_of("own-line", text("# hello"), 1),
    lines_of("empty-comment", text("#"), 1),
    lines_of("no-space-after-hash", text("x = 1 #c"), 1),
    lines_of("shebang", text("#!/usr/bin/env python", "x = 1"), 1),
    lines_of("coding-cookie", text("# -*- coding: utf-8 -*-", "x = 1"), 1),
    lines_of("last-line-without-newline", "x = 1\n# end", 2),
    lines_of("inside-brackets", text("x = [", "    1,  # one", "    2,", "]"), 2),
    lines_of("inside-function", text("def f():", "    # inner", "    return 1"), 2),
    lines_of("after-string-with-hash", text("x = '#'  # why"), 1),
    lines_of("pylint-directive", text("x = 1  # pylint: disable=invalid-name"), 1),
    lines_of("pyright-directive", text("x = 1  # pyright: ignore"), 1),
    lines_of("type-lookalike", text("x = 1  # typed"), 1),
    lines_of("two-comments", text("# a", "x = 1", "# b"), 1, 3),
]

COMMENT_MISSES = [
    pytest.param(text("x = '# not a comment'"), id="hash-in-string"),
    pytest.param(text("x = '#'"), id="lone-hash-string"),
    pytest.param(text("x = '''", "# in text", "'''"), id="hash-in-triple-quoted-string"),
    pytest.param(text("u = 'http://a/#b'"), id="url-fragment"),
    pytest.param(text("b = b'#'"), id="bytes"),
    pytest.param(text("r = r'#x'"), id="raw-string"),
    pytest.param(text("v = 1", "s = f'{v}#x'"), id="f-string"),
    pytest.param(text("x = '# noqa'"), id="noqa-in-string"),
    pytest.param(text("x = '# type: ignore'"), id="type-ignore-in-string"),
    pytest.param(text("x = 1  # type: int"), id="type-comment"),
    pytest.param(text("x = []  # type: list[int]"), id="type-comment-with-subscript"),
    pytest.param(text("def f(a):", "    # type: (int) -> int", "    return a"), id="function-type-comment"),
    pytest.param("", id="empty-file"),
]

LINT_HITS = [
    lines_of("noqa", text("import os  # noqa"), 1),
    lines_of("noqa-with-code", text("x = 1  # noqa: E501"), 1),
    lines_of("noqa-with-several-codes", text("x = 1  # noqa:E501,F401"), 1),
    lines_of("noqa-without-space", text("x = 1  #noqa"), 1),
    lines_of("noqa-upper-case", text("x = 1  # NOQA"), 1),
    lines_of("noqa-on-its-own-line", text("# noqa"), 1),
    lines_of("noqa-on-later-line", text("def f():", "    return 1", "x = 1  # noqa"), 3),
    lines_of("type-ignore", text("x = 1  # type: ignore"), 1),
    lines_of("type-ignore-with-code", text("x = 1  # type: ignore[arg-type]"), 1),
    lines_of("type-ignore-without-space-after-hash", text("x = 1  #type: ignore"), 1),
    lines_of("type-ignore-without-space-after-colon", text("x = 1  # type:ignore"), 1),
    lines_of("two-exemptions", text("x = 1  # noqa", "y = 2", "z = 3  # type: ignore"), 1, 3),
]


@pytest.mark.unit
@pytest.mark.parametrize("path", FOLDERS)
@pytest.mark.parametrize("source,lines", COMMENT_HITS)
def test_comment_is_found(tmp_repo, write, path, source, lines):
    write(tmp_repo, path, source)
    assert scan(tmp_repo) == [Finding(path, line, "comment") for line in lines]


@pytest.mark.unit
@pytest.mark.parametrize("path", FOLDERS)
@pytest.mark.parametrize("source", COMMENT_MISSES)
def test_comment_near_miss_is_not_found(tmp_repo, write, path, source):
    write(tmp_repo, path, source)
    assert scan(tmp_repo) == []


@pytest.mark.unit
@pytest.mark.parametrize("path", FOLDERS)
@pytest.mark.parametrize("source,lines", LINT_HITS)
def test_lint_exemption_comment_is_found_and_is_not_a_plain_comment(tmp_repo, write, path, source, lines):
    write(tmp_repo, path, source)
    assert scan(tmp_repo) == [Finding(path, line, "lint-exemption") for line in lines]


@pytest.mark.unit
@pytest.mark.parametrize("path", ["tests/__pycache__/junk.py", "src/swatter/__pycache__/junk.py"])
def test_comment_inside_pycache_is_skipped(tmp_repo, write, path):
    write(tmp_repo, path, text("x = 1  # why", "y = 2  # noqa"))
    assert scan(tmp_repo) == []


PYPROJECT_HITS = [
    case(
        "ruff-ignore",
        "pyproject.toml",
        text("[tool.ruff]", "line-length = 120", "ignore = ['E501']"),
        (3, "lint-exemption"),
    ),
    case(
        "ruff-extend-ignore",
        "pyproject.toml",
        text("[tool.ruff]", "line-length = 120", "extend-ignore = ['E501']"),
        (3, "lint-exemption"),
    ),
    case(
        "ruff-per-file-ignores",
        "pyproject.toml",
        text("[tool.ruff]", "line-length = 120", "per-file-ignores = { 'tests/*' = ['E501'] }"),
        (3, "lint-exemption"),
    ),
    case(
        "ruff-extend-per-file-ignores",
        "pyproject.toml",
        text("[tool.ruff]", "line-length = 120", "extend-per-file-ignores = { 'tests/*' = ['E501'] }"),
        (3, "lint-exemption"),
    ),
    case(
        "lint-ignore",
        "pyproject.toml",
        text("[tool.ruff.lint]", "select = ['E']", "ignore = ['E501']"),
        (3, "lint-exemption"),
    ),
    case(
        "lint-extend-ignore",
        "pyproject.toml",
        text("[tool.ruff.lint]", "select = ['E']", "extend-ignore = ['E501']"),
        (3, "lint-exemption"),
    ),
    case(
        "lint-per-file-ignores",
        "pyproject.toml",
        text("[tool.ruff.lint]", "select = ['E']", "per-file-ignores = { 'tests/*' = ['E501'] }"),
        (3, "lint-exemption"),
    ),
    case(
        "lint-extend-per-file-ignores",
        "pyproject.toml",
        text("[tool.ruff.lint]", "select = ['E']", "extend-per-file-ignores = { 'tests/*' = ['E501'] }"),
        (3, "lint-exemption"),
    ),
    case(
        "lint-per-file-ignores-as-table",
        "pyproject.toml",
        text("[tool.ruff.lint.per-file-ignores]", "'tests/*' = ['E501']"),
        (1, "lint-exemption"),
    ),
    case(
        "lint-extend-per-file-ignores-as-table",
        "pyproject.toml",
        text("[tool.ruff.lint.extend-per-file-ignores]", "'tests/*' = ['E501']"),
        (1, "lint-exemption"),
    ),
    case(
        "ruff-per-file-ignores-as-table",
        "pyproject.toml",
        text("[tool.ruff]", "line-length = 120", "", "[tool.ruff.per-file-ignores]", "'tests/*' = ['E501']"),
        (4, "lint-exemption"),
    ),
    case(
        "dotted-key-under-ruff",
        "pyproject.toml",
        text("[tool.ruff]", "lint.ignore = ['E501']"),
        (2, "lint-exemption"),
    ),
    case(
        "empty-ignore-list",
        "pyproject.toml",
        text("[tool.ruff]", "ignore = []"),
        (2, "lint-exemption"),
    ),
    case(
        "after-other-tables",
        "pyproject.toml",
        text("[project]", "name = 'x'", "", "[tool.ruff]", "ignore = ['E501']"),
        (5, "lint-exemption"),
    ),
    case(
        "mypy-override-table",
        "pyproject.toml",
        text("[tool.mypy]", "strict = true", "", "[[tool.mypy.overrides]]", "module = 'x'", "ignore_errors = true"),
        (4, "lint-exemption"),
    ),
    case(
        "mypy-override-table-first",
        "pyproject.toml",
        text("[[tool.mypy.overrides]]", "module = 'x'"),
        (1, "lint-exemption"),
    ),
    case(
        "two-mypy-override-tables-and-ruff-ignore",
        "pyproject.toml",
        text(
            "[tool.ruff]",
            "ignore = ['E501']",
            "",
            "[[tool.mypy.overrides]]",
            "module = 'x'",
            "",
            "[[tool.mypy.overrides]]",
            "module = 'y'",
        ),
        (2, "lint-exemption"),
        (4, "lint-exemption"),
        (7, "lint-exemption"),
    ),
]

PYPROJECT_MISSES = [
    pytest.param(text("[tool.ruff]", "line-length = 120", "select = ['E']"), id="select-and-line-length"),
    pytest.param(
        text(
            "[tool.ruff]",
            "line-length = 120",
            "extend-select = ['I']",
            "exclude = ['.venv']",
            "include = ['src/**/*.py']",
        ),
        id="other-ruff-keys",
    ),
    pytest.param(
        text("[tool.ruff.lint]", "select = ['E', 'F']", "extend-select = ['I']", "fixable = ['ALL']"), id="lint-select"
    ),
    pytest.param(text("[tool.ruff.lint.isort]", "known-first-party = ['swatter']"), id="isort-table"),
    pytest.param(text("[tool.ruff.format]", "quote-style = 'double'"), id="format-table"),
    pytest.param(text("[tool.mypy]", "strict = true", "python_version = '3.12'"), id="mypy-without-overrides"),
    pytest.param(text("[tool.other]", "ignore = ['x']", "per-file-ignores = 1"), id="ignore-under-another-tool"),
    pytest.param(text("[[tool.other.overrides]]", "module = 'x'"), id="overrides-of-another-tool"),
    pytest.param(text("[tool.other.ruff]", "ignore = ['E501']"), id="ruff-named-table-of-another-tool"),
    pytest.param(
        text("[project]", "name = 'x'", "description = 'ignore per-file-ignores'"),
        id="ignore-words-in-a-value",
    ),
    pytest.param(text("[tool.pytest.ini_options]", "addopts = '--strict-markers'"), id="pytest-options"),
    pytest.param(
        text("[tool.ruff]", "line-length = 120", "", "[tool.other]", "ignore = ['x']"),
        id="ignore-after-ruff-table-ended",
    ),
]


@pytest.mark.unit
@pytest.mark.parametrize("path,source,expected", PYPROJECT_HITS)
def test_lint_exemption_in_pyproject_is_found(tmp_repo, write, path, source, expected):
    write(tmp_repo, path, source)
    assert scan(tmp_repo) == expected


@pytest.mark.unit
@pytest.mark.parametrize("source", PYPROJECT_MISSES)
def test_pyproject_without_exemptions_is_clean(tmp_repo, write, source):
    write(tmp_repo, "pyproject.toml", source)
    assert scan(tmp_repo) == []


@pytest.mark.unit
@pytest.mark.parametrize("path", ["tools/pyproject.toml", "tests/pyproject.toml", "src/swatter/pyproject.toml"])
def test_pyproject_outside_the_root_is_not_scanned(tmp_repo, write, path):
    write(tmp_repo, path, text("[tool.ruff]", "ignore = ['E501']"))
    assert scan(tmp_repo) == []


WALL_PATHS = ["src/swatter/mod.py", "src/swatter/eval/runner.py", "src/swatter/sim/world.py"]

WALL_HITS = [
    lines_of("time-time", text("import time", "", "", "def f():", "    return time.time()"), 5),
    lines_of("time-perf-counter", text("import time", "", "", "def f():", "    return time.perf_counter()"), 5),
    lines_of("time-module-aliased", text("import time as clock", "", "x = clock.time()"), 3),
    lines_of("perf-counter-on-aliased-module", text("import time as clock", "", "x = clock.perf_counter()"), 3),
    lines_of("datetime-class-now", text("from datetime import datetime", "", "x = datetime.now()"), 3),
    lines_of(
        "datetime-class-now-with-argument", text("from datetime import datetime", "", "x = datetime.now(None)"), 3
    ),
    lines_of("datetime-module-attribute", text("import datetime", "", "x = datetime.datetime.now()"), 3),
    lines_of("datetime-module-aliased", text("import datetime as dt", "", "x = dt.datetime.now()"), 3),
    lines_of("datetime-class-aliased", text("from datetime import datetime as moment", "", "x = moment.now()"), 3),
    lines_of("reference-without-call", text("import time", "", "clock = time.time"), 3),
    lines_of("call-inside-list", text("import time", "", "x = [time.time(), 1]"), 3),
    lines_of("two-calls-on-two-lines", text("import time", "", "a = time.time()", "b = time.perf_counter()"), 3, 4),
]

WALL_VARIANTS = [
    loose(
        "perf-counter-from-import",
        SRC,
        text("from time import perf_counter", "", "", "def f():", "    return perf_counter()"),
        5,
        "wall-clock",
    ),
    loose("time-from-import", SRC, text("from time import time", "", "x = time()"), 3, "wall-clock"),
    loose(
        "perf-counter-from-import-aliased",
        SRC,
        text("from time import perf_counter as pc", "", "x = pc()"),
        3,
        "wall-clock",
    ),
    loose("time-from-import-aliased", SRC, text("from time import time as now", "", "x = now()"), 3, "wall-clock"),
]

WALL_MISSES = [
    pytest.param(text("import time", "", "time.sleep(1)"), id="sleep"),
    pytest.param(text("from time import sleep", "", "sleep(1)"), id="sleep-from-import"),
    pytest.param(text("import datetime", "", "d = datetime.timedelta(seconds=1)"), id="timedelta"),
    pytest.param(text("from datetime import datetime", "", "d = datetime(2020, 1, 1)"), id="fixed-datetime"),
    pytest.param(text("from datetime import datetime", "", "d = datetime.fromtimestamp(0)"), id="from-timestamp"),
    pytest.param(text("x = 'time.time()'", "y = 'datetime.now()'"), id="names-in-strings"),
]

WALL_SOURCES = [
    pytest.param(text("import time", "", "x = time.time()"), id="time-time"),
    pytest.param(text("import time", "", "x = time.perf_counter()"), id="perf-counter"),
    pytest.param(text("from datetime import datetime", "", "x = datetime.now()"), id="datetime-now"),
]

OUTSIDE_WALL_PATHS = [
    "tests/test_x.py",
    "experiments/exp_x.py",
    "tools/tool_x.py",
    "src/other/mod.py",
    "src/swatter_tools/mod.py",
]


@pytest.mark.unit
@pytest.mark.parametrize("path", WALL_PATHS)
@pytest.mark.parametrize("source,lines", WALL_HITS)
def test_wall_clock_is_found(tmp_repo, write, path, source, lines):
    write(tmp_repo, path, source)
    assert scan(tmp_repo) == [Finding(path, line, "wall-clock") for line in lines]


@pytest.mark.unit
@pytest.mark.parametrize("path,source,line,rule", WALL_VARIANTS)
def test_wall_clock_from_import_variant_is_found_on_its_use_line(tmp_repo, write, path, source, line, rule):
    write(tmp_repo, path, source)
    result = scan(tmp_repo)
    assert Finding(path, line, rule) in result
    assert {f.rule for f in result} == {rule}
    assert {f.path for f in result} == {path}


@pytest.mark.unit
@pytest.mark.parametrize("source", WALL_MISSES)
def test_wall_clock_near_miss_is_not_found(tmp_repo, write, source):
    write(tmp_repo, SRC, source)
    assert scan(tmp_repo) == []


@pytest.mark.unit
@pytest.mark.parametrize("path", OUTSIDE_WALL_PATHS)
@pytest.mark.parametrize("source", WALL_SOURCES)
def test_wall_clock_outside_the_swatter_package_is_not_found(tmp_repo, write, path, source):
    write(tmp_repo, path, source)
    assert scan(tmp_repo) == []


AWARE_PATHS = ["src/swatter/mod.py", "src/swatter/eval/runner.py", "src/other/mod.py", "src/mod.py"]

AWARE_HITS = [
    lines_of("import-pytest", text("import pytest"), 1),
    lines_of("from-pytest-import", text("from pytest import fixture"), 1),
    lines_of("import-pytest-aliased", text("import pytest as pt"), 1),
    lines_of("import-pytest-among-others", text("import os, pytest"), 1),
    lines_of("import-pytest-inside-function", text("def f():", "    import pytest"), 2),
    lines_of("environment-variable-name", text("import os", "", "x = os.environ.get('PYTEST_CURRENT_TEST')"), 3),
    lines_of("environment-variable-name-alone", text("x = 'PYTEST_CURRENT_TEST'"), 1),
    lines_of("sys-modules-subscript", text("import sys", "", "x = sys.modules['pytest']"), 3),
    lines_of("sys-modules-membership", text("import sys", "", "if 'pytest' in sys.modules:", "    pass"), 3),
]

AWARE_MISSES = [
    pytest.param(text("import pytestlike"), id="module-with-pytest-prefix"),
    pytest.param(text("import mypytest"), id="module-with-pytest-suffix"),
    pytest.param(text("from pytest_helpers import x"), id="package-with-pytest-prefix"),
    pytest.param(text("import sys", "", "x = sys.modules['numpy']"), id="sys-modules-other-module"),
    pytest.param(text("import os", "", "x = os.environ.get('PYTEST_ADDOPTS')"), id="other-environment-variable"),
]

OUTSIDE_AWARE_PATHS = ["tests/test_x.py", "tools/tool_x.py", "experiments/exp_x.py"]

AWARE_SOURCES = [
    pytest.param(text("import pytest"), id="import"),
    pytest.param(text("import os", "", "x = os.environ.get('PYTEST_CURRENT_TEST')"), id="environment"),
    pytest.param(text("import sys", "", "x = sys.modules['pytest']"), id="sys-modules"),
]


@pytest.mark.unit
@pytest.mark.parametrize("path", AWARE_PATHS)
@pytest.mark.parametrize("source,lines", AWARE_HITS)
def test_test_aware_source_is_found(tmp_repo, write, path, source, lines):
    write(tmp_repo, path, source)
    assert scan(tmp_repo) == [Finding(path, line, "test-aware-source") for line in lines]


@pytest.mark.unit
@pytest.mark.parametrize("source", AWARE_MISSES)
def test_test_aware_source_near_miss_is_not_found(tmp_repo, write, source):
    write(tmp_repo, SRC, source)
    assert scan(tmp_repo) == []


@pytest.mark.unit
@pytest.mark.parametrize("path", OUTSIDE_AWARE_PATHS)
@pytest.mark.parametrize("source", AWARE_SOURCES)
def test_test_aware_code_outside_src_is_not_found(tmp_repo, write, path, source):
    write(tmp_repo, path, source)
    assert scan(tmp_repo) == []


RANDOM_PATH = "src/swatter/sim/noise.py"
NUMPY_HEAD = ("import numpy as np", "")

RANDOM_HITS = [
    lines_of("import-random", text("import random"), 1),
    lines_of("import-random-aliased", text("import random as rnd"), 1),
    lines_of("from-random-import", text("from random import choice"), 1),
    lines_of("from-random-import-star", text("from random import *"), 1),
    lines_of("import-random-among-others", text("import os, random"), 1),
    lines_of("import-random-inside-function", text("def f():", "    import random", "    return 1"), 2),
    lines_of("numpy-random-default-rng", text(*NUMPY_HEAD, "rng = np.random.default_rng(0)"), 3),
    lines_of("numpy-random-function", text(*NUMPY_HEAD, "x = np.random.rand(3)"), 3),
    lines_of("numpy-random-on-unaliased-module", text("import numpy", "", "x = numpy.random.rand(3)"), 3),
    lines_of("numpy-random-state", text(*NUMPY_HEAD, "rs = np.random.RandomState(0)"), 3),
    lines_of("numpy-random-attribute-alone", text(*NUMPY_HEAD, "state = np.random"), 3),
    lines_of("numpy-random-inside-function", text(*NUMPY_HEAD, "def f():", "    return np.random.default_rng(1)"), 4),
    lines_of("from-numpy-import-random", text("from numpy import random"), 1),
    lines_of("from-numpy-import-random-aliased", text("from numpy import random as nr"), 1),
    lines_of("from-numpy-random-import-default-rng", text("from numpy.random import default_rng"), 1),
    lines_of("from-numpy-random-import-random-state", text("from numpy.random import RandomState"), 1),
    lines_of("bare-default-rng-name", text("rng = default_rng(0)"), 1),
    lines_of("bare-random-state-name", text("rs = RandomState(0)"), 1),
]

RANDOM_PATHS_THAT_ARE_NOT_EXEMPT = [
    "src/swatter/mod.py",
    "src/swatter/seeds.py",
    "src/swatter/stats.py",
    "src/swatter/eval/runner.py",
    "src/swatter/eval/seeds_extra.py",
    "src/swatter/eval/stats_extra.py",
    "src/swatter/eval/sub/seeds.py",
    "src/swatter/eval/sub/stats.py",
]

RANDOM_EXEMPT_PATHS = ["src/swatter/eval/seeds.py", "src/swatter/eval/stats.py"]

RANDOM_SOURCES = [
    pytest.param(text("import random"), id="import-random"),
    pytest.param(text("from random import choice"), id="from-random-import"),
    pytest.param(text(*NUMPY_HEAD, "rng = np.random.default_rng(0)"), id="numpy-default-rng"),
    pytest.param(text(*NUMPY_HEAD, "rs = np.random.RandomState(0)"), id="numpy-random-state"),
    pytest.param(text("from numpy import random"), id="from-numpy-import-random"),
    pytest.param(text("from numpy.random import default_rng"), id="from-numpy-random-import"),
]

RANDOM_OUTSIDE_PATHS = ["tests/test_x.py", "tools/tool_x.py", "experiments/exp_x.py", "src/other/mod.py"]

RANDOM_MISSES = [
    pytest.param(text("random = [1, 2]", "x = random[0]"), id="local-variable-named-random"),
    pytest.param(text("def f(random):", "    return random.choice([1, 2])"), id="parameter-named-random"),
    pytest.param(text("def f(rng):", "    return rng.random()"), id="random-method-of-a-passed-generator"),
    pytest.param(
        text(*NUMPY_HEAD, "def f(rng):", "    return rng.random()"), id="numpy-imported-but-random-on-other-name"
    ),
    pytest.param(text(*NUMPY_HEAD, "x = np.zeros(3)"), id="numpy-other-attribute"),
    pytest.param(text(*NUMPY_HEAD, "x = np.linalg.norm([1.0])"), id="numpy-linalg"),
    pytest.param(
        text("from swatter.eval.seeds import stream_rng", "", "rng = stream_rng(1)"),
        id="seeded-stream-from-the-seeds-module",
    ),
    pytest.param(text("x = 'random'", "y = 'default_rng'"), id="names-in-strings"),
    pytest.param(text("import randomizer"), id="module-with-random-prefix"),
    pytest.param(text("import random_utils"), id="module-with-random-underscore-prefix"),
]


@pytest.mark.unit
@pytest.mark.parametrize("source,lines", RANDOM_HITS)
def test_unseeded_randomness_is_found(tmp_repo, write, source, lines):
    write(tmp_repo, RANDOM_PATH, source)
    assert scan(tmp_repo) == [Finding(RANDOM_PATH, line, "unseeded-randomness") for line in lines]


@pytest.mark.unit
@pytest.mark.parametrize("path", RANDOM_PATHS_THAT_ARE_NOT_EXEMPT)
def test_unseeded_randomness_is_found_in_every_file_except_the_two_exempt_ones(tmp_repo, write, path):
    write(tmp_repo, path, text("import random"))
    assert scan(tmp_repo) == [Finding(path, 1, "unseeded-randomness")]


@pytest.mark.unit
@pytest.mark.parametrize("path", RANDOM_EXEMPT_PATHS)
@pytest.mark.parametrize("source", RANDOM_SOURCES)
def test_unseeded_randomness_is_allowed_in_the_two_exempt_files(tmp_repo, write, path, source):
    write(tmp_repo, path, source)
    assert scan(tmp_repo) == []


@pytest.mark.unit
@pytest.mark.parametrize("path", RANDOM_OUTSIDE_PATHS)
@pytest.mark.parametrize("source", RANDOM_SOURCES)
def test_unseeded_randomness_outside_the_swatter_package_is_not_found(tmp_repo, write, path, source):
    write(tmp_repo, path, source)
    assert scan(tmp_repo) == []


@pytest.mark.unit
@pytest.mark.parametrize("source", RANDOM_MISSES)
def test_unseeded_randomness_near_miss_is_not_found(tmp_repo, write, source):
    write(tmp_repo, RANDOM_PATH, source)
    assert scan(tmp_repo) == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "source",
    [
        pytest.param("def (:\n", id="broken-definition"),
        pytest.param("x = = 1\n", id="double-equals-sign"),
        pytest.param("x = (\n", id="unclosed-bracket"),
        pytest.param("if True:\nx = 1\n", id="missing-indent"),
        pytest.param("if True:\n        a = 1\n\tb = 2\n", id="inconsistent-tabs"),
        pytest.param("x = 1  # why\ndef (:\n", id="comment-and-syntax-error"),
        pytest.param("import random\ndef (:\n", id="offence-and-syntax-error"),
        pytest.param(b"x = '\xff'\n", id="not-utf8"),
    ],
)
def test_unparseable_file_gives_exactly_one_finding_at_line_one(tmp_repo, write, source):
    write(tmp_repo, SRC, source)
    assert scan(tmp_repo) == [Finding(SRC, 1, "unparseable")]


@pytest.mark.unit
@pytest.mark.parametrize("path", FOLDERS)
def test_unparseable_file_is_found_in_every_scanned_folder(tmp_repo, write, path):
    write(tmp_repo, path, "def (:\n")
    assert scan(tmp_repo) == [Finding(path, 1, "unparseable")]


@pytest.mark.unit
def test_unparseable_file_does_not_stop_the_scan_of_other_files(tmp_repo, write):
    write(tmp_repo, "tests/test_x.py", text("x = 1  # why"))
    write(tmp_repo, "src/swatter/b.py", text("import random"))
    write(tmp_repo, "src/swatter/a.py", "def (:\n")
    write(tmp_repo, "tools/tool_x.py", "x = = 1\n")
    assert scan(tmp_repo) == [
        Finding("src/swatter/a.py", 1, "unparseable"),
        Finding("src/swatter/b.py", 1, "unseeded-randomness"),
        Finding("tests/test_x.py", 1, "comment"),
        Finding("tools/tool_x.py", 1, "unparseable"),
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    "path",
    [
        "tests/__pycache__/junk.py",
        "tests/sub/__pycache__/junk.py",
        "src/swatter/__pycache__/junk.py",
        "tools/__pycache__/junk.py",
        "experiments/__pycache__/junk.py",
    ],
)
def test_pycache_folders_are_skipped(tmp_repo, write, path):
    write(tmp_repo, path, "def (:\n")
    assert scan(tmp_repo) == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "path",
    [
        "tests/notes.txt",
        "tests/data.json",
        "src/swatter/data.json",
        "src/swatter/readme.md",
        "tools/readme.md",
        "tools/run.sh",
        "experiments/results.csv",
        "tests/test_a.pyc",
    ],
)
def test_non_python_files_are_not_scanned(tmp_repo, write, path):
    write(tmp_repo, path, text("import random  # noqa", "def (:", "@pytest.mark.skip"))
    assert scan(tmp_repo) == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "path",
    ["docs/example.py", "scratch.py", "build/lib/mod.py", ".venv/lib/mod.py", "other/mod.py", "tools_extra/mod.py"],
)
def test_python_files_outside_the_four_folders_are_not_scanned(tmp_repo, write, path):
    write(tmp_repo, path, text("import random  # noqa", "import pytest", "def (:"))
    assert scan(tmp_repo) == []


@pytest.mark.unit
@pytest.mark.parametrize("path", ["tools/sub/deep.py", "experiments/sub/deep.py", "tests/sub/deep/deeper.py"])
def test_nested_python_files_are_scanned(tmp_repo, write, path):
    write(tmp_repo, path, text("x = 1  # why"))
    assert scan(tmp_repo) == [Finding(path, 1, "comment")]


@pytest.mark.unit
def test_empty_python_file_is_clean(tmp_repo, write):
    write(tmp_repo, "src/swatter/empty.py", b"")
    assert scan(tmp_repo) == []


@pytest.mark.unit
def test_findings_are_sorted_by_path_then_line_then_rule(tmp_repo, write):
    write(tmp_repo, "tests/test_b.py", text(*SKIP_HEAD, "@pytest.mark.skip", "def test_b():", "    assert True  # why"))
    write(tmp_repo, "tests/test_a.py", text("x = 1  # c"))
    write(tmp_repo, "src/swatter/core.py", text("import random", "import pytest"))
    write(tmp_repo, "experiments/run.py", text("x = 1  # c"))
    write(tmp_repo, "pyproject.toml", text("[tool.ruff]", "ignore = ['E501']"))
    result = scan(tmp_repo)
    assert result == [
        Finding("experiments/run.py", 1, "comment"),
        Finding("pyproject.toml", 2, "lint-exemption"),
        Finding("src/swatter/core.py", 1, "unseeded-randomness"),
        Finding("src/swatter/core.py", 2, "test-aware-source"),
        Finding("tests/test_a.py", 1, "comment"),
        Finding("tests/test_b.py", 4, "skipped-test"),
        Finding("tests/test_b.py", 6, "comment"),
    ]
    assert result == sorted(result, key=lambda f: (f.path, f.line, f.rule))


@pytest.mark.unit
def test_findings_are_sorted_by_line_numerically(tmp_repo, write):
    source = "x = 1\ny = 2  # c\n" + "z = 3\n" * 7 + "w = 4  # c\n"
    write(tmp_repo, TEST, source)
    assert scan(tmp_repo) == [Finding(TEST, 2, "comment"), Finding(TEST, 10, "comment")]


@pytest.mark.unit
def test_paths_are_sorted_as_strings(tmp_repo, write):
    write(tmp_repo, "tests/a/x.py", text("x = 1  # c"))
    write(tmp_repo, "tests/a-b/x.py", text("x = 1  # c"))
    assert scan(tmp_repo) == [Finding("tests/a-b/x.py", 1, "comment"), Finding("tests/a/x.py", 1, "comment")]


@pytest.mark.unit
@pytest.mark.parametrize(
    "path,source,expected",
    [
        case(
            "two-rules-in-an-import",
            SRC,
            text("import random, pytest"),
            (1, "test-aware-source"),
            (1, "unseeded-randomness"),
        ),
        case(
            "lint-exemption-and-randomness",
            SRC,
            text("import random  # noqa"),
            (1, "lint-exemption"),
            (1, "unseeded-randomness"),
        ),
        case(
            "comment-and-skipped-test",
            TEST,
            text(*SKIP_HEAD, "@pytest.mark.skip  # why", "def test_a():", "    assert True"),
            (4, "comment"),
            (4, "skipped-test"),
        ),
        case(
            "comment-and-swallowed-exception",
            SRC,
            text("try:", "    x = 1", "except ValueError: pass  # why"),
            (3, "comment"),
            (3, "swallowed-exception"),
        ),
        case(
            "lint-exemption-and-wall-clock",
            SRC,
            text("import time", "", "x = time.time()  # type: ignore"),
            (3, "lint-exemption"),
            (3, "wall-clock"),
        ),
    ],
)
def test_two_different_offences_on_one_line_are_both_reported_sorted_by_rule(tmp_repo, write, path, source, expected):
    write(tmp_repo, path, source)
    assert scan(tmp_repo) == expected
