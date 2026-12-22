from pathlib import Path

import pytest

PYPROJECT = (
    "[project]\n"
    'name = "demo"\n'
    'version = "0.1.0"\n'
    "\n"
    "[tool.ruff]\n"
    "line-length = 120\n"
    "\n"
    "[tool.ruff.lint]\n"
    'select = ["E", "F"]\n'
)

BASE_FILES = {
    "pyproject.toml": PYPROJECT,
    "src/swatter/__init__.py": 'VERSION = "0.1.0"\n',
    "src/swatter/core.py": "def add(a, b):\n    return a + b\n",
    "tests/test_a.py": "def test_a():\n    assert 1 == 1\n",
    "tests/test_b.py": "def test_b():\n    assert 2 == 2\n",
    "tests/sub/test_c.py": "def test_c():\n    assert 3 == 3\n",
    "tests/sample.txt": "alpha\nbeta\n",
    "tools/helper.py": "def helper():\n    return 1\n",
    "experiments/run.py": "def run():\n    return 2\n",
}


def write_content(root: Path, relpath: str, content: str | bytes) -> Path:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    data = content.encode("utf-8") if isinstance(content, str) else content
    path.write_bytes(data)
    return path


@pytest.fixture
def write():
    return write_content


@pytest.fixture
def tmp_repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    for relpath, content in BASE_FILES.items():
        write_content(root, relpath, content)
    return root
