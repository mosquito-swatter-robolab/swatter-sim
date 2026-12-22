import hashlib
import json
import sys
from pathlib import Path
from typing import cast


def _locked_paths(root: Path) -> list[str]:
    paths = []
    for folder in (root / "tests", root / "tools"):
        if not folder.exists():
            continue
        for path in folder.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            relative = path.relative_to(root).as_posix()
            if relative == "tests/LOCK.json":
                continue
            if _is_locked_path(root, path, relative):
                paths.append(relative)
    config = root / "pyproject.toml"
    if config.is_file():
        paths.append("pyproject.toml")
    return sorted(paths)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_locked_path(root: Path, path: Path, relative: str) -> bool:
    return relative.startswith("tests/") or (
        relative.startswith("tools/") and path.suffix == ".py" and path.parent == root / "tools"
    )


def _lock_data(root: Path) -> dict[str, object] | None:
    try:
        data = json.loads((root / "tests/LOCK.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("files"), dict):
        return None
    if any(not isinstance(path, str) or not isinstance(value, str) for path, value in data["files"].items()):
        return None
    return data


def verify(root: Path) -> list[str]:
    lock = _lock_data(root)
    if lock is None:
        return ["tests/LOCK.json"]
    recorded = cast(dict[str, str], lock["files"])
    actual_paths = _locked_paths(root)
    discrepancies = set(actual_paths).symmetric_difference(recorded)
    for relative in set(actual_paths).intersection(recorded):
        if _digest(root / relative) != recorded[relative]:
            discrepancies.add(relative)
    return sorted(discrepancies)


def update(root: Path) -> None:
    files = {relative: _digest(root / relative) for relative in _locked_paths(root)}
    target = root / "tests/LOCK.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"version": 1, "files": files}, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    if sys.argv[1:] == ["--update"]:
        update(root)
        return 0
    discrepancies = verify(root)
    for path in discrepancies:
        print(path)
    return int(bool(discrepancies))


if __name__ == "__main__":
    raise SystemExit(main())
