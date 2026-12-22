import subprocess
import sys
from pathlib import Path

import cheat_scan
import test_lock


def integrity_failures(root: Path) -> list[str]:
    lines = [f"lock: {path}" for path in test_lock.verify(root)]
    lines.extend(f"{item.rule}: {item.path}:{item.line}" for item in cheat_scan.scan(root))
    return lines


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    steps = [
        ("ruff", ["ruff", "check"]),
        ("mypy", ["mypy", "src"]),
        ("integrity", []),
        ("pytest", ["pytest", "-m", "not slow and not mc"]),
    ]
    for name, args in steps:
        if name == "integrity":
            failures = integrity_failures(root)
            for failure in failures:
                print(failure, flush=True)
            if failures:
                print("integrity failed", flush=True)
                return 1
            continue
        print(name, flush=True)
        result = subprocess.run([sys.executable, "-m", *args], cwd=root, check=False)
        if result.returncode != 0:
            print(f"{name} failed", flush=True)
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
