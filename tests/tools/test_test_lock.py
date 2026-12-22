import hashlib
import json
import os

import pytest
import test_lock

LOCK = "tests/LOCK.json"
LOCKED = [
    "pyproject.toml",
    "tests/sample.txt",
    "tests/sub/test_c.py",
    "tests/test_a.py",
    "tests/test_b.py",
    "tools/helper.py",
]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def read_lock(root):
    return json.loads((root / LOCK).read_text(encoding="utf-8"))


def write_lock(root, data):
    (root / LOCK).write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def rewrite_keeping_mtime(path, data):
    stat = path.stat()
    path.write_bytes(data)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


@pytest.mark.unit
def test_untouched_tree_verifies_clean(tmp_repo):
    test_lock.update(tmp_repo)
    assert test_lock.verify(tmp_repo) == []


@pytest.mark.unit
def test_update_returns_none(tmp_repo):
    assert test_lock.update(tmp_repo) is None


@pytest.mark.unit
@pytest.mark.parametrize("relpath", LOCKED)
def test_changed_locked_file_is_reported(tmp_repo, relpath):
    test_lock.update(tmp_repo)
    path = tmp_repo / relpath
    path.write_bytes(path.read_bytes() + b"changed")
    assert test_lock.verify(tmp_repo) == [relpath]


@pytest.mark.unit
@pytest.mark.parametrize("relpath", LOCKED)
def test_deleted_locked_file_is_reported(tmp_repo, relpath):
    test_lock.update(tmp_repo)
    (tmp_repo / relpath).unlink()
    assert test_lock.verify(tmp_repo) == [relpath]


@pytest.mark.unit
@pytest.mark.parametrize(
    "relpath",
    [
        "tests/test_new.py",
        "tests/sub/test_new.py",
        "tests/sub/deep/test_new.py",
        "tests/new.json",
        "tests/conftest.py",
        "tests/empty.txt",
        "tests/data/blob.bin",
        "tools/new_tool.py",
    ],
)
def test_new_file_inside_the_locked_set_is_reported(tmp_repo, write, relpath):
    test_lock.update(tmp_repo)
    write(tmp_repo, relpath, b"")
    assert test_lock.verify(tmp_repo) == [relpath]


@pytest.mark.unit
def test_new_file_with_content_is_reported(tmp_repo, write):
    test_lock.update(tmp_repo)
    write(tmp_repo, "tests/test_new.py", "def test_new():\n    assert True\n")
    assert test_lock.verify(tmp_repo) == ["tests/test_new.py"]


@pytest.mark.unit
def test_changed_deleted_and_new_files_are_reported_together_sorted(tmp_repo, write):
    test_lock.update(tmp_repo)
    write(tmp_repo, "tools/helper.py", "def helper():\n    return 99\n")
    (tmp_repo / "tests/test_b.py").unlink()
    write(tmp_repo, "tests/sub/test_new.py", "def test_new():\n    assert True\n")
    write(tmp_repo, "pyproject.toml", "[project]\nname = 'other'\n")
    assert test_lock.verify(tmp_repo) == [
        "pyproject.toml",
        "tests/sub/test_new.py",
        "tests/test_b.py",
        "tools/helper.py",
    ]


@pytest.mark.unit
def test_changed_and_deleted_files_are_reported_together(tmp_repo):
    test_lock.update(tmp_repo)
    (tmp_repo / "tests/test_a.py").write_bytes(b"def test_a():\n    assert 2 == 2\n")
    (tmp_repo / "tests/test_b.py").unlink()
    assert test_lock.verify(tmp_repo) == ["tests/test_a.py", "tests/test_b.py"]


@pytest.mark.unit
def test_renamed_file_is_reported_under_both_names(tmp_repo):
    test_lock.update(tmp_repo)
    (tmp_repo / "tests/test_a.py").rename(tmp_repo / "tests/test_z.py")
    assert test_lock.verify(tmp_repo) == ["tests/test_a.py", "tests/test_z.py"]


@pytest.mark.unit
def test_every_changed_file_is_reported_in_sorted_order(tmp_repo):
    test_lock.update(tmp_repo)
    for relpath in reversed(LOCKED):
        path = tmp_repo / relpath
        path.write_bytes(path.read_bytes() + b"x")
    assert test_lock.verify(tmp_repo) == LOCKED


@pytest.mark.unit
def test_new_files_are_reported_in_sorted_order(tmp_repo, write):
    test_lock.update(tmp_repo)
    write(tmp_repo, "tools/b_new.py", "")
    write(tmp_repo, "tests/z_new.py", "")
    write(tmp_repo, "tests/a_new.py", "")
    assert test_lock.verify(tmp_repo) == ["tests/a_new.py", "tests/z_new.py", "tools/b_new.py"]


@pytest.mark.unit
def test_paths_are_sorted_as_strings(tmp_repo, write):
    write(tmp_repo, "tests/a/x.txt", "one")
    write(tmp_repo, "tests/a-b/x.txt", "two")
    test_lock.update(tmp_repo)
    write(tmp_repo, "tests/a/x.txt", "three")
    write(tmp_repo, "tests/a-b/x.txt", "four")
    assert test_lock.verify(tmp_repo) == ["tests/a-b/x.txt", "tests/a/x.txt"]


@pytest.mark.unit
def test_reported_paths_use_forward_slashes(tmp_repo):
    test_lock.update(tmp_repo)
    (tmp_repo / "tests/sub/test_c.py").unlink()
    result = test_lock.verify(tmp_repo)
    assert result == ["tests/sub/test_c.py"]
    assert all("\\" not in path for path in result)


@pytest.mark.unit
@pytest.mark.parametrize(
    "relpath",
    [
        "src/swatter/new.py",
        "src/swatter/sub/deeper/new.py",
        "experiments/new.py",
        "experiments/data.csv",
        "docs/notes.md",
        "README.md",
        "tests/__pycache__/test_a.cpython-312.pyc",
        "tests/__pycache__/junk.py",
        "tests/sub/__pycache__/test_c.cpython-312.pyc",
        "tests/sub/__pycache__/junk.py",
        "tools/notes.txt",
        "tools/data.json",
        "tools/sub/inner.py",
        "tools/sub/deeper/inner.py",
    ],
)
def test_new_file_outside_the_locked_set_is_not_reported(tmp_repo, write, relpath):
    test_lock.update(tmp_repo)
    write(tmp_repo, relpath, "anything\n")
    assert test_lock.verify(tmp_repo) == []


@pytest.mark.unit
@pytest.mark.parametrize("relpath", ["src/swatter/core.py", "src/swatter/__init__.py", "experiments/run.py"])
def test_changed_file_outside_the_locked_set_is_not_reported(tmp_repo, relpath):
    test_lock.update(tmp_repo)
    path = tmp_repo / relpath
    path.write_bytes(path.read_bytes() + b"x = 1\n")
    assert test_lock.verify(tmp_repo) == []


@pytest.mark.unit
@pytest.mark.parametrize("relpath", ["src/swatter/core.py", "experiments/run.py"])
def test_deleted_file_outside_the_locked_set_is_not_reported(tmp_repo, relpath):
    test_lock.update(tmp_repo)
    (tmp_repo / relpath).unlink()
    assert test_lock.verify(tmp_repo) == []


@pytest.mark.unit
def test_changed_pycache_file_under_tests_is_not_reported(tmp_repo, write):
    write(tmp_repo, "tests/__pycache__/test_a.cpython-312.pyc", b"one")
    test_lock.update(tmp_repo)
    write(tmp_repo, "tests/__pycache__/test_a.cpython-312.pyc", b"two")
    assert test_lock.verify(tmp_repo) == []


@pytest.mark.unit
def test_lock_records_exactly_the_locked_set(tmp_repo, write):
    write(tmp_repo, "src/swatter/new.py", "x = 1\n")
    write(tmp_repo, "experiments/data.csv", "a,b\n")
    write(tmp_repo, "docs/notes.md", "notes\n")
    write(tmp_repo, "tests/__pycache__/a.cpython-312.pyc", b"x")
    write(tmp_repo, "tests/__pycache__/junk.py", "x = 1\n")
    write(tmp_repo, "tests/sub/__pycache__/b.cpython-312.pyc", b"x")
    write(tmp_repo, "tools/notes.txt", "notes\n")
    write(tmp_repo, "tools/sub/inner.py", "x = 1\n")
    test_lock.update(tmp_repo)
    assert list(read_lock(tmp_repo)["files"]) == LOCKED


@pytest.mark.unit
def test_lock_file_does_not_lock_itself(tmp_repo):
    test_lock.update(tmp_repo)
    test_lock.update(tmp_repo)
    assert LOCK not in read_lock(tmp_repo)["files"]
    assert test_lock.verify(tmp_repo) == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "relpath,old,new",
    [
        pytest.param("tests/test_a.py", b"1 == 1", b"1 == 2", id="same-size-digit-flip"),
        pytest.param("tests/test_a.py", b"def test_a", b"def test_b", id="same-size-name-change"),
        pytest.param("tests/sample.txt", b"beta", b"beat", id="swapped-adjacent-bytes"),
        pytest.param("tests/sample.txt", b"alpha", b"Alpha", id="case-flip-of-one-byte"),
        pytest.param("pyproject.toml", b"120", b"121", id="same-size-config-value"),
        pytest.param("tools/helper.py", b"return 1", b"return 2", id="same-size-tool-change"),
    ],
)
def test_change_that_keeps_size_and_mtime_is_detected(tmp_repo, relpath, old, new):
    test_lock.update(tmp_repo)
    path = tmp_repo / relpath
    data = path.read_bytes()
    assert old in data and len(old) == len(new)
    rewrite_keeping_mtime(path, data.replace(old, new, 1))
    assert test_lock.verify(tmp_repo) == [relpath]


@pytest.mark.unit
def test_change_of_line_ending_only_is_detected(tmp_repo):
    test_lock.update(tmp_repo)
    path = tmp_repo / "tests/test_a.py"
    rewrite_keeping_mtime(path, path.read_bytes().replace(b"\n", b"\r\n"))
    assert test_lock.verify(tmp_repo) == ["tests/test_a.py"]


@pytest.mark.unit
def test_change_from_crlf_to_lf_only_is_detected(tmp_repo, write):
    write(tmp_repo, "tests/test_crlf.py", b"def test_x():\r\n    assert True\r\n")
    test_lock.update(tmp_repo)
    write(tmp_repo, "tests/test_crlf.py", b"def test_x():\n    assert True\n")
    assert test_lock.verify(tmp_repo) == ["tests/test_crlf.py"]


@pytest.mark.unit
def test_removed_final_newline_is_detected(tmp_repo):
    test_lock.update(tmp_repo)
    path = tmp_repo / "tests/test_a.py"
    path.write_bytes(path.read_bytes().rstrip(b"\n"))
    assert test_lock.verify(tmp_repo) == ["tests/test_a.py"]


@pytest.mark.unit
def test_added_trailing_space_is_detected(tmp_repo):
    test_lock.update(tmp_repo)
    path = tmp_repo / "tests/test_a.py"
    path.write_bytes(path.read_bytes().replace(b"1\n", b"1 \n", 1))
    assert test_lock.verify(tmp_repo) == ["tests/test_a.py"]


@pytest.mark.unit
def test_flipped_single_bit_is_detected(tmp_repo):
    test_lock.update(tmp_repo)
    path = tmp_repo / "tools/helper.py"
    data = path.read_bytes()
    rewrite_keeping_mtime(path, bytes([data[0] ^ 1]) + data[1:])
    assert test_lock.verify(tmp_repo) == ["tools/helper.py"]


@pytest.mark.unit
def test_file_restored_to_original_bytes_verifies_clean(tmp_repo):
    test_lock.update(tmp_repo)
    path = tmp_repo / "tests/test_a.py"
    original = path.read_bytes()
    path.write_bytes(b"changed")
    path.write_bytes(original)
    assert test_lock.verify(tmp_repo) == []


@pytest.mark.unit
def test_hash_is_over_raw_bytes_not_normalised_text(tmp_repo, write):
    raw = b"one\r\ntwo\r\nthree\rfour\n"
    write(tmp_repo, "tests/crlf.txt", raw)
    test_lock.update(tmp_repo)
    assert read_lock(tmp_repo)["files"]["tests/crlf.txt"] == digest(raw)


@pytest.mark.unit
def test_binary_file_is_hashed_and_a_single_changed_byte_is_detected(tmp_repo, write):
    raw = b"\x00\xff\xfe\x80" + bytes(range(256)) + b"\r\n\r"
    write(tmp_repo, "tests/blob.bin", raw)
    test_lock.update(tmp_repo)
    assert read_lock(tmp_repo)["files"]["tests/blob.bin"] == digest(raw)
    assert test_lock.verify(tmp_repo) == []
    changed = bytearray(raw)
    changed[100] ^= 0x01
    write(tmp_repo, "tests/blob.bin", bytes(changed))
    assert test_lock.verify(tmp_repo) == ["tests/blob.bin"]


@pytest.mark.unit
def test_empty_file_is_locked_with_the_hash_of_nothing(tmp_repo, write):
    write(tmp_repo, "tests/empty.txt", b"")
    test_lock.update(tmp_repo)
    assert read_lock(tmp_repo)["files"]["tests/empty.txt"] == digest(b"")
    assert test_lock.verify(tmp_repo) == []


@pytest.mark.unit
def test_missing_lock_file_is_reported(tmp_repo):
    assert test_lock.verify(tmp_repo) == [LOCK]


@pytest.mark.unit
def test_deleted_lock_file_is_reported(tmp_repo):
    test_lock.update(tmp_repo)
    (tmp_repo / LOCK).unlink()
    assert test_lock.verify(tmp_repo) == [LOCK]


@pytest.mark.unit
@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"not json", id="plain-text"),
        pytest.param(b"", id="empty"),
        pytest.param(b"{", id="truncated"),
        pytest.param(b"\xff\xfe\x00", id="not-utf8"),
        pytest.param(b"null", id="null"),
        pytest.param(b"[]", id="list"),
        pytest.param(b"{}", id="empty-object"),
        pytest.param(b'{"version": 1}', id="no-files"),
        pytest.param(b'{"files": {}}', id="no-version"),
        pytest.param(b'{"version": 1, "files": []}', id="files-is-list"),
        pytest.param(b'{"version": 2, "files": {}}', id="unknown-version"),
        pytest.param(b'{"version": 1, "files": {"tests/test_a.py": 5}}', id="hash-is-not-a-string"),
    ],
)
def test_unreadable_lock_file_is_reported(tmp_repo, write, content):
    test_lock.update(tmp_repo)
    write(tmp_repo, LOCK, content)
    assert test_lock.verify(tmp_repo) == [LOCK]


@pytest.mark.unit
def test_valid_lock_with_no_entries_reports_every_locked_file_as_new(tmp_repo):
    write_lock(tmp_repo, {"version": 1, "files": {}})
    assert test_lock.verify(tmp_repo) == LOCKED


@pytest.mark.unit
def test_wrong_hash_in_the_lock_reports_that_file(tmp_repo):
    test_lock.update(tmp_repo)
    lock = read_lock(tmp_repo)
    lock["files"]["tests/test_b.py"] = digest(b"something else")
    write_lock(tmp_repo, lock)
    assert test_lock.verify(tmp_repo) == ["tests/test_b.py"]


@pytest.mark.unit
def test_lock_entry_for_a_file_that_does_not_exist_is_reported(tmp_repo):
    test_lock.update(tmp_repo)
    lock = read_lock(tmp_repo)
    lock["files"]["tests/test_ghost.py"] = digest(b"ghost")
    write_lock(tmp_repo, lock)
    assert test_lock.verify(tmp_repo) == ["tests/test_ghost.py"]


@pytest.mark.unit
def test_file_missing_from_the_lock_is_reported(tmp_repo):
    test_lock.update(tmp_repo)
    lock = read_lock(tmp_repo)
    del lock["files"]["tools/helper.py"]
    write_lock(tmp_repo, lock)
    assert test_lock.verify(tmp_repo) == ["tools/helper.py"]


@pytest.mark.unit
def test_lock_file_declares_version_one_and_files(tmp_repo):
    test_lock.update(tmp_repo)
    lock = read_lock(tmp_repo)
    assert set(lock) == {"version", "files"}
    assert lock["version"] == 1
    assert isinstance(lock["files"], dict)


@pytest.mark.unit
def test_lock_file_records_independently_computed_sha256_of_each_file(tmp_repo, write):
    write(tmp_repo, "tests/a/x.txt", "one")
    write(tmp_repo, "tests/a-b/x.txt", "two")
    test_lock.update(tmp_repo)
    files = read_lock(tmp_repo)["files"]
    assert files
    for relpath, recorded in files.items():
        assert recorded == digest((tmp_repo / relpath).read_bytes())
        assert len(recorded) == 64


@pytest.mark.unit
def test_lock_file_keys_are_sorted_in_the_file(tmp_repo, write):
    write(tmp_repo, "tests/a/x.txt", "one")
    write(tmp_repo, "tests/a-b/x.txt", "two")
    write(tmp_repo, "tests/Zeta.txt", "three")
    test_lock.update(tmp_repo)
    text = (tmp_repo / LOCK).read_text(encoding="utf-8")
    pairs = json.loads(text, object_pairs_hook=lambda items: items)
    files = next(value for key, value in pairs if key == "files")
    keys = [key for key, _ in files]
    assert keys == sorted(keys)
    assert len(keys) == len(LOCKED) + 3


@pytest.mark.unit
def test_lock_file_ends_with_a_newline(tmp_repo):
    test_lock.update(tmp_repo)
    assert (tmp_repo / LOCK).read_bytes().endswith(b"\n")


@pytest.mark.unit
def test_lock_file_paths_use_forward_slashes(tmp_repo):
    test_lock.update(tmp_repo)
    assert all("\\" not in path for path in read_lock(tmp_repo)["files"])


@pytest.mark.unit
def test_update_twice_gives_byte_identical_lock_files(tmp_repo):
    test_lock.update(tmp_repo)
    first = (tmp_repo / LOCK).read_bytes()
    test_lock.update(tmp_repo)
    assert (tmp_repo / LOCK).read_bytes() == first


@pytest.mark.unit
def test_update_on_two_identical_trees_gives_identical_lock_files(tmp_repo, tmp_path, write):
    other = tmp_path / "other"
    for relpath, data in snapshot(tmp_repo).items():
        write(other, relpath, data)
    test_lock.update(tmp_repo)
    test_lock.update(other)
    assert (tmp_repo / LOCK).read_bytes() == (other / LOCK).read_bytes()


@pytest.mark.unit
def test_update_accepts_a_changed_file(tmp_repo):
    test_lock.update(tmp_repo)
    (tmp_repo / "tests/test_a.py").write_bytes(b"def test_a():\n    assert 5 == 5\n")
    assert test_lock.verify(tmp_repo) == ["tests/test_a.py"]
    test_lock.update(tmp_repo)
    assert test_lock.verify(tmp_repo) == []


@pytest.mark.unit
def test_update_drops_a_deleted_file(tmp_repo):
    test_lock.update(tmp_repo)
    (tmp_repo / "tests/test_b.py").unlink()
    test_lock.update(tmp_repo)
    assert "tests/test_b.py" not in read_lock(tmp_repo)["files"]
    assert test_lock.verify(tmp_repo) == []


@pytest.mark.unit
def test_update_adds_a_new_file(tmp_repo, write):
    test_lock.update(tmp_repo)
    write(tmp_repo, "tests/test_new.py", "def test_new():\n    assert True\n")
    test_lock.update(tmp_repo)
    assert "tests/test_new.py" in read_lock(tmp_repo)["files"]
    assert test_lock.verify(tmp_repo) == []


@pytest.mark.unit
@pytest.mark.parametrize("broken", [b"not json", b"", b"[]"])
def test_update_replaces_an_unreadable_lock_file(tmp_repo, write, broken):
    write(tmp_repo, LOCK, broken)
    test_lock.update(tmp_repo)
    assert test_lock.verify(tmp_repo) == []
    assert list(read_lock(tmp_repo)["files"]) == LOCKED


@pytest.mark.unit
def test_update_does_not_modify_any_locked_file(tmp_repo, write):
    write(tmp_repo, "tests/blob.bin", b"\x00\x01\r\n")
    paths = [tmp_repo / relpath for relpath in [*LOCKED, "tests/blob.bin"]]
    for path in paths:
        os.utime(path, ns=(1_000_000_000_000_000_000, 1_000_000_000_000_000_000))
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in paths}
    test_lock.update(tmp_repo)
    test_lock.update(tmp_repo)
    after = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in paths}
    assert after == before


@pytest.mark.unit
def test_update_writes_only_the_lock_file(tmp_repo):
    before = snapshot(tmp_repo)
    test_lock.update(tmp_repo)
    after = snapshot(tmp_repo)
    assert set(after) == set(before) | {LOCK}
    assert {path: data for path, data in after.items() if path != LOCK} == before


@pytest.mark.unit
def test_verify_does_not_modify_the_tree(tmp_repo, write):
    test_lock.update(tmp_repo)
    (tmp_repo / "tests/test_a.py").write_bytes(b"changed")
    (tmp_repo / "tests/test_b.py").unlink()
    write(tmp_repo, "tests/test_new.py", "")
    before = snapshot(tmp_repo)
    test_lock.verify(tmp_repo)
    assert snapshot(tmp_repo) == before


@pytest.mark.unit
def test_verify_does_not_create_a_missing_lock_file(tmp_repo):
    test_lock.verify(tmp_repo)
    assert not (tmp_repo / LOCK).exists()
