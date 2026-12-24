"""Unit tests for scripts/check_line_endings.py.

Each test builds a throwaway git repository in a temp directory. No network.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "check_line_endings.py"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _write(repo: Path, name: str, data: bytes) -> None:
    target = repo / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def _commit_all(repo: Path, message: str) -> None:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)


def _run_check(repo: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--base", "main"],
        cwd=repo,
        capture_output=True,
        text=True,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repo with a `main` base commit and a `feat` branch checked out."""
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q", "-b", "main")
    _git(path, "config", "user.email", "test@example.invalid")
    _git(path, "config", "user.name", "test")
    _git(path, "config", "commit.gpgsign", "false")

    _write(path, "crlf.txt", b"one\r\ntwo\r\nthree\r\n")
    _write(path, "lf.txt", b"one\ntwo\nthree\n")
    _write(path, "image.bin", b"\x00\x01\x02\r\n\x00")
    _commit_all(path, "base")

    _git(path, "checkout", "-q", "-b", "feat")
    return path


def test_unchanged_tree_passes(repo: Path) -> None:
    result = _run_check(repo)
    assert result.returncode == 0, result.stdout + result.stderr


def test_normal_edit_keeping_crlf_passes(repo: Path) -> None:
    _write(repo, "crlf.txt", b"one\r\ntwo changed\r\nthree\r\nfour\r\n")
    _commit_all(repo, "edit keeping CRLF")

    result = _run_check(repo)
    assert result.returncode == 0, result.stdout + result.stderr


def test_normal_edit_on_uncommitted_worktree_passes(repo: Path) -> None:
    # The check reads the working tree, so unstaged edits are covered too.
    _write(repo, "lf.txt", b"one\ntwo changed\nthree\n")

    result = _run_check(repo)
    assert result.returncode == 0, result.stdout + result.stderr


def test_crlf_to_lf_whole_file_rewrite_fails(repo: Path) -> None:
    _write(repo, "crlf.txt", b"one\ntwo\nthree\n")
    _commit_all(repo, "rewrite to LF")

    result = _run_check(repo)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "crlf.txt" in result.stdout
    assert "crlf -> lf" in result.stdout


def test_lf_to_crlf_whole_file_rewrite_fails(repo: Path) -> None:
    _write(repo, "lf.txt", b"one\r\ntwo\r\nthree\r\n")
    _commit_all(repo, "rewrite to CRLF")

    result = _run_check(repo)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "lf.txt" in result.stdout


def test_new_file_is_ignored(repo: Path) -> None:
    _write(repo, "new_module.py", b"x = 1\n")
    _write(repo, "new_crlf.txt", b"a\r\nb\r\n")
    _commit_all(repo, "add new files")

    result = _run_check(repo)
    assert result.returncode == 0, result.stdout + result.stderr


def test_binary_file_is_ignored(repo: Path) -> None:
    _write(repo, "image.bin", b"\x00\x09\n\x00 changed\n")
    _commit_all(repo, "change binary")

    result = _run_check(repo)
    assert result.returncode == 0, result.stdout + result.stderr


def test_mixed_introduced_fails(repo: Path) -> None:
    # A single bare LF line appended to a uniform CRLF file.
    _write(repo, "crlf.txt", b"one\r\ntwo\r\nthree\r\nfour\n")
    _commit_all(repo, "introduce mixed")

    result = _run_check(repo)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "crlf.txt" in result.stdout
    assert "mixed" in result.stdout


def test_unchanged_file_with_mixed_base_is_ignored(repo: Path) -> None:
    # Mixed files already on the base branch have no dominant style to protect.
    _write(repo, "mixed_base.txt", b"a\r\nb\nc\r\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "mixed on base")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--ff-only", "feat")
    _git(repo, "checkout", "-q", "feat")

    _write(repo, "mixed_base.txt", b"a\r\nb changed\nc\r\n")
    _commit_all(repo, "edit mixed file")

    result = _run_check(repo)
    assert result.returncode == 0, result.stdout + result.stderr
