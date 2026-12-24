#!/usr/bin/env python3
"""Read-only line-ending check for files changed relative to a base ref.

For each file modified between ``git merge-base <base> HEAD`` and the working
tree, compare the line-ending style in the base version with the style in the
working tree. Fail (exit 1) when:

* a uniform CRLF file becomes uniform LF, or the reverse, or
* a uniform file becomes mixed (contains both ``\\r\\n`` and bare ``\\n``).

New files, deleted files, and binary files are ignored. The script never
writes to the repository.

Usage:
    python scripts/check_line_endings.py [--base origin/main]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass

CRLF = "crlf"
LF = "lf"
MIXED = "mixed"
NONE = "none"  # no line breaks at all; nothing to compare


class GitError(RuntimeError):
    pass


def _git(args: list[str], cwd: str | None = None) -> bytes:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise GitError(
            f"git {' '.join(args)} failed ({proc.returncode}): "
            f"{proc.stderr.decode('utf-8', 'replace').strip()}"
        )
    return proc.stdout


def classify(data: bytes) -> str:
    """Return the line-ending style of ``data``."""
    crlf = data.count(b"\r\n")
    lf = data.count(b"\n") - crlf
    if crlf and lf:
        return MIXED
    if crlf:
        return CRLF
    if lf:
        return LF
    return NONE


def is_binary(data: bytes) -> bool:
    return b"\x00" in data


@dataclass(frozen=True)
class Finding:
    path: str
    base_style: str
    head_style: str

    def describe(self) -> str:
        return f"{self.path}: {self.base_style} -> {self.head_style}"


def find_violations(base: str, cwd: str | None = None) -> list[Finding]:
    merge_base = _git(["merge-base", base, "HEAD"], cwd=cwd).decode().strip()
    # --no-renames keeps the output to plain status/path pairs.
    listing = _git(
        ["diff", "--no-renames", "--name-status", "-z", merge_base],
        cwd=cwd,
    )
    fields = listing.split(b"\x00")
    findings: list[Finding] = []
    for i in range(0, len(fields) - 1, 2):
        status = fields[i].decode("utf-8", "replace")
        path = fields[i + 1].decode("utf-8", "replace")
        if status != "M":
            # Added, deleted, or type-changed entries do not have both versions.
            continue
        base_data = _git(["show", f"{merge_base}:{path}"], cwd=cwd)
        head_data = _read_worktree(path, cwd)
        if head_data is None or is_binary(base_data) or is_binary(head_data):
            continue
        base_style = classify(base_data)
        head_style = classify(head_data)
        if base_style == NONE or head_style == NONE:
            continue
        if base_style == MIXED:
            # Already mixed upstream: there is no dominant style to protect.
            continue
        if head_style == MIXED or head_style != base_style:
            findings.append(Finding(path, base_style, head_style))
    return findings


def _read_worktree(path: str, cwd: str | None) -> bytes | None:
    root = _git(["rev-parse", "--show-toplevel"], cwd=cwd).decode().strip()
    full = f"{root}/{path}"
    try:
        with open(full, "rb") as fh:
            return fh.read()
    except FileNotFoundError:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--base",
        default="origin/main",
        help="base ref to compare against (default: origin/main)",
    )
    args = parser.parse_args(argv)

    try:
        findings = find_violations(args.base)
    except GitError as exc:
        print(f"check_line_endings: {exc}", file=sys.stderr)
        return 2

    if not findings:
        print(f"check_line_endings: OK (base {args.base})")
        return 0

    print(
        f"check_line_endings: {len(findings)} file(s) changed line-ending style "
        f"relative to {args.base}:"
    )
    for finding in findings:
        print(f"  {finding.describe()}")
    print(
        "Restore the original line endings (do not renormalize the whole file). "
        "Changes must keep each file's existing style."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
