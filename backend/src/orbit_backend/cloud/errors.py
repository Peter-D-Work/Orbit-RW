"""Errors raised by the cloud deployment CLI."""

from __future__ import annotations


class CloudError(RuntimeError):
    """A user-facing failure with a concise explanation and no secrets."""
