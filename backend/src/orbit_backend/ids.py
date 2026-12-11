"""ULID-based entity identifiers in the form ``<prefix>_<ulid>``.

Per docs/architecture/domain-model.md, IDs are time-ordered, globally unique and
URL-safe. ULIDs use Crockford base32 (no I, L, O, U), 26 characters each.
"""

from __future__ import annotations

import os
import threading
import time

_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_RANDOM_BITS = 80
_RANDOM_MAX = (1 << _RANDOM_BITS) - 1
ULID_REGEX = "[0-9A-HJKMNP-TV-Z]{26}"

_lock = threading.Lock()
_last_ts = 0
_last_rand = 0


def _random_80() -> int:
    return int.from_bytes(os.urandom(10), "big")


def _encode(value: int) -> str:
    return "".join(_ALPHABET[(value >> shift) & 31] for shift in range(125, -1, -5))


def new_ulid() -> str:
    """Return a 26-char ULID that is strictly increasing within this process."""
    global _last_ts, _last_rand
    with _lock:
        now = int(time.time() * 1000)
        if now > _last_ts:
            ts, rand = now, _random_80()
        else:
            # Same millisecond (or clock went backwards): keep ordering monotonic.
            ts = _last_ts
            rand = _last_rand + 1
            if rand > _RANDOM_MAX:
                ts += 1
                rand = _random_80()
        _last_ts, _last_rand = ts, rand
    return _encode((ts << _RANDOM_BITS) | rand)


def new_id(prefix: str) -> str:
    """Return an entity ID such as ``prj_01...`` for the given prefix."""
    return f"{prefix}_{new_ulid()}"


def id_pattern(prefix: str) -> str:
    """Regex that validates IDs for a given prefix."""
    return "^" + prefix + "_" + ULID_REGEX + "$"
