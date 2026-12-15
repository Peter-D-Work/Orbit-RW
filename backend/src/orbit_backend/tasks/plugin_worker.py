"""Isolated subprocess entrypoint for validating plugin modules.

Reads a JSON payload from stdin:
``{"plugins_root": "...", "module": "...", "symbol": "..."}``

Writes a JSON result to stdout. Never imported as a library helper by the
control-plane validation path except via ``python -m``.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any


def main() -> int:
    try:
        payload = json.loads(sys.stdin.read())
    except json.JSONDecodeError as exc:
        return _fail("plugin_worker_input", f"invalid JSON input: {exc}")

    plugins_root = Path(str(payload.get("plugins_root", ""))).resolve()
    module = str(payload.get("module", ""))
    symbol = str(payload.get("symbol", ""))
    if not plugins_root.is_dir() or not module or not symbol:
        return _fail("plugin_worker_input", "plugins_root, module and symbol are required")

    sys.path.insert(0, str(plugins_root))
    try:
        imported = importlib.import_module(module)
    except Exception as exc:  # noqa: BLE001
        return _fail("plugin_import_failed", f"failed to import {module!r}: {exc}")

    if not hasattr(imported, symbol):
        return _fail("plugin_symbol_missing", f"module {module!r} has no attribute {symbol!r}")

    target = getattr(imported, symbol)
    if not callable(target):
        return _fail("plugin_symbol_not_callable", f"{module}:{symbol} is not callable")

    _ok({"module": module, "symbol": symbol})
    return 0


def _ok(data: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps({"ok": True, **data}))


def _fail(code: str, message: str) -> int:
    sys.stdout.write(json.dumps({"ok": False, "code": code, "message": message}))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
