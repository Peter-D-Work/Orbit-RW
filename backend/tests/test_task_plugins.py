"""Controlled plugin whitelist, hashing, and out-of-bounds rejection."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from orbit_backend.tasks.plugins import PluginLoadError, load_plugin_ref, parse_plugin_uri


def test_parse_plugin_uri_accepts_dotted_module() -> None:
    module, symbol = parse_plugin_uri("plugin://rewards.custom:my_reward")
    assert module == "rewards.custom"
    assert symbol == "my_reward"


@pytest.mark.parametrize(
    "uri",
    [
        "plugin://",
        "plugin://mod",
        "plugin://mod:",
        "plugin://../evil:fn",
        "plugin:///abs:fn",
        "http://evil/mod:fn",
        "rewards.custom:my_reward",
    ],
)
def test_parse_plugin_uri_rejects_malformed(uri: str) -> None:
    with pytest.raises(PluginLoadError) as exc:
        parse_plugin_uri(uri)
    assert exc.value.code == "plugin_uri_invalid"


def test_load_plugin_from_whitelist(tmp_path: Path) -> None:
    root = tmp_path / "plugins"
    package = root / "rewards"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    source = package / "custom.py"
    source.write_text("def my_reward(env):\n    return 0.0\n", encoding="utf-8")

    loaded = load_plugin_ref("plugin://rewards.custom:my_reward", plugins_root=root)
    assert loaded.module == "rewards.custom"
    assert loaded.symbol == "my_reward"
    assert loaded.sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
    assert loaded.source_path == source.resolve()


def test_load_plugin_rejects_missing_module(tmp_path: Path) -> None:
    root = tmp_path / "plugins"
    root.mkdir()
    with pytest.raises(PluginLoadError) as exc:
        load_plugin_ref("plugin://missing:fn", plugins_root=root)
    assert exc.value.code == "plugin_not_found"


def test_load_plugin_rejects_path_escape(tmp_path: Path) -> None:
    root = tmp_path / "plugins"
    root.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("def fn():\n    return 1\n", encoding="utf-8")
    (root / "escape.py").symlink_to(outside)
    with pytest.raises(PluginLoadError) as exc:
        load_plugin_ref("plugin://escape:fn", plugins_root=root)
    assert exc.value.code in {"plugin_symlink_rejected", "plugin_outside_whitelist"}


def test_load_plugin_rejects_missing_symbol(tmp_path: Path) -> None:
    root = tmp_path / "plugins"
    root.mkdir()
    (root / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    with pytest.raises(PluginLoadError) as exc:
        load_plugin_ref("plugin://mod:missing_fn", plugins_root=root)
    assert exc.value.code == "plugin_symbol_missing"


def test_load_plugin_rejects_non_callable_symbol(tmp_path: Path) -> None:
    root = tmp_path / "plugins"
    root.mkdir()
    (root / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    with pytest.raises(PluginLoadError) as exc:
        load_plugin_ref("plugin://mod:VALUE", plugins_root=root)
    assert exc.value.code == "plugin_symbol_not_callable"
