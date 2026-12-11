import re

from orbit_backend.ids import id_pattern, new_id, new_ulid


def test_ulid_is_26_crockford_chars() -> None:
    value = new_ulid()
    assert len(value) == 26
    assert re.fullmatch(r"[0-9A-HJKMNP-TV-Z]{26}", value)


def test_ulids_are_strictly_increasing_in_creation_order() -> None:
    values = [new_ulid() for _ in range(5000)]
    assert values == sorted(values)
    assert len(set(values)) == len(values)


def test_new_id_matches_prefix_pattern() -> None:
    value = new_id("prj")
    assert value.startswith("prj_")
    assert re.fullmatch(id_pattern("prj"), value)
    assert not re.fullmatch(id_pattern("mdl"), value)
