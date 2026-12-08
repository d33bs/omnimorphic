import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "build_interim_summary",
    Path(__file__).parents[1] / "scripts/build_interim_summary.py",
)
assert _SPEC is not None and _SPEC.loader is not None
summary = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(summary)


def test_method_key_names_every_label_in_one_place():
    key = summary.method_key_section()
    assert key.count("<li>") == 10, "E0 through E9 each get one line"
    for token in ("E0", "adds boundary moves", "upper bound"):
        assert token in key
    assert "<details" in key and "method labels" in key
