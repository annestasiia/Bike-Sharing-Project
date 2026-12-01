"""README.md is generated from config/readme.md and key_numbers.json and is up to date."""

import importlib.util
import json
import re

import pytest

from bikezones.utils import paths


def _module():
    spec = importlib.util.spec_from_file_location("readme_numbers", paths.ROOT / "scripts" / "readme_numbers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_render_fills_and_rejects_unknown_keys():
    mod = _module()
    numbers = {"a.b": {"value": 2587}, "c": {"value": 41.88}}
    assert mod.render("{{ a.b }} trips, {{c}}%", numbers) == "2,587 trips, 41.9%"
    with pytest.raises(KeyError):
        mod.render("{{ missing }}", numbers)


def test_readme_is_current():
    mod = _module()
    numbers = json.loads((paths.TABLES / "key_numbers.json").read_text(encoding="utf-8"))
    expected = mod.render(mod.TEMPLATE.read_text(encoding="utf-8"), numbers)
    assert mod.README.read_text(encoding="utf-8") == expected, "run make report"


def test_readme_links_resolve():
    text = (paths.ROOT / "README.md").read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)#]+)\)", text):
        if target.startswith("http"):
            continue
        assert (paths.ROOT / target).exists(), target
