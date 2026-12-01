"""Write README.md from config/readme.md: every {{ key }} is filled from reports/tables/key_numbers.json.

Run:  python scripts/readme_numbers.py      (= second line of make report; run scripts/key_numbers.py first)
An unknown key stops the run, so no placeholder is ever left in the README.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from typing import Any

from bikezones.utils import paths

TEMPLATE = paths.ROOT / "config" / "readme.md"
README = paths.ROOT / "README.md"
PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z0-9_.]+)\s*\}\}")


def _fmt():
    spec = importlib.util.spec_from_file_location("key_numbers", paths.ROOT / "scripts" / "key_numbers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.fmt


def render(template: str, numbers: dict[str, dict[str, Any]]) -> str:
    fmt = _fmt()

    def sub(m: re.Match) -> str:
        key = m.group(1)
        if key not in numbers:
            raise KeyError(f"config/readme.md: '{key}' is not in key_numbers.json")
        return fmt(numbers[key])

    return PLACEHOLDER.sub(sub, template)


def main() -> int:
    numbers = json.loads((paths.TABLES / "key_numbers.json").read_text(encoding="utf-8"))
    README.write_text(render(TEMPLATE.read_text(encoding="utf-8"), numbers), encoding="utf-8", newline="\n")
    print(README)
    return 0


if __name__ == "__main__":
    sys.exit(main())
