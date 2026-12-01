"""Build the project home page docs/index.html.

Needs `make report figures maps slides` first. Logic and templates: src/bikezones/viz/site.py.
"""

from __future__ import annotations

import sys

from bikezones.viz.site import run

if __name__ == "__main__":
    print("\n".join(run()))
    sys.exit(0)
