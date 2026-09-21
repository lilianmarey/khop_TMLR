"""Make the vendored reference implementations importable.

The original authors' code for DeBayes, EDITS, FairMILE, Graphair (DIG) and UGE
lives under ``vendor/``.  We drive it rather than reimplement it, so that the
comparison is against the published methods and not against our reading of
them.
"""

from __future__ import annotations

import sys

from .config import VENDOR_DIR

_PATHS = [VENDOR_DIR, VENDOR_DIR / "DIG"]


def ensure_path() -> None:
    for path in _PATHS:
        entry = str(path)
        if entry not in sys.path:
            sys.path.insert(0, entry)
