"""Deferred real-data evaluation boundary guard (standard-library only)."""

from __future__ import annotations

import sys

EVIDENCE_CATEGORY = "future pilot"
DEFERRED_STATUS = "deferred"
DEFERRED_MESSAGE = (
    "Real-data evaluation is deferred and unsupported in the synthetic-only "
    "workflow; see results/findings.md for the exploratory pilot audit."
)


class DeferredRealDataError(RuntimeError):
    """Raised whenever deferred real-data evaluation is invoked."""


def deferred_status() -> dict[str, object]:
    """Return explicit metadata marking real-data evaluation as deferred."""
    return {
        "status": DEFERRED_STATUS,
        "supported": False,
        "evidence_category": EVIDENCE_CATEGORY,
        "message": DEFERRED_MESSAGE,
    }


def run_real(*args: object, **kwargs: object) -> None:
    """Reject deferred real-data evaluation before touching optional imports or paths."""
    raise DeferredRealDataError(DEFERRED_MESSAGE)


if __name__ == "__main__":
    print(f"Status: {DEFERRED_STATUS} (unsupported) - {DEFERRED_MESSAGE}", file=sys.stderr)
    sys.exit(2)
