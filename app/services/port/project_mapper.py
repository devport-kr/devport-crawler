"""Contract-safe mapping helpers for Port metrics ingestion."""

from __future__ import annotations

from datetime import date
from typing import Any


def map_metrics_to_daily_row(
    *,
    project_id: int,
    snapshot_date: date,
    metrics_payload: dict[str, Any],
    existing: Any | None = None,
) -> dict[str, Any]:
    """Map payload into `project_metrics_daily` contract."""

    return {
        "project_id": project_id,
        "date": snapshot_date,
        "stars": _pick_int(metrics_payload.get("stargazers_count"), getattr(existing, "stars", 0)),
        "forks": _pick_int(metrics_payload.get("forks_count"), getattr(existing, "forks", 0)),
        "open_issues": _pick_int(metrics_payload.get("open_issues_count"), getattr(existing, "open_issues", 0)),
        "contributors": _pick_int(metrics_payload.get("contributors_count"), getattr(existing, "contributors", 0)),
    }


def _pick_int(primary: Any, secondary: Any) -> int:
    for value in (primary, secondary):
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return max(value, 0)
    return 0
