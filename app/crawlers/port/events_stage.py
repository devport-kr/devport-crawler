"""Project events ingestion stage — releases/tags only, no changelog scanning."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Optional
from urllib.parse import quote

from dateutil import parser as date_parser

from app.crawlers.port.client import sanitize_for_log
from app.models.project import Project
from app.models.project_event import ProjectEvent

logger = logging.getLogger(__name__)

# Simple keyword-based type labels (English, no LLM). Matched on word boundaries:
# plain substrings tagged "author" as security and "address" as a feature.
_KEYWORD_TYPES: list[tuple[str, re.Pattern[str]]] = [
    ("security", re.compile(r"\b(security|cve-\d+|vulnerabilit(y|ies)|exploit\w*|injection|auth\w* bypass)\b")),
    ("breaking", re.compile(r"\b(breaking|incompatible|removed|deprecat\w+|migration)\b")),
    ("feature", re.compile(r"\b(feat|features?|add(s|ed|ing)?|new|introduc\w+|support(s|ed|ing)?)\b")),
    ("fix", re.compile(r"\b(fix(es|ed|ing)?|bug(s|fix|fixes)?|hotfix|patch(es|ed)?|correct(s|ed)?|resolv(e|es|ed))\b")),
    ("perf", re.compile(r"\b(perf|performance|speed\w*|optimi[sz]\w+|faster|latency)\b")),
]
_BULLET_RE = re.compile(r"^\s*[-*+]\s+(\S.*?)\s*$", re.M)


@dataclass(slots=True)
class EventRow:
    """Persistence-oriented representation of a project event."""

    external_id: str
    version: str
    released_at: date
    summary: str
    raw_notes: str
    source_url: Optional[str]
    event_types: list[str]
    impact_score: int
    is_security: bool
    is_breaking: bool
    bullets: list[str]


@dataclass(slots=True)
class EventIngestionResult:
    """Execution result for a single project ingestion run."""

    source: Optional[str]
    updated_count: int
    skipped_event_update: bool
    failure_reasons: list[str]
    last_release_date: Optional[date]


class EventsStage:
    """Ingests `project_events` using releases API with tags fallback."""

    def __init__(self, github_client: Any) -> None:
        self._github_client = github_client

    async def ingest_project(self, db: Any, project: Project) -> EventIngestionResult:
        owner, repo = self._split_repo(project.full_name)
        failure_reasons: list[str] = []

        releases = await self._github_client.list_releases(owner, repo)
        if releases.is_ok and releases.data:
            rows = self._normalize_release_rows(project.id, releases.data)
            self._upsert_events(db, project.id, rows)
            last_release = max((r.released_at for r in rows), default=None)
            return EventIngestionResult("releases", len(rows), False, failure_reasons, last_release)
        if releases.is_failed:
            failure_reasons.append(sanitize_for_log(f"releases: {releases.error or 'unknown'}", key="error"))

        tags = await self._github_client.list_tags(owner, repo)
        if tags.is_ok and tags.data:
            rows, last_release = await self._new_tag_rows(db, project, owner, repo, tags.data)
            self._upsert_events(db, project.id, rows)
            return EventIngestionResult("tags", len(rows), False, failure_reasons, last_release)
        if tags.is_failed:
            failure_reasons.append(sanitize_for_log(f"tags: {tags.error or 'unknown'}", key="error"))

        if failure_reasons:
            logger.warning(
                "No events for %s, sources failed: %s", project.full_name, "; ".join(failure_reasons)
            )
        return EventIngestionResult(None, 0, True, failure_reasons, None)

    @staticmethod
    def _split_repo(full_name: str) -> tuple[str, str]:
        owner, repo = full_name.split("/", 1)
        return owner.strip(), repo.strip()

    def _normalize_release_rows(self, project_id: int, releases: list[dict[str, Any]]) -> list[EventRow]:
        rows: list[EventRow] = []
        for release in releases:
            version = str(release.get("tag_name") or release.get("name") or "unknown")
            body = str(release.get("body") or "")
            title = str(release.get("name") or version)
            released_at = self._parse_date(release.get("published_at") or release.get("created_at"))
            source_url = release.get("html_url")
            rows.append(self._build_row(project_id, version, title, released_at, body, source_url))
        return rows

    async def _new_tag_rows(
        self, db: Any, project: Project, owner: str, repo: str, tags: list[dict[str, Any]]
    ) -> tuple[list[EventRow], Optional[date]]:
        """Rows for tags not stored yet, plus the latest release date across all listed tags.

        The tags API has no dates, so each new tag costs one commit lookup.
        Stamping tags with today's date instead gave every tag a new
        external_id, and therefore a duplicate row, on every daily run.
        """
        stored: dict[str, date] = dict(
            db.query(ProjectEvent.version, ProjectEvent.released_at)
            .filter(ProjectEvent.project_id == project.id)
            .all()
        )
        rows: list[EventRow] = []
        dates: list[date] = []
        for tag in tags:
            version = str(tag.get("name") or "unknown")
            if version[:50] in stored:
                dates.append(stored[version[:50]])
                continue
            sha = str((tag.get("commit") or {}).get("sha") or "")
            commit = await self._github_client.get_commit(owner, repo, sha) if sha else None
            committer = ((commit.data or {}).get("commit") or {}).get("committer") if commit else None
            if not committer or not committer.get("date"):
                logger.warning("No commit date for %s tag %s; retrying next run", project.full_name, version)
                continue
            released_at = self._parse_date(committer["date"])
            dates.append(released_at)
            source_url = f"https://github.com/{owner}/{repo}/releases/tag/{quote(version)}"
            rows.append(self._build_row(project.id, version, version, released_at, "", source_url))
        return rows, max(dates, default=None)

    def _build_row(
        self,
        project_id: int,
        version: str,
        title: str,
        released_at: date,
        raw_notes: str,
        source_url: Optional[str],
    ) -> EventRow:
        event_types = self._classify(title, raw_notes)
        is_security = "security" in event_types
        is_breaking = "breaking" in event_types
        impact_score = self._compute_impact(event_types)
        summary = self._build_summary(version, event_types)
        bullets = _BULLET_RE.findall(raw_notes)[:5]
        digest = hashlib.sha1(f"{project_id}:{version}:{released_at.isoformat()}".encode()).hexdigest()[:16]
        return EventRow(
            external_id=f"evt-{project_id}-{digest}",
            version=version[:50],
            released_at=released_at,
            summary=summary[:1000],
            raw_notes=raw_notes,
            source_url=source_url,
            event_types=event_types,
            impact_score=impact_score,
            is_security=is_security,
            is_breaking=is_breaking,
            bullets=bullets,
        )

    @staticmethod
    def _classify(title: str, body: str) -> list[str]:
        text = f"{title} {body}".lower()
        found: list[str] = []
        for label, pattern in _KEYWORD_TYPES:
            if pattern.search(text):
                found.append(label)
        return found or ["misc"]

    @staticmethod
    def _compute_impact(event_types: list[str]) -> int:
        score = 1
        if "security" in event_types:
            score += 4
        if "breaking" in event_types:
            score += 3
        if "feature" in event_types:
            score += 2
        if "fix" in event_types:
            score += 1
        if "perf" in event_types:
            score += 1
        return min(score, 10)

    @staticmethod
    def _build_summary(version: str, event_types: list[str]) -> str:
        labels = ", ".join(event_types[:3])
        return f"{version}: {labels}"

    @staticmethod
    def _parse_date(raw: Any) -> date:
        if isinstance(raw, str) and raw.strip():
            try:
                return date_parser.isoparse(raw).date()
            except (TypeError, ValueError):
                pass
        return date.today()

    @staticmethod
    def _upsert_events(db: Any, project_id: int, rows: list[EventRow]) -> None:
        if not rows:
            return

        keys = [row.external_id for row in rows]
        existing = {
            event.external_id: event
            for event in db.query(ProjectEvent).filter(ProjectEvent.external_id.in_(keys)).all()
        }

        for row in rows:
            event = existing.get(row.external_id)
            if event is None:
                event = ProjectEvent(external_id=row.external_id, project_id=project_id)
                db.add(event)

            event.version = row.version
            event.released_at = row.released_at
            event.summary = row.summary
            event.raw_notes = row.raw_notes
            event.source_url = row.source_url
            event.event_types = row.event_types
            event.impact_score = row.impact_score
            event.is_security = row.is_security
            event.is_breaking = row.is_breaking
            event.bullets = row.bullets
