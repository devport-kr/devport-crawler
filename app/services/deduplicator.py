"""Deduplication service to prevent duplicate articles"""

from typing import List
import logging

from sqlalchemy.orm import Session

from app.crawlers.base import RawArticle
from app.models.article import Article

logger = logging.getLogger(__name__)


class DeduplicatorService:
    """Drops articles whose URL was already seen.

    Exact URL match only: title similarity gave false positives when several
    articles covered the same release or news event.
    """

    def __init__(self, db: Session):
        self.db = db

    def filter_duplicates(self, articles: List[RawArticle]) -> List[RawArticle]:
        """Return articles that are neither repeated in the batch nor already stored."""
        by_url = {}
        for article in articles:
            by_url.setdefault(article.url, article)
        if not by_url:
            return []

        rows = self.db.query(Article.url).filter(Article.url.in_(list(by_url))).all()
        stored = {row[0] for row in rows}
        unique = [article for url, article in by_url.items() if url not in stored]

        logger.info(f"Filtered {len(articles)} articles -> {len(unique)} unique")
        return unique
