"""Orchestrator to coordinate crawler execution and data processing"""

from collections import Counter
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import asyncio
import logging
import uuid
from sqlalchemy.orm import Session, load_only

from app.crawlers.devto import DevToCrawler
from app.crawlers.hackernews import HackerNewsCrawler
from app.crawlers.github import GitHubCrawler
from app.crawlers.base import BaseCrawler, RawArticle
from app.crawlers.content import assess_content
from app.services.summarizer import SummarizerService, SummaryResult
from app.services.scorer import ScorerService
from app.services.deduplicator import DeduplicatorService
from app.services.webhook_dispatcher import dispatch_completion_webhook
from app.models.article import Article, ItemType, Category
from app.models.article_tag import ArticleTag
from app.models.git_repo import GitRepo
from app.config.database import SessionLocal
from app.config.settings import settings

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PipelineResult:
    """What the processing pipeline stored, and why it fell short if it did."""

    saved: int = 0
    error: Optional[str] = None


def _summary_error(results: List[SummaryResult]) -> Optional[str]:
    """Run-level error when the LLM step is broken, as opposed to a few bad items."""
    fatal = next((r for r in results if r.fatal), None)
    if fatal:
        return f"LLM unavailable: {fatal.reason}"
    if results and all(r.status == "failed" for r in results):
        return f"All {len(results)} summaries failed (e.g. {results[0].reason})"
    return None


class CrawlerOrchestrator:
    """Orchestrates the crawling, processing, and storage of articles"""

    def __init__(self):
        self.summarizer = SummarizerService()
        self.scorer = ScorerService()

    async def run_all_crawlers(self) -> Dict[str, Any]:
        """
        Run all blog crawlers concurrently.

        Each source crawls and processes articles independently via asyncio.gather.
        DB safety: each _process_and_save_articles call creates its own SessionLocal.

        Returns:
            Dictionary with crawling statistics
        """
        logger.info("Starting all blog crawlers (concurrent)...")

        stats = {
            "started_at": datetime.utcnow().isoformat(),
            "sources": {},
            "total_crawled": 0,
            "total_saved": 0,
            "errors": []
        }

        source_stats = await asyncio.gather(
            self.run_devto_crawler(),
            self.run_hackernews_crawler(),
        )
        for result in source_stats:
            stats["sources"][result["source"]] = result
            stats["total_crawled"] += result["crawled"]
            stats["total_saved"] += result["saved"]
            if not result["success"]:
                stats["errors"].append(f"{result['source']}: {result.get('error', 'unknown')}")

        stats["success"] = not stats["errors"]
        stats["completed_at"] = datetime.utcnow().isoformat()
        logger.info(f"All crawlers completed. Total saved: {stats['total_saved']}")

        return stats

    async def run_github_crawler(self) -> Dict[str, Any]:
        """
        Run GitHub trending crawler

        Returns:
            Dictionary with crawling statistics
        """
        logger.info("Starting GitHub crawler...")

        stats = {
            "started_at": datetime.utcnow().isoformat(),
            "source": "github",
            "crawled": 0,
            "saved": 0,
            "success": False
        }

        try:
            crawler = GitHubCrawler()
            repos = await crawler.crawl()
            stats["crawled"] = len(repos)
            result = await self._process_and_save_repositories(repos)
            stats["saved"] = result.saved
            if result.error:
                stats["error"] = result.error
            stats["success"] = result.error is None

            # Notify Spring API to invalidate GIT_REPO caches after the
            # snapshot has been committed. Exceptions skip this, so a failed
            # crawl doesn't evict caches pointing at good data.
            webhook_result = await dispatch_completion_webhook(
                scope="GIT_REPO",
                job_id=f"github-{stats['started_at']}",
                completed_at=datetime.utcnow().isoformat(),
            )
            if webhook_result is not None:
                stats["webhook"] = webhook_result

        except Exception as e:
            logger.error(f"Error crawling GitHub: {e}", exc_info=True)
            stats["error"] = str(e)

        stats["completed_at"] = datetime.utcnow().isoformat()
        logger.info(f"GitHub crawler completed. Saved: {stats['saved']}")

        return stats

    async def run_devto_crawler(self) -> Dict[str, Any]:
        """Run the Dev.to crawler and return its statistics."""
        return await self._run_article_source(
            "devto", DevToCrawler(known_url_filter=self._known_article_urls)
        )

    async def run_hackernews_crawler(self) -> Dict[str, Any]:
        """Run the Hacker News crawler and return its statistics."""
        return await self._run_article_source(
            "hackernews", HackerNewsCrawler(known_url_filter=self._known_article_urls)
        )

    async def _run_article_source(self, source: str, crawler: BaseCrawler) -> Dict[str, Any]:
        """Crawl one article source, process it, and report statistics. Never raises."""
        logger.info(f"Starting {source} crawler...")

        stats = {
            "started_at": datetime.utcnow().isoformat(),
            "source": source,
            "crawled": 0,
            "saved": 0,
            "success": False
        }

        try:
            articles = await crawler.crawl()
            stats["crawled"] = len(articles)
            result = await self._process_and_save_articles(articles)
            stats["saved"] = result.saved
            if result.error:
                stats["error"] = result.error
            stats["success"] = result.error is None

        except Exception as e:
            logger.error(f"Error crawling {source}: {e}", exc_info=True)
            stats["error"] = str(e)

        stats["completed_at"] = datetime.utcnow().isoformat()
        logger.info(f"{source} crawler completed. Saved: {stats['saved']}")

        return stats

    async def _process_and_save_articles(self, articles: List[RawArticle]) -> PipelineResult:
        """
        Process raw articles through the pipeline and save to database

        Pipeline:
        1. Deduplicate (URL)
        2. Content gate — drop empty / blocked / too-short bodies (no LLM call)
        3. Per article: LLM triage (is it a real article, developer-relevant,
           category, tags, Korean title) → Korean translation → validation
        4. Score and save each article as soon as its summary is ready, so a
           Lambda timeout loses only in-flight articles

        Args:
            articles: List of RawArticles to process

        Returns:
            Number of articles saved, plus a run-level error if the LLM was unavailable
        """
        if not articles:
            logger.info("No articles to process")
            return PipelineResult()

        logger.info(f"Processing {len(articles)} articles...")

        db = SessionLocal()
        try:
            # Step 1: Deduplicate
            deduplicator = DeduplicatorService(db)
            unique_articles = deduplicator.filter_duplicates(articles)
            logger.info(f"After deduplication: {len(unique_articles)} unique articles")

            if not unique_articles:
                return PipelineResult()

            # Step 2: Content gate. Translating an empty or junk body is how the
            # LLM ended up inventing articles, so these never reach it.
            articles_to_summarize = []
            gate_rejects: Counter = Counter()
            for article in unique_articles:
                check = assess_content(article.content or "", settings.MIN_ARTICLE_CONTENT_CHARS)
                if check.ok:
                    articles_to_summarize.append(article)
                else:
                    gate_rejects[check.reason.split(":")[0]] += 1
                    logger.info(f"Content gate rejected ({check.reason}): {article.url}")

            logger.info(
                f"Content gate: {len(articles_to_summarize)}/{len(unique_articles)} passed, "
                f"rejected={dict(gate_rejects)}"
            )
            if not articles_to_summarize:
                return PipelineResult()

            # Steps 3–4: summarize concurrently, save each result immediately
            saved_count = 0
            results: List[SummaryResult] = []
            async for article, result in self.summarizer.iter_summaries(articles_to_summarize):
                results.append(result)
                if result.status != "ok":
                    logger.info(f"Not saved ({result.status}: {result.reason}): {article.url}")
                    continue
                if self._save_article(db, article, result):
                    saved_count += 1

            outcomes = Counter(r.status for r in results)
            logger.info(f"Summaries: {dict(outcomes)}. Saved {saved_count} articles to database")
            return PipelineResult(saved_count, _summary_error(results))

        finally:
            db.close()

    def _save_article(self, db: Session, article: RawArticle, summary: SummaryResult) -> bool:
        """Insert one article and its tags in its own transaction."""
        if article.source == "github":
            item_type = ItemType.REPO
        elif article.raw_data.get("hn_id"):
            item_type = ItemType.DISCUSSION
        else:
            item_type = ItemType.BLOG

        # Prefer tags from LLM; fallback to article tags
        tags = summary.tags or article.tags
        now = datetime.utcnow()

        try:
            db_article = Article(
                # Always a fresh UUID (matches Java backend's UUID.randomUUID())
                external_id=str(uuid.uuid4()),
                item_type=item_type,
                source=article.source,
                category=self._normalize_category(summary.category),
                summary_ko_title=summary.title_ko or article.title_en[:100],
                summary_ko_body=summary.summary_ko,
                title_en=article.title_en,
                url=article.url,
                score=self.scorer.calculate_score(article),
                stars=article.stars,
                comments=article.comments,
                upvotes=article.upvotes,
                read_time=article.read_time,
                language=article.language,
                created_at_source=article.published_at,
                created_at=now,
                updated_at=now,
            )
            db.add(db_article)
            db.flush()  # Flush to get the article ID
            for tag in tags or []:
                db.merge(ArticleTag(article_id=db_article.id, tag=tag))
            db.commit()
            return True
        except Exception as e:
            db.rollback()
            logger.error(f"Failed to save article {article.url}: {e}")
            return False

    @staticmethod
    def _known_article_urls(urls: List[str]) -> set:
        """Subset of ``urls`` already stored in the articles table."""
        if not urls:
            return set()
        db = SessionLocal()
        try:
            rows = db.query(Article.url).filter(Article.url.in_(set(urls))).all()
            return {row[0] for row in rows}
        finally:
            db.close()

    async def _process_and_save_repositories(self, repos: List[RawArticle]) -> PipelineResult:
        """
        Mirror github.com/trending into the git_repos table.

        Snapshot semantics: after this call, git_repos equals the set of
        repos returned by the scrape. New URLs are summarized+inserted,
        existing URLs have metrics refreshed, and rows no longer on
        trending are removed. The removal is skipped when most of the new repos
        could not be summarized (LLM outage), which would otherwise drain the
        table a little more on every run.

        Returns the number of rows inserted + updated.
        """
        # Empty-crawl guard: do NOT wipe the table if the scraper returned
        # nothing (HTML change, network failure, GitHub block).
        if not repos:
            return PipelineResult(error="No repositories parsed from GitHub trending; kept existing snapshot")

        # Intra-batch dedup by URL, keep first occurrence
        crawled_by_url: Dict[str, RawArticle] = {}
        for r in repos:
            crawled_by_url.setdefault(r.url, r)
        crawled_urls = set(crawled_by_url.keys())

        logger.info(f"Processing {len(crawled_by_url)} trending repositories...")

        db = SessionLocal()
        try:
            existing_rows = {
                row.url: row
                for row in db.query(GitRepo).filter(GitRepo.url.in_(crawled_urls)).all()
            }

            new_repos = [r for url, r in crawled_by_url.items() if url not in existing_rows]
            existing_pairs = [(existing_rows[url], crawled_by_url[url]) for url in existing_rows]

            logger.info(
                f"Snapshot diff: new={len(new_repos)}, existing={len(existing_pairs)}"
            )

            # Summarize only new URLs (costly LLM call), grounded in each README
            results: Dict[str, SummaryResult] = {}
            if new_repos:
                await GitHubCrawler().attach_readmes(new_repos)
                async for repo, result in self.summarizer.iter_summaries(new_repos, kind="repo"):
                    results[repo.url] = result

            inserted = 0
            failed_summary = 0
            non_technical = 0
            for repo in new_repos:
                summary = results.get(repo.url)
                if summary is None or summary.status != "ok":
                    if summary is not None and summary.status == "non_technical":
                        non_technical += 1
                    else:
                        failed_summary += 1
                    continue

                category = self._normalize_category(summary.category)
                score = self.scorer.calculate_score(repo)

                db.add(GitRepo(
                    full_name=repo.title_en,
                    url=repo.url,
                    description=repo.content,
                    language=repo.language,
                    stars=repo.stars or 0,
                    forks=repo.raw_data.get("forks", 0),
                    stars_this_week=repo.raw_data.get("stars_this_week", 0),
                    summary_ko_title=summary.title_ko or repo.title_en[:100],
                    summary_ko_body=summary.summary_ko,
                    category=category,
                    score=score,
                    created_at=datetime.utcnow(),
                    updated_at=datetime.utcnow(),
                ))
                inserted += 1

            # Refresh metrics on existing rows; preserve Korean summary + category
            updated = 0
            now = datetime.utcnow()
            for row, fresh in existing_pairs:
                row.stars = fresh.stars or 0
                row.forks = fresh.raw_data.get("forks", 0)
                row.stars_this_week = fresh.raw_data.get("stars_this_week", 0)
                if fresh.content:
                    row.description = fresh.content
                if fresh.language:
                    row.language = fresh.language
                if fresh.title_en:
                    row.full_name = fresh.title_en
                row.score = self.scorer.calculate_score(fresh)
                row.updated_at = now
                updated += 1

            # Remove rows that are no longer on trending
            deleted = 0
            if failed_summary > inserted + updated:
                logger.warning(
                    f"{failed_summary} new repositories have no summary; keeping rows no longer on trending"
                )
            else:
                deleted = db.query(GitRepo).filter(
                    ~GitRepo.url.in_(crawled_urls)
                ).delete(synchronize_session=False)

            db.commit()
            logger.info(
                f"git_repos snapshot updated: inserted={inserted}, updated={updated}, "
                f"deleted={deleted}, skipped_failed_summary={failed_summary}, "
                f"skipped_non_technical={non_technical}"
            )
            return PipelineResult(inserted + updated, _summary_error(list(results.values())))

        except Exception:
            db.rollback()
            raise

        finally:
            db.close()

    async def refresh_scores(self, days: int = None) -> Dict[str, Any]:
        """
        Recalculate scores for articles within the scoring window

        This updates scores to reflect time decay as articles age. Articles past
        SCORE_MAX_AGE_DAYS are dropped to the minimum score; without that they
        would keep the last score they had inside the window forever.

        Args:
            days: Number of days back to refresh scores (default: use SCORE_MAX_AGE_DAYS from settings)

        Returns:
            Dictionary with refresh statistics
        """
        # Use SCORE_MAX_AGE_DAYS if days not specified (more efficient)
        if days is None:
            days = settings.SCORE_MAX_AGE_DAYS

        logger.info(f"Starting score refresh for articles from last {days} days...")

        stats = {
            "started_at": datetime.utcnow().isoformat(),
            "updated": 0,
            "expired": 0,
            "success": False
        }

        db = SessionLocal()
        try:
            # Get articles from last N days (only articles within scoring window)
            now = datetime.utcnow()
            cutoff = now - timedelta(days=days)
            articles = db.query(Article).options(load_only(
                Article.title_en, Article.url, Article.source, Article.created_at_source,
                Article.stars, Article.upvotes, Article.comments, Article.score,
            )).filter(
                Article.created_at_source >= cutoff
            ).all()

            logger.info(f"Found {len(articles)} articles to refresh (within {days}-day window)")

            # Recalculate each score
            for article in articles:
                try:
                    # Convert DB Article to RawArticle for scoring
                    raw_article = RawArticle(
                        title_en=article.title_en,
                        url=article.url,
                        source=article.source,
                        published_at=article.created_at_source,
                        stars=article.stars,
                        upvotes=article.upvotes,
                        comments=article.comments,
                    )

                    # Recalculate score with current time decay
                    article.score = self.scorer.calculate_score(raw_article)
                    stats["updated"] += 1

                except Exception as e:
                    logger.warning(f"Failed to refresh score for article {article.id}: {e}")
                    continue

            stats["expired"] = db.query(Article).filter(
                Article.created_at_source < now - timedelta(days=settings.SCORE_MAX_AGE_DAYS),
                Article.score > 1,
            ).update({Article.score: 1}, synchronize_session=False)

            # Commit all updates
            db.commit()
            stats["success"] = True

        except Exception as e:
            logger.error(f"Error during score refresh: {e}", exc_info=True)
            stats["error"] = str(e)
            db.rollback()

        finally:
            db.close()

        stats["completed_at"] = datetime.utcnow().isoformat()
        logger.info(
            f"Score refresh completed. Updated: {stats['updated']} articles, "
            f"Expired: {stats['expired']} articles (older than {settings.SCORE_MAX_AGE_DAYS} days)"
        )

        return stats

    @staticmethod
    def _normalize_category(category: str) -> str:
        """
        Ensure category matches allowed enum values, otherwise fallback to OTHER.
        """
        allowed = {c.value for c in Category}
        return category if category in allowed else Category.OTHER.value
