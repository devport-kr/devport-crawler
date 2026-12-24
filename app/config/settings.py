"""Application settings and configuration"""

from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""

    # Application
    DEBUG: bool = False

    # Database
    DATABASE_URL: str = "postgresql://user:password@localhost:5432/devportdb"

    # LLM API for summarization (OpenAI)
    OPENAI_API_KEY: Optional[str] = None
    # For higher translation quality set LLM_MODEL=gpt-6.1-sol (~20x output cost).
    LLM_MODEL: str = "gpt-6-luna"  # Korean translation (long-form markdown)
    LLM_TRIAGE_MODEL: str = "gpt-6-luna"  # Classification / content check / title (JSON)
    LLM_REASONING_EFFORT: str = "low"
    LLM_TRIAGE_REASONING_EFFORT: str = "low"
    LLM_MAX_TOKENS: int = 32000  # Upper bound on completion tokens for one translation
    LLM_TIMEOUT_SECONDS: float = 300.0
    LLM_SDK_MAX_RETRIES: int = 4  # SDK-level retries for 429/5xx/connection errors

    # GitHub API
    GITHUB_TOKEN: Optional[str] = None

    # Port-domain GitHub client resilience controls
    PORT_GITHUB_TIMEOUT_SECONDS: float = 30.0
    PORT_GITHUB_MAX_RETRIES: int = 3
    PORT_GITHUB_BACKOFF_BASE_SECONDS: float = 1.0
    PORT_GITHUB_BACKOFF_MAX_SECONDS: float = 16.0
    PORT_GITHUB_RATE_LIMIT_BUFFER_SECONDS: int = 2

    # Crawling settings
    USER_AGENT: str = "DevPortCrawler/1.0 (+https://devport.kr)"

    # Scoring
    GITHUB_SOURCE_WEIGHT: float = 2.0
    BLOG_SOURCE_WEIGHT: float = 1.0

    # Scoring - Time Decay (Exponential Decay System)
    SCORE_PLATEAU_DAYS: int = 2  # Days before score decay starts (fresh content plateau)
    SCORE_HALF_LIFE_DAYS: float = 4.0  # Decay time constant: score falls to 1/e (~37%) per this many days
    SCORE_MAX_AGE_DAYS: int = 14  # Articles older than this drop to the minimum score (hard cutoff)

    # Filtering
    MIN_REACTIONS_DEVTO: int = 10
    MIN_SCORE_HACKERNEWS: int = 50
    MIN_STARS_GITHUB: int = 50

    # Hacker News settings
    MAX_STORIES_HACKERNEWS: int = 100  # Number of top stories to fetch
    MAX_AGE_DAYS_HACKERNEWS: int = 7  # Skip stories older than this

    # Concurrency controls
    LLM_CONCURRENCY: int = 6  # Max articles summarized concurrently (one article per LLM call)
    CONTENT_FETCH_CONCURRENCY: int = 20  # Max concurrent httpx content fetches

    # Article content quality gates (applied to the cleaned markdown body)
    MIN_ARTICLE_CONTENT_CHARS: int = 2000  # Below this the article is not worth translating
    MAX_ARTICLE_CONTENT_CHARS: int = 50000  # Longer bodies are cut at a paragraph boundary
    MAX_README_CHARS: int = 20000

    # Playwright (JS-rendered fallback when fetching Hacker News links)
    PLAYWRIGHT_HEADLESS: bool = True
    PLAYWRIGHT_TIMEOUT_MS: int = 15000  # Page load timeout
    PLAYWRIGHT_SETTLE_MS: int = 6000  # Max wait for client-rendered text to stop growing
    PLAYWRIGHT_USER_AGENT: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/141.0.0.0 Safari/537.36"
    )

    # Crawler HTTP retry policy
    CRAWLER_HTTP_MAX_RETRIES: int = 3
    CRAWLER_HTTP_BACKOFF_BASE_SECONDS: float = 1.0
    CRAWLER_HTTP_BACKOFF_MAX_SECONDS: float = 10.0

    # API webhook handoff for crawler completion signals
    CRAWLER_WEBHOOK_URL: Optional[str] = None
    CRAWLER_WEBHOOK_SECRET: Optional[str] = None
    CRAWLER_WEBHOOK_TIMEOUT_SECONDS: float = 10.0
    CRAWLER_WEBHOOK_MAX_RETRIES: int = 3

    class Config:
        env_file = ".env"
        case_sensitive = True
        extra = "ignore"  # Ignore extra fields in .env


settings = Settings()
