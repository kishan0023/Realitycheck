# fetcher.py
from pydoc import text
import time
import requests
import feedparser
import re
import json
import os
import hashlib
from datetime import datetime
from typing import List, Dict, Set, Optional, Callable
import logging
from urllib.parse import urlparse
import threading

# ------------------------------
# Logging Setup
# ------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# ------------------------------
# NewsStore Class
# ------------------------------
class NewsStore:
    # Google News searches have been REMOVED per user request.
    # Only custom RSS feeds will be fetched.

    def __init__(
        self,
        rss_list: List[str],
        max_articles: int = 1000,
        use_db: bool = True,
        verifier_func: Optional[Callable] = None,
    ):
        self.rss_list = rss_list
        self.max_articles = max_articles
        self.verifier_func = verifier_func

        self.articles: List[Dict] = []
        self.article_ids: Set[str] = set()
        self.new_article_ids: Set[str] = set()

        # HTTP session
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
            "Accept": "application/rss+xml,application/xml;q=0.9,*/*;q=0.8",
        })

        # Cache file (JSON fallback)
        self.cache_file = "articles_cache.json"

        # Database integration
        self.use_db = use_db
        self.db = None
        if self.use_db:
            try:
                from database import Database
                self.db = Database("realitycheck.db")
                logger.info("✅ SQLite database connected")
            except ImportError:
                logger.warning("⚠️ Database module not found, using JSON fallback")
                self.use_db = False
            except Exception as e:
                logger.warning(f"⚠️ Database connection failed: {e}, using JSON fallback")
                self.use_db = False

        # Load data from primary storage (database or JSON)
        self._load_data()

        # ---- Source lists ----
        # TRUSTED SOURCES – always become "Verified News"
        self.verified_sources = {
            "news18.com", "thehindu.com", "ndtv.com",
            "bbc.com", "reuters.com", "apnews.com",
            "hindustantimes.com", "deccanherald.com", "firstpost.com",
            "altnews.in", "boomlive.in", "factly.in",
            "vishvasnews.com",
        }

        # MISLEADING SOURCES – always become "Fake News" (Misleading tab)
        self.misleading_sources = {
            # Add domains you want to mark as misleading
            # "fake-news-site.com",
            "newschecker.in", "fullfact.org", 
            # "hoax-central.net",
        }

    # ------------------------------
    # Persistence (Database + JSON Fallback)
    # ------------------------------
    def _load_data(self):
        """Load data from database (primary) or JSON (fallback)"""
        if self.use_db and self.db:
            try:
                self._load_from_database()
                return
            except Exception as e:
                logger.error(f"Database load failed: {e}, trying JSON fallback...")
        
        self._load_from_json()

    def _load_from_database(self):
        """Load articles from SQLite database"""
        articles = self.db.get_latest_articles(self.max_articles)
        if articles:
            self.articles = articles
            self.article_ids = {a["id"] for a in self.articles if a.get("id")}
            logger.info(f"📂 Loaded {len(self.articles)} articles from database")
        else:
            logger.info("📂 Database empty, starting fresh")
            self.articles = []
            self.article_ids = set()

    def _load_from_json(self):
        """Fallback: Load from JSON file"""
        if not os.path.exists(self.cache_file):
            logger.info("📂 No cache file found, starting fresh")
            self.articles = []
            self.article_ids = set()
            return
        try:
            with open(self.cache_file, "r", encoding="utf-8") as f:
                self.articles = json.load(f)
            self.article_ids = {a["id"] for a in self.articles if "id" in a}
            logger.info(f"📂 Loaded {len(self.articles)} cached articles (JSON fallback)")
        except Exception as e:
            logger.error(f"JSON cache load failed: {e}")
            self.articles = []
            self.article_ids = set()

    def _save_data(self):
        """Save data to database (primary) and JSON (backup)"""
        if self.use_db and self.db:
            try:
                self._save_to_database()
            except Exception as e:
                logger.error(f"Database save failed: {e}, saving to JSON instead...")
                self._save_to_json()
        else:
            self._save_to_json()
        
        self._save_to_json()

    def _save_to_database(self):
        """Save new articles to SQLite database"""
        if not self.new_article_ids:
            return
        
        new_articles = [a for a in self.articles if a.get("id") in self.new_article_ids]
        if not new_articles:
            return
        
        count = self.db.insert_articles_batch(new_articles)
        self.new_article_ids.clear()
        logger.info(f"💾 Saved {count} new articles to database")

    def _save_to_json(self):
        """Save articles to JSON file (backup)"""
        try:
            unique_articles = {a["id"]: a for a in self.articles}
            self.articles = list(unique_articles.values())[: self.max_articles]
            with open(self.cache_file, "w", encoding="utf-8") as f:
                json.dump(self.articles, f, indent=2, ensure_ascii=False)
            logger.info(f"💾 Saved {len(self.articles)} articles to JSON cache")
        except Exception as e:
            logger.error(f"JSON cache save failed: {e}")

    # Keep backward compatibility methods
    def _load_from_disk(self):
        self._load_data()

    def _save_to_disk(self):
        self._save_data()

    # ------------------------------
    # Utilities
    # ------------------------------
    def _domain_from_url(self, url: str) -> str:
        try:
            domain = urlparse(url).netloc.lower()
            return domain.replace("www.", "")
        except:
            return ""

    def _generate_id(self, title: str, link: str) -> str:
        return hashlib.md5(f"{title}{link}".encode()).hexdigest()

    def _is_duplicate(self, article_id: str) -> bool:
        """Check if article already exists (in memory OR database)"""
        if article_id in self.article_ids:
            return True
        
        if self.use_db and self.db:
            try:
                return self.db.article_exists(article_id)
            except Exception:
                pass
        
        return False

    # ------------------------------
    # Classification (Trusted > Misleading > Heuristic)
    # ------------------------------
    def classify_article(self, article: Dict) -> Dict:
        """
        Classify an article using:
        1. Trusted source override → verified_news
        2. Misleading source override → fake_news
        3. Heuristic verifier (or domain fallback) → as computed
        """
        link = article.get("source", "")
        domain = self._domain_from_url(link)
        title = article.get("title", "")
        summary = article.get("summary", "")

        # ---- 1. TRUSTED SOURCE OVERRIDE (highest priority) ----
        if any(cred in domain for cred in self.verified_sources):
            article["category"] = "verified_news"
            article["verdict"] = "TRUE"
            article["classification_method"] = "trusted_source"
            article["confidence"] = 0.90
            # Common metadata
            article["word_count"] = len(f"{title} {summary}".split())
            article["fetched_at"] = datetime.now().isoformat()
            article["source_domain"] = domain
            article["domain"] = domain
            return article

        # ---- 2. MISLEADING SOURCE OVERRIDE ----
        if any(mis in domain for mis in self.misleading_sources):
            article["category"] = "fake_news"
            article["verdict"] = "FALSE"
            article["classification_method"] = "misleading_source"
            article["confidence"] = 0.85
            # Common metadata
            article["word_count"] = len(f"{title} {summary}".split())
            article["fetched_at"] = datetime.now().isoformat()
            article["source_domain"] = domain
            article["domain"] = domain
            return article

        # ---- 3. Use the injected verifier (heuristic or full) for other domains ----
        if self.verifier_func:
            try:
                result = self.verifier_func(
                    title=title,
                    summary=summary,
                    link=link,
                    source=domain
                )
                verdict = result.get("verdict", "UNVERIFIABLE")
                if verdict is None:
                    verdict = "UNVERIFIABLE"
                verdict = verdict.upper()

                # Map verdict to category
                if verdict in ("TRUE", "MOSTLY_TRUE", "LIKELY_TRUE"):
                    article["category"] = "verified_news"
                elif verdict in ("FALSE", "MOSTLY_FALSE", "LIKELY_FALSE", "MISLEADING"):
                    article["category"] = "fake_news"
                elif verdict == "SUSPICIOUS":
                    article["category"] = "suspicious"
                elif verdict == "OPINION":
                    article["category"] = "suspicious"
                else:   # UNVERIFIABLE, etc.
                    article["category"] = "suspicious"

                article["classification_method"] = "heuristic_verifier"
                article["confidence"] = result.get("confidence", 50) / 100
                article["verdict"] = verdict
            except Exception as e:
                print(f"   ⚠️ Heuristic verifier error: {e}")
                # fall through to domain fallback

        # ---- 4. Domain fallback (if verifier didn't set a category) ----
        if "category" not in article:
            if any(d in domain for d in self.verified_sources):
                article["category"] = "verified_news"
                article["verdict"] = "TRUE"
                article["classification_method"] = "domain_verified"
                article["confidence"] = 0.90
            elif any(d in domain for d in self.misleading_sources):
                article["category"] = "fake_news"
                article["verdict"] = "FALSE"
                article["classification_method"] = "domain_misleading"
                article["confidence"] = 0.85
            else:
                article["category"] = "suspicious"
                article["verdict"] = "SUSPICIOUS"
                article["classification_method"] = "pending"
                article["confidence"] = 0.50

        # Common metadata
        article["word_count"] = len(f"{title} {summary}".split())
        article["fetched_at"] = datetime.now().isoformat()
        article["source_domain"] = domain
        article["domain"] = domain
        return article

    # ------------------------------
    # Ensemble enhancement (optional)
    # ------------------------------
    def enhance_article_with_ensemble(self, article: Dict) -> Dict:
        try:
            from unified_verifier_no_rag import get_unified_verifier
            verifier = get_unified_verifier("enhanced")
            result = verifier.verify(
                title=article.get("title", ""),
                summary=article.get("summary", ""),
                link=article.get("source", "")
            )
            article["category"] = result.get("category", "unclassified")
            article["classification_method"] = f"ensemble_{result.get('method', 'unknown')}"
            article["confidence"] = result.get("confidence", 50) / 100
            article["verdict"] = result.get("verdict", "UNVERIFIABLE")
            article["ensemble_confidence"] = result.get("confidence", 50)
            article["component_scores"] = result.get("component_scores", {})
            return article
        except Exception as e:
            print(f"⚠️ Ensemble enhancement failed: {e}")
            return article

    def batch_enhance_articles(self, articles: List[Dict], limit: int = 10):
        from concurrent.futures import ThreadPoolExecutor, as_completed

        to_enhance = [
            a for a in articles[:limit] 
            if a.get("classification_method") in ["default", "pending_ensemble", None]
            or a.get("confidence", 0) < 0.6
        ]
        if not to_enhance:
            return

        print(f"🔄 Enhancing {len(to_enhance)} articles with ensemble...")
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {
                executor.submit(self.enhance_article_with_ensemble, article): article 
                for article in to_enhance
            }
            for future in as_completed(futures):
                try:
                    enhanced = future.result()
                    original = futures[future]
                    for key, value in enhanced.items():
                        original[key] = value
                except Exception as e:
                    print(f"⚠️ Enhancement error: {e}")
        print(f"✅ Enhanced {len(to_enhance)} articles")
        return to_enhance

    # ------------------------------
    # Feed Parsing
    # ------------------------------
    def parse_feed_entry(self, entry, rss_url: str) -> Dict | None:
        try:
            title = entry.get("title", "").strip()
            link = entry.get("link", "").strip()
            if not title or not link:
                return None
            article_id = self._generate_id(title, link)
            published = "Unknown"
            if hasattr(entry, "published_parsed") and entry.published_parsed:
                published = datetime(*entry.published_parsed[:6]).isoformat()
            summary = getattr(entry, "summary", "") or getattr(entry, "description", "") or ""
            domain = self._domain_from_url(link)
            return {
                "id": article_id,
                "title": title,
                "link": link,
                "source": link,
                "source_name": domain,
                "rss_source": rss_url,
                "summary": summary,
                "published": published,
            }
        except:
            return None

    # ------------------------------
    # Fetching (Google News removed)
    # ------------------------------
    def fetch_feed(self, rss_url: str) -> List[Dict]:
        articles = []
        try:
            res = self.session.get(rss_url, timeout=15)
            feed = feedparser.parse(res.content)
            for entry in feed.entries:
                art = self.parse_feed_entry(entry, rss_url)
                if art and not self._is_duplicate(art["id"]):
                    classified_art = self.classify_article(art)
                    articles.append(classified_art)
                    self.article_ids.add(art["id"])
                    self.new_article_ids.add(art["id"])
        except Exception as e:
            logger.warning(f"Feed error: {rss_url} -> {e}")
        return articles

    def fetch_once(self) -> List[Dict]:
        """Fetch only from the custom RSS list (no Google News)."""
        new_articles = []
        for rss in self.rss_list:
            new_articles.extend(self.fetch_feed(rss))
        # Google News searches have been removed.
        self.articles = new_articles + self.articles
        self._save_data()
        logger.info(f"📰 Added {len(new_articles)} new articles")
        return new_articles

    # ------------------------------
    # Auto‑fetch
    # ------------------------------
    def start_auto_fetch(self, interval_seconds: int = 600):
        def run():
            while True:
                try:
                    logger.info("🔄 Starting automatic fetch...")
                    self.fetch_once()
                except Exception as e:
                    logger.error(f"Auto fetch failed: {e}")
                time.sleep(interval_seconds)
        threading.Thread(target=run, daemon=True).start()

    # ------------------------------
    # Accessors
    # ------------------------------
    def latest(self, limit=None):
        if self.use_db and self.db:
            try:
                return self.db.get_latest_articles(limit or self.max_articles)
            except Exception:
                pass
        return self.articles[:limit] if limit else self.articles

    def get_fake_news(self, limit=None):
        if self.use_db and self.db:
            try:
                return self.db.get_articles_by_category('fake_news', limit or 50)
            except Exception:
                pass
        return [a for a in self.articles if a["category"] == "fake_news"][:limit]

    def get_verified_news(self, limit=None):
        if self.use_db and self.db:
            try:
                return self.db.get_articles_by_category('verified_news', limit or 50)
            except Exception:
                pass
        return [a for a in self.articles if a["category"] == "verified_news"][:limit]

    def get_suspicious_news(self, limit=None):
        if self.use_db and self.db:
            try:
                return self.db.get_articles_by_category('suspicious', limit or 50)
            except Exception:
                pass
        return [a for a in self.articles if a["category"] == "suspicious"][:limit]

    def get_stats(self) -> Dict:
        if self.use_db and self.db:
            try:
                return self.db.get_stats()
            except Exception:
                pass
        articles = self.articles
        return {
            'total_articles': len(articles),
            'fake_news': len([a for a in articles if a.get('category') == 'fake_news']),
            'verified_news': len([a for a in articles if a.get('category') == 'verified_news']),
            'suspicious': len([a for a in articles if a.get('category') == 'suspicious']),
            'unclassified': len([a for a in articles if a.get('category') == 'unclassified'])
        }

    def close(self):
        if self.use_db and self.db:
            try:
                self.db.close()
                logger.info("🔒 Database connection closed")
            except Exception as e:
                logger.error(f"Error closing database: {e}")