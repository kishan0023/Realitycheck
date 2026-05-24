# verifier.py - FULLY INTEGRATED (Groq AI + ML + Enhanced Components)
"""
Fake News Verifier - Main Entry Point
Integrates ML, Groq AI, and enhanced scoring systems
NO RAG VERSION
"""

import os
import time
from datetime import datetime
from typing import Dict, List, Any, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import monitoring only (not unified_verifier to avoid circular import)
from monitoring import get_monitoring_system
from enhanced_scoring import EnhancedScoringSystem
from meta_classifier import MetaClassifier, DataCollector

from fetcher import NewsStore

# Global instances
# We'll create verifier lazily to avoid circular import
verifier = None  # Will be created on first use
monitoring = get_monitoring_system()
scoring_system = EnhancedScoringSystem()
meta_classifier = MetaClassifier()

data_collector = DataCollector()

# Initialize news store (optional - for batch processing)
rss_feeds = [
    "http://feeds.bbci.co.uk/news/rss.xml",
    "https://www.reutersagency.com/feed/?best-topics=tech&post_type=best"
]
news_store = NewsStore(rss_feeds) if rss_feeds else None


class Verifier:
    """Main verifier class with multiple verification modes"""

    def __init__(self, mode: str = "enhanced"):
        """
        Initialize verifier with specified mode

        Args:
            mode: "basic", "enhanced", "full", or "expert" (expert mode falls back to full)
        """
        self.mode = mode

        # Import here to avoid circular import
        try:
            from unified_verifier_no_rag import get_unified_verifier
            self.verifier = get_unified_verifier(mode)
        except ImportError as e:
            print(f"⚠️ Could not import unified_verifier: {e}")
            self.verifier = None

        self.monitoring = get_monitoring_system()

        if mode in ["enhanced", "full", "expert"]:
            self.scoring_system = EnhancedScoringSystem()
            self.meta_classifier = MetaClassifier()

        # Expert mode no longer uses a calibrator; it will behave like 'full' mode
        if mode == "expert":
            print("⚠️ Expert mode not fully implemented – falling back to full mode functionality")
            self.mode = "full"

        print(f"✅ Verifier initialized in '{self.mode}' mode")

    def verify(self,
               title: str,
               summary: str = "",
               link: str = "",
               collect_training: bool = False,
               true_label: Optional[str] = None) -> Dict[str, Any]:
        """
        Verify a news claim with enhanced features

        Args:
            title: News headline/title
            summary: Article summary/body text
            link: Source URL (optional)
            collect_training: Whether to collect data for training
            true_label: Ground truth label for training data

        Returns:
            Verification result with verdict, confidence, and details
        """
        start_time = time.time()

        # Record monitoring
        from monitoring import AlertLevel  # Import locally to avoid circular import
        self.monitoring.add_alert(
            AlertLevel.INFO,
            f"Verification started: {title[:50]}...",
            "verifier",
            {"mode": self.mode, "title_length": len(title)}
        )

        try:
            # Step 1: Basic unified verification
            if not self.verifier:
                return self._get_fallback_result(title, "Verifier not initialized", start_time)

            basic_result = self.verifier.verify(title, summary, link)

            if self.mode == "basic":
                processing_time = time.time() - start_time
                self.monitoring.record_request(
                    "POST", "/api/verify", 200, processing_time
                )
                return basic_result

            # Step 2: Enhanced scoring (for enhanced/full modes)
            enhanced_result = self._apply_enhanced_scoring(basic_result)

            if self.mode == "enhanced":
                processing_time = time.time() - start_time
                self.monitoring.record_request(
                    "POST", "/api/verify", 200, processing_time
                )
                return enhanced_result

            # Step 3: Meta-classifier (for full mode)
            meta_result = self._apply_meta_classifier(enhanced_result)

            # Collect training data if requested
            if collect_training and true_label and hasattr(self, 'data_collector'):
                module_outputs = self._prepare_module_outputs(meta_result)
                self.data_collector.add_sample(module_outputs, true_label, "full_verification")
                print(f"📊 Training data collected for: {true_label}")

            processing_time = time.time() - start_time
            self.monitoring.record_request(
                "POST", "/api/verify", 200, processing_time
            )

            return meta_result

        except Exception as e:
            # Record error
            self.monitoring.record_error("verification_error")
            self.monitoring.add_alert(
                AlertLevel.ERROR,
                f"Verification failed: {str(e)}",
                "verifier",
                {"title": title[:100], "error": str(e)}
            )

            # Return fallback result
            return self._get_fallback_result(title, str(e), start_time)

    def _apply_enhanced_scoring(self, basic_result: Dict) -> Dict:
        """Apply enhanced scoring system (NO RAG)"""
        try:
            # Extract component results
            ml_result = basic_result.get("components", {}).get("ml", {})
            groq_result = basic_result.get("components", {}).get("groq", {})
            text_indicators = basic_result.get("text_indicators", {})

            # Apply enhanced scoring (no RAG)
            enhanced_result = self.scoring_system.calculate_final_score(
                ml_result, groq_result, text_indicators=text_indicators
            )

            # Merge with basic result
            result = {**basic_result, **enhanced_result}
            result["method"] = "enhanced_scoring"

            return result

        except Exception as e:
            print(f"⚠️ Enhanced scoring failed: {e}")
            basic_result["method"] = "basic_fallback"
            return basic_result

    def _apply_meta_classifier(self, enhanced_result: Dict) -> Dict:
        """Apply meta-classifier ensemble (NO RAG)"""
        try:
            # Prepare module outputs for meta-classifier
            module_outputs = {
                "ml": enhanced_result.get("component_scores", {}).get("ml", {}),
                "groq": enhanced_result.get("component_scores", {}).get("groq", {}),
                "heuristics": {
                    "is_suspicious": enhanced_result.get("text_indicators", {}).get("has_fake_keywords", False),
                    "suspicion_score": 0.3 if enhanced_result.get("text_indicators", {}).get("has_fake_keywords") else 0.7,
                    "clickbait_score": 0.2 if enhanced_result.get("text_indicators", {}).get("has_clickbait") else 0.8,
                    "sensational_score": 0.2 if enhanced_result.get("text_indicators", {}).get("has_sensational_words") else 0.8
                },
                "metadata": {
                    "title": enhanced_result.get("title", "")
                }
            }

            # Get meta-classifier prediction
            meta_prediction = self.meta_classifier.predict(module_outputs)

            # Merge results
            result = {**enhanced_result}
            result.update({
                "verdict": meta_prediction.get("verdict", result["verdict"]),
                "confidence": meta_prediction.get("confidence", result["confidence"]),
                "score": meta_prediction.get("score", result["score"]),
                "meta_classifier": {
                    "method": meta_prediction.get("method"),
                    "probabilities": meta_prediction.get("probabilities", {}),
                    "feature_count": meta_prediction.get("feature_count", 0)
                },
                "method": "meta_classifier"
            })

            return result

        except Exception as e:
            print(f"⚠️ Meta-classifier failed: {e}")
            enhanced_result["method"] = "enhanced_fallback"
            return enhanced_result

    def _prepare_module_outputs(self, result: Dict) -> Dict:
        """Prepare module outputs for training data collection (NO RAG)"""
        return {
            "ml": {
                "verdict": result.get("components", {}).get("ml", {}).get("verdict", "UNKNOWN"),
                "confidence": result.get("components", {}).get("ml", {}).get("confidence", 0.5),
                "score": result.get("components", {}).get("ml", {}).get("confidence", 0.5),
                "features": []
            },
            "groq": {
                "verdict": result.get("components", {}).get("groq", {}).get("verdict", "UNVERIFIABLE"),
                "confidence": result.get("components", {}).get("groq", {}).get("confidence", 50) / 100,
                "consistency_score": 0.8,
                "method": "chain_of_thought",
                "key_points": []
            },
            "heuristics": {
                "is_suspicious": result.get("text_indicators", {}).get("has_fake_keywords", False),
                "suspicion_score": 0.3 if result.get("text_indicators", {}).get("has_fake_keywords") else 0.7,
                "clickbait_score": 0.2 if result.get("text_indicators", {}).get("has_clickbait") else 0.8,
                "sensational_score": 0.2 if result.get("text_indicators", {}).get("has_sensational_words") else 0.8
            },
            "metadata": {
                "title": result.get("title", "")
            }
        }

    def _get_fallback_result(self, title: str, error: str, start_time: float) -> Dict:
        """Get fallback result when verification fails"""
        processing_time = time.time() - start_time

        suspicious_words = ["fake", "hoax", "conspiracy", "alien", "miracle", "secret"]
        title_lower = title.lower()

        indicator_count = sum(1 for word in suspicious_words if word in title_lower)
        score = indicator_count / len(suspicious_words)
        confidence = min(90, indicator_count * 30)

        verdict = "FALSE" if indicator_count > 0 else "UNVERIFIABLE"

        return {
            "title": title,
            "verdict": verdict,
            "confidence": confidence,
            "score": score,
            "processing_time_ms": int(processing_time * 1000),
            "timestamp": datetime.now().isoformat(),
            "version": "fallback",
            "method": "keyword_fallback",
            "error": error,
            "components": {
                "ml": {"verdict": "NOT_AVAILABLE", "confidence": 0},
                "groq": {"verdict": "NOT_AVAILABLE", "confidence": 0}
            },
            "text_indicators": {
                "has_fake_keywords": indicator_count > 0,
                "has_sensational_words": False,
                "has_clickbait": False,
                "word_count": len(title.split())
            }
        }

    def verify_batch(self, articles: List[Dict]) -> List[Dict]:
        """Batch verification of multiple articles"""
        results = []

        for i, article in enumerate(articles):
            print(f"🔍 Processing {i+1}/{len(articles)}: {article.get('title', 'No title')[:60]}...")

            try:
                result = self.verify(
                    title=article.get('title', ''),
                    summary=article.get('summary', ''),
                    link=article.get('link', ''),
                    collect_training=article.get('collect_training', False),
                    true_label=article.get('true_label')
                )

                results.append({
                    "article": article,
                    "verification": result
                })

            except Exception as e:
                print(f"❌ Error verifying article: {e}")
                results.append({
                    "article": article,
                    "verification": {
                        "verdict": "ERROR",
                        "confidence": 0,
                        "error": str(e)
                    }
                })

        return results

    def get_stats(self) -> Dict[str, Any]:
        """Get verification statistics"""
        monitor_stats = self.monitoring.get_metrics_summary()

        return {
            "mode": self.mode,
            "system": monitor_stats.get("system", {}),
            "alerts": monitor_stats.get("alerts", {}),
            "calibration_stats": {},  # no calibrator
            "meta_classifier_trained": self.meta_classifier.is_trained if hasattr(self, 'meta_classifier') else False
        }


# Create a default verifier instance for backward compatibility
_default_verifier = None

def get_default_verifier():
    """Get or create default verifier instance"""
    global _default_verifier
    if _default_verifier is None:
        _default_verifier = Verifier("enhanced")
    return _default_verifier

# Backward compatible functions
def verify_article(title: str, summary: str = "", link: str = "") -> Dict[str, Any]:
    verifier_instance = get_default_verifier()
    return verifier_instance.verify(title, summary, link)

def verify_batch(articles: list) -> list:
    verifier_instance = get_default_verifier()
    return verifier_instance.verify_batch(articles)

def enhanced_verify_article(title: str, summary: str = "", link: str = "") -> Dict[str, Any]:
    verifier_instance = Verifier("full")
    return verifier_instance.verify(title, summary, link)

def start_auto_fetch_and_verify(interval_minutes: int = 30):
    if news_store:
        news_store.start_auto_fetch(interval_seconds=interval_minutes * 60)
        print(f"✅ Auto-fetch started with {interval_minutes} minute interval")
    else:
        print("⚠️ News store not initialized. Set RSS feeds to enable auto-fetch.")

if __name__ == "__main__":
    print("🧪 Testing Enhanced Verifier")
    print("="*60)

    test_cases = [
        {
            "title": "Aliens landed in Mumbai",
            "summary": "Government confirms contact with extraterrestrial beings",
            "link": ""
        }
    ]

    print("\n📊 Testing ENHANCED mode:")
    verifier = Verifier("enhanced")
    for test in test_cases:
        result = verifier.verify(test["title"], test["summary"], test["link"])
        print(f"  {test['title'][:40]}... → {result['verdict']} ({result['confidence']}%)")

    print("\n✅ Test completed!")