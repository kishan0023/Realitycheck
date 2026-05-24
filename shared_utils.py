"""
Shared utilities for fake news detection system – EXTENDED
Now includes half‑truth detection, missing context indicators.
All other original functions remain intact.
"""

import re
import os
import json
from datetime import datetime
from typing import Dict, List, Any
import numpy as np

# ============================================
# ORIGINAL AND NEW TEXT PATTERNS
# ============================================
FAKE_KEYWORDS = re.compile(r"\b(fake|hoax|false|misleading|rumou?r|scam|debunk)\b", re.I)
SENSATIONAL_WORDS = re.compile(r"\b(shocking|breaking|viral|exposed|alert|must see)\b", re.I)
CLICKBAIT_PATTERNS = re.compile(r"\b(number \d will shock you|you won't believe|before and after)\b", re.I)
ABSURD_KEYWORDS = re.compile(r"\b(aliens|ufos|extraterrestrial|miracle cure|time travel|100% effective)\b", re.I)

# NEW: Half‑truth indicators – claims that sound authoritative but lack specifics
HALF_TRUTH_INDICATORS = re.compile(
    r"\b(experts say|studies show|sources claim|new study reveals|"
    r"research indicates|report suggests|according to a new report|"
    r"statistics show|data suggests|it is said that|many people believe|"
    r"a recent survey found|allegedly|some say|without providing evidence|"
    r"details are scarce|it is not clear|unconfirmed reports)\b", re.I
)
# NEW: Missing context indicators
MISSING_CONTEXT_PATTERNS = re.compile(
    r"\b(recently|in a new study|without citing|no date|anonymous sources?|"
    r"unverified reports?|lacks context|out of date)\b", re.I
)
# NEW: Debunking / correction language – article is asserting something is false
DEBUNK_INDICATORS = re.compile(
    r"\b(misrepresented|misleadingly used|false claim|debunked|fact-check|"
    r"fact check|fake video|old video|not true|hoax|exposed as fake)\b", re.I
)
# Attribution & research (unchanged)
ATTRIBUTION_PATTERN = re.compile(r"\b(according to|said|stated|reported|announced)\b", re.I)
RESEARCH_PATTERN = re.compile(r"\b(study|research|published|journal|university)\b", re.I)

def analyze_text_indicators(text: str) -> Dict[str, Any]:
    """Analyze text for suspicious patterns (extended)."""
    text_lower = text.lower()
    return {
        "has_fake_keywords": bool(FAKE_KEYWORDS.search(text_lower)),
        "has_sensational_words": bool(SENSATIONAL_WORDS.search(text_lower)),
        "has_clickbait": bool(CLICKBAIT_PATTERNS.search(text_lower)),
        "has_absurd_keywords": bool(ABSURD_KEYWORDS.search(text_lower)),
        "has_attribution": bool(ATTRIBUTION_PATTERN.search(text_lower)),
        "has_research": bool(RESEARCH_PATTERN.search(text_lower)),
        "has_conspiracy_keywords": bool(re.search(r'\b(conspiracy|cover-up|deep state)\b', text_lower, re.I)),
        "half_truth_count": len(HALF_TRUTH_INDICATORS.findall(text_lower)),
        "missing_context_score": len(MISSING_CONTEXT_PATTERNS.findall(text_lower)),
        "exclamation_count": text.count('!') + text.count('?'),
        "word_count": len(text.split()),
        "has_debunk_language": bool(DEBUNK_INDICATORS.search(text_lower)),
        "quote_count": text.count('"') + text.count("'"),
        "all_caps_ratio": sum(1 for c in text[:100] if c.isupper()) / max(1, len(text[:100]) - text[:100].count(' '))
        
    }

def normalize_verdict(verdict: str) -> str:
    """Legacy normalizer – kept for backward compat, redirect to verdict_utils."""
    from verdict_utils import normalize_verdict as nv
    return nv(verdict)

def calculate_weighted_score(scores: Dict[str, float], weights: Dict[str, float]) -> float:
    total_weight = sum(weights.values())
    if total_weight == 0:
        return 0.5
    weighted_sum = sum(score * weights.get(component, 0) for component, score in scores.items() if component in weights)
    return weighted_sum / total_weight

def get_source_credibility(source_url: str) -> float:
    credibility_map = {
        'reuters.com': 0.95, 'apnews.com': 0.95, 'bbc.com': 0.90,
        'thehindu.com': 0.85, 'ndtv.com': 0.82, 'news18.com': 0.80,
        'altnews.in': 0.78, 'boomlive.in': 0.77, 'factly.in': 0.76,
        'vishvasnews.com': 0.75, 'default': 0.50
    }
    if not source_url:
        return credibility_map['default']
    source_lower = source_url.lower()
    for domain, score in credibility_map.items():
        if domain in source_lower:
            return score
    return credibility_map['default']

def validate_verification_inputs(**kwargs):
    return True

def normalize_confidence(confidence: float, source: str = "unknown") -> float:
    """Normalize confidence to 0-100 scale (forward to verdict_utils for consistency)."""
    return __import__('verdict_utils', fromlist=['normalize_confidence']).normalize_confidence(confidence, source, "0-100")