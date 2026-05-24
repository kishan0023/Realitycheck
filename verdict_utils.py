"""
Verdict Utilities – Extended with MISLEADING, HALF TRUE, OPINION categories.
All original functions remain, with updated mappings.
"""

import re
from typing import Any, Union, Optional, Dict, List, Tuple
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

# ============================================
# UPDATED VERDICT MAPPINGS (original ones extended)
# ============================================
VERDICT_MAP = {
    # Original standard mappings (kept)
    'TRUE': 'TRUE',
    'FALSE': 'FALSE',
    'MIXED': 'MISLEADING',          # old MIXED now maps to MISLEADING
    'UNVERIFIABLE': 'UNVERIFIABLE',
    'UNVERIFIED': 'UNVERIFIABLE',
    'SUSPICIOUS': 'MISLEADING',
    'UNCERTAIN': 'UNVERIFIABLE',
    'UNKNOWN': 'UNVERIFIABLE',

    # New granular verdicts
    'MOSTLY_TRUE': 'MOSTLY_TRUE',
    'MOSTLY_FALSE': 'MOSTLY_FALSE',
    'HALF_TRUE': 'HALF_TRUE',
    'MISLEADING': 'MISLEADING',
    'OPINION': 'OPINION',

    # Groq outputs (original)
    'CERTAINLY TRUE': 'TRUE',
    'LIKELY TRUE': 'MOSTLY_TRUE',
    'PROBABLY TRUE': 'MOSTLY_TRUE',
    'CERTAINLY FALSE': 'FALSE',
    'LIKELY FALSE': 'MOSTLY_FALSE',
    'PROBABLY FALSE': 'MOSTLY_FALSE',

    # ML outputs (original)
    'REAL': 'TRUE',
    'FAKE': 'FALSE',

    # Google FactCheck outputs (original)
    'true': 'TRUE',
    'mostly true': 'MOSTLY_TRUE',
    'half true': 'HALF_TRUE',
    'mostly false': 'MOSTLY_FALSE',
    'false': 'FALSE',
    'misleading': 'MISLEADING',
    'unfounded': 'FALSE',
    'correct': 'TRUE',
    'incorrect': 'FALSE',
    'verified': 'TRUE',
    'unverified': 'UNVERIFIABLE',

    # Already standardized (original)
    'LIKELY_TRUE': 'LIKELY_TRUE',
    'PROBABLY_TRUE': 'PROBABLY_TRUE',
    'LIKELY_FALSE': 'LIKELY_FALSE',
    'PROBABLY_FALSE': 'PROBABLY_FALSE',
    'MISLEADING': 'FALSE',  # original mapping kept, but now MISLEADING is its own category
}

# LIKELY_TRUE/PROBABLY_TRUE kept for backward compatibility, but mapped to MOSTLY_TRUE
VERDICT_MAP.update({
    'LIKELY_TRUE': 'MOSTLY_TRUE',
    'PROBABLY_TRUE': 'MOSTLY_TRUE',
    'LIKELY_FALSE': 'MOSTLY_FALSE',
    'PROBABLY_FALSE': 'MOSTLY_FALSE',
})

# Display category for UI (unchanged except new categories)
DISPLAY_CATEGORY_MAP = {
    'TRUE': 'verified',
    'MOSTLY_TRUE': 'verified',
    'LIKELY_TRUE': 'verified',   # keep legacy
    'PROBABLY_TRUE': 'verified',
    'FALSE': 'fake',
    'MOSTLY_FALSE': 'fake',
    'LIKELY_FALSE': 'fake',
    'PROBABLY_FALSE': 'fake',
    'MISLEADING': 'fake',
    'MIXED': 'suspicious',       # legacy
    'HALF_TRUE': 'suspicious',
    'SUSPICIOUS': 'suspicious',
    'UNVERIFIABLE': 'unclassified',
    'UNVERIFIED': 'unclassified',
    'UNCERTAIN': 'unclassified',
    'OPINION': 'opinion',
}

ARTICLE_CATEGORY_MAP = {
    'TRUE': 'verified_news',
    'MOSTLY_TRUE': 'verified_news',
    'LIKELY_TRUE': 'verified_news',
    'PROBABLY_TRUE': 'verified_news',
    'FALSE': 'fake_news',
    'MOSTLY_FALSE': 'fake_news',
    'LIKELY_FALSE': 'fake_news',
    'PROBABLY_FALSE': 'fake_news',
    'MISLEADING': 'fake_news',
    'MIXED': 'suspicious',
    'HALF_TRUE': 'suspicious',
    'SUSPICIOUS': 'suspicious',
    'UNVERIFIABLE': 'unclassified',
    'UNVERIFIED': 'unclassified',
    'UNCERTAIN': 'unclassified',
    'OPINION': 'opinion',
}

DISPLAY_LABEL_MAP = {
    'TRUE': 'Verified',
    'MOSTLY_TRUE': 'Mostly True',
    'LIKELY_TRUE': 'Likely True',
    'PROBABLY_TRUE': 'Probably True',
    'FALSE': 'False',
    'MOSTLY_FALSE': 'Mostly False',
    'LIKELY_FALSE': 'Likely False',
    'PROBABLY_FALSE': 'Probably False',
    'MISLEADING': 'Misleading',
    'MIXED': 'Mixed',
    'HALF_TRUE': 'Half True',
    'SUSPICIOUS': 'Suspicious',
    'UNVERIFIABLE': 'Unverified',
    'UNVERIFIED': 'Unverified',
    'UNCERTAIN': 'Uncertain',
    'OPINION': 'Opinion',
}

VERDICT_PROBABILITY_MAP = {
    'TRUE': 0.95,
    'MOSTLY_TRUE': 0.85,
    'LIKELY_TRUE': 0.85,
    'PROBABLY_TRUE': 0.70,
    'MIXED': 0.50,
    'HALF_TRUE': 0.50,
    'UNCERTAIN': 0.50,
    'UNVERIFIED': 0.50,
    'UNVERIFIABLE': 0.50,
    'SUSPICIOUS': 0.40,
    'MOSTLY_FALSE': 0.25,
    'LIKELY_FALSE': 0.15,
    'PROBABLY_FALSE': 0.30,
    'FALSE': 0.05,
    'MISLEADING': 0.10,
    'OPINION': 0.5,
}

CONFIDENCE_THRESHOLDS = {
    'high': 70,
    'medium': 50,
    'low': 30,
}

# ============================================
# ORIGINAL CORE FUNCTIONS (adjusted to new maps)
# ============================================

def normalize_verdict(verdict: Any, default: str = 'UNVERIFIABLE') -> str:
    if verdict is None:
        return default
    if isinstance(verdict, dict):
        verdict = verdict.get('verdict', verdict.get('label', default))
    verdict_str = str(verdict).strip()
    if not verdict_str:
        return default

    verdict_upper = verdict_str.upper()
    if verdict_upper in VERDICT_MAP:
        return VERDICT_MAP[verdict_upper]
    if verdict_str in VERDICT_MAP:
        return VERDICT_MAP[verdict_str]

    # Fuzzy matching (kept original logic)
    if 'TRUE' in verdict_upper or 'REAL' in verdict_upper or 'VERIFIED' in verdict_upper:
        if 'LIKELY' in verdict_upper:
            return 'MOSTLY_TRUE'
        elif 'PROBABLY' in verdict_upper:
            return 'MOSTLY_TRUE'
        return 'TRUE'
    elif 'FALSE' in verdict_upper or 'FAKE' in verdict_upper:
        if 'LIKELY' in verdict_upper:
            return 'MOSTLY_FALSE'
        elif 'PROBABLY' in verdict_upper:
            return 'MOSTLY_FALSE'
        return 'FALSE'
    elif 'MIX' in verdict_upper or 'PARTIAL' in verdict_upper:
        return 'HALF_TRUE'
    elif 'SUSPICIOUS' in verdict_upper:
        return 'MISLEADING'
    elif 'MISLEADING' in verdict_upper:
        return 'MISLEADING'
    elif 'OPINION' in verdict_upper:
        return 'OPINION'

    logger.warning(f"Unknown verdict format: '{verdict_str}', using default: {default}")
    return default

def normalize_confidence(confidence: Any, source: str = "unknown", output_scale: str = "0-1") -> float:
    if confidence is None:
        return 0.5 if output_scale == "0-1" else 50.0
    if isinstance(confidence, str):
        confidence = confidence.replace('%', '').strip()
        if confidence == '':
            return 0.5 if output_scale == "0-1" else 50.0
    try:
        conf_float = float(confidence)
    except (ValueError, TypeError):
        logger.warning(f"Invalid confidence from {source}: {confidence}")
        return 0.5 if output_scale == "0-1" else 50.0

    if 0 <= conf_float <= 1.0:
        normalized_01 = conf_float
    elif 1.0 < conf_float <= 100:
        normalized_01 = conf_float / 100.0
    elif conf_float > 100 and conf_float <= 1e6:
        logger.warning(f"Confidence >100 from {source}: {conf_float}")
        normalized_01 = 1.0
    else:
        logger.warning(f"Unusual confidence from {source}: {conf_float}")
        normalized_01 = 0.5

    if output_scale == "0-100":
        return normalized_01 * 100.0
    else:
        return normalized_01

def verdict_to_category(verdict: str) -> str:
    return ARTICLE_CATEGORY_MAP.get(normalize_verdict(verdict), 'unclassified')

def verdict_to_display_class(verdict: str) -> str:
    vm = normalize_verdict(verdict)
    if vm in ('TRUE', 'MOSTLY_TRUE', 'LIKELY_TRUE', 'PROBABLY_TRUE'): return 'verified'
    if vm in ('FALSE', 'MOSTLY_FALSE', 'LIKELY_FALSE', 'PROBABLY_FALSE', 'MISLEADING'): return 'fake'
    if vm in ('HALF_TRUE', 'SUSPICIOUS', 'MIXED'): return 'suspicious'
    if vm == 'OPINION': return 'opinion'
    return 'unclassified'

def get_display_label(verdict: str) -> str:
    return DISPLAY_LABEL_MAP.get(normalize_verdict(verdict), 'Unknown')

def verdict_to_probability(verdict: str) -> float:
    return VERDICT_PROBABILITY_MAP.get(normalize_verdict(verdict), 0.5)

def get_confidence_level(confidence: float) -> str:
    conf = normalize_confidence(confidence, output_scale="0-100")
    if conf >= CONFIDENCE_THRESHOLDS['high']: return 'High'
    elif conf >= CONFIDENCE_THRESHOLDS['medium']: return 'Medium'
    else: return 'Low'

def get_confidence_color(confidence: float) -> str:
    conf = normalize_confidence(confidence, output_scale="0-100")
    if conf >= 70: return '#4CAF50'
    elif conf >= 50: return '#FF9800'
    else: return '#f44336'

def determine_verdict(final_score: float, thresholds=None) -> tuple:
    """
    Determine verdict from a numerical score (updated to new categories).
    """
    if thresholds is None or isinstance(thresholds, str):
        thresholds = {
            "true": 0.7,
            "false": 0.3,
            "mixed": (0.4, 0.6)
        }
    score = max(0.0, min(1.0, final_score))
    if score >= thresholds["true"]:
        verdict = "TRUE"
        confidence = 50 + (score - 0.5) * 100
    elif score <= thresholds["false"]:
        verdict = "FALSE"
        confidence = 50 + (0.5 - score) * 100
    elif thresholds["mixed"][0] <= score <= thresholds["mixed"][1]:
        verdict = "HALF_TRUE"
        # For HALF_TRUE, confidence is never high; cap at 50% to reflect ambiguity
        confidence = max(35, min(50, 100 - abs(score - 0.5) * 200))
    elif 0.3 < score < 0.4:
        verdict = "MOSTLY_FALSE"
        confidence = 50 + (0.4 - score) * 200
    else:   # 0.6 < score < 0.7
        verdict = "MOSTLY_TRUE"
        confidence = 50 + (score - 0.6) * 200
    confidence = min(95, max(35, confidence))
    return verdict, round(confidence, 1), round(score, 3)

def combine_verdicts(verdicts: List[str], confidences: List[float], weights: Optional[List[float]] = None) -> Tuple[str, float]:
    if not verdicts: return 'UNVERIFIABLE', 50.0
    if len(verdicts) != len(confidences):
        raise ValueError("verdicts and confidences must have same length")
    if weights is None:
        weights = [1.0] * len(verdicts)
    probabilities = [verdict_to_probability(v) for v in verdicts]
    conf_weights = [normalize_confidence(c, output_scale="0-1") for c in confidences]
    combined_weights = [w * cw for w, cw in zip(weights, conf_weights)]
    total_weight = sum(combined_weights)
    if total_weight > 0:
        avg_probability = sum(p * w for p, w in zip(probabilities, combined_weights)) / total_weight
    else:
        avg_probability = 0.5
    verdict, confidence, _ = determine_verdict(avg_probability)
    return verdict, confidence

def create_verification_response(verdict: str, confidence: float, reasoning: str = "", method: str = "", components: Optional[Dict] = None) -> Dict:
    normalized_verdict = normalize_verdict(verdict)
    normalized_confidence = normalize_confidence(confidence, output_scale="0-100")
    response = {
        'verdict': normalized_verdict,
        'display_label': get_display_label(normalized_verdict),
        'category': verdict_to_category(normalized_verdict),
        'display_class': verdict_to_display_class(normalized_verdict),
        'confidence': round(normalized_confidence, 1),
        'score': normalized_confidence / 100.0,
        'reasoning': reasoning,
        'explanation': reasoning,
        'method': method or 'verification',
        'timestamp': datetime.now().isoformat(),
        'confidence_level': get_confidence_level(normalized_confidence)
    }
    if components:
        response['components'] = components
    return response

# Original test function (unchanged except it will use new maps)
def test_verdict_utils():
    print("\n" + "="*60)
    print("🧪 Testing Verdict Utilities (Enhanced)")
    print("="*60)

    print("\n📝 Verdict Normalization:")
    test_cases = [
        ("TRUE", "TRUE"),
        ("FALSE", "FALSE"),
        ("REAL", "TRUE"),
        ("FAKE", "FALSE"),
        ("CERTAINLY TRUE", "TRUE"),
        ("LIKELY FALSE", "MOSTLY_FALSE"),
        ("mostly true", "MOSTLY_TRUE"),
        ("misleading", "MISLEADING"),
        ("MIXED", "HALF_TRUE"),
        ("UNKNOWN", "UNVERIFIABLE"),
        (None, "UNVERIFIABLE"),
        ("", "UNVERIFIABLE"),
    ]
    for input_val, expected in test_cases:
        result = normalize_verdict(input_val)
        status = "✅" if result == expected else "❌"
        print(f"  {status} '{input_val}' -> '{result}' (expected: '{expected}')")

    print("\n📊 Confidence Normalization (0-1 scale):")
    conf_tests = [(0.85, 0.85), (85, 0.85), ("75%", 0.75), (None, 0.5)]
    for input_val, expected in conf_tests:
        result = normalize_confidence(input_val, output_scale="0-1")
        status = "✅" if abs(result - expected) < 0.01 else "❌"
        print(f"  {status} {input_val} -> {result:.2f} (expected: {expected:.2f})")

    print("\n🏷️ Category Mapping:")
    verdicts = ["TRUE", "FALSE", "MOSTLY_TRUE", "MISLEADING", "OPINION"]
    for v in verdicts:
        category = verdict_to_category(v)
        display_class = verdict_to_display_class(v)
        label = get_display_label(v)
        print(f"  '{v}' -> category: '{category}', class: '{display_class}', label: '{label}'")

    print("\n⚖️ Determine Verdict from Score:")
    scores = [0.95, 0.75, 0.55, 0.45, 0.25, 0.05]
    for score in scores:
        verdict, conf, norm_score = determine_verdict(score)
        print(f"  Score: {score:.2f} -> Verdict: {verdict}, Confidence: {conf:.1f}%")

    print("\n✅ Verdict utilities test completed!")

if __name__ == "__main__":
    test_verdict_utils()