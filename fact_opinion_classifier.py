"""
Fact vs Opinion Classifier – improved with heuristic fallbacks.
Uses zero-shot classification and additional patterns to decide if text is verifiable.
"""

import re
from transformers import pipeline

# Lazy load the model (cached after first download)
_classifier = None

def _get_classifier():
    global _classifier
    if _classifier is None:
        _classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    return _classifier

candidate_labels = [
    "a verifiable factual statement",
    "a personal opinion or subjective view",
    "a prediction or speculation",
    "satire or humorous content"
]

# Patterns that strongly suggest a factual claim (even if false or misleading)
FACTUAL_INDICATORS = re.compile(
    r"\b(according to|said|stated|reported|announced|confirmed|study|research|"
    r"published|data|statistics|percent|official|government|police|authorities|"
    r"court|ruling|evidence|proves|debunk|misinformation|fake|hoax)\b",
    re.IGNORECASE
)

# Patterns that clearly indicate subjective opinion (no real claim)
PURE_OPINION_INDICATORS = re.compile(
    r"\b(in my opinion|I think|I believe|should|ought to|must"
    r"|it is wrong|it is right|the best|the worst|amazing|terrible|"
    r"we need to|people should)\b",
    re.IGNORECASE
)

def classify_fact_opinion(text: str) -> dict:
    """
    Returns:
      - is_factual: bool (True = likely to contain verifiable claims)
      - primary_label: label with highest score
      - scores: dict of label->score
      - method: 'model' or 'heuristic'
    """
    classifier = _get_classifier()
    result = classifier(text, candidate_labels, multi_label=False)
    labels = result['labels']
    scores = result['scores']
    primary_label = labels[0]
    primary_score = scores[0]

    # Lower threshold for the model's "verifiable factual statement"
    is_factual_from_model = (primary_label == "a verifiable factual statement" and primary_score > 0.4)

    # Heuristic checks
    text_lower = text.lower()
    factual_matches = len(FACTUAL_INDICATORS.findall(text_lower))
    opinion_matches = len(PURE_OPINION_INDICATORS.findall(text_lower))

    # Strong factual patterns → force factual
    if factual_matches >= 2:
        return {
            "is_factual": True,
            "primary_label": primary_label,
            "scores": {l: s for l, s in zip(labels, scores)},
            "primary_score": primary_score,
            "method": "heuristic (factual patterns)"
        }

    # Pure opinion patterns with no factual indicators → force opinion
    if opinion_matches > 0 and factual_matches == 0 and not is_factual_from_model:
        return {
            "is_factual": False,
            "primary_label": primary_label,
            "scores": {l: s for l, s in zip(labels, scores)},
            "primary_score": primary_score,
            "method": "heuristic (opinion patterns)"
        }

    # Model says opinion with very high confidence (>0.85) and no factual clues → opinion
    if not is_factual_from_model and primary_score > 0.85 and factual_matches == 0:
        return {
            "is_factual": False,
            "primary_label": primary_label,
            "scores": {l: s for l, s in zip(labels, scores)},
            "primary_score": primary_score,
            "method": "model (high confidence, no factual patterns)"
        }

    # Otherwise, default to factual (better to verify than skip)
    return {
        "is_factual": True,
        "primary_label": primary_label,
        "scores": {l: s for l, s in zip(labels, scores)},
        "primary_score": primary_score,
        "method": "model (default to factual)"
    }